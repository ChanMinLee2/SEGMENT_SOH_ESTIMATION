"""
SCR composite loss.

  L = MSE(cap_pred, cap_target) + lambda_l0 * L0_penalty

L0_penalty: 방향 게이트별 E[활성 HI 비용] 합 / n_scenarios(또는 l0_norm_constant).
  P(HI_i active in gate s) = p_scen_i (방향 게이트 확률).
  2026-09-18부터 scen_kernel_gates(커널 HI)도 동일 lambda_l0로 패널티에 합산됨 — 예전엔
  raw HI만 계산해 커널 게이트에 희소화 압력이 전혀 없었음(docs/260917_RESULTS.md).
  커널별 비용은 model.kernel_hi_costs가 있으면 그 커널을 만든 멤버 raw HI
  카테고리(stat/diff/lfp/morph) 비용의 평균을 쓰고, 없으면 균일 비용 1.0.
  2026-12-04 R1: 분류기 CE 항과 분류용 게이트 확률 결합을 제거했다.

hi_cost_weighted(2026-09-19, 기본 False로 전환): True면 raw HI는 CATEGORY_COSTS
(stat/diff/lfp/morph), 커널 HI는 멤버 카테고리 비용 평균으로 L0 페널티를 가중한다.
False(기본)면 raw/커널 전부 균일 비용 1.0 — 순수 "활성 게이트 개수"만 페널티가 된다.
raw HI 카테고리 비용이 `4_hi_analysis/hi_profile/hi_timing_cost.json` 실측치로
바뀌면서(stat이 diff/lfp보다 훨씬 비싸게 나옴 — 실측 알고리즘 복잡도 때문이지 "카테고리"
자체의 문제가 아님, 논의 진행 중) 이 항을 잠깐 끄고 검증하기 위해 하위호환 토글로
분리했다 — 예전엔 raw HI 비용 가중치가 스위치 없이 항상 켜져 있었다(프로젝트 최초
커밋부터, git log -S"cost_vec" 확인).

l0_norm_constant (docs/260915_RESULTS.md — L0 정규화 상수 confound 분리):
_l0_penalty가 시나리오별 페널티 합을 model.n_scenarios(라벨ON=6, 라벨OFF=2)로
나누는 게 기본 동작 — 같은 lambda_l0라도 게이트 1개가 느끼는 실효 희소성
압력이 조건마다 다르다(6분의 1 vs 2분의 1). None(기본)이면 기존과 100% 동일
동작(n_scenarios로 나눔); 정수를 주면 n_scenarios 대신 그 고정값으로 나눠서,
라벨ON/OFF 조건 간 이 정규화 강도를 동일하게 맞춘 대조군을 만들 수 있다.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.hi_schema import get_hi_cost_vector


class SCRLoss(nn.Module):

    def __init__(
        self,
        lambda_l0: float = 0.01,
        l0_norm_constant: int | None = None,
        hi_cost_weighted: bool = False,
        kernel_l0_scale: float = 1.0,
        soh_bin_edges: list[float] | None = None,
        soh_bin_weights: list[float] | None = None,
        hl_edges: torch.Tensor | None = None,
        hl_sigma: float | None = None,
        hl_scale: float = 1.0,
    ):
        super().__init__()
        self.lambda_l0 = lambda_l0
        self.l0_norm_constant = l0_norm_constant  # None(기본)이면 n_scenarios로 나눔(기존과 동일)
        self.hi_cost_weighted = hi_cost_weighted  # False(기본, 2026-09-19부터) → 균일 비용 1.0
        # 2026-11-28: 회귀 커널 게이트 L0 배율. 1.0(기본) = 기존과 같음, 0.0 = 9/18 수정 전처럼
        # 커널 게이트에 희소화 압력 없음(9/11 매트릭스 재현용).
        self.kernel_l0_scale = float(kernel_l0_scale)

        costs = get_hi_cost_vector("dis_hi")
        self.register_buffer("cost_vec", torch.tensor(costs, dtype=torch.float32))

        # 2026-11-06: SOH 구간 가중 MSE — 낮은 SOH 구간 과대예측(샘플 부족) 대응.
        # edges가 None이면 기존 F.mse_loss와 100% 동일. weights는 len(edges)+1개.
        self.soh_bin_weighted = soh_bin_edges is not None
        if self.soh_bin_weighted:
            if len(soh_bin_weights) != len(soh_bin_edges) + 1:
                raise ValueError("soh_bin_weights 길이는 len(soh_bin_edges)+1이어야 합니다")
            self.register_buffer("soh_bin_edges", torch.tensor(soh_bin_edges, dtype=torch.float32))
            self.register_buffer("soh_bin_weights", torch.tensor(soh_bin_weights, dtype=torch.float32))

        # 2026-11-07: HL-Gauss 회귀 손실(Imani & White, ICML 2018; Farebrother et al., ICML 2024).
        # 정답 y를 N(y, sigma^2)로 퍼뜨려 각 칸 [e_i, e_{i+1})에 들어가는 확률을 정답 분포로
        # 쓰고 칸별 logit(outputs["cap_logits"])과의 교차 엔트로피를 hl_scale배 해서 MSE 대신
        # 쓴다. hl_scale은 게이트가 받는 회귀 손실 대 L0 기울기 비를 MSE 때와 맞추는
        # 배율. 반환 dict의 "mse"는 로그용 실제 MSE(기울기 없음)로 유지한다.
        self.hl_gauss = hl_edges is not None
        if self.hl_gauss:
            self.register_buffer("hl_edges", hl_edges.float().clone())
            self.hl_sigma = float(hl_sigma)
            self.hl_scale = float(hl_scale)

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
        model: nn.Module,
    ) -> dict[str, torch.Tensor]:
        cap_pred = outputs["cap_pred"]
        target   = batch["target"]

        w = None
        if self.soh_bin_weighted:
            w = self.soh_bin_weights[torch.bucketize(target, self.soh_bin_edges, right=True)]
        if self.hl_gauss:
            reg = self.hl_scale * self._hl_gauss_ce(outputs["cap_logits"], target, w)
            mse = F.mse_loss(cap_pred.detach(), target)
        else:
            mse = (w * (cap_pred - target) ** 2).mean() if w is not None else F.mse_loss(cap_pred, target)
            reg = mse
        l0  = self._l0_penalty(model)

        total = reg + self.lambda_l0 * l0
        return {"total": total, "mse": mse, "l0": l0}

    def _hl_gauss_ce(self, logits: torch.Tensor, target: torch.Tensor, w: torch.Tensor | None) -> torch.Tensor:
        """칸별 정답 확률 = N(target, sigma^2)의 CDF 차분을 칸 범위 안에서 다시 정규화한 값."""
        z = (self.hl_edges.unsqueeze(0) - target.unsqueeze(1)) / (self.hl_sigma * 2 ** 0.5)
        cdf = 0.5 * (1 + torch.erf(z))                                # (B, n_bins+1)
        probs = (cdf[:, 1:] - cdf[:, :-1]) / (cdf[:, -1:] - cdf[:, :1]).clamp(min=1e-12)
        ce = -(probs * F.log_softmax(logits, dim=1)).sum(dim=1)      # (B,)
        return (w * ce).mean() if w is not None else ce.mean()

    def _raw_hi_penalty(
        self, model: nn.Module, eff_cost_vec: torch.Tensor, device: torch.device,
    ) -> torch.Tensor:
        """raw HI L0 페널티 — 방향 게이트 확률 합. 게이트가 고정 마스크(test)면 기여 없음(0).
        shared_gate가 있으면(v4) specific/shared 폭을 원래 컬럼 순서로 재조립해
        cost_vec(N_HI)과 맞춘다."""
        penalty = torch.zeros(1, device=device)
        if model._fixed_scen:
            return penalty

        shared_gate = getattr(model, "shared_gate", None)  # v4: HI 일부가 scen_gates
            # 대신 시나리오 무관 shared_gate로 라우팅됨 — 있으면 scen_gates[s]는
            # N_HI보다 좁은 폭(specific 몫만)이라, cost_vec(N_HI)과 맞추려면 원래
            # 컬럼 순서로 재조립해야 함.
        raw_penalty = torch.zeros(1, device=device)
        for gate in model.scen_gates:
            if shared_gate is not None:
                p_scen = torch.zeros_like(self.cost_vec)
                p_scen[model._shared_idx] = shared_gate.gate_prob()
                if len(model._specific_idx) > 0:
                    p_scen[model._specific_idx] = gate.gate_prob()
            else:
                p_scen = gate.gate_prob()
            raw_penalty = raw_penalty + (eff_cost_vec * p_scen).sum()
        norm = self.l0_norm_constant if self.l0_norm_constant is not None else model.n_scenarios
        return penalty + raw_penalty / norm

    def _kernel_hi_penalty(self, model: nn.Module, device: torch.device) -> torch.Tensor:
        """커널 융합 HI(scen_kernel_gates) L0 페널티 — 게이트 확률 자체가 활성 확률이다.
        hi_cost_weighted=True고 model.kernel_hi_costs가 있으면(kernel.py의 f["cost"] —
        그 커널을 만든 멤버 raw HI들의 카테고리 비용 평균) 그 값으로 가중, 아니면 균일
        비용 1.0. scen_kernel_gates가 없으면 기여 없음(0). raw HI 조기반환(고정 마스크)과
        무관하게 항상 계산한다 — 커널 게이트는 고정 마스크 개념이 없는 학습 가능 게이트라서."""
        penalty = torch.zeros(1, device=device)
        kernel_gates = getattr(model, "scen_kernel_gates", None)
        if kernel_gates is None:
            return penalty

        # 2026-09-19: hi_cost_weighted=False(기본)면 kernel_hi_costs가 있어도 무시하고
        # 균일 비용 1.0 — raw HI 쪽과 토글을 맞춘다.
        kernel_costs = getattr(model, "kernel_hi_costs", None) if self.hi_cost_weighted else None
        kernel_penalty = torch.zeros(1, device=device)
        for s, gate in enumerate(kernel_gates):
            p = gate.gate_prob()
            if kernel_costs is not None:
                c = torch.tensor(kernel_costs[s], dtype=p.dtype, device=p.device)
                kernel_penalty = kernel_penalty + (c * p).sum()
            else:
                kernel_penalty = kernel_penalty + p.sum()
        _n_scen = model.n_scenarios
        norm = self.l0_norm_constant if self.l0_norm_constant is not None else _n_scen
        penalty = penalty + self.kernel_l0_scale * kernel_penalty / norm
        return penalty

    def _l0_penalty(self, model: nn.Module) -> torch.Tensor:
        """L0 penalty = raw HI 몫(_raw_hi_penalty) + 커널 HI 몫(_kernel_hi_penalty)."""
        device = self.cost_vec.device
        eff_cost_vec = self.cost_vec if self.hi_cost_weighted else torch.ones_like(self.cost_vec)

        penalty = self._raw_hi_penalty(model, eff_cost_vec, device)
        penalty = penalty + self._kernel_hi_penalty(model, device)
        return penalty.squeeze()
