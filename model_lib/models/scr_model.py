"""
SCR model — 방향(충전/방전) 게이트 + 용량 회귀 헤드.

  1. 방향별 HardConcreteGate (noscen spec: 시나리오 2개 = chg/dis) — L0로 회귀에 쓸 HI를 고른다.
     MSE 그래디언트만 받는다.
  2. Capacity head: [scen_x || direction || cap_init] → SOH ratio

2026-12-04 R1: 분류기(분류용 게이트·분류 헤드·CE)와 그에 딸린 concat/union 모드를 제거했다.
옛 run 설정의 분류기 키는 utils/legacy_config.py가 검사한다(noscen 의미면 무시, 아니면 오류).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from utils.hi_schema import N_HI, spec_from_qfrac
from models.cap_heads import build_cap_head
from models.hard_concrete import HardConcreteGate, GroupedHardConcreteGate
from utils.legacy_config import check_model_cfg

# model_lib/models/scr_model.py → repo root (train_scr.py/test_scr.py의 PROJECT_ROOT와 동일 계산)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class SCRModel(nn.Module):
    """
    Args:
        d_head           : hidden dim for capacity head
        dropout          : dropout rate
        scen_masks       : fixed bool (n_scenarios, N_HI) for direction gates (test)
    """

    def __init__(
        self,
        d_head: int = 128,
        dropout: float = 0.1,
        scen_masks: Optional[torch.Tensor] = None,           # (n_scenarios, N_HI) bool
        model_cfg: Optional[dict] = None,  # regression_model 선택 등
        spec=None,   # ScenarioSpec | None  (None → qfrac default)
        scen_group_ids: Optional[dict[int, list[int]]] = None,  # Phase 1: synergy.py
            # 산출물 — {scenario_idx: [group_id per HI]}. 주어진 시나리오는 scen_gates가
            # GroupedHardConcreteGate로, 없는 시나리오는 기존 HardConcreteGate로 만들어진다.
        n_kernel_hi: int = 0,  # Phase 1: kernel.py 산출물 — 그룹당 RBF
            # 커널 융합 HI를 raw HI(x_hi)를 대체하지 않고 "추가"로 넣을 때의 폭. 0이면 기존과
            # 완전히 동일(커널 블록 없음). >0이면 시나리오별 scen_kernel_gates(N_HI와 별개
            # 폭 n_kernel_hi)가 추가로 생기고, cap_head 입력에 그 블록이 덧붙는다.
        shared_hi_mask: Optional[torch.Tensor] = None,  # Phase 1(v4): bool (N_HI,) —
            # interaction.py 산출물 기반. True인 HI는 시나리오 무관 단일
            # shared_gate로, False인 HI는 기존처럼 시나리오별 scen_gates로 라우팅한다.
            # None(기본)이면 완전히 비활성 — 기존과 100% 동일 동작(전부 scen_gates).
            # scen_group_ids와 동시 사용 가능: shared_hi_mask가 있으면 scen_gate_width가
            # specific 폭으로 좁아지고, scen_group_ids[s]도 그 좁은 폭(len(specific_idx))
            # 기준 로컬 인덱스여야 한다.
        kernel_hi_counts: Optional[list[int]] = None,  # 2026-09-18(v4 로직 수정, 요구사항1을
            # "데이터에서 0으로 죽이기"가 아니라 게이트 구조 자체로 강제): 길이 n_scenarios,
            # 시나리오별 실제 own 커널 HI 개수(K_s). 주어지면 scen_kernel_gates[s]의 폭이
            # n_kernel_hi(전체 K, 모든 시나리오 공통) 대신 K_s로 좁아진다 — 그 시나리오
            # 게이트에는 애초에 다른 시나리오 커널을 위한 슬롯 자체가 없다(이전엔 슬롯은
            # 있되 입력이 상수라 게이트가 '고를 수는 있지만 의미 없는' 상태였음 — 실측
            # 결과 실제로 다수 선택되는 게 확인돼 이 방식으로 교체). cap_head 입력 폭은
            # max(kernel_hi_counts)로 고정하고(배치 텐서는 폭이 균일해야 하므로), 각
            # 시나리오는 자기 폭 K_s만큼만 앞쪽에 채우고 나머지는 0-패딩한다(다른 시나리오
            # 폭이 더 넓어서 생기는 여유 슬롯일 뿐 — 이전의 "다른 시나리오 것을 빌려옴"과는
            # 다름, 그냥 존재하지 않는 슬롯의 0-채움).
            # None(기본)이면 기존과 100% 동일(n_kernel_hi 균일 폭).
        kernel_hi_costs: Optional[dict[int, list[float]]] = None,  # 2026-09-18(L0 비용
            # 가중치): {scenario_idx: [비용, ...]} — 길이는 kernel_hi_counts[s]와 동일해야
            # 한다(로컬 순서도 동일해야 함, kernel.py가 저장한 f["cost"]
            # = 그 커널을 만든 멤버 raw HI들의 카테고리 비용(stat/diff/lfp/morph) 평균).
            # scr_loss.py의 커널 L0 페널티가 gate_prob() 합을 균일 비용(1.0) 대신 이
            # 가중치로 곱해서 합산하는 데 쓴다 — raw HI가 cost_vec(카테고리별)로 하는 것과
            # 동일한 취지. kernel_hi_counts 없이는 의미가 없다(assert). None(기본)이면
            # 커널 L0 페널티가 기존처럼 균일 비용 1.0을 쓴다(100% 하위호환).
        redundancy_mask: Optional[torch.Tensor] = None,  # 2026-09-18(v4 로직 수정, 요구사항2를
            # raw HI에도 게이트 구조로 강제): bool (n_scenarios, N_HI) — build_kernel_group_
            # features.py의 3차 결합(raw+kernel) 다중공선성 배제 결과(*_combined_redundancy.json)
            # 중 raw 쪽. True=이 시나리오에서 이 raw HI 허용, False=배제. 커널 HI는 K_s로 게이트
            # 자체를 좁혀서 슬롯을 아예 없앴지만, raw HI는 64개 카탈로그를 모든 시나리오가
            # 공유하는 구조(다른 여러 스크립트가 이 가정에 의존)라 폭을 줄이는 대신, 학습된
            # scen_gates 출력(masked/z 둘 다)에 이 마스크를 곱해 False인 자리는 log_alpha가
            # 뭐라고 하든 항상 0으로 강제한다 — "고를 수는 있지만 기여는 0"이 아니라 "고른
            # 결과 자체가 무조건 0"이라 커널 쪽과 동일한 강도의 보장이 된다.
            # 2026-09-21: 예전엔 입력 레벨에서도 nan_mask를 0으로 이중 강제했는데
            # (train.py의 _apply_combined_redundancy_raw, 이제 삭제됨), 그
            # nan_mask가 분류기 입력에도 공유돼 분류기 정확도가 붕괴하는 버그였다
            # — 이 게이트 레벨 마스크 하나만으로 scen_x 쪽 정확성은 이미 충분히 보장되므로
            # 입력 레벨 이중 마스킹은 제거했다. None(기본)이면 기존과 100% 동일.
        n_gate_groups: Optional[int] = None,  # 2026-10-10: 리팩토링 전 phase1_trainer_v2.py의
            # --warmstart-branch-epoch 커리큘럼을 복원 — scen_gates의 실제 게이트 뱅크
            # 크기를 n_scenarios 대신 이 값으로 줄이고, 모든 시나리오를 그 뱅크로
            # 라우팅한다(_gate_group_map, _gate_group_assignment()). "공유 게이트로 먼저
            # 학습 후 branch_scen_gates()로 n_scenarios개로 분기"하는 웜스타트 커리큘럼
            # 전용(8_train/train.py의 ACTIVE_WARMSTART_BRANCH_EPOCH).
            #   1: 전체 시나리오가 단일 공유 게이트 1개
            #   2: 방향(충전/방전)별로 공유 게이트 2개(2026-10-10 추가 — 각 방향 안의
            #      시나리오 3개가 그 방향 게이트 하나를 공유, spec.charge_scenario_ids/
            #      discharge_scenario_ids 기준)
            # shared_hi_mask(v4, interaction.py)/kernel_hi_counts(kernel.py)와 **함께 쓸
            # 수 있다**(2026-10-10부터) — 이 축소는 raw HI의 "시나리오 전용(specific)"
            # 몫에만 적용되고, shared_gate(v4, HI 축 공유)와 scen_kernel_gates
            # (항상 시나리오별 n_scenarios 폭 고정, 커널 HI는 시나리오
            # 마다 식별 자체가 달라 "공유"가 의미 없음)는 이 축소와 무관하게 그대로
            # 동작한다. scen_group_ids(시너지 그룹 계층 게이팅)와는 아직 동시 사용 불가
            # (branch_scen_gates()가 일반 HardConcreteGate를 가정 — 현재 파이프라인은
            # scen_group_ids를 애초에 안 씀). None(기본)이면 기존과 100% 동일.
    ):
        super().__init__()
        check_model_cfg(model_cfg)   # 옛 분류기 키: noscen 의미면 통과, 아니면 레거시 오류
        self.d_head = d_head

        # Resolve spec (stored as plain Python attr; save separately as JSON)
        if spec is None:
            spec = spec_from_qfrac()
        self.spec = spec
        self.n_scenarios = spec.n_scenarios
        self.n_classes   = spec.n_classes

        # n_gate_groups(웜스타트 전용, §위 docstring) — scen_gates 뱅크 크기를 줄이고
        # 전체/방향별로 라우팅한다. kernel 게이트는 이 축소와 **무관하게** 항상
        # n_scenarios 폭을 쓴다(커널 HI는 시나리오마다 식별 자체가 달라 "공유" 개념이
        # 성립하지 않음 — 그래서 _gate_bank_size를 별도 변수로 분리해서 하나를
        # 줄여도 다른 쪽까지 조용히 줄어들지 않게 한다).
        self.n_gate_groups = n_gate_groups
        if n_gate_groups is not None:
            assert n_gate_groups in (1, 2), f"n_gate_groups는 1 또는 2만 지원합니다(받은 값: {n_gate_groups})."
            assert not scen_group_ids, "n_gate_groups(웜스타트)는 scen_group_ids(시너지 그룹)와 동시 사용 불가합니다."
            group_of = self._gate_group_assignment(n_gate_groups, spec)
            self.register_buffer("_gate_group_map",
                                  torch.tensor(group_of, dtype=torch.long), persistent=False)
            _scen_gate_bank_size = n_gate_groups
        else:
            self._gate_group_map = None
            _scen_gate_bank_size = self.n_scenarios

        _gate_bank_size = self.n_scenarios

        if redundancy_mask is not None:
            assert redundancy_mask.shape == (self.n_scenarios, N_HI), (
                f"redundancy_mask shape {tuple(redundancy_mask.shape)}가 "
                f"(n_scenarios={self.n_scenarios}, N_HI={N_HI})와 다릅니다."
            )
            self.register_buffer("redundancy_mask", redundancy_mask.float(), persistent=False)
        else:
            self.redundancy_mask = None

        # 방향(충전/방전)별 게이트 하나씩(noscen spec은 시나리오 2개 = chg, dis라 scen_gates가 곧
        # 방향 게이트). 회귀 입력은 scen_x(방향 게이트 통과) 하나.
        mc = model_cfg or {}
        bad = []
        if not (self.n_scenarios == 2 and spec.n_classes == 1
                and len(spec.charge_scenario_ids) == 1 and len(spec.discharge_scenario_ids) == 1):
            bad.append(f"noscen spec(시나리오 2개·클래스 1개)이 아님(n_scenarios={self.n_scenarios})")
        if mc.get("scen_head_embed", False):
            bad.append("scen_head_embed와 함께 쓸 수 없음")
        if shared_hi_mask is not None:
            bad.append("공유 게이트(interaction json) 없이 써야 함 — ACTIVE_INTERACTION_JSON=\"\"")
        if n_gate_groups is not None:
            bad.append("웜스타트(n_gate_groups)와 함께 쓸 수 없음")
        if bad:
            raise ValueError("SCRModel(방향 게이트): " + "; ".join(bad))
        self._build_scen_gates(scen_masks, scen_group_ids, shared_hi_mask, _scen_gate_bank_size)
        self._build_kernel_gates(n_kernel_hi, kernel_hi_counts, kernel_hi_costs, _gate_bank_size)

        # Capacity head — input: scen_x (N_HI) [|| kernel_x (n_kernel_hi)] || direction (1)
        # || cap_init (1) [|| q_ref (1)]. model_cfg["regression_model"]에 따라
        # mlp/transformer/i_transformer/resnet_tab.
        # soc_ref_to_regression(ACTIVE_SOC_REF_TO_REGRESSION, 2026-10-20): q_frac의 분모로
        # 쓰인 참조용량(q_ref, z-scored)을 cap_head 입력에 스칼라 1칸 추가 — "회귀기가
        # SOC 참조값을 직접 보면 어떻게 되는가"를 재는 실험용 토글(docs/validation/logics.md
        # §7 연장 논의). True면 forward()에서 feat_parts에 batch["q_ref"]를 덧붙인다.
        self.soc_ref_to_regression = bool((model_cfg or {}).get("soc_ref_to_regression", False))
        # scen_head_embed(2026-12-02): 회귀 헤드의 raw HI 투영을 시나리오별로(cap_heads.TransformerHead
        # scen_embeds). 게이트 서브셋과 투영 가중치를 함께 시나리오별로 만든다. 끄면 기존과 같다.
        self.scen_head_embed = bool((model_cfg or {}).get("scen_head_embed", False))
        self.cap_head = build_cap_head(model_cfg or {}, d_head=d_head, dropout=dropout,
                                        n_kernel_hi=self.n_kernel_hi,
                                        n_scenarios=self.n_scenarios if self.scen_head_embed else 0)
        # HL-Gauss(2026-11-07, model_cfg reg_loss="hl_gauss"): cap_head가 [hl_min, hl_max]를
        # hl_n_bins칸으로 나눈 칸별 logit을 내고, cap_pred는 softmax 기댓값(칸 중심 가중평균).
        # 칸 경계는 config.yaml 값에서 결정적으로 다시 만들어지므로 state_dict에 넣지 않는다.
        self.hl_gauss = (model_cfg or {}).get("reg_loss", "mse") == "hl_gauss"
        if self.hl_gauss:
            edges = torch.linspace(float(model_cfg["hl_min"]), float(model_cfg["hl_max"]),
                                   int(model_cfg["hl_n_bins"]) + 1)
            self.register_buffer("hl_edges", edges, persistent=False)
            self.register_buffer("hl_centers", (edges[:-1] + edges[1:]) / 2, persistent=False)

    def _build_scen_gates(
        self, scen_masks: Optional[torch.Tensor], scen_group_ids: Optional[dict[int, list[int]]],
        shared_hi_mask: Optional[torch.Tensor], gate_bank_size: int,
    ) -> None:
        """Stage B — per-scenario gates (n_scenarios × N_HI), 단 shared_hi_mask가 있으면
        그 HI들은 이 폭에서 빠지고 shared_gate가 대신 담당한다(v4)."""
        self.shared_gate = None
        if shared_hi_mask is not None:
            shared_hi_mask = shared_hi_mask.bool()
            shared_idx = torch.nonzero(shared_hi_mask, as_tuple=False).flatten()
            specific_idx = torch.nonzero(~shared_hi_mask, as_tuple=False).flatten()
            self.register_buffer("_shared_idx", shared_idx)
            self.register_buffer("_specific_idx", specific_idx)
            if len(shared_idx) > 0:
                self.shared_gate = HardConcreteGate(len(shared_idx))
            scen_gate_width = len(specific_idx)
        else:
            scen_gate_width = N_HI

        if scen_masks is None:
            scen_group_ids = scen_group_ids or {}
            self.scen_gates = nn.ModuleList([
                GroupedHardConcreteGate(scen_gate_width, scen_group_ids[s]) if s in scen_group_ids
                    else HardConcreteGate(scen_gate_width)
                    for s in range(gate_bank_size)
                ])
            self._fixed_scen = False
        else:
            self.register_buffer("_scen_masks_buf", scen_masks.float())
            self.scen_gates = None
            self._fixed_scen = True

    def _build_kernel_gates(
        self, n_kernel_hi: int, kernel_hi_counts: Optional[list[int]],
        kernel_hi_costs: Optional[dict[int, list[float]]], gate_bank_size: int,
    ) -> None:
        """Stage B' — 커널 융합 HI 블록(선택) — raw HI(scen_gates)를 대체하지 않고 별도
        폭(n_kernel_hi)의 독립 게이트로 "추가"한다. kernel.py가 그룹당 1개씩 만든 RBF
        커널 특징을 소비하는 용도. n_kernel_hi=0이면 완전히 비활성(기존과 동일 동작).
        kernel_hi_costs가 주어지면 scr_loss.py의 커널 L0 페널티 비용 가중치로 쓸
        self.kernel_hi_costs를 검증 후 채운다."""
        if kernel_hi_counts is not None:
            assert len(kernel_hi_counts) == self.n_scenarios, (
                f"kernel_hi_counts 길이({len(kernel_hi_counts)})가 n_scenarios"
                f"({self.n_scenarios})와 다릅니다."
            )
            self.kernel_hi_counts = list(kernel_hi_counts)
            self.n_kernel_hi = max(kernel_hi_counts) if kernel_hi_counts else 0
            # K_s=0(그 시나리오가 own 커널을 하나도 못 만든 경우, 드묾)인 시나리오도
            # None 대신 폭 1의 더미 게이트로 만든다 — 어차피 그 슬롯은 항상 0-패딩만
            # 받으므로 ModuleList/저장/포화도 집계 코드에서 None 분기를 따로 둘 필요가 없다.
            self.scen_kernel_gates = nn.ModuleList(
                [HardConcreteGate(max(k, 1)) for k in kernel_hi_counts]
            )
        else:
            self.kernel_hi_counts = None
            self.n_kernel_hi = n_kernel_hi
            if n_kernel_hi > 0:
                self.scen_kernel_gates = nn.ModuleList(
                    [HardConcreteGate(n_kernel_hi) for _ in range(gate_bank_size)]
                )
            else:
                self.scen_kernel_gates = None

        if kernel_hi_costs is not None:
            assert self.kernel_hi_counts is not None, (
                "kernel_hi_costs는 kernel_hi_counts가 주어졌을 때만 의미가 있습니다."
            )
            costs_list: list[list[float]] = []
            for s in range(self.n_scenarios):
                k_s = self.kernel_hi_counts[s]
                c = list(kernel_hi_costs.get(s, []))
                if k_s == 0:
                    c = [1.0]  # 더미 폭-1 게이트(K_s=0) — 항상 0-패딩만 받으므로 값 무관
                assert len(c) == max(k_s, 1), (
                    f"kernel_hi_costs[{s}] 길이({len(c)})가 kernel_hi_counts[{s}]"
                    f"({max(k_s, 1)})와 다릅니다."
                )
                costs_list.append(c)
            self.kernel_hi_costs = costs_list
        else:
            self.kernel_hi_costs = None

    # ------------------------------------------------------------------
    # Gate helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _apply_gate_list(
        gates, x: torch.Tensor, scen_idx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """시나리오별 게이트 컬렉션(scen_gates 또는 scen_kernel_gates) 공통 라우팅 로직.
        각 세그먼트를 자기 시나리오(scen_idx)에 해당하는 gates[s]로만 통과시킨다.
        x: (B, width) — width는 게이트 종류에 따라 다름(raw HI면 N_HI, 커널 HI면 n_kernel_hi).
        gates: nn.ModuleList(독립 HardConcreteGate/GroupedHardConcreteGate).
        Returns (masked_x, z): 둘 다 x와 같은 shape."""
        masked = torch.zeros_like(x)
        z_out  = torch.zeros_like(x)
        for s, gate in enumerate(gates):
            sel = (scen_idx == s)
            if sel.any():
                mx, zz = gate(x[sel])
                masked[sel] = mx
                z_out[sel]  = zz
        return masked, z_out

    def _apply_scen_gate(
        self, x: torch.Tensor, scen_idx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """raw HI(scen_gates, 폭 N_HI) 전용. Phase2는 고정 마스크(scen_masks)를 쓸 수 있어
        그 경우만 별도 분기 — 학습 가능한 게이트일 때는 _apply_gate_list로 위임.

        shared_gate가 있으면(v4) N_HI 폭을 shared_idx/specific_idx로 쪼개서, shared 부분은
        시나리오 무관 단일 shared_gate로(scen_idx 라우팅 없음 — 전체 배치에 동일 적용),
        specific 부분만 기존처럼 scen_gates[s]로 라우팅한 뒤 원래 컬럼 위치로 재조립한다.
        재조립하므로 반환 shape/컬럼 순서는 shared_gate 유무와 무관하게 항상 (B,N_HI) 그대로라
        cap_head 등 하위 코드는 변경이 필요 없다.

        redundancy_mask(2026-09-18, 요구사항2를 raw HI에도 게이트 구조로 강제)가 있으면,
        위 세 분기 중 무엇을 타든 상관없이 마지막에 한 번만 적용한다. False인 자리는
        masked/z_out 둘 다 무조건 0이 된다 — log_alpha가 뭐라고 하든 "고른 결과 자체가
        0"이라 커널 쪽(kernel_hi_counts로 슬롯을 아예 없앤 것)과 동일한 강도의 보장이다.

        2026-10-10: n_gate_groups(웜스타트 커리큘럼)가 설정돼 있으면, 아래 분기를 타기
        전에 scen_idx를 먼저 그룹 인덱스로 치환한다(_gate_group_map, 지금은 전부 0 —
        전체 시나리오가 scen_gates[0] 하나로). redundancy_mask는 **원본** scen_idx로
        인덱싱해야 하므로 치환 전 값을 별도로 들고 있는다(지금은 n_gate_groups와
        redundancy_mask를 함께 쓰는 조합을 쓰지 않지만, 나중에 섞어도 안전하도록)."""
        orig_scen_idx = scen_idx
        if self._gate_group_map is not None:
            scen_idx = self._gate_group_map[scen_idx]
        if self.shared_gate is not None:
            masked = torch.zeros_like(x)
            z_out = torch.zeros_like(x)
            x_shared = x[:, self._shared_idx]
            m_shared, z_shared = self.shared_gate(x_shared)
            masked[:, self._shared_idx] = m_shared
            z_out[:, self._shared_idx] = z_shared
            if len(self._specific_idx) > 0:
                x_specific = x[:, self._specific_idx]
                m_specific, z_specific = self._apply_gate_list(self.scen_gates, x_specific, scen_idx)
                masked[:, self._specific_idx] = m_specific
                z_out[:, self._specific_idx] = z_specific
        elif self._fixed_scen:
            masked = torch.zeros_like(x)
            z_out  = torch.zeros_like(x)
            for s in range(self.n_scenarios):
                sel = (scen_idx == s)
                if sel.any():
                    m = self._scen_masks_buf[s]
                    n_sel = int(sel.sum().item())
                    masked[sel] = x[sel] * m
                    z_out[sel]  = m.unsqueeze(0).expand(n_sel, -1)
        else:
            masked, z_out = self._apply_gate_list(self.scen_gates, x, scen_idx)

        if self.redundancy_mask is not None:
            row_mask = self.redundancy_mask[orig_scen_idx]  # (B, N_HI) — 원본(그룹 치환 전) 기준
            masked = masked * row_mask
            z_out = z_out * row_mask
        return masked, z_out

    def _apply_scen_kernel_gate(
        self, x: torch.Tensor, scen_idx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """커널 융합 HI(scen_kernel_gates) 전용 — 고정 마스크 개념이 아직 없으므로
        (Phase1 전용) 항상 학습 가능한 게이트를 적용한다.

        kernel_hi_counts가 없으면(기존 동작) 모든 시나리오 게이트가 동일 폭 n_kernel_hi라
        _apply_gate_list로 바로 위임한다. kernel_hi_counts가 있으면(2026-09-18, 요구사항1을
        게이트 구조로 강제) 시나리오마다 게이트 폭이 K_s로 다르므로, x(폭 max_k=n_kernel_hi,
        각 행은 자기 시나리오 own 슬롯 [0:K_s)만 실값이고 나머지는 train.py가
        이미 0-패딩해둔 상태)를 시나리오별로 [0:K_s) 구간만 잘라 그 폭의 게이트에 넣고,
        결과를 다시 max_k 폭으로 되돌린다(뒤쪽은 항상 0)."""
        if self.kernel_hi_counts is None:
            return self._apply_gate_list(self.scen_kernel_gates, x, scen_idx)

        masked = torch.zeros_like(x)
        z_out = torch.zeros_like(x)
        for s, gate in enumerate(self.scen_kernel_gates):
            sel = (scen_idx == s)
            if not sel.any():
                continue
            k_s = self.kernel_hi_counts[s]
            if k_s == 0:
                continue  # 이 시나리오는 own 커널이 0개 -- 더미 게이트(폭1)엔 애초에 실값이 없음
            mx, zz = gate(x[sel][:, :k_s])
            masked[sel, :k_s] = mx
            z_out[sel, :k_s] = zz
        return masked, z_out

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        batch keys: x_hi (B,N_HI), nan_mask (B,N_HI), direction (B,),
                    scen_idx (B,), cap_init (B,) [, q_ref (B,), x_kernel (B,n_kernel_hi)]

        Returns:
          cap_pred : (B,)      SOH ratio prediction
          scen_z   : (B,N_HI)  direction gate activation values
          (cap_logits, kernel_z — 해당 기능이 켜졌을 때만)
        """
        x         = batch["x_hi"]                           # (B, N_HI)
        nan_mask  = batch["nan_mask"]                       # (B, N_HI)
        direction = batch["direction"]                      # (B,)
        scen_idx   = batch["scen_idx"]                        # (B,)

        x = x * nan_mask  # NaN positions → 0

        # 방향 게이트 (MSE gradient only)
        scen_x, scen_z = self._apply_scen_gate(x, scen_idx) # (B, N_HI)

        # Capacity head: scen_x [+ 커널 융합 HI] + direction + cap_init [+ q_ref]
        feat_parts = [scen_x]
        if self.scen_kernel_gates is not None:
            x_kernel = batch["x_kernel"]                     # (B, n_kernel_hi), 이미 정규화됨
            kernel_x, kernel_z = self._apply_scen_kernel_gate(x_kernel, scen_idx)
            feat_parts.append(kernel_x)
        else:
            kernel_z = None
        feat_parts += [direction.unsqueeze(1), batch["cap_init"].unsqueeze(1)]
        if self.soc_ref_to_regression:
            feat_parts.append(batch["q_ref"].unsqueeze(1))
        feat = torch.cat(feat_parts, dim=1)
        cap_logits = None
        head_args = (feat, scen_idx) if self.scen_head_embed else (feat,)
        if self.hl_gauss:
            cap_logits = self.cap_head(*head_args)           # (B, hl_n_bins)
            cap_pred = torch.softmax(cap_logits, dim=1) @ self.hl_centers   # (B,) 기댓값
        else:
            cap_pred = self.cap_head(*head_args)             # (B,)

        out = {"cap_pred": cap_pred, "scen_z": scen_z}
        if cap_logits is not None:
            out["cap_logits"] = cap_logits
        if kernel_z is not None:
            out["kernel_z"] = kernel_z
        return out

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        self.eval()
        return self.forward(batch)

    @staticmethod
    def _gate_group_assignment(n_gate_groups: int, spec) -> list[int]:
        """n_gate_groups=1(전체 공유)/2(방향별 공유)에서 시나리오 s가 어느 게이트
        뱅크 인덱스로 라우팅되는지 반환(길이 n_scenarios). __init__(그룹 맵 구성)과
        branch_scen_gates(분기 시 어느 공유 게이트에서 복제할지)가 같은 로직을
        쓰려고 분리(2026-10-10) — 방향 소속은 spec.charge_scenario_ids/
        discharge_scenario_ids 기준(이 파일 다른 곳(_n_dir_scenarios 등)과 동일 소스)."""
        if n_gate_groups == 1:
            return [0] * spec.n_scenarios
        charge_ids = set(spec.charge_scenario_ids)
        return [0 if s in charge_ids else 1 for s in range(spec.n_scenarios)]

    def branch_scen_gates(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """2026-10-10 복원(리팩토링 전 phase1_trainer_v2.py `--warmstart-branch-epoch` T
        전용, git b5ae262) + 같은 날 방향별 공유(n_gate_groups=2)로 일반화: n_gate_groups
        개(1 또는 2)의 공유 scen_gates를 n_scenarios개의 독립 HardConcreteGate로
        복제해 분기한다. 각 새 게이트의 log_alpha는 **자기가 속한 그룹의** 공유
        게이트(_gate_group_assignment로 판정)의 log_alpha를 detach().clone()해
        초기화하고(그 시점 이후로는 완전히 독립적으로, 자기 시나리오 데이터만으로
        학습됨), 호출 이후 이 모델은 n_gate_groups=None인 평범한 n_scenarios-게이트
        SCRModel과 동일하게 동작한다. shared_gate(v4 HI축 공유)/scen_kernel_gates는
        이 메서드가 건드리지 않는다(애초에 n_gate_groups 축소와
        무관하게 항상 자기 폭대로 동작 — §__init__ n_gate_groups docstring 참고).

        Returns (old_params, new_params) — 호출자(train.py)가 옵티마이저 상태를 old는
        제거(모멘텀 폐기)하고 new는 새로 추가(모멘텀 0부터 재시작)하는 데 쓴다."""
        assert self.n_gate_groups in (1, 2), (
            "branch_scen_gates()는 n_gate_groups=1 또는 2로 만든 모델에서만 호출할 수 "
            f"있습니다(현재 n_gate_groups={self.n_gate_groups})."
        )
        group_of = self._gate_group_assignment(self.n_gate_groups, self.spec)
        old_gates = list(self.scen_gates)  # 길이 n_gate_groups
        old_params = [p for g in old_gates for p in g.parameters()]
        width = old_gates[0].log_alpha.numel()
        device = old_gates[0].log_alpha.device

        new_gates = nn.ModuleList([HardConcreteGate(width) for _ in range(self.n_scenarios)]).to(device)
        with torch.no_grad():
            for s, g in enumerate(new_gates):
                g.log_alpha.copy_(old_gates[group_of[s]].log_alpha)

        self.scen_gates = new_gates
        self.n_gate_groups = None
        self._gate_group_map = None
        new_params = list(self.scen_gates.parameters())
        return old_params, new_params

    @torch.no_grad()
    def get_selected_scen_his(self) -> dict[int, list[int]]:
        """Returns {scen_idx: [active_hi_indices]}."""
        if self._fixed_scen:
            return {
                s: self._scen_masks_buf[s].nonzero(as_tuple=False).squeeze(1).tolist()
                for s in range(self.n_scenarios)
            }
        return {s: gate.active_indices() for s, gate in enumerate(self.scen_gates)}

    @torch.no_grad()
    def regression_effective_masks(self) -> torch.Tensor:
        """(n_scenarios, N_HI) 0/1 — 평가 모드에서 시나리오(방향)별로 회귀 입력에 실제 값이 들어가는 raw HI.
        forward()와 같은 게이트 함수를 그대로 써서 shared_gate·redundancy mask·warmstart 그룹 매핑을
        모두 반영한다."""
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        n = self.n_scenarios
        x = torch.ones(n, N_HI, device=device)
        scen_idx = torch.arange(n, device=device)
        _, z = self._apply_scen_gate(x, scen_idx)
        self.train(was_training)
        return z
