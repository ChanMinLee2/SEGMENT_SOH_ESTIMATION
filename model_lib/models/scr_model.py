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
        shared_hi_mask: Optional[torch.Tensor] = None,  # Phase 1(v4): bool (N_HI,) —
            # interaction.py 산출물 기반. True인 HI는 시나리오 무관 단일
            # shared_gate로, False인 HI는 기존처럼 시나리오별 scen_gates로 라우팅한다.
            # None(기본)이면 완전히 비활성 — 기존과 100% 동일 동작(전부 scen_gates).
            # scen_group_ids와 동시 사용 가능: shared_hi_mask가 있으면 scen_gate_width가
            # specific 폭으로 좁아지고, scen_group_ids[s]도 그 좁은 폭(len(specific_idx))
            # 기준 로컬 인덱스여야 한다.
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
            # shared_hi_mask(v4, interaction.py)와 함께 쓸 수 있다 — 이 축소는 raw HI의
            # "시나리오 전용(specific)" 몫에만 적용된다.
            # scen_group_ids(시너지 그룹 계층 게이팅)와는 아직 동시 사용 불가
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
        # 전체/방향별로 라우팅한다.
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

        # Capacity head — input: scen_x (N_HI) || direction (1)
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

    # ------------------------------------------------------------------
    # Gate helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _apply_gate_list(
        gates, x: torch.Tensor, scen_idx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """시나리오별 게이트 컬렉션(scen_gates) 공통 라우팅 로직.
        각 세그먼트를 자기 시나리오(scen_idx)에 해당하는 gates[s]로만 통과시킨다.
        x: (B, width) — width는 게이트 폭(raw HI면 N_HI, 공유 게이트가 있으면 specific 폭).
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

        2026-10-10: n_gate_groups(웜스타트 커리큘럼)가 설정돼 있으면, 아래 분기를 타기
        전에 scen_idx를 먼저 그룹 인덱스로 치환한다(_gate_group_map)."""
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
        return masked, z_out

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        batch keys: x_hi (B,N_HI), nan_mask (B,N_HI), direction (B,),
                    scen_idx (B,), cap_init (B,) [, q_ref (B,)]

        Returns:
          cap_pred : (B,)      SOH ratio prediction
          scen_z   : (B,N_HI)  direction gate activation values
          (cap_logits — hl_gauss일 때만)
        """
        x         = batch["x_hi"]                           # (B, N_HI)
        nan_mask  = batch["nan_mask"]                       # (B, N_HI)
        direction = batch["direction"]                      # (B,)
        scen_idx   = batch["scen_idx"]                        # (B,)

        x = x * nan_mask  # NaN positions → 0

        # 방향 게이트 (MSE gradient only)
        scen_x, scen_z = self._apply_scen_gate(x, scen_idx) # (B, N_HI)

        # Capacity head: scen_x + direction + cap_init [+ q_ref]
        feat_parts = [scen_x, direction.unsqueeze(1), batch["cap_init"].unsqueeze(1)]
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
        SCRModel과 동일하게 동작한다. shared_gate(v4 HI축 공유)는 이 메서드가 건드리지 않는다.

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
        forward()와 같은 게이트 함수를 그대로 써서 shared_gate·warmstart 그룹 매핑을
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
