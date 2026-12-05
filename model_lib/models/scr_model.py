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

from common.scenario import noscen_spec
from utils.hi_schema import N_HI
from models.cap_heads import build_cap_head
from models.hard_concrete import HardConcreteGate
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
        spec=None,   # ScenarioSpec | None  (None → noscen_spec(), 방향 2개)
    ):
        super().__init__()
        check_model_cfg(model_cfg)   # 옛 분류기 키: noscen 의미면 통과, 아니면 레거시 오류
        self.d_head = d_head

        # Resolve spec (stored as plain Python attr; save separately as JSON)
        if spec is None:
            spec = noscen_spec()
        self.spec = spec
        self.n_scenarios = spec.n_scenarios
        self.n_classes   = spec.n_classes

        # 방향(충전/방전)별 게이트 하나씩(noscen spec은 시나리오 2개 = chg, dis라 scen_gates가 곧
        # 방향 게이트). 회귀 입력은 scen_x(방향 게이트 통과) 하나.
        bad = []
        if not (self.n_scenarios == 2 and spec.n_classes == 1
                and len(spec.charge_scenario_ids) == 1 and len(spec.discharge_scenario_ids) == 1):
            bad.append(f"noscen spec(시나리오 2개·클래스 1개)이 아님(n_scenarios={self.n_scenarios})")
        if bad:
            raise ValueError("SCRModel(방향 게이트): " + "; ".join(bad))
        self._build_scen_gates(scen_masks)

        # Capacity head — input: scen_x (N_HI) || direction (1)
        # || cap_init (1) [|| q_ref (1)]. model_cfg["regression_model"]에 따라
        # mlp/transformer/i_transformer/resnet_tab.
        # soc_ref_to_regression(ACTIVE_SOC_REF_TO_REGRESSION, 2026-10-20): q_frac의 분모로
        # 쓰인 참조용량(q_ref, z-scored)을 cap_head 입력에 스칼라 1칸 추가 — "회귀기가
        # SOC 참조값을 직접 보면 어떻게 되는가"를 재는 실험용 토글(docs/validation/logics.md
        # §7 연장 논의). True면 forward()에서 feat_parts에 batch["q_ref"]를 덧붙인다.
        self.soc_ref_to_regression = bool((model_cfg or {}).get("soc_ref_to_regression", False))
        self.cap_head = build_cap_head(model_cfg or {}, d_head=d_head, dropout=dropout)
        # HL-Gauss(2026-11-07, model_cfg reg_loss="hl_gauss"): cap_head가 [hl_min, hl_max]를
        # hl_n_bins칸으로 나눈 칸별 logit을 내고, cap_pred는 softmax 기댓값(칸 중심 가중평균).
        # 칸 경계는 config.yaml 값에서 결정적으로 다시 만들어지므로 state_dict에 넣지 않는다.
        self.hl_gauss = (model_cfg or {}).get("reg_loss", "mse") == "hl_gauss"
        if self.hl_gauss:
            edges = torch.linspace(float(model_cfg["hl_min"]), float(model_cfg["hl_max"]),
                                   int(model_cfg["hl_n_bins"]) + 1)
            self.register_buffer("hl_edges", edges, persistent=False)
            self.register_buffer("hl_centers", (edges[:-1] + edges[1:]) / 2, persistent=False)

    def _build_scen_gates(self, scen_masks: Optional[torch.Tensor]) -> None:
        """Stage B — 방향(시나리오)별 게이트 (n_scenarios × N_HI)."""
        if scen_masks is None:
            self.scen_gates = nn.ModuleList([
                HardConcreteGate(N_HI) for s in range(self.n_scenarios)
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
        x: (B, N_HI).
        gates: nn.ModuleList(독립 HardConcreteGate).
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
        그 경우만 별도 분기 — 학습 가능한 게이트일 때는 _apply_gate_list로 위임."""
        if self._fixed_scen:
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
        if self.hl_gauss:
            cap_logits = self.cap_head(feat)                 # (B, hl_n_bins)
            cap_pred = torch.softmax(cap_logits, dim=1) @ self.hl_centers   # (B,) 기댓값
        else:
            cap_pred = self.cap_head(feat)                   # (B,)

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
        forward()와 같은 게이트 함수를 그대로 쓴다."""
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        n = self.n_scenarios
        x = torch.ones(n, N_HI, device=device)
        scen_idx = torch.arange(n, device=device)
        _, z = self._apply_scen_gate(x, scen_idx)
        self.train(was_training)
        return z
