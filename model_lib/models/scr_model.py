"""SCR 모델. 방향(충전/방전) 게이트와 용량 회귀 헤드로 SOH를 추정한다.

흐름:
  1. 방향 게이트: 방향마다 HardConcreteGate 하나가 HI N_HI개 중 회귀에 쓸 것을 고른다.
  2. 회귀 헤드: [게이트를 통과한 HI || direction || cap_init] → SOH 비율.

`scen_gates`, `scen_idx`, `n_scenarios`는 체크포인트·저장 형식에 맞춰 남긴 옛 이름이다.
지금은 시나리오가 방향 2개뿐이다(0=충전 chg, 1=방전 dis).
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

# 저장소 루트.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class SCRModel(nn.Module):
    """방향 게이트 2개와 회귀 헤드 하나로 이루어진 SOH 추정 모델.

    Args:
        d_head: 회귀 헤드의 은닉 차원.
        dropout: 회귀 헤드의 dropout 비율.
        model_cfg: 설정의 model 섹션. regression_model 등 헤드 선택에 쓴다.
        spec: ScenarioSpec. None이면 noscen_spec()(방향 2개)을 쓴다.

    Raises:
        ValueError: spec이 방향 2개·클래스 1개 구조가 아닐 때.
        LegacyRunError: model_cfg에 지금 코드로 재현할 수 없는 옛 설정이 있을 때.
    """

    def __init__(
        self,
        d_head: int = 128,
        dropout: float = 0.1,
        model_cfg: Optional[dict] = None,
        spec=None,
    ):
        super().__init__()
        check_model_cfg(model_cfg)   # 옛 run 설정 키를 검사한다(utils/legacy_config.py)
        self.d_head = d_head

        # spec은 일반 속성으로 들고 있는다. state_dict에는 들어가지 않는다.
        if spec is None:
            spec = noscen_spec()
        self.spec = spec
        self.n_scenarios = spec.n_scenarios
        self.n_classes   = spec.n_classes

        # 방향마다 게이트가 하나씩이므로 충전 1개·방전 1개 구조의 spec만 받는다.
        bad = []
        if not (self.n_scenarios == 2 and spec.n_classes == 1
                and len(spec.charge_scenario_ids) == 1 and len(spec.discharge_scenario_ids) == 1):
            bad.append(f"noscen spec(시나리오 2개·클래스 1개)이 아님(n_scenarios={self.n_scenarios})")
        if bad:
            raise ValueError("SCRModel(방향 게이트): " + "; ".join(bad))
        self._build_scen_gates()

        # 회귀 헤드 입력: 게이트를 통과한 HI(N_HI) || direction(1) || cap_init(1).
        # 헤드 종류는 model_cfg["regression_model"]로 고른다.
        self.cap_head = build_cap_head(model_cfg or {}, d_head=d_head, dropout=dropout)

    def _build_scen_gates(self) -> None:
        """방향마다 HI N_HI개짜리 게이트를 하나씩 만든다."""
        self.scen_gates = nn.ModuleList([
            HardConcreteGate(N_HI) for s in range(self.n_scenarios)
        ])

    # ------------------------------------------------------------------
    # Gate helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _apply_gate_list(
        gates, x: torch.Tensor, scen_idx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """각 세그먼트를 자기 방향(scen_idx)의 게이트 gates[s]로만 통과시킨다.

        Args:
            gates: 방향별 HardConcreteGate의 nn.ModuleList.
            x: (B, N_HI) HI 입력.
            scen_idx: (B,) 방향 번호. 0=충전, 1=방전.

        Returns:
            (masked_x, z). 둘 다 x와 같은 shape다. z는 게이트 값이다.
        """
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
        """HI 입력 x에 방향 게이트(self.scen_gates)를 적용한다."""
        return self._apply_gate_list(self.scen_gates, x, scen_idx)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """배치 하나의 SOH 비율을 예측한다.

        Args:
            batch: x_hi (B,N_HI), nan_mask (B,N_HI), direction (B,), scen_idx (B,),
                cap_init (B,)를 담은 dict.

        Returns:
            cap_pred (B,): SOH 비율 예측값.
            scen_z (B,N_HI): 방향 게이트 값.
        """
        x         = batch["x_hi"]                           # (B, N_HI)
        nan_mask  = batch["nan_mask"]                       # (B, N_HI)
        direction = batch["direction"]                      # (B,)
        scen_idx   = batch["scen_idx"]                        # (B,)

        x = x * nan_mask  # 원래 NaN이던 자리는 0으로 둔다

        scen_x, scen_z = self._apply_scen_gate(x, scen_idx) # (B, N_HI)

        feat = torch.cat([scen_x, direction.unsqueeze(1), batch["cap_init"].unsqueeze(1)], dim=1)
        cap_pred = self.cap_head(feat)                       # (B,)
        return {"cap_pred": cap_pred, "scen_z": scen_z}

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------
    @torch.no_grad()
    def regression_effective_masks(self) -> torch.Tensor:
        """평가 모드에서 방향별로 회귀 헤드에 실제로 들어가는 HI를 0/1로 돌려준다.

        forward()와 같은 게이트 함수를 쓴다. 호출 전의 train/eval 상태는 되돌려 놓는다.

        Returns:
            (n_scenarios, N_HI) 텐서. 1이면 그 방향에서 열린 HI다.
        """
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        n = self.n_scenarios
        x = torch.ones(n, N_HI, device=device)
        scen_idx = torch.arange(n, device=device)
        _, z = self._apply_scen_gate(x, scen_idx)
        self.train(was_training)
        return z
