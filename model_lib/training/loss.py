"""학습 손실.

  L = MSE(soh_pred, target) + lambda_l0 * L0_penalty

L0_penalty는 방향 게이트 두 개의 Σ_i P(HI_i가 열림)을 더해 정규화 상수로 나눈 값이다.
HI마다 비용이 1이므로 "열린 게이트 개수의 기댓값"이 곧 페널티다.

정규화 상수는 l0_norm_constant로 정한다. None이면 model.n_scenarios(방향 2개)로 나누고,
정수를 주면 그 값으로 나눈다. 게이트 수가 다른 run과 게이트당 압력을 맞춰 비교할 때 쓴다.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedSOHLoss(nn.Module):
    """MSE에 L0 게이트 페널티를 더한 손실.

    Args:
        lambda_l0: L0 페널티 가중치. 학습 중에 스케줄러가 이 속성을 바꿔 쓸 수 있다.
        l0_norm_constant: L0 페널티를 나눌 값. None이면 model.n_scenarios로 나눈다.
    """

    def __init__(self, lambda_l0: float = 0.01, l0_norm_constant: int | None = None):
        super().__init__()
        self.lambda_l0 = lambda_l0
        self.l0_norm_constant = l0_norm_constant

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
        model: nn.Module,
    ) -> dict[str, torch.Tensor]:
        """손실을 계산해 {"total", "mse", "l0"}로 돌려준다. l0은 가중치를 곱하기 전 값이다."""
        mse = F.mse_loss(outputs["soh_pred"], batch["target"])
        l0 = self._l0_penalty(model)
        total = mse + self.lambda_l0 * l0
        return {"total": total, "mse": mse, "l0": l0}

    def _l0_penalty(self, model: nn.Module) -> torch.Tensor:
        """방향 게이트의 열림 확률을 모두 더해 정규화 상수로 나눈 스칼라를 돌려준다."""
        penalty = torch.zeros(1, device=model.scen_gates[0].log_alpha.device)
        for gate in model.scen_gates:
            penalty = penalty + gate.gate_prob().sum()
        norm = self.l0_norm_constant if self.l0_norm_constant is not None else model.n_scenarios
        return (penalty / norm).squeeze()
