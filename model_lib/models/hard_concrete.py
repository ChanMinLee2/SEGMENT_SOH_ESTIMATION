"""Hard-Concrete L0 게이트 (Louizos et al. 2018).

상수: beta=2/3, gamma=-0.1, zeta=1.1
학습: s = sigmoid((log U - log(1-U) + log_alpha) / beta), U ~ Uniform(0, 1)
      z = clamp(s*(zeta - gamma) + gamma, 0, 1)
추론: s = sigmoid(log_alpha)
      z = clamp(s*(zeta - gamma) + gamma, 0, 1) > 0 인 자리만 1인 0/1 마스크
"""

from __future__ import annotations

import torch
import torch.nn as nn


class HardConcreteGate(nn.Module):
    """입력 피처마다 여닫이 하나를 학습하는 Hard-Concrete L0 게이트.

    Args:
        n_features: 게이트 개수. 입력 HI 하나에 게이트 하나다.
    """

    BETA: float = 2.0 / 3.0
    GAMMA: float = -0.1
    ZETA: float = 1.1

    def __init__(self, n_features: int):
        super().__init__()
        self.n_features = n_features
        # log_alpha는 0에서 시작한다.
        self.log_alpha = nn.Parameter(torch.zeros(n_features))

    # ------------------------------------------------------------------
    # 게이트가 열려 있을 확률 (L0 손실에 쓴다)
    # ------------------------------------------------------------------
    def gate_prob(self) -> torch.Tensor:
        """게이트별 P(z > 0) = sigmoid(log_alpha - beta * log(-gamma/zeta))를 돌려준다."""
        offset = self.BETA * torch.log(
            torch.tensor(-self.GAMMA / self.ZETA, device=self.log_alpha.device)
        )
        return torch.sigmoid(self.log_alpha - offset)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x에 게이트를 곱한다. 학습 중에는 샘플링한 z를, 평가 중에는 0/1 마스크를 쓴다.

        Args:
            x: (..., n_features) 입력.

        Returns:
            (masked_x, z). masked_x는 x * z이고 z는 [0, 1] 범위의 게이트 값이다.
            둘 다 x와 같은 shape다.
        """
        if self.training:
            z = self._sample_train(x)
        else:
            z = self._hard_infer().expand_as(x)

        return x * z, z

    def _sample_train(self, x: torch.Tensor) -> torch.Tensor:
        """샘플·피처마다 균등 난수를 뽑아 [0, 1] 범위의 게이트 값을 샘플링한다."""
        u =torch.zeros_like(x[..., :self.n_features]).uniform_().clamp(1e-8, 1 - 1e-8)
        s = torch.sigmoid(
            (torch.log(u) - torch.log(1.0 - u) + self.log_alpha) / self.BETA
        )
        z = (s * (self.ZETA - self.GAMMA) + self.GAMMA).clamp(0.0, 1.0)
        return z

    def _hard_infer(self) -> torch.Tensor:
        """난수 없이 log_alpha만으로 정한 (n_features,) 0/1 마스크를 돌려준다."""
        s =torch.sigmoid(self.log_alpha)
        z = (s * (self.ZETA - self.GAMMA) + self.GAMMA).clamp(0.0, 1.0)
        return (z > 0).float()

    # ------------------------------------------------------------------
    # 보조
    # ------------------------------------------------------------------
    def extra_repr(self) -> str:
        return f"n_features={self.n_features}"
