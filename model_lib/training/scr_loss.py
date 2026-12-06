"""
SCR composite loss.

  L = MSE(cap_pred, cap_target) + lambda_l0 * L0_penalty

L0_penalty: 방향 게이트별 Σ_i P(HI_i active) 합 / n_scenarios(또는 l0_norm_constant).
  HI마다 비용 1 — 순수 "활성 게이트 개수"가 페널티다.
  2026-12-04 R1: 분류기 CE 항과 분류용 게이트 확률 결합을 제거했다.
  2026-12-04 R2: 커널 HI 게이트 L0 항을 제거했다.
  2026-12-06 R9: HI 카테고리 비용 가중 L0, SOH 구간 가중 MSE, HL-Gauss 손실을 제거했다
  (셋 다 기본값이 꺼져 있던 실험 토글. 옛 run 설정은 utils/legacy_config.py가 검사).

l0_norm_constant (docs/260915_RESULTS.md — L0 정규화 상수 confound 분리):
None(기본)이면 게이트별 페널티 합을 model.n_scenarios(noscen = 2)로 나누고, 정수를 주면
그 고정값으로 나눈다.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SCRLoss(nn.Module):

    def __init__(self, lambda_l0: float = 0.01, l0_norm_constant: int | None = None):
        super().__init__()
        self.lambda_l0 = lambda_l0
        self.l0_norm_constant = l0_norm_constant  # None(기본)이면 n_scenarios로 나눔

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
        model: nn.Module,
    ) -> dict[str, torch.Tensor]:
        mse = F.mse_loss(outputs["cap_pred"], batch["target"])
        l0 = self._l0_penalty(model)
        total = mse + self.lambda_l0 * l0
        return {"total": total, "mse": mse, "l0": l0}

    def _l0_penalty(self, model: nn.Module) -> torch.Tensor:
        """L0 penalty — 방향 게이트 확률 합 ÷ 정규화 상수(None이면 게이트 수)."""
        penalty = torch.zeros(1, device=model.scen_gates[0].log_alpha.device)
        for gate in model.scen_gates:
            penalty = penalty + gate.gate_prob().sum()
        norm = self.l0_norm_constant if self.l0_norm_constant is not None else model.n_scenarios
        return (penalty / norm).squeeze()
