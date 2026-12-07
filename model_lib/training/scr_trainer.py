"""L0 페널티 가중치(lambda_l0) 스케줄러.

학습 루프는 5_train/train.py에 있다. 이 모듈은 그 루프가 쓰는 L0LambdaScheduler만 둔다.
"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# lambda_l0 스케줄러
# ---------------------------------------------------------------------------

class L0LambdaScheduler:
    """에폭마다 쓸 lambda_l0 값을 정하는 스케줄러.

    loss_cfg["lambda_l0_schedule"] 값:
      none           : 매 에폭 target으로 고정한다.
      delayed_warmup : 처음 lambda_l0_warmup_epochs 동안 0으로 두고, 그 뒤
                       lambda_l0_ramp_epochs에 걸쳐 target까지 선형으로 올린다.

    Args:
        target: 최종 lambda_l0 값.
        loss_cfg: 설정의 loss 섹션.
        total_epochs: 전체 에폭 수. 저장만 하고 계산에는 쓰지 않는다.
    """

    def __init__(self, target: float, loss_cfg: dict, total_epochs: int):
        self.target       = target
        self.schedule     = loss_cfg.get("lambda_l0_schedule", "none")
        self.warmup_ep    = loss_cfg.get("lambda_l0_warmup_epochs", 50)
        self.ramp_ep      = loss_cfg.get("lambda_l0_ramp_epochs",   50)
        self.total_epochs = total_epochs

    def get(self, epoch: int) -> float:
        """epoch에서 쓸 lambda_l0 값을 돌려준다."""
        t = self.target
        if self.schedule == "none" or t == 0.0:
            return t

        if self.schedule == "delayed_warmup":
            if epoch < self.warmup_ep:
                return 0.0
            progress = (epoch - self.warmup_ep) / max(self.ramp_ep, 1)
            return t * min(progress, 1.0)

        raise ValueError(f"lambda_l0_schedule은 'none' | 'delayed_warmup' (받은 값: {self.schedule!r})")
