"""회귀 지표: RMSE, MAE, R², MAPE."""

from __future__ import annotations
import numpy as np
from typing import Dict


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """결정계수. 정답이 모두 같은 값이어도 0으로 나누지 않도록 분모에 1e-12를 더한다."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / (ss_tot + 1e-12))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """평균 절대 백분율 오차(%). 정답의 절댓값이 1e-6 이하인 샘플은 뺀다."""
    mask = np.abs(y_true) > 1e-6
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    names: list[str] | None = None) -> Dict[str, float]:
    """rmse, mae, r2, mape를 dict로 돌려준다. names를 주면 그 이름의 지표만 남긴다."""
    all_metrics = {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "r2": r2(y_true, y_pred),
        "mape": mape(y_true, y_pred),
    }
    if names is None:
        return all_metrics
    return {k: v for k, v in all_metrics.items() if k in names}
