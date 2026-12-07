"""SCR 평가기. 예측, 지표 계산, 평가 그림을 맡는다.

6_eval/test.py가 SCREvaluator를 만들어 쓴다.
  evaluate_oracle        : 예측하고 전체 지표와 방향별·데이터셋별 지표를 계산한다.
  _plot_scatter          : figures/scatter_*.png (예측 대 정답 산점도).
  _plot_capacity_curves  : figures/capacity_curve_*.png (대표 셀의 용량 곡선과 오차).
metrics.json과 predictions/ 파일은 test.py가 직접 쓴다.

각 세그먼트는 자기 방향의 게이트를 지난다. 결과 dict의 "oracle" 키는 metrics.json의
test.oracle.*로 저장되고 스윕 집계 스크립트가 이 이름으로 읽으므로 이름을 바꾸지 않는다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utils.metrics import compute_metrics
from datasets.segment_dataset import SegmentDataset


try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False


def _infer_dataset_from_cell_id(cell_id: str) -> str:
    """cell_id 문자열의 모양으로 데이터셋(MIT/HUST/TJU/CALCE)을 가려낸다.

    네 데이터셋의 셀 이름 규칙이 서로 겹치지 않는다는 점에 기댄다.
      MIT   : "b1c0", "b2c17" ...   (b + 숫자 + c + 숫자)
      HUST  : "1-1", "3-8" ...      (숫자-숫자)
      TJU   : "CY25-05_1-#1" ...    ("CY"로 시작)
      CALCE : "CS2_33", "CX2_16" ...("CS2_" 또는 "CX2_"로 시작)
    위 세 규칙에 맞지 않는 이름은 모두 MIT로 본다.
    """
    if cell_id.startswith("CY"):
        return "TJU"
    if cell_id.startswith("CS2_") or cell_id.startswith("CX2_"):
        return "CALCE"
    if cell_id and cell_id[0].isdigit():
        return "HUST"
    return "MIT"


class SCREvaluator:
    """학습된 모델로 예측하고 지표와 그림을 만든다.

    Args:
        model: 평가할 SCRModel.
        device: 추론 장치.
        figures_dir: 그림을 저장할 폴더. 없으면 만든다.
        rep_cells: 용량 곡선을 그릴 대표 셀 ID들.
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        figures_dir: Path,
        rep_cells: Sequence[str] = (),
    ):
        self.model = model.to(device)
        self.device = device
        self.figures_dir = figures_dir
        self.rep_cells = list(rep_cells)
        self.figures_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict_dataset(self, ds: SegmentDataset, batch_size: int = 512) -> dict:
        """ds 전체를 예측한다. 각 세그먼트는 자기 방향(scen_idx)의 게이트를 지난다.

        Returns:
            예측·정답 SOH 비율(cap_pred_raw, cap_true_raw)과 샘플별 메타데이터를 담은 dict.
            키 이름의 _raw는 옛 형식에 맞춰 남긴 것이고 값은 Ah가 아니라 SOH 비율이다.
        """
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=_collate)
        self.model.eval()

        preds_norm, trues_norm = [], []
        scen_idxs, directions = [], []

        for batch in loader:
            batch_d = {k: v.to(self.device) for k, v in batch.items()}
            out = self.model(batch_d)

            preds_norm.append(out["cap_pred"].cpu().numpy())
            trues_norm.append(batch["target"].numpy())
            scen_idxs.append(batch_d["scen_idx"].cpu().numpy())
            directions.append(batch["direction"].numpy())

        preds_norm   = np.concatenate(preds_norm)
        trues_norm   = np.concatenate(trues_norm)
        scen_idxs     = np.concatenate(scen_idxs)
        directions   = np.concatenate(directions)

        # 타깃이 SOH 비율이라 역변환이 필요 없다. 모델 출력을 그대로 담는다.
        return {
            "cap_pred_raw":  preds_norm,   # SOH 비율
            "cap_true_raw":  trues_norm,   # SOH 비율
            "cap_init_raw":  ds.cap_init_raw,  # 샘플별 Ah. SOH를 Ah로 되돌릴 때 쓴다
            "scen_idx":       scen_idxs,
            "direction":     directions,
            "cell_ids":      ds.cell_ids,
            "cycles":        ds.cycles,
            "seg_names":     ds.seg_names,
            "q_frac_lo":     ds.q_frac_lo,
        }

    def evaluate_oracle(self, ds: SegmentDataset, batch_size: int = 512) -> dict:
        """ds를 예측하고 지표를 계산한다.

        Returns:
            {"oracle": {"capacity": 전체 지표, "breakdown": 방향별·데이터셋별 지표,
            "_pred": predict_dataset()의 결과}}.
        """
        pred = self.predict_dataset(ds, batch_size)
        return {"oracle": {
            "capacity":  self._capacity_metrics(pred),
            "breakdown": self._compute_breakdown(pred),
            "_pred":     pred,
        }}

    @staticmethod
    def strip_modes_for_json(modes_result: dict) -> dict:
        """evaluate_oracle 결과에서 큰 배열인 _pred를 빼 JSON으로 저장할 수 있게 한다."""
        return {
            mode: {k: v for k, v in entry.items() if k != "_pred"}
            for mode, entry in modes_result.items()
        }

    def _capacity_metrics(self, p: dict) -> dict:
        """전체 샘플의 SOH 비율 지표(rmse, mae, r2, mape)를 계산한다."""
        m = compute_metrics(p["cap_true_raw"], p["cap_pred_raw"])
        return {k: float(v) for k, v in m.items()}

    def _compute_breakdown(self, p: dict) -> dict:
        """방향별(charge, discharge)·데이터셋별(dataset_<이름>) 지표를 계산한다.

        샘플이 2개 이상인 묶음만 넣는다.
        """
        t, pred = p["cap_true_raw"], p["cap_pred_raw"]
        d = p["direction"]

        out: dict = {}
        for tag, sel in [("charge", d > 0), ("discharge", d < 0)]:
            if sel.sum() > 1:
                m = compute_metrics(t[sel], pred[sel])
                out[tag] = {k: float(v) for k, v in m.items()}

        # 데이터셋별 지표. 여러 데이터셋을 함께 학습한 run에서 데이터셋마다 성능이 얼마나
        # 다른지 본다. cell_ids가 샘플 수와 맞게 들어 있을 때만 계산한다.
        cell_ids = p.get("cell_ids")
        if cell_ids is not None and len(cell_ids) == len(t):
            ds_labels = np.array([_infer_dataset_from_cell_id(str(c)) for c in cell_ids])
            for ds_name in sorted(set(ds_labels.tolist())):
                sel = ds_labels == ds_name
                if sel.sum() > 1:
                    m = compute_metrics(t[sel], pred[sel])
                    out[f"dataset_{ds_name}"] = {k: float(v) for k, v in m.items()}
        return out

    # ------------------------------------------------------------------
    # Scatter plot
    # ------------------------------------------------------------------
    def _plot_scatter(self, pred_dict: dict, tag: str = "test") -> None:
        """예측 대 정답 SOH 산점도를 figures_dir/scatter_{tag}.png로 저장한다."""
        if not _HAS_MPL:
            return
        p = pred_dict["cap_pred_raw"]
        t = pred_dict["cap_true_raw"]

        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(t, p, s=5, alpha=0.4)
        title = f"SCR {tag} — pred vs true"

        lim = [min(t.min(), p.min()) * 0.98, max(t.max(), p.max()) * 1.02]
        ax.plot(lim, lim, "r--", linewidth=1)
        ax.set_xlabel("True SOH")
        ax.set_ylabel("Predicted SOH")
        ax.set_title(title)
        ax.set_xlim(lim); ax.set_ylim(lim)
        path = self.figures_dir / f"scatter_{tag}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[eval] saved {path}")

    # ------------------------------------------------------------------
    # 대표 셀의 용량 곡선 그림
    # 2행 × 3열: 0행=충전, 1행=방전
    # 각 행: [용량 곡선 | 절대 오차 | 상대 오차]
    # 예측 선은 평균하지 않고 세그먼트 순번(q_frac_lo)별로 따로 그린다.
    # ------------------------------------------------------------------
    def _extract_cell_series(self, pred_dict: dict, cell: str) -> dict | None:
        """pred_dict에서 셀 하나의 행만 뽑아 용량 곡선 그림에 쓸 배열로 묶는다.

        용량은 SOH 비율에 cap_init_raw를 곱해 Ah로 되돌린다.
        그 셀이 split에 없으면 안내를 찍고 None을 돌려준다.
        """
        cell_ids = np.array(pred_dict["cell_ids"])
        sel = cell_ids == cell
        if sel.sum() == 0:
            print(f"[eval] rep cell '{cell}' not found in test split, skipping")
            return None

        cap_init_ah = pred_dict["cap_init_raw"]                  # 샘플별 Ah
        cap_true    = pred_dict["cap_true_raw"] * cap_init_ah    # SOH→Ah
        cap_pred    = pred_dict["cap_pred_raw"] * cap_init_ah    # SOH→Ah
        return {
            "cyc":  np.array(pred_dict["cycles"])[sel],
            "true": cap_true[sel],
            "pred": cap_pred[sel],
            "dir":  pred_dict["direction"][sel],
            "qlo":  np.array(pred_dict["q_frac_lo"], dtype=np.float64)[sel],
            "seg":  np.array(pred_dict["seg_names"])[sel],
        }

    def _plot_capacity_curve_direction(
        self, ax_cap, ax_err, ax_rel, series: dict, dir_name: str, is_charge: bool,
    ) -> None:
        """한 셀의 한 방향에 대해 용량 곡선, 절대 오차, 상대 오차 패널 세 개를 채운다.

        예측 선은 방향 전체를 평균하지 않고 세그먼트 순번별로 따로 그린다. 순번은
        q_frac_lo(세그먼트 시작 q-fraction)를 오름차순으로 정렬한 순서다. 이 값은 축 설계상
        사이클이 바뀌어도 같다. 정답 용량은 사이클마다 값이 하나라 선 하나만 그린다.
        """
        uniq_cyc = np.unique(series["cyc"])
        dir_mask = (series["dir"] > 0) if is_charge else (series["dir"] < 0)

        d_cyc  = series["cyc"][dir_mask]
        d_true = series["true"][dir_mask]
        d_pred = series["pred"][dir_mask]
        d_qlo  = series["qlo"][dir_mask]
        d_seg  = series["seg"][dir_mask]

        true_line = np.array([
            d_true[d_cyc == cy].mean() if (d_cyc == cy).any() else np.nan
            for cy in uniq_cyc
        ])
        ax_cap.plot(uniq_cyc, true_line, "b-", label="True", linewidth=1.5)

        # 세그먼트 순번은 이 방향의 고유 q_frac_lo를 오름차순으로 정렬한 것이다.
        # 사이클이 바뀌어도 같은 값이므로 첫 사이클에서 뽑은 목록을 전체에 쓴다.
        first_cyc = uniq_cyc[0]
        order_qlo = np.sort(np.unique(d_qlo[d_cyc == first_cyc]))
        if len(order_qlo) == 0:
            order_qlo = np.sort(np.unique(d_qlo))
        n_order = max(len(order_qlo), 1)
        colors = plt.cm.viridis(np.linspace(0.05, 0.90, n_order))

        for k, qlo_val in enumerate(order_qlo):
            seg_mask = np.isclose(d_qlo, qlo_val, atol=1e-6)
            if seg_mask.sum() == 0:
                continue
            s_cyc  = d_cyc[seg_mask]
            s_pred = d_pred[seg_mask]
            pred_line = np.array([
                s_pred[s_cyc == cy].mean() if (s_cyc == cy).any() else np.nan
                for cy in uniq_cyc
            ])
            zone_name = d_seg[seg_mask][0] if seg_mask.any() else "?"
            label = f"seg{k + 1} ({zone_name})"
            color = colors[k]

            ax_cap.plot(uniq_cyc, pred_line, color=color, linewidth=1.2, label=label)

            err_abs = np.abs(pred_line - true_line)
            err_rel = err_abs / np.where(true_line == 0, 1.0, np.abs(true_line)) * 100
            ax_err.plot(uniq_cyc, err_abs, color=color, linewidth=1.0, label=label)
            ax_rel.plot(uniq_cyc, err_rel, color=color, linewidth=1.0, label=label)

        ax_cap.set_xlabel("Cycle"); ax_cap.set_ylabel("Capacity (Ah)")
        ax_cap.set_title(f"{dir_name} — capacity curve")
        ax_cap.legend(fontsize=7, ncol=2)
        ax_err.set_xlabel("Cycle"); ax_err.set_ylabel("|Error| (Ah)")
        ax_err.set_title(f"{dir_name} — absolute error")
        ax_err.legend(fontsize=7, ncol=2)
        ax_rel.set_xlabel("Cycle"); ax_rel.set_ylabel("Relative error (%)")
        ax_rel.set_title(f"{dir_name} — relative error (%)")
        ax_rel.legend(fontsize=7, ncol=2)

    def _plot_capacity_curves(self, pred_dict: dict) -> None:
        """대표 셀마다 2행(충전/방전) × 3열(용량/절대 오차/상대 오차) 그림을 저장한다.

        셀 데이터는 _extract_cell_series가 뽑고, 방향 하나의 패널 세 개는
        _plot_capacity_curve_direction이 채운다. 파일은 figures_dir/capacity_curve_{셀}.png다.
        """
        if not _HAS_MPL:
            return

        for cell in self.rep_cells:
            series = self._extract_cell_series(pred_dict, cell)
            if series is None:
                continue

            fig, axes = plt.subplots(2, 3, figsize=(17, 8))
            fig.suptitle(cell, fontsize=12, y=1.01)

            for row, (dir_name, is_charge) in enumerate((("Charge", True), ("Discharge", False))):
                self._plot_capacity_curve_direction(
                    axes[row, 0], axes[row, 1], axes[row, 2], series, dir_name, is_charge,
                )

            fig.tight_layout()
            safe_name = cell.replace("/", "_")
            path = self.figures_dir / f"capacity_curve_{safe_name}.png"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"[eval] saved {path}")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _collate(batch: list[dict]) -> dict[str, torch.Tensor]:
    """샘플 dict 목록을 키별로 쌓아 배치 dict 하나로 만든다."""
    keys = batch[0].keys()
    return {k: torch.stack([b[k] for b in batch]) for k in keys}
