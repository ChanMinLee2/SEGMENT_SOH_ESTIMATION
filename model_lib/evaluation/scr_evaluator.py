"""
SCR Evaluator.

figures/scatter_*.png, capacity_curve_*.png는 이 모듈의 _plot_scatter/_plot_capacity_curves를
6_eval/test.py가 호출해 생성한다. metrics/metrics.json, routing/, predictions/ 산출물은
test.py가 직접 쓴다.

평가는 정답 방향(direction → 방향 게이트)으로 라우팅하는 oracle 하나다. metrics.json의 키
이름(test.oracle.*)은 하류 스크립트(스윕 collect)가 읽으므로 그대로 둔다.
2026-12-04 R1: 분류기 라우팅(hard/soft)과 분류 지표를 제거했다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utils.metrics import compute_metrics
from datasets.segment_dataset import SegmentDataset, SegmentNormalizer


try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False


def _infer_dataset_from_cell_id(cell_id: str) -> str:
    """cell_id 문자열만으로 MIT/HUST/TJU/CALCE를 구분한다(2026-09-08, 데이터셋별
    breakdown 추가).

    셀 명명 규칙이 4개 데이터셋 간 겹치지 않는다는 사실에 의존(1_convert/convert_*.py
    변환기들이 만든 실제 셀 이름 확인됨):
      MIT   : "b1c0", "b2c17" ...   (b + 숫자 + c + 숫자)
      HUST  : "1-1", "3-8" ...      (숫자-숫자)
      TJU   : "CY25-05_1-#1" ...    ("CY"로 시작)
      CALCE : "CS2_33", "CX2_16" ...("CS2_" 또는 "CX2_"로 시작)
    SegmentDataset이 dataset_id(float, datasets 리스트 내 순서 기반)를 이미 갖고
    있지만, predict_dataset()의 반환 dict에 아직 안 실려 있어 재배선하는 대신
    이미 있는 cell_ids 문자열에서 바로 판별한다 — 셀 이름 자체가 데이터셋마다
    고유한 접두 패턴이라 안전하다.
    """
    if cell_id.startswith("CY"):
        return "TJU"
    if cell_id.startswith("CS2_") or cell_id.startswith("CX2_"):
        return "CALCE"
    if cell_id and cell_id[0].isdigit():
        return "HUST"
    return "MIT"


class SCREvaluator:

    def __init__(
        self,
        model: nn.Module,
        normalizer: SegmentNormalizer,
        device: torch.device,
        figures_dir: Path,
        rep_cells: Sequence[str] = (),
    ):
        self.model = model.to(device)
        self.normalizer = normalizer
        self.device = device
        self.figures_dir = figures_dir
        self.rep_cells = list(rep_cells)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        # Spec-derived dimensions (avoid hardcoding N_SEGS/N_LEVELS)
        self._n_scenarios = model.n_scenarios
        self._n_classes   = model.n_classes
        self._seg_names   = model.spec.scenario_names
        self._class_names = model.spec.class_names
        self._spec        = model.spec

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict_dataset(self, ds: SegmentDataset, batch_size: int = 512) -> dict:
        """정답 방향(scen_idx)으로 라우팅해 test 전체를 예측한다."""
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=_collate)
        self.model.eval()

        preds_norm, trues_norm = [], []
        level_trues = []
        scen_idxs, directions = [], []
        scen_zs = []

        for batch in loader:
            batch_d = {k: v.to(self.device) for k, v in batch.items()}
            out = self.model(batch_d)

            preds_norm.append(out["cap_pred"].cpu().numpy())
            trues_norm.append(batch["target"].numpy())
            level_trues.append(batch["level"].numpy())
            scen_idxs.append(batch_d["scen_idx"].cpu().numpy())
            directions.append(batch["direction"].numpy())
            scen_zs.append(out["scen_z"].cpu().numpy())     # (B, N_HI)

        preds_norm   = np.concatenate(preds_norm)
        trues_norm   = np.concatenate(trues_norm)
        level_trues  = np.concatenate(level_trues)
        scen_idxs     = np.concatenate(scen_idxs)
        directions   = np.concatenate(directions)
        scen_zs      = np.concatenate(scen_zs)

        # target은 SOH ratio (∈ (0,1]) — inverse_target 불필요, norm/raw가 같은 배열
        return {
            "cap_pred_raw":  preds_norm,   # SOH ratio
            "cap_true_raw":  trues_norm,   # SOH ratio
            "cap_pred_norm": preds_norm,
            "cap_true_norm": trues_norm,
            "cap_init_raw":  ds.cap_init_raw,  # Ah per sample (SOH→Ah 변환용)
            "level_true":    level_trues,
            "scen_idx":       scen_idxs,
            "direction":     directions,
            "scen_z":        scen_zs,
            "cell_ids":      ds.cell_ids,
            "cycles":        ds.cycles,
            "seg_names":     ds.seg_names,
            "q_frac_lo":     ds.q_frac_lo,
            "cap_raw":       ds.capacity_raw,
        }

    def evaluate_oracle(self, ds: SegmentDataset, batch_size: int = 512) -> dict:
        """Returns {"oracle": {"capacity","breakdown","_pred"}}."""
        pred = self.predict_dataset(ds, batch_size)
        return {"oracle": {
            "capacity":  self._capacity_metrics(pred),
            "breakdown": self._compute_breakdown(pred),
            "_pred":     pred,
        }}

    @staticmethod
    def strip_modes_for_json(modes_result: dict) -> dict:
        """evaluate_oracle 결과에서 _pred(대용량 배열) 제거."""
        return {
            mode: {k: v for k, v in entry.items() if k != "_pred"}
            for mode, entry in modes_result.items()
        }

    def _capacity_metrics(self, p: dict) -> dict:
        m = compute_metrics(p["cap_true_raw"], p["cap_pred_raw"])
        return {k: float(v) for k, v in m.items()}

    def _compute_breakdown(self, p: dict) -> dict:
        t, pred = p["cap_true_raw"], p["cap_pred_raw"]
        d = p["direction"]
        lv = p["level_true"]

        out: dict = {}
        for tag, sel in [("charge", d > 0), ("discharge", d < 0)]:
            if sel.sum() > 1:
                m = compute_metrics(t[sel], pred[sel])
                out[tag] = {k: float(v) for k, v in m.items()}

        for i, name in enumerate(self._class_names):
            sel = lv == i
            if sel.sum() > 1:
                m = compute_metrics(t[sel], pred[sel])
                out[f"level_{name.lower()}"] = {k: float(v) for k, v in m.items()}

        # 데이터셋별 breakdown (2026-09-08) — 4개 데이터셋(MIT/HUST/TJU/CALCE)을
        # 함께 학습한 run에서 화학종별 성능이 얼마나 다른지 보려면 필요. cell_ids가
        # 있을 때만(=predict_dataset()이 채워준 경우) 계산한다.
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
    # Capacity curve plots for representative cells
    # 2-row × 3-col layout: row0=Charge / row1=Discharge
    # Each row: [capacity curve | abs error | rel error]
    # Pred lines are split by segment order (q_frac_lo) rather than averaged.
    # ------------------------------------------------------------------
    def _extract_cell_series(self, pred_dict: dict, cell: str) -> dict | None:
        """pred_dict에서 cell 하나에 해당하는 행만 뽑아 capacity curve 플롯에 필요한
        배열들을 묶어 돌려준다. 그 셀이 split에 없으면 경고를 찍고 None
        (_plot_capacity_curves에서 분리, 동작 변화 없음)."""
        cell_ids = np.array(pred_dict["cell_ids"])
        sel = cell_ids == cell
        if sel.sum() == 0:
            print(f"[eval] rep cell '{cell}' not found in test split, skipping")
            return None

        cap_init_ah = pred_dict["cap_init_raw"]                  # Ah per sample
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
        """한 셀의 한 방향(충전/방전)에 대해 capacity curve/절대오차/상대오차 3개
        패널을 채운다 — scen_idx(zone) 카테고리로 뭉뚱그려 평균내는 대신, q_frac_lo
        (세그먼트 시작 q-fraction, 축 설계상 사이클과 무관하게 고정)로 정렬한
        "세그먼트 순번"별로 선을 따로 그린다(2026-09-18, _plot_capacity_curves에서
        분리는 2026-10-04 — 둘 다 동작 변화 없음). True capacity는 세그먼트와 무관하게
        사이클당 하나의 값이라 한 줄만 그린다."""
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

        # 세그먼트 순번: 이 방향의 고유 q_frac_lo를 오름차순 정렬 -- 축 설계상
        # 사이클 간 완전히 고정이므로 첫 사이클에서 뽑은 목록이 전체 대표값이다.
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
        """대표 셀(self.rep_cells)마다 2행(충전/방전)×3열(capacity/절대오차/상대오차)
        figure를 저장한다.

        2026-10-04: 단일 책임 원칙에 따라 서브함수로 분리했다(동작 변화 없는 순수
        구조 정리) — _extract_cell_series(셀 하나의 데이터 추출) ->
        _plot_capacity_curve_direction(방향 하나의 3패널 채우기) -> 이 함수는 셀
        루프 + figure 생성/저장만 남는다."""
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
    keys = batch[0].keys()
    return {k: torch.stack([b[k] for b in batch]) for k in keys}
