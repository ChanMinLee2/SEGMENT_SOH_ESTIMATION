"""
model_lib/utils/gate_io.py — SCRModel 게이트 확률 JSON 저장/로드.

2026-09-24: model_lib/legacy/train_scr.py(Stage0, 삭제됨)에서 v4가 실제로 계속 쓰는
함수들만 옮겨온 것 — 5_train/train.py(저장)가 여기서 import한다. train_scr.py의 나머지(--phase 1/2 CLI,
Stage0 학습 루프 등)는 git 히스토리에만 남아있다.

2026-10-02: 시각화 함수 `_plot_gate_probs`는 5_train/plot.py로 옮겼다 — 이 파일은
이제 JSON 저장/로드 전용(다른 Step들이 plot.py를 스텝 폴더 로컬로 두는 관례와
맞추기 위함). train.py는
`from plot import _plot_gate_probs, _plot_loss_curves`로 가져다 쓴다.
"""

from __future__ import annotations

import json
from pathlib import Path

from models.scr_model import SCRModel


def _ranked_indices(gate) -> tuple[list[int], list[float]]:
    prob       = gate.gate_prob().detach().cpu()
    sorted_idx = prob.argsort(descending=True).tolist()
    sorted_prob = [round(float(prob[i]), 6) for i in sorted_idx]
    return sorted_idx, sorted_prob


def _save_scen_masks_to_json(
    model: SCRModel,
    json_path: Path,
    hi_cols_by_seg: dict[int, list[str]],
) -> None:
    """Phase 1: 시나리오별 gate_prob 전체 랭킹을 저장."""
    gates = model.scen_gates
    out = {}
    seg_names = model.spec.scenario_names
    for s in range(model.n_scenarios):
        ranked, probs = _ranked_indices(gates[s])
        out[f"seg_{s}_ranked"]   = ranked
        out[f"seg_{s}_names"]    = [hi_cols_by_seg[s][i] for i in ranked]
        out[f"seg_{s}_probs"]    = probs
        out[f"seg_{s}_seg_name"] = seg_names[s]
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    n_hi_out = len(next(iter(hi_cols_by_seg.values())))
    print(f"[train] Saved scen HI ranking → {json_path}  (시나리오별 {n_hi_out}개 랭킹)")


def _save_effective_regression_his(
    model: SCRModel,
    json_path: Path,
    hi_cols_by_seg: dict[int, list[str]],
) -> None:
    """방향(시나리오)별로 회귀 입력에 실제로 들어가는 raw HI(평가 모드 게이트 z>0)를 저장.
    mode는 옛 파일과 같은 스키마를 유지하려고 항상 "direction"."""
    eff = model.regression_effective_masks().detach().cpu()
    mode = "direction"
    out = {"mode": mode}
    for s in range(model.n_scenarios):
        idx = eff[s].nonzero(as_tuple=False).squeeze(1).tolist()
        out[f"seg_{s}_seg_name"] = model.spec.scenario_names[s]
        out[f"seg_{s}_active"] = idx
        out[f"seg_{s}_names"] = [hi_cols_by_seg[s][i] for i in idx]
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    counts = [int(eff[s].sum().item()) for s in range(model.n_scenarios)]
    print(f"[train] Saved effective regression HIs → {json_path}  (mode={mode}, 시나리오별 {counts}개)")
