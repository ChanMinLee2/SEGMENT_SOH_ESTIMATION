"""GatedSOHModel의 방향 게이트 상태를 JSON으로 저장한다.

5_train/train.py가 학습이 끝난 뒤 부른다.
  save_scen_masks_to_json        : 방향별 gate_prob 순위 전체 (gates/regression_HIs.json).
  save_effective_regression_his  : 방향별로 실제 열린 HI (gates/regression_effective_HIs.json).

JSON 키의 seg_{s}와 함수 이름의 scen은 저장 형식에 맞춰 남긴 옛 이름이다. s는 방향 번호다
(0=충전, 1=방전). 게이트 그림은 5_train/plot.py가 그린다.
"""

from __future__ import annotations

import json
from pathlib import Path

from models.gated_soh_model import GatedSOHModel


def _ranked_indices(gate) -> tuple[list[int], list[float]]:
    """게이트의 HI 번호를 gate_prob가 큰 순으로 정렬해 (번호 목록, 확률 목록)으로 돌려준다."""
    prob      = gate.gate_prob().detach().cpu()
    sorted_idx = prob.argsort(descending=True).tolist()
    sorted_prob = [round(float(prob[i]), 6) for i in sorted_idx]
    return sorted_idx, sorted_prob


def save_scen_masks_to_json(
    model: GatedSOHModel,
    json_path: Path,
    hi_cols_by_seg: dict[int, list[str]],
) -> None:
    """방향마다 모든 HI를 gate_prob가 큰 순으로 줄 세워 저장한다.

    Args:
        model: 학습된 GatedSOHModel.
        json_path: 저장할 파일. 상위 폴더가 없으면 만든다.
        hi_cols_by_seg: 방향 번호 → HI 이름 목록(게이트 자리 순서).
    """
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
    print(f"[train] Saved scen HI ranking → {json_path}  (방향별 {n_hi_out}개 랭킹)")


def save_effective_regression_his(
    model: GatedSOHModel,
    json_path: Path,
    hi_cols_by_seg: dict[int, list[str]],
) -> None:
    """방향마다 회귀기에 실제로 들어가는 HI(평가 모드에서 게이트가 열린 것)를 저장한다.

    mode 필드는 항상 "direction"이다. 옛 파일과 같은 스키마를 유지하려고 둔다.
    """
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
    print(f"[train] Saved effective regression HIs → {json_path}  (mode={mode}, 방향별 {counts}개)")
