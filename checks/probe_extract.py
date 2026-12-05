"""checks/probe_extract.py — Step 4 세그멘터·HI 추출 결과를 한 파일로 덤프(R7 세그멘터 정리 검증용).

check_removal.py의 C·T 묶음은 이미 추출된 데이터에서 출발하므로, 세그멘터(common/scenario)나
4_hi_analysis/logics.py를 바꿔도 잡지 못한다. 이 스크립트는 지금 코드로 다시 추출해서
  cells : 데이터셋마다 저장 데이터가 가장 작은 셀 1개(MIT·HUST·TJU)를 _extract_one_cell로 다시 추출한
          세그먼트 행·사이클 행 DataFrame, 그리고 같은 셀의 저장된 K-6 데이터(seg/cycle pkl)
  spec  : ACTIVE_AXIS_CONFIG의 ScenarioSpec(json 문자열)과 데이터 폴더의 scenario_spec.json
  tags  : 축 설정 10종(현재·옛 nf·옛 존 배치·랜덤·n2 범위 등)의 경로 태그 —
          parameters._qfref_axis_tag와 logics.resolve_cache_and_axis_dir 둘 다
를 pickle 하나로 저장한다. 같은 코드면 같은 비트가 나와야 하고, R7은 기준값과 비트 동일해야 한다.

사용: python checks/probe_extract.py <out.pkl>
"""

from __future__ import annotations

import json
import pickle
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "4_hi_analysis"))

import pandas as pd  # noqa: E402

import parameters as P  # noqa: E402
import logics  # noqa: E402
from common.scenario import get_segmenter  # noqa: E402

CHECKS = ROOT / "checks"
sys.path.insert(0, str(CHECKS))
import _lib as L  # noqa: E402

AXIS = "q_frac_ref"

_PROD = {"n2": 0.20, "ref_lag": 1, "noise_amp": 0.03, "noise_mode": "ou", "noise_period_cycles": 200.0,
         "min_pts": 5, "calibration_period": 100, "offset_amp": 0.005}
_OLD_ZONE = {"n1": 0.35, "n_samples": 2, **_PROD}
TAG_CONFIGS = {
    "active": dict(P.ACTIVE_AXIS_CONFIG),
    "old_nf": {**_OLD_ZONE, "assign": "none", "tile_scope": "full"},
    "old_zone_scen": dict(_OLD_ZONE),
    "old_midnmid": {**_OLD_ZONE, "assign": "mid_nmid", "tile_scope": "zone"},
    "old_random": {**_OLD_ZONE, "random_segment": True, "seg_len_pts": 30},
    "old_n2_range": {**_OLD_ZONE, "n1": 0.4, "n2_start": 0.1, "n2_end": 0.3},
    "old_defaults": {"n1": 0.4, "n2": 0.2},
    "kseg_n2_05": {**P.ACTIVE_AXIS_CONFIG, "n2": 0.05},
    "kseg_hold_calib_full": {**P.ACTIVE_AXIS_CONFIG, "ref_hold_period": 100, "calibration_mode": "full",
                             "calibration_jitter": 10},
    "kseg_minpts10_lag0": {**P.ACTIVE_AXIS_CONFIG, "min_pts": 10, "ref_lag": 0, "offset_amp": 0.0,
                           "calibration_period": None},
}


def _data_dirs(ds: str) -> tuple[Path, Path]:
    if ds == "TJU":
        cyc, seg = L.tju_data_dirs()
        return Path(cyc), Path(seg)
    return Path(P.ACTIVE_DATA_DIR), Path(P.ACTIVE_SEG_DATA_DIR)


def _pick_cell(ds: str) -> tuple[str, Path]:
    """저장된 seg pkl이 가장 작은 셀(이름으로 동률 해소) + 그 셀의 원본 clean pkl."""
    _, seg_dir = _data_dirs(ds)
    files = sorted((seg_dir / ds).glob("*.pkl"), key=lambda f: (f.stat().st_size, f.name))
    cell = files[0].stem
    raw = logics._ds_dir(ds) / f"{cell}.pkl"
    if not raw.exists():
        raise FileNotFoundError(f"{ds} 셀 {cell}의 원본 pkl 없음: {raw}")
    return cell, raw


def main(out: Path) -> None:
    cfg = dict(P.ACTIVE_AXIS_CONFIG)
    res: dict = {"cells": {}, "spec": {}, "tags": {}}
    for ds in ("MIT", "HUST", "TJU"):
        cell, raw = _pick_cell(ds)
        ret = logics._extract_one_cell((str(raw), AXIS, cfg))
        seg_rows, cyc_rows = ret[0], ret[1]
        cyc_dir, seg_dir = _data_dirs(ds)
        res["cells"][ds] = {
            "cell": cell,
            "seg": pd.DataFrame(seg_rows),
            "cycle": pd.DataFrame(cyc_rows),
            "stored_seg": pd.read_pickle(seg_dir / ds / f"{cell}.pkl"),
            "stored_cycle": pd.read_pickle(cyc_dir / ds / f"{cell}.pkl"),
        }
        print(f"[probe_extract] {ds} {cell}: 세그먼트 {len(seg_rows)}행, 사이클 {len(cyc_rows)}행", flush=True)

    seg = get_segmenter(AXIS, {AXIS: cfg})
    with tempfile.TemporaryDirectory() as td:
        seg.save_artifacts(Path(td))
        res["spec"]["code"] = (Path(td) / "scenario_spec.json").read_text(encoding="utf-8")
    res["spec"]["data"] = (Path(P.ACTIVE_SEG_DATA_DIR).parent / "scenario_spec.json").read_text(encoding="utf-8")
    res["spec"]["data_ncm"] = (Path(L.tju_data_dirs()[1]).parent / "scenario_spec.json").read_text(encoding="utf-8")

    for name, c in TAG_CONFIGS.items():
        res["tags"][name] = {
            "parameters": P._qfref_axis_tag(c),
            "logics_lfp": list(map(str, logics.resolve_cache_and_axis_dir(AXIS, c, "lfp"))),
            "logics_ncm": list(map(str, logics.resolve_cache_and_axis_dir(AXIS, c, "ncm"))),
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fh:
        pickle.dump(res, fh)
    print(json.dumps({k: v["parameters"] for k, v in res["tags"].items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
