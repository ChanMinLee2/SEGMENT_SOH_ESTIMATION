"""Tongji(TJU) NCM 원본을 공통 형식 pkl로 변환한다.

공용 유틸은 convert_unified에서 가져오고, TJU 고유 파싱은 이 파일에 둔다.

출처: Zhu, J. et al. "Data-driven capacity estimation of commercial lithium-ion batteries
from voltage relaxation." Nature Communications (2022). DOI: 10.5281/zenodo.6405084
(Dataset_2_NCM_battery.zip, 130셀 중 순수 NCM 55셀).

원본은 셀 하나가 CSV 파일 하나이고, 셀의 전체 수명이 한 파일에 들어 있다.
컬럼: time/s, control/V/mA, Ecell/V, <I>/mA, Q discharge/mA.h, Q charge/mA.h,
      control/V, control/mA, cycle number

- `cycle number`는 1부터 끝까지 리셋 없이 증가한다. 사이클 경계를 따로 만들 필요가 없다.
- `<I>/mA`는 부호가 있다(+충전, -방전). assign_phase()를 그대로 쓴다.
- `time/s`는 셀 전체 수명 기준 누적 시간이다. 사이클마다 첫 값을 빼서 MIT/HUST와 같은
  사이클별 상대 시간으로 바꾼다(_make_time_relative).
- `capacity_Ah`는 그 사이클의 `Q discharge/mA.h` 최댓값이며, 사이클의 모든 행에 같은 값을 넣는다.

셀 이름: CY{온도}-{충전C}_{방전C}-#{번호} (예: CY25-05_1-#1은 25°C, 0.5C 충전, 1C 방전, 1번 셀).

사용:
  python convert_tju.py --workers 4
  python convert_tju.py --cell "CY25-05_1-#1"
"""

from __future__ import annotations

import argparse
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from convert_unified import (
    PROJECT_ROOT, RAW_OUTPUT_ROOT, OUTPUT_ROOT,
    assign_phase, save_cell, _make_time_relative, _fix_time_monotonicity,
    _remove_zero_current_rest, _remove_outlier_cycles, _run,
)
from data_directories import EXTERNAL_DATA_ROOT  # pip install -e . 로 import 가능

# 원본은 외부 드라이브에 있다. 경로는 data_directories.py 한 곳에서 정한다.
TJU_DATA_DIR = EXTERNAL_DATA_ROOT / "_0_data_raw" / "TJU" / "Dataset_2_NCM_battery"


def convert_tju_cell(csv_path: Path, out_dir: Path, raw_out_dir: Path) -> dict:
    """셀 CSV 하나를 변환해 raw와 unified pkl을 저장하고 요약 dict를 돌려준다.

    남는 데이터가 없으면 빈 dict를 돌려준다.
    """
    cell_id = csv_path.stem  # 예: "CY25-05_1-#1"

    raw = pd.read_csv(csv_path)
    if raw.empty:
        return {}

    cycle = raw["cycle number"].round().astype(int).values
    time_s = raw["time/s"].values.astype(float)
    voltage_V = raw["Ecell/V"].values.astype(float)
    current_A = raw["<I>/mA"].values.astype(float) / 1000.0
    q_dis_mAh = raw["Q discharge/mA.h"].values.astype(float)

    phase = assign_phase(current_A)

    df = pd.DataFrame({
        "cycle":     cycle,
        "time_s":    time_s,
        "voltage_V": voltage_V,
        "current_A": current_A,
        "phase":     phase,
        "_q_dis_mAh": q_dis_mAh,
    })
    # 사이클의 방전 용량은 그 사이클의 Q discharge 최댓값이다(mAh → Ah). 모든 행에 넣는다.
    cap_per_cycle = df.groupby("cycle")["_q_dis_mAh"].transform("max") / 1000.0
    df["capacity_Ah"] = cap_per_cycle
    df = df.drop(columns=["_q_dis_mAh"])

    # ── raw 저장 (이상치 제거 없음) ──────────────────────────────────────────
    save_cell(raw_out_dir, cell_id, {
        "cell_id": cell_id, "dataset": "TJU",
        "n_cycles": df["cycle"].nunique(),
    }, df)

    # ── 이상치 제거 후 _1_data_unified에 저장 (MIT/HUST와 같은 정리 함수 사용) ──
    df = _make_time_relative(df)
    df = _fix_time_monotonicity(df)
    df, n_rest_removed = _remove_zero_current_rest(df)
    df, n_outliers = _remove_outlier_cycles(df)
    if df.empty:
        return {}

    dis_caps = (df[df["phase"] == "discharge"]
                .groupby("cycle")["capacity_Ah"].first()
                .dropna().sort_index())
    init_cap  = float(dis_caps.iloc[0])  if len(dis_caps) > 0 else np.nan
    final_cap = float(dis_caps.iloc[-1]) if len(dis_caps) > 0 else np.nan

    meta = {
        "cell_id":            cell_id,
        "dataset":            "TJU",
        "n_cycles":           df["cycle"].nunique(),
        "n_rest_removed":     n_rest_removed,
        "n_outliers_removed": n_outliers,
    }
    save_cell(out_dir, cell_id, meta, df)

    return {
        "cell_id":      cell_id,
        "total_cycles": df["cycle"].nunique(),
        "total_rows":   len(df),
        "init_cap_Ah":  round(init_cap,  4) if np.isfinite(init_cap)  else "",
        "final_cap_Ah": round(final_cap, 4) if np.isfinite(final_cap) else "",
    }


def _tju_worker(args):
    """셀 하나를 변환하는 병렬 작업 함수. ("ok", stats) 또는 ("err", 메시지)를 돌려준다.

    Windows의 ProcessPoolExecutor가 pickle할 수 있도록 모듈 최상위에 둔다.
    """
    csv_path_str, out_dir_str, raw_out_dir_str = args
    try:
        stats = convert_tju_cell(Path(csv_path_str), Path(out_dir_str), Path(raw_out_dir_str))
        return ("ok", stats)
    except Exception:
        return ("err", f"{Path(csv_path_str).stem}:\n{traceback.format_exc()}")


def convert_tju(out_root: Path, target_cell: str | None = None, n_workers: int = 4) -> None:
    """TJU 셀 CSV 전부(또는 target_cell 하나)를 변환하고 요약 CSV를 docs/에 쓴다."""
    out_dir    = out_root / "TJU"
    raw_out_dir = RAW_OUTPUT_ROOT / "TJU"

    csv_files = sorted(TJU_DATA_DIR.glob("*.csv"))
    if not csv_files:
        print(f"[TJU] csv 파일 없음: {TJU_DATA_DIR}")
        return
    if target_cell:
        csv_files = [p for p in csv_files if p.stem == target_cell]
        if not csv_files:
            print(f"[TJU] cell '{target_cell}' 없음")
            return

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[TJU] {len(csv_files)}개 셀 변환  (workers={n_workers})")
    print(f"  raw     → {raw_out_dir}")
    print(f"  unified → {out_dir}")

    args_list = [(str(p), str(out_dir), str(raw_out_dir)) for p in csv_files]
    records, errors = _run(args_list, _tju_worker, "TJU cells", n_workers)

    print(f"  완료: {len(records)} 성공, {errors} 실패")
    if records:
        docs_dir = PROJECT_ROOT / "docs"
        docs_dir.mkdir(exist_ok=True)
        csv_path = docs_dir / "tju_conversion_summary.csv"
        pd.DataFrame(records).sort_values("cell_id").to_csv(csv_path, index=False)
        print(f"  요약 CSV: {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="TJU(Tongji NCM) → 통일 포맷 변환")
    parser.add_argument("--output-root", default=str(OUTPUT_ROOT))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cell", default=None, help="단일 셀만 변환 (예: 'CY25-05_1-#1')")
    args = parser.parse_args()
    convert_tju(Path(args.output_root), target_cell=args.cell, n_workers=args.workers)


if __name__ == "__main__":
    main()
