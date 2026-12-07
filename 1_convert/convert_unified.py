"""Step 1: 원본 배터리 데이터를 셀별 공통 형식 pkl로 변환한다.

MIT(FastCharge)와 HUST는 이 파일이 직접 변환한다. MIT는 .mat(HDF5)를 파싱하고, HUST는
원본 pkl을 읽는다. TJU와 CALCE는 convert_tju.py, convert_calce.py에 맡긴다. 그 두 파일은
이 모듈의 공용 유틸(phase 판정, 저장, 이상치 제거, 병렬 실행)을 가져다 쓴다.

흐름(셀마다):
  1. 원본을 파싱해 cycles DataFrame을 만들고 _0_data_raw/{데이터셋}/에 그대로 저장한다.
  2. 빈 사이클 제거(MIT만), 시간 단조 보정, 전류 0인 rest 행 제거, 용량 이상 사이클 제거를
     거쳐 _1_data_unified/{데이터셋}/에 저장한다.
  3. 변환이 끝나면 데이터셋별 대표 셀 그림을 1_convert/outputs/에 그린다.

입력:
  MIT  : _0_data_raw/FastCharge/*.mat  (HDF5 배치 파일 3개)
  HUST : _0_data_raw/our_data/our_data/{cell_id}.pkl

출력:
  _0_data_raw/MIT/{bNcN}.pkl  + .csv       (이상치 제거 전, DELETE_CELLS 포함)
  _0_data_raw/HUST/{cell_id}.pkl + .csv
  _1_data_unified/MIT/{bNcN}.pkl  + .csv   (DELETE_CELLS 제외, 정리 적용)
  _1_data_unified/HUST/{cell_id}.pkl + .csv
  docs/mit_conversion_summary.csv
  docs/hust_conversion_summary.csv

cycles DataFrame 컬럼:
  _0_data_raw    : cycle, time_s, voltage_V, current_A, temperature_C, capacity_Ah, phase
  _1_data_unified: cycle, time_s, voltage_V, current_A, capacity_Ah, phase
  온도는 뒤 단계에서 쓰지 않아 _1_data_unified에서 뺀다. TJU/CALCE는 처음부터 온도 컬럼이 없다.

사용:
  python convert_unified.py --dataset all --workers 3
  python convert_unified.py --dataset mit
  python convert_unified.py --dataset hust --workers 6
  python convert_unified.py --no-cache                  # 캐시를 무시하고 원본부터 다시 변환

--dataset과 --workers의 기본값은 parameters.py의 ACTIVE_DATASET, ACTIVE_WORKERS다.

캐시(MIT/HUST만):
  _0_data_raw/MIT/ 또는 _0_data_raw/HUST/에 pkl이 있으면 원본 파싱을 건너뛰고, 그 pkl에
  같은 정리 과정을 적용해 _1_data_unified/를 다시 만든다. 캐시 pkl의 time_s는 사이클별
  상대 시간이다.
"""

import argparse
import os
import pickle
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

PROJECT_ROOT  = Path(__file__).resolve().parent.parent
import parameters as P  # 데이터셋 선택과 워커 수의 기본값 (pip install -e . 로 import 가능)
MIT_MAT_DIR   = PROJECT_ROOT / "_0_data_raw" / "FastCharge"
HUST_PKL_DIR  = PROJECT_ROOT / "_0_data_raw" / "our_data" / "our_data"
OUTPUT_ROOT     = PROJECT_ROOT / "_1_data_unified"
RAW_OUTPUT_ROOT = PROJECT_ROOT / "_0_data_raw"

PHASE_POS =  0.01   # A 초과 → charge
PHASE_NEG = -0.01   # A 미만 → discharge


# ---------------------------------------------------------------------------
# MIT MAT 상수
# ---------------------------------------------------------------------------

MAT_FILES = {
    "batch1": "2017-05-12_batchdata_updated_struct_errorcorrect.mat",
    "batch2": "2017-06-30_batchdata_updated_struct_errorcorrect.mat",
    "batch3": "2018-04-12_batchdata_updated_struct_errorcorrect.mat",
}

# _1_data_unified에 넣지 않는 불량 셀. _0_data_raw에는 저장한다.
DELETE_CELLS = {
    "batch1": {"b1c8", "b1c10", "b1c12", "b1c13", "b1c22",
               "b1c18"},   # b1c18: rest 구간 전압 오염(cycle 34~53), 측정 이상
    "batch3": {"b3c2", "b3c23", "b3c32", "b3c37", "b3c42", "b3c43"},
}

# (batch1 키, batch2 키). batch2에서 이어서 시험한 셀이며 batch1 셀 뒤에 붙인다.
CONTINUING = [
    ("b1c0", "b2c7"),
    ("b1c1", "b2c8"),
    ("b1c2", "b2c9"),
    ("b1c3", "b2c15"),
    ("b1c4", "b2c16"),
]
CONTINUING_B2_KEYS = {b2k for _, b2k in CONTINUING}


# ---------------------------------------------------------------------------
# 공통 유틸
# ---------------------------------------------------------------------------

def assign_phase(current_A: np.ndarray) -> list:
    """전류 부호로 행마다 "charge" / "discharge" / "rest"를 정한다(임계값 ±0.01A)."""
    return [
        "charge" if i > PHASE_POS else ("discharge" if i < PHASE_NEG else "rest")
        for i in current_A
    ]


def save_cell(out_dir: Path, cell_id: str, meta: dict, df: pd.DataFrame):
    """셀 하나를 {"meta", "cycles"} pkl과 같은 이름의 csv로 저장한다."""
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_id = cell_id.replace("/", "-")
    with open(out_dir / f"{safe_id}.pkl", "wb") as f:
        pickle.dump({"meta": meta, "cycles": df}, f)
    df.to_csv(out_dir / f"{safe_id}.csv", index=False)


def _remove_outlier_cycles(df: pd.DataFrame,
                           window: int = 11,
                           sigma: float = 2.5,
                           min_std: float = 0.01) -> tuple:
    """방전 용량이 이동 중앙값에서 크게 벗어난 사이클을 제거한다(모든 데이터셋 공통).

    window 안의 중앙값에서 sigma × std보다 멀리 떨어진 사이클을 뺀다. 용량이 갑자기
    뛰는 RPT 사이클(약 +70%)과 용량이 낮은 HPPC 펄스 진단 사이클이 여기서 걸린다.
    사이클 수가 window보다 적으면 아무것도 빼지 않는다.

    Args:
        min_std: std의 하한. 정상 열화 구간은 std가 아주 작아 오탐이 나므로 막는다.

    Returns:
        (정리된 DataFrame, 제거한 사이클 수).
    """
    dis   = df[df["phase"] == "discharge"]
    cap_s = dis.groupby("cycle")["capacity_Ah"].first().dropna().sort_index()

    if len(cap_s) < window:
        return df, 0

    roll  = cap_s.rolling(window=window, center=True, min_periods=3)
    r_med = roll.median()
    r_std = roll.std().fillna(cap_s.std()).clip(lower=min_std)

    outlier_cycles = set(cap_s[(cap_s - r_med).abs() > sigma * r_std].index)
    if not outlier_cycles:
        return df, 0

    df_clean = df[~df["cycle"].isin(outlier_cycles)].copy().reset_index(drop=True)
    return df_clean, len(outlier_cycles)


def _remove_empty_cycles(df: pd.DataFrame, min_active_rows: int = 5) -> tuple:
    """charge/discharge 행이 min_active_rows 미만인 사이클을 제거한다.

    MIT cycle 1처럼 rest 2행만 있는 초기화 흔적을 없앤다. (DataFrame, 제거 수)를 돌려준다.
    """
    active = df[df["phase"].isin(["charge", "discharge"])]
    active_counts = active.groupby("cycle").size()
    bad_cycles = set(active_counts[active_counts < min_active_rows].index)
    # charge/discharge 행이 하나도 없는 사이클도 뺀다.
    all_cycles = set(df["cycle"].unique())
    active_cycles = set(active_counts.index)
    bad_cycles |= (all_cycles - active_cycles)

    if not bad_cycles:
        return df, 0
    df_clean = df[~df["cycle"].isin(bad_cycles)].copy().reset_index(drop=True)
    return df_clean, len(bad_cycles)


def _remove_zero_current_rest(df: pd.DataFrame) -> tuple:
    """rest 행 가운데 current_A가 정확히 0.0인 행을 제거한다.

    _fix_time_monotonicity 다음에 부른다. (DataFrame, 제거한 행 수)를 돌려준다.
    """
    mask = (df["phase"] == "rest") & (df["current_A"] == 0.0)
    n = int(mask.sum())
    if n == 0:
        return df, 0
    return df[~mask].copy().reset_index(drop=True), n


def _make_time_relative(df: pd.DataFrame) -> pd.DataFrame:
    """time_s에서 사이클마다 첫 값을 빼서 사이클별 상대 시간으로 바꾼다.

    TJU/CALCE 원본은 파일 또는 셀 전체 기준 누적 시간이라 이 변환이 필요하다. MIT/HUST는
    이미 사이클별 상대 시간이라 쓰지 않는다. _fix_time_monotonicity보다 먼저 부른다.
    """
    df = df.copy()
    first = df.groupby("cycle")["time_s"].transform("first")
    df["time_s"] = df["time_s"] - first
    return df


def _fix_time_monotonicity(df: pd.DataFrame) -> pd.DataFrame:
    """사이클 안에서 time_s가 뒤로 가는 구간을 눌러 단조 증가로 만든다.

    MIT 원본 타임스탬프는 분 단위 정밀도 때문에 사이클 안에서 시간이 뒤로 갈 때가 있다.
    누적 최댓값으로 바꿔 없앤다. 사이클 사이는 잇지 않으므로 사이클마다 시간이 새로 시작한다.
    """
    df = df.copy()
    for cyc in sorted(df["cycle"].unique()):
        mask = df["cycle"] == cyc
        t = df.loc[mask, "time_s"].values.astype(float)
        t = np.maximum.accumulate(t)
        df.loc[mask, "time_s"] = t
    return df


# ---------------------------------------------------------------------------
# MIT MAT 파싱 유틸 (top-level — Windows ProcessPoolExecutor 호환)
# ---------------------------------------------------------------------------

def _read_ref(f, ref):
    """HDF5 Reference가 가리키는 값을 1차원 float 배열로 읽는다."""
    data = f[ref][()]
    return np.atleast_1d(data.flatten()).astype(float)


def _load_summary_field(f, s_grp, key):
    """summary 그룹의 필드 하나를 1차원 float 배열로 읽는다.

    MATLAB은 필드를 두 가지로 저장한다. cell array면 (1, N) HDF5 Reference 배열이고,
    숫자 배열이면 값이 바로 들어 있다. 두 경우를 모두 처리한다.
    """
    raw  = s_grp[key][()]
    flat = raw.flatten()
    if len(flat) == 0:
        return np.array([], dtype=float)
    if isinstance(flat[0], h5py.Reference):
        return np.hstack([_read_ref(f, r) for r in flat]).astype(float)
    return flat.astype(float)


def _load_cycle_field(f, c_grp, field, j):
    """cycles 그룹에서 j번째 사이클의 필드 하나를 1차원 float 배열로 읽는다.

    (n_cycles, 1) Reference 배열이면 역참조하고, (n_cycles, n_points) 숫자 배열이면
    j번째 행을 쓴다.
    """
    raw  = c_grp[field][()]
    elem = raw[j, 0]
    if isinstance(elem, h5py.Reference):
        return _read_ref(f, elem)
    return np.atleast_1d(raw[j]).flatten().astype(float)


def _build_cell_df(cycle_nums, QD_arr, cycles_raw, policy):
    """MIT 셀 하나의 사이클별 원시 배열을 cycles DataFrame으로 만든다.

    time_s는 사이클 첫 값을 0으로 둔 상대 시간(초)이고, capacity_Ah는 summary의 QDischarge다.
    policy 인자는 쓰지 않는다.
    """
    rows = []
    for cyc_num, QD, raw in zip(cycle_nums, QD_arr, cycles_raw):
        cyc = int(cyc_num)
        if cyc == 0:   # 출고 진단 사이클은 뺀다
            continue

        I, V, T = raw["I"], raw["V"], raw["T"]
        t = raw["t"]

        n = len(V)
        if n == 0:
            continue

        phase = assign_phase(I)

        rows.append(pd.DataFrame({
            "cycle":         cyc,
            "time_s":        (t - t[0]) * 60.0,   # 분 → 초, 사이클 시작 기준
            "voltage_V":     V,
            "current_A":     I,
            "temperature_C": T,
            "capacity_Ah":   float(QD) if np.isfinite(QD) else np.nan,
            "phase":         phase,
        }))

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _parse_batch(args):
    """MAT 배치 파일 하나를 파싱해 셀별 원시 데이터를 돌려준다.

    Windows의 ProcessPoolExecutor가 pickle할 수 있도록 모듈 최상위에 둔다.
    파싱에 실패한 셀은 경고만 찍고 건너뛴다.

    Returns:
        (batch_key, {cell_key: {cycle_nums, QD_arr, cycle_life, policy, cycles_raw}}).
    """
    batch_key, mat_path_str, prefix = args
    mat_path = Path(mat_path_str)
    print(f"  [{batch_key}] 파싱 시작: {mat_path.name}", flush=True)

    result = {}
    with h5py.File(mat_path, "r") as f:
        batch_grp = f["batch"]
        num_cells = int(batch_grp["summary"].shape[0])
        print(f"  [{batch_key}] 총 셀 수: {num_cells}", flush=True)

        for i in range(num_cells):
            cell_key = f"{prefix}c{i}"
            try:
                cl_raw = float(_read_ref(f, batch_grp["cycle_life"][i, 0]).flat[0])
                cl     = int(cl_raw) if np.isfinite(cl_raw) else None

                pol_raw = f[batch_grp["policy_readable"][i, 0]][()]
                policy  = pol_raw.tobytes()[::2].decode("utf-8", errors="replace").strip("\x00")

                s_grp      = f[batch_grp["summary"][i, 0]]
                cycle_nums = _load_summary_field(f, s_grp, "cycle")
                QD_arr     = _load_summary_field(f, s_grp, "QDischarge")

                c_grp    = f[batch_grp["cycles"][i, 0]]
                n_cycles = int(c_grp["I"].shape[0])

                cycles_raw = [
                    {
                        "I":  _load_cycle_field(f, c_grp, "I",  j),
                        "V":  _load_cycle_field(f, c_grp, "V",  j),
                        "T":  _load_cycle_field(f, c_grp, "T",  j),
                        "t":  _load_cycle_field(f, c_grp, "t",  j),
                    }
                    for j in range(n_cycles)
                ]

                result[cell_key] = {
                    "cycle_nums":  cycle_nums,
                    "QD_arr":      QD_arr,
                    "cycle_life":  cl,
                    "policy":      policy,
                    "cycles_raw":  cycles_raw,
                }

                if (i + 1) % 10 == 0 or i + 1 == num_cells:
                    print(f"  [{batch_key}] {i+1}/{num_cells} 셀 완료", flush=True)

            except Exception as exc:
                print(f"  [WARN] {cell_key} 파싱 실패: {exc}", flush=True)
                traceback.print_exc()

    print(f"  [{batch_key}] 파싱 완료: {len(result)}개 셀", flush=True)
    return batch_key, result


def _process_and_save_mit(cell_key: str, cell_data: dict, batch_num: int,
                          out_dir: Path, raw_out_dir: Path,
                          is_deleted: bool = False,
                          df_extra: pd.DataFrame = None) -> dict:
    """MIT 셀 하나를 raw로 저장하고, 불량 셀이 아니면 정리해서 unified로 저장한다.

    Args:
        is_deleted: DELETE_CELLS에 든 셀이면 True. raw만 저장하고 빈 dict를 돌려준다.
        df_extra: batch2에서 이어진 사이클. 사이클 번호를 밀어서 뒤에 붙인다.

    Returns:
        요약 dict. unified에 저장하지 않았으면 빈 dict.
    """
    df = _build_cell_df(cell_data["cycle_nums"], cell_data["QD_arr"],
                        cell_data["cycles_raw"], cell_data["policy"])
    if df.empty:
        return {}

    # batch2에서 이어진 사이클을 batch1 마지막 사이클 다음 번호부터 붙인다.
    if df_extra is not None and not df_extra.empty:
        df_extra  = df_extra.copy()
        b1_last   = df["cycle"].max()
        b2_start  = df_extra["cycle"].min()
        df_extra["cycle"] = df_extra["cycle"] + (b1_last + 1 - b2_start)
        df = pd.concat([df, df_extra], ignore_index=True)

    # ── raw 저장 (이상치 제거 없음, DELETE_CELLS 포함) ──────────────────────
    # 아무 정리도 하지 않은 상태로 저장한다. 캐시 모드가 이 pkl에 같은 순서의 정리를 적용한다.
    save_cell(raw_out_dir, cell_key, {
        "cell_id":       cell_key,
        "dataset":       "MIT",
        "batch":         batch_num,
        "charge_policy": cell_data["policy"],
        "n_cycles":      df["cycle"].nunique(),
    }, df)

    # 불량 셀은 _1_data_unified에 저장하지 않는다.
    if is_deleted:
        return {}

    # rest만 있는 빈 사이클을 뺀다(MIT cycle 1의 초기화 흔적 등).
    df, n_empty = _remove_empty_cycles(df)
    if df.empty:
        return {}

    # 사이클 안에서 time_s가 뒤로 가는 구간을 고친다.
    df = _fix_time_monotonicity(df)

    # 전류가 0.0A인 rest 행을 뺀다.
    df, n_rest_removed = _remove_zero_current_rest(df)

    df, n_outliers = _remove_outlier_cycles(df)
    n_actual = df["cycle"].nunique()

    dis_caps  = (df[df["phase"] == "discharge"]
                 .groupby("cycle")["capacity_Ah"].first()
                 .dropna().sort_index())
    init_cap  = float(dis_caps.iloc[0])  if len(dis_caps) > 0 else np.nan
    final_cap = float(dis_caps.iloc[-1]) if len(dis_caps) > 0 else np.nan

    meta = {
        "cell_id":            cell_key,
        "dataset":            "MIT",
        "batch":              batch_num,
        "charge_policy":      cell_data["policy"],
        "cycle_life_raw":     cell_data["cycle_life"],
        "n_cycles":             n_actual,
        "n_empty_removed":      n_empty,
        "n_rest_removed":       n_rest_removed,
        "n_outliers_removed":   n_outliers,
        "init_cap_Ah":        round(init_cap,  4) if np.isfinite(init_cap)  else None,
        "final_cap_Ah":       round(final_cap, 4) if np.isfinite(final_cap) else None,
    }
    save_cell(out_dir, cell_key, meta, df.drop(columns=["temperature_C"], errors="ignore"))

    return {
        "cell_id":        cell_key,
        "n_cycles":       n_actual,
        "n_empty":        n_empty,
        "n_rest_removed": n_rest_removed,
        "n_outliers":     n_outliers,
        "init_cap_Ah":    round(init_cap,  4) if np.isfinite(init_cap)  else "",
        "final_cap_Ah":   round(final_cap, 4) if np.isfinite(final_cap) else "",
        "total_rows":     len(df),
    }


# ---------------------------------------------------------------------------
# MIT 변환 진입점
# ---------------------------------------------------------------------------

def convert_mit(out_root: Path, target_cell: str = None, n_workers: int = 3,
                no_cache: bool = False):
    """MIT 전체 셀을 변환하고 요약 CSV를 docs/에 쓴다.

    _0_data_raw/MIT/에 pkl이 있고 no_cache가 아니면 캐시 모드로 그 pkl만 다시 정리한다.
    아니면 MAT 배치 3개를 병렬로 파싱하고, batch2에서 이어진 셀을 batch1 셀에 붙여 저장한다.
    target_cell은 지원하지 않으며 줘도 전체를 변환한다.
    """
    out_dir = out_root / "MIT"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_out_dir = RAW_OUTPUT_ROOT / "MIT"

    if target_cell:
        print("[MIT] --cell 옵션은 MAT 변환에서 지원하지 않습니다 (전체 변환 진행)")

    # ── 캐시 확인 ─────────────────────────────────────────────────────────────
    raw_pkls  = sorted(raw_out_dir.glob("*.pkl")) if raw_out_dir.exists() else []
    use_cache = bool(raw_pkls) and not no_cache
    t0        = time.time()
    all_stats = []

    if use_cache:
        # ── 캐시 모드: _0_data_raw/MIT/ PKL → 이상치 제거 → _1_data_unified ────────
        print(f"\n=== MIT 캐시 모드: {len(raw_pkls)}개 셀  ({raw_out_dir}) ===")
        all_delete = {k for keys in DELETE_CELLS.values() for k in keys}
        # 이전 실행이 남긴 불량 셀의 unified 파일을 지운다.
        for key in sorted(all_delete):
            for ext in (".pkl", ".csv"):
                p = out_dir / f"{key}{ext}"
                if p.exists():
                    p.unlink()
        args_list = [
            (pkl.stem, str(out_dir), str(raw_out_dir), pkl.stem in all_delete)
            for pkl in raw_pkls
        ]
        records, _ = _run(args_list, _mit_cache_worker, "MIT cells (cache)", n_workers)
        all_stats  = [r for r in records if r]

    else:
        # ── 전체 변환 모드: MAT 파일 파싱 ────────────────────────────────────
        print("=== MAT 파일 확인 ===")
        tasks = []
        for batch_key, filename in MAT_FILES.items():
            mat_path = MIT_MAT_DIR / filename
            if not mat_path.exists():
                print(f"[ERROR] 파일 없음: {mat_path}")
                return
            size_gb = mat_path.stat().st_size / 1e9
            prefix  = "b" + batch_key[-1]
            print(f"  {batch_key}: {filename}  ({size_gb:.2f} GB)")
            tasks.append((batch_key, str(mat_path), prefix))

        n_parse = min(n_workers, len(tasks))
        print(f"\n=== 병렬 파싱 (workers={n_parse}) ===\n")

        raw_results = {}
        with ProcessPoolExecutor(max_workers=n_parse) as pool:
            futures = {pool.submit(_parse_batch, t): t[0] for t in tasks}
            for fut in as_completed(futures):
                bk, cell_dict = fut.result()
                raw_results[bk] = cell_dict
                print(f"  ✓ [{bk}] {len(cell_dict)}개 셀  ({time.time()-t0:.0f}s)", flush=True)

        batch1_raw = raw_results["batch1"]
        batch2_raw = raw_results["batch2"]
        batch3_raw = raw_results["batch3"]

        raw_out_dir.mkdir(parents=True, exist_ok=True)

        all_delete = {k for keys in DELETE_CELLS.values() for k in keys}
        print("\n=== _1_data_unified 제외 셀 (_0_data_raw에는 포함) ===")
        for key in sorted(all_delete):
            print(f"  {key}")
        for key in sorted(all_delete):
            for ext in (".pkl", ".csv"):
                p = out_dir / f"{key}{ext}"
                if p.exists():
                    p.unlink()
                    print(f"  기존 파일 삭제: {p.name}")

        print("\n=== Batch2 연속 셀 DataFrame 변환 ===")
        cont_dfs = {}
        for b1k, b2k in CONTINUING:
            if b2k not in batch2_raw:
                continue
            d = batch2_raw[b2k]
            df_b2 = _build_cell_df(d["cycle_nums"], d["QD_arr"],
                                    d["cycles_raw"], d["policy"])
            cont_dfs[b2k] = df_b2
            print(f"  {b2k}: {df_b2['cycle'].nunique()}개 사이클")
            del batch2_raw[b2k]

        print(f"\n=== DataFrame 변환 + 저장  (workers={n_workers}) ===")
        print(f"  raw     → {raw_out_dir}")
        print(f"  unified → {out_dir}\n")

        for batch_label, batch_raw, batch_num in [
            ("batch1", batch1_raw, 1),
            ("batch2", batch2_raw, 2),
            ("batch3", batch3_raw, 3),
        ]:
            print(f"--- {batch_label} ({len(batch_raw)}개 셀) ---")
            args_list = []
            for cell_key in sorted(batch_raw, key=lambda k: int(k[3:])):
                is_deleted = cell_key in all_delete
                df_extra = None
                if batch_num == 1:
                    df_extra = next((cont_dfs[b2k] for b1k, b2k in CONTINUING
                                     if cell_key == b1k and b2k in cont_dfs), None)
                args_list.append((cell_key, batch_raw[cell_key],
                                  batch_num, str(out_dir), str(raw_out_dir),
                                  is_deleted, df_extra))
            records, _ = _run(args_list, _mit_cell_worker, batch_label, n_workers)
            all_stats.extend(r for r in records if r)

    # ── 요약 (공통) ───────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    b1 = sum(1 for s in all_stats if s["cell_id"].startswith("b1"))
    b2 = sum(1 for s in all_stats if s["cell_id"].startswith("b2"))
    b3 = sum(1 for s in all_stats if s["cell_id"].startswith("b3"))
    mode = "캐시" if use_cache else "변환"

    print(f"\n=== MIT {mode} 완료 ===")
    print(f"  batch1: {b1}개  batch2: {b2}개  batch3: {b3}개  합계: {len(all_stats)}개")
    print(f"  총 소요시간: {elapsed//60:.0f}분 {elapsed%60:.0f}초")
    print(f"  저장 위치: {out_dir}")

    if all_stats:
        docs_dir = PROJECT_ROOT / "docs"
        docs_dir.mkdir(exist_ok=True)
        csv_path = docs_dir / "mit_conversion_summary.csv"
        pd.DataFrame(all_stats).sort_values("cell_id").to_csv(csv_path, index=False)
        print(f"  요약 CSV: {csv_path}")


# ---------------------------------------------------------------------------
# HUST 변환
# ---------------------------------------------------------------------------

def convert_hust_cell(pkl_path: Path, out_dir: Path, raw_out_dir: Path) -> dict:
    """HUST 셀 pkl 하나를 변환해 raw와 unified pkl을 저장하고 요약 dict를 돌려준다.

    phase는 Status 컬럼이 있으면 그 문자열로, 없으면 전류 부호로 정한다. 용량은 원본의
    사이클별 dq(mAh)를 Ah로 바꿔 쓴다. 온도는 30°C로 채운다. 사이클이 하나도 없으면
    빈 dict를 돌려준다.
    """
    with open(pkl_path, "rb") as f:
        raw = pickle.load(f)

    cell_id = pkl_path.stem
    inner   = raw[cell_id]
    dq_map  = {int(k): float(v) for k, v in inner["dq"].items()}
    data    = {int(k): v        for k, v in inner["data"].items()}

    rows        = []
    n_charge    = 0
    n_discharge = 0

    for cyc in sorted(data.keys()):
        df_cyc = data[cyc]
        if df_cyc is None or len(df_cyc) == 0:
            continue

        t_arr  = df_cyc["Time (s)"].values.astype(float)     if "Time (s)"     in df_cyc.columns else np.arange(len(df_cyc), dtype=float)
        v_arr  = df_cyc["Voltage (V)"].values.astype(float)  if "Voltage (V)"  in df_cyc.columns else np.full(len(df_cyc), np.nan)
        i_arr  = df_cyc["Current (mA)"].values.astype(float) / 1000.0 if "Current (mA)" in df_cyc.columns else np.zeros(len(df_cyc))
        cap_Ah = dq_map.get(cyc, np.nan) / 1000.0  # mAh → Ah

        # "discharge"라는 글자에 "charge"가 들어 있으므로 discharge를 먼저 검사한다.
        if "Status" in df_cyc.columns:
            phase = [
                "discharge" if "discharge" in str(s).lower() else
                "charge"    if "charge"    in str(s).lower() else "rest"
                for s in df_cyc["Status"]
            ]
        else:
            phase = assign_phase(i_arr)

        if any(p == "charge"    for p in phase): n_charge    += 1
        if any(p == "discharge" for p in phase): n_discharge += 1

        rows.append(pd.DataFrame({
            "cycle":         cyc,
            "time_s":        t_arr,
            "voltage_V":     v_arr,
            "current_A":     i_arr,
            "temperature_C": 30.0,
            "capacity_Ah":   cap_Ah,
            "phase":         phase,
        }))

    if not rows:
        return {}

    df = pd.concat(rows, ignore_index=True)

    # ── raw 저장 (이상치 제거 없음) ──────────────────────────────────────────
    save_cell(raw_out_dir, cell_id, {
        "cell_id":       cell_id,
        "dataset":       "HUST",
        "batch_id":      cell_id.split("-")[0],
        "n_cycles":      df["cycle"].nunique(),
        "temperature_C": 30.0,
    }, df)

    # ── 이상치 제거 후 _1_data_unified에 저장 ───────────────────────────────────
    df = _fix_time_monotonicity(df)
    df, n_rest_removed = _remove_zero_current_rest(df)
    df, n_outliers = _remove_outlier_cycles(df)

    meta = {
        "cell_id":            cell_id,
        "dataset":            "HUST",
        "batch_id":           cell_id.split("-")[0],
        "n_cycles":           df["cycle"].nunique(),
        "n_rest_removed":     n_rest_removed,
        "n_outliers_removed": n_outliers,
    }
    save_cell(out_dir, cell_id, meta, df.drop(columns=["temperature_C"], errors="ignore"))

    sorted_cycs = sorted(dq_map.keys())
    init_cap  = dq_map[sorted_cycs[0]]  / 1000.0 if sorted_cycs else np.nan
    final_cap = dq_map[sorted_cycs[-1]] / 1000.0 if sorted_cycs else np.nan

    return {
        "cell_id":          cell_id,
        "batch_id":         cell_id.split("-")[0],
        "total_cycles":     len(data),
        "charge_cycles":    n_charge,
        "discharge_cycles": n_discharge,
        "total_rows":       len(df),
        "init_cap_Ah":      round(init_cap,  4) if np.isfinite(init_cap)  else "",
        "final_cap_Ah":     round(final_cap, 4) if np.isfinite(final_cap) else "",
    }


def _mit_cell_worker(args):
    """MIT 셀 하나를 변환하는 병렬 작업 함수. ("ok", stats) 또는 ("err", 메시지)를 돌려준다.

    Windows의 ProcessPoolExecutor가 pickle할 수 있도록 모듈 최상위에 둔다. 아래 워커도 같다.
    """
    cell_key, cell_data, batch_num, out_dir_str, raw_out_dir_str, is_deleted, df_extra = args
    try:
        stats = _process_and_save_mit(cell_key, cell_data, batch_num,
                                      Path(out_dir_str), Path(raw_out_dir_str),
                                      is_deleted=is_deleted, df_extra=df_extra)
        return ("ok", stats)
    except Exception:
        return ("err", f"{cell_key}:\n{traceback.format_exc()}")


def _hust_worker(args):
    """HUST 셀 하나를 원본 pkl에서 변환하는 병렬 작업 함수."""
    pkl_path_str, out_dir_str, raw_out_dir_str = args
    try:
        stats = convert_hust_cell(Path(pkl_path_str), Path(out_dir_str), Path(raw_out_dir_str))
        return ("ok", stats)
    except Exception:
        return ("err", f"{Path(pkl_path_str).stem}:\n{traceback.format_exc()}")


def _mit_cache_worker(args):
    """캐시 모드 작업 함수. _0_data_raw/MIT/의 pkl을 정리해 _1_data_unified/MIT/에 저장한다.

    불량 셀은 건너뛴다. raw pkl에 cycle_life가 없어 meta의 cycle_life_raw는 None이 된다.
    """
    cell_key, out_dir_str, raw_out_dir_str, is_deleted = args
    try:
        if is_deleted:
            return ("ok", {})
        raw_pkl = Path(raw_out_dir_str) / f"{cell_key}.pkl"
        with open(raw_pkl, "rb") as f:
            raw = pickle.load(f)
        df       = raw["cycles"]
        meta_raw = raw["meta"]

        df, n_empty = _remove_empty_cycles(df)
        if df.empty:
            return ("ok", {})
        df = _fix_time_monotonicity(df)
        df, n_rest_removed = _remove_zero_current_rest(df)
        df, n_outliers = _remove_outlier_cycles(df)
        n_actual = df["cycle"].nunique()

        dis_caps = (df[df["phase"] == "discharge"]
                    .groupby("cycle")["capacity_Ah"].first()
                    .dropna().sort_index())
        init_cap  = float(dis_caps.iloc[0])  if len(dis_caps) > 0 else np.nan
        final_cap = float(dis_caps.iloc[-1]) if len(dis_caps) > 0 else np.nan

        meta = {
            "cell_id":            cell_key,
            "dataset":            "MIT",
            "batch":              meta_raw.get("batch"),
            "charge_policy":      meta_raw.get("charge_policy", ""),
            "cycle_life_raw":     None,
            "n_cycles":             n_actual,
            "n_empty_removed":      n_empty,
            "n_rest_removed":       n_rest_removed,
            "n_outliers_removed":   n_outliers,
            "init_cap_Ah":        round(init_cap,  4) if np.isfinite(init_cap)  else None,
            "final_cap_Ah":       round(final_cap, 4) if np.isfinite(final_cap) else None,
        }
        save_cell(Path(out_dir_str), cell_key, meta, df.drop(columns=["temperature_C"], errors="ignore"))
        return ("ok", {
            "cell_id":        cell_key,
            "n_cycles":       n_actual,
            "n_empty":        n_empty,
            "n_rest_removed": n_rest_removed,
            "n_outliers":     n_outliers,
            "init_cap_Ah":    round(init_cap,  4) if np.isfinite(init_cap)  else "",
            "final_cap_Ah":   round(final_cap, 4) if np.isfinite(final_cap) else "",
            "total_rows":     len(df),
        })
    except Exception:
        return ("err", f"{cell_key}:\n{traceback.format_exc()}")


def _hust_cache_worker(args):
    """캐시 모드 작업 함수. _0_data_raw/HUST/의 pkl을 정리해 _1_data_unified/HUST/에 저장한다."""
    cell_key, out_dir_str, raw_out_dir_str = args
    try:
        raw_pkl = Path(raw_out_dir_str) / f"{cell_key}.pkl"
        with open(raw_pkl, "rb") as f:
            raw = pickle.load(f)
        df       = raw["cycles"]
        meta_raw = raw["meta"]

        df = _fix_time_monotonicity(df)
        df, n_rest_removed = _remove_zero_current_rest(df)
        df, n_outliers = _remove_outlier_cycles(df)

        cyc_phases  = df.groupby("cycle")["phase"].apply(set)
        n_charge    = int(sum(1 for p in cyc_phases if "charge"    in p))
        n_discharge = int(sum(1 for p in cyc_phases if "discharge" in p))

        dis_caps = (df[df["phase"] == "discharge"]
                    .groupby("cycle")["capacity_Ah"].first()
                    .dropna().sort_index())
        init_cap  = float(dis_caps.iloc[0])  if len(dis_caps) > 0 else np.nan
        final_cap = float(dis_caps.iloc[-1]) if len(dis_caps) > 0 else np.nan

        meta = {
            "cell_id":            cell_key,
            "dataset":            "HUST",
            "batch_id":           meta_raw.get("batch_id", cell_key.split("-")[0]),
            "n_cycles":           df["cycle"].nunique(),
            "n_rest_removed":     n_rest_removed,
            "n_outliers_removed": n_outliers,
        }
        save_cell(Path(out_dir_str), cell_key, meta, df.drop(columns=["temperature_C"], errors="ignore"))
        return ("ok", {
            "cell_id":          cell_key,
            "batch_id":         meta_raw.get("batch_id", cell_key.split("-")[0]),
            "total_cycles":     df["cycle"].nunique(),
            "charge_cycles":    n_charge,
            "discharge_cycles": n_discharge,
            "total_rows":       len(df),
            "init_cap_Ah":      round(init_cap,  4) if np.isfinite(init_cap)  else "",
            "final_cap_Ah":     round(final_cap, 4) if np.isfinite(final_cap) else "",
        })
    except Exception:
        return ("err", f"{cell_key}:\n{traceback.format_exc()}")


# ---------------------------------------------------------------------------
# 공통 실행 헬퍼
# ---------------------------------------------------------------------------

def _run(args_list: list, worker_fn, desc: str, n_workers: int):
    """worker_fn을 args_list의 각 항목에 돌린다. n_workers가 1 이하면 순차, 아니면 병렬이다.

    worker_fn은 ("ok", payload) 또는 ("err", 메시지)를 돌려줘야 한다.

    Returns:
        (비어 있지 않은 payload 목록, 실패 수).
    """
    records = []
    errors  = 0

    if n_workers <= 1:
        for args in tqdm(args_list, desc=desc):
            status, payload = worker_fn(args)
            if status == "ok":
                if payload: records.append(payload)
            else:
                errors += 1
                print(f"\n  [ERR] {payload}")
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futures = {ex.submit(worker_fn, a): a for a in args_list}
            with tqdm(total=len(args_list), desc=desc) as pbar:
                for fut in as_completed(futures):
                    status, payload = fut.result()
                    if status == "ok":
                        if payload: records.append(payload)
                    else:
                        errors += 1
                        print(f"\n  [ERR] {payload}")
                    pbar.update(1)

    return records, errors




def convert_hust(out_root: Path, target_cell: str = None, n_workers: int = 4,
                 no_cache: bool = False):
    """HUST 셀 전부(또는 target_cell 하나)를 변환하고 요약 CSV를 docs/에 쓴다.

    _0_data_raw/HUST/에 pkl이 있고 no_cache가 아니면 캐시 모드로 그 pkl만 다시 정리한다.
    """
    out_dir     = out_root / "HUST"
    raw_out_dir = RAW_OUTPUT_ROOT / "HUST"

    # ── 캐시 확인 ─────────────────────────────────────────────────────────────
    raw_pkls  = sorted(raw_out_dir.glob("*.pkl")) if raw_out_dir.exists() else []
    use_cache = bool(raw_pkls) and not no_cache

    if use_cache:
        if target_cell:
            raw_pkls = [p for p in raw_pkls if p.stem == target_cell]
            if not raw_pkls:
                print(f"[HUST] 캐시에서 cell '{target_cell}' 없음")
                return
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[HUST] 캐시 모드: {len(raw_pkls)}개 셀  ({raw_out_dir})")
        print(f"  unified → {out_dir}")
        args_list = [(pkl.stem, str(out_dir), str(raw_out_dir)) for pkl in raw_pkls]
        records, errors = _run(args_list, _hust_cache_worker, "HUST cells (cache)", n_workers)

    else:
        pkl_files = sorted(
            HUST_PKL_DIR.glob("*.pkl"),
            key=lambda p: [int(x) for x in p.stem.split("-")]
        )
        if not pkl_files:
            print(f"[HUST] pkl 파일 없음: {HUST_PKL_DIR}")
            return
        if target_cell:
            pkl_files = [p for p in pkl_files if p.stem == target_cell]
            if not pkl_files:
                print(f"[HUST] cell '{target_cell}' 없음")
                return

        out_dir.mkdir(parents=True, exist_ok=True)
        raw_out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[HUST] {len(pkl_files)}개 셀 변환  (workers={n_workers})")
        print(f"  raw     → {raw_out_dir}")
        print(f"  unified → {out_dir}")

        args_list = [(str(p), str(out_dir), str(raw_out_dir)) for p in pkl_files]
        records, errors = _run(args_list, _hust_worker, "HUST cells", n_workers)

    print(f"  완료: {len(records)} 성공, {errors} 실패")
    if records:
        docs_dir = PROJECT_ROOT / "docs"
        docs_dir.mkdir(exist_ok=True)
        csv_path = docs_dir / "hust_conversion_summary.csv"
        pd.DataFrame(records).sort_values("cell_id").to_csv(csv_path, index=False)
        print(f"  요약 CSV: {csv_path}")


# ---------------------------------------------------------------------------

def main():
    """--dataset에 해당하는 변환기를 차례로 돌리고 대표 셀 그림을 그린다."""
    parser = argparse.ArgumentParser(description="MIT/HUST/TJU/CALCE → 통일 포맷 변환 (병렬 지원)")
    parser.add_argument("--dataset",      default=P.ACTIVE_DATASET,
                        choices=["mit", "hust", "tju", "calce", "all"])
    parser.add_argument("--output-root",  default=str(OUTPUT_ROOT))
    parser.add_argument("--workers",      type=int,
                        default=min(P.ACTIVE_WORKERS, os.cpu_count() or 1),
                        help=f"병렬 프로세스 수 (parameters.py 기본 "
                             f"{min(P.ACTIVE_WORKERS, os.cpu_count() or 1)})")
    parser.add_argument("--no-cache",     action="store_true",
                        help="캐시 무시 — _0_data_raw/ 가 있어도 원본 파일부터 재변환 "
                             "(MIT/HUST 전용 — TJU/CALCE는 원본 자체가 캐시 없이 매번 재변환)")
    args = parser.parse_args()

    out_root = Path(args.output_root)

    if args.dataset in ("mit", "all"):
        convert_mit(out_root, n_workers=args.workers,
                    no_cache=args.no_cache)

    if args.dataset in ("hust", "all"):
        convert_hust(out_root, n_workers=args.workers,
                     no_cache=args.no_cache)

    if args.dataset in ("tju", "all"):
        # convert_tju와 convert_calce는 이 모듈의 공용 유틸을 최상위에서 import한다.
        # 순환 import를 피하려고 여기서는 쓸 때 import한다.
        from convert_tju import convert_tju
        convert_tju(out_root, n_workers=args.workers)

    if args.dataset in ("calce", "all"):
        from convert_calce import convert_calce
        convert_calce(out_root, n_workers=args.workers)

    _plot_sample_cells(
        Path(__file__).resolve().parent / "outputs",
        out_root / "MIT",
        out_root / "HUST",
        out_root / "TJU",
        out_root / "CALCE",
    )


def _plot_sample_cells(out_dir: Path, mit_dir: Path, hust_dir: Path,
                        tju_dir: Path | None = None, calce_dir: Path | None = None) -> None:
    """데이터셋별 대표 셀의 전압·전류 프로파일과 용량 곡선을 out_dir에 그린다.

    대표 셀은 MIT b1c0, HUST 1-1, TJU CY25-05_1-#1, CALCE CS2_8이다. 그 pkl이 없으면
    폴더의 첫 pkl을 쓴다. 아직 변환하지 않아 폴더가 없는 데이터셋은 건너뛴다.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
        import matplotlib.colors as mcolors
    except ImportError:
        print("  [SKIP] matplotlib 없음")
        return

    for _f in ["Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"]:
        try:
            plt.rcParams["font.family"] = _f; break
        except Exception:
            continue
    plt.rcParams["axes.unicode_minus"] = False

    candidates = [("MIT", mit_dir, "b1c0"), ("HUST", hust_dir, "1-1")]
    if tju_dir is not None:
        candidates.append(("TJU", tju_dir, "CY25-05_1-#1"))
    if calce_dir is not None:
        candidates.append(("CALCE", calce_dir, "CS2_8"))

    samples = []
    for ds, d, cell in candidates:
        if not d.exists():
            continue
        p = d / f"{cell}.pkl"
        if not p.exists():
            p_list = sorted(d.glob("*.pkl"))
            if p_list:
                p = p_list[0]
            else:
                continue
        samples.append((ds, p))

    if not samples:
        print("  [SKIP] 대표 셀 PKL 없음")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    cmap = cm.RdYlGn_r

    for ds, pkl_path in samples:
        with open(pkl_path, "rb") as f:
            raw = pickle.load(f)
        meta = raw["meta"]
        df   = raw["cycles"]
        cell_id = meta.get("cell_id", pkl_path.stem)
        cycles  = sorted(df["cycle"].unique())
        n       = len(cycles)
        norm    = mcolors.Normalize(vmin=0, vmax=max(n - 1, 1))

        # 처음부터 끝까지 고른 간격으로 사이클을 최대 5개 고른다.
        n_show = min(5, n)
        rep    = [cycles[i] for i in np.linspace(0, n - 1, n_show, dtype=int)]

        fig, axes = plt.subplots(3, 1, figsize=(12, 9), constrained_layout=True)
        fig.suptitle(f"[Step 1 변환 결과]  {ds}: {cell_id}  ({n} cycles)",
                     fontsize=11, fontweight="bold")

        for ax, col, ylabel, title in [
            (axes[0], "voltage_V",  "Voltage (V)",  "전압 프로파일"),
            (axes[1], "current_A",  "Current (A)",  "전류 프로파일"),
        ]:
            for cyc in rep:
                rank = cycles.index(cyc)
                cdf  = df[df["cycle"] == cyc].sort_values("time_s")
                t_rel = (cdf["time_s"] - cdf["time_s"].iloc[0]) / 3600
                ax.plot(t_rel, cdf[col],
                        color=cmap(norm(rank)), lw=0.8, alpha=0.85,
                        label=f"cycle {cyc}")
            ax.set_ylabel(ylabel); ax.set_xlabel("Time within cycle (h)")
            ax.set_title(title); ax.grid(True, alpha=0.3)
        axes[0].legend(fontsize=8, loc="best")

        ax = axes[2]
        dis = df[df["phase"] == "discharge"]
        cap = dis.groupby("cycle")["capacity_Ah"].first().reindex(cycles)
        ax.scatter(cycles, cap.values,
                   c=[cmap(norm(i)) for i in range(n)], s=6, zorder=2)
        ax.plot(cycles, cap.values, color="gray", lw=0.5, alpha=0.5, zorder=1)
        ax.set_ylabel("Capacity (Ah)"); ax.set_xlabel("Cycle")
        ax.set_title("사이클별 방전 용량 (열화 곡선)"); ax.grid(True, alpha=0.3)

        sm = cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=axes, fraction=0.015, pad=0.01)
        cbar.set_label("Cycle rank", fontsize=9)
        cbar.set_ticks([0, n - 1])
        cbar.set_ticklabels([str(cycles[0]), str(cycles[-1])])

        out = out_dir / f"sample_{ds.lower()}.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  대표 셀 플롯: {out}")


if __name__ == "__main__":
    main()
