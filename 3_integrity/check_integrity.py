"""Step 3: Step 2가 만든 _4_data_hi/clean/{MIT,HUST,TJU,CALCE}/의 셀 pkl을 모두 검사한다.

문제는 ERROR(형식이 깨짐)와 WARN(값이 의심스러움)으로 나눠 기록한다. 데이터는 고치지 않는다.

검사 항목:
  [데이터셋 수준]
    파일 수가 기대값(MIT 123, HUST 77, TJU 55, CALCE 16)과 같은지 (WARN)

  [셀 수준]
    0. pkl을 읽을 수 있고 cycles DataFrame이 있는지 (ERROR)
    1. 컬럼 cell_id, cycle, segment_id, time_s, voltage_V, current_A, capacity_Ah가 있는지 (ERROR)
    2. cell_id 컬럼 값이 파일명과 같은지 (ERROR)
    3. segment_id가 사이클마다 0에서 시작하는지 (ERROR), 줄어드는 곳이 없는지 (WARN)
    4. capacity_Ah가 전부 NaN이 아닌지 (ERROR), 뒤쪽 1/4 평균이 앞쪽 1/4 평균보다 5% 넘게
       크지 않은지 (WARN). 사이클별 최댓값으로 본다.
    5. NaN이 50%를 넘는 컬럼이 없는지 (WARN)
    6. meta.n_cycles가 실제 사이클 수와 같은지 (WARN)

  [사이클 수준]
    7. 전압이 1.5V~4.5V 안에 있는지 (WARN)
    8. time_s가 뒤로 가지 않는지 (WARN)

출력:
  3_integrity/outputs/integrity_report.csv   셀별 요약 통계
  3_integrity/outputs/integrity_issues.csv   셀·사이클별 문제 목록(문제가 없으면 만들지 않는다)

사용:
  python 3_integrity/check_integrity.py --workers 4
"""

import pickle
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from data_directories import DATA_4_HI_ROOT  # pip install -e . 로 import 가능
import parameters as P  # noqa: E402 — 워커 수의 기본값
MIT_DIR   = DATA_4_HI_ROOT / "clean" / "MIT"
HUST_DIR  = DATA_4_HI_ROOT / "clean" / "HUST"
TJU_DIR   = DATA_4_HI_ROOT / "clean" / "TJU"
CALCE_DIR = DATA_4_HI_ROOT / "clean" / "CALCE"
OUT_DIR  = Path(__file__).resolve().parent / "outputs"

EXPECTED_COLS = {"cell_id", "cycle", "segment_id", "time_s",
                 "voltage_V", "current_A", "capacity_Ah"}

V_MIN, V_MAX = 1.5, 4.5   # 이 범위를 벗어난 전압은 측정 이상으로 본다


# ── 셀 단위 검사 ──────────────────────────────────────────────────────────────

def check_cell(pkl_path: Path) -> tuple:
    """셀 pkl 하나를 검사한다.

    Returns:
        (요약 dict, 문제 dict 목록). 문제가 없으면 목록이 비어 있다. pkl을 읽지 못하거나
        cycles DataFrame이 없으면 요약 dict가 비어 있다.
    """
    cell_id = pkl_path.stem
    issues  = []

    def _flag(severity, criterion, detail, cycle=None, dataset=""):
        """문제 하나를 issues에 더한다."""
        issues.append({
            "severity":  severity,
            "dataset":   dataset,
            "cell_id":   cell_id,
            "cycle":     cycle,
            "criterion": criterion,
            "detail":    detail,
        })

    try:
        with open(pkl_path, "rb") as f:
            raw = pickle.load(f)
    except Exception as e:
        _flag("ERROR", "load_fail", str(e))
        return {}, issues

    meta    = raw.get("meta", {}) if isinstance(raw, dict) else {}
    df      = raw.get("cycles") if isinstance(raw, dict) else raw
    dataset = meta.get("dataset", "")

    if df is None or not isinstance(df, pd.DataFrame):
        _flag("ERROR", "no_cycles_df", "cycles DataFrame 없음", dataset=dataset)
        return {}, issues

    # ── 1. 스키마 컬럼 ────────────────────────────────────────────────────────
    missing_cols = EXPECTED_COLS - set(df.columns)
    if missing_cols:
        _flag("ERROR", "missing_cols", f"컬럼 누락: {sorted(missing_cols)}", dataset=dataset)

    # ── 2. cell_id 일치 ───────────────────────────────────────────────────────
    if "cell_id" in df.columns:
        unique_cells = df["cell_id"].unique()
        if len(unique_cells) != 1 or str(unique_cells[0]) != cell_id:
            _flag("ERROR", "cell_id_mismatch",
                  f"df.cell_id={list(unique_cells)} ≠ 파일명={cell_id}", dataset=dataset)

    # ── 3. segment_id 유효성 ─────────────────────────────────────────────────
    if "segment_id" in df.columns and "cycle" in df.columns:
        seg_min_per_cycle = df.groupby("cycle")["segment_id"].min()
        bad_start = int((seg_min_per_cycle != 0).sum())
        if bad_start > 0:
            _flag("ERROR", "segment_id_start",
                  f"segment_id가 0에서 시작하지 않는 사이클: {bad_start}개", dataset=dataset)

        def _has_decrease(grp):
            return bool((grp["segment_id"].diff().dropna() < 0).any())
        bad_mono = int(df.groupby("cycle").apply(_has_decrease).sum())
        if bad_mono > 0:
            _flag("WARN", "segment_id_nonmono",
                  f"segment_id 감소하는 사이클: {bad_mono}개", dataset=dataset)

    # ── 4. capacity_Ah 유효성 ─────────────────────────────────────────────────
    cap_by_cyc = df.groupby("cycle")["capacity_Ah"].max()
    valid_caps = cap_by_cyc.dropna()

    if len(valid_caps) == 0:
        _flag("ERROR", "no_capacity", "capacity_Ah 전체 NaN", dataset=dataset)
    elif len(valid_caps) > 10:
        # 용량은 열화로 줄어야 한다. 뒤쪽 1/4 평균이 앞쪽 1/4 평균보다 5% 넘게 크면 알린다.
        first_q = valid_caps.iloc[:len(valid_caps) // 4].mean()
        last_q  = valid_caps.iloc[-len(valid_caps) // 4:].mean()
        if last_q > first_q * 1.05:
            _flag("WARN", "capacity_increasing",
                  f"용량 증가 추세: 초기 {first_q:.4f} → 말기 {last_q:.4f} Ah", dataset=dataset)

    # ── 5. NaN 비율 ───────────────────────────────────────────────────────────
    nan_ratio = df.isnull().mean()
    for col, ratio in nan_ratio.items():
        if ratio > 0.5:
            _flag("WARN", "high_nan", f"{col} NaN {ratio:.1%}", dataset=dataset)

    # ── 6. meta.n_cycles 불일치 ───────────────────────────────────────────────
    meta_n = meta.get("n_cycles")
    real_n = df["cycle"].nunique()
    if meta_n is not None and abs(meta_n - real_n) > 0:
        _flag("WARN", "cycle_count_mismatch",
              f"meta.n_cycles={meta_n} ≠ 실제 {real_n}", dataset=dataset)

    # ── 7~8. 사이클 단위 검사 ────────────────────────────────────────────────
    for cyc, grp in df.groupby("cycle"):
        # 7. 전압 범위
        v_cyc = grp["voltage_V"].dropna()
        if len(v_cyc) > 0:
            if v_cyc.max() > V_MAX:
                _flag("WARN", "voltage_high",
                      f"v_max={v_cyc.max():.3f}V > {V_MAX}V",
                      cycle=int(cyc), dataset=dataset)
            if v_cyc.min() < V_MIN:
                _flag("WARN", "voltage_low",
                      f"v_min={v_cyc.min():.3f}V < {V_MIN}V",
                      cycle=int(cyc), dataset=dataset)

        # 8. time_s 단조 증가 위반
        t = grp["time_s"].values
        if len(t) > 1 and np.any(np.diff(t) < 0):
            _flag("WARN", "time_nonmono", "time_s 단조 증가 위반",
                  cycle=int(cyc), dataset=dataset)

    v_all = df["voltage_V"].dropna()
    avg_segs_per_cycle = (
        float(df.groupby("cycle")["segment_id"].max().mean()) + 1
        if "segment_id" in df.columns else np.nan
    )
    return {
        "cell_id":             cell_id,
        "dataset":             dataset,
        "total_rows":          len(df),
        "n_cycles":            real_n,
        "avg_segs_per_cycle":  round(avg_segs_per_cycle, 2),
        "v_min":               float(v_all.min()) if len(v_all) else np.nan,
        "v_max":               float(v_all.max()) if len(v_all) else np.nan,
        "cap_init":            float(valid_caps.iloc[0])  if len(valid_caps) > 0 else np.nan,
        "cap_final":           float(valid_caps.iloc[-1]) if len(valid_caps) > 0 else np.nan,
    }, issues


# ── top-level worker (Windows ProcessPoolExecutor 호환) ──────────────────────

def _check_worker(pkl_path_str: str) -> tuple:
    """check_cell을 감싼 병렬 작업 함수. ("ok", (요약, 문제 목록)) 또는 ("err", 메시지)."""
    try:
        record, issues = check_cell(Path(pkl_path_str))
        return ("ok", (record, issues))
    except Exception:
        return ("err", Path(pkl_path_str).stem + ":\n" + traceback.format_exc())


# ── 디렉토리 단위 실행 ────────────────────────────────────────────────────────

def run_check(pkl_dir: Path, expected: int, label: str,
              n_workers: int = 1) -> tuple:
    """폴더의 모든 셀 pkl을 검사하고 요약을 콘솔에 찍는다.

    Args:
        expected: 기대하는 파일 수. 다르면 file_count_mismatch 경고를 더한다.
        label: 데이터셋 이름. 진행 표시와 경고에 쓴다.

    Returns:
        (셀별 요약 DataFrame, 문제 dict 목록).
    """
    files = sorted(pkl_dir.glob("*.pkl"))
    n = len(files)
    print(f"\n{'='*60}")
    print(f"  {label}  |  파일 수: {n}  (기대: {expected})")
    print(f"{'='*60}")

    all_issues = []
    if n != expected:
        all_issues.append({
            "severity": "WARN", "dataset": label, "cell_id": f"{label}_COUNT",
            "cycle": None, "criterion": "file_count_mismatch",
            "detail": f"파일 수 불일치: {n} ≠ {expected}",
        })

    records = []
    if n_workers <= 1:
        for p in tqdm(files, desc=label):
            r, iss = check_cell(p)
            if r: records.append(r)
            all_issues.extend(iss)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futures = {ex.submit(_check_worker, str(p)): p for p in files}
            with tqdm(total=len(files), desc=label) as pbar:
                for fut in as_completed(futures):
                    status, payload = fut.result()
                    if status == "ok":
                        r, iss = payload
                        if r: records.append(r)
                        all_issues.extend(iss)
                    else:
                        print(f"\n  [ERR] {payload}")
                    pbar.update(1)

    if not records:
        return pd.DataFrame(), all_issues

    df = pd.DataFrame(records)
    print(f"\n  총 데이터 행       : {df.total_rows.sum():,}")
    print(f"  셀별 사이클 수     : {df.n_cycles.min()} ~ {df.n_cycles.max()} (평균 {df.n_cycles.mean():.1f})")
    print(f"  사이클당 평균 세그먼트: {df.avg_segs_per_cycle.mean():.2f}")
    print(f"  전압 전체 범위     : {df.v_min.min():.3f} ~ {df.v_max.max():.3f} V")
    cap_v = df[df.cap_init.notna()]
    if len(cap_v) > 0:
        print(f"  초기 용량 범위     : {cap_v.cap_init.min():.4f} ~ {cap_v.cap_init.max():.4f} Ah")
        print(f"  최종 용량 범위     : {cap_v.cap_final.min():.4f} ~ {cap_v.cap_final.max():.4f} Ah")
    return df, all_issues


# ── 메인 ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse, os
    parser = argparse.ArgumentParser(description="_4_data_hi/clean PKL 무결성 검사")
    parser.add_argument("--workers", type=int,
                        default=min(P.ACTIVE_WORKERS, os.cpu_count() or 1),
                        help=f"병렬 프로세스 수 (parameters.py 기본 "
                             f"{min(P.ACTIVE_WORKERS, os.cpu_count() or 1)})")
    args = parser.parse_args()

    # 둘째 인자는 데이터셋별로 기대하는 셀 수다.
    df_mit,   issues_mit   = run_check(MIT_DIR,    123, "MIT",   args.workers)
    df_hust,  issues_hust  = run_check(HUST_DIR,    77, "HUST",  args.workers)
    df_tju,   issues_tju   = run_check(TJU_DIR,     55, "TJU",   args.workers)
    df_calce, issues_calce = run_check(CALCE_DIR,   16, "CALCE", args.workers)
    all_issues = issues_mit + issues_hust + issues_tju + issues_calce

    # ── 콘솔 요약 ─────────────────────────────────────────────────────────────
    issues_df = pd.DataFrame(all_issues) if all_issues else pd.DataFrame()
    errors    = issues_df[issues_df["severity"] == "ERROR"] if len(issues_df) else pd.DataFrame()
    warns     = issues_df[issues_df["severity"] == "WARN"]  if len(issues_df) else pd.DataFrame()

    print(f"\n{'='*60}")
    print("  이상 탐지 결과")
    print(f"{'='*60}")

    if len(errors) > 0:
        print(f"\n  [ERROR] {len(errors)}건")
        for _, row in errors.iterrows():
            cyc_str = f"  cycle={row.cycle}" if pd.notna(row.cycle) else ""
            print(f"    ✗ {row.cell_id}{cyc_str}  [{row.criterion}]  {row.detail}")
    else:
        print("\n  [ERROR] 없음 ✓")

    if len(warns) > 0:
        print(f"\n  [WARN] {len(warns)}건")
        for criterion, grp in warns.groupby("criterion"):
            n_cells  = grp["cell_id"].nunique()
            n_cycles = grp["cycle"].notna().sum()
            print(f"    △ {criterion}: 셀 {n_cells}개  사이클 {n_cycles}건")
    else:
        print("  [WARN] 없음 ✓")

    print(f"\n  총합: ERROR {len(errors)}건 / WARN {len(warns)}건")

    # ── CSV 저장 ──────────────────────────────────────────────────────────────
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    report_df = pd.concat([df_mit, df_hust, df_tju, df_calce], ignore_index=True)
    report_path = OUT_DIR / "integrity_report.csv"
    report_df.to_csv(report_path, index=False)

    if len(issues_df) > 0:
        issues_sorted = issues_df.sort_values(
            ["severity", "dataset", "cell_id", "cycle", "criterion"],
            na_position="first"
        )
        issues_path = OUT_DIR / "integrity_issues.csv"
        issues_sorted.to_csv(issues_path, index=False)
        print(f"\n  저장: {report_path}")
        print(f"  저장: {issues_path}")
    else:
        print(f"\n  저장: {report_path}")
        print("  이상 없음 — integrity_issues.csv 미생성")
