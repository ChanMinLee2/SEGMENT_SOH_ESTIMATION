"""CALCE CS2/CX2(LCO) 원본을 공통 형식 pkl로 변환한다.

공용 유틸은 convert_unified에서 가져오고, CALCE 고유 파싱은 이 파일에 둔다.

출처: CALCE(Univ. of Maryland), https://calce.umd.edu/battery-data.
CS2(1.1Ah)와 CX2(1.35Ah)는 둘 다 LCO다. 0.5C CC로 4.2V까지 충전한 뒤 CV(0.05A 컷오프),
방전 컷오프는 2.7V다. 인용:
  He, W., Williard, N., Osterman, M., Pecht, M. (2011). Journal of Power Sources,
  196(23), 10314-10321.

셀 하나가 폴더 하나이고, 그 안에 시험 날짜별 파일이 여러 개 있다
(예: CS2_8_1_19_10.txt는 2010-01-19 시험). 파일 형식은 셀과 날짜에 따라 둘로 갈린다.

  (A) Arbin 표준 export(.xlsx, "Channel_*" 시트). CALCE_META.txt가 설명하는 형식이다.
      컬럼: Cycle_Index, Test_Time(s), Current(A), Voltage(V), Discharge_Capacity(Ah), ...
      - Current(A)는 부호가 있다(+충전, -방전).
      - Cycle_Index는 파일마다 1로 리셋된다.
      - Discharge_Capacity(Ah)는 사이클마다 리셋되지 않고 파일 전체에 걸쳐 누적된다.
        그래서 사이클 안의 (최댓값 - 최솟값)을 그 사이클의 방전량으로 쓴다.
        CALCE_META.txt의 "사이클별 최댓값이 그 사이클의 용량"은 이 형식에 맞지 않는다.

  (B) 원시 채널 덤프(.txt, 탭 구분). CALCE_META.txt에 설명이 없는 형식이다.
      컬럼: Time, Status code, Status category, ..., mV, mA, ..., Capacity, ...
      - Cycle_Index가 없다. mA 부호(+충전, -방전)로 phase를 정하고, 충전이 아닌 상태에서
        충전으로 넘어가는 지점을 사이클 경계로 삼는다.
      - Capacity는 사이클마다 0으로 리셋된다. 단위는 문서에 없다. /1000(mAh)이면 CS2의
        최댓값이 정격의 9%인 약 0.1Ah가 되고, /100이면 약 1.0Ah로 정격에 맞아 /100을 쓴다.
        공식 문서가 없는 추정값이다.
      - 알려진 한계: (B)만 있는 셀(CS2_8, CS2_21, CX2_31)은 재구성한 사이클이 수 분짜리
        조각이다(예: CS2_8 cycle 1은 270초, 완전 사이클이면 약 2시간). 전류·시간 적분
        방전량이 capacity_Ah의 1.8~2.3%뿐이라, Step 4 추출의 불완전 사이클 기준
        (q_local < capacity_Ah × 0.30, 4_hi_analysis/logics.py)에 전부 걸려 빠진다.
        Step 1~3 산출물은 만들어지지만 Step 4 데이터에는 16셀 중 13셀만 남는다.
        고치려면 (B) 형식의 공식 문서가 필요하다.

  한 셀 폴더에 (A)와 (B)가 섞인 경우도 있다(CX2_16, CX2_33). 파일명의 날짜로 정렬해
  시간순으로 잇고, 각 파일의 로컬 사이클 번호(두 형식 모두 1부터 시작)에 누적 오프셋을
  더해 셀 전체 기준 사이클 번호를 만든다.

사용:
  python convert_calce.py --workers 4
  python convert_calce.py --cell CS2_8
"""

from __future__ import annotations

import argparse
import re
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
CALCE_ROOT = EXTERNAL_DATA_ROOT / "_0_data_raw" / "CALCE"
# 이 폴더에는 CALCE가 아닌 것(data_transfer.py, excel/ 등)도 섞여 있어 셀 폴더 이름만 고른다.
_CELL_DIR_RE = re.compile(r"^(CS2|CX2)_\d+$")

NOMINAL_CAPACITY_AH = {"CS2": 1.1, "CX2": 1.35}  # calce.umd.edu/battery-data 명시값


def _cell_chemistry_group(cell_name: str) -> str:
    return "CS2" if cell_name.startswith("CS2") else "CX2"


def _calce_date_key(path: Path, cell_name: str) -> tuple[int, int, int]:
    """파일명 "{cell_name}_{M}_{D}_{YY}"에서 (year, month, day) 정렬 키를 만든다.

    일부 .txt는 셀 폴더명과 대소문자가 다르다(CX2_16 폴더의 "cx2_16_..."). 그래서
    대소문자를 무시하고 접두사를 벗긴다. 날짜 뒤에 "_self discharge test" 같은 설명이
    붙어도 앞의 세 토큰만 쓰므로 영향이 없다.
    """
    stem = path.stem
    prefix = cell_name + "_"
    if stem.lower().startswith(prefix.lower()):
        remainder = stem[len(prefix):]
    else:
        remainder = stem
    parts = remainder.split("_")

    def _leading_int(token: str) -> int:
        # "CS2_21_7_9b_10.txt"(일="9b"), "cx2_33_7_6_10second.txt"(연="10second")처럼
        # 숫자 뒤에 글자가 붙은 파일명이 있어 앞쪽 숫자만 쓴다.
        m = re.match(r"\d+", token)
        if not m:
            raise ValueError(f"날짜 토큰에서 숫자를 찾을 수 없음: {token!r} (path={path})")
        return int(m.group())

    month, day, yy = _leading_int(parts[0]), _leading_int(parts[1]), _leading_int(parts[2])
    year = 2000 + yy if yy < 100 else yy
    return (year, month, day)


def _parse_calce_xlsx(path: Path) -> pd.DataFrame:
    """Arbin 표준 export(.xlsx) 파일 하나를 읽는다.

    cycle은 그 파일 안에서 1부터 시작하는 로컬 번호다. 셀 전체 기준 오프셋은 호출부가 더한다.
    읽을 시트나 Cycle_Index 컬럼이 없으면 빈 DataFrame을 돌려준다.
    """
    xl = pd.ExcelFile(path)
    sheet_name = next((s for s in xl.sheet_names if s.startswith("Channel")), None)
    if sheet_name is None:
        return pd.DataFrame()
    raw = xl.parse(sheet_name)
    if raw.empty or "Cycle_Index" not in raw.columns:
        return pd.DataFrame()

    cycle      = raw["Cycle_Index"].astype(float).round().astype(int).values
    time_s     = raw["Test_Time(s)"].values.astype(float)
    voltage_V  = raw["Voltage(V)"].values.astype(float)
    current_A  = raw["Current(A)"].values.astype(float)
    dis_cap_Ah = raw["Discharge_Capacity(Ah)"].values.astype(float)

    phase = assign_phase(current_A)
    df = pd.DataFrame({
        "cycle": cycle, "time_s": time_s, "voltage_V": voltage_V,
        "current_A": current_A, "phase": phase, "_dis_cap_Ah": dis_cap_Ah,
    })
    # Discharge_Capacity(Ah)는 파일 전체 누적값이다(cycle 2의 최솟값이 cycle 1의 최댓값과
    # 같다). 그래서 사이클 안의 최댓값 - 최솟값을 그 사이클의 방전량으로 쓴다.
    grp = df.groupby("cycle")["_dis_cap_Ah"]
    df["capacity_Ah"] = grp.transform("max") - grp.transform("min")
    return df.drop(columns=["_dis_cap_Ah"])


_MIN_LOCAL_CYCLE_ROWS = 100  # CS2_8에서 진짜 사이클은 200~500행, 노이즈가 만든
                             # 가짜 사이클은 대부분 10행 미만이다.


def _merge_short_local_cycles(cycle_arr: np.ndarray, min_rows: int) -> np.ndarray:
    """행 수가 min_rows 미만인 로컬 사이클을 바로 앞 사이클에 합치고 번호를 다시 매긴다.

    _parse_calce_txt는 전류 부호로 사이클을 나누므로, 휴지 구간의 노이즈가 충전 판정
    임계값(+0.01A)을 잠깐 넘으면 가짜 사이클이 생긴다(CS2_8에서 1410개 중 78개가 10행 미만).
    그런 조각을 직전 사이클에 합친다. 맨 앞 사이클은 합칠 대상이 없어 짧아도 그대로 둔다.
    """
    if len(cycle_arr) == 0:
        return cycle_arr
    unique_cycles = sorted(set(cycle_arr.tolist()))
    counts = {c: int((cycle_arr == c).sum()) for c in unique_cycles}
    remap: dict[int, int] = {}
    prev_kept = None
    for c in unique_cycles:
        if counts[c] < min_rows and prev_kept is not None:
            remap[c] = prev_kept
        else:
            remap[c] = c
            prev_kept = c
    merged = np.array([remap[c] for c in cycle_arr])
    # 합친 뒤 빈 번호가 없도록 1부터 다시 매긴다.
    renumber = {c: i + 1 for i, c in enumerate(sorted(set(merged.tolist())))}
    return np.array([renumber[c] for c in merged])


def _parse_calce_txt(path: Path) -> pd.DataFrame:
    """원시 채널 덤프(.txt) 파일 하나를 읽고, 전류 부호로 로컬 사이클 번호를 만든다.

    mV 또는 mA 컬럼이 없으면 빈 DataFrame을 돌려준다.
    """
    raw = pd.read_csv(path, sep="\t")
    raw = raw.loc[:, ~raw.columns.astype(str).str.startswith("Unnamed")]
    if raw.empty or "mV" not in raw.columns or "mA" not in raw.columns:
        return pd.DataFrame()

    time_s    = raw["Time"].values.astype(float)
    voltage_V = raw["mV"].values.astype(float) / 1000.0
    current_A = raw["mA"].values.astype(float) / 1000.0
    cap_raw   = raw["Capacity"].values.astype(float) if "Capacity" in raw.columns else np.zeros(len(raw))

    phase = np.array(assign_phase(current_A))
    # 충전이 아닌 상태에서 충전으로 넘어가는 행이 새 사이클의 시작이다.
    is_new_cycle = (phase == "charge") & (np.roll(phase, 1) != "charge")
    if len(phase) > 0:
        is_new_cycle[0] = (phase[0] == "charge")
    cycle_local = np.cumsum(is_new_cycle)
    cycle_local[cycle_local == 0] = 1  # 첫 충전보다 앞선 행은 cycle 1에 넣는다
    cycle_local = _merge_short_local_cycles(cycle_local, _MIN_LOCAL_CYCLE_ROWS)

    df = pd.DataFrame({
        "cycle": cycle_local, "time_s": time_s, "voltage_V": voltage_V,
        "current_A": current_A, "phase": phase, "_cap_raw": cap_raw,
    })
    # Capacity의 단위는 문서에 없다. CS2_8(정격 1.1Ah)의 사이클별 최댓값이 약 100이므로
    # /100을 써야 약 1.0Ah로 정격에 맞는다. 추정값이다(모듈 docstring 참고).
    df["capacity_Ah"] = df.groupby("cycle")["_cap_raw"].transform("max") / 100.0
    return df.drop(columns=["_cap_raw"])


def convert_calce_cell(cell_dir: Path, out_dir: Path, raw_out_dir: Path) -> dict:
    """셀 폴더 하나를 변환해 raw와 unified pkl을 저장하고 요약 dict를 돌려준다.

    파일을 날짜순으로 읽어 사이클 번호를 이어 붙인다. 파싱에 실패한 파일은 건너뛴다.
    남는 데이터가 없으면 빈 dict를 돌려준다.
    """
    cell_name = cell_dir.name  # 예: "CS2_8"
    files = [p for p in cell_dir.iterdir() if p.suffix.lower() in (".txt", ".xlsx")]
    if not files:
        return {}
    files.sort(key=lambda p: _calce_date_key(p, cell_name))

    global_offset = 0
    parts: list[pd.DataFrame] = []
    n_files_txt = n_files_xlsx = n_files_failed = 0
    for f in files:
        try:
            if f.suffix.lower() == ".xlsx":
                df_local = _parse_calce_xlsx(f)
                n_files_xlsx += 1
            else:
                df_local = _parse_calce_txt(f)
                n_files_txt += 1
        except Exception:
            n_files_failed += 1
            print(f"  [경고] {f} 파싱 실패, 스킵:\n{traceback.format_exc()}")
            continue
        if df_local.empty:
            continue
        df_local = df_local.copy()
        df_local["cycle"] = df_local["cycle"] + global_offset
        global_offset = int(df_local["cycle"].max())
        parts.append(df_local)

    if not parts:
        return {}
    df = pd.concat(parts, ignore_index=True)

    # ── raw 저장 (이상치 제거 없음) ──────────────────────────────────────────
    save_cell(raw_out_dir, cell_name, {
        "cell_id": cell_name, "dataset": "CALCE",
        "chemistry_group": _cell_chemistry_group(cell_name),
        "nominal_capacity_Ah": NOMINAL_CAPACITY_AH[_cell_chemistry_group(cell_name)],
        "n_cycles": df["cycle"].nunique(),
        "n_files_txt": n_files_txt, "n_files_xlsx": n_files_xlsx,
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
        "cell_id":            cell_name,
        "dataset":            "CALCE",
        "chemistry_group":    _cell_chemistry_group(cell_name),
        "n_cycles":           df["cycle"].nunique(),
        "n_rest_removed":     n_rest_removed,
        "n_outliers_removed": n_outliers,
    }
    save_cell(out_dir, cell_name, meta, df)

    return {
        "cell_id":       cell_name,
        "chemistry":     _cell_chemistry_group(cell_name),
        "n_files_txt":   n_files_txt,
        "n_files_xlsx":  n_files_xlsx,
        "n_files_failed": n_files_failed,
        "total_cycles":  df["cycle"].nunique(),
        "total_rows":    len(df),
        "init_cap_Ah":   round(init_cap,  4) if np.isfinite(init_cap)  else "",
        "final_cap_Ah":  round(final_cap, 4) if np.isfinite(final_cap) else "",
    }


def _calce_worker(args):
    """셀 하나를 변환하는 병렬 작업 함수. ("ok", stats) 또는 ("err", 메시지)를 돌려준다.

    Windows의 ProcessPoolExecutor가 pickle할 수 있도록 모듈 최상위에 둔다.
    """
    cell_dir_str, out_dir_str, raw_out_dir_str = args
    try:
        stats = convert_calce_cell(Path(cell_dir_str), Path(out_dir_str), Path(raw_out_dir_str))
        return ("ok", stats)
    except Exception:
        return ("err", f"{Path(cell_dir_str).name}:\n{traceback.format_exc()}")


def convert_calce(out_root: Path, target_cell: str | None = None, n_workers: int = 4) -> None:
    """CALCE 셀 폴더 전부(또는 target_cell 하나)를 변환하고 요약 CSV를 docs/에 쓴다."""
    out_dir    = out_root / "CALCE"
    raw_out_dir = RAW_OUTPUT_ROOT / "CALCE"

    cell_dirs = sorted(
        p for p in CALCE_ROOT.iterdir() if p.is_dir() and _CELL_DIR_RE.match(p.name)
    )
    if not cell_dirs:
        print(f"[CALCE] 셀 폴더 없음: {CALCE_ROOT}")
        return
    if target_cell:
        cell_dirs = [p for p in cell_dirs if p.name == target_cell]
        if not cell_dirs:
            print(f"[CALCE] cell '{target_cell}' 없음")
            return

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[CALCE] {len(cell_dirs)}개 셀 변환  (workers={n_workers})")
    print(f"  raw     → {raw_out_dir}")
    print(f"  unified → {out_dir}")

    args_list = [(str(p), str(out_dir), str(raw_out_dir)) for p in cell_dirs]
    records, errors = _run(args_list, _calce_worker, "CALCE cells", n_workers)

    print(f"  완료: {len(records)} 성공, {errors} 실패")
    if records:
        docs_dir = PROJECT_ROOT / "docs"
        docs_dir.mkdir(exist_ok=True)
        csv_path = docs_dir / "calce_conversion_summary.csv"
        pd.DataFrame(records).sort_values("cell_id").to_csv(csv_path, index=False)
        print(f"  요약 CSV: {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="CALCE(CS2/CX2, LCO) → 통일 포맷 변환")
    parser.add_argument("--output-root", default=str(OUTPUT_ROOT))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cell", default=None, help="단일 셀만 변환 (예: 'CS2_8')")
    args = parser.parse_args()
    convert_calce(Path(args.output_root), target_cell=args.cell, n_workers=args.workers)


if __name__ == "__main__":
    main()
