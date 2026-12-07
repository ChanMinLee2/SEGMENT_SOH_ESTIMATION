"""세그멘터 q_frac_ref의 기준 전하량 오차 모델을 설정 조건별로 그려 비교한다.

조건마다 (ref_lag, offset_amp, calibration_period)를 따로 주고, 예시 셀의 방전 사이클에 대해
QFracRefSegmenter._normalizer()가 돌려주는 기준 전하량 q_ref를 계산한다. Step 4 데이터 폴더
두 개(예: lag-0에 offset 없음, lag-1에 offA-5mA)와 같은 설정 조합을 그대로 넣어 볼 수 있다.

센서 영점오차 항은 사이클 소요 시간에 비례하므로 dt가 필요하다(common/scenario/q_frac_ref.py
모듈 docstring의 "오차 noise"). Step 4 추출 결과에는 dt가 없어서 _4_data_hi/clean의 전류와
시간을 직접 읽어 계산한다.

그림은 셀마다 한 행이다. 왼쪽은 기준 전하량(오차 전, 오차 후, 그 사이클의 실제 방전량)이고
오른쪽은 조건별 상대 오차(%)다. 조건별 통계는 CSV로도 쓴다.

출력: 3_integrity/outputs/qfref_noise_{mode}_noise{N}pct_{조건 이름들}.png, ..._stats.csv

사용:
  python 3_integrity/plot_qfref_noise_offset.py
  python 3_integrity/plot_qfref_noise_offset.py --conditions "기존:0:0,신규:1:0.005"
  python 3_integrity/plot_qfref_noise_offset.py --ref-lag 1 --offset-amps 0,0.005   # 모든 조건에 같은 ref_lag
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

for _font_name in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Gulim"):
    if _font_name in {f.name for f in matplotlib.font_manager.fontManager.ttflist}:
        matplotlib.rcParams["font.family"] = _font_name
        break
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["axes.formatter.use_mathtext"] = False

from common.scenario.q_frac_ref import QFracRefSegmenter  # pip install -e . 로 import 가능
from data_directories import DATA_4_HI_ROOT

CLEAN_DIR = DATA_4_HI_ROOT / "clean"
OUT_DIR = Path(__file__).resolve().parent / "outputs"

EXAMPLE_CELLS = [
    ("MIT", "b1c0"), ("MIT", "b2c0"), ("MIT", "b3c0"),
    ("HUST", "1-1"), ("HUST", "1-2"), ("HUST", "1-3"),
    # TJU는 온도 그룹(25/35/45°C)마다 하나씩 골랐다. CALCE는 Step 4 추출에 남는 13셀 가운데
    # CS2와 CX2 대표 하나씩, 그리고 txt와 xlsx가 섞인 셀 하나(CX2_16)다.
    ("TJU", "CY25-05_1-#1"), ("TJU", "CY35-05_1-#1"), ("TJU", "CY45-05_1-#1"),
    ("CALCE", "CS2_33"), ("CALCE", "CX2_34"), ("CALCE", "CX2_16"),
]

_PHASE_POS = 0.01
_PHASE_NEG = -0.01

# 조건 순서대로 색을 준다. offset_amp가 같은 조건이 여럿일 수 있어(재보정 유무 등) 값이 아니라
# 순서로 고른다.
_COND_COLORS = ["#4C72B0", "#C44E52", "#55A868", "#DD8452", "#8172B2", "#937860"]


def _load_discharge_per_cycle(cell_pkl: Path) -> list[tuple[int, np.ndarray]]:
    """셀의 방전 구간을 사이클별 (cycle, dt, q_cum) 목록으로 읽는다. q_cum은 누적 방전량(Ah)이다.

    _4_data_hi/clean에는 phase 컬럼이 없어 전류가 -0.01A 미만인 행을 방전으로 본다
    (4_hi_analysis/logics.py의 _add_phase와 같은 기준). 방전 행이 30개 미만이거나 방전량이
    0.05Ah 미만인 사이클은 뺀다.
    """
    raw = pd.read_pickle(cell_pkl)
    df = raw["cycles"] if isinstance(raw, dict) else raw
    out = []
    for cyc, grp in df.groupby("cycle"):
        if int(cyc) == 0:
            continue
        cur = grp["current_A"].to_numpy(dtype=float)
        dis_mask = cur < _PHASE_NEG
        dis = grp.loc[dis_mask].sort_values("time_s")
        if len(dis) < 30:
            continue
        t = dis["time_s"].to_numpy(dtype=float)
        i_mag = np.abs(dis["current_A"].to_numpy(dtype=float))
        dt = np.clip(np.diff(t, prepend=t[0]), 0, None)
        q_cum = np.cumsum(i_mag * dt) / 3600.0
        if len(q_cum) == 0 or q_cum[-1] < 0.05:
            continue
        out.append((int(cyc), dt, q_cum))
    return out


def _parse_offset_amps(raw: str) -> list[float]:
    """콤마로 나눈 문자열 "0,0.005"를 float 목록으로 바꾼다."""
    return [float(x) for x in raw.split(",") if x.strip() != ""]


def _parse_conditions(raw: str) -> list[tuple[str, int, float, "int | None"]]:
    """--conditions 문자열을 (label, ref_lag, offset_amp, calib_period) 목록으로 바꾼다.

    형식은 "label:ref_lag:offset_amp[:calib_period],..."이다. calib_period를 빼거나 비워 두면
    None(재보정 없음)이다.
    """
    out = []
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = chunk.split(":")
        label, ref_lag_s, offset_s = parts[0], parts[1], parts[2]
        calib_s = parts[3] if len(parts) > 3 else ""
        calib_period = int(calib_s) if calib_s.strip() != "" else None
        out.append((label, int(ref_lag_s), float(offset_s), calib_period))
    return out


def main() -> None:
    """조건 목록을 만들고, 예시 셀마다 조건별 기준 전하량과 오차를 그려 그림과 CSV로 쓴다."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conditions", type=str, default=None,
                        help='조건별 "label:ref_lag:offset_amp[:calib_period]" 콤마 구분 목록 '
                             '(예: "기존:0:0,신규:1:0.005:100" — calib_period 생략 시 재보정 없음). '
                             '주면 --ref-lag/--offset-amps/--calibration-period 무시')
    parser.add_argument("--ref-lag", type=int, default=1,
                        help="[--conditions 없을 때만] 모든 조건 공통 ref_lag (기본 1)")
    parser.add_argument("--noise-amp", type=float, default=0.03,
                        help="레퍼런스 노이즈 최대 진폭, 분수 (기본 0.03=±3%%, 고정)")
    parser.add_argument("--noise-mode", type=str, default="ou", choices=["ou"])   # 세그멘터가 "ou"만 받는다
    parser.add_argument("--noise-period", type=float, default=200.0)
    parser.add_argument("--offset-amps", type=str, default="0,0.005",
                        help="[--conditions 없을 때만] 비교할 offset_amp 목록(A 단위), 콤마 구분")
    parser.add_argument("--calibration-period", type=int, default=100, dest="calibration_period",
                        help="[--conditions 없을 때만] --offset-amps 중 0이 아닌 최댓값 기준으로 "
                             "'+calib{period}(신규)' 조건을 자동 추가한다 — 실제 프로덕션 레시피"
                             "(offset+min_pts5+calib100)를 반영. 0 또는 음수면 이 조건을 추가하지 "
                             "않음(기존 2조건 비교로 복귀).")
    parser.add_argument("--calibration-mode", type=str, default="drift_only", dest="calibration_mode",
                        choices=["drift_only", "full"],
                        help="[--conditions 없을 때만] 위 자동 추가 조건의 calibration_mode (기본 drift_only)")
    parser.add_argument("--ref-seed", type=int, default=20260805)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.conditions:
        conditions = _parse_conditions(args.conditions)
    else:
        offset_amps = _parse_offset_amps(args.offset_amps)
        conditions = [
            (("offset=0(기존)" if a == 0 else f"offset={a*1000:.0f}mA"), args.ref_lag, a, None)
            for a in offset_amps
        ]
        # 실제로 쓰는 설정(offset + 재보정)도 비교에 넣는다. offset_amps에 0이 아닌 값이 있으면
        # 그 최댓값에 재보정을 더한 조건을 하나 추가한다.
        _nonzero = [a for a in offset_amps if a > 0]
        if _nonzero and args.calibration_period and args.calibration_period > 0:
            _a = max(_nonzero)
            conditions.append((
                f"offset={_a*1000:.0f}mA+calib{args.calibration_period}(신규)",
                args.ref_lag, _a, args.calibration_period,
            ))

    fig, axes = plt.subplots(len(EXAMPLE_CELLS), 2, figsize=(14, 4 * len(EXAMPLE_CELLS)), squeeze=False)
    stats_rows: list[dict] = []

    for row, (ds, cell_id) in enumerate(EXAMPLE_CELLS):
        cell_pkl = CLEAN_DIR / ds / f"{cell_id}.pkl"
        if not cell_pkl.exists():
            print(f"[스킵] 없음: {cell_pkl}")
            continue
        per_cycle = _load_discharge_per_cycle(cell_pkl)
        if not per_cycle:
            print(f"[스킵] 유효 방전 사이클 없음: {cell_id}")
            continue
        cycles = np.array([c for c, _, _ in per_cycle])

        ax_l, ax_r = axes[row]
        q_dis_raw = np.array([q[-1] for _, _, q in per_cycle])

        for idx, (label, ref_lag, offset_amp, calib_period) in enumerate(conditions):
            seg = QFracRefSegmenter(
                n2=0.20, n_seg=6,   # q_ref만 보므로 세그먼트 배치는 결과와 무관하다
                ref_lag=ref_lag, noise_amp=args.noise_amp,
                noise_mode=args.noise_mode, noise_period_cycles=args.noise_period,
                ref_seed=args.ref_seed, offset_amp=offset_amp,
                calibration_period=calib_period, calibration_mode=args.calibration_mode,
            )
            # _normalizer는 오차를 얹은 값만 돌려준다. 방금 쓴 오차 비율(_last_noise)로 나눠
            # 오차 전 값을 되찾는다. direction=-1은 방전이다.
            key = (str(cell_id), -1)
            q_ref = np.empty(len(per_cycle))
            q_ref_raw = np.empty(len(per_cycle))
            for k, (cyc, dt, q_cum) in enumerate(per_cycle):
                q_ref_val = seg._normalizer(-1, cell_id, cyc, q_cum, dt)
                noise_frac = seg._last_noise[key]
                q_ref[k] = q_ref_val
                q_ref_raw[k] = q_ref_val / (1.0 + noise_frac)

            noise_pct = (q_ref / q_ref_raw - 1.0) * 100.0
            color = _COND_COLORS[idx % len(_COND_COLORS)]
            calib_tag = f", calib={calib_period}({args.calibration_mode})" if calib_period else ""
            label_full = f"{label}(lag={ref_lag}, offset={offset_amp*1000:.0f}mA{calib_tag})"
            ax_r.plot(cycles, noise_pct, color=color, lw=1.1,
                      label=f"{label_full} (mean={noise_pct.mean():+.2f}%p, std={noise_pct.std():.2f}%p, "
                            f"max|.|={np.abs(noise_pct).max():.2f}%p)")
            ax_l.plot(cycles, q_ref, color=color, lw=0.9, ls="--", alpha=0.85, label=f"노이즈 후 ({label_full})")
            ax_l.plot(cycles, q_ref_raw, color=color, lw=1.0, ls=":", alpha=0.6,
                      label=f"노이즈 전 (q_ref_raw, {label})")

            stats_rows.append({
                "dataset": ds, "cell_id": cell_id, "condition": label, "ref_lag": ref_lag,
                "noise_mode": args.noise_mode, "noise_amp": args.noise_amp,
                "offset_amp": offset_amp,
                "calibration_period": calib_period if calib_period else "",
                "calibration_mode": args.calibration_mode if calib_period else "",
                "n_cycles": len(per_cycle),
                "noise_pct_mean": float(noise_pct.mean()), "noise_pct_std": float(noise_pct.std()),
                "noise_pct_min": float(noise_pct.min()), "noise_pct_max": float(noise_pct.max()),
                "noise_pct_absmax": float(np.abs(noise_pct).max()),
            })
            print(f"[통계] [{ds}] {cell_id}  {label_full}  mean={noise_pct.mean():+.3f}%p  "
                  f"std={noise_pct.std():.3f}%p  범위=[{noise_pct.min():+.2f}, {noise_pct.max():+.2f}]%p")

        ax_l.plot(cycles, q_dis_raw, color="gray", lw=1.0, alpha=0.5, label="실측 q_dis (그 사이클 자신)")
        ax_l.set_title(f"[{ds}] {cell_id} — 레퍼런스 용량 (Ah)")
        ax_l.set_xlabel("사이클"); ax_l.set_ylabel("Ah")
        ax_l.legend(fontsize=8)

        ax_r.axhline(0, color="gray", ls=":", lw=1)
        ax_r.set_title(f"[{ds}] {cell_id} — 조건별 비교 (%)")
        ax_r.set_xlabel("사이클"); ax_r.set_ylabel("노이즈 (%)")
        ax_r.legend(fontsize=7, loc="upper right")

    cond_tag = "-".join(c[0] for c in conditions)
    cond_desc = ", ".join(
        f"{c[0]}(lag={c[1]},off={c[2]*1000:g}mA" + (f",calib={c[3]}" if c[3] else "") + ")"
        for c in conditions
    )
    fig.suptitle(f"q_frac_ref 조건별 비교 (mode={args.noise_mode}, noise_amp=±{args.noise_amp*100:.0f}%, "
                 f"period={args.noise_period:.0f}cyc)\n{cond_desc}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = OUT_DIR / f"qfref_noise_{args.noise_mode}_noise{int(args.noise_amp*100)}pct_{cond_tag}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[완료] {out_path}")

    stats_df = pd.DataFrame(stats_rows)
    stats_path = OUT_DIR / f"qfref_noise_{args.noise_mode}_noise{int(args.noise_amp*100)}pct_{cond_tag}_stats.csv"
    stats_df.to_csv(stats_path, index=False, encoding="utf-8-sig")
    print(f"[완료] {stats_path}")
    print("\n[요약] 조건별 전 셀 평균(사이클 단위 평균의 평균):")
    print(stats_df.groupby("condition")[["noise_pct_mean", "noise_pct_std", "noise_pct_absmax"]].mean().to_string())


if __name__ == "__main__":
    main()
