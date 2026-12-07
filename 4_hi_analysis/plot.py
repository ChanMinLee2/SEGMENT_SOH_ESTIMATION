"""Step 4의 그림 함수 모음.

두 묶음이 있다.

1. 결과 그림. _plot_step4_from_result_dir(step_dir)가 step_4_result/ 폴더의 manifest.json과
   correlation.csv를 읽고, 매니페스트가 가리키는 wide df로 상관 히트맵, 상위 HI 산점도,
   대표 셀 추이, 세그먼트별 HI 추이와 오버레이를 그려 같은 폴더에 저장한다.
   hi_correlation.py의 main()이 끝에서 부르고, 폴더만 있으면 따로 다시 돌릴 수도 있다.
2. 진단 그림. 전처리 전 원본(_1_data_unified)을 읽어 셀 하나나 사이클 하나를 그린다.
   STEP4_DIAG_PLOTS에 번호로 등록돼 있고 이렇게 실행한다:
       python 4_hi_analysis/plot.py <번호>
   번호 말고는 CLI 인자가 없다. 데이터셋, 셀, 사이클은 parameters.py의 FIXED_STEP4_DIAG_*에서
   읽는다.

HI 그룹과 라벨(hi_groups, hi_labels, hi_group_tag)은 모듈 전역에 두지 않고 함수 인자로 받는다.
세그먼트 이름에 따라 실행마다 만들어지는 값이라서다. hi_correlation.py는 import하지 않는다.
logics.py는 build_hi_groups 때문에 import한다.

함수 이름 규칙:
  - 그림 함수는 모두 `_plot_step4_`로 시작한다. 한 그림 함수가 부르는 패널 함수는 한 단계까지다.
  - 계산과 로드 헬퍼는 `_compute_step4_*`, `_load_step4_*`다.
  - 데이터셋 색은 DATASET_COLORS만 쓴다. 함수 안에 색 딕셔너리를 새로 만들지 않는다.
"""

import argparse
import json
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import parameters as P
from data_directories import EXTERNAL_DATA_ROOT
from utils.hi_schema import STAT_KEYS, DIFF_KEYS, LFP_KEYS, MORPH_KEYS
import logics as L

_HERE = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE.parent

# 한국어 폰트를 모듈을 읽을 때 한 번 정한다.
for _font in ["Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"]:
    try:
        plt.rcParams["font.family"] = _font; break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

# 결과 그림에 쓰는 대표 셀. 2_preprocess/preprocess.py의 SAMPLE_IDS와 같은 셀이다.
SAMPLE_CELL_IDS = {"MIT": "b1c0", "HUST": "1-1", "TJU": "CY25-05_1-#1", "CALCE": "CS2_8"}
DATASET_CMAPS   = {"MIT": "Blues", "HUST": "Oranges", "TJU": "Greens", "CALCE": "Purples"}
DATASET_COLORS  = {"MIT": "#1f77b4", "HUST": "#d55e00", "TJU": "#2ca02c", "CALCE": "#9467bd"}
# 그림 제목에 적는 DATASET_COLORS의 색 이름.
DATASET_COLOR_NAMES = {"MIT": "파란", "HUST": "주황", "TJU": "초록", "CALCE": "보라"}
# 오버레이 그림의 데이터셋별 선 모양. MIT와 TJU는 실선, HUST와 CALCE는 점선이다.
DATASET_LINESTYLE = {"MIT": "-", "HUST": "--", "TJU": "-", "CALCE": "--"}

# ─────────────────────────────────────────────────────────────────────────────
# Step4 진단 그림 공용.
# 진단 그림은 _4_data_hi/clean(전처리 후)이 아니라 _1_data_unified(전처리 전 원본)를 읽는다.
# 전처리에서 걸러질 사이클을 원본 곡선 위에 표시하려는 것이다.
def _resolve_step4_dataset_dir(dataset: str) -> Path:
    """데이터셋의 _1_data_unified 원본 폴더를 돌려준다.

    로컬(PROJECT_ROOT)에 없으면 외부 드라이브(EXTERNAL_DATA_ROOT)의 경로를 준다.
    2_preprocess/preprocess.py의 _resolve_unified_src와 같은 규칙이다.
    """
    local = PROJECT_ROOT / "_1_data_unified" / dataset
    if local.exists():
        return local
    return EXTERNAL_DATA_ROOT / "_1_data_unified" / dataset
STEP4_OUTLIER_CSV = PROJECT_ROOT / "2_preprocess" / "outputs" / "shape_outlier_report.csv"
STEP4_MANUAL_OUTLIER_CSV = PROJECT_ROOT / "2_preprocess" / "manual_outliers.csv"
STEP_DIR = _HERE  # 진단 그림 저장 위치의 부모(4_hi_analysis/cell/, 4_hi_analysis/segment/)

CYCLE_RANK_CMAP = "RdYlGn_r"  # 사이클 진행을 나타내는 색. 초기는 초록, 말기는 빨강

# pyplot의 전역 상태("현재 figure")는 스레드 안전하지 않다.
# _plot_step4_dataset_cell_cycle_overlay가 여러 셀을 스레드로 동시에 그릴 때 이 락으로
# 그림 생성부터 저장까지만 한 번에 하나씩 하게 한다. 데이터 로드와 계산은 병렬로 돈다.
# 락이 없으면 RendererAgg 오류가 난다.
_STEP4_PLOT_LOCK = threading.Lock()

# 진단 그림 3번(_plot_step4_cycle_segments) 전용 배경 밴드.
# q_frac 0.4와 0.7에서 나눈 3구간 스케치다. 세그멘터 q_frac_ref의 실제 세그먼트와는 무관하다.
_STEP4_SEG_BOUNDS = [0.0, 0.4, 0.7, 1.0]
STEP4_CHG_ZONE_COLORS = [
    ("#f9e79f", "Chg SoC 0~30%"),
    ("#a9dfbf", "Chg SoC 30~60%"),
    ("#aed6f1", "Chg SoC 60~100%"),
]
STEP4_DIS_ZONE_COLORS = [
    ("#aed6f1", "Dis SoC 60~100%"),
    ("#a9dfbf", "Dis SoC 30~60%"),
    ("#f9e79f", "Dis SoC 0~30%"),
]

# 진단 그림 4번(_plot_step4_axis_aware_cycle_segments) 전용 색 계열.
# 방향마다 계열 하나를 쓴다(scenario_id 0=충전은 Blues, 1=방전은 Oranges). 같은 방향 안의
# 세그먼트는 위치 순서대로 옅은 색에서 진한 색으로 칠한다.
_STEP4_SEG_CMAPS = [plt.cm.Blues, plt.cm.Oranges, plt.cm.Greens,
                    plt.cm.Purples, plt.cm.Reds, plt.cm.YlOrBr]


def _plot_step4_correlation_heatmap_panel(ax, keys, title, corr_df, hi_labels: dict, datasets=("MIT", "HUST")):
    """HI 키 묶음 하나의 상관 히트맵을 ax에 그린다. 행은 데이터셋, 열은 HI다.

    HI는 데이터셋 평균 |ρ|가 큰 순서로 놓는다.

    Returns:
        (이미지 객체, 정렬된 HI 키 목록). corr_df에 해당 키가 없으면 (None, []).
    """
    avail = [k for k in keys if k in corr_df.index]
    if not avail:
        ax.set_title(title, fontsize=8); ax.axis("off"); return None, []
    order = (
        corr_df.loc[avail].abs().mean(axis=1)
        .fillna(0).sort_values(ascending=False).index.tolist()
    )
    datasets = list(datasets)
    hm = corr_df.loc[order, datasets].values

    im = ax.imshow(hm.T, aspect="auto", cmap="RdYlGn",
                   vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([hi_labels.get(k, k) for k in order],
                       rotation=38, ha="right", fontsize=7)
    ax.set_yticks(range(len(datasets)))
    ax.set_yticklabels(datasets, fontsize=9, fontweight="bold")
    ax.set_title(title, fontsize=8, pad=4, fontweight="bold")
    for xi, k in enumerate(order):
        for yi, ds in enumerate(datasets):
            val = hm[xi, yi]
            txt = f"{val:.2f}" if np.isfinite(val) else "N/A"
            ax.text(xi, yi, txt, ha="center", va="center",
                    fontsize=6,
                    color="white" if abs(val) > 0.65 else "black",
                    fontweight="bold")
    return im, order


def _plot_step4_correlation(corr_df: pd.DataFrame, df: pd.DataFrame,
                     out_path: Path, hi_groups: dict, hi_labels: dict,
                     hi_group_tag: dict, n_top: int = 4, datasets: list | None = None):
    """상관 히트맵과 상위 HI 산점도를 한 그림(hi_correlation.png)으로 저장한다.

    위쪽은 세그먼트 이름(chg, dis)마다 한 행이고 행마다 Stat, Diff, LFP 히트맵 3개다.
    맨 아래 행은 평균 |ρ|가 큰 HI n_top개의 HI-용량 산점도다(데이터셋별 한 줄).
    """
    datasets = list(datasets) if datasets is not None else ["MIT", "HUST"]
    df = df.copy()
    df["dataset"] = df["dataset"].replace("MIT_MAT", "MIT")

    # ── 레이아웃: 세그먼트 행 n_segs개 + 산점도 행 1개 ────────────────────
    # 세그먼트 행은 [Stat | Diff | LFP] 패널 3개다.
    _segs_for_plot = [k.split(" — ")[0] for k in hi_groups if k.endswith("— Stat")]
    n_segs = len(_segs_for_plot)
    n_seg_hi = n_segs * (len(STAT_KEYS) + len(DIFF_KEYS) + len(LFP_KEYS) + len(MORPH_KEYS))
    fig = plt.figure(figsize=(44, 14 + 7 * n_segs))
    fig.suptitle(
        f"Health Indicator Spearman ρ  ─  {n_seg_hi} HIs (Segment)",
        fontsize=13, fontweight="bold", y=0.999,
    )
    gs_main = gridspec.GridSpec(
        n_segs + 1, 1, figure=fig,
        height_ratios=[1.0] * n_segs + [2.0],
        hspace=0.60,
    )

    # ── 행 0..n_segs-1: 세그먼트별 히트맵 3개 ─────────────────────────────
    seg_rows = [
        (seg, seg, row_idx)
        for row_idx, seg in enumerate(_segs_for_plot)
    ]
    ref_im = None
    for seg, seg_title, row_idx in seg_rows:
        gs_seg = gridspec.GridSpecFromSubplotSpec(
            1, 3, subplot_spec=gs_main[row_idx], wspace=0.06)
        for ci, cat in enumerate(["Stat", "Diff", "LFP"]):
            ax_s = fig.add_subplot(gs_seg[ci])
            im_s, _ = _plot_step4_correlation_heatmap_panel(
                ax_s,
                hi_groups[f"{seg} — {cat}"],
                f"{seg_title}  [{cat}]",
                corr_df,
                hi_labels,
                datasets=datasets,
            )
            if im_s is not None and ref_im is None:
                ref_im = im_s

    # ── 공유 컬러바. 이 시점의 fig.get_axes()는 모두 히트맵이다(산점도는 아직 없다) ──
    if ref_im is not None:
        cbar = plt.colorbar(ref_im, ax=fig.get_axes(), shrink=0.25, pad=0.01)
        cbar.set_label("Spearman ρ", fontsize=10)

    # ── 마지막 행(인덱스 n_segs): 상위 HI 산점도 ─────────────────────────
    abs_mean = corr_df.abs().mean(axis=1).fillna(0).sort_values(ascending=False)
    top_his  = abs_mean.index[:n_top].tolist()

    gs_sc = gridspec.GridSpecFromSubplotSpec(
        len(datasets), n_top, subplot_spec=gs_main[n_segs], hspace=0.52, wspace=0.30)
    cmaps  = DATASET_CMAPS
    colors = DATASET_COLORS

    for ci, hi_key in enumerate(top_his):
        for ri, ds in enumerate(datasets):
            ax = fig.add_subplot(gs_sc[ri, ci])
            sub = df[df["dataset"] == ds][[hi_key, "capacity_Ah", "cycle"]].dropna()
            if len(sub) == 0:
                ax.text(0.5, 0.5, "No data", ha="center", va="center",
                        transform=ax.transAxes, fontsize=8)
                ax.set_title(f"{hi_labels.get(hi_key, hi_key)}  [{ds}]", fontsize=8)
                continue
            cyc_n = ((sub["cycle"] - sub["cycle"].min()) /
                     max(sub["cycle"].max() - sub["cycle"].min(), 1))
            ax.scatter(sub[hi_key], sub["capacity_Ah"],
                       c=cyc_n, cmap=cmaps[ds],
                       s=1.5, alpha=0.35, linewidths=0, rasterized=True)
            if len(sub) > 20:
                coef  = np.polyfit(sub[hi_key], sub["capacity_Ah"], 1)
                x_lin = np.linspace(sub[hi_key].min(), sub[hi_key].max(), 200)
                ax.plot(x_lin, np.polyval(coef, x_lin),
                        "-", color=colors[ds], lw=1.8, alpha=0.9)
            rho     = corr_df.loc[hi_key, ds] if hi_key in corr_df.index else np.nan
            rho_str = f"ρ={rho:.3f}" if np.isfinite(rho) else "ρ=N/A"
            lbl     = hi_labels.get(hi_key, hi_key)
            tag     = hi_group_tag.get(hi_key, "")
            ax.set_title(f"{lbl}  [{ds}]\n[{tag}]  {rho_str}", fontsize=7, pad=3)
            ax.set_xlabel(lbl, fontsize=6)
            ax.set_ylabel("Capacity (Ah)", fontsize=6)
            ax.tick_params(labelsize=5)

    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    print(f"  저장: {out_path}")
    plt.close()


def _plot_step4_sample_hi_trend(df: pd.DataFrame, corr_df: pd.DataFrame, out_dir: Path,
                     hi_labels: dict, hi_group_tag: dict,
                     datasets: list | None = None) -> None:
    """대표 셀에서 평균 |ρ| 상위 HI 4개의 사이클별 추이를 sample_hi_trend.png로 저장한다.

    행은 데이터셋(대표 셀 하나씩), 열은 HI다. 점 색은 용량이다.
    """
    datasets = list(datasets) if datasets is not None else ["MIT", "HUST"]
    SAMPLES = {ds: SAMPLE_CELL_IDS[ds] for ds in datasets}
    CMAPS   = {ds: DATASET_CMAPS[ds] for ds in datasets}

    df_p = df.copy()
    df_p["dataset"] = df_p["dataset"].replace("MIT_MAT", "MIT")

    abs_mean = corr_df.abs().mean(axis=1).fillna(0).sort_values(ascending=False)
    top4     = abs_mean.index[:4].tolist()
    n_ds     = len(SAMPLES)

    fig, axes = plt.subplots(n_ds, 4, figsize=(16, n_ds * 3.5),
                              squeeze=False, constrained_layout=True)
    fig.suptitle("[Step 4 HI 추출 결과]  대표 셀 상위 HI 사이클 추이",
                 fontsize=11, fontweight="bold")

    for ri, (ds, cell) in enumerate(SAMPLES.items()):
        sub = df_p[(df_p["dataset"] == ds) & (df_p["cell_id"] == cell)].sort_values("cycle")
        for ci, hi_key in enumerate(top4):
            ax = axes[ri, ci]
            if len(sub) == 0 or hi_key not in sub.columns:
                ax.text(0.5, 0.5, "No data", ha="center", va="center",
                        transform=ax.transAxes, fontsize=9); continue
            valid = sub[["cycle", hi_key, "capacity_Ah"]].dropna()
            if len(valid) < 3:
                ax.text(0.5, 0.5, "No data", ha="center", va="center",
                        transform=ax.transAxes, fontsize=9); continue
            cap_range = valid["capacity_Ah"].max() - valid["capacity_Ah"].min()
            c_norm = (valid["capacity_Ah"] - valid["capacity_Ah"].min()) / max(cap_range, 1e-9)
            ax.scatter(valid["cycle"], valid[hi_key],
                       c=c_norm, cmap=CMAPS[ds], s=8, alpha=0.8)
            rho = corr_df.loc[hi_key, ds] if (
                hi_key in corr_df.index and ds in corr_df.columns) else np.nan
            rho_str = f"ρ={rho:.3f}" if np.isfinite(rho) else "ρ=N/A"
            lbl = hi_labels.get(hi_key, hi_key)
            tag = hi_group_tag.get(hi_key, "")
            title = f"{lbl}  [{tag}]\n{rho_str}" if ri == 0 else f"{lbl}  [{tag}]"
            ax.set_title(title, fontsize=8, fontweight="bold")
            ax.set_xlabel("Cycle", fontsize=7)
            ax.set_ylabel(lbl, fontsize=7)
            ax.tick_params(labelsize=6)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "sample_hi_trend.png"
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    print(f"  저장: {out_path}")
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# 세그먼트별 HI 열화 추이 / 방향 오버레이
# ─────────────────────────────────────────────────────────────────────────────

_CAT_PREFIXES = ("stat_", "diff_", "lfp_", "morph_")

# 카테고리별 (그룹 이름, 그림 제목, 저장 파일 이름). 추이 그림용과 오버레이 그림용이다.
CATEGORIES = [
    ("Stat",  "카테고리 A: 통계 기반 (S01–S20)",         "hi_segment_trend_stat.png"),
    ("Diff",  "카테고리 B: 미분 기반 (D01–D20)",         "hi_segment_trend_diff.png"),
    ("LFP",   "카테고리 C: LFP 특징 기반 (L01–L20)",    "hi_segment_trend_lfp.png"),
    ("Morph", "카테고리 D: 형태학적 거리 (M01–M06)",    "hi_segment_trend_morph.png"),
]
OVERLAY_CATEGORIES = [
    ("Stat",  "카테고리 A: 통계 기반 (S01–S20)",         "hi_overlay_stat.png"),
    ("Diff",  "카테고리 B: 미분 기반 (D01–D20)",         "hi_overlay_diff.png"),
    ("LFP",   "카테고리 C: LFP 특징 기반 (L01–L20)",    "hi_overlay_lfp.png"),
    ("Morph", "카테고리 D: 형태학적 거리 (M01–M06)",    "hi_overlay_morph.png"),
]

# 방향별 색. dis는 파랑 계열, chg는 주황 계열이다. 같은 방향의 이름이 여럿이면 차례로 쓴다.
_DIS_SHADES = ["#AED6F1", "#5DADE2", "#2471A3", "#1A5276", "#0E3460",
               "#7FB3D3", "#3498DB", "#1F618D"]
_CHG_SHADES = ["#FAD7A0", "#F0A500", "#E67E22", "#CA6F1E", "#7D3C98",
               "#F5CBA7", "#DC7633", "#A04000"]


def _compute_step4_plain_label(key: str) -> str:
    """HI 열 이름에서 카테고리 접두사와 방향 접미사(_chg, _dis)를 떼어 짧은 라벨을 만든다.

    stat_v_mean_cw_dis → v_mean_cw
    lfp_inflect_v_chg  → inflect_v
    """
    for prefix in _CAT_PREFIXES:
        if key.startswith(prefix):
            without_prefix = key[len(prefix):]
            for sfx in ("_chg", "_dis"):
                if without_prefix.endswith(sfx):
                    return without_prefix[: -len(sfx)]
            return without_prefix
    return key


def _compute_step4_seg_meta(hi_groups: dict, category: str) -> tuple:
    """hi_groups에서 그 카테고리의 세그먼트 이름 목록과 그림용 색, 라벨을 만든다.

    세그먼트 이름은 지금 chg, dis 둘이다. 이름이 dis로 시작하면 파랑, chg로 시작하면 주황이다.

    Returns:
        (seg_order, seg_row_bg, seg_row_label, scen_colors, scen_labels).
        seg_order는 hi_groups에 나온 순서의 세그먼트 이름 목록.
        seg_row_bg는 행 배경색 목록, seg_row_label은 행 라벨 목록(세그먼트 이름 그대로).
        scen_colors는 {세그먼트 이름: 색}, scen_labels는 {세그먼트 이름: 범례 라벨}.
        해당 카테고리가 없으면 모두 비어 있다.
    """
    seg_order = list(dict.fromkeys(
        g.split(" — ")[0] for g in hi_groups if f" — {category}" in g
    ))
    if not seg_order:
        return [], [], [], {}, {}

    dis_segs = [s for s in seg_order if s.startswith("dis")]
    chg_segs = [s for s in seg_order if s.startswith("chg")]

    seg_row_bg    = ["#eaf4fb" if s.startswith("dis") else "#fef5eb" for s in seg_order]
    seg_row_label = seg_order[:]

    scen_colors: dict[str, str] = {}
    scen_labels: dict[str, str] = {}
    for i, s in enumerate(dis_segs):
        scen_colors[s] = _DIS_SHADES[i % len(_DIS_SHADES)]
        scen_labels[s] = s
    for i, s in enumerate(chg_segs):
        scen_colors[s] = _CHG_SHADES[i % len(_CHG_SHADES)]
        scen_labels[s] = s

    return seg_order, seg_row_bg, seg_row_label, scen_colors, scen_labels


def _plot_step4_segment_hi_trend_panel(ax, df, hi_key):
    """HI 열 하나의 용량 대비 산점도와 셀별 궤적을 ax에 그린다. 색은 데이터셋이다."""
    any_data = False
    for ds, color in DATASET_COLORS.items():
        sub = df[df["dataset"] == ds][["cell_id", hi_key, "capacity_Ah"]].dropna()
        if len(sub) == 0:
            continue
        any_data = True
        for _, grp in sub.groupby("cell_id"):
            grp_s = grp.sort_values("capacity_Ah", ascending=False)
            ax.plot(grp_s["capacity_Ah"], grp_s[hi_key],
                    color=color, lw=0.5, alpha=0.18)
        ax.scatter(sub["capacity_Ah"], sub[hi_key],
                   color=color, s=0.6, alpha=0.22)
    if not any_data:
        ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                transform=ax.transAxes, fontsize=8, color="gray")
    ax.tick_params(labelsize=7)
    ax.grid(True, lw=0.3, alpha=0.35)


def _plot_step4_segment_hi_trend(df: pd.DataFrame, out_path: Path,
                          category: str, cat_title: str, hi_groups: dict):
    """한 카테고리(Stat/Diff/LFP/Morph)의 HI 열화 추이를 격자 그림으로 저장한다.

    행은 세그먼트 이름(chg, dis), 열은 HI, 가로축은 용량이다. 세그먼트 이름은 hi_groups에서 얻는다.
    """
    df = df.copy()
    df["dataset"] = df["dataset"].replace("MIT_MAT", "MIT")
    is_morph = (category == "Morph")

    seg_order, seg_row_bg, seg_row_label, _, _ = _compute_step4_seg_meta(hi_groups, category)
    seg_keys_list = [
        (seg, hi_groups.get(f"{seg} — {category}", []))
        for seg in seg_order
    ]
    seg_keys_list = [(s, ks) for s, ks in seg_keys_list if ks]
    if not seg_keys_list:
        print(f"  [trend] {category} 카테고리 HI 없음, 건너뜀")
        return

    n_segs = len(seg_keys_list)
    n_his  = len(seg_keys_list[0][1])
    col_labels = [_compute_step4_plain_label(k) for k in seg_keys_list[0][1]]

    cell_w = 5.5 if is_morph else 3.2
    cell_h = 3.8 if is_morph else 3.0
    fig, axes = plt.subplots(
        n_segs, n_his,
        figsize=(n_his * cell_w, n_segs * cell_h),
        squeeze=False,
    )

    morph_note = (
        "\n( y=0: BOL 기준곡선과 동일,  열화 진행 → 거리 증가 )"
        if is_morph else ""
    )
    _present = set(df["dataset"])
    ds_note = "   ".join(f"■ {DATASET_COLOR_NAMES[ds]} 계열={ds}" for ds in DATASET_COLORS if ds in _present)
    fig.suptitle(
        f"세그먼트별 HI 열화 추이 -{cat_title}{morph_note}\n"
        "( 행=세그먼트,  열=HI 종류,  x=Capacity Ah )\n"
        f"{ds_note}",
        fontsize=13, fontweight="bold",
    )

    for ci, lbl in enumerate(col_labels):
        axes[0, ci].set_title(lbl, fontsize=10, fontweight="bold", pad=4)

    for ri, (seg, hi_keys) in enumerate(seg_keys_list):
        bg      = seg_row_bg[ri]    if ri < len(seg_row_bg)    else "#f0f0f0"
        row_lbl = seg_row_label[ri] if ri < len(seg_row_label) else seg

        for ci, hi_key in enumerate(hi_keys):
            ax = axes[ri, ci]
            ax.set_facecolor(bg)
            _plot_step4_segment_hi_trend_panel(ax, df, hi_key)
            ax.set_xlabel("Cap (Ah)", fontsize=8)
            if is_morph:
                ax.set_ylim(bottom=0)
                ax.axhline(0, color="gray", lw=0.8, ls="--", alpha=0.55, zorder=0)

        y_unit = "dist." if is_morph else _compute_step4_plain_label(hi_keys[0])
        axes[ri, 0].set_ylabel(f"{row_lbl}\n{y_unit}", fontsize=9, labelpad=4)
        for ci in range(1, n_his):
            axes[ri, ci].set_ylabel(_compute_step4_plain_label(hi_keys[ci]), fontsize=8)

    handles = [
        plt.Line2D([0], [0], color=c, lw=2, label=ds)
        for ds, c in DATASET_COLORS.items()
    ]
    fig.legend(handles=handles, loc="lower right",
               fontsize=9, framealpha=0.85,
               bbox_to_anchor=(1.0, 0.0))

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    print(f"  저장: {out_path}")
    plt.close()


def _plot_step4_segment_hi_overlay(df: pd.DataFrame, out_path: Path,
                             category: str, cat_title: str, hi_groups: dict) -> None:
    """한 카테고리의 HI마다 방향별(chg, dis) 열화 추이를 한 패널에 겹쳐 그려 저장한다.

    패널 하나가 HI 하나다. 셀별 궤적은 옅게, 용량 구간별 중앙값 추세는 굵게 그린다.
    dis는 파랑 계열, chg는 주황 계열이다. 선 모양은 DATASET_LINESTYLE을 따른다.
    """
    df = df.copy()
    df["dataset"] = df["dataset"].replace("MIT_MAT", "MIT")

    seg_order, _, _, scen_colors, scen_labels = _compute_step4_seg_meta(hi_groups, category)
    if not seg_order:
        print(f"  [overlay] {category} 카테고리 세그먼트 없음, 건너뜀")
        return

    ref_seg   = seg_order[0]
    ref_group = hi_groups.get(f"{ref_seg} — {category}", [])
    if not ref_group:
        print(f"  [overlay] {category} 그룹 키 없음, 건너뜀")
        return

    seg_suffix = f"_{ref_seg}"
    base_names = [k[: -len(seg_suffix)] for k in ref_group if k.endswith(seg_suffix)]
    n_his = len(base_names)
    if n_his == 0:
        return

    is_morph = (category == "Morph")
    ncols    = 3 if is_morph else 5
    nrows    = (n_his + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(ncols * 4.0, nrows * 3.2),
        squeeze=False,
    )
    fig.patch.set_facecolor("#f5f5f5")
    _present = set(df["dataset"])
    ls_note = "  /  ".join(f"{'실선' if ls == '-' else '점선'} = {ds}"
                           for ds, ls in DATASET_LINESTYLE.items() if ds in _present)
    fig.suptitle(
        f"방향 오버레이 -{cat_title}\n"
        "서브플랏 = 1 HI,  충전·방전 동시 표시  (x = Capacity Ah)\n"
        f"dis: 파란 계열 ●  |  chg: 주황 계열 ●  |  {ls_note}",
        fontsize=12, fontweight="bold",
    )

    cap_all = df["capacity_Ah"].dropna()
    cap_lo  = float(cap_all.quantile(0.01)) if len(cap_all) else 0.0
    cap_hi  = float(cap_all.quantile(0.99)) if len(cap_all) else 2.0
    n_bins  = 40

    def _median_trend(sub_df, key):
        sub = sub_df[["capacity_Ah", key]].dropna()
        if len(sub) < 5:
            return np.array([]), np.array([])
        bins = np.linspace(cap_lo, cap_hi, n_bins + 1)
        mids = (bins[:-1] + bins[1:]) / 2
        meds = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            seg_vals = sub.loc[(sub["capacity_Ah"] >= lo) & (sub["capacity_Ah"] < hi), key]
            meds.append(np.nanmedian(seg_vals) if len(seg_vals) >= 3 else np.nan)
        meds  = np.array(meds, dtype=float)
        valid = np.isfinite(meds)
        return mids[valid], meds[valid]

    for ai, base in enumerate(base_names):
        ax = axes[ai // ncols][ai % ncols]
        ax.set_facecolor("white")
        has_data = False

        for scen in seg_order:
            full_key = f"{base}_{scen}"
            if full_key not in df.columns:
                continue
            color    = scen_colors.get(scen, "#888888")
            scen_lbl = scen_labels.get(scen, scen)

            _first_ds_with_data = None
            for ds, ls in DATASET_LINESTYLE.items():
                sub = df[df["dataset"] == ds][
                    ["cell_id", full_key, "capacity_Ah"]
                ].dropna()
                if len(sub) == 0:
                    continue
                has_data = True
                if _first_ds_with_data is None:
                    _first_ds_with_data = ds

                for _, grp in sub.groupby("cell_id"):
                    grp_s = grp.sort_values("capacity_Ah", ascending=False)
                    ax.plot(grp_s["capacity_Ah"], grp_s[full_key],
                            color=color, lw=0.7, alpha=0.18, ls=ls)

                mx, my = _median_trend(sub, full_key)
                if len(mx) >= 2:
                    lbl = f"{scen_lbl} / {ds}" if ds == _first_ds_with_data else None
                    ax.plot(mx, my, color=color, lw=2.0, alpha=0.85,
                            ls=ls, label=lbl, zorder=3)

        if not has_data:
            ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                    transform=ax.transAxes, fontsize=9, color="gray")

        plain = _compute_step4_plain_label(f"{base}_{ref_seg}")
        ax.set_title(plain, fontsize=8.5, fontweight="bold", pad=3)
        ax.set_xlabel("Cap (Ah)", fontsize=7)
        ax.set_ylabel(plain, fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.grid(True, lw=0.3, alpha=0.35)
        ax.set_xlim(cap_lo, cap_hi)

        if is_morph:
            ax.set_ylim(bottom=0)
            ax.axhline(0, color="gray", lw=0.8, ls="--", alpha=0.5, zorder=0)

    for ai in range(n_his, nrows * ncols):
        axes[ai // ncols][ai % ncols].set_visible(False)

    handles = []
    for scen in seg_order:
        handles.append(
            plt.Line2D([0], [0], color=scen_colors.get(scen, "#888888"), lw=2.2, ls="-",
                       label=scen_labels.get(scen, scen))
        )
    handles += [
        plt.Line2D([0], [0], color="dimgray", lw=2.0, ls="-",  label="MIT (실선)"),
        plt.Line2D([0], [0], color="dimgray", lw=2.0, ls="--", label="HUST (점선)"),
    ]
    fig.legend(handles=handles, loc="lower right", fontsize=8.5,
               framealpha=0.90, bbox_to_anchor=(1.0, 0.0), ncol=2)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"  저장: {out_path}")
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Step4 진단 그림
# ─────────────────────────────────────────────────────────────────────────────

def _load_step4_cell_pkl(pkl_path: Path) -> tuple:
    """전처리 전 원본 셀 pkl을 읽어 (meta, cycles_df)를 돌려준다."""
    with open(pkl_path, "rb") as f:
        raw = pickle.load(f)
    return raw["meta"], raw["cycles"]


def _compute_step4_qfrac(phase_df: pd.DataFrame):
    """충전 또는 방전 한 구간의 누적 전하량 비율(q_frac)을 계산한다.

    Returns:
        (t, q_frac, v, q_tot). t, q_frac, v는 점별 배열이고 q_tot은 구간 총 전하량(Ah)이다.
        점이 10개 미만이거나 총 전하량이 0.05 Ah 미만이면 None이다.
    """
    if len(phase_df) < 10:
        return None
    t = phase_df["time_s"].values.astype(float)
    v = phase_df["voltage_V"].values.astype(float)
    i = np.abs(phase_df["current_A"].values.astype(float))
    dt = np.clip(np.diff(t, prepend=t[0]), 0, None)
    q_cum = np.cumsum(i * dt) / 3600.0
    q_tot = float(q_cum[-1])
    if q_tot < 0.05:
        return None
    return t, q_cum / q_tot, v, q_tot


def _load_step4_flagged_cycles(dataset: str, cell_id: str, z_thresh: float,
                                dev_thresh: dict, maxdev_thresh: dict,
                                flat_thresh: dict, fhigh_thresh: dict) -> tuple:
    """전처리의 형상 이상치 CSV(STEP4_OUTLIER_CSV)에서 이 셀의 제거 후보 사이클을 고른다.

    다음 넷 중 하나라도 맞으면 후보다. 뒤의 둘은 임계값이 0보다 클 때만 본다.
      - 전체 형상 붕괴:   z > z_thresh 이고 dev > dev_thresh[phase]
      - 국소 돌출:        z_max > z_thresh 이고 max_dev > maxdev_thresh[phase]
      - 전체 평탄선:      v_span < flat_thresh[phase]
      - 3.6V 체류형:      frac_high > fhigh_thresh[phase]

    Returns:
        ({"discharge": 사이클 집합, "charge": 사이클 집합}, CSV가 있는지 여부).
    """
    empty = {"discharge": set(), "charge": set()}
    if not STEP4_OUTLIER_CSV.exists():
        return empty, False
    rep = pd.read_csv(STEP4_OUTLIER_CSV)
    has_max   = "z_max" in rep.columns and "max_dev" in rep.columns
    has_span  = "v_span" in rep.columns
    has_fhigh = "frac_high" in rep.columns
    base = rep[(rep["dataset"].str.upper() == dataset.upper())
               & (rep["cell_id"] == cell_id)]
    flagged = dict(empty)
    for phase in ("discharge", "charge"):
        ph = base[base["phase"] == phase]
        cond = (ph["z"] > z_thresh) & (ph["dev"] > dev_thresh[phase])
        if has_max:
            cond = cond | ((ph["z_max"] > z_thresh)
                           & (ph["max_dev"] > maxdev_thresh[phase]))
        if has_span and flat_thresh[phase] > 0:
            cond = cond | (ph["v_span"] < flat_thresh[phase])
        if has_fhigh and fhigh_thresh[phase] > 0:
            cond = cond | (ph["frac_high"] > fhigh_thresh[phase])
        flagged[phase] = set(ph[cond]["cycle"].astype(int))
    return flagged, True


def _load_step4_manual_flags(dataset: str, cell_id: str) -> dict:
    """손으로 적은 제거 목록(STEP4_MANUAL_OUTLIER_CSV)에서 이 셀의 사이클을 phase별 집합으로 읽는다.

    CSV의 행은 dataset,cell_id,phase,cycle 순이고 첫 줄은 헤더다. 임계값으로 잡히지 않는
    개별 사이클을 지정하는 데 쓴다. 파일이 없으면 빈 집합이다.
    """
    manual = {"discharge": set(), "charge": set()}
    if not STEP4_MANUAL_OUTLIER_CSV.exists():
        return manual
    with open(STEP4_MANUAL_OUTLIER_CSV, encoding="utf-8-sig") as f:
        for ln, line in enumerate(f):
            line = line.strip()
            if not line or ln == 0:
                continue
            parts = line.split(",", 4)
            if len(parts) < 4:
                continue
            ds, cid, phase, cyc = (p.strip() for p in parts[:4])
            if ds.upper() != dataset.upper() or cid != str(cell_id):
                continue
            if phase not in manual:
                continue
            try:
                manual[phase].add(int(cyc))
            except ValueError:
                continue
    return manual


def _plot_step4_cell_cycle_overlay_panel(ax, df, cycles, phase, cmap, norm,
                                          flagged=None) -> None:
    """충전 또는 방전의 전체 사이클 V-q_frac 곡선을 ax 하나에 겹쳐 그린다.

    선 색은 사이클 순서다. flagged에 든 제거 후보 사이클은 굵은 검은 선으로 맨 위에 그린다.
    _plot_step4_cell_cycle_overlay가 부르는 패널 함수다.
    """
    flagged = flagged or set()
    rank_of = {cyc: rank for rank, cyc in enumerate(cycles)}
    groups = df[df["phase"] == phase].groupby("cycle")

    n_flag = 0
    flag_curves = []
    for cyc, cyc_df in groups:
        result = _compute_step4_qfrac(cyc_df)
        if result is None:
            continue
        _, q_frac, v, _ = result
        if cyc in flagged:
            flag_curves.append((q_frac, v))
            continue
        ax.plot(q_frac, v, color=cmap(norm(rank_of.get(cyc, 0))), lw=0.6, alpha=0.6)

    for q_frac, v in flag_curves:
        n_flag += 1
        ax.plot(q_frac, v, color="black", lw=1.8, alpha=0.95, zorder=5,
                label="제거 후보" if n_flag == 1 else None)

    phase_label = "방전" if phase == "discharge" else "충전"
    title = f"전체 사이클 {phase_label} V-q_frac 오버레이"
    if flagged:
        title += f"  (제거 후보 {n_flag}건)"
    ax.set_xlabel("q_frac (누적 용량 비율)", fontsize=10)
    ax.set_ylabel("Voltage (V)", fontsize=10)
    ax.set_title(title, fontsize=10)
    ax.set_xlim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=9)
    if n_flag:
        ax.legend(fontsize=8, loc="best")


def _plot_step4_cell_cycle_overlay(
    dataset: str, cell_id: str,
    z_thresh: float = 6.0,
    dev_thresh: dict | None = None,
    maxdev_thresh: dict | None = None,
    flat_thresh: dict | None = None,
    fhigh_thresh: dict | None = None,
) -> Path:
    """진단 그림 1번. 셀 하나의 전체 사이클을 한 그림으로 저장한다.

    위 패널은 사이클별 방전 용량이고 제거 후보는 검은 X로 표시한다. 아래 두 패널은 방전과
    충전의 전체 사이클 V-q_frac 오버레이다. 초기 사이클은 초록, 말기는 빨강이고 제거 후보는
    굵은 검은 선이다. 4_hi_analysis/cell/cell_cycles_{dataset}_{cell_id}.png로 저장한다.

    Args:
        z_thresh, dev_thresh, maxdev_thresh: 제거 후보를 고르는 임계값. main()은
            parameters.py의 FIXED_STEP4_DIAG_* 값을 넘긴다.
        flat_thresh, fhigh_thresh: 평탄선, 3.6V 체류 조건의 임계값. 기본 0.0은 조건을 끈다.
            parameters.py에는 없으므로 쓰려면 호출부에서 직접 넘긴다.

    Returns:
        저장한 그림의 경로.

    Raises:
        FileNotFoundError: 셀 pkl이 없을 때.
    """
    dev_thresh = dev_thresh or {"discharge": 0.25, "charge": 0.07}
    maxdev_thresh = maxdev_thresh or {"discharge": 0.40, "charge": 0.25}
    flat_thresh = flat_thresh or {"discharge": 0.0, "charge": 0.0}
    fhigh_thresh = fhigh_thresh or {"discharge": 0.0, "charge": 0.0}

    data_dir = _resolve_step4_dataset_dir(dataset)
    pkl_path = data_dir / f"{cell_id}.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(f"PKL 파일 없음: {pkl_path}")

    meta, df = _load_step4_cell_pkl(pkl_path)
    cell_id = meta.get("cell_id", cell_id)
    cycles = sorted(df["cycle"].unique())
    n_cycles = len(cycles)

    flagged, has_csv = _load_step4_flagged_cycles(
        dataset, cell_id, z_thresh, dev_thresh, maxdev_thresh, flat_thresh, fhigh_thresh)
    manual = _load_step4_manual_flags(dataset, cell_id)
    n_manual = len(manual["discharge"]) + len(manual["charge"])
    for phase in ("discharge", "charge"):
        flagged[phase] = flagged[phase] | manual[phase]
    flagged_any = flagged["discharge"] | flagged["charge"]

    dis_all = df[df["phase"] == "discharge"]
    cap_by_cyc = dis_all.groupby("cycle")["capacity_Ah"].first().reindex(cycles)

    cmap = matplotlib.colormaps[CYCLE_RANK_CMAP]
    norm = mcolors.Normalize(vmin=0, vmax=n_cycles - 1)

    out_dir = STEP_DIR / "cell"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"cell_cycles_{dataset.lower()}_{cell_id}.png"

    # 그림 생성부터 저장까지만 _STEP4_PLOT_LOCK으로 묶는다. 위의 데이터 로드와 필터링은
    # 락 밖이라 스레드끼리 병렬로 돈다.
    with _STEP4_PLOT_LOCK:
        fig = plt.figure(figsize=(14, 8), constrained_layout=True)
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 2])
        ax_cap = fig.add_subplot(gs[0, :])
        ax_dis = fig.add_subplot(gs[1, 0])
        ax_chg = fig.add_subplot(gs[1, 1])
        fig.suptitle(f"Cell: {cell_id}  |  전체 {n_cycles} 사이클", fontsize=12, fontweight="bold")

        colors_cap = [cmap(norm(i)) for i in range(n_cycles)]
        ax_cap.scatter(cycles, cap_by_cyc.values, c=colors_cap, s=8, zorder=2)
        ax_cap.plot(cycles, cap_by_cyc.values, color="gray", lw=0.6, alpha=0.5, zorder=1)
        if flagged_any:
            cap_map = cap_by_cyc.to_dict()
            fx = sorted(c for c in flagged_any if c in cap_map and not np.isnan(cap_map[c]))
            if fx:
                ax_cap.scatter(fx, [cap_map[c] for c in fx],
                               color="black", s=40, marker="x", lw=1.2, zorder=4,
                               label=f"제거 후보 ({len(fx)}건)")
                ax_cap.legend(fontsize=8, loc="best")
        ax_cap.set_ylabel("Capacity (Ah)", fontsize=10)
        ax_cap.set_xlabel("Cycle", fontsize=10)
        ax_cap.set_title("사이클별 방전 용량", fontsize=10)
        ax_cap.grid(True, alpha=0.3)
        ax_cap.tick_params(labelsize=9)

        _plot_step4_cell_cycle_overlay_panel(ax_dis, df, cycles, "discharge", cmap, norm,
                                              flagged["discharge"])
        _plot_step4_cell_cycle_overlay_panel(ax_chg, df, cycles, "charge", cmap, norm,
                                              flagged["charge"])

        sm = cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=[ax_cap, ax_dis, ax_chg], fraction=0.02, pad=0.01)
        cbar.set_label("Cycle rank (초기→말기)", fontsize=9)
        cbar.set_ticks([0, n_cycles - 1])
        cbar.set_ticklabels([str(cycles[0]), str(cycles[-1])])

        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)

    msg = f"  저장: {out}"
    if has_csv:
        msg += (f"  | 제거 후보 방전={len(flagged['discharge'])} "
                f"충전={len(flagged['charge'])} (수동={n_manual})")
    else:
        msg += "  | (CSV 없음 — 제거 후보 표시 생략)"
    print(msg)
    return out


def _plot_step4_dataset_cell_cycle_overlay(dataset: str, n_workers: int = 1) -> None:
    """진단 그림 2번. 데이터셋의 모든 셀에 _plot_step4_cell_cycle_overlay를 한 번씩 돌린다.

    ThreadPoolExecutor로 n_workers개 스레드에서 실행한다. 그리는 구간은 _STEP4_PLOT_LOCK이
    한 번에 하나씩으로 묶는다. 실패한 셀은 건너뛰고 끝에 목록을 출력한다.
    """
    data_dir = _resolve_step4_dataset_dir(dataset)
    cells = sorted(p.stem for p in data_dir.glob("*.pkl"))
    if not cells:
        raise FileNotFoundError(f"PKL 파일 없음: {data_dir}")

    n = len(cells)
    print(f"  총 {n}개 {dataset} 셀 시각화 시작 (workers={n_workers})")

    failed = []
    done = 0
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(_plot_step4_cell_cycle_overlay, dataset, cell): cell
                   for cell in cells}
        for future in as_completed(futures):
            cell = futures[future]
            done += 1
            try:
                future.result()
                print(f"  [{done}/{n}] 완료 {cell}")
            except Exception as e:
                failed.append(cell)
                print(f"  [{done}/{n}] 실패 {cell}: {e}")

    print(f"  완료: {n - len(failed)}/{n} 성공")
    if failed:
        print(f"  실패 셀: {', '.join(sorted(failed))}")


def _plot_step4_segment_bands_panel(ax, t, boundary_times, seg_defs,
                                     label_top: bool = False) -> None:
    """한 구간(충전 또는 방전)의 3구간 배경 밴드와 경계선을 ax에 그린다.

    _plot_step4_cycle_segments가 V 패널과 I 패널에 각각 부른다.

    Args:
        t: 그 구간의 시각 배열.
        boundary_times: q_frac이 0.4, 0.7이 되는 시각 두 개.
        seg_defs: 밴드별 (색, 라벨) 목록.
        label_top: True면 밴드 위쪽에 라벨을 적는다.
    """
    t_bounds = [t[0]] + list(boundary_times) + [t[-1]]
    for i, (color, label) in enumerate(seg_defs):
        t0, t1 = t_bounds[i], t_bounds[i + 1]
        ax.axvspan(t0, t1, color=color, alpha=0.28, zorder=0)
        if label_top:
            tc = (t0 + t1) / 2
            ax.text(tc, 0.98, label,
                    transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=7.5,
                    color="#444444", fontweight="bold", linespacing=1.3)
    for tb in boundary_times:
        ax.axvline(tb, color="#999999", lw=1.0, ls="--", zorder=1)


def _plot_step4_cycle_segments(dataset: str, cell_id: str, cycle: int) -> Path:
    """진단 그림 3번. 사이클 하나의 충전과 방전을 3행 그림으로 저장한다.

    위는 V-시간, 가운데는 I-시간이고 둘 다 배경에 3구간 밴드를 칠한다. 아래는 전 사이클
    방전 용량 곡선이고 선택한 사이클을 강조한다. 밴드는 _STEP4_SEG_BOUNDS로 나눈 스케치라서
    실제 세그먼트 경계가 아니다. 실제 경계는 4번(_plot_step4_axis_aware_cycle_segments)이 그린다.
    4_hi_analysis/segment/segment_{dataset}_{cell_id}_cycle{cycle}.png로 저장한다.
    """
    data_dir = _resolve_step4_dataset_dir(dataset)
    pkl_path = data_dir / f"{cell_id}.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(f"PKL 파일 없음: {pkl_path}")

    meta, df_all = _load_step4_cell_pkl(pkl_path)
    cell_id = meta.get("cell_id", cell_id)

    cyc_df = df_all[df_all["cycle"] == cycle]
    if len(cyc_df) == 0:
        available = sorted(df_all["cycle"].unique())
        raise ValueError(f"cycle {cycle} 없음. 사용 가능: {available[:10]}...")

    dis_all = df_all[df_all["phase"] == "discharge"]
    cap_ser = dis_all.groupby("cycle")["capacity_Ah"].first().dropna().sort_index()
    all_cycs = cap_ser.index.to_numpy()
    all_caps = cap_ser.values
    sel_cap = float(cap_ser[cycle]) if cycle in cap_ser.index else np.nan

    chg_df = cyc_df[cyc_df["phase"] == "charge"]
    dis_df = cyc_df[cyc_df["phase"] == "discharge"]

    def _seg_times(phase_df):
        """q_frac이 _STEP4_SEG_BOUNDS의 안쪽 경계에 닿는 시각을 구한다.

        (t, q_tot, [t_0.4, t_0.7])을 돌려준다. 구간이 너무 짧으면 None이다.
        """
        result = _compute_step4_qfrac(phase_df)
        if result is None:
            return None
        t, q_frac, _, q_tot = result
        boundary_times = [
            float(t[int(np.clip(np.searchsorted(q_frac, b), 0, len(t) - 1))])
            for b in _STEP4_SEG_BOUNDS[1:-1]
        ]
        return t, q_tot, boundary_times

    chg_info = _seg_times(chg_df)
    dis_info = _seg_times(dis_df)

    fig, (ax_v, ax_i, ax_c) = plt.subplots(
        3, 1, figsize=(14, 10),
        gridspec_kw={"height_ratios": [2, 1, 1.2], "hspace": 0.42},
        constrained_layout=False,
    )
    fig.subplots_adjust(top=0.93, bottom=0.10, left=0.08, right=0.97, hspace=0.42)
    fig.suptitle(
        f"Cell: {cell_id}  |  Cycle: {cycle}  "
        f"{'|  Q=' + f'{sel_cap:.4f} Ah' if np.isfinite(sel_cap) else ''}",
        fontsize=12, fontweight="bold",
    )

    for ax, label_top in [(ax_v, True), (ax_i, False)]:
        if chg_info is not None:
            t_chg, _, bt_chg = chg_info
            _plot_step4_segment_bands_panel(ax, t_chg, bt_chg, STEP4_CHG_ZONE_COLORS, label_top)
        if dis_info is not None:
            t_dis, _, bt_dis = dis_info
            _plot_step4_segment_bands_panel(ax, t_dis, bt_dis, STEP4_DIS_ZONE_COLORS, label_top)
        if chg_info is not None and dis_info is not None:
            t_sep = float(chg_info[0][-1])
            ax.axvline(t_sep, color="#c0392b", lw=1.8, zorder=3)

    if chg_info is not None:
        t_chg, q_tot_chg, _ = chg_info
        ax_v.scatter(t_chg, chg_df["voltage_V"].values, color="#2980b9",
                     s=2, label=f"Charge  Q={q_tot_chg:.4f} Ah")
        ax_i.scatter(t_chg, chg_df["current_A"].values, color="#2980b9", s=2)

    if dis_info is not None:
        t_dis, q_tot_dis, _ = dis_info
        ax_v.scatter(t_dis, dis_df["voltage_V"].values, color="#2c3e50",
                     s=2, label=f"Discharge  Q={q_tot_dis:.4f} Ah")
        ax_i.scatter(t_dis, dis_df["current_A"].values, color="#2c3e50", s=2)

    if chg_info is not None and dis_info is not None:
        t_chg_mid = (chg_info[0][0] + chg_info[0][-1]) / 2
        t_dis_mid = (dis_info[0][0] + dis_info[0][-1]) / 2
        for ax in (ax_v, ax_i):
            ax.text(t_chg_mid, 0.04, "← Charge →",
                    transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=9, color="#2980b9", alpha=0.8)
            ax.text(t_dis_mid, 0.04, "← Discharge →",
                    transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=9, color="#2c3e50", alpha=0.8)

    ax_i.axhline(0, color="black", lw=0.8, ls=":", zorder=1)

    ax_v.set_ylabel("Voltage (V)", fontsize=10)
    ax_v.legend(loc="lower right", fontsize=9)
    ax_v.grid(True, alpha=0.3)
    ax_v.tick_params(labelbottom=False, labelsize=9)

    ax_i.set_ylabel("Current (A)", fontsize=10)
    ax_i.set_xlabel("Time (s)", fontsize=10)
    ax_i.grid(True, alpha=0.3)
    ax_i.tick_params(labelsize=9)

    n_cycs = len(all_cycs)
    norm = plt.Normalize(vmin=0, vmax=max(n_cycs - 1, 1))
    cmap = matplotlib.colormaps[CYCLE_RANK_CMAP]

    ax_c.scatter(all_cycs, all_caps, c=[cmap(norm(i)) for i in range(n_cycs)],
                 s=4, zorder=2, alpha=0.7)
    ax_c.plot(all_cycs, all_caps, color="lightgray", lw=0.6, zorder=1)

    if np.isfinite(sel_cap):
        ax_c.scatter([cycle], [sel_cap], color="#e74c3c", s=120, zorder=5,
                     marker="*", label=f"Cycle {cycle}  ({sel_cap:.4f} Ah)")
        ax_c.axvline(cycle, color="#e74c3c", lw=1.2, ls="--", alpha=0.7, zorder=4)
        ax_c.annotate(
            f"  cycle {cycle}\n  {sel_cap:.4f} Ah",
            xy=(cycle, sel_cap),
            xytext=(cycle + max(n_cycs * 0.03, 5), sel_cap),
            fontsize=8.5, color="#c0392b", va="center",
            arrowprops=dict(arrowstyle="-", color="#c0392b", lw=0.8),
        )

    if len(all_caps) > 0:
        cap_init = float(all_caps[0])
        eol_cap = cap_init * 0.80
        ax_c.axhline(eol_cap, color="#999999", lw=0.8, ls=":",
                     label=f"80% SOH ({eol_cap:.3f} Ah)")

    ax_c.set_xlabel("Cycle", fontsize=10)
    ax_c.set_ylabel("Discharge Capacity (Ah)", fontsize=10)
    ax_c.set_title("방전 용량 열화 곡선 (전 사이클)", fontsize=9, pad=4)
    ax_c.legend(fontsize=8.5, loc="upper right")
    ax_c.grid(True, alpha=0.3)
    ax_c.tick_params(labelsize=9)

    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_c, fraction=0.018, pad=0.01)
    cbar.set_label("Cycle rank", fontsize=8)
    if n_cycs > 1:
        cbar.set_ticks([0, n_cycs - 1])
        cbar.set_ticklabels([str(all_cycs[0]), str(all_cycs[-1])])

    patches = [mpatches.Patch(color=c, alpha=0.6, label=lbl)
               for c, lbl in STEP4_DIS_ZONE_COLORS]
    fig.legend(handles=patches, loc="lower center", ncol=3,
               fontsize=8.5, bbox_to_anchor=(0.5, 0.01))

    out_dir = STEP_DIR / "segment"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"segment_{dataset.lower()}_{cell_id}_cycle{cycle}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  저장: {out}")
    return out


def _plot_step4_axis_aware_cycle_segments(dataset: str, cell_id: str, cycle: int) -> Path:
    """진단 그림 4번. 사이클 하나에 지금 설정의 세그멘터가 만드는 실제 세그먼트를 그린다.

    `P.FIXED_SEG_AXIS`와 `P.ACTIVE_AXIS_CONFIG`로 세그멘터를 만들어 `_extract`를 직접 돌린다.
    경계(q_frac_lo, q_frac_hi)는 돌아온 `SegmentRecord.meta`에서 가져오므로 세그먼트 수와
    폭이 지금 설정을 따른다. 3번 그림은 고정된 3구간 스케치라 이 설정을 반영하지 못한다.

    패널은 위에서부터 V-시간, V-q_frac, |I|-시간이다. 색 계열은 방향(chg, dis)이고 범례에
    방향 이름을 적는다. 같은 방향 안에서는 위치 순서대로 옅은 색에서 진한 색으로 칠하고
    순번을 적는다. 4_hi_analysis/segment/axis_segment_{dataset}_{cell_id}_cycle{cycle}.png로
    저장한다.
    """
    from common.scenario import get_segmenter

    data_dir = _resolve_step4_dataset_dir(dataset)
    pkl_path = data_dir / f"{cell_id}.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(f"PKL 파일 없음: {pkl_path}")
    meta, df_all = _load_step4_cell_pkl(pkl_path)
    cell_id = meta.get("cell_id", cell_id)
    cyc_df = df_all[df_all["cycle"] == cycle]
    if len(cyc_df) == 0:
        available = sorted(df_all["cycle"].unique())
        raise ValueError(f"cycle {cycle} 없음. 사용 가능: {available[:10]}...")

    segmenter = get_segmenter(P.FIXED_SEG_AXIS, {P.FIXED_SEG_AXIS: P.ACTIVE_AXIS_CONFIG})
    spec = segmenter.get_spec()

    def _phase_arrays(phase_df):
        """한 구간의 (t, v, |i|, dt, q)를 만든다. 점이 10개 미만이면 None.

        q는 비율이 아니라 누적 Ah다. segmenter._extract가 이 단위로 받는다.
        """
        if len(phase_df) < 10:
            return None
        t = phase_df["time_s"].values.astype(float)
        v = phase_df["voltage_V"].values.astype(float)
        i = np.abs(phase_df["current_A"].values.astype(float))
        dt = np.clip(np.diff(t, prepend=t[0]), 0, None)
        q = np.cumsum(i * dt) / 3600.0
        return t, v, i, dt, q

    chg_arr = _phase_arrays(cyc_df[cyc_df["phase"] == "charge"])
    dis_arr = _phase_arrays(cyc_df[cyc_df["phase"] == "discharge"])
    chg_records = (segmenter._extract(chg_arr[1], chg_arr[2], chg_arr[3], chg_arr[4],
                                       1, cell_id, cycle, 0)[0] if chg_arr else [])
    dis_records = (segmenter._extract(dis_arr[1], dis_arr[2], dis_arr[3], dis_arr[4],
                                       -1, cell_id, cycle, 0)[0] if dis_arr else [])

    def _segment_colors(records: list) -> dict:
        """레코드마다 색을 정해 {id(레코드): 색}으로 돌려준다.

        방향(scenario_id)마다 색 계열 하나를 쓴다. 같은 방향 안에서는 q_frac_lo 순서대로
        옅은 색에서 진한 색으로 바꿔, 한 방향의 여러 세그먼트를 눈으로 구분할 수 있게 한다.
        """
        by_scen: dict[int, list] = {}
        for rec in sorted(records, key=lambda r: r.meta["q_frac_lo"]):
            by_scen.setdefault(rec.scenario_id, []).append(rec)
        colors: dict[int, tuple] = {}
        for scenario_id, recs in by_scen.items():
            cmap = _STEP4_SEG_CMAPS[scenario_id % len(_STEP4_SEG_CMAPS)]
            shades = np.linspace(0.35, 0.85, len(recs)) if len(recs) > 1 else [0.6]
            for rec, shade in zip(recs, shades):
                colors[id(rec)] = cmap(shade)
        return colors

    fig, (ax_v, ax_vq, ax_i) = plt.subplots(
        3, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [1.6, 1.6, 1]})
    fig.suptitle(
        f"Cell: {cell_id} | Cycle: {cycle} | axis={P.FIXED_SEG_AXIS}",
        fontsize=11, fontweight="bold")

    def _draw_phase_time(arr, records, t_offset, label, line_color):
        """V-시간, I-시간 패널에 한 구간의 곡선과 세그먼트 배경을 그리고 끝 시각을 돌려준다.

        세그먼트가 서로 겹치면 겹친 채로 칠한다. 세그먼트 순번을 위쪽에 적는다.
        """
        if arr is None:
            return t_offset
        t, v, i, dt, q = arr
        t_shift = t - t[0] + t_offset
        ax_v.plot(t_shift, v, color=line_color, lw=0.9, label=f"{label} V", zorder=3)
        ax_i.plot(t_shift, i, color=line_color, lw=0.9, zorder=3)
        q_frac = q / q[-1] if q[-1] > 0 else q

        seg_colors = _segment_colors(records)
        v_top = float(np.nanmax(v)) if len(v) else 0.0
        for seg_no, rec in enumerate(sorted(records, key=lambda r: r.meta["q_frac_lo"]), start=1):
            lo_q, hi_q = rec.meta["q_frac_lo"], rec.meta["q_frac_hi"]
            idx_lo = int(np.clip(np.searchsorted(q_frac, lo_q), 0, len(t) - 1))
            idx_hi = int(np.clip(np.searchsorted(q_frac, hi_q), 0, len(t) - 1))
            t_lo, t_hi = t_shift[idx_lo], t_shift[idx_hi]
            color = seg_colors[id(rec)]
            for ax in (ax_v, ax_i):
                ax.axvspan(t_lo, t_hi, color=color, alpha=0.55, lw=0, zorder=1)
            ax_v.text((t_lo + t_hi) / 2, v_top, str(seg_no), ha="center", va="bottom",
                      fontsize=7, zorder=4)
        return float(t_shift[-1]) if len(t_shift) else t_offset

    def _draw_phase_qfrac(arr, records, x_offset, label, line_color):
        """V-q_frac 패널에 한 구간의 곡선과 세그먼트 배경을 그리고 다음 x 오프셋을 돌려준다.

        가로축이 q_frac이라 경계 q_frac_lo, q_frac_hi를 그대로 쓴다. CC와 CV의 체류 시간
        차이에 따른 왜곡이 없어서 세그먼트 폭이 설정한 n2대로 균등하게 보인다.
        """
        if arr is None:
            return x_offset
        t, v, i, dt, q = arr
        q_frac = (q / q[-1] if q[-1] > 0 else q) + x_offset
        ax_vq.plot(q_frac, v, color=line_color, lw=0.9, label=f"{label} V", zorder=3)

        seg_colors = _segment_colors(records)
        v_top = float(np.nanmax(v)) if len(v) else 0.0
        for seg_no, rec in enumerate(sorted(records, key=lambda r: r.meta["q_frac_lo"]), start=1):
            lo_q = rec.meta["q_frac_lo"] + x_offset
            hi_q = rec.meta["q_frac_hi"] + x_offset
            color = seg_colors[id(rec)]
            ax_vq.axvspan(lo_q, hi_q, color=color, alpha=0.55, lw=0, zorder=1)
            ax_vq.text((lo_q + hi_q) / 2, v_top, str(seg_no), ha="center", va="bottom",
                       fontsize=7, zorder=4)
        return x_offset + 1.0

    t_end = _draw_phase_time(chg_arr, chg_records, 0.0, "Charge", "#1a1a1a")
    _draw_phase_time(dis_arr, dis_records, t_end + 1.0, "Discharge", "#555555")
    x_end = _draw_phase_qfrac(chg_arr, chg_records, 0.0, "Charge", "#1a1a1a")
    _draw_phase_qfrac(dis_arr, dis_records, x_end + 0.15, "Discharge", "#555555")

    scen_handles = [plt.Line2D([0], [0], color=_STEP4_SEG_CMAPS[sid % len(_STEP4_SEG_CMAPS)](0.6),
                                lw=7, alpha=0.6, label=name)
                     for sid, name in enumerate(spec.scenario_names)]
    ax_v.legend(handles=scen_handles, loc="upper right", fontsize=7, ncol=3, framealpha=0.9,
                title="방향(색 계열) — 같은 계열 내 옅음→진함 = 세그먼트 순서",
                title_fontsize=7)
    ax_v.set_ylabel("Voltage (V)", fontsize=10)
    ax_v.set_title("V-t curve (실제 시간 — CC/CV 등 체류시간 차이로 세그먼트 폭이 달라 보임)",
                    fontsize=9)
    ax_v.grid(True, alpha=0.3)
    ax_v.tick_params(labelbottom=False, labelsize=9)

    ax_vq.set_ylabel("Voltage (V)", fontsize=10)
    ax_vq.set_xlabel("q_frac (충전/방전 각자 0→1, 둘 사이 약간 띄움)", fontsize=10)
    ax_vq.set_title("V-Q curve (q_frac 기준 — 세그먼트 폭이 설계한 그대로 균등하게 보임)",
                     fontsize=9)
    ax_vq.grid(True, alpha=0.3)

    ax_i.set_ylabel("|Current| (A)", fontsize=10)
    ax_i.set_xlabel("time (s, phase별 재배치)", fontsize=10)
    ax_i.grid(True, alpha=0.3)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_dir = STEP_DIR / "segment"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"axis_segment_{dataset.lower()}_{cell_id}_cycle{cycle}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  저장: {out}")
    return out


STEP4_DIAG_PLOTS = {
    1: ("셀 하나 사이클 오버레이+용량열화", _plot_step4_cell_cycle_overlay),
    2: ("데이터셋 전체 셀 사이클 오버레이", _plot_step4_dataset_cell_cycle_overlay),
    3: ("사이클 하나 SOC-zone 세그먼트(근사 3-zone 스케치)", _plot_step4_cycle_segments),
    4: ("사이클 하나 SOC-zone 세그먼트(현재 ACTIVE_AXIS_CONFIG 정확 반영)",
        _plot_step4_axis_aware_cycle_segments),
}


def main() -> None:
    """진단 그림을 번호로 골라 실행한다.

    CLI는 그림 번호 하나만 받는다. 데이터셋, 셀, 사이클 같은 설정은 parameters.py의
    FIXED_STEP4_DIAG_*에서 읽는다.

    실행: python 4_hi_analysis/plot.py <번호>  (번호를 생략하면 목록만 출력한다)
    """
    parser = argparse.ArgumentParser(description="Step4 진단 플롯 선택 실행")
    parser.add_argument("which", nargs="?", type=int, default=None,
                        help="실행할 플롯 번호 (생략 시 목록만 출력)")
    args = parser.parse_args()

    if args.which is None:
        print("[plot] 사용 가능한 Step4 진단 플롯:")
        for n, (desc, _) in STEP4_DIAG_PLOTS.items():
            print(f"  {n}) {desc}")
        print("실행: python 4_hi_analysis/plot.py <번호>")
        return

    if args.which not in STEP4_DIAG_PLOTS:
        raise SystemExit(f"알 수 없는 번호: {args.which} (선택: {list(STEP4_DIAG_PLOTS)})")

    desc, fn = STEP4_DIAG_PLOTS[args.which]
    print(f"[plot] {args.which}) {desc}")
    dataset = P.FIXED_STEP4_DIAG_DATASET
    if fn is _plot_step4_cell_cycle_overlay:
        fn(dataset, P.FIXED_STEP4_DIAG_CELL,
           z_thresh=P.FIXED_STEP4_DIAG_Z_THRESH,
           dev_thresh=P.FIXED_STEP4_DIAG_DEV_THRESH,
           maxdev_thresh=P.FIXED_STEP4_DIAG_MAXDEV_THRESH)
    elif fn is _plot_step4_dataset_cell_cycle_overlay:
        fn(dataset, n_workers=P.FIXED_STEP4_DIAG_WORKERS)
    elif fn in (_plot_step4_cycle_segments, _plot_step4_axis_aware_cycle_segments):
        fn(dataset, P.FIXED_STEP4_DIAG_CELL, P.FIXED_STEP4_DIAG_CYCLE)


# ─────────────────────────────────────────────────────────────────────────────
# 결과 그림 진입점 (step_4_result/ 폴더 기반)
# ─────────────────────────────────────────────────────────────────────────────

def _plot_step4_from_result_dir(step_dir: Path) -> None:
    """step_4_result/ 폴더 하나로 Step 4 결과 그림 전체를 그려 같은 폴더에 저장한다.

    폴더의 manifest.json과 correlation.csv를 읽고, 매니페스트의 cache_path에서 wide df를 읽는다.
    그리는 것은 상관 히트맵과 산점도, 대표 셀 추이, 카테고리별 세그먼트 추이와 오버레이다.
    hi_correlation.py의 main()이 끝에서 부른다. 폴더만 있으면 따로 다시 돌릴 수 있다.
    """
    manifest = json.loads((step_dir / "manifest.json").read_text(encoding="utf-8"))
    corr = pd.read_csv(step_dir / "correlation.csv", index_col=0)
    df = pd.read_pickle(manifest["cache_path"])

    hi_groups, _, hi_labels = L.build_hi_groups(manifest["seg_names"])
    hi_group_tag = {k: g for g, ks in hi_groups.items() for k in ks}
    datasets = manifest["datasets"]

    _plot_step4_correlation(corr, df, step_dir / "hi_correlation.png",
                     hi_groups, hi_labels, hi_group_tag, n_top=4, datasets=datasets)
    _plot_step4_sample_hi_trend(df, corr, step_dir, hi_labels, hi_group_tag, datasets=datasets)

    for cat, cat_title, fname in CATEGORIES:
        _plot_step4_segment_hi_trend(df, step_dir / fname, cat, cat_title, hi_groups)
    for cat, cat_title, fname in OVERLAY_CATEGORIES:
        _plot_step4_segment_hi_overlay(df, step_dir / fname, cat, cat_title, hi_groups)

    print(f"  Step4 플롯 전체 저장: {step_dir}")


if __name__ == "__main__":
    main()
