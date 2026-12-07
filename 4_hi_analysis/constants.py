"""Step 4(hi_correlation.py)가 쓰는 값 정의.

경로, 데이터셋 그룹, HI 표시 라벨, 숫자 상수만 둔다. 함수는 두지 않는다.
로직은 logics.py, 그림은 plot.py, 진입점은 hi_correlation.py에 있다.

세그먼트 이름이 붙은 HI 그룹과 라벨은 여기 없다. hi_correlation.py의 main()이 실행마다
logics.build_hi_groups()로 만든다.
"""

from pathlib import Path

from data_directories import DATA_4_HI_ROOT, PKL_CACHE_ROOT
from utils.hi_schema import STAT_KEYS, DIFF_KEYS, LFP_KEYS, MORPH_KEYS

STEP_DIR     = Path(__file__).resolve().parent
MIT_DIR      = DATA_4_HI_ROOT / "clean" / "MIT"
HUST_DIR     = DATA_4_HI_ROOT / "clean" / "HUST"
TJU_DIR      = DATA_4_HI_ROOT / "clean" / "TJU"
CALCE_DIR    = DATA_4_HI_ROOT / "clean" / "CALCE"
CACHE_PATH   = PKL_CACHE_ROOT / "hi_features.pkl"
HI_ROOT      = DATA_4_HI_ROOT

# 데이터셋 그룹. "lfp"는 MIT+HUST, "ncm"은 TJU+CALCE(NCM/LCO 화학종)이고 따로 돌린다.
# 추출 코드는 화학종을 구분하지 않는다. LFP 카테고리(L01–L20, 플래토 기반)도 두 그룹에
# 같은 코드로 계산한다.
DATASET_GROUPS = {
    "lfp": ["MIT", "HUST"],
    "ncm": ["TJU", "CALCE"],
    "all": ["MIT", "HUST", "TJU", "CALCE"],
}

# ── 시간/진행률 상수 ─────────────────────────────────────────────────────────
_PHASE_POS = 0.01        # 전류가 이 값(A)보다 크면 charge
_PHASE_NEG = -0.01       # 전류가 이 값(A)보다 작으면 discharge
_PROGRESS_BATCH = 20     # 사이클 N개마다 진행률 큐에 보고한다. 프로세스 간 통신 부담을 줄인다

# ── 형태학적 거리(DTW/Fréchet) 상수 ──────────────────────────────────────────
_MORPH_GRID = 50   # 보간 그리드 해상도
_DTW_BAND   = 5    # Sakoe-Chiba 밴드 폭. 그리드의 10%만큼 위상 이동을 허용한다
# _dtw_batch가 한 번에 처리하는 곡선 수. 곡선 N개를 한꺼번에 넣으면 (N,50,50) 배열이 생겨
# 장수명 셀에서 메모리가 모자란다. 이 크기로 잘라 피크 메모리를 셀 크기와 무관하게 묶는다.
_DTW_CHUNK  = 2000

# ─────────────────────────────────────────────────────────────────────────────
# HI 키 상수 정의
# ─────────────────────────────────────────────────────────────────────────────

_STAT_LABELS = {
    "v_mean_cw":        "μ_cw(V)",
    "v_std":            "σ(V)",
    "v_skew":           "skew(V)",
    "v_kurt":           "kurt(V)",
    "v_ent":            "H(V)",
    "i_mean":           "μ(|I|)",
    "i_std":            "σ(|I|)",
    "v_med":            "med(V)",
    "corr_qi":          "corr(Q,|I|)",
    "corr_vi":          "corr(V,|I|)",
    "q_abs":            "Q_seg",
    "energy_seg":       "E_seg",
    "v_iqr":            "IQR(V)",
    "v_range":          "Vmax−Vmin",
    "v_p10":            "V(10th pct)",
    "v_p90":            "V(90th pct)",
    "v_samp_ent":       "SampEn(V)",
    "corr_vt":          "corr(V,t)",
    "i_q_slope":        "slope(|I|/Q)",
    "v_detrended_std":  "σ(V detrend)",
}

_DIFF_LABELS = {
    "dvdq_mean":       "μ(dV/dQ)",
    "dvdq_std":        "σ(dV/dQ)",
    "dvdq_max_abs":    "max|dV/dQ|",
    "dvdq_min":        "min(dV/dQ)",
    "dvdq_area":       "∫|dV/dQ|dQ",
    "dqdv_peak_h":     "max(dQ/dV)",
    "dqdv_peak_v":     "V @ peak(dQ/dV)",
    "dqdv_peak_w":     "FWHM(dQ/dV)",
    "dqdv_area":       "∫(dQ/dV)dV",
    "v_trend_slope":   "ΔV/Δt(seg)",
    "dqdv_peak_asym":  "ICA asym",
    "d2vdq2_rms":      "rms(d²V/dQ²)",
    "dvdq_skew":       "skew(dV/dQ)",
    "dvdq_ent":        "H(dV/dQ)",
    "dv_di_seg":       "|ΔV/ΔI|_seg",
    "dqdv_valley_h":   "min(dQ/dV)",
    "dqdv_valley_v":   "V @ valley(dQ/dV)",
    "dvdq_peak_q":     "Q @ max|dV/dQ|",
    "dvdq_flat_q":     "Q @ min|dV/dQ|",
    "dqdv_area_asym":  "ICA area asym",
}

_LFP_LABELS = {
    "plateau_frac":      "plat. frac.",
    "plateau_v_mean":    "μ(V)|plat",
    "plateau_v_std":     "σ(V)|plat",
    "plateau_dvdq_std":  "σ(dV/dQ)|plat",
    "nonlin_idx":        "NL index",
    "v_dev_mid":         "V dev(mid)",
    "v_flatness":        "V flatness",
    "delta_v_rms":       "rms(ΔV)",
    "vq_slope_mid":      "dV/dQ|mid(meas)",
    "inflect_v":         "inflect V",
    "inflect_q_frac":    "inflect q_frac",
    "v_concavity":       "V concav.",
    "phase_entry_dvdq":  "|dV/dQ|_entry",
    "v_q_pearson":       "corr(V,Q)",
    "ica_peak_cnt":      "# ICA peaks",
    "plateau_v_slope":   "slope(V)|plat",
    "v_gradient_exit":   "|dV/dQ|_exit",
    "plateau_q_onset":   "q_onset|plat",
    "dv_dt_plateau":     "dV/dt|plat",
    "v_ent_plateau":     "H(V)|plat",
}

# 카테고리 D: 형태 거리. BOL 곡선 대비 DTW와 이산 Fréchet를 곡선 3종에 계산해 6개다.
_MORPH_LABELS = {
    "vt_dtw":  "DTW(V-t)",       "vq_dtw":  "DTW(V-Q)",       "ve_dtw":  "DTW(V-E)",
    "vt_frec": "Fréchet(V-t)",   "vq_frec": "Fréchet(V-Q)",   "ve_frec": "Fréchet(V-E)",
}

# 세그먼트 HI 열 이름 66개(세그먼트 접미사 없음). 순서는 고정이다.
_SEG_HI_BASES: list = (
    [f"stat_{k}"  for k in STAT_KEYS]  +
    [f"diff_{k}"  for k in DIFF_KEYS]  +
    [f"lfp_{k}"   for k in LFP_KEYS]   +
    [f"morph_{k}" for k in MORPH_KEYS]
)

