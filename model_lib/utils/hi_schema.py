"""SCR 모델 입력 HI의 목록과 순서.

세그먼트 하나의 HI는 STAT(20) + DIFF(20) + LFP(20) + MORPH(6) = 66개다. 이 순서가 곧
hi_00.. 컬럼 순서이고 게이트의 자리 순서다.

용량이 새어 들어가는 HI는 환경변수로 뺀다. N_HI는 남은 개수다.
  SOH_EXCLUDE_STAT_LEAK=1 : stat_q_abs, stat_energy_seg를 뺀다.
  SOH_EXCLUDE_DQDV_LEAK=1 : diff_dqdv_area를 뺀다.
  둘 다 0(기본)이면 66, STAT만 켜면 64, DQDV만 켜면 65, 둘 다 켜면 63이다.

왜 환경변수인가. N_HI는 게이트와 헤드의 층 크기를 정하는 상수이고 여러 모듈이 임포트할 때
읽는다. 명령행 인자를 해석하는 시점에는 이미 늦으므로 프로세스를 띄우기 전에 정해야 한다.
N_HI가 다르면 체크포인트 구조가 다르다. 그래서 평가할 때도 학습 때와 같은 값을 줘야 한다.
run_pipeline.py는 parameters.py의 ACTIVE_N_HI에 맞춰 두 환경변수를 Step 5~6에 넘기고,
train.py는 두 값을 config.yaml에 적어 둔다.

stat_q_abs와 stat_energy_seg에 대한 주의. 세그먼트 길이의 분모가 그 사이클의 실제 용량인
축에서는 stat_q_abs가 현재 용량에 비례해 SOH를 거의 그대로 역산할 수 있다. q_frac_ref 축은
분모가 q_ref(과거 사이클 기준, 노이즈 포함 추정치)라 그 연결이 약해진다. 다만 ref_lag=0이면
q_ref가 현재 용량에 가까워 여전히 누설에 가깝다.
"""

from __future__ import annotations

import os

# 두 값 모두 임포트할 때 한 번만 읽는다. 실행 중에는 바꿀 수 없다.
EXCLUDE_STAT_LEAK: bool = os.environ.get("SOH_EXCLUDE_STAT_LEAK", "0") == "1"

# diff_dqdv_area는 stat_q_abs와 상관이 높고 capacity_Ah와도 직접 상관이 있어 같은 누설
# 계열로 본다. diff_dvdq_area는 capacity_Ah와 상관이 거의 없어 이 계열이 아니다.
EXCLUDE_DQDV_LEAK: bool = os.environ.get("SOH_EXCLUDE_DQDV_LEAK", "0") == "1"

STAT_KEYS: list[str] = [
    "v_mean_cw", "v_std", "v_skew", "v_kurt", "v_ent",
    "i_mean", "i_std", "v_med", "corr_qi", "corr_vi",
    "q_abs", "energy_seg", "v_iqr", "v_range", "v_p10",
    "v_p90", "v_samp_ent", "corr_vt", "i_q_slope", "v_detrended_std",
]

DIFF_KEYS: list[str] = [
    "dvdq_mean", "dvdq_std", "dvdq_max_abs", "dvdq_min", "dvdq_area",
    "dqdv_peak_h", "dqdv_peak_v", "dqdv_peak_w", "dqdv_area", "v_trend_slope",
    "dqdv_peak_asym", "d2vdq2_rms", "dvdq_skew", "dvdq_ent", "dv_di_seg",
    "dqdv_valley_h", "dqdv_valley_v", "dvdq_peak_q", "dvdq_flat_q", "dqdv_area_asym",
]

LFP_KEYS: list[str] = [
    "plateau_frac", "plateau_v_mean", "plateau_v_std", "plateau_dvdq_std",
    "nonlin_idx", "v_dev_mid", "v_flatness", "delta_v_rms",
    "vq_slope_mid", "inflect_v", "inflect_q_frac", "v_concavity",
    "phase_entry_dvdq", "v_q_pearson", "ica_peak_cnt",
    "plateau_v_slope", "v_gradient_exit", "plateau_q_onset", "dv_dt_plateau", "v_ent_plateau",
]

MORPH_KEYS: list[str] = [
    "vt_dtw", "vq_dtw", "ve_dtw", "vt_frec", "vq_frec", "ve_frec",
]


def _iter_included_hi_keys():
    """(category, key)를 stat → diff → lfp → morph 순서로 내놓는다. 제외 설정을 반영한다.

    HI 순서를 정하는 곳은 여기 하나다. 이 모듈의 다른 함수는 모두 이 순서를 쓴다.
    """
    stat_exclude: set[str] = {"q_abs", "energy_seg"} if EXCLUDE_STAT_LEAK else set()
    diff_exclude: set[str] = {"dqdv_area"} if EXCLUDE_DQDV_LEAK else set()
    for key in STAT_KEYS:
        if key not in stat_exclude:
            yield "stat", key
    for key in DIFF_KEYS:
        if key not in diff_exclude:
            yield "diff", key
    for key in LFP_KEYS:
        yield "lfp", key
    for key in MORPH_KEYS:
        yield "morph", key


def get_hi_cols_for_seg(seg: str) -> list[str]:
    """seg를 접미사로 붙인 HI 컬럼명 N_HI개를 순서대로 돌려준다. 예: "stat_v_std_chg"."""
    return [f"{cat}_{key}_{seg}" for cat, key in _iter_included_hi_keys()]


def get_hi_category_counts() -> list[tuple[str, int]]:
    """(category, HI 개수)를 stat → diff → lfp → morph 순서로 돌려준다.

    HI 블록에서 같은 카테고리는 연속 구간이다. cap_heads.py가 카테고리 토큰을 나눌 때 쓴다.
    """
    counts: list[tuple[str, int]] = []
    for cat, _ in _iter_included_hi_keys():
        if counts and counts[-1][0] == cat:
            counts[-1] = (cat, counts[-1][1] + 1)
        else:
            counts.append((cat, 1))
    return counts


def get_native_hi_cols() -> list[str]:
    """native seg pkl의 HI 컬럼명 N_HI개를 순서대로 돌려준다. 접미사가 없다. 예: "stat_v_mean_cw"."""
    return [f"{cat}_{key}" for cat, key in _iter_included_hi_keys()]


N_HI: int = len(get_hi_cols_for_seg("dis_hi"))  # 기본 66. 제외 설정에 따라 65, 64, 63

