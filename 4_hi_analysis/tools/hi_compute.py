"""HI 계산식 모음. HI 하나가 함수 하나다.

각 HI는 ``@hi``로 등록한 함수이고 세그먼트 하나를 담은 ``W``를 받아 float를 돌려준다.
함수 이름이 곧 HI 이름이다. ``@hi def my_feature(w): ...``를 추가하면 등록된다.
이름은 hi_schema.py의 키(stat_v_mean_cw, diff_v_trend_slope 등)와 같아야 한다. 저장된 pkl과
모델 체크포인트가 이 이름을 쓴다.

여러 HI가 같이 쓰는 무거운 중간 결과(``W.vq`` V-Q 곡선, ``W.ica`` dQ/dV 곡선, ``W.q_rel``,
``W.t_norm``)는 ``W``에 한 번만 계산해 둔다.

그룹은 stat 20개, diff 20개, lfp 20개, morph 6개로 모두 66개다. 계산할 수 없는 HI는 NaN이다.
logics.py는 ``_seg_stat``, ``_seg_diff``, ``_seg_lfp``로 앞의 60개를 계산한다.
morph는 세그먼트의 V-t, V-Q, V-E 곡선과 그 셀의 BOL 곡선 사이의 DTW, Fréchet 거리다.
여기서는 곡선(``_seg_morph_curves``)만 만든다. 거리는 logics.py가 ``_dtw_batch``로 셀 단위로
묶어 계산한다. 이 파일의 ``_dtw_distance``, ``_frechet_distance``는 곡선 한 쌍용이다.
"""

from __future__ import annotations
from functools import cached_property
import numpy as np
from scipy.signal import find_peaks, savgol_filter
from scipy.stats import kurtosis as sp_kurtosis
from scipy.stats import skew as sp_skew

if not hasattr(np, "trapezoid"):        # numpy<2.0 호환
    np.trapezoid = np.trapz

# ── 상수 ──────────────────────────────────────────────────────────────────────
THETA_FLAT  = 0.25    # 플래토 판별 임계값 [V/Ah]. |dV/dQ|가 이보다 작은 빈이 플래토다
_MORPH_GRID = 50      # morph 곡선 보간 그리드 해상도
_DTW_BAND   = 5       # Sakoe-Chiba 밴드 폭
MORPH_KEYS  = ["vt_dtw", "vq_dtw", "ve_dtw", "vt_frec", "vq_frec", "ve_frec"]

_HI: dict = {}        # 등록부. HI 이름 → 함수, 정의한 순서대로


# ── 공유 곡선 헬퍼 ─────────────────────────────────────────────────────────────

def _build_vq_curve(vs, ims, dts, n_bins=None):
    """전하량을 균등한 빈으로 나눠 V-Q 곡선과 dV/dQ를 만든다.

    빈마다 전압을 평균하고, 빈 곳은 보간한 뒤 Savitzky-Golay로 스무딩한다(창 최대 15).
    dV/dQ는 스무딩한 전압의 기울기다. 빈 수는 n_bins가 None이면 점 수의 1/3을 8~30으로 자른다.

    Returns:
        (qm, v_sm, dvdq_sm, q_tot). qm은 빈 중심 전하량, q_tot은 세그먼트 전하량(Ah)이다.
        전하량이 0.005 Ah 미만이거나 점이 6개 미만이면 배열이 모두 NaN이다.
    """
    q_rel = np.cumsum(ims * dts) / 3600.0
    q_tot = float(q_rel[-1]) if len(q_rel) > 0 else 0.0
    n = len(vs)
    if n_bins is None:
        n_bins = max(8, min(30, n // 3))
    if q_tot < 0.005 or n < 6 or n_bins < 4:
        empty = np.full(max(n_bins, 1), np.nan)
        return empty, empty, empty, q_tot
    dq_b = q_tot / n_bins
    q_e  = np.linspace(0.0, q_tot, n_bins + 1)
    qm   = (q_e[:-1] + q_e[1:]) / 2
    v_av = np.full(n_bins, np.nan)
    for j in range(n_bins):
        m = (q_rel >= q_e[j]) & (q_rel < q_e[j + 1])
        if m.sum() > 0:
            v_av[j] = float(np.mean(vs[m]))
    vld = np.isfinite(v_av)
    if vld.sum() < 4:
        return qm, v_av, np.full(n_bins, np.nan), q_tot
    v_sm = np.interp(qm, qm[vld], v_av[vld])
    ws   = min(15, n_bins - (1 - n_bins % 2))
    ws   = max(3, ws if ws % 2 == 1 else ws - 1)
    try:
        v_sm = savgol_filter(v_sm, ws, min(3, ws - 1))
    except Exception:
        pass
    dvdq_sm = np.gradient(v_sm, dq_b)
    return qm, v_sm, dvdq_sm, q_tot


def _build_ica_seg(vs, ims, dts):
    """전압을 균등한 빈으로 나눠 dQ/dV(ICA) 곡선을 만들고 스무딩한다.

    Returns:
        (vmids, dqdv_sm). vmids는 빈 중심 전압이다. 전압 범위가 0.01 V 미만이거나 점이 6개
        미만이면 둘 다 빈 배열이다.
    """
    vr = float(vs.max() - vs.min()) if len(vs) > 1 else 0.0
    if vr < 0.01 or len(vs) < 6:
        return np.array([]), np.array([])
    v_lo = float(vs.min()) - 0.002
    v_hi = float(vs.max()) + 0.002
    n_b  = max(8, min(30, int(vr / 0.01)))
    edges = np.linspace(v_lo, v_hi, n_b + 1)
    dv    = edges[1] - edges[0]
    vmids = (edges[:-1] + edges[1:]) / 2
    dqdv  = np.zeros(n_b)
    for j in range(n_b):
        m = (vs >= edges[j]) & (vs < edges[j + 1])
        if m.sum() > 0:
            dqdv[j] = np.sum(ims[m] * dts[m]) / 3600.0 / dv
    ws = min(15, n_b - (1 - n_b % 2))
    ws = max(3, ws if ws % 2 == 1 else ws - 1)
    try:
        dqdv_sm = savgol_filter(dqdv, ws, min(3, ws - 1))
    except Exception:
        dqdv_sm = dqdv
    return vmids, dqdv_sm


def _peak_fwhm_asym(arr, pk_idx, x_arr):
    """피크의 반치폭(FWHM)과 비대칭도(왼쪽 반폭 / 오른쪽 반폭)를 (fwhm, asym)으로 돌려준다.

    피크 높이가 0 이하이거나 한쪽에서 반높이 지점을 찾지 못하면 (NaN, NaN)이다.
    """
    h = float(arr[pk_idx])
    if h <= 0:
        return np.nan, np.nan
    half = h / 2.0
    left_idx = 0
    for j in range(pk_idx, -1, -1):
        if arr[j] <= half:
            left_idx = j
            break
    right_idx = len(arr) - 1
    for j in range(pk_idx, len(arr)):
        if arr[j] <= half:
            right_idx = j
            break
    if left_idx == pk_idx or right_idx == pk_idx:
        return np.nan, np.nan
    fwhm     = float(x_arr[right_idx] - x_arr[left_idx])
    x_peak   = float(x_arr[pk_idx])
    left_hw  = x_peak - float(x_arr[left_idx])
    right_hw = float(x_arr[right_idx]) - x_peak
    if right_hw < 1e-9:
        return fwhm, np.nan
    return fwhm, left_hw / right_hw


def _seg_morph_curves(vs, ims, dts):
    """세그먼트의 V-t, V-Q, V-E 곡선을 [0,1]로 정규화한 그리드(_MORPH_GRID점)에 보간한다.

    Returns:
        (vt, vq, ve). 가로축은 각각 누적 시간, 누적 전하량, 누적 에너지를 끝값으로 나눈 것이다.
        끝값이 너무 작은 곡선은 None이다. 점이 6개 미만이면 셋 다 None이다.
    """
    if len(vs) < 6:
        return None, None, None
    t_cum = np.cumsum(dts)
    q_cum = np.cumsum(np.abs(ims) * dts) / 3600.0
    e_cum = np.cumsum(vs * np.abs(ims) * dts) / 3600.0
    grid  = np.linspace(0.0, 1.0, _MORPH_GRID)

    def _interp(x_raw, min_val=1e-9):
        xf = float(x_raw[-1])
        if xf < min_val:
            return None
        return np.interp(grid, x_raw / xf, vs)

    return _interp(t_cum), _interp(q_cum, 1e-4), _interp(e_cum, 1e-7)


def _dtw_distance(a, b):
    """길이가 같은 두 곡선의 Sakoe-Chiba 밴드 DTW 거리. 경로 비용을 길이 n으로 나눈다."""
    n = len(a)
    d = np.abs(a[:, None] - b[None, :])
    dtw = np.full((n, n), np.inf)
    dtw[0, 0] = d[0, 0]
    for j in range(1, min(_DTW_BAND + 1, n)):
        dtw[0, j] = dtw[0, j - 1] + d[0, j]
    for i in range(1, n):
        dtw[i, 0] = dtw[i - 1, 0] + d[i, 0]
    for i in range(1, n):
        j_lo = max(1, i - _DTW_BAND)
        j_hi = min(n, i + _DTW_BAND + 1)
        for j in range(j_lo, j_hi):
            best = dtw[i - 1, j]
            if dtw[i, j - 1]     < best: best = dtw[i, j - 1]
            if dtw[i - 1, j - 1] < best: best = dtw[i - 1, j - 1]
            dtw[i, j] = d[i, j] + best
    return float(dtw[n - 1, n - 1]) / n


def _frechet_distance(a, b):
    """이산 Fréchet 거리. 같은 x 그리드 위의 두 곡선에서는 max|a-b|로 계산한다."""
    return float(np.max(np.abs(a - b)))


# ── @hi 등록 데코레이터 + W 창 객체 ──────────────────────────────────────────

def hi(fn):
    """HI 함수를 등록하는 데코레이터. 함수 이름이 HI 이름이 된다."""
    _HI[fn.__name__] = fn
    return fn


class W:
    """세그먼트 하나의 원시 배열과, 처음 쓸 때 한 번만 계산하는 공유 중간 결과.

    Attributes:
        v: 전압 배열.
        ai: |전류|.
        dt: 샘플 간격(초). 음수는 0으로 자른다.
        q: 누적 전하량(Ah).
        q_rel: 세그먼트 시작을 0으로 둔 누적 전하량.
        dQ: q의 마지막 값.
        vrange: 전압 최대 - 최소.
        t_norm: 0~1로 정규화한 경과 시간. 총 시간이 0이면 None.
        vq: _build_vq_curve의 결과 (qm, v_sm, dvdq_sm, q_tot).
        ica: _build_ica_seg의 결과 (vmids, dqdv_sm).
    """

    def __init__(self, v, i, t):
        self.v = np.asarray(v, float)
        self.i = np.asarray(i, float)
        self.t = np.asarray(t, float)

    @cached_property
    def ai(self):
        return np.abs(self.i)

    @cached_property
    def dt(self):
        return np.clip(np.diff(self.t, prepend=self.t[0]), 0.0, None)

    @cached_property
    def q(self):
        return np.cumsum(self.ai * self.dt) / 3600.0

    @cached_property
    def q_rel(self):
        return self.q - self.q[0]

    @cached_property
    def dQ(self):
        return float(self.q[-1])

    @cached_property
    def vrange(self):
        return float(self.v.max() - self.v.min())

    @cached_property
    def t_norm(self):
        ts = np.zeros(len(self.dt))
        ts[1:] = np.cumsum(self.dt[1:])
        tt = float(ts[-1])
        return ts / tt if tt > 0 else None

    @cached_property
    def vq(self):
        return _build_vq_curve(self.v, self.ai, self.dt)

    @cached_property
    def ica(self):
        return _build_ica_seg(self.v, self.ai, self.dt)

    @classmethod
    def from_segment(cls, vs, ims, dts, qcs):
        """이미 계산된 세그먼트 배열(전압, |전류|, dt, 누적 전하량)로 W를 만든다.

        받은 값을 ai, dt, q, q_rel에 그대로 넣어 다시 계산하지 않게 한다. i와 t는 None이다.
        """
        w = cls.__new__(cls)
        w.v = np.asarray(vs, float)
        w.i = None
        w.t = None
        q = np.asarray(qcs, float)
        w.__dict__["ai"]    = np.asarray(ims, float)
        w.__dict__["dt"]    = np.asarray(dts, float)
        w.__dict__["q"]     = q
        w.__dict__["q_rel"] = q - q[0]
        return w


# ═══════════════════════════ A. stat (통계) — 20 ═══════════════════════════

@hi
def stat_v_mean_cw(w):
    """S01 전하 가중 평균 전압 Σ(V·|I|·dt)/Σ(|I|·dt). 분모가 0에 가까우면 단순 평균."""
    if len(w.v) < 5: return np.nan
    den = float(np.sum(w.ai * w.dt))
    return float(np.sum(w.v * w.ai * w.dt)) / den if den > 1e-9 else float(np.mean(w.v))

@hi
def stat_v_std(w):
    """S02 전압의 표준편차."""
    return float(np.std(w.v)) if len(w.v) >= 5 else np.nan

@hi
def stat_v_skew(w):
    """S03 전압 분포의 왜도."""
    return float(sp_skew(w.v)) if len(w.v) >= 5 else np.nan

@hi
def stat_v_kurt(w):
    """S04 전압 분포의 초과 첨도(정규분포가 0)."""
    return float(sp_kurtosis(w.v)) if len(w.v) >= 5 else np.nan

@hi
def stat_v_ent(w):
    """S05 전압 히스토그램(20빈)의 섀넌 엔트로피 -Σ p·ln p."""
    if len(w.v) < 5: return np.nan
    cnt = np.histogram(w.v, bins=20)[0].astype(float)
    tot = cnt.sum()
    if tot <= 0: return np.nan
    p = cnt[cnt > 0] / tot
    return float(-np.sum(p * np.log(p)))

@hi
def stat_i_mean(w):
    """S06 |I|의 평균."""
    return float(np.mean(w.ai)) if len(w.v) >= 5 else np.nan

@hi
def stat_i_std(w):
    """S07 |I|의 표준편차."""
    return float(np.std(w.ai)) if len(w.v) >= 5 else np.nan

@hi
def stat_v_med(w):
    """S08 전압의 중앙값."""
    return float(np.median(w.v)) if len(w.v) >= 5 else np.nan

@hi
def stat_corr_qi(w):
    """S09 누적 전하량과 |I|의 피어슨 상관."""
    if len(w.v) < 5: return np.nan
    if np.std(w.q_rel) > 1e-9 and np.std(w.ai) > 1e-9:
        return float(np.corrcoef(w.q_rel, w.ai)[0, 1])
    return np.nan

@hi
def stat_corr_vi(w):
    """S10 전압과 |I|의 피어슨 상관."""
    if len(w.v) < 5: return np.nan
    if np.std(w.v) > 1e-6 and np.std(w.ai) > 1e-9:
        return float(np.corrcoef(w.v, w.ai)[0, 1])
    return np.nan

@hi
def stat_q_abs(w):
    """S11 세그먼트 전하량 Σ(|I|·dt)/3600 [Ah]."""
    return float(np.sum(w.ai * w.dt) / 3600.0) if len(w.v) >= 5 else np.nan

@hi
def stat_energy_seg(w):
    """S12 세그먼트 에너지 Σ(V·|I|·dt)/3600 [Wh]."""
    return float(np.sum(w.v * w.ai * w.dt) / 3600.0) if len(w.v) >= 5 else np.nan

@hi
def stat_v_iqr(w):
    """S13 전압의 사분위 범위(75번째 - 25번째 백분위수)."""
    return float(np.percentile(w.v, 75) - np.percentile(w.v, 25)) if len(w.v) >= 5 else np.nan

@hi
def stat_v_range(w):
    """S14 전압 범위 Vmax - Vmin."""
    return float(w.v.max() - w.v.min()) if len(w.v) >= 5 else np.nan

@hi
def stat_v_p10(w):
    """S15 전압의 10번째 백분위수."""
    return float(np.percentile(w.v, 10)) if len(w.v) >= 5 else np.nan

@hi
def stat_v_p90(w):
    """S16 전압의 90번째 백분위수."""
    return float(np.percentile(w.v, 90)) if len(w.v) >= 5 else np.nan

@hi
def stat_v_samp_ent(w):
    """S17 전압의 샘플 엔트로피(m=2, r=0.2σ). O(n²)이라 점이 200개를 넘으면 솎아서 계산한다."""
    v = w.v; n = len(v)
    if n < 10: return np.nan
    r_tol = 0.2 * float(np.std(v))
    if r_tol <= 0: return np.nan
    xs = v[::max(1, n // 200)] if n > 200 else v
    ns = len(xs)
    if ns < 10: return np.nan
    w2 = np.column_stack([xs[:-1],  xs[1:]])
    w3 = np.column_stack([xs[:-2],  xs[1:-1], xs[2:]])
    c2 = np.max(np.abs(w2[:, None, :] - w2[None, :, :]), axis=2)
    c3 = np.max(np.abs(w3[:, None, :] - w3[None, :, :]), axis=2)
    np.fill_diagonal(c2, np.inf); np.fill_diagonal(c3, np.inf)
    B_se = int(np.sum(c2 <= r_tol)); A_se = int(np.sum(c3 <= r_tol))
    return float(-np.log(A_se / B_se)) if (B_se > 0 and A_se > 0) else np.nan

@hi
def stat_corr_vt(w):
    """S18 전압과 정규화 시간의 피어슨 상관."""
    if len(w.v) < 5 or w.t_norm is None or np.std(w.v) <= 1e-6: return np.nan
    return float(np.corrcoef(w.v, w.t_norm)[0, 1])

@hi
def stat_i_q_slope(w):
    """S19 |I|를 누적 전하량에 선형 회귀한 기울기."""
    if len(w.v) < 5 or np.std(w.q_rel) <= 1e-9: return np.nan
    A = np.column_stack([w.q_rel, np.ones(len(w.v))])
    return float(np.linalg.lstsq(A, w.ai, rcond=None)[0][0])

@hi
def stat_v_detrended_std(w):
    """S20 전압에서 시간에 대한 선형 추세를 뺀 잔차의 표준편차."""
    if len(w.v) < 5 or w.t_norm is None: return np.nan
    A = np.column_stack([w.t_norm, np.ones(len(w.v))])
    coef = np.linalg.lstsq(A, w.v, rcond=None)[0]
    return float(np.std(w.v - A @ coef))


# ═══════════════════════════ B. diff (미분) — 20 ═══════════════════════════
# 공유 곡선: w.vq = (qm, v_sm, dvdq_sm, q_tot), w.ica = (vmids, dqdv_sm).
# 아래에서 dV/dQ와 dQ/dV는 모두 빈으로 묶어 스무딩한 곡선이다.

def _vd(w):
    """dV/dQ 계열 HI의 공통 입력 (qm, dvdq_sm, 유한값 마스크, 유한한 dV/dQ 값)을 돌려준다.

    점이 6개 미만이거나 전하량이 0.005 Ah 이하이거나 유한한 값이 3개 미만이면 None이다.
    """
    qm, v_sm, dvdq_sm, q_tot = w.vq
    if len(w.v) < 6 or q_tot <= 0.005 or not np.any(np.isfinite(dvdq_sm)):
        return None
    fin = np.isfinite(dvdq_sm); vd = dvdq_sm[fin]
    return (qm, dvdq_sm, fin, vd) if len(vd) >= 3 else None

@hi
def diff_dvdq_mean(w):
    """D01 dV/dQ의 평균."""
    r = _vd(w); return float(np.mean(r[3])) if r else np.nan

@hi
def diff_dvdq_std(w):
    """D02 dV/dQ의 표준편차."""
    r = _vd(w); return float(np.std(r[3])) if r else np.nan

@hi
def diff_dvdq_max_abs(w):
    """D03 |dV/dQ|의 최댓값."""
    r = _vd(w); return float(np.max(np.abs(r[3]))) if r else np.nan

@hi
def diff_dvdq_min(w):
    """D04 dV/dQ의 최솟값(부호 포함)."""
    r = _vd(w); return float(np.min(r[3])) if r else np.nan

@hi
def diff_dvdq_area(w):
    """D05 ∫|dV/dQ| dQ(사다리꼴 적분)."""
    r = _vd(w)
    if not r: return np.nan
    qm, dvdq_sm, fin, _ = r
    return float(np.trapezoid(np.abs(dvdq_sm[fin]), qm[fin]))

@hi
def diff_dqdv_peak_h(w):
    """D06 ICA 피크 높이. dQ/dV의 최댓값이고 양수가 아니면 NaN."""
    vmids, dqdv_sm = w.ica
    if len(vmids) < 4: return np.nan
    pk = int(np.argmax(dqdv_sm))
    return float(dqdv_sm[pk]) if dqdv_sm[pk] > 0 else np.nan

@hi
def diff_dqdv_peak_v(w):
    """D07 ICA 피크가 있는 전압."""
    vmids, dqdv_sm = w.ica
    if len(vmids) < 4: return np.nan
    pk = int(np.argmax(dqdv_sm))
    return float(vmids[pk]) if dqdv_sm[pk] > 0 else np.nan

@hi
def diff_dqdv_peak_w(w):
    """D08 ICA 피크의 반치폭(FWHM) [V]."""
    vmids, dqdv_sm = w.ica
    if len(vmids) < 4: return np.nan
    pk = int(np.argmax(dqdv_sm))
    if dqdv_sm[pk] <= 0: return np.nan
    return _peak_fwhm_asym(dqdv_sm, pk, vmids)[0]

@hi
def diff_dqdv_area(w):
    """D09 ∫max(dQ/dV, 0) dV. ICA 곡선 아래 면적이다."""
    vmids, dqdv_sm = w.ica
    return float(np.trapezoid(np.maximum(dqdv_sm, 0), vmids)) if len(vmids) >= 4 else np.nan

@hi
def diff_v_trend_slope(w):
    """D10 세그먼트 처음과 끝 전압의 차를 총 시간으로 나눈 기울기 [V/s]."""
    dt_tot = float(np.sum(w.dt))
    return float(w.v[-1] - w.v[0]) / dt_tot if (len(w.v) >= 6 and dt_tot >= 1.0) else np.nan

@hi
def diff_dqdv_peak_asym(w):
    """D11 ICA 피크의 비대칭도. 왼쪽 반폭 / 오른쪽 반폭."""
    vmids, dqdv_sm = w.ica
    if len(vmids) < 4: return np.nan
    pk = int(np.argmax(dqdv_sm))
    if dqdv_sm[pk] <= 0: return np.nan
    return _peak_fwhm_asym(dqdv_sm, pk, vmids)[1]

@hi
def diff_d2vdq2_rms(w):
    """D12 d²V/dQ²의 RMS."""
    r = _vd(w)
    if not r: return np.nan
    qm, dvdq_sm, _, _ = r
    dq_b = float(qm[1] - qm[0]) if len(qm) > 1 else 1.0
    d2 = np.gradient(dvdq_sm, dq_b); fin2 = np.isfinite(d2)
    return float(np.sqrt(np.mean(d2[fin2] ** 2))) if fin2.sum() > 0 else np.nan

@hi
def diff_dvdq_skew(w):
    """D13 dV/dQ 분포의 왜도."""
    r = _vd(w); return float(sp_skew(r[3])) if r else np.nan

@hi
def diff_dvdq_ent(w):
    """D14 |dV/dQ| 히스토그램(10빈)의 섀넌 엔트로피."""
    r = _vd(w)
    if not r: return np.nan
    cnt = np.histogram(np.abs(r[3]), bins=10)[0].astype(float); tot = cnt.sum()
    if tot <= 0: return np.nan
    p = cnt[cnt > 0] / tot
    return float(-np.sum(p * np.log(p)))

@hi
def diff_dv_di_seg(w):
    """D15 동적 저항. 전류가 변한 인접 샘플 쌍의 |ΔV/ΔI| 평균이다.

    |ΔI| > 0.01 A이고 간격이 2초 미만인 쌍만 쓴다. 그런 쌍이 없으면(CC 구간) 0.0이다.
    """
    if len(w.v) < 6: return np.nan
    dv = np.diff(w.v); di = np.diff(w.ai); dta = w.dt[1:]
    valid = (np.abs(di) > 0.01) & (dta < 2.0) & (dta > 0)
    if valid.sum() == 0:
        return 0.0   # CC 구간
    r = np.abs(dv[valid] / di[valid]); r = r[r < 1000.0]
    return float(np.mean(r)) if len(r) > 0 else np.nan


def _dqdv_valley(w):
    """D16, D17의 공통 계산. ICA 밸리의 (높이, 전압)을 돌려준다.

    피크 양쪽에서 dQ/dV가 가장 낮은 점을 찾고, 피크 높이의 20% 이하인 것만 밸리로 본다.
    양쪽 다 밸리면 피크에서 전압이 더 먼 쪽을 고른다. 없으면 (NaN, NaN)이다.
    """
    vmids, dqdv_sm = w.ica
    if len(vmids) < 6: return np.nan, np.nan
    pk = int(np.argmax(dqdv_sm)); pkh = float(dqdv_sm[pk])
    if not (pkh > 0 and pk >= 2 and pk <= len(dqdv_sm) - 3): return np.nan, np.nan
    li = int(np.argmin(dqdv_sm[:pk])); ri = pk + 1 + int(np.argmin(dqdv_sm[pk + 1:]))
    lh, rh = float(dqdv_sm[li]), float(dqdv_sm[ri])
    lv, rv = float(vmids[li]), float(vmids[ri])
    lval = lh <= 0.2 * pkh; rval = rh <= 0.2 * pkh
    if not (lval or rval): return np.nan, np.nan
    vpk = float(vmids[pk])
    if lval and rval:
        vh, vv = (lh, lv) if (vpk - lv) >= (rv - vpk) else (rh, rv)
    elif lval:
        vh, vv = lh, lv
    else:
        vh, vv = rh, rv
    return vh, vv

@hi
def diff_dqdv_valley_h(w):
    """D16 ICA 밸리의 dQ/dV 값. 밸리가 없으면 0.0."""
    h, _ = _dqdv_valley(w)
    return h if not np.isnan(h) else 0.0

@hi
def diff_dqdv_valley_v(w):
    """D17 ICA 밸리의 전압. 밸리가 없으면 0.0."""
    _, v = _dqdv_valley(w)
    return v if not np.isnan(v) else 0.0

@hi
def diff_dvdq_peak_q(w):
    """D18 |dV/dQ|가 가장 큰 지점의 위치. 세그먼트 전하량에 대한 비율이다."""
    qm, v_sm, dvdq_sm, q_tot = w.vq
    fin = np.isfinite(dvdq_sm)
    if len(w.v) < 6 or q_tot <= 0.005 or fin.sum() < 3: return np.nan
    return float(qm[fin][int(np.argmax(np.abs(dvdq_sm[fin])))]) / q_tot

@hi
def diff_dvdq_flat_q(w):
    """D19 |dV/dQ|가 가장 작은 지점(평탄점)의 위치. 세그먼트 전하량에 대한 비율이다."""
    qm, v_sm, dvdq_sm, q_tot = w.vq
    fin = np.isfinite(dvdq_sm)
    if len(w.v) < 6 or q_tot <= 0.005 or fin.sum() < 3: return np.nan
    return float(qm[fin][int(np.argmin(np.abs(dvdq_sm[fin])))]) / q_tot

@hi
def diff_dqdv_area_asym(w):
    """D20 ICA 면적 비대칭. 피크 왼쪽 면적 / 오른쪽 면적."""
    vmids, dqdv_sm = w.ica
    if len(vmids) < 4: return np.nan
    pk = int(np.argmax(dqdv_sm))
    if not (float(dqdv_sm[pk]) > 0 and pk >= 1 and pk <= len(dqdv_sm) - 2): return np.nan
    al = float(np.trapezoid(np.maximum(dqdv_sm[:pk + 1], 0), vmids[:pk + 1]))
    ar = float(np.trapezoid(np.maximum(dqdv_sm[pk:],     0), vmids[pk:]))
    return float(al / ar) if (al > 1e-9 and ar > 1e-9) else np.nan


# ═══════════════════════════ C. lfp (LFP 특징) — 20 ═══════════════════════════

def _plateau(w):
    """LFP 계열 HI의 공통 입력을 돌려준다.

    Returns:
        (qm, v_sm, dvdq_sm, q_tot, fin_b, plt_mask, dq_b, n_b). fin_b는 값이 유한한 빈,
        plt_mask는 그중 |dV/dQ| < THETA_FLAT인 플래토 빈, dq_b는 빈 폭, n_b는 빈 수다.
        점이 6개 미만이거나 전하량이 0.005 Ah 미만이면 None이다.
    """
    if len(w.v) < 6: return None
    qm, v_sm, dvdq_sm, q_tot = w.vq
    if q_tot < 0.005: return None
    dq_b     = float(qm[1] - qm[0]) if len(qm) > 1 else 1.0
    fin_b    = np.isfinite(dvdq_sm) & np.isfinite(v_sm)
    plt_mask = fin_b & (np.abs(dvdq_sm) < THETA_FLAT)
    return qm, v_sm, dvdq_sm, q_tot, fin_b, plt_mask, dq_b, len(qm)

@hi
def lfp_plateau_frac(w):
    """L01 전체 빈 중 플래토 빈의 비율."""
    p = _plateau(w)
    if p is None: return np.nan
    *_, plt_mask, dq_b, n_b = p
    return float(plt_mask.sum()) / n_b if n_b > 0 else 0.0

@hi
def lfp_plateau_v_mean(w):
    """L02 플래토 빈의 평균 전압. 플래토 빈이 너무 적으면 NaN."""
    p = _plateau(w)
    if p is None: return np.nan
    qm, v_sm, dvdq_sm, q_tot, fin_b, plt_mask, dq_b, n_b = p
    if plt_mask.sum() < max(2, int(0.05 * n_b)): return np.nan
    return float(np.mean(v_sm[plt_mask]))

@hi
def lfp_plateau_v_std(w):
    """L03 플래토 빈 전압의 표준편차."""
    p = _plateau(w)
    if p is None: return np.nan
    qm, v_sm, dvdq_sm, q_tot, fin_b, plt_mask, dq_b, n_b = p
    if plt_mask.sum() < max(2, int(0.05 * n_b)): return np.nan
    return float(np.std(v_sm[plt_mask]))

@hi
def lfp_plateau_dvdq_std(w):
    """L04 플래토 빈 dV/dQ의 표준편차. 히스테리시스와 불균일도의 지표다."""
    p = _plateau(w)
    if p is None: return np.nan
    qm, v_sm, dvdq_sm, q_tot, fin_b, plt_mask, dq_b, n_b = p
    if plt_mask.sum() < max(2, int(0.05 * n_b)): return np.nan
    plt_dv = dvdq_sm[plt_mask]
    fin_pd = np.isfinite(plt_dv)
    return float(np.std(plt_dv[fin_pd])) if fin_pd.sum() >= 3 else np.nan

@hi
def lfp_nonlin_idx(w):
    """L05 비선형 지수. V-Q 곡선이 양 끝을 이은 직선에서 벗어난 RMS를 전압 범위로 나눈다."""
    p = _plateau(w)
    if p is None: return np.nan
    qm, v_sm, dvdq_sm, q_tot, fin_b, plt_mask, dq_b, n_b = p
    if fin_b.sum() < 4: return np.nan
    v_lin = np.interp(qm, [qm[0], qm[-1]], [v_sm[0], v_sm[-1]])
    v_rng = float(v_sm[fin_b].max() - v_sm[fin_b].min())
    if v_rng <= 1e-4: return np.nan
    return float(np.sqrt(np.mean((v_sm[fin_b] - v_lin[fin_b]) ** 2))) / v_rng

@hi
def lfp_v_dev_mid(w):
    """L06 전하량 중간점에서 V-Q 곡선과 양 끝을 이은 직선의 전압 차."""
    p = _plateau(w)
    if p is None: return np.nan
    qm, v_sm, dvdq_sm, q_tot, fin_b, plt_mask, dq_b, n_b = p
    if not fin_b.any(): return np.nan
    q_mid     = q_tot / 2.0
    v_mid     = float(np.interp(q_mid, qm, v_sm))
    v_lin_mid = float(np.interp(q_mid, [qm[0], qm[-1]], [v_sm[0], v_sm[-1]]))
    return v_mid - v_lin_mid

@hi
def lfp_v_flatness(w):
    """L07 평탄도 1 - σ(V)/(Vmax - Vmin)."""
    if len(w.v) < 6: return np.nan
    if w.vq[3] < 0.005: return np.nan
    v_rng_raw = float(w.v.max() - w.v.min())
    return 1.0 - float(np.std(w.v)) / v_rng_raw if v_rng_raw > 1e-4 else np.nan

@hi
def lfp_delta_v_rms(w):
    """L08 인접 샘플 전압 차의 RMS. 간격이 1초 이상인 샘플만 쓴다."""
    if len(w.v) < 6 or w.vq[3] < 0.005 or len(w.v) <= 1: return np.nan
    slow = w.dt[1:] >= 1.0
    if slow.sum() == 0: return np.nan
    dv = np.diff(w.v)[slow]
    return float(np.sqrt(np.mean(dv ** 2)))

@hi
def lfp_vq_slope_mid(w):
    """L09 전하량 중간점의 dV/dQ. OCV가 아니라 측정 전압으로 계산한다."""
    p = _plateau(w)
    if p is None: return np.nan
    qm, v_sm, dvdq_sm, q_tot, fin_b, plt_mask, dq_b, n_b = p
    if not fin_b.any(): return np.nan
    return float(np.interp(q_tot / 2.0, qm, dvdq_sm))


def _inflect(w):
    """L10, L11의 공통 계산. V-Q 변곡점의 (전압, 위치 비율)을 돌려준다.

    d²V/dQ²의 부호가 바뀌는 빈 중 |d²V/dQ²|가 가장 큰 곳을 변곡점으로 본다.
    없으면 (NaN, NaN)이다.
    """
    p = _plateau(w)
    if p is None: return np.nan, np.nan
    qm, v_sm, dvdq_sm, q_tot, fin_b, plt_mask, dq_b, n_b = p
    if not (fin_b.sum() >= 6 and n_b >= 6): return np.nan, np.nan
    d2 = np.gradient(dvdq_sm, dq_b)
    ws = min(11, n_b - (1 - n_b % 2)); ws = max(3, ws if ws % 2 == 1 else ws - 1)
    try:
        d2_sm = savgol_filter(d2, ws, min(2, ws - 1))
    except Exception:
        d2_sm = d2
    sc = np.where(np.diff(np.sign(d2_sm)) != 0)[0]
    if len(sc) == 0: return np.nan, np.nan
    best = sc[int(np.argmax(np.abs(d2_sm[sc])))]
    return float(v_sm[best]), float(qm[best]) / q_tot

@hi
def lfp_inflect_v(w):
    """L10 V-Q 변곡점의 전압."""
    return _inflect(w)[0]

@hi
def lfp_inflect_q_frac(w):
    """L11 V-Q 변곡점의 위치. 세그먼트 전하량에 대한 비율이다."""
    return _inflect(w)[1]

@hi
def lfp_v_concavity(w):
    """L12 오목도. 전하 가중 평균 전압에서 처음과 끝 전압의 평균을 뺀다."""
    if len(w.v) < 6 or w.vq[3] < 0.005: return np.nan
    den = float(np.sum(w.ai * w.dt))
    v_mean = float(np.sum(w.v * w.ai * w.dt)) / den if den > 1e-9 else float(np.mean(w.v))
    return v_mean - (float(w.v[0]) + float(w.v[-1])) / 2.0

@hi
def lfp_phase_entry_dvdq(w):
    """L13 세그먼트 처음 5% 빈의 |dV/dQ| 평균."""
    p = _plateau(w)
    if p is None: return np.nan
    qm, v_sm, dvdq_sm, q_tot, fin_b, plt_mask, dq_b, n_b = p
    n5 = max(1, int(0.05 * n_b))
    if fin_b[:n5].sum() == 0: return np.nan
    return float(np.mean(np.abs(dvdq_sm[:n5][fin_b[:n5]])))

@hi
def lfp_v_q_pearson(w):
    """L14 전압과 누적 전하량의 피어슨 상관."""
    if len(w.v) < 6 or w.vq[3] < 0.005: return np.nan
    if np.std(w.v) > 1e-6 and np.std(w.q_rel) > 1e-9:
        return float(np.corrcoef(w.v, w.q_rel)[0, 1])
    return np.nan

@hi
def lfp_ica_peak_cnt(w):
    """L15 dQ/dV 곡선에서 높이가 0 이상인 극대점의 개수."""
    if len(w.v) < 6 or w.vq[3] < 0.005: return np.nan
    vmids, dqdv = w.ica
    if len(vmids) < 4: return np.nan
    try:
        pks, _ = find_peaks(dqdv, height=0)
        return float(len(pks))
    except Exception:
        return np.nan

@hi
def lfp_plateau_v_slope(w):
    """L16 플래토 빈에서 전압을 전하량에 선형 회귀한 기울기 [V/Ah]."""
    p = _plateau(w)
    if p is None: return np.nan
    qm, v_sm, dvdq_sm, q_tot, fin_b, plt_mask, dq_b, n_b = p
    if plt_mask.sum() < 5: return np.nan
    qp = qm[plt_mask]; vp = v_sm[plt_mask]
    if float(qp[-1] - qp[0]) <= 1e-9: return np.nan
    A = np.column_stack([qp, np.ones(len(qp))])
    return float(np.linalg.lstsq(A, vp, rcond=None)[0][0])

@hi
def lfp_v_gradient_exit(w):
    """L17 세그먼트 마지막 5% 빈의 |dV/dQ| 평균."""
    p = _plateau(w)
    if p is None: return np.nan
    qm, v_sm, dvdq_sm, q_tot, fin_b, plt_mask, dq_b, n_b = p
    n5e = max(1, int(0.05 * n_b))
    exit_mask = np.zeros(n_b, dtype=bool); exit_mask[max(0, n_b - n5e):] = True
    ve = exit_mask & fin_b
    return float(np.mean(np.abs(dvdq_sm[ve]))) if ve.sum() >= 1 else np.nan

@hi
def lfp_plateau_q_onset(w):
    """L18 첫 플래토 빈의 위치. 세그먼트 전하량에 대한 비율이다."""
    p = _plateau(w)
    if p is None: return np.nan
    qm, v_sm, dvdq_sm, q_tot, fin_b, plt_mask, dq_b, n_b = p
    idx = np.where(plt_mask)[0]
    return float(qm[idx[0]]) / q_tot if (len(idx) > 0 and q_tot > 0) else np.nan

@hi
def lfp_dv_dt_plateau(w):
    """L19 플래토 구간 원시 샘플의 |dV/dt| 평균 [mV/s]. 간격이 1초 이상인 샘플만 쓴다."""
    p = _plateau(w)
    if p is None: return np.nan
    qm, v_sm, dvdq_sm, q_tot, fin_b, plt_mask, dq_b, n_b = p
    if not (plt_mask.sum() >= 2 and q_tot > 0 and len(w.v) > 1): return np.nan
    q_lo = float(qm[plt_mask][0]) - dq_b / 2
    q_hi = float(qm[plt_mask][-1]) + dq_b / 2
    raw_in = (w.q_rel >= q_lo) & (w.q_rel <= q_hi)
    if raw_in.sum() < 3: return np.nan
    vs_p = w.v[raw_in]; dts_p = w.dt[raw_in]; slow_p = dts_p[1:] >= 1.0
    if slow_p.sum() < 3: return np.nan
    dvdt = np.abs(np.diff(vs_p)[slow_p] / dts_p[1:][slow_p])
    return float(np.mean(dvdt)) * 1000.0

@hi
def lfp_v_ent_plateau(w):
    """L20 플래토 빈 전압 히스토그램(10빈)의 섀넌 엔트로피. 플래토 빈이 10개 미만이면 NaN."""
    p = _plateau(w)
    if p is None: return np.nan
    qm, v_sm, dvdq_sm, q_tot, fin_b, plt_mask, dq_b, n_b = p
    if plt_mask.sum() < 10: return np.nan
    cnt = np.histogram(v_sm[plt_mask], bins=10)[0].astype(float); tot = cnt.sum()
    if tot <= 0: return np.nan
    p20 = cnt[cnt > 0] / tot
    return float(-np.sum(p20 * np.log(p20)))


# ═══════════════════════════ D. morph (형태 거리) — 6 ═══════════════════════════
# 세그먼트 곡선과 셀의 BOL 곡선 사이의 DTW, Fréchet 거리다. 여기서는 이름만 정한다.
# 값은 logics.py가 _seg_morph_curves의 곡선으로 계산한다.

_MORPH_NAMES = [f"morph_{k}" for k in MORPH_KEYS]


# ═══════════════════════════ 세그먼트 어댑터 (logics.py가 부른다) ═══════════════════════════
# 등록된 @hi 함수를 세그먼트 배열에 적용해 {"{HI 이름}_{seg}": 값} dict를 돌려준다.

def _seg_group(prefix: str, vs, ims, dts, qcs, seg: str) -> dict:
    """이름이 prefix로 시작하는 HI를 모두 계산한다. 함수가 예외를 내면 그 HI는 NaN이다."""
    w = W.from_segment(vs, ims, dts, qcs)
    out = {}
    for name, fn in _HI.items():
        if name.startswith(prefix):
            try:
                out[f"{name}_{seg}"] = float(fn(w))
            except Exception:
                out[f"{name}_{seg}"] = np.nan
    return out


def _seg_stat(vs, ims, dts, qcs, seg):
    """세그먼트 하나의 stat HI 20개."""
    return _seg_group("stat_", vs, ims, dts, qcs, seg)

def _seg_diff(vs, ims, dts, qcs, seg):
    """세그먼트 하나의 diff HI 20개."""
    return _seg_group("diff_", vs, ims, dts, qcs, seg)

def _seg_lfp(vs, ims, dts, qcs, seg):
    """세그먼트 하나의 lfp HI 20개."""
    return _seg_group("lfp_",  vs, ims, dts, qcs, seg)


# ═══════════════════════════ 엔트리포인트 ═══════════════════════════

def hi_names(*_) -> list:
    """HI 이름 66개를 돌려준다. 등록된 stat/diff/lfp 60개 뒤에 morph 6개가 온다."""
    return list(_HI) + _MORPH_NAMES


if __name__ == "__main__":
    import pandas as pd
    from data_directories import DATA_4_HI_ROOT  # pip install -e . 로 import 가능
    _pkl  = next((DATA_4_HI_ROOT / "MIT").glob("*.pkl"), None)
    if _pkl:
        import pickle
        with open(_pkl, "rb") as f: df = pickle.load(f)
        cyc = df.iloc[9]
        v = cyc[[c for c in df.columns if c.startswith("stat_v_mean")]].values[:1]  # fallback
        print(f"등록된 HI: {len(hi_names())}개 (@hi {len(_HI)} + morph {len(_MORPH_NAMES)})")
    else:
        print(f"등록된 HI: {len(hi_names())}개 (@hi {len(_HI)} + morph {len(_MORPH_NAMES)})")
        print("HI 목록:")
        for n in hi_names():
            print(f"  {n}")
