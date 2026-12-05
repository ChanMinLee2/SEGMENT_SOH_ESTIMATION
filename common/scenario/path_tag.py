"""
common/scenario/path_tag.py — 축 설정(ACTIVE_AXIS_CONFIG) → Step 4 데이터 폴더 태그. 유일한 소스.

2026-12-05(R7): parameters._qfref_axis_tag와 4_hi_analysis/logics._qfw_tag/_qfref_tag가 같은 공식을
두 벌 갖고 있던 것을 여기로 합쳤다. 세그멘터(q_frac_ref.py)는 지금 쓰는 배치(full, 방향당 n_seg개,
라벨 없음)만 남았지만, 이 태그 함수는 옛 설정(n1·n_samples 존 배치, assign, random_segment,
n2 범위)의 태그도 그대로 만든다 — 옛 데이터 폴더(예: 옛 nf `n1-35%_n2-20%_N-2_..._noscen_tilefull_...`)를
찾는 데 계속 쓰기 때문이다(run_noscen_sweep.py check, 옛 데이터 진단). 세그멘터가 옛 설정을
거부하더라도 태그 문자열은 바뀌지 않는다.

의존성은 표준 라이브러리뿐이다(parameters.py가 import하므로 가볍게 유지).
"""

from __future__ import annotations

import math


def full_cover_n_seg(n_seg: int, n2: float) -> int:
    """2026-12-04: full 배치의 방향당 실제 세그먼트 수 = max(n_seg, ceil(1/n2)).

    시작점이 [0, 1-n2]에 같은 간격이면 간격 (1-n2)/(k-1) ≤ n2일 때 빈틈이 없고, 이는 k ≥ 1/n2와 같다.
    n_seg는 최소 개수로, 폭이 좁아 n_seg개로 사이클을 다 못 덮으면 덮을 만큼 늘린다
    (n2 5% 20개, 10% 10개, 20%·30% 6개). 경로 태그 K-{n}도 이 값을 쓴다.
    """
    return max(int(n_seg), int(math.ceil(1.0 / float(n2) - 1e-9)))


def n2_path_tag(params: dict) -> str:
    """n2 → 태그 조각 ("n2-20%"). n2_start/n2_end(옛 n2 범위 모드)가 있으면 "n2-10~30%s10"."""
    n2_start = params.get("n2_start")
    n2_end = params.get("n2_end")
    if n2_start is None or n2_end is None:
        return f"n2-{int(round(params.get('n2', 0.2) * 100))}%"
    step = int(round(float(params.get("n2_step", 0.1)) * 100))
    return (f"n2-{int(round(float(n2_start) * 100))}~{int(round(float(n2_end) * 100))}%"
            f"s{step}")


def calib_path_tag(params: dict) -> str:
    """재보정·기준 용량 고정 → 태그 조각 ("" | "_calib-100" | "_calib-100_full_j10_hold-100").
    calibration_period·ref_hold_period가 없으면 빈 문자열."""
    hold = params.get("ref_hold_period")
    hold_sfx = f"_hold-{int(hold)}" if hold else ""
    period = params.get("calibration_period")
    if not period:
        return hold_sfx
    mode = str(params.get("calibration_mode", "drift_only"))
    jitter = int(params.get("calibration_jitter", 0) or 0)
    mode_sfx = "" if mode == "drift_only" else f"_{mode}"
    jitter_sfx = f"_j{jitter}" if jitter else ""
    return f"_calib-{int(period)}{mode_sfx}{jitter_sfx}{hold_sfx}"


def offset_path_tag(params: dict) -> str:
    """offset_amp(A) → 태그 조각 ("" | "_offA-5mA"). 0이면 빈 문자열."""
    amp = float(params.get("offset_amp", 0.0) or 0.0)
    if amp <= 0:
        return ""
    return f"_offA-{amp * 1000:g}mA"


def axis_path_tag(axis_cfg: dict) -> str:
    """q_frac_ref 축 설정 → 데이터 폴더 이름(_4_data_hi/q_frac_ref/<이 값>).

    지금 설정: "n2-20%_K-6_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA".
    n_seg가 없으면 옛 존 배치 태그("n1-35%_n2-20%_N-2_...")를 만든다.
    """
    n2_frag = n2_path_tag(axis_cfg)
    min_pts = int(axis_cfg.get("min_pts", 10))
    minpts_sfx = f"_minpts{min_pts}" if min_pts != 10 else ""
    assign = axis_cfg.get("assign", "position_bin")
    assign_sfx = {"position_bin": "", "none": "_noscen", "mid_nmid": "_midnmid"}.get(assign, f"_{assign}")
    tile_scope = axis_cfg.get("tile_scope")
    tile_scope_sfx = f"_tile{tile_scope}" if tile_scope is not None else ""
    rand_sfx = (f"_random-L{int(axis_cfg.get('seg_len_pts', 20))}"
                if axis_cfg.get("random_segment", False) else "")
    if axis_cfg.get("n_seg") is not None:
        count = f"K-{full_cover_n_seg(axis_cfg['n_seg'], axis_cfg['n2'])}"
        base = f"{n2_frag}_{count}{rand_sfx}{minpts_sfx}{assign_sfx}{tile_scope_sfx}"
    else:   # 옛 존 배치(n1·n_samples)
        n1 = int(round(axis_cfg.get("n1", 0.4) * 100))
        ns = int(axis_cfg.get("n_samples", 4))
        base = f"n1-{n1}%_{n2_frag}_N-{ns}{rand_sfx}{minpts_sfx}{assign_sfx}{tile_scope_sfx}"
    lag = int(axis_cfg.get("ref_lag", 0))
    noise_pct = int(round(axis_cfg.get("noise_amp", 0.03) * 100))
    mode = str(axis_cfg.get("noise_mode", "ou"))
    period = int(round(axis_cfg.get("noise_period_cycles", 200.0)))
    return (f"{base}_lag-{lag}_noise-{noise_pct}%_{mode}-{period}"
            f"{calib_path_tag(axis_cfg)}{offset_path_tag(axis_cfg)}")
