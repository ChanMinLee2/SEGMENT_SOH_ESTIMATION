"""Step 4의 실행 로직. HI 추출, 상관분석, 결과 저장을 맡는다.

값은 constants.py, 그림은 plot.py, 진입점은 hi_correlation.py에 있다.

추출의 중심은 _extract_one_cell이다. 셀 pkl 하나를 읽어 사이클마다 세그멘터로 방전과 충전을
세그먼트로 자르고, 세그먼트마다 HI 66개를 계산해 행으로 만든다.
"""

import json
import multiprocessing as mp
import pickle
import queue as _queue_mod
import threading
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from tqdm.auto import tqdm

import constants as C
from common.scenario import get_segmenter
from common.scenario.path_tag import axis_path_tag
# HI 계산식은 tools/hi_compute.py에만 둔다. stat/diff/lfp 60개와 형태 곡선을 여기서 가져온다.
# 형태 거리 6개는 이 파일의 _dtw_batch로 셀 단위로 묶어 계산한다.
from tools.hi_compute import (
    _seg_stat,
    _seg_diff,
    _seg_lfp,
    _seg_morph_curves,
)


def _ds_dir(name: str) -> Path:
    """데이터셋 이름에 맞는 입력(clean pkl) 폴더를 돌려준다."""
    return {"MIT": C.MIT_DIR, "HUST": C.HUST_DIR, "TJU": C.TJU_DIR, "CALCE": C.CALCE_DIR}[name]


def build_hi_groups(seg_names: list) -> tuple:
    """세그먼트 이름 목록으로 HI 그룹, 전체 HI 키 목록, 표시 라벨을 만든다.

    키는 "{카테고리}_{HI}_{세그먼트}" 형식이다. 지금 세그먼트 이름은 chg, dis 둘이다.

    Returns:
        (groups, all_hi_keys, labels). groups는 {"{seg} — Stat": [키, ...], ...},
        labels는 {키: 표시 라벨}이다.
    """
    labels: dict = {}
    groups: dict = {}
    for seg in seg_names:
        for k in C.STAT_KEYS:
            labels[f"stat_{k}_{seg}"] = C._STAT_LABELS[k]
        for k in C.DIFF_KEYS:
            labels[f"diff_{k}_{seg}"] = C._DIFF_LABELS[k]
        for k in C.LFP_KEYS:
            labels[f"lfp_{k}_{seg}"] = C._LFP_LABELS[k]
        for k in C.MORPH_KEYS:
            labels[f"morph_{k}_{seg}"] = C._MORPH_LABELS[k]
        groups[f"{seg} — Stat"]  = [f"stat_{k}_{seg}"  for k in C.STAT_KEYS]
        groups[f"{seg} — Diff"]  = [f"diff_{k}_{seg}"  for k in C.DIFF_KEYS]
        groups[f"{seg} — LFP"]   = [f"lfp_{k}_{seg}"   for k in C.LFP_KEYS]
        groups[f"{seg} — Morph"] = [f"morph_{k}_{seg}" for k in C.MORPH_KEYS]
    return groups, list(labels.keys()), labels


# ─────────────────────────────────────────────────────────────────────────────
# 카테고리 D: 형태학적 거리 헬퍼 (워커 프로세스로 넘길 수 있게 모듈 최상위에 둔다)
# ─────────────────────────────────────────────────────────────────────────────

def _dtw_batch(queries: np.ndarray, bol: np.ndarray) -> np.ndarray:
    """곡선 N개와 참조 곡선 하나 사이의 DTW 거리를 한꺼번에 계산한다.

    tools/hi_compute.py의 _dtw_distance와 같은 Sakoe-Chiba 밴드 DP다. N 방향은 numpy 배열
    연산으로 처리하고 Python 루프는 그리드 길이 n(=50)에 대해서만 돈다.

    메모리를 묶으려고 두 가지를 한다. 입력을 float32로 바꿔 큰 float64 임시 배열을 피한다.
    N을 C._DTW_CHUNK개씩 잘라 (N,n,n) 배열이 한 번에 생기지 않게 한다.

    Args:
        queries: (N, n) 곡선들.
        bol: (n,) 참조 곡선.

    Returns:
        (N,) DTW 거리. 경로 비용을 n으로 나눈 값이다.
    """
    N, n = queries.shape
    band = C._DTW_BAND
    queries = queries.astype(np.float32, copy=False)
    bol = bol.astype(np.float32, copy=False)

    out = np.empty(N, dtype=np.float64)
    chunk = max(1, min(N, C._DTW_CHUNK))
    for start in range(0, N, chunk):
        end = start + chunk
        q = queries[start:end]
        m = q.shape[0]
        d = np.abs(q[:, :, None] - bol[None, None, :])  # (m,n,n), float32
        dtw = np.full((m, n, n), np.inf, dtype=np.float32)
        dtw[:, 0, 0] = d[:, 0, 0]
        for j in range(1, min(band + 1, n)):
            dtw[:, 0, j] = dtw[:, 0, j - 1] + d[:, 0, j]
        for i in range(1, min(band + 1, n)):
            dtw[:, i, 0] = dtw[:, i - 1, 0] + d[:, i, 0]
        for i in range(1, n):
            j_lo = max(1, i - band)
            j_hi = min(n, i + band + 1)
            for j in range(j_lo, j_hi):
                np.minimum(dtw[:, i - 1, j], dtw[:, i, j - 1], out=dtw[:, i, j])
                np.minimum(dtw[:, i, j], dtw[:, i - 1, j - 1], out=dtw[:, i, j])
                dtw[:, i, j] += d[:, i, j]
        out[start:end] = dtw[:, n - 1, n - 1] / n
    return out


# ─────────────────────────────────────────────────────────────────────────────
# HI 추출 (워커 프로세스로 넘길 수 있게 모듈 최상위에 둔다)
# ─────────────────────────────────────────────────────────────────────────────

def _add_phase(df: pd.DataFrame) -> pd.DataFrame:
    """current_A의 부호로 phase 열(charge/discharge/rest)을 만들어 붙인다.

    _4_data_hi/clean의 pkl에는 phase 열이 없다.
    """
    df = df.copy()
    cur = df["current_A"]
    df["phase"] = "rest"
    df.loc[cur > C._PHASE_POS, "phase"] = "charge"
    df.loc[cur < C._PHASE_NEG, "phase"] = "discharge"
    return df


def _strip_seg_suffix(d: dict, seg: str) -> dict:
    """키 끝의 세그먼트 접미사를 뗀다. {"stat_v_mean_cw_chg": v} -> {"stat_v_mean_cw": v}.

    정확히 "_{seg}"로 끝나는 키만 바꾼다. seg에 밑줄이 있어도 그 seg만 떨어진다.
    """
    suf = f"_{seg}"
    n = len(suf)
    return {(k[:-n] if k.endswith(suf) else k): v for k, v in d.items()}


def _build_scen_lookup(spec_names: list) -> dict:
    """세그먼트 이름을 scen 코드로 바꾸는 표를 만든다.

    chg로 시작하는 이름은 등장 순서대로 1, 2, ..., 나머지는 -1, -2, ...를 받는다.
    지금 이름은 chg, dis 둘이라 chg는 1, dis는 -1이다.
    """
    _chg_names = [s for s in spec_names if s.startswith("chg")]
    _dis_names = [s for s in spec_names if s not in _chg_names]
    return {
        s: ((_chg_names.index(s) + 1) if s in _chg_names else -(_dis_names.index(s) + 1))
        for s in spec_names
    }


def _load_cell_pkl(path: Path):
    """셀 pkl을 읽어 (df_all, dataset, cell_id)를 돌려준다. 읽지 못하거나 cycles가 없으면 None.

    phase 열이 없으면 _add_phase로 만든다.
    """
    try:
        with open(path, "rb") as f:
            raw = pickle.load(f)
    except Exception:
        return None

    meta   = raw.get("meta", {})
    df_all = raw.get("cycles")
    if df_all is None or not isinstance(df_all, pd.DataFrame):
        return None

    if "phase" not in df_all.columns:
        df_all = _add_phase(df_all)

    dataset = meta.get("dataset", "")
    cell_id = meta.get("cell_id", path.stem)
    return df_all, dataset, cell_id


def _extract_segment_rows(rec_iter, spec_names: list, dataset: str, cell_id: str,
                           cyc, cap: float, scen_lookup: dict,
                           curve_buf: dict) -> list:
    """세그멘터가 내놓는 SegmentRecord들을 HI 행(dict) 목록으로 바꾼다.

    방전과 충전에 같이 쓴다. 행에는 식별 열과 stat/diff/lfp HI 60개가 들어간다.
    형태 HI는 여기서 값을 정하지 않고 곡선만 curve_buf에 모은다. 거리는 셀의 사이클을 다 돈
    뒤 _apply_batched_morph_distances가 계산한다. 기준(BOL) 곡선이 같은 묶음의 첫 세그먼트라서다.

    Args:
        rec_iter: 세그멘터의 iter_segments가 주는 SegmentRecord 반복자.
        spec_names: 세그먼트 이름 목록. meta에 seg_name이 없을 때 scenario_id로 찾는다.
        cap: 입력 pkl에 적힌 이 사이클의 capacity_Ah. 모든 세그먼트 행에 그대로 넣는다.
        scen_lookup: _build_scen_lookup이 만든 이름 → scen 코드 표.
        curve_buf: {묶음 키: {곡선 종류: [(행 dict, 곡선), ...]}}. 이 함수가 채운다.
    """
    rows = []
    for _rec in rec_iter:
        seg = _rec.meta.get("seg_name") or spec_names[_rec.scenario_id]
        vs = _rec.v; ims = _rec.i; dts = _rec.dt; qcs = _rec.q
        _srow: dict = {
            "dataset": dataset, "cell_id": cell_id, "cycle": int(cyc),
            "capacity_Ah": cap,
            "segment_id": int(_rec.scenario_id),
            "seg_name": seg,
            "scen": scen_lookup.get(seg, 0),
            # zone에는 방향 이름("chg"/"dis")이 들어간다. 열 이름은 옛 형식에 맞춰 남긴 것이다.
            # 세그먼트 위치는 q_frac_lo/q_frac_hi로 본다.
            "zone": _rec.meta.get("zone"),
            "q_frac_lo": _rec.meta.get("q_frac_lo"),
            "q_frac_hi": _rec.meta.get("q_frac_hi"),
            # q_frac의 분모로 쓴 참조 용량(Ah). 세그멘터의 노이즈가 반영된 값이다.
            # 기록과 진단에만 쓰고 모델 입력은 아니다.
            "q_ref": _rec.meta.get("q_ref"),
        }
        _srow.update(_strip_seg_suffix(_seg_stat(vs, ims, dts, qcs, seg), seg))
        _srow.update(_strip_seg_suffix(_seg_diff(vs, ims, dts, qcs, seg), seg))
        _srow.update(_strip_seg_suffix(_seg_lfp(vs, ims, dts, qcs, seg), seg))
        _mc = _seg_morph_curves(vs, ims, dts)
        # 형태 HI의 기준(BOL)은 같은 묶음의 첫 유효 세그먼트다. 묶음은 같은 방향, 같은 슬롯이다.
        # 방향만으로 묶으면 첫 슬롯 세그먼트가 모든 위치의 기준이 되어 위치 차이가 거리에 섞인다.
        _slot = _rec.meta.get("slot")
        _key = seg if _slot is None else f"{seg}#{int(_slot)}"
        for _ct, _arr in zip(("vt", "vq", "ve"), _mc):
            if _arr is not None:
                curve_buf.setdefault(_key, {}).setdefault(_ct, []).append((_srow, _arr))
        rows.append(_srow)
    return rows


def _prepare_charge_arrays(chg_grp: pd.DataFrame, cap: float):
    """충전 구간의 배열 (전압, |전류|, dt, 누적 전하량)을 만든다.

    chg_gap_seg 행의 dt를 보정한 뒤 적분한다. 다음 경우에는 None을 돌려주고, 그 사이클은
    충전 세그먼트를 만들지 않는다.
      - 충전 행이 20개 미만이다.
      - 충전 전하량이 0.05 Ah 이하이거나 cap의 60% 미만이다(불완전 충전).
    """
    if len(chg_grp) < 20:
        return None
    tc  = chg_grp["time_s"].values.astype(float)
    vc  = chg_grp["voltage_V"].values.astype(float)
    ic  = np.abs(chg_grp["current_A"].values.astype(float))
    dtc = np.clip(np.diff(tc, prepend=tc[0]), 0, None)

    # chg_gap_seg=True인 행은 전처리(2_preprocess/preprocess.py)가 dt가 비정상적으로 크다고
    # 표시한 곳이다(CC 전환 갭 등). 표시는 사이클이 아니라 행 단위다. 큰 dt를 그대로 적분하면
    # 그 뒤의 누적 전하량이 모두 틀어지므로, 그 행의 dt만 양수 dt의 중앙값으로 바꾼다.
    # V와 I는 그대로 쓴다. 사이클을 통째로 버리면 MIT batch2는 거의 모든 사이클을 잃는다.
    if "chg_gap_seg" in chg_grp.columns:
        _gap_mask = chg_grp["chg_gap_seg"].to_numpy(dtype=bool)
        if _gap_mask.any():
            _dtc_pos = dtc[dtc > 0]
            _dtc_med = float(np.median(_dtc_pos)) if len(_dtc_pos) else 0.0
            dtc = np.where(_gap_mask, _dtc_med, dtc)

    qcc = np.cumsum(ic * dtc) / 3600.0
    q_tc = float(qcc[-1])
    if q_tc <= 0.05 or q_tc < cap * 0.60:
        return None

    return vc, ic, dtc, qcc


def _apply_batched_morph_distances(curve_buf: dict) -> None:
    """모아 둔 곡선으로 DTW와 Fréchet 거리를 계산해 각 세그먼트 행에 써넣는다.

    묶음(같은 방향, 같은 슬롯)과 곡선 종류(vt, vq, ve)마다 첫 유효 세그먼트를 BOL 기준으로
    삼는다. 버퍼의 각 항목이 행 dict를 직접 들고 있어서 결과를 그 행에 바로 넣는다.
    사이클 번호로 행을 다시 찾으면 같은 사이클의 여러 세그먼트가 서로 덮어쓴다.
    반환값은 없다.
    """
    for _seg, _ct_dict in curve_buf.items():
        for _ct, _pairs in _ct_dict.items():
            if not _pairs:
                continue
            _bol_arr = _pairs[0][1]                             # 묶음의 첫 유효 세그먼트 = BOL
            _queries  = np.array([p[1] for p in _pairs])       # (N, n)
            _dtw_vals = _dtw_batch(_queries, _bol_arr)          # (N,)
            _frec_vals = np.max(np.abs(_queries - _bol_arr), axis=1)  # (N,)
            for (_srow_ref, _), _dv, _fv in zip(_pairs, _dtw_vals, _frec_vals):
                _srow_ref[f"morph_{_ct}_dtw"]  = float(_dv)
                _srow_ref[f"morph_{_ct}_frec"] = float(_fv)


def _extract_one_cell(args) -> tuple:
    """셀 pkl 하나에서 세그먼트 HI 행과 사이클 행을 만든다.

    흐름:
      1. 세그멘터를 만들고 셀 pkl을 읽는다(_load_cell_pkl).
      2. 사이클마다 방전 곡선을 꺼내 사이클 게이트를 본다. 걸리면 그 사이클을 건너뛴다.
         게이트: 사이클 0, 방전 행 30개 미만, capacity_Ah가 유한하지 않거나 0.05 미만,
         방전 전하량이 capacity_Ah의 30% 미만.
      3. 방전을 세그먼트로 잘라 HI 행을 만든다(_extract_segment_rows).
      4. 충전 배열을 준비해(_prepare_charge_arrays) 같은 방식으로 HI 행을 만든다.
      5. 모든 사이클을 돈 뒤 형태 거리를 한꺼번에 계산한다(_apply_batched_morph_distances).

    Args:
        args: (pkl 경로, axis, axis_cfg) 또는 (pkl 경로, axis, axis_cfg, 진행률 큐).
            워커 프로세스에 넘기려고 튜플 하나로 받는다. 큐는 병렬 실행 때만 붙는다.

    Returns:
        (seg_rows, cycle_rows).
        seg_rows는 세그먼트 1개당 행 1개다. HI 열 이름에 세그먼트 접미사가 없다.
        한 사이클, 한 방향에 세그먼트가 k개면 k행이다. 모델 학습(5_train)이 읽는다.
        cycle_rows는 사이클 1개당 행 1개이고 dataset/cell_id/cycle/capacity_Ah만 있다.
        pkl을 읽지 못하면 둘 다 빈 목록이다.
    """
    if len(args) == 4:
        pkl_path_str, _axis, _axis_cfg, _progress_q = args
    else:
        pkl_path_str, _axis, _axis_cfg = args
        _progress_q = None

    _segmenter = get_segmenter(_axis, {_axis: _axis_cfg})
    _spec_names = _segmenter.get_spec().scenario_names
    _scen_lookup = _build_scen_lookup(_spec_names)

    _loaded = _load_cell_pkl(Path(pkl_path_str))
    if _loaded is None:
        return [], []
    df_all, dataset, cell_id = _loaded

    seg_rows: list[dict] = []      # 세그먼트 1개당 행 1개
    cycle_rows: list[dict] = []    # 사이클 1개당 행 1개
    # 형태 거리용 곡선 버퍼. {묶음 키: {곡선 종류: [(세그먼트 행 dict, 곡선), ...]}}.
    # 묶음 키는 "{방향 이름}#{슬롯}"이다. 슬롯 정보가 없으면 방향 이름만 쓴다.
    _curve_buf: dict[str, dict[str, list]] = {}

    _progress_local = 0
    for cyc, grp in df_all.groupby("cycle"):
        if _progress_q is not None:
            _progress_local += 1
            if _progress_local >= C._PROGRESS_BATCH:
                _progress_q.put(_progress_local)
                _progress_local = 0

        if int(cyc) == 0:
            continue
        dis = grp[grp["phase"] == "discharge"].sort_values("time_s")
        if len(dis) < 30:
            continue

        cap = float(dis["capacity_Ah"].iloc[0])
        if not np.isfinite(cap) or cap < 0.05:
            continue

        v   = dis["voltage_V"].values.astype(float)
        i   = dis["current_A"].values.astype(float)
        t   = dis["time_s"].values.astype(float)
        dt  = np.clip(np.diff(t, prepend=t[0]), 0, None)
        i_mag = np.abs(i)

        q_cum   = np.cumsum(i_mag * dt) / 3600.0
        q_local = float(q_cum[-1]) if len(q_cum) > 0 else 0.0

        # 적분한 방전 전하량이 capacity_Ah의 30%보다 작으면 불완전 사이클로 보고 건너뛴다.
        if q_local < cap * 0.30:
            continue

        # ── 사이클 행. model_lib/datasets/segment_dataset.py의 load_dataset_native_seg가
        # cycle pkl에서 사이클 총 용량을 읽어 세그먼트 행의 capacity_Ah(SOH 타깃)로 쓴다.
        grow: dict = {"dataset": dataset, "cell_id": cell_id,
                      "cycle": int(cyc), "capacity_Ah": cap}

        # ── 방전 세그먼트 HI. iter_segments에 방전 배열만 넘긴다 ──────────────
        if q_local >= 0.05:
            seg_rows.extend(_extract_segment_rows(
                _segmenter.iter_segments(cell_id, int(cyc), v, i_mag, dt, q_cum),
                _spec_names, dataset, cell_id, cyc, cap, _scen_lookup, _curve_buf,
            ))

        # ── 충전 세그먼트 HI. 방전 자리에 빈 배열을 넣어 충전만 자르게 한다.
        # _prepare_charge_arrays가 None을 주면 이 사이클은 충전 세그먼트가 없다 ──────
        chg_grp = grp[grp["phase"] == "charge"].sort_values("time_s")
        _chg_arrays = _prepare_charge_arrays(chg_grp, cap)
        if _chg_arrays is not None:
            vc_s, ic_s, dtc_s, qcc_s = _chg_arrays
            _empty = np.empty(0, dtype=float)
            seg_rows.extend(_extract_segment_rows(
                _segmenter.iter_segments(
                    cell_id, int(cyc), _empty, _empty, _empty, _empty,
                    vc_s, ic_s, dtc_s, qcc_s,
                ),
                _spec_names, dataset, cell_id, cyc, cap, _scen_lookup, _curve_buf,
            ))

        cycle_rows.append(grow)

    _apply_batched_morph_distances(_curve_buf)

    if _progress_q is not None and _progress_local > 0:
        _progress_q.put(_progress_local)

    return seg_rows, cycle_rows


# ─────────────────────────────────────────────────────────────────────────────

def extract_dataset_cells(
    pkl_dir: Path,
    n_workers: int = 4,
    axis: str = "q_frac_ref",
    axis_cfg: dict | None = None,
) -> tuple:
    """데이터셋 폴더 하나의 모든 셀에 _extract_one_cell을 돌려 결과를 이어 붙인다.

    n_workers가 1 이하면 직렬, 아니면 ProcessPoolExecutor로 병렬 실행한다.

    Returns:
        (df_seg, df_cycle). df_seg는 세그먼트 1개당 1행의 HI 표, df_cycle은 사이클 1개당
        1행(dataset/cell_id/cycle/capacity_Ah)이다. 행이 없으면 빈 DataFrame이다.
    """
    # 파일이 큰 셀부터 배정한다. 사이클이 많은 셀이 뒤에 몰리지 않아 워커 부하가 고르다.
    files = sorted(pkl_dir.glob("*.pkl"), key=lambda f: f.stat().st_size, reverse=True)
    _axis_cfg = axis_cfg or {}
    all_seg: list = []
    all_cyc: list = []
    if n_workers <= 1:
        for f in tqdm(files, desc=pkl_dir.name):
            seg_rows, cyc_rows = _extract_one_cell((str(f), axis, _axis_cfg))
            all_seg.extend(seg_rows); all_cyc.extend(cyc_rows)
    else:
        # 파일 단위 진행률 바만 있으면 큰 파일이 몰린 초반에 멈춘 것처럼 보인다.
        # 워커가 Manager 큐로 처리한 사이클 수를 보내고, 별도 스레드가 그것으로 두 번째
        # 진행률 바를 갱신한다. 총량은 모르므로 개수와 속도만 표시한다.
        _mgr = mp.Manager()
        _progress_q = _mgr.Queue()
        _stop_evt = threading.Event()
        _cyc_pbar = tqdm(desc=f"{pkl_dir.name} 사이클 처리량", unit="cyc", position=1, leave=False)

        def _drain_progress():
            while not _stop_evt.is_set():
                try:
                    n = _progress_q.get(timeout=0.2)
                    _cyc_pbar.update(n)
                except _queue_mod.Empty:
                    continue

        _drain_thread = threading.Thread(target=_drain_progress, daemon=True)
        _drain_thread.start()

        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = {ex.submit(_extract_one_cell, (str(f), axis, _axis_cfg, _progress_q)): f
                    for f in files}
            with tqdm(total=len(files), desc=pkl_dir.name, position=0) as pbar:
                for fut in as_completed(futs):
                    seg_rows, cyc_rows = fut.result()
                    all_seg.extend(seg_rows); all_cyc.extend(cyc_rows)
                    pbar.update(1)

        _stop_evt.set()
        _drain_thread.join(timeout=1.0)
        _cyc_pbar.close()
        _mgr.shutdown()
    return (
        pd.DataFrame(all_seg) if all_seg else pd.DataFrame(),
        pd.DataFrame(all_cyc) if all_cyc else pd.DataFrame(),
    )


def build_flat_correlation_df(df_seg: pd.DataFrame, df_cycle: pd.DataFrame) -> pd.DataFrame:
    """세그먼트 표와 사이클 표로 상관분석과 그림에 쓰는 wide df를 만든다.

    결과는 사이클 1개당 1행이고 HI 열 이름은 "{HI}_{세그먼트 이름}"이다. 같은 사이클, 같은
    방향의 여러 세그먼트(슬롯)는 평균으로 합친다. 이 df는 Step 4의 상관분석과 그림에만 쓴다.
    모델 학습은 세그먼트 표를 그대로 읽으므로 이 평균의 영향을 받지 않는다.
    """
    if df_cycle.empty:
        return pd.DataFrame()

    if df_seg.empty:
        return df_cycle.reset_index(drop=True)

    _hi_cols = [c for c in df_seg.columns if c in C._SEG_HI_BASES]
    agg = (df_seg.groupby(["cell_id", "cycle", "seg_name"])[_hi_cols]
                 .mean()
                 .reset_index())

    wide_parts = []
    for seg_name, g in agg.groupby("seg_name"):
        g = g.drop(columns="seg_name").rename(
            columns={c: f"{c}_{seg_name}" for c in _hi_cols})
        wide_parts.append(g.set_index(["cell_id", "cycle"]))

    if not wide_parts:
        return df_cycle.reset_index(drop=True)

    wide = pd.concat(wide_parts, axis=1).reset_index()
    return df_cycle.merge(wide, on=["cell_id", "cycle"], how="left").reset_index(drop=True)


def _save_sample_csvs(per_ds: dict) -> None:
    """데이터셋마다 첫 셀의 첫 사이클을 사람이 보기 쉬운 CSV 두 개(cycle, seg)로 저장한다.

    seg CSV에는 그 사이클의 세그먼트가 여러 행으로 들어간다.

    Args:
        per_ds: {데이터셋 이름: (df_cycle, df_seg)}.
    """
    sample_dir = C.HI_ROOT / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)

    for ds_name, (df_cyc, df_seg) in per_ds.items():
        ds_tag = ds_name.lower()
        if df_cyc.empty:
            continue
        first_cell = df_cyc["cell_id"].iloc[0]
        first_cyc  = int(df_cyc[df_cyc["cell_id"] == first_cell]["cycle"].min())

        cyc_row = df_cyc[(df_cyc["cell_id"] == first_cell) & (df_cyc["cycle"] == first_cyc)]
        seg_row = (df_seg[(df_seg["cell_id"] == first_cell) & (df_seg["cycle"] == first_cyc)]
                   if not df_seg.empty else df_seg)

        cyc_row.to_csv(sample_dir / f"{ds_tag}_hi_cycle{first_cyc}.csv", index=False)
        seg_row.to_csv(sample_dir / f"{ds_tag}_hi_seg{first_cyc}.csv",   index=False)

    print(f"  샘플 CSV: {sample_dir}")


def _save_per_cell_hi(
    df_seg: pd.DataFrame,
    df_cycle: pd.DataFrame,
    dataset: str,
    axis: str = "q_frac_ref",
) -> tuple:
    """세그먼트 표와 사이클 표를 셀별 pkl로 나눠 저장한다.

    저장 위치는 HI_ROOT/{axis}/seg/{dataset}/과 HI_ROOT/{axis}/cycle/{dataset}/이다.
    axis 인자에는 축 설정 폴더 경로(axis_dir)가 들어온다.

    Returns:
        받은 (df_cycle, df_seg)를 그대로 돌려준다.
    """
    cycle_dir = C.HI_ROOT / axis / "cycle" / dataset
    seg_dir   = C.HI_ROOT / axis / "seg"   / dataset
    cycle_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)

    if not df_cycle.empty:
        for cell_id, grp in df_cycle.groupby("cell_id"):
            grp.reset_index(drop=True).to_pickle(cycle_dir / f"{cell_id}.pkl")
    if not df_seg.empty:
        for cell_id, grp in df_seg.groupby("cell_id"):
            grp.reset_index(drop=True).to_pickle(seg_dir / f"{cell_id}.pkl")

    n = df_cycle["cell_id"].nunique() if not df_cycle.empty else 0
    print(f"  사이클 HI 저장: {cycle_dir}  ({n}개 셀)")
    print(f"  세그먼트 HI 저장: {seg_dir}  ({n}개 셀)")
    return df_cycle, df_seg


def resolve_cache_and_axis_dir(
    axis: str, axis_cfg: dict, dataset_group: str, cache_path: Path | None = None,
) -> tuple[Path, str]:
    """(캐시 파일 경로, axis_dir)를 계산한다. 추출이나 로드는 하지 않는다.

    axis_dir은 HI_ROOT 아래의 축 설정 폴더 이름이다. q_frac_ref에서는 "q_frac_ref/{태그}"이고
    태그는 axis_cfg로 정해진다. dataset_group이 "lfp"가 아니면 캐시 파일과 axis_dir에
    "_{group}" 접미사를 붙여 lfp 결과와 겹치지 않게 한다.
    """
    cache_path = cache_path if cache_path is not None else C.CACHE_PATH
    # 태그는 common/scenario/path_tag.axis_path_tag로 만든다. parameters._qfref_axis_tag도
    # 같은 함수를 쓴다.
    if axis == "q_frac_ref":
        _tag      = axis_path_tag(axis_cfg)
        _cache    = cache_path.parent / f"hi_features_qfref_{_tag}.pkl"
        _axis_dir = f"q_frac_ref/{_tag}"
    else:
        _cache    = cache_path.parent / f"hi_features_{axis}.pkl"
        _axis_dir = axis
    if dataset_group != "lfp":
        _cache    = _cache.with_name(_cache.stem + f"_{dataset_group}.pkl")
        _axis_dir = f"{_axis_dir}_{dataset_group}"
    return _cache, _axis_dir


def load_cache(
    axis: str, axis_cfg: dict, dataset_group: str,
    cache_path: Path | None = None, force: bool = False,
) -> tuple[Path, str, pd.DataFrame | None]:
    """캐시 경로를 계산하고, 캐시가 있으면 읽는다.

    Returns:
        (cache_path, axis_dir, df). force=True이거나 캐시 파일이 없으면 df는 None이다.
        그때는 호출부가 extract_all_datasets, save_extraction_results,
        build_flat_correlation_df를 차례로 불러야 한다. axis_dir은 항상 돌려준다.

    Raises:
        ValueError: dataset_group이 C.DATASET_GROUPS에 없을 때.
    """
    if dataset_group not in C.DATASET_GROUPS:
        raise ValueError(f"알 수 없는 dataset_group: {dataset_group!r} (선택: {list(C.DATASET_GROUPS)})")
    cache, axis_dir = resolve_cache_and_axis_dir(axis, axis_cfg, dataset_group, cache_path)
    if not force and cache.exists():
        print(f"  캐시 로드: {cache}")
        return cache, axis_dir, pd.read_pickle(cache)
    return cache, axis_dir, None


def extract_all_datasets(
    dataset_group: str, n_workers: int = 4,
    axis: str = "q_frac_ref", axis_cfg: dict | None = None,
) -> tuple[dict, dict]:
    """그룹의 데이터셋마다 extract_dataset_cells를 돌려 전체 셀의 HI를 추출한다.

    저장은 하지 않는다. save_extraction_results가 맡는다.

    Returns:
        (seg_per_ds, cyc_per_ds). 둘 다 {데이터셋 이름: DataFrame}이다.
    """
    axis_cfg = dict(axis_cfg or {})
    ds_names = C.DATASET_GROUPS[dataset_group]
    seg_per_ds: dict = {}
    cyc_per_ds: dict = {}
    for ds_name in ds_names:
        print(f"=== {ds_name} HI 추출 (axis={axis}) ===")
        seg_i, cyc_i = extract_dataset_cells(_ds_dir(ds_name), n_workers=n_workers, axis=axis,
                                                     axis_cfg=axis_cfg)
        seg_per_ds[ds_name] = seg_i
        cyc_per_ds[ds_name] = cyc_i
    return seg_per_ds, cyc_per_ds


def save_extraction_results(
    seg_per_ds: dict, cyc_per_ds: dict,
    axis: str, axis_cfg: dict, axis_dir: str, dataset_group: str,
) -> None:
    """extract_all_datasets의 결과를 저장한다.

    세 가지를 쓴다.
      - 데이터셋별 셀 단위 pkl(_save_per_cell_hi).
      - 데이터셋마다 셀 하나의 샘플 CSV(_save_sample_csvs).
      - 이번에 쓴 세그멘터 설정 scenario_spec.json(segmenter.save_artifacts).
    """
    ds_names = C.DATASET_GROUPS[dataset_group]

    # 데이터셋별 셀 단위 pkl
    for ds_name in ds_names:
        _save_per_cell_hi(seg_per_ds[ds_name], cyc_per_ds[ds_name], ds_name, axis=axis_dir)

    # 샘플 CSV
    _save_sample_csvs({ds: (cyc_per_ds[ds], seg_per_ds[ds]) for ds in ds_names})

    # ScenarioSpec. 이름은 옛 형식에 맞춰 남긴 것이고, 내용은 방향 2개와 세그멘터 설정이다.
    segmenter = get_segmenter(axis, {axis: axis_cfg or {}})
    spec_dir = C.HI_ROOT / axis_dir
    spec_dir.mkdir(parents=True, exist_ok=True)
    segmenter.save_artifacts(spec_dir)
    print(f"  ScenarioSpec 저장: {spec_dir / 'scenario_spec.json'}")


def compute_correlations(df: pd.DataFrame, all_hi_keys: list, datasets: list | None = None) -> pd.DataFrame:
    """데이터셋별로 HI마다 Spearman ρ(HI, capacity_Ah)를 계산한다.

    유효한 행이 30개 이하이거나 df에 그 HI 열이 없으면 NaN이다.

    Args:
        df: build_flat_correlation_df가 만든 wide df.
        all_hi_keys: build_hi_groups가 만든 HI 키 목록.
        datasets: 계산할 데이터셋 이름. None이면 MIT, HUST.

    Returns:
        행이 HI 키, 열이 데이터셋인 DataFrame.
    """
    datasets = list(datasets) if datasets is not None else ["MIT", "HUST"]
    df = df.copy()
    df["dataset"] = df["dataset"].replace("MIT_MAT", "MIT")
    result = {}
    for ds in datasets:
        sub  = df[df["dataset"] == ds]
        rhos = {}
        for hi in all_hi_keys:
            if hi not in sub.columns:
                rhos[hi] = np.nan; continue
            valid = sub[[hi, "capacity_Ah"]].dropna()
            rhos[hi] = (
                spearmanr(valid[hi], valid["capacity_Ah"])[0]
                if len(valid) > 30 else np.nan
            )
        result[ds] = rhos
    return pd.DataFrame(result, index=all_hi_keys)


def _print_run_config(axis: str, axis_cfg: dict, workers: int, force: bool) -> None:
    """HI 추출 실행 조건(축, 파라미터, 경로)을 터미널에 출력한다."""
    try:
        _spec = get_segmenter(axis, {axis: axis_cfg}).get_spec()
        _params = _spec.params or {}
        _n_scen = _spec.n_scenarios
    except Exception:
        _params, _n_scen = dict(axis_cfg), "?"
    # 저장 폴더 이름. resolve_cache_and_axis_dir와 같은 규칙이지만 그룹 접미사는 붙이지 않는다.
    _axis_dir = f"q_frac_ref/{axis_path_tag(axis_cfg)}" if axis == "q_frac_ref" else axis
    w = 64
    print("\n" + "=" * w)
    print("  HI 추출 실행 조건")
    print("=" * w)
    print(f"  세그먼트 축      : {axis}   (시나리오 {_n_scen}개)")
    if _params:
        print(f"  축 파라미터      : {json.dumps(_params, ensure_ascii=False)}")
    print(f"  워커 수          : {workers}")
    print(f"  force 재추출     : {force}")
    print(f"  데이터 저장 경로 : _4_data_hi/{_axis_dir}/{{seg,cycle}}/")
    print("=" * w + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 결과 폴더(step_4_result/)
# ─────────────────────────────────────────────────────────────────────────────

def _series_stats(counts: list) -> dict:
    """개수 목록의 {mean, median, total, min, max}를 돌려준다. 빈 목록이면 total은 0, 나머지는 NaN."""
    if not counts:
        return {"mean": float("nan"), "median": float("nan"), "total": 0,
                "min": float("nan"), "max": float("nan")}
    arr = np.asarray(counts, dtype=float)
    return {
        "mean": float(arr.mean()), "median": float(np.median(arr)),
        "total": int(arr.sum()), "min": float(arr.min()), "max": float(arr.max()),
    }


def compute_extraction_stats(
    axis_dir: str, ds_names: list, cache_path: Path, total_rows: int,
) -> pd.DataFrame:
    """데이터셋별 추출 통계를 낸다.

    셀 수, 셀당 사이클 수와 세그먼트 수의 분포, 게이트로 빠진 사이클 수
    (cycles_removed_by_gate)를 담는다. 저장된 셀별 pkl(HI_ROOT/axis_dir/{cycle,seg})과
    입력 clean pkl만 읽고 재추출은 하지 않는다. 그래서 캐시를 읽어 추출을 건너뛴 실행에서도
    동작한다.

    Returns:
        데이터셋 1개당 1행인 DataFrame.
    """
    rows = []
    for ds in ds_names:
        cyc_dir = C.HI_ROOT / axis_dir / "cycle" / ds
        seg_dir = C.HI_ROOT / axis_dir / "seg" / ds
        raw_dir = _ds_dir(ds)
        cyc_files = sorted(cyc_dir.glob("*.pkl")) if cyc_dir.exists() else []

        cyc_counts: list = []
        seg_counts: list = []
        raw_cyc_counts: list = []
        for f in cyc_files:
            df_c = pd.read_pickle(f)
            cyc_counts.append(len(df_c))
            seg_f = seg_dir / f.name
            seg_counts.append(len(pd.read_pickle(seg_f)) if seg_f.exists() else 0)
            raw_f = raw_dir / f.name
            if raw_f.exists():
                try:
                    with open(raw_f, "rb") as fh:
                        raw = pickle.load(fh)
                    raw_cyc_counts.append(int(raw["cycles"]["cycle"].nunique()))
                except Exception:
                    pass

        cyc_stat = _series_stats(cyc_counts)
        seg_stat = _series_stats(seg_counts)
        removed = (sum(raw_cyc_counts) - cyc_stat["total"]) if raw_cyc_counts else float("nan")

        rows.append({
            "dataset": ds,
            "cache_path": str(cache_path),
            "total_rows_in_cache": total_rows,
            "n_cells": len(cyc_files),
            "cycle_count_mean": cyc_stat["mean"], "cycle_count_median": cyc_stat["median"],
            "cycle_count_total": cyc_stat["total"], "cycle_count_min": cyc_stat["min"],
            "cycle_count_max": cyc_stat["max"],
            "segment_count_mean": seg_stat["mean"], "segment_count_median": seg_stat["median"],
            "segment_count_total": seg_stat["total"], "segment_count_min": seg_stat["min"],
            "segment_count_max": seg_stat["max"],
            # 입력(clean) 사이클 수에서 추출된 사이클 수를 뺀 값이다. _extract_one_cell의
            # 사이클 게이트로 빠진 수다. 입력 pkl을 하나도 못 읽으면 NaN이다.
            "cycles_removed_by_gate": removed,
        })
    return pd.DataFrame(rows)


def save_step4_result(
    step_dir: Path,
    corr: pd.DataFrame,
    stats_df: pd.DataFrame,
    manifest: dict,
) -> None:
    """step_4_result/에 correlation.csv, extraction_stats.csv, manifest.json을 저장한다.

    큰 데이터(wide df, 셀별 pkl)는 복제하지 않고 manifest.json에 경로만 적는다.
    plot.py는 이 폴더 경로만 받아 매니페스트로 df를 찾아 다시 그린다.
    """
    step_dir.mkdir(parents=True, exist_ok=True)
    corr.to_csv(step_dir / "correlation.csv", encoding="utf-8-sig")
    stats_df.to_csv(step_dir / "extraction_stats.csv", index=False, encoding="utf-8-sig")
    (step_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  Step4 결과 저장: {step_dir}")
