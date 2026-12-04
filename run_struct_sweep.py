"""run_struct_sweep.py — 2026-12-01 커널 제거 후 구조 실험 (시나리오 라벨 · 세그먼트 배치 · 데이터셋 pooling · 랜덤 n2).

기준 = 데이터셋별 메인 설정에서 커널과 결합 다중공선성 배제를 끈 run(K0, run_synkern_sweep `kernel_off`):
  scen(position_bin) + zone 타일링, transformer M + union, λ_L0 1e-4, n2 20%, N_HI 63, tiebreak, 셀 분할 seed 42.
한 칸에서 한 축만 바꾼다. seed는 모델 초기화만 바꾸고 셀 분할은 42 고정(run_synkern_sweep 관례).

칸 (실험 1 = 2×2, 실험 2 = pooling, 실험 3 = 랜덤 n2)
  sz   : scen   · zone  (= K0. seed 42는 기존 run 재사용)
  nz   : noscen · zone  (assign none + tile_scope zone)          형태 HI 6개는 sz 값으로 교체(방식 B)
  sf   : scen   · full  (tile_scope full, 라벨은 세그먼트 중점 존)
  nf   : noscen · full  (assign none + tile_scope full)          형태 HI 6개는 sf 값으로 교체(방식 B)
  pool : MIT+HUST 합동 학습, 데이터셋별 분할(stratify_split_by_dataset) → 단독 run과 train/val/test 셀이 같음
  dc   : 방향 게이트 분류 전용(회귀 = 공유 + 시나리오 게이트), L0 게이트별 분리     ┐ 2026-12-02 시나리오
  sh   : 회귀 헤드 raw HI 투영을 시나리오별로                                         │ 서브셋 구조 수정
  dcsh : dc + sh                                                                       ┘ (sz 데이터 그대로)
  rn   : 랜덤 n2 — 세그먼트마다 폭을 {5,10,...,30}%에서 균등 추출해 존을 이어 붙여 덮음(q_frac_ref n2 범위 모드)

단계
  extract : nz·sf·nf·rn 데이터 Step 4 강제 재추출(lfp, ncm 각 1회. 9월 추출본은 q_ref 없는 옛 스키마라 재사용 안 함)
            → nz←sz, nf←sf 형태 HI 교체. 끝난 축·그룹은 _struct_1201/extracted.json에 기록하고 다시 안 뽑는다.
  check   : (1) 짝(nz/sz, nf/sf)의 세그먼트·HI가 라벨 말고 전부 같은지 (2) 축별 세그먼트 수 (3) rn 폭 분포
  train   : 칸 × 데이터셋 × --seeds. 이미 끝난 run은 건너뛴다.
  report  : 데이터셋별 hard/oracle RMSE, seed 평균 ± sd, sz 대비 Δ. pool은 단독 run과 test 셀이 같은지 확인 후 비교.

실행: python run_struct_sweep.py extract            # 먼저 (재추출 8회 + 형태 HI 교체)
      python run_struct_sweep.py check
      python run_struct_sweep.py train --dry        # 실행 목록·예상 시간
      python run_struct_sweep.py train              # seed 42 전 칸 (1단계)
      python run_struct_sweep.py train --seeds=43,44
      python run_struct_sweep.py train nz sf mit    # 칸·데이터셋 골라서
      python run_struct_sweep.py report
로그: model_lib/results/p1v2_runs/_struct_1201/<태그>.log
실행 중에는 parameters.py를 패치했다가 끝나면 원복한다. 다른 run_pipeline.py가 돌고 있으면 시작하지 않는다.
"""

from __future__ import annotations

import json
import re
import sys
import time

from pathlib import Path

import run_synkern_sweep as sk

base, sweep = sk.base, sk.sweep
ROOT, PARAMS_PATH, PYTHON = sk.ROOT, sk.PARAMS_PATH, sk.PYTHON
RUNS_DIR = sk.RUNS_DIR
OUT_DIR = RUNS_DIR / "_struct_1201"
EXTRACTED_JSON = OUT_DIR / "extracted.json"
TIMING_JSON = OUT_DIR / "timing.json"
SINCE = "1201"

DATASETS = ("MIT", "HUST", "TJU")
POOL_DS = ["MIT", "HUST"]
POOL_TAG = "hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit-hust"

# 축: ACTIVE_AXIS_CONFIG에 덧붙일 키 (sz는 정준 축 그대로)
AXES = {
    "sz": {},
    "nz": {"assign": "none", "tile_scope": "zone"},
    "sf": {"tile_scope": "full"},
    "nf": {"assign": "none", "tile_scope": "full"},
    "rn": {"n2_start": 0.05, "n2_end": 0.30, "n2_step": 0.05},
}
MORPH_PAIRS = {"nz": "sz", "nf": "sf"}   # 형태 HI를 같은 세그먼트의 왼쪽 ← 오른쪽 값으로
# 칸: (축, pooling 여부, 설명)
CELLS = {
    "sz": ("sz", False, "scen · zone (기준)"),
    "nz": ("nz", False, "noscen · zone"),
    "sf": ("sf", False, "scen · full"),
    "nf": ("nf", False, "noscen · full"),
    "pool": ("sz", True, "MIT+HUST 합동"),
    "rn": ("rn", False, "랜덤 n2 5~30%"),
    # 2026-12-02 시나리오 서브셋 구조 수정(진단 A·C·D: 합집합에서 방향 게이트가 시나리오 게이트의
    # 그래디언트를 가림, 헤드 투영이 시나리오 공유) — 모두 sz 데이터, 모델 설정만 바꾼다(MODEL_PATCH)
    "dc": ("sz", False, "방향 게이트 분류 전용"),
    "sh": ("sz", False, "시나리오별 헤드 투영"),
    "dcsh": ("sz", False, "분류 전용 + 시나리오별 투영"),
}
# 칸별 cfg["model"] 덮어쓰기(parameters.py 모델 dict). 없으면 기준과 같음.
#   dc  : probe 게이트는 분류(CE) 전용, 회귀 입력 = 공유 + 시나리오 게이트만. L0도 게이트별로 따로(l0_separate)
#   sh  : 회귀 헤드의 raw HI 투영 Linear(63→d)를 시나리오 수만큼(scen_head_embed), 합집합 구조는 그대로
_DC = {"drop_probe_from_regression": True, "probe_union_into_scen": False, "l0_separate": True}
MODEL_PATCH = {"dc": _DC, "sh": {"scen_head_embed": True}, "dcsh": {**_DC, "scen_head_embed": True}}
MIN_PER_RUN = {"MIT": 130, "HUST": 161, "TJU": 55, "POOLED": 281}


# ----------------------------------------------------------------- 설정 ----

def make_cfg(cell: str, ds: str, seed: int = 42) -> dict:
    axis, pooled, _ = CELLS[cell]
    if pooled:
        ds = "POOLED"
        cfg = {**base.BASE, "datasets": list(POOL_DS), "lambda_l0": sk.MAIN_L0, "n2": sk.MAIN_N2,
               "size": "m", "tag": POOL_TAG}
    else:
        cfg = sk.main_cfg(ds)
    # axis="kernel_off" → sk.patch_params가 커널 pkl·결합 배제 json을 ""로 (K0와 같은 경로)
    cfg.update(main_tag=cfg["tag"], axis="kernel_off", value=1, seed=seed, ds=ds, cell=cell)
    cfg["tag"] = f"{cfg['main_tag']}_st-{cell}"
    return cfg


def _patch_axis(text: str, extra: dict) -> str:
    """ACTIVE_AXIS_CONFIG의 offset_amp 줄 뒤에 키를 덧붙인다(run_synkern_sweep._patch_noscen 일반화)."""
    if not extra:
        return text
    m = re.search(r'^(\s*)"offset_amp": [0-9.]+,.*$', text, flags=re.M)
    assert m, "ACTIVE_AXIS_CONFIG offset_amp 줄을 못 찾음"
    add = "".join(f'\n{m.group(1)}"{k}": {json.dumps(v)},' for k, v in extra.items())
    return text[:m.end()] + add + text[m.end():]


def _patch_model(text: str, over: dict) -> str:
    """모델 dict의 키 값을 바꾼다. 이미 있는 키("drop_probe_from_regression" 등)는 값만 교체,
    없는 키는 "probe_union_into_scen" 줄 뒤에 새 줄로 넣는다."""
    for k, v in over.items():
        val = repr(v)
        pat = rf'^(\s*)"{k}": [^,]+,'
        if re.search(pat, text, flags=re.M):
            text = re.sub(pat, lambda m: f'{m.group(1)}"{k}": {val},', text, count=1, flags=re.M)
        else:
            m = re.search(r'^(\s*)"probe_union_into_scen": [^,]+,.*$', text, flags=re.M)
            assert m, "모델 dict의 probe_union_into_scen 줄을 못 찾음"
            text = text[:m.end()] + f'\n{m.group(1)}"{k}": {val},   # run_struct_sweep 칸 설정' + text[m.end():]
    return text


def patch_params(original: str, cfg: dict, from_step: int = 5) -> str:
    text = sk.patch_params(original, cfg)   # 데이터셋 기준 설정 + seed + 커널 끔
    axis, pooled, _ = CELLS[cfg["cell"]]
    text = _patch_axis(text, AXES[axis])
    text = _patch_model(text, MODEL_PATCH.get(cfg["cell"], {}))
    if pooled:
        text = base._sub(text, r'^(\s*)"is_cross_dataset_evaluate": False,.*$',
                         r'\g<0>\n\1"stratify_split_by_dataset": True,   # 데이터셋별 6:2:2 → 단독 run과 같은 셀',
                         "is_cross_dataset_evaluate")
    # 데이터는 extract 단계에서 미리 만든다 → Step 5부터 (TJU도 _ncm 폴더를 그대로 읽음)
    return base._sub(text, r"^ACTIVE_FROM_STEP = \d+", f"ACTIVE_FROM_STEP = {from_step}", "ACTIVE_FROM_STEP")


def axis_dir(axis: str, ds: str) -> Path:
    import parameters as P
    # 학습 중에는 parameters.py가 칸 설정으로 패치돼 있으므로, 축 키를 빼고 캐노니컬에서 시작
    canon = {k: v for k, v in P.ACTIVE_AXIS_CONFIG.items()
             if k not in ("assign", "tile_scope", "n2_start", "n2_end", "n2_step")}
    tag = P._qfref_axis_tag({**canon, **AXES[axis]})
    return P.DATA_4_HI_ROOT / "q_frac_ref" / (tag + ("_ncm" if ds in base.NCM_DATASETS else ""))


def _group(ds: str) -> str:
    return "ncm" if ds in base.NCM_DATASETS else "lfp"


def _extracted() -> dict:
    return json.loads(EXTRACTED_JSON.read_text(encoding="utf-8")) if EXTRACTED_JSON.exists() else {}


def _mark_extracted(key: str, info: dict) -> None:
    done = _extracted()
    done[key] = info
    EXTRACTED_JSON.write_text(json.dumps(done, indent=1, ensure_ascii=False), encoding="utf-8")


def _ready(axis: str, ds: str) -> bool:
    if axis == "sz":
        return (axis_dir(axis, ds) / "seg" / ds).is_dir()
    done = _extracted()
    ok = f"{axis}|{_group(ds)}" in done
    if axis in MORPH_PAIRS:
        ok &= f"morph|{axis}|{ds}" in done
    return ok


# ----------------------------------------------------------------- 추출 ----

MORPH_COLS = sk.MORPH_COLS
_SEG_KEY = ["cycle", "_dir", "q_frac_lo", "q_frac_hi"]


def morph_fix(axis: str, ds: str) -> None:
    """방식 B — axis 데이터의 형태 HI 6개를 짝 축(MORPH_PAIRS)의 같은 세그먼트 값으로 교체.
    1:1 대응이 안 되는 셀이 하나라도 있으면 아무것도 쓰기 전에 멈춘다(run_synkern_sweep.morph_fix 일반화)."""
    import pandas as pd
    src = MORPH_PAIRS[axis]
    a_dir, b_dir = axis_dir(src, ds) / "seg" / ds, axis_dir(axis, ds) / "seg" / ds
    cells = sorted(f.name for f in b_dir.glob("*.pkl"))
    assert cells and all((a_dir / c).exists() for c in cells), f"[{ds}] {src}/{axis} 셀 목록 불일치"
    new, changed = {}, 0
    for c in cells:
        a, b = pd.read_pickle(a_dir / c), pd.read_pickle(b_dir / c)
        ka = a.assign(_dir=a.seg_name.str[:3])[_SEG_KEY + MORPH_COLS]
        kb = b.assign(_dir=b.seg_name.str[:3], _row=range(len(b)))[_SEG_KEY + ["_row"]]
        m = kb.merge(ka, on=_SEG_KEY, how="left", validate="one_to_one", indicator=True)
        assert len(a) == len(b) and (m["_merge"] == "both").all(), f"[{ds}/{c}] 세그먼트 1:1 대응 실패"
        m = m.sort_values("_row")
        out = b.copy()
        for k in MORPH_COLS:
            vals = m[k].to_numpy()
            same = (out[k].to_numpy() == vals) | (pd.isna(out[k].to_numpy()) & pd.isna(vals))
            changed += int((~same).sum())
            out[k] = vals.astype(out[k].dtype)
        new[c] = out
    for c, out in new.items():   # 전부 대응 확인된 뒤에만 쓴다
        out.to_pickle(b_dir / c)
    (axis_dir(axis, ds) / sk.MORPH_MARK).write_text(
        json.dumps({"from": str(axis_dir(src, ds)), "cols": MORPH_COLS, "cells": len(new),
                    "values_changed": changed, "date": time.strftime("%Y-%m-%d %H:%M")}, indent=1),
        encoding="utf-8")
    _mark_extracted(f"morph|{axis}|{ds}", {"cells": len(new), "values_changed": changed})
    print(f"[morph] {axis} ← {src} {ds}: 셀 {len(new)}, 교체된 값 {changed:,}개")


def extract(original: str, axes: list[str], datasets: list[str], dry: bool) -> None:
    import run_ablation_kernelroute_ckptrule as abl   # 로그 저장 + 실패 시 중단
    reps: dict[str, str] = {}
    for ds in datasets:
        reps.setdefault(_group(ds), ds)
    for axis in [a for a in axes if a != "sz"]:
        cell = next(c for c, v in CELLS.items() if v[0] == axis and not v[1])
        for group, ds in reps.items():
            key = f"{axis}|{group}"
            if key in _extracted():
                print(f"[extract] {key}: 이미 추출됨 — 생략 ({axis_dir(axis, ds).name})")
                continue
            print(f"[extract] {key}: Step 4 강제 재추출 → {axis_dir(axis, ds).name}")
            if dry:
                continue
            text = patch_params(original, make_cfg(cell, ds), from_step=4)
            text = base._sub(text, r"^ACTIVE_FORCE_EXTRACT = (True|False)", "ACTIVE_FORCE_EXTRACT = True",
                             "ACTIVE_FORCE_EXTRACT")
            PARAMS_PATH.write_text(text, encoding="utf-8")
            t0 = time.time()
            abl._run([PYTHON, str(ROOT / "run_pipeline.py"), "4", "--to-step", "4"],
                     OUT_DIR / f"extract_{axis}_{group}.log")
            assert (axis_dir(axis, ds) / "seg" / ds).is_dir(), f"{axis_dir(axis, ds)} 가 안 생김 — 로그 확인"
            _mark_extracted(key, {"dir": axis_dir(axis, ds).name, "min": round((time.time() - t0) / 60, 1),
                                  "date": time.strftime("%Y-%m-%d %H:%M")})
    if dry:
        return
    PARAMS_PATH.write_text(original, encoding="utf-8")
    for axis in [a for a in axes if a in MORPH_PAIRS]:
        for ds in datasets:
            if f"morph|{axis}|{ds}" in _extracted():
                print(f"[morph] {axis} {ds}: 이미 교체됨 — 생략")
            else:
                morph_fix(axis, ds)


# ----------------------------------------------------------------- 검사 ----

CHECK_JSON = OUT_DIR / "check.json"
INFO_JSON = OUT_DIR / "infographic.json"
RN_GRID = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)


def check(axes: list[str], datasets: list[str]) -> None:
    """데이터 검증(STRUCT_1201_CHECKS.md D1~D8). 측정값을 check.json에 남기고 판정은 collect가 한다."""
    import numpy as np
    import pandas as pd
    out = json.loads(CHECK_JSON.read_text(encoding="utf-8")) if CHECK_JSON.exists() else {}
    out.setdefault("datasets", {})
    for ds in datasets:
        print(f"\n=== {ds} ===")
        rec = out["datasets"].setdefault(ds, {})
        counts, ref_cols = {}, None
        for axis in ["sz"] + [a for a in axes if a != "sz"]:
            d = axis_dir(axis, ds) / "seg" / ds
            if not d.is_dir():
                print(f"  {axis}: 데이터 없음 ({d.parent.parent.name})")
                continue
            dfs = [pd.read_pickle(f) for f in sorted(d.glob("*.pkl"))]
            df = pd.concat(dfs, ignore_index=True)
            per_cyc = df.groupby(["cell_id", "cycle"]).size()
            counts[axis] = len(df)
            cols = {c for c in df.columns if c.split("_")[0] in ("stat", "diff", "lfp", "morph")}
            ref_cols = cols if axis == "sz" else ref_cols
            share = df.scen.value_counts(normalize=True)
            r = {"cells": int(df.cell_id.nunique()), "segs": int(len(df)), "per_cycle": float(per_cyc.median()),
                 "labels": int(df.scen.nunique()), "label_min_share": float(share.min()),
                 "q_ref": bool("q_ref" in df and df.q_ref.notna().any()),
                 "cols_match": bool(ref_cols is not None and cols == ref_cols), "ready": _ready(axis, ds)}
            print(f"  {axis:<3} 셀 {r['cells']:>3}, 세그먼트 {r['segs']:>9,}, 사이클당 중앙값 {r['per_cycle']:.0f}, "
                  f"라벨 {r['labels']}종(최소 비율 {r['label_min_share'] * 100:.1f}%), q_ref {'있음' if r['q_ref'] else '없음'}, "
                  f"HI 열 {'같음' if r['cols_match'] else '다름'}, 준비 {'됨' if r['ready'] else '안 됨'}")
            if axis == "rn":
                w = (df.q_frac_hi - df.q_frac_lo).round(4)
                mid = (df.q_frac_lo + df.q_frac_hi) / 2
                r["widths"] = {f"{g:.2f}": float((w == g).mean()) for g in RN_GRID}
                r["off_grid"] = float((~w.isin(RN_GRID)).mean())
                r["mid_by_width"] = {f"{g:.2f}": float(mid[w == g].mean()) for g in RN_GRID if (w == g).any()}
                r["seg_ratio_vs_sz"] = len(df) / counts["sz"] if "sz" in counts else None
                print("      폭 분포: " + ", ".join(f"{k}={v * 100:.1f}%" for k, v in r["widths"].items())
                      + f" | 격자 밖(병합) {r['off_grid'] * 100:.1f}%")
                print("      폭별 중점 평균: " + ", ".join(f"{k}={v:.3f}" for k, v in r["mid_by_width"].items())
                      + (f" | 세그먼트 수 sz 대비 {r['seg_ratio_vs_sz']:.2f}배" if r["seg_ratio_vs_sz"] else ""))
            rec[axis] = r
        for axis, src in MORPH_PAIRS.items():
            if axis not in axes or src not in counts or axis not in counts:
                continue
            a_dir, b_dir = axis_dir(src, ds) / "seg" / ds, axis_dir(axis, ds) / "seg" / ds
            bad, max_diff = [], 0.0
            for f in sorted(a_dir.glob("*.pkl")):
                if not (b_dir / f.name).exists():
                    bad.append(f.name)
                    continue
                a, b = pd.read_pickle(f), pd.read_pickle(b_dir / f.name)
                for x in (a, b):
                    x["_dir"] = x.seg_name.str[:3]
                a = a.sort_values(_SEG_KEY).reset_index(drop=True)
                b = b.sort_values(_SEG_KEY).reset_index(drop=True)
                if len(a) != len(b) or not a[["cycle", "_dir"]].equals(b[["cycle", "_dir"]]):
                    bad.append(f.name)
                    continue
                cols = [k for k in a.columns if k not in ("scen", "segment_id") and k in b.columns
                        and np.issubdtype(a[k].dtype, np.number)]
                diff = max(float(np.nanmax(np.abs(a[k].to_numpy(float) - b[k].to_numpy(float)), initial=0.0))
                           for k in cols)
                max_diff = max(max_diff, diff)
                if diff > 1e-9:
                    bad.append(f.name)
            print(f"  짝 {axis}/{src}: 불일치 셀 {len(bad)}, 최대 차이 {max_diff:.2e} → "
                  f"{'일치' if not bad else '불일치 — ' + ', '.join(bad[:5])}")
            rec[f"pair_{axis}"] = {"bad": len(bad), "max_diff": max_diff}
    out["date"] = time.strftime("%Y-%m-%d %H:%M")
    CHECK_JSON.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n→ {CHECK_JSON}")


# ----------------------------------------------------------------- 학습 ----

def run_dir(cfg: dict):
    """끝난 run. sz seed 42는 기존 K0 run을 재사용한다."""
    if cfg["cell"] == "sz" and cfg["seed"] == 42:
        return sk._run_dir(sk._cfg(cfg["ds"], "kernel_off", 1, 42))
    runs = [d for d in sorted(RUNS_DIR.glob(f"*_p1v2_{cfg['tag']}_seed{cfg['seed']}"))
            if d.name[:4] >= SINCE and (d / "metrics" / "metrics.json").exists()]
    return runs[-1] if runs else None


def build(cells: list[str], datasets: list[str], seeds: list[int]) -> list[dict]:
    """seed 바깥 → 칸 → 데이터셋. pool은 데이터셋과 무관하게 칸당 1개(MIT·HUST가 골라졌을 때만)."""
    out = []
    for seed in seeds:
        for c in cells:
            if CELLS[c][1]:
                if set(POOL_DS) <= set(datasets):
                    out.append(make_cfg(c, "POOLED", seed))
            else:
                out += [make_cfg(c, ds, seed) for ds in datasets]
    return out


def _run(original: str, cfg: dict) -> None:
    import run_ablation_kernelroute_ckptrule as abl
    print(f"\n{'=' * 70}\n{cfg['tag']}  seed {cfg['seed']}  ({CELLS[cfg['cell']][2]})\n{'=' * 70}")
    PARAMS_PATH.write_text(patch_params(original, cfg), encoding="utf-8")
    t0 = time.time()
    key = f"{cfg['tag']}_seed{cfg['seed']}"
    abl._run([PYTHON, str(ROOT / "run_pipeline.py"), "5"], OUT_DIR / f"{key}.log")
    timing = json.loads(TIMING_JSON.read_text(encoding="utf-8")) if TIMING_JSON.exists() else {}
    timing[key] = round((time.time() - t0) / 60, 1)
    TIMING_JSON.write_text(json.dumps(timing, indent=2), encoding="utf-8")


# ----------------------------------------------------------------- 수집 ----

SD = {"MIT": 0.019, "HUST": 0.019, "TJU": 0.032}


def _run_row(cfg: dict, d: Path, sz_cells: dict) -> dict:
    """run 하나 → 인포그래픽 행 + R1~R4, E1/E2/E3 기록 항목."""
    import pandas as pd
    import yaml
    t = json.loads((d / "metrics" / "metrics.json").read_text(encoding="utf-8"))["test"]
    s = json.loads((d / "p1v2_summary.json").read_text(encoding="utf-8"))
    c = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
    g = json.loads((d / "gates" / "regression_effective_HIs.json").read_text(encoding="utf-8"))
    sel = sweep._selected_row(d)
    cells = set(pd.read_csv(d / "predictions" / "test_predictions_hard.csv", usecols=["cell_id"]).cell_id)
    axis, pooled, _ = CELLS[cfg["cell"]]
    dss = POOL_DS if pooled else [cfg["ds"]]
    seg_dir = str(c["data"]["seg_data_dir"]).replace("\\", "/").rstrip("/")
    want_dirs = {str(axis_dir(axis, x) / "seg").replace("\\", "/") for x in dss}
    nseg = sum(1 for k in g if k.endswith("_seg_name"))
    act = [len(g[f"seg_{i}_active"]) for i in range(nseg)]
    morph = [sum("morph" in n for n in g[f"seg_{i}_names"]) for i in range(nseg)]
    bd = t["hard"]["breakdown"]
    row = {
        "cell": cfg["cell"], "ds": cfg["ds"], "seed": cfg["seed"], "run": d.name[:9],
        "hard": t["hard"]["capacity"]["rmse"] * 100, "oracle": t["oracle"]["capacity"]["rmse"] * 100,
        "acc": (t["hard"]["classification"]["accuracy"] * 100   # noscen은 정답 라벨이 없어 정확도 없음
                if "accuracy" in t["hard"]["classification"] else None),
        "by_ds": {x: {"hard": bd[f"dataset_{x}"]["rmse"] * 100,
                      "oracle": t["oracle"]["breakdown"][f"dataset_{x}"]["rmse"] * 100} for x in dss},
        "level": {k[6:]: v["rmse"] * 100 for k, v in bd.items() if k.startswith("level_")},
        "val": float(sel.val_rmse) * 100 if sel is not None else None,
        "sel_epoch": int(s["selected_epoch"]), "ramp_epoch": int(s["l0_fully_ramped_epoch"]),
        "hi_active": sum(act) / max(nseg, 1), "morph_active": sum(morph) / max(nseg, 1), "n_gates": nseg,
        "minutes": (json.loads(TIMING_JSON.read_text(encoding="utf-8")).get(f"{cfg['tag']}_seed{cfg['seed']}")
                    if TIMING_JSON.exists() else None),
    }
    row["R1"] = s.get("kernel_features_pkl") == "" and s.get("combined_redundancy_json") == ""
    row["R2"] = (abs(float(s["lambda_l0_used"]) - sk.MAIN_L0) < 1e-12 and str(s["l0_norm_constant"]) == "6"
                 and str(s["split_seed"]) == "42" and str(s["seed"]) == str(cfg["seed"])
                 and seg_dir in want_dirs | {d_.rsplit("/seg", 1)[0] + "/seg" for d_ in want_dirs})
    row["R3"] = row["sel_epoch"] > row["ramp_epoch"]
    row["R4"] = all(sz_cells.get(x) is not None and sz_cells[x] <= cells for x in dss) if dss else None
    if pooled:
        row["E2a"] = bool(c["data"].get("stratify_split_by_dataset")) and row["R4"]
    return row


def collect(datasets: list[str]) -> None:
    """모든 칸·seed run을 모아 infographic.json으로 (인포그래픽 '시나리오 검증'이 읽음)."""
    import numpy as np
    import pandas as pd
    sz_cells = {}
    for ds in DATASETS:
        d = run_dir(make_cfg("sz", ds, 42))
        if d is not None:
            sz_cells[ds] = set(pd.read_csv(d / "predictions" / "test_predictions_hard.csv",
                                           usecols=["cell_id"]).cell_id)
    rows = []
    for c in CELLS:
        for seed in (42, 43, 44):
            for ds in (["POOLED"] if CELLS[c][1] else datasets):
                cfg = make_cfg(c, ds, seed)
                d = run_dir(cfg)
                if d is not None:
                    rows.append(_run_row(cfg, d, sz_cells))
    status = {}   # 칸·데이터셋별 seed 평균
    for c in CELLS:
        for ds in DATASETS:
            if CELLS[c][1] and ds not in POOL_DS:
                continue
            rs = [r for r in rows if r["cell"] == c and (r["ds"] == ds or (CELLS[c][1] and ds in r["by_ds"]))]
            h = [r["by_ds"][ds]["hard"] if CELLS[c][1] else r["hard"] for r in rs]
            o = [r["by_ds"][ds]["oracle"] if CELLS[c][1] else r["oracle"] for r in rs]
            status[f"{c}|{ds}"] = {"n": len(rs), "seeds": [r["seed"] for r in rs],
                                   "hard": float(np.mean(h)) if h else None, "oracle": float(np.mean(o)) if o else None,
                                   "sd": float(np.std(h, ddof=1)) if len(h) > 1 else None,
                                   "hard_each": h}
    info = {"date": time.strftime("%Y-%m-%d %H:%M"), "sd": SD, "rows": rows, "agg": status,
            "check": json.loads(CHECK_JSON.read_text(encoding="utf-8")) if CHECK_JSON.exists() else None,
            "plan": {c: {"desc": v[2], "axis": v[0], "pooled": v[1]} for c, v in CELLS.items()}}
    info["total_runs"] = sum(1 if CELLS[c][1] else len(DATASETS) for c in CELLS) * 3
    INFO_JSON.write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"run {len(rows)}개 수집 → {INFO_JSON}")
    for r in rows:
        bad = [k for k in ("R1", "R2", "R3", "R4") if r.get(k) is False]
        print(f"  {r['ds']:<6} {r['cell']:<5} seed {r['seed']}  hard {r['hard']:.3f}  acc {('-' if r['acc'] is None else format(r['acc'], '.2f'))}%"
              f"  sel {r['sel_epoch']}  {'확인 실패: ' + ','.join(bad) if bad else '설정 확인 통과'}")


# ----------------------------------------------------------------- 보고 ----

def _metrics(d) -> dict | None:
    f = d / "metrics" / "metrics.json"
    if not f.exists():
        return None
    t = json.loads(f.read_text(encoding="utf-8"))["test"]
    return {m: {k[8:]: v["rmse"] for k, v in t[m]["breakdown"].items() if k.startswith("dataset_")}
            | {"_all": t[m]["capacity"]["rmse"]} for m in ("hard", "oracle")}


def _test_cells(d) -> set:
    import pandas as pd
    return set(pd.read_csv(d / "predictions" / "test_predictions_hard.csv", usecols=["cell_id"]).cell_id)


def report(cells: list[str], datasets: list[str]) -> None:
    import numpy as np
    for ds in datasets:
        print(f"\n=== {ds}  (test RMSE %, seed 평균 ± sd, Δ = 칸 − sz, 음수면 sz보다 좋음) ===")
        print(f"{'칸':<6}{'설명':<18}{'n':>3}{'hard':>9}{'sd':>7}{'oracle':>9}{'Δhard':>9}")
        ref = None
        for c in cells:
            if CELLS[c][1] and ds not in POOL_DS:
                continue
            vals = []
            for seed in (42, 43, 44):
                d = run_dir(make_cfg(c, ds, seed))
                if d is None:
                    continue
                m = _metrics(d)
                if CELLS[c][1]:   # pool: 같은 test 셀인지 확인 후 그 데이터셋 몫만
                    solo = run_dir(make_cfg("sz", ds, 42))
                    if solo is None or not (_test_cells(solo) <= _test_cells(d)):
                        print(f"{c:<6}  seed {seed}: 단독 run과 test 셀이 다름 — 비교 불가")
                        continue
                    vals.append((m["hard"][ds], m["oracle"][ds]))
                else:
                    vals.append((m["hard"]["_all"], m["oracle"]["_all"]))
            if not vals:
                print(f"{c:<6}{CELLS[c][2]:<18}  (결과 없음)")
                continue
            h = np.array([v[0] for v in vals]) * 100
            o = np.array([v[1] for v in vals]) * 100
            if c == "sz":
                ref = h.mean()
            dl = f"{h.mean() - ref:+9.3f}" if ref is not None and c != "sz" else "        -"
            print(f"{c:<6}{CELLS[c][2]:<18}{len(h):>3}{h.mean():>9.3f}{(h.std(ddof=1) if len(h) > 1 else 0):>7.3f}"
                  f"{o.mean():>9.3f}{dl}")
    print("\nseed sd 기준(K 매트릭스): MIT·HUST 0.019, TJU 0.032. |Δ|가 그 2배를 넘을 때만 차이로 읽는다.")


# ----------------------------------------------------------------- main ----

def main() -> None:
    args = [a.lower() for a in sys.argv[1:]]
    flags = {a for a in args if a.startswith("--")}
    words = [a for a in args if not a.startswith("--")]
    seeds = [42]
    for f in [f for f in flags if f.startswith("--seeds=")]:
        seeds = [int(x) for x in f.split("=", 1)[1].split(",") if x]
    flags = {f for f in flags if not f.startswith("--seeds=")}
    stages_all = ("extract", "check", "train", "collect", "report")
    known = {*stages_all, *CELLS, *(d.lower() for d in DATASETS)}
    unknown = [w for w in words if w not in known] + [f for f in flags if f != "--dry"]
    assert not unknown, f"알 수 없는 인자 {unknown} — 단계 {stages_all}, 칸 {list(CELLS)}, 데이터셋 mit/hust/tju, --dry, --seeds=43,44"
    stages = [s for s in stages_all if s in words] or ["report"]
    cells = [c for c in CELLS if c in words] or list(CELLS)
    datasets = [d for d in DATASETS if d.lower() in words] or list(DATASETS)
    axes = sorted({CELLS[c][0] for c in cells} | {MORPH_PAIRS[a] for a in MORPH_PAIRS if a in {CELLS[c][0] for c in cells}})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    original = PARAMS_PATH.read_text(encoding="utf-8")
    dry = "--dry" in flags
    if ("extract" in stages or "train" in stages) and not dry:
        assert not sweep._pipeline_running(), "다른 run_pipeline.py가 실행 중 — 끝난 뒤 시작하세요(parameters.py 충돌)"

    if "extract" in stages:
        try:
            extract(original, axes, datasets, dry)
        finally:
            PARAMS_PATH.write_text(original, encoding="utf-8")
    if "check" in stages:
        check(axes, datasets)

    if "train" in stages:
        exps = build(cells, datasets, seeds)
        for e in exps:   # 실행 전에 패치가 전부 들어맞는지 확인
            patch_params(original, e)
        todo = [e for e in exps if run_dir(e) is None]
        mins = sum(MIN_PER_RUN[e["ds"]] for e in todo)
        print(f"{len(exps)}개 중 {len(todo)}개 실행 예정, 예상 {mins / 60:.1f}시간 "
              f"(MIT {MIN_PER_RUN['MIT']}·HUST {MIN_PER_RUN['HUST']}·TJU {MIN_PER_RUN['TJU']}·"
              f"POOLED {MIN_PER_RUN['POOLED']}분/run, rn은 세그먼트 수에 따라 더 걸릴 수 있음)")
        for e in exps:
            d = run_dir(e)
            ready = all(_ready(CELLS[e["cell"]][0], x) for x in (POOL_DS if CELLS[e["cell"]][1] else [e["ds"]]))
            print(f"  {'·' if d else ('-' if ready else '!')} {e['ds']:<6} {e['cell']:<5} seed {e['seed']}  {e['tag']}"
                  + (f"  ← {d.name[:9]}" if d else ("" if ready else "  (데이터 준비 안 됨 — extract 먼저)")))
        if not dry and todo:
            not_ready = [e for e in todo if not all(
                _ready(CELLS[e["cell"]][0], x) for x in (POOL_DS if CELLS[e["cell"]][1] else [e["ds"]]))]
            assert not not_ready, f"데이터 준비 안 된 칸 {len(not_ready)}개 — `extract`를 먼저 실행하세요"
            try:
                for e in todo:
                    _run(original, e)
            finally:
                PARAMS_PATH.write_text(original, encoding="utf-8")

    if "collect" in stages:
        collect(datasets)
    if "report" in stages:
        report(cells, datasets)


if __name__ == "__main__":
    main()
