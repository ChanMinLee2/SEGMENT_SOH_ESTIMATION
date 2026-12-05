"""run_repro_sweep.py: 2026-12-05 재현 실험: 12-04 단계 0 run 6개를 지금 코드(R7 뒤, f66047d)로 다시 만든다.

목적
  12-04 단계 0(run_noscen_sweep.py, R0 코드)은 K-6 데이터(noscen · tilefull · n2 20% · 방향당 6슬롯)를
  추출하고 eq·l4 × MIT·HUST·TJU를 학습했다. 같은 파라미터로 지금 코드에서
  데이터 추출(Step 4) → 학습(Step 5) → 평가(Step 6)를 처음부터 다시 돌려 얼마나 같게 나오는지 본다.

기준 run(checks/_lib.py STAGE0_RUNS, SOH_ESTIMATION/model_lib/results/p1v2_runs)
  eq λ 3.33e-5 : 1204_0546 MIT · 1204_0626 HUST · 1204_0742 TJU
  l4 λ 1e-4    : 1204_0802 MIT · 1204_0842 HUST · 1204_1000 TJU

판정
  데이터 : 비트 단위로 같아야 한다(셀 목록, 행 순서, 열·dtype, 모든 값; NaN 위치까지). 세그먼트·사이클 둘 다.
  학습   : GPU 학습은 비트 재현이 안 되므로(torch.manual_seed만, cudnn 결정 모드 없음)
           oracle RMSE 차이가 2 sd(MIT·HUST 0.038, TJU 0.064) 안이면 "재현".
           참고로 val RMSE·선택 에폭·열린 HI 집합·예측값 차이·config.yaml 차이도 같이 본다.

데이터 보호
  지금 코드의 Step 4는 같은 폴더 이름(K-6 태그)에 쓴다. 그래서 추출 전에 기준 데이터를
  _4_data_hi/q_frac_ref_base1204/<태그>[_ncm]로, 캐시 pkl을 4_hi_analysis/_base1204/로 복사해 둔다(LFP 1.7 GB, NCM 0.3 GB).
  복사가 끝나고 파일 수·크기가 원본과 같은지 확인한 뒤에만 재추출한다.
  비교는 이 복사본(= 12-04 학습에 쓴 데이터) 대 새 추출본으로 한다.

단계
  backup  : 기준 데이터 복사(이미 있으면 확인만).
  extract : Step 4 강제 재추출(lfp 1회 = MIT·HUST, ncm 1회 = TJU) → _repro_1205/extracted.json.
  check   : 복사본 vs 새 추출본 비트 비교 → _repro_1205/datacheck.json.
  train   : 칸 × 데이터셋(태그 끝에 _repro). check 통과해야 시작. 끝난 run은 건너뛴다.
  collect : 기준 run과 비교 → _repro_1205/results.json + 표.

실행: python run_repro_sweep.py backup extract check train collect     # 전부(복사 수 분 + 추출 약 1.3시간 + 학습 약 4.6시간)
      python run_repro_sweep.py train --dry
      python run_repro_sweep.py collect
      python run_repro_sweep.py train eq tju                             # 칸·데이터셋 골라서
실행 중에는 parameters.py를 패치했다가 끝나면 원복한다. 다른 run_pipeline.py가 돌고 있으면 시작하지 않는다.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import run_noscen_sweep as B   # 패치 규칙(_common·patch_train·patch_extract)·실행 도우미를 그대로 쓴다

ROOT = B.ROOT
PARAMS_PATH = B.PARAMS_PATH
PYTHON = B.PYTHON
RUNS_DIR = B.RUNS_DIR
OUT_DIR = RUNS_DIR / "_repro_1205"
EXTRACTED_JSON = OUT_DIR / "extracted.json"
DATACHECK_JSON = OUT_DIR / "datacheck.json"
RESULT_JSON = OUT_DIR / "results.json"
TIMING_JSON = OUT_DIR / "timing.json"
SINCE = "1205"

DATASETS = B.DATASETS
CELLS = B.CELLS
SD = B.SD
STAGE0_BASE = ROOT.parent / "SOH_ESTIMATION" / "model_lib" / "results" / "p1v2_runs"
STAGE0 = {   # (칸, 데이터셋) → 기준 run 이름 앞 9자
    ("eq", "MIT"): "1204_0546", ("eq", "HUST"): "1204_0626", ("eq", "TJU"): "1204_0742",
    ("l4", "MIT"): "1204_0802", ("l4", "HUST"): "1204_0842", ("l4", "TJU"): "1204_1000",
}
MIN_PER_RUN = {"MIT": 40, "HUST": 77, "TJU": 20}   # 12-04 실측(_noscen_1204/timing.json)
# config.yaml 비교에서 뺄 키(경로·태그·시각처럼 run마다 당연히 다른 것)
_CFG_SKIP = ("output_dir", "tag", "run_name", "timestamp", "date", "time")


def _group(ds: str) -> str:
    return B._group(ds)


def new_dir(ds: str) -> Path:
    return B.axis_dir(ds)


def base_dir(ds: str) -> Path:
    d = new_dir(ds)
    return d.parent.parent / "q_frac_ref_base1204" / d.name


def _cache_pkl(ds: str) -> Path:
    import parameters as P
    from data_directories import PKL_CACHE_ROOT
    tag = P._qfref_axis_tag(P.ACTIVE_AXIS_CONFIG)
    return PKL_CACHE_ROOT / (f"hi_features_qfref_{tag}" + ("_ncm" if _group(ds) == "ncm" else "") + ".pkl")


def _reps(datasets: list[str]) -> dict[str, str]:
    reps: dict[str, str] = {}
    for ds in datasets:
        reps.setdefault(_group(ds), ds)
    return reps


def _jload(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _jsave(p: Path, d) -> None:
    p.write_text(json.dumps(d, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


def _tree(d: Path) -> dict[str, int]:
    return {str(f.relative_to(d)).replace("\\", "/"): f.stat().st_size for f in d.rglob("*") if f.is_file()}


# ----------------------------------------------------------------- 보호 ----

def backup(datasets: list[str], dry: bool) -> bool:
    ok = True
    for g, ds in _reps(datasets).items():
        src, dst = new_dir(ds), base_dir(ds)
        pkl = _cache_pkl(ds)
        pkl_dst = pkl.parent / "_base1204" / pkl.name
        if dst.exists():
            same = _tree(dst) == _tree(src) or (EXTRACTED_JSON.exists() and g in _jload(EXTRACTED_JSON))
            print(f"[backup] {g}: 복사본 있음 {dst} ({'원본과 같음' if _tree(dst) == _tree(src) else '원본은 이미 재추출됨'})")
            ok &= bool(same)
            continue
        if not src.is_dir():
            print(f"[backup] [FAIL] {g}: 기준 데이터 {src} 없음")
            ok = False
            continue
        print(f"[backup] {g}: {src} → {dst}")
        if dry:
            continue
        t0 = time.time()
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)
        if pkl.exists():
            pkl_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(pkl, pkl_dst)
        same = _tree(dst) == _tree(src)
        print(f"  [{'PASS' if same else 'FAIL'}] 파일 수·크기 같음 ({len(_tree(dst)):,}개, {(time.time() - t0) / 60:.1f}분)")
        ok &= same
    return ok


# ----------------------------------------------------------------- 추출 ----

def extract(original: str, datasets: list[str], dry: bool) -> None:
    for g, ds in _reps(datasets).items():
        d = new_dir(ds)
        if g in _jload(EXTRACTED_JSON):
            print(f"[extract] {g}: 이미 재추출됨: 생략 ({d.name})")
            continue
        assert dry or base_dir(ds).is_dir(), f"{g}: 기준 데이터 복사본이 없음: backup 먼저"
        print(f"[extract] {g}: Step 4 강제 재추출(지금 코드) → {d}")
        if dry:
            continue
        PARAMS_PATH.write_text(B.patch_extract(original, ds), encoding="utf-8")
        t0 = time.time()
        B._exec([PYTHON, str(ROOT / "run_pipeline.py"), "4", "--to-step", "4"], OUT_DIR / f"extract_{g}.log")
        done = _jload(EXTRACTED_JSON)
        done[g] = {"dir": str(d), "minutes": round((time.time() - t0) / 60, 1), "date": time.strftime("%Y-%m-%d %H:%M")}
        _jsave(EXTRACTED_JSON, done)
        print(f"[extract] {g} 끝 ({done[g]['minutes']}분)")


# ----------------------------------------------------------------- 비교 ----

def _cmp_frame(a, b) -> dict:
    """두 DataFrame이 비트 단위로 같은지: 모양·열 순서·dtype·값(NaN 위치 포함). 다르면 열별로 무엇이 다른지."""
    import numpy as np
    import pandas as pd
    r = {"shape": [list(a.shape), list(b.shape)]}
    if list(a.columns) != list(b.columns):
        r["cols_only_old"] = [c for c in a.columns if c not in b.columns]
        r["cols_only_new"] = [c for c in b.columns if c not in a.columns]
        r["col_order_same"] = False
    diff_cols = {}
    if len(a) == len(b):
        for c in [c for c in a.columns if c in b.columns]:
            x, y = a[c], b[c]
            if x.dtype != y.dtype:
                diff_cols[c] = {"dtype": [str(x.dtype), str(y.dtype)]}
                continue
            if pd.api.types.is_numeric_dtype(x) and x.dtype != object:
                xa, ya = x.to_numpy(), y.to_numpy()
                same = np.array_equal(xa, ya, equal_nan=pd.api.types.is_float_dtype(x))
                if not same:
                    xf, yf = xa.astype(float), ya.astype(float)
                    nan_pat = bool(np.array_equal(np.isnan(xf), np.isnan(yf)))
                    m = ~(np.isnan(xf) & np.isnan(yf))
                    d = np.abs(xf - yf)[m]
                    diff_cols[c] = {"n_diff": int((d > 0).sum()), "nan_same": nan_pat,
                                    "max_abs": float(np.nanmax(d)) if d.size else None}
            else:
                same = bool((x.astype(object).fillna("<NA>") == y.astype(object).fillna("<NA>")).all())
                if not same:
                    diff_cols[c] = {"n_diff": int((x.astype(str) != y.astype(str)).sum())}
    r["diff_cols"] = diff_cols
    r["equal"] = (a.shape == b.shape and list(a.columns) == list(b.columns) and not diff_cols)
    return r


def check(datasets: list[str]) -> bool:
    import pandas as pd
    out, all_ok = {}, True
    for ds in datasets:
        a_root, b_root = base_dir(ds), new_dir(ds)
        res = {"old": str(a_root), "new": str(b_root)}
        print(f"[check] {ds}  기준 {a_root.name} (복사본) vs 새 추출")
        if _group(ds) not in _jload(EXTRACTED_JSON):
            print("  [FAIL] 새 추출 기록 없음: extract 먼저")
            all_ok = False
            continue
        ds_ok = True
        for kind in ("seg", "cycle"):
            a_dir, b_dir = a_root / kind / ds, b_root / kind / ds
            ca, cb = sorted(f.name for f in a_dir.glob("*.pkl")), sorted(f.name for f in b_dir.glob("*.pkl"))
            n_rows, bad, cols_bad = 0, [], {}
            for c in sorted(set(ca) & set(cb)):
                a, b = pd.read_pickle(a_dir / c), pd.read_pickle(b_dir / c)
                n_rows += len(b)
                r = _cmp_frame(a, b)
                if not r["equal"]:
                    bad.append({"cell": c, **r})
                    for k, v in r["diff_cols"].items():
                        cols_bad.setdefault(k, 0)
                        cols_bad[k] += v.get("n_diff", 1)
            items = {
                f"{kind}: 셀 목록 같음": (ca == cb, f"새 {len(cb)} / 기준 {len(ca)}"),
                f"{kind}: 셀 전부 비트 동일": (not bad, f"행 {n_rows:,}, 다른 셀 {len(bad)}"
                                          + (f", 다른 열 {dict(list(cols_bad.items())[:6])}" if cols_bad else "")),
            }
            for k, (v, info) in items.items():
                print(f"  [{'PASS' if v else 'FAIL'}] {k}  {info}")
            ds_ok &= all(v for v, _ in items.values())
            res[kind] = {"cells_old": len(ca), "cells_new": len(cb), "rows": n_rows,
                         "n_bad_cells": len(bad), "bad_cells": bad[:5], "bad_cols": cols_bad}
        # 상관계수 표(Step 4 결과)도 같은지: 데이터가 같으면 같아야 한다
        ca_csv = a_root / "step_4_result" / "correlation.csv"
        cb_csv = b_root / "step_4_result" / "correlation.csv"
        if ca_csv.exists() and cb_csv.exists():
            r = _cmp_frame(pd.read_csv(ca_csv), pd.read_csv(cb_csv))
            print(f"  [{'PASS' if r['equal'] else 'FAIL'}] correlation.csv 같음")
            res["correlation_equal"] = r["equal"]
            ds_ok &= r["equal"]
        res["ok"] = bool(ds_ok)
        out[ds] = res
        all_ok &= ds_ok
    _jsave(DATACHECK_JSON, out)
    print(f"[check] {'전부 비트 동일' if all_ok else '다른 곳 있음'} → {DATACHECK_JSON}")
    return all_ok


# ----------------------------------------------------------------- 학습 ----

def make_cfg(cell: str, ds: str, seed: int = 42) -> dict:
    cfg = B.make_cfg(cell, ds, seed)
    cfg["tag"] += "_repro"
    return cfg


def run_dir(cfg: dict):
    runs = [d for d in sorted(RUNS_DIR.glob(f"*_p1v2_{cfg['tag']}_seed{cfg['seed']}"))
            if d.name[:4] >= SINCE and (d / "metrics" / "metrics.json").exists()]
    return runs[-1] if runs else None


def _run(original: str, cfg: dict) -> None:
    print(f"\n{'=' * 70}\n{cfg['tag']}  seed {cfg['seed']}  ({CELLS[cfg['cell']][1]})\n{'=' * 70}")
    PARAMS_PATH.write_text(B.patch_train(original, cfg), encoding="utf-8")
    t0 = time.time()
    key = f"{cfg['tag']}_seed{cfg['seed']}"
    B._exec([PYTHON, str(ROOT / "run_pipeline.py"), str(B.TRAIN_FROM_STEP)], OUT_DIR / f"{key}.log")
    timing = _jload(TIMING_JSON)
    timing[key] = round((time.time() - t0) / 60, 1)
    _jsave(TIMING_JSON, timing)


# ----------------------------------------------------------------- 수집 ----

def _flat(d, pre=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flat(v, f"{pre}{k}."))
    else:
        out[pre[:-1]] = d
    return out


def _run_info(d: Path) -> dict:
    import yaml
    t = json.loads((d / "metrics" / "metrics.json").read_text(encoding="utf-8"))["test"]
    s = json.loads((d / "p1v2_summary.json").read_text(encoding="utf-8"))
    g = json.loads((d / "gates" / "regression_effective_HIs.json").read_text(encoding="utf-8"))
    sel = B._selected_row(d)
    nseg = sum(1 for k in g if k.endswith("_seg_name"))
    return {
        "run": d.name[:9], "oracle": t["oracle"]["capacity"]["rmse"] * 100,
        "val": float(sel.val_rmse) * 100 if sel is not None else None,
        "sel_epoch": int(s["selected_epoch"]),
        "hi": {g[f"seg_{i}_seg_name"]: g[f"seg_{i}_names"] for i in range(nseg)},
        "cfg": _flat(yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))),
    }


def _pred_diff(a: Path, b: Path) -> dict:
    import numpy as np
    import pandas as pd
    pa = pd.read_csv(a / "predictions" / "test_predictions.csv")
    pb = pd.read_csv(b / "predictions" / "test_predictions.csv")
    key = ["cell_id", "cycle", "seg_name"]
    same_rows = len(pa) == len(pb) and bool((pa[key].astype(str).values == pb[key].astype(str).values).all())
    r = {"rows_old": len(pa), "rows_new": len(pb), "same_rows": same_rows}
    if same_rows:
        d = np.abs(pa.soh_pred.to_numpy() - pb.soh_pred.to_numpy()) * 100
        r.update(mean_abs=float(d.mean()), p95_abs=float(np.percentile(d, 95)), max_abs=float(d.max()),
                 soh_true_same=bool(np.array_equal(pa.soh_true.to_numpy(), pb.soh_true.to_numpy())))
    return r


def _cfg_diff(a: dict, b: dict) -> dict:
    keys = sorted(set(a) | set(b))
    return {k: [a.get(k), b.get(k)] for k in keys
            if a.get(k) != b.get(k) and not any(s in k for s in _CFG_SKIP)
            and not (isinstance(a.get(k), str) and isinstance(b.get(k), str)
                     and a[k].replace("\\", "/").split("/")[-1] == b[k].replace("\\", "/").split("/")[-1])}


def collect() -> None:
    rows = []
    for c in CELLS:
        for ds in DATASETS:
            cfg = make_cfg(c, ds)
            d = run_dir(cfg)
            base = next(STAGE0_BASE.glob(f"{STAGE0[(c, ds)]}_p1v2_*"), None)
            if d is None or base is None:
                continue
            a, b = _run_info(base), _run_info(d)
            hi_j = {k: (len(set(a["hi"].get(k, [])) & set(b["hi"].get(k, []))),
                        len(set(a["hi"].get(k, [])) | set(b["hi"].get(k, []))))
                    for k in sorted(set(a["hi"]) | set(b["hi"]))}
            rows.append({
                "cell": c, "ds": ds, "base": a["run"], "new": b["run"],
                "oracle_base": a["oracle"], "oracle_new": b["oracle"], "delta": b["oracle"] - a["oracle"],
                "val_base": a["val"], "val_new": b["val"], "epoch_base": a["sel_epoch"], "epoch_new": b["sel_epoch"],
                "hi_base": a["hi"], "hi_new": b["hi"], "hi_overlap": hi_j,
                "pred": _pred_diff(base, d), "cfg_diff": _cfg_diff(a["cfg"], b["cfg"]),
                "within_2sd": abs(b["oracle"] - a["oracle"]) <= 2 * SD[ds],
            })
    info = {"date": time.strftime("%Y-%m-%d %H:%M"), "sd": SD, "rows": rows,
            "datacheck": _jload(DATACHECK_JSON) or None}
    _jsave(RESULT_JSON, info)
    print(f"run {len(rows)}개 수집 → {RESULT_JSON}")
    print(f"\n{'데이터셋':<6}{'칸':<4}{'기준':>8}{'재현':>8}{'Δ':>8}{'2sd':>7}  {'판정':<8}"
          f"{'val 기준/재현':>16}{'에폭':>10}  {'HI 겹침(충·방)':<16}{'예측 |Δ| 평균·최대(%p)':<22}")
    for r in rows:
        ov = "·".join(f"{i}/{u}" for i, u in r["hi_overlap"].values())
        p = r["pred"]
        pd_s = f"{p['mean_abs']:.3f}·{p['max_abs']:.3f}" if p.get("same_rows") else "행 다름"
        print(f"{r['ds']:<6}{r['cell']:<4}{r['oracle_base']:>8.3f}{r['oracle_new']:>8.3f}{r['delta']:>+8.3f}"
              f"{2 * SD[r['ds']]:>7.3f}  {'재현' if r['within_2sd'] else '2sd 밖':<8}"
              f"{r['val_base']:>8.3f}/{r['val_new']:<7.3f}{r['epoch_base']:>5}/{r['epoch_new']:<4}  {ov:<16}{pd_s:<22}")
    for r in rows:
        if r["cfg_diff"]:
            print(f"\n[config.yaml 차이] {r['ds']} {r['cell']}: " + ", ".join(
                f"{k}: {v[0]!r} → {v[1]!r}" for k, v in list(r["cfg_diff"].items())[:12]))


# ----------------------------------------------------------------- main ----

def main() -> None:
    args = sys.argv[1:]
    flags = [a for a in args if a.startswith("--")]
    words = [a.lower() for a in args if not a.startswith("--")]
    stages_all = ("backup", "extract", "check", "train", "collect")
    known = {*stages_all, *CELLS, *(d.lower() for d in DATASETS)}
    unknown = [w for w in words if w not in known] + [f for f in flags if f != "--dry"]
    assert not unknown, f"알 수 없는 인자 {unknown}: 단계 {stages_all}, 칸 {list(CELLS)}, 데이터셋 mit/hust/tju, --dry"
    stages = [s for s in stages_all if s in words] or ["collect"]
    cells = [c for c in CELLS if c in words] or list(CELLS)
    datasets = [d for d in DATASETS if d.lower() in words] or list(DATASETS)
    dry = "--dry" in flags
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    original = PARAMS_PATH.read_text(encoding="utf-8")
    if ("extract" in stages or "train" in stages) and not dry:
        assert not B._pipeline_running(), "다른 run_pipeline.py가 실행 중: 끝난 뒤 시작하세요(parameters.py 충돌)"
        print("[pre] [PASS] 다른 run_pipeline.py 없음")
    if "backup" in stages:
        assert backup(datasets, dry), "기준 데이터 복사 실패: 재추출하지 않음"
    if "extract" in stages:
        try:
            extract(original, datasets, dry)
        finally:
            PARAMS_PATH.write_text(original, encoding="utf-8")
    if "check" in stages and not dry:
        check(datasets)
    if "train" in stages:
        exps = [make_cfg(c, ds) for c in cells for ds in datasets]
        for e in exps:
            B.patch_train(original, e)
        print(f"[pre] [PASS] parameters.py 패치 {len(exps)}개 전부 적용 가능")
        todo = [e for e in exps if run_dir(e) is None]
        print(f"{len(exps)}개 중 {len(todo)}개 실행 예정, 예상 {sum(MIN_PER_RUN[e['ds']] for e in todo) / 60:.1f}시간")
        for e in exps:
            d = run_dir(e)
            print(f"  {'·' if d else '-'} {e['ds']:<5} {e['cell']:<3} {e['tag']}  기준 {STAGE0[(e['cell'], e['ds'])]}"
                  + (f"  ← {d.name[:9]}" if d else ""))
        if not dry and todo:
            dc = _jload(DATACHECK_JSON)
            todo_ds = sorted({e["ds"] for e in todo})
            assert all(dc.get(ds, {}).get("ok") for ds in todo_ds), \
                "새 데이터가 기준과 비트 동일하지 않거나 check 기록 없음: datacheck.json 확인(다르면 학습 비교가 무의미)"
            print("[pre] [PASS] 새 데이터 = 기준 데이터(비트 동일)")
            try:
                for e in todo:
                    _run(original, e)
            finally:
                PARAMS_PATH.write_text(original, encoding="utf-8")
    if "collect" in stages:
        collect()


if __name__ == "__main__":
    main()
