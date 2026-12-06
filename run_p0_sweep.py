"""run_p0_sweep.py: 2026-12-06 P0 진단. 단계 0(noscen + 방향 게이트)이 옛 nf보다 나쁜 이유를 가른다.

배경(oracle RMSE %, seed 42)
           옛 nf(_struct_1201)   단계 0 eq(λ 3.33e-5)   차이
  MIT      1.526                  1.506                  -0.02
  HUST     1.673                  1.879                  +0.21
  TJU      0.858                  1.555                  +0.70
  옛 nf = 옛 데이터(형태 HI는 sf 기준 곡선) + 옛 구조(probe·시나리오 게이트 합집합, 공유 게이트).
  단계 0 = 새 데이터(형태 HI 기준 = 같은 방향·같은 슬롯의 첫 유효 세그먼트) + 방향 게이트 2개.
  두 데이터는 세그먼트 위치와 형태 외 HI 57개가 비트 동일, 형태 HI 6개만 약 50% 행에서 다르다
  (SOH_ESTIMATION/.../_noscen_1204/check.json).

묶음(실행 순서; 묶음 안에서는 TJU부터: 차이가 가장 크고 가장 빠르다)
  bit : 지금 코드(R9 뒤)로 TJU l4(λ 1e-4) seed 42를 다시 학습해 재현 run(_repro_1205, 1206_0658)과 비트 비교.
        체크포인트·예측 csv·train_log·metrics·게이트 json·summary·config 공통 값이 전부 같아야 한다.
        R9가 학습 결과를 안 바꿨다는 확인. 실패하면 나머지 묶음은 시작하지 않는다(약 17분).
  p01 : 새 데이터 + 방향 게이트, λ = 0(희소화 없음) × 3 데이터셋.
        옛 nf에 2 sd 안으로 따라잡으면 λ(희소화) 문제, 여전히 나쁘면 데이터나 구조 문제.
  p03 : 옛 nf 데이터 + 방향 게이트, eq λ × 3 데이터셋(FIXED_DATA_DIR_OVERRIDE로 옛 폴더를 읽는다).
        eq(새 데이터) − p03 = 데이터(형태 HI 기준 곡선) 효과, p03 − 옛 nf = 구조(+λ) 효과.
  p04 : eq를 seed 43·44로 HUST·TJU에서 다시(셀 분할 seed는 42 고정). seed 42 포함 3개의 sd로
        옛 nf와의 차이가 seed 운인지 본다.
  P0-2(새 데이터 + 옛 구조)는 옛 구조 코드가 있는 SOH_ESTIMATION 저장소에서 따로 돌린다.

비교 기준
  옛 nf      : SOH_ESTIMATION/model_lib/results/p1v2_runs/_struct_1201/infographic.json (cell nf, seed 42)
  eq·l4 seed 42 : 재현 run(_repro_1205; 12-04 단계 0과 oracle 차이 0)
  2 sd       : MIT·HUST 0.038, TJU 0.064(run_noscen_sweep.SD)

단계
  train   : 고른 묶음 학습. bit가 끝나 있지 않으면 bit부터 돌리고 바로 비교, 실패하면 멈춘다.
            bit 이외 묶음은 bitcheck.json이 통과여야 시작한다. 끝난 run은 건너뛴다.
  check   : bit run 비교만 다시 → _p0_1206/bitcheck.json.
  collect : 묶음별 표 → _p0_1206/results.json.

실행: python run_p0_sweep.py train --dry
      python run_p0_sweep.py train                 # bit → p01 → p03 → p04 (약 7.8시간)
      python run_p0_sweep.py train bit             # bit만(약 17분)
      python run_p0_sweep.py train p01 tju         # 묶음·데이터셋 골라서
      python run_p0_sweep.py collect
실행 중에는 parameters.py를 패치했다가 끝나면 원복한다. 다른 run_pipeline.py가 돌고 있으면 시작하지 않는다.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import run_noscen_sweep as B   # 패치 규칙(_common·patch_train)·실행 도우미·SD
import run_repro_sweep as RR   # 재현 run 찾기(eq·l4 seed 42 기준)

ROOT = B.ROOT
PARAMS_PATH = B.PARAMS_PATH
PYTHON = B.PYTHON
RUNS_DIR = B.RUNS_DIR
OUT_DIR = RUNS_DIR / "_p0_1206"
BITCHECK_JSON = OUT_DIR / "bitcheck.json"
RESULT_JSON = OUT_DIR / "results.json"
TIMING_JSON = OUT_DIR / "timing.json"
RUNS_JSON = OUT_DIR / "runs.json"
SINCE = "1206"
SD = B.SD
OLD_REPO_RUNS = ROOT.parent / "SOH_ESTIMATION" / "model_lib" / "results" / "p1v2_runs"
STRUCT_JSON = OLD_REPO_RUNS / "_struct_1201" / "infographic.json"
OLD_CHECK_JSON = OLD_REPO_RUNS / "_noscen_1204" / "check.json"

ORDER = ("TJU", "MIT", "HUST")
LAM = {"eq": 1e-4 / 3, "l4": 1e-4, "zero": 0.0}
LAM_S = {"eq": "3.33e-5", "l4": "1e-4", "zero": "0"}
GROUPS = {   # 묶음 → (설명, λ 이름, 데이터셋, seed, 데이터 폴더, 태그 꼬리)
    "bit": ("R9 비트 확인: TJU l4 seed 42 = 1206_0658", "l4", ("TJU",), (42,), "new", "p0bit"),
    "p01": ("P0-1 새 데이터 + 방향 게이트, λ = 0", "zero", ORDER, (42,), "new", "p0"),
    "p03": ("P0-3 옛 nf 데이터 + 방향 게이트, eq λ", "eq", ORDER, (42,), "old", "oldnf_p0"),
    "p04": ("P0-4 eq seed 43·44 (HUST·TJU)", "eq", ("TJU", "HUST"), (43, 44), "new", "p0"),
}
MIN_PER_RUN = {"MIT": 39, "HUST": 74, "TJU": 19}   # 재현 스윕 실측(_repro_1205/timing.json)

# 비트 비교: R9에서 의도적으로 없앤 것(기준 run에만 있어도 됨)
_R9_GONE_FILES = {"routing/routing_table.csv"}
_R9_GONE_SUMMARY = {"hi_cost_weighted_l0", "soh_bin_edges", "soh_bin_power", "reg_loss", "ckpt_select_rule"}
_R9_GONE_CFG = {"model.soc_ref_to_regression"}
_RUN_SPECIFIC = {"tag", "output_dir", "run"}   # run마다 당연히 다른 값(최상위 키)


def _jload(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _jsave(p: Path, d) -> None:
    p.write_text(json.dumps(d, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


def old_dir(ds: str) -> Path:
    return B.axis_dir(ds, B.OLD_NF_AXIS)


def make_cfg(group: str, ds: str, seed: int) -> dict:
    _, lam, _, _, data, tail = GROUPS[group]
    return {"group": group, "cell": group, "ds": ds, "seed": seed, "lambda_l0": LAM[lam], "lam": lam,
            "data": data, "data_dir": str(old_dir(ds) if data == "old" else B.axis_dir(ds)).replace("\\", "/"),
            "tag": f"hi63_noscen_dir_trm_l0-{LAM_S[lam]}_n2-20_k6_{ds.lower()}_{tail}"}


def build(groups: list[str], datasets: list[str]) -> list[dict]:
    return [make_cfg(g, ds, s) for g in groups for s in GROUPS[g][3] for ds in GROUPS[g][2] if ds in datasets]


def patch(original: str, cfg: dict) -> str:
    text = B.patch_train(original, cfg)
    val = repr(cfg["data_dir"]) if cfg["data"] == "old" else "None"
    return B._sub(text, r"^FIXED_DATA_DIR_OVERRIDE = .*$", f"FIXED_DATA_DIR_OVERRIDE = {val}", "FIXED_DATA_DIR_OVERRIDE")


def run_dir(cfg: dict):
    runs = [d for d in sorted(RUNS_DIR.glob(f"*_p1v2_{cfg['tag']}_seed{cfg['seed']}"))
            if d.name[:4] >= SINCE and (d / "metrics" / "metrics.json").exists()]
    return runs[-1] if runs else None


def _git() -> dict:
    def g(*a):
        return subprocess.run(["git", *a], cwd=str(ROOT), capture_output=True, text=True).stdout.strip()
    dirty = [l for l in g("status", "--porcelain", "--untracked-files=no").splitlines()
             if not l.endswith("parameters.py")]
    return {"head": g("rev-parse", "--short", "HEAD"), "dirty": dirty}


def _run(original: str, cfg: dict) -> None:
    print(f"\n{'=' * 70}\n[{cfg['group']}] {cfg['tag']}  seed {cfg['seed']}  λ {cfg['lambda_l0']:.3g}"
          f"  데이터 {'옛 nf' if cfg['data'] == 'old' else '새'}\n{'=' * 70}")
    PARAMS_PATH.write_text(patch(original, cfg), encoding="utf-8")
    t0 = time.time()
    key = f"{cfg['tag']}_seed{cfg['seed']}"
    git = _git()
    B._exec([PYTHON, str(ROOT / "run_pipeline.py"), str(B.TRAIN_FROM_STEP)], OUT_DIR / f"{key}.log")
    timing = _jload(TIMING_JSON)
    timing[key] = round((time.time() - t0) / 60, 1)
    _jsave(TIMING_JSON, timing)
    runs = _jload(RUNS_JSON)
    d = run_dir(cfg)
    runs[key] = {"run": d.name if d else None, "git": git, "date": time.strftime("%Y-%m-%d %H:%M")}
    _jsave(RUNS_JSON, runs)


# ------------------------------------------------------------- 비트 비교 ----

def _cmp_obj(a, b, path="") -> list[str]:
    """dict·list·텐서·스칼라 재귀 비교. 다른 곳의 경로 목록."""
    import torch
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        ok = (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.dtype == b.dtype
              and a.shape == b.shape and torch.equal(a, b))
        return [] if ok else [path or "<tensor>"]
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}.{k}(한쪽만)" for k in sorted(set(a) ^ set(b), key=str)]
        for k in a:
            if k in b:
                out += _cmp_obj(a[k], b[k], f"{path}.{k}")
        return out
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"{path}(길이 {len(a)}≠{len(b)})"]
        return [x for i, (u, v) in enumerate(zip(a, b)) for x in _cmp_obj(u, v, f"{path}[{i}]")]
    return [] if a == b or (a != a and b != b) else [f"{path}: {a!r} ≠ {b!r}"]


def _cmp_log(a: Path, b: Path) -> tuple[bool, str]:
    """train_log_v2.csv: 모든 열 문자열 동일. tr_l0만 표시 자릿수에서 다르면(상대 ≤ 1e-6) 기록 차이로 보고 통과
    (λ·L0가 학습에 다르게 들어갔다면 체크포인트·다른 열도 달라졌을 것이므로)."""
    import pandas as pd
    x, y = pd.read_csv(a, dtype=str), pd.read_csv(b, dtype=str)
    if list(x.columns) != list(y.columns) or len(x) != len(y):
        return False, f"열·행 다름 {x.shape}≠{y.shape}"
    diff = {c: int((x[c] != y[c]).sum()) for c in x.columns if (x[c] != y[c]).any()}
    if not diff:
        return True, f"{len(x)}에폭 전부 같음"
    if set(diff) == {"tr_l0"}:
        u, v = x.tr_l0.astype(float), y.tr_l0.astype(float)
        rel = float(((u - v).abs() / u.abs().clip(lower=1e-12)).max())
        return rel <= 1e-6, f"tr_l0만 {diff['tr_l0']}에폭 다름(상대 최대 {rel:.1e}, 표시 자릿수)"
    return False, f"다른 열 {diff}"


def bitcheck() -> bool:
    import yaml
    import torch
    ref = RR.run_dir(RR.make_cfg("l4", "TJU"))
    new = run_dir(make_cfg("bit", "TJU", 42))
    if ref is None or new is None:
        print(f"[check] [FAIL] run 없음: 기준 {ref}, 새 {new}")
        return False
    print(f"[check] 기준 {ref.name}\n        새   {new.name}")
    items: dict[str, tuple[bool, str]] = {}
    fa = {str(f.relative_to(ref)).replace("\\", "/") for f in ref.rglob("*") if f.is_file()}
    fb = {str(f.relative_to(new)).replace("\\", "/") for f in new.rglob("*") if f.is_file()}
    items["파일 목록 = 기준 − R9 제거분"] = (fa - fb <= _R9_GONE_FILES and not (fb - fa),
                                         f"기준에만 {sorted(fa - fb)}, 새 것에만 {sorted(fb - fa)}")
    ca = torch.load(ref / "checkpoints" / "best_by_saturation.pt", map_location="cpu")
    cb = torch.load(new / "checkpoints" / "best_by_saturation.pt", map_location="cpu")
    d = _cmp_obj(ca, cb)
    items["체크포인트(state_dict·epoch·val_rmse) 비트 동일"] = (not d, f"에폭 {cb.get('epoch')}" + (f", 다른 곳 {d[:5]}" if d else ""))
    items["train_log_v2.csv"] = _cmp_log(ref / "logs" / "train_log_v2.csv", new / "logs" / "train_log_v2.csv")
    same = (ref / "predictions" / "test_predictions.csv").read_bytes() == (new / "predictions" / "test_predictions.csv").read_bytes()
    items["예측 csv 바이트 동일"] = (same, "")
    for rel in ("metrics/metrics.json", "gates/regression_HIs.json", "gates/regression_effective_HIs.json",
                "gates/hi_selection_split.json", "scenario_spec.json"):
        ja, jb = _jload(ref / rel), _jload(new / rel)
        d = _cmp_obj(*({k: v for k, v in j.items() if k not in _RUN_SPECIFIC} for j in (ja, jb)))
        items[rel] = (not d, ", ".join(d[:4]))
    sa, sb = _jload(ref / "p1v2_summary.json"), _jload(new / "p1v2_summary.json")
    d = [k for k in set(sa) & set(sb) if k not in _RUN_SPECIFIC and _cmp_obj(sa[k], sb[k])]
    gone = set(sa) - set(sb)
    items["p1v2_summary 공통 값 같음, 빠진 키 = R9 제거분"] = (not d and gone <= _R9_GONE_SUMMARY and not set(sb) - set(sa),
                                                    f"다른 키 {d}, 빠진 {sorted(gone)}, 새 키 {sorted(set(sb) - set(sa))}")
    ya = RR._flat(yaml.safe_load((ref / "config.yaml").read_text(encoding="utf-8")))
    yb = RR._flat(yaml.safe_load((new / "config.yaml").read_text(encoding="utf-8")))
    d = [k for k in set(ya) & set(yb) if ya[k] != yb[k]]
    gone = set(ya) - set(yb)
    items["config.yaml 공통 값 같음, 빠진 키 = R9 제거분"] = (not d and gone <= _R9_GONE_CFG and not set(yb) - set(ya),
                                                  f"다른 키 {d}, 빠진 {sorted(gone)}, 새 키 {sorted(set(yb) - set(ya))}")
    png = sorted(f for f in fa & fb if f.endswith(".png"))
    png_same = [f for f in png if (ref / f).read_bytes() == (new / f).read_bytes()]
    ok = all(v for v, _ in items.values())
    for k, (v, info) in items.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}" + (f"  {info}" if info else ""))
    print(f"  [INFO] 그림 {len(png)}개 중 바이트 동일 {len(png_same)}개(판정 제외)")
    _jsave(BITCHECK_JSON, {"date": time.strftime("%Y-%m-%d %H:%M"), "ref": ref.name, "new": new.name, "ok": ok,
                           "items": {k: {"ok": bool(v), "info": i} for k, (v, i) in items.items()},
                           "png_same": f"{len(png_same)}/{len(png)}"})
    print(f"[check] {'비트 동일: R9는 학습 결과를 안 바꿈' if ok else '다름: P0를 시작하지 않음'} → {BITCHECK_JSON}")
    return ok


# ----------------------------------------------------------------- 수집 ----

def _row(cfg: dict, d: Path) -> dict:
    r = B._row(cfg, d)
    import yaml
    c = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
    got = str(c["data"]["seg_data_dir"]).replace("\\", "/")
    r["checks"].pop("새 데이터", None)
    r["checks"]["데이터 폴더(" + ("옛 nf" if cfg["data"] == "old" else "새") + ")"] = got == cfg["data_dir"] + "/seg"
    r.update(group=cfg["group"], data=cfg["data"])
    return r


def _refs() -> dict:
    """옛 nf(seed 42)와 재현 run(eq·l4 seed 42) 기준값."""
    old = {}
    for r in _jload(STRUCT_JSON).get("rows", []):
        if r["cell"] == "nf" and r["seed"] == 42:
            old[r["ds"]] = {"oracle": r["oracle"], "hi_active": r["hi_active"], "run": r["run"]}
    rep = {}
    for c in ("eq", "l4"):
        for ds in B.DATASETS:
            cfg = RR.make_cfg(c, ds)
            d = RR.run_dir(cfg)
            if d is not None:
                rep[(c, ds)] = B._row(cfg, d)
    return {"old_nf": old, "repro": rep}


def collect() -> None:
    refs = _refs()
    old, rep = refs["old_nf"], refs["repro"]
    rows = []
    for g in GROUPS:
        for cfg in build([g], list(B.DATASETS)):
            d = run_dir(cfg)
            if d is not None:
                rows.append(_row(cfg, d))
    _jsave(RESULT_JSON, {"date": time.strftime("%Y-%m-%d %H:%M"), "sd": SD, "old_nf": old,
                         "repro": {f"{c}_{ds}": r for (c, ds), r in rep.items()},
                         "bitcheck": _jload(BITCHECK_JSON) or None, "rows": rows})
    print(f"run {len(rows)}개 수집 → {RESULT_JSON}")
    bad = [(r["group"], r["ds"], r["seed"], k) for r in rows for k, v in r["checks"].items() if not v]
    print("[collect] 설정 점검: " + ("전부 통과" if not bad else f"FAIL {bad}"))
    bc = _jload(BITCHECK_JSON)
    if bc:
        print(f"\n[bit] {bc['ref'][:9]} vs {bc['new'][:9]}: {'비트 동일' if bc['ok'] else '다름'}")

    def o(ds):
        return old.get(ds, {}).get("oracle")

    def eq(ds, c="eq"):
        return rep.get((c, ds), {}).get("oracle")

    def v2sd(x, ds):
        return "-" if x is None else ("2sd 넘게 나쁨" if x > 2 * SD[ds] else "2sd 넘게 좋음" if x < -2 * SD[ds] else "2sd 안")

    def f(x, w=8, s="{:.3f}"):
        return f"{(s.format(x) if x is not None else '-'):>{w}}"

    by = {(r["group"], r["ds"], r["seed"]): r for r in rows}
    print("\n[P0-1] λ = 0 (새 데이터 + 방향 게이트): 옛 nf에 따라잡으면 λ 문제, 아니면 데이터·구조 문제")
    print(f"{'데이터셋':<6}{'λ=0':>8}{'eq':>8}{'옛 nf':>8}{'λ0−옛':>8}{'2sd':>7}  {'판정':<12}{'열린 HI λ0 / eq / 옛':<22}")
    for ds in ORDER:
        r = by.get(("p01", ds, 42))
        if r is None:
            continue
        dl = r["oracle"] - o(ds) if o(ds) is not None else None
        hi_eq = "·".join(map(str, rep.get(("eq", ds), {}).get("hi_active", []))) or "-"
        hi_o = old.get(ds, {}).get("hi_active")
        print(f"{ds:<6}{f(r['oracle'])}{f(eq(ds))}{f(o(ds))}{f(dl, s='{:+.3f}')}{2 * SD[ds]:>7.3f}  {v2sd(dl, ds):<12}"
              f"{'·'.join(map(str, r['hi_active']))} / {hi_eq} / {hi_o if hi_o is None else round(hi_o, 1)}")
    print("\n[P0-3] 옛 nf 데이터 + 방향 게이트(eq λ): 데이터 효과 = eq(새) − eq(옛 데이터), 구조 효과 = eq(옛 데이터) − 옛 nf")
    print(f"{'데이터셋':<6}{'eq 새':>8}{'eq 옛':>8}{'옛 nf':>8}{'데이터':>8}{'구조':>8}{'2sd':>7}  {'데이터 판정':<12}{'구조 판정':<12}")
    for ds in ORDER:
        r = by.get(("p03", ds, 42))
        if r is None:
            continue
        de = eq(ds) - r["oracle"] if eq(ds) is not None else None
        st = r["oracle"] - o(ds) if o(ds) is not None else None
        print(f"{ds:<6}{f(eq(ds))}{f(r['oracle'])}{f(o(ds))}{f(de, s='{:+.3f}')}{f(st, s='{:+.3f}')}{2 * SD[ds]:>7.3f}  "
              f"{v2sd(de, ds):<12}{v2sd(st, ds):<12}")
    print("\n[P0-4] eq seed 42·43·44: 옛 nf와의 차이가 seed 편차로 설명되는지")
    print(f"{'데이터셋':<6}{'s42':>8}{'s43':>8}{'s44':>8}{'평균':>8}{'sd':>8}{'옛 nf':>8}{'(평균−옛)/sd':>14}")
    import statistics as st_
    for ds in GROUPS["p04"][2]:
        xs = [eq(ds)] + [by[("p04", ds, s)]["oracle"] if ("p04", ds, s) in by else None for s in (43, 44)]
        ys = [x for x in xs if x is not None]
        if len(ys) < 2:
            continue
        m, sd = st_.mean(ys), st_.stdev(ys)
        z = (m - o(ds)) / sd if o(ds) is not None and sd > 0 else None
        print(f"{ds:<6}" + "".join(f(x) for x in xs) + f"{f(m)}{f(sd)}{f(o(ds))}{f(z, 14, '{:+.1f}')}")


# ----------------------------------------------------------------- main ----

def main() -> None:
    args = sys.argv[1:]
    flags = [a for a in args if a.startswith("--")]
    words = [a.lower() for a in args if not a.startswith("--")]
    stages_all = ("train", "check", "collect")
    known = {*stages_all, *GROUPS, *(d.lower() for d in B.DATASETS)}
    unknown = [w for w in words if w not in known] + [x for x in flags if x != "--dry"]
    assert not unknown, f"알 수 없는 인자 {unknown}: 단계 {stages_all}, 묶음 {list(GROUPS)}, 데이터셋 mit/hust/tju, --dry"
    stages = [s for s in stages_all if s in words] or ["collect"]
    groups = [g for g in GROUPS if g in words] or list(GROUPS)
    datasets = [d for d in B.DATASETS if d.lower() in words] or list(B.DATASETS)
    dry = "--dry" in flags
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    original = PARAMS_PATH.read_text(encoding="utf-8")
    assert re.search(r"^FIXED_DATA_DIR_OVERRIDE = None$", original, re.M), \
        "parameters.py에 FIXED_DATA_DIR_OVERRIDE = None이 없음(C12 커밋 70a5edc 이후 코드인지, 다른 스윕이 패치 중인지 확인)"
    if "train" in stages:
        if not dry:
            assert not B._pipeline_running(), "다른 run_pipeline.py가 실행 중: 끝난 뒤 시작하세요(parameters.py 충돌)"
            print("[pre] [PASS] 다른 run_pipeline.py 없음")
        bit_cfg = make_cfg("bit", "TJU", 42)
        exps = build(groups, datasets)
        if bit_cfg not in exps and not _jload(BITCHECK_JSON).get("ok"):
            exps.insert(0, bit_cfg)   # 비트 확인이 통과 기록 없으면 어떤 묶음이든 bit부터
        for e in exps:
            patch(original, e)
        print(f"[pre] [PASS] parameters.py 패치 {len(exps)}개 전부 적용 가능")
        olds = sorted({e["ds"] for e in exps if e["data"] == "old"})
        if olds:
            chk = _jload(OLD_CHECK_JSON)
            for ds in olds:
                ok = (old_dir(ds) / "seg" / ds).is_dir() and chk.get(ds, {}).get("ok") is True \
                     and Path(chk[ds]["old_dir"]) == old_dir(ds)
                print(f"[pre] [{'PASS' if ok else 'FAIL'}] {ds} 옛 nf 데이터 {old_dir(ds).name} 있음 + 12-04 대응 점검 통과"
                      f"(세그먼트 1:1, 형태 외 HI 동일)")
                assert ok or dry, f"{ds} 옛 nf 데이터 확인 실패: {old_dir(ds)}, {OLD_CHECK_JSON}"
        todo = [e for e in exps if run_dir(e) is None]
        print(f"{len(exps)}개 중 {len(todo)}개 실행 예정, 예상 {sum(MIN_PER_RUN[e['ds']] for e in todo) / 60:.1f}시간")
        for e in exps:
            d = run_dir(e)
            print(f"  {'·' if d else '-'} [{e['group']}] {e['ds']:<5} seed {e['seed']}  {e['tag']}"
                  + (f"  ← {d.name[:9]}" if d else ""))
        git = _git()
        print(f"[pre] 코드 {git['head']}" + (f", 커밋 안 된 변경 {git['dirty']}" if git["dirty"] else ", 커밋 안 된 변경 없음"))
        if not dry and todo:
            assert not git["dirty"], "커밋 안 된 코드 변경이 있음: 결과가 어느 코드에서 나왔는지 남기려면 커밋 후 시작"
            try:
                ran_bit = todo[0]["group"] == "bit"
                if ran_bit:
                    _run(original, todo.pop(0))
                    PARAMS_PATH.write_text(original, encoding="utf-8")
                if ran_bit or (todo and not _jload(BITCHECK_JSON).get("ok")):
                    if not bitcheck():
                        sys.exit("[stop] R9 비트 확인 실패: 나머지 P0를 시작하지 않음")
                elif todo:
                    print("[pre] [PASS] R9 비트 확인 통과 기록 있음")
                for e in todo:
                    _run(original, e)
            finally:
                PARAMS_PATH.write_text(original, encoding="utf-8")
    if "check" in stages and not dry:
        bitcheck()
    if "collect" in stages:
        collect()


if __name__ == "__main__":
    main()
