"""run_noscen_sweep.py: 2026-12-04 noscen 기본 전환 후 단계 0(기준 정리 검증).

새 기준(parameters.py 기본값, 2026-12-04)
  데이터 : assign none + full 배치, 방향마다 길이 n2 세그먼트를 [0, 1-n2] 시작점에 n_seg개 같은 간격(n1·존 없음).
           형태 HI 6개의 BOL 기준 곡선은 같은 방향·같은 위치 슬롯의 첫 유효 세그먼트.
  모델   : 충전·방전 방향 게이트 하나씩(유일한 구조). probe 게이트·분류기·공유 게이트·커널·시너지는 코드에서 제거됨
           (2026-12-04 R1~R4, checks/check_removal.py).
  손실   : L0를 게이트 수(2)로 나눔(FIXED_L0_NORM_CONSTANT None). 옛 noscen은 6으로 나눠 같은 λ에서 압력이 1/3.
  평가   : oracle만(분류기가 없어 hard/soft 없음. 방향은 측정으로 알므로 oracle이 곧 배포 성능).

칸 (seed 42, 셀 분할 seed 42, transformer M, n2 20%, n_seg 6)
  eq  : λ 3.33e-5: 옛 nf(λ 1e-4 ÷ 6)와 같은 게이트당 L0 압력. 구조만 바뀐 효과를 본다.
  l4  : λ 1e-4   : 같은 숫자 λ. 단계 1 λ 그리드의 기준점.
비교 대상: 옛 nf(_struct_1201, noscen · full, probe+시나리오 게이트 합집합, 공유 게이트, 형태 HI는 sf 값).
판정: eq가 옛 nf보다 2 sd(MIT·HUST 0.038, TJU 0.064) 넘게 나쁘면 옛 구조로 돌아간다(2026-12-04 사용자 결정).

단계
  verify  : 코드 검증(checks/check_removal.py --quick, 통과 기록이 있는 마지막 단계의 정적·단위 항목)
            항목별 PASS/FAIL → _noscen_1204/verify.log.
            train은 시작 전에 verify와 check를 자동으로 돌리고 하나라도 실패하면 학습하지 않는다.
  extract : 새 데이터 Step 4 강제 재추출(lfp 1회 = MIT·HUST, ncm 1회 = TJU). 끝나면 _noscen_1204/extracted.json에 기록.
  check   : 새 데이터 vs 옛 nf 데이터: 셀·세그먼트 위치(사이클·방향·q_frac)·형태 외 HI 57개가 같은지,
            형태 HI 6개가 얼마나 바뀌었는지, 방향당 슬롯 수.
  train   : 칸 × 데이터셋. 끝난 run은 건너뛴다.
  collect : oracle RMSE·열린 HI 수 등 → _noscen_1204/results.json + 표 출력.

실행: python run_noscen_sweep.py verify
      python run_noscen_sweep.py extract
      python run_noscen_sweep.py check
      python run_noscen_sweep.py train --dry
      python run_noscen_sweep.py train            # eq·l4 × MIT·HUST·TJU (약 11.5시간)
      python run_noscen_sweep.py train eq tju     # 칸·데이터셋 골라서
      python run_noscen_sweep.py collect
실행 중에는 parameters.py를 패치했다가 끝나면 원복한다. 다른 run_pipeline.py가 돌고 있으면 시작하지 않는다.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARAMS_PATH = ROOT / "parameters.py"
PYTHON = sys.executable
TRAIN_FROM_STEP = 8   # run_pipeline.py의 학습 스텝(학습→평가→선택 HI 그림)
RUNS_DIR = ROOT / "model_lib" / "results" / "p1v2_runs"
OUT_DIR = RUNS_DIR / "_noscen_1204"
EXTRACTED_JSON = OUT_DIR / "extracted.json"
CHECK_JSON = OUT_DIR / "check.json"
RESULT_JSON = OUT_DIR / "results.json"
TIMING_JSON = OUT_DIR / "timing.json"
STRUCT_JSON = RUNS_DIR / "_struct_1201" / "infographic.json"
SINCE = "1204"

DATASETS = ("MIT", "HUST", "TJU")
NCM = {"TJU", "CALCE"}
MIN_PER_RUN = {"MIT": 130, "HUST": 161, "TJU": 55}
SD = {"MIT": 0.019, "HUST": 0.019, "TJU": 0.032}
CELLS = {
    "eq": (1e-4 / 3, "λ 3.33e-5 (옛 nf와 같은 게이트당 압력)"),
    "l4": (1e-4, "λ 1e-4 (같은 숫자 λ)"),
}
# 옛 nf 데이터의 축 설정(_struct_1201 nf = 옛 정준 축 + assign none + tile_scope full)
OLD_NF_AXIS = {"n1": 0.35, "n2": 0.20, "n_samples": 2, "ref_lag": 1, "noise_amp": 0.03, "noise_mode": "ou",
               "noise_period_cycles": 200.0, "min_pts": 5, "calibration_period": 100, "offset_amp": 0.005,
               "assign": "none", "tile_scope": "full"}
MORPH_COLS = [f"morph_{c}_{k}" for c in ("vt", "vq", "ve") for k in ("dtw", "frec")]
_SEG_KEY = ["cycle", "_dir", "q_frac_lo", "q_frac_hi"]


def _sub(text: str, pattern: str, repl: str, name: str, flags: int = re.M) -> str:
    text, n = re.subn(pattern, repl, text, count=1, flags=flags)
    assert n == 1, f"{name} 라인을 못 찾음"
    return text


def _selected_row(d):
    import pandas as pd
    f = d / "logs" / "train_log_v2.csv" if d else None
    if f is None or not f.exists():
        return None
    log = pd.read_csv(f)
    sel = log[log.is_selected == 1]
    return sel.iloc[-1] if len(sel) else None


def _pipeline_running() -> bool:
    """다른 run_pipeline.py가 돌고 있는지(parameters.py를 서로 덮지 않게). 확인 실패 시 경고만."""
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
          "Where-Object { $_.CommandLine -like '*run_pipeline.py*' } | Measure-Object | "
          "Select-Object -ExpandProperty Count")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                             timeout=60).stdout.strip()
        return int(out or 0) > 0
    except Exception as exc:  # noqa: BLE001
        print(f"(실행 중 파이프라인 확인 실패: {exc})")
        return False


def _exec(cmd: list[str], log_path: Path) -> None:
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as logf:
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=logf, stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL, env=env)
    ok = proc.returncode == 0
    print(f"  -> {'OK' if ok else f'FAIL(exit={proc.returncode})'}, {(time.time() - t0) / 60:.1f}분, 로그: {log_path}")
    if not ok:
        sys.exit(1)


def _group(ds: str) -> str:
    return "ncm" if ds in NCM else "lfp"


def axis_dir(ds: str, axis_cfg: dict | None = None) -> Path:
    import parameters as P
    tag = P._qfref_axis_tag(axis_cfg if axis_cfg is not None else P.ACTIVE_AXIS_CONFIG)
    return P.DATA_4_HI_ROOT / "q_frac_ref" / (tag + ("_ncm" if ds in NCM else ""))


def make_cfg(cell: str, ds: str, seed: int = 42) -> dict:
    lam = CELLS[cell][0]
    lam_s = f"{lam:.2e}".replace("e-0", "e-") if cell == "eq" else f"{lam:.0e}".replace("e-0", "e-")
    return {"cell": cell, "ds": ds, "seed": seed, "lambda_l0": lam,
            "tag": f"hi63_noscen_dir_trm_l0-{lam_s}_n2-20_k6_{ds.lower()}"}


def _common(text: str, ds: str) -> str:
    """데이터셋·그룹·고정 설정. 기본값(L0 /2 등)은 parameters.py 그대로 두되,
    다른 스윕이 바꿔 놓았을 수 있는 값은 여기서 명시적으로 고정한다."""
    S = _sub
    g = _group(ds)
    text = S(text, r'^FIXED_DATASET_GROUP = "[a-z]+"', f'FIXED_DATASET_GROUP = "{g}"', "FIXED_DATASET_GROUP")
    if g != "lfp":
        text = S(text, r'^(_ACTIVE_AXIS_DIR = DATA_4_HI_ROOT / "q_frac_ref" / )_qfref_axis_tag\(ACTIVE_AXIS_CONFIG\)$',
                 rf'\1(_qfref_axis_tag(ACTIVE_AXIS_CONFIG) + "_{g}")', "_ACTIVE_AXIS_DIR")
    text = S(text, r"^FIXED_CANONICAL_DATASETS = \[.*?\]", f"FIXED_CANONICAL_DATASETS = {json.dumps([ds])}",
             "FIXED_CANONICAL_DATASETS")
    fixed = [
        (r'^FIXED_L0_NORM_CONSTANT = \S+', 'FIXED_L0_NORM_CONSTANT = None'),
        (r'^ACTIVE_N_HI = \d+', 'ACTIVE_N_HI = 63'),
        (r'^ACTIVE_CKPT_SELECT_RULE = "[a-z]+"', 'ACTIVE_CKPT_SELECT_RULE = "tiebreak"'),
        (r'^ACTIVE_REG_LOSS = "\w+"', 'ACTIVE_REG_LOSS = "mse"'),
        (r'^ACTIVE_SOH_BIN_WEIGHT_EDGES = .+$', 'ACTIVE_SOH_BIN_WEIGHT_EDGES = None'),
        (r'^ACTIVE_WARMSTART_BRANCH_EPOCH = \S+', 'ACTIVE_WARMSTART_BRANCH_EPOCH = None'),
        (r'^ACTIVE_SOC_REF_TO_REGRESSION = (True|False)', 'ACTIVE_SOC_REF_TO_REGRESSION = False'),
        (r'^ACTIVE_HI_COST_WEIGHTED_L0 = (True|False)', 'ACTIVE_HI_COST_WEIGHTED_L0 = False'),
        (r'^ACTIVE_MAX_EPOCHS = \S+', 'ACTIVE_MAX_EPOCHS = None'),
        (r'^ACTIVE_PATIENCE = \S+', 'ACTIVE_PATIENCE = None'),
        (r'^ACTIVE_BATCH_SIZE = \S+', 'ACTIVE_BATCH_SIZE = None'),
        (r'^(\s*)"regression_model": "\w+",', r'\1"regression_model": "transformer",'),
        (r'^(\s*)"tr_hi_tokens": "\w+",', r'\1"tr_hi_tokens": "block",'),
        (r'^(\s*)"tr_readout": "\w+",', r'\1"tr_readout": "mean",'),
        (r'^(\s*)"tr_attn_off": (True|False),', r'\1"tr_attn_off": False,'),
        (r'^(\s*)"d_head": \d+,', r'\1"d_head": 128,'),
        (r'^(\s*)"tr_n_layers": \d+,', r'\1"tr_n_layers": 2,'),
        (r'^(\s*)"tr_n_heads": \d+,', r'\1"tr_n_heads": 4,'),
        (r'^(\s*)"tr_d_ff": \d+,', r'\1"tr_d_ff": 512,'),
        (r'^(\s*)"n2": [0-9.]+,', r'\1"n2": 0.20,'),
        (r'^(\s*)"n_seg": \d+,', r'\1"n_seg": 6,'),
        (r'^(\s*)"tile_scope": "\w+",', r'\1"tile_scope": "full",'),
        (r'^(\s*)"assign": "\w+",', r'\1"assign": "none",'),
    ]
    for pat, rep in fixed:
        text = S(text, pat, rep, pat[:40])
    return text


def patch_train(original: str, cfg: dict) -> str:
    S = _sub
    text = _common(original, cfg["ds"])
    text = S(text, r"^ACTIVE_FROM_STEP = \d+", f"ACTIVE_FROM_STEP = {TRAIN_FROM_STEP}", "ACTIVE_FROM_STEP")
    text = S(text, r"^ACTIVE_FORCE_EXTRACT = (True|False)", "ACTIVE_FORCE_EXTRACT = False", "ACTIVE_FORCE_EXTRACT")
    text = S(text, r"^ACTIVE_LAMBDA_L0_OVERRIDE = \S+", f"ACTIVE_LAMBDA_L0_OVERRIDE = {cfg['lambda_l0']!r}",
             "ACTIVE_LAMBDA_L0_OVERRIDE")
    text = S(text, r'^ACTIVE_P1_TAG = ".*?"', f'ACTIVE_P1_TAG = "{cfg["tag"]}"', "ACTIVE_P1_TAG")
    text = S(text, r"^ACTIVE_SEED = \S+", f"ACTIVE_SEED = {cfg['seed']}", "ACTIVE_SEED")
    return S(text, r"^ACTIVE_SPLIT_SEED = \S+", "ACTIVE_SPLIT_SEED = 42", "ACTIVE_SPLIT_SEED")


def patch_extract(original: str, ds: str) -> str:
    S = _sub
    text = _common(original, ds)
    text = S(text, r"^ACTIVE_FROM_STEP = \d+", "ACTIVE_FROM_STEP = 4", "ACTIVE_FROM_STEP")
    return S(text, r"^ACTIVE_FORCE_EXTRACT = (True|False)", "ACTIVE_FORCE_EXTRACT = True", "ACTIVE_FORCE_EXTRACT")


def _extracted() -> dict:
    return json.loads(EXTRACTED_JSON.read_text(encoding="utf-8")) if EXTRACTED_JSON.exists() else {}


def _ready(ds: str) -> bool:
    return _group(ds) in _extracted() and (axis_dir(ds) / "seg" / ds).is_dir()


def run_dir(cfg: dict):
    runs = [d for d in sorted(RUNS_DIR.glob(f"*_p1v2_{cfg['tag']}_seed{cfg['seed']}"))
            if d.name[:4] >= SINCE and (d / "metrics" / "metrics.json").exists()]
    return runs[-1] if runs else None


# ----------------------------------------------------------------- 추출 ----

def extract(original: str, datasets: list[str], dry: bool) -> None:
    reps = {}
    for ds in datasets:
        reps.setdefault(_group(ds), ds)
    for g, ds in reps.items():
        d = axis_dir(ds)
        if g in _extracted():
            print(f"[extract] {g}: 이미 추출됨: 생략 ({d.name})")
            continue
        print(f"[extract] {g}: Step 4 강제 재추출 → {d}")
        if dry:
            continue
        PARAMS_PATH.write_text(patch_extract(original, ds), encoding="utf-8")
        t0 = time.time()
        _exec([PYTHON, str(ROOT / "run_pipeline.py"), "4", "--to-step", "4"], OUT_DIR / f"extract_{g}.log")
        assert (d / "seg").is_dir(), f"{d}/seg 가 안 생김: 로그 확인"
        done = _extracted()
        done[g] = {"dir": str(d), "minutes": round((time.time() - t0) / 60, 1), "date": time.strftime("%Y-%m-%d %H:%M")}
        EXTRACTED_JSON.write_text(json.dumps(done, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"[extract] {g} 끝 ({done[g]['minutes']}분)")


def check(datasets: list[str]) -> bool:
    """새 데이터 vs 옛 nf: 셀·세그먼트 위치·형태 외 HI가 같은지, 형태 HI 변화량, 방향당 슬롯 수."""
    import numpy as np
    import pandas as pd
    out, all_ok = {}, True
    for ds in datasets:
        a_dir, b_dir = axis_dir(ds, OLD_NF_AXIS) / "seg" / ds, axis_dir(ds) / "seg" / ds
        if not b_dir.is_dir():
            print(f"[check] {ds}")
            print(f"  [FAIL] 새 데이터 있음  {b_dir} 없음: extract 먼저")
            all_ok = False
            continue
        ca, cb = sorted(f.name for f in a_dir.glob("*.pkl")), sorted(f.name for f in b_dir.glob("*.pkl"))
        r = {"old_dir": str(a_dir.parent.parent), "new_dir": str(b_dir.parent.parent),
             "cells_old": len(ca), "cells_new": len(cb), "cells_same": ca == cb}
        n_seg = n_match = 0
        max_diff, morph_changed, morph_total = 0.0, 0, 0
        slots_per_dir = []
        bad_cells = []
        for c in cb:
            b = pd.read_pickle(b_dir / c).assign(_dir=lambda x: x.seg_name.str[:3])
            n_seg += len(b)
            slots_per_dir.append(b.groupby(["cycle", "_dir"]).size().max())
            if c not in ca:
                bad_cells.append(c)
                continue
            a = pd.read_pickle(a_dir / c).assign(_dir=lambda x: x.seg_name.str[:3])
            hi = [k for k in a.columns if k in b.columns and k not in _SEG_KEY and k not in MORPH_COLS
                  and pd.api.types.is_float_dtype(a[k]) and k not in ("capacity_Ah", "q_ref")]
            m = a.merge(b, on=_SEG_KEY, how="outer", suffixes=("_a", "_b"), indicator=True)
            both = m[m["_merge"] == "both"]
            n_match += len(both)
            if len(both) != len(a) or len(both) != len(b):
                bad_cells.append(c)
            for k in hi:
                x, y = both[f"{k}_a"].to_numpy(float), both[f"{k}_b"].to_numpy(float)
                ok = np.isnan(x) & np.isnan(y)
                d = np.abs(x - y)[~ok]
                if d.size:
                    max_diff = max(max_diff, float(np.nanmax(d)))
            for k in MORPH_COLS:
                x, y = both[f"{k}_a"].to_numpy(float), both[f"{k}_b"].to_numpy(float)
                same = (np.isclose(x, y, rtol=1e-9, atol=0) | (np.isnan(x) & np.isnan(y)))
                morph_changed += int((~same).sum())
                morph_total += len(x)
        r.update(segs_new=n_seg, segs_matched=n_match, cells_mismatch=bad_cells[:10], n_cells_mismatch=len(bad_cells),
                 max_abs_diff_non_morph=max_diff, morph_changed_frac=morph_changed / max(morph_total, 1),
                 max_slots_per_cycle_dir=int(max(slots_per_dir)) if slots_per_dir else None)
        items = {
            "셀 목록 같음": (r["cells_same"], f"새 {len(cb)} / 옛 {len(ca)}"),
            "세그먼트 1:1 대응": (not bad_cells and n_match == n_seg,
                               f"새 {n_seg:,} / 대응 {n_match:,}, 대응 안 되는 셀 {len(bad_cells)}"),
            "형태 외 HI 값 같음": (max_diff < 1e-9, f"최대 차이 {max_diff:.2e}"),
            "방향당 슬롯 6": (r["max_slots_per_cycle_dir"] == 6, f"사이클·방향당 최대 {r['max_slots_per_cycle_dir']}"),
        }
        ok = all(v for v, _ in items.values())
        r["items"] = {k: bool(v) for k, (v, _) in items.items()}
        r["ok"] = bool(ok)
        all_ok &= ok
        out[ds] = r
        print(f"[check] {ds}")
        for k, (v, info) in items.items():
            print(f"  [{'PASS' if v else 'FAIL'}] {k}  {info}")
        print(f"  [정보] 형태 HI 바뀐 비율 {r['morph_changed_frac'] * 100:.1f}% (기준 곡선을 바꿨으므로 달라지는 게 정상, 판정 제외)")
    CHECK_JSON.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[check] {'전부 통과' if all_ok else '실패 있음'} → {CHECK_JSON}")
    return all_ok


def verify() -> bool:
    """코드 검증: checks/check_removal.py --quick(정적·단위 항목)을 통과 기록이 있는 마지막 단계로 돌려
    항목별 PASS/FAIL을 출력하고 verify.log에 남긴다. parameters.py 기본값을 읽으므로 패치 전에 돌린다."""
    ledger = ROOT / "checks" / "_golden" / "ledger.json"
    done = json.loads(ledger.read_text(encoding="utf-8")) if ledger.exists() else {}
    passed = sorted(k for k, v in done.items() if v.get("ok"))
    if not passed:
        print("[verify] [FAIL] checks/_golden/ledger.json에 통과 기록이 없음")
        return False
    stage = passed[-1]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    print(f"[verify] 코드 검증 실행 (checks/check_removal.py --stage {stage} --quick)")
    proc = subprocess.run([PYTHON, "-X", "utf8", str(ROOT / "checks" / "check_removal.py"), "--stage", stage,
                           "--quick"], cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=env)
    log = OUT_DIR / "verify.log"
    log.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    for line in proc.stdout.splitlines():
        if line.lstrip().startswith(("[PASS]", "[FAIL]", "[quick]")):
            print("  " + line.strip())
    ok = proc.returncode == 0
    if not ok and "[quick]" not in proc.stdout:
        print("  [FAIL] 검증 스크립트가 중간에 멈춤: " + (proc.stderr.strip().splitlines() or ["?"])[-1])
    print(f"[verify] {'전부 통과' if ok else '실패 있음'} → {log}")
    return ok


# ----------------------------------------------------------------- 학습 ----

def build(cells: list[str], datasets: list[str], seeds: list[int]) -> list[dict]:
    return [make_cfg(c, ds, s) for s in seeds for c in cells for ds in datasets]


def _run(original: str, cfg: dict) -> None:
    print(f"\n{'=' * 70}\n{cfg['tag']}  seed {cfg['seed']}  ({CELLS[cfg['cell']][1]})\n{'=' * 70}")
    PARAMS_PATH.write_text(patch_train(original, cfg), encoding="utf-8")
    t0 = time.time()
    key = f"{cfg['tag']}_seed{cfg['seed']}"
    _exec([PYTHON, str(ROOT / "run_pipeline.py"), str(TRAIN_FROM_STEP)], OUT_DIR / f"{key}.log")
    timing = json.loads(TIMING_JSON.read_text(encoding="utf-8")) if TIMING_JSON.exists() else {}
    timing[key] = round((time.time() - t0) / 60, 1)
    TIMING_JSON.write_text(json.dumps(timing, indent=2), encoding="utf-8")


# ----------------------------------------------------------------- 수집 ----

def _legacy_ok(c: dict, s: dict) -> bool:
    """config.yaml·p1v2_summary.json에 지금 코드에 없는 구조(분류기·probe 게이트·공유 게이트·커널·시너지)가
    켜져 있지 않은지: 9_eval/test.py가 평가 전에 쓰는 것과 같은 legacy_config 판정."""
    sys.path.insert(0, str(ROOT / "model_lib"))
    from utils.legacy_config import LegacyRunError, check_config, check_summary
    try:
        check_config(c)
        check_summary(s)
        return True
    except LegacyRunError as e:
        print(f"  ({e})")
        return False


def _row(cfg: dict, d: Path) -> dict:
    import yaml
    t = json.loads((d / "metrics" / "metrics.json").read_text(encoding="utf-8"))["test"]
    s = json.loads((d / "p1v2_summary.json").read_text(encoding="utf-8"))
    c = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
    g = json.loads((d / "gates" / "regression_effective_HIs.json").read_text(encoding="utf-8"))
    sel = _selected_row(d)
    nseg = sum(1 for k in g if k.endswith("_seg_name"))
    act = [len(g[f"seg_{i}_active"]) for i in range(nseg)]
    row = {
        "cell": cfg["cell"], "ds": cfg["ds"], "seed": cfg["seed"], "run": d.name[:9],
        "oracle": t["oracle"]["capacity"]["rmse"] * 100, "modes": sorted(t),
        "val": float(sel.val_rmse) * 100 if sel is not None else None,
        "sel_epoch": int(s["selected_epoch"]), "ramp_epoch": int(s["l0_fully_ramped_epoch"]),
        "hi_active": act, "n_gates": nseg,
        "lambda_l0": float(s["lambda_l0_used"]), "l0_norm": s.get("l0_norm_constant"),
    }
    row["checks"] = {
        "옛 구조 설정 없음": _legacy_ok(c, s),
        "oracle만 평가": row["modes"] == ["oracle"],
        "게이트 2개": nseg == 2,
        "L0 /2": str(s.get("l0_norm_constant")) in ("None", "null", "2"),
        "λ": abs(row["lambda_l0"] - cfg["lambda_l0"]) < 1e-12,
        "새 데이터": str(c["data"]["seg_data_dir"]).replace("\\", "/").startswith(
            str(axis_dir(cfg["ds"]) / "seg").replace("\\", "/")),
        "희소화 끝난 뒤 선택": row["sel_epoch"] > row["ramp_epoch"],
    }
    return row


def collect() -> None:
    old = {}
    if STRUCT_JSON.exists():
        for r in json.loads(STRUCT_JSON.read_text(encoding="utf-8"))["rows"]:
            if r["cell"] == "nf" and r["seed"] == 42:
                old[r["ds"]] = {"oracle": r["oracle"], "hi_active": r["hi_active"], "run": r["run"]}
    rows = []
    for c in CELLS:
        for ds in DATASETS:
            cfg = make_cfg(c, ds)
            d = run_dir(cfg)
            if d is not None:
                rows.append(_row(cfg, d))
    info = {"date": time.strftime("%Y-%m-%d %H:%M"), "sd": SD, "old_nf": old, "rows": rows,
            "check": json.loads(CHECK_JSON.read_text(encoding="utf-8")) if CHECK_JSON.exists() else None}
    RESULT_JSON.write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"run {len(rows)}개 수집 → {RESULT_JSON}")
    print("\n[collect] run별 설정 점검")
    for r in rows:
        print(f"  {r['ds']} {r['cell']} ({r['run']})")
        for k, v in r["checks"].items():
            print(f"    [{'PASS' if v else 'FAIL'}] {k}")
    print(f"\n{'데이터셋':<6}{'칸':<4}{'oracle':>9}{'옛 nf':>9}{'Δ':>8}{'2sd':>7}  {'판정':<10}{'열린 HI(충·방)':<14}  점검")
    for r in rows:
        o = old.get(r["ds"], {}).get("oracle")
        dlt = r["oracle"] - o if o is not None else None
        bad = [k for k, v in r["checks"].items() if not v]
        verdict = "-" if dlt is None else ("2sd 넘게 나쁨" if dlt > 2 * SD[r["ds"]] else
                                          "2sd 넘게 좋음" if dlt < -2 * SD[r["ds"]] else "2sd 안")
        print(f"{r['ds']:<6}{r['cell']:<4}{r['oracle']:>9.3f}{(o or float('nan')):>9.3f}"
              f"{(dlt if dlt is not None else float('nan')):>+8.3f}{2 * SD[r['ds']]:>7.3f}  {verdict:<10}"
              f"{'·'.join(map(str, r['hi_active'])):<14}  {'전부 통과' if not bad else 'FAIL ' + ', '.join(bad)}")


# ----------------------------------------------------------------- main ----

def main() -> None:
    args = sys.argv[1:]
    flags = [a for a in args if a.startswith("--")]
    words = [a.lower() for a in args if not a.startswith("--")]
    seeds = [42]
    for f in flags:
        if f.startswith("--seeds="):
            seeds = [int(x) for x in f.split("=", 1)[1].split(",")]
    stages_all = ("verify", "extract", "check", "train", "collect")
    known = {*stages_all, *CELLS, *(d.lower() for d in DATASETS)}
    unknown = [w for w in words if w not in known] + [f for f in flags if f != "--dry" and not f.startswith("--seeds=")]
    assert not unknown, f"알 수 없는 인자 {unknown}: 단계 {stages_all}, 칸 {list(CELLS)}, 데이터셋 mit/hust/tju, --dry, --seeds="
    stages = [s for s in stages_all if s in words] or ["collect"]
    cells = [c for c in CELLS if c in words] or list(CELLS)
    datasets = [d for d in DATASETS if d.lower() in words] or list(DATASETS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    original = PARAMS_PATH.read_text(encoding="utf-8")
    dry = "--dry" in flags
    if ("extract" in stages or "train" in stages) and not dry:
        assert not _pipeline_running(), "다른 run_pipeline.py가 실행 중: 끝난 뒤 시작하세요(parameters.py 충돌)"
        print("[pre] [PASS] 다른 run_pipeline.py 없음")
    if "verify" in stages:
        verify()

    if "extract" in stages:
        try:
            extract(original, datasets, dry)
        finally:
            PARAMS_PATH.write_text(original, encoding="utf-8")
    if "check" in stages:
        check(datasets)
    if "train" in stages:
        exps = build(cells, datasets, seeds)
        for e in exps:   # 실행 전에 패치가 전부 들어맞는지 확인(안 맞으면 여기서 오류)
            patch_train(original, e)
        print(f"[pre] [PASS] parameters.py 패치 {len(exps)}개 전부 적용 가능")
        todo = [e for e in exps if run_dir(e) is None]
        print(f"{len(exps)}개 중 {len(todo)}개 실행 예정, 예상 {sum(MIN_PER_RUN[e['ds']] for e in todo) / 60:.1f}시간")
        for e in exps:
            d = run_dir(e)
            print(f"  {'·' if d else ('-' if _ready(e['ds']) else '!')} {e['ds']:<5} {e['cell']:<3} seed {e['seed']}  {e['tag']}"
                  + (f"  ← {d.name[:9]}" if d else ("" if _ready(e["ds"]) else "  (데이터 없음: extract 먼저)")))
        if not dry and todo:
            assert all(_ready(e["ds"]) for e in todo), "데이터 준비 안 된 데이터셋이 있음: `extract`를 먼저 실행하세요"
            print("[pre] [PASS] 데이터 추출 완료(extracted.json + seg 폴더)")
            todo_ds = [d for d in DATASETS if any(e["ds"] == d for e in todo)]
            assert verify(), "코드 검증 실패: verify.log 확인 후 다시 실행"
            assert check(todo_ds), "새 데이터 점검 실패: check.json 확인 후 다시 실행"
            print(f"[pre] 점검 전부 통과 → 학습 {len(todo)}개 시작")
            try:
                for e in todo:
                    _run(original, e)
            finally:
                PARAMS_PATH.write_text(original, encoding="utf-8")
    if "collect" in stages:
        collect()


if __name__ == "__main__":
    main()
