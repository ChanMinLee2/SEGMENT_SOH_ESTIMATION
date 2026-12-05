"""checks/_lib.py — 제거 작업 검증(check_removal.py) 공용 도구.

- 실제 parameters.py는 건드리지 않는다. 복사본 끝에 덮어쓰기 줄을 붙여 checks/_work/<stage>/params/에
  쓰고, 하위 프로세스 PYTHONPATH 맨 앞에 그 폴더를 넣는다(editable install의 finder는 sys.meta_path
  끝에 붙으므로 PYTHONPATH가 이긴다).
- CPU 스레드 수를 고정해(OMP/MKL 4) 같은 코드면 같은 비트가 나오게 한다.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECKS = ROOT / "checks"
GOLDEN = CHECKS / "_golden"
WORK = CHECKS / "_work"
PY = sys.executable

# 단계 0 run 6개(2026-12-04, 옛 프로젝트 결과 폴더 — 읽기 전용 기준)
STAGE0_BASE = ROOT.parent / "SOH_ESTIMATION" / "model_lib" / "results" / "p1v2_runs"
STAGE0_RUNS = [
    "1204_0546_p1v2_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_mit_seed42",
    "1204_0626_p1v2_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_hust_seed42",
    "1204_0742_p1v2_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_tju_seed42",
    "1204_0802_p1v2_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_mit_seed42",
    "1204_0842_p1v2_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_hust_seed42",
    "1204_1000_p1v2_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_tju_seed42",
]
TJU_RUN = STAGE0_RUNS[2]
CHECK_TAG = "zzcheck"

STAGES = ["R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7"]


def stage_idx(stage: str) -> int:
    return STAGES.index(stage)


def base_env(extra_pythonpath: Path | None = None) -> dict:
    env = dict(os.environ)
    env.update({
        "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1",
        "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
        "SOH_EXCLUDE_STAT_LEAK": "1", "SOH_EXCLUDE_DQDV_LEAK": "1",   # N_HI 63 (단계 0 run과 같음)
        "CUDA_VISIBLE_DEVICES": "",                                     # GPU 금지(CPU 비트 재현)
    })
    if extra_pythonpath is not None:
        env["PYTHONPATH"] = str(extra_pythonpath) + os.pathsep + env.get("PYTHONPATH", "")
    return env


def tju_data_dirs() -> tuple[str, str]:
    import yaml
    cfg = yaml.safe_load((STAGE0_BASE / TJU_RUN / "config.yaml").read_text(encoding="utf-8"))
    return cfg["data"]["data_dir"], cfg["data"]["seg_data_dir"]


def write_check_params(dst_dir: Path, *, epochs: int = 14) -> Path:
    """실제 parameters.py 복사본 + 덮어쓰기(TJU, CPU, 작은 학습). 단계와 무관하게 같은 설정이 나오도록
    존재 여부와 상관없이 쓸 수 있는 대입문만 덧붙인다."""
    data_dir, seg_dir = tju_data_dirs()
    src = (ROOT / "parameters.py").read_text(encoding="utf-8")
    over = f'''

# ===== checks/_lib.py 덮어쓰기(검증 전용, 실제 parameters.py는 그대로) =====
FIXED_DEVICE = "cpu"
ACTIVE_P1_TAG = "{CHECK_TAG}"
ACTIVE_SEED = 42
ACTIVE_SPLIT_SEED = 42
ACTIVE_LAMBDA_L0_OVERRIDE = 3e-3
ACTIVE_MAX_EPOCHS = {epochs}
ACTIVE_PATIENCE = None
ACTIVE_BATCH_SIZE = None
ACTIVE_N_HI = 63
ACTIVE_REP_CELLS = None
ACTIVE_CKPT_SELECT_RULE = "tiebreak"
ACTIVE_REG_LOSS = "mse"
ACTIVE_SOH_BIN_WEIGHT_EDGES = None
ACTIVE_HI_COST_WEIGHTED_L0 = False
ACTIVE_WARMSTART_BRANCH_EPOCH = None
FIXED_L0_NORM_CONSTANT = None
FIXED_L0_WARMUP_EPOCHS_OVERRIDE = 2
FIXED_TRAIN_CYCLE_FRAC = 0.25
FIXED_TEST_CHECKPOINT_OVERRIDE = None
FIXED_CANONICAL_DATASETS = ["TJU"]
ACTIVE_DATA_DIR = "{data_dir}"
ACTIVE_SEG_DATA_DIR = "{seg_dir}"
P1_MODEL_CONFIG["data"]["datasets"] = ["TJU"]
P1_MODEL_CONFIG["data"]["io_workers"] = 4
P1_MODEL_CONFIG["loss"]["lambda_l0_ramp_epochs"] = 3
P1_MODEL_CONFIG["training"]["lr"] = 0.03          # 14에폭 안에 게이트 일부가 닫히도록(열린 HI 39·42개)
P1_MODEL_CONFIG["training"]["warmup_epochs"] = 1
P1_MODEL_CONFIG["model"]["regression_model"] = "transformer"
P1_MODEL_CONFIG["model"]["soc_ref_to_regression"] = False
'''
    dst_dir.mkdir(parents=True, exist_ok=True)
    out = dst_dir / "parameters.py"
    out.write_text(src + over, encoding="utf-8")
    return dst_dir


def run(cmd: list, env: dict, log: Path, cwd: Path = ROOT, timeout: int = 3600) -> tuple[int, float]:
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        fh.write("$ " + " ".join(str(c) for c in cmd) + "\n")
        fh.flush()
        p = subprocess.run([str(c) for c in cmd], cwd=str(cwd), env=env, stdout=fh, stderr=subprocess.STDOUT,
                           stdin=subprocess.DEVNULL, timeout=timeout)
    return p.returncode, time.time() - t0


def run_pipeline(params_dir: Path, args: list, log: Path, timeout: int = 3600) -> tuple[int, float]:
    """run_pipeline.py를 주입 parameters로 실행. 스크립트로 직접 돌리면 sys.path[0]=ROOT라 실제
    parameters.py가 먼저 잡히므로, cwd=params_dir에서 -c + runpy로 띄워 sys.path[0]=''(=params_dir)가
    되게 한다. run_pipeline이 띄우는 스텝 하위 프로세스는 PYTHONPATH로 같은 parameters를 본다."""
    script = ROOT / "run_pipeline.py"
    code = (f"import runpy, sys; sys.argv = [{str(script)!r}] + {[str(a) for a in args]!r}; "
            f"runpy.run_path({str(script)!r}, run_name='__main__')")
    return run([PY, "-c", code], base_env(params_dir), log, cwd=params_dir, timeout=timeout)


def tail(log: Path, n: int = 15) -> str:
    try:
        return "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except OSError:
        return "(로그 없음)"


def copy_run_for_eval(src: Path, dst: Path) -> Path:
    """test.py가 읽는 최소 파일만 복사(체크포인트·설정·요약·spec·게이트 json). 결과물(figures/metrics/
    predictions)은 복사하지 않는다 — 새로 만들어지는 걸 본다."""
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "checkpoints").mkdir(parents=True)
    (dst / "gates").mkdir()
    shutil.copy2(src / "checkpoints" / "best_by_saturation.pt", dst / "checkpoints")
    for f in ("config.yaml", "p1v2_summary.json", "scenario_spec.json"):
        shutil.copy2(src / f, dst / f)
    for f in ("regression_HIs.json", "regression_effective_HIs.json"):
        shutil.copy2(src / "gates" / f, dst / "gates" / f)
    return dst


def list_files(d: Path) -> list[str]:
    return sorted(str(p.relative_to(d)).replace("\\", "/") for p in d.rglob("*") if p.is_file())


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ── 코드 지문(ledger용) ─────────────────────────────────────────────────────
_FP_EXCLUDE_DIRS = {"checks", "docs", ".git", "_0_data_raw", "_1_data_unified", "__pycache__", "results",
                    "legacy_results", ".claude"}


def code_fingerprint() -> tuple[str, int]:
    """파이프라인 소스(.py) 전체의 sha256 — 검증 통과 기록과 커밋 직전 코드가 같은지 확인용."""
    h = hashlib.sha256()
    files = []
    for p in sorted(ROOT.rglob("*.py")):
        rel = p.relative_to(ROOT)
        if any(part in _FP_EXCLUDE_DIRS for part in rel.parts):
            continue
        files.append(rel)
        h.update(str(rel).replace("\\", "/").encode())
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest(), len(files)


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), capture_output=True,
                              text=True).stdout.strip()
    except OSError:
        return "?"


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def dump_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
