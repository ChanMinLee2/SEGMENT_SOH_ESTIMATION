"""전체 파이프라인 실행기.

parameters.py의 값을 각 스텝 스크립트에 넘겨 차례로 실행한다. 실험값은 parameters.py에서
바꾸며, 이 스크립트의 CLI는 스텝 범위만 받는다. 한 번만 다르게 돌리려면 해당 스텝 스크립트
(예: 5_train/train.py)를 직접 실행한다.

스텝:
  1 데이터 변환   2 이상 사이클 제거   3 무결성 검사
  4 HI 추출·상관 분석·플롯 (캐시가 있으면 재사용, ACTIVE_FORCE_EXTRACT=True면 재추출)
  5 학습          6 평가

Step 5와 6은 실험 폴더 하나를 공유한다. Step 6만 실행하면 가장 최근 run을 평가한다.

사용:
  python run_pipeline.py                  # 전체 (Step 1부터)
  python run_pipeline.py 2                # Step 2부터
  python run_pipeline.py 5                # 학습 + 평가
  python run_pipeline.py 5 --to-step 5    # 학습만
  python run_pipeline.py 6                # 평가만

변경 이력은 CHANGELOG.md에 있다.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import parameters as P

# Windows에서 stdout이 cp949로 잡히면 특수문자 print가 UnicodeEncodeError를 낸다.
for _stream in (sys.stdout, sys.stderr):
    if getattr(_stream, "encoding", "").lower() not in ("utf-8", "utf8"):
        try:
            _stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

ROOT = Path(__file__).resolve().parent

# 실험 폴더 위치. 폴더 이름은 "{MMDD_HHMM}_p1v2_{tag}_seed{seed}"다.
# 새 run은 P1V2_RUNS_DIR에 쌓이고, LEGACY 쪽은 옛 run 아카이브라서 있을 때만 읽는다.
P1V2_RUNS_DIR = ROOT / "model_lib" / "results" / "p1v2_runs"
LEGACY_P1V2_RUNS_DIR = ROOT / "legacy_results" / "experiments" / "phase1_lab" / "results" / "p1v2_runs"

# (번호, 이름, 스크립트 경로, 기본 추가 인자, --workers 지원 여부)
STEPS = [
    (1, "데이터 변환",             "1_convert/convert_unified.py",    ["--dataset", P.ACTIVE_DATASET], True),
    (2, "이상 사이클 제거",        "2_preprocess/preprocess.py",       [],                   True),
    (3, "무결성 검사",             "3_integrity/check_integrity.py",   [],                   True),
    # Step 4는 추출, 상관 분석, 플롯을 한 프로세스에서 처리한다. CLI 인자를 받지 않는다.
    (4, "HI 상관 분석",            "4_hi_analysis/hi_correlation.py",  [],                   False),
    (5, "SCR Phase 1 학습(v4)",    "5_train/train.py",     [], False),
    (6, "Phase 1 평가",           "6_eval/test.py", [], False),
]
N_STEPS = max(s[0] for s in STEPS)  # 마지막 스텝 번호


# ─────────────────────────────────────────────────────────────────────────────
# 유틸
# ─────────────────────────────────────────────────────────────────────────────

def _fmt_time(sec: float) -> str:
    """초를 "m분 s초" 문자열로 바꾼다."""
    m, s = int(sec) // 60, int(sec) % 60
    return f"{m}분 {s}초" if m else f"{s}초"


def _latest_p1v2_run_dir() -> Path | None:
    """가장 최근에 수정된 run 폴더를 돌려준다. 없으면 None.

    Step 6만 실행할 때의 평가 대상이다. 새 위치와 옛 위치를 모두 찾고,
    config.yaml이 없는 폴더(스윕 기록 폴더, 빈 폴더)는 건너뛴다.
    """
    all_dirs = [
        d for base in (P1V2_RUNS_DIR, LEGACY_P1V2_RUNS_DIR) if base.exists()
        for d in base.iterdir() if d.is_dir() and (d / "config.yaml").exists()
    ]
    if not all_dirs:
        return None
    return max(all_dirs, key=lambda d: d.stat().st_mtime)


def _run_dir_for(run_ts: str, p1_tag: str, seed: int) -> Path:
    """이번 실행의 실험 폴더 경로."""
    return P1V2_RUNS_DIR / f"{run_ts}_p1v2_{p1_tag}_seed{seed}"


# ─────────────────────────────────────────────────────────────────────────────
# 스텝 실행
# ─────────────────────────────────────────────────────────────────────────────

def run_step(
    num: int,
    name: str,
    script: str,
    extra_args: list,
    use_workers: bool,
    workers: int,
    extra_env: dict | None = None,
) -> bool:
    """스텝 스크립트 하나를 하위 프로세스로 실행한다.

    Args:
        extra_args: 스크립트에 넘길 CLI 인자.
        use_workers: True면 --workers를 붙인다.
        extra_env: 하위 프로세스에만 더할 환경변수.

    Returns:
        종료 코드가 0이면 True.
    """
    cmd = [sys.executable, str(ROOT / script)] + extra_args
    if use_workers:
        cmd += ["--workers", str(workers)]

    print(f"\n{'='*60}")
    print(f"  Step {num}  {name}")
    print(f"  $ {' '.join(str(a) for a in cmd)}")
    print(f"{'='*60}")

    env = os.environ.copy()
    # 출력이 파일이나 파이프로 가면 하위 프로세스의 stdout이 cp949가 되어 print가 죽는다.
    env.setdefault("PYTHONIOENCODING", "utf-8")
    if extra_env:
        env.update(extra_env)

    t0 = time.time()
    result = subprocess.run(cmd, cwd=str(ROOT), env=env)
    elapsed = time.time() - t0

    ok = result.returncode == 0
    label = "[OK]" if ok else "[FAIL]"
    print(f"\n  {label} Step {num} {'완료' if ok else '실패'}  "
          f"(exit={result.returncode}, {_fmt_time(elapsed)})")
    return ok


def _ask_continue(num: int) -> bool:
    """스텝이 실패했을 때 계속할지 묻는다. 입력을 받을 수 없으면 중단으로 본다."""
    try:
        ans = input(f"\n  Step {num} 실패. 계속 진행하시겠습니까? [y/N]: ").strip().lower()
    except EOFError:
        ans = "n"
    return ans == "y"


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    """스텝 범위를 정하고, 선택된 스텝을 순서대로 실행한다."""
    # CLI는 스텝 범위만 받는다.
    parser = argparse.ArgumentParser(
        description="LFP SOH 파이프라인 실행기 (데이터 전처리 → Phase 1 통합 학습/평가)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="스텝 목록:\n" + "\n".join(
            f"  {n}  {name}" for n, name, _, _, _ in STEPS
        ),
    )
    parser.add_argument(
        "from_step", nargs="?", type=int, default=P.ACTIVE_FROM_STEP, metavar="FROM_STEP",
        help=f"시작 스텝 번호 (기본: {P.ACTIVE_FROM_STEP}, 범위: 1~{N_STEPS})",
    )
    parser.add_argument(
        "--to-step", type=int, default=None, metavar="TO_STEP",
        help=f"종료 스텝 번호 포함 (미지정 시 끝까지, 범위: 1~{N_STEPS})",
    )
    args = parser.parse_args()

    # 실행 파라미터는 모두 parameters.py에서 읽는다.
    workers = min(P.ACTIVE_WORKERS, os.cpu_count() or 1)
    force_extract = P.ACTIVE_FORCE_EXTRACT
    n_hi = P.ACTIVE_N_HI
    p1_tag = P.ACTIVE_P1_TAG
    axis_config = json.dumps(P.ACTIVE_AXIS_CONFIG)
    lambda_l0_override = P.ACTIVE_LAMBDA_L0_OVERRIDE
    seed = P.ACTIVE_SEED

    to_step = args.to_step if args.to_step is not None else N_STEPS

    if not (1 <= args.from_step <= N_STEPS):
        parser.error(f"from_step 은 1~{N_STEPS} 사이여야 합니다.")
    if not (1 <= to_step <= N_STEPS):
        parser.error(f"--to-step 은 1~{N_STEPS} 사이여야 합니다.")
    if args.from_step > to_step:
        parser.error("from_step 이 to_step 보다 클 수 없습니다.")

    selected = [s for s in STEPS if args.from_step <= s[0] <= to_step]

    # Step 5와 6이 공유하는 실험 폴더. seed가 None이면 train.py와 같은 기본값을 쓴다.
    _seed = seed if seed is not None else P.FIXED_DEFAULT_SEED
    run_ts = datetime.now().strftime("%m%d_%H%M")
    run_dir = _run_dir_for(run_ts, p1_tag, _seed)
    # 폴더는 학습이 있을 때만 만든다. Step 6만 돌릴 때 빈 폴더가 "가장 최근 run"으로
    # 골라지면 안 되기 때문이다.
    if any(s[0] == 5 for s in selected):
        run_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "="*60)
    print("  LFP SOH Prediction — 전체 파이프라인")
    print("="*60)
    print(f"  스텝 범위   : {args.from_step} → {to_step}")
    print(f"  병렬 워커   : {workers}  (데이터 스텝 전용)")
    if any(s[0] == 5 for s in selected):
        print(f"  실험 폴더   : {run_dir}")
    if any(s[0] == 5 for s in selected):
        print(f"  Phase1 설정 : parameters.py: P1_MODEL_CONFIG  (Step 5, train.py)")
        print(f"  Phase1 tag  : {p1_tag}")
        print(f"  n-hi        : {n_hi}")
        if lambda_l0_override is not None:
            print(f"  lambda-l0   : {lambda_l0_override} (고정)")
    if axis_config:
        print(f"  axis-config : {axis_config}")
    if force_extract:
        print(f"  force-extract: True  (Step4 캐시 무시)")
    print(f"  실행 스텝   :")
    for n, name, _, _, _ in selected:
        print(f"    Step {n}  {name}")
    print("="*60)

    total_t0 = time.time()
    failed: list[int] = []

    # Step 6이 평가할 run. 이번 실행에 학습이 있으면 그 폴더다.
    # 학습이 없고 그 폴더에 체크포인트도 없으면 None이고, Step 6에서 가장 최근 run을 찾는다.
    p1_run_dir: Path | None = run_dir if any(s[0] == 5 for s in selected) else None
    if p1_run_dir is None and (run_dir / "checkpoints").exists():
        p1_run_dir = run_dir
    run_src: str | None = None

    for num, name, script, extra, use_workers in selected:
        step_extra = list(extra)

        # Step 5: 실험 폴더만 넘긴다. 나머지 설정은 train.py가 parameters.py에서 읽는다.
        if num == 5:
            step_extra += ["--output-dir", str(run_dir)]

            if n_hi != 66:
                print(f"\n  [안내] SOH_EXCLUDE_STAT_LEAK/SOH_EXCLUDE_DQDV_LEAK을 Step 5~6 "
                      f"하위 프로세스 환경에 명시 주입합니다(N_HI={n_hi}).")
            else:
                print(f"\n  [안내] N_HI=66(전부 포함) — SOH_EXCLUDE_STAT_LEAK=0/"
                      "SOH_EXCLUDE_DQDV_LEAK=0을 하위 프로세스 환경에 명시 주입합니다.")

        # Step 6: 평가할 run 폴더만 넘긴다.
        if num == 6:
            run_src = str(p1_run_dir) if p1_run_dir else None
            if run_src is None:
                latest = _latest_p1v2_run_dir()
                run_src = str(latest) if latest else None
            if run_src:
                step_extra += ["--run-dir", run_src]
                print(f"\n  → run-dir (평가 대상): {run_src}")
            else:
                print("\n  [경고] Phase 1 run 디렉터리를 찾을 수 없습니다. "
                      "--run-dir을 직접 지정하려면 6_eval/test.py를 따로 실행하세요.")

        # 학습과 평가는 같은 N_HI를 써야 한다. N_HI는 환경변수 두 개로 정해지는데,
        # 하위 프로세스가 호출 셸의 값을 물려받으므로 매번 두 값을 명시해서 넘긴다.
        _extra_env = None
        if num in (5, 6):
            _exclude_stat_leak, _exclude_dqdv_leak = P.N_HI_TO_ENV[n_hi]
            _extra_env = {
                "SOH_EXCLUDE_STAT_LEAK": _exclude_stat_leak,
                "SOH_EXCLUDE_DQDV_LEAK": _exclude_dqdv_leak,
            }
        ok = run_step(num, name, script, step_extra, use_workers, workers,
                       extra_env=_extra_env)

        if num == 5:
            if ok:
                print(f"  → Phase 1 run dir: {p1_run_dir}")
            else:
                print(f"  [경고] Step 5 실패 — run dir({p1_run_dir})에 체크포인트가 없을 수 있습니다.")

        if not ok:
            failed.append(num)
            if not _ask_continue(num):
                print("  파이프라인 중단.")
                sys.exit(1)

        # Step 6 뒤에 HI 선택 매트릭스 그림을 만든다. 실패해도 파이프라인은 계속한다.
        if num == 6 and ok and run_src:
            plot_script = ROOT / "6_eval" / "plot_hi_selection_split.py"
            print(f"\n  → HI 선택 매트릭스 플랏 생성: {run_src}")
            subprocess.run(
                [sys.executable, str(plot_script), "--run-dir", str(run_src)],
                cwd=str(ROOT),
            )

    total_elapsed = time.time() - total_t0
    print(f"\n{'='*60}")
    if failed:
        print(f"  완료 (실패 스텝: {failed})  총 {_fmt_time(total_elapsed)}")
    else:
        print(f"  전체 완료  총 {_fmt_time(total_elapsed)}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
