"""checks/check_removal.py — 분류기·커널·시너지·상호작용 제거 단계 게이트(docs/REMOVAL_PLAN.md §3).

사용
  python checks/check_removal.py --stage R0 --capture   # 수정 전 코드로 기준값 저장 + 재현성 확인
  python checks/check_removal.py --stage R1             # R1 변경 검증(앞 단계 항목 누적)
  python checks/check_removal.py --confirm R1           # 커밋 직전: 지금 코드가 R1 통과 기록과 같은지

원리: noscen(방향 게이트 2개) 설정에서는 제거 대상 모듈이 하나도 만들어지지 않으므로, 제거 전후의
모델 파라미터·순전파·그래디언트·학습 궤적·예측값이 비트 단위로 같아야 한다. 모든 비교는 실제 진입점
(train.py·test.py·run_pipeline.py)을 하위 프로세스로 돌린 산출물로 한다(CPU, 스레드 4 고정).

묶음
  S 정적   : 컴파일, 단계별 금지 토큰, 삭제 파일·parameters 키 부재, STEPS 목록, import 경로
  U 단위   : 합성 배치 순전파·손실·그래디언트·L0 수기 계산·옛 설정 거부
  C 체크포인트: 단계 0 run 6개 CPU 재평가 — 행별 예측 = 기준(비트), RMSE = 저장된 GPU 값, effective HI
  T 학습   : 작은 결정적 학습(TJU, 14에폭, 게이트 일부 닫힘) 로그·state_dict·게이트·요약·평가 = 기준
  E 파이프라인: run_pipeline 종료코드, 산출물 있음/없음, 남은 Step 5~7 실행
  D 하류   : run_noscen_sweep 패치·수집(R5부터)
  X 추출   : Step 4 세그멘터·HI 추출 재실행 = 기준(R7부터, checks/probe_extract.py)
  H 무결성 : 실제 parameters.py 불변, 임시 run 폴더 정리
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import io
import json
import py_compile
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lib as L  # noqa: E402

# ═══════════════════════════════════════════════════════════════════════════
# 단계 정의(누적 적용)
# ═══════════════════════════════════════════════════════════════════════════
LEGACY_MODULE = "model_lib/utils/legacy_config.py"   # 옛 키 이름을 알아도 되는 유일한 파일
LEGACY_TAG_MODULE = "common/scenario/path_tag.py"     # 옛 축 설정의 폴더 태그를 만드는 파일(R7)

STAGE_SPEC: dict[str, dict] = {
    "R1": dict(
        title="분류기",
        tokens=["probe_mlp", "lambda_scen", "level_logits", "set_classifier", "_classifier", "probe_gate",
                "with_probe", "probe_redundancy", "probe_kernel", "_predict_routed", "val_cls_acc", "tr_ce",
                "direction_gate_only", "drop_probe", "probe_union", "l0_separate", "d_probe", "probe_m",
                "classification_HIs", "_fixed_probe", "get_probe_x", "probe_x", "probe_z", "lambda_l0_auto",
                "classification_metrics", "confusion", "hi_selection_classifier", "charge_m", "discharge_m"],
        removed_paths=["9_eval/check_noscen_stage0.py", "9_eval/scenario_gate_diag.py",
                       "9_eval/scenario_gate_swap.py", "9_eval/scenario_hi_relevance.py",
                       "9_eval/scenario_attribution.py", "9_eval/noscen_zone_importance.py",
                       "9_eval/check_dcsh_logic.py", "9_eval/plot_hi_selection_matrix.py",
                       "9_eval/plot_hi_usage_matrix.py", "model_lib/tools", "run_struct_sweep.py"],
        param_keys=["FIXED_CHARGE_PROBE_M", "FIXED_DISCHARGE_PROBE_M", "ACTIVE_USE_PROBE_KERNEL"],
        cfg_keys=["classifier", "model.d_probe", "model.direction_gate_only", "model.drop_probe_from_regression",
                  "model.probe_union_into_scen", "loss.lambda_scen", "loss.lambda_l0_auto"],
        log_cols=["lambda_scen", "tr_ce", "val_cls_acc"],
        summary_keys=[],
        files_gone=["gates/hi_selection_classifier.png"],
        metrics_gone=["test.oracle.classification"],
        split_json_gone=["classifier", "classifier_excluded"],
    ),
    "R2": dict(
        title="커널 + 결합 다중공선성",
        tokens=["x_kernel", "kernel_hi", "combined_redundancy", "redundancy_mask", "scen_kernel_gates",
                "n_kernel_hi", "kernel_embed", "_apply_kernel_features", "kernel_l0_scale", "kernel_scope",
                "KERNEL_", "_KernelAugmentedDataset", "kernel_features_pkl", "kernel.py", "7_kernel",
                "removed_raw_idx", "_resolve_kernel_paths", "kernel_z", "EVAL_ROUTED"],
        removed_paths=["7_kernel"],
        param_keys=["ACTIVE_KERNEL_FEATURES_PKL", "ACTIVE_COMBINED_REDUNDANCY_JSON", "FIXED_KERNEL_L0_SCALE",
                    "FIXED_KERNEL_SCOPE", "FIXED_KERNEL_SYNERGY_GROUPS_JSON", "FIXED_KERNEL_ALPHA",
                    "FIXED_KERNEL_GAMMA", "FIXED_KERNEL_N_COMPONENTS", "FIXED_KERNEL_MAX_FEATURES",
                    "FIXED_MIN_RAW_PARTIAL_CORR", "FIXED_COMBINED_REDUNDANCY_THRESHOLD", "FIXED_KERNEL_TAG",
                    "FIXED_LEGACY_V4_KERNEL_FEATURES_PKL", "FIXED_EVAL_ROUTED_KERNEL"],
        cfg_keys=[],
        log_cols=[],
        summary_keys=["kernel_features_pkl", "combined_redundancy_json", "kernel_l0_scale", "kernel_scope"],
        files_gone=[],
        metrics_gone=[],
        split_json_gone=["mask_applied", "mask_label"],
    ),
    "R3": dict(
        title="시너지 + 시너지 다중공선성",
        tokens=["synergy", "GroupedHardConcreteGate", "scen_group_ids", "group_index", "group_gate_prob",
                "6_synergy", "MAX_GROUP_SIZE", "PARTIAL_CORR", "PREFILTER", "SHUFFLE_SEED"],
        removed_paths=["6_synergy"],
        param_keys=["ACTIVE_MAX_GROUP_SIZE", "ACTIVE_SYNERGY_REDUNDANCY_THRESHOLD", "FIXED_MIN_PARTIAL_CORR",
                    "FIXED_PREFILTER_TOP_M", "FIXED_SHUFFLE_SEED", "FIXED_SYNERGY_TAG",
                    "FIXED_SYNERGY_SHUFFLE_FROM", "FIXED_SYNERGY_PLOT_MIN_EDGE_CORR"],
        cfg_keys=[],
        log_cols=[],
        summary_keys=["synergy_groups_json"],
        files_gone=[],
        metrics_gone=[],
        split_json_gone=[],
    ),
    "R4": dict(
        title="상호작용(공유 게이트)",
        tokens=["interaction", "shared_gate", "shared_hi_mask", "_shared_idx", "_specific_idx", "5_interaction",
                "LEGACY_V4", "shared_hi"],
        removed_paths=["5_interaction"],
        param_keys=["ACTIVE_INTERACTION_JSON", "FIXED_INTERACTION_TAG", "FIXED_INTERACTION_MIN_SEGS_PER_CELL",
                    "FIXED_INTERACTION_MIN_EFFECT_SIZE", "FIXED_INTERACTION_SHUFFLE_FROM",
                    "FIXED_LEGACY_V4_INTERACTION_JSON"],
        cfg_keys=[],
        log_cols=[],
        summary_keys=["interaction_json"],
        files_gone=[],
        metrics_gone=[],
        split_json_gone=["shared_hi"],
    ),
    "R5": dict(title="정리(설정 기본값·스윕 스크립트·오래된 버그·문서)", tokens=["%masks"], removed_paths=[],
               param_keys=[], cfg_keys=[], log_cols=[], summary_keys=[], files_gone=[], metrics_gone=[],
               split_json_gone=[]),
    "R6": dict(title="폴더 번호 재정렬(8_train→5_train, 9_eval→6_eval)", tokens=["8_train", "9_eval"],
               removed_paths=["8_train", "9_eval"], param_keys=[], cfg_keys=[], log_cols=[], summary_keys=[],
               files_gone=[], metrics_gone=[], split_json_gone=[]),
    "R7": dict(
        title="세그멘터 정리 + 모델 잔재(웜스타트·시나리오별 헤드 투영)",
        tokens=["QFracWide", "q_frac_wide import", "spec_from_qfrac", "QFracSegmenter", "common.scenario.qfrac",
                "_random_seg", "sample_random_windows", "_zone_bounds", "_zone_of_segment", "_ZONES",
                "_COLLAPSE_TO_MID_NMID", "_full_range_tiling", "_track_zone_coverage", "_tile_zone",
                "_merge_below_min_pts", "_n2_rng", "_n2_range", "_noise_frac_sine", "n_attempted",
                "candidate_n_points", "_merge_coverage", "_save_coverage_stats", "_qfw_tag", "_rand_suffix",
                "seg_diagnose", "n_gate_groups", "branch_scen_gates", "_gate_group", "WARMSTART", "warmstart",
                "scen_head_embed", "scen_embeds", "n_scen_embed", "FIXED_CANONICAL_DATA_DIR",
                "FIXED_CANONICAL_SEG_DATA_DIR"],
        removed_paths=["common/scenario/q_frac_wide.py", "common/scenario/qfrac.py", "common/scenario/_random_seg.py",
                       "common/scenario/_curves.py", "4_hi_analysis/tools/seg_diagnose.py"],
        param_keys=["ACTIVE_WARMSTART_BRANCH_EPOCH", "FIXED_CANONICAL_DATA_DIR", "FIXED_CANONICAL_SEG_DATA_DIR"],
        cfg_keys=[],
        log_cols=[],
        summary_keys=["warmstart_branch_epoch"],
        files_gone=[],
        metrics_gone=[],
        split_json_gone=[],
    ),
    "R8": dict(
        title="안 쓰이는 로직 정리(CNN 입력·고정 마스크·분류 라벨·안 읽히는 설정)",
        tokens=["with_raw_cnn", "_D_CNN", "cnn_embed", "\"x_raw\"", "self.x_raw", "include_raw", "_build_raw_tensor",
                "_stack_raw_col", "RAW_N", "RAW_CH", "_fixed_scen", "_scen_masks_buf", "get_selected_scen_his",
                "active_indices", "dataset_id", "level_true", "_id_to_lvl", "drop_last", "strip_legacy",
                "_TOP_KEYS", "_make_seg_prefix", "direction_class_to_scenario", "N_HI_CHOICES",
                "DATA_2_CLEAN_ROOT", "DATA_4_HI_ROOT_STR", "skip_shape", "SKIP_SHAPE", "clean_noshape",
                "_SEG_SCEN", "HI_GROUP_TAG", "common.split", "test_ratio", "min_cycles_per_cell", "io_workers",
                "rep_cells_per_dataset"],
        removed_paths=["common/split.py"],
        param_keys=["N_HI_CHOICES", "FIXED_SKIP_SHAPE"],
        cfg_keys=["data.test_ratio", "data.min_cycles_per_cell", "data.io_workers", "evaluation"],
        log_cols=[],
        summary_keys=[],
        files_gone=[],
        metrics_gone=["test.oracle.breakdown.level_all"],
        split_json_gone=[],
    ),
    "R9": dict(
        title="꺼진 실험 토글·망가진 도구 정리(HL-Gauss·SOH 구간 가중·legacy 체크포인트 규칙·q_ref 입력·"
              "제곱/코사인 λ 일정·비용 가중 L0, routing_table, 독립 도구 5개)",
        tokens=["hl_gauss", "hl_edges", "hl_centers", "hl_n_bins", "hl_sigma", "hl_loss_scale",
                "_set_hl_gauss_cfg", "_hl_gauss_ce", "soh_bin", "SOH_BIN", "ckpt_select_rule",
                "CKPT_SELECT_RULE", "soc_ref", "SOC_REF", "transform_q_ref", "q_ref_mean_",
                "exp_ramp", "cyclic", "lambda_l0_cycle", "hi_cost_weighted", "HI_COST_WEIGHTED",
                "cost_vec", "get_hi_cost_vector", "CATEGORY_COSTS", "REG_LOSS", "HL_LOSS_SCALE",
                "FIXED_HL_", "routing_table", "routing_dir", "_build_hi_groups", "_HI_META",
                "CHG_SEGS", "DIS_SEGS", "ALL_SEGS", "profile_hi_timing", "seg_corr_analysis",
                "redundancy_gate_resolution", "e2_ir_partial", "rev_check"],
        removed_paths=["4_hi_analysis/e2_ir_partial.py", "4_hi_analysis/tools/profile_hi_timing.py",
                       "4_hi_analysis/tools/redundancy_gate_resolution.py",
                       "4_hi_analysis/tools/seg_corr_analysis.py", "3_integrity/rev_check"],
        param_keys=["ACTIVE_CKPT_SELECT_RULE", "ACTIVE_SOH_BIN_WEIGHT_EDGES", "FIXED_SOH_BIN_WEIGHT_POWER",
                    "ACTIVE_REG_LOSS", "ACTIVE_HL_LOSS_SCALE", "FIXED_HL_BIN_WIDTH", "FIXED_HL_SIGMA_RATIO",
                    "FIXED_HL_RANGE_MARGIN", "ACTIVE_HI_COST_WEIGHTED_L0", "ACTIVE_SOC_REF_TO_REGRESSION"],
        cfg_keys=["model.soc_ref_to_regression"],
        log_cols=[],
        summary_keys=["hi_cost_weighted_l0", "soh_bin_edges", "soh_bin_power", "reg_loss", "ckpt_select_rule"],
        files_gone=["routing/routing_table.csv"],
        metrics_gone=[],
        split_json_gone=[],
        variants_gone=["mlp_socref", "transformer_hl", "transformer_lossopts"],
    ),
    "R10": dict(
        title="쓰이지 않는 코드 삭제(저장만 하는 속성·인자, 안 쓰는 import·상수·함수, 없는 legacy_results 경로, "
              "도달하지 않는 축 분기)",
        tokens=["LEGACY_P1V2_RUNS_DIR", "legacy_results", "total_epochs", "_PROJECT_ROOT", "_MORPH_NAMES",
                "hi_names"],
        removed_paths=[], param_keys=[], cfg_keys=[], log_cols=[], summary_keys=[], files_gone=[],
        metrics_gone=[], split_json_gone=[],
    ),
    "R11": dict(
        title="옛 이름과 문구 정리(Phase 1·p1v2 로그 접두사, 옛 존 이름, 시나리오 표기, SOH인데 cap_*_raw인 키, "
              "밑줄 함수 이름, scr_trainer 파일 이름, 문자열의 날짜·단계 표기)",
        tokens=["Phase 1", "[p1v2]", "[test_p1]", "dis_hi", "chg_lo", "cap_pred_raw", "cap_true_raw",
                "preds_norm", "trues_norm", "scr_trainer", "_plot_loss_curves", "_plot_gate_probs",
                "_plot_scatter", "_save_scen_masks_to_json", "_save_effective_regression_his"],
        removed_paths=["model_lib/training/scr_trainer.py"],
        param_keys=[], cfg_keys=[], log_cols=[], summary_keys=[], files_gone=[], metrics_gone=[],
        split_json_gone=[],
    ),
    "R12": dict(
        title="논문 용어에 맞춘 이름(게이트·회귀기·SOH): SCR·cap_heads·P1 계열 식별자와 모듈 이름",
        tokens=["SCRModel", "SCRLoss", "SCREvaluator", "scr_model", "scr_loss", "scr_evaluator", "cap_heads",
                "build_cap_head", "\"cap_pred\"", "P1_MODEL_CONFIG", "ACTIVE_P1_TAG", "_latest_p1v2_run_dir",
                "Phase1", "[p1v2:"],
        removed_paths=["model_lib/models/scr_model.py", "model_lib/models/cap_heads.py",
                       "model_lib/training/scr_loss.py", "model_lib/evaluation/scr_evaluator.py"],
        param_keys=["P1_MODEL_CONFIG", "ACTIVE_P1_TAG"], cfg_keys=[], log_cols=[], summary_keys=[], files_gone=[],
        metrics_gone=[], split_json_gone=[],
    ),
}

STEPS_EXPECTED = {
    "R0": [1, 2, 3, 4, 5, 6, 7, 8, 9], "R1": [1, 2, 3, 4, 5, 6, 7, 8, 9], "R2": [1, 2, 3, 4, 5, 6, 8, 9],
    "R3": [1, 2, 3, 4, 5, 8, 9], "R4": [1, 2, 3, 4, 8, 9], "R5": [1, 2, 3, 4, 8, 9], "R6": [1, 2, 3, 4, 5, 6],
    "R7": [1, 2, 3, 4, 5, 6], "R8": [1, 2, 3, 4, 5, 6], "R9": [1, 2, 3, 4, 5, 6], "R10": [1, 2, 3, 4, 5, 6],
    "R11": [1, 2, 3, 4, 5, 6], "R12": [1, 2, 3, 4, 5, 6],
}


def cum(stage: str, field: str) -> list:
    out = []
    for s in L.STAGES[1: L.stage_idx(stage) + 1]:
        out += STAGE_SPEC[s].get(field, [])
    return out


def train_dir(stage: str) -> str:
    return "5_train" if L.stage_idx(stage) >= 6 else "8_train"


def eval_dir(stage: str) -> str:
    return "6_eval" if L.stage_idx(stage) >= 6 else "9_eval"


def train_step(stage: str) -> int:
    return 5 if L.stage_idx(stage) >= 6 else 8


def scan_files(stage: str, token_stage: str | None = None) -> list[Path]:
    """금지 토큰 검사 대상 — 남는 파이프라인 코드. 5~7 스텝 폴더는 통째로 지워지므로 제외.
    token_stage가 R7 이상이면(세그멘터 정리 토큰) common/·Step 4 진입 코드·3_integrity 스크립트도 본다
    (앞 단계 토큰은 앞 단계 범위 그대로 — 이 폴더들의 옛 주석까지 새로 걸지 않도록)."""
    k = L.stage_idx(stage)
    files = [L.ROOT / "parameters.py", L.ROOT / "run_pipeline.py"]
    if k >= 5:
        files.append(L.ROOT / "run_noscen_sweep.py")
    dirs = ["model_lib", train_dir(stage), eval_dir(stage)]
    if token_stage is not None and L.stage_idx(token_stage) >= 7:
        dirs.append("common")
        files += [L.ROOT / "4_hi_analysis" / "logics.py", L.ROOT / "4_hi_analysis" / "hi_correlation.py",
                  L.ROOT / "3_integrity" / "test_qfref_hold.py", L.ROOT / "3_integrity" / "plot_qfref_noise_offset.py",
                  L.ROOT / "data_directories.py"]
    if token_stage is not None and L.stage_idx(token_stage) >= 8:
        files += [L.ROOT / "2_preprocess" / "preprocess.py", L.ROOT / "4_hi_analysis" / "constants.py"]
    if token_stage is not None and L.stage_idx(token_stage) >= 9:
        files += [L.ROOT / "4_hi_analysis" / "plot.py"]
        dirs.append("3_integrity")
    if token_stage is not None and L.stage_idx(token_stage) >= 10:
        files += [L.ROOT / "4_hi_analysis" / "tools" / "hi_compute.py", L.ROOT / "1_convert" / "convert_unified.py"]
    for d in dirs:
        base = L.ROOT / d
        if base.exists():
            files += [p for p in base.rglob("*.py") if "__pycache__" not in p.parts and "results" not in p.parts]
    return [f for f in files if f.exists()]


# ═══════════════════════════════════════════════════════════════════════════
# 결과 수집
# ═══════════════════════════════════════════════════════════════════════════
class Results:
    def __init__(self):
        self.items: list[dict] = []
        self.timing: dict[str, float] = {}

    def add(self, cid: str, name: str, ok: bool, detail: str = "", info: bool = False):
        self.items.append({"id": cid, "group": cid[0], "name": name, "ok": bool(ok), "detail": detail,
                           "info": info})
        tag = "INFO" if info else ("PASS" if ok else "FAIL")
        print(f"  [{tag}] {cid} {name}" + (f" — {detail}" if detail else ""), flush=True)

    @property
    def n_fail(self) -> int:
        return sum(1 for i in self.items if not i["ok"] and not i["info"])

    def summary(self) -> dict:
        groups = {}
        for i in self.items:
            if i["info"]:
                continue
            g = groups.setdefault(i["group"], [0, 0])
            g[0] += int(i["ok"])
            g[1] += 1
        return groups


# ═══════════════════════════════════════════════════════════════════════════
# S 정적
# ═══════════════════════════════════════════════════════════════════════════
def _strip_strings_ok(line: str) -> str:
    return line


def group_S(stage: str, R: Results) -> None:
    print("\n[S] 정적 검사", flush=True)
    # S1 컴파일
    targets = [p for p in L.ROOT.rglob("*.py")
               if not any(x in p.parts for x in ("__pycache__", "results", "legacy_results", ".git", "_work"))]
    bad = []
    for p in targets:
        try:
            py_compile.compile(str(p), doraise=True, cfile=str(L.WORK / "_pyc" / (p.stem + ".pyc")))
        except py_compile.PyCompileError as e:
            bad.append(f"{p.relative_to(L.ROOT)}: {e.msg.splitlines()[-1] if e.msg else e}")
    R.add("S1", f"파이썬 파일 {len(targets)}개 컴파일", not bad, "; ".join(bad[:5]))

    # S2 금지 토큰(토큰을 정한 단계별로 검사 범위가 다름 — scan_files 참고)
    tokens = cum(stage, "tokens")
    if tokens:
        hits, scanned = [], set()
        for ts in L.STAGES[1: L.stage_idx(stage) + 1]:
            for f in scan_files(stage, ts):
                rel = str(f.relative_to(L.ROOT)).replace("\\", "/")
                scanned.add(rel)
                if rel in (LEGACY_MODULE, LEGACY_TAG_MODULE):
                    continue
                for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                    for t in STAGE_SPEC[ts]["tokens"]:
                        if t in line:
                            hits.append(f"{rel}:{n} '{t}'")
        R.add("S2", f"금지 토큰 {len(tokens)}종이 남은 코드에 없음", not hits,
              f"{len(hits)}건: " + "; ".join(hits[:8]) if hits else f"검사 파일 {len(scanned)}개")
    else:
        R.add("S2", "금지 토큰(해당 단계 없음)", True, info=True)

    # S3 삭제 파일/폴더 부재
    paths = cum(stage, "removed_paths")
    left = [p for p in paths if (L.ROOT / p).exists()]
    R.add("S3", f"삭제 대상 {len(paths)}개 부재", not left, ", ".join(left)) if paths else None

    # S4 parameters 키 부재(최상위 이름 + MODEL_CONFIG 중첩 키)
    keys = cum(stage, "param_keys")
    cfg_keys = cum(stage, "cfg_keys")
    if keys or cfg_keys:
        code = ("import json, parameters as P; "
                "print(json.dumps({'names': [k for k in dir(P) if k.isupper() or k.startswith(('ACTIVE_','FIXED_'))],"
                " 'cfg': P.MODEL_CONFIG, 'file': P.__file__}, default=str))")
        out = subprocess.run([L.PY, "-c", code], cwd=str(L.ROOT), capture_output=True, text=True, encoding="utf-8",
                             env=L.base_env())
        try:
            info = json.loads(out.stdout)
            left_k = [k for k in keys if k in info["names"]]
            flat = _flatten(info["cfg"])
            left_c = [k for k in cfg_keys if any(f == k or f.startswith(k + ".") for f in flat)]
            R.add("S4", f"parameters 키 {len(keys)}개 + MODEL_CONFIG 키 {len(cfg_keys)}개 부재",
                  not left_k and not left_c, ", ".join(left_k + left_c))
        except Exception as e:  # noqa: BLE001
            R.add("S4", "parameters 키 부재", False, f"parameters import 실패: {out.stderr[-300:] or e}")

    # S5 run_pipeline.STEPS
    code = "import json, runpy; g = runpy.run_path('run_pipeline.py'); print(json.dumps([s[0] for s in g['STEPS']] + [s[2] for s in g['STEPS']]))"
    out = subprocess.run([L.PY, "-c", code], cwd=str(L.ROOT), capture_output=True, text=True, encoding="utf-8",
                         env=L.base_env())
    try:
        arr = json.loads(out.stdout.strip().splitlines()[-1])
        nums, scripts = arr[: len(arr) // 2], arr[len(arr) // 2:]
        missing = [s for s in scripts if not (L.ROOT / s).exists()]
        exp = STEPS_EXPECTED[stage]
        R.add("S5", f"run_pipeline.STEPS = {exp}, 스크립트 전부 존재", nums == exp and not missing,
              f"실제 {nums}" + (f", 없는 스크립트 {missing}" if missing else ""))
    except Exception as e:  # noqa: BLE001
        R.add("S5", "run_pipeline.STEPS", False, f"{out.stderr[-300:] or e}")

    # S6 import 경로(스크립트 실행 기준 — sys.path[0]=스크립트 폴더)
    probe = L.WORK / "s6" / "where.py"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text("import json, parameters, common, data_directories, models, datasets, training, evaluation, utils\n"
                     "print(json.dumps({m.__name__: m.__file__ for m in (parameters, common, data_directories, models, "
                     "datasets, training, evaluation, utils)}))\n", encoding="utf-8")
    out = subprocess.run([L.PY, str(probe)], cwd=str(L.ROOT), capture_output=True, text=True, encoding="utf-8",
                         env={k: v for k, v in L.base_env().items() if k != "PYTHONPATH"})
    try:
        where = json.loads(out.stdout.strip().splitlines()[-1])
        outside = {k: v for k, v in where.items() if not Path(v).resolve().is_relative_to(L.ROOT)}
        R.add("S6", "스크립트 실행 시 import가 전부 SEGMENT를 가리킴", not outside, str(outside) if outside else "")
    except Exception as e:  # noqa: BLE001
        R.add("S6", "import 경로", False, f"{out.stderr[-300:] or e}")


def _flatten(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flatten(v, f"{prefix}{k}."))
    else:
        out[prefix[:-1]] = d
    return out


# ═══════════════════════════════════════════════════════════════════════════
# U 단위(합성 배치)
# ═══════════════════════════════════════════════════════════════════════════
def run_probe(dst: Path, stage: str) -> tuple[bool, str]:
    rc, t = L.run([L.PY, L.CHECKS / "probe_model.py", dst, stage], L.base_env(), dst.with_suffix(".log"))
    return rc == 0, L.tail(dst.with_suffix(".log"), 6) if rc else f"{t:.0f}s"


def compare_probe(stage: str, new_p: Path, gold_p: Path, R: Results, gid: str = "U") -> None:
    import torch
    a, b = torch.load(gold_p), torch.load(new_p)
    ua, ub = a["unit"], b["unit"]
    names_ok, fwd_ok, grad_ok, l0_ok, hand_ok, eff_ok = [], [], [], [], [], []
    l0_exact = []
    gone_v = set(cum(stage, "variants_gone"))
    for v in [v for v in ua if v not in gone_v]:
        x, y = ua[v], ub[v]
        names_ok.append(x["param_names"] == y["param_names"] and x["state_keys"] == y["state_keys"]
                        and all(torch.equal(x["params"][k], y["params"][k]) for k in x["params"]))
        fwd_ok.append(torch.equal(x["train_cap_pred"], y["train_cap_pred"])
                      and torch.equal(x["eval_cap_pred"], y["eval_cap_pred"])
                      and torch.equal(x["scen_z_train"], y["scen_z_train"]))
        grad_ok.append(all((x["grads"][k] is None and y["grads"][k] is None)
                           or (x["grads"][k] is not None and y["grads"][k] is not None
                               and torch.equal(x["grads"][k], y["grads"][k])) for k in x["grads"]))
        l0_ok.append(all(abs(x["loss"][k] - y["loss"][k]) <= 1e-6 * max(1.0, abs(x["loss"][k]))
                         for k in ("total", "mse", "l0")))
        l0_exact.append(all(x["loss"][k] == y["loss"][k] for k in ("total", "mse", "l0")))
        hand_ok.append(abs(y["loss"]["l0"] - y["l0_hand"]) <= 1e-6 * max(1.0, abs(y["l0_hand"])))
        eff_ok.append(torch.equal(x["eff"], y["eff"]))
    kept_v = [v for v in ua if v not in gone_v]
    nv = len(kept_v)
    bad = lambda arr: [v for v, ok in zip(kept_v, arr) if not ok]  # noqa: E731
    R.add(f"{gid}1", f"파라미터 이름·초기값·state_dict 키 = 기준 ({nv}개 모델 변형)", all(names_ok), str(bad(names_ok)))
    R.add(f"{gid}2", "순전파(train·eval cap_pred, 게이트 z) 비트 동일", all(fwd_ok), str(bad(fwd_ok)))
    R.add(f"{gid}3", "파라미터별 그래디언트 비트 동일", all(grad_ok), str(bad(grad_ok)))
    R.add(f"{gid}3b", "손실 3항(total·mse·l0) = 기준 (상대 1e-6)", all(l0_ok),
          "비트 동일" if all(l0_exact) else f"비트 다름(허용오차 안): {bad(l0_exact)}")
    R.add(f"{gid}4", "L0 = Σ gate_prob / n_scenarios 수기 계산 (상대 1e-6)", all(hand_ok), str(bad(hand_ok)))
    R.add(f"{gid}4b", "regression_effective_masks = 기준", all(eff_ok), str(bad(eff_ok)))
    if L.stage_idx(stage) >= 1:
        leg = b["legacy"]
        not_raised = [k for k, v in leg.items() if not v["raised"]]
        unclear = [k for k, v in leg.items() if v["raised"] and "레거시" not in v["msg"]]
        R.add(f"{gid}5", f"옛 설정 {len(leg)}종(방향 게이트 끔·probe 회귀 투입·union·l0_separate) 모델 생성 거부",
              not not_raised and not unclear,
              (f"거부 안 함 {not_raised}" if not_raised else "") + (f" 메시지에 '레거시' 없음 {unclear}" if unclear else ""))
    ck = b["ckpt"]
    bad_ck = {r[:9]: v.get("error") for r, v in ck.items() if not v["ok"]}
    R.add("C0", "단계 0 체크포인트 6개 strict 로드(새 코드 모델)", not bad_ck, str(bad_ck))
    eff_bad = []
    for run, v in ck.items():
        if not v["ok"]:
            continue
        stored = L.load_json(L.STAGE0_BASE / run / "gates" / "regression_effective_HIs.json")
        for s, idx in v["eff"].items():
            if stored[f"seg_{s}_active"] != idx:
                eff_bad.append(f"{run[:9]} seg{s}")
    R.add("C3", "체크포인트로 다시 계산한 effective HI = 저장된 regression_effective_HIs.json", not eff_bad,
          str(eff_bad))


# ═══════════════════════════════════════════════════════════════════════════
# C 체크포인트(단계 0 run 재평가)
# ═══════════════════════════════════════════════════════════════════════════
def _eval_one(run: str, wdir: Path, params_dir: Path, stage: str) -> dict:
    d = L.copy_run_for_eval(L.STAGE0_BASE / run, wdir / run)
    env = L.base_env(params_dir)
    rc, t = L.run([L.PY, L.ROOT / eval_dir(stage) / "test.py", "--run-dir", d], env, wdir / f"{run}.test.log")
    rc2 = None
    if rc == 0:
        rc2, _ = L.run([L.PY, L.ROOT / eval_dir(stage) / "plot_hi_selection_split.py", "--run-dir", d], env,
                       wdir / f"{run}.plot.log")
    return {"run": run, "rc": rc, "rc_plot": rc2, "t": t, "dir": d}


def run_C(stage: str, params_dir: Path, wdir: Path) -> list[dict]:
    if wdir.exists():
        shutil.rmtree(wdir)
    wdir.mkdir(parents=True)
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(_eval_one, r, wdir, params_dir, stage) for r in L.STAGE0_RUNS]
        return [f.result() for f in futs]


def _split_used(js: dict) -> dict:
    """hi_selection_split.json → {seg: 회귀 입력 HI 집합} (옛 스키마 both/dir/scen, 새 스키마 목록 둘 다)."""
    out = {}
    for seg, v in js["regression"].items():
        out[seg] = sorted(set(v.get("both", []) + v.get("dir", []) + v.get("scen", []))) if isinstance(v, dict) \
            else sorted(v)
    return out


def compare_C(stage: str, res: list[dict], R: Results, capture: bool) -> None:
    gold = L.GOLDEN / "C"
    fails_rc = [f"{r['run'][:9]} test={r['rc']} plot={r['rc_plot']}" for r in res if r["rc"] != 0 or r["rc_plot"] != 0]
    R.add("C1a", "단계 0 run 6개 test.py + plot_hi_selection_split 종료코드 0", not fails_rc, "; ".join(fails_rc))
    if fails_rc:
        for r in res:
            if r["rc"] != 0:
                print(L.tail(Path(r["dir"]).parent / f"{r['run']}.test.log", 12))
        return
    pred_bad, gpu_bad, split_bad, files_bad, metric_bad = [], [], [], [], []
    max_dr = 0.0
    files_gone = cum(stage, "files_gone")
    metrics_gone = cum(stage, "metrics_gone")
    for r in res:
        d, run = Path(r["dir"]), r["run"]
        g = gold / run
        if capture:
            g.mkdir(parents=True, exist_ok=True)
            for rel in ("predictions/test_predictions.csv", "metrics/metrics.json", "routing/routing_table.csv",
                        "gates/hi_selection_split.json"):
                (g / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(d / rel, g / rel)
            L.dump_json(g / "files.json", L.list_files(d))
        # C1 행별 예측 = 기준(비트)
        if L.sha256_file(d / "predictions/test_predictions.csv") != L.sha256_file(g / "predictions/test_predictions.csv"):
            pred_bad.append(run[:9])
        # C1b metrics.json: 남은 키 값 동일 + 빠진 키 = 단계 정의
        m_new, m_old = _flatten(L.load_json(d / "metrics/metrics.json")), _flatten(L.load_json(g / "metrics/metrics.json"))
        gone = {k for k in m_old if k not in m_new}
        exp_gone = {k for k in m_old if any(k == p or k.startswith(p + ".") for p in metrics_gone)}
        diff_v = [k for k in m_new if k in m_old and m_new[k] != m_old[k]]
        extra = [k for k in m_new if k not in m_old]
        if gone != exp_gone or diff_v or extra:
            metric_bad.append(f"{run[:9]}: 빠짐 {sorted(gone ^ exp_gone)[:3]} 값다름 {diff_v[:3]} 새키 {extra[:3]}")
        # C2 저장된 GPU RMSE와 비교
        stored = L.load_json(L.STAGE0_BASE / run / "metrics/metrics.json")["test"]["oracle"]["capacity"]
        newc = L.load_json(d / "metrics/metrics.json")["test"]["oracle"]["capacity"]
        dr = abs(stored["rmse"] - newc["rmse"])
        max_dr = max(max_dr, dr)
        if dr >= 1e-6:
            gpu_bad.append(f"{run[:9]} ΔRMSE={dr:.2e}")
        # C4 선택 HI 그림 json: 회귀 입력 HI가 저장된 단계 0 결과와 같음
        s_new = _split_used(L.load_json(d / "gates/hi_selection_split.json"))
        s_st = _split_used(L.load_json(L.STAGE0_BASE / run / "gates/hi_selection_split.json"))
        if s_new != s_st:
            split_bad.append(run[:9])
        # C5 산출물 목록
        f_new, f_old = set(L.list_files(d)), set(L.load_json(g / "files.json"))
        gone_f = f_old - f_new
        exp_f = {f for f in f_old if f in files_gone}
        if gone_f != exp_f or f_new - f_old:
            files_bad.append(f"{run[:9]}: 빠짐 {sorted(gone_f ^ exp_f)} 새로 {sorted(f_new - f_old)}")
    R.add("C1", "행별 SOH 예측 csv = 기준(비트 동일, 6 run)", not pred_bad, str(pred_bad))
    R.add("C1b", "metrics.json 남은 값 동일, 빠진 키 = 단계 정의" + (f" {metrics_gone}" if metrics_gone else ""),
          not metric_bad, "; ".join(metric_bad))
    R.add("C2", "oracle RMSE = 저장된 GPU 값 (차이 < 1e-6, =1e-4 %p)", not gpu_bad,
          f"최대 차이 {max_dr:.1e}" + (f"; {gpu_bad}" if gpu_bad else ""))
    R.add("C4", "hi_selection_split.json의 회귀 입력 HI = 단계 0 저장값", not split_bad, str(split_bad))
    R.add("C5", "평가 산출물 목록 = 기준 − 단계 정의" + (f" {files_gone}" if files_gone else ""), not files_bad,
          "; ".join(files_bad))


# ═══════════════════════════════════════════════════════════════════════════
# T 학습 + E 파이프라인
# ═══════════════════════════════════════════════════════════════════════════
def _move_check_runs(dst: Path) -> list[Path]:
    runs_dir = L.ROOT / "model_lib" / "results" / "p1v2_runs"
    moved = []
    for d in sorted(runs_dir.glob(f"*_p1v2_{L.CHECK_TAG}_seed42")) if runs_dir.exists() else []:
        target = dst / d.name
        if target.exists():
            shutil.rmtree(target)
        dst.mkdir(parents=True, exist_ok=True)
        shutil.move(str(d), str(target))
        moved.append(target)
    return moved


def run_T(stage: str, params_dir: Path, wdir: Path) -> tuple[int, float, Path | None, Path]:
    log = wdir / "pipeline_train.log"
    _move_check_runs(wdir / "_stale")
    rc, t = L.run_pipeline(params_dir, [str(train_step(stage))], log)
    moved = _move_check_runs(wdir / "train_run")
    return rc, t, (moved[-1] if moved else None), log


def _read_csv(p: Path) -> tuple[list[str], list[list[str]]]:
    rows = list(csv.reader(io.StringIO(p.read_text(encoding="utf-8"))))
    return rows[0], rows[1:]


def compare_T(stage: str, new: Path, gold: Path, R: Results, gid: str = "T") -> None:
    import torch
    import yaml
    # T1 학습 로그
    hn, rn = _read_csv(new / "logs/train_log_v2.csv")
    ho, ro = _read_csv(gold / "logs/train_log_v2.csv")
    exp_gone = set(cum(stage, "log_cols"))
    gone = set(ho) - set(hn)
    extra = set(hn) - set(ho)
    exact, approx_cols, bad_cols = True, [], []
    if len(rn) != len(ro):
        bad_cols.append(f"행 수 {len(rn)} vs {len(ro)}")
    else:
        for c in hn:
            if c not in ho:
                continue
            i, j = hn.index(c), ho.index(c)
            a, b = [r[i] for r in rn], [r[j] for r in ro]
            if a != b:
                exact = False
                try:
                    if c == "tr_l0" and max(abs(float(x) - float(y)) for x, y in zip(a, b)) <= 2e-6:
                        approx_cols.append(c)
                        continue
                except ValueError:
                    pass
                bad_cols.append(c)
    ok = gone == exp_gone and not extra and not bad_cols
    R.add(f"{gid}1", f"train_log 공통 열 동일({len(rn)}에폭), 빠진 열 = {sorted(exp_gone) or '없음'}", ok,
          (f"빠짐 {sorted(gone)} 새로 {sorted(extra)} 다름 {bad_cols}" if not ok else
           ("비트 동일" if exact else f"{approx_cols}는 마지막 자리 차이(≤2e-6)")))
    # T2 체크포인트
    a = torch.load(new / "checkpoints/best_by_saturation.pt", map_location="cpu")
    b = torch.load(gold / "checkpoints/best_by_saturation.pt", map_location="cpu")
    sa, sb = a["model_state"], b["model_state"]
    same = (sorted(sa) == sorted(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
            and a["epoch"] == b["epoch"] and a["val_rmse"] == b["val_rmse"])
    R.add(f"{gid}2", f"선택 체크포인트 state_dict·epoch·val_rmse 비트 동일 (epoch {b['epoch']})", same,
          "" if same else f"키 차이 {sorted(set(sa) ^ set(sb))[:5]}, epoch {a['epoch']} vs {b['epoch']}")
    # T3 게이트 json
    gate_bad = []
    for rel in ("gates/regression_HIs.json", "gates/regression_effective_HIs.json", "scenario_spec.json"):
        if L.load_json(new / rel) != L.load_json(gold / rel):
            gate_bad.append(rel)
    if _split_used(L.load_json(new / "gates/hi_selection_split.json")) != \
            _split_used(L.load_json(gold / "gates/hi_selection_split.json")):
        gate_bad.append("hi_selection_split.json(회귀 입력)")
    sj_new = L.load_json(new / "gates/hi_selection_split.json")
    sj_old = L.load_json(gold / "gates/hi_selection_split.json")
    sj_gone = set(sj_old) - set(sj_new)
    exp_sj = set(cum(stage, "split_json_gone")) & set(sj_old)
    if sj_gone != exp_sj:
        gate_bad.append(f"hi_selection_split 키 빠짐 {sorted(sj_gone)} (기대 {sorted(exp_sj)})")
    R.add(f"{gid}3", "게이트 json(regression_HIs·effective·spec·선택 HI) = 기준", not gate_bad, str(gate_bad))
    # T4 요약·config
    s_new, s_old = L.load_json(new / "p1v2_summary.json"), L.load_json(gold / "p1v2_summary.json")
    exp_s = set(cum(stage, "summary_keys"))
    gone_s = set(s_old) - set(s_new)
    diff_s = [k for k in s_new if k in s_old and k != "output_dir" and s_new[k] != s_old[k]]
    extra_s = set(s_new) - set(s_old)
    c_new = _flatten(yaml.safe_load((new / "config.yaml").read_text(encoding="utf-8")))
    c_old = _flatten(yaml.safe_load((gold / "config.yaml").read_text(encoding="utf-8")))
    exp_c = {k for k in c_old if any(k == p or k.startswith(p + ".") for p in cum(stage, "cfg_keys"))}
    gone_c = set(c_old) - set(c_new)
    diff_c = [k for k in c_new if k in c_old and c_new[k] != c_old[k]]
    extra_c = set(c_new) - set(c_old)
    ok = gone_s == exp_s and not diff_s and not extra_s and gone_c == exp_c and not diff_c and not extra_c
    R.add(f"{gid}4", "p1v2_summary·config.yaml 공통 값 동일, 빠진 키 = 단계 정의", ok,
          "" if ok else f"summary 빠짐차이 {sorted(gone_s ^ exp_s)} 값다름 {diff_s} 새키 {sorted(extra_s)} | "
                        f"config 빠짐차이 {sorted(gone_c ^ exp_c)} 값다름 {diff_c} 새키 {sorted(extra_c)}")
    # T5 평가 결과(Step 9)
    ev_bad = []
    if L.sha256_file(new / "predictions/test_predictions.csv") != L.sha256_file(gold / "predictions/test_predictions.csv"):
        ev_bad.append("test_predictions.csv")
    if ("routing/routing_table.csv" not in cum(stage, "files_gone")
            and L.sha256_file(new / "routing/routing_table.csv") != L.sha256_file(gold / "routing/routing_table.csv")):
        ev_bad.append("routing_table.csv")
    m_new, m_old = _flatten(L.load_json(new / "metrics/metrics.json")), _flatten(L.load_json(gold / "metrics/metrics.json"))
    if any(m_new[k] != m_old.get(k) for k in m_new):
        ev_bad.append("metrics.json 값")
    R.add(f"{gid}5", "이 run의 평가(예측 csv·routing·metrics) = 기준", not ev_bad, str(ev_bad))


def check_E_files(stage: str, new: Path, gold_files: list[str], R: Results) -> None:
    f_new, f_old = set(L.list_files(new)), set(gold_files)
    exp_gone = set(cum(stage, "files_gone")) & f_old
    gone = f_old - f_new
    extra = f_new - f_old
    must = ["config.yaml", "p1v2_summary.json", "checkpoints/best_by_saturation.pt", "gates/regression_HIs.json",
            "gates/regression_effective_HIs.json", "gates/hi_selection_regression.png", "metrics/metrics.json",
            "predictions/test_predictions.csv", "logs/train_log_v2.csv", "figures/scatter_test_oracle.png"]
    never = ["gates/classification_HIs.json", "gates/hi_selection_classifier.png",
             "predictions/test_predictions_hard.csv", "predictions/test_predictions_soft.csv"]
    k = L.stage_idx(stage)
    if k < 1:
        never = [n for n in never if "hi_selection_classifier" not in n]
    missing = [m for m in must if m not in f_new]
    present = [n for n in never if n in f_new]
    test_ok = "test" in L.load_json(new / "metrics/metrics.json") and \
              "oracle" in L.load_json(new / "metrics/metrics.json")["test"]
    ok = gone == exp_gone and not extra and not missing and not present and test_ok
    R.add("E2", "산출물: 필수 파일 있음, 분류기 산출물 없음, 목록 = 기준 − 단계 정의", ok,
          "" if ok else f"빠짐차이 {sorted(gone ^ exp_gone)} 새로 {sorted(extra)} 필수없음 {missing} "
                        f"있으면안됨 {present} test.oracle {test_ok}")


def run_E3(stage: str, params_dir: Path, wdir: Path, R: Results) -> None:
    """남은 Step 5~7을 실제로 돌려본다(이 단계에서 지워진 스텝은 STEPS에 없으므로 자동으로 빠진다)."""
    remaining = [s for s in STEPS_EXPECTED[stage] if s in (5, 6, 7)]
    if L.stage_idx(stage) >= 4:
        R.add("E3", "Step 5~7 전부 제거됨 — 실행할 스텝 없음(S5로 확인)", True, info=True)
        return
    log = wdir / "pipeline_steps5-7.log"
    _move_check_runs(wdir / "_stale")
    rc, t = L.run_pipeline(params_dir, ["5", "--to-step", "7"], log, timeout=1800)
    moved = _move_check_runs(wdir / "steps5-7_run")
    d = moved[-1] if moved else None
    outs = {5: "hi_scenario_interaction_*.json", 6: "synergy_groups_*.json", 7: "kernel_group_features_*.pkl"}
    have = {s: bool(d and list(d.glob(p))) for s, p in outs.items()}
    exp = {s: s in remaining for s in outs}
    ok = rc == 0 and have == exp
    R.add("E3", f"남은 Step {remaining} 실행 종료코드 0, 산출물 있음/없음 일치 ({t:.0f}s)", ok,
          "" if ok else f"rc={rc} 산출물 {have} 기대 {exp}\n{L.tail(log, 10)}")


# ═══════════════════════════════════════════════════════════════════════════
# D 하류(R5부터)
# ═══════════════════════════════════════════════════════════════════════════
def group_D(stage: str, R: Results) -> None:
    if L.stage_idx(stage) < 5:
        return
    print("\n[D] 하류 스크립트(run_noscen_sweep)", flush=True)
    code = r'''
import json, sys, importlib
sys.argv = ["run_noscen_sweep.py"]
import run_noscen_sweep as S
orig = S.PARAMS_PATH.read_text(encoding="utf-8")
res = {"patch": [], "rows": []}
for e in S.build(list(S.CELLS), list(S.DATASETS), [42]):
    txt = S.patch_train(orig, e)
    compile(txt, "parameters.py", "exec")
    ns = {}
    exec(compile(txt, "parameters.py", "exec"), ns)
    res["patch"].append({"tag": e["tag"], "ok": ns["ACTIVE_LAMBDA_L0_OVERRIDE"] == e["lambda_l0"]
                         and ns["ACTIVE_RUN_TAG"] == e["tag"] and ns["FIXED_CANONICAL_DATASETS"] == [e["ds"]]
                         and ns["ACTIVE_FROM_STEP"] == S.TRAIN_FROM_STEP})
import _lib as L
for run in L.STAGE0_RUNS:
    cell = "eq" if "3.33e-5" in run else "l4"
    ds = {"mit": "MIT", "hust": "HUST", "tju": "TJU"}[run.split("_k6_")[1].split("_")[0]]
    row = S._row(S.make_cfg(cell, ds), L.STAGE0_BASE / run)
    stored = json.load(open(L.STAGE0_BASE / run / "metrics" / "metrics.json", encoding="utf-8"))
    res["rows"].append({"run": run[:9], "oracle_ok": abs(row["oracle"] - stored["test"]["oracle"]["capacity"]["rmse"] * 100) < 1e-12,
                        "checks": row["checks"]})
print("@@" + json.dumps(res, ensure_ascii=False))
'''
    out = subprocess.run([L.PY, "-c", code], cwd=str(L.ROOT), capture_output=True, text=True, encoding="utf-8",
                         env=L.base_env(L.CHECKS))
    try:
        res = json.loads(out.stdout.split("@@", 1)[1])
        bad_p = [p["tag"] for p in res["patch"] if not p["ok"]]
        R.add("D1", f"run_noscen_sweep 패치 {len(res['patch'])}개가 새 parameters.py에 적용·컴파일되고 의도한 값",
              not bad_p, str(bad_p))
        bad_r = [r["run"] for r in res["rows"] if not r["oracle_ok"]]
        bad_c = [f"{r['run']}:{k}" for r in res["rows"] for k, v in r["checks"].items() if not v]
        R.add("D2", "collect 행 함수가 단계 0 run 6개를 읽고 oracle·설정 점검 전부 통과", not bad_r and not bad_c,
              f"oracle 불일치 {bad_r} 점검 실패 {bad_c}")
    except Exception as e:  # noqa: BLE001
        R.add("D1", "run_noscen_sweep import·패치", False, f"{(out.stderr or str(e))[-600:]}")


# ═══════════════════════════════════════════════════════════════════════════
# X Step 4 추출(R7부터)
# ═══════════════════════════════════════════════════════════════════════════
GOLD_X = L.GOLDEN / "X" / "extract.pkl"
_LEGACY_AXIS = {   # 세그멘터가 "레거시"로 거부해야 하는 옛 축 설정
    "존 배치(n1·n_samples)": {"n1": 0.35, "n2": 0.2, "n_samples": 2},
    "존 라벨(assign=position_bin)": {"n2": 0.2, "n_seg": 6, "assign": "position_bin"},
    "tile_scope=zone": {"n2": 0.2, "n_seg": 6, "tile_scope": "zone"},
    "랜덤 창(random_segment)": {"n2": 0.2, "n_seg": 6, "random_segment": True},
    "n2 범위 모드": {"n2": 0.2, "n_seg": 6, "n2_start": 0.1, "n2_end": 0.3},
    "사인파 노이즈": {"n2": 0.2, "n_seg": 6, "noise_mode": "sine"},
}


def run_probe_extract(dst: Path) -> tuple[bool, str]:
    rc, t = L.run([L.PY, L.CHECKS / "probe_extract.py", dst], L.base_env(), dst.with_suffix(".log"), timeout=1800)
    return rc == 0, L.tail(dst.with_suffix(".log"), 8) if rc else f"{t:.0f}s"


def compare_X(new_p: Path, gold_p: Path, R: Results) -> None:
    import pickle

    import pandas as pd

    a, b = pickle.load(open(gold_p, "rb")), pickle.load(open(new_p, "rb"))

    def same(x, y) -> bool:
        try:
            pd.testing.assert_frame_equal(x, y, check_exact=True)
            return True
        except AssertionError:
            return False

    bad_g, bad_s, nrow = [], [], 0
    for ds, g in a["cells"].items():
        n = b["cells"][ds]
        for k in ("seg", "cycle"):
            if g["cell"] != n["cell"] or not same(g[k], n[k]):
                bad_g.append(f"{ds}/{k}")
            st = n["stored_" + k]
            cols = list(st.columns)
            if list(n[k].columns) != cols or not same(n[k][cols].reset_index(drop=True), st.reset_index(drop=True)):
                bad_s.append(f"{ds}/{k}")
        nrow += len(n["seg"])
    cells = ", ".join(f"{ds} {v['cell']}" for ds, v in b["cells"].items())
    R.add("X1", f"셀 3개 재추출(세그먼트 {nrow:,}행 + 사이클 행) = R6 코드 기준값(비트 동일)", not bad_g,
          str(bad_g) if bad_g else cells)
    R.add("X2", "재추출 = 저장된 K-6 데이터(seg·cycle pkl, 열 순서·값 비트 동일)", not bad_s, str(bad_s))
    spec_ok = (b["spec"]["code"] == a["spec"]["code"] == b["spec"]["data"]
               and json.loads(b["spec"]["code"]) == json.loads(b["spec"]["data_ncm"]))
    R.add("X3", "ScenarioSpec json = 기준 = 데이터 폴더(lfp·ncm)의 scenario_spec.json", spec_ok)
    bad_t = [k for k in a["tags"] if a["tags"][k] != b["tags"].get(k)]
    R.add("X4", f"축 설정 {len(a['tags'])}종(현재·옛 nf·옛 존·랜덤·n2 범위 등)의 폴더 태그 = 기준 "
          f"(parameters·logics lfp·ncm)", not bad_t and set(a["tags"]) == set(b["tags"]), str(bad_t))


def group_X(stage: str, wdir: Path, R: Results) -> None:
    if L.stage_idx(stage) < 7:
        return
    print("\n[X] Step 4 추출 재실행", flush=True)
    new_p = wdir / "X" / "extract.pkl"
    ok, info = run_probe_extract(new_p)
    if not ok:
        R.add("X0", "probe_extract.py 실행", False, info)
    else:
        compare_X(new_p, GOLD_X, R)
    rc, _ = L.run([L.PY, L.ROOT / "3_integrity" / "test_qfref_hold.py"], L.base_env(), wdir / "X" / "hold.log")
    R.add("X5", "3_integrity/test_qfref_hold.py(기준 용량 고정·노이즈 단위 테스트 6개) 통과", rc == 0,
          "" if rc == 0 else L.tail(wdir / "X" / "hold.log", 8))
    code = ("import json, sys; from common.scenario import get_segmenter\n"
            f"cases = {_LEGACY_AXIS!r}\nout = {{}}\n"
            "for k, c in cases.items():\n"
            "    try:\n        get_segmenter('q_frac_ref', {'q_frac_ref': c}); out[k] = None\n"
            "    except ValueError as e:\n        out[k] = str(e)\n"
            "print('@@' + json.dumps(out, ensure_ascii=False))")
    out = subprocess.run([L.PY, "-c", code], cwd=str(L.ROOT), capture_output=True, text=True, encoding="utf-8",
                         env=L.base_env())
    try:
        res = json.loads(out.stdout.split("@@", 1)[1])
        bad = [k for k, m in res.items() if not m or "레거시" not in m]
        R.add("X6", f"옛 축 설정 {len(res)}종(존 배치·존 라벨·zone·랜덤·n2 범위·사인파) 세그멘터 생성 거부", not bad,
              str(bad))
    except Exception as e:  # noqa: BLE001
        R.add("X6", "옛 축 설정 거부", False, (out.stderr or str(e))[-400:])


# ═══════════════════════════════════════════════════════════════════════════
# 기록
# ═══════════════════════════════════════════════════════════════════════════
LEDGER = L.GOLDEN / "ledger.json"


def ledger() -> dict:
    return L.load_json(LEDGER) if LEDGER.exists() else {}


def changed_files() -> list[dict]:
    out = []
    num = subprocess.run(["git", "diff", "--numstat", "HEAD", "--", ".", ":(exclude)checks/_golden",
                          ":(exclude)checks/_work"], cwd=str(L.ROOT), capture_output=True, text=True,
                         encoding="utf-8").stdout
    for line in num.splitlines():
        a, d, f = line.split("\t", 2)
        out.append({"file": f, "add": a, "del": d})
    unt = subprocess.run(["git", "ls-files", "--others", "--exclude-standard"], cwd=str(L.ROOT),
                         capture_output=True, text=True, encoding="utf-8").stdout.split()
    for f in unt:
        if f.startswith(("checks/_golden", "checks/_work")):
            continue
        try:
            n = len((L.ROOT / f).read_text(encoding="utf-8").splitlines())
        except (OSError, UnicodeDecodeError):
            n = "-"
        out.append({"file": f, "add": str(n), "del": "0", "new": True})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=L.STAGES)
    ap.add_argument("--capture", action="store_true", help="R0 전용: 기준값 저장")
    ap.add_argument("--confirm", choices=L.STAGES, help="커밋 직전: 지금 코드 지문이 통과 기록과 같은지")
    ap.add_argument("--quick", action="store_true", help="S·U만(디버깅용, 기록 안 남김)")
    args = ap.parse_args()

    if args.confirm:
        fp, _ = L.code_fingerprint()
        rec = ledger().get(args.confirm)
        ok = bool(rec) and rec["ok"] and rec["fingerprint"] == fp
        print(f"[confirm] {args.confirm}: {'일치 — 커밋 가능' if ok else '불일치 — 재검증 필요'}"
              + ("" if rec else " (통과 기록 없음)"))
        sys.exit(0 if ok else 1)

    stage = args.stage
    k = L.stage_idx(stage)
    if args.capture and stage != "R0":
        sys.exit("--capture는 R0에서만")
    if k >= 1 and not args.quick:
        prev = L.STAGES[k - 1]
        rec = ledger().get(prev)
        if not rec or not rec.get("ok"):
            sys.exit(f"[gate] {prev} 통과 기록이 없어 {stage} 검증을 시작하지 않습니다(순서 강제).")
        if not (L.GOLDEN / "probe.pt").exists():
            sys.exit("[gate] 기준값(checks/_golden)이 없습니다 — R0 --capture 먼저")

    T0 = time.time()
    params_hash0 = L.sha256_file(L.ROOT / "parameters.py")
    wdir = L.WORK / stage
    if wdir.exists():
        shutil.rmtree(wdir, ignore_errors=True)
    wdir.mkdir(parents=True)
    params_dir = L.write_check_params(wdir / "params")
    R = Results()
    print(f"=== {stage} {'기준값 저장' if args.capture else '검증'} 시작 ({time.strftime('%H:%M:%S')}) ===")

    t = time.time()
    group_S(stage, R)
    R.timing["S"] = time.time() - t

    # U
    print("\n[U] 단위(합성 배치) + 체크포인트 로드", flush=True)
    t = time.time()
    probe_new = wdir / "probe.pt"
    ok, info = run_probe(probe_new, stage)
    if not ok:
        R.add("U0", "probe_model.py 실행", False, info)
    elif args.capture:
        probe2 = wdir / "probe_repeat.pt"
        run_probe(probe2, stage)
        L.GOLDEN.mkdir(parents=True, exist_ok=True)
        shutil.copy2(probe_new, L.GOLDEN / "probe.pt")
        compare_probe(stage, probe2, L.GOLDEN / "probe.pt", R, gid="U")   # 같은 코드 두 번 = 결정성
    else:
        compare_probe(stage, probe_new, L.GOLDEN / "probe.pt", R)
    R.timing["U"] = time.time() - t
    if args.quick:
        print(f"\n[quick] 실패 {R.n_fail}")
        sys.exit(1 if R.n_fail else 0)

    # X(R7부터) — Step 4 세그멘터·추출
    if L.stage_idx(stage) >= 7:
        t = time.time()
        group_X(stage, wdir, R)
        R.timing["X"] = time.time() - t

    # C
    print("\n[C] 단계 0 run 6개 CPU 재평가", flush=True)
    t = time.time()
    res = run_C(stage, params_dir, wdir / "C")
    compare_C(stage, res, R, capture=args.capture)
    R.timing["C"] = time.time() - t

    # T + E
    print("\n[T/E] 작은 결정적 학습 + 파이프라인(TJU, CPU, 8에폭)", flush=True)
    t = time.time()
    rc, tt, new_run, log = run_T(stage, params_dir, wdir)
    R.add("E1", f"run_pipeline.py {train_step(stage)} (학습+평가+선택 HI 그림) 종료코드 0 ({tt:.0f}s)",
          rc == 0 and new_run is not None, "" if rc == 0 else L.tail(log, 15))
    if rc == 0 and new_run is not None:
        if args.capture:
            gold_T = L.GOLDEN / "T"
            if gold_T.exists():
                shutil.rmtree(gold_T)
            shutil.copytree(new_run, gold_T)
            L.dump_json(L.GOLDEN / "T_files.json", L.list_files(new_run))
            rc2, _, rep_run, _ = run_T(stage, params_dir, wdir / "repeat")
            if rc2 == 0 and rep_run is not None:
                compare_T(stage, rep_run, gold_T, R, gid="T")   # 같은 코드 두 번 = 학습 결정성
            else:
                R.add("T0", "재현성 확인용 두 번째 학습", False, f"rc={rc2}")
        else:
            compare_T(stage, new_run, L.GOLDEN / "T", R)
        check_E_files(stage, new_run, L.load_json(L.GOLDEN / "T_files.json"), R)
    run_E3(stage, params_dir, wdir, R)
    R.timing["T/E"] = time.time() - t

    t = time.time()
    group_D(stage, R)
    R.timing["D"] = time.time() - t

    # H
    print("\n[H] 무결성", flush=True)
    R.add("H1", "실제 parameters.py 해시 불변", L.sha256_file(L.ROOT / "parameters.py") == params_hash0)
    left = list((L.ROOT / "model_lib" / "results" / "p1v2_runs").glob(f"*_p1v2_{L.CHECK_TAG}_*")) \
        if (L.ROOT / "model_lib" / "results" / "p1v2_runs").exists() else []
    R.add("H2", "검증용 run 폴더가 results/에 남지 않음(checks/_work로 이동)", not left, str(left))

    elapsed = time.time() - T0
    fp, nfp = L.code_fingerprint()
    ok = R.n_fail == 0
    print(f"\n=== {stage}: {'통과' if ok else '실패'} — 항목 {len([i for i in R.items if not i['info']])}개 중 "
          f"실패 {R.n_fail}개, {elapsed / 60:.1f}분 ===")
    report = {
        "stage": stage, "title": STAGE_SPEC.get(stage, {}).get("title", "자기완결화 + 기준값 저장"),
        "ok": ok, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_s": round(elapsed, 1),
        "timing_s": {k_: round(v, 1) for k_, v in R.timing.items()}, "git_head": L.git_head(),
        "fingerprint": fp, "n_source_files": nfp, "groups": R.summary(), "items": R.items,
        "changed_files": changed_files(),
    }
    L.dump_json(L.GOLDEN / f"stage_{stage}.json", report)
    if ok:
        led = ledger()
        led[stage] = {"ok": True, "time": report["time"], "git_head": report["git_head"], "fingerprint": fp,
                      "n_items": len([i for i in R.items if not i["info"]]), "elapsed_s": report["elapsed_s"]}
        L.dump_json(LEDGER, led)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
