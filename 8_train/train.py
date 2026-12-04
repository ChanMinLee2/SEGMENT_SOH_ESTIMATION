"""
8_train/train.py

Stage1(체크포인트 선택 기준 변경) + Stage2(temperature annealing)를 적용한
독립 Phase1 트레이너.

2026-10-02: --output-dir를 제외한 모든 CLI 인자를 제거했다

실행은 그냥:
    python 8_train/train.py

2026-10-02: main()을 단일 책임 원칙에 따라 7개 서브함수로 분리했다(동작 변화
없는 순수 구조 정리) — t1_set_params_and_config(파라미터/컨피그) ->
t2_load_pkl_json(output_dir 확정 + interaction 경로 resolve + 데이터셋/
json 로드) -> t3_build_tensor_masks(shared_hi_mask) ->
t4_build_model_and_hparams(로더/SCRModel/SCRLoss/L0 스케줄러/optimizer) ->
t5_define_output_paths(gates/logs 디렉터리 + config.yaml + 초기 summary) ->
t6_run_training_loop(에폭 반복) -> t7_save_results(최종 체크포인트 복원 +
게이트 JSON/플롯 + 최종 summary).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# data_directories/parameters/common/models/datasets/training/evaluation/utils는
# pip install -e .로 어디서든 바로 import된다(pyproject.toml 참고) — sys.path 조작 불필요.

# Windows 콘솔이 cp949일 때 em-dash 등 특수문자 print가 UnicodeEncodeError로 죽는 문제
# 방지(lambda_sweep.py/plot_lambda_sweep.py와 동일 패턴) — 짧은 스모크런처럼 체크포인트가
# 한 번도 안 뽑히는 예외 경로의 경고 메시지에서 실제로 이 문제로 죽는 걸 확인해서 추가.
for _stream in (sys.stdout, sys.stderr):
    if getattr(_stream, "encoding", "").lower() not in ("utf-8", "utf8"):
        try:
            _stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

import numpy as np
import torch

from utils.io_utils import save_config  # noqa: E402
from utils.hi_schema import N_HI, get_hi_cols_for_seg, EXCLUDE_STAT_LEAK, EXCLUDE_DQDV_LEAK  # noqa: E402
from utils.metrics import rmse as _rmse, r2 as _r2  # noqa: E402
from utils.tqdm_utils import trange, write as tqdm_write  # noqa: E402
from datasets.segment_dataset import build_datasets, FastTensorLoader  # noqa: E402
from models.scr_model import SCRModel  # noqa: E402
from training.scr_loss import SCRLoss  # noqa: E402
from training.scr_trainer import L0LambdaScheduler  # noqa: E402
from common.scenario import get_segmenter  # noqa: E402

# 게이트 확률 JSON 저장/로드는 model_lib/utils/gate_io.py 단일 소스(2026-09-24 —
# model_lib/legacy/train_scr.py(Stage0)에서 v4가 실제 쓰는 부분만 옮기고 파일은 삭제).
from utils.gate_io import (  # noqa: E402
    _save_scen_masks_to_json, _save_effective_regression_his,
)
# 시각화는 전부 8_train/plot.py(이 폴더 로컬, 2026-10-02에 _plot_gate_probs를
# gate_io.py에서 이쪽으로 이동).
from plot import _plot_loss_curves, _plot_gate_probs  # noqa: E402
import parameters as P  # noqa: E402 — 축 설정 단일 소스(P.ACTIVE_AXIS_CONFIG)

# run_pipeline.py의 P1V2_RUNS_DIR과 동일 경로(2026-09-23 재배치) — 단독 실행 시(--output-dir
# 미지정) 폴백으로만 쓰인다. run_pipeline.py를 거치면 항상 --output-dir이 명시되므로 이
# 상수는 실제로 안 쓰인다.
RESULTS_DIR = PROJECT_ROOT / "model_lib" / "results" / "p1v2_runs"


def _parse_args() -> argparse.Namespace:
    # 2026-10-02: --output-dir 하나만 남기고 전부 제거 — 나머지는 이미 parameters.py가
    # 단일 소스인 값의 CLI 통로였을 뿐이다(hi_correlation.py/interaction.py/synergy.py
    # 정리와 동일 원칙).
    p = argparse.ArgumentParser(description="Phase1 v2 — 체크포인트 기준 변경 + temperature annealing")
    p.add_argument("--output-dir", default=None, dest="output_dir",
                   help="run 산출물(gates/checkpoints/logs/config.yaml 등)을 저장할 폴더를 "
                        "직접 지정 — 주어지면 이 경로를 그대로 쓰고, RESULTS_DIR 밑에 "
                        "{timestamp}_p1v2_{tag}_seed{seed} 폴더를 새로 만들지 않는다. "
                        "run_pipeline.py가 Step 5~9 산출물과 같은 "
                        "폴더에 학습 결과를 모으려고 씀 — interaction-json "
                        "자동탐색도 이 폴더를 기준으로 한다(모듈 docstring 참고). 단독 실행 시 "
                        "기본(미지정)이면 기존과 100%% 동일하게 타임스탬프 폴더를 새로 만든다.")
    return p.parse_args()


def _resolve_interaction_path(
    interaction_json: str | None, interaction_out: Path, default_json: str,
) -> str | None:
    """run_pipeline.py의 동명 함수와 동일 로직(2026-10-02 이식) — 3단 우선순위:
    1) parameters.py: ACTIVE_INTERACTION_JSON이 명시적으로 주어지면(빈 문자열 포함) 그
    값 그대로(빈 문자열이면 아예 전달 안 함, v0/v2/v3 재현용) 2) 이번 run의 output_dir
    안에 Step 5(자동 경로) 산출물이 있으면 그걸 3) 그것도 없으면 default_json(v4 정식
    고정 경로)로 최종 fallback."""
    if interaction_json is not None:
        return interaction_json or None
    if interaction_out.exists():
        return str(interaction_out)
    return default_json


def _path_source(resolved: str | None, explicit: str | None, auto_path: Path) -> str:
    """resolved 값이 _resolve_interaction_path의 3단 우선순위 중
    어디서 나왔는지 콘솔 출력용으로 되짚는다(2026-10-02 신설) — 새 상태를 따로 들고
    다니지 않고 resolved를 auto_path 문자열과 직접 비교해서 판별."""
    if explicit is not None:
        return "parameters.py 명시값"
    if resolved == str(auto_path):
        return "자동탐색(이번 run_dir)"
    return "legacy v4 기본값"


def _resolve_device(s: str) -> torch.device:
    if s == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(s)


def _gate_saturation_fraction(model: SCRModel) -> float:
    """게이트 확률이 애매한 [0.1,0.9] 구간에 있는 비율 — 낮을수록 더 확실하게 이산화됨."""
    gates = list(model.scen_gates)
    if model.shared_gate is not None:
        gates.append(model.shared_gate)  # v4: scen_gates가 shared 몫만큼 좁아진 대신
            # shared_gate가 그 몫을 담당하므로, 얘를 빼면 포화도가 실제보다 낮게(더 좋게)
            # 잘못 나온다 — 전체 게이트 파라미터 집합에 반드시 포함해야 함.
    probs = [gate.gate_prob().detach().cpu() for gate in gates]
    p = torch.cat(probs)
    return float(((p > 0.1) & (p < 0.9)).float().mean().item())


def _mean_off_hi_count(model: SCRModel) -> float:
    """2026-10-08: 에폭별 loss_curves.png에 "몇 개의 raw HI가 꺼져 있는지" 추이를
    같이 보여주기 위한 헬퍼 — 시나리오별로 전체 폭(N_HI=64) gate_prob 벡터를
    복원(_save_scen_masks_with_shared와 동일한 shared+specific 재조립 로직)한 뒤
    gate_prob<=0.5인 개수를 세고, 6개 시나리오 평균을 반환한다. 체크포인트 없이도
    현재 게이트 파라미터만으로 즉시 계산 가능(데이터 forward 불필요).

    2026-10-10: ACTIVE_WARMSTART_BRANCH_EPOCH로 model.scen_gates 뱅크가 축소돼 있는
    동안(branch_scen_gates() 호출 전, model._gate_group_map is not None)은 시나리오
    s가 아니라 그 그룹(model._gate_group_map[s])의 게이트를 읽어야 한다 — 안 그러면
    scen_gates[s]가 뱅크 폭(1 또는 2)을 넘어서 IndexError가 난다."""
    n_hi = model.scen_gates[0].gate_prob().numel() if model.shared_gate is None else (
        model._shared_idx.numel() + model._specific_idx.numel())
    off_counts = []
    for s in range(model.n_scenarios):
        gate_idx = int(model._gate_group_map[s]) if model._gate_group_map is not None else s
        if model.shared_gate is not None:
            full_prob = torch.zeros(n_hi)
            full_prob[model._shared_idx.detach().cpu()] = model.shared_gate.gate_prob().detach().cpu()
            if model._specific_idx.numel() > 0:
                full_prob[model._specific_idx.detach().cpu()] = model.scen_gates[gate_idx].gate_prob().detach().cpu()
        else:
            full_prob = model.scen_gates[gate_idx].gate_prob().detach().cpu()
        off_counts.append(int((full_prob <= 0.5).sum().item()))
    return float(sum(off_counts) / len(off_counts))


def _save_scen_masks_with_shared(model: SCRModel, json_path, hi_cols_by_seg: dict[int, list[str]]) -> None:
    """v4 전용: model.shared_gate가 있으면 scen_gates[s](specific 폭)와 shared_gate를
    원래 컬럼 순서로 재조립해서, 기존과 동일한 seg_{s}_ranked/names/probs/seg_name
    스키마로 저장한다(하위 분석 스크립트가 무수정으로 읽을 수 있게). shared_gate가
    없으면(shared_hi_mask 미지정) train_scr.py의 원본 함수로 그대로 위임."""
    if model.shared_gate is None:
        _save_scen_masks_to_json(model, json_path, hi_cols_by_seg)
        return

    n_hi = len(next(iter(hi_cols_by_seg.values())))
    shared_idx = model._shared_idx.detach().cpu()
    specific_idx = model._specific_idx.detach().cpu()
    shared_prob = model.shared_gate.gate_prob().detach().cpu()

    out = {}
    seg_names = model.spec.scenario_names
    for s in range(model.n_scenarios):
        full_prob = torch.zeros(n_hi)
        full_prob[shared_idx] = shared_prob
        if len(specific_idx) > 0:
            full_prob[specific_idx] = model.scen_gates[s].gate_prob().detach().cpu()
        ranked = full_prob.argsort(descending=True).tolist()
        probs = [round(float(full_prob[i]), 6) for i in ranked]
        out[f"seg_{s}_ranked"] = ranked
        out[f"seg_{s}_names"] = [hi_cols_by_seg[s][i] for i in ranked]
        out[f"seg_{s}_probs"] = probs
        out[f"seg_{s}_seg_name"] = seg_names[s]
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[p1v2] Saved scen HI ranking(shared_gate 반영) -> {json_path} (시나리오별 {n_hi}개 랭킹)")


def _soh_bin_weights(target: torch.Tensor, edges: list[float], power: float) -> list[float]:
    """2026-11-06: SOH 구간 가중 MSE의 구간별 가중치 — train 타깃의 구간별 샘플 수에
    반비례(^power)하고, train 샘플 평균 가중치가 1이 되도록 정규화한다(손실 스케일과
    lambda_l0 균형 유지). 빈 구간은 가중치 0(어차피 샘플이 없음). 구간 i는
    edges[i-1] <= SOH < edges[i] (scr_loss.py의 bucketize(right=True)와 동일)."""
    idx = torch.bucketize(target, torch.tensor(edges, dtype=target.dtype), right=True)
    counts = torch.bincount(idx, minlength=len(edges) + 1).double()
    raw = torch.where(counts > 0, counts.clamp(min=1) ** (-power), torch.zeros_like(counts))
    raw = raw / ((raw * counts).sum() / counts.sum())
    bounds = ["-inf", *[f"{e:.2f}" for e in edges], "inf"]
    for i, (n, w) in enumerate(zip(counts.tolist(), raw.tolist())):
        print(f"[p1v2] soh-bin [{bounds[i]}, {bounds[i + 1]}): n={int(n):>7d} "
              f"({n / counts.sum().item():6.2%})  weight={w:.3f}")
    return raw.tolist()


def _set_hl_gauss_cfg(model_cfg: dict, target: torch.Tensor) -> None:
    """2026-11-07: HL-Gauss 칸 설정을 cfg["model"]에 기록한다 — 범위는 train 타깃에서만 정하고
    (val/test 미사용), config.yaml에 그대로 저장돼 test.py가 같은 칸으로 모델을 다시 만든다."""
    lo_margin, hi_margin = P.FIXED_HL_RANGE_MARGIN
    width = P.FIXED_HL_BIN_WIDTH
    lo = float(target.min()) - lo_margin
    n_bins = int(math.ceil((float(target.max()) + hi_margin - lo) / width))
    model_cfg.update({
        "reg_loss": "hl_gauss", "hl_min": round(lo, 6), "hl_max": round(lo + n_bins * width, 6),
        "hl_n_bins": n_bins, "hl_sigma": width * P.FIXED_HL_SIGMA_RATIO,
        "hl_loss_scale": float(P.ACTIVE_HL_LOSS_SCALE),
    })
    print(f"[p1v2] reg_loss=hl_gauss: 칸 {n_bins}개 [{model_cfg['hl_min']:.4f}, {model_cfg['hl_max']:.4f}] "
          f"(train SOH {float(target.min()):.4f}~{float(target.max()):.4f}), sigma={model_cfg['hl_sigma']:.5f}, "
          f"손실 배율 κ={model_cfg['hl_loss_scale']}")


def t1_set_params_and_config() -> SimpleNamespace:
    """1) 파라미터 및 컨피그 세팅 — parameters.py에서 그대로 읽는 실행 파라미터를 전부
    모으고, cfg(P1_MODEL_CONFIG 사본)에 반영한 뒤 세그먼터 spec까지 만든다."""
    seed = P.ACTIVE_SEED if P.ACTIVE_SEED is not None else P.FIXED_DEFAULT_SEED
    split_seed = P.ACTIVE_SPLIT_SEED if P.ACTIVE_SPLIT_SEED is not None else P.FIXED_DEFAULT_SEED
    seg_axis = P.FIXED_SEG_AXIS
    axis_cfg = dict(P.ACTIVE_AXIS_CONFIG)
    train_cycle_frac = P.FIXED_TRAIN_CYCLE_FRAC if P.FIXED_TRAIN_CYCLE_FRAC is not None else 1.0
    data_dir = P.ACTIVE_DATA_DIR if P.ACTIVE_DATA_DIR is not None else P.FIXED_CANONICAL_DATA_DIR
    seg_data_dir = P.ACTIVE_SEG_DATA_DIR if P.ACTIVE_SEG_DATA_DIR is not None else P.FIXED_CANONICAL_SEG_DATA_DIR
    if P.ACTIVE_DATA_DIR is not None:
        print(f"[train] data_dir 오버라이드: {P.ACTIVE_DATA_DIR}")
    if P.ACTIVE_SEG_DATA_DIR is not None:
        print(f"[train] seg_data_dir 오버라이드: {P.ACTIVE_SEG_DATA_DIR}")
    beta_min = P.FIXED_BETA_MIN if P.FIXED_BETA_MIN is not None else 0.1
    device_str = P.FIXED_DEVICE or "auto"
    max_epochs_override = P.ACTIVE_MAX_EPOCHS
    patience = P.ACTIVE_PATIENCE if P.ACTIVE_PATIENCE is not None else 60
    batch_size_override = P.ACTIVE_BATCH_SIZE
    tag = P.ACTIVE_P1_TAG
    lambda_l0_override = P.ACTIVE_LAMBDA_L0_OVERRIDE
    l0_warmup_epochs_override = P.FIXED_L0_WARMUP_EPOCHS_OVERRIDE
    l0_norm_constant = P.FIXED_L0_NORM_CONSTANT
    hi_cost_weighted_l0 = P.ACTIVE_HI_COST_WEIGHTED_L0
    val_rmse_epsilon = P.FIXED_VAL_RMSE_EPSILON
    soh_bin_edges = getattr(P, "ACTIVE_SOH_BIN_WEIGHT_EDGES", None)
    if soh_bin_edges is not None:
        soh_bin_edges = sorted(float(e) for e in soh_bin_edges)
    soh_bin_power = getattr(P, "FIXED_SOH_BIN_WEIGHT_POWER", 1.0)
    reg_loss = getattr(P, "ACTIVE_REG_LOSS", "mse")
    if reg_loss not in ("mse", "hl_gauss"):
        raise RuntimeError(f"ACTIVE_REG_LOSS은 'mse' | 'hl_gauss' (받은 값: {reg_loss!r})")
    ckpt_select_rule = getattr(P, "ACTIVE_CKPT_SELECT_RULE", "legacy")
    if ckpt_select_rule not in ("legacy", "tiebreak"):
        raise RuntimeError(f"ACTIVE_CKPT_SELECT_RULE은 'legacy' | 'tiebreak' (받은 값: {ckpt_select_rule!r})")
    warmstart_branch_epoch = getattr(P, "ACTIVE_WARMSTART_BRANCH_EPOCH", None)
    if warmstart_branch_epoch is not None and warmstart_branch_epoch <= 0:
        raise RuntimeError("ACTIVE_WARMSTART_BRANCH_EPOCH은 1 이상이어야 합니다 "
                            f"(받은 값: {warmstart_branch_epoch}).")

    device = _resolve_device(device_str)
    torch.manual_seed(seed)
    np.random.seed(seed)

    cfg = copy.deepcopy(P.P1_MODEL_CONFIG)

    cfg["scenario"] = {"axis": seg_axis, "axis_config": axis_cfg}
    cfg["data"]["split_seed"] = split_seed
    cfg["data"]["train_cycle_frac"] = train_cycle_frac
    cfg["data"]["data_dir"] = data_dir
    cfg["data"]["seg_data_dir"] = seg_data_dir

    reg_cfg = cfg.setdefault("regression", {})
    if P.FIXED_SCEN_K_COUNT is not None: reg_cfg["scen_k_count"] = P.FIXED_SCEN_K_COUNT
    scen_k = reg_cfg.get("scen_k_count", 5)

    spec = get_segmenter(seg_axis, {seg_axis: axis_cfg}).get_spec()

    # 2026-11-03: 분기 전 공유 게이트 수(방향별 2개, t5의 n_gate_groups)가 시나리오 수 이상이면
    # (noscen = chg/dis 2개) 분기는 같은 게이트를 그대로 복제하는 no-op인데, 분기 시점의 옵티마이저
    # 모멘텀 리셋만 남아 nowarm과 결과가 달라졌다(1022_0416 vs 1024_0347: epoch 99까지 로그 동일,
    # epoch 100부터 갈라짐). 이 경우 warmstart를 끄고 nowarm과 완전히 같은 경로로 학습한다.
    if warmstart_branch_epoch is not None and spec.n_scenarios <= 2:
        print(f"[p1v2] warmstart-branch-epoch={warmstart_branch_epoch} 무시: 시나리오 {spec.n_scenarios}개는 "
              f"방향별 공유 게이트 2개와 같아 분기가 no-op이므로 nowarm과 동일하게 학습")
        warmstart_branch_epoch = None

    return SimpleNamespace(
        seed=seed, split_seed=split_seed, tag=tag, device=device, cfg=cfg, spec=spec,
        scen_k=scen_k, beta_min=beta_min,
        max_epochs_override=max_epochs_override, patience=patience,
        batch_size_override=batch_size_override, lambda_l0_override=lambda_l0_override,
        l0_warmup_epochs_override=l0_warmup_epochs_override, l0_norm_constant=l0_norm_constant,
        hi_cost_weighted_l0=hi_cost_weighted_l0,
        val_rmse_epsilon=val_rmse_epsilon,
        soh_bin_edges=soh_bin_edges, soh_bin_power=soh_bin_power, reg_loss=reg_loss,
        ckpt_select_rule=ckpt_select_rule, warmstart_branch_epoch=warmstart_branch_epoch,
    )


def t2_load_pkl_json(args: argparse.Namespace, params: SimpleNamespace) -> SimpleNamespace:
    """2) json 로드 — output_dir를 데이터 로딩 전에 먼저 확정하고(아래
    interaction 자동탐색이 이 경로를 기준으로 하기 때문),
    interaction-json을 3단 우선순위로 resolve해 콘솔에 보여준 뒤, 세그먼트
    데이터셋(train/val/test)을 로드한다."""
    tag, seed = params.tag, params.seed

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        timestamp = datetime.now().strftime("%masks%d_%H%M")
        output_dir = RESULTS_DIR / f"{timestamp}_p1v2_{tag}_seed{seed}"

    interaction_tag = P.FIXED_INTERACTION_TAG or f"{tag}_interaction"
    interaction_auto = output_dir / f"hi_scenario_interaction_{interaction_tag}.json"

    interaction_json = _resolve_interaction_path(
        P.ACTIVE_INTERACTION_JSON, interaction_auto, P.FIXED_LEGACY_V4_INTERACTION_JSON,
    )
    # 데이터 로딩(수 분 소요 가능) 전에 바로 찍는다 — 3단 우선순위(명시값/자동탐색/legacy
    # fallback) 중 어디서 왔는지도 같이 보여줘서, 뭘 쓰는지 학습이 끝날 때까지 안 기다리고
    # 바로 확인할 수 있게 한다(2026-10-02 신설, _path_source는 모듈 상단 함수).
    print(f"[p1v2] interaction-json        : "
          + (f"{interaction_json} "
             f"[{_path_source(interaction_json, P.ACTIVE_INTERACTION_JSON, interaction_auto)}]"
             if interaction_json else "(미사용)"))

    train_ds, val_ds, test_ds, _norm = build_datasets(params.cfg, spec=params.spec)

    return SimpleNamespace(
        output_dir=output_dir, interaction_json=interaction_json,
        train_ds=train_ds, val_ds=val_ds, test_ds=test_ds,
    )


def t3_build_tensor_masks(params: SimpleNamespace, data: SimpleNamespace) -> SimpleNamespace:
    """3) 텐서 마스킹 — interaction.py의 유의성 판정을 shared_hi_mask 텐서로 만든다."""
    shared_hi_mask = None
    if data.interaction_json:
        interaction_data = json.loads(Path(data.interaction_json).read_text(encoding="utf-8"))
        ref_seg_name = params.spec.scenario_names[0]
        ref_cols = get_hi_cols_for_seg(ref_seg_name)
        suffix = f"_{ref_seg_name}"
        concepts_in_order = [c[: -len(suffix)] if c.endswith(suffix) else c for c in ref_cols]
        per_hi = interaction_data["per_hi"]
        shared_hi_mask = torch.tensor(
            [not per_hi.get(c, {"significant": False})["significant"] for c in concepts_in_order],
            dtype=torch.bool,
        )
        n_shared = int(shared_hi_mask.sum().item())
        print(f"[p1v2] interaction-json 적용: {data.interaction_json} "
              f"({n_shared}/{len(shared_hi_mask)}개 HI -> shared_gate, "
              f"{len(shared_hi_mask) - n_shared}개 -> 기존 scen_gates)")

    return SimpleNamespace(shared_hi_mask=shared_hi_mask)


def t4_build_model_and_hparams(params: SimpleNamespace, data: SimpleNamespace, masks: SimpleNamespace) -> SimpleNamespace:
    """4) 모델 선언 및 하이퍼파라미터 세팅 — 배치 로더, SCRModel/SCRLoss, lambda_l0/
    L0 스케줄러, optimizer/scheduler까지 전부 구성한다."""
    cfg = params.cfg
    tr_cfg = cfg["training"]
    if params.batch_size_override is not None:
        print(f"[p1v2] batch_size 오버라이드: {tr_cfg['batch_size']} -> {params.batch_size_override}")
        tr_cfg["batch_size"] = params.batch_size_override
    train_loader = FastTensorLoader(data.train_ds, tr_cfg["batch_size"], shuffle=True)
    val_loader = FastTensorLoader(data.val_ds, tr_cfg["batch_size"], shuffle=False)

    if params.reg_loss == "hl_gauss":
        _set_hl_gauss_cfg(cfg["model"], data.train_ds.target)
    # regression_model은 cfg["model"]에 저장된 값(v4는 항상 "mlp") 그대로 쓴다 — 다른
    # 아키텍처(transformer 등)는 sanity-check용으로만 쓰이던 오버라이드라 제거함.
    # (2026-09-27: with_raw_cnn/with_raw_flat 강제 오버라이드 삭제 — SCRModel이 이제
    # model_cfg에서 두 키를 아예 읽지 않으므로 의미 없는 no-op이었다.)
    p1_model_cfg = dict(cfg["model"])

    model = SCRModel(
        d_head=cfg["model"]["d_head"], dropout=cfg["model"]["dropout"],
        spec=params.spec, model_cfg=p1_model_cfg,
        shared_hi_mask=masks.shared_hi_mask,
        n_gate_groups=(2 if params.warmstart_branch_epoch is not None else None),
    ).to(params.device)
    if params.warmstart_branch_epoch is not None:
        print(f"[p1v2] warmstart-branch-epoch 적용: epoch<{params.warmstart_branch_epoch}까지 "
              f"scen_gates 뱅크 폭 2(방향별 공유 — 충전/방전 각 3개 시나리오가 게이트 1개씩 공유, "
              f"L0/BETA는 절대 epoch 기준 스케줄 그대로 적용) -> epoch "
              f"{params.warmstart_branch_epoch}에 {model.n_scenarios}개로 분기(각자 자기 방향의 "
              f"압력받은 공유 게이트 값으로 초기화, L0/BETA 스케줄은 리셋 없이 계속 이어짐)")

    soh_bin_weights = None
    if params.soh_bin_edges is not None:
        soh_bin_weights = _soh_bin_weights(data.train_ds.target, params.soh_bin_edges, params.soh_bin_power)

    loss_cfg = cfg["loss"]
    loss_fn = SCRLoss(lambda_l0=loss_cfg["lambda_l0"],
                       l0_norm_constant=params.l0_norm_constant,
                       hi_cost_weighted=params.hi_cost_weighted_l0,
                       soh_bin_edges=params.soh_bin_edges,
                       soh_bin_weights=soh_bin_weights,
                       hl_edges=(model.hl_edges.cpu() if model.hl_gauss else None),
                       hl_sigma=cfg["model"].get("hl_sigma"),
                       hl_scale=cfg["model"].get("hl_loss_scale", 1.0)).to(params.device)
    if params.l0_norm_constant is not None:
        print(f"[p1v2] l0-norm-constant 적용: _l0_penalty를 n_scenarios 대신 "
              f"{params.l0_norm_constant}로 나눔")
    print(f"[p1v2] hi-cost-weighted-l0: {params.hi_cost_weighted_l0} "
          f"({'CATEGORY_COSTS 가중' if params.hi_cost_weighted_l0 else '균일 비용 1.0(기본)'})")

    if params.lambda_l0_override is not None:
        loss_cfg["lambda_l0"] = params.lambda_l0_override
        print(f"[p1v2] lambda_l0_override: {params.lambda_l0_override} (yaml 값 무시)")

    epochs = params.max_epochs_override if params.max_epochs_override is not None else tr_cfg["epochs"]
    if params.max_epochs_override is not None:
        print(f"[p1v2] epochs 상한 오버라이드: {tr_cfg['epochs']} -> {epochs}")
    warmup_ep = tr_cfg.get("warmup_epochs", 10)
    if params.l0_warmup_epochs_override is not None:
        loss_cfg["lambda_l0_warmup_epochs"] = params.l0_warmup_epochs_override
        print(f"[p1v2] l0_warmup_epochs_override: {params.l0_warmup_epochs_override} (yaml 값 무시)")
    l0_scheduler = L0LambdaScheduler(target=loss_cfg["lambda_l0"], loss_cfg=loss_cfg, total_epochs=epochs)
    l0_warmup_ep = loss_cfg.get("lambda_l0_warmup_epochs", 50)
    l0_ramp_ep = loss_cfg.get("lambda_l0_ramp_epochs", 50)
    l0_fully_ramped_ep = l0_warmup_ep + l0_ramp_ep  # 이 에폭부터 체크포인트 후보로 인정

    optimizer = torch.optim.AdamW(model.parameters(), lr=tr_cfg["lr"], weight_decay=tr_cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs - warmup_ep, 1), eta_min=1e-6)

    beta_default = 2.0 / 3.0

    return SimpleNamespace(
        tr_cfg=tr_cfg, train_loader=train_loader, val_loader=val_loader, model=model,
        loss_fn=loss_fn, loss_cfg=loss_cfg, epochs=epochs, warmup_ep=warmup_ep,
        l0_scheduler=l0_scheduler, l0_warmup_ep=l0_warmup_ep, l0_ramp_ep=l0_ramp_ep,
        l0_fully_ramped_ep=l0_fully_ramped_ep, optimizer=optimizer, scheduler=scheduler,
        beta_default=beta_default,
    )


def t5_define_output_paths(params: SimpleNamespace, data: SimpleNamespace, hyperparams: SimpleNamespace) -> SimpleNamespace:
    """5) 출력 경로 및 형식 정의 — gates/logs/checkpoints 디렉터리, scenario_spec.json,
    train_log_v2.csv 헤더, config.yaml, 초기 p1v2_summary.json(status=in_progress)까지
    학습 루프 시작 전에 미리 만들어둔다."""
    output_dir = data.output_dir
    (output_dir / "gates").mkdir(parents=True, exist_ok=True)
    (output_dir / "logs").mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / "checkpoints" / "best_by_saturation.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    params.spec.save(output_dir / "scenario_spec.json")

    log_path = output_dir / "logs" / "train_log_v2.csv"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("epoch,lambda_l0,beta,tr_rmse,tr_r2,tr_mse,tr_l0,"
                 "val_rmse,val_r2,n_hi_off,gate_saturation,is_selected\n")

    # 2026-09-18: config.yaml/p1v2_summary.json을 여기(학습 루프 시작 전)에서도 한 번 써둔다
    # — 원래는 학습이 끝난 뒤(맨 아래)에만 썼는데, 여기서 미리 써두면
    # checkpoints/best_by_saturation.pt가 한 번이라도 저장된 시점부터는
    # (=epoch>=l0_fully_ramped_ep 도달) 언제 중단해도 바로 테스트 가능
    # — 맨 아래의 최종 write가 best_epoch/gate_saturation을 채워 그대로 덮어쓰므로 정상
    # 종료 시 동작은 100% 기존과 동일.
    cfg = params.cfg
    cfg.setdefault("data", {})["exclude_stat_leak"] = EXCLUDE_STAT_LEAK
    cfg["data"]["exclude_dqdv_leak"] = EXCLUDE_DQDV_LEAK
    save_config(cfg, output_dir / "config.yaml")
    # 2026-10-20: config.yaml은 "해석된" 설정(P1_MODEL_CONFIG 병합 결과)만 담고,
    # ACTIVE_FROM_STEP/ACTIVE_FORCE_EXTRACT/ACTIVE_WARMSTART_BRANCH_EPOCH처럼 config.yaml에
    # 안 들어가는 parameters.py 최상위 값들은 run 산출물만 보고는 복원이 안 됐다 — 이 run을
    # 만든 parameters.py 원문 전체를 그대로 텍스트 스냅샷으로 남겨서, 나중에 "이 결과가 정확히
    # 어떤 설정에서 나왔는지"를 항상 재구성할 수 있게 한다.
    try:
        (output_dir / "parameters_snapshot.txt").write_text(
            Path(P.__file__).read_text(encoding="utf-8"), encoding="utf-8"
        )
    except OSError as e:
        print(f"[p1v2] [경고] parameters_snapshot.txt 저장 실패(학습은 계속 진행): {e}")
    _early_summary = {
        "tag": params.tag, "seed": params.seed, "split_seed": params.split_seed,
        "lambda_l0_used": hyperparams.loss_cfg["lambda_l0"],
        "lambda_l0_warmup_epochs_used": hyperparams.l0_warmup_ep,
        "selected_epoch": None, "gate_saturation": None,  # 아직 모름 -- 학습 끝나면 채워짐
        "beta_min": params.beta_min, "l0_fully_ramped_epoch": hyperparams.l0_fully_ramped_ep,
        "output_dir": str(output_dir),
        "n_hi": N_HI, "exclude_stat_leak": EXCLUDE_STAT_LEAK, "exclude_dqdv_leak": EXCLUDE_DQDV_LEAK,
        "synergy_groups_json": None,  # v0~v2 하위호환용 고정 필드(아래 최종 write와 동일)
        "interaction_json": data.interaction_json,
        "l0_norm_constant": params.l0_norm_constant,
        "hi_cost_weighted_l0": params.hi_cost_weighted_l0,
        "warmstart_branch_epoch": params.warmstart_branch_epoch,
        "soh_bin_edges": params.soh_bin_edges, "soh_bin_power": params.soh_bin_power,
        "reg_loss": params.reg_loss,
        "ckpt_select_rule": params.ckpt_select_rule,
        "status": "in_progress",  # 최종 write에서는 이 키가 아예 빠짐(=완료) -- get()으로만 읽는
            # 기존 소비자(test.py 등)에는 영향 없음
    }
    (output_dir / "p1v2_summary.json").write_text(
        json.dumps(_early_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return SimpleNamespace(ckpt_path=ckpt_path, log_path=log_path)


def t6_run_training_loop(params: SimpleNamespace, hyperparams: SimpleNamespace, paths: SimpleNamespace) -> SimpleNamespace:
    """6) 학습 에포크 반복문 — Stage1(L0 완전 램프 이후 val_rmse 우선 + gate_saturation
    fallback 체크포인트 선택)/Stage2(temperature annealing) 적용 메인 루프."""
    device = params.device
    tr_cfg = hyperparams.tr_cfg
    model = hyperparams.model
    loss_fn = hyperparams.loss_fn
    optimizer = hyperparams.optimizer
    scheduler = hyperparams.scheduler
    train_loader = hyperparams.train_loader
    val_loader = hyperparams.val_loader
    warmup_ep = hyperparams.warmup_ep
    l0_scheduler = hyperparams.l0_scheduler
    l0_warmup_ep = hyperparams.l0_warmup_ep
    l0_ramp_ep = hyperparams.l0_ramp_ep
    l0_fully_ramped_ep = hyperparams.l0_fully_ramped_ep
    beta_default = hyperparams.beta_default
    beta_min = params.beta_min
    epochs = hyperparams.epochs
    ckpt_path = paths.ckpt_path
    log_path = paths.log_path
    warmstart_T = params.warmstart_branch_epoch  # None(기본)이면 아래 로직이 전부 기존과 동일

    best_sat = float("inf")  # 2026-09-18부터 1순위 아님 — val_rmse가 epsilon 이내 동률일 때만 tie-break
    best_val_rmse = float("inf")  # 2026-09-18부터 체크포인트 선택 1순위(--val-rmse-epsilon)
    best_epoch = -1
    no_improve = 0  # L0 완전 램프 이후, best 갱신 없이 지난 에폭 수

    for epoch in trange(epochs, desc=f"[p1v2:{params.tag}] seed={params.seed}"):
        if epoch < warmup_ep:
            lr = tr_cfg["lr"] * (epoch + 1) / warmup_ep
            for pg in optimizer.param_groups:
                pg["lr"] = lr

        # 웜스타트 후 분기(2026-10-10 복원, ACTIVE_WARMSTART_BRANCH_EPOCH): epoch==T에
        # 공유 게이트(방향별 공유면 2개, n_gate_groups=1이면 1개)를 n_scenarios개로
        # 복제해 분기하고, 그 파라미터만 옵티마이저 모멘텀을 리셋한다(다른 모든 파라미터의
        # 옵티마이저 상태는 그대로 이어짐).
        if warmstart_T is not None and epoch == warmstart_T:
            _n_groups_before = model.n_gate_groups  # branch_scen_gates()가 이걸 None으로 바꾸므로 미리 기록
            old_gate_params, new_gate_params = model.branch_scen_gates()
            old_ids = {id(p) for p in old_gate_params}
            for group in optimizer.param_groups:
                group["params"] = [p for p in group["params"] if id(p) not in old_ids]
            for p in list(optimizer.state.keys()):
                if id(p) in old_ids:
                    del optimizer.state[p]
            optimizer.param_groups[0]["params"].extend(new_gate_params)
            tqdm_write(f"[p1v2] warmstart-branch: epoch {epoch}에 scen_gates {_n_groups_before} -> "
                       f"{model.n_scenarios}개로 분기, 옵티마이저 모멘텀 리셋")

        # 2026-10-11: L0 warmup/ramp·BETA anneal은 warmstart_T와 무관하게 항상 절대
        # epoch 기준 단일 스케줄을 따른다(브랜치 시점에 리셋하지 않음) — 원래는 epoch<T
        # 동안 L0=0 고정, epoch>=T부터 T를 새 0으로 삼아 warmup/ramp를 처음부터
        # 재시작했으나, 분기(branch_scen_gates) 자체가 이미 옵티마이저 모멘텀 리셋이라는
        # 불연속을 주는데 거기에 "압력 0에서 재시작"까지 겹치면 분기 직후 시나리오별
        # 게이트가 사실상 콜드 스타트로 다시 스스로를 솎아내야 했다(실측: warmstart=150이
        # warmstart 없는 즉시분기보다도 noscen 대비 더 나빴음). 이 변경으로 공유 게이트
        # 구간(epoch<T)도 절대 epoch 기준 압력을 그대로 받고, branch_scen_gates()가 이미
        # 압력받은 공유 게이트 값을 시나리오별 게이트로 복제하므로 분기 직후에도 압력
        # 수준이 끊기지 않는다. warmstart_T=None이면 기존과 100% 동일(eff_epoch=epoch).
        eff_l0 = l0_scheduler.get(epoch)
        if epoch < l0_warmup_ep:
            beta_now = beta_default
        elif epoch < l0_fully_ramped_ep:
            frac = (epoch - l0_warmup_ep) / max(l0_ramp_ep, 1)
            beta_now = beta_default + (beta_min - beta_default) * frac
        else:
            beta_now = beta_min
        loss_fn.lambda_l0 = eff_l0
        for gate in model.scen_gates:
            gate.BETA = beta_now

        # ---- train epoch ----
        model.train()
        tr_preds, tr_targets = [], []
        tr_mse_sum = tr_l0_sum = 0.0
        n_batches = 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            out = model(batch)
            losses = loss_fn(out, batch, model)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tr_cfg.get("grad_clip", 1.0))
            optimizer.step()
            tr_preds.append(out["cap_pred"].detach().cpu())
            tr_targets.append(batch["target"].cpu())
            # epoch별 손실 항 비중 플롯(loss_curves.png)용 — 배치 평균으로 집계
            tr_mse_sum += losses["mse"].item()
            tr_l0_sum += losses["l0"].item()
            n_batches += 1
        tr_p, tr_t = torch.cat(tr_preds).numpy(), torch.cat(tr_targets).numpy()
        tr_rmse_v, tr_r2_v = float(_rmse(tr_t, tr_p)), float(_r2(tr_t, tr_p))
        tr_mse_v = tr_mse_sum / n_batches
        tr_l0_v = tr_l0_sum / n_batches

        if epoch >= warmup_ep:
            scheduler.step()

        # ---- val epoch ----
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                out = model(batch)
                val_preds.append(out["cap_pred"].cpu())
                val_targets.append(batch["target"].cpu())
        val_p, val_t = torch.cat(val_preds).numpy(), torch.cat(val_targets).numpy()
        val_rmse_v, val_r2_v = float(_rmse(val_t, val_p)), float(_r2(val_t, val_p))

        sat = _gate_saturation_fraction(model)
        n_hi_off_v = _mean_off_hi_count(model)

        # Stage1: 체크포인트 선택 = "L0가 완전히 램프된 이후" 구간에서 val_rmse 우선,
        # sat은 fallback(2026-09-18, 기준 변경 — 기존 sat-1순위 방식은 docs 2026-09-04
        # 결정 참고). val_rmse가 best보다 --val-rmse-epsilon **이상** 좋아지면 그 epoch을
        # "진짜 개선"으로 채택하고, 그게 아니면(개선폭이 epsilon 미만이거나 오히려 나빠져도)
        # sat이 best보다 낮은 epoch을 채택한다 — epoch마다 val_rmse가 수백 분의 1 수준으로
        # 출렁이는데(실측 표준편차 ~0.00025) 매번 그 노이즈만으로 best가 계속 갈아치워지는
        # 걸 막으면서도, sat이 실제로 더 낮아진(게이트가 더 이산화된) epoch은 val_rmse가
        # 다소 나빠도 놓치지 않기 위함.
        is_selected = False
        # 2026-10-11: L0 스케줄이 더 이상 branch 시점에 리셋되지 않으므로(위 변경 참고)
        # "완전히 램프된 에폭"은 절대 l0_fully_ramped_ep 그대로. 다만 branch가 그보다
        # 늦게 일어나는 경우(T > l0_fully_ramped_ep)까지 대비해, 분기 이전(아직 공유
        # 게이트 상태) 체크포인트는 후보에서 제외하도록 T와 max를 취한다.
        _l0_fully_ramped_ep_eff = max(warmstart_T or 0, l0_fully_ramped_ep)
        if epoch >= _l0_fully_ramped_ep_eff:
            rmse_diff = val_rmse_v - best_val_rmse
            if params.ckpt_select_rule == "tiebreak":
                # 2026-11-05: legacy는 sat이 조금만 낮아도 val이 얼마나 나빠졌든 선택하고 best_val_rmse를
                # 그 나쁜 값으로 덮어써 기준이 계속 느슨해졌다(1029_0347: 선택 59회 중 22회가 val 악화,
                # 최종 val 0.01431 vs 램프 후 최소 0.01414). 위 best_sat 주석의 원래 의도대로 sat은
                # ε 이내 동률에서만 tie-break로 쓰고, best_val_rmse는 최솟값만 유지한다.
                is_better = (rmse_diff <= -params.val_rmse_epsilon) or (
                    abs(rmse_diff) < params.val_rmse_epsilon and sat < best_sat)
            else:
                is_better = (rmse_diff <= -params.val_rmse_epsilon) or (sat < best_sat)
            if is_better:
                best_sat = sat
                best_val_rmse = (min(best_val_rmse, val_rmse_v) if params.ckpt_select_rule == "tiebreak"
                                 else val_rmse_v)
                best_epoch = epoch
                is_selected = True
                no_improve = 0
                torch.save({"model_state": model.state_dict(), "epoch": epoch, "gate_saturation": sat,
                            "val_rmse": val_rmse_v}, ckpt_path)
            else:
                no_improve += 1

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"{epoch+1},{eff_l0:.6f},{beta_now:.4f},"
                    f"{tr_rmse_v:.6f},{tr_r2_v:.6f},{tr_mse_v:.6f},{tr_l0_v:.6f},"
                    f"{val_rmse_v:.6f},{val_r2_v:.6f},{n_hi_off_v:.3f},"
                    f"{sat:.6f},{int(is_selected)}\n")

        if (epoch + 1) % 10 == 0 or is_selected:
            _msg = (f"epoch {epoch+1:4d}  lambda_l0={eff_l0:.4f}  beta={beta_now:.3f}  "
                    f"tr_r2={tr_r2_v:.4f}  val_r2={val_r2_v:.4f}  sat={sat:.3f}")
            tqdm_write(_msg + (" *selected*" if is_selected else ""))

        # 조기종료: best 갱신 없이 --patience 에폭이 지나면 중단. 이후 남은 에폭을
        # 더 돌아도 이미 저장된 best 체크포인트가 바뀌지 않으므로(항상 진짜 best만
        # 저장) 결과에는 영향 없이 시간만 절약된다 — SCRTrainer의 patience와 동일 원리.
        if params.patience > 0 and no_improve >= params.patience:
            best_ep_str = str(best_epoch + 1) if best_epoch >= 0 else "없음(한 번도 개선 안 됨)"
            tqdm_write(f"[p1v2] 조기종료: epoch {epoch+1} (best epoch={best_ep_str}, "
                       f"{params.patience}에폭 연속 val_rmse/sat 개선 없음)")
            break

    if best_epoch < 0:
        tqdm_write("[p1v2] 경고: L0 완전 램프 이후 구간에서 val_rmse/sat이 한 번도 개선되지 않음 — "
                   "마지막으로 돈 에폭을 그대로 채택합니다(epochs를 늘리거나 beta_min을 더 낮춰보세요).")
        torch.save({"model_state": model.state_dict(), "epoch": epoch, "gate_saturation": sat,
                    "val_rmse": val_rmse_v}, ckpt_path)
        best_epoch = epoch

    return SimpleNamespace(best_epoch=best_epoch, best_sat=best_sat)


def t7_save_results(params: SimpleNamespace, data: SimpleNamespace, hyperparams: SimpleNamespace,
                     paths: SimpleNamespace, loop: SimpleNamespace) -> None:
    """7) 결과 저장 — 최종 선택된 체크포인트를 복원해 게이트 JSON/플롯을 저장하고,
    최종 p1v2_summary.json(status 키 없음=완료)을 덮어쓴다."""
    ckpt_path = paths.ckpt_path
    model = hyperparams.model
    spec = params.spec
    output_dir = data.output_dir

    # ---- 최종 선택 체크포인트 복원 후 게이트 JSON 저장 (기존 함수 그대로 재사용) ----
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # raw HI(x_hi) 랭킹 저장.
    hi_cols_ref = get_hi_cols_for_seg("dis_hi")
    hi_cols_by_seg = {s: get_hi_cols_for_seg(spec.scenario_names[s]) for s in range(spec.n_scenarios)}
    _save_scen_masks_with_shared(model, output_dir / "gates" / "regression_HIs.json", hi_cols_by_seg)
    _save_effective_regression_his(model, output_dir / "gates" / "regression_effective_HIs.json", hi_cols_by_seg)

    _plot_gate_probs(
        model, output_dir / "gates" / "gate_probs.png", hi_cols_ref, params.scen_k,
    )
    _plot_loss_curves(paths.log_path, output_dir / "logs" / "loss_curves.png")

    # config.yaml은 학습 루프 시작 전에 이미 써둠(t5_define_output_paths 참고) — cfg가 그
    # 이후 안 바뀌므로 여기서 다시 쓸 필요 없음.
    summary = {
        "tag": params.tag, "seed": params.seed, "split_seed": params.split_seed,
        "lambda_l0_used": hyperparams.loss_cfg["lambda_l0"],
        "lambda_l0_warmup_epochs_used": hyperparams.l0_warmup_ep,
        "selected_epoch": loop.best_epoch, "gate_saturation": loop.best_sat,
        "beta_min": params.beta_min, "l0_fully_ramped_epoch": hyperparams.l0_fully_ramped_ep,
        "output_dir": str(output_dir),
        "n_hi": N_HI, "exclude_stat_leak": EXCLUDE_STAT_LEAK, "exclude_dqdv_leak": EXCLUDE_DQDV_LEAK,
        "synergy_groups_json": None,  # v0~v2 그룹 게이트 스키마 하위호환용 고정 필드
            # (과거 run과 같은 스키마 유지) — v4는 interaction_json(shared_gate)으로 대체돼 이 트레이너
            # 자체는 더 이상 만들지 않는다(2026-09-24 로직 제거).
        "interaction_json": data.interaction_json,
        "l0_norm_constant": params.l0_norm_constant,
        "hi_cost_weighted_l0": params.hi_cost_weighted_l0,
        "warmstart_branch_epoch": params.warmstart_branch_epoch,
        "soh_bin_edges": params.soh_bin_edges, "soh_bin_power": params.soh_bin_power,
        "reg_loss": params.reg_loss,
        "ckpt_select_rule": params.ckpt_select_rule,
    }
    (output_dir / "p1v2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[p1v2] 선택된 epoch={loop.best_epoch} (gate_saturation={loop.best_sat:.4f})")
    print(f"[p1v2] run dir: {output_dir}")


def main() -> None:
    args = _parse_args()
    params = t1_set_params_and_config()
    data = t2_load_pkl_json(args, params)
    masks = t3_build_tensor_masks(params, data)
    hyperparams = t4_build_model_and_hparams(params, data, masks)
    paths = t5_define_output_paths(params, data, hyperparams)
    loop = t6_run_training_loop(params, hyperparams, paths)
    t7_save_results(params, data, hyperparams, paths, loop)


if __name__ == "__main__":
    main()
