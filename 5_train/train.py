"""Step 5: 방향 게이트와 회귀 헤드를 함께 학습한다.

모델은 방향별(충전/방전) HardConcrete 게이트로 HI를 고르고, 회귀 헤드 하나로 SOH를 예측한다.
손실은 MSE + lambda_l0 * L0 페널티다. L0 페널티는 열린 게이트 확률의 합이다.

설정은 전부 parameters.py에서 읽는다. CLI 인자는 실험 폴더를 정하는 --output-dir 하나다.

main의 흐름:
  1. t1_set_params_and_config: parameters.py 값을 모으고 cfg와 spec을 만든다.
  2. t2_load_pkl_json: 실험 폴더를 정하고 train/val/test 데이터셋을 읽는다.
  3. t4_build_model_and_hparams: 로더, 모델, 손실, L0 스케줄러, 옵티마이저를 만든다.
  4. t5_define_output_paths: 출력 폴더와 로그 헤더, config.yaml, 진행 중 요약을 만든다.
  5. t6_run_training_loop: 에폭을 돌며 체크포인트를 고른다.
  6. t7_save_results: 고른 체크포인트를 되읽어 게이트 JSON, 그림, 최종 요약을 저장한다.
함수 이름의 번호에 t3은 없다.

학습 루프의 일정(parameters.py 기본값 기준, 에폭은 0부터 센다):
  - 에폭 0~49(L0 워밍업): lambda_l0 = 0, 게이트 온도 beta = 2/3.
  - 에폭 50~149(증가 구간): lambda_l0가 0에서 목표값까지, beta가 2/3에서 beta_min(0.1)까지
    선형으로 움직인다.
  - 에폭 150~: lambda_l0 = 목표값, beta = beta_min. 이 구간의 에폭만 체크포인트 후보다.
자세한 규칙은 t6_run_training_loop의 주석에 있다.

사용 예:
    python 5_train/train.py
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# parameters, common, models, datasets, training, utils는 pip install -e .로 설치돼 있어
# sys.path를 건드리지 않아도 import된다(pyproject.toml).

# Windows 콘솔이 cp949이면 대시 같은 특수문자를 print할 때 UnicodeEncodeError가 난다.
# 표준 출력과 오류 출력을 UTF-8로 바꿔 둔다.
for _stream in (sys.stdout, sys.stderr):
    if getattr(_stream, "encoding", "").lower() not in ("utf-8", "utf8"):
        try:
            _stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

import numpy as np
import torch

from utils.io_utils import save_config  # noqa: E402
from utils.hi_schema import N_HI, get_hi_cols_for_seg, get_native_hi_cols, EXCLUDE_STAT_LEAK, EXCLUDE_DQDV_LEAK  # noqa: E402
from utils.metrics import rmse as _rmse, r2 as _r2  # noqa: E402
from utils.tqdm_utils import trange, write as tqdm_write  # noqa: E402
from datasets.segment_dataset import build_datasets, FastTensorLoader  # noqa: E402
from models.scr_model import SCRModel  # noqa: E402
from training.scr_loss import SCRLoss  # noqa: E402
from training.l0_scheduler import L0LambdaScheduler  # noqa: E402
from common.scenario import get_segmenter  # noqa: E402

# 게이트 확률 JSON 저장은 model_lib/utils/gate_io.py가 맡는다.
from utils.gate_io import (  # noqa: E402
    save_scen_masks_to_json, save_effective_regression_his,
)
# 그림은 같은 폴더의 plot.py가 그린다.
from plot import plot_loss_curves, plot_gate_probs  # noqa: E402
import parameters as P  # noqa: E402  실행 설정은 전부 여기서 읽는다

# --output-dir 없이 단독 실행할 때만 쓰는 기본 위치다. run_pipeline.py의 P1V2_RUNS_DIR과 같은
# 경로이고, 파이프라인은 항상 --output-dir을 넘긴다.
RESULTS_DIR = PROJECT_ROOT / "model_lib" / "results" / "p1v2_runs"


def _parse_args() -> argparse.Namespace:
    """--output-dir 하나만 받는다. 나머지 설정은 parameters.py에서 읽는다."""
    p = argparse.ArgumentParser(description="Phase1 v2 — 체크포인트 기준 변경 + temperature annealing")
    p.add_argument("--output-dir", default=None, dest="output_dir",
                   help="run 산출물(gates/checkpoints/logs/config.yaml 등)을 저장할 폴더를 "
                        "직접 지정 — 주어지면 이 경로를 그대로 쓰고, RESULTS_DIR 밑에 "
                        "{timestamp}_p1v2_{tag}_seed{seed} 폴더를 새로 만들지 않는다. "
                        "run_pipeline.py가 평가 산출물과 같은 "
                        "폴더에 학습 결과를 모으려고 씀. 단독 실행 시 "
                        "기본(미지정)이면 기존과 100%% 동일하게 타임스탬프 폴더를 새로 만든다.")
    return p.parse_args()


def _resolve_device(s: str) -> torch.device:
    """"auto"면 cuda가 있을 때 cuda, 없으면 cpu를 고른다."""
    if s == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(s)


def _gate_saturation_fraction(model: SCRModel) -> float:
    """게이트 확률이 0.1 초과 0.9 미만인 게이트의 비율을 돌려준다.

    두 방향 게이트의 모든 HI를 합쳐서 센다. 값이 낮을수록 게이트가 0이나 1 쪽으로 확실히
    갈린 것이다. 로그와 체크포인트에는 gate_saturation이라는 이름으로 기록된다.
    model.scen_gates는 방향 게이트 목록이다. 이름은 체크포인트 키에 맞춰 남긴 옛 형식이다.
    """
    gates = list(model.scen_gates)
    probs = [gate.gate_prob().detach().cpu() for gate in gates]
    p = torch.cat(probs)
    return float(((p > 0.1) & (p < 0.9)).float().mean().item())


def _mean_off_hi_count(model: SCRModel) -> float:
    """게이트 확률이 0.5 이하인 HI 개수를 방향별로 세어 두 방향의 평균을 돌려준다.

    로그의 n_hi_off 열이 되고 loss_curves.png의 세 번째 그림에 쓰인다. 게이트 파라미터만으로
    계산하므로 데이터를 통과시키지 않는다.
    """
    off_counts = []
    for s in range(model.n_scenarios):
        full_prob = model.scen_gates[s].gate_prob().detach().cpu()
        off_counts.append(int((full_prob <= 0.5).sum().item()))
    return float(sum(off_counts) / len(off_counts))


def t1_set_params_and_config() -> SimpleNamespace:
    """parameters.py의 실행 값을 모으고 cfg와 세그먼터 spec을 만든다.

    cfg는 P.P1_MODEL_CONFIG의 사본에 축 설정, 분할 시드, 데이터 경로를 채운 것이다.
    torch와 numpy의 난수 시드도 여기서 고정한다.
    """
    seed = P.ACTIVE_SEED if P.ACTIVE_SEED is not None else P.FIXED_DEFAULT_SEED
    split_seed = P.ACTIVE_SPLIT_SEED if P.ACTIVE_SPLIT_SEED is not None else P.FIXED_DEFAULT_SEED
    seg_axis = P.FIXED_SEG_AXIS
    axis_cfg = dict(P.ACTIVE_AXIS_CONFIG)
    train_cycle_frac = P.FIXED_TRAIN_CYCLE_FRAC if P.FIXED_TRAIN_CYCLE_FRAC is not None else 1.0
    data_dir = P.ACTIVE_DATA_DIR
    seg_data_dir = P.ACTIVE_SEG_DATA_DIR
    print(f"[train] data_dir: {data_dir}")
    print(f"[train] seg_data_dir: {seg_data_dir}")
    beta_min = P.FIXED_BETA_MIN if P.FIXED_BETA_MIN is not None else 0.1
    device_str = P.FIXED_DEVICE or "auto"
    max_epochs_override = P.ACTIVE_MAX_EPOCHS
    patience = P.ACTIVE_PATIENCE if P.ACTIVE_PATIENCE is not None else 60
    batch_size_override = P.ACTIVE_BATCH_SIZE
    tag = P.ACTIVE_P1_TAG
    lambda_l0_override = P.ACTIVE_LAMBDA_L0_OVERRIDE
    l0_warmup_epochs_override = P.FIXED_L0_WARMUP_EPOCHS_OVERRIDE
    l0_norm_constant = P.FIXED_L0_NORM_CONSTANT
    val_rmse_epsilon = P.FIXED_VAL_RMSE_EPSILON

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

    return SimpleNamespace(
        seed=seed, split_seed=split_seed, tag=tag, device=device, cfg=cfg, spec=spec,
        scen_k=scen_k, beta_min=beta_min,
        max_epochs_override=max_epochs_override, patience=patience,
        batch_size_override=batch_size_override, lambda_l0_override=lambda_l0_override,
        l0_warmup_epochs_override=l0_warmup_epochs_override, l0_norm_constant=l0_norm_constant,
        val_rmse_epsilon=val_rmse_epsilon,
    )


def t2_load_pkl_json(args: argparse.Namespace, params: SimpleNamespace) -> SimpleNamespace:
    """실험 폴더를 정하고 세그먼트 데이터셋(train/val/test)을 읽는다.

    --output-dir이 없으면 RESULTS_DIR 아래에 "월일_시분_p1v2_태그_seed시드" 폴더를 쓴다.
    """
    tag, seed = params.tag, params.seed

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        timestamp = datetime.now().strftime("%m%d_%H%M")
        output_dir = RESULTS_DIR / f"{timestamp}_p1v2_{tag}_seed{seed}"

    train_ds, val_ds, test_ds, _norm = build_datasets(params.cfg, spec=params.spec)

    return SimpleNamespace(
        output_dir=output_dir,
        train_ds=train_ds, val_ds=val_ds, test_ds=test_ds,
    )


def t4_build_model_and_hparams(params: SimpleNamespace, data: SimpleNamespace) -> SimpleNamespace:
    """배치 로더, 모델, 손실, L0 스케줄러, 옵티마이저, 학습률 스케줄러를 만든다.

    parameters.py의 오버라이드(배치 크기, lambda_l0, 최대 에폭, L0 워밍업 에폭)가 있으면
    cfg 값 대신 쓴다.

    Returns:
        학습 루프가 쓰는 객체와 값의 묶음. l0_warmup_ep는 lambda_l0가 0인 에폭 수,
        l0_ramp_ep는 선형 증가 구간의 길이, l0_fully_ramped_ep는 둘의 합이다.
    """
    cfg = params.cfg
    tr_cfg = cfg["training"]
    if params.batch_size_override is not None:
        print(f"[train] batch_size 오버라이드: {tr_cfg['batch_size']} -> {params.batch_size_override}")
        tr_cfg["batch_size"] = params.batch_size_override
    train_loader = FastTensorLoader(data.train_ds, tr_cfg["batch_size"], shuffle=True)
    val_loader = FastTensorLoader(data.val_ds, tr_cfg["batch_size"], shuffle=False)

    # 회귀 헤드 종류(regression_model)는 cfg["model"]의 값을 그대로 쓴다.
    p1_model_cfg = dict(cfg["model"])

    model = SCRModel(
        d_head=cfg["model"]["d_head"], dropout=cfg["model"]["dropout"],
        spec=params.spec, model_cfg=p1_model_cfg,
    ).to(params.device)
    loss_cfg = cfg["loss"]
    # 여기서 넘기는 lambda_l0는 자리만 채운다. 학습 루프가 에폭마다 loss_fn.lambda_l0를 덮어쓴다.
    loss_fn = SCRLoss(lambda_l0=loss_cfg["lambda_l0"],
                       l0_norm_constant=params.l0_norm_constant).to(params.device)
    if params.l0_norm_constant is not None:
        print(f"[train] l0-norm-constant 적용: _l0_penalty를 n_scenarios 대신 "
              f"{params.l0_norm_constant}로 나눔")

    if params.lambda_l0_override is not None:
        loss_cfg["lambda_l0"] = params.lambda_l0_override
        print(f"[train] lambda_l0_override: {params.lambda_l0_override} (P1_MODEL_CONFIG 값 대신 사용)")

    epochs = params.max_epochs_override if params.max_epochs_override is not None else tr_cfg["epochs"]
    if params.max_epochs_override is not None:
        print(f"[train] epochs 상한 오버라이드: {tr_cfg['epochs']} -> {epochs}")
    warmup_ep = tr_cfg.get("warmup_epochs", 10)
    if params.l0_warmup_epochs_override is not None:
        loss_cfg["lambda_l0_warmup_epochs"] = params.l0_warmup_epochs_override
        print(f"[train] l0_warmup_epochs_override: {params.l0_warmup_epochs_override} (P1_MODEL_CONFIG 값 대신 사용)")
    # lambda_l0 일정. loss_cfg["lambda_l0_schedule"]이 "delayed_warmup"이면 워밍업 동안 0이고
    # 그 뒤 증가 구간에 걸쳐 목표값까지 선형으로 오른다. "none"이거나 목표값이 0이면 처음부터 목표값이다.
    l0_scheduler = L0LambdaScheduler(target=loss_cfg["lambda_l0"], loss_cfg=loss_cfg)
    l0_warmup_ep = loss_cfg.get("lambda_l0_warmup_epochs", 50)
    l0_ramp_ep = loss_cfg.get("lambda_l0_ramp_epochs", 50)
    # 이 에폭부터 체크포인트 후보다. beta 감쇠도 같은 두 값을 쓰므로 lambda_l0 일정이 "none"이어도
    # beta 감쇠와 후보 시작 에폭은 그대로다.
    l0_fully_ramped_ep = l0_warmup_ep + l0_ramp_ep

    # 학습률: 처음 warmup_ep 에폭은 학습 루프가 선형으로 올리고, 그 뒤는 코사인으로 1e-6까지 내린다.
    optimizer = torch.optim.AdamW(model.parameters(), lr=tr_cfg["lr"], weight_decay=tr_cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs - warmup_ep, 1), eta_min=1e-6)

    # 게이트 온도 beta의 시작값. HardConcreteGate.BETA의 기본값과 같다.
    beta_default = 2.0 / 3.0

    return SimpleNamespace(
        tr_cfg=tr_cfg, train_loader=train_loader, val_loader=val_loader, model=model,
        loss_fn=loss_fn, loss_cfg=loss_cfg, epochs=epochs, warmup_ep=warmup_ep,
        l0_scheduler=l0_scheduler, l0_warmup_ep=l0_warmup_ep, l0_ramp_ep=l0_ramp_ep,
        l0_fully_ramped_ep=l0_fully_ramped_ep, optimizer=optimizer, scheduler=scheduler,
        beta_default=beta_default,
    )


def t5_define_output_paths(params: SimpleNamespace, data: SimpleNamespace, hyperparams: SimpleNamespace) -> SimpleNamespace:
    """학습 전에 출력 폴더와 설정 파일을 만든다.

    만드는 것: gates/, logs/, checkpoints/ 폴더, scenario_spec.json, logs/train_log_v2.csv의
    헤더, config.yaml, parameters_snapshot.txt, 진행 중 표시가 붙은 p1v2_summary.json.

    Returns:
        ckpt_path(checkpoints/best_by_saturation.pt)와 log_path.
    """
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

    # config.yaml과 요약을 학습 전에 써 둔다. 체크포인트가 한 번이라도 저장된 뒤에는 학습을
    # 중간에 멈춰도 test.py로 바로 평가할 수 있다. 요약은 t7_save_results가 최종값으로 덮어쓴다.
    cfg = params.cfg
    cfg.setdefault("data", {})["exclude_stat_leak"] = EXCLUDE_STAT_LEAK
    cfg["data"]["exclude_dqdv_leak"] = EXCLUDE_DQDV_LEAK
    save_config(cfg, output_dir / "config.yaml")
    # config.yaml에는 cfg에 들어간 값만 남는다. ACTIVE_FROM_STEP처럼 cfg 밖에 있는 parameters.py
    # 값까지 되짚을 수 있도록 parameters.py 원문을 통째로 복사해 둔다.
    try:
        (output_dir / "parameters_snapshot.txt").write_text(
            Path(P.__file__).read_text(encoding="utf-8"), encoding="utf-8"
        )
    except OSError as e:
        print(f"[train] [경고] parameters_snapshot.txt 저장 실패(학습은 계속 진행): {e}")
    _early_summary = {
        "tag": params.tag, "seed": params.seed, "split_seed": params.split_seed,
        "lambda_l0_used": hyperparams.loss_cfg["lambda_l0"],
        "lambda_l0_warmup_epochs_used": hyperparams.l0_warmup_ep,
        "selected_epoch": None, "gate_saturation": None,  # 학습이 끝나면 채워진다
        "beta_min": params.beta_min, "l0_fully_ramped_epoch": hyperparams.l0_fully_ramped_ep,
        "output_dir": str(output_dir),
        "n_hi": N_HI, "exclude_stat_leak": EXCLUDE_STAT_LEAK, "exclude_dqdv_leak": EXCLUDE_DQDV_LEAK,
        "l0_norm_constant": params.l0_norm_constant,
        "status": "in_progress",  # 최종 요약에는 이 키가 없다. 키가 없으면 학습이 끝난 run이다.
    }
    (output_dir / "p1v2_summary.json").write_text(
        json.dumps(_early_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return SimpleNamespace(ckpt_path=ckpt_path, log_path=log_path)


def t6_run_training_loop(params: SimpleNamespace, hyperparams: SimpleNamespace, paths: SimpleNamespace) -> SimpleNamespace:
    """에폭을 돌며 학습하고, 검증 결과로 체크포인트를 골라 저장한다.

    에폭마다 하는 일:
      1. 학습률, lambda_l0, 게이트 온도 beta를 그 에폭 값으로 맞춘다.
      2. 학습 데이터로 한 바퀴 학습하고 검증 데이터로 RMSE와 R2를 잰다.
      3. 게이트 상태(sat, n_hi_off)를 잰다.
      4. L0 증가 구간이 끝난 에폭이면 체크포인트 선택 규칙을 적용한다.
      5. 로그 한 줄을 쓰고 조기종료를 판단한다.
    일정과 선택 규칙의 세부는 본문 주석에 있다.

    Returns:
        best_epoch(0부터 센 선택 에폭)와 best_sat(선택 에폭의 게이트 포화도).
    """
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

    best_sat = float("inf")  # 마지막으로 선택한 에폭의 sat. val_rmse가 동률일 때만 비교에 쓴다
    best_val_rmse = float("inf")  # 지금까지 선택한 에폭의 val_rmse 최솟값. 선택의 1순위 기준이다
    best_epoch = -1  # 0부터 센 선택 에폭. -1이면 아직 선택이 없다
    no_improve = 0  # 후보 구간에서 선택 없이 연속으로 지난 에폭 수

    for epoch in trange(epochs, desc=f"[p1v2:{params.tag}] seed={params.seed}"):
        # 학습률 워밍업: 처음 warmup_ep 에폭 동안 lr/warmup_ep에서 lr까지 선형으로 올린다.
        if epoch < warmup_ep:
            lr = tr_cfg["lr"] * (epoch + 1) / warmup_ep
            for pg in optimizer.param_groups:
                pg["lr"] = lr

        # lambda_l0 일정(delayed_warmup):
        #   epoch < l0_warmup_ep           -> 0. 게이트가 MSE만으로 먼저 자리를 잡는다.
        #   그 뒤 l0_ramp_ep 에폭           -> 목표값 * (epoch - l0_warmup_ep) / l0_ramp_ep
        #   epoch >= l0_fully_ramped_ep    -> 목표값
        eff_l0 = l0_scheduler.get(epoch)
        # 게이트 온도 beta 일정. lambda_l0와 같은 구간을 쓴다.
        #   워밍업 구간 -> 2/3, 증가 구간 -> 2/3에서 beta_min까지 선형 감소, 그 뒤 -> beta_min
        # beta가 작을수록 학습 중 뽑히는 게이트 값이 0이나 1에 가깝게 몰린다. gate_prob 식에도 beta가
        # 들어가므로 같은 log_alpha라도 beta가 내려가면 gate_prob와 L0 페널티가 함께 작아진다.
        # 평가 모드의 열림 판정은 log_alpha만 보므로 beta와 무관하다.
        if epoch < l0_warmup_ep:
            beta_now = beta_default
        elif epoch < l0_fully_ramped_ep:
            frac = (epoch - l0_warmup_ep) / max(l0_ramp_ep, 1)
            beta_now = beta_default + (beta_min - beta_default) * frac
        else:
            beta_now = beta_min
        loss_fn.lambda_l0 = eff_l0
        # 게이트 인스턴스마다 BETA를 덮어쓴다. BETA는 state_dict에 들어가지 않는다.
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
            # loss_curves.png에 쓸 손실 항. 에폭 끝에 배치 평균을 낸다.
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

        # 체크포인트 선택 규칙. ε = params.val_rmse_epsilon, diff = val_rmse - best_val_rmse.
        #   후보: epoch >= l0_fully_ramped_ep인 에폭만. 그 전에는 L0 압력이 다 걸리지 않아 게이트가
        #         덜 닫힌 상태라서 val_rmse가 좋아도 고르지 않는다.
        #   (1) diff <= -ε: val_rmse가 ε 이상 좋아졌으면 선택한다.
        #   (2) |diff| < ε 이고 sat < best_sat: val_rmse가 동률이면 게이트가 더 확실히 갈린 쪽을 선택한다.
        #   그 밖(val_rmse가 ε 이상 나빠짐, 또는 동률인데 sat이 낮아지지 않음)은 선택하지 않는다.
        # ε을 두는 이유는 val_rmse가 에폭마다 조금씩 출렁여서, 그 잡음만으로 선택이 바뀌는 것을 막기
        # 위해서다. 첫 후보 에폭은 best_val_rmse가 inf라서 (1)로 항상 선택된다.
        # 선택하면 체크포인트 파일을 덮어쓴다. best_val_rmse는 최솟값만 유지하므로 (2)로 선택돼도
        # 기준이 느슨해지지 않는다. best_sat은 선택한 에폭의 sat으로 바꾸므로 (1)로 선택되면 커질 수 있다.
        is_selected = False
        if epoch >= l0_fully_ramped_ep:
            rmse_diff = val_rmse_v - best_val_rmse
            is_better = (rmse_diff <= -params.val_rmse_epsilon) or (
                abs(rmse_diff) < params.val_rmse_epsilon and sat < best_sat)
            if is_better:
                best_sat = sat
                best_val_rmse = min(best_val_rmse, val_rmse_v)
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

        # 조기종료: 후보 구간에서 선택 없이 patience 에폭이 연속으로 지나면 멈춘다.
        # no_improve는 후보 구간에서만 늘어나므로 L0 증가 구간이 끝나기 전에는 멈추지 않는다.
        # patience가 0 이하면 조기종료를 하지 않는다.
        if params.patience > 0 and no_improve >= params.patience:
            best_ep_str = str(best_epoch + 1) if best_epoch >= 0 else "없음(한 번도 개선 안 됨)"
            tqdm_write(f"[train] 조기종료: epoch {epoch+1} (best epoch={best_ep_str}, "
                       f"{params.patience}에폭 연속 val_rmse/sat 개선 없음)")
            break

    # 선택이 한 번도 없었으면 마지막 에폭을 그대로 저장한다. 최대 에폭이 l0_fully_ramped_ep보다
    # 작아 후보 구간에 들어가지 못했거나 val_rmse가 NaN일 때 생긴다. 이때 best_sat은 inf로 남는다.
    if best_epoch < 0:
        tqdm_write("[train] 경고: L0 완전 램프 이후 구간에서 val_rmse/sat이 한 번도 개선되지 않음 — "
                   "마지막으로 돈 에폭을 그대로 채택합니다(epochs를 늘리거나 beta_min을 더 낮춰보세요).")
        torch.save({"model_state": model.state_dict(), "epoch": epoch, "gate_saturation": sat,
                    "val_rmse": val_rmse_v}, ckpt_path)
        best_epoch = epoch

    return SimpleNamespace(best_epoch=best_epoch, best_sat=best_sat)


def t7_save_results(params: SimpleNamespace, data: SimpleNamespace, hyperparams: SimpleNamespace,
                     paths: SimpleNamespace, loop: SimpleNamespace) -> None:
    """선택된 체크포인트를 되읽어 게이트 JSON과 그림, 최종 요약을 저장한다.

    만드는 것: gates/regression_HIs.json(방향별 gate_prob 순위),
    gates/regression_effective_HIs.json(평가 모드에서 열린 HI), gates/gate_probs.png,
    logs/loss_curves.png, p1v2_summary.json(status 키 없음).
    """
    ckpt_path = paths.ckpt_path
    model = hyperparams.model
    spec = params.spec
    output_dir = data.output_dir

    # ---- 선택된 체크포인트의 가중치로 되돌린 뒤 게이트 JSON 저장 ----
    # 가중치만 되돌린다. 게이트의 BETA는 학습이 끝난 시점의 값이라 저장되는 gate_prob도 그 값으로 계산된다.
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # JSON의 HI 이름에는 방향 이름을 접미사로 붙인다. gate_probs.png의 막대 이름표(hi_cols_ref)는
    # 접미사 없는 이름이다.
    hi_cols_ref = get_native_hi_cols()
    hi_cols_by_seg = {s: get_hi_cols_for_seg(spec.scenario_names[s]) for s in range(spec.n_scenarios)}
    save_scen_masks_to_json(model, output_dir / "gates" / "regression_HIs.json", hi_cols_by_seg)
    save_effective_regression_his(model, output_dir / "gates" / "regression_effective_HIs.json", hi_cols_by_seg)

    plot_gate_probs(
        model, output_dir / "gates" / "gate_probs.png", hi_cols_ref, params.scen_k,
    )
    plot_loss_curves(paths.log_path, output_dir / "logs" / "loss_curves.png")

    # config.yaml은 t5_define_output_paths가 이미 썼고 cfg는 그 뒤로 바뀌지 않는다.
    # selected_epoch는 0부터 센 값이다. train_log_v2.csv의 epoch 열은 1부터 센다.
    summary = {
        "tag": params.tag, "seed": params.seed, "split_seed": params.split_seed,
        "lambda_l0_used": hyperparams.loss_cfg["lambda_l0"],
        "lambda_l0_warmup_epochs_used": hyperparams.l0_warmup_ep,
        "selected_epoch": loop.best_epoch, "gate_saturation": loop.best_sat,
        "beta_min": params.beta_min, "l0_fully_ramped_epoch": hyperparams.l0_fully_ramped_ep,
        "output_dir": str(output_dir),
        "n_hi": N_HI, "exclude_stat_leak": EXCLUDE_STAT_LEAK, "exclude_dqdv_leak": EXCLUDE_DQDV_LEAK,
        "l0_norm_constant": params.l0_norm_constant,
    }
    (output_dir / "p1v2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[train] 선택된 epoch={loop.best_epoch} (gate_saturation={loop.best_sat:.4f})")
    print(f"[train] run dir: {output_dir}")


def main() -> None:
    """t1부터 t7까지 차례로 부른다."""
    args = _parse_args()
    params = t1_set_params_and_config()
    data = t2_load_pkl_json(args, params)
    hyperparams = t4_build_model_and_hparams(params, data)
    paths = t5_define_output_paths(params, data, hyperparams)
    loop = t6_run_training_loop(params, hyperparams, paths)
    t7_save_results(params, data, hyperparams, paths, loop)


if __name__ == "__main__":
    main()
