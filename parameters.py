"""파이프라인(Step 1~6)의 실행 파라미터를 모아 둔 파일.

- ACTIVE_*: 실험마다 자주 바꾸는 값.
- FIXED_*: 거의 바꾸지 않는 값.
- P1_MODEL_CONFIG: 학습과 평가가 쓰는 모델·손실·학습 설정.

값은 모두 이 파일에서 고친다. run_pipeline.py와 각 스텝 스크립트가 여기서 직접 읽는다.

스윕 스크립트(run_*_sweep.py)는 실행 중에 이 파일의 값을 정규식으로 바꿨다가 끝나면 되돌린다.
그래서 값이 있는 줄은 `이름 = 값` 또는 `"키": 값,` 형식을 유지하고, 스윕이 도는 동안에는
이 파일을 고치지 않는다.
"""

from __future__ import annotations

# Step 4 산출물의 루트 폴더. 실제 경로는 data_directories.py에 있다.
from data_directories import DATA_4_HI_ROOT
# 축 설정을 데이터 폴더 이름으로 바꾸는 함수. 4_hi_analysis/logics.py도 같은 함수를 쓴다.
from common.scenario.path_tag import axis_path_tag

# ═══════════════════════════════════════════════════════════════════════════
# 자주 바꾸는 파라미터
# ═══════════════════════════════════════════════════════════════════════════

# ── 스텝 범위 ────────────────────────────────────────────────────────────
ACTIVE_FROM_STEP = 5                    # 파이프라인 시작 스텝(1~6). 5는 추출된 데이터로 학습부터 한다

# ── 실행 환경 ────────────────────────────────────────────────────────────
ACTIVE_WORKERS = 8                      # Step 1~4의 병렬 프로세스 수 상한
ACTIVE_FORCE_EXTRACT = False            # True면 Step 4가 캐시를 무시하고 다시 추출한다
ACTIVE_DATASET = "all"                  # Step 1~2 대상: mit|hust|tju|calce|all
FIXED_DATASET_GROUP = "lfp"             # Step 4 데이터셋 그룹: lfp|ncm|all
FIXED_CANONICAL_DATASETS = ["MIT", "HUST"]  # Step 5~6이 읽을 데이터셋

# ── 학습(Step 5) ─────────────────────────────────────────────────────────
ACTIVE_MAX_EPOCHS = None                # 최대 에폭. None이면 P1_MODEL_CONFIG의 값(500)
ACTIVE_PATIENCE = None                  # 조기 종료 patience(에폭). None이면 60
ACTIVE_BATCH_SIZE = None               # 배치 크기. None이면 P1_MODEL_CONFIG의 값(2048)
ACTIVE_LAMBDA_L0_OVERRIDE = 0.000237    # L0 가중치 λ. None이면 P1_MODEL_CONFIG의 lambda_l0

# ── HI 개수 ──────────────────────────────────────────────────────────────
# 용량을 직접 드러낼 수 있는 HI(leak 후보)를 얼마나 뺄지 정한다.
ACTIVE_N_HI = 63                        # 63(stat·dQ/dV leak 후보 모두 제외) |
                                         # 64(stat leak 후보만 제외) | 66(전부 포함)
N_HI_TO_ENV = {
    # N_HI: (SOH_EXCLUDE_STAT_LEAK, SOH_EXCLUDE_DQDV_LEAK)
    66: ("0", "0"),
    64: ("1", "0"),
    63: ("1", "1"),
}

# ── 태그/경로 ────────────────────────────────────────────────────────────
ACTIVE_P1_TAG = "hi63_noscen_dir_trm_l0-2.37e-4_n2-20_k6"  # 실험 폴더 이름에 붙는 태그
ACTIVE_REP_CELLS = None                 # 평가 그림에 쓸 대표 셀. None이면 자동으로 5개를 고른다

# ── 세그먼트 설정(Step 4~6 공통) ─────────────────────────────────────────
# 세그멘터 q_frac_ref의 인자다. 뜻은 common/scenario/q_frac_ref.py의 머리 설명에 있다.
# 이 값으로 데이터 폴더 이름이 정해지므로, 바꾸면 Step 4부터 다시 돌려야 한다.
ACTIVE_AXIS_CONFIG: dict = {
    "n2": 0.20,                 # 세그먼트 폭(사이클 전하량 대비 비율)
    "n_seg": 6,                 # 방향당 최소 세그먼트 수. 실제 개수는 max(n_seg, ceil(1/n2))이고
                                 # 시작점을 [0, 1-n2]에 같은 간격으로 둬서 사이클 전체를 덮는다
    "ref_lag": 1,                # 기준 전하량으로 쓸 사이클(0=그 사이클 자신, 1=직전 사이클)
    "noise_amp": 0.03,          # 기준 전하량의 상대 오차 최대 진폭
    "noise_mode": "ou",         # 오차 모델. "ou"(평균회귀 랜덤워크)만 허용
    "noise_period_cycles": 200.0,  # OU 평균회귀 시간(사이클)
    "min_pts": 5,                # 세그먼트 최소 점 수. 이보다 적으면 버린다
    "calibration_period": 100,  # 재보정 주기(사이클). None이면 재보정하지 않는다
    "offset_amp": 0.005,        # 센서 영점오차 최대 진폭(A)
    "tile_scope": "full",       # "full"만 허용. 폴더 이름의 _tilefull이 된다
    "assign": "none",           # "none"만 허용(라벨은 방향뿐). 폴더 이름의 _noscen이 된다
}


def _qfref_axis_tag(axis_cfg: dict) -> str:
    """축 설정을 Step 4 데이터 폴더 이름으로 바꾼다(path_tag.axis_path_tag를 그대로 부른다)."""
    return axis_path_tag(axis_cfg)


# Step 4가 추출한 데이터의 폴더. ACTIVE_AXIS_CONFIG에서 계산하므로 손으로 맞출 필요가 없다.
# Step 5가 ACTIVE_DATA_DIR(사이클 단위)과 ACTIVE_SEG_DATA_DIR(세그먼트 단위)을 읽는다.
_ACTIVE_AXIS_DIR = DATA_4_HI_ROOT / "q_frac_ref" / _qfref_axis_tag(ACTIVE_AXIS_CONFIG)
# 진단용. Step 5가 읽을 데이터 폴더(cycle/과 seg/를 담은 폴더)를 직접 지정한다.
# None이면 위에서 계산한 폴더를 쓴다. 세그먼트 배치가 지금 설정과 같은 데이터만 넣는다.
# Step 4의 추출 경로는 바뀌지 않는다. Step 6은 run의 config.yaml에 저장된 경로를 읽는다.
FIXED_DATA_DIR_OVERRIDE = None
if FIXED_DATA_DIR_OVERRIDE is not None:
    _ACTIVE_AXIS_DIR = type(DATA_4_HI_ROOT)(FIXED_DATA_DIR_OVERRIDE)
ACTIVE_DATA_DIR = str(_ACTIVE_AXIS_DIR / "cycle").replace("\\", "/")
ACTIVE_SEG_DATA_DIR = str(_ACTIVE_AXIS_DIR / "seg").replace("\\", "/")

# ── 모델/재현성 ──────────────────────────────────────────────────────────
FIXED_DEFAULT_SEED = 42                 # 아래 두 시드가 None일 때 쓰는 값
ACTIVE_SEED = None                      # 모델 초기화 시드
ACTIVE_SPLIT_SEED = None                # 셀을 train/val/test로 나누는 시드


# ═══════════════════════════════════════════════════════════════════════════
# 거의 바꾸지 않는 파라미터
# ═══════════════════════════════════════════════════════════════════════════

# ── 세그멘터 ─────────────────────────────────────────────────────────────
FIXED_SEG_AXIS = "q_frac_ref"           # 세그멘터 이름(common/scenario의 REGISTRY 키)

# ── Step 5(학습) ─────────────────────────────────────────────────────────
FIXED_TRAIN_CYCLE_FRAC = None           # 학습에 쓸 사이클 비율(0~1). None이면 전체
FIXED_BETA_MIN = None                   # 게이트 온도 β의 최솟값. None이면 0.1
FIXED_L0_WARMUP_EPOCHS_OVERRIDE = None  # L0 가중치를 0으로 두는 에폭 수. None이면 P1_MODEL_CONFIG의 값
FIXED_L0_NORM_CONSTANT = None           # L0 항을 나누는 수. None이면 방향 게이트 수(2).
                                         # 정수를 주면 그 값으로 나눈다. 옛 6-게이트 run과
                                         # 게이트당 압력을 맞춰 비교할 때만 쓴다
FIXED_VAL_RMSE_EPSILON = 0.00005        # 체크포인트 교체에 필요한 검증 RMSE 최소 개선폭
FIXED_DEVICE = None                     # 연산 장치. None이면 자동(cuda 우선). Step 5·6 공용
FIXED_SCEN_K_COUNT = None               # 게이트 확률 그림에 넘기는 top-k. None이면 P1_MODEL_CONFIG의 값(25)
# ── Step 6(평가) ──────────────────────────────────────────────────────────
FIXED_TEST_CHECKPOINT_OVERRIDE = None   # 평가할 체크포인트 경로.
                                         # None이면 <run-dir>/checkpoints/best_by_saturation.pt

# ── Step 4 진단 그림(4_hi_analysis/plot.py를 따로 실행할 때만 쓴다) ────────
# `python 4_hi_analysis/plot.py <번호>`로 실행한다. 번호만 CLI로 받고 나머지는 아래 값을 쓴다.
FIXED_STEP4_DIAG_DATASET = "MIT"        # 대상 데이터셋
FIXED_STEP4_DIAG_CELL = "b1c0"          # 대상 셀 ID
FIXED_STEP4_DIAG_CYCLE = 2              # 대상 사이클 번호
FIXED_STEP4_DIAG_WORKERS = 4            # 병렬 워커 수
FIXED_STEP4_DIAG_Z_THRESH = 6.0         # 이상치 판정 z-score 문턱
FIXED_STEP4_DIAG_DEV_THRESH = {"discharge": 0.25, "charge": 0.07}  # 편차 문턱(방향별)
FIXED_STEP4_DIAG_MAXDEV_THRESH = {"discharge": 0.40, "charge": 0.25}  # 최대편차 문턱(방향별)


# ═══════════════════════════════════════════════════════════════════════════
# Step 5~6 공통 모델·학습 설정
# ═══════════════════════════════════════════════════════════════════════════
# 학습을 시작할 때 이 dict의 사본이 run 폴더의 config.yaml로 저장되고, 평가는 그 파일을 읽는다.
# 데이터 경로와 세그먼트 설정은 위의 값을 그대로 참조한다.
P1_MODEL_CONFIG: dict = {
    "data": {
        "data_dir": ACTIVE_DATA_DIR,
        "seg_data_dir": ACTIVE_SEG_DATA_DIR,
        "is_cross_dataset_evaluate": False,
        "train_ratio": 0.6,
        "val_ratio": 0.2,                # test는 나머지(1 - train - val)
        "use_initial_capacity": True,    # True면 SOH를 셀의 초기 용량 기준으로 계산한다
        "nominal_capacities": {"MIT": 1.1, "HUST": 1.2},  # 데이터셋별 공칭 용량(Ah)
        "datasets": FIXED_CANONICAL_DATASETS.copy(),
    },
    "model": {
        "d_head": 128,                   # 회귀 헤드의 은닉 폭(transformer에서는 d_model)
        "dropout": 0.2,
        "tr_n_heads": 4,                 # attention 헤드 수(transformer 계열 전용)
        "tr_n_layers": 2,                # 인코더 층 수
        "tr_d_ff": 512,                  # feed-forward 폭
        "tr_hi_tokens": "block",         # HI 토큰 구성: block(HI 전체를 토큰 1개로) | category(범주별 4개)
        "tr_readout": "mean",            # 출력 읽기: mean(토큰 평균) | cls(CLS 토큰)
        "tr_attn_off": False,            # True면 토큰이 자기 자신만 본다(어블레이션용)
        "resnet_n_blocks": 4,           # resnet_tab 전용
        "resnet_d_hidden_factor": 2.0,
        "regression_model": "transformer",       # 회귀 헤드: mlp|transformer|i_transformer|resnet_tab
        "mlp_hidden_dims": [128, 64],
    },
    "loss": {
        "lambda_l0": 0,               # L0 가중치 λ. 보통 ACTIVE_LAMBDA_L0_OVERRIDE가 덮어쓴다
        "lambda_l0_schedule": "delayed_warmup",  # none|delayed_warmup
        "lambda_l0_warmup_epochs": 50,   # λ를 0으로 두는 에폭 수
        "lambda_l0_ramp_epochs": 100,    # 그 뒤 λ를 목표값까지 선형으로 올리는 에폭 수
    },
    "training": {
        "epochs": 500,
        "batch_size": 2048,
        "warmup_epochs": 10,             # 학습률 warmup 에폭 수(L0 warmup과 다르다)
        "grad_clip": 1.0,
        "lr": 2.0e-4,
        "weight_decay": 1.0e-3,
    },
    "scenario": {
        "axis": FIXED_SEG_AXIS,
        "axis_config": ACTIVE_AXIS_CONFIG.copy(),
    },
    "regression": {
        "scen_k_count": 25,              # 게이트 확률 그림에 넘기는 top-k
    },
}
