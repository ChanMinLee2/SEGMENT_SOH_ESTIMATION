"""
parameters.py — run_pipeline.py 및 하위 스크립트(Step 1~6)의 파라미터 중앙 관리 파일.

- ACTIVE_*: run_pipeline.py의 CLI 플래그 기본값. 실행 시 CLI로 오버라이드 가능.
- FIXED_*: CLI로 노출되지 않음 — 값을 바꾸려면 이 파일을 직접 수정.
"""

from __future__ import annotations

# 대용량 중간 산출물 드라이브 루트(실제 경로는 data_directories.py가 관리)
from data_directories import DATA_4_HI_ROOT
# 축 설정 → Step 4 데이터 폴더 태그(유일한 소스, 옛 설정 태그 포함 — 4_hi_analysis/logics.py도 같은 함수)
from common.scenario.path_tag import axis_path_tag

# ═══════════════════════════════════════════════════════════════════════════
# 자주 바꿔가며 쓰는 파라미터 — run_pipeline.py의 CLI 플래그로 노출됨
# ═══════════════════════════════════════════════════════════════════════════

# ── 스텝 범위 ────────────────────────────────────────────────────────────
ACTIVE_FROM_STEP = 5                    # 파이프라인 시작 스텝 번호(1~6) — Step 4 데이터는
                                         # 이미 추출돼 있어(ACTIVE_DATA_DIR/ACTIVE_SEG_DATA_DIR
                                         # 경로 존재 확인) 학습(5)부터 시작

# ── 실행 환경 ────────────────────────────────────────────────────────────
ACTIVE_WORKERS = 8                      # Step 1~4 데이터 처리 병렬 프로세스 수 상한
ACTIVE_FORCE_EXTRACT = False            # Step 4 캐시 무시하고 강제 재추출 여부
ACTIVE_DATASET = "all"                  # Step 1~2 대상: mit|hust|tju|calce|all
FIXED_DATASET_GROUP = "lfp"             # Step 4 데이터셋 그룹: lfp|ncm|all
FIXED_CANONICAL_DATASETS = ["MIT", "HUST"]  # Step 5~6에서 실제 로드할 데이터셋 목록

# ── 학습(Step 5) ─────────────────────────────────────────────────────────
ACTIVE_MAX_EPOCHS = None                # 최대 학습 에폭. None=yaml 기본값(500)
ACTIVE_PATIENCE = None                  # 조기종료 patience(에폭 수). None=60
ACTIVE_BATCH_SIZE = None               # 배치 크기. None=yaml 기본값(2048)
ACTIVE_LAMBDA_L0_OVERRIDE = 0.000237    # L0 페널티 가중치 고정값. None=yaml/auto 계산

# ── N_HI 토글(raw HI leakage 제외 범위) ──────────────────────────────────
ACTIVE_N_HI = 63                        # raw HI 개수 — 63(leak 전부 제외) |
                                         # 64(일부만 제외, 기본) | 66(전부 포함)
N_HI_TO_ENV = {
    # N_HI: (SOH_EXCLUDE_STAT_LEAK, SOH_EXCLUDE_DQDV_LEAK)
    66: ("0", "0"),
    64: ("1", "0"),
    63: ("1", "1"),
}

# ── 태그/경로 ────────────────────────────────────────────────────────────
ACTIVE_P1_TAG = "hi63_noscen_dir_trm_l0-2.37e-4_n2-20_k6"  # 산출물 파일명에 붙는 실행 태그
ACTIVE_REP_CELLS = None                 # 대표 셀 목록. None=데이터셋별 5개 자동 선정

# ── 축 설정(Step 4~6 공통, q_frac_ref) — 이 딕셔너리가 유일한 소스 ──────────
# 바꾸려면 이 딕셔너리를 직접 수정하거나 run_pipeline.py --axis-config로 통째로
# 오버라이드(부분 오버라이드는 지원 안 함).
ACTIVE_AXIS_CONFIG: dict = {
    "n2": 0.20,                 # 세그먼트 길이 비율(전체 구간 대비)
    "n_seg": 6,                 # 2026-12-04: 방향마다 길이 n2 세그먼트를 [0, 1-n2] 시작점에 같은 간격으로
                                 # 배치(full). 개수 = max(n_seg, ceil(1/n2))로 사이클 100% 커버(5% 20, 10% 10, 20%·30% 6).
                                 # n1·n_samples(존 개념)는 안 씀. 6 = 옛 nf와 같은 개수
    "ref_lag": 1,                # SOC 레퍼런스로 쓸 과거 사이클 수(0=현재 사이클 자신)
    "noise_amp": 0.03,          # 레퍼런스 SOC 노이즈 진폭
    "noise_mode": "ou",         # 노이즈 모델: ou(평균회귀 랜덤워크)만
    "noise_period_cycles": 200.0,  # OU 평균회귀 특성시간(사이클 수)
    "min_pts": 5,                # 세그먼트 최소 포인트 수(미만이면 제외)
    "calibration_period": 100,  # 센서 재보정 주기(사이클). None=재보정 없음
    "offset_amp": 0.005,        # 센서 오프셋 노이즈 진폭
    "tile_scope": "full",       # 세그먼트 배치: full(사이클 전체에 고르게)만 — 데이터 폴더 태그(_tilefull)에 들어감
    "assign": "none",           # 시나리오 라벨: none(방향만 2개)만 — 데이터 폴더 태그(_noscen)에 들어감
                                 # (존 배치·시나리오 라벨 등 옛 설정은 R7에서 세그멘터가 거부, 태그만 path_tag가 만듦)
}


def _qfref_axis_tag(axis_cfg: dict) -> str:
    """ACTIVE_AXIS_CONFIG → Step 4 데이터 폴더 태그(common/scenario/path_tag.axis_path_tag)."""
    return axis_path_tag(axis_cfg)


# ACTIVE_DATA_DIR/ACTIVE_SEG_DATA_DIR — Step 4가 ACTIVE_AXIS_CONFIG로 실제 추출한 데이터
# 경로. 하드코딩 문자열이 아니라 위 ACTIVE_AXIS_CONFIG 자체에서 계산 — 축을 바꿀 때마다
# 손으로 태그를 다시 조립할 필요 없음. Step 5~6(train/test) 전부 이 값을 읽는다.
_ACTIVE_AXIS_DIR = DATA_4_HI_ROOT / "q_frac_ref" / _qfref_axis_tag(ACTIVE_AXIS_CONFIG)
# 진단용: Step 5 학습이 읽을 데이터 폴더(cycle/·seg/를 담은 축 태그 폴더)를 직접 지정.
# None=위에서 ACTIVE_AXIS_CONFIG로 계산한 폴더. 세그먼트 배치(방향당 슬롯)가 지금 축 설정과 같은
# 데이터만 넣을 것(예: 옛 nf 폴더 — 세그먼트·형태 외 HI 동일, 형태 HI 기준 곡선만 다름).
# Step 4 추출 경로에는 영향 없음. Step 6은 run의 config.yaml에 저장된 경로를 읽는다.
FIXED_DATA_DIR_OVERRIDE = None
if FIXED_DATA_DIR_OVERRIDE is not None:
    _ACTIVE_AXIS_DIR = type(DATA_4_HI_ROOT)(FIXED_DATA_DIR_OVERRIDE)
ACTIVE_DATA_DIR = str(_ACTIVE_AXIS_DIR / "cycle").replace("\\", "/")
ACTIVE_SEG_DATA_DIR = str(_ACTIVE_AXIS_DIR / "seg").replace("\\", "/")

# ── 모델/재현성 ──────────────────────────────────────────────────────────
FIXED_DEFAULT_SEED = 42                 # ACTIVE_SEED/ACTIVE_SPLIT_SEED가 None일 때의
                                         # 공통 폴백값(모델 초기화/셀 분할/셔플 시드는
                                         # 서로 독립적으로 다른 값 지정 가능)
ACTIVE_SEED = None                      # 모델 초기화 시드. None→FIXED_DEFAULT_SEED
ACTIVE_SPLIT_SEED = None                # 셀 train/val/test 분할 시드. None→FIXED_DEFAULT_SEED


# ═══════════════════════════════════════════════════════════════════════════
# 거의 안 바꾸는 파라미터 — CLI 노출 없음, 이 값 그대로 하위 스크립트에 전달됨
# ═══════════════════════════════════════════════════════════════════════════

# ── 세그멘테이션 축 종류 ─────────────────────────────────────────────────
FIXED_SEG_AXIS = "q_frac_ref"           # 세그멘테이션 축 종류(다른 축을 쓰려면
                                         # 이 상수 자체를 변경해야 함 — axis_config만
                                         # 바꿔서는 축 종류를 못 바꿈)

# ── Step 5(SCR Phase 1 학습) ─────────────────────────────────────────────
FIXED_TRAIN_CYCLE_FRAC = None           # 학습에 쓸 사이클 비율(0~1). None=1.0(전체)
FIXED_BETA_MIN = None                   # L0 게이트 온도(temperature) 최소값.
                                         # None=train.py 기본 0.1
FIXED_L0_WARMUP_EPOCHS_OVERRIDE = None  # L0 페널티 warmup 에폭 수 오버라이드.
                                         # None=yaml 값 사용
FIXED_L0_NORM_CONSTANT = None           # L0 페널티 정규화 상수. None=n_scenarios(방향 게이트 2개)로 나눔.
                                         # 정수를 주면 그 값으로 나눈다(옛 6-게이트 run과 게이트당 압력을
                                         # 맞춰 비교할 때만 사용)
FIXED_VAL_RMSE_EPSILON = 0.00005        # 체크포인트 선택 시 val_rmse 개선 판정 최소폭
FIXED_DEVICE = None                     # 연산 장치. None=auto(cuda 우선) — Step 5/6 공용
FIXED_SCEN_K_COUNT = None               # 시나리오별 회귀 게이트 top-k 오버라이드.
                                         # None=cfg 기본값(25)
# ── Step 6(평가) ──────────────────────────────────────────────────────────
FIXED_TEST_CHECKPOINT_OVERRIDE = None   # 평가에 쓸 체크포인트 경로 수동 오버라이드.
                                         # None=<run-dir>/checkpoints/best_by_saturation.pt

# ── Step 4 진단 플롯(4_hi_analysis/plot.py 단독 실행 전용) ────────────────
# 파이프라인 스텝이 아니라 수동 진단 도구 — `python 4_hi_analysis/plot.py <번호>`로
# 실행, 번호만 CLI로 받고 나머지는 아래 값을 그대로 사용.
FIXED_STEP4_DIAG_DATASET = "MIT"        # 대상 데이터셋
FIXED_STEP4_DIAG_CELL = "b1c0"          # 대상 셀 ID
FIXED_STEP4_DIAG_CYCLE = 2              # 대상 사이클 번호
FIXED_STEP4_DIAG_WORKERS = 4            # 병렬 워커 수
FIXED_STEP4_DIAG_Z_THRESH = 6.0         # 이상치 판정 z-score 문턱
FIXED_STEP4_DIAG_DEV_THRESH = {"discharge": 0.25, "charge": 0.07}  # 편차 문턱(방향별)
FIXED_STEP4_DIAG_MAXDEV_THRESH = {"discharge": 0.40, "charge": 0.25}  # 최대편차 문턱(방향별)


# ═══════════════════════════════════════════════════════════════════════════
# Step 5~6(train.py/test.py) 공통 모델/학습 설정
# ═══════════════════════════════════════════════════════════════════════════
# scenario.axis/axis_config·data.data_dir/seg_data_dir은 위 FIXED_SEG_AXIS/
# ACTIVE_AXIS_CONFIG/ACTIVE_DATA_DIR/ACTIVE_SEG_DATA_DIR을 그대로 참조한다
# (값이 여러 곳에 중복되지 않도록).
P1_MODEL_CONFIG: dict = {
    "data": {
        "data_dir": ACTIVE_DATA_DIR,
        "seg_data_dir": ACTIVE_SEG_DATA_DIR,
        "is_cross_dataset_evaluate": False,
        "train_ratio": 0.6,
        "val_ratio": 0.2,                # test = 나머지(1 - train - val)
        "use_initial_capacity": True,    # 초기 용량 기준 SOH 정규화 여부
        "nominal_capacities": {"MIT": 1.1, "HUST": 1.2},  # 데이터셋별 공칭 용량(Ah)
        "datasets": FIXED_CANONICAL_DATASETS.copy(),
    },
    "model": {
        "d_head": 128,                   # 회귀 헤드 은닉 차원
        "dropout": 0.2,
        "tr_n_heads": 4,                 # transformer 헤드 수(regression_model="transformer"류 전용)
        "tr_n_layers": 2,
        "tr_d_ff": 512,
        "tr_hi_tokens": "block",         # transformer raw HI 토큰 — block(1개, 기존) | category(stat/diff/lfp/morph 4개)
        "tr_readout": "mean",            # transformer 출력 읽기 — mean(토큰 평균, 기존) | cls(CLS 토큰)
        "tr_attn_off": False,            # True면 토큰 간 attention 차단(각 토큰이 자기 자신만 봄, 어블레이션용)
        "resnet_n_blocks": 4,           # resnet_tab 전용
        "resnet_d_hidden_factor": 2.0,
        "regression_model": "transformer",       # 회귀 헤드 종류: mlp|transformer|i_transformer|resnet_tab
        "mlp_hidden_dims": [128, 64],
    },
    "loss": {
        "lambda_l0": 0,               # L0 희소화 페널티 가중치(기본값 — 보통 ACTIVE_LAMBDA_L0_OVERRIDE로 덮어씀)
        "lambda_l0_schedule": "delayed_warmup",  # none|delayed_warmup
        "lambda_l0_warmup_epochs": 50,
        "lambda_l0_ramp_epochs": 100,
    },
    "training": {
        "epochs": 500,
        "batch_size": 2048,
        "warmup_epochs": 10,             # 학습률 warmup 에폭 수
        "grad_clip": 1.0,
        "lr": 2.0e-4,
        "weight_decay": 1.0e-3,
    },
    "scenario": {
        "axis": FIXED_SEG_AXIS,
        "axis_config": ACTIVE_AXIS_CONFIG.copy(),
    },
    "regression": {
        "scen_k_count": 25,              # 시나리오별 회귀 게이트 top-k
    },
}
