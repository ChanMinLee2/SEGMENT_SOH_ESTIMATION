"""
parameters.py — run_pipeline.py 및 하위 스크립트(Step 1~9)의 파라미터 중앙 관리 파일.

- ACTIVE_*: run_pipeline.py의 CLI 플래그 기본값. 실행 시 CLI로 오버라이드 가능.
- FIXED_*: CLI로 노출되지 않음 — 값을 바꾸려면 이 파일을 직접 수정.
"""

from __future__ import annotations

# 대용량 중간 산출물 드라이브 루트(실제 경로는 data_directories.py가 관리)
from data_directories import DATA_4_HI_ROOT
# q_frac_ref 경로 태그 조각(n2/calib/offset) — 4_hi_analysis/logics.py의 _qfw_tag/
# _qfref_tag와 공유하는 단일 소스(common/scenario/q_frac_ref.py 쪽 docstring 참고).
# logics.py 자체(pandas/scipy 등 무거운 의존성)는 모든 스텝이 읽는 이 파일에서
# import하지 않고, 이 세 조각 + 아래 _qfref_axis_tag()로 같은 공식만 재구성한다.
from common.scenario.q_frac_ref import calib_path_tag, n2_path_tag, offset_path_tag

# ═══════════════════════════════════════════════════════════════════════════
# 자주 바꿔가며 쓰는 파라미터 — run_pipeline.py의 CLI 플래그로 노출됨
# ═══════════════════════════════════════════════════════════════════════════

# ── 스텝 범위 ────────────────────────────────────────────────────────────
ACTIVE_FROM_STEP = 5                    # 파이프라인 시작 스텝 번호(1~9) — Step 4 데이터는
                                         # 이미 추출돼 있어(ACTIVE_DATA_DIR/ACTIVE_SEG_DATA_DIR
                                         # 경로 존재 확인) 5부터 시작, interaction/synergy/
                                         # kernel은 중복이더라도 이번 run_dir에 새로 생성

# ── 실행 환경 ────────────────────────────────────────────────────────────
ACTIVE_WORKERS = 8                      # Step 1~5 데이터 처리 병렬 프로세스 수 상한
ACTIVE_FORCE_EXTRACT = False            # Step 4 캐시 무시하고 강제 재추출 여부
ACTIVE_DATASET = "all"                  # Step 1~2 대상: mit|hust|tju|calce|all
FIXED_DATASET_GROUP = "lfp"             # Step 4 데이터셋 그룹: lfp|ncm|all
FIXED_CANONICAL_DATASETS = ["MIT", "HUST"]  # Step 5~9에서 실제 로드할 데이터셋 목록

# ── 커널/다중공선성 파이프라인 설정(Step 5~8 산출물, Step 9가 소비) ───────
ACTIVE_KERNEL_FEATURES_PKL = ""         # kernel.py 산출물 경로. ""=커널 HI 안 씀(2026-12-01 기본, K 매트릭스
                                         # 결론으로 커널 제거). None=자동탐색(None은 레거시 pkl로 폴백하니 끌 때는 "")
ACTIVE_INTERACTION_JSON = ""            # interaction.py 산출물 경로. ""=공유 게이트 안 씀(2026-12-04 기본, 방향별 게이트만). None=자동탐색
ACTIVE_COMBINED_REDUNDANCY_JSON = ""    # 결합 다중공선성 배제 결과 경로. ""=배제 안 함(2026-12-01 기본). None=자동탐색
ACTIVE_MAX_GROUP_SIZE = 4               # 시너지 그룹 최대 크기(HI 개수)
ACTIVE_SYNERGY_REDUNDANCY_THRESHOLD = 0.9  # 다중공선성 판정 상관계수 임계값(0~1)

# ── 학습(Step 8) ─────────────────────────────────────────────────────────
ACTIVE_MAX_EPOCHS = None                # 최대 학습 에폭. None=yaml 기본값(500)
ACTIVE_PATIENCE = None                  # 조기종료 patience(에폭 수). None=60
ACTIVE_CKPT_SELECT_RULE = "tiebreak"    # 체크포인트 선택 규칙 — "legacy": val 개선(≥ε) 또는 sat이
                                         # 조금이라도 낮으면 선택하고 best_val을 그 값으로 덮어씀(1029_0347 등
                                         # 기존 run) | "tiebreak": val 개선(≥ε)이면 선택, sat은 val이 ε 이내
                                         # 동률일 때만 tie-break, best_val은 최솟값만 유지(2026-11-05)
ACTIVE_SOH_BIN_WEIGHT_EDGES = None      # SOH 구간 가중 MSE의 구간 경계(예: (0.85, 0.90, 0.95)). None=비활성
                                         # (기존 MSE와 동일). 가중치는 train 타깃의 구간별 샘플 수에 반비례,
                                         # train 평균 가중치=1로 정규화(2026-11-06). val/ckpt 선택은 가중 없음
FIXED_SOH_BIN_WEIGHT_POWER = 1.0        # 가중치 = (1/구간 샘플 수)^power. 1.0=완전 역빈도, 0.5=완화
ACTIVE_REG_LOSS = "mse"                 # 회귀 손실 — "mse"(기존) | "hl_gauss"(2026-11-07, 칸별 분포 교차
                                         # 엔트로피, 예측은 기댓값. transformer 헤드 전용)
ACTIVE_HL_LOSS_SCALE = 0.03             # hl_gauss 손실 배율 κ — 게이트가 받는 회귀 대 L0/분류 기울기 비 조정용
FIXED_HL_BIN_WIDTH = 0.005              # hl_gauss 칸 폭(SOH 단위)
FIXED_HL_SIGMA_RATIO = 0.75             # hl_gauss 정답 분포 sigma = 칸 폭 × 이 값(원 논문 권장 0.75)
FIXED_HL_RANGE_MARGIN = (0.05, 0.03)    # 칸 범위 = [train 최소 SOH − 앞값, train 최대 SOH + 뒷값]
ACTIVE_BATCH_SIZE = None               # 배치 크기. None=yaml 기본값(2048)
ACTIVE_HI_COST_WEIGHTED_L0 = False      # L0 페널티에 HI 카테고리별 비용 가중 적용 여부
FIXED_KERNEL_L0_SCALE = 1.0             # 회귀 커널 게이트 L0 배율. 1.0=기본, 0.0=커널 압력 없음(9/11 재현용)
FIXED_KERNEL_SCOPE = "own"              # 회귀 커널 적용 범위. "own"=자기 시나리오 커널만(기본),
                                         # "cross"=전 시나리오 커널을 모든 행에 계산해 시나리오마다 전부 후보로(9/11 방식)
ACTIVE_USE_PROBE_KERNEL = False         # 분류기(Stage A)에 커널 HI 후보 사용 여부.
                                         # True면 커널 HI 다중공선성도 함께 적용됨
ACTIVE_WARMSTART_BRANCH_EPOCH = None    # 웜스타트 분기 커리큘럼 — None=비활성(기본,
                                         # scen_gates=시나리오별 n개로 바로 학습). 정수
                                         # T를 주면 epoch<T 동안 scen_gates가 방향별
                                         # 공유 게이트 2개(충전 3개 시나리오가 1개,
                                         # 방전 3개가 다른 1개를 공유)로 학습되다가
                                         # epoch==T에 시나리오별 n개로 분기함.
                                         # kernel_features_pkl/interaction_json과
                                         # 함께 사용 가능.
ACTIVE_LAMBDA_L0_OVERRIDE = 0.000237    # L0 페널티 가중치 고정값. None=yaml/auto 계산
ACTIVE_SOC_REF_TO_REGRESSION = False    # True면 cap_head(회귀) 입력에 q_ref(참조용량,
                                         # q_frac 분모로 쓰인 z-scored 값) 스칼라 1칸을
                                         # 추가 — "회귀기가 SOC 참조값을 직접 보면 어떻게
                                         # 되는가" 실험용 토글. mlp/resnet_tab만 지원
                                         # (model_lib/models/cap_heads.py 가드 참고).
                                         # q_ref는 Step4 산출물에 새로 추가된 컬럼이라
                                         # True로 켜서 처음 돌릴 땐 그 axis가 q_ref를
                                         # 포함해 추출됐는지 확인할 것(구 pkl은 0.0 폴백 —
                                         # 조용히 무의미한 상수를 넣고 도는 것 방지).

# ── N_HI 토글(raw HI leakage 제외 범위) ──────────────────────────────────
ACTIVE_N_HI = 63                        # raw HI 개수 — 63(leak 전부 제외) |
                                         # 64(일부만 제외, 기본) | 66(전부 포함)
N_HI_CHOICES = (63, 64, 66)
N_HI_TO_ENV = {
    # N_HI: (SOH_EXCLUDE_STAT_LEAK, SOH_EXCLUDE_DQDV_LEAK)
    66: ("0", "0"),
    64: ("1", "0"),
    63: ("1", "1"),
}

# ── 태그/경로 ────────────────────────────────────────────────────────────
ACTIVE_P1_TAG = "hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20"  # 산출물 파일명에 붙는 실행 태그
ACTIVE_REP_CELLS = None                 # 대표 셀 목록. None=데이터셋별 5개 자동 선정

# ── 축 설정(Step 4~9 공통, q_frac_ref) — 이 딕셔너리가 유일한 소스 ──────────
# 바꾸려면 이 딕셔너리를 직접 수정하거나 run_pipeline.py --axis-config로 통째로
# 오버라이드(부분 오버라이드는 지원 안 함).
ACTIVE_AXIS_CONFIG: dict = {
    "n2": 0.20,                 # 세그먼트 길이 비율(전체 구간 대비)
    "n_seg": 6,                 # 2026-12-04: 방향마다 길이 n2 세그먼트를 [0, 1-n2] 시작점에 같은 간격으로
                                 # 배치(full). 개수 = max(n_seg, ceil(1/n2))로 사이클 100% 커버(5% 20, 10% 10, 20%·30% 6).
                                 # n1·n_samples(존 개념)는 안 씀. 6 = 옛 nf와 같은 개수
    "ref_lag": 1,                # SOC 레퍼런스로 쓸 과거 사이클 수(0=현재 사이클 자신)
    "noise_amp": 0.03,          # 레퍼런스 SOC 노이즈 진폭
    "noise_mode": "ou",         # 노이즈 모델: ou(평균회귀 랜덤워크) | sine(사인파)
    "noise_period_cycles": 200.0,  # noise_mode="sine"일 때의 주기(사이클 수)
    "min_pts": 5,                # 세그먼트 최소 포인트 수(미만이면 병합/제외)
    "calibration_period": 100,  # 센서 재보정 주기(사이클). None=재보정 없음
    "offset_amp": 0.005,        # 센서 오프셋 노이즈 진폭
    "tile_scope": "full",       # 세그먼트 타일링 범위: full(전체 구간에 고르게, 2026-12-04 기본) |
                                 # zone(존 3개 안에서만 — n1·n_samples 필요, 시나리오 레거시)
    "assign": "none",           # 시나리오 라벨링: none(라벨 없음, 방향만 2개 — 2026-12-04 기본) |
                                 # position_bin(6시나리오, 레거시) | mid_nmid(4시나리오)
}


def _qfref_axis_tag(axis_cfg: dict) -> str:
    """ACTIVE_AXIS_CONFIG → Step 4가 실제 쓰는 디렉터리 태그. 4_hi_analysis/logics.py의
    _qfw_tag/_qfref_tag와 정확히 같은 공식(그 두 함수를 import하면 pandas/scipy 등
    무거운 의존성이 모든 스텝이 읽는 이 파일에 묶이므로, 공식만 재구성 — n2/calib/
    offset 조각은 common/scenario/q_frac_ref.py의 공유 헬퍼를 그대로 재사용해 거기서는
    중복이 없게 함). logics.py 쪽 공식이 바뀌면 이 함수도 같이 고쳐야 함."""
    n1 = int(round(axis_cfg.get("n1", 0.4) * 100))
    n2_frag = n2_path_tag(axis_cfg)
    ns = int(axis_cfg.get("n_samples", 4))
    min_pts = int(axis_cfg.get("min_pts", 10))
    minpts_sfx = f"_minpts{min_pts}" if min_pts != 10 else ""
    assign = axis_cfg.get("assign", "position_bin")
    assign_sfx = {"position_bin": "", "none": "_noscen", "mid_nmid": "_midnmid"}.get(assign, f"_{assign}")
    tile_scope = axis_cfg.get("tile_scope")
    tile_scope_sfx = f"_tile{tile_scope}" if tile_scope is not None else ""
    rand_sfx = (f"_random-L{int(axis_cfg.get('seg_len_pts', 20))}"
                if axis_cfg.get("random_segment", False) else "")
    base = f"n1-{n1}%_{n2_frag}_N-{ns}{rand_sfx}{minpts_sfx}{assign_sfx}{tile_scope_sfx}"
    if axis_cfg.get("n_seg") is not None:   # 2026-12-04 full 배치 + 방향당 n_seg개(n1·N 없음)
        from common.scenario.q_frac_wide import full_cover_n_seg   # 실제 개수 max(n_seg, ceil(1/n2))
        base = f"{n2_frag}_K-{full_cover_n_seg(axis_cfg['n_seg'], axis_cfg['n2'])}{rand_sfx}{minpts_sfx}{assign_sfx}{tile_scope_sfx}"
    lag = int(axis_cfg.get("ref_lag", 0))
    noise_pct = int(round(axis_cfg.get("noise_amp", 0.03) * 100))
    mode = str(axis_cfg.get("noise_mode", "ou"))
    period = int(round(axis_cfg.get("noise_period_cycles", 200.0)))
    return (f"{base}_lag-{lag}_noise-{noise_pct}%_{mode}-{period}"
            f"{calib_path_tag(axis_cfg)}{offset_path_tag(axis_cfg)}")


# ACTIVE_DATA_DIR/ACTIVE_SEG_DATA_DIR — Step 4가 ACTIVE_AXIS_CONFIG로 실제 추출한 데이터
# 경로. 하드코딩 문자열이 아니라 위 ACTIVE_AXIS_CONFIG 자체에서 계산 — 축을 바꿀 때마다
# 손으로 태그를 다시 조립할 필요 없음(ACTIVE_AXIS_CONFIG가 캐노니컬 조합이면 자동으로
# FIXED_CANONICAL_DATA_DIR/FIXED_CANONICAL_SEG_DATA_DIR과 동일한 경로가 나옴).
# Step 5~9(interaction/synergy/kernel/train/test) 전부 이 값을 공통으로 읽어서 같은
# 데이터를 보도록 맞춰져 있음(2026-10-10).
_ACTIVE_AXIS_DIR = DATA_4_HI_ROOT / "q_frac_ref" / _qfref_axis_tag(ACTIVE_AXIS_CONFIG)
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

# ── ACTIVE_AXIS_CONFIG의 캐노니컬 조합(assign=position_bin, tile_scope=zone)으로
# Step 4가 실제 추출한 데이터의 저장 경로. ACTIVE_AXIS_CONFIG를 이 조합에서 벗어나게
# 바꾸면(예: tile_scope="full") Step 4는 다른 디렉터리(_qfref_tag가 자동으로 접미사를
# 붙임)에 저장하므로, 이 상수를 손으로 고치는 대신 위 ACTIVE_DATA_DIR/
# ACTIVE_SEG_DATA_DIR에 그 새 디렉터리를 지정할 것 — Step 5~9가 전부 그걸 읽는다.
_CANONICAL_AXIS_DIR = (
    DATA_4_HI_ROOT / "q_frac_ref"
    / "n1-35%_n2-20%_N-2_minpts5_lag-1_noise-3%_ou-200_calib-100_offA-5mA"
)
FIXED_CANONICAL_DATA_DIR = str(_CANONICAL_AXIS_DIR / "cycle").replace("\\", "/")
FIXED_CANONICAL_SEG_DATA_DIR = str(_CANONICAL_AXIS_DIR / "seg").replace("\\", "/")

# ── Step 5(HI-시나리오 상호작용 검정) ────────────────────────────────────
FIXED_INTERACTION_TAG = None            # 산출물 태그. None=ACTIVE_P1_TAG에서 자동 파생
FIXED_INTERACTION_MIN_SEGS_PER_CELL = 10  # 셀·시나리오별 최소 세그먼트 수(미만이면
                                         # 그 셀 전체를 통계 계산에서 제외)
FIXED_INTERACTION_MIN_EFFECT_SIZE = 0.2 # 시나리오 간 유의성 판정 문턱(Cohen's small
                                         # effect 관례, 0~1)
FIXED_INTERACTION_SHUFFLE_FROM = None   # v-ctrl 무작위 대조군 전용 참조 경로.
                                         # None=일반 통계검정 모드(정식 레시피)

# ── Step 6(HI 시너지 그룹 구성) ──────────────────────────────────────────
FIXED_MIN_PARTIAL_CORR = 0.02           # 그룹 구성 시 최소 편상관계수 문턱
FIXED_PREFILTER_TOP_M = 15              # 그룹 후보 사전 필터링 시 상위 M개
FIXED_SHUFFLE_SEED = FIXED_DEFAULT_SEED # v-ctrl 무작위 대조군 전용 시드
FIXED_SYNERGY_TAG = None                # 산출물 태그. None=ACTIVE_P1_TAG에서 자동 파생
FIXED_SYNERGY_SHUFFLE_FROM = None       # v-ctrl 무작위 대조군 전용 참조 경로.
                                         # None=일반 그리디 알고리즘 모드(정식 레시피)
FIXED_SYNERGY_PLOT_MIN_EDGE_CORR = 0.5  # 그룹 구조 시각화에 그릴 간선의 최소 |상관계수|

# ── Step 7(커널 HI 피처 생성) ────────────────────────────────────────────
FIXED_KERNEL_SYNERGY_GROUPS_JSON = None # synergy.py 산출물 경로. None=자동탐색
FIXED_KERNEL_ALPHA = 1.0                # Ridge 회귀 정규화 강도
FIXED_KERNEL_GAMMA = None               # RBF 커널 폭. None=sklearn 기본(1/n_features)
FIXED_KERNEL_N_COMPONENTS = 100         # Nystroem 근사 랜드마크 포인트 수
FIXED_KERNEL_MAX_FEATURES = None        # 시나리오당 최대 커널 HI 개수. None=무제한
FIXED_MIN_RAW_PARTIAL_CORR = 0.1        # 커널 HI가 "진짜 비선형 시너지"로 인정받기
                                         # 위한 최소 편상관계수 문턱(0~1)
FIXED_COMBINED_REDUNDANCY_THRESHOLD = 0.95  # raw+kernel 결합 다중공선성 판정
                                         # 상관계수 임계값(0~1)
FIXED_KERNEL_TAG = None                 # 산출물 태그. None=ACTIVE_P1_TAG에서 자동 파생

# ── Step 8(SCR Phase 1 학습) ─────────────────────────────────────────────
FIXED_TRAIN_CYCLE_FRAC = None           # 학습에 쓸 사이클 비율(0~1). None=1.0(전체)
FIXED_BETA_MIN = None                   # L0 게이트 온도(temperature) 최소값.
                                         # None=train.py 기본 0.1
FIXED_L0_WARMUP_EPOCHS_OVERRIDE = None  # L0 페널티 warmup 에폭 수 오버라이드.
                                         # None=yaml 값 사용
FIXED_L0_NORM_CONSTANT = None           # L0 페널티 정규화 상수. None=n_scenarios로 나눔(2026-12-04 기본: noscen 게이트 2개 평균)
                                         # (scen=6, noscen=2 — 같은 lambda_l0라도 게이트당
                                         # 실효 압력이 3배 차이남). 지금 noscen 대조군을
                                         # scen(n_scenarios=6)과 동일 압력으로 맞추려고 6
                                         # 고정 — 비교 끝나면 None으로 되돌릴 것.
FIXED_VAL_RMSE_EPSILON = 0.00005        # 체크포인트 선택 시 val_rmse 개선 판정 최소폭
FIXED_DEVICE = None                     # 연산 장치. None=auto(cuda 우선) — Step 8/9 공용
FIXED_CHARGE_PROBE_M = None             # 충전 probe 게이트 top-m 오버라이드(수동
                                         # ablation 전용). None=cfg 기본값(10)
FIXED_DISCHARGE_PROBE_M = None          # 방전 probe 게이트 top-m 오버라이드.
                                         # None=cfg 기본값(10)
FIXED_SCEN_K_COUNT = None               # 시나리오별 회귀 게이트 top-k 오버라이드.
                                         # None=cfg 기본값(25)
# kernel_features_pkl/interaction_json을 둘 다 못 찾았을 때(Step 5~7을 건너뛴 경우)
# 쓰는 최종 폴백 — 리팩토링 이전 레거시 고정 산출물.
FIXED_LEGACY_V4_KERNEL_FEATURES_PKL = (
    "legacy_results/experiments/phase1_lab/results/"
    "kernel_group_features_k25_full_N2_kernel_v3.pkl"
)
FIXED_LEGACY_V4_INTERACTION_JSON = (
    "legacy_results/experiments/phase1_lab/results/"
    "hi_scenario_interaction_k25_full_N2.json"
)

# ── Step 9(평가) ──────────────────────────────────────────────────────────
FIXED_TEST_CHECKPOINT_OVERRIDE = None   # 평가에 쓸 체크포인트 경로 수동 오버라이드.
                                         # None=<run-dir>/checkpoints/best_by_saturation.pt
FIXED_EVAL_ROUTED_KERNEL = True         # hard/soft 평가에서 커널 HI 블록을 예측 시나리오로 다시 고름
                                         # (2026-11-05 누수 수정). False=수정 전 동작(정답 시나리오
                                         # 커널 HI 사용) — 어블레이션 재현용

# ── 데이터 변형(Step 2 전용) ──────────────────────────────────────────────
FIXED_SKIP_SHAPE = False                # 형상 이상치 필터 비활성화 여부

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
# Step 5~9(interaction.py/synergy.py/kernel.py/train.py) 공통 모델/학습 설정
# ═══════════════════════════════════════════════════════════════════════════
# scenario.axis/axis_config·data.data_dir/seg_data_dir은 위 FIXED_SEG_AXIS/
# ACTIVE_AXIS_CONFIG/FIXED_CANONICAL_DATA_DIR/SEG_DATA_DIR을 그대로 참조한다
# (값이 여러 곳에 중복되지 않도록).
P1_MODEL_CONFIG: dict = {
    "data": {
        "data_dir": FIXED_CANONICAL_DATA_DIR,
        "seg_data_dir": FIXED_CANONICAL_SEG_DATA_DIR,
        "is_cross_dataset_evaluate": False,
        "train_ratio": 0.6,
        "val_ratio": 0.2,
        "test_ratio": 0.2,
        "min_cycles_per_cell": 10,       # 셀당 최소 사이클 수(미만이면 제외)
        "io_workers": 16,                # 데이터 로딩 병렬 워커 수
        "use_initial_capacity": True,    # 초기 용량 기준 SOH 정규화 여부
        "nominal_capacities": {"MIT": 1.1, "HUST": 1.2},  # 데이터셋별 공칭 용량(Ah)
        "datasets": FIXED_CANONICAL_DATASETS.copy(),
    },
    "classifier": {
        "charge_probe_m": 10,            # 충전 probe 게이트 top-m
        "discharge_probe_m": 10,         # 방전 probe 게이트 top-m
    },
    "model": {
        "d_probe": 64,                   # 분류기 은닉 차원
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
        "regression_model": "transformer",       # 회귀 헤드 종류: mlp|transformer|i_transformer|resnet_tab|ft_transformer
        "mlp_hidden_dims": [128, 64],
        "direction_gate_only": True,     # 2026-12-04: 방향(충전/방전)별 게이트 하나씩만 — probe 게이트·분류기 없음.
                                         # noscen(assign none) 전용, drop_probe_from_regression=True·lambda_scen=0과 함께
        "drop_probe_from_regression": True,  # True면 cap_head 입력에서 probe_x 제외(mlp/resnet_tab/transformer/i_transformer 지원, ft_transformer만 미지원)
        "probe_union_into_scen": False,  # True면 probe_x를 따로 붙이지 않고 회귀 raw HI 블록을 x·OR(z_probe, z_scen) 한 덩어리(N_HI칸)로 — drop_probe_from_regression=False와 함께 써야 함
        "soc_ref_to_regression": ACTIVE_SOC_REF_TO_REGRESSION,  # True면 cap_head 입력에 q_ref 1칸 추가(mlp/resnet_tab만 지원)
    },
    "loss": {
        "lambda_scen": 0.0,              # 분류 CE 손실 가중치. 0=분류기 없음(2026-12-04 noscen 기본, 옛 scen은 0.01)
        "lambda_l0": 0,               # L0 희소화 페널티 가중치(기본값 — 보통 ACTIVE_LAMBDA_L0_OVERRIDE로 덮어씀)
        "lambda_l0_auto": False,          # lambda_l0 자동 계산 여부
        "lambda_l0_schedule": "delayed_warmup",  # none|delayed_warmup|exp_ramp|cyclic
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
    "evaluation": {
        "metrics": ["rmse", "mae", "r2", "mape"],
        "rep_cells_per_dataset": 5,      # 플롯에 쓸 데이터셋별 대표 셀 수
    },
    "scenario": {
        "axis": FIXED_SEG_AXIS,
        "axis_config": ACTIVE_AXIS_CONFIG.copy(),
    },
    "regression": {
        "scen_k_count": 25,              # 시나리오별 회귀 게이트 top-k
    },
}
