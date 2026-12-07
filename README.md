# SEGMENT_SOH_ESTIMATION

부분 충전·방전 구간(세그먼트)에서 배터리 SOH를 추정하는 파이프라인이다.

사이클 전하량의 20% 길이 세그먼트 하나에서 HI(health indicator) 63개를 계산한다. 모델은 충전용과
방전용 게이트로 HI를 고르고, 회귀기 하나로 SOH를 예측한다. 게이트와 회귀기는 손실 하나
(MSE + λ·L0)로 함께 학습한다.

## 흐름

```
원본 데이터 ─1→ 공통 형식 ─2→ 이상 사이클 제거 ─3→ 무결성 검사 ─4→ 세그먼트 HI ─5→ 학습 ─6→ 평가
```

| 스텝 | 스크립트 | 입력 | 출력 |
|---|---|---|---|
| 1 변환 | `1_convert/convert_unified.py` | `_0_data_raw/` 원본(MIT `.mat`, HUST `.pkl`, TJU, CALCE) | `_1_data_unified/{데이터셋}/{셀}.pkl` |
| 2 전처리 | `2_preprocess/preprocess.py` | `_1_data_unified/` | `_4_data_hi/clean/{데이터셋}/{셀}.pkl` |
| 3 검사 | `3_integrity/check_integrity.py` | `_4_data_hi/clean/` | 검사 보고(데이터는 고치지 않는다) |
| 4 HI 추출 | `4_hi_analysis/hi_correlation.py` | `_4_data_hi/clean/` | `_4_data_hi/q_frac_ref/{태그}/seg/`, `cycle/`, `step_4_result/` |
| 5 학습 | `5_train/train.py` | `…/seg/`, `…/cycle/` | `model_lib/results/p1v2_runs/{run}/` |
| 6 평가 | `6_eval/test.py` | run 폴더 | 같은 run 폴더의 `metrics/`, `predictions/`, `figures/` |

`_4_data_hi/`는 저장소 밖의 드라이브에 있다. 위치는 `data_directories.py`의 `_D_ROOT` 하나로 정한다.
`{태그}`는 세그먼트 설정(`ACTIVE_AXIS_CONFIG`)으로 만들어지므로, 설정을 바꾸면 다른 폴더에 쌓인다.

## 설치

```bash
conda create -n LFP_SOH_SEGMENT python=3.10
conda activate LFP_SOH_SEGMENT
pip install -r total_requirements.txt     # torch는 파일 머리말의 CUDA 빌드 설치 방법을 따른다
pip install -e .
```

`pip install -e .`를 건너뛰면 각 스텝이 `ModuleNotFoundError`로 멈춘다. 이 설치로 `parameters`,
`data_directories`, `common`, `models`, `datasets`, `training`, `evaluation`, `utils`를 실행 위치와
상관없이 import할 수 있다. 뒤의 다섯 개는 `model_lib/` 아래 폴더다(`pyproject.toml`).

## 실행

```bash
python run_pipeline.py                  # 전체(Step 1~6)
python run_pipeline.py 4                # HI 추출부터
python run_pipeline.py 5                # 학습 + 평가(추출된 데이터 재사용)
python run_pipeline.py 5 --to-step 5    # 학습만
python run_pipeline.py 6                # 가장 최근 run 평가
python 6_eval/test.py --run-dir model_lib/results/p1v2_runs/<run>   # 특정 run 평가
```

실험값은 CLI가 아니라 `parameters.py`에서 바꾼다.

| 무엇을 | 어디서 |
|---|---|
| 데이터셋 | `FIXED_CANONICAL_DATASETS`(학습·평가), `FIXED_DATASET_GROUP`(추출: lfp=MIT·HUST, ncm=TJU·CALCE) |
| 세그먼트 폭과 개수 | `ACTIVE_AXIS_CONFIG`의 `n2`(폭), `n_seg`(방향당 개수). 바꾸면 Step 4부터 다시 돌린다 |
| 희소화 세기 λ | `ACTIVE_LAMBDA_L0_OVERRIDE` |
| 시드 | `ACTIVE_SEED`(모델), `ACTIVE_SPLIT_SEED`(셀 분할) |
| 회귀기 구조, 학습률, 에폭 | `MODEL_CONFIG` |
| run 폴더 이름 | `ACTIVE_RUN_TAG` |

## 모델

| 구성 | 파일 | 내용 |
|---|---|---|
| HI | `4_hi_analysis/tools/hi_compute.py`, `model_lib/utils/hi_schema.py` | 통계 20, 미분 20, 플래토 20, 형태 거리 6. 용량이 새는 후보 3개를 빼고 63개를 쓴다 |
| 세그멘터 | `common/scenario/q_frac_ref.py` | 방향마다 폭 `n2` 세그먼트를 같은 간격으로 놓는다. 기준 전하량은 직전 사이클 값에 오차를 넣어 쓴다 |
| 게이트 | `model_lib/models/hard_concrete.py` | HardConcrete 게이트. 충전용 하나, 방전용 하나 |
| 회귀기 | `model_lib/models/regressors.py` | 기본은 Transformer. 입력은 HI 토큰과 메타 토큰(방향, 초기 용량) |
| 모델 | `model_lib/models/gated_soh_model.py` | 게이트를 지난 HI를 회귀기에 넣어 SOH 비율을 낸다 |
| 손실 | `model_lib/training/loss.py`, `l0_scheduler.py` | MSE + λ·L0. λ는 50에폭 동안 0, 그 뒤 100에폭에 걸쳐 올린다 |
| 데이터 | `model_lib/datasets/segment_dataset.py` | 셀 단위로 train/val/test = 0.6/0.2/0.2. 정규화 통계는 train으로만 구한다 |

체크포인트는 λ가 목표값에 도달한 뒤(150에폭 이후)의 에폭 가운데 검증 RMSE가 가장 낮은 것을 고른다.
차이가 5e-5 안이면 게이트 확률이 0이나 1 쪽으로 더 갈린 에폭을 고른다.

## run 폴더

```
model_lib/results/p1v2_runs/{MMDD_HHMM}_p1v2_{태그}_seed{시드}/
  config.yaml                이 run의 설정. 평가는 parameters.py가 아니라 이 파일을 읽는다
  parameters_snapshot.txt    학습 시점의 parameters.py
  p1v2_summary.json          선택된 에폭, 쓴 λ와 시드, HI 개수 등 run 요약
  checkpoints/best_by_saturation.pt
  logs/train_log_v2.csv, loss_curves.png
  gates/regression_HIs.json            방향별 HI 순위(gate_prob)
  gates/regression_effective_HIs.json  방향별로 실제 열린 HI
  metrics/metrics.json                 시험 셀 RMSE 등(test.oracle.*)
  predictions/test_predictions.csv     세그먼트별 예측
  figures/
```

## 실험 스크립트와 검증

- `run_noscen_sweep.py`, `run_p0_sweep.py`, `run_repro_sweep.py`: 여러 설정을 차례로 학습하고 표로 모은다.
  실행 중에 `parameters.py`를 고쳐 쓰고 끝나면 되돌리므로, 도는 동안에는 그 파일을 손대지 않는다.
- `checks/check_removal.py`: 코드를 고친 뒤 추출·학습·평가 결과가 기준값과 비트 단위로 같은지 본다.
  `python checks/check_removal.py --stage R12`(약 8분, CPU). `--stage`에는 가장 최근 단계를 준다.
- `3_integrity/test_qfref_hold.py`: 세그멘터의 기준 전하량 고정과 오차 주입 단위 테스트.

## 옛 이름

파일과 키 가운데 일부는 기존 run과 데이터를 읽기 위해 옛 이름을 그대로 둔다. 코드 주석에서도
같은 뜻으로 쓴다.

| 이름 | 지금 뜻 |
|---|---|
| `scenario`, `scen_gates`, `scen_idx`, `seg_{s}` | 방향(0=충전, 1=방전)과 그 게이트 |
| `oracle` | 유일한 평가 방식. 각 세그먼트를 실제 방향의 게이트로 보낸다 |
| `cap_head`, `d_head` | 회귀기와 그 은닉 폭 |
| `p1v2`, `train_log_v2`, `best_by_saturation` | run 폴더와 파일 이름의 일부. 뜻은 없다 |

변경 이력은 `CHANGELOG.md`에 있다.
