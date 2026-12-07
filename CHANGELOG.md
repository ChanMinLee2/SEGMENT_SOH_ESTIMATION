# 변경 이력

코드 주석에 있던 날짜별 변경 기록을 옮겨 둔 파일이다. 코드 주석은 현재 로직만 설명하고,
"언제 왜 바뀌었는지"는 여기와 git log에 둔다. 최근 항목이 위에 온다.

## 여러 파일에 걸친 정리

### 2026-12-07 (R10~R12)
- R10: 쓰이지 않는 코드를 지웠다. 저장만 하고 읽지 않던 것(`SCRModel.n_classes`, `_PROJECT_ROOT`,
  `L0LambdaScheduler`의 `total_epochs`, `compute_metrics`의 `names`, `_build_cell_df`의 `policy`),
  호출이 없던 것(`tqdm` 래퍼, `Segmenter.fit`, `hi_compute.hi_names`와 그 `__main__` 블록,
  `W.dQ`·`W.vrange`), 안 쓰는 import와 상수(`sys`, `get_hi_cols_for_seg`, `STEP_DIR`, `_MORPH_GRID`,
  `_PHASE_POS`), 저장소에 없는 `legacy_results/` 경로, `6_eval/test.py`의 `5_train` 경로 추가가 대상이다.
  `logics.resolve_cache_and_axis_dir`는 `q_frac_ref`가 아닌 축을 받으면 오류를 낸다.
- R11: 옛 이름과 문구를 지금 의미로 바꿨다. 스텝 이름은 "모델 학습"·"모델 평가", 로그 접두사는
  `[train]`·`[test]`다. 그림 제목과 출력 문구의 "시나리오"는 "방향"으로, 데이터셋 범례는 실제 그린
  데이터셋으로 바꿨다. 예측 dict의 키는 `soh_pred`·`soh_true`다(값이 SOH 비율이다). 다른 파일이
  가져다 쓰는 함수는 밑줄을 뗐다(`plot_loss_curves`, `plot_gate_probs`, `plot_scatter`,
  `plot_capacity_curves`, `save_scen_masks_to_json`, `save_effective_regression_his`).
  `model_lib/training/scr_trainer.py`는 `l0_scheduler.py`로 이름을 바꿨다. 옛 존 이름(`dis_hi`,
  `chg_lo`)은 코드에서 없앴다. 저장되는 파일의 이름·키·값은 바뀌지 않았다.
- R12: 코드의 이름을 논문 용어(게이트, 회귀기, SOH)에 맞췄다. `SCRModel`→`GatedSOHModel`
  (`models/gated_soh_model.py`), `SCRLoss`→`GatedSOHLoss`(`training/loss.py`),
  `SCREvaluator`→`SOHEvaluator`(`evaluation/evaluator.py`), `cap_heads.py`→`regressors.py`
  (`MLPRegressor`, `TransformerRegressor`, `ITransformerRegressor`, `ResNetTabRegressor`,
  `build_regressor`), 모델 출력 키 `cap_pred`→`soh_pred`, `P1_MODEL_CONFIG`→`MODEL_CONFIG`,
  `ACTIVE_P1_TAG`→`ACTIVE_RUN_TAG`. 저장 형식에 묶인 이름(`cap_head` state_dict 키, `d_head` 설정 키,
  `p1v2_runs/`, `p1v2_summary.json`, run 폴더의 `_p1v2_`)은 그대로다.

## run_pipeline.py

### 2026-12-06 (R9)
- 실험 폴더는 학습(Step 5)이 실행 범위에 있을 때만 만든다. Step 6만 돌릴 때 방금 만든 빈 폴더가
  "가장 최근 run"으로 골라지는 문제를 막기 위해서다.

### 2026-12-04 (R2~R6)
- R2: Step 7(커널 HI 피처 생성)과 결합 다중공선성 배제를 제거했다.
- R3: Step 6(HI 시너지 그룹 구성)과 시너지 다중공선성 판정을 제거했다.
- R4: Step 5(HI-시나리오 상호작용 검정)와 그 결과로 만들던 공유 게이트를 제거했다.
- R6: 빈 번호를 없애려고 학습·평가 폴더를 8·9번에서 `5_train/`·`6_eval/`로 개명하고 스텝 번호도
  8→5(학습), 9→6(평가)로 당겼다. 스텝은 1~4(데이터), 5(학습), 6(평가)가 됐다.

### 2026-10-17
- 스텝 하위 프로세스에 `PYTHONIOENCODING=utf-8`을 기본으로 넣었다. 출력이 파일이나 파이프로
  리다이렉트되면 Windows Python이 stdout 인코딩을 cp949로 잡아서, 로그 문구의 em dash 같은 문자를
  print하다가 `UnicodeEncodeError`로 스텝이 실패 처리됐다. 연산과 저장은 끝났는데 마지막 print에서만
  죽는 경우도 있었다.

### 2026-10-02
- 축 정보(`--seg-axis`, `--axis-config`)를 CLI로 넘기던 블록을 없앴다. `train.py`가 마지막으로 이
  인자를 받던 스텝이었는데, `parameters.py`의 `FIXED_SEG_AXIS`/`ACTIVE_AXIS_CONFIG`를 직접 읽게 됐다.
- Step 5(`train.py`)에는 `--output-dir`만, Step 6(`test.py`)에는 `--run-dir`만 넘긴다. 나머지 인자
  (seed, split-seed, device, max-epochs, patience, batch-size, tag, lambda-l0-override, checkpoint,
  rep-cells 등)는 각 스크립트가 `parameters.py`에서 직접 읽는다.

### 2026-09-29
- 이 실행기의 CLI를 스텝 선택(`from_step`, `--to-step`)만 남기고 모두 없앴다. 그전에는 `ACTIVE_*`
  값을 CLI로도 덮어쓸 수 있어서, 이 파일이 `parameters.py` 말고 또 하나의 파라미터 입력 경로가 되어
  있었다. 한 번만 다르게 돌리려면 해당 스텝 스크립트를 직접 실행한다.
- `hi_correlation.py`가 CLI를 받지 않게 됐다(`parameters.py` 직접 참조). 세그먼트별 HI 추이·오버레이
  플롯(`hi_segment_viz.py`)을 `4_hi_analysis/plot.py`로 합치고 `hi_correlation.py`의 `main()`이 끝에서
  부르게 해서, Step 4는 엔트리 하나로 추출·상관 분석·플롯을 한 프로세스에서 처리한다.

### 2026-09-24
- `5_model/`(코드 없이 옛 run 아카이브만 남은 폴더)을 `legacy_results/`로 개명했다. 이때 생긴 번호
  공백을 없애려고 HI 세그먼트 시각화를 HI 상관 분석과 같은 Step 4로 합치고 뒤 스텝을 한 칸씩
  당겼다(구 6~10 → 5~9). 폴더 이름도 함께 바꿔 "폴더 번호 = 스텝 번호"를 유지했다.

### 2026-09-23
- `5_model/` 전체를 스텝 폴더와 `model_lib/`(공유 코드)로 재분배했다. 새 run은 모두
  `model_lib/results/` 아래에 쌓인다. 기존 run 데이터(noscen/scen/HI63/64/66 등, 대용량)는 옮기지 않고
  `legacy_results/experiments/phase1_lab/results/`에 그대로 뒀다. Step 6을 단독 실행할 때 두 위치를
  모두 뒤져 더 최근 run을 고르는 것은 이 때문이다.

### 2026-09-21
- CLI 파라미터를 "자주 바꾸는 것"과 "거의 안 바꾸는 것"으로 나눠 `parameters.py`로 옮겼다.
  `--include-stat-leak`/`--exclude-dqdv-leak` 두 플래그는 `--n-hi {63,64,66}` 하나로 합쳤다.

### 2026-09-20
- Step 5·6 하위 프로세스에 `SOH_EXCLUDE_STAT_LEAK`/`SOH_EXCLUDE_DQDV_LEAK`을 매번 "0"/"1"로 명시해
  넘기게 고쳤다. 그전에는 "필요할 때만 추가"였는데, 호출 셸에 `SOH_EXCLUDE_STAT_LEAK=1`이 이미 켜져
  있으면 `--n-hi 66`을 줘도 지워지지 않고 조용히 무시됐다.

### 2026-09-18
- 상호작용 검정 → 시너지 그룹 → 커널 HI를 학습 앞단 스텝으로 넣었다(2026-12-04 R2~R4에서 모두 제거).

### 2026-09-03
- SCR Phase 1 학습을 `train.py`(v0~v5 게이트 안정화 계보)로 바꾸고 기본 레시피를 v4로 맞췄다.
  옛 시나리오 분류기 스텝과 옛 SCR Phase 2 스텝은 파이프라인에서 없앴다. `train.py`가 게이트와
  회귀 헤드를 포함한 단일 모델을 한 번에 학습한다.

### 2026-08-15
- Step 4(HI 추출)의 기본 동작을 "항상 재추출"에서 "캐시가 있으면 재사용"으로 뒤집었다. 그전에는 낡은
  캐시를 실수로 쓰지 않으려고 항상 `--force`였는데, 캐시만 미리 만들어 두려는 실행에서도 매번 다시
  추출되는 것이 비효율적이었다. 강제 재추출은 명시할 때만 한다.

## common/scenario/

### 2026-12-05 (R7)
- 시나리오 시절의 파일을 지웠다: `q_frac_wide.py`(부모 클래스), `qfrac.py`(6시나리오 기본 spec),
  랜덤 창·곡선 헬퍼. 세그멘터는 `q_frac_ref` 하나만 남았다.
- `q_frac_ref.py`에서 시나리오 시절의 분기를 지웠다: 존 3개(hi/mid/lo, `n1`·`n_samples`) 배치,
  존 라벨(`assign="position_bin"`, `"mid_nmid"`), 랜덤 창(`random_segment`), n2 범위 모드
  (`n2_start`/`n2_end`), 사인파 노이즈(`noise_mode="sine"`). 옛 설정을 주면 오류를 낸다.
- `get_spec`의 `params` 키와 순서는 R7 전과 같게 뒀다. 데이터 폴더와 run의 `scenario_spec.json`이
  비트 단위로 같아야 하기 때문이다.
- 데이터 폴더 태그 공식을 `path_tag.py` 하나로 합쳤다. 그전에는 `parameters._qfref_axis_tag`와
  `4_hi_analysis/logics._qfw_tag`/`_qfref_tag`가 같은 공식을 따로 갖고 있었다. 옛 설정의 태그도 계속
  만든다(옛 데이터 폴더를 찾는 데 쓴다).

### 2026-12-04
- 세그먼트 배치를 "방향마다 사이클 전체를 덮는 k개"로 바꿨다(noscen). k = max(n_seg, ceil(1/n2)).

## parameters.py, data_directories.py

### 2026-12-05 (R7)
- 옛 축 설정(존 배치, 시나리오 라벨 등)은 세그멘터가 거부한다. 폴더 이름만 `path_tag.py`가 계속 만든다.

### 2026-12-04
- `n_seg`를 넣었다. 방향마다 폭 n2인 세그먼트를 [0, 1-n2]의 같은 간격 시작점에 두고,
  개수는 max(n_seg, ceil(1/n2))다. `n1`·`n_samples`(존 개념)는 쓰지 않는다. 6은 옛 nf와 같은 개수다.

### 2026-08-08
- 디스크 공간 때문에 데이터 루트 세 개를 C 드라이브에서 D 드라이브로 옮기면서 `data_directories.py`를
  만들었다. 그전에는 파일 26개 이상이 각자 `PROJECT_ROOT / "_4_data_hi"`를 따로 적고 있어서,
  드라이브를 옮길 때마다 그만큼 고쳐야 했다. `_2_data_clean`은 코드가 쓰지 않는 옛 데이터이고,
  전처리 출력은 `_4_data_hi/clean`이다.

## 1_convert/

### 2026-09-05
- TJU(Tongji NCM)와 CALCE(CS2/CX2, LCO) 변환기 `convert_tju.py`, `convert_calce.py`를 추가했다. 공용 유틸은 `convert_unified.py`에서 가져다 쓰고, `convert_unified.py`의 `main()`은 순환 import를 피하려고 두 변환기를 쓸 때 import한다.
- TJU/CALCE 원본 위치를 디스크 공간 때문에 D 드라이브(`EXTERNAL_DATA_ROOT / "_0_data_raw"`)로 옮겼다. 경로는 `data_directories.py`에서 가져온다.
- `convert_unified.py`에 `_make_time_relative`를 추가했다. TJU/CALCE 원본의 `time_s`가 파일 또는 셀 전체 기준 누적 시간이라 사이클별 상대 시간으로 바꿔야 했다.
- `_plot_sample_cells`가 TJU/CALCE 대표 셀도 그리게 했다. 폴더가 없으면 건너뛴다.
- TJU 원본 형식(컬럼, `cycle number`가 리셋 없이 증가, `<I>/mA` 부호)을 `CY25-05_1-#1.csv` 샘플로 실측 확인했다.
- CALCE 원본 형식이 셀과 날짜에 따라 Arbin xlsx (A)와 원시 채널 덤프 txt (B)로 갈리는 것을 실측 확인했다.
- CALCE (A) 형식: `Discharge_Capacity(Ah)`가 사이클마다 리셋되지 않고 파일 전체에 걸쳐 누적됨을 확인했다(`CS2_33_1_10_11.xlsx`에서 cycle 2의 최솟값이 cycle 1의 최댓값과 일치). 그래서 사이클 안의 최댓값 - 최솟값을 용량으로 쓰게 했다. `Cycle_Index`가 파일마다 1로 리셋되는 것도 확인했다(CS2_33의 연속된 두 주간 파일이 둘 다 1~50).
- CALCE (B) 형식: `Capacity` 단위를 처음에는 mAh(/1000)로 가정했으나 CS2(정격 1.1Ah)의 최댓값이 약 0.1Ah로 나와 /100으로 고쳤다. 공식 문서가 없는 추정값이다.
- CALCE (B) 형식: 전류 부호로 만든 로컬 사이클 가운데 노이즈가 만든 가짜 사이클을 직전 사이클에 합치는 `_merge_short_local_cycles`와 기준값 `_MIN_LOCAL_CYCLE_ROWS = 100`을 넣었다(CS2_8 실측: 진짜 사이클 200~500행, 가짜 사이클은 대부분 10행 미만, 1410개 중 78개).
- CALCE (B) 형식 재검증(`4_hi_analysis/hi_correlation.py` Step 4 통합 중 발견): (B)만 있는 셀(CS2_8, CS2_21, CX2_31)은 재구성한 사이클이 수 분짜리 조각이라 Step 4의 완전 사이클 기준(q_local ≥ capacity_Ah × 0.30)에 전부 걸려 빠진다. q_local/capacity_Ah가 1.8~2.3%였다. (B) 형식의 공식 문서가 필요해 수정은 보류했고, Step 4 데이터는 16셀 중 13셀로 진행한다.

## 2_preprocess/

### 2026-09-05
- `preprocess.py`의 `--dataset`에 `tju`, `calce`를 추가했다. 필터는 컬럼 형식만 보므로 그대로 재사용한다.
- 필터1(`_remove_empty_cycles`)에 "discharge 행이 없는 사이클 제거" 조건을 추가했다. CALCE는 원본 파일이 세션 경계에서 끊겨 충전만 있는 조각 사이클이 생긴다(16셀에서 49건, `capacity_Ah`가 0.0). MIT/HUST/TJU에서는 이 조건에 걸리는 사이클이 0건임을 확인했다.

### 2026-08-05
- 필터4의 충전 CC 전환 갭 판정을 사이클 단위에서 행 단위로 다시 설계했다. 전에는 사이클 안의 최대 dt 하나로 사이클 전체에 `chg_gap_seg`를 찍었다. MIT batch2는 사이클마다 약 306초짜리 구조적 공백이 한 곳 있어 사이클의 99.94%가 걸렸고, Step 4가 그 사이클들의 충전 세그먼트 HI를 전부 건너뛰었다(docs/DATASET_ANOMALIES.md "충전 단절의 배치별 편중"). 지금은 그 dt가 걸린 행에만 플래그를 찍고, Step 4는 그 행의 dt만 중앙값으로 바꾼다.

### 날짜 미상
- 필터 임계값(필터4~7)을 명령줄 인자에서 `main()`의 상수로 옮겼다. 명령줄로 바꿔 쓴 적이 없었기 때문이다.
- 필터4(`_remove_dt_gap_cycles`)는 `4_hi_analysis/hi_correlation.py` 안에 있던 로직을 옮겨 온 것이다.
- 필터7(`_remove_shape_outlier_cycles`)은 진단 스크립트 `diagnose_shape_outliers.py`의 로직을 합친 것이다.
- `plot_cleaning_report.py`는 `plot_dropped_segments.py`의 그림 형식을 바탕으로 만들었다.

## 3_integrity/

### 2026-11-18
- 세그멘터 q_frac_ref에 기준 용량 고정 모드(`ref_hold_period`)가 생기면서 단위 테스트 `test_qfref_hold.py`를 추가했다.

### 2026-09-08
- `plot_qfref_noise_offset.py`의 예시 셀에 TJU(온도 그룹 25/35/45°C마다 하나)와 CALCE(CS2, CX2 대표와 txt·xlsx가 섞인 CX2_16)를 추가했다.
- 같은 스크립트의 조건별 색을 offset_amp 값 기준에서 조건 순서 기준 팔레트(`_COND_COLORS`)로 바꿨다. offset_amp가 같은 조건이 여럿(재보정 유무 등) 생기면서 서로 다른 조건에 같은 색이 갈 수 있었기 때문이다.

### 2026-09-05
- `check_integrity.py`가 TJU(55셀)와 CALCE(16셀) 폴더도 검사하게 했다.

### 2026-08-10
- `plot_qfref_noise_offset.py`의 바탕이 된 `plot_qfref_noise.py`를 만든 날짜다. 그 파일은 이후 정리돼 지금은 없다.

## 4_hi_analysis/

### 2026-12-06
- (R9) `constants.py`: 옛 6-구간 세그먼트 이름으로 미리 만들어 두던 HI 그룹·라벨 기본값을, 그것을 읽던 `tools/` 스크립트와 함께 삭제했다. HI 그룹·라벨은 `hi_correlation.py::main()`이 실행마다 `logics.build_hi_groups()`로 만든다.
- (R9) `hi_correlation.py`: 옛 `tools/` 스크립트용으로 하던 HI 계산 함수 재수출을 그 스크립트들과 함께 지웠다.
- (R9) `plot.py::_compute_step4_plain_label`: 세그먼트 접미사가 옛 2단어(`_dis_hi`)에서 방향 1단어(`_dis`)로 바뀌었는데 `rsplit("_", 2)`를 그대로 써서 `v_mean_cw` → `v_mean`처럼 HI 이름 끝 단어가 잘리던 버그를 고쳤다.

### 2026-12-05
- (R7) `tools/seg_diagnose.py`를 삭제했다. 존·시나리오 진단 도구였고 `plot.py`로 흡수하지 않았다.

### 2026-12-04
- `logics.py::_extract_segment_rows`: 형태 HI의 BOL 기준 묶음을 "같은 방향·같은 슬롯"으로 잡았다(n_seg full 배치 도입). 방향 하나로만 묶으면 0% 위치 세그먼트 하나가 모든 위치의 기준이 되어 위치 차이가 형태 거리에 섞인다.

### 2026-10-05
- `plot.py`: `_plot_step4_axis_aware_cycle_segments`(진단 그림 4번)와 전용 색 계열 `_STEP4_SEG_CMAPS`를 새로 만들었다. 3번 그림은 하드코딩된 `_STEP4_SEG_BOUNDS=[0,0.4,0.7,1.0]` 3구간 스케치라 `assign="none"`(no_scen)처럼 구조가 달라지는 축 변형을 반영하지 못했다. no_scen 검증 중에 발견했다.

### 2026-10-01
- `logics.py`: `load_or_extract()` 하나에 묶여 있던 캐시 로드, 전체 추출, 결과 저장, wide df 재구성을 `load_cache` / `extract_all_datasets` / `save_extraction_results` / `build_flat_correlation_df` 4개로 나눴다. "로드", "추출", "저장"은 서로 다른 책임이라는 지적에 따른 것이다. 한 데이터셋이 끝날 때마다 저장하던 방식은 "전부 추출 → 전부 저장" 두 단계가 됐다(최종 저장 결과는 같다). `build_flat_correlation_df`는 그전까지 `load_or_extract()` 안에서만 쓰여 `_` 접두 비공개 함수였다.
- `hi_correlation.py`: `axis_dir`을 `load_cache()`가 돌려주므로 통계 계산 직전에 `resolve_cache_and_axis_dir()`를 한 번 더 부르던 중복 호출을 없앴다.
- `plot.py`: `tools/` 밑에 따로 있던 독립 실행용 진단 스크립트 3개(`plot_cell_cycles.py`, `plot_cycle_segments.py`, `plot_all_mit_cells.py`)를 흡수하고 원본을 삭제했다. 각자의 argparse CLI는 `STEP4_DIAG_PLOTS` 번호 선택과 `parameters.py`의 `FIXED_STEP4_DIAG_*`로 대체했다. `flat_thresh`/`fhigh_thresh`는 원본부터 기본 비활성(0.0)이라 `parameters.py`로 올리지 않았다.
- `plot.py`: 스크립트마다 따로 있던 한국어 폰트 폴백 블록과 데이터셋 경로 딕셔너리를 하나로 합쳤다. 옛 진단 스크립트가 `{"MIT":"#3498db","HUST":"#e74c3c"}` 색을 따로 갖고 있어 `DATASET_COLORS`와 색이 어긋났던 문제 때문에 "데이터셋 색은 `DATASET_COLORS`만 쓴다"는 규칙을 정했다.
- `plot.py::_resolve_step4_dataset_dir`: `_1_data_unified`가 로컬에 없으면 `EXTERNAL_DATA_ROOT`(D:)로 폴백하게 했다. 옛 3개 스크립트는 로컬 전용 하드코딩이어서 MIT/HUST가 D:로 옮겨 간 뒤로는 데이터를 찾지 못하고 있었다.
- `plot.py::_compute_step4_qfrac`: `plot_cell_cycles.py::compute_qfrac`와 `plot_cycle_segments.py::compute_seg_times`가 각자 구현하던 같은 전하량 적분을 하나로 합쳤다. 조기 종료 조건(점 10개 미만, 0.05 Ah 미만)은 그대로다.
- `plot.py::_plot_step4_dataset_cell_cycle_overlay`: 옛 `plot_all_mit_cells.py`가 셀마다 subprocess로 `plot_cell_cycles.py`를 띄우던 것을 프로세스 안 직접 호출(ThreadPoolExecutor)로 바꿨다. 실측으로 레이스(RendererAgg 오류)를 확인한 뒤 `_STEP4_PLOT_LOCK`을 추가했다.

### 2026-09-29
- `hi_correlation.py`를 main / plot / logics / constants 4개 파일로 나눴다. `hi_correlation.py`의 994~1243행(히트맵, 산점도, 대표 셀 추이)이 `plot.py`가 됐다.
- `hi_segment_viz.py`(세그먼트별 HI 열화 추이, 오버레이)를 `plot.py`로 합치고 원본을 삭제했다. Figure 1(`hi_segment_cuts.png`, `plot_segment_cuts`)은 가져오지 않았다. 실행 조건이 `_axis == "qfrac"`이었는데 실제 축 이름은 `q_frac_ref`라 2026-09-24 축 정리 뒤로 항상 거짓인 죽은 코드였다.
- `hi_correlation.py`: CLI 인자(`--n1`, `--n2`, `--axis-config`, `--dataset-group` 등)를 모두 없애고 `parameters.py`에서만 읽게 했다. CLI 인자는 대부분 PowerShell의 JSON 인용 문제를 피하려던 것이었다. `exclude_cv`(CC 구간만 쓰기)와 형상 필터를 끈 전처리본을 입력으로 쓰는 옵션도 같은 날 제거했다.
- `tools/hi_compute.py`: HI 계산 레지스트리를 `tools/`로 옮겼다. `hi_correlation.py` 전용이 아니라 여러 `tools/` 스크립트가 함께 참조하는 독립 계산 모듈이라는 이유였다.
- `logics.py::_extract_one_cell`: 인자 해석, pkl 로드, 방전 추출, 충전 추출, 배치 거리 계산이 섞인 231줄 함수를 헬퍼(`_build_scen_lookup`, `_load_cell_pkl`, `_extract_segment_rows`, `_prepare_charge_arrays`, `_apply_batched_morph_distances`)로 나눴다. 거의 같은 코드가 두 번 복사돼 있던 방전·충전 추출 블록은 `_extract_segment_rows` 하나로 합쳤다.
- `logics.py::_extract_one_cell`: `axis_cfg`를 JSON 문자열로 왕복하지 않고 dict 그대로 워커에 넘기게 했다.
- Step 4 결과 폴더 `step_4_result/`(correlation.csv, extraction_stats.csv, manifest.json)와, 그 폴더 경로만 받아 전체 그림을 다시 그리는 `plot.py::_plot_step4_from_result_dir`를 새로 만들었다.

### 2026-09-28
- 완전 사이클 Global HI(G01~G15) 계산을 없앴다. 진단·시각화 전용이었고 모델 학습 입력이 아니었다. cycle pkl에는 `dataset/cell_id/cycle/capacity_Ah`만 남는다. 상관 히트맵의 Global 행도 함께 없어져 산점도 행이 한 칸 당겨졌다.

### 2026-09-24
- 세그멘테이션 축을 `q_frac_ref` 하나로 정리했다. 실험용 축 protocol / vwindow / rcs / cluster / q_abs / vqslope / full_cycle / test_rs는 `common/scenario/`에서 삭제했다.

### 2026-09-22
- `logics.py`: stat/diff/lfp/morph HI의 로컬 정의를 없애고 `hi_compute.py`에서만 가져오게 했다.

### 2026-09-05
- 데이터셋 그룹 "ncm"(TJU+CALCE, NCM/LCO 화학종)을 추가했다. "lfp"(MIT+HUST)는 기존 캐시 경로를 그대로 쓰고, "ncm"/"all"은 캐시와 저장 경로에 `_{group}` 접미사를 붙여 lfp 결과와 겹치지 않게 했다. 화학종별 특화 로직은 넣지 않고 LFP 카테고리도 같은 코드로 계산하기로 했다.

### 2026-08-17
- `logics.py::_dtw_batch`: 입력을 float32로 바꾸고 `_DTW_CHUNK=2000`개씩 잘라 처리하게 했다. HUST 장수명 셀(1782사이클 × 4샘플 = 7128곡선)에서 (N,50,50) 임시 배열 136MiB 할당이 실패했고, 워커 여러 개를 동시에 돌릴 때 더 심했다.

### 2026-08-16
- 모델 학습(5_train)이 세그먼트 표(세그먼트당 1행)를 그대로 읽게 됐다. `build_flat_correlation_df`의 wide df는 그 뒤로 Step 4의 상관분석·그림 전용이다.
- `logics.py`: 형태 거리 결과를 사이클 번호로 `cycle_rows`를 다시 찾아 대입하던 탓에 같은 사이클의 여러 세그먼트가 서로 덮어쓰던 버그를 고쳤다. 곡선 버퍼가 세그먼트 행 자체를 들고 있게 했다.
- `logics.py::_save_sample_csvs`: seg 샘플 CSV에 그 사이클의 세그먼트가 여러 행으로 그대로 남게 했다. 그전에는 시나리오당 1행으로 합친 것을 저장했다.

### 2026-08-15
- `plot.py::_plot_step4_correlation`: 산점도 행 인덱스가 6-시나리오 축 기준 7로 하드코딩돼 있어 세그먼트 이름 수가 다른 축에서 GridSpec 범위를 벗어나 IndexError가 나던 것을 `n_segs`로 고쳤다.

### 2026-08-05
- `chg_gap_seg`를 사이클 단위가 아니라 행 단위로 판정하게 됐다(전처리 필터4). `logics.py::_prepare_charge_arrays`는 그 행의 dt만 정상 구간 중앙값으로 바꾼다. 그전에는 `chg_gap_seg`가 하나라도 있으면 그 사이클의 세그먼트 HI 계산 전체를 건너뛰어 MIT batch2 사이클의 99.94%가 빠졌다.

### 날짜 미상
- `plot.py::_plot_step4_correlation`: 공유 컬러바의 대상 axes가 n_segs=6 기준 `[:7]`로 하드코딩돼 있던 것을 `fig.get_axes()` 전체로 바꿨다. n_segs=2인 축에서는 우연히 문제가 없었다.

## model_lib/models/regressors.py (옛 cap_heads.py)

### 2026-11-07
- TransformerHead에 옵션 세 개를 추가했다. `hi_tokens="category"`(HI 블록을 stat/diff/lfp/morph 토큰 4개로 나눔), `readout="cls"`(CLS 토큰으로 읽기), `attn_off=True`(토큰 간 attention 차단 어블레이션). 기본값이면 이전과 동작과 state_dict 키가 같다.

## model_lib/models/gated_soh_model.py (옛 scr_model.py)

### 2026-12-06
- R9: 회귀 헤드의 참조용량 q_ref 입력과 HL-Gauss 칸별 출력을 제거했다.

### 2026-12-04
- R1: 분류기(분류용 게이트, 분류 헤드, CE)와 그에 딸린 concat/union 모드를 제거했다. 옛 run 설정의 분류기 키는 `utils/legacy_config.py`가 검사한다.

## model_lib/training/loss.py (옛 scr_loss.py)

### 2026-12-06
- R9: HI 카테고리 비용 가중 L0, SOH 구간 가중 MSE, HL-Gauss 손실을 제거했다. 셋 다 기본값이 꺼져 있던 실험 토글이다.

### 2026-12-04
- R1: 분류기 CE 항과 분류용 게이트 확률 결합을 제거했다.
- R2: 커널 HI 게이트 L0 항을 제거했다.

### 날짜 미상 (docs/260915_RESULTS.md 관련)
- `l0_norm_constant`를 추가했다. L0 정규화 상수가 게이트 수에 따라 달라지는 교란을 분리해 보려는 것이다.

## model_lib/training/l0_scheduler.py (옛 scr_trainer.py)

### 2026-12-06
- R9: lambda_l0 일정 중 제곱 램프(exp_ramp)와 코사인 반복(cyclic)을 제거했다.

### 2026-09-25
- `SCRTrainer` 클래스(`fit()`, `fit_laplace()`, `run_overfit_test()` 루프)를 삭제했다. 유일한 호출자였던 `model_lib/legacy/train_scr.py`(Stage0)가 이미 삭제됐고, `5_train/train.py`는 자기 학습 루프를 직접 구현한다. 이 파일에는 `L0LambdaScheduler`만 남았다.
- `fit_laplace()`(Laplace UQ 적합)의 소비자가 없어져 `model_lib/utils/uncertainty.py`와 `scr_evaluator.py`의 `predict_dataset_uq`/`plot_uq`도 같이 정리했다(REFACTORING.md 참고).

## model_lib/datasets/segment_dataset.py

### 2026-10-04
- `build_datasets`를 서브함수로 나눴다(`_load_raw_dataframe`, `_split_cross_dataset`/`_split_same_pool`, `_apply_train_cycle_frac`). `_compute_cap_init_raw`도 `SegmentDataset.__init__`에서 분리했다. 동작 변화는 없다.
- 로컬 `_get_native_hi_cols()`를 삭제하고 `hi_schema.get_native_hi_cols()`로 합쳤다. 제외 로직이 두 곳에 복제돼 있었고, 두 함수의 출력이 같은 것을 확인했다.

### 2026-09-18
- `q_frac_lo`(세그먼트 시작 위치)를 데이터프레임과 `SegmentDataset`에 실었다. 같은 방향 안의 세그먼트를 구분해 capacity_curve 그림에서 선을 따로 그리기 위해서다. 컬럼이 없는 옛 pkl은 전부 0.0으로 둔다.

### 2026-09-12
- 진단용 `subsample_cycles_per_cell`(train 전용 사이클 단위 서브샘플링, `train_cycle_frac`)을 추가했다. 게이트당 학습 샘플 수와 사이클 안 위치 다양성의 효과를 분리해 보려는 것으로, 당시 assign="none"(풀링)과 assign="position_bin"(6갈래 분할) 비교에 썼다(docs/260909_RESULTS.md §6-5(e)).

### 2026-09-05
- `split_cells_per_dataset`와 `stratify_split_by_dataset` 옵션을 추가했다. 셀 수가 크게 다른 데이터셋(MIT 123 / HUST 77 / TJU 55 / CALCE 13)을 한 풀로 섞으면 특정 데이터셋이 한 split에 쏠릴 수 있어서다. 기본값은 False라 기존 run의 분할에는 영향이 없다.
- `nominal_capacities`에 없는 데이터셋을 `.fillna(1.0)`으로 조용히 채우던 것을 `ValueError`로 바꿨다. TJU(정격 약 3.2Ah)처럼 스케일이 다른 데이터셋이 빠지면 SOH 타깃이 틀린 채로(예: 3.2) 오류 없이 학습됐다.

### 2026-08-18
- (af9be9c) 시나리오의 마지막 세그먼트만 살아남던 덮어쓰기 버그를 고치면서 세그먼트별 HI는 native seg pkl에만 저장하게 됐다. wide pkl에서 세그먼트별 컬럼을 재구성하던 폴백(`load_dataset_wide`/`_wide_to_segments`)은 항상 빈 데이터를 돌려주다 원인과 무관한 "No data loaded" 오류로 죽었으므로 제거하고, seg 폴더가 없으면 Step 4 미실행을 알리는 오류를 바로 내게 했다.

### 날짜 미상 (docs/260810_RESULTS.md 실험9, §8-5)
- `forced_test_cells`를 추가했다. datasets 구성이 다른 run(풀링 / MIT-only / HUST-only) 사이에서 test 셀을 고정해 짝지은 비교를 하기 위해서다.

### 날짜 미상
- HI가 전부 NaN인 세그먼트를 로딩 단계에서 버리게 했다. `hi_correlation.py`가 HI를 계산하지 못한 경우(예: 충전 데이터 부족으로 q_tc < cap*0.6, `_chg_incomplete`)다. `SegmentNormalizer.fit()`은 nanmean/nanstd를 쓰므로 이런 행을 빼도 정규화 통계는 달라지지 않는다.
- 표준 DataLoader 대신 `FastTensorLoader`를 추가했다. 배치 2048에서 키마다 샘플별 `torch.stack`을 하는 비용이 에폭 시간을 크게 잡아먹었다.

## model_lib/evaluation/evaluator.py (옛 scr_evaluator.py)

### 2026-12-04
- R1: 분류기 라우팅(hard/soft)과 분류 지표를 제거했다. 평가는 정답 방향으로 라우팅하는 oracle 하나만 남았다.

### 2026-10-04
- `_plot_capacity_curves`를 `_extract_cell_series`, `_plot_capacity_curve_direction`으로 나눴다. 동작 변화는 없다.

### 2026-09-18
- capacity_curve 그림의 예측 선을 scen_idx(zone) 단위 평균 대신 `q_frac_lo`로 정렬한 세그먼트 순번별로 따로 그리게 했다.

### 2026-09-08
- 데이터셋별 breakdown(`dataset_<이름>`)과 `_infer_dataset_from_cell_id`를 추가했다. 4개 데이터셋(MIT/HUST/TJU/CALCE)을 함께 학습한 run에서 데이터셋별 성능 차이를 보기 위해서다. 셀 이름 규칙은 `1_convert/convert_*.py`가 만든 실제 이름으로 확인했다.

## model_lib/utils/hi_schema.py

### 2026-11-07
- `get_hi_category_counts()`를 추가했다. cap_heads.py의 카테고리 토큰 분할에 쓴다.

### 2026-10-04
- HI 순회 순서와 제외 로직을 `_iter_included_hi_keys` 하나로 합쳤다. 전에는 `segment_dataset.py`가 같은 제외 로직을 따로 복제하고 있었다. `get_native_hi_cols()`가 여기로 옮겨 왔다.

### 2026-09-19
- `SOH_EXCLUDE_DQDV_LEAK=1` 토글을 추가했다. diff_dqdv_area가 stat_q_abs/stat_energy_seg와 같은 누설 계열임을 실측으로 확인했다(noscen lag=1 샘플: q_abs 대비 r=0.87~0.92, capacity_Ah 직접 상관 r=0.73~0.74). dV/dQ를 Q로 적분하는 diff_dvdq_area는 이 계열이 아니다(capacity_Ah 상관 r=-0.03~-0.06). N_HI는 STAT 토글과 같이 켜면 64→63, 이것만 켜면 66→65다.

### 2026-08-08
- 아래 재포함을 실험별로 끌 수 있게 환경변수 `SOH_EXCLUDE_STAT_LEAK=1`을 추가했다(docs/260808_RESULTS.md 실험4). N_HI가 임포트 시점 상수라 CLI 인자로는 늦어서 환경변수로 받는다. 당시에는 `train_scr.py`가 이 값을 config.yaml과 run 폴더명(`_noleak` 접미사)에 기록했다.

### 2026-08-07
- stat_q_abs/stat_energy_seg를 다시 모델 입력에 넣었다(N_HI 64→66, 기본값). q_frac_wide 축에서는 세그멘테이션 분모가 그 사이클의 실제 용량이라 stat_q_abs≈n2×현재용량으로 SOH를 거의 역산할 수 있어 제외했었다. q_frac_ref 축은 분모가 q_ref(과거 lag와 노이즈를 반영한 추정치)라 현재 용량과의 직결이 끊긴다. ref_lag=0이면 여전히 누설에 가까우므로 lag를 올려 가며 이 피처의 기여도를 같이 봐야 한다. 분모가 현재 실제 용량인 축으로 돌아가면 다시 제외를 고려한다.

## model_lib/utils/gate_io.py

### 2026-10-02
- 시각화 함수 `_plot_gate_probs`를 `5_train/plot.py`로 옮겼다. 다른 Step처럼 plot.py를 스텝 폴더에 두는 관례에 맞춘 것이다. 이 파일은 JSON 저장 전용이 됐다.

### 2026-09-24
- `model_lib/legacy/train_scr.py`(Stage0, 삭제됨)에서 계속 쓰는 함수만 옮겨 와 이 파일을 만들었다. train_scr.py의 나머지(--phase 1/2 CLI, Stage0 학습 루프 등)는 git 히스토리에만 있다.

## model_lib/utils/legacy_config.py

### 2026-12-04 ~ 2026-12-06 (키별 제거 시점)
- R2: `kernel_features_pkl`(커널 HI 블록), `combined_redundancy_json`(결합 다중공선성 배제 마스크).
- R3: `synergy_groups_json`(시너지 그룹 게이트).
- R4: `interaction_json`(상호작용 검정 기반 공유 게이트).
- R7: `scen_head_embed`(시나리오별 회귀 헤드 투영), `warmstart_branch_epoch`(공유 게이트 웜스타트 후 분기).
- R8: `with_raw_cnn`(원시 곡선 CNN 입력).
- R9: `soc_ref_to_regression`(q_ref 회귀 입력), `reg_loss`(HL-Gauss 손실), `hi_cost_weighted_l0`, `soh_bin_edges`(SOH 구간 가중 MSE), `ckpt_select_rule`(legacy 체크포인트 규칙), lambda_l0 일정의 exp_ramp·cyclic.

## model_lib/utils/io_utils.py

### 2026-09-27
- 프리셋 yaml을 골라 쓰는 용도를 폐기했다. 학습 설정의 유일한 소스는 `parameters.py`의 `P1_MODEL_CONFIG`이고, `load_config`는 run의 config.yaml을 읽는 데만 쓴다.

## 5_train/train.py

### 2026-12-06
- (R9) 체크포인트 선택 규칙을 2026-11-05의 tiebreak 규칙 하나로 줄였다. 옛 legacy 규칙은 더 이상 고를 수 없다.

### 2026-12-04
- (R4) 상호작용 검정 기반 공유 게이트를 만들던 `t3_build_tensor_masks`를 제거했다. 나머지 함수의 번호는 그대로 두어 t3이 비어 있다.

### 2026-11-05
- 체크포인트 선택에 tiebreak 규칙을 넣었다. val_rmse가 ε 이상 좋아지면 선택하고, gate_saturation(sat)은 val_rmse가 ε 이내 동률일 때만 비교에 쓴다. best_val_rmse는 최솟값만 유지한다.
- 이유: 옛 legacy 규칙은 sat이 조금만 낮아도 val_rmse가 나빠진 에폭을 골랐고, best_val_rmse를 그 값으로 덮어써 기준이 계속 느슨해졌다. run 1029_0347에서는 선택 59회 중 22회가 val_rmse 악화였다.

### 2026-10-20
- 학습 시작 전에 parameters.py 원문을 `parameters_snapshot.txt`로 run 폴더에 복사한다. config.yaml은 P1_MODEL_CONFIG 병합 결과만 담아서 `ACTIVE_FROM_STEP`, `ACTIVE_FORCE_EXTRACT` 같은 최상위 값은 run 산출물만으로 복원할 수 없었다.

### 2026-10-08
- 에폭별 "꺼진 raw HI 개수" 추이를 loss_curves.png에 함께 보이려고 `_mean_off_hi_count`를 추가했다. 로그의 `n_hi_off` 열이 된다.

### 2026-10-02
- `--output-dir`를 제외한 모든 CLI 인자를 제거했다. 나머지는 이미 parameters.py가 단일 소스인 값의 CLI 통로였을 뿐이다(hi_correlation.py 정리와 같은 원칙).
- `main()`을 단일 책임 원칙에 따라 서브함수(t1~t7)로 나눴다. 동작 변화 없는 구조 정리다.
- `_plot_gate_probs`를 `model_lib/utils/gate_io.py`에서 `5_train/plot.py`로 옮겼다. 시각화는 전부 스텝 폴더의 plot.py에 둔다.

### 2026-09-24
- 게이트 확률 JSON 저장 함수를 `model_lib/legacy/train_scr.py`(Stage0)에서 `model_lib/utils/gate_io.py`로 옮겼다. 실제로 쓰는 부분만 옮기고 원래 파일은 삭제했다.

### 2026-09-23
- 결과 폴더를 재배치했다. `RESULTS_DIR`은 run_pipeline.py의 `P1V2_RUNS_DIR`과 같은 `model_lib/results/p1v2_runs`다.

### 2026-09-18
- 체크포인트 선택 기준을 바꿨다. L0가 완전히 증가한 뒤 구간에서 val_rmse를 1순위로 보고 sat은 보조로 쓴다. 그 전의 sat 1순위 방식은 docs의 2026-09-04 결정에 적혀 있다. ε(`val_rmse_epsilon`)을 둔 이유는 val_rmse가 에폭마다 출렁여서(실측 표준편차 약 0.00025) 그 잡음만으로 best가 계속 바뀌는 것을 막기 위해서다.
- config.yaml과 p1v2_summary.json을 학습 루프 시작 전에도 한 번 쓴다. 원래는 학습이 끝난 뒤에만 썼다. 미리 써 두면 체크포인트가 한 번이라도 저장된 뒤에는 언제 중단해도 바로 평가할 수 있다. 초기 요약에는 `status: in_progress`가 있고, 최종 요약에는 이 키가 없다.

### 날짜 미상
- Windows 콘솔이 cp949일 때 대시 같은 특수문자 print가 UnicodeEncodeError로 죽는 문제를 막으려고 stdout/stderr를 UTF-8로 재설정한다(lambda_sweep.py, plot_lambda_sweep.py와 같은 패턴). 짧은 스모크런처럼 체크포인트가 한 번도 뽑히지 않는 경로의 경고 메시지에서 실제로 죽는 것을 확인하고 넣었다.
- 조기종료(patience)는 이미 삭제된 `SCRTrainer`의 patience와 같은 원리다. 남은 에폭을 더 돌아도 저장된 best 체크포인트가 바뀌지 않으므로 결과는 같고 시간만 줄어든다.

## 6_eval/test.py

### 2026-12-06
- (R9) `routing/` 게이트 표 CSV 저장을 제거했다. gate_prob > 0.9 기준이라 실제 선택(평가 모드 log_alpha > ln(1/11))과 달랐다. 선택 HI는 gates/regression_effective_HIs.json과 gates/hi_selection_split.json에서 본다.

### 2026-12-04
- (R1) 분류기를 제거해 평가는 정답 방향으로 보내는 oracle 하나만 남았다.
- (R2~R4) 커널 HI, 결합 다중공선성, 시너지 그룹, 공유 게이트 산출물을 제거했다. 이런 산출물이 p1v2_summary.json에 기록된 옛 run은 `utils/legacy_config.py`가 데이터 로딩 전에 레거시 오류로 막는다.

### 2026-10-02
- `--run-dir`을 제외한 모든 CLI 인자를 제거했다(train.py 정리와 같은 원칙). checkpoint, rep-cells, device는 parameters.py에서만 읽는다. `--run-dir`만 남긴 이유는 평가 대상 run을 고르는 값이라 parameters.py로 복원할 수 없기 때문이다.
- `main()`을 서브함수로 나눴다(`_resolve_run_and_config` → `_load_checkpoint` → `_build_dataset` → `_build_and_load_model` → `_run_evaluation` → `_export_for_visualize`). 동작 변화 없는 구조 정리다. 이 파일은 원래부터 밑줄 접두 설명형 이름을 쓰던 관례가 있어 train.py와 달리 번호 접두사(t1_ 등)를 붙이지 않았다.

### 2026-09-24
- `_resolve_device`와 `_pick_rep_cells`를 삭제된 `model_lib/legacy/test_scr.py`(Stage0)에서 옮겨 왔다. 이 스크립트만 쓰므로 공용 모듈로 빼지 않았다.

### 2026-09-23
- 결과 폴더 재배치 뒤에도 `--run-dir`에 재배치 이전의 run 경로(`legacy_results/experiments/phase1_lab/results/p1v2_runs/<run>`)를 그대로 줄 수 있다. results 자체는 옮기지 않았다.

### 2026-09-06
- metrics/metrics.json 등을 항상 저장하도록 했다. 그 전에는 `--export-for-visualize` 없이 돌리면 콘솔 출력과 figures/ PNG만 남고 metrics.json이 생기지 않아 혼동이 있었다. (당시에는 플래그를 하위 호환용으로 계속 받았고, 2026-10-02의 CLI 정리로 플래그 자체가 없어졌다.)

### 날짜 미상
- 오차 히트맵은 참고한 레퍼런스 그림 (c)/(d)처럼 매끈한 그라데이션을 내려고 만들었다. 이 파이프라인에는 잔존용량 예측 타깃이 없어서(타깃은 SOH 하나) 레퍼런스의 "관측 잔존용량 × 관측 최대용량" 축을 그대로 쓸 수 없다. 그래서 관측 용량을 공통 y축으로 두고 x축을 시나리오(방향) 또는 사이클로 바꿨다.
- 상대오차(%) 히트맵(`_pct` 접미사)은 절대오차(Ah) 버전 뒤에 추가됐다. Ah 버전의 파일 이름과 색 범위 계산(흐리기 전 오차의 99번째 백분위수)은 그대로 유지했다.

## 6_eval/plot_hi_selection_split.py

### 2026-12-04
- (R1) 분류기 쪽 그림을 제거했다. 회귀 입력 표 하나만 그린다.

### 2026-12-02
- 스크립트를 처음 작성했다.
