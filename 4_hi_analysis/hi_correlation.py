"""Step 4 진입점. 셀마다 세그먼트 HI를 추출하고 용량과의 Spearman 상관을 계산해 그린다.

이 파일에는 main()만 있다. 값은 constants.py, 추출·상관분석·저장은 logics.py, 그림은 plot.py,
HI 계산 함수는 tools/hi_compute.py에 있다.

main()의 흐름. 번호는 main() 본문의 번호 주석과 같다.
  1) build_hi_groups            세그먼트 이름으로 HI 그룹과 전체 HI 키 목록을 만든다
  2) _print_run_config          실행 조건(축, 파라미터, 경로)을 출력한다
  3) load_cache                 캐시 경로를 계산하고, 캐시가 있으면 읽는다
  4) extract_all_datasets       캐시가 없을 때만. 데이터셋별로 전체 셀의 HI를 병렬 추출한다
  5) save_extraction_results    캐시가 없을 때만. 셀별 pkl, 샘플 CSV, ScenarioSpec을 저장한다
  6) build_flat_correlation_df  캐시가 없을 때만. 상관분석용 wide df를 만들고 캐시에 저장한다
  7) compute_correlations       HI별 Spearman ρ(HI, capacity_Ah)를 계산한다
  8) compute_extraction_stats   데이터셋별 셀, 사이클, 세그먼트 수 통계를 낸다
  9) save_step4_result          correlation.csv, extraction_stats.csv, manifest.json을 저장한다
  그 뒤 plot.py의 _plot_step4_from_result_dir가 step_4_result/ 폴더를 읽어 전체 그림을 그린다.

입력: _4_data_hi/clean/{MIT,HUST,TJU,CALCE}/*.pkl
출력:
  _4_data_hi/{axis}/seg/{DS}/{cell_id}.pkl    세그먼트 1개당 1행. Step 5 이후가 읽는다.
  _4_data_hi/{axis}/cycle/{DS}/{cell_id}.pkl  사이클 1개당 1행(dataset/cell_id/cycle/capacity_Ah).
      model_lib/datasets/segment_dataset.py가 세그먼트의 capacity_Ah를 이 사이클 총 용량으로 바꾼다.
  _4_data_hi/{axis}/step_4_result/            상관계수, 통계, 매니페스트, 그림.

실행:
    python 4_hi_analysis/hi_correlation.py

CLI 인자는 없다. 워커 수, 강제 재추출 여부, 데이터셋 그룹, 세그멘테이션 축, 축 파라미터는
parameters.py(ACTIVE_WORKERS, ACTIVE_FORCE_EXTRACT, FIXED_DATASET_GROUP, FIXED_SEG_AXIS,
ACTIVE_AXIS_CONFIG)에서만 읽는다. run_pipeline.py도 같은 값을 쓴다. 조건을 바꾸려면
parameters.py를 고친 뒤 실행한다. 세그멘테이션 축은 q_frac_ref 하나뿐이다.

HI 구조:
  세그먼트는 방향 2개(chg, dis) × 방향당 슬롯 K개다. 세그먼트마다 HI 66개를 계산한다.
  통계 S01–S20, 미분 D01–D20, LFP L01–L20, 형태 거리 M01–M06.
  세그먼트 이름은 방향 이름 chg/dis다. 슬롯 위치는 q_frac_lo/q_frac_hi 열에 있다.
  seg pkl의 열 이름은 stat_{k}, diff_{k}, lfp_{k}, morph_{k}다. 상관분석용 wide df에서는
  뒤에 _{seg}가 붙는다.
"""

import os

import pandas as pd

import parameters as P

import constants as C
import logics as L
import plot as PLOT

from common.scenario import get_segmenter as _get_seg_hi


def main():
    # 실행 설정은 parameters.py에서만 읽는다. CLI 인자는 없다.
    workers = min(P.ACTIVE_WORKERS, os.cpu_count() or 1)
    force = P.ACTIVE_FORCE_EXTRACT
    dataset_group = P.FIXED_DATASET_GROUP
    _axis = P.FIXED_SEG_AXIS
    _axis_cfg: dict = dict(P.ACTIVE_AXIS_CONFIG)

    # 1) build_hi_groups: 세그멘터가 알려 주는 세그먼트 이름으로 전체 HI 키 목록을 만든다.
    _seg_names = _get_seg_hi(_axis, {_axis: _axis_cfg}).get_spec().scenario_names
    _, all_hi_keys, _ = L.build_hi_groups(_seg_names)
    print(f"[hi] 세그먼트 이름: {_seg_names}")

    # 2) _print_run_config: 실행 조건을 출력한다.
    L._print_run_config(_axis, _axis_cfg, workers, force)

    _ds_names = C.DATASET_GROUPS[dataset_group]

    # 3) load_cache: 캐시 경로를 계산한다. 캐시가 있으면 df를 읽고, 없으면 df는 None이다.
    cache_path, axis_dir, df = L.load_cache(_axis, _axis_cfg, dataset_group, force=force)

    if df is None:
        # 4) extract_all_datasets: 데이터셋별로 전체 셀의 HI를 병렬 추출한다.
        seg_per_ds, cyc_per_ds = L.extract_all_datasets(
            dataset_group, n_workers=workers, axis=_axis, axis_cfg=_axis_cfg)

        # 5) save_extraction_results: 셀별 pkl, 샘플 CSV, ScenarioSpec을 저장한다.
        L.save_extraction_results(seg_per_ds, cyc_per_ds,
                                   _axis, _axis_cfg, axis_dir, dataset_group)

        # 6) build_flat_correlation_df: 상관분석용 wide df를 만들고 캐시에 저장한다.
        seg_all = pd.concat([seg_per_ds[ds] for ds in _ds_names], ignore_index=True)
        cyc_all = pd.concat([cyc_per_ds[ds] for ds in _ds_names], ignore_index=True)
        print("  총 사이클: " + " / ".join(f"{ds} {len(cyc_per_ds[ds]):,}" for ds in _ds_names)
              + "  (세그먼트 인스턴스: "
              + " / ".join(f"{ds} {len(seg_per_ds[ds]):,}" for ds in _ds_names) + ")")
        df = L.build_flat_correlation_df(seg_all, cyc_all)
        df.to_pickle(cache_path)
        print(f"  캐시 저장: {cache_path}")

    print(f"\n총 사이클: {len(df):,}")

    # 7) compute_correlations: HI별 Spearman ρ(HI, capacity_Ah)를 계산한다.
    print("\n=== Spearman ρ 계산 ===")
    corr = L.compute_correlations(df, all_hi_keys, datasets=_ds_names)

    # ── Step4 결과 폴더(step_4_result/) ──────────────────────────────────
    # 상관계수 CSV, 추출 통계 CSV, 매니페스트를 cycle/seg 폴더와 같은 축 설정 폴더에 저장한다.
    # 큰 데이터(df, 셀별 pkl)는 이미 다른 곳에 있으므로 복제하지 않는다.
    step_dir = C.HI_ROOT / axis_dir / "step_4_result"

    # 8) compute_extraction_stats: 데이터셋별 셀, 사이클, 세그먼트 수 통계를 낸다.
    stats_df = L.compute_extraction_stats(axis_dir, _ds_names, cache_path, len(df))
    manifest = {
        "axis": _axis, "axis_cfg": _axis_cfg, "axis_dir": axis_dir,
        "seg_names": list(_seg_names), "cache_path": str(cache_path),
        "dataset_group": dataset_group, "datasets": _ds_names,
        "total_rows": len(df),
    }

    # 9) save_step4_result: correlation.csv, extraction_stats.csv, manifest.json을 저장한다.
    L.save_step4_result(step_dir, corr, stats_df, manifest)

    # 그림. plot.py가 step_4_result/의 manifest.json과 correlation.csv를 다시 읽어 그리고
    # 같은 폴더에 저장한다. 그림이 실패해도 위에서 저장한 결과는 남는다.
    print(f"\n=== Plot 생성: {step_dir} ===")
    try:
        PLOT._plot_step4_from_result_dir(step_dir)
    except Exception as _e:
        print(f"[경고] 플롯 생성 실패(캐시/CSV는 정상 저장됨): {_e}")

    print("완료!")


if __name__ == "__main__":
    main()
