"""SCR용 세그먼트 단위 데이터 로딩, 분할, 정규화, PyTorch Dataset.

흐름(build_datasets):
  1. native seg pkl을 읽는다. 행 하나가 세그먼트 하나다.
     경로는 {seg_data_dir}/{데이터셋}/{cell_id}.pkl이다.
  2. SOH 타깃이 될 사이클 전체 용량은 {data_dir}/{데이터셋}/{cell_id}.pkl(사이클 단위
     wide pkl)에서 가져와 capacity_Ah를 덮어쓴다.
  3. 셀 단위로 train/val/test를 나눈다(기본 6:2:2).
  4. train에서 구한 통계로 HI와 cap_init을 z-score하고 SegmentDataset 세 개를 만든다.

native seg pkl의 segment_id는 방향 번호다(0=충전, 1=방전). 여기서는 scen_idx라는 이름으로
쓴다. 체크포인트·저장 형식에 맞춰 남긴 옛 이름이다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

# 저장소 루트. 설정의 상대 경로(data_dir, seg_data_dir)를 여기에 붙인다.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from utils.hi_schema import (
    get_hi_cols_for_seg, get_native_hi_cols, N_HI,
)
from common.scenario import noscen_spec
from common.scenario.base import ScenarioSpec

_DEFAULT_SPEC: ScenarioSpec = noscen_spec()   # spec을 안 넘긴 호출용(방향 2개)


# ---------------------------------------------------------------------------
# 사이클 단위 TRAIN 전용 서브샘플링 (진단용)
# ---------------------------------------------------------------------------

def subsample_cycles_per_cell(df: pd.DataFrame, frac: float, seed: int) -> pd.DataFrame:
    """셀마다 사이클의 frac 비율만 무작위로 남긴다. 남긴 사이클의 세그먼트는 모두 유지한다.

    행 단위가 아니라 사이클 단위로 줄이는 이유는 학습 샘플 수만 줄이고 사이클 안의
    세그먼트 위치 구성은 그대로 두기 위해서다. 행 단위로 줄이면 우연히 특정 위치의
    세그먼트만 줄어들 수 있다. 셀마다 최소 한 사이클은 남긴다.
    """
    rng = np.random.default_rng(seed)
    keep_idx: list[int] = []
    for _cell_id, group in df.groupby("cell_id", sort=True):
        cycles = np.sort(group["cycle"].unique())
        n_keep = max(1, int(round(len(cycles) * frac)))
        kept_cycles = set(rng.choice(cycles, size=n_keep, replace=False).tolist())
        keep_idx.extend(group.index[group["cycle"].isin(kept_cycles)].tolist())
    return df.loc[sorted(keep_idx)].reset_index(drop=True)


# ---------------------------------------------------------------------------
# 셀 단위 train / val / test 분할
# ---------------------------------------------------------------------------

def split_cells(
    cell_ids: list[str],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[str], list[str], list[str]]:
    """셀 ID를 정렬한 뒤 seed로 섞어 (train, val, test) 세 리스트로 나눈다.

    앞에서부터 train_ratio, val_ratio만큼 자르고 나머지는 모두 test다.
    """
    rng = np.random.default_rng(seed)
    ids = sorted(cell_ids)
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train = ids[:n_train]
    val = ids[n_train: n_train + n_val]
    test = ids[n_train + n_val:]
    return train, val, test


def split_cells_per_dataset(
    cell_ids_by_dataset: dict[str, list[str]],
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[str], list[str], list[str]]:
    """데이터셋마다 따로 split_cells()를 적용한 뒤 합친다.

    전체 셀을 한 번에 섞으면 데이터셋마다 셀 수가 크게 다를 때 어떤 데이터셋이 한 split에
    쏠릴 수 있다. 데이터셋 안에서 각각 나누면 모든 split에 데이터셋이 비율대로 들어간다.
    모든 데이터셋에 같은 seed를 쓴다. 그래야 seed의 뜻이 데이터셋 조합에 따라 달라지지 않는다.
    """
    train: list[str] = []
    val:   list[str] = []
    test:  list[str] = []
    for ds in sorted(cell_ids_by_dataset):
        ds_train, ds_val, ds_test = split_cells(
            cell_ids_by_dataset[ds], train_ratio=train_ratio, val_ratio=val_ratio, seed=seed,
        )
        train.extend(ds_train); val.extend(ds_val); test.extend(ds_test)
    return train, val, test


# ---------------------------------------------------------------------------
# 내부 로더
# ---------------------------------------------------------------------------

# native seg pkl의 HI 컬럼명. 순서와 제외 규칙은 hi_schema가 정한다.
_NATIVE_HI_COLS: list[str] = get_native_hi_cols()


def load_dataset_native_seg(
    seg_data_dir: Path,
    datasets: Sequence[str],
    wide_data_dir: Path | None = None,
    spec: ScenarioSpec | None = None,
) -> pd.DataFrame:
    """native seg pkl(행 하나가 세그먼트 하나)을 읽어 하나의 DataFrame으로 합친다.

    native seg의 capacity_Ah는 세그먼트 구간의 Ah일 뿐 사이클 전체 용량이 아니다.
    wide_data_dir를 주면 거기서 사이클 전체 용량(SOH 타깃)을 가져와 덮어쓴다.
    HI 컬럼은 get_native_hi_cols() 순서대로 hi_00..hi_{N_HI-1}로 이름을 바꾼다.
    용량이 없는 행과 HI가 전부 NaN인 행은 버린다.

    Args:
        seg_data_dir: native seg pkl 루트. 그 아래 {데이터셋}/{cell_id}.pkl을 읽는다.
        datasets: 읽을 데이터셋 폴더 이름들. 없는 폴더는 건너뛴다.
        wide_data_dir: 사이클 단위 wide pkl 루트. None이거나 셀 파일이 없으면 경고를
            찍고 세그먼트 자체의 capacity_Ah를 쓴다.
        spec: 방향 이름과 방향 번호→충전/방전 대응을 주는 ScenarioSpec. None이면 기본 spec.

    Returns:
        cell_id, cycle, seg_name, scen_idx, direction, capacity_Ah, hi_00.., dataset 컬럼과
        있으면 q_frac_lo를 가진 DataFrame. 읽은 것이 없으면 빈 DataFrame.
    """
    try:
        from utils.compat import install_numpy2_shim
        install_numpy2_shim()
    except ImportError:
        pass
    import pickle

    all_dfs: list[pd.DataFrame] = []
    for ds in datasets:
        ds_seg_dir = seg_data_dir / ds
        if not ds_seg_dir.exists():
            continue
        wide_ds_dir = (wide_data_dir / ds) if wide_data_dir is not None else None

        for pkl_path in sorted(ds_seg_dir.glob("*.pkl")):
            cell_id = pkl_path.stem
            with open(pkl_path, "rb") as f:
                data = pickle.load(f)
            df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)

            # 세그먼트별 capacity_Ah를 사이클 전체 용량으로 바꾼다
            cycle_cap: dict[int, float] | None = None
            if wide_ds_dir is not None:
                wide_pkl = wide_ds_dir / f"{cell_id}.pkl"
                if wide_pkl.exists():
                    with open(wide_pkl, "rb") as fw:
                        wd = pickle.load(fw)
                    wide_df = wd if isinstance(wd, pd.DataFrame) else pd.DataFrame(wd)
                    if "capacity_Ah" in wide_df.columns and "cycle" in wide_df.columns:
                        cycle_cap = wide_df.set_index("cycle")["capacity_Ah"].to_dict()

            if cycle_cap is not None:
                df["capacity_Ah"] = df["cycle"].map(cycle_cap)
            else:
                print(f"[dataset] 경고: {ds}/{cell_id}에 대응하는 wide pkl 없음 — 세그먼트 자체 capacity_Ah 사용")

            # segment_id(방향 번호)에서 방향 이름과 direction(+1 충전, -1 방전)을 만든다
            _spec = spec or _DEFAULT_SPEC
            _seg_names  = _spec.scenario_names
            _id_to_name = {i: n for i, n in enumerate(_seg_names)}
            _id_to_dir  = {i: (1 if _spec.scenario_to_dir_class(i)[0] == 0 else -1)
                           for i in range(_spec.n_scenarios)}
            df["scen_idx"]   = df["segment_id"].astype(np.int64)
            df["seg_name"]  = df["scen_idx"].map(_id_to_name)
            df["direction"] = df["scen_idx"].map(_id_to_dir).astype(np.float32)

            # native HI 컬럼명을 hi_00..으로 바꾼다. pkl에 없는 컬럼만큼 뒤쪽 번호는 NaN으로 채운다.
            available = [c for c in _NATIVE_HI_COLS if c in df.columns]
            rename_map = {old: f"hi_{i:02d}" for i, old in enumerate(available)}
            df = df.rename(columns=rename_map)
            for i in range(len(available), N_HI):
                df[f"hi_{i:02d}"] = np.nan

            _hi_cols = [f"hi_{i:02d}" for i in range(N_HI)]
            keep = (["cell_id", "cycle", "seg_name", "scen_idx",
                     "direction", "capacity_Ah"]
                    + _hi_cols)
            # q_frac_lo는 세그먼트 시작 위치다. 한 방향 안에 세그먼트가 여러 개이므로
            # 평가 그림(capacity_curve_*.png)이 이 값으로 세그먼트를 구분해 선을 따로 그린다.
            meta_cols = [c for c in ("q_frac_lo",) if c in df.columns]
            df = df[keep + meta_cols].dropna(subset=["capacity_Ah"])
            # HI가 전부 NaN인 세그먼트는 버린다. 추출 단계에서 HI를 계산하지 못한 행이다.
            # 남겨 두면 "입력은 0 벡터, 타깃은 실제 SOH"인 학습할 수 없는 쌍이 된다.
            df =df.dropna(subset=_hi_cols, how="all")
            df["dataset"] = ds
            all_dfs.append(df)

    if not all_dfs:
        return pd.DataFrame()
    return pd.concat(all_dfs, ignore_index=True)


# ---------------------------------------------------------------------------
# 정규화기 (train split 기준으로 fit)
# ---------------------------------------------------------------------------

class SegmentNormalizer:
    """HI 피처별 z-score 정규화기. NaN은 z-score 뒤에 0.0으로 채운다.

    train split에서만 fit하고 val/test에는 그 통계를 그대로 적용해 누수를 막는다.
    """

    def __init__(self):
        """통계를 비워 둔다. fit()을 부르기 전에는 transform을 쓸 수 없다."""
        self.mean_: np.ndarray | None = None  # (N_HI,)
        self.std_: np.ndarray | None = None   # (N_HI,)
        self.cap_init_mean_: float = 0.0   # cap_init z-score 전용. SOH 타깃에는 쓰지 않는다
        self.cap_init_std_: float = 1.0

    @property
    def hi_cols(self) -> list[str]:
        """HI 컬럼명 hi_00..hi_{N_HI-1}."""
        return [f"hi_{i:02d}" for i in range(N_HI)]

    def fit(self, df: pd.DataFrame) -> "SegmentNormalizer":
        """df의 HI 컬럼별 평균·표준편차와 용량의 평균·표준편차를 구해 저장한다.

        NaN은 빼고 계산한다. 전부 NaN이거나 값이 일정한 컬럼은 평균 0, 표준편차 1로 두어
        정규화가 아무 일도 하지 않게 한다. 용량 통계는 df의 capacity_Ah(세그먼트 행 전체)로
        구하고 cap_init을 z-score하는 데 쓴다.
        """
        import warnings
        x = df[self.hi_cols].values.astype(np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.mean_ = np.nanmean(x, axis=0)
            self.std_ = np.nanstd(x, axis=0)
        all_nan = np.isnan(self.mean_)  # 학습 데이터에서 전부 NaN인 컬럼
        self.mean_[all_nan] = 0.0
        self.std_[all_nan] = 1.0
        self.std_[self.std_ < 1e-8] = 1.0  # 값이 일정한 컬럼. 0으로 나누지 않게 한다

        # cap_init z-score용 통계. SOH 타깃은 이미 비율이라 정규화하지 않는다.
        cap = df["capacity_Ah"].values.astype(np.float64)
        self.cap_init_mean_ = float(np.nanmean(cap))
        self.cap_init_std_ = float(np.nanstd(cap))
        if self.cap_init_std_ < 1e-8:
            self.cap_init_std_ = 1.0

        return self

    def transform_x(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """HI를 z-score하고 원래 NaN이던 자리는 0.0으로 채운다.

        Returns:
            (x, mask). mask는 원래 값이 있던 자리가 1.0, NaN이던 자리가 0.0이다.
        """
        x = df[self.hi_cols].values.astype(np.float64)
        nan_mask = np.isnan(x)
        x = (x - self.mean_) / self.std_
        x[nan_mask] = 0.0
        return x.astype(np.float32), (~nan_mask).astype(np.float32)

    def transform_cap_init(self, cap: np.ndarray) -> np.ndarray:
        """cap_init(Ah)을 z-score한다. 모델 입력으로 쓴다."""
        return ((cap - self.cap_init_mean_) / self.cap_init_std_).astype(np.float32)


# ---------------------------------------------------------------------------
# PyTorch Dataset 클래스
# ---------------------------------------------------------------------------

def _compute_cap_init_raw(df: pd.DataFrame, cfg: dict) -> np.ndarray:
    """행마다 SOH의 분모가 될 초기 용량 또는 정격 용량(Ah)을 돌려준다.

    cfg["use_initial_capacity"]가 True면 df 안에서 그 셀의 가장 이른 사이클 용량을 쓴다.
    False(키가 없을 때의 기본)면 cfg["nominal_capacities"]의 데이터셋별 고정값을 쓴다.

    Raises:
        ValueError: 정격 용량을 쓰는데 nominal_capacities에 없는 데이터셋이 있을 때.
    """
    if cfg.get("use_initial_capacity", False):
        first_cap = (
            df.sort_values("cycle")
            .groupby("cell_id")["capacity_Ah"]
            .first()
        )
        return df["cell_id"].map(first_cap).values.astype(np.float32)

    nominal = cfg.get("nominal_capacities", {})
    _missing = sorted(set(df["dataset"].unique()) - set(nominal))
    if _missing:
        # 정격 용량이 빠진 데이터셋을 기본값으로 채우면 틀린 SOH 타깃으로 조용히 학습된다.
        # 설정 누락을 바로 드러내도록 멈춘다.
        raise ValueError(
            f"[dataset] use_initial_capacity=False인데 nominal_capacities에 "
            f"없는 데이터셋: {_missing} (있는 키: {sorted(nominal)}) — "
            f"cfg['data']['nominal_capacities']에 정격 용량(Ah)을 추가하세요. "
            f"CALCE처럼 셀마다 정격이 다른 데이터셋(CS2 1.1Ah/CX2 1.35Ah)은 "
            f"이 방식 자체가 부정확하므로 use_initial_capacity=True 권장."
        )
    return df["dataset"].map(nominal).values.astype(np.float32)


class SegmentDataset(Dataset):
    """세그먼트 하나가 샘플 하나인 Dataset. __getitem__이 SCRModel 입력 dict를 돌려준다.

    샘플의 텐서:
      x_hi       : (N_HI,)   z-score한 HI [float32]
      nan_mask   : (N_HI,)   1.0=값 있음, 0.0=원래 NaN [float32]
      direction  : 스칼라     +1.0(충전) 또는 -1.0(방전) [float32]
      scen_idx   : 스칼라     방향 번호. 0=충전, 1=방전 [int64]
      target     : 스칼라     SOH 비율 = capacity_Ah / cap_init(Ah) [float32]
      cap_init   : 스칼라     z-score한 초기/정격 용량 [float32]

    샘플에 들어가지 않는 속성(평가용):
      cap_init_raw  : (N,) float32 numpy. 초기/정격 용량(Ah). SOH를 Ah로 되돌릴 때 쓴다.
      capacity_raw  : (N,) float32 numpy. 실측 capacity_Ah.
      cell_ids, cycles, seg_names, q_frac_lo : 길이 N의 리스트.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        normalizer: SegmentNormalizer,
        fit_normalizer: bool = False,
        data_cfg: dict | None = None,
    ):
        """세그먼트 단위 DataFrame을 정규화해 텐서로 올린다.

        Args:
            df: load_dataset_native_seg()가 만든 형식의 DataFrame.
            normalizer: 세 split이 함께 쓰는 정규화기.
            fit_normalizer: True면 이 df로 normalizer를 먼저 fit한다. train split에만 쓴다.
            data_cfg: 설정의 data 섹션. 초기/정격 용량을 고르는 데 쓴다.
        """
        if fit_normalizer:
            normalizer.fit(df)

        x, mask = normalizer.transform_x(df)
        cap_raw = df["capacity_Ah"].values.astype(np.float32)

        self.x_hi = torch.from_numpy(x)
        self.nan_mask = torch.from_numpy(mask)
        self.direction = torch.tensor(df["direction"].values, dtype=torch.float32)
        self.scen_idx = torch.tensor(df["scen_idx"].values, dtype=torch.long)

        cfg = data_cfg or {}
        cap_init_raw = _compute_cap_init_raw(df, cfg)

        # 타깃은 SOH 비율이다. 데이터셋과 무관한 척도라 정규화하지 않는다.
        soh = cap_raw / np.where(cap_init_raw > 0, cap_init_raw, 1.0)
        self.target = torch.tensor(soh, dtype=torch.float32)

        # 모델 입력 cap_init은 z-score한 Ah다. 셀 크기를 알려 주는 조건 입력이다.
        cap_init_norm = normalizer.transform_cap_init(cap_init_raw)
        self.cap_init = torch.tensor(cap_init_norm, dtype=torch.float32)

        # 샘플에는 들어가지 않고 평가에서 쓰는 메타데이터
        self.cap_init_raw = cap_init_raw                          # SOH를 Ah로 되돌릴 때 쓴다
        self.cell_ids = df["cell_id"].values.tolist()
        self.cycles = df["cycle"].values.tolist()
        self.seg_names = df["seg_name"].values.tolist()
        # 세그먼트 시작 q-fraction. 같은 방향 안의 세그먼트를 구분하는 데 쓴다.
        # 컬럼이 없는 pkl이면 전부 0.0이라 방향마다 세그먼트 하나로 뭉쳐 보인다.
        self.q_frac_lo = (df["q_frac_lo"].values.tolist() if "q_frac_lo" in df.columns
                          else [0.0] * len(df))
        self.capacity_raw = cap_raw

    def __len__(self) -> int:
        """세그먼트(샘플) 개수."""
        return len(self.target)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """샘플 하나를 모델 입력 키로 묶어 돌려준다."""
        return {
            "x_hi":      self.x_hi[idx],
            "nan_mask":  self.nan_mask[idx],
            "direction": self.direction[idx],
            "scen_idx":   self.scen_idx[idx],
            "target":    self.target[idx],
            "cap_init":  self.cap_init[idx],
        }


class FastTensorLoader:
    """SegmentDataset의 텐서를 인덱스로 잘라 배치 dict를 내놓는 이터레이터.

    SegmentDataset은 모든 필드를 (N, ·) 텐서로 메모리에 들고 있다. 표준 DataLoader는
    샘플마다 ``__getitem__``을 부르고 키마다 ``torch.stack``을 하므로 그 비용이 학습 시간을
    잡아먹는다. 이 로더는 인덱싱 한 번으로 배치를 만든다.

    텐서는 CPU에 둔다. 배치를 장치로 옮기는 일은 학습 루프가 한다.
    """

    _MODEL_KEYS = ["x_hi", "nan_mask", "direction",
                   "scen_idx", "target", "cap_init"]

    def __init__(
        self,
        ds: "SegmentDataset",
        batch_size: int,
        shuffle: bool = False,
    ) -> None:
        """ds의 텐서 중 모델에 필요한 키만 참조로 들고 있는다. 사본은 만들지 않는다."""
        self.keys = list(self._MODEL_KEYS)
        self.tensors = {k: getattr(ds, k) for k in self.keys}
        self.n = len(ds)
        self.bs = int(batch_size)
        self.shuffle = shuffle

    def __iter__(self):
        """인덱스를 batch_size씩 잘라 배치 dict를 차례로 내놓는다. shuffle이면 매번 새로 섞는다."""
        idx = torch.randperm(self.n) if self.shuffle else torch.arange(self.n)
        for i in range(0, self.n, self.bs):
            sel = idx[i:i + self.bs]
            yield {k: self.tensors[k][sel] for k in self.keys}


# ---------------------------------------------------------------------------
# 최상위 빌더 (학습·평가 스크립트가 build_datasets를 부른다)
# ---------------------------------------------------------------------------

def _load_raw_dataframe(data_cfg: dict, spec: ScenarioSpec | None) -> pd.DataFrame:
    """native seg pkl을 읽고 direction_filter를 적용한 DataFrame을 돌려준다.

    세그먼트별 HI는 native seg pkl에만 있고 wide pkl에는 없다. 그래서 seg 폴더가 없으면
    wide pkl로 대신할 수 없고, Step 4를 먼저 돌리라는 오류로 바로 멈춘다.

    Raises:
        RuntimeError: seg 폴더가 없거나, 읽은 세그먼트가 0건일 때.
    """
    seg_dir  = PROJECT_ROOT / data_cfg["seg_data_dir"]
    wide_dir = PROJECT_ROOT / data_cfg["data_dir"]
    datasets_list = data_cfg["datasets"]

    if not seg_dir.exists():
        raise RuntimeError(
            f"[dataset] native seg pkl 디렉터리가 없습니다: {seg_dir}\n"
            f"  이 axis/config 조합은 아직 Step4(네이티브 세그먼트 추출, 4_hi_analysis/"
            f"hi_correlation.py 또는 run_pipeline.py 4)를 실행하지 않은 것으로 보입니다.\n"
            f"  wide(사이클 단위) pkl에는 세그먼트별 HI가 더 이상 저장되지 않으므로 "
            f"(2026-08-18 이후) wide pkl로부터 재구성해 계속 진행할 수 없습니다 — "
            f"data_dir/datasets 설정 문제가 아니라 Step4 추출 여부를 먼저 확인하세요."
        )
    df = load_dataset_native_seg(seg_dir, datasets_list, wide_dir, spec=spec)
    if len(df) == 0:
        raise RuntimeError(
            f"[dataset] {seg_dir} 에 pkl 파일은 있지만 유효한 세그먼트 데이터가 0건입니다 — "
            f"datasets={datasets_list} 설정이 실제 저장된 데이터셋 폴더명(대소문자 포함)과 "
            f"일치하는지 확인하세요."
        )

    # 방향 필터("charge" | "discharge" | None). direction은 +1.0이 충전, -1.0이 방전이다.
    direction_filter = data_cfg.get("direction_filter")
    if direction_filter and "direction" in df.columns:
        _dir_val = 1.0 if direction_filter == "charge" else -1.0
        _n_before = len(df)
        df = df[df["direction"] == _dir_val].reset_index(drop=True)
        print(f"[dataset] direction_filter={direction_filter!r} 적용: {_n_before:,} → {len(df):,} rows")
    return df


def _split_cross_dataset(
    df: pd.DataFrame, datasets_list: list[str], train_ratio: float, val_ratio: float, seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """datasets[0]의 셀로 train/val을, datasets[1] 전체로 test를 만든다.

    is_cross_dataset_evaluate=true일 때의 분할이다. test 몫이 따로 없으므로 train/val
    비율은 둘의 합이 1이 되도록 다시 맞춘다.
    """
    if len(datasets_list) < 2:
        raise ValueError(
            "is_cross_dataset_evaluate=true이려면 config에 데이터셋이 최소 2개 필요합니다"
        )
    train_src = datasets_list[0]
    test_src  = datasets_list[1]

    df_tv   = df[df["dataset"] == train_src].reset_index(drop=True)
    df_test = df[df["dataset"] == test_src].reset_index(drop=True)

    if len(df_tv) == 0:
        raise RuntimeError(f"[dataset] train 소스 '{train_src}'에 데이터가 없습니다")
    if len(df_test) == 0:
        raise RuntimeError(f"[dataset] test 소스 '{test_src}'에 데이터가 없습니다")

    # test 몫을 뺀 train/val 비율을 합이 1이 되게 다시 맞춘다
    tv_total  = train_ratio + val_ratio
    adj_train = train_ratio / tv_total
    adj_val   = val_ratio   / tv_total

    tv_cells = df_tv["cell_id"].unique().tolist()
    train_cells, val_cells, _ = split_cells(
        tv_cells, train_ratio=adj_train, val_ratio=adj_val, seed=seed,
    )

    train_df = df_tv[df_tv["cell_id"].isin(train_cells)].reset_index(drop=True)
    val_df   = df_tv[df_tv["cell_id"].isin(val_cells)].reset_index(drop=True)
    test_df  = df_test

    print(f"[dataset] cross-dataset: train/val 소스={train_src} | test 소스={test_src}")
    return train_df, val_df, test_df


def _split_same_pool(
    df: pd.DataFrame, data_cfg: dict, train_ratio: float, val_ratio: float, seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """전체 셀을 한 풀로 보고 셀 단위로 train/val/test를 나눈다.

    is_cross_dataset_evaluate=false일 때의 분할이다. data_cfg에 따라 셋 중 하나를 쓴다.
      forced_test_cells          : 지정한 셀을 test로 고정하고 나머지를 train/val로 나눈다.
      stratify_split_by_dataset  : 데이터셋마다 따로 나눈다(split_cells_per_dataset).
      둘 다 없음(기본)            : 전체 셀을 한 번에 섞어 나눈다(split_cells).
    """
    cell_ids = df["cell_id"].unique().tolist()
    forced_test = data_cfg.get("forced_test_cells")
    if forced_test:
        # datasets 구성이 다른 run끼리 같은 test 셀로 비교하려고 쓴다. split_cells()는 셀
        # 목록 전체를 섞으므로 datasets가 다르면 같은 seed여도 test 셀이 달라진다.
        # 그래서 test 셀을 먼저 떼어 내고 나머지만 train/val로 나눈다.
        forced_test_set = set(forced_test) & set(cell_ids)
        remaining = [c for c in cell_ids if c not in forced_test_set]
        tv_total  = train_ratio + val_ratio
        adj_train = train_ratio / tv_total
        adj_val   = val_ratio   / tv_total
        train_cells, val_cells, _ = split_cells(
            remaining, train_ratio=adj_train, val_ratio=adj_val, seed=seed,
        )
        test_cells = sorted(forced_test_set)
        print(f"[dataset] forced_test_cells 지정: {len(test_cells)}개 고정 test "
              f"(전체 지정 {len(forced_test)}개 중 이 run에 존재하는 것만) — "
              f"나머지 {len(remaining)}개를 train/val로 재분할")
    elif data_cfg.get("stratify_split_by_dataset", False):
        # 셀 수 차이가 큰 데이터셋을 함께 쓸 때 모든 split에 각 데이터셋이 비율대로 들어가게 한다.
        cell_ids_by_ds: dict[str, list[str]] = {
            ds: sub["cell_id"].unique().tolist()
            for ds, sub in df.groupby("dataset")
        }
        train_cells, val_cells, test_cells = split_cells_per_dataset(
            cell_ids_by_ds, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed,
        )
        print(f"[dataset] stratify_split_by_dataset=True — 데이터셋별 독립 6:2:2 적용: "
              + ", ".join(f"{ds}={len(ids)}셀" for ds, ids in sorted(cell_ids_by_ds.items())))
    else:
        train_cells, val_cells, test_cells = split_cells(
            cell_ids, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed,
        )

    train_df = df[df["cell_id"].isin(train_cells)].reset_index(drop=True)
    val_df   = df[df["cell_id"].isin(val_cells)].reset_index(drop=True)
    test_df  = df[df["cell_id"].isin(test_cells)].reset_index(drop=True)
    return train_df, val_df, test_df


def _apply_train_cycle_frac(train_df: pd.DataFrame, data_cfg: dict, seed: int) -> pd.DataFrame:
    """train_cycle_frac < 1.0이면 train split만 사이클 단위로 줄인다(진단용).

    val/test는 그대로 두므로 다른 run과 평가 결과를 비교할 수 있다.
    """
    train_cycle_frac = data_cfg.get("train_cycle_frac", 1.0)
    if train_cycle_frac >= 1.0:
        return train_df
    n_before = len(train_df)
    train_df = subsample_cycles_per_cell(train_df, frac=train_cycle_frac, seed=seed)
    print(f"[dataset] train_cycle_frac={train_cycle_frac} 적용 — "
          f"train 세그먼트 {n_before:,} -> {len(train_df):,}개로 축소 (cycle 단위, "
          f"zone 다양성은 유지)")
    return train_df


def build_datasets(
    cfg: dict,
    spec: ScenarioSpec | None = None,
) -> tuple[SegmentDataset, SegmentDataset, SegmentDataset, SegmentNormalizer]:
    """데이터를 읽고 나눠 train/val/test SegmentDataset과 정규화기를 만든다.

    흐름:
      1. _load_raw_dataframe: native seg pkl 읽기와 방향 필터.
      2. 분할. cfg["data"]["is_cross_dataset_evaluate"]가 false(기본)면 _split_same_pool로
         전체 셀을 셀 단위로 나눈다. true면 _split_cross_dataset으로 datasets[0]을
         train/val, datasets[1]을 test로 쓴다.
      3. _apply_train_cycle_frac: train만 사이클 단위로 줄인다(설정했을 때만).
      4. SegmentDataset 세 개를 만든다. 정규화기는 train에서만 fit한다.

    Args:
        cfg: data 섹션을 가진 설정 dict. train_ratio, val_ratio, split_seed의 기본은
            0.6, 0.2, 42다.
        spec: ScenarioSpec. None이면 기본 spec(방향 2개).

    Returns:
        (train_ds, val_ds, test_ds, normalizer).
    """
    data_cfg = cfg["data"]
    train_ratio = data_cfg.get("train_ratio", 0.6)
    val_ratio   = data_cfg.get("val_ratio",   0.2)
    seed        = data_cfg.get("split_seed",  42)

    df = _load_raw_dataframe(data_cfg, spec)

    if data_cfg.get("is_cross_dataset_evaluate", False):
        train_df, val_df, test_df = _split_cross_dataset(
            df, data_cfg["datasets"], train_ratio, val_ratio, seed,
        )
    else:
        train_df, val_df, test_df = _split_same_pool(df, data_cfg, train_ratio, val_ratio, seed)

    train_df = _apply_train_cycle_frac(train_df, data_cfg, seed)

    # 정규화기는 train에서만 fit하고 val/test에는 그대로 적용한다
    norm    = SegmentNormalizer()
    train_ds = SegmentDataset(train_df, norm, fit_normalizer=True,  data_cfg=data_cfg)
    val_ds   = SegmentDataset(val_df,   norm, fit_normalizer=False, data_cfg=data_cfg)
    test_ds  = SegmentDataset(test_df,  norm, fit_normalizer=False, data_cfg=data_cfg)

    print(f"[dataset] cells  train={train_df['cell_id'].nunique()} "
          f"val={val_df['cell_id'].nunique()} test={test_df['cell_id'].nunique()}")
    print(f"[dataset] segs   train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    return train_ds, val_ds, test_ds, norm
