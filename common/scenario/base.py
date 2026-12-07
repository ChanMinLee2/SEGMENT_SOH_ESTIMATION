"""Step 4와 Step 5·6이 주고받는 자료 구조.

SegmentRecord: 세그먼트 하나. 세그멘터가 만들고 HI 계산 함수가 받는다.
ScenarioSpec:  게이트 묶음의 구성. Step 4가 JSON으로 저장하고 Step 5·6이 읽어 모델을 만든다.
Segmenter:     세그멘터의 공통 인터페이스.

"scenario"라는 이름은 저장된 scenario_spec.json 형식에 맞춰 남긴 것이다.
지금은 시나리오가 방향 2개(0=충전 chg, 1=방전 dis)뿐이고 클래스는 1개다.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np


# ---------------------------------------------------------------------------
# SegmentRecord
# ---------------------------------------------------------------------------

@dataclass
class SegmentRecord:
    """사이클에서 잘라 낸 세그먼트 하나."""

    cell_id: str
    cycle: int
    seg_local_id: int   # 사이클 안 순번(0부터, 방전이 먼저)
    scenario_id: int    # 어느 게이트 묶음을 쓸지: 0=충전, 1=방전
    latent_class: int   # 항상 0
    direction: int      # +1=충전, -1=방전
    v: np.ndarray       # 전압 (V)
    i: np.ndarray       # 전류 크기 (A)
    dt: np.ndarray      # 시간 간격 (s)
    q: np.ndarray       # 누적 전하량 (Ah)
    meta: dict = field(default_factory=dict)  # q_frac_lo, q_frac_hi, slot, q_ref 등


# ---------------------------------------------------------------------------
# ScenarioSpec
# ---------------------------------------------------------------------------

@dataclass
class ScenarioSpec:
    """게이트 묶음의 구성. scenario_spec.json으로 저장된다."""

    axis: str                        # 세그멘터 이름 ("q_frac_ref")
    n_scenarios: int                 # 게이트 묶음 수 (2: 충전, 방전)
    scenario_names: list[str]        # ["chg", "dis"]
    n_classes: int                   # 방향 안의 클래스 수 (1)
    class_names: list[str]           # ["all"]
    routing: list[list[int]]         # routing[dir_idx][latent_class] = scenario_id
                                     #   dir_idx: 0=충전, 1=방전
    classifier_default: str          # "none"
    params: dict = field(default_factory=dict)  # 세그멘터 설정(데이터를 다시 만들 때 필요한 값)

    @property
    def charge_scenario_ids(self) -> list[int]:
        """충전 방향(dir_idx=0)에 배정된 scenario_id 목록."""
        return list(self.routing[0])

    @property
    def discharge_scenario_ids(self) -> list[int]:
        """방전 방향(dir_idx=1)에 배정된 scenario_id 목록."""
        return list(self.routing[1])

    def scenario_to_dir_class(self, scenario_id: int) -> tuple[int, int]:
        """scenario_id → (dir_idx, latent_class). 없으면 ValueError."""
        for dir_idx, row in enumerate(self.routing):
            for cls, sid in enumerate(row):
                if sid == scenario_id:
                    return dir_idx, cls
        raise ValueError(f"scenario_id={scenario_id} not found in routing {self.routing}")

    def save(self, path: Path) -> None:
        """JSON으로 저장한다. 상위 폴더가 없으면 만든다."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "axis":               self.axis,
            "n_scenarios":        self.n_scenarios,
            "scenario_names":     self.scenario_names,
            "n_classes":          self.n_classes,
            "class_names":        self.class_names,
            "routing":            self.routing,
            "classifier_default": self.classifier_default,
            "params":             self.params,
        }
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False))

    @classmethod
    def load(cls, path: Path) -> "ScenarioSpec":
        """save가 쓴 JSON을 읽는다. params가 없으면 빈 dict로 둔다."""
        data = json.loads(Path(path).read_text())
        return cls(
            axis=data["axis"],
            n_scenarios=data["n_scenarios"],
            scenario_names=data["scenario_names"],
            n_classes=data["n_classes"],
            class_names=data["class_names"],
            routing=data["routing"],
            classifier_default=data["classifier_default"],
            params=data.get("params", {}),
        )


# ---------------------------------------------------------------------------
# Segmenter
# ---------------------------------------------------------------------------

class Segmenter(ABC):
    """세그멘터의 공통 인터페이스."""

    name: str = "base"

    def fit(self, train_cells) -> None:
        """학습 셀로 미리 맞출 것이 있는 세그멘터만 구현한다. 기본은 아무것도 하지 않는다."""

    @abstractmethod
    def iter_segments(
        self,
        cell_id: str,
        cycle: int,
        dis_v: np.ndarray,
        dis_i: np.ndarray,
        dis_dt: np.ndarray,
        dis_q: np.ndarray,
        chg_v: np.ndarray | None = None,
        chg_i: np.ndarray | None = None,
        chg_dt: np.ndarray | None = None,
        chg_q: np.ndarray | None = None,
    ) -> Iterator[SegmentRecord]:
        """사이클 하나의 방전·충전 배열을 받아 세그먼트를 차례로 내놓는다."""

    @abstractmethod
    def get_spec(self) -> ScenarioSpec:
        """이 세그멘터가 만드는 세그먼트의 ScenarioSpec을 돌려준다."""

    def save_artifacts(self, out_dir: Path) -> None:
        """spec을 out_dir/scenario_spec.json으로 저장한다."""
        self.get_spec().save(Path(out_dir) / "scenario_spec.json")
