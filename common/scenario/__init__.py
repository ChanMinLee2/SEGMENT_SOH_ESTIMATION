"""세그멘터 레지스트리.

세그멘터는 사이클 하나를 부분 세그먼트로 자른다. 지금은 q_frac_ref 하나뿐이다(q_frac_ref.py).
데이터 폴더 이름은 path_tag.py가 만든다.

사용:
  from common.scenario import get_segmenter
  seg = get_segmenter("q_frac_ref", cfg={"q_frac_ref": {"n2": 0.20, "n_seg": 6}})
"""

from .base import ScenarioSpec, SegmentRecord, Segmenter
from .q_frac_ref import QFracRefSegmenter

REGISTRY: dict[str, type] = {
    "q_frac_ref": QFracRefSegmenter,
}


def get_segmenter(name: str, cfg: dict | None = None) -> Segmenter:
    """이름으로 Segmenter 인스턴스를 만든다. cfg={name: {축 kwargs}}에서 그 축의 kwargs만 쓴다."""
    if name not in REGISTRY:
        raise ValueError(
            f"Unknown scenario axis '{name}'. "
            f"Available: {list(REGISTRY.keys())}"
        )
    cls = REGISTRY[name]
    axis_kwargs = (cfg or {}).get(name, {})
    return cls(**axis_kwargs)


def noscen_spec() -> ScenarioSpec:
    """방향 2개(chg, dis)짜리 기본 spec을 돌려준다.

    모델이나 데이터셋을 spec 없이 만들 때 쓰는 기본값이다. params는 비어 있다.
    학습과 평가에서는 세그멘터가 만든 spec을 넘긴다.
    """
    return ScenarioSpec(axis="q_frac_ref", n_scenarios=2, scenario_names=["chg", "dis"], n_classes=1,
                        class_names=["all"], routing=[[0], [1]], classifier_default="none")


__all__ = [
    "ScenarioSpec",
    "SegmentRecord",
    "Segmenter",
    "QFracRefSegmenter",
    "REGISTRY",
    "get_segmenter",
    "noscen_spec",
]
