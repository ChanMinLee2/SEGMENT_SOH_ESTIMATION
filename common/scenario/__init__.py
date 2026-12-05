"""
common/scenario/ — 세그멘터 레지스트리.

세그멘터는 q_frac_ref 하나다(방향별 full 배치 n_seg + 과거 레퍼런스·노이즈 분모, q_frac_ref.py).
2026-12-05(R7): 시나리오 시절 파일(q_frac_wide.py 부모 클래스, qfrac.py 6시나리오 기본 spec,
랜덤 창·곡선 헬퍼)을 지웠다. 데이터 폴더 태그는 path_tag.py(옛 설정 태그 포함).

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
    """방향(충전/방전) 2개 spec — spec을 넘기지 않은 호출의 기본값(모델·데이터셋).
    축 파라미터(params)는 비어 있다. 실제 학습·평가는 세그멘터가 만든 spec을 넘긴다."""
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
