"""
common/scenario/q_frac_wide.py — 축: 파라미터 구간 균등격자 세그먼트.

세 구간(hi/mid/lo) × 방향(충/방) = 6 시나리오.

구간 정의 (n1=구간 크기):
  hi  : [0.0,       n1]           — 0% 끝점 → 50% 방향
  mid : [0.5-n1/2,  0.5+n1/2]    — 50% 중심 → 양방향
  lo  : [1.0-n1,    1.0]          — 100% 끝점 → 50% 방향

  n1 > 0.5 이면 구간 간 겹침 발생 가능 (의도적 허용).

세그먼트 (n2=길이):
  구간 내 유효 시작 범위 [zone_start, zone_end-n2] 를
  np.linspace(..., n_samples) 로 균등 배치.
  s + n2 <= zone_end  (구간 경계 침범 없음).
  n_samples=1 이면 유효 범위의 중앙점 1개.

시나리오 이름·라우팅:
  chg_lo(0) chg_mid(1) chg_hi(2) | dis_hi(3) dis_mid(4) dis_lo(5)
  routing = [[2, 1, 0], [5, 4, 3]]

  [SOC 정합성 — 2026-07-30 수정]
  이름의 lo/mid/hi 는 항상 실측 SOC(전압) 수준을 가리켜야 한다: chg_lo=충전 초반
  (SOC 낮음) ... chg_hi=충전 막판(SOC 높음), dis_hi=방전 초반(SOC 높음) ...
  dis_lo=방전 막판(SOC 낮음) — 원조 qfrac.py 가 정확히 이렇게 구현돼 있다(방향별로
  _CHG_SEGS/_DIS_SEGS 를 따로 정의).
  본 파일은 방향 무관 단일 _ZONES(존 시작="hi", 존 끝="lo")를 쓰고 routing 반전으로
  방향차를 보정하는 방식으로 일반화됐는데, 예전 routing=[[0,1,2],[5,4,3]] 는 방전만
  올바르게 보정하고 충전은 못 채웠다(존 시작=q_frac≈0=충전 초반=SOC 낮음인데
  latent=2 라 구 routing 에서 scenario_id=2="chg_hi" 로 배정 — 이름과 실제 SOC가
  반대). 그 결과 이 파일로 생성된 모든 과거 런(예: `qfw_35%_20%` 등)의 chg_lo/chg_hi
  라벨이 뒤바뀌어 있었다 — 숫자(RMSE 등)는 존 자체 정의가 안 바뀌었으므로 영향
  없지만, "chg_hi 존"이라는 표현을 SOC 높은 쪽으로 해석했다면 그 해석만 틀렸다.
  routing[0]을 [2,1,0]으로 뒤집어 존 시작(latent=2)→scenario_id=0="chg_lo" 가
  되도록 고쳤다 — 방전(routing[1])은 원래도 맞았으므로 그대로 둠.

사용 예:
  python 4_hi_analysis/hi_correlation.py --seg-axis q_frac_wide \\
      --axis-config '{"q_frac_wide": {"n1": 0.4, "n2": 0.2, "n_samples": 4}}'
"""

from __future__ import annotations

from typing import Iterator

import numpy as np

from .base import ScenarioSpec, SegmentRecord, Segmenter
from ._random_seg import sample_random_windows


def full_cover_n_seg(n_seg: int, n2: float) -> int:
    """2026-12-04: full 배치의 방향당 실제 세그먼트 수 = max(n_seg, ceil(1/n2)).

    시작점이 [0, 1-n2]에 같은 간격이면 간격 (1-n2)/(k-1) ≤ n2일 때 빈틈이 없고, 이는 k ≥ 1/n2와 같다.
    n_seg는 최소 개수로, 폭이 좁아 n_seg개로 사이클을 다 못 덮으면 덮을 만큼 늘린다
    (n2 5% 20개, 10% 10개, 20%·30% 6개). parameters·logics의 경로 태그 K-{n}도 이 값을 쓴다.
    """
    return max(int(n_seg), int(np.ceil(1.0 / float(n2) - 1e-9)))
# CV 구간 제거 비활성화로 더 이상 사용하지 않음 (iter_segments 참고)
# from .vwindow import _detect_cv_start

_SCENARIO_NAMES = ["chg_lo", "chg_mid", "chg_hi", "dis_hi", "dis_mid", "dis_lo"]
# routing[dir_idx][latent_class] = scenario_id — dir_idx 0=충전, 1=방전.
# 충전: 존 시작(latent2)→chg_lo(0, SOC 낮음) ... 존 끝(latent0)→chg_hi(2, SOC 높음).
# 방전: 존 시작(latent2)→dis_hi(3, SOC 높음) ... 존 끝(latent0)→dis_lo(5, SOC 낮음).
_ROUTING = [[2, 1, 0], [5, 4, 3]]

# assign="mid_nmid" (2026-09-16 추가, 게이트 파편화 dose-response용) — lo/hi를
# "nmid" 하나로 합쳐 존 3개(6시나리오) 대신 2개(4시나리오)로 라우팅. 존 경계(n1)·
# 세그먼트 길이/개수(n2/n_samples)·분모는 전혀 안 바뀜 — position_bin과 물리적으로
# 동일한 세그먼트, 라벨(scenario_id)만 lo/hi를 하나로 묶는다. none(2)→mid_nmid(4)→
# position_bin(6) 세 점으로, "게이트 수가 늘수록 성능이 나빠지는가"를 직접 잰다.
_SCENARIO_NAMES_MID_NMID = ["chg_mid", "chg_nmid", "dis_mid", "dis_nmid"]
_ROUTING_MID_NMID = [[1, 0], [3, 2]]  # routing[dir_idx][collapsed_latent(0=nmid,1=mid)]
_COLLAPSE_TO_MID_NMID = {0: 0, 1: 1, 2: 0}  # raw latent(lo=0,mid=1,hi=2) -> collapsed(nmid=0,mid=1)

# (zone_name, latent_class) — lo=0, mid=1, hi=2
_ZONES: list[tuple[str, int]] = [
    ("hi",  2),
    ("mid", 1),
    ("lo",  0),
]


class QFracWideSegmenter(Segmenter):
    """파라미터 구간 균등격자 세그멘터."""

    name = "q_frac_wide"

    def __init__(
        self,
        n1: float = 0.4,       # 구간 크기 (q_frac 비율, [0.35, 0.45] 범위)
        n2: float = 0.2,       # 세그먼트 길이 (q_frac 비율, 0 < n2 <= n1)
        n_samples: int = 4,    # 구간당 세그먼트 수
        min_pts: int = 10,
        random_segment: bool = False,   # True: 구간 내 고정길이 랜덤 창 (설계 A)
        seg_len_pts: int = 20,          # 랜덤 창의 고정 관측 포인트 수 (q_tot 무관)
        random_seed: int = 42,          # 랜덤 재현성 시드
        assign: str = "position_bin",   # "position_bin"(기본, 존별 6시나리오 라우팅) |
                                         # "mid_nmid"(lo/hi를 합쳐 4시나리오, 게이트 파편화
                                         # dose-response 중간점 — 모듈 상단 주석 참고) |
                                         # "none"(시나리오 라우팅 없음, 방향만 구분해 2개) —
                                         # rcs.py와 동일 컨벤션. 존 경계(n1)·세그먼트 길이/개수
                                         # (n2/n_samples)·분모(q_tot, q_frac_ref면 q_ref+노이즈)는
                                         # 전혀 안 바뀜 — "이 세그먼트가 어느 존인지"를 모델에
                                         # 알려주는 시나리오 라우팅만 지운다/뭉갠다. "시나리오
                                         # 타이핑 자체의 순수 기여도"를 재는 대조군 축 용도
                                         # (docs/260816_RESULTS.md §5 no_scen).
        tile_scope: str | None = None,  # 2026-09-09 추가: "zone"(기본, 존 3개 안에서만
                                         # n_samples개씩 배치) | "full"([0,1] 전체에 고르게
                                         # 배치). assign과 완전히 독립된 축이다 — 예전엔
                                         # assign="none"일 때 자동으로 "full"이 같이 켜져서
                                         # "라벨 유무"와 "배치 다양성(존 안 뭉침 vs 전체
                                         # 고른 분산)"이 한 스위치에 묶여 있었다(noscen vs
                                         # rawonly 비교가 그래서 confound됨, docs/0909_RESULTS.md
                                         # 참고). None(기본)이면 하위호환을 위해 예전처럼
                                         # assign=="none"일 때만 자동으로 "full"을 쓴다 —
                                         # 명시적으로 "zone"|"full"을 주면 assign과 무관하게
                                         # 그 값을 그대로 쓴다(4가지 조합 전부 가능해짐).
        n_seg: int | None = None,       # 2026-12-04: full 배치 전용 — 방향마다 길이 n2 세그먼트를
                                         # [0, 1-n2] 시작점에 같은 간격으로 놓는다. 개수는 max(n_seg, ceil(1/n2))
                                         # (full_cover_n_seg, 사이클 100% 커버). 주면 n1·
                                         # n_samples는 쓰지 않는다(존 개념 없음, 경로 태그에서도 빠짐).
                                         # None(기본)이면 예전 공식 (floor(n1/n2)+1)*3개 그대로.
    ):
        self.n_seg = None if n_seg is None else int(n_seg)
        if self.n_seg is not None:
            full = tile_scope == "full" or (tile_scope is None and assign == "none")
            if not full or random_segment:
                raise ValueError("q_frac_wide: n_seg는 tile_scope='full'(랜덤 세그먼트 아님)에서만 씁니다.")
            if self.n_seg < 1:
                raise ValueError(f"q_frac_wide: n_seg는 1 이상이어야 합니다. 현재 n_seg={n_seg}")
            if not (0 < n2 < 1):
                raise ValueError(f"q_frac_wide: 0 < n2 < 1 필요. 현재 n2={n2}")
        else:
            if not (0.35 <= n1 <= 0.45):
                raise ValueError(
                    f"q_frac_wide: n1은 [0.35, 0.45] 범위여야 합니다. 현재 n1={n1}"
                )
            # 2026-11-13: n2 == n1 허용 — 유효 시작 범위가 한 점이 되어 존 전체가 세그먼트 1개(n_samples=1)
            if not (0 < n2 <= n1):
                raise ValueError(
                    f"q_frac_wide: 0 < n2 <= n1 필요. 현재 n1={n1}, n2={n2}"
                )
        if random_segment and seg_len_pts < min_pts:
            raise ValueError(
                f"q_frac_wide: random_segment 시 seg_len_pts({seg_len_pts}) >= min_pts({min_pts}) 필요.")
        if assign not in ("position_bin", "mid_nmid", "none"):
            raise ValueError(
                f"q_frac_wide: assign은 'position_bin'|'mid_nmid'|'none' 중 하나여야 합니다. "
                f"현재 assign={assign!r}")
        if tile_scope not in (None, "zone", "full"):
            raise ValueError(
                f"q_frac_wide: tile_scope는 None|'zone'|'full' 중 하나여야 합니다. 현재 tile_scope={tile_scope!r}")
        self.n1 = n1
        self.n2 = n2
        self.n_samples = n_samples
        self.min_pts = min_pts
        self.random_segment = bool(random_segment)
        self.seg_len_pts = int(seg_len_pts)
        self.random_seed = int(random_seed)
        self.assign = assign
        self.tile_scope = tile_scope

        # 진단용 카운터 (min_pts 생존율 계산) — iter_segments의 공개 동작에는 영향 없음.
        # scenario_name -> count. reset_counters()로 초기화 후 여러 셀에 걸쳐 누적 가능.
        self.n_attempted: dict[str, int] = {}
        self.n_yielded: dict[str, int] = {}
        # scenario_name -> [원시 포인트 수, ...] — 시도한 모든 후보의 실제 m.sum() 기록.
        # 이 분포만 있으면 재스캔 없이 임의의 min_pts 값에서 생존율을
        # (arr >= threshold).mean() 으로 즉시 계산할 수 있다.
        self.candidate_n_points: dict[str, list] = {}
        # random_segment 누락 통계 — scenario_name -> [covered_pts, total_pts]
        self.coverage: dict[str, list] = {}

    def reset_counters(self) -> None:
        """카운터 초기화 (seg_diagnose.py 등 진단 스크립트용)."""
        self.n_attempted = {}
        self.n_yielded = {}
        self.candidate_n_points = {}
        self.coverage = {}

    # ── 구간 정의 ────────────────────────────────────────────────────────────

    def _zone_bounds(self) -> dict[str, tuple[float, float]]:
        """zone_name → (절대 시작 q_frac, 절대 끝 q_frac)."""
        n1 = self.n1
        return {
            "hi":  (0.0,         n1),
            "mid": (0.5 - n1/2,  0.5 + n1/2),
            "lo":  (1.0 - n1,    1.0),
        }

    def _start_positions(self, zone_start: float, zone_end: float, n_count: int | None = None) -> np.ndarray:
        """유효 시작 범위 [zone_start, zone_end-n2] 의 균등 격자점.

        n_count 생략 시 self.n_samples개(기존 동작). 명시하면 그 개수로 균등배치
        (assign="none" 전체구간 타일링처럼 self.n_samples와 다른 개수가 필요한
        경우용, 2026-09-04 추가).
        개수(n_count 또는 self.n_samples)=1 → 범위 중앙점 반환.
        유효 범위 없음(n2 >= zone_end-zone_start) → 빈 배열.
        """
        k = self.n_samples if n_count is None else n_count
        lo = zone_start
        hi = zone_end - self.n2
        if hi < lo - 1e-9:
            return np.array([])
        if k == 1:
            return np.array([(lo + hi) / 2.0])
        return np.linspace(lo, hi, k)

    # ── 세그먼트 배치 훅 (2026-09-03) ────────────────────────────────────────
    # 고정폭 격자 모드에서 "이 존을 어떤 (시작, 끝) 조각들로 자를지"를 결정하는 훅.
    # 기본구현 = 기존 동작 그대로(길이 n2 고정, _start_positions 균등격자, 상한 배타).
    # QFracRefSegmenter가 n2 범위 모드(n2_start/n2_end)에서 이 훅만 오버라이드해
    # 가변 길이 타일링을 반환한다 — _extract 본체는 건드리지 않는다.

    def _zone_of_segment(self, start_qf: float, end_qf: float) -> int:
        """세그먼트 [start_qf, end_qf]가 어느 존(latent_class)에 속하는지 판정.

        tile_scope="full" + assign="position_bin"일 때 필요하다 — [0,1] 전체에
        고르게 배치된 세그먼트 각각에 "실제 위치 기준" 라벨을 붙여야 하는데, 원래
        코드는 zone_iter를 ("all", 0) 하나로 접으면서 latent_class를 매 세그먼트
        0으로 고정해버렸다(2026-09-10 발견 — 라벨이 있는 척만 하고 방향별로 전부
        같은 시나리오 하나로만 나가는 버그, assign="none"과 결과가 사실상 동일했음).

        존은 겹치므로(hi/mid, mid/lo 경계 부근) 세그먼트가 두 존에 걸칠 수 있다 —
        "중점이 어디 있는가"(2026-09-10 최초 구현)보다 "세그먼트 폭 전체가 어느
        존과 더 많이 겹치는가"가 더 원칙적인 기준이라 교집합 폭 비교로 교체
        (2026-09-10). 동률이면 _ZONES 우선순위(hi>mid>lo)로 결정론 유지. 겹침 구간을
        이등분하거나 세그먼트를 복제하지 않는다(총 세그먼트 개수 보존, §3-2-C 원칙
        유지) — n1=0.35/n2=0.20 조합에서는 겹침 폭(0.025)이 세그먼트 폭(0.20)의
        12.5%뿐이라 중점 방식과 결과가 거의 항상 같다(docs/0909_RESULTS.md §3-2c)."""
        bounds = self._zone_bounds()
        best_latent, best_overlap = 0, -1.0
        for zone_name, latent_class in _ZONES:
            lo, hi = bounds[zone_name]
            overlap = max(0.0, min(end_qf, hi) - max(start_qf, lo))
            if overlap > best_overlap:
                best_overlap = overlap
                best_latent = latent_class
        return best_latent

    def _full_range_tiling(self) -> bool:
        """True면 [0,1] 전체에 고르게 세그먼트를 배치("full"), False면 존 3개 안에서만
        배치("zone", 기존 동작). tile_scope를 명시하지 않은 경우에만 예전처럼
        assign=="none"에 자동으로 묶는다(하위호환) — 명시하면 assign과 완전히 독립.
        random_segment 모드는 대상 아님(§docs/260816_RESULTS.md §5는 고정폭 격자만 다룸)."""
        if self.random_segment:
            return False
        if self.tile_scope is not None:
            return self.tile_scope == "full"
        return self.assign == "none"

    def _segment_plan(
        self,
        zone_start: float,
        zone_end: float,
        cell_id: str,
        cycle: int,
        direction: int,
        zone_name: str,
        q: np.ndarray,
        q_tot: float,
    ) -> list[tuple[float, float, bool, dict | None]]:
        """(start_qf, end_qf, include_hi, extra_meta) 목록.

        include_hi=True면 상한을 포함(q <= hi). extra_meta는 그 세그먼트의 meta에
        덧붙일 dict(없으면 None).
        q/q_tot은 기본구현에선 안 쓰지만, 오버라이드 쪽이 "이 조각에 실제로 포인트가
        몇 개 들어가는지"를 보고 배치를 조정(min_pts 병합 등)할 수 있게 넘겨준다.

        tile_scope="full"(_full_range_tiling()==True, docs/260816_RESULTS.md §5의
        no_scen 설계를 2026-09-09에 assign과 분리) 이면 존 개념을 아예 없애고, 전체
        충방전 구간 [0,1]을 n2-길이 세그먼트로 균등 타일링한다. _segment_plan은 방향
        하나당 한 번 호출되므로(_extract가 충전/방전 각각 한 번씩 부름), 호출당 개수를
        (floor(n1/n2)+1)*3으로 둬서 **충방전 합산 총 개수가 (floor(n1/n2)+1)*6**이
        되게 한다 — tile_scope="zone"의 총 세그먼트 개수(3존×방향2×n_samples와 별개로,
        시나리오 수 6 자체를 밀도 배수로 씀)와 맞춰, "세그먼트 개수 차이"가 아니라
        "배치 방식(존 안 뭉침 vs 전체 고른 분산)"만 두 조건의 차이가 되게 하기 위함
        (§3-2-C 세그먼트 수 교란 통제와 동일 원칙). 호출부(_extract)가 이 경우
        zone_start/zone_end를 무시하고 단일 "all" 존으로 한 번만 호출하는 것을
        전제한다(안 그러면 _ZONES 3회 반복 때문에 세그먼트가 3배로 중복된다 — 아래
        _extract 참고).
        """
        if self._full_range_tiling():
            k = (full_cover_n_seg(self.n_seg, self.n2) if self.n_seg is not None
                 else (int(np.floor(self.n1 / self.n2 + 1e-9)) + 1) * 3)
            starts = self._start_positions(0.0, 1.0, n_count=k)
        else:
            starts = self._start_positions(zone_start, zone_end)
        return [(float(s), float(s) + self.n2, False, None) for s in starts]

    def _track_zone_coverage(self) -> bool:
        """True면 고정폭 격자 모드에서도 존 포인트 커버리지를 self.coverage에 집계.

        기본 False — 격자 모드는 설계상 존을 다 덮지 않으므로(균등격자 + 고정 n2)
        집계해봐야 의미가 없고, 기존 런의 출력(coverage_stats.txt 생성 여부)도
        바뀌지 않게 하기 위함. n2 범위 모드(100% 커버리지가 조건)에서만 켠다.
        """
        return False

    # ── 분모(q_tot) 산출 훅 ──────────────────────────────────────────────────
    # 기본구현: 이 세션(사이클) 자신의 전류적산 최종값 — q_frac_wide 원래 정의.
    # QFracRefSegmenter(q_frac_ref.py)가 이 메서드만 오버라이드해 과거 레퍼런스
    # 기반 분모를 반환한다(docs/SOC.md §6 Phase 3 — 서브클래스 + stateful 캐시).

    def _normalizer(
        self,
        direction: int,
        cell_id: str,
        cycle: int,
        q: np.ndarray,
        dt: np.ndarray | None = None,
    ) -> float:
        return float(q[-1]) if len(q) > 0 else 0.0

    # ── 한 방향 추출 ─────────────────────────────────────────────────────────

    def _extract(
        self,
        v: np.ndarray,
        i: np.ndarray,
        dt: np.ndarray,
        q: np.ndarray,
        direction: int,
        cell_id: str,
        cycle: int,
        seg_local_start: int,
        rand_rng: "np.random.Generator | None" = None,
    ) -> tuple[list[SegmentRecord], int]:
        q_tot = self._normalizer(direction, cell_id, cycle, q, dt)
        if q_tot < 0.05:
            return [], seg_local_start

        spec      = self.get_spec()
        dir_idx   = 0 if direction == 1 else 1
        bounds    = self._zone_bounds()
        records: list[SegmentRecord] = []
        seg_local = seg_local_start

        # tile_scope="full"(_full_range_tiling()==True)이면 존 개념이 없어져
        # _segment_plan이 전체 구간 [0,1]을 한 번에 타일링한다(위 _segment_plan 참고)
        # — 그러니 여기서도 _ZONES(hi/mid/lo) 3회 대신 단일 "all" 존으로 한 번만
        # 돌아야 한다. 안 그러면 매번 같은 [0,1] 타일링이 그대로 3번 호출돼 세그먼트가
        # 3배로 중복된다. 2026-09-09: 이 배치 방식(zone/full)은 assign(라벨 유무)과
        # 독립이다 — 아래 _latent 계산이 라벨 쪽을 따로 담당한다.
        full_range_tiling = self._full_range_tiling()
        zone_iter = [("all", 0)] if full_range_tiling else _ZONES

        for zone_name, latent_class in zone_iter:
            zone_start, zone_end = (0.0, 1.0) if full_range_tiling else bounds[zone_name]
            # assign="none" 이면 latent_class(존)를 라우팅에 반영하지 않고 항상 0으로
            # 고정 — 모델에 노출되는 scenario_id/이름은 방향만 구분(chg/dis).
            # assign="mid_nmid" 이면 lo/hi를 "nmid" 하나로 합친 collapsed latent 사용.
            if self.assign == "position_bin":
                _latent = latent_class
            elif self.assign == "mid_nmid":
                _latent = _COLLAPSE_TO_MID_NMID[latent_class]
            else:  # "none"
                _latent = 0
            scenario_id = spec.routing[dir_idx][_latent]
            sname       = spec.scenario_names[scenario_id]

            if self.random_segment:
                # ── 랜덤 모드: 구간 안에서 고정길이(seg_len_pts) 랜덤 창 (설계 A) ──
                # 구간 경계는 q_frac(기존 방식). 창 길이는 관측 포인트 고정 → q_tot 무관.
                is_last = (zone_name == "lo")   # lo=[1-n1, 1.0] → 상한 포함
                lo_q, hi_q = zone_start * q_tot, zone_end * q_tot
                zmask = ((q >= lo_q) & (q <= hi_q)) if is_last else ((q >= lo_q) & (q < hi_q))
                zone_idx = np.where(zmask)[0]
                windows, cov, tot = sample_random_windows(
                    zone_idx, self.seg_len_pts, self.n_samples, self.min_pts, rand_rng)
                c = self.coverage.setdefault(sname, [0, 0])
                c[0] += cov; c[1] += tot
                for w in windows:
                    n_pts = int(len(w))
                    self.n_attempted[sname] = self.n_attempted.get(sname, 0) + 1
                    self.candidate_n_points.setdefault(sname, []).append(n_pts)
                    if n_pts < self.min_pts:
                        continue
                    self.n_yielded[sname] = self.n_yielded.get(sname, 0) + 1
                    records.append(SegmentRecord(
                        cell_id=cell_id, cycle=cycle, seg_local_id=seg_local,
                        scenario_id=scenario_id, latent_class=_latent,
                        direction=direction,
                        v=v[w], i=i[w], dt=dt[w], q=q[w],
                        meta={"zone": zone_name, "random": True, "q_ref": q_tot,
                              "q_frac_lo": float(q[w[0]] / q_tot),
                              "q_frac_hi": float(q[w[-1]] / q_tot)},
                    ))
                    seg_local += 1
                continue

            # ── 기존(고정폭 격자) 모드 ──────────────────────────────────────────
            plan = self._segment_plan(
                zone_start, zone_end, cell_id, cycle, direction, zone_name, q, q_tot)
            if not plan:
                continue

            track_cov = self._track_zone_coverage()
            if track_cov:
                # 존 전체 포인트(상·하한 모두 포함) 대비 실제로 방출된 세그먼트가
                # 덮은 포인트 비율 — 겹침은 1회만 집계.
                zmask   = (q >= zone_start * q_tot) & (q <= zone_end * q_tot)
                covered = np.zeros(len(q), dtype=bool)

            for slot, (start_qf, end_qf, include_hi, extra_meta) in enumerate(plan):
                # tile_scope="full" + assign in ("position_bin","mid_nmid")이면 세그먼트마다
                # 실제 위치(중점) 기준으로 존을 다시 판정한다(위 _zone_of_qfrac, 2026-09-10
                # 버그 수정, 2026-09-16 mid_nmid로 확장) — 그 외(zone-restricted, 또는
                # assign="none")는 zone_name 루프에서 이미 정해진 값을 그대로 쓴다(기존
                # 동작 100% 유지).
                if full_range_tiling and self.assign in ("position_bin", "mid_nmid"):
                    _raw_seg_latent = self._zone_of_segment(start_qf, end_qf)
                    _seg_latent = (_raw_seg_latent if self.assign == "position_bin"
                                   else _COLLAPSE_TO_MID_NMID[_raw_seg_latent])
                    _seg_scenario_id = spec.routing[dir_idx][_seg_latent]
                    _seg_sname = spec.scenario_names[_seg_scenario_id]
                else:
                    _seg_latent, _seg_scenario_id, _seg_sname = _latent, scenario_id, sname

                lo_q   = start_qf * q_tot
                hi_q   = end_qf   * q_tot
                m      = ((q >= lo_q) & (q <= hi_q)) if include_hi else ((q >= lo_q) & (q < hi_q))
                n_pts  = int(m.sum())
                self.n_attempted[_seg_sname] = self.n_attempted.get(_seg_sname, 0) + 1
                self.candidate_n_points.setdefault(_seg_sname, []).append(n_pts)
                if n_pts < self.min_pts:
                    continue
                self.n_yielded[_seg_sname] = self.n_yielded.get(_seg_sname, 0) + 1
                if track_cov:
                    covered |= m

                _meta = {
                    "zone":      zone_name if not full_range_tiling else _seg_sname,
                    "q_frac_lo": start_qf,
                    "q_frac_hi": end_qf,
                    "seg_len":   float(end_qf - start_qf),
                    "q_ref":     q_tot,
                }
                if self.n_seg is not None:
                    # 2026-12-04: 방향 안 위치 슬롯(0..n_seg-1) — 형태 HI의 BOL 기준 곡선을
                    # 같은 슬롯끼리 잡는 데 쓴다(4_hi_analysis/logics.py _extract_segment_rows).
                    _meta["slot"] = slot
                if extra_meta:
                    _meta.update(extra_meta)
                records.append(SegmentRecord(
                    cell_id=cell_id,
                    cycle=cycle,
                    seg_local_id=seg_local,
                    scenario_id=_seg_scenario_id,
                    latent_class=_seg_latent,
                    direction=direction,
                    v=v[m], i=i[m], dt=dt[m], q=q[m],
                    meta=_meta,
                ))
                seg_local += 1

            if track_cov:
                # 주의: full_range_tiling + assign="position_bin"이면 이 존별 커버리지
                # 집계는 outer sname(항상 latent=0 기준 고정값) 하나에 다 몰린다 —
                # n2-range 모드(_track_zone_coverage=True)는 현재 tile_scope="full"과
                # 같이 쓰는 실험이 없어(둘 다 별개 프로젝트 단계) 지금은 영향 없지만,
                # 나중에 두 모드를 같이 쓸 계획이면 세그먼트별(_seg_sname) 집계로
                # 바꿔야 한다.
                c = self.coverage.setdefault(sname, [0, 0])
                c[0] += int((covered & zmask).sum())
                c[1] += int(zmask.sum())

        return records, seg_local

    # ── 공개 API ─────────────────────────────────────────────────────────────

    def get_spec(self) -> ScenarioSpec:
        params = {"n1": self.n1, "n2": self.n2, "n_samples": self.n_samples,
                  "random_segment": self.random_segment, "seg_len_pts": self.seg_len_pts,
                  "min_pts": self.min_pts, "assign": self.assign}
        if self.n_seg is not None:
            # n1·n_samples는 이 모드에서 안 쓰이므로 spec에서도 뺀다
            params = {k: v for k, v in params.items() if k not in ("n1", "n_samples")}
            params.update({"n_seg": full_cover_n_seg(self.n_seg, self.n2), "tile_scope": "full"})
        if self.assign == "none":
            # 시나리오 라우팅을 감춘 대조군: 존 구분 없이 방향만 2개.
            # (docs/260816_RESULTS.md §5 no_scen) — n1/n2/n_samples/분모는 그대로.
            return ScenarioSpec(
                axis="q_frac_wide",
                n_scenarios=2,
                scenario_names=["chg", "dis"],
                n_classes=1,
                class_names=["all"],
                routing=[[0], [1]],
                classifier_default="none",
                params=params,
            )
        if self.assign == "mid_nmid":
            # 게이트 파편화 dose-response 중간점: lo/hi를 "nmid" 하나로 합쳐 4시나리오.
            # none(2)/position_bin(6)과 물리적으로 동일한 세그먼트, 라벨만 다름.
            return ScenarioSpec(
                axis="q_frac_wide",
                n_scenarios=4,
                scenario_names=_SCENARIO_NAMES_MID_NMID,
                n_classes=2,
                class_names=["mid", "nmid"],
                routing=_ROUTING_MID_NMID,
                classifier_default="mlp_probe",
                params=params,
            )
        return ScenarioSpec(
            axis="q_frac_wide",
            n_scenarios=6,
            scenario_names=_SCENARIO_NAMES,
            n_classes=3,
            class_names=["lo", "mid", "hi"],
            routing=_ROUTING,
            classifier_default="mlp_probe",
            params=params,
        )

    def _rng_for(self, cell_id: str, cycle: int, direction: int) -> "np.random.Generator | None":
        """random_segment 재현성: (seed, cell, cycle, direction) 기반 결정론적 rng."""
        if not self.random_segment:
            return None
        import zlib
        dir_key  = 0 if direction > 0 else 1   # 시드는 비음수여야 함
        cell_key = zlib.crc32(str(cell_id).encode())   # 프로세스 무관 결정론적 해시
        return np.random.default_rng([self.random_seed, cell_key, int(cycle), dir_key])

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
        seg_local = 0

        # 방전
        if len(dis_v) >= self.min_pts:
            recs, seg_local = self._extract(
                dis_v, dis_i, dis_dt, dis_q, -1, cell_id, cycle, seg_local,
                rand_rng=self._rng_for(cell_id, cycle, -1))
            yield from recs

        # 충전 (CC+CV 전체 사용 — 100% = 해당 사이클 실제 완충 용량과 일치시키기 위해
        # CV 구간 제거 로직을 비활성화함.)
        if chg_v is not None and len(chg_v) >= self.min_pts:
            recs, seg_local = self._extract(
                chg_v, chg_i, chg_dt, chg_q, +1, cell_id, cycle, seg_local,
                rand_rng=self._rng_for(cell_id, cycle, +1))
            yield from recs
