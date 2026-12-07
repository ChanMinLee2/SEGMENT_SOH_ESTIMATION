"""세그멘터 q_frac_ref: 사이클을 방향마다 폭 n2인 세그먼트로 자른다.

세그먼트 위치는 전하량 비율 q / q_ref로 정한다. q_ref는 그 사이클의 실제 용량이 아니라
"과거 사이클의 전하량 × (1 + 오차)"다. BMS가 현재 용량을 모르는 상황을 흉내 낸다.

배치
  방향(충전, 방전)마다 시작점 linspace(0, 1-n2, k)에 세그먼트 k개를 둔다.
  k = max(n_seg, ceil(1/n2))라서 사이클 전체가 덮인다(path_tag.full_cover_n_seg).
  세그먼트는 q가 [s·q_ref, (s+n2)·q_ref)인 점들이다. 점이 min_pts보다 적으면 버린다.
  라벨은 방향뿐이다(chg, dis). meta["slot"](0..k-1)은 방향 안의 위치 순번이고,
  형태 HI가 같은 슬롯의 BOL 곡선을 기준으로 잡는 데 쓴다.
  옛 설정(존 배치, 존 라벨, 랜덤 창, n2 범위, 사인파 노이즈)을 주면 오류를 낸다.

기준 전하량 q_ref (docs/SOC.md §6)
  q_ref = q_ref_raw · (1 + noise).
  ref_lag=0이면 q_ref_raw는 그 사이클 자신의 전하량 q[-1]이다.
  ref_lag≥1이면 같은 (셀, 방향)에서 ref_lag개 앞 사이클의 전하량이다. 사이클 번호가 아니라
  처리 순서로 세고, 처음 ref_lag개 사이클은 자기 자신을 쓴다.
  ref_hold_period=N이면 순번 0, N, 2N, ...의 값으로 고정한다(N=1은 ref_lag=1과 같다).

오차 noise
  (셀, 방향)별 고정 바이어스(±noise_amp/2)와 Ornstein-Uhlenbeck 드리프트(정상 표준편차
  noise_amp/4, 평균회귀 시간 noise_period_cycles)의 합을 ±noise_amp로 자른다.
  calibration_period=N이면 N사이클마다 드리프트를 0으로 되돌린다. calibration_mode="full"이면
  바이어스와 영점오차도 0으로 되돌린다. calibration_jitter는 그 주기를 (셀, 방향)마다 흔든다.
  offset_amp>0이면 센서 영점오차 항 offset_err·T_cycle/3600/q_ref_raw를 ±noise_amp로 잘라
  더한다(Movassagh et al. 2021, Energies 14, 4074).
  시드는 crc32(ref_seed, 셀, 방향)라서 병렬 실행이나 재실행에서도 값이 같다.
"""

from __future__ import annotations

import zlib
from typing import Iterator

import numpy as np

from .base import ScenarioSpec, SegmentRecord, Segmenter
from .path_tag import full_cover_n_seg

_VALID_CALIB_MODES = ("drift_only", "full")
_SCENARIO_NAMES = ["chg", "dis"]
_ROUTING = [[0], [1]]   # routing[dir_idx][0] — dir_idx 0=충전, 1=방전


class QFracRefSegmenter(Segmenter):
    """방향마다 세그먼트를 고르게 놓고, 오차가 든 과거 전하량으로 위치를 정한다."""

    name = "q_frac_ref"

    def __init__(
        self,
        n2: float = 0.2,                  # 세그먼트 길이(사이클 전하량 대비 비율)
        n_seg: int | None = None,         # 방향당 최소 세그먼트 수(실제 k = max(n_seg, ceil(1/n2))) — 필수
        min_pts: int = 10,                # 세그먼트 최소 점 수(미만이면 버림)
        ref_lag: int = 0,                 # 0=그 사이클 자신, >=1=ref_lag개 앞 사이클
        noise_amp: float = 0.03,          # 노이즈 최대 진폭(분수, 0.03=±3%)
        noise_mode: str = "ou",           # "ou"만 허용
        noise_period_cycles: float = 200.0,  # OU 평균회귀 특성시간(사이클)
        ref_seed: int = 20260805,         # 노이즈 시드
        calibration_period: int | None = None,  # N사이클마다 드리프트 리셋. None=재보정 없음
        calibration_mode: str = "drift_only",   # "drift_only"(드리프트만) | "full"(바이어스·offset까지)
        calibration_jitter: int = 0,            # 재보정 주기를 (셀, 방향)마다 ±jitter 흔듦
        offset_amp: float = 0.0,          # 센서 영점오차 최대진폭(A). 0=비활성
        ref_hold_period: int | None = None,  # 기준 용량 고정 주기. None=비활성
        tile_scope: str = "full",         # 경로 태그용 키 — "full"만 허용
        assign: str = "none",             # 경로 태그용 키 — "none"만 허용
        **legacy,
    ):
        bad = []
        if legacy:
            bad.append(f"옛 축 키 {sorted(legacy)}")
        if tile_scope != "full":
            bad.append(f"tile_scope={tile_scope!r}(존 배치)")
        if assign != "none":
            bad.append(f"assign={assign!r}(시나리오 라벨)")
        if noise_mode != "ou":
            bad.append(f"noise_mode={noise_mode!r}")
        if n_seg is None:
            bad.append("n_seg 없음(존 배치)")
        if bad:
            raise ValueError("q_frac_ref: 레거시 축 설정은 R7에서 제거됨 — " + "; ".join(bad)
                             + ". 지금 설정은 n_seg + tile_scope='full' + assign='none' + noise_mode='ou'.")
        if int(n_seg) < 1:
            raise ValueError(f"q_frac_ref: n_seg는 1 이상이어야 합니다. 현재 n_seg={n_seg}")
        if not (0 < n2 < 1):
            raise ValueError(f"q_frac_ref: 0 < n2 < 1 필요. 현재 n2={n2}")
        if ref_lag < 0:
            raise ValueError(f"q_frac_ref: ref_lag은 0 이상이어야 합니다. 현재 ref_lag={ref_lag}")
        if not (0.0 <= noise_amp <= 0.10):
            raise ValueError(f"q_frac_ref: noise_amp은 [0, 0.10](0~10%) 범위 권장. 현재 noise_amp={noise_amp}")
        if calibration_mode not in _VALID_CALIB_MODES:
            raise ValueError(f"q_frac_ref: calibration_mode은 {_VALID_CALIB_MODES} 중 하나여야 합니다. "
                             f"현재 calibration_mode={calibration_mode!r}")
        if calibration_period is not None and int(calibration_period) <= 0:
            raise ValueError(f"q_frac_ref: calibration_period은 None 또는 양의 정수여야 합니다. "
                             f"현재 calibration_period={calibration_period}")
        if calibration_jitter < 0:
            raise ValueError(f"q_frac_ref: calibration_jitter는 0 이상이어야 합니다. "
                             f"현재 calibration_jitter={calibration_jitter}")
        if (calibration_period is not None and calibration_jitter > 0
                and calibration_jitter >= calibration_period):
            raise ValueError(f"q_frac_ref: calibration_jitter는 calibration_period보다 작아야 합니다. 현재 "
                             f"calibration_period={calibration_period}, calibration_jitter={calibration_jitter}")
        if offset_amp < 0:
            raise ValueError(f"q_frac_ref: offset_amp은 0 이상이어야 합니다. 현재 offset_amp={offset_amp}")
        if ref_hold_period is not None:
            if int(ref_hold_period) <= 0:
                raise ValueError(f"q_frac_ref: ref_hold_period은 None 또는 양의 정수여야 합니다. "
                                 f"현재 ref_hold_period={ref_hold_period}")
            if int(ref_lag) < 1:
                raise ValueError("q_frac_ref: ref_hold_period는 ref_lag >= 1일 때만 쓸 수 있습니다 "
                                 f"(현재 ref_lag={ref_lag}).")

        self.n2 = n2
        self.n_seg = int(n_seg)
        self.min_pts = min_pts
        self.ref_lag = int(ref_lag)
        self.noise_amp = float(noise_amp)
        self.noise_mode = "ou"
        self.noise_period_cycles = float(noise_period_cycles)
        self.ref_seed = int(ref_seed)
        self.calibration_period = int(calibration_period) if calibration_period is not None else None
        self.calibration_mode = str(calibration_mode)
        self.calibration_jitter = int(calibration_jitter)
        self.offset_amp = float(offset_amp)
        self.ref_hold_period = int(ref_hold_period) if ref_hold_period is not None else None

        # 세그먼트 시작점. 두 방향과 모든 사이클에서 같다.
        k = full_cover_n_seg(self.n_seg, self.n2)
        self._starts = [float(s) for s in np.linspace(0.0, 1.0 - self.n2, k)]

        # (셀, 방향)별 상태. 세그멘터는 셀마다 워커 안에서 새로 만들어지므로 셀 간에 섞이지 않는다.
        self._q_hist: dict[tuple[str, int], list[tuple[int, float]]] = {}   # [(cycle, q_this), ...]
        self._bias: dict[tuple[str, int], float] = {}
        self._offset_err: dict[tuple[str, int], float] = {}
        self._ou_rng: dict[tuple[str, int], np.random.Generator] = {}
        self._ou_state: dict[tuple[str, int], float] = {}
        self._last_calib: dict[tuple[str, int], int] = {}
        self._calib_period_cache: dict[tuple[str, int], int] = {}
        # 마지막으로 계산한 오차. OU 상태를 다시 전진시키지 않고 값을 읽을 때 쓴다(3_integrity 그림).
        self._last_noise: dict[tuple[str, int], float] = {}

    # ── 노이즈 ───────────────────────────────────────────────────────────────

    def _bias_for(self, cell_id: str, direction: int) -> float:
        """(셀, 방향)별 고정 바이어스(±noise_amp/2 이내). 첫 호출 때 정해진다."""
        key = (str(cell_id), int(direction))
        bias = self._bias.get(key)
        if bias is None:
            seed = zlib.crc32(f"{self.ref_seed}:{cell_id}:{direction}".encode())
            bias = float(np.random.default_rng(seed).uniform(-0.5, 0.5)) * self.noise_amp
            self._bias[key] = bias
        return bias

    def _offset_err_for(self, cell_id: str, direction: int) -> float:
        """(셀, 방향)별 고정 센서 영점오차(A). 첫 호출 때 정해진다."""
        key = (str(cell_id), int(direction))
        val = self._offset_err.get(key)
        if val is None:
            seed = zlib.crc32(f"{self.ref_seed}:offset:{cell_id}:{direction}".encode())
            val = float(np.random.default_rng(seed).uniform(-1.0, 1.0)) * self.offset_amp
            self._offset_err[key] = val
        return val

    def _noise_frac_ou(self, cell_id: str, direction: int) -> float:
        """OU 드리프트를 한 스텝 전진시켜 돌려준다.

        AR(1) 형태로 계산한다: phi = exp(-1/period), 정상 표준편차 noise_amp/4.
        호출 한 번이 한 스텝이다. 첫 호출은 정상분포에서 뽑는다.
        """
        key = (str(cell_id), int(direction))
        std = self.noise_amp / 4.0
        phi = float(np.exp(-1.0 / self.noise_period_cycles))
        rng = self._ou_rng.get(key)
        if rng is None:
            seed = zlib.crc32(f"{self.ref_seed}:ou:{cell_id}:{direction}".encode())
            rng = np.random.default_rng(seed)
            self._ou_rng[key] = rng
            state = float(rng.normal(0.0, std))
        else:
            prev = self._ou_state[key]
            eps = float(rng.normal())
            state = phi * prev + std * float(np.sqrt(max(1.0 - phi ** 2, 0.0))) * eps
        self._ou_state[key] = state
        return state

    def _effective_calib_period(self, cell_id: str, direction: int) -> int:
        """jitter를 반영한 재보정 주기. (셀, 방향)마다 한 번 뽑아 고정한다."""
        key = (str(cell_id), int(direction))
        period = self._calib_period_cache.get(key)
        if period is None:
            if self.calibration_jitter <= 0:
                period = self.calibration_period
            else:
                seed = zlib.crc32(f"{self.ref_seed}:calib:{cell_id}:{direction}".encode())
                rng = np.random.default_rng(seed)
                offset = int(rng.integers(-self.calibration_jitter, self.calibration_jitter + 1))
                period = max(1, self.calibration_period + offset)
            self._calib_period_cache[key] = period
        return period

    def _maybe_calibrate(self, cell_id: str, direction: int, cycle: int) -> None:
        """재보정 주기가 찼으면 드리프트를 0으로 되돌린다. "full"이면 바이어스와 영점오차도 되돌린다.

        첫 사이클은 기준 시점만 기록한다. 그때는 OU 상태가 아직 없어서, 되돌려도
        _noise_frac_ou가 새로 초기화하기 때문이다.
        """
        if not self.calibration_period:
            return
        key = (str(cell_id), int(direction))
        cycle = int(cycle)
        last = self._last_calib.get(key)
        if last is None:
            self._last_calib[key] = cycle
            return
        if cycle - last >= self._effective_calib_period(cell_id, direction):
            self._ou_state[key] = 0.0
            self._last_calib[key] = cycle
            if self.calibration_mode == "full":
                self._bias[key] = 0.0
                if self.offset_amp > 0:
                    self._offset_err[key] = 0.0

    def _noise_frac(self, cell_id: str, direction: int, cycle: int, q_ref_raw: float, t_cycle_s: float) -> float:
        """이 사이클의 상대 오차를 돌려준다.

        바이어스와 OU 드리프트의 합을 ±noise_amp로 자르고, 영점오차 항은 따로 잘라 더한다.
        OU 상태를 한 스텝 전진시키므로 한 사이클에 한 번만 부른다. 값을 다시 읽으려면
        _last_noise를 쓴다.
        """
        key = (str(cell_id), int(direction))
        self._maybe_calibrate(cell_id, direction, cycle)
        bias = self._bias_for(cell_id, direction)
        drift = self._noise_frac_ou(cell_id, direction)
        total = float(np.clip(bias + drift, -self.noise_amp, self.noise_amp))
        if self.offset_amp > 0 and q_ref_raw > 1e-9:
            offset_frac = self._offset_err_for(cell_id, direction) * t_cycle_s / 3600.0 / q_ref_raw
            total += float(np.clip(offset_frac, -self.noise_amp, self.noise_amp))
        self._last_noise[key] = total
        return total

    # ── 기준 전하량 ──────────────────────────────────────────────────────────

    def _normalizer(self, direction: int, cell_id: str, cycle: int, q: np.ndarray,
                    dt: np.ndarray | None = None) -> float:
        """이 (셀, 방향, 사이클)의 q_ref = q_ref_raw · (1 + noise)를 돌려준다.

        호출할 때마다 전하량 이력과 오차 상태가 한 스텝 전진한다.
        """
        q_this = float(q[-1]) if len(q) > 0 else 0.0
        key = (str(cell_id), int(direction))
        hist = self._q_hist.setdefault(key, [])
        hist.append((int(cycle), q_this))

        if self.ref_hold_period is not None:
            i = len(hist) - 1
            if i == 0:
                q_ref_raw = q_this
            else:
                q_ref_raw = hist[((i - 1) // self.ref_hold_period) * self.ref_hold_period][1]
        elif self.ref_lag <= 0 or len(hist) <= self.ref_lag:
            q_ref_raw = q_this                       # lag=0이거나 앞 사이클이 아직 부족함
        else:
            q_ref_raw = hist[-(self.ref_lag + 1)][1]

        t_cycle_s = float(np.sum(dt)) if dt is not None and len(dt) > 0 else 0.0
        return q_ref_raw * (1.0 + self._noise_frac(cell_id, direction, cycle, q_ref_raw, t_cycle_s))

    # ── 세그먼트 ─────────────────────────────────────────────────────────────

    def _extract(self, v, i, dt, q, direction: int, cell_id: str, cycle: int,
                 seg_local: int) -> tuple[list[SegmentRecord], int]:
        """한 방향의 곡선을 슬롯별 세그먼트로 자른다.

        Returns:
            (세그먼트 목록, 다음 seg_local_id). q_ref가 0.05 Ah보다 작으면 빈 목록이다.
        """
        q_tot = self._normalizer(direction, cell_id, cycle, q, dt)
        if q_tot < 0.05:
            return [], seg_local
        scenario_id = _ROUTING[0 if direction == 1 else 1][0]
        sname = _SCENARIO_NAMES[scenario_id]
        records: list[SegmentRecord] = []
        for slot, start_qf in enumerate(self._starts):
            end_qf = start_qf + self.n2
            m = (q >= start_qf * q_tot) & (q < end_qf * q_tot)
            if int(m.sum()) < self.min_pts:
                continue
            records.append(SegmentRecord(
                cell_id=cell_id, cycle=cycle, seg_local_id=seg_local,
                scenario_id=scenario_id, latent_class=0, direction=direction,
                v=v[m], i=i[m], dt=dt[m], q=q[m],
                meta={"zone": sname, "q_frac_lo": start_qf, "q_frac_hi": end_qf,
                      "seg_len": float(end_qf - start_qf), "q_ref": q_tot, "slot": slot},
            ))
            seg_local += 1
        return records, seg_local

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
        """사이클 하나의 세그먼트를 방전, 충전 순서로 내놓는다."""
        seg_local = 0
        if len(dis_v) >= self.min_pts:
            recs, seg_local = self._extract(dis_v, dis_i, dis_dt, dis_q, -1, cell_id, cycle, seg_local)
            yield from recs
        # 충전 곡선은 CC와 CV를 모두 포함한다.
        if chg_v is not None and len(chg_v) >= self.min_pts:
            recs, seg_local = self._extract(chg_v, chg_i, chg_dt, chg_q, +1, cell_id, cycle, seg_local)
            yield from recs

    def get_spec(self) -> ScenarioSpec:
        """방향 2개짜리 spec을 돌려준다. params에는 세그멘터 설정을 담는다."""
        # params의 키와 순서는 이미 저장된 scenario_spec.json과 같아야 한다.
        # random_segment, seg_len_pts, assign, tile_scope는 고정값이지만 그 형식 때문에 남긴다.
        params = {"n2": self.n2, "random_segment": False, "seg_len_pts": 20, "min_pts": self.min_pts,
                  "assign": "none", "n_seg": full_cover_n_seg(self.n_seg, self.n2), "tile_scope": "full",
                  "ref_lag": self.ref_lag, "noise_amp": self.noise_amp, "noise_mode": self.noise_mode,
                  "noise_period_cycles": self.noise_period_cycles, "ref_seed": self.ref_seed}
        if self.calibration_period is not None:
            params.update({"calibration_period": self.calibration_period,
                           "calibration_mode": self.calibration_mode,
                           "calibration_jitter": self.calibration_jitter})
        if self.offset_amp > 0:
            params["offset_amp"] = self.offset_amp
        if self.ref_hold_period is not None:
            params["ref_hold_period"] = self.ref_hold_period
        return ScenarioSpec(
            axis="q_frac_ref", n_scenarios=2, scenario_names=list(_SCENARIO_NAMES), n_classes=1,
            class_names=["all"], routing=[list(r) for r in _ROUTING], classifier_default="none", params=params,
        )
