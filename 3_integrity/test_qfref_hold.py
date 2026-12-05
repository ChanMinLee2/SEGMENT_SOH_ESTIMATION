"""test_qfref_hold.py — q_frac_ref 기준 용량 고정 모드(ref_hold_period, 2026-11-18) 단위 테스트.

확인 항목
  1. 하위 호환: ref_hold_period 미설정이면 경로 태그와 spec.params가 예전과 같다.
  2. N=1은 ref_lag=1과 같은 노이즈 시드에서 기준 용량이 정확히 같다.
  3. 노이즈를 끄면 순번 i(>=1) 사이클의 기준 용량은 순번 ((i-1)//N)*N 사이클의 전하량과 같다.
  4. 노이즈를 켜도 고정된 원값 위에 노이즈만 얹힌다(q_ref / 원값 - 1이 클립 범위 안).
  5. 잘못된 입력(N<=0, ref_lag=0과 함께 사용)은 ValueError.
  6. 경로 태그에 _hold-N 조각이 붙는다.

실행: python 3_integrity/test_qfref_hold.py   (pytest로도 실행 가능)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.scenario.path_tag import calib_path_tag  # noqa: E402
from common.scenario.q_frac_ref import QFracRefSegmenter  # noqa: E402

PROD = dict(n2=0.20, n_seg=6, min_pts=5, ref_lag=1, noise_amp=0.03,
            noise_mode="ou", noise_period_cycles=200.0, calibration_period=100, offset_amp=0.005)


def _cycles(n: int = 450, seed: int = 0):
    """가짜 셀: 사이클마다 용량이 조금씩 줄어드는 누적 전하 배열과 dt."""
    rng = np.random.default_rng(seed)
    caps = 1.10 * (1.0 - 0.0004 * np.arange(n)) * (1 + rng.normal(0, 1e-4, n))
    out = []
    for c in caps:
        dt = np.full(200, 18.0)
        q = np.linspace(c / 200, c, 200)
        out.append((q, dt))
    return caps, out


def _refs(seg: QFracRefSegmenter, data, direction: int = -1, cell: str = "cellA"):
    return np.array([seg._normalizer(direction, cell, k + 2, q, dt) for k, (q, dt) in enumerate(data)])


def test_backward_compat():
    assert calib_path_tag(PROD) == "_calib-100"
    seg = QFracRefSegmenter(**PROD)
    assert "ref_hold_period" not in seg.get_spec().params


def test_n1_equals_lag1():
    _, data = _cycles()
    a = _refs(QFracRefSegmenter(**PROD), data)
    b = _refs(QFracRefSegmenter(**PROD, ref_hold_period=1), data)
    assert np.array_equal(a, b), np.max(np.abs(a - b))


def test_hold_pattern_noise_off():
    caps, data = _cycles()
    cfg = {**PROD, "noise_amp": 0.0, "offset_amp": 0.0}
    for N in (50, 100, 200):
        r = _refs(QFracRefSegmenter(**cfg, ref_hold_period=N), data)
        assert np.isclose(r[0], caps[0])                     # 콜드스타트
        for i in range(1, len(caps)):
            cal = ((i - 1) // N) * N
            assert np.isclose(r[i], caps[cal]), (N, i, r[i], caps[cal])
        # 재보정 직후 사이클은 바로 앞 재보정 값을 쓴다(예: N=50이면 i=51은 순번 50)
        assert np.isclose(r[N + 1], caps[N])


def test_hold_with_noise_bounded():
    caps, data = _cycles()
    N = 100
    r = _refs(QFracRefSegmenter(**PROD, ref_hold_period=N), data)
    raw = np.array([caps[0]] + [caps[((i - 1) // N) * N] for i in range(1, len(caps))])
    rel = r / raw - 1.0
    assert np.all(np.abs(rel) <= 2 * PROD["noise_amp"] + 1e-12)   # bias+drift 클립 + offset 클립
    assert np.std(rel) > 0                                         # 노이즈는 실제로 얹혀 있음


def test_invalid_inputs():
    for bad in (0, -5):
        try:
            QFracRefSegmenter(**PROD, ref_hold_period=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"ref_hold_period={bad}가 통과됨")
    try:
        QFracRefSegmenter(**{**PROD, "ref_lag": 0}, ref_hold_period=100)
    except ValueError:
        pass
    else:
        raise AssertionError("ref_lag=0 + ref_hold_period가 통과됨")


def test_path_tag_and_spec():
    assert calib_path_tag({**PROD, "ref_hold_period": 100}) == "_calib-100_hold-100"
    assert calib_path_tag({"ref_hold_period": 200}) == "_hold-200"
    seg = QFracRefSegmenter(**PROD, ref_hold_period=200)
    assert seg.get_spec().params["ref_hold_period"] == 200


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
