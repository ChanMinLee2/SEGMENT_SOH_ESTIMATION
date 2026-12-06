"""
legacy_config.py — 옛(시나리오·분류기) run 설정 호환 규칙. 옛 키 이름을 아는 유일한 모듈.

단계 0 이전 run의 config.yaml/p1v2_summary.json에는 지금 코드에 없는 키가 남아 있다.
그 값이 noscen 의미(현재 코드가 하는 동작)와 같으면 조용히 무시하고, 다르면 그 run은
현재 코드로 재현할 수 없으므로 LegacyRunError("...레거시...")로 멈춘다.
"""

from __future__ import annotations

_ANY = object()   # 값과 무관하게 무시(현재 동작에 영향 없는 키)


class _OneOf(tuple):
    """값이 이 중 하나면 통과."""


# section -> {key: noscen 의미의 값 | _ANY}
_MODEL_KEYS = {
    "direction_gate_only": True,           # 방향 게이트만 — 유일한 동작
    "drop_probe_from_regression": True,    # 분류용 게이트 출력이 회귀에 안 들어감
    "probe_union_into_scen": False,
    "l0_separate": False,
    "d_probe": _ANY,                       # 분류 헤드 폭 — 헤드가 없으므로 무관
    "scen_head_embed": False,              # 시나리오별 회귀 헤드 투영(R7에서 제거)
    "with_raw_cnn": False,                 # 원시 곡선 CNN 입력(R8에서 제거)
    "soc_ref_to_regression": False,        # q_ref 회귀 입력(R9에서 제거)
    "reg_loss": "mse",                     # HL-Gauss 손실(R9에서 제거)
}
_LOSS_KEYS = {
    "lambda_scen": 0,                      # 분류 CE 가중치
    "lambda_l0_auto": _ANY,                # 분류용 게이트 개수(m)에 의존하던 자동 λ — 무시
    "lambda_l0_schedule": _OneOf(("none", "delayed_warmup")),   # exp_ramp·cyclic은 R9에서 제거
    "lambda_l0_cycle_epochs": _ANY,        # cyclic 전용 — 무시
}
_FALSY = object()  # None·""·False처럼 "안 씀"이면 통과
# p1v2_summary.json 최상위 키
_SUMMARY_KEYS = {
    "kernel_features_pkl": _FALSY,         # 커널 HI 블록(2026-12-04 R2에서 제거)
    "combined_redundancy_json": _FALSY,    # 결합 다중공선성 배제 마스크(R2에서 제거)
    "kernel_l0_scale": _ANY,               # 커널 게이트가 없으면 무관
    "kernel_scope": _ANY,
    "synergy_groups_json": _FALSY,         # 시너지 그룹 게이트(R3에서 제거)
    "interaction_json": _FALSY,            # 상호작용 검정 기반 공유 게이트(R4에서 제거)
    "warmstart_branch_epoch": _FALSY,      # 공유 게이트 웜스타트 후 분기(R7에서 제거)
    "hi_cost_weighted_l0": _FALSY,         # HI 카테고리 비용 가중 L0(R9에서 제거)
    "soh_bin_edges": _FALSY,               # SOH 구간 가중 MSE(R9에서 제거)
    "soh_bin_power": _ANY,
    "reg_loss": "mse",                     # HL-Gauss 손실(R9에서 제거)
    "ckpt_select_rule": "tiebreak",        # legacy 체크포인트 규칙(R9에서 제거)
}


class LegacyRunError(ValueError):
    pass


def _bad(section: dict | None, rules: dict, where: str) -> list[str]:
    out = []
    for k, want in rules.items():
        if not section or k not in section or want is _ANY:
            continue
        if want is _FALSY:
            if section[k]:
                out.append(f"{where}{k}={section[k]!r}(현재 코드는 미사용만 지원)")
        elif isinstance(want, _OneOf):
            if section[k] not in want:
                out.append(f"{where}{k}={section[k]!r}(현재 코드는 {list(want)}만 지원)")
        elif section[k] != want:
            out.append(f"{where}{k}={section[k]!r}(현재 코드는 {want!r}만 지원)")
    return out


def _raise(bad: list[str], what: str) -> None:
    if bad:
        raise LegacyRunError(f"시나리오/분류기/커널/시너지/공유 게이트/웜스타트/제거된 실험 토글 레거시 {what}: " + "; ".join(bad)
                             + " — 이 설정은 현재 코드로 재현할 수 없습니다.")


def check_model_cfg(model_cfg: dict | None) -> None:
    """model 섹션의 옛 키가 noscen 의미와 다르면 LegacyRunError."""
    _raise(_bad(model_cfg, _MODEL_KEYS, "model."), "모델 설정")


def check_config(cfg: dict) -> None:
    """config.yaml 전체(model·loss 섹션) 검사 — 데이터 로딩 전에 부른다."""
    bad = _bad(cfg.get("model"), _MODEL_KEYS, "model.") + _bad(cfg.get("loss"), _LOSS_KEYS, "loss.")
    _raise(bad, "run 설정(config.yaml)")


def check_summary(summary: dict | None) -> None:
    """p1v2_summary.json 검사 — 현재 코드에 없는 산출물(커널 등)을 쓴 run이면 LegacyRunError."""
    _raise(_bad(summary, _SUMMARY_KEYS, ""), "run 기록(p1v2_summary.json)")

