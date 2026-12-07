"""옛 run 설정과의 호환 규칙. 옛 키 이름을 아는 유일한 모듈이다.

옛 run의 config.yaml과 p1v2_summary.json에는 지금 코드에 없는 기능의 키가 남아 있다
(시나리오 분류기, 커널 HI, 시너지·공유 게이트, 꺼 둔 실험 토글 등). 아래 표는 키마다
"지금 코드의 동작과 같은 값"을 적는다. 그 값이면 조용히 지나가고, 다른 값이면 그 run은
지금 코드로 재현할 수 없으므로 LegacyRunError로 멈춘다. 표에 없는 키는 검사하지 않는다.

검사 함수:
  check_model_cfg : model 섹션. GatedSOHModel 생성자가 부른다.
  check_config    : config.yaml의 model·loss 섹션.
  check_summary   : p1v2_summary.json 최상위 키.
"""

from __future__ import annotations

_ANY = object()   # 값이 무엇이든 통과. 지금 동작에 영향이 없는 키다


class _OneOf(tuple):
    """값이 이 중 하나면 통과."""


# 섹션별 규칙. {키: 지금 코드의 동작과 같은 값 | _ANY | _FALSY | _OneOf}
# 오른쪽 주석은 그 키가 가리키는 옛 기능이다. 모두 지금 코드에 없다.
_MODEL_KEYS = {
    "direction_gate_only": True,           # 방향 게이트만 쓴다. 지금의 유일한 동작이다
    "drop_probe_from_regression": True,    # 분류용 게이트 출력을 회귀에 넣지 않는다
    "probe_union_into_scen": False,
    "l0_separate": False,
    "d_probe": _ANY,                       # 분류 헤드 폭
    "scen_head_embed": False,              # 시나리오별 회귀기 투영
    "with_raw_cnn": False,                 # 원시 곡선 CNN 입력
    "soc_ref_to_regression": False,        # q_ref 회귀 입력
    "reg_loss": "mse",                     # HL-Gauss 손실
}
_LOSS_KEYS = {
    "lambda_scen": 0,                      # 분류 CE 가중치
    "lambda_l0_auto": _ANY,                # 분류용 게이트 개수에 따라 λ를 자동으로 정하던 옵션
    "lambda_l0_schedule": _OneOf(("none", "delayed_warmup")),   # exp_ramp·cyclic 일정은 없다
    "lambda_l0_cycle_epochs": _ANY,        # cyclic 일정 전용 값
}
_FALSY = object()  # None, "", False처럼 "안 씀"을 뜻하는 값이면 통과
# p1v2_summary.json 최상위 키
_SUMMARY_KEYS = {
    "kernel_features_pkl": _FALSY,         # 커널 HI 블록
    "combined_redundancy_json": _FALSY,    # 결합 다중공선성 배제 마스크
    "kernel_l0_scale": _ANY,               # 커널 게이트 전용 값
    "kernel_scope": _ANY,
    "synergy_groups_json": _FALSY,         # 시너지 그룹 게이트
    "interaction_json": _FALSY,            # 상호작용 검정 기반 공유 게이트
    "warmstart_branch_epoch": _FALSY,      # 공유 게이트로 웜스타트한 뒤 분기
    "hi_cost_weighted_l0": _FALSY,         # HI 카테고리 비용 가중 L0
    "soh_bin_edges": _FALSY,               # SOH 구간 가중 MSE
    "soh_bin_power": _ANY,
    "reg_loss": "mse",                     # HL-Gauss 손실
    "ckpt_select_rule": "tiebreak",        # tiebreak가 아닌 옛 체크포인트 선택 규칙은 없다
}


class LegacyRunError(ValueError):
    """옛 run의 설정이 지금 코드로 재현할 수 없는 값일 때 낸다."""
    pass


def _bad(section: dict | None, rules: dict, where: str) -> list[str]:
    """section에서 rules를 어긴 키를 찾아 설명 문자열 목록으로 돌려준다.

    section에 없는 키와 _ANY 규칙은 건너뛴다. where는 메시지에 붙일 섹션 접두사다.
    """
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
    """bad가 비어 있지 않으면 그 내용을 담아 LegacyRunError를 낸다."""
    if bad:
        raise LegacyRunError(f"시나리오/분류기/커널/시너지/공유 게이트/웜스타트/제거된 실험 토글 레거시 {what}: " + "; ".join(bad)
                             + " — 이 설정은 현재 코드로 재현할 수 없습니다.")


def check_model_cfg(model_cfg: dict | None) -> None:
    """model 섹션의 옛 키가 지금 코드의 동작과 다른 값이면 LegacyRunError를 낸다."""
    _raise(_bad(model_cfg, _MODEL_KEYS, "model."), "모델 설정")


def check_config(cfg: dict) -> None:
    """config.yaml의 model·loss 섹션을 검사한다. 데이터를 읽기 전에 부른다."""
    bad = _bad(cfg.get("model"), _MODEL_KEYS, "model.") + _bad(cfg.get("loss"), _LOSS_KEYS, "loss.")
    _raise(bad, "run 설정(config.yaml)")


def check_summary(summary: dict | None) -> None:
    """p1v2_summary.json을 검사한다. 지금 코드에 없는 기능을 쓴 run이면 LegacyRunError를 낸다."""
    _raise(_bad(summary, _SUMMARY_KEYS, ""), "run 기록(p1v2_summary.json)")

