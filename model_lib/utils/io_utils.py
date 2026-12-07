"""run의 설정(config.yaml)을 저장하고 읽는다."""

from __future__ import annotations
import pathlib
from typing import Any, Dict
import yaml


def load_config(config_path: str | pathlib.Path) -> Dict[str, Any]:
    """train.py가 save_config()로 저장한 그 run의 config.yaml을 읽는다.

    평가 쪽에서 학습 때의 설정을 되살릴 때 쓴다. 학습 설정 자체는 parameters.py의
    P1_MODEL_CONFIG에서 나온다.
    """
    config_path = pathlib.Path(config_path)
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_config(config: Dict[str, Any], save_path: pathlib.Path) -> None:
    """설정 dict를 yaml로 저장한다. 상위 폴더가 없으면 만든다."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)


