"""numpy 2.x로 저장한 pkl을 numpy 1.x에서 읽기 위한 호환 shim.

numpy 2.0은 내부 모듈 `numpy.core`를 `numpy._core`로 옮겼다. 그래서 numpy 2.x 환경에서 만든
pkl은 numpy 1.x에서 그대로는 읽히지 않는다. 이 모듈은 numpy.core.*를 numpy._core.* 이름으로도
등록해 읽히게 한다. numpy 2.x 환경에서는 아무 일도 하지 않는다.

임포트하면 바로 적용된다. numpy 배열이 든 pkl을 pickle.load()하기 전에 임포트한다.
"""

from __future__ import annotations
import sys
import types
import numpy as np


def install_numpy2_shim() -> None:
    """numpy.core.* 모듈을 numpy._core.* 이름으로도 sys.modules에 등록한다."""
    if hasattr(np, "_core"):
        return  # numpy 2.x에는 numpy._core가 이미 있다

    import numpy.core as _nc
    import importlib
    import pkgutil

    # numpy.core의 내용을 그대로 담은 가짜 numpy._core 모듈을 만든다
    fake = types.ModuleType("numpy._core")
    fake.__dict__.update(_nc.__dict__)
    sys.modules.setdefault("numpy._core", fake)

    # 하위 모듈도 같은 식으로 등록한다. 임포트에 실패한 하위 모듈은 건너뛴다.
    for info in pkgutil.iter_modules(_nc.__path__, prefix="numpy.core."):
        new_name = info.name.replace("numpy.core.", "numpy._core.")
        if new_name not in sys.modules:
            try:
                mod = importlib.import_module(info.name)
                sys.modules[new_name] = mod
            except Exception:
                pass


# 임포트하면 바로 적용한다
install_numpy2_shim()
