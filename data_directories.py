"""중간 산출물(pkl)을 저장하는 폴더의 위치.

대용량 산출물은 코드와 다른 드라이브에 둔다. 경로를 정하는 곳은 이 파일 하나이므로,
드라이브를 옮길 때는 `_D_ROOT`만 고치면 된다.

사용:
    from data_directories import DATA_4_HI_ROOT
"""

from __future__ import annotations

from pathlib import Path

_D_ROOT = Path(r"D:\chanminLee\LFP_SOH_prediction_v2")

# 드라이브 루트. 원본·변환 데이터가 저장소 폴더에 없을 때 여기서 찾는다
# (예: 2_preprocess/preprocess.py의 _1_data_unified).
EXTERNAL_DATA_ROOT = _D_ROOT

# 전처리 결과(clean/)와 Step 4 추출 결과(세그멘터별 cycle/, seg/)가 들어간다.
DATA_4_HI_ROOT = _D_ROOT / "_4_data_hi"

# Step 4의 pkl 캐시(hi_features*.pkl 등)가 들어간다. 코드는 저장소의 4_hi_analysis/에 있다.
PKL_CACHE_ROOT = _D_ROOT / "4_hi_analysis"
