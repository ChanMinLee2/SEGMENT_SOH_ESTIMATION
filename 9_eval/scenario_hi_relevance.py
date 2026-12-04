"""
9_eval/scenario_hi_relevance.py — B1: 데이터는 시나리오마다 다른 HI를 원하는가(2026-12-02).

학습 없이 데이터만 본다. 기준 run(K0, 커널 끔)의 config로 학습과 같은 로더·같은 셀 분할을
재현하고, train 셀마다 시나리오별로 각 HI와 사이클 용량의 Spearman ρ를 구한다(셀 안에서
용량은 SOH와 단조라 ρ가 같다). 셀 평균 ρ의 절댓값 |ρ̄|을 그 (시나리오, HI)의 관련도로 쓴다.

지표(같은 방향 세 시나리오끼리, 세 쌍 평균):
  rel_rank_rho   관련도 순위 상관 — 1이면 세 시나리오가 같은 HI를 같은 순서로 원함
  topk_jac       관련도 상위 k개 HI 집합의 Jaccard (k=10, 20)
  specific_hi    방향 안에서 관련도 차이(max−min)가 큰 HI 목록(≥ 0.3)
  sign_flip      방향 안에서 셀 평균 ρ의 부호가 바뀌는 HI(둘 다 |ρ̄| ≥ 0.2)
게이트 쪽 같은 지표(A3)와 나란히 비교하도록 rank_rho 정의를 맞췄다(공유 HI 포함/제외 둘 다).

출력: model_lib/results/p1v2_runs/_struct_1201/scen_b1.json
"""

from __future__ import annotations

import json
import os
import sys
from itertools import combinations

# 기준 run들은 모두 exclude_stat_leak·exclude_dqdv_leak=True(N_HI=63)로 학습됨 — hi_schema가
# import 시점에 env를 읽으므로 그 전에 맞춘다(안 맞추면 66개로 계산돼 게이트 인덱스와 어긋남).
os.environ.setdefault("SOH_EXCLUDE_STAT_LEAK", "1")
os.environ.setdefault("SOH_EXCLUDE_DQDV_LEAK", "1")
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model_lib"))
RUNS = ROOT / "model_lib" / "results" / "p1v2_runs"
OUT = RUNS / "_struct_1201" / "scen_b1.json"
K0 = {"MIT": "1125_2237", "HUST": "1126_0026", "TJU": "1126_0246"}


def _rank_rho(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = ~(np.isnan(a) | np.isnan(b))  # 한 시나리오에서 전부 NaN인 HI는 비교에서 뺀다
    ra, rb = pd.Series(a[m]).rank().values, pd.Series(b[m]).rank().values
    return float(np.corrcoef(ra, rb)[0, 1])


def per_dataset(ds: str, run: str) -> dict:
    from datasets.segment_dataset import _load_raw_dataframe, _split_same_pool
    from utils.hi_schema import get_hi_cols_for_seg, spec_from_qfrac

    d = next(RUNS.glob(run + "_*"))
    c = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
    assert c["data"].get("exclude_stat_leak") and c["data"].get("exclude_dqdv_leak"), "env와 run 설정 불일치"
    spec = spec_from_qfrac()
    df = _load_raw_dataframe(c["data"], spec)
    train, _, _ = _split_same_pool(df, c["data"], c["data"]["train_ratio"], c["data"]["val_ratio"], c["data"]["split_seed"])
    names = spec.scenario_names
    base = [n[: -len(names[0]) - 1] for n in get_hi_cols_for_seg(names[0])]
    hi = [f"hi_{i:02d}" for i in range(len(base))]
    cells = sorted(train["cell_id"].unique())
    # (cell, scen)별 Spearman: 순위 변환 후 피어슨
    R = {s: [] for s in range(len(names))}
    for (cid, s), g in train.groupby(["cell_id", "scen_idx"], sort=False):
        if len(g) < 10:
            continue
        rk = g[hi + ["capacity_Ah"]].rank()
        y = rk["capacity_Ah"].values
        X = rk[hi].values
        ok = ~np.isnan(X)
        rho = np.full(len(hi), np.nan)
        for j in range(len(hi)):
            m = ok[:, j]
            if m.sum() >= 10 and np.nanstd(X[m, j]) > 0 and np.std(y[m]) > 0:
                rho[j] = np.corrcoef(X[m, j], y[m])[0, 1]
        R[int(s)].append(rho)
    mean = np.vstack([np.nanmean(np.vstack(R[s]), axis=0) for s in range(len(names))])  # (S, HI)
    rel_raw = np.abs(mean)
    rel = np.nan_to_num(rel_raw, nan=0.0)  # 상위 k·차이 계산용(값이 없는 HI는 관련도 0)
    charge = [i for i, n in enumerate(names) if n.startswith("chg")]
    dis = [i for i, n in enumerate(names) if not n.startswith("chg")]

    # 게이트 쪽 공유 HI(체크포인트) — specific만 비교한 값도 함께
    import torch
    sd = torch.load(d / "checkpoints" / "best_by_saturation.pt", map_location="cpu")["model_state"]
    spec_idx = sd["_specific_idx"].tolist() if "_specific_idx" in sd else list(range(len(hi)))

    out_dir = {}
    for tag, grp in (("chg", charge), ("dis", dis)):
        rr, rr_sp, j10, j20 = [], [], [], []
        for a, b in combinations(grp, 2):
            rr.append(_rank_rho(rel_raw[a], rel_raw[b]))
            rr_sp.append(_rank_rho(rel_raw[a][spec_idx], rel_raw[b][spec_idx]))
            for k, acc in ((10, j10), (20, j20)):
                A = set(np.argsort(-rel[a])[:k]); B = set(np.argsort(-rel[b])[:k])
                acc.append(len(A & B) / len(A | B))
        spread = rel[grp].max(0) - rel[grp].min(0)
        specific = [{"hi": base[i], "rel": [round(float(rel[s, i]), 3) for s in grp], "spread": round(float(spread[i]), 3)}
                    for i in np.argsort(-spread) if spread[i] >= 0.3]
        flips = [base[i] for i in range(len(hi))
                 if (mean[grp, i] >= 0.2).any() and (mean[grp, i] <= -0.2).any()]
        out_dir[tag] = {"scen": [names[s] for s in grp], "rel_rank_rho": float(np.mean(rr)),
                        "rel_rank_rho_specific": float(np.mean(rr_sp)),
                        "top10_jac": float(np.mean(j10)), "top20_jac": float(np.mean(j20)),
                        "spread_median": float(np.median(spread)), "n_spread_ge_0.3": int((spread >= 0.3).sum()),
                        "specific_hi": specific, "sign_flip": flips}
        print(f"  {ds} {tag}: 관련도 순위상관 {np.mean(rr):.2f} (specific {np.mean(rr_sp):.2f}), "
              f"top10 J {np.mean(j10):.2f}, top20 J {np.mean(j20):.2f}, 차이≥0.3 HI {int((spread >= 0.3).sum())}개, 부호 반전 {len(flips)}개")
    assert len(base) == len(spec_idx) + (len(sd["_shared_idx"]) if "_shared_idx" in sd else 0), "HI 개수 불일치"
    return {"run": run, "n_train_cells": len(cells), "scen": names, "hi": base,
            "mean_rho": [[None if np.isnan(v) else round(float(v), 3) for v in row] for row in mean], "dir": out_dir}


def main() -> None:
    res = {}
    for ds, run in K0.items():
        print(f"[B1] {ds} ({run}) 로드 중…")
        res[ds] = per_dataset(ds, run)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
