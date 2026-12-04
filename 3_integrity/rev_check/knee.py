"""knee.py — 무릎점 전후 비교 (기준은 결과 전에 확정, 2026-11-18).

knee: SOH를 21사이클 이동 중앙값으로 매끄럽게 하고, 사이클·SOH를 [0, 1]로 정규화한 뒤,
첫 점과 끝 점을 잇는 직선보다 가장 위에 있는 사이클을 무릎점으로 본다. 무릎점 이후 직선 기울기가
이전 기울기의 2배 이상(절대값)일 때만 인정하고, 아니면 '무릎점 없음'.
무릎점이 있는 테스트 셀에서 무릎점 전후로 모델과 q_ref 기준선(hold, 2점 외삽, N = 100/200)의 RMSE를 비교한다.

실행: python 3_integrity/rev_check/knee.py <q_frac_ref 축 폴더(LFP)> <p1v2_runs 폴더>
"""
import glob
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extrap import est_cell  # noqa: E402

warnings.filterwarnings("ignore")
RUN = {"MIT": "1031_0117", "HUST": "1031_0431", "TJU": "1031_0938"}
NS = (100, 200)


def knee_of(cyc, soh):
    s = pd.Series(soh).rolling(21, center=True, min_periods=5).median().to_numpy()
    x = (cyc - cyc[0]) / max(cyc[-1] - cyc[0], 1)
    y = (s - s.min()) / max(s.max() - s.min(), 1e-9)
    chord = y[0] + (y[-1] - y[0]) * x
    k = int(np.nanargmax(y - chord))
    if k < 10 or k > len(cyc) - 10:
        return None
    b1 = np.polyfit(cyc[:k], soh[:k], 1)[0]
    b2 = np.polyfit(cyc[k:], soh[k:], 1)[0]
    return cyc[k] if abs(b2) >= 2 * abs(b1) else None


def main(base, runs):
    rmse = lambda e: float(np.sqrt(np.nanmean(e ** 2))) * 100
    for ds in ["MIT", "HUST", "TJU"]:
        root = base + ("_ncm" if ds == "TJU" else "")
        pr = pd.read_csv(glob.glob(os.path.join(runs, RUN[ds] + "*", "predictions", "test_predictions_hard.csv"))[0])
        pr["dir"] = pr.seg_name.str[:3]
        rows, knees = [], {}
        for cell in pr.cell_id.unique():
            with open(os.path.join(root, "seg", ds, cell + ".pkl"), "rb") as f:
                s = pickle.load(f)
            cy = s.drop_duplicates("cycle").sort_values("cycle")
            soh = cy.capacity_Ah.to_numpy() / cy.capacity_Ah.iloc[0]
            knees[cell] = knee_of(cy.cycle.to_numpy(), soh)
            s["dir"] = s.seg_name.str[:3]
            for d, g in s.groupby("dir"):
                c = g.drop_duplicates("cycle").sort_values("cycle")
                cyc, q = c.cycle.to_numpy(), c.q_ref.to_numpy()
                r = {"cell_id": cell, "dir": d, "cycle": cyc}
                for N in NS:
                    r[f"hold{N}"] = est_cell(cyc, q, N, 0)
                    r[f"ext{N}"] = est_cell(cyc, q, N, 2)
                rows.append(pd.DataFrame(r))
        M = pr.merge(pd.concat(rows), on=["cell_id", "dir", "cycle"], how="left")
        M["knee"] = M.cell_id.map(knees)
        K = M[M.knee.notna()]
        n_k = sum(v is not None for v in knees.values())
        print(f"=== {ds}: test cells with knee {n_k}/{len(knees)}")
        if not len(K):
            continue
        for part, sel in (("pre-knee", K.cycle < K.knee), ("post-knee", K.cycle >= K.knee)):
            P = K[sel]
            line = f"  {part:<10} segs {len(P):>7} | model {rmse(P.soh_pred - P.soh_true):.2f}"
            for N in NS:
                line += (f" | N={N} hold {rmse(P[f'hold{N}'] - P.soh_true):.2f}"
                         f" ext2 {rmse(P[f'ext{N}'] - P.soh_true):.2f}")
            print(line)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
