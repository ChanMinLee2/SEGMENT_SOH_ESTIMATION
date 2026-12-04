"""extrap.py — q_ref 기준선: 재보정 주기 N마다 기준 용량을 고정(hold)하거나 최근 m개 재보정 값으로 직선 외삽.

SOH 추정값 = 기준 용량 / 첫 사이클 기준 용량. 재보정은 가용 사이클 순번 0, N, 2N, ...;
재보정 순번 c의 값은 그 다음 사이클(c+1)에 기록된 노이즈 낀 q_ref(= Q_c(1+ε))를 쓴다.
테스트 셀(1031 run의 test_predictions_hard.csv)의 세그먼트 단위 RMSE를 모델과 비교한다.

실행: python 3_integrity/rev_check/extrap.py <q_frac_ref 축 폴더(LFP)> <p1v2_runs 폴더>
"""
import glob
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
RUN = {"MIT": "1031_0117", "HUST": "1031_0431", "TJU": "1031_0938"}
NS = [50, 100, 200]


def est_cell(cyc, q, N, m):
    """cyc, q: 한 셀·한 방향의 가용 사이클 번호와 q_ref(순서대로). m=0이면 유지, m>=2면 최근 m점 외삽."""
    n = len(q); out = np.empty(n)
    out[0] = 1.0
    for i in range(1, n):
        cal = np.arange(0, i, N)                 # 사이클 i 이전의 재보정 순번
        src = np.minimum(cal + 1, n - 1); src[0] = 0 if len(cal) else 0
        y = q[src] / q[0]; x = cyc[cal].astype(float)
        if m == 0 or len(cal) < 2:
            out[i] = y[-1]
        else:
            xs, ys = x[-m:], y[-m:]
            b = np.polyfit(xs, ys, 1)
            out[i] = np.polyval(b, cyc[i])
    return out


def main(base, runs):
    for ds in ["MIT", "HUST", "TJU"]:
        root = base + ("_ncm" if ds == "TJU" else "")
        pr = pd.read_csv(glob.glob(os.path.join(runs, RUN[ds] + "*", "predictions", "test_predictions_hard.csv"))[0])
        pr["dir"] = pr.seg_name.str[:3]
        rows = []
        for cell in pr.cell_id.unique():
            with open(os.path.join(root, "seg", ds, cell + ".pkl"), "rb") as f:
                s = pickle.load(f)
            s["dir"] = s.seg_name.str[:3]
            for d, g in s.groupby("dir"):
                c = g.drop_duplicates("cycle").sort_values("cycle")
                cyc, q = c.cycle.to_numpy(), c.q_ref.to_numpy()
                r = {"cell_id": cell, "dir": d, "cycle": cyc}
                for N in NS:
                    for m in (0, 2, 3):
                        r[f"{N}_{m}"] = est_cell(cyc, q, N, m)
                rows.append(pd.DataFrame(r))
        E = pd.concat(rows); M = pr.merge(E, on=["cell_id", "dir", "cycle"], how="left")
        rm = np.sqrt(np.mean((M.soh_pred - M.soh_true) ** 2)) * 100
        line = f"{ds}: model {rm:.2f}"
        for N in NS:
            line += f" | N={N}: hold " + " / ".join(
                f"{np.sqrt(np.nanmean((M[f'{N}_{m}'] - M.soh_true) ** 2)) * 100:.2f}" for m in (0, 2, 3))
        print(line + "   (hold / extrap-2 / extrap-3)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
