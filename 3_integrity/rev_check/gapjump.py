import pickle, sys, glob, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
roots = {"MIT": sys.argv[1], "HUST": sys.argv[2], "TJU": sys.argv[3]}
runs = sys.argv[4]
RUN = {"MIT": "1031_0117", "HUST": "1031_0431", "TJU": "1031_0938"}
for ds, root in roots.items():
    test = set(pd.read_csv(glob.glob(os.path.join(runs, RUN[ds] + "*", "predictions", "test_predictions_hard.csv"))[0], usecols=["cell_id"]).cell_id)
    rec = []
    for p in sorted(glob.glob(os.path.join(root, "*.pkl"))):
        with open(p, "rb") as f: o = pickle.load(f)
        df = o["cycles"]; cell = os.path.basename(p)[:-4]
        cur = df["current_A"].to_numpy(float)
        ph = np.where(cur > 0.01, "chg", np.where(cur < -0.01, "dis", "rest"))
        df = df.assign(ph=ph)
        for (c, d), g in df[df.ph != "rest"].groupby(["cycle", "ph"], sort=False):
            if int(c) == 0 or len(g) < 20: continue
            g = g.sort_values("time_s"); t = g.time_s.to_numpy(float)
            dt = np.clip(np.diff(t, prepend=t[0]), 0, None)
            if d == "chg" and "chg_gap_seg" in g:          # same correction as logics._prepare_charge_arrays
                m = g.chg_gap_seg.to_numpy(bool)
                if m.any(): dt = np.where(m, np.median(dt[dt > 0]), dt)
            dq = np.abs(g.current_A.to_numpy(float)) * dt / 3600
            q = dq.sum()
            if q < 0.05: continue
            j = int(np.argmax(dq)); typ = np.median(dq[dq > 0])
            jump = (dq[j] - typ) / q                         # excess charge added in one sample
            rec.append((cell, d, jump * 100, dq[:j].sum() / q, dt[j], cell in test))
    R = pd.DataFrame(rec, columns=["cell", "dir", "jump_pct", "pos", "dt", "test"])
    print(f"=== {ds}")
    for d in ("chg", "dis"):
        r = R[R.dir == d]
        for th in (0.5, 2, 5):
            s = r[r.jump_pct > th]
            print(f"  [{d}] jump > {th}% of step charge: {len(s)}/{len(r)} cycles ({len(s)/len(r)*100:.2f}%), cells {s.cell.nunique()} (test cells {s[s.test].cell.nunique()})")
        big = r[r.jump_pct > 2]
        if len(big):
            print(f"        jump>2%: median {big.jump_pct.median():.1f}%, max {big.jump_pct.max():.1f}%, position (charge fraction) median {big.pos.median():.2f}, dt median {big.dt.median():.0f}s")
            print(f"        cells: " + ", ".join(f"{c}({n})" for c, n in big.cell.value_counts().head(8).items()))
