import pickle, sys, glob, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
uni, seg, runs = sys.argv[1:4]
test = set(pd.read_csv(glob.glob(os.path.join(runs, "1031_0938*", "predictions", "test_predictions_hard.csv"))[0], usecols=["cell_id"]).cell_id)
for p in sorted(glob.glob(os.path.join(uni, "*.pkl"))):
    cell = os.path.basename(p)[:-4]
    with open(p, "rb") as f: df = pickle.load(f)["cycles"]
    cur = df.current_A.to_numpy(float); df = df.assign(ph=np.where(cur > 0.01, "chg", np.where(cur < -0.01, "dis", "rest")))
    sp = os.path.join(seg, cell + ".pkl")
    S = pickle.load(open(sp, "rb")) if os.path.exists(sp) else None
    for (c, d), g in df[df.ph != "rest"].groupby(["cycle", "ph"], sort=False):
        if int(c) == 0 or len(g) < 20: continue
        g = g.sort_values("time_s"); t = g.time_s.to_numpy(float); dt = np.clip(np.diff(t, prepend=t[0]), 0, None)
        dq = np.abs(g.current_A.to_numpy(float)) * dt / 3600; q = dq.sum()
        if q < 0.05: continue
        j = int(np.argmax(dq)); jump = (dq[j] - np.median(dq[dq > 0])) / q
        if jump > 0.05:
            kept = S is not None and ((S.cycle == c) & (S.seg_name.str[:3] == d)).any()
            nxt = S is not None and ((S.cycle > c) & (S.seg_name.str[:3] == d)).any()
            print(f"{cell} cyc {c} [{d}] jump {jump*100:.0f}% dt {dt[j]/3600:.1f} h | segments kept: {kept} | test cell: {cell in test} | later cycles use it as reference: {kept and nxt}")
