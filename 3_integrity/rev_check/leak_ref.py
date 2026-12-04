import pickle, sys, glob, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
base = sys.argv[1]
for ds, root in [("MIT", base), ("HUST", base), ("TJU", base + "_ncm")]:
    res = {"chg": [], "dis": []}
    for p in sorted(glob.glob(os.path.join(root, "seg", ds, "*.pkl"))):
        with open(p, "rb") as f: df = pickle.load(f)
        df = df[["cycle", "capacity_Ah", "seg_name", "q_ref"]].copy()
        df["dir"] = df["seg_name"].str[:3]
        cyc = df.drop_duplicates("cycle").sort_values("cycle")
        q0 = float(cyc["capacity_Ah"].iloc[0])
        for d in ("chg", "dis"):
            g = df[df["dir"] == d].drop_duplicates("cycle").sort_values("cycle")
            if len(g) < 3: continue
            soh = g["capacity_Ah"].to_numpy() / q0
            est = g["q_ref"].to_numpy() / float(g["q_ref"].iloc[0])
            res[d].append(est - soh)
    print(f"=== {ds}")
    for d, e in res.items():
        e = np.concatenate(e) * 100
        print(f"  [{d}] SOH_hat = q_ref/q_ref(first): RMSE {np.sqrt(np.mean(e**2)):.2f} %p, MAE {np.mean(np.abs(e)):.2f} %p")
