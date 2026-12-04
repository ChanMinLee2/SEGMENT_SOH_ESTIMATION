import pickle, sys, glob, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
base = sys.argv[1]
sets = [("MIT", base), ("HUST", base), ("TJU", base + "_ncm")]
cols = ["cell_id", "cycle", "capacity_Ah", "seg_name", "q_ref"]
for ds, root in sets:
    files = sorted(glob.glob(os.path.join(root, "seg", ds, "*.pkl")))
    gaps = {"chg": [], "dis": []}; ratio = {"chg": [], "dis": []}; first_ratio = {"chg": [], "dis": []}
    for p in files:
        with open(p, "rb") as f: df = pickle.load(f)
        df = df[cols].drop_duplicates(["cycle", "seg_name"])
        df["dir"] = df["seg_name"].str[:3]
        for d in ("chg", "dis"):
            g = df[df["dir"] == d].drop_duplicates("cycle").sort_values("cycle")
            if len(g) < 2: continue
            c = g["cycle"].to_numpy()
            gaps[d].append(np.diff(c))
            ratio[d].append((g["q_ref"] / g["capacity_Ah"]).to_numpy())
            first_ratio[d].append(float(g["q_ref"].iloc[0] / g["capacity_Ah"].iloc[0]))
    print(f"=== {ds}: {len(files)} cells")
    for d in ("chg", "dis"):
        if not gaps[d]: continue
        G = np.concatenate(gaps[d]); Rt = np.concatenate(ratio[d])
        print(f"  [{d}] gap: median {np.median(G):.0f}, p99 {np.percentile(G,99):.0f}, max {G.max()}, "
              f"share>1 {np.mean(G>1)*100:.2f}%, share>5 {np.mean(G>5)*100:.3f}%")
        print(f"  [{d}] q_ref/capacity: median {np.median(Rt):.4f}, p1 {np.percentile(Rt,1):.4f}, p99 {np.percentile(Rt,99):.4f}, "
              f"first-cycle median {np.median(first_ratio[d]):.4f}")
