import pickle, sys, glob, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
OFF_A = 0.005
for ds, root in [("MIT", sys.argv[1]), ("HUST", sys.argv[2]), ("TJU", sys.argv[3])]:
    files = sorted(glob.glob(os.path.join(root, "*.pkl")))
    out = {"charge": [], "discharge": []}
    for p in files:
        with open(p, "rb") as f: o = pickle.load(f)
        df = o["cycles"] if isinstance(o, dict) else o
        ccol = "cycle"
        df = df[df["current_A"].abs() > 1e-3].copy()
        df["phase"] = np.where(df["current_A"] > 0, "charge", "discharge")
        for (cyc, ph), g in df.groupby([ccol, "phase"], sort=False):
            if int(cyc) == 0 or len(g) < 20: continue
            t = g["time_s"].to_numpy(float); t = np.sort(t)
            dt = np.clip(np.diff(t, prepend=t[0]), 0, None)
            q = float(np.sum(np.abs(g["current_A"].to_numpy(float)) * dt) / 3600.0)
            if q < 0.05: continue
            T = float(dt.sum())
            out[ph].append((T, q, OFF_A * T / 3600.0 / q))
    print(f"=== {ds}: {len(files)} files")
    for ph, rows in out.items():
        if not rows: continue
        a = np.array(rows)
        T, q, fr = a[:, 0] / 60.0, a[:, 1], a[:, 2] * 100
        print(f"  [{ph}] T_step min: median {np.median(T):.1f}, p99 {np.percentile(T,99):.1f}, max {T.max():.1f} | "
              f"Q median {np.median(q):.3f} Ah | offset 5mA: median {np.median(fr):.3f}%, p99 {np.percentile(fr,99):.3f}%, max {fr.max():.3f}%")
