import pickle, sys, glob, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
seg_base, runs, D, tju_uni = sys.argv[1:5]
def ld(p):
    with open(p, "rb") as f: return pickle.load(f)
def steps(df):
    df = df[df["current_A"].abs() > 1e-3].copy()
    df["ph"] = np.where(df["current_A"] > 0, "chg", "dis")
    out = []
    for (c, ph), g in df.groupby(["cycle", "ph"], sort=False):
        if int(c) == 0 or len(g) < 20: continue
        t = np.sort(g["time_s"].to_numpy(float)); dt = np.clip(np.diff(t, prepend=t[0]), 0, None)
        q = float(np.sum(np.abs(g["current_A"].to_numpy(float)) * dt) / 3600)
        if q < 0.05: continue
        out.append((int(c), ph, dt.sum() / 60, q, float(dt.max()), float(g["capacity_Ah"].iloc[0])))
    return pd.DataFrame(out, columns=["cycle", "dir", "T_min", "q", "dt_max_s", "cap"])

# --- (a) TJU long steps: retained after screening? offset on retained cycles ---
print("=== (a) TJU")
rows = []
for p in sorted(glob.glob(os.path.join(tju_uni, "*.pkl"))):
    cell = os.path.basename(p)[:-4]
    st = steps(ld(p)["cycles"]); st["cell_id"] = cell
    sp = os.path.join(seg_base + "_ncm", "seg", "TJU", cell + ".pkl")
    kept = set(ld(sp)["cycle"].unique()) if os.path.exists(sp) else set()
    st["kept"] = st["cycle"].isin(kept); rows.append(st)
T = pd.concat(rows); T["off"] = 0.005 * T["T_min"] * 60 / 3600 / T["q"] * 100
lg = T[T["T_min"] > 300]
print(f"  steps >300 min: {len(lg)} (kept after screening: {int(lg['kept'].sum())})")
for d in ("chg", "dis"):
    k = T[(T.kept) & (T.dir == d)]
    print(f"  [{d}] retained: offset median {k.off.median():.3f}%, p99 {k.off.quantile(.99):.3f}%, max {k.off.max():.3f}%  (T max {k.T_min.max():.0f} min)")

# --- (b) MIT largest gaps ---
print("=== (b) MIT gaps")
pr = pd.read_csv(glob.glob(os.path.join(runs, "1031_0117*", "predictions", "test_predictions_hard.csv"))[0])
test = set(pr.cell_id)
for p in sorted(glob.glob(os.path.join(seg_base, "seg", "MIT", "*.pkl"))):
    s = ld(p)[["cell_id", "cycle", "seg_name"]]; s["dir"] = s.seg_name.str[:3]
    for d, g in s.groupby("dir"):
        c = np.sort(g.cycle.unique()); gp = np.diff(c)
        if len(gp) and gp.max() >= 20:
            i = int(np.argmax(gp)); cell = s.cell_id.iloc[0]
            msg = f"  {cell} [{d}] gap {gp.max()} (cycle {c[i]} -> {c[i+1]}, of {c[-1]}) test={cell in test}"
            if cell in test:
                q = pr[(pr.cell_id == cell) & (pr.seg_name.str[:3] == d)]
                after = q[(q.cycle > c[i]) & (q.cycle <= c[i+1] + 20)]
                msg += f" | model RMSE cell {np.sqrt(np.mean((q.soh_pred-q.soh_true)**2))*100:.2f}%, 20 cycles after gap {np.sqrt(np.mean((after.soh_pred-after.soh_true)**2))*100:.2f}%"
            print(msg)

# --- (c) MIT ratio cause: unified vs clean integral, sample cells ---
print("=== (c) MIT q/capacity")
for cell in ["b1c0", "b2c10", "b3c10"]:
    for tag, root in [("unified", os.path.join(D, "_1_data_unified", "MIT")), ("clean", os.path.join(D, "_2_data_clean", "MIT"))]:
        p = os.path.join(root, cell + ".pkl")
        if not os.path.exists(p): print(f"  {cell} {tag}: missing"); continue
        st = steps(ld(p)["cycles"])
        for d in ("chg", "dis"):
            k = st[st.dir == d]
            print(f"  {cell} {tag:7s} [{d}] q/cap median {(k.q/k.cap).median():.4f}, dt_max median {k.dt_max_s.median():.1f}s p99 {k.dt_max_s.quantile(.99):.1f}s, n_cyc {len(k)}")
