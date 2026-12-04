import pickle, sys, glob, os, warnings
import numpy as np, pandas as pd
from scipy.stats import rankdata
warnings.filterwarnings("ignore")
base, runs = sys.argv[1], sys.argv[2]
RUN = {"MIT": "1031_0117", "HUST": "1031_0431", "TJU": "1031_0938"}
META = ['dataset','cell_id','cycle','capacity_Ah','segment_id','seg_name','scen','zone','q_frac_lo','q_frac_hi','q_ref']
EXCL = {"stat_q_abs", "stat_energy_seg", "diff_dqdv_area"}
NS = [1, 50, 100, 200]

def load(ds):
    root = base + ("_ncm" if ds == "TJU" else "")
    out = []
    for p in sorted(glob.glob(os.path.join(root, "seg", ds, "*.pkl"))):
        with open(p, "rb") as f: out.append(pickle.load(f))
    return pd.concat(out, ignore_index=True)

def stale_est(df):
    """per cell & direction: reference recalibrated every N retained cycles."""
    rows = []
    for (cell, d), g in df.groupby(["cell_id", "dir"]):
        c = g.drop_duplicates("cycle").sort_values("cycle")[["cycle", "q_ref", "capacity_Ah"]].reset_index(drop=True)
        q = c["q_ref"].to_numpy(); n = len(c)
        rec = {"cell_id": cell, "dir": d, "cycle": c["cycle"].to_numpy()}
        for N in NS:
            idx = np.arange(n)
            # cycle at index i uses reference of the last calibration at index cal = floor((i-1)/N)*N;
            # its noisy reference is the q_ref recorded right after that calibration (index cal+1)
            cal = np.where(idx == 0, 0, ((idx - 1) // N) * N)
            src = np.minimum(cal + 1, n - 1); src[0] = 0
            rec[f"est_{N}"] = q[src] / q[0]
        rows.append(pd.DataFrame(rec))
    return pd.concat(rows, ignore_index=True)

def eps_hat(df):
    out = []
    for (cell, d), g in df.groupby(["cell_id", "dir"]):
        c = g.drop_duplicates("cycle").sort_values("cycle")
        cap_prev = c["capacity_Ah"].shift(1).fillna(c["capacity_Ah"])
        r = c["q_ref"] / cap_prev
        out.append(pd.DataFrame({"cell_id": cell, "dir": d, "cycle": c["cycle"], "eps": r / r.median() - 1}))
    return pd.concat(out, ignore_index=True)

def resid(y, X):
    X1 = np.column_stack([np.ones(len(y)), X]); b = np.linalg.lstsq(X1, y, rcond=None)[0]
    return y - X1 @ b

for ds in ["MIT", "HUST", "TJU"]:
    df = load(ds); df["dir"] = df["seg_name"].str[:3]
    q0 = df.groupby("cell_id")["capacity_Ah"].transform(lambda s: s.iloc[0])  # files sorted by cycle per cell
    first = df.sort_values("cycle").groupby("cell_id")["capacity_Ah"].first()
    df["Q0"] = df["cell_id"].map(first); df["soh"] = df["capacity_Ah"] / df["Q0"]
    # ---- 1) stale baseline on test segments ----
    rd = glob.glob(os.path.join(runs, RUN[ds] + "*"))[0]
    pr = pd.read_csv(os.path.join(rd, "predictions", "test_predictions_hard.csv"))
    pr["dir"] = pr["seg_name"].str[:3]
    est = stale_est(df)
    m = pr.merge(est, on=["cell_id", "dir", "cycle"], how="left")
    m["soh_lab"] = m["soh_true"]
    line = f"{ds}: test cells {pr.cell_id.nunique()}, segs {len(pr)} | model hard RMSE {np.sqrt(np.mean((pr.soh_pred-pr.soh_true)**2))*100:.2f}%"
    for N in NS:
        e = (m[f"est_{N}"] - m["soh_lab"]) * 100
        line += f" | N={N}: {np.sqrt(np.nanmean(e**2)):.2f}"
    print(line)
    for d in ("chg", "dis"):
        mm = m[m.dir == d]; s = f"   [{d}] model {np.sqrt(np.mean((mm.soh_pred-mm.soh_true)**2))*100:.2f}"
        for N in NS: s += f" | N={N}: {np.sqrt(np.nanmean(((mm[f'est_{N}']-mm.soh_lab)*100)**2)):.2f}"
        print(s)
    # ---- 2) partial correlation HI vs eps | SOH, Q0 (rank), per scenario ----
    E = eps_hat(df); d2 = df.merge(E, on=["cell_id", "dir", "cycle"], how="left")
    his = [c for c in df.columns if c not in META + ["dir", "Q0", "soh"]]
    res = {}
    for sc, g in d2.groupby("seg_name"):
        g = g.dropna(subset=["eps"])
        X = np.column_stack([rankdata(g["soh"]), rankdata(g["Q0"])])
        ee = resid(rankdata(g["eps"]), X)
        for h in his:
            v = g[h].to_numpy(float); ok = np.isfinite(v)
            if ok.sum() < 200 or np.nanstd(v) == 0: continue
            hh = resid(rankdata(v[ok]), X[ok]); e2 = ee[ok]
            r = np.corrcoef(hh, e2)[0, 1]
            res.setdefault(h, []).append(abs(r))
    tab = pd.Series({h: np.median(v) for h, v in res.items()}).sort_values(ascending=False)
    tab.to_csv(f"pcorr_{ds}.csv")
    print(f"   partial |r| median over scenarios: controls " +
          ", ".join(f"{h}={tab.get(h, np.nan):.2f}" for h in sorted(EXCL)))
    t63 = tab[[h for h in tab.index if h not in EXCL]]
    print(f"   63 HIs: max {t63.max():.2f} ({t63.idxmax()}), >=0.3: {list(t63[t63>=0.3].index)}, top5: " +
          ", ".join(f"{h}={v:.2f}" for h, v in t63.head(5).items()))
