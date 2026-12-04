"""fade_advantage.py — 재보정 간격 동안의 SOH 감소량(ΔSOH per N)과 기준선 대비 모델 우위 (2026-11-18).

기준(결과 전에 확정)
  점 단위 : 테스트 셀 × 재보정 구간. 구간 j = 가용 사이클 순번 [jN+1, (j+1)N] (재보정 j의 값을 쓰는 사이클).
  x       : 구간 동안의 SOH 감소량 = SOH(순번 jN) − SOH(구간 마지막 순번), %p (라벨 SOH, 방전 용량 기준).
  y       : 같은 구간 세그먼트(충전+방전)의 기준선 RMSE − 모델 RMSE, %p (양수 = 모델 우위).
  기준선  : hold(재보정 값 유지), ext2(최근 2개 재보정 값 직선 외삽). N ∈ {100, 200}.
  판정    : 전체·데이터셋별 Spearman ρ, 세 데이터셋의 부호가 같은지.
  무릎점  : knee.py와 같은 검출 기준. 강도 = 무릎점 이후 직선 기울기 / 이전 기울기.
  구간 세그먼트가 200개 미만이면 제외.

출력: 표준출력 표, fade_advantage.png, fade_advantage_points.csv, knee_strength.csv (출력 폴더 = 인자 3)
실행: python 3_integrity/rev_check/fade_advantage.py <q_frac_ref 축 폴더(LFP)> <p1v2_runs 폴더> <출력 폴더>
"""
import glob
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extrap import est_cell  # noqa: E402
from knee import knee_of  # noqa: E402

warnings.filterwarnings("ignore")
RUN = {"MIT": "1031_0117", "HUST": "1031_0431", "TJU": "1031_0938"}
NS = (100, 200)
MIN_SEGS = 200
# dataviz 기본 팔레트 1–3번(검증 통과, aqua 대비 WARN → 마커 모양으로 보조 인코딩)
STYLE = {"MIT": ("#2a78d6", "o"), "HUST": ("#eb6834", "s"), "TJU": ("#1baf7a", "^")}


def knee_strength(cyc, soh):
    k = knee_of(cyc, soh)
    if k is None:
        return None, np.nan
    i = int(np.searchsorted(cyc, k))
    b1 = np.polyfit(cyc[:i], soh[:i], 1)[0]
    b2 = np.polyfit(cyc[i:], soh[i:], 1)[0]
    return k, abs(b2) / max(abs(b1), 1e-12)


def main(base, runs, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    pts, knees = [], []
    for ds in ["MIT", "HUST", "TJU"]:
        root = base + ("_ncm" if ds == "TJU" else "")
        pr = pd.read_csv(glob.glob(os.path.join(runs, RUN[ds] + "*", "predictions", "test_predictions_hard.csv"))[0])
        pr["dir"] = pr.seg_name.str[:3]
        for cell in pr.cell_id.unique():
            with open(os.path.join(root, "seg", ds, cell + ".pkl"), "rb") as f:
                s = pickle.load(f)
            cy = s.drop_duplicates("cycle").sort_values("cycle")
            cyc_all = cy.cycle.to_numpy(); soh_all = cy.capacity_Ah.to_numpy() / cy.capacity_Ah.iloc[0]
            k, ratio = knee_strength(cyc_all, soh_all)
            fade100 = (soh_all[0] - soh_all[-1]) / max(cyc_all[-1] - cyc_all[0], 1) * 100 * 100
            knees.append({"dataset": ds, "cell_id": cell, "knee_cycle": k, "slope_ratio": ratio,
                          "fade_pp_per_100cyc": fade100})
            s["dir"] = s.seg_name.str[:3]
            P = pr[pr.cell_id == cell]
            for N in NS:
                est = []
                for d, g in s.groupby("dir"):
                    c = g.drop_duplicates("cycle").sort_values("cycle")
                    cyc, q = c.cycle.to_numpy(), c.q_ref.to_numpy()
                    est.append(pd.DataFrame({"dir": d, "cycle": cyc, "idx": np.arange(len(cyc)),
                                             "hold": est_cell(cyc, q, N, 0), "ext2": est_cell(cyc, q, N, 2)}))
                M = P.merge(pd.concat(est), on=["dir", "cycle"], how="inner")
                M = M[M.idx >= 1]
                M["win"] = (M.idx - 1) // N
                # 구간 경계 SOH는 방전 방향의 순번으로 정한다(라벨은 사이클 단위라 방향과 무관)
                dis = s[s.dir == "dis"].drop_duplicates("cycle").sort_values("cycle")
                dcyc = dis.cycle.to_numpy(); dsoh = dis.capacity_Ah.to_numpy() / cy.capacity_Ah.iloc[0]
                for w, g in M.groupby("win"):
                    if len(g) < MIN_SEGS:
                        continue
                    a, b = w * N, min((w + 1) * N, len(dcyc) - 1)
                    if b <= a:
                        continue
                    x = (dsoh[a] - dsoh[b]) * 100
                    rm = np.sqrt(np.mean((g.soh_pred - g.soh_true) ** 2)) * 100
                    for bl in ("hold", "ext2"):
                        rb = np.sqrt(np.mean((g[bl] - g.soh_true) ** 2)) * 100
                        pts.append({"dataset": ds, "cell_id": cell, "N": N, "baseline": bl, "win": int(w),
                                    "dsoh_pp": x, "adv_pp": rb - rm, "model_rmse": rm, "base_rmse": rb,
                                    "n_segs": len(g), "post_knee": (k is not None and dcyc[a] >= k)})
    D = pd.DataFrame(pts); K = pd.DataFrame(knees)
    D.to_csv(os.path.join(out_dir, "fade_advantage_points.csv"), index=False)
    K.to_csv(os.path.join(out_dir, "knee_strength.csv"), index=False)

    print("=== ΔSOH per interval vs model advantage (Spearman ρ, n points, share of points where model wins)")
    for N in NS:
        for bl in ("hold", "ext2"):
            g = D[(D.N == N) & (D.baseline == bl)]
            r, p = spearmanr(g.dsoh_pp, g.adv_pp)
            line = f"  N={N} {bl:<4} all: ρ={r:+.2f} (p={p:.1e}, n={len(g)}, win {np.mean(g.adv_pp > 0):.0%})"
            for ds in ("MIT", "HUST", "TJU"):
                h = g[g.dataset == ds]
                rr = spearmanr(h.dsoh_pp, h.adv_pp)[0] if len(h) > 3 else np.nan
                line += f" | {ds} ρ={rr:+.2f} n={len(h)} ΔSOH med {h.dsoh_pp.median():.2f}"
            print(line)
    # 손익분기 ΔSOH: 구간 ΔSOH를 구간으로 나눠 모델 우위 비율이 50%를 넘는 지점
    print("=== model win share by interval ΔSOH bin (pooled datasets)")
    bins = [0, 1, 2, 3, 4, 6, 10, 100]
    for N in NS:
        for bl in ("hold", "ext2"):
            g = D[(D.N == N) & (D.baseline == bl)].copy()
            g["bin"] = pd.cut(g.dsoh_pp, bins)
            t = g.groupby("bin", observed=True).agg(n=("adv_pp", "size"), win=("adv_pp", lambda v: np.mean(v > 0)),
                                                     adv_med=("adv_pp", "median"))
            print(f"  N={N} {bl}: " + " | ".join(f"{iv.left:g}-{iv.right:g}%p n={r.n} win {r.win:.0%} med {r.adv_med:+.2f}"
                                                for iv, r in t.iterrows()))
    print("=== knee strength (slope ratio after/before) and mean fade")
    for ds in ("MIT", "HUST", "TJU"):
        h = K[K.dataset == ds]; r = h.slope_ratio.dropna()
        q = (f"median {r.median():.1f}, IQR {r.quantile(.25):.1f}–{r.quantile(.75):.1f}" if len(r) else "—")
        print(f"  {ds}: knee {len(r)}/{len(h)} cells, ratio {q}, fade median {h.fade_pp_per_100cyc.median():.2f} %p/100 cycles")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    fig, axes = plt.subplots(2, 2, figsize=(8, 6.4), sharex="col", sharey=True)
    for i, N in enumerate(NS):
        for j, bl in enumerate(("hold", "ext2")):
            ax = axes[i, j]; g = D[(D.N == N) & (D.baseline == bl)]
            ax.axhline(0, color="#52514e", lw=0.8)
            for ds, (col, mk) in STYLE.items():
                h = g[g.dataset == ds]
                ax.scatter(h.dsoh_pp, h.adv_pp, s=16, c=col, marker=mk, alpha=0.75, linewidths=0, label=ds)
            r = spearmanr(g.dsoh_pp, g.adv_pp)[0]
            ax.set_title(f"N = {N}, baseline {'held' if bl == 'hold' else '2-point extrapolation'}  (ρ = {r:+.2f})",
                         fontsize=9, color="#0b0b0b")
            ax.grid(color="#e6e5e1", lw=0.6); ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if i == 1:
                ax.set_xlabel("SOH drop within the recalibration interval (%p)")
            if j == 0:
                ax.set_ylabel("Baseline RMSE − model RMSE (%p)")
    axes[0, 0].legend(frameon=False, loc="upper left")
    fig.text(0.5, 0.005, "Positive values: the model is more accurate than the q_ref baseline. One point = one test cell × one interval.",
             ha="center", fontsize=8, color="#52514e")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(out_dir, "fade_advantage.png"), dpi=200, facecolor="#fcfcfb")
    print("saved", os.path.join(out_dir, "fade_advantage.png"))


if __name__ == "__main__":
    main(*sys.argv[1:4])
