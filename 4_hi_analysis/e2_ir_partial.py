"""E2: 실측 내부 저항(IR)과 세그먼트 HI의 셀 간 편상관 (MIT).

질문: 같은 SOH, 같은 전류에서 IR이 높은 셀은 HI 값도 다른가?
      본문 3장(stat HI가 저항에 따른 전압 강하를 따라간다)의 실측 근거 확인용.

설계 (셀 간 비교)
  1. MIT 모든 split의 세그먼트(6 시나리오)에 사이클별 IR(Severson summary.IR)을 붙인다.
     셀 내부에서는 IR과 SOH의 상관이 -0.92라 SOH를 빼면 IR이 거의 안 남으므로,
     셀 x SOH 구간(0.02 폭) 단위로 평균을 낸 뒤 "같은 SOH 구간의 셀끼리" 비교한다.
  2. 시나리오별, HI별 편상관 rho(HI, IR | SOH 구간 고정효과, 구간 내 SOH 평균, 전류 평균).
     전류 평균 = stat_i_mean (MIT 충전 프로토콜이 셀마다 달라 I*R 차이가 섞이는 것을 막음).
  3. 셀 단위 부트스트랩(B회)으로 95% 구간.
  4. 사전 가설: 수준 HI(stat_v_mean_cw, stat_v_med, stat_v_p10, stat_v_p90)가 가장 강하고,
     부호는 충전 +, 방전 -. 산포 HI(std, iqr, range)는 정전류 오프셋에 불변이라 약해야 한다.

출력: 결과 json (--out).
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "model_lib"))
from datasets.segment_dataset import build_datasets  # noqa: E402
from common.scenario import get_segmenter  # noqa: E402
from utils.hi_schema import get_hi_cols_for_seg  # noqa: E402
from data_directories import EXTERNAL_DATA_ROOT  # noqa: E402

RUN = ROOT / "model_lib/results/p1v2_runs/1031_0117_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_mit_seed42"
MAT_DIR = EXTERNAL_DATA_ROOT / "_0_data_raw" / "FastCharge"
BATCH_FILES = {"b1": "2017-05-12_batchdata_updated_struct_errorcorrect.mat",
               "b2": "2017-06-30_batchdata_updated_struct_errorcorrect.mat",
               "b3": "2018-04-12_batchdata_updated_struct_errorcorrect.mat"}
# 1_convert/convert_unified.py CONTINUING과 동일 (b2 셀이 b1 셀 뒤에 이어 붙음)
CONTINUING = [("b1c0", "b2c7"), ("b1c1", "b2c8"), ("b1c2", "b2c9"), ("b1c3", "b2c15"), ("b1c4", "b2c16")]
LEVEL = ["stat_v_mean_cw", "stat_v_med", "stat_v_p10", "stat_v_p90"]
SPREAD = ["stat_v_std", "stat_v_iqr", "stat_v_range"]
CUR = "stat_i_mean"
BIN_W = 0.02
MIN_SEG = 5


def load_summary():
    """{cell_key: DataFrame(cycle, IR, QD, Tavg)} — 변환 스크립트와 같은 사이클 번호 체계."""
    out = {}
    for b, fn in BATCH_FILES.items():
        with h5py.File(MAT_DIR / fn, "r") as f:
            bg = f["batch"]
            for i in range(bg["summary"].shape[0]):
                s = f[bg["summary"][i, 0]]
                g = lambda k: np.array(s[k]).ravel().astype(float)
                out[f"{b}c{i}"] = pd.DataFrame({"cycle": g("cycle").astype(int), "IR": g("IR"),
                                                "QD": g("QDischarge"), "Tavg": g("Tavg")})
    for b1k, b2k in CONTINUING:
        d1, d2 = out[b1k], out[b2k].copy()
        d2 = d2[d2["cycle"] > 0]
        d2["cycle"] = d2["cycle"] + (d1["cycle"].max() + 1 - d2["cycle"].min())
        out[b1k] = pd.concat([d1, d2], ignore_index=True)
    return out


def load_segments():
    cfg = yaml.safe_load((RUN / "config.yaml").read_text(encoding="utf-8"))
    axis = cfg["scenario"]["axis"]
    spec = get_segmenter(axis, {axis: cfg["scenario"]["axis_config"]}).get_spec()
    dss = build_datasets(cfg, spec=spec)
    norm = dss[3]
    s0 = spec.scenario_names[0]
    cols = [c[: -len(s0) - 1] for c in get_hi_cols_for_seg(s0)]
    frames = []
    for split, ds in zip(("train", "val", "test"), dss[:3]):
        X = ds.x_hi.numpy() * norm.std_ + norm.mean_
        X[~ds.nan_mask.numpy().astype(bool)] = np.nan
        df = pd.DataFrame(X, columns=cols)
        df["soh"] = ds.target.numpy()
        df["cap_init"] = ds.cap_init_raw
        df["cell"] = ds.cell_ids
        df["cycle"] = np.asarray(ds.cycles).astype(int)
        df["scen"] = np.array(spec.scenario_names)[ds.scen_idx.numpy()]
        df["split"] = split
        frames.append(df)
    return pd.concat(frames, ignore_index=True), cols


def residualize(v, Z):
    beta, *_ = np.linalg.lstsq(Z, v, rcond=None)
    return v - Z @ beta


def partial_table(agg, his):
    """agg: 셀 x SOH구간 평균 행. 반환 {hi: rho}."""
    bins = pd.get_dummies(agg["bin"]).values.astype(float)
    Z = np.column_stack([bins, agg["soh"].values, agg[CUR].values])  # 구간 더미가 절편 역할
    e_ir = residualize(agg["IR"].values, Z)
    out = {}
    for h in his:
        x = agg[h].values
        ok = np.isfinite(x)
        if ok.sum() < 30 or np.nanstd(x) < 1e-12:
            continue
        if ok.all():
            e_h, e_y = residualize(x, Z), e_ir
        else:
            e_h, e_y = residualize(x[ok], Z[ok]), residualize(agg["IR"].values[ok], Z[ok])
        if e_h.std() < 1e-12:
            continue
        out[h] = float(np.corrcoef(e_h, e_y)[0, 1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()

    seg, cols = load_segments()
    summ = load_summary()
    ir = pd.concat([d.assign(cell=k) for k, d in summ.items()], ignore_index=True)
    seg = seg.merge(ir, on=["cell", "cycle"], how="left")
    matched = seg["IR"].notna().mean()
    # 매칭 검증: summary 방전 용량 vs 데이터셋 SOH x 초기 용량
    qd_err = np.nanmedian(np.abs(seg["QD"] - seg["soh"] * seg["cap_init"]))
    seg = seg[(seg["IR"] > 0.005) & (seg["IR"] < 0.05)]
    seg = seg[(seg["soh"] >= 0.80) & (seg["soh"] <= 1.00)]
    seg["bin"] = np.floor((seg["soh"] - 0.80) / BIN_W).clip(0, 9).astype(int)
    his = [c for c in cols if c != CUR]
    print(f"segments {len(seg):,}, IR matched {matched:.3f}, median |QD - SOH*cap| {qd_err:.4f} Ah", flush=True)

    rng = np.random.default_rng(0)
    res = {"meta": {"n_seg": int(len(seg)), "ir_match": float(matched), "qd_err_ah": float(qd_err),
                    "bin_w": BIN_W, "min_seg": MIN_SEG, "boot": a.boot, "run": RUN.name},
           "scen": {}}
    for sc, d in seg.groupby("scen"):
        agg = d.groupby(["cell", "bin"]).agg({**{h: "mean" for h in his + [CUR, "IR", "soh", "Tavg"]},
                                             "cycle": "size"}).rename(columns={"cycle": "n"}).reset_index()
        agg = agg[agg["n"] >= MIN_SEG].reset_index(drop=True)
        rho = partial_table(agg, his)
        # 셀 간 IR 차이가 SOH 통제 뒤 얼마나 남는지
        bins = pd.get_dummies(agg["bin"]).values.astype(float)
        Z = np.column_stack([bins, agg["soh"].values, agg[CUR].values])
        ir_left = float(residualize(agg["IR"].values, Z).var() / agg["IR"].values.var())
        cells = agg["cell"].unique()
        boots = {h: [] for h in rho}
        for _ in range(a.boot):
            pick = rng.choice(cells, len(cells), replace=True)
            bagg = pd.concat([agg[agg["cell"] == c] for c in pick], ignore_index=True)
            br = partial_table(bagg, list(rho))
            for h in rho:
                boots[h].append(br.get(h, np.nan))
        ci = {h: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for h, v in boots.items()}
        # 온도까지 통제한 민감도 (주 결과에는 포함하지 않음)
        Zt = np.column_stack([Z, agg["Tavg"].values])
        e_ir_t = residualize(agg["IR"].values, Zt)
        rho_t = {}
        for h in LEVEL + SPREAD:
            if h in rho and agg[h].notna().all():
                rho_t[h] = float(np.corrcoef(residualize(agg[h].values, Zt), e_ir_t)[0, 1])
        res["scen"][sc] = {"n_rows": int(len(agg)), "n_cells": int(len(cells)), "ir_left": ir_left,
                           "cur_cv": float(agg[CUR].std() / abs(agg[CUR].mean())),
                           "rho": rho, "ci": ci, "rho_temp": rho_t}
        top = sorted(rho, key=lambda h: -abs(rho[h]))[:5]
        print(sc, len(cells), "cells", len(agg), "rows, IR left %.2f" % ir_left,
              " top:", ", ".join(f"{h} {rho[h]:+.2f}" for h in top), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("saved", a.out)


if __name__ == "__main__":
    main()
