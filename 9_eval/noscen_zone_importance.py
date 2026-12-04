"""9_eval/noscen_zone_importance.py — D: noscen 모델은 존마다 다른 HI에 기대는가(2026-12-02).

noscen run의 게이트는 방향당 1개(입력 무관)라 lo/mid/hi 어디서든 회귀기에 같은 HI 집합이
들어간다. 그래도 Transformer 헤드는 입력에 따라 HI를 다르게 쓸 수 있으므로, 실제 세그먼트
위치(존)별로 HI 순열 중요도를 잰다. 재학습 없음.

존 라벨: 같은 세그먼트를 쓴 scen run의 test_predictions.csv(행 순서 동일, 사전 검증)
  nz ← sz,  nf ← sf
중요도: (방향, 존) 묶음 안에서 HI j 값(과 NaN 마스크)만 섞어 그 존의 RMSE 증가(%p).
  섞은 값이 같은 존 분포에서 오므로 "존 밖 값"으로 인한 과대평가가 없다.
  게이트가 닫힌 HI는 회귀기 입력에서 0이 되므로 섞어도 예측이 같다(중요도 정확히 0) → 열림 판정에 쓴다.

실행: python 9_eval/noscen_zone_importance.py --run-dir <nz run> --zone-from <sz run> [...쌍 반복]
      (인자 없이 실행하면 저장된 결과로 요약만 다시 계산)
출력: model_lib/results/p1v2_runs/_struct_1201/scen_d1.json (run별 누적)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "8_train"))
sys.path.insert(0, str(PROJECT_ROOT / "9_eval"))

_runs = [sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--run-dir" and i + 1 < len(sys.argv)]
if _runs:
    import yaml
    _p = Path(_runs[0]) if Path(_runs[0]).is_absolute() else PROJECT_ROOT / _runs[0]
    _c = yaml.safe_load((_p / "config.yaml").read_text(encoding="utf-8"))
    os.environ["SOH_EXCLUDE_STAT_LEAK"] = "1" if _c["data"].get("exclude_stat_leak") else "0"
    os.environ["SOH_EXCLUDE_DQDV_LEAK"] = "1" if _c["data"].get("exclude_dqdv_leak") else "0"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import parameters as P  # noqa: E402
from test import (  # noqa: E402
    _resolve_run_and_config, _load_checkpoint, _build_dataset_and_kernel,
    _build_shared_mask, _build_and_load_model,
)

P.ACTIVE_DATA_DIR = None
P.ACTIVE_SEG_DATA_DIR = None
RUNS = PROJECT_ROOT / "model_lib" / "results" / "p1v2_runs"
OUT = RUNS / "_struct_1201" / "scen_d1.json"
B1 = RUNS / "_struct_1201" / "scen_b1.json"


def _batch(ds, idx, device):
    b = {"x_hi": ds.x_hi[idx].to(device), "nan_mask": ds.nan_mask[idx].to(device),
         "direction": ds.direction[idx].to(device), "scen_idx": ds.scen_idx[idx].to(device),
         "cap_init": ds.cap_init[idx].to(device)}
    if hasattr(ds, "q_ref"):
        b["q_ref"] = ds.q_ref[idx].to(device)
    return b


@torch.no_grad()
def _predict(model, b: dict, bs=65536) -> np.ndarray:
    n = len(b["x_hi"])
    out = []
    for st in range(0, n, bs):
        out.append(model.predict({k: v[st:st + bs] for k, v in b.items()})["cap_pred"].cpu().numpy())
    return np.concatenate(out)


def _rmse(p, t, m):
    return float(np.sqrt(((p[m] - t[m]) ** 2).mean()) * 100)


def run_one(run_arg: str, zone_arg: str, seed: int = 0) -> dict:
    P.ACTIVE_KERNEL_FEATURES_PKL = ""
    P.ACTIVE_COMBINED_REDUNDANCY_JSON = ""
    P.ACTIVE_INTERACTION_JSON = None
    run = _resolve_run_and_config(run_arg)
    ck = _load_checkpoint(run.run_dir)
    data = _build_dataset_and_kernel(run.cfg, run.summary)
    shared = _build_shared_mask(data.spec, run.summary)
    model = _build_and_load_model(run.cfg, data, shared, run.device, ck.ckpt)
    ds = data.test_ds
    assert not hasattr(ds, "x_kernel"), "커널 켠 run은 대상이 아님"
    dev = run.device
    idx = np.arange(len(ds))
    b = _batch(ds, idx, dev)
    target = ds.target.numpy()
    n_hi = b["x_hi"].shape[1]

    # 행 정렬 확인: 내 예측 = 저장된 예측, 존 라벨은 scen run csv에서
    zdir = next(RUNS.glob(Path(zone_arg).name[:9] + "_*")) if not Path(zone_arg).is_absolute() else Path(zone_arg)
    pz = pd.read_csv(zdir / "predictions" / "test_predictions.csv")
    pn = pd.read_csv(run.run_dir / "predictions" / "test_predictions.csv")
    base = _predict(model, b)
    assert len(pz) == len(pn) == len(base)
    # 행 순서 확인(모델 출력과 target은 SOH 단위 → csv의 soh 열과 직접 비교)
    assert np.abs(base - pn["soh_pred"].values).max() < 1e-4 and np.abs(target - pn["soh_true"].values).max() < 1e-6, "예측 순서가 csv와 다름"
    assert (pn["seg_name"].values == pz["seg_name"].str.split("_").str[0].values).all()
    zone = pz["seg_name"].values
    zones = [z for z in ["chg_lo", "chg_mid", "chg_hi", "dis_lo", "dis_mid", "dis_hi"] if (zone == z).any()]
    masks = {z: zone == z for z in zones}
    base_r = {z: _rmse(base, target, masks[z]) for z in zones}

    # 존별 HI 유효 비율(nan_mask 1=유효)·존 안 분산(0이면 섞어도 변화 없음 → 모델 선택이 아니라 데이터 구조)
    nmn = b["nan_mask"].float().cpu().numpy() if b["nan_mask"].dim() == 2 and b["nan_mask"].shape[1] == n_hi else None
    xnp = b["x_hi"].cpu().numpy()
    valid_frac = {z: ([round(float(v), 3) for v in nmn[masks[z]].mean(0)] if nmn is not None else None) for z in zones}
    zstd = {z: [round(float(v), 4) for v in np.nanstd(xnp[masks[z]], axis=0)] for z in zones}
    print("  nan_mask shape", tuple(b["nan_mask"].shape))
    rng = np.random.default_rng(seed)
    perm_idx = {z: np.where(masks[z])[0] for z in zones}
    imp = {z: [0.0] * n_hi for z in zones}
    x0, nm0 = b["x_hi"].clone(), b["nan_mask"].clone()
    for j in range(n_hi):
        xh, nm = x0.clone(), nm0.clone()
        for z in zones:
            src = perm_idx[z]
            dst = torch.as_tensor(src, device=dev)
            sh = torch.as_tensor(rng.permutation(src), device=dev)
            xh[dst, j] = x0[sh, j]
            if nm.dim() == 2 and nm.shape[1] == n_hi:
                nm[dst, j] = nm0[sh, j]
        b["x_hi"], b["nan_mask"] = xh, nm
        p = _predict(model, b)
        for z in zones:
            imp[z][j] = _rmse(p, target, masks[z]) - base_r[z]
        print(f"  HI {j:02d} " + " ".join(f"{z} {imp[z][j]:+.3f}" for z in zones), flush=True)
    b["x_hi"], b["nan_mask"] = x0, nm0

    names = json.loads(B1.read_text(encoding="utf-8"))
    ds_name = "+".join(run.cfg["data"]["datasets"])
    hi_names = names[ds_name.upper()]["hi"] if ds_name.upper() in names else [f"hi_{i:02d}" for i in range(n_hi)]
    return {"run": run.run_dir.name[:9], "zone_from": zdir.name[:9], "ds": ds_name.upper(),
            "cell": run.run_dir.name.split("_st-")[-1].split("_")[0] if "_st-" in run.run_dir.name else "",
            "hi": hi_names, "zones": zones, "base_rmse": base_r,
            "open": {t: [any(imp[z][j] != 0.0 for z in zones if z.startswith(t)) for j in range(n_hi)] for t in ("chg", "dis")},
            "imp": imp, "valid_frac": valid_frac, "zone_std": zstd,
            "metrics_hard": json.loads((run.run_dir / "metrics" / "metrics.json").read_text(encoding="utf-8"))["test"]["hard"]["capacity"]["rmse"] * 100}


def _rr(a, b) -> float:
    return float(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1])


def summarize(store: dict) -> None:
    """방향별 요약: 존끼리 중요도 순위 상관·상위10 Jaccard, 한 존 전용 HI, B1 관련도와의 상관,
    짝 scen run 게이트가 noscen 존별 상위 10 HI를 자기 존/다른 존에서 얼마나 포함하는가."""
    from itertools import combinations
    b1 = json.loads(B1.read_text(encoding="utf-8"))
    for r in store["runs"].values():
        H, sm = r["hi"], {}
        bb = b1.get(r["ds"])
        g = list(RUNS.glob(r["zone_from"] + "_*/gates/hi_selection_split.json"))
        sp = json.loads(g[0].read_text(encoding="utf-8"))["regression"] if g else None
        for t in ("chg", "dis"):
            zs = [z for z in r["zones"] if z.startswith(t)]
            idx = np.where(np.array(r["open"][t]))[0]
            I = np.array([r["imp"][z] for z in zs])[:, idx]
            Ip = np.clip(I, 0, None)
            pairs = list(combinations(range(len(zs)), 2))
            top = lambda q, k=10: set(np.argsort(-I[q])[:k])
            spec = []
            for jj, j in enumerate(idx):
                v = Ip[:, jj]
                if v.max() >= 0.1 and np.sort(v)[-2] < 0.1 * v.max():
                    zmax = zs[int(v.argmax())]
                    others_valid = all(r["valid_frac"][z][j] > 0.5 and r["zone_std"][z][j] > 0 for z in zs if z != zmax)
                    spec.append({"hi": H[j], "zone": zmax, "imp": round(float(v.max()), 3), "valid_elsewhere": bool(others_valid)})
            d = {"n_open": int(len(idx)),
                 "rank_rho": float(np.mean([_rr(I[a], I[c]) for a, c in pairs])),
                 "top10_jac": float(np.mean([len(top(a) & top(c)) / len(top(a) | top(c)) for a, c in pairs])),
                 "zone_specific": spec,
                 "top5": {z: [[H[idx[q]], round(float(I[k, q]), 3)] for q in np.argsort(-I[k])[:5]] for k, z in enumerate(zs)}}
            if bb:
                rel = np.array([[abs(x) if x is not None else 0.0 for x in bb["mean_rho"][bb["scen"].index(z)]] for z in zs])[:, idx]
                d["b1_rank_rho"] = float(np.mean([_rr(I[q], rel[q]) for q in range(len(zs))]))
            if sp:
                own, oth = [], []
                for k, z in enumerate(zs):
                    tp = [H[idx[q]] for q in np.argsort(-I[k])[:10]]
                    for z2 in zs:
                        sel = set(sp[z2]["both"] + sp[z2]["dir"] + sp[z2]["scen"])
                        (own if z2 == z else oth).append(float(np.mean([h in sel for h in tp])))
                d["scen_sel_own"], d["scen_sel_other"] = float(np.mean(own)), float(np.mean(oth))
                d["scen_sel"] = {z: sorted(set(sp[z]["both"] + sp[z]["dir"] + sp[z]["scen"])) for z in zs}
            sm[t] = d
            print(f"  {r['run']} {r['ds']} {r['cell']} {t}: 열림 {d['n_open']}, 존 순위상관 {d['rank_rho']:.2f}, top10 J {d['top10_jac']:.2f}, "
                  f"존 전용 {len(spec)}개, B1 상관 {d.get('b1_rank_rho', float('nan')):.2f}, "
                  f"scen 게이트 포함 자기 존 {d.get('scen_sel_own', float('nan')):.2f} / 다른 존 {d.get('scen_sel_other', float('nan')):.2f}")
        r["summary"] = sm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", action="append", default=[])
    ap.add_argument("--zone-from", action="append", default=[])
    a = ap.parse_args()
    assert len(a.run_dir) == len(a.zone_from)
    store = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"runs": {}}
    for r, z in zip(a.run_dir, a.zone_from):
        res = run_one(r, z)
        store["runs"][res["run"]] = res
        OUT.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{res['run']}] 저장")
    summarize(store)   # 인자 없이 실행하면 요약만 다시 계산
    OUT.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
