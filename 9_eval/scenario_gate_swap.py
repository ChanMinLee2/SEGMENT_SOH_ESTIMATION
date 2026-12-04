"""9_eval/scenario_gate_swap.py — C1: 학습된 시나리오 게이트가 예측에 얼마나 기여하는가(2026-12-02).

재학습 없이 체크포인트를 그대로 두고, test 세그먼트의 회귀 입력을 만드는 시나리오 게이트만
바꿔 끼워 oracle 라우팅 RMSE를 비교한다. scr_model.forward에서 scen_idx는 시나리오 게이트
(_apply_scen_gate)와 회귀 배제 마스크에만 쓰이므로, _apply_scen_gate만 감싸면 다른 경로
(방향 게이트·분류기·헤드)는 그대로다. 배제 마스크는 정답 시나리오 기준 그대로 둔다.

조건(세그먼트의 정답 시나리오 s, 같은 방향의 나머지 두 시나리오 a·b):
  own        자기 시나리오 게이트(= 평소 oracle, metrics.json과 일치해야 함)
  swap_a     같은 방향 다음 시나리오의 게이트(chg_lo→chg_mid→chg_hi→chg_lo, 방전도 같은 순환)
  swap_b     같은 방향 그다음 시나리오의 게이트
  dir_only   시나리오 게이트를 모두 닫음 → 회귀 입력 = 방향 게이트만
  dir_pool   같은 방향 세 시나리오 게이트의 합집합(시나리오 구분 없이 고른 HI를 전부)

own < swap이면 시나리오 게이트의 "특정성"이 예측에 쓰이고, own ≈ dir_only이면 시나리오
게이트가 더한 HI의 기여가 작다. 헤드는 own 게이트로 학습됐으므로 swap/dir_only는 분포 이동을
함께 겪는다 — 차이는 "그 시나리오 게이트를 빼앗았을 때의 손해"로 읽는다.

실행: python 9_eval/scenario_gate_swap.py --run-dir <run> [--run-dir <run> ...]
출력: model_lib/results/p1v2_runs/_struct_1201/scen_c1.json (run별로 누적 갱신)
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
import torch  # noqa: E402

import parameters as P  # noqa: E402
from test import (  # noqa: E402
    _resolve_run_and_config, _load_checkpoint, _build_dataset_and_kernel,
    _build_shared_mask, _build_and_load_model, _KernelAugmentedDataset,
)

P.ACTIVE_DATA_DIR = None
P.ACTIVE_SEG_DATA_DIR = None
OUT = PROJECT_ROOT / "model_lib" / "results" / "p1v2_runs" / "_struct_1201" / "scen_c1.json"
CONDS = ["own", "swap_a", "swap_b", "dir_only", "dir_pool"]


def _batch(ds, idx, device):
    b = {"x_hi": ds.x_hi[idx].to(device), "nan_mask": ds.nan_mask[idx].to(device),
         "direction": ds.direction[idx].to(device), "scen_idx": ds.scen_idx[idx].to(device),
         "cap_init": ds.cap_init[idx].to(device)}
    if hasattr(ds, "q_ref"):
        b["q_ref"] = ds.q_ref[idx].to(device)
    if hasattr(ds, "x_kernel"):
        b["x_kernel"] = ds.x_kernel[idx].to(device)
    if hasattr(ds, "x_kernel_probe"):
        b["x_kernel_probe"] = ds.x_kernel_probe[idx].to(device)
    return b


@torch.no_grad()
def _predict(model, ds, device, bs=65536) -> np.ndarray:
    out = np.empty(len(ds))
    for st in range(0, len(ds), bs):
        idx = np.arange(st, min(st + bs, len(ds)))
        out[idx] = model.predict(_batch(ds, idx, device))["cap_pred"].cpu().numpy()
    return out


def run_one(run_dir_arg: str) -> dict:
    # 상태 초기화(여러 run 연속 실행 대비)
    P.ACTIVE_KERNEL_FEATURES_PKL = ""
    P.ACTIVE_COMBINED_REDUNDANCY_JSON = None
    P.ACTIVE_INTERACTION_JSON = None
    run = _resolve_run_and_config(run_dir_arg)
    ck = _load_checkpoint(run.run_dir)
    for pat, attr in (("kernel_group_features_*_kernel.pkl", "ACTIVE_KERNEL_FEATURES_PKL"),
                      ("hi_scenario_interaction_*_interaction.json", "ACTIVE_INTERACTION_JSON")):
        hits = sorted(run.run_dir.glob(pat))
        if hits and run.summary.get(attr.replace("ACTIVE_", "").lower(), "x"):
            setattr(P, attr, str(hits[0]))
    if not run.summary.get("kernel_features_pkl"):
        P.ACTIVE_KERNEL_FEATURES_PKL = ""
    if not run.summary.get("combined_redundancy_json"):
        P.ACTIVE_COMBINED_REDUNDANCY_JSON = ""
    data = _build_dataset_and_kernel(run.cfg, run.summary)
    shared = _build_shared_mask(data.spec, run.summary)
    model = _build_and_load_model(run.cfg, data, shared, run.device, ck.ckpt)
    ds = data.test_ds
    if hasattr(ds, "x_kernel"):
        ds = _KernelAugmentedDataset(ds)
    target = (ds.target if hasattr(ds, "target") else ds._base.target).numpy()
    scen = (ds.scen_idx if hasattr(ds, "scen_idx") else ds._base.scen_idx).numpy()
    spec = data.spec
    names = spec.scenario_names
    groups = [[i for i in range(len(names)) if names[i].startswith("chg")],
              [i for i in range(len(names)) if not names[i].startswith("chg")]]
    nxt = {}
    for g in groups:
        for k, s in enumerate(g):
            nxt[s] = (g[(k + 1) % len(g)], g[(k + 2) % len(g)])
    dev = run.device
    map_a = torch.tensor([nxt[s][0] for s in range(len(names))], device=dev)
    map_b = torch.tensor([nxt[s][1] for s in range(len(names))], device=dev)
    grp_of = {s: g for g in groups for s in g}

    orig = model._apply_scen_gate

    def make(cond):
        if cond == "own":
            return orig
        if cond in ("swap_a", "swap_b"):
            mp = map_a if cond == "swap_a" else map_b
            return lambda x, si: orig(x, mp[si])
        if cond == "dir_only":
            def f(x, si):
                mx, z = orig(x, si)
                return torch.zeros_like(mx), torch.zeros_like(z)
            return f
        if cond == "dir_pool":
            def f(x, si):
                zs = []
                for k in range(3):
                    sk = torch.tensor([grp_of[int(s)][k] for s in range(len(names))], device=dev)[si]
                    zs.append(orig(x, sk)[1])
                z = torch.stack(zs).amax(0)
                return x * z, z
            return f

    res = {"run": run.run_dir.name[:9], "tag": run.run_dir.name[15:], "ds": "+".join(run.cfg["data"]["datasets"]),
           "scen": names, "n_test": int(len(ds)), "cond": {}}
    for cond in CONDS:
        model._apply_scen_gate = make(cond)
        pred = _predict(model, ds, dev)
        err = (pred - target) ** 2
        res["cond"][cond] = {"rmse": float(np.sqrt(err.mean()) * 100),
                             "by_scen": {names[s]: float(np.sqrt(err[scen == s].mean()) * 100) for s in range(len(names)) if (scen == s).any()}}
        print(f"  {res['run']} {cond:<9} RMSE {res['cond'][cond]['rmse']:.3f}%  "
              + " ".join(f"{k} {v:.3f}" for k, v in res["cond"][cond]["by_scen"].items()))
    model._apply_scen_gate = orig
    met = json.loads((run.run_dir / "metrics" / "metrics.json").read_text(encoding="utf-8"))["test"]["oracle"]["capacity"]["rmse"] * 100
    res["metrics_oracle"] = met
    print(f"  확인: own {res['cond']['own']['rmse']:.3f} vs metrics.json oracle {met:.3f}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", action="append", required=True)
    args = ap.parse_args()
    store = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"runs": {}}
    for r in args.run_dir:
        res = run_one(r)
        store["runs"][res["run"]] = res
        OUT.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
