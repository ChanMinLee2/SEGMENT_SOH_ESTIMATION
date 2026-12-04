"""noscen 단계 0 로직 검증 (2026-12-04). 학습 없이 셀 1개 추출 + 기존 run 데이터로 모델·손실·저장 경로를 확인.
parameters.py는 읽기만 한다. 실행: python 9_eval/check_noscen_stage0.py
"""
import os, sys, glob, copy, hashlib, json, tempfile
os.environ["SOH_EXCLUDE_STAT_LEAK"] = "1"; os.environ["SOH_EXCLUDE_DQDV_LEAK"] = "1"
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [R, R + "/8_train", R + "/9_eval", R + "/model_lib", R + "/4_hi_analysis"]
import numpy as np, pandas as pd, torch
PP = R + "/parameters.py"
h0 = hashlib.md5(open(PP, "rb").read()).hexdigest()
import parameters as P

RES = []
def check(name, ok, info=""):
    RES.append((name, bool(ok))); print(f"[{'PASS' if ok else 'FAIL'}] {name}  {info}", flush=True)

# ---------------- A. 세그먼터 ----------------
from common.scenario import get_segmenter
NEW = dict(P.ACTIVE_AXIS_CONFIG)
import run_noscen_sweep as NS
OLD = dict(NS.OLD_NF_AXIS)
check("A0 기본 축 설정에 n1·n_samples 없음, n_seg·full·none", "n1" not in NEW and "n_samples" not in NEW
      and NEW.get("n_seg") == 6 and NEW.get("tile_scope") == "full" and NEW.get("assign") == "none", str(NEW))
sn, so = get_segmenter("q_frac_ref", {"q_frac_ref": NEW}), get_segmenter("q_frac_ref", {"q_frac_ref": OLD})
pn = sn._segment_plan(0, 1, "c", 1, 1, "all", np.zeros(1), 1.0)
po = so._segment_plan(0, 1, "c", 1, 1, "all", np.zeros(1), 1.0)
check("A1 n2 20%·n_seg 6 배치 = 옛 nf 배치", [p[:2] for p in pn] == [p[:2] for p in po],
      "시작점 " + " ".join(f"{p[0]:.2f}" for p in pn))
for n2, k_exp in ((0.05, 20), (0.10, 10), (0.15, 7), (1 / 6, 6), (0.30, 6), (0.45, 6)):
    s = get_segmenter("q_frac_ref", {"q_frac_ref": {**NEW, "n2": n2}})
    pl = s._segment_plan(0, 1, "c", 1, 1, "all", np.zeros(1), 1.0)
    gap = max(b[0] - a[1] for a, b in zip(pl, pl[1:]))   # 이웃 세그먼트 사이 빈틈(>0이면 덮지 못함)
    ok = (len(pl) == k_exp and abs(pl[0][0]) < 1e-12 and abs(pl[-1][1] - 1.0) < 1e-9 and gap <= 1e-9
          and s.get_spec().params.get("n_seg") == k_exp and P._qfref_axis_tag({**NEW, "n2": n2}).count(f"_K-{k_exp}_") == 1)
    check(f"A2 n2 {n2 * 100:.1f}%: 방향당 {k_exp}개, 사이클 100% 커버, spec·태그 K-{k_exp}", ok,
          f"개수 {len(pl)}, 최대 빈틈 {gap:+.4f}, 끝 {pl[-1][1]:.3f}")
for bad in ({"tile_scope": "zone"}, {"n_seg": 0}):
    try:
        get_segmenter("q_frac_ref", {"q_frac_ref": {**NEW, **bad}}); check(f"A3 잘못된 설정 거부 {bad}", False)
    except ValueError:
        check(f"A3 잘못된 설정 거부 {bad}", True)
sp = sn.get_spec()
check("A4 spec: 시나리오 2(chg, dis)·클래스 1, params에 n1 없음", sp.n_scenarios == 2 and sp.n_classes == 1
      and "n1" not in sp.params and sp.params.get("n_seg") == 6, str(sp.params))

# ---------------- B. 경로 태그 ----------------
import logics as L
tn, to = P._qfref_axis_tag(NEW), P._qfref_axis_tag(OLD)
check("B1 parameters 태그 = Step 4 태그(새 설정)", tn == L._qfref_tag(NEW), tn)
check("B2 새 태그에 n1·N 없음", "n1-" not in tn and "_N-" not in tn and "_K-6" in tn)
check("B3 옛 nf 태그는 그대로(디스크 폴더 존재)", to == L._qfref_tag(OLD) and (P.DATA_4_HI_ROOT / "q_frac_ref" / to).is_dir(), to)
check("B4 parameters 기본 데이터 경로가 새 태그", P.ACTIVE_SEG_DATA_DIR.endswith(tn + "/seg"), P.ACTIVE_SEG_DATA_DIR)

# ---------------- C. 셀 1개 실제 추출 vs 옛 nf ----------------
tju_files = sorted(L._ds_dir("TJU").glob("*.pkl"), key=lambda f: f.stat().st_size)
cell_f = tju_files[len(tju_files) // 2]
rows, _, _ = L._extract_one_cell((str(cell_f), "q_frac_ref", NEW))
new = pd.DataFrame(rows).assign(_dir=lambda x: x.seg_name.str[:3])
old_p = P.DATA_4_HI_ROOT / "q_frac_ref" / (to + "_ncm") / "seg" / "TJU" / f"{cell_f.stem}.pkl"
old = pd.read_pickle(old_p).assign(_dir=lambda x: x.seg_name.str[:3])
key = ["cycle", "_dir", "q_frac_lo", "q_frac_hi"]
m = new.merge(old, on=key, how="outer", suffixes=("_n", "_o"), indicator=True)
check("C1 세그먼트 위치 1:1 대응(옛 nf와 같은 사이클·방향·q_frac)", (m["_merge"] == "both").all() and len(new) == len(old),
      f"셀 {cell_f.stem}, 새 {len(new)} / 옛 {len(old)}")
morph = [f"morph_{c}_{k}" for c in ("vt", "vq", "ve") for k in ("dtw", "frec")]
his = [c for c in old.columns if c in new.columns and c not in key + morph and c.startswith(("stat_", "diff_", "lfp_"))]
both = m[m["_merge"] == "both"]
dmax = max(float(np.nanmax(np.abs(both[f"{c}_n"].astype(float) - both[f"{c}_o"].astype(float)))) if both[f"{c}_n"].notna().any() else 0.0
           for c in his)
check(f"C2 형태 외 HI {len(his)}개 값 동일", dmax < 1e-9, f"최대 차이 {dmax:.1e}")
slots = new.groupby(["cycle", "_dir"]).size()
check("C3 사이클·방향당 세그먼트 ≤ 6, 대부분 6", slots.max() == 6 and (slots == 6).mean() > 0.9,
      f"6개인 비율 {(slots == 6).mean() * 100:.1f}%")
# 형태 HI 기준: 같은 방향·같은 슬롯의 첫 유효 세그먼트는 거리 0, 슬롯마다 따로
zero_ok, n_slot = True, 0
for (d, lo), g in new.sort_values("cycle").groupby(["_dir", "q_frac_lo"]):
    g = g[g["morph_vq_dtw"].notna()]
    if len(g):
        n_slot += 1
        zero_ok &= float(g["morph_vq_dtw"].iloc[0]) == 0.0
first_dir = new.sort_values("cycle").groupby("_dir")["morph_vq_dtw"].apply(lambda s: int((s == 0).sum()))
check("C4 형태 HI BOL 기준 = 같은 방향·같은 슬롯의 첫 세그먼트", zero_ok and n_slot == 12 and (first_dir >= 6).all(),
      f"슬롯 {n_slot}개, 거리 0인 행(방향별) {first_dir.to_dict()}")
mo = (~np.isclose(both["morph_vq_dtw_n"], both["morph_vq_dtw_o"], equal_nan=True)).mean()
check("C5 형태 HI는 옛 nf(sf 값 덮어씀)와 달라짐", mo > 0, f"vq_dtw 바뀐 비율 {mo * 100:.0f}%")

# ---------------- D. 모델·손실 ----------------
from test import _resolve_run_and_config, _build_dataset_and_kernel, _build_and_load_model, _load_checkpoint, _build_shared_mask
from models.scr_model import SCRModel
from training.scr_loss import SCRLoss
P.ACTIVE_DATA_DIR = None; P.ACTIVE_SEG_DATA_DIR = None; P.ACTIVE_KERNEL_FEATURES_PKL = ""; P.ACTIVE_COMBINED_REDUNDANCY_JSON = ""
nf_run = _resolve_run_and_config(glob.glob(R + "/model_lib/results/p1v2_runs/1202_1342_*")[0])   # 옛 TJU nf
data = _build_dataset_and_kernel(nf_run.cfg, nf_run.summary)
NEWM = {**nf_run.cfg["model"], "direction_gate_only": True, "drop_probe_from_regression": True, "probe_union_into_scen": False}
def build(mc=NEWM, probe=False, shared=None, seed=0):
    torch.manual_seed(seed)
    return SCRModel(d_probe=mc["d_probe"], d_head=mc["d_head"], dropout=mc["dropout"], spec=data.spec, with_probe_mlp=probe,
                    model_cfg=mc, shared_hi_mask=shared, kernel_hi_counts=None, kernel_hi_costs=None,
                    redundancy_mask=None, probe_redundancy_mask=None)
m = build()
names = [n for n, _ in m.named_parameters()]
check("D1 probe 게이트·분류기 파라미터 없음, 게이트 2개", not any("probe" in n for n in names) and len(m.scen_gates) == 2
      and m.probe_mlp is None, f"게이트 파라미터 {[n for n in names if 'gate' in n]}")
bads = [("분류기", dict(probe=True)), ("공유 게이트", dict(shared=torch.zeros(63, dtype=torch.bool).index_fill_(0, torch.tensor([0, 1]), True))),
        ("합집합", dict(mc={**NEWM, "probe_union_into_scen": True, "drop_probe_from_regression": False}))]
for nm, kw in bads:
    try:
        build(**kw); check(f"D2 잘못된 조합 거부: {nm}", False)
    except ValueError:
        check(f"D2 잘못된 조합 거부: {nm}", True)
g = torch.Generator().manual_seed(0)
idx = torch.randperm(len(data.test_ds), generator=g)[:1024]
B = {k: getattr(data.test_ds, k)[idx] for k in ("x_hi", "nan_mask", "direction", "scen_idx", "cap_init", "target", "level")}
check("D3 scen_idx = 방향(충전 0, 방전 1)", bool(((B["direction"] > 0) == (B["scen_idx"] == 0)).all()))
m.eval()
with torch.no_grad():
    out = m(B)
    y0 = out["cap_pred"].clone()
    m.scen_gates[0].log_alpha.data.fill_(-10.0)   # 충전 게이트 전부 닫기
    y1 = m(B)["cap_pred"]
ch = B["direction"] > 0
check("D4 충전 게이트를 닫으면 충전 행만 바뀜", float((y0 - y1)[ch].abs().max()) > 0 and float((y0 - y1)[~ch].abs().max()) == 0.0)
check("D5 probe 출력 0, 분류 logit 0", float(out["probe_z"].abs().max()) == 0 and float(out["level_logits"].abs().max()) == 0)
m = build(); m.train()
lf = SCRLoss(lambda_scen=0.0, lambda_l0=1e-4, l0_norm_constant=None)
with torch.no_grad():
    for i, gt in enumerate(m.scen_gates): gt.log_alpha.data.uniform_(-2, 2, generator=torch.Generator().manual_seed(i))
l0 = float(lf._l0_penalty(m))
manual = float(sum(gt.gate_prob().sum() for gt in m.scen_gates)) / 2
check("D6 L0 = 방향 게이트 2개 확률 합 / 2", abs(l0 - manual) < 1e-4 * manual, f"{l0:.4f} vs {manual:.4f}")
lf6 = SCRLoss(lambda_scen=0.0, lambda_l0=1e-4, l0_norm_constant=6)
check("D7 옛 정규화(6) 대비 3배", abs(l0 / float(lf6._l0_penalty(m)) - 3) < 1e-4)
out = m(B); L_ = lf(out, B, m); L_["total"].backward()
gs = sum(float(p.grad.abs().sum()) for p in m.scen_gates.parameters())
check("D8 손실 역전파 → 방향 게이트 그래디언트, CE 0", gs > 0 and float(L_["ce"]) == 0, f"grad {gs:.2e}")

# ---------------- E. 학습·저장·평가 경로 ----------------
import train as T
from utils.gate_io import _save_effective_regression_his
from pathlib import Path
from plot import _plot_gate_probs
sat = T._gate_saturation_fraction(m)
check("E1 게이트 포화도 집계(probe 없이)", 0 <= sat <= 1, f"{sat:.3f}")
with tempfile.TemporaryDirectory() as td:
    hcols = {s: [f"hi_{i}" for i in range(63)] for s in range(2)}
    _save_effective_regression_his(m, Path(td) / "eff.json", hcols)
    e = json.load(open(os.path.join(td, "eff.json"), encoding="utf-8"))
    T._save_scen_masks_with_shared(m, Path(td) / "reg.json", hcols)
    _plot_gate_probs(m, Path(td) / "g.png", [f"hi_{i}" for i in range(63)], 10, 10, 25)
    check("E2 회귀 HI 저장: 방향 모드, 게이트 2개", e.get("mode") == "direction" and sum(k.endswith("_seg_name") for k in e) == 2
          and os.path.exists(os.path.join(td, "g.png")), f"mode={e.get('mode')}")
m.eval()
cfg2 = copy.deepcopy(nf_run.cfg); cfg2["model"] = NEWM; cfg2["loss"]["lambda_scen"] = 0.0
m2 = _build_and_load_model(cfg2, data, None, torch.device("cpu"), {"model_state": {k: v.clone() for k, v in m.state_dict().items()}})
with torch.no_grad():
    d = float((m2(B)["cap_pred"] - m(B)["cap_pred"]).abs().max())
check("E3 저장 → test.py 로더 재구성(strict) 같은 출력, 분류기 없음", d == 0 and m2.probe_mlp is None, f"max|Δ|={d:.1e}")
from evaluation.scr_evaluator import SCREvaluator
try:
    ev = SCREvaluator(model=m2, normalizer=data.norm, device=torch.device("cpu"), figures_dir=Path(tempfile.mkdtemp()))
    res = ev.evaluate_modes(data.test_ds, modes=("oracle",), batch_size=4096)
    check("E4 평가기 oracle 모드", "oracle" in res and np.isfinite(res["oracle"]["capacity"]["rmse"]),
          f"rmse(무작위 가중치) {res['oracle']['capacity']['rmse'] * 100:.2f}")
except Exception as ex:   # 생성자 시그니처가 다르면 E2E 스모크에서 확인
    check("E4 평가기 oracle 모드", False, repr(ex)[:200])

# ---------------- F. 기존 체크포인트 재현 ----------------
for rid, tag in (("1126_0246", "TJU sz(scen)"), ("1202_1342", "TJU nf(옛 noscen)")):
    run = _resolve_run_and_config(glob.glob(R + f"/model_lib/results/p1v2_runs/{rid}_*")[0])
    dt = _build_dataset_and_kernel(run.cfg, run.summary)
    sh = _build_shared_mask(dt.spec, run.summary)
    mo_ = _build_and_load_model(run.cfg, dt, sh, run.device, _load_checkpoint(run.run_dir).ckpt)
    ds = dt.test_ds
    bb = {k: getattr(ds, k).to(run.device) for k in ("x_hi", "nan_mask", "direction", "scen_idx", "cap_init")}
    with torch.no_grad():
        p = mo_.predict(bb)["cap_pred"].cpu().numpy()
    r = float(np.sqrt(((p - ds.target.numpy()) ** 2).mean()) * 100)
    met = json.load(open(run.run_dir / "metrics" / "metrics.json", encoding="utf-8"))["test"]["oracle"]["capacity"]["rmse"] * 100
    check(f"F 기존 체크포인트 oracle 재현 {tag}", abs(r - met) < 1e-3 and not mo_.direction_gate_only, f"{r:.4f} vs {met:.4f}")

# ---------------- G. 스윕 패치 ----------------
orig = open(PP, encoding="utf-8").read()
for c in NS.CELLS:
    for ds in NS.DATASETS:
        t = NS.patch_train(orig, NS.make_cfg(c, ds))
        ns = {}
        ok = ('"direction_gate_only": True' in t and 'ACTIVE_INTERACTION_JSON = ""' in t and "FIXED_L0_NORM_CONSTANT = None" in t
              and f"ACTIVE_LAMBDA_L0_OVERRIDE = {NS.CELLS[c][0]!r}" in t and '"lambda_scen": 0.0' in t
              and (ds != "TJU" or '+ "_ncm")' in t))
        if ds == "MIT" or not ok:
            check(f"G 스윕 패치 {c}/{ds}", ok, NS.make_cfg(c, ds)["tag"])
check("H parameters.py 안 바뀜", hashlib.md5(open(PP, "rb").read()).hexdigest() == h0)
print(f"\n총 {len(RES)}개, 실패 {sum(not ok for _, ok in RES)}개")
sys.exit(1 if any(not ok for _, ok in RES) else 0)
