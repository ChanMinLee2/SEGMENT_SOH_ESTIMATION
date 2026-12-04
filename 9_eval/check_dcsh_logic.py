"""dc / sh / dcsh 로직 검증 (2026-12-03). 학습 없이 체크포인트·데이터만 사용. parameters.py는 읽기만 한다."""
import os, sys, glob, ast, hashlib, copy, tempfile
os.environ["SOH_EXCLUDE_STAT_LEAK"] = "1"; os.environ["SOH_EXCLUDE_DQDV_LEAK"] = "1"
R = r"C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION"
sys.path[:0] = [R, R + r"\8_train", R + r"\9_eval", R + r"\model_lib"]
import torch, numpy as np
PP = R + r"\parameters.py"
h0 = hashlib.md5(open(PP, "rb").read()).hexdigest()
import parameters as P
from test import _resolve_run_and_config, _load_checkpoint, _build_dataset_and_kernel, _build_shared_mask, _build_and_load_model
from models.scr_model import SCRModel
from training.scr_loss import SCRLoss
import run_struct_sweep as S

RES = []
def check(name, ok, info=""):
    RES.append((name, bool(ok))); print(f"[{'PASS' if ok else 'FAIL'}] {name}  {info}")

# ---------- T1 parameters 패치 ----------
orig = open(PP, encoding="utf-8").read()
def model_dict(text):
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == "probe_union_into_scen" for k in node.keys):
            out = {}
            for k, v in zip(node.keys, node.values):
                try: out[k.value] = ast.literal_eval(v)
                except Exception: out[k.value] = "<expr>"
            return out
want = {"sz": {}, "dc": S._DC, "sh": {"scen_head_embed": True}, "dcsh": {**S._DC, "scen_head_embed": True}}
base_md = model_dict(orig)
for cell, over in want.items():
    for ds in ("MIT", "HUST", "TJU"):
        cfg = S.make_cfg(cell, ds, 42)
        txt = S.patch_params(orig, cfg)
        md = model_dict(txt)
        exp = {**base_md, **over}
        bad = {k: (md.get(k), v) for k, v in exp.items() if md.get(k) != v}
        extra = set(md) - set(exp)
        n_dup = max(txt.count(f'"{k}":') for k in ("scen_head_embed", "l0_separate", "drop_probe_from_regression"))
        if ds == "MIT" or bad or extra:
            check(f"T1 패치 {cell}/{ds}", not bad and not extra and n_dup <= 2,
                  f"tag={cfg['tag'][-12:]} 바뀐키={ {k: md[k] for k in over} } 불일치={bad} 여분={extra}")
check("T1 sz 칸은 기본값 그대로(새 키 없음)", "scen_head_embed" not in model_dict(S.patch_params(orig, S.make_cfg("sz", "MIT", 42))) or
      model_dict(S.patch_params(orig, S.make_cfg("sz", "MIT", 42))).get("scen_head_embed") in (None, False))

# ---------- 공통 데이터(TJU sz 기준 run) ----------
P.ACTIVE_DATA_DIR = None; P.ACTIVE_SEG_DATA_DIR = None; P.ACTIVE_KERNEL_FEATURES_PKL = ""; P.ACTIVE_COMBINED_REDUNDANCY_JSON = ""
run = _resolve_run_and_config(glob.glob(R + r"\model_lib\results\p1v2_runs\1126_0246_*")[0])
data = _build_dataset_and_kernel(run.cfg, run.summary); shm = _build_shared_mask(data.spec, run.summary)
KEYS = ("x_hi", "nan_mask", "direction", "scen_idx", "cap_init", "target", "level")
def batch(ds, idx): return {k: getattr(ds, k)[idx] for k in KEYS if hasattr(ds, k)}
g = torch.Generator().manual_seed(0)
B = batch(data.test_ds, torch.randperm(len(data.test_ds), generator=g)[:1024])
NS = data.spec.n_scenarios if hasattr(data.spec, "n_scenarios") else int(data.test_ds.scen_idx.max()) + 1
lc = run.cfg["loss"]
def build(over, seed=0):
    torch.manual_seed(seed)
    mc = {**run.cfg["model"], **over}
    return SCRModel(d_probe=mc["d_probe"], d_head=mc["d_head"], dropout=mc["dropout"], spec=data.spec,
                    with_probe_mlp=lc.get("lambda_scen", 0) > 0, model_cfg=mc, shared_hi_mask=shm,
                    kernel_hi_counts=data.kernel_hi_counts, kernel_hi_costs=data.kernel_costs_by_scen,
                    redundancy_mask=data.redundancy_mask, probe_redundancy_mask=data.probe_redundancy_mask), mc
def loss_fn(): return SCRLoss(lambda_scen=lc["lambda_scen"], lambda_l0=lc["lambda_l0"], l0_norm_constant=lc.get("l0_norm_constant", 6))
probe_gates = lambda m: [m.charge_probe_gate, m.discharge_probe_gate]
scen_params = lambda m: [p for n, p in m.named_parameters() if "scen_gates" in n or n.startswith("shared_gate")]
gsum = lambda ps: sum(float(p.grad.abs().sum()) for p in ps if p.grad is not None)

# ---------- T2 생성·잘못된 조합 ----------
for name in ("sz", "dc", "sh", "dcsh"):
    m, _ = build(want[name])
    emb = getattr(m.cap_head, "scen_embeds", None)
    info = f"l0_separate={m.l0_separate} drop_probe={m.drop_probe_from_regression} union={m.probe_union_into_scen} embeds={None if emb is None else len(emb)}"
    ok = (m.scen_head_embed == ("sh" in name)) and (m.l0_separate == name.startswith("dc"))
    if emb is not None:
        ok &= len(emb) == NS and all(torch.equal(emb[0].weight, e.weight) and torch.equal(emb[0].bias, e.bias) for e in emb)
    check(f"T2 생성 {name}", ok, info)
try: build({"l0_separate": True}); check("T2 l0_separate+union 거부", False)
except ValueError: check("T2 l0_separate+union 거부", True)

# ---------- T3 dc: 회귀가 probe 게이트와 무관 ----------
for name in ("sz", "dc"):
    m, _ = build(want[name]); m.eval()
    with torch.no_grad():
        # 초기 게이트는 전부 열림 → 합집합에선 scen이 열려 있어 probe 효과가 안 보임. scen 절반을 닫고 비교
        for p in scen_params(m): p.data[::2] = -10.0
        y0 = m(B)["cap_pred"].clone()
        for gt in probe_gates(m): gt.log_alpha.data.fill_(-10.0)   # probe 전부 닫기
        y1 = m(B)["cap_pred"]
    d = float((y0 - y1).abs().max())
    check(f"T3 probe 게이트 뒤집기 → 회귀 변화 ({name})", (d == 0.0) if name == "dc" else (d > 0), f"max|Δ|={d:.3e}")

# ---------- T4 그래디언트 경로 ----------
for name in ("sz", "dc", "dcsh"):
    m, _ = build(want[name]); m.train()
    out = m(B); ((out["cap_pred"] - B["target"]) ** 2).mean().backward()
    gp, gs = gsum([p for gt in probe_gates(m) for p in gt.parameters()]), gsum(scen_params(m))
    check(f"T4 MSE→probe 게이트 ({name})", (gp == 0.0) if name.startswith("dc") else (gp > 0), f"probe {gp:.3e} scen {gs:.3e}")
    m.zero_grad(); out = m(B)
    torch.nn.functional.cross_entropy(out["level_logits"], B["level"]).backward()
    gp2, gs2 = gsum([p for gt in probe_gates(m) for p in gt.parameters()]), gsum(scen_params(m))
    check(f"T4 CE→probe만 ({name})", gp2 > 0 and gs2 == 0.0, f"probe {gp2:.3e} scen {gs2:.3e}")

# ---------- T5 L0 공식 ----------
m, _ = build(want["dc"]); lf = loss_fn()
with torch.no_grad():
    for gt in m.scen_gates: gt.log_alpha.data.fill_(0.5)
    for gt in probe_gates(m): gt.log_alpha.data.fill_(0.5)
    l_sep = float(lf._l0_penalty(m)); m.l0_separate = False; l_uni = float(lf._l0_penalty(m)); m.l0_separate = True
    # scen 게이트(공유 포함)를 사실상 닫으면 두 식이 같아야 함
    for p in scen_params(m): p.data.fill_(-30.0)
    l_sep0 = float(lf._l0_penalty(m)); m.l0_separate = False; l_uni0 = float(lf._l0_penalty(m)); m.l0_separate = True
check("T5 분리 L0 > 합집합 L0 (같은 확률)", l_sep > l_uni, f"sep {l_sep:.2f} union {l_uni:.2f} 비 {l_sep / l_uni:.2f}")
check("T5 scen 닫으면 두 식 일치", abs(l_sep0 - l_uni0) < 1e-3 * max(1, l_uni0), f"sep {l_sep0:.3f} union {l_uni0:.3f}")
m2, _ = build(want["sz"]); lf2 = loss_fn()
check("T5 sz는 기존 식(합집합) 사용", m2.l0_separate is False)

# ---------- T6 sh: 시나리오별 투영 ----------
for name in ("sh", "dcsh"):
    m, _ = build(want[name]); m.eval()
    with torch.no_grad():
        y = m(B)["cap_pred"].clone()
        Bs = dict(B); Bs["scen_idx"] = (B["scen_idx"] + 1) % NS
        same_init = float((y - m(Bs)["cap_pred"]).abs().max())
        k = int(B["scen_idx"].mode().values)
        m.cap_head.scen_embeds[k].weight.add_(0.05 * torch.randn_like(m.cap_head.scen_embeds[k].weight))
        y2 = m(B)["cap_pred"]; sel = B["scen_idx"] == k
        dk, dother = float((y2 - y)[sel].abs().max()), float((y2 - y)[~sel].abs().max())
    # 같은 초기화 → 시나리오 바꿔도 회귀 입력 게이트만 다름. 헤드 투영 영향만 보려면 게이트가 같은 경우 비교 필요 → 아래 T6b
    check(f"T6 {name} embeds[{k}]만 바꾸면 그 시나리오 행만 변함", dk > 0 and dother == 0.0, f"Δ자기 {dk:.3e} Δ나머지 {dother:.3e}")
    # T6b 같은 초기화면 기존(공유 투영) 모델과 출력 동일
    base_over = {k2: v for k2, v in want[name].items() if k2 != "scen_head_embed"}
    mb, _ = build(base_over); mb.eval(); ms, _ = build(want[name]); ms.eval()
    sd = ms.state_dict(); sdb = mb.state_dict()
    for key in sd:
        if ".scen_embeds." in key: sd[key] = sdb[key.replace(".scen_embeds." + key.split(".scen_embeds.")[1].split(".")[0] + ".", ".scen_embed.")].clone()
        elif key in sdb: sd[key] = sdb[key].clone()
    ms.load_state_dict(sd)
    with torch.no_grad(): dd = float((ms(B)["cap_pred"] - mb(B)["cap_pred"]).abs().max())
    check(f"T6b {name} 같은 가중치면 공유 투영 모델과 동일", dd < 1e-6, f"max|Δ|={dd:.2e}")

# ---------- T7 sh 그래디언트 격리 ----------
m, _ = build(want["dcsh"]); m.train()
k = int(B["scen_idx"].mode().values); sel = B["scen_idx"] == k
Bk = {kk: v[sel] for kk, v in B.items()}
out = m(Bk); ((out["cap_pred"] - Bk["target"]) ** 2).mean().backward()
gk = [gsum(list(e.parameters())) for e in m.cap_head.scen_embeds]
check("T7 시나리오 k만 있는 배치 → embeds[k]만 그래디언트", gk[k] > 0 and sum(g_ for i, g_ in enumerate(gk) if i != k) == 0.0,
      "grad " + " ".join(f"{x:.1e}" for x in gk))

# ---------- T8 hard 라우팅: scen_idx 바꾸면 헤드 투영도 바뀜 ----------
m, _ = build(want["dcsh"]); m.eval()
with torch.no_grad():
    for i, e in enumerate(m.cap_head.scen_embeds): e.weight.add_(0.05 * i)
    Bw = dict(B); Bw["scen_idx"] = (B["scen_idx"] + 1) % NS
    dh = float((m(B)["cap_pred"] - m(Bw)["cap_pred"]).abs().max())
check("T8 예측 시나리오가 헤드 투영을 고름(평가기는 scen_idx를 예측값으로 교체: scr_evaluator.py:157)", dh > 0, f"max|Δ|={dh:.3e}")

# ---------- T9 저장 → test.py 로더 재구성 ----------
for name in ("dc", "sh", "dcsh"):
    m, mc = build(want[name], seed=1); m.eval()
    with torch.no_grad():
        if m.scen_head_embed:
            for i, e in enumerate(m.cap_head.scen_embeds): e.weight.add_(0.01 * i)
        y = m(B)["cap_pred"]
    cfg2 = copy.deepcopy(run.cfg); cfg2["model"] = mc
    m2 = _build_and_load_model(cfg2, data, shm, torch.device("cpu"), {"model_state": {k: v.clone() for k, v in m.state_dict().items()}})
    with torch.no_grad(): d = float((m2(B)["cap_pred"] - y).abs().max())
    check(f"T9 저장·재구성 ({name}) strict 로드 + 같은 출력", d == 0.0, f"max|Δ|={d:.1e}")

# ---------- T10 기존 체크포인트 재현(기본값 꺼짐) ----------
import json
ck = _load_checkpoint(run.run_dir); dev = run.device
mo = _build_and_load_model(run.cfg, data, shm, dev, ck.ckpt)
ds = data.test_ds
bb = {k: getattr(ds, k).to(dev) for k in ("x_hi", "nan_mask", "direction", "scen_idx", "cap_init")}
with torch.no_grad(): p = mo.predict(bb)["cap_pred"].cpu().numpy()
r = float(np.sqrt(((p - ds.target.numpy()) ** 2).mean()) * 100)
met = json.load(open(run.run_dir / "metrics" / "metrics.json", encoding="utf-8"))["test"]["oracle"]["capacity"]["rmse"] * 100
check("T10 기존 TJU sz 체크포인트 oracle 재현", abs(r - met) < 1e-3 and not mo.scen_head_embed and not mo.l0_separate, f"{r:.4f} vs {met:.4f}")

# ---------- T11 짧은 학습 스모크(train 셀 일부, 60 step) ----------
tr = data.train_ds
for name in ("dc", "sh", "dcsh"):
    m, _ = build(want[name]); m.train(); lf = loss_fn()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3); g2 = torch.Generator().manual_seed(1); first = last = None
    for step in range(60):
        b = batch(tr, torch.randint(0, len(tr), (512,), generator=g2))
        L = lf(m(b), b, m); opt.zero_grad(); L["total"].backward(); opt.step()
        v = float(L["mse"]); first = v if first is None else first; last = v
    fin = all(torch.isfinite(p_).all() for p_ in m.parameters())
    div = ""
    if m.scen_head_embed:
        w = [e.weight for e in m.cap_head.scen_embeds]; div = f" embeds 갈라짐 {float((w[0] - w[1]).abs().max()):.2e}"
    check(f"T11 학습 스모크 {name}", fin and last < first, f"mse {first:.4f}→{last:.4f} l0 {float(L['l0']):.1f}{div}")

check("T12 parameters.py 안 바뀜", hashlib.md5(open(PP, "rb").read()).hexdigest() == h0)
n_f = sum(not ok for _, ok in RES)
print(f"\n총 {len(RES)}개, 실패 {n_f}개")
