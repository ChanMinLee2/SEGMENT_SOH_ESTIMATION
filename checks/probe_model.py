"""checks/probe_model.py — 현재 코드로 모델 단위 관측값을 만들어 .pt로 저장(하위 프로세스로 실행).

사용: python checks/probe_model.py <out.pt> <stage>

관측값
  unit[variant] : 고정 seed 합성 배치에서 파라미터 이름·값, train/eval 순전파, 손실 3항, 그래디언트,
                  L0 수기 계산(Σ gate_prob / n_scenarios), regression_effective_masks
  ckpt[run]     : 단계 0 run 체크포인트 strict 로드 결과, state_dict 키, effective HI 목록
  legacy[name]  : 옛(시나리오·분류기) 설정을 줬을 때 오류가 나는지와 메시지

생성자 인자는 inspect.signature로 걸러서 넘긴다 — 제거 단계에서 사라진 인자(기본값이 '끔'이었던 것)를
같은 스크립트로 계속 쓸 수 있게 하기 위함.
"""

from __future__ import annotations

import copy
import inspect
import sys
import traceback
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lib as L  # noqa: E402

from utils.hi_schema import N_HI  # noqa: E402
from models.gated_soh_model import GatedSOHModel  # noqa: E402
from training.loss import GatedSOHLoss  # noqa: E402
from common.scenario import get_segmenter  # noqa: E402

torch.set_num_threads(4)


def _filtered(fn, kw: dict) -> dict:
    sig = inspect.signature(fn).parameters
    return {k: v for k, v in kw.items() if k in sig}


def _spec(cfg: dict):
    ax = cfg["scenario"]["axis"]
    return get_segmenter(ax, {ax: cfg["scenario"]["axis_config"]}).get_spec()


def build_model(model_cfg: dict, spec) -> GatedSOHModel:
    kw = dict(d_probe=model_cfg.get("d_probe", 64), d_head=model_cfg["d_head"], dropout=model_cfg["dropout"],
              spec=spec, model_cfg=dict(model_cfg))
    return GatedSOHModel(**_filtered(GatedSOHModel.__init__, kw))


def build_loss(model: GatedSOHModel, **kw) -> GatedSOHLoss:
    base = dict(lambda_scen=0.0, lambda_l0=1e-3)
    base.update(kw)
    if getattr(model, "hl_gauss", False):
        base.update(hl_edges=model.hl_edges.cpu(), hl_sigma=model.hl_sigma_cfg, hl_scale=model.hl_scale_cfg)
    return GatedSOHLoss(**_filtered(GatedSOHLoss.__init__, base))


def synth_batch(spec, B: int = 96) -> dict:
    g = torch.Generator().manual_seed(1234)
    direction = torch.where(torch.rand(B, generator=g) < 0.5, 1.0, -1.0)
    charge = set(spec.charge_scenario_ids)
    chg_id = spec.charge_scenario_ids[0]
    dis_id = spec.discharge_scenario_ids[0]
    scen_idx = torch.tensor([chg_id if d > 0 else dis_id for d in direction.tolist()], dtype=torch.long)
    assert all((int(s) in charge) == (d > 0) for s, d in zip(scen_idx, direction.tolist()))
    return {
        "x_hi": torch.randn(B, N_HI, generator=g),
        "nan_mask": (torch.rand(B, N_HI, generator=g) > 0.05).float(),
        "direction": direction,
        "level": torch.zeros(B, dtype=torch.long),
        "scen_idx": scen_idx,
        "target": 0.8 + 0.2 * torch.rand(B, generator=g),
        "cap_init": torch.randn(B, generator=g),
        "q_ref": torch.randn(B, generator=g),
    }


# R9에서 지운 기능(q_ref 입력·HL-Gauss·비용 가중 L0/SOH 구간 가중)을 쓰는 변형 — R9부터 만들지 않는다
# (check_removal.py STAGE_SPEC["R9"]["variants_gone"]과 같은 목록).
_GONE_R9 = {"mlp_socref", "transformer_hl", "transformer_lossopts"}


def variants(base_cfg: dict, stage: str = "R0") -> dict:
    m = base_cfg["model"]
    out = {}

    def v(name, loss_kw=None, **upd):
        mc = copy.deepcopy(m)
        mc.update(upd)
        out[name] = (mc, loss_kw or {})

    v("transformer")
    v("mlp", regression_model="mlp")
    v("resnet_tab", regression_model="resnet_tab")
    v("i_transformer", regression_model="i_transformer")
    v("transformer_category", tr_hi_tokens="category")
    v("transformer_cls", tr_readout="cls")
    v("transformer_attnoff", tr_attn_off=True)
    v("mlp_socref", regression_model="mlp", soc_ref_to_regression=True)
    v("transformer_hl", reg_loss="hl_gauss", hl_min=0.70, hl_max=1.05, hl_n_bins=70, hl_sigma=0.00375,
      hl_loss_scale=0.03)
    v("transformer_lossopts", loss_kw=dict(l0_norm_constant=6, hi_cost_weighted=True,
                                           soh_bin_edges=[0.85, 0.9, 0.95],
                                           soh_bin_weights=[2.0, 1.5, 1.0, 0.5]))
    if L.stage_idx(stage) >= 9:
        out = {k: v for k, v in out.items() if k not in _GONE_R9}
    return out


def unit_probe(base_cfg: dict, spec, stage: str = "R0") -> dict:
    res = {}
    batch = synth_batch(spec)
    for name, (mc, loss_kw) in variants(base_cfg, stage).items():
        torch.manual_seed(0)
        model = build_model(mc, spec)
        if mc.get("reg_loss") == "hl_gauss":
            model.hl_sigma_cfg, model.hl_scale_cfg = mc["hl_sigma"], mc["hl_loss_scale"]
        # 게이트를 0이 아닌 값으로(학습된 상태처럼) — 결정적
        with torch.no_grad():
            g = torch.Generator().manual_seed(7)
            for gate in model.scen_gates:
                gate.log_alpha.copy_(torch.randn(gate.log_alpha.shape, generator=g) * 2.0)
        loss_fn = build_loss(model, **loss_kw)
        params = {k: p.detach().clone() for k, p in model.named_parameters()}
        model.train()
        torch.manual_seed(1)
        out = model(batch)
        losses = loss_fn(out, batch, model)
        model.zero_grad()
        losses["total"].backward()
        grads = {k: (p.grad.detach().clone() if p.grad is not None else None) for k, p in model.named_parameters()}
        with torch.no_grad():
            l0_hand = sum(g_.gate_prob().sum() for g_ in model.scen_gates)
            norm = loss_kw.get("l0_norm_constant") or model.n_scenarios
            if loss_kw.get("hi_cost_weighted"):
                l0_hand = sum((loss_fn.cost_vec * g_.gate_prob()).sum() for g_ in model.scen_gates)
            l0_hand = float(l0_hand / norm)
        model.eval()
        with torch.no_grad():
            out_eval = model(batch)
            eff = model.regression_effective_masks().detach().clone()
        res[name] = {
            "param_names": sorted(params), "params": params,
            "buffers": sorted(k for k, _ in model.named_buffers()),
            "state_keys": sorted(model.state_dict().keys()),
            "train_cap_pred": out["soh_pred"].detach().clone(),
            "eval_cap_pred": out_eval["soh_pred"].detach().clone(),
            "scen_z_train": out["scen_z"].detach().clone(),
            "out_keys": sorted(out.keys()),
            "loss": {k: float(losses[k].detach()) for k in ("total", "mse", "l0")},
            "loss_keys": sorted(losses.keys()),
            "l0_hand": l0_hand,
            "grads": grads,
            "eff": eff,
        }
    return res


def ckpt_probe() -> dict:
    res = {}
    for run in L.STAGE0_RUNS:
        d = L.STAGE0_BASE / run
        cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
        spec = _spec(cfg)
        r = {}
        try:
            model = build_model(cfg["model"], spec)
            sd = torch.load(d / "checkpoints" / "best_by_saturation.pt", map_location="cpu")["model_state"]
            model.load_state_dict(sd, strict=True)
            model.eval()
            eff = model.regression_effective_masks()
            r["ok"] = True
            r["state_keys"] = sorted(model.state_dict().keys())
            r["ckpt_keys"] = sorted(sd.keys())
            r["eff"] = {s: eff[s].nonzero().squeeze(1).tolist() for s in range(model.n_scenarios)}
        except Exception as e:  # noqa: BLE001
            r["ok"] = False
            r["error"] = f"{type(e).__name__}: {e}"
            r["trace"] = traceback.format_exc()[-1500:]
        res[run] = r
    return res


def legacy_probe(base_cfg: dict, spec, stage: str = "R0") -> dict:
    """옛 설정 거부(U5). R1 이후에는 오류가 나야 정상, R0에서는 정보용."""
    res = {}
    cases = {
        "dir_gate_off": dict(direction_gate_only=False),
        "probe_into_regression": dict(drop_probe_from_regression=False),
        "union": dict(probe_union_into_scen=True, drop_probe_from_regression=False),
        "l0_separate": dict(l0_separate=True),
    }
    if L.stage_idx(stage) >= 9:   # R9에서 지운 모델 토글을 켠 옛 설정
        cases["soc_ref"] = dict(regression_model="mlp", soc_ref_to_regression=True)
        cases["hl_gauss"] = dict(reg_loss="hl_gauss", hl_min=0.70, hl_max=1.05, hl_n_bins=70)
    for name, upd in cases.items():
        mc = copy.deepcopy(base_cfg["model"])
        mc.update(upd)
        try:
            build_model(mc, spec)
            res[name] = {"raised": False}
        except Exception as e:  # noqa: BLE001
            res[name] = {"raised": True, "type": type(e).__name__, "msg": str(e)}
    return res


def main() -> None:
    out_path = Path(sys.argv[1])
    stage = sys.argv[2] if len(sys.argv) > 2 else "R0"
    base_cfg = yaml.safe_load((L.STAGE0_BASE / L.TJU_RUN / "config.yaml").read_text(encoding="utf-8"))
    spec = _spec(base_cfg)
    result = {
        "n_hi": N_HI,
        "unit": unit_probe(base_cfg, spec, stage),
        "ckpt": ckpt_probe(),
        "legacy": legacy_probe(base_cfg, spec, stage),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, out_path)
    print(f"[probe] saved {out_path}")
    for run, r in result["ckpt"].items():
        print(f"[probe] ckpt {run[:9]}: {'ok' if r['ok'] else r['error']}")


if __name__ == "__main__":
    main()
