"""
9_eval/scenario_gate_diag.py — 시나리오 게이트 진단(2026-12-02, 시나리오 검증 인포그래픽 A1~A3).

질문: union 모드에서 시나리오 게이트가 방향 게이트와 다른 서브셋을 고르는가?

run마다 최종 체크포인트의 log_alpha만 읽는다(재학습·추론 없음). 평가 모드에서 게이트가
열리는 조건은 log_alpha > logit(1/12)(plot_hi_selection_split.py 참고).

A1  co_open      방향 게이트가 연 (시나리오, HI) 칸 중 시나리오 게이트도 연 비율
    scen_new     방향 게이트가 닫은 칸 중 시나리오 게이트가 연 비율
    scen_only    시나리오별 "시나리오 게이트로만" 회귀 입력에 들어간 HI 수(배제 마스크 반영 X —
                 kernel off·배제 끔 run 기준이라 동일; 배제 run은 상한)
A2  위 값을 λ_L0와 함께 기록 → λ에 따라 시나리오 차별화가 생기는지
A3  rank_rho     같은 방향 세 시나리오의 시나리오 게이트 log_alpha 순위 상관(specific HI만;
                 공유 HI는 정의상 같으므로 제외), 세 쌍 평균
    jac_open     같은 방향 시나리오끼리 시나리오 게이트 열린 집합(specific HI)의 Jaccard 평균

출력: model_lib/results/p1v2_runs/_struct_1201/scen_diag.json
사용: python 9_eval/scenario_gate_diag.py [run 접두 glob ...]   (기본: hi63 scen 6시나리오 run 전부)
"""

from __future__ import annotations

import json
import math
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import yaml

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "model_lib" / "results" / "p1v2_runs"
OUT = RUNS / "_struct_1201" / "scen_diag.json"
TH = math.log(1 / 11)  # logit(1/12)


def _rank(a: np.ndarray) -> np.ndarray:
    r = np.empty(len(a))
    r[np.argsort(a, kind="mergesort")] = np.arange(len(a))
    return r


def _spearman(a, b) -> float:
    ra, rb = _rank(np.asarray(a)), _rank(np.asarray(b))
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def diag(d: Path) -> dict | None:
    ck = d / "checkpoints" / "best_by_saturation.pt"
    met = d / "metrics" / "metrics.json"
    if not ck.exists() or not met.exists():
        return None
    spec = json.loads((d / "scenario_spec.json").read_text(encoding="utf-8")) if (d / "scenario_spec.json").exists() else {}
    names = spec.get("scenario_names") or []
    if len(names) != 6:
        return None
    c = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
    s_sum = json.loads((d / "p1v2_summary.json").read_text(encoding="utf-8"))
    t = json.loads(met.read_text(encoding="utf-8"))["test"]
    sd = torch.load(ck, map_location="cpu")["model_state"]
    if "charge_probe_gate.log_alpha" not in sd:
        return None
    charge = spec.get("charge_scenario_ids") or [i for i, n in enumerate(names) if n.startswith("chg")]
    n_hi = sd["charge_probe_gate.log_alpha"].numel()
    P = [sd["charge_probe_gate.log_alpha"].numpy(), sd["discharge_probe_gate.log_alpha"].numpy()]
    shared = sd["_shared_idx"].tolist() if "_shared_idx" in sd else []
    spec_idx = sd["_specific_idx"].tolist() if "_specific_idx" in sd else list(range(n_hi))
    n_bank = sum(1 for k in sd if re.fullmatch(r"scen_gates\.\d+\.log_alpha", k))
    LA = []
    for s in range(6):
        la = np.full(n_hi, -99.0)
        if shared:
            la[shared] = sd["shared_gate.log_alpha"].numpy()
        g = min(s, n_bank - 1)
        la[spec_idx] = sd[f"scen_gates.{g}.log_alpha"].numpy()
        LA.append(la)
    dir_of = [0 if s in charge else 1 for s in range(6)]
    co = cov = new = unc = 0
    scen_only = []
    for s in range(6):
        p_open = P[dir_of[s]] > TH
        s_open = LA[s] > TH
        cov += int(p_open.sum()); co += int((p_open & s_open).sum())
        unc += int((~p_open).sum()); new += int((~p_open & s_open).sum())
        scen_only.append(int((~p_open & s_open).sum()))
    rho, jac = [], []
    for dgrp in ([s for s in range(6) if dir_of[s] == 0], [s for s in range(6) if dir_of[s] == 1]):
        for a, b in combinations(dgrp, 2):
            rho.append(_spearman(LA[a][spec_idx], LA[b][spec_idx]))
            A = {i for i in spec_idx if LA[a][i] > TH}
            B = {i for i in spec_idx if LA[b][i] > TH}
            jac.append(len(A & B) / len(A | B) if A | B else float("nan"))
    tag = d.name[15:]
    m = re.search(r"_(sk|st)-(.+)_seed\d+$", tag)
    return {
        "run": d.name[:9], "tag": tag, "seed": int(re.search(r"seed(\d+)$", d.name).group(1)),
        "ds": "+".join(c["data"]["datasets"]), "lam": c["loss"].get("lambda_l0"),
        "kernel": bool(s_sum.get("kernel_features_pkl")),
        "comb_red": bool(s_sum.get("combined_redundancy_json")),
        "head": c["model"].get("regression_model"),
        "union": bool(c["model"].get("probe_union_into_scen")),
        "variant": m.group(2) if m else "",
        "hard": t["hard"]["capacity"]["rmse"] * 100, "oracle": t["oracle"]["capacity"]["rmse"] * 100,
        "n_shared": len(shared), "dir_open": [int((P[0] > TH).sum()), int((P[1] > TH).sum())],
        "co_open": co / max(cov, 1), "scen_new": new / max(unc, 1), "scen_only": scen_only,
        "rank_rho": float(np.nanmean(rho)), "jac_open": float(np.nanmean(jac)),
    }


def main() -> None:
    pats = sys.argv[1:] or ["1[0-2][0-3][0-9]_*hi63*"]
    dirs = sorted({p for pat in pats for p in RUNS.glob(pat if "*" in pat else pat + "_*") if p.is_dir()})
    rows = []
    for d in dirs:
        try:
            r = diag(d)
        except Exception as e:  # 깨진 run은 건너뜀
            print(f"  [skip] {d.name[:9]}: {e}")
            continue
        if r:
            rows.append(r)
            print(f"  {r['run']} {r['ds']:<8} λ {r['lam']:<8} k={int(r['kernel'])} co {r['co_open']:.0%} "
                  f"new {r['scen_new']:.0%} only {sum(r['scen_only']):>2} ρ {r['rank_rho']:.2f} J {r['jac_open']:.2f} "
                  f"hard {r['hard']:.3f} {r['variant']}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)}개 → {OUT}")


if __name__ == "__main__":
    main()
