"""
9_eval/plot_hi_selection_split.py

분류 선택 / 회귀 선택 HI 매트릭스 두 장(2026-12-02).

기존 plot_hi_selection_matrix.py는 regression_HIs.json의 시나리오 게이트 확률만 그려서
(1) union 모드에서 회귀 입력의 다른 절반인 방향(probe) 게이트가 빠지고, (2) 결합 다중공선성
배제 마스크가 반영되지 않고, (3) 선택 표시 기준(gate_prob ≥ 0.9)이 평가 모드의 실제 판정과
달랐다. 저장된 gate_prob는 학습 끝의 BETA(anneal, 기본 0.1까지 내려가지만 조기 종료 시
그보다 큼)로 계산된 값이라 run마다 경계가 다르다. 평가 모드 판정은 BETA와 무관하게
    open ⇔ sigmoid(log_alpha)·(ζ−γ)+γ > 0 ⇔ log_alpha > logit(−γ/(ζ−γ)) = logit(1/12)
이므로, 이 스크립트는 최종 선택 체크포인트(checkpoints/best_by_saturation.pt)의 log_alpha를
직접 읽어 판정한다(재학습 없음, torch 필요).

scr_model.py와 같은 합성 규칙(union 모드):
    분류기 입력(방향 d)  = P_d · PM_d
    회귀 입력(시나리오 s) = ((P_d(s) · PM_d(s)) ∪ S_s) · RM_s
P=방향 게이트, S=시나리오 게이트(공유 HI는 shared_gate), PM=분류기 배제 마스크
(removed_raw_idx_classifier를 방향별 합집합), RM=회귀 배제 마스크(removed_raw_idx).
배제 마스크가 학습에 실제로 적용됐는지는 summary 경로만으로 알 수 없어서(배제 끔 run도 경로가
남음), 두 가정(적용/미적용)으로 회귀 입력을 계산해 gates/regression_effective_HIs.json과
정확히 일치하는 쪽을 택한다. 둘 다 안 맞으면 경고하고 effective json을 정답으로 쓴다.

출력(<run-dir>/gates/):
  hi_selection_classifier.png  — HI × 방향(충전/방전)
  hi_selection_regression.png  — HI × 시나리오, 셀마다 어느 게이트가 열었는지와 배제 여부
  hi_selection_split.json      — 위 판정 원자료(개수, HI 이름 목록)

행 순서는 run과 무관하게 고정(범주 stat/diff/lfp/morph 안에서 HI 인덱스 순) — run끼리
같은 줄을 바로 비교할 수 있다. 시나리오 게이트를 공유하는 HI(HI_sh)는 이름 뒤에 †.

사용 예:
  python 9_eval/plot_hi_selection_split.py --run-dir model_lib/results/p1v2_runs/<run>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if getattr(_stream, "encoding", "").lower() not in ("utf-8", "utf8"):
        try:
            _stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

GAMMA, ZETA = -0.1, 1.1
OPEN_LOGIT = math.log((-GAMMA / (ZETA - GAMMA)) / (1 - (-GAMMA / (ZETA - GAMMA))))  # logit(1/12)
CAT_ORDER = ["stat", "diff", "lfp", "morph"]
CAT_COLORS = {"stat": "#1f77b4", "diff": "#d9600b", "lfp": "#2b8a2b", "morph": "#8a56c2"}

# 셀 상태 → (색, 설명)
STATE = {
    "both":  ("#1d6b5f", "방향 + 시나리오 게이트"),
    "dir":   ("#4f8fd6", "방향 게이트만"),
    "scen":  ("#e0a030", "시나리오 게이트만"),
    "excl":  ("#d9d9d9", "게이트는 열림, 배제로 막힘"),
    "off":   ("#f7f7f7", "닫힘"),
    "used":  ("#1d6b5f", "분류기 입력"),
}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="분류 선택 / 회귀 선택 HI 매트릭스")
    p.add_argument("--run-dir", required=True, dest="run_dir")
    p.add_argument("--out-dir", default=None, dest="out_dir", help="기본: <run-dir>/gates/")
    return p.parse_args()


def _strip(name: str, seg: str) -> str:
    return name[: -len(seg) - 1] if name.endswith("_" + seg) else name


def _load(run_dir: Path) -> dict:
    import torch

    gates = run_dir / "gates"
    reg = json.loads((gates / "regression_HIs.json").read_text(encoding="utf-8"))
    eff_path = gates / "regression_effective_HIs.json"
    eff = json.loads(eff_path.read_text(encoding="utf-8")) if eff_path.exists() else None
    n_s = sum(1 for k in reg if k.endswith("_seg_name"))
    seg_names = [reg[f"seg_{s}_seg_name"] for s in range(n_s)]
    n_hi = len(reg["seg_0_ranked"])
    names = [""] * n_hi
    for i, nm in zip(reg["seg_0_ranked"], reg["seg_0_names"]):
        names[i] = _strip(nm, seg_names[0])

    spec_p = run_dir / "scenario_spec.json"
    charge_ids = None
    if spec_p.exists():
        spec = json.loads(spec_p.read_text(encoding="utf-8"))
        charge_ids = spec.get("charge_scenario_ids")
    if charge_ids is None:
        charge_ids = [s for s, n in enumerate(seg_names) if n.startswith("chg") or n == "charge"]
    dir_of = [0 if s in charge_ids else 1 for s in range(n_s)]

    ck = torch.load(run_dir / "checkpoints" / "best_by_saturation.pt", map_location="cpu")
    sd = ck["model_state"]
    is_open = lambda t: (t > OPEN_LOGIT).tolist()
    if "charge_probe_gate.log_alpha" in sd:
        P = [is_open(sd["charge_probe_gate.log_alpha"]), is_open(sd["discharge_probe_gate.log_alpha"])]
    else:   # direction_gate_only(2026-12-04): probe 게이트 없음 — 방향 게이트는 scen_gates 0/1
        P = [[False] * n_hi, [False] * n_hi]
    shared = set()
    S = []
    for s in range(n_s):
        if "shared_gate.log_alpha" in sd:
            row = [False] * n_hi
            sh = sd["_shared_idx"].tolist()
            sp = sd["_specific_idx"].tolist()
            shared = set(sh)
            for i, v in zip(sh, is_open(sd["shared_gate.log_alpha"])):
                row[i] = v
            if sp:
                g = min(s, sum(1 for k in sd if k.startswith("scen_gates.") and k.endswith("log_alpha")) - 1)
                for i, v in zip(sp, is_open(sd[f"scen_gates.{g}.log_alpha"])):
                    row[i] = v
            S.append(row)
        else:
            S.append(is_open(sd[f"scen_gates.{s}.log_alpha"]))

    # 배제 마스크(적용됐을 때의 모양)
    RM = [[True] * n_hi for _ in range(n_s)]
    PM = [[True] * n_hi for _ in range(2)]
    summ = json.loads((run_dir / "p1v2_summary.json").read_text(encoding="utf-8"))
    cr_path = summ.get("combined_redundancy_json") or ""
    have_cr = bool(cr_path) and Path(cr_path).exists()
    cr_thr = None
    if have_cr:
        cr = json.loads(Path(cr_path).read_text(encoding="utf-8"))
        cr_thr = cr.get("threshold")
        by = cr.get("by_scenario", cr)
        cls_level = [[True] * n_hi for _ in range(n_s)]
        for nm, info in by.items():
            if nm not in seg_names:
                continue
            s = seg_names.index(nm)
            for i in info.get("removed_raw_idx", []):
                RM[s][i] = False
            for i in info.get("removed_raw_idx_classifier", []):
                cls_level[s][i] = False
        for d in (0, 1):
            ids = [s for s in range(n_s) if dir_of[s] == d]
            PM[d] = [any(cls_level[s][i] for s in ids) for i in range(n_hi)]

    def compose(applied: bool):
        out = []
        for s in range(n_s):
            d = dir_of[s]
            row = []
            for i in range(n_hi):
                p = P[d][i] and (PM[d][i] or not applied)
                v = (p or S[s][i]) and (RM[s][i] or not applied)
                row.append(v)
            out.append(row)
        return out

    truth = None
    if eff is not None:
        truth = [set(eff[f"seg_{s}_active"]) for s in range(n_s)]
    applied = None
    for cand in ([True, False] if have_cr else [False]):
        E = compose(cand)
        if truth is None or all({i for i in range(n_hi) if E[s][i]} == truth[s] for s in range(n_s)):
            applied = cand
            break
    if applied is None:
        print("[plot] 경고: 게이트 합성 결과가 regression_effective_HIs.json과 일치하지 않음 — "
              "effective json을 회귀 입력의 정답으로 사용")
    return dict(names=names, seg_names=seg_names, n_s=n_s, n_hi=n_hi, dir_of=dir_of, P=P, S=S,
                PM=PM, RM=RM, applied=bool(applied), match=applied is not None, truth=truth,
                shared=shared, compose=compose, run=run_dir.name, sel_epoch=ck.get("epoch"), cr_thr=cr_thr,
                n_removed=sum(not v for row in RM for v in row) + sum(not v for row in PM for v in row))


def _row_order(names: list[str]) -> list[int]:
    cat = lambda n: n.split("_", 1)[0]
    rank = {c: k for k, c in enumerate(CAT_ORDER)}
    return sorted(range(len(names)), key=lambda i: (rank.get(cat(names[i]), 99), i))


def main() -> None:
    args = _parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    for _font in ("Malgun Gothic", "AppleGothic", "NanumGothic"):
        if _font in {f.name for f in matplotlib.font_manager.fontManager.ttflist}:
            plt.rcParams["font.family"] = _font
            break
    plt.rcParams["axes.unicode_minus"] = False

    run_dir = Path(args.run_dir)
    if not (run_dir / "checkpoints" / "best_by_saturation.pt").exists():
        print(f"[plot] {run_dir}/checkpoints/best_by_saturation.pt 없음 — 건너뜀")
        return
    D = _load(run_dir)
    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "gates"
    out_dir.mkdir(parents=True, exist_ok=True)
    names, n_s, n_hi = D["names"], D["n_s"], D["n_hi"]
    order = _row_order(names)
    applied = D["applied"]

    # 회귀 셀 상태
    reg_state = [[None] * n_s for _ in range(n_hi)]
    for s in range(n_s):
        d = D["dir_of"][s]
        for i in range(n_hi):
            p_raw, s_raw = D["P"][d][i], D["S"][s][i]
            p = p_raw and (D["PM"][d][i] or not applied)
            used = (p or s_raw) and (D["RM"][s][i] or not applied)
            if D["truth"] is not None and not D["match"]:
                used = i in D["truth"][s]
            if used:
                reg_state[i][s] = "both" if (p and s_raw) else ("dir" if p else "scen")
            elif p_raw or s_raw:
                reg_state[i][s] = "excl"
            else:
                reg_state[i][s] = "off"
    cls_state = [[None] * 2 for _ in range(n_hi)]
    for d in (0, 1):
        for i in range(n_hi):
            if D["P"][d][i]:
                cls_state[i][d] = "used" if (D["PM"][d][i] or not applied) else "excl"
            else:
                cls_state[i][d] = "off"

    def label(i):
        return names[i] + (" †" if i in D["shared"] else "")

    def draw(ax, states, cols, title):
        n_c = len(cols)
        for r, i in enumerate(order):
            for c in range(n_c):
                st = states[i][c]
                ax.add_patch(Rectangle((c, r), 1, 1, facecolor=STATE[st][0], edgecolor="white", linewidth=0.8))
                if st == "excl":
                    ax.text(c + 0.5, r + 0.5, "×", ha="center", va="center", fontsize=7, color="#c0392b")
        ax.set_xlim(0, n_c)
        ax.set_ylim(len(order), 0)
        ax.set_xticks([c + 0.5 for c in range(n_c)])
        ax.set_xticklabels(cols, fontsize=8, rotation=0)
        ax.xaxis.tick_top()
        ax.set_yticks([r + 0.5 for r in range(len(order))])
        ax.set_yticklabels([label(i) for i in order], fontsize=6.8)
        for t, i in zip(ax.get_yticklabels(), order):
            t.set_color(CAT_COLORS.get(names[i].split("_", 1)[0], "#000"))
        # 범주 경계선
        prev = None
        for r, i in enumerate(order):
            c = names[i].split("_", 1)[0]
            if prev is not None and c != prev:
                ax.axhline(r, color="#555", linewidth=0.8)
            prev = c
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(title, fontsize=9.5, fontweight="bold", pad=22)

    if applied and D["n_removed"] > 0:
        mask_txt = f"결합 배제 {D['cr_thr']}"
    else:
        mask_txt = "결합 배제 없음" + (f" (임계 {D['cr_thr']})" if applied else "")
        applied = False  # 막힌 칸이 없으니 범례에서도 뺀다
    h = max(7.0, n_hi * 0.15)

    # ---- 분류 선택
    cols_c = ["충전", "방전"]
    counts_c = [sum(cls_state[i][d] == "used" for i in range(n_hi)) for d in (0, 1)]
    fig, ax = plt.subplots(figsize=(3.6, h))
    draw(ax, cls_state, [f"{c}\n{n}" for c, n in zip(cols_c, counts_c)], "분류기 입력 HI")
    keys = ["used"] + (["excl"] if applied else []) + ["off"]
    fig.legend(handles=[Patch(facecolor=STATE[k][0], edgecolor="#999", label=STATE[k][1]) for k in keys],
               loc="upper center", ncol=len(keys), fontsize=7, bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.suptitle(f"분류 선택 · {D['run']} · {mask_txt}", fontsize=8, y=1.03)
    fig.savefig(out_dir / "hi_selection_classifier.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 회귀 선택
    counts_r = [sum(reg_state[i][s] in ("both", "dir", "scen") for i in range(n_hi)) for s in range(n_s)]
    fig, ax = plt.subplots(figsize=(1.0 * n_s + 2.6, h))
    draw(ax, reg_state, [f"{n}\n{c}" for n, c in zip(D["seg_names"], counts_r)], "회귀기 입력 HI")
    keys = ["both", "dir", "scen"] + (["excl"] if applied else []) + ["off"]
    fig.legend(handles=[Patch(facecolor=STATE[k][0], edgecolor="#999", label=STATE[k][1]) for k in keys],
               loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.suptitle(f"회귀 선택 · {D['run']} · {mask_txt} · † 시나리오 공유 게이트",
                 fontsize=8, y=1.05)
    fig.savefig(out_dir / "hi_selection_regression.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "run": D["run"], "selected_epoch": D["sel_epoch"], "mask_applied": applied, "mask_label": mask_txt,
        "matches_effective_json": D["match"], "open_rule": "log_alpha > logit(1/12)",
        "classifier": {cols_c[d]: [names[i] for i in range(n_hi) if cls_state[i][d] == "used"] for d in (0, 1)},
        "classifier_excluded": {cols_c[d]: [names[i] for i in range(n_hi) if cls_state[i][d] == "excl"] for d in (0, 1)},
        "regression": {D["seg_names"][s]: {k: [names[i] for i in range(n_hi) if reg_state[i][s] == k]
                                            for k in ("both", "dir", "scen", "excl")} for s in range(n_s)},
        "shared_hi": sorted(names[i] for i in D["shared"]),
    }
    (out_dir / "hi_selection_split.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[plot] 저장: {out_dir / 'hi_selection_classifier.png'}, hi_selection_regression.png "
          f"({mask_txt}, effective json 일치={D['match']})")
    print(f"  분류기 입력: 충전 {counts_c[0]}, 방전 {counts_c[1]}")
    print("  회귀 입력: " + ", ".join(f"{n} {c}" for n, c in zip(D["seg_names"], counts_r)))


if __name__ == "__main__":
    main()
