"""
9_eval/plot_hi_selection_split.py

회귀 입력 HI 매트릭스(HI × 방향 게이트, 2026-12-02 작성, 2026-12-04 R1에서 분류기 그림 제거).

저장된 gate_prob는 학습 끝의 BETA(anneal)로 계산된 값이라 run마다 경계가 다르다. 평가 모드
판정은 BETA와 무관하게
    open ⇔ sigmoid(log_alpha)·(ζ−γ)+γ > 0 ⇔ log_alpha > logit(−γ/(ζ−γ)) = logit(1/12)
이므로, 이 스크립트는 최종 선택 체크포인트(checkpoints/best_by_saturation.pt)의 log_alpha를
직접 읽어 판정한다(재학습 없음, torch 필요).

회귀 입력(방향 s) = S_s · RM_s
S=방향 게이트(공유 HI는 shared_gate), RM=회귀 배제 마스크(removed_raw_idx).
배제 마스크가 학습에 실제로 적용됐는지는 summary 경로만으로 알 수 없어서(배제 끔 run도 경로가
남음), 두 가정(적용/미적용)으로 회귀 입력을 계산해 gates/regression_effective_HIs.json과
정확히 일치하는 쪽을 택한다. 둘 다 안 맞으면 경고하고 effective json을 정답으로 쓴다.

출력(<run-dir>/gates/):
  hi_selection_regression.png  — HI × 방향, 셀마다 열림/배제/닫힘
  hi_selection_split.json      — 위 판정 원자료(HI 이름 목록)

행 순서는 run과 무관하게 고정(범주 stat/diff/lfp/morph 안에서 HI 인덱스 순) — run끼리
같은 줄을 바로 비교할 수 있다. 게이트를 공유하는 HI(HI_sh)는 이름 뒤에 †.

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
    "open":  ("#1d6b5f", "방향 게이트 열림"),
    "excl":  ("#d9d9d9", "게이트는 열림, 배제로 막힘"),
    "off":   ("#f7f7f7", "닫힘"),
}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="회귀 입력 HI 매트릭스")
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

    ck = torch.load(run_dir / "checkpoints" / "best_by_saturation.pt", map_location="cpu")
    sd = ck["model_state"]
    is_open = lambda t: (t > OPEN_LOGIT).tolist()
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
    summ = json.loads((run_dir / "p1v2_summary.json").read_text(encoding="utf-8"))
    cr_path = summ.get("combined_redundancy_json") or ""
    have_cr = bool(cr_path) and Path(cr_path).exists()
    cr_thr = None
    if have_cr:
        cr = json.loads(Path(cr_path).read_text(encoding="utf-8"))
        cr_thr = cr.get("threshold")
        by = cr.get("by_scenario", cr)
        for nm, info in by.items():
            if nm not in seg_names:
                continue
            s = seg_names.index(nm)
            for i in info.get("removed_raw_idx", []):
                RM[s][i] = False

    def compose(applied: bool):
        return [[S[s][i] and (RM[s][i] or not applied) for i in range(n_hi)] for s in range(n_s)]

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
    return dict(names=names, seg_names=seg_names, n_s=n_s, n_hi=n_hi, S=S,
                RM=RM, applied=bool(applied), match=applied is not None, truth=truth,
                shared=shared, run=run_dir.name, sel_epoch=ck.get("epoch"), cr_thr=cr_thr,
                n_removed=sum(not v for row in RM for v in row))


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
        for i in range(n_hi):
            s_raw = D["S"][s][i]
            used = s_raw and (D["RM"][s][i] or not applied)
            if D["truth"] is not None and not D["match"]:
                used = i in D["truth"][s]
            reg_state[i][s] = "open" if used else ("excl" if s_raw else "off")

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

    # ---- 회귀 선택
    counts_r = [sum(reg_state[i][s] == "open" for i in range(n_hi)) for s in range(n_s)]
    fig, ax = plt.subplots(figsize=(1.0 * n_s + 2.6, h))
    draw(ax, reg_state, [f"{n}\n{c}" for n, c in zip(D["seg_names"], counts_r)], "회귀기 입력 HI")
    keys = ["open"] + (["excl"] if applied else []) + ["off"]
    fig.legend(handles=[Patch(facecolor=STATE[k][0], edgecolor="#999", label=STATE[k][1]) for k in keys],
               loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.suptitle(f"회귀 선택 · {D['run']} · {mask_txt} · † 공유 게이트",
                 fontsize=8, y=1.05)
    fig.savefig(out_dir / "hi_selection_regression.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "run": D["run"], "selected_epoch": D["sel_epoch"], "mask_applied": applied, "mask_label": mask_txt,
        "matches_effective_json": D["match"], "open_rule": "log_alpha > logit(1/12)",
        "regression": {D["seg_names"][s]: [names[i] for i in range(n_hi) if reg_state[i][s] == "open"]
                       for s in range(n_s)},
        "regression_excluded": {D["seg_names"][s]: [names[i] for i in range(n_hi) if reg_state[i][s] == "excl"]
                                for s in range(n_s)},
        "shared_hi": sorted(names[i] for i in D["shared"]),
    }
    (out_dir / "hi_selection_split.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[plot] 저장: {out_dir / 'hi_selection_regression.png'} "
          f"({mask_txt}, effective json 일치={D['match']})")
    print("  회귀 입력: " + ", ".join(f"{n} {c}" for n, c in zip(D["seg_names"], counts_r)))


if __name__ == "__main__":
    main()
