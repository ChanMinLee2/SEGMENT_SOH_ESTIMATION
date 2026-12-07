"""회귀 헤드에 들어가는 HI를 HI × 방향 표 그림으로 그린다.

방향 s의 회귀 입력은 방향 게이트 s가 평가 모드에서 연 HI다. 평가 모드의 열림 판정은 온도
BETA와 무관하다.
    열림 ⇔ sigmoid(log_alpha)·(ζ−γ)+γ > 0 ⇔ log_alpha > logit(−γ/(ζ−γ)) = logit(1/12)
저장된 gate_prob는 학습이 끝난 시점의 BETA로 계산돼 run마다 경계가 다르다. 그래서 이
스크립트는 선택된 체크포인트(checkpoints/best_by_saturation.pt)의 log_alpha를 직접 읽어
판정한다. 학습은 하지 않고 torch만 필요하다.

판정 결과는 gates/regression_effective_HIs.json과 대조한다. 다르면 경고를 내고 그 json을
정답으로 쓴다. 이때 게이트는 열렸는데 json에 없는 칸은 ×로 표시한다.

출력(기본 위치는 <run-dir>/gates/):
  hi_selection_regression.png: HI × 방향 표. 칸마다 열림, 열렸지만 입력에 없음, 닫힘 중 하나다.
  hi_selection_split.json: 위 판정의 HI 이름 목록.

행 순서는 run과 무관하다. 범주(stat, diff, lfp, morph) 순서로 묶고 범주 안에서는 HI 인덱스
순이다. 그래서 run끼리 같은 줄을 바로 비교할 수 있다.

사용 예:
  python 6_eval/plot_hi_selection_split.py --run-dir model_lib/results/p1v2_runs/<run>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

# Windows 콘솔이 cp949이면 특수문자 print에서 UnicodeEncodeError가 나므로 UTF-8로 바꿔 둔다.
for _stream in (sys.stdout, sys.stderr):
    if getattr(_stream, "encoding", "").lower() not in ("utf-8", "utf8"):
        try:
            _stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

# HardConcreteGate의 GAMMA, ZETA와 같은 값이어야 한다(model_lib/models/hard_concrete.py).
GAMMA, ZETA = -0.1, 1.1
# 평가 모드에서 게이트가 열리는 log_alpha의 경계. logit(1/12) = ln(1/11), 약 -2.40이다.
OPEN_LOGIT = math.log((-GAMMA / (ZETA - GAMMA)) / (1 - (-GAMMA / (ZETA - GAMMA))))
CAT_ORDER = ["stat", "diff", "lfp", "morph"]
CAT_COLORS = {"stat": "#1f77b4", "diff": "#d9600b", "lfp": "#2b8a2b", "morph": "#8a56c2"}

# 칸 상태 → (색, 범례 문구)
STATE = {
    "open":  ("#1d6b5f", "방향 게이트 열림"),
    "excl":  ("#d9d9d9", "게이트는 열림, 회귀 입력엔 없음"),
    "off":   ("#f7f7f7", "닫힘"),
}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="회귀 입력 HI 매트릭스")
    p.add_argument("--run-dir", required=True, dest="run_dir")
    p.add_argument("--out-dir", default=None, dest="out_dir", help="기본: <run-dir>/gates/")
    return p.parse_args()


def _strip(name: str, seg: str) -> str:
    """HI 이름 끝의 "_방향이름" 접미사를 떼어 낸다."""
    return name[: -len(seg) - 1] if name.endswith("_" + seg) else name


def _load(run_dir: Path) -> dict:
    """run 폴더의 게이트 json과 체크포인트를 읽어 방향별 열림 판정을 만든다.

    Returns:
        names는 HI 인덱스 순서의 이름(방향 접미사 없음), seg_names는 방향 이름, n_s는 방향 수,
        S[s][i]는 방향 s의 게이트가 HI i를 여는지, truth는 effective json의 방향별 열린 인덱스
        집합(파일이 없으면 None), match는 S와 truth가 같은지, sel_epoch는 선택 에폭(0부터 센 값).
    """
    import torch

    gates = run_dir / "gates"
    reg = json.loads((gates / "regression_HIs.json").read_text(encoding="utf-8"))
    eff_path = gates / "regression_effective_HIs.json"
    eff = json.loads(eff_path.read_text(encoding="utf-8")) if eff_path.exists() else None
    n_s = sum(1 for k in reg if k.endswith("_seg_name"))
    seg_names = [reg[f"seg_{s}_seg_name"] for s in range(n_s)]
    n_hi = len(reg["seg_0_ranked"])
    # json은 gate_prob 순위 순이다. 첫 방향의 목록으로 HI 인덱스 순서의 이름표를 되살린다.
    names = [""] * n_hi
    for i, nm in zip(reg["seg_0_ranked"], reg["seg_0_names"]):
        names[i] = _strip(nm, seg_names[0])

    ck = torch.load(run_dir / "checkpoints" / "best_by_saturation.pt", map_location="cpu")
    sd = ck["model_state"]
    is_open = lambda t: (t > OPEN_LOGIT).tolist()
    # 가중치 키의 scen_gates는 방향 게이트다. 이름은 체크포인트 형식에 맞춰 남긴 옛 형식이다.
    S = [is_open(sd[f"scen_gates.{s}.log_alpha"]) for s in range(n_s)]

    truth = None
    if eff is not None:
        truth = [set(eff[f"seg_{s}_active"]) for s in range(n_s)]
    match = truth is None or all({i for i in range(n_hi) if S[s][i]} == truth[s] for s in range(n_s))
    if not match:
        print("[plot] 경고: 게이트 판정 결과가 regression_effective_HIs.json과 일치하지 않음 — "
              "effective json을 회귀 입력의 정답으로 사용")
    return dict(names=names, seg_names=seg_names, n_s=n_s, n_hi=n_hi, S=S, match=match, truth=truth,
                run=run_dir.name, sel_epoch=ck.get("epoch"))


def _row_order(names: list[str]) -> list[int]:
    """그림의 행 순서를 돌려준다. 범주(CAT_ORDER) 순서로 묶고 범주 안에서는 HI 인덱스 순이다."""
    cat = lambda n: n.split("_", 1)[0]
    rank = {c: k for k, c in enumerate(CAT_ORDER)}
    return sorted(range(len(names)), key=lambda i: (rank.get(cat(names[i]), 99), i))


def main() -> None:
    """판정을 읽어 표 그림과 hi_selection_split.json을 저장한다. 체크포인트가 없으면 건너뛴다."""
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

    # 칸 상태를 정한다. 판정이 effective json과 같으면 open 또는 off뿐이다. 다르면 json을 따르고,
    # 게이트는 열렸는데 json에 없는 칸이 excl이 된다.
    reg_state = [[None] * n_s for _ in range(n_hi)]
    for s in range(n_s):
        for i in range(n_hi):
            s_raw = D["S"][s][i]
            used = s_raw
            if D["truth"] is not None and not D["match"]:
                used = i in D["truth"][s]
            reg_state[i][s] = "open" if used else ("excl" if s_raw else "off")

    def label(i):
        return names[i]

    def draw(ax, states, cols, title):
        """행이 HI, 열이 cols인 색칠 표를 그린다. 행 이름표는 범주 색으로 칠한다."""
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

    h = max(7.0, n_hi * 0.15)

    # ---- 회귀 입력 그림. 열 제목은 방향 이름과 그 방향에서 열린 HI 개수다.
    counts_r = [sum(reg_state[i][s] == "open" for i in range(n_hi)) for s in range(n_s)]
    fig, ax = plt.subplots(figsize=(1.0 * n_s + 2.6, h))
    draw(ax, reg_state, [f"{n}\n{c}" for n, c in zip(D["seg_names"], counts_r)], "회귀기 입력 HI")
    has_excl = any(reg_state[i][s] == "excl" for i in range(n_hi) for s in range(n_s))
    keys = ["open"] + (["excl"] if has_excl else []) + ["off"]
    fig.legend(handles=[Patch(facecolor=STATE[k][0], edgecolor="#999", label=STATE[k][1]) for k in keys],
               loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.suptitle(f"회귀 선택 · {D['run']}",
                 fontsize=8, y=1.05)
    fig.savefig(out_dir / "hi_selection_regression.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "run": D["run"], "selected_epoch": D["sel_epoch"],
        "matches_effective_json": D["match"], "open_rule": "log_alpha > logit(1/12)",
        "regression": {D["seg_names"][s]: [names[i] for i in range(n_hi) if reg_state[i][s] == "open"]
                       for s in range(n_s)},
        "regression_excluded": {D["seg_names"][s]: [names[i] for i in range(n_hi) if reg_state[i][s] == "excl"]
                                for s in range(n_s)},
    }
    (out_dir / "hi_selection_split.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[plot] 저장: {out_dir / 'hi_selection_regression.png'} "
          f"(effective json 일치={D['match']})")
    print("  회귀 입력: " + ", ".join(f"{n} {c}" for n, c in zip(D["seg_names"], counts_r)))


if __name__ == "__main__":
    main()
