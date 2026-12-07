"""Step 5(train.py)가 학습 뒤에 그리는 그림 두 가지.

_plot_loss_curves: train_log_v2.csv의 손실 항(mse, l0)과 꺼진 HI 개수를 에폭별로 그린다.
_plot_gate_probs : 방향 게이트(충전, 방전)마다 gate_prob를 큰 순서로 늘어놓은 막대를 그린다.

train.py가 `from plot import _plot_loss_curves, _plot_gate_probs`로 가져다 쓴다.
"""

from __future__ import annotations

from pathlib import Path

from models.scr_model import SCRModel


def _plot_loss_curves(log_path: Path, output_path: Path) -> None:
    """학습 로그를 읽어 손실 항의 에폭별 추이를 한 줄짜리 그림으로 저장한다.

    그림 구성:
      1. 가중된 기여도를 쌓은 그림. mse와 lambda_l0*l0를 쌓으며 맨 위 선이 전체 손실이다.
      2. lambda_l0를 곱하기 전의 mse와 l0. y축은 로그 눈금이다.
      3. 꺼진 HI 개수의 방향 평균(n_hi_off)과 선택된 체크포인트 에폭. 로그에 n_hi_off 열이
         있을 때만 그린다.
    matplotlib이나 pandas가 없거나 로그에 손실 항 열이 없으면 그리지 않고 돌아간다.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
    except ImportError:
        print("[train] matplotlib/pandas 미설치 — loss_curves.png 생략")
        return

    for _font in ["Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"]:
        try:
            plt.rcParams["font.family"] = _font
            break
        except Exception:
            continue
    plt.rcParams["axes.unicode_minus"] = False

    df = pd.read_csv(log_path)
    required = {"tr_mse", "tr_l0", "lambda_l0"}
    if not required.issubset(df.columns):
        print(f"[train] {log_path.name}에 손실 항 컬럼이 없어 loss_curves.png 생략")
        return

    has_hi = "n_hi_off" in df.columns
    epoch = df["epoch"]
    mse = df["tr_mse"]
    l0_w = df["lambda_l0"] * df["tr_l0"]

    fig, axes = plt.subplots(1, 3 if has_hi else 2, figsize=(21 if has_hi else 14, 5))
    ax_w, ax_raw = axes[0], axes[1]

    ax_w.stackplot(epoch, mse, l0_w, labels=["mse", "lambda_l0*l0"],
                   colors=["steelblue", "seagreen"], alpha=0.85)
    ax_w.set_title("가중된 기여도 (쌓은 높이 = total loss)", fontsize=10, fontweight="bold")
    ax_w.set_xlabel("epoch")
    ax_w.set_ylabel("loss 기여분")
    ax_w.legend(fontsize=8, loc="upper right")

    ax_raw.plot(epoch, mse, label="mse (raw)", color="steelblue")
    ax_raw.plot(epoch, df["tr_l0"], label="l0 (raw)", color="seagreen")
    ax_raw.set_yscale("log")
    ax_raw.set_title("람다 곱하기 전 raw 값 (log scale)", fontsize=10, fontweight="bold")
    ax_raw.set_xlabel("epoch")
    ax_raw.set_ylabel("loss (log)")
    ax_raw.legend(fontsize=8)

    if has_hi:
        ax_hi = axes[2]
        ax_hi.plot(epoch, df["n_hi_off"], color="firebrick", linewidth=1.3)
        if "is_selected" in df.columns:
            sel = df[df["is_selected"] == 1]
            ax_hi.scatter(sel["epoch"], sel["n_hi_off"], color="black", s=14, zorder=3,
                          label="selected checkpoint")
            ax_hi.legend(fontsize=8)
        ax_hi.set_title("평균 OFF raw HI 개수 (방향 게이트 평균)", fontsize=10, fontweight="bold")
        ax_hi.set_xlabel("epoch")
        ax_hi.set_ylabel("# HI off (avg over gates)")
        ax_hi.set_ylim(0, 64)

    fig.suptitle("Loss term breakdown by epoch", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[train] Saved loss curve plot → {output_path}")


def _plot_gate_probs(
    model: SCRModel,
    output_path: Path,
    hi_cols_ref: list[str],
    scen_k: int,
) -> None:
    """방향 게이트마다 gate_prob를 큰 순서로 늘어놓은 막대 그림을 저장한다.

    x축은 HI 순위, y축은 gate_prob다. 상위 5개 막대에는 HI 이름을 적는다.
    model.scen_gates는 방향 게이트 목록이다. 이름은 체크포인트 키에 맞춰 남긴 옛 형식이다.

    Args:
        hi_cols_ref: HI 인덱스 순서의 이름 목록. 막대 이름표에 쓴다.
        scen_k: 빨간 기준선을 그을 순위. 상위 scen_k개의 경계를 보여 줄 뿐 선택에는 쓰이지 않는다.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("[train] matplotlib 미설치 — gate_probs.png 생략")
        return

    gates_info = []
    seg_names = model.spec.scenario_names
    for s in range(model.n_scenarios):
        gates_info.append((f"Scen: {seg_names[s]}", model.scen_gates[s], scen_k, "seagreen"))

    n_plots = len(gates_info)
    fig, axes = plt.subplots(1, n_plots, figsize=(5.5 * n_plots, 4.5), squeeze=False)
    axes = axes.flatten()

    for ax, (title, gate, threshold, color) in zip(axes, gates_info):
        prob = gate.gate_prob().detach().cpu().numpy()
        idx  = np.arange(len(prob))
        sorted_idx = np.argsort(prob)[::-1]
        sorted_prob = prob[sorted_idx]

        ax.bar(range(len(sorted_prob)), sorted_prob, color=color, alpha=0.7)

        if threshold <= len(sorted_prob):
            cutoff = float(sorted_prob[threshold - 1]) if threshold > 0 else 1.0
            ax.axvline(x=threshold - 0.5, color="red", linestyle="--", linewidth=1.2,
                       label=f"top-{threshold} cutoff")
            ax.axhline(y=cutoff, color="red", linestyle=":", linewidth=0.8, alpha=0.6)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("HI rank", fontsize=8)
        ax.set_ylabel("gate_prob", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=7)
        # 상위 5개 막대에 HI 이름을 적는다. 이름 끝의 세그먼트 접미사는 떼어 낸다.
        for rank in range(min(5, len(sorted_idx))):
            hi_name = hi_cols_ref[sorted_idx[rank]]
            short   = hi_name.split("_dis_hi")[0].split("_chg_lo")[0]
            ax.text(rank, sorted_prob[rank] + 0.01, short,
                    rotation=90, fontsize=5, ha="center", va="bottom")

    fig.suptitle("Gate Probability by HI (sorted desc)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[train] Saved gate_prob plot → {output_path}")
