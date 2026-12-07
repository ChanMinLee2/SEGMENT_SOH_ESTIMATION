"""Step 6: 학습된 run의 체크포인트를 시험 셀로 평가하고 그림과 예측 csv를 만든다.

run 폴더에서 config.yaml, p1v2_summary.json, checkpoints/best_by_saturation.pt를 읽는다.
데이터 경로와 모델 설정은 지금의 parameters.py가 아니라 그 run의 config.yaml 값을 쓴다.
parameters.py에서 읽는 것은 장치, 대표 셀 목록, 체크포인트 경로 오버라이드뿐이다.
CLI 인자는 평가할 run을 고르는 --run-dir 하나다. run_pipeline.py는 직전 Step 5의 run이나
가장 최근 run을 찾아 넘긴다.

평가 방식은 하나다. 각 세그먼트를 실제 방향(충전/방전)의 게이트로 보낸다. 결과 키와 파일
이름에는 "oracle"이라고 적힌다.

지금 코드에 없는 기능을 쓴 옛 run이면 데이터를 읽기 전에 오류로 멈춘다. config.yaml의
model·loss 키와 p1v2_summary.json의 산출물 기록을 utils/legacy_config.py가 검사한다.

main의 흐름:
  1. _resolve_run_and_config: run 폴더, 장치, config.yaml, 요약을 읽는다.
  2. _load_checkpoint: 체크포인트를 읽는다.
  3. _build_dataset: spec과 train/val/test 데이터셋을 만든다.
  4. _build_and_load_model: 모델을 만들고 가중치를 싣는다.
  5. _run_evaluation: 시험 셀을 평가하고 figures/에 그림을 저장한다.
  6. _export_for_visualize: metrics/metrics.json과 predictions/test_predictions.csv를 저장한다.

사용 예:
  python 6_eval/test.py --run-dir model_lib/results/p1v2_runs/<run>
  python 6_eval/test.py --run-dir legacy_results/experiments/phase1_lab/results/p1v2_runs/<run>
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from scipy.ndimage import gaussian_filter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# parameters, common, models, datasets, evaluation, utils는 pip install -e .로 설치돼 있어
# 그대로 import된다(pyproject.toml). 5_train/은 설치 대상이 아니라서 경로에 따로 넣는다.
sys.path.insert(0, str(PROJECT_ROOT / "5_train"))

# Windows 콘솔이 cp949이면 특수문자 print에서 UnicodeEncodeError가 나므로 UTF-8로 바꿔 둔다.
for _stream in (sys.stdout, sys.stderr):
    if getattr(_stream, "encoding", "").lower() not in ("utf-8", "utf8"):
        try:
            _stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

import numpy as np  # noqa: E402
import torch  # noqa: E402

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False

import parameters as P  # noqa: E402  장치, 대표 셀, 체크포인트 오버라이드를 읽는다
from utils.io_utils import load_config  # noqa: E402
from utils.legacy_config import check_config, check_summary  # noqa: E402
from datasets.segment_dataset import build_datasets  # noqa: E402
from models.scr_model import SCRModel  # noqa: E402
from evaluation.scr_evaluator import SCREvaluator  # noqa: E402
from common.scenario import get_segmenter  # noqa: E402


def _resolve_device(device_str: str) -> torch.device:
    """"auto"면 cuda가 있을 때 cuda, 없으면 cpu를 고른다."""
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _pick_rep_cells(test_ds, cfg: dict, n_per_dataset: int = 1) -> list[str]:
    """용량곡선 그림에 쓸 대표 셀을 데이터셋마다 n_per_dataset개씩 고른다.

    시험 셀을 이름순으로 정렬하고, 세그먼트 폴더의 데이터셋별 하위 폴더에 pkl이 있는 셀을
    앞에서부터 고른다. 하나도 못 고르면 시험 셀 앞쪽 n_per_dataset * 2개를 쓴다.
    """
    data_cfg   = cfg["data"]
    seg_dir    = PROJECT_ROOT / data_cfg["seg_data_dir"]
    test_cells = sorted(set(test_ds.cell_ids))
    picked: list[str] = []
    for ds_name in data_cfg.get("datasets", []):
        ds_dir = seg_dir / ds_name
        if not ds_dir.exists():
            continue
        ds_cell_set = {p.stem for p in ds_dir.glob("*.pkl")}
        candidates  = [c for c in test_cells if c in ds_cell_set]
        picked.extend(candidates[:n_per_dataset])
    if not picked:
        picked = test_cells[:n_per_dataset * 2]
    return picked


def _parse_args() -> argparse.Namespace:
    """--run-dir 하나만 받는다. 평가할 run은 parameters.py로 정할 수 없는 값이라 인자로 받는다."""
    p = argparse.ArgumentParser(
        description="train.py 체크포인트 test 평가 + 대표 셀 용량곡선 비교 플랏"
    )
    p.add_argument("--run-dir", required=True, dest="run_dir",
                   help="results/p1v2_runs/<run> 디렉터리(config.yaml/p1v2_summary.json이 있는 곳)")
    return p.parse_args()


def _resolve_run_and_config(run_dir_arg: str) -> SimpleNamespace:
    """run 폴더를 정하고 그 run의 config.yaml과 p1v2_summary.json을 읽는다.

    상대 경로는 저장소 루트 기준으로 푼다. 옛 기능을 쓴 run이면 여기서 오류로 멈춘다.
    요약 파일이 없으면 빈 dict로 둔다.

    Raises:
        FileNotFoundError: run 폴더에 config.yaml이 없을 때.
    """
    device = _resolve_device(P.FIXED_DEVICE or "auto")
    print(f"[test_p1] device={device}")

    run_dir = Path(run_dir_arg)
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir

    cfg_path = run_dir / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"{cfg_path} 없음 — train.py가 만든 run 디렉터리가 맞는지 확인하세요"
        )
    cfg = load_config(str(cfg_path))
    check_config(cfg)   # 옛 model·loss 키가 지금의 방향 2개 구조와 다른 뜻이면 여기서 멈춘다
    # 데이터 경로는 이 run의 config.yaml 값을 그대로 쓴다. P.ACTIVE_DATA_DIR로 덮어쓰면 다른 축
    # 설정으로 학습된 run을 지금 parameters.py의 데이터로 평가하게 된다.
    print(f"[test_p1] data_dir(config.yaml): {cfg['data']['data_dir']}")
    print(f"[test_p1] seg_data_dir(config.yaml): {cfg['data']['seg_data_dir']}")

    summary_path = run_dir / "p1v2_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    check_summary(summary)   # 지금 코드에 없는 산출물을 쓴 run이면 여기서 멈춘다

    return SimpleNamespace(device=device, run_dir=run_dir, cfg=cfg, summary=summary)


def _load_checkpoint(run_dir: Path) -> SimpleNamespace:
    """체크포인트를 읽고 저장된 epoch, gate_saturation, val_rmse를 출력한다.

    P.FIXED_TEST_CHECKPOINT_OVERRIDE가 있으면 그 경로를, 없으면 run 폴더의
    checkpoints/best_by_saturation.pt를 쓴다. 저장된 epoch은 0부터 센 값이다.
    """
    ckpt_path = (Path(P.FIXED_TEST_CHECKPOINT_OVERRIDE) if P.FIXED_TEST_CHECKPOINT_OVERRIDE
                 else run_dir / "checkpoints" / "best_by_saturation.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    print(f"[test_p1] checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    print(f"[test_p1] epoch={ckpt.get('epoch')} "
          f"gate_saturation={ckpt.get('gate_saturation', float('nan')):.4f} "
          f"val_rmse={ckpt.get('val_rmse', float('nan')):.6f}")
    return SimpleNamespace(ckpt_path=ckpt_path, ckpt=ckpt)


def _build_dataset(cfg: dict) -> SimpleNamespace:
    """config.yaml의 축 설정으로 spec을 만들고 train/val/test 데이터셋을 만든다."""
    spec = get_segmenter(
        cfg["scenario"]["axis"], {cfg["scenario"]["axis"]: cfg["scenario"]["axis_config"]}
    ).get_spec()
    train_ds, val_ds, test_ds, norm = build_datasets(cfg, spec=spec)
    return SimpleNamespace(spec=spec, train_ds=train_ds, val_ds=val_ds, test_ds=test_ds, norm=norm)


def _build_and_load_model(cfg: dict, data: SimpleNamespace,
                           device: torch.device, ckpt: dict) -> SCRModel:
    """cfg와 spec으로 SCRModel을 만들고 체크포인트 가중치를 실어 평가 모드로 둔다.

    키가 하나라도 맞지 않으면 오류가 난다(strict=True). 가중치 키의 scen_gates는 방향 게이트다.
    이름은 체크포인트 형식에 맞춰 남긴 옛 형식이다.
    """
    # 회귀 헤드 종류(regression_model)는 cfg["model"]의 값을 그대로 쓴다.
    p1_model_cfg = dict(cfg["model"])

    model = SCRModel(
        d_head=cfg["model"]["d_head"], dropout=cfg["model"]["dropout"],
        spec=data.spec, model_cfg=p1_model_cfg,
    ).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    return model


def _run_evaluation(model: SCRModel, device: torch.device, data: SimpleNamespace,
                     cfg: dict, run_dir: Path) -> SimpleNamespace:
    """시험 셀을 평가하고 run 폴더의 figures/에 그림을 저장한다.

    그림: 예측-정답 산점도, 오차 히트맵 4장, 대표 셀 용량곡선, HI 중요도 순위.
    대표 셀은 P.ACTIVE_REP_CELLS가 없으면 데이터셋마다 5개씩 자동으로 고른다.
    """
    spec = data.spec
    test_ds = data.test_ds

    rep_cells = P.ACTIVE_REP_CELLS or _pick_rep_cells(test_ds, cfg, 5)
    print(f"[test_p1] rep_cells: {rep_cells}")

    figures_dir = run_dir / "figures"
    evaluator = SCREvaluator(
        model=model, device=device,
        figures_dir=figures_dir, rep_cells=rep_cells,
    )

    test_modes = evaluator.evaluate_oracle(test_ds)
    pred = test_modes["oracle"]["_pred"]
    print(f"[test_p1] test oracle capacity metrics: {test_modes['oracle']['capacity']}")
    evaluator._plot_scatter(pred, tag="test_oracle")
    _plot_error_heatmaps(pred, spec, figures_dir, tag="test_oracle")
    evaluator._plot_capacity_curves(pred)
    _plot_hi_importance_ranking(run_dir, figures_dir, spec)
    print(f"[test_p1] 저장: {figures_dir}")

    return SimpleNamespace(test_modes=test_modes, evaluator=evaluator)


def main() -> None:
    """run을 읽어 평가하고 그림, 지표, 예측 csv를 저장한다."""
    args = _parse_args()
    run = _resolve_run_and_config(args.run_dir)
    ckpt_info = _load_checkpoint(run.run_dir)
    data = _build_dataset(run.cfg)
    model = _build_and_load_model(run.cfg, data, run.device, ckpt_info.ckpt)
    result = _run_evaluation(model, run.device, data, run.cfg, run.run_dir)

    # 지표와 예측 csv는 항상 저장한다.
    _export_for_visualize(run.run_dir, result.evaluator, result.test_modes)


def _smoothed_error_grid(x: np.ndarray, y: np.ndarray, err: np.ndarray,
                          x_edges: np.ndarray, y_edges: np.ndarray,
                          sigma) -> np.ndarray:
    """(x, y) 점들의 오차를 촘촘한 격자에서 국소 가중평균한 2차원 배열을 만든다.

    칸마다 오차의 합과 점 개수를 따로 모으고, 둘을 각각 가우시안으로 흐린 뒤 나눈다. 칸 평균만
    내면 격자가 촘촘할수록 빈 칸이 많아지는데, 이렇게 하면 빈 칸이 이웃 값으로 채워진다
    (Nadaraya-Watson 커널 평균과 같은 계산이다). 흐린 개수가 1e-6 이하인 칸은 NaN으로 둔다.

    Args:
        sigma: 가우시안 폭(칸 단위). 스칼라이거나 (y축, x축) 쌍이다. 0인 축은 섞지 않는다.

    Returns:
        (y 칸 수, x 칸 수) 모양의 평균 |오차| 배열.
    """
    n_y = len(y_edges) - 1
    n_x = len(x_edges) - 1
    x_bin = np.clip(np.digitize(x, x_edges) - 1, 0, n_x - 1)
    y_bin = np.clip(np.digitize(y, y_edges) - 1, 0, n_y - 1)

    sum_grid = np.zeros((n_y, n_x))
    cnt_grid = np.zeros((n_y, n_x))
    np.add.at(sum_grid, (y_bin, x_bin), err)
    np.add.at(cnt_grid, (y_bin, x_bin), 1)

    sum_s = gaussian_filter(sum_grid, sigma=sigma, mode="nearest")
    cnt_s = gaussian_filter(cnt_grid, sigma=sigma, mode="nearest")
    return np.divide(sum_s, cnt_s, out=np.full_like(sum_s, np.nan), where=cnt_s > 1e-6)


def _render_error_heatmap(x: np.ndarray, y_edges: np.ndarray, y: np.ndarray, err: np.ndarray,
                           x_edges: np.ndarray, sigma, figsize, xlabel: str, xticks,
                           title: str, cbar_label: str, out_path: Path, vmax: float) -> None:
    """흐린 오차 격자를 히트맵 한 장으로 그려 저장한다. y축은 관측 용량(Ah), 색 범위는 0~vmax다.

    인자 순서에 주의한다. 두 번째가 y_edges이고 세 번째가 y 값이다.
    """
    grid = _smoothed_error_grid(x, y, err, x_edges, y_edges, sigma=sigma)
    cmap = matplotlib.colormaps["jet"].copy()
    cmap.set_bad("white")

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(np.ma.masked_invalid(grid), origin="lower", aspect="auto", cmap=cmap,
                    extent=[x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]],
                    vmin=0, vmax=vmax, interpolation="bilinear")
    if xticks is not None:
        idx, labels = xticks
        ax.set_xticks(idx)
        ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Observed capacity (Ah)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label=cbar_label)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[test_p1] saved {out_path}")


def _plot_error_heatmaps(pred_dict: dict, spec, figures_dir: Path, tag: str = "test_oracle") -> None:
    """용량 예측 오차의 히트맵 4장을 저장한다.

    y축은 모두 관측 용량(Ah)이다. x축은 방향(충전/방전) 또는 사이클이고, 오차 단위는 절대오차(Ah)
    또는 상대오차(%, |오차|/관측용량*100)다. 두 x축과 두 단위를 곱해 4장이 된다.
    사이클과 용량은 셀마다 거의 한 줄의 궤적이라 점만 찍으면 면이 채워지지 않는다. 그래서 촘촘한
    격자에 모은 뒤 흐려서 이웃 궤적으로 빈틈을 메운다(_smoothed_error_grid).
    파일 이름의 scenario는 방향을 뜻한다. 이름은 옛 형식에 맞춰 남긴 것이다.
    """
    if not _HAS_MPL:
        return

    cap_init = np.asarray(pred_dict["cap_init_raw"], dtype=float)
    cap_true = np.asarray(pred_dict["cap_true_raw"], dtype=float) * cap_init
    cap_pred = np.asarray(pred_dict["cap_pred_raw"], dtype=float) * cap_init
    err_ah = np.abs(cap_pred - cap_true)
    err_pct = err_ah / cap_true * 100.0
    cycles = np.asarray(pred_dict["cycles"], dtype=float)
    scen_idx = np.asarray(pred_dict["scen_idx"], dtype=int)

    y_edges = np.linspace(cap_true.min(), cap_true.max(), 181)

    # scen_idx(0=충전, 1=방전)는 정수라 그대로 모으면 방향마다 40칸 중 한 칸에만 점이 몰려
    # 바늘처럼 가늘게 보인다. 방향 칸 안에서 x를 ±0.45만큼 무작위로 흩어 폭을 채운 뒤 모은다.
    # x축 sigma를 작게 잡아 두 방향이 서로 섞이지 않게 한다. 난수 시드는 0으로 고정한다.
    scen_names = list(spec.scenario_names)
    n_scen = len(scen_names)
    rng = np.random.default_rng(0)
    x_jittered = scen_idx.astype(float) + rng.uniform(-0.45, 0.45, size=scen_idx.shape)
    x_edges1 = np.linspace(-0.5, n_scen - 0.5, n_scen * 40 + 1)
    x_edges2 = np.linspace(cycles.min(), cycles.max(), 251)
    xticks1 = (list(range(n_scen)), scen_names)

    # 파일 이름에 접미사가 없으면 절대오차(Ah), _pct가 붙으면 상대오차(%)다.
    # 색 범위의 최댓값은 흐리기 전 오차의 99번째 백분위수로 잡는다. 흐린 격자에서 잡으면 큰 오차가
    # 희석돼 색 범위가 좁아진다.
    for suffix, unit, err, cbar_label in (("", "Ah", err_ah, "mean |error| (Ah)"),
                                           ("_pct", "%", err_pct, "mean |error| (%)")):
        vmax = float(np.percentile(err, 99))
        _render_error_heatmap(
            x_jittered, y_edges, cap_true, err, x_edges1, sigma=(3, 1.5),
            figsize=(max(6, n_scen * 1.4), 6), xlabel="", xticks=xticks1,
            title=f"SCR {tag} — mean |error| ({unit}), interpolated: scenario x capacity",
            cbar_label=cbar_label,
            out_path=figures_dir / f"error_heatmap_capacity_scenario{suffix}_{tag}.png",
            vmax=vmax,
        )
        _render_error_heatmap(
            cycles, y_edges, cap_true, err, x_edges2, sigma=3,
            figsize=(7, 6), xlabel="Cycle", xticks=None,
            title=f"SCR {tag} — mean |error| ({unit}), interpolated: cycle x capacity",
            cbar_label=cbar_label,
            out_path=figures_dir / f"error_heatmap_capacity_cycle{suffix}_{tag}.png",
            vmax=vmax,
        )


_CATEGORY_COLORS = {
    "stat":  "#1f77b4",
    "diff":  "#ff7f0e",
    "lfp":   "#2ca02c",
    "morph": "#9467bd",
}


def _rank_scores(names: list[str], probs: list[float]) -> dict[str, float]:
    """gate_prob가 큰 순서로 순위를 매겨 이름별 점수 (N - 순위 + 1) / N을 돌려준다.

    1위는 1.0, 꼴찌는 1/N이다. N은 이름 개수다.
    """
    n = len(names)
    order = sorted(range(n), key=lambda i: -probs[i])
    scores = {}
    for rank, i in enumerate(order, start=1):
        scores[names[i]] = (n - rank + 1) / n
    return scores


def _plot_hi_importance_ranking(run_dir: Path, figures_dir: Path, spec) -> None:
    """HI별 중요도 점수를 두 방향에 대해 평균해 가로 막대로 그린다.

    gates/regression_HIs.json에서 방향별 gate_prob 순위를 읽어 _rank_scores로 점수를 매긴다.
    HI 이름에서 방향 접미사를 떼어 같은 HI끼리 모으고(예: stat_v_mean_cw) 두 방향의 점수를
    평균한다. 막대 색은 이름의 첫 토막인 범주(stat, diff, lfp, morph)를 따른다.
    json이 없으면 그리지 않는다.
    """
    if not _HAS_MPL:
        return
    for _font in ("Malgun Gothic", "AppleGothic", "NanumGothic"):
        if _font in {f.name for f in matplotlib.font_manager.fontManager.ttflist}:
            plt.rcParams["font.family"] = _font
            break
    plt.rcParams["axes.unicode_minus"] = False
    raw_path = run_dir / "gates" / "regression_HIs.json"
    if not raw_path.exists():
        print(f"[test_p1] {raw_path} 없음 — HI 중요도 랭킹 플랏 스킵")
        return
    raw_json = json.loads(raw_path.read_text(encoding="utf-8"))

    # 방향 접미사를 뗀 HI 이름별로 두 방향의 점수를 모아 평균한다.
    raw_scores_by_concept: dict[str, list[float]] = {}
    raw_category: dict[str, str] = {}
    for s in range(spec.n_scenarios):
        seg_name = raw_json.get(f"seg_{s}_seg_name")
        names = raw_json.get(f"seg_{s}_names")
        probs = raw_json.get(f"seg_{s}_probs")
        if not names:
            continue
        suffix = f"_{seg_name}"
        concepts = [n[: -len(suffix)] if n.endswith(suffix) else n for n in names]
        scores = _rank_scores(concepts, probs)
        for c, sc in scores.items():
            raw_scores_by_concept.setdefault(c, []).append(sc)
            raw_category.setdefault(c, c.split("_", 1)[0] if "_" in c else c)
    raw_avg = {c: sum(v) / len(v) for c, v in raw_scores_by_concept.items()}
    raw_sorted = sorted(raw_avg.items(), key=lambda kv: -kv[1])

    n_raw = len(raw_sorted)
    fig, ax_raw = plt.subplots(1, 1, figsize=(6.5, max(4.0, 0.16 * max(n_raw, 1))))

    if raw_sorted:
        y = np.arange(n_raw)
        vals = [v for _, v in raw_sorted]
        colors = [_CATEGORY_COLORS.get(raw_category[c], "#888888") for c, _ in raw_sorted]
        ax_raw.barh(y, vals, color=colors, height=0.8)
        ax_raw.set_yticks(y)
        ax_raw.set_yticklabels([c for c, _ in raw_sorted], fontsize=6.5)
        ax_raw.invert_yaxis()
        ax_raw.set_xlabel("평균 중요도 점수 (시나리오 평균, rank/N 정규화)")
        ax_raw.set_title(f"raw HI (n={n_raw}, 시나리오 {spec.n_scenarios}개 평균)", fontsize=10.5, fontweight="bold")
        cat_handles = [plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=col, markersize=8, label=cat)
                       for cat, col in _CATEGORY_COLORS.items()]
        ax_raw.legend(handles=cat_handles, loc="lower right", fontsize=7.5, title="카테고리", title_fontsize=7.5)
    else:
        ax_raw.axis("off")

    fig.suptitle(f"HI 중요도 랭킹 — {run_dir.name}", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_path = figures_dir / "hi_importance_ranking.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[test_p1] 저장: {out_path}")


def _export_for_visualize(run_dir: Path, evaluator: SCREvaluator, test_modes: dict) -> None:
    """metrics/metrics.json과 predictions/test_predictions.csv를 저장한다.

    csv는 세그먼트마다 한 줄이다. soh는 초기 용량 대비 비율이고, Ah 열은 거기에 초기 용량을 곱한
    값이다. 선택된 HI 목록은 여기서 만들지 않는다. gates/regression_effective_HIs.json(train.py)과
    gates/hi_selection_split.json(plot_hi_selection_split.py)에 있다.
    """
    pred = test_modes["oracle"]["_pred"]

    metrics_dir = run_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_out = {"test": evaluator.strip_modes_for_json(test_modes)}
    (metrics_dir / "metrics.json").write_text(
        json.dumps(metrics_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    predictions_dir = run_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    def _write_predictions_csv(path: Path, p: dict) -> None:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["cell_id", "cycle", "seg_name", "soh_true", "soh_pred",
                        "cap_true_Ah", "cap_pred_Ah"])
            for i in range(len(p["cell_ids"])):
                cap_init = float(p["cap_init_raw"][i])
                soh_true = float(p["cap_true_raw"][i])
                soh_pred = float(p["cap_pred_raw"][i])
                w.writerow([p["cell_ids"][i], int(p["cycles"][i]), p["seg_names"][i],
                            soh_true, soh_pred, soh_true * cap_init, soh_pred * cap_init])

    _write_predictions_csv(predictions_dir / "test_predictions.csv", pred)

    print(f"[test_p1] 평가 파일 저장: {metrics_dir}, {predictions_dir}")


if __name__ == "__main__":
    main()
