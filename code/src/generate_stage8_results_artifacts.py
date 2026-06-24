from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_DIR = PROJECT_ROOT / "outputs" / "formal" / "summary"
FORMAL_TEST_DIR = PROJECT_ROOT / "outputs" / "formal" / "test"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "formal" / "figures"
ADDENDUM_DIR = SUMMARY_DIR / "provenance_addendum"
DOC_PATH = PROJECT_ROOT / "docs" / "08_results_and_figures.md"
WINDOW_MANIFEST_DIR = PROJECT_ROOT / "data" / "processed"

MODEL_ORDER = [
    "lstm_direct",
    "transformer_direct",
    "decomp_tcn_transformer_direct",
]
MODEL_LABELS = {
    "lstm_direct": "LSTM",
    "transformer_direct": "Transformer",
    "decomp_tcn_transformer_direct": "Decomp-TCN-Transformer",
}
MODEL_COLORS = {
    "lstm_direct": "#4C78A8",
    "transformer_direct": "#F58518",
    "decomp_tcn_transformer_direct": "#54A24B",
}
HORIZONS = [90, 365]


@dataclass(frozen=True)
class TestRecord:
    model_type: str
    horizon: int
    seed: int
    checkpoint_sha256: str
    base_formal_manifest_sha256: str
    current_formal_manifest_sha256: str
    formal_test_execution_lock_sha256: str
    stage_7_5_amendment_sha256: str
    stage_7_6_lock_amendment_sha256: str
    test_metrics_path: str
    test_predictions_path: str


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIGURE_DIR / f"{stem}.png"
    pdf_path = FIGURE_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    for path in [png_path, pdf_path]:
        if not path.exists() or path.stat().st_size == 0:
            raise RuntimeError(f"figure write failed: {path}")


def build_provenance_addendum() -> tuple[list[dict[str, Any]], str]:
    per_run_rows = read_csv(SUMMARY_DIR / "per_run_results.csv")
    expected_keys = {
        (
            row["model_type"],
            int(row["horizon"]),
            int(row["seed"]),
            row["checkpoint_sha256"],
        )
        for row in per_run_rows
    }

    records: list[dict[str, Any]] = []
    actual_keys: set[tuple[str, int, int, str]] = set()

    for metrics_path in sorted(FORMAL_TEST_DIR.glob("*/*/seed*/test_metrics.json")):
        metrics = json.loads(metrics_path.read_text())
        metadata_path = metrics_path.with_name("test_evaluation_metadata.json")
        metadata = json.loads(metadata_path.read_text())
        predictions_path = metrics_path.with_name("test_predictions.npz")

        row = {
            "model_type": metrics["model_type"],
            "horizon": int(metrics["horizon"]),
            "seed": int(metrics["seed"]),
            "checkpoint_sha256": metrics["checkpoint_sha256"],
            "base_formal_manifest_sha256": metrics["base_formal_manifest_sha256"],
            "current_formal_manifest_sha256": metrics["current_formal_manifest_sha256"],
            "formal_test_execution_lock_sha256": metrics["formal_test_execution_lock_sha256"],
            "stage_7_5_amendment_sha256": metrics["stage_7_5_amendment_sha256"],
            "stage_7_6_lock_amendment_sha256": metrics["stage_7_6_lock_amendment_sha256"],
            "test_metrics_path": str(metrics_path.relative_to(PROJECT_ROOT)),
            "test_predictions_path": str(predictions_path.relative_to(PROJECT_ROOT)),
        }
        actual_keys.add(
            (
                row["model_type"],
                row["horizon"],
                row["seed"],
                row["checkpoint_sha256"],
            )
        )

        for key in [
            "model_type",
            "horizon",
            "seed",
            "checkpoint_sha256",
            "base_formal_manifest_sha256",
            "current_formal_manifest_sha256",
            "formal_test_execution_lock_sha256",
            "stage_7_5_amendment_sha256",
            "stage_7_6_lock_amendment_sha256",
        ]:
            if key not in metadata and key not in metrics:
                raise RuntimeError(f"missing provenance field {key} in {metrics_path}")

        records.append(row)

    if len(records) != 30:
        raise RuntimeError(f"expected 30 provenance rows, got {len(records)}")
    if actual_keys != expected_keys:
        missing = expected_keys - actual_keys
        extra = actual_keys - expected_keys
        raise RuntimeError(f"provenance mismatch: missing={missing} extra={extra}")

    records.sort(key=lambda x: (x["model_type"], x["horizon"], x["seed"]))
    addendum_path = ADDENDUM_DIR / "per_run_provenance_addendum.csv"
    fieldnames = [
        "model_type",
        "horizon",
        "seed",
        "checkpoint_sha256",
        "base_formal_manifest_sha256",
        "current_formal_manifest_sha256",
        "formal_test_execution_lock_sha256",
        "stage_7_5_amendment_sha256",
        "stage_7_6_lock_amendment_sha256",
        "test_metrics_path",
        "test_predictions_path",
    ]
    write_csv(addendum_path, records, fieldnames)

    blank_manifest_rows = sum(
        1 for row in per_run_rows if not row.get("manifest_sha256", "").strip()
    )
    audit_md = ADDENDUM_DIR / "provenance_addendum_audit.md"
    audit_text = (
        "# Provenance Addendum Audit\n\n"
        "- addendum rows: 30\n"
        f"- per_run_results.csv rows with blank manifest_sha256: {blank_manifest_rows}\n"
        "- finding: `per_run_results.csv` has an empty `manifest_sha256` column because of a summary-field propagation omission.\n"
        "- impact: this omission does not affect frozen test MSE/MAE values or their mean/std statistics.\n"
        "- mitigation: the formal test outputs already preserve the full audit chain, and this addendum copies the required provenance fields without modifying any existing formal summary file.\n"
        "- cross-check: `model_type`, `horizon`, `seed`, and `checkpoint_sha256` match `per_run_results.csv` one-to-one for all 30 runs.\n"
    )
    audit_md.write_text(audit_text)
    return records, audit_text.strip()


def load_summary_rows() -> list[dict[str, str]]:
    rows = read_csv(SUMMARY_DIR / "summary_by_model_horizon.csv")
    if len(rows) != 6:
        raise RuntimeError(f"expected 6 summary rows, got {len(rows)}")
    return rows


def load_per_run_rows() -> list[dict[str, str]]:
    rows = read_csv(SUMMARY_DIR / "per_run_results.csv")
    if len(rows) != 30:
        raise RuntimeError(f"expected 30 per-run rows, got {len(rows)}")
    return rows


def plot_metric_bar(summary_rows: list[dict[str, str]], metric: str, metric_std: str, stem: str, ylabel: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    x = np.arange(len(HORIZONS))
    width = 0.22
    offsets = [-width, 0.0, width]

    for model_idx, model in enumerate(MODEL_ORDER):
        means = []
        stds = []
        for horizon in HORIZONS:
            row = next(r for r in summary_rows if r["model_type"] == model and int(r["horizon"]) == horizon)
            means.append(float(row[metric]))
            stds.append(float(row[metric_std]))
        ax.bar(
            x + offsets[model_idx],
            means,
            width=width,
            color=MODEL_COLORS[model],
            edgecolor="black",
            linewidth=0.7,
            label=MODEL_LABELS[model],
            yerr=stds,
            capsize=4,
        )

    ax.set_xticks(x, [f"H={h}" for h in HORIZONS])
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Forecast Horizon")
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.set_ylim(bottom=0.0)
    fig.text(0.5, 0.01, "Error bar = sample std over 5 seeds", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    save_figure(fig, stem)


def date_range(start: str, end: str) -> list[datetime]:
    start_dt = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")
    days = (end_dt - start_dt).days
    return [start_dt + timedelta(days=i) for i in range(days + 1)]


def masked_truth(y_raw: np.ndarray, mask: np.ndarray) -> np.ndarray:
    y = y_raw.astype(np.float64).copy()
    y[mask == 0] = np.nan
    return y


def load_first_target_window(horizon: int) -> tuple[list[datetime], dict[str, np.ndarray], np.ndarray]:
    manifest_rows = read_csv(WINDOW_MANIFEST_DIR / f"window_manifest_h{horizon}.csv")
    first = next(row for row in manifest_rows if row["split"] == "test")
    dates = date_range(first["target_start_date"], first["target_end_date"])
    if len(dates) != horizon:
        raise RuntimeError(f"target date length mismatch for horizon {horizon}")

    predictions: dict[str, np.ndarray] = {}
    truth: np.ndarray | None = None
    truth_mask: np.ndarray | None = None
    for model in MODEL_ORDER:
        npz_path = FORMAL_TEST_DIR / model / f"h{horizon}" / "seed2026" / "test_predictions.npz"
        data = np.load(npz_path)
        pred = data["prediction_raw"][0].astype(np.float64)
        y_raw = data["y_raw"][0].astype(np.float64)
        mask = data["y_observed_mask"][0].astype(np.uint8)
        predictions[model] = pred
        if truth is None:
            truth = y_raw
            truth_mask = mask
        else:
            if not np.allclose(truth, y_raw):
                raise RuntimeError(f"truth mismatch across models for horizon {horizon}")
            if not np.array_equal(truth_mask, mask):
                raise RuntimeError(f"mask mismatch across models for horizon {horizon}")
    assert truth is not None and truth_mask is not None
    return dates, predictions, masked_truth(truth, truth_mask), truth_mask


def plot_fixed_origin_prediction(horizon: int, stem: str) -> None:
    dates, predictions, truth_masked, truth_mask = load_first_target_window(horizon)
    fig, ax = plt.subplots(figsize=(10.8, 5.4))
    ax.plot(dates, truth_masked, color="black", linewidth=2.0, label="Ground Truth")
    for model in MODEL_ORDER:
        ax.plot(
            dates,
            predictions[model],
            linewidth=1.7,
            color=MODEL_COLORS[model],
            label=MODEL_LABELS[model],
        )
    ax.set_xlabel("Target Date")
    ax.set_ylabel("Daily Sum of Global Active Power")
    ax.set_title(f"First Test Forecast Origin, Seed 2026, H={horizon}")
    ax.legend(frameon=False, ncol=2)
    ax.grid(alpha=0.25, linewidth=0.6)
    first_missing = int(np.sum(truth_mask == 0))
    note = (
        "Illustrative fixed-seed (2026), first test forecast origin; not selected by test performance.\n"
        f"Ground-truth missing targets remain broken (missing count within horizon = {first_missing})."
    )
    fig.text(0.5, 0.01, note, ha="center", fontsize=9)
    fig.autofmt_xdate()
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    save_figure(fig, stem)


def plot_per_seed_mae(per_run_rows: list[dict[str, str]]) -> None:
    fig, ax = plt.subplots(figsize=(10.2, 5.4))
    positions = np.arange(len(MODEL_ORDER) * len(HORIZONS))
    labels = []
    for model_idx, model in enumerate(MODEL_ORDER):
        for horizon_idx, horizon in enumerate(HORIZONS):
            pos = model_idx * len(HORIZONS) + horizon_idx
            labels.append(f"{MODEL_LABELS[model]}\nH={horizon}")
            vals = [
                float(row["test_masked_mae_raw"])
                for row in per_run_rows
                if row["model_type"] == model and int(row["horizon"]) == horizon
            ]
            seeds = [
                int(row["seed"])
                for row in per_run_rows
                if row["model_type"] == model and int(row["horizon"]) == horizon
            ]
            vals = [v for _, v in sorted(zip(seeds, vals))]
            jitter = np.linspace(-0.10, 0.10, num=len(vals))
            ax.scatter(
                np.full(len(vals), pos) + jitter,
                vals,
                s=40,
                color=MODEL_COLORS[model],
                edgecolor="black",
                linewidth=0.5,
                zorder=3,
            )
            mean_val = float(np.mean(vals))
            ax.hlines(mean_val, pos - 0.18, pos + 0.18, color="black", linewidth=1.8, zorder=4)

    ax.set_xticks(positions, labels)
    ax.set_ylabel("Test MAE")
    ax.set_xlabel("Model and Horizon")
    ax.set_title("Per-Seed Test MAE with Group Means")
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    fig.text(0.5, 0.01, "Each point is one independent seed; black segment = mean over 5 seeds", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    save_figure(fig, "fig5_test_mae_per_seed")


def build_report_doc(summary_rows: list[dict[str, str]]) -> None:
    lookup = {
        (row["model_type"], int(row["horizon"])): row
        for row in summary_rows
    }
    h90_best = lookup[("transformer_direct", 90)]
    h365_best = lookup[("transformer_direct", 365)]
    h90_improve = (
        (float(lookup[("lstm_direct", 90)]["test_mae_mean"]) - float(h90_best["test_mae_mean"]))
        / float(lookup[("lstm_direct", 90)]["test_mae_mean"])
        * 100.0
    )
    h365_improve = (
        (float(lookup[("lstm_direct", 365)]["test_mae_mean"]) - float(h365_best["test_mae_mean"]))
        / float(lookup[("lstm_direct", 365)]["test_mae_mean"])
        * 100.0
    )

    text = f"""# 阶段 8：正式结果审计补充与图表

## 1. 六组正式结果概览

正式结果来自冻结的 30 个 test 输出，覆盖 3 个模型、2 个 horizon、5 个独立 seed。汇总指标使用 mean ± sample std（ddof=1）。

## 2. 最优模型结论

- H=90：Transformer 的 test MAE 最低，为 {float(h90_best["test_mae_mean"]):.4f}。
- H=365：Transformer 的 test MAE 最低，为 {float(h365_best["test_mae_mean"]):.4f}。
- 从 test MSE 看，Transformer 在 H=90 与 H=365 也都是三种模型中最低。

## 3. Transformer 相对 LSTM 的 MAE 改善比例

- H=90：相对 LSTM，Transformer 的 test MAE 降低了 {h90_improve:.2f}%。
- H=365：相对 LSTM，Transformer 的 test MAE 降低了 {h365_improve:.2f}%。

## 4. 改进模型结果的谨慎解读

Decomp-TCN-Transformer 在本次冻结数据与训练协议下没有取得最优 test MAE。这只能说明在当前数据规模、特征设置、窗口定义与固定超参数下，该结构没有稳定优于纯 Transformer；不能直接推出该结构在更广泛条件下无效。更复杂结构通常也会带来更高的优化敏感性和结果方差。

## 5. Proposed H=90 的方差现象

Decomp-TCN-Transformer 在 H=90 的 test MAE sample std 为 {float(lookup[("decomp_tcn_transformer_direct", 90)]["test_mae_sample_std"]):.4f}，明显高于 LSTM 的 {float(lookup[("lstm_direct", 90)]["test_mae_sample_std"]):.4f} 和 Transformer 的 {float(lookup[("transformer_direct", 90)]["test_mae_sample_std"]):.4f}。这说明该模型在短期任务上的 seed 间波动更大，稳定性相对弱一些。

## 6. 五个 seed 的解读方式

五个 seed 代表五次独立随机初始化与训练过程。课程报告不应只报告单次最优值，而应同时给出五次结果的均值与样本标准差，用来反映方法的平均表现和稳定性。

## 7. 图表说明

- `fig1_test_mae_mean_std`：展示三种模型在 H=90 与 H=365 上的 test MAE mean ± sample std。
- `fig2_test_mse_mean_std`：展示三种模型在 H=90 与 H=365 上的 test MSE mean ± sample std。
- `fig3_h90_first_origin_seed2026_prediction`：固定 seed=2026，固定 test split 的第一个 forecast origin，展示 H=90 的真实曲线与三种模型预测曲线。
- `fig4_h365_first_origin_seed2026_prediction`：固定 seed=2026，固定 test split 的第一个 forecast origin，展示 H=365 的真实曲线与三种模型预测曲线。
- `fig5_test_mae_per_seed`：展示每个模型、每个 horizon 的五个 seed 的 test MAE 点以及该组均值。

## 8. 固定绘图规则

预测曲线图固定使用 seed=2026 和第一个 test forecast origin，未基于 test 指标挑选 seed 或窗口。H=90 与 H=365 的三种模型共用同一 target 日期范围与同一真实标签。真实缺失标签保持断开显示，没有被填补为真值。

## 9. 指标来源与调参隔离

本文档中的所有指标都来自已经冻结的 30 个正式 test 输出。这些 test 结果仅用于最终报告，不用于任何后续调参、重训或 checkpoint 选择。

## 10. Provenance Addendum 的作用

`per_run_results.csv` 中 `manifest_sha256` 列为空，这是汇总阶段的字段传递遗漏，不影响 test MSE/MAE 与均值、标准差的计算。为补全审计链，本阶段新增 `provenance_addendum/per_run_provenance_addendum.csv`，逐条记录 30 个正式 test 输出中的 manifest、lock、amendment 与 checkpoint SHA 信息。该补充表不会覆盖或修改任何既有正式指标文件。
"""
    DOC_PATH.write_text(text)


def verify_outputs() -> tuple[int, list[str]]:
    addendum_rows = read_csv(ADDENDUM_DIR / "per_run_provenance_addendum.csv")
    if len(addendum_rows) != 30:
        raise RuntimeError(f"expected 30 addendum rows, got {len(addendum_rows)}")

    figure_paths = sorted(FIGURE_DIR.glob("*.png")) + sorted(FIGURE_DIR.glob("*.pdf"))
    if len(figure_paths) < 10:
        raise RuntimeError(f"expected at least 10 figure files, got {len(figure_paths)}")
    for path in figure_paths:
        if path.stat().st_size == 0:
            raise RuntimeError(f"empty figure file: {path}")
    return len(addendum_rows), [str(path.relative_to(PROJECT_ROOT)) for path in figure_paths]


def main() -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    ADDENDUM_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows = load_summary_rows()
    per_run_rows = load_per_run_rows()
    build_provenance_addendum()

    plot_metric_bar(
        summary_rows,
        metric="test_mae_mean",
        metric_std="test_mae_sample_std",
        stem="fig1_test_mae_mean_std",
        ylabel="Test MAE",
        title="Test MAE by Model and Forecast Horizon",
    )
    plot_metric_bar(
        summary_rows,
        metric="test_mse_mean",
        metric_std="test_mse_sample_std",
        stem="fig2_test_mse_mean_std",
        ylabel="Test MSE",
        title="Test MSE by Model and Forecast Horizon",
    )
    plot_fixed_origin_prediction(90, "fig3_h90_first_origin_seed2026_prediction")
    plot_fixed_origin_prediction(365, "fig4_h365_first_origin_seed2026_prediction")
    plot_per_seed_mae(per_run_rows)
    build_report_doc(summary_rows)
    verify_outputs()


if __name__ == "__main__":
    main()
