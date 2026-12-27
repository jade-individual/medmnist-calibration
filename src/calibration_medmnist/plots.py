"""Publication-style figures generated from saved results and raw data."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .data import load_pneumoniamnist

LOSS_ORDER = ["ce", "focal", "bsce_gra", "bsce_gra_no_sg"]
STYLE = {
    "ce": {"label": "CE", "color": "#4C566A"},
    "focal": {"label": "Focal (gamma=2)", "color": "#D08770"},
    "bsce_gra": {"label": "BSCE-GRA", "color": "#5E81AC"},
    "bsce_gra_no_sg": {"label": "BSCE-GRA w/o stop-grad", "color": "#B48EAD"},
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 120,
            "savefig.dpi": 220,
            "legend.frameon": False,
        }
    )


def _load_metrics(results_dir: str | Path) -> list[dict[str, Any]]:
    path = Path(results_dir)
    metrics = [
        json.loads(file.read_text(encoding="utf-8"))
        for file in sorted(path.glob("*/metrics.json"))
    ]
    if not metrics:
        raise FileNotFoundError(f"No */metrics.json under {path}")
    return metrics


def _ordered_losses(metrics: list[dict[str, Any]]) -> list[str]:
    present = {item["loss"] for item in metrics}
    order = [name for name in LOSS_ORDER if name in present]
    order.extend(sorted(present - set(order)))
    return order


def _save(figure: plt.Figure, output: str | Path) -> None:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight", dpi=220)
    plt.close(figure)


def plot_training_curves(results_dir: str | Path, output: str | Path) -> None:
    """Plot mean validation CE and training objective with seed dispersion."""
    _style()
    metrics = _load_metrics(results_dir)
    results_path = Path(results_dir)
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 3.9))
    for loss in _ordered_losses(metrics):
        histories = []
        for item in metrics:
            if item["loss"] != loss:
                continue
            frame = pd.read_csv(results_path / item["run_name"] / "history.csv")
            histories.append(frame)
        if not histories:
            continue
        maximum_epoch = max(int(frame["epoch"].max()) for frame in histories)
        for column, axis in zip(("train_objective", "val_ce"), axes, strict=True):
            values = np.full((len(histories), maximum_epoch), np.nan)
            for row, frame in enumerate(histories):
                values[row, : len(frame)] = frame[column].to_numpy(dtype=float)
            epochs = np.arange(1, maximum_epoch + 1)
            mean = np.nanmean(values, axis=0)
            std = np.nanstd(values, axis=0)
            visible = np.isfinite(mean)
            style = STYLE.get(loss, {"label": loss, "color": None})
            axis.plot(
                epochs[visible],
                mean[visible],
                color=style["color"],
                label=style["label"],
            )
            axis.fill_between(
                epochs[visible],
                (mean - std)[visible],
                (mean + std)[visible],
                color=style["color"],
                alpha=0.16,
                linewidth=0,
            )
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Training objective")
    axes[0].set_title("(a) Training objective")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Inner-validation cross-entropy")
    axes[1].set_title("(b) Validation NLL used for model selection")
    for axis in axes:
        axis.grid(alpha=0.2, linewidth=0.6)
    handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02)
    )
    figure.tight_layout(rect=(0.0, 0.09, 1.0, 1.0))
    _save(figure, output)


def plot_reliability_curves(results_dir: str | Path, output: str | Path) -> None:
    """Plot reliability diagrams before and after calibration per loss."""
    _style()
    metrics = _load_metrics(results_dir)
    main_losses = [
        name for name in _ordered_losses(metrics) if name != "bsce_gra_no_sg"
    ]
    figure, axes = plt.subplots(
        2, len(main_losses), figsize=(4.1 * len(main_losses), 6.8)
    )
    axes = np.atleast_2d(axes)
    for column, loss in enumerate(main_losses):
        group = [item for item in metrics if item["loss"] == loss]
        for row, phase in enumerate(("pre", "post")):
            axis = axes[row, column]
            confidence_lists = []
            accuracy_lists = []
            for item in group:
                table = item[f"metrics_{phase}"]["reliability"]
                confidence_lists.append(
                    [
                        entry["confidence"] if entry["count"] else np.nan
                        for entry in table
                    ]
                )
                accuracy_lists.append(
                    [entry["accuracy"] if entry["count"] else np.nan for entry in table]
                )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                confidence_mean = np.nanmean(
                    np.asarray(confidence_lists, dtype=float), axis=0
                )
                accuracy_mean = np.nanmean(
                    np.asarray(accuracy_lists, dtype=float), axis=0
                )
            axis.plot([0, 1], [0, 1], linestyle=":", color="#777777", linewidth=1.0)
            axis.plot(
                confidence_mean,
                accuracy_mean,
                "o-",
                markersize=3.4,
                linewidth=1.4,
                color=STYLE[loss]["color"],
            )
            axis.set_xlim(0, 1)
            axis.set_ylim(0, 1)
            axis.grid(alpha=0.2, linewidth=0.6)
            axis.set_xlabel("Mean confidence")
            if column == 0:
                axis.set_ylabel("Accuracy in bin")
            phase_label = (
                "Before temperature scaling"
                if phase == "pre"
                else "After temperature scaling"
            )
            axis.set_title(f"{STYLE[loss]['label']} | {phase_label}", fontsize=9.5)
    figure.tight_layout()
    _save(figure, output)


def plot_risk_coverage(results_dir: str | Path, output: str | Path) -> None:
    """Plot mean selective and generalized risk over coverage."""
    _style()
    metrics = _load_metrics(results_dir)
    main_losses = [
        name for name in _ordered_losses(metrics) if name != "bsce_gra_no_sg"
    ]
    grid = np.linspace(0.0, 1.0, 201)
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    for loss in main_losses:
        group = [item for item in metrics if item["loss"] == loss]
        selective_values = []
        generalized_values = []
        for item in group:
            curve = item["metrics_pre"]["risk_curve"]
            coverage = np.asarray(curve["coverage"])
            selective_values.append(
                np.interp(grid, coverage, np.asarray(curve["selective_risk"]))
            )
            generalized_values.append(
                np.interp(grid, coverage, np.asarray(curve["generalized_risk"]))
            )
        selective = np.asarray(selective_values)
        generalized = np.asarray(generalized_values)
        label = STYLE[loss]["label"]
        for axis, values, kind in (
            (axes[0], selective, "Selective risk"),
            (axes[1], generalized, "Generalized risk"),
        ):
            mean = values.mean(axis=0)
            std = (
                values.std(axis=0, ddof=1)
                if values.shape[0] > 1
                else np.zeros_like(mean)
            )
            axis.plot(grid, mean, color=STYLE[loss]["color"], label=label)
            axis.fill_between(
                grid,
                mean - std,
                mean + std,
                color=STYLE[loss]["color"],
                alpha=0.14,
                linewidth=0,
            )
            axis.set_xlabel("Coverage")
            axis.set_ylabel(kind)
            axis.set_xlim(0, 1)
            axis.grid(alpha=0.2, linewidth=0.6)
    axes[0].set_title("(a) Selective risk | AURC")
    axes[1].set_title("(b) Generalized risk | AUGRC")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01)
    )
    figure.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
    _save(figure, output)


def plot_summary(summary_path: str | Path, output: str | Path) -> None:
    """Plot aggregate calibration and selective-risk metrics with seed SD."""
    _style()
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    aggregates = [
        entry for entry in summary["aggregates"] if entry["loss"] != "bsce_gra_no_sg"
    ]
    names = [
        STYLE.get(entry["loss"], {"label": entry["loss"]})["label"]
        for entry in aggregates
    ]
    colors = [
        STYLE.get(entry["loss"], {"color": "#777777"})["color"] for entry in aggregates
    ]
    panels = [
        ("ece_pre", "ECE before scaling", "Lower is better"),
        ("ece_post", "ECE after scaling", "Lower is better"),
        ("augrc_pre", "AUGRC", "Lower is better"),
        ("risk_cov_0.8_pre", "Selective risk at 80% coverage", "Lower is better"),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(10.4, 6.6))
    for axis, (key, title, direction) in zip(axes.ravel(), panels, strict=True):
        means = [entry[key]["mean"] for entry in aggregates]
        stds = [entry[key]["std"] for entry in aggregates]
        axis.bar(
            range(len(names)), means, color=colors, yerr=stds, capsize=3, width=0.65
        )
        axis.set_xticks(range(len(names)), names, rotation=12, ha="right")
        axis.set_title(f"{title} ({direction.lower()})")
        axis.grid(axis="y", alpha=0.2, linewidth=0.6)
        axis.set_axisbelow(True)
    figure.tight_layout()
    _save(figure, output)


def plot_dataset_overview(data_root: str | Path, output: str | Path) -> None:
    """Show class-balanced training examples and class counts for every split."""
    _style()
    arrays = load_pneumoniamnist(data_root)
    figure = plt.figure(figsize=(10.8, 4.1))
    grid = figure.add_gridspec(
        2, 5, width_ratios=[1, 1, 1, 1, 1.25], wspace=0.25, hspace=0.25
    )
    for class_id, name in ((0, "normal"), (1, "pneumonia")):
        indices = np.flatnonzero(arrays.train_labels == class_id)[:4]
        for column, index in enumerate(indices):
            axis = figure.add_subplot(grid[class_id, column])
            axis.imshow(arrays.train_images[index], cmap="gray", vmin=0, vmax=255)
            axis.axis("off")
            axis.set_title(f"train {name}", fontsize=8.5)
    axis = figure.add_subplot(grid[:, 4])
    splits = ["train", "val", "test"]
    normal_counts = [
        int(np.sum(arrays.__getattribute__(f"{split}_labels") == 0)) for split in splits
    ]
    pneumonia_counts = [
        int(np.sum(arrays.__getattribute__(f"{split}_labels") == 1)) for split in splits
    ]
    x = np.arange(len(splits))
    axis.bar(x, normal_counts, label="normal", color="#81A1C1")
    axis.bar(
        x, pneumonia_counts, bottom=normal_counts, label="pneumonia", color="#BF616A"
    )
    for index, total in enumerate(
        np.asarray(normal_counts) + np.asarray(pneumonia_counts)
    ):
        axis.text(index, total + 60, str(int(total)), ha="center", fontsize=8)
    axis.set_xticks(x, splits)
    axis.set_ylabel("Number of images")
    axis.set_title("Official split sizes")
    axis.legend(fontsize=8)
    axis.grid(axis="y", alpha=0.2, linewidth=0.6)
    figure.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.12)
    _save(figure, output)


def select_representative_bsce_run(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Choose the median-AUGRC BSCE-GRA seed for qualitative error inspection."""
    candidates = sorted(
        (item for item in metrics if item["loss"] == "bsce_gra"),
        key=lambda item: item["metrics_pre"]["augrc"],
    )
    if not candidates:
        raise ValueError("No BSCE-GRA run is available")
    return candidates[len(candidates) // 2]


def plot_error_gallery(
    results_dir: str | Path,
    data_root: str | Path,
    output: str | Path,
    n_images: int = 8,
) -> None:
    """Display the most-confident BSCE-GRA test errors for one median seed."""
    _style()
    metrics = _load_metrics(results_dir)
    run = select_representative_bsce_run(metrics)
    frame = pd.read_csv(Path(results_dir) / run["run_name"] / "predictions.csv")
    errors = frame[frame["correct_pre"] == 0].sort_values(
        "confidence_pre", ascending=False
    )
    chosen = errors.head(n_images)
    arrays = load_pneumoniamnist(data_root)
    figure, axes = plt.subplots(2, 4, figsize=(9.6, 6.2))
    for index, axis in enumerate(axes.ravel()):
        axis.axis("off")
        if index >= len(chosen):
            continue
        row = chosen.iloc[index]
        image = arrays.test_images[int(row["test_index"])]
        true_text = "pneumonia" if int(row["true_label"]) == 1 else "normal"
        pred_text = "pneumonia" if int(row["pred_pre"]) == 1 else "normal"
        axis.imshow(image, cmap="gray", vmin=0, vmax=255)
        title = (
            f"true {true_text} -> pred {pred_text}"
            f"\nconfidence {row['confidence_pre']:.3f}"
        )
        axis.set_title(title, fontsize=8.2, pad=4)
    figure.suptitle(
        f"Most-confident BSCE-GRA errors | seed {run['seed']} | test only", fontsize=11
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.95), h_pad=1.7, w_pad=0.6)
    _save(figure, output)


def plot_architecture(output: str | Path) -> None:
    """Draw the shared CNN and the two evaluation stages."""
    _style()
    figure, axis = plt.subplots(figsize=(12.4, 3.5))
    axis.set_xlim(0, 12.4)
    axis.set_ylim(0, 3.5)
    axis.axis("off")
    boxes = [
        (0.1, 2.05, 1.3, 0.8, "Input\n1 x 64 x 64"),
        (
            1.8,
            2.05,
            2.0,
            0.8,
            "3 x Conv-BN-ReLU-Pool\nchannels 16 / 32 / 64",
        ),
        (4.2, 2.05, 1.5, 0.8, "GAP -> Dropout 0.2\n-> Linear(64 -> 2)"),
        (6.1, 2.05, 1.3, 0.8, "Logits z\n2 classes"),
        (7.9, 2.05, 2.1, 0.8, "Training loss\nCE / Focal / BSCE-GRA"),
        (7.9, 0.55, 2.1, 0.8, "Temperature scaling\nfit T on official val"),
        (10.35, 0.55, 1.85, 0.8, "Selective prediction\nconfidence -> risk-coverage"),
    ]
    for x, y, width, height, text in boxes:
        patch = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            facecolor="#E5E9F0",
            edgecolor="#4C566A",
            linewidth=1.0,
        )
        axis.add_patch(patch)
        axis.text(
            x + width / 2,
            y + height / 2,
            text,
            ha="center",
            va="center",
            fontsize=7.6,
        )
    for start, end in [
        ((1.4, 2.45), (1.8, 2.45)),
        ((3.8, 2.45), (4.2, 2.45)),
        ((5.7, 2.45), (6.1, 2.45)),
        ((7.4, 2.45), (7.9, 2.45)),
        ((8.95, 2.05), (8.95, 1.35)),
        ((10.0, 0.95), (10.35, 0.95)),
    ]:
        axis.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="->",
                color="#4C566A",
                mutation_scale=12,
                linewidth=1.1,
            )
        )
    axis.text(
        8.85,
        1.48,
        "after training",
        ha="right",
        va="bottom",
        fontsize=7.5,
        color="#555555",
    )
    figure.tight_layout()
    _save(figure, output)
