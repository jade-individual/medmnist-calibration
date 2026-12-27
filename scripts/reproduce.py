"""Run data download, all experiments, aggregation, and figures in one command."""

from __future__ import annotations

import argparse
from pathlib import Path

from calibration_medmnist.cli import _run_suite
from calibration_medmnist.config import load_config
from calibration_medmnist.data import download_pneumoniamnist
from calibration_medmnist.plots import (
    plot_architecture,
    plot_dataset_overview,
    plot_error_gallery,
    plot_reliability_curves,
    plot_risk_coverage,
    plot_summary,
    plot_training_curves,
)
from calibration_medmnist.summarize import summarize_results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    download_pneumoniamnist(config.data.root)
    raw = args.results / "raw"
    summary_dir = args.results / "summary"
    figures_dir = args.results / "figures"
    _run_suite(config, raw, args.artifacts / "checkpoints", args.force)
    summarize_results(raw, summary_dir)
    plot_training_curves(raw, figures_dir / "training_curves.png")
    plot_reliability_curves(raw, figures_dir / "reliability_diagrams.png")
    plot_risk_coverage(raw, figures_dir / "risk_coverage.png")
    plot_summary(summary_dir / "summary.json", figures_dir / "metric_summary.png")
    plot_dataset_overview(config.data.root, figures_dir / "dataset_overview.png")
    plot_error_gallery(raw, config.data.root, figures_dir / "error_gallery.png")
    plot_architecture(figures_dir / "architecture.png")
    print(f"Reproduction complete. Results: {args.results}")


if __name__ == "__main__":
    main()
