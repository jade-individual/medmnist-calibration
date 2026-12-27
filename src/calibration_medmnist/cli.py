"""Command-line entry points for data, training, results, and figures."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from .config import ExperimentConfig, load_config

LOGGER = logging.getLogger("calibration_medmnist")


def _configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _add_config(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, required=True, help="Experiment YAML.")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")


def _run_suite(
    config: ExperimentConfig, output: Path, checkpoint_dir: Path, force: bool
) -> None:
    from .data import build_datasets, save_split_indices
    from .train import run_training

    datasets = build_datasets(config.data)
    output.mkdir(parents=True, exist_ok=True)
    split_path = output.parent / "splits" / f"split_seed{config.data.split_seed}.json"
    save_split_indices(datasets, split_path)
    LOGGER.info(
        "Loaded sizes: train=%d, inner_val=%d, calibration=%d, test=%d",
        len(datasets.train),
        len(datasets.val),
        len(datasets.calibration),
        len(datasets.test),
    )
    for loss_name in config.loss_names():
        for seed in config.seeds:
            run_name = f"{loss_name}_seed{seed}"
            run_dir = output / run_name
            metrics_file = run_dir / "metrics.json"
            if metrics_file.exists() and not force:
                LOGGER.info("Skipping existing run %s (use --force to rerun)", run_name)
                continue
            LOGGER.info("Running %s", run_name)
            run_training(
                config,
                datasets,
                loss_name,
                seed,
                run_dir,
                checkpoint_dir,
            )
    manifest = {
        "config": config.to_dict(),
        "runs": [
            f"{loss}_seed{seed}"
            for loss in config.loss_names()
            for seed in config.seeds
        ],
    }
    (output / "suite_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


def _command_download(args: argparse.Namespace) -> int:
    from .data import download_pneumoniamnist

    archive = download_pneumoniamnist(args.root)
    print(f"Dataset ready: {archive}")
    return 0


def _command_train_one(args: argparse.Namespace) -> int:
    from .data import build_datasets
    from .train import run_training

    config = load_config(args.config)
    datasets = build_datasets(config.data)
    run_name = f"{args.loss}_seed{args.seed}"
    output = args.output / run_name
    metrics = run_training(
        config,
        datasets,
        args.loss,
        args.seed,
        output,
        args.checkpoint_dir,
    )
    pre = metrics["metrics_pre"]
    print(
        f"{run_name}: accuracy={pre['accuracy']:.4f}, "
        f"ECE={pre['ece']:.4f}, AUGRC={pre['augrc']:.4f}"
    )
    return 0


def _command_suite(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    _run_suite(config, args.output, args.checkpoint_dir, args.force)
    print(f"Suite complete: {args.output}")
    return 0


def _command_summarize(args: argparse.Namespace) -> int:
    from .summarize import summarize_results

    summary = summarize_results(args.results, args.output)
    print(
        f"Summarized {summary['n_runs']} runs across "
        f"{len(summary['losses'])} losses -> {args.output}"
    )
    return 0


def _command_figures(args: argparse.Namespace) -> int:
    from . import plots

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    plots.plot_training_curves(args.results, output / "training_curves.png")
    plots.plot_reliability_curves(args.results, output / "reliability_diagrams.png")
    plots.plot_risk_coverage(args.results, output / "risk_coverage.png")
    plots.plot_summary(args.summary, output / "metric_summary.png")
    plots.plot_dataset_overview(args.data_root, output / "dataset_overview.png")
    plots.plot_error_gallery(args.results, args.data_root, output / "error_gallery.png")
    plots.plot_architecture(output / "architecture.png")
    print(f"Figures written to {output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser with all supported commands."""
    parser = argparse.ArgumentParser(
        prog="calibration-medmnist",
        description="Course-scale BSCE-GRA reproduction on PneumoniaMNIST.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download", help="Download PneumoniaMNIST.")
    download.add_argument("--root", type=Path, default=Path("data/raw"))
    download.set_defaults(handler=_command_download)

    train_one = subparsers.add_parser("train-one", help="Train one loss and seed.")
    _add_config(train_one)
    train_one.add_argument("--loss", type=str, required=True)
    train_one.add_argument("--seed", type=int, required=True)
    train_one.add_argument("--output", type=Path, default=Path("results/raw"))
    train_one.add_argument(
        "--checkpoint-dir", type=Path, default=Path("artifacts/checkpoints")
    )
    train_one.set_defaults(handler=_command_train_one)

    suite = subparsers.add_parser(
        "suite", help="Run the complete configured experiment matrix."
    )
    _add_config(suite)
    suite.add_argument("--output", type=Path, default=Path("results/raw"))
    suite.add_argument(
        "--checkpoint-dir", type=Path, default=Path("artifacts/checkpoints")
    )
    suite.add_argument(
        "--force", action="store_true", help="Re-run completed directories."
    )
    suite.set_defaults(handler=_command_suite)

    summarize = subparsers.add_parser(
        "summarize", help="Aggregate raw metrics by loss."
    )
    summarize.add_argument("--results", type=Path, default=Path("results/raw"))
    summarize.add_argument("--output", type=Path, default=Path("results/summary"))
    summarize.set_defaults(handler=_command_summarize)

    figures = subparsers.add_parser("figures", help="Generate report-ready figures.")
    figures.add_argument("--results", type=Path, default=Path("results/raw"))
    figures.add_argument(
        "--summary", type=Path, default=Path("results/summary/summary.json")
    )
    figures.add_argument("--output", type=Path, default=Path("results/figures"))
    figures.add_argument("--data-root", type=Path, default=Path("data/raw"))
    figures.set_defaults(handler=_command_figures)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(getattr(args, "verbose", False))
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
