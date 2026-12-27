"""Aggregate raw experiment results into auditable seed-level tables."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCALAR_METRICS = [
    "accuracy",
    "auroc",
    "macro_f1",
    "sensitivity",
    "specificity",
    "nll",
    "brier",
    "ece",
    "adaptive_ece",
    "mean_confidence",
    "overconfidence_gap",
    "aurc",
    "augrc",
]


def _flatten_run(metrics: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "run_name": metrics["run_name"],
        "loss": metrics["loss"],
        "seed": metrics["seed"],
        "best_epoch": metrics["best_epoch"],
        "epochs_run": metrics["epochs_run"],
        "temperature": metrics["temperature"],
        "fit_seconds": metrics["fit_seconds"],
        "inference_ms_per_sample": metrics["inference_ms_per_sample"],
        "num_parameters": metrics["num_parameters"],
        "calibration_nll_before": metrics["calibration_nll_before"],
        "calibration_nll_after": metrics["calibration_nll_after"],
    }
    for phase in ("pre", "post"):
        values = metrics[f"metrics_{phase}"]
        for key in SCALAR_METRICS:
            row[f"{key}_{phase}"] = values[key]
        for coverage, risk in values["risk_at_coverage"].items():
            row[f"risk_cov_{float(coverage):.1f}_{phase}"] = risk
    return row


def _aggregate_by_loss(frame: pd.DataFrame) -> list[dict[str, Any]]:
    aggregates: list[dict[str, Any]] = []
    ordered_losses = list(dict.fromkeys(frame["loss"].tolist()))
    for loss in ordered_losses:
        group = frame[frame["loss"] == loss]
        entry: dict[str, Any] = {"loss": loss, "n": int(len(group))}
        for metric in SCALAR_METRICS:
            for phase in ("pre", "post"):
                values = group[f"{metric}_{phase}"].to_numpy(dtype=float)
                entry[f"{metric}_{phase}"] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
                }
        for coverage in (0.8, 0.9, 1.0):
            values = group[f"risk_cov_{coverage:.1f}_pre"].to_numpy(dtype=float)
            entry[f"risk_cov_{coverage:.1f}_pre"] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
            }
        for key in (
            "temperature",
            "fit_seconds",
            "inference_ms_per_sample",
            "num_parameters",
            "best_epoch",
            "epochs_run",
        ):
            values = group[key].to_numpy(dtype=float)
            entry[key] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
            }
        aggregates.append(entry)
    return aggregates


def _git_commit(repo: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def summarize_results(
    results_dir: str | Path, output_dir: str | Path
) -> dict[str, Any]:
    """Read raw metrics and write seed-level and aggregated CSV/JSON files."""
    results_path = Path(results_dir)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    metrics_files = sorted(results_path.glob("*/metrics.json"))
    if not metrics_files:
        raise FileNotFoundError(f"No */metrics.json under {results_path}")
    metrics = [json.loads(path.read_text(encoding="utf-8")) for path in metrics_files]
    seed_rows = [_flatten_run(item) for item in metrics]
    seed_frame = pd.DataFrame(seed_rows)
    ordered = [
        name
        for name in ("ce", "focal", "bsce_gra", "bsce_gra_no_sg")
        if name in set(seed_frame["loss"])
    ]
    ordered.extend(sorted(set(seed_frame["loss"]) - set(ordered)))
    seed_frame["loss"] = pd.Categorical(
        seed_frame["loss"], categories=ordered, ordered=True
    )
    seed_frame = seed_frame.sort_values(["loss", "seed"]).reset_index(drop=True)
    seed_frame.to_csv(destination / "seed_metrics.csv", index=False)

    aggregates = _aggregate_by_loss(seed_frame)
    summary = {
        "n_runs": len(metrics),
        "seeds": sorted({int(item["seed"]) for item in metrics}),
        "losses": list(dict.fromkeys(item["loss"] for item in metrics)),
        "aggregates": aggregates,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
    }
    (destination / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    long_rows: list[dict[str, Any]] = []
    for aggregate in aggregates:
        for key, value in aggregate.items():
            if isinstance(value, dict) and "mean" in value:
                long_rows.append(
                    {
                        "loss": aggregate["loss"],
                        "n": aggregate["n"],
                        "metric": key,
                        "mean": value["mean"],
                        "std": value["std"],
                    }
                )
    pd.DataFrame(long_rows).to_csv(destination / "summary.csv", index=False)
    inventory = seed_frame[
        [
            "run_name",
            "loss",
            "seed",
            "best_epoch",
            "epochs_run",
            "temperature",
            "fit_seconds",
            "inference_ms_per_sample",
            "num_parameters",
        ]
    ].copy()
    inventory.to_csv(destination / "run_inventory.csv", index=False)
    return summary
