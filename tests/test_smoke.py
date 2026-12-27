"""Fast end-to-end smoke test on synthetic 16x16 data."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from calibration_medmnist.config import load_config
from calibration_medmnist.data import build_datasets
from calibration_medmnist.summarize import summarize_results
from calibration_medmnist.train import run_training


def _fake_archive(root: Path) -> None:
    rng = np.random.default_rng(1)

    def make_images(count: int) -> np.ndarray:
        images = rng.integers(0, 70, size=(count, 16, 16), dtype=np.uint8)
        return images

    np.savez(
        root / "pneumoniamnist.npz",
        train_images=make_images(40),
        train_labels=np.tile([0, 1], 20).reshape(-1, 1).astype(np.uint8),
        val_images=make_images(12),
        val_labels=np.tile([0, 1], 6).reshape(-1, 1).astype(np.uint8),
        test_images=make_images(12),
        test_labels=np.tile([0, 1], 6).reshape(-1, 1).astype(np.uint8),
    )


def test_full_pipeline_writes_traceable_artifacts(tmp_path: Path) -> None:
    _fake_archive(tmp_path)
    base = load_config(Path("configs/smoke.yaml"))
    data = replace(
        base.data,
        root=tmp_path,
        image_size=16,
        batch_size=8,
        max_train_samples=24,
        max_val_samples=8,
        max_calibration_samples=8,
        max_test_samples=8,
        val_fraction=0.2,
    )
    config = replace(
        base,
        data=data,
        train=replace(base.train, max_epochs=1, patience=1, num_threads=2),
        seeds=(0,),
    )
    datasets = build_datasets(config.data)
    assert len(datasets.test) == 8
    run_dir = tmp_path / "raw" / "bsce_gra_seed0"
    metrics = run_training(
        config, datasets, "bsce_gra", 0, run_dir, tmp_path / "checkpoints"
    )
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "history.csv").exists()
    assert (run_dir / "predictions.csv").exists()
    assert (tmp_path / "checkpoints" / "bsce_gra_seed0.pt").exists()
    assert len(pd.read_csv(run_dir / "predictions.csv")) == 8
    assert metrics["num_parameters"] > 100
    assert 0.0 <= metrics["metrics_pre"]["ece"] <= 1.0
    assert metrics["temperature"] > 0.0
    summary = summarize_results(tmp_path / "raw", tmp_path / "summary")
    assert summary["n_runs"] == 1
    assert summary["aggregates"][0]["n"] == 1
    assert (
        json.loads((tmp_path / "summary" / "summary.json").read_text())["n_runs"] == 1
    )
