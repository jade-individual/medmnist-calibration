"""Leakage, split, and preprocessing tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from calibration_medmnist.config import DataConfig
from calibration_medmnist.data import build_datasets, make_inner_split


def _write_fake_archive(root: Path) -> None:
    rng = np.random.default_rng(7)

    def images(count: int) -> np.ndarray:
        return rng.integers(0, 256, size=(count, 12, 12), dtype=np.uint8)

    np.savez(
        root / "pneumoniamnist.npz",
        train_images=images(40),
        train_labels=np.tile([0, 1], 20).reshape(-1, 1).astype(np.uint8),
        val_images=images(8),
        val_labels=np.tile([0, 1], 4).reshape(-1, 1).astype(np.uint8),
        test_images=images(8),
        test_labels=np.tile([0, 1], 4).reshape(-1, 1).astype(np.uint8),
    )


def test_inner_split_is_stratified_and_disjoint() -> None:
    labels = np.tile([0, 1], 20)
    train_idx, val_idx = make_inner_split(labels, val_fraction=0.2, split_seed=123)
    assert len(np.intersect1d(train_idx, val_idx)) == 0
    assert len(train_idx) + len(val_idx) == labels.size
    assert np.sum(labels[val_idx] == 0) == 4
    assert np.sum(labels[val_idx] == 1) == 4


def test_build_datasets_keeps_roles_separate_and_normalizes_train(
    tmp_path: Path,
) -> None:
    _write_fake_archive(tmp_path)
    config = DataConfig(
        root=tmp_path,
        image_size=16,
        val_fraction=0.2,
        split_seed=2026,
        max_train_samples=24,
        max_val_samples=8,
        max_calibration_samples=6,
        max_test_samples=6,
    )
    bundle = build_datasets(config)
    assert len(bundle.train) == 24
    assert len(bundle.val) == 8
    assert len(bundle.calibration) == 6
    assert len(bundle.test) == 6
    assert set(bundle.train_indices.tolist()).isdisjoint(bundle.val_indices.tolist())
    assert len(np.unique(bundle.calibration_indices)) == 6
    assert len(np.unique(bundle.test_indices)) == 6
    assert np.all((bundle.calibration_indices >= 0) & (bundle.calibration_indices < 8))
    assert np.all((bundle.test_indices >= 0) & (bundle.test_indices < 8))
    assert bundle.train.tensors[0].shape[1:] == (1, 16, 16)
    assert abs(float(bundle.train.tensors[0].mean())) < 1e-5
    assert abs(float(bundle.train.tensors[0].std(unbiased=False)) - 1.0) < 1e-4
    assert bundle.raw_sizes == {
        "official_train": 40,
        "official_val": 8,
        "official_test": 8,
    }
