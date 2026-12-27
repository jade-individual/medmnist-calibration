"""Data loading, leakage-safe splitting, and deterministic preprocessing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset

from .config import DataConfig


@dataclass(frozen=True)
class DataBundle:
    """Normalized datasets, their indices, and fitted preprocessing values."""

    train: TensorDataset
    val: TensorDataset
    calibration: TensorDataset
    test: TensorDataset
    train_indices: np.ndarray
    val_indices: np.ndarray
    calibration_indices: np.ndarray
    test_indices: np.ndarray
    raw_sizes: dict[str, int]
    mean: float
    std: float


@dataclass(frozen=True)
class ArrayBundle:
    """Raw uint8 arrays loaded from the MedMNIST archive."""

    train_images: np.ndarray
    train_labels: np.ndarray
    val_images: np.ndarray
    val_labels: np.ndarray
    test_images: np.ndarray
    test_labels: np.ndarray


def download_pneumoniamnist(root: str | Path) -> Path:
    """Download the 28x28 PneumoniaMNIST archive into the target directory.

    Args:
        root: Directory that will contain pneumoniamnist.npz.

    Returns:
        Path to the downloaded archive.
    """
    from medmnist import PneumoniaMNIST

    destination = Path(root)
    destination.mkdir(parents=True, exist_ok=True)
    PneumoniaMNIST(split="train", root=str(destination), download=True, size=28)
    archive = destination / "pneumoniamnist.npz"
    if not archive.exists():
        raise FileNotFoundError(f"MedMNIST did not create expected archive: {archive}")
    return archive


def load_pneumoniamnist(root: str | Path) -> ArrayBundle:
    """Load raw arrays from pneumoniamnist.npz.

    Images are (N, 28, 28) uint8 and labels are (N, 1) uint8. Identifiers in
    the returned bundle are converted to one-dimensional int64 arrays.

    Raises:
        FileNotFoundError: The archive is absent.
        ValueError: A required array is missing or malformed.
    """
    archive = Path(root) / "pneumoniamnist.npz"
    if not archive.exists():
        raise FileNotFoundError(
            f"Dataset archive not found: {archive}. Run the download command first."
        )
    with np.load(archive) as arrays:
        required = [
            "train_images",
            "train_labels",
            "val_images",
            "val_labels",
            "test_images",
            "test_labels",
        ]
        missing = [name for name in required if name not in arrays.files]
        if missing:
            raise ValueError(f"Dataset archive is missing arrays: {missing}")
        loaded = {name: np.asarray(arrays[name]) for name in required}
    for split in ("train", "val", "test"):
        images = loaded[f"{split}_images"]
        labels = loaded[f"{split}_labels"].reshape(-1)
        if images.ndim != 3 or images.shape[0] != labels.shape[0]:
            raise ValueError(
                f"Malformed {split} arrays: {images.shape}, {labels.shape}"
            )
    return ArrayBundle(
        train_images=loaded["train_images"],
        train_labels=loaded["train_labels"].reshape(-1).astype(np.int64),
        val_images=loaded["val_images"],
        val_labels=loaded["val_labels"].reshape(-1).astype(np.int64),
        test_images=loaded["test_images"],
        test_labels=loaded["test_labels"].reshape(-1).astype(np.int64),
    )


def make_inner_split(
    labels: np.ndarray, val_fraction: float, split_seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Stratify official training labels into inner-train and inner-validation.

    Official validation is reserved for temperature fitting and official test
    labels are never used for model selection.
    """
    if labels.ndim != 1 or labels.size < 4:
        raise ValueError("labels must be one-dimensional with at least four items")
    indices = np.arange(labels.size)
    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_fraction,
        random_state=split_seed,
        stratify=labels,
    )
    return np.sort(train_idx), np.sort(val_idx)


def _subset_indices(indices: np.ndarray, limit: int | None, seed: int) -> np.ndarray:
    if limit is None or limit >= indices.size:
        return indices
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(indices, size=limit, replace=False))


def _as_tensor_dataset(
    images: torch.Tensor, labels: torch.Tensor, indices: np.ndarray
) -> TensorDataset:
    return TensorDataset(images[indices], labels[indices])


def build_datasets(config: DataConfig) -> DataBundle:
    """Load, split, resize, and normalize the data without leakage.

    Normalization mean and standard deviation are estimated on inner-training
    rows only. Bilinear resizing is identical for every split.
    """
    arrays = load_pneumoniamnist(config.root)
    train_idx, val_idx = make_inner_split(
        arrays.train_labels, config.val_fraction, config.split_seed
    )
    train_idx = _subset_indices(
        train_idx, config.max_train_samples, config.split_seed + 1
    )
    val_idx = _subset_indices(val_idx, config.max_val_samples, config.split_seed + 2)
    calibration_idx = _subset_indices(
        np.arange(arrays.val_labels.size),
        config.max_calibration_samples,
        config.split_seed + 3,
    )
    test_idx = _subset_indices(
        np.arange(arrays.test_labels.size),
        config.max_test_samples,
        config.split_seed + 4,
    )

    def to_images(raw: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(raw.astype(np.float32) / 255.0).unsqueeze(1)
        resized = F.interpolate(
            tensor,
            size=(config.image_size, config.image_size),
            mode="bilinear",
            align_corners=False,
        )
        return resized.clamp_(0.0, 1.0)

    train_images = to_images(arrays.train_images)
    val_images = to_images(arrays.val_images)
    test_images = to_images(arrays.test_images)
    all_train_labels = torch.from_numpy(arrays.train_labels)
    val_labels = torch.from_numpy(arrays.val_labels)
    test_labels = torch.from_numpy(arrays.test_labels)

    mean = float(train_images[train_idx].mean().item())
    std = max(float(train_images[train_idx].std(unbiased=False).item()), 1e-6)
    train_images = (train_images - mean) / std
    val_images = (val_images - mean) / std
    test_images = (test_images - mean) / std

    return DataBundle(
        train=_as_tensor_dataset(train_images, all_train_labels, train_idx),
        val=_as_tensor_dataset(train_images, all_train_labels, val_idx),
        calibration=_as_tensor_dataset(val_images, val_labels, calibration_idx),
        test=_as_tensor_dataset(test_images, test_labels, test_idx),
        train_indices=train_idx,
        val_indices=val_idx,
        calibration_indices=calibration_idx,
        test_indices=test_idx,
        raw_sizes={
            "official_train": int(arrays.train_labels.size),
            "official_val": int(arrays.val_labels.size),
            "official_test": int(arrays.test_labels.size),
        },
        mean=mean,
        std=std,
    )


def save_split_indices(datasets: DataBundle, destination: str | Path) -> None:
    """Persist dataset indices and fitted normalization values for audit."""
    payload = {
        "description": "Indices into the official train/val/test arrays.",
        "train": datasets.train_indices.tolist(),
        "inner_val": datasets.val_indices.tolist(),
        "calibration": datasets.calibration_indices.tolist(),
        "test": datasets.test_indices.tolist(),
        "normalization": {"mean": datasets.mean, "std": datasets.std},
        "raw_sizes": datasets.raw_sizes,
    }
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
