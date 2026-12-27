"""Typed configuration loading for the calibration experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DataConfig:
    """Data, split, and loader settings."""

    root: Path
    image_size: int = 64
    batch_size: int = 64
    val_fraction: float = 0.1
    split_seed: int = 2026
    num_workers: int = 0
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    max_calibration_samples: int | None = None
    max_test_samples: int | None = None


@dataclass(frozen=True)
class ModelConfig:
    """Small convolutional classifier settings."""

    channels: tuple[int, ...] = (16, 32, 64)
    dropout: float = 0.2
    num_classes: int = 2


@dataclass(frozen=True)
class TrainConfig:
    """Optimization and model-selection settings."""

    max_epochs: int = 30
    patience: int = 8
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    num_threads: int = 8
    focal_gamma: float = 2.0
    bsce_gamma: float = 2.0
    bsce_norm: float = 2.0


@dataclass(frozen=True)
class EvaluationConfig:
    """Metric and selective-prediction settings."""

    ece_bins: int = 15
    coverage_levels: tuple[float, ...] = (0.8, 0.9, 1.0)


@dataclass(frozen=True)
class ExperimentConfig:
    """Complete, validated configuration for one experiment suite."""

    name: str
    data: DataConfig
    model: ModelConfig
    train: TrainConfig
    evaluation: EvaluationConfig
    main_losses: tuple[str, ...] = ("ce", "focal", "bsce_gra")
    ablation_losses: tuple[str, ...] = ("bsce_gra_no_sg",)
    seeds: tuple[int, ...] = (0, 1, 2)

    def loss_names(self) -> list[str]:
        """Return main losses first, followed by ablation losses."""
        return [*self.main_losses, *self.ablation_losses]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "name": self.name,
            "data": {
                "root": str(self.data.root),
                "image_size": self.data.image_size,
                "batch_size": self.data.batch_size,
                "val_fraction": self.data.val_fraction,
                "split_seed": self.data.split_seed,
                "num_workers": self.data.num_workers,
                "max_train_samples": self.data.max_train_samples,
                "max_val_samples": self.data.max_val_samples,
                "max_calibration_samples": self.data.max_calibration_samples,
                "max_test_samples": self.data.max_test_samples,
            },
            "model": {
                "channels": list(self.model.channels),
                "dropout": self.model.dropout,
                "num_classes": self.model.num_classes,
            },
            "train": {
                "max_epochs": self.train.max_epochs,
                "patience": self.train.patience,
                "learning_rate": self.train.learning_rate,
                "weight_decay": self.train.weight_decay,
                "num_threads": self.train.num_threads,
                "focal_gamma": self.train.focal_gamma,
                "bsce_gamma": self.train.bsce_gamma,
                "bsce_norm": self.train.bsce_norm,
            },
            "evaluation": {
                "ece_bins": self.evaluation.ece_bins,
                "coverage_levels": list(self.evaluation.coverage_levels),
            },
            "main_losses": list(self.main_losses),
            "ablation_losses": list(self.ablation_losses),
            "seeds": list(self.seeds),
        }


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping, got {type(value).__name__}")
    return value


def _tuple_of_int(value: Any, name: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty list")
    result = tuple(int(item) for item in value)
    if any(item <= 0 for item in result):
        raise ValueError(f"{name} must contain positive integers")
    return result


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate a YAML experiment configuration.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        A validated, immutable experiment configuration.

    Raises:
        FileNotFoundError: The configuration file does not exist.
        ValueError: A section or field has an invalid shape or value.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = _require_mapping(raw, "config")
    data_raw = _require_mapping(root["data"], "data")
    model_raw = _require_mapping(root["model"], "model")
    train_raw = _require_mapping(root["train"], "train")
    evaluation_raw = _require_mapping(root["evaluation"], "evaluation")
    data = DataConfig(
        root=Path(data_raw["root"]),
        image_size=int(data_raw.get("image_size", 64)),
        batch_size=int(data_raw.get("batch_size", 64)),
        val_fraction=float(data_raw.get("val_fraction", 0.1)),
        split_seed=int(data_raw.get("split_seed", 2026)),
        num_workers=int(data_raw.get("num_workers", 0)),
        max_train_samples=data_raw.get("max_train_samples"),
        max_val_samples=data_raw.get("max_val_samples"),
        max_calibration_samples=data_raw.get("max_calibration_samples"),
        max_test_samples=data_raw.get("max_test_samples"),
    )
    config = ExperimentConfig(
        name=str(root.get("name", "calibration-medmnist")),
        data=data,
        model=ModelConfig(
            channels=_tuple_of_int(
                model_raw.get("channels", [16, 32, 64]), "model.channels"
            ),
            dropout=float(model_raw.get("dropout", 0.2)),
            num_classes=int(model_raw.get("num_classes", 2)),
        ),
        train=TrainConfig(
            max_epochs=int(train_raw.get("max_epochs", 30)),
            patience=int(train_raw.get("patience", 8)),
            learning_rate=float(train_raw.get("learning_rate", 0.001)),
            weight_decay=float(train_raw.get("weight_decay", 0.0001)),
            num_threads=int(train_raw.get("num_threads", 8)),
            focal_gamma=float(train_raw.get("focal_gamma", 2.0)),
            bsce_gamma=float(train_raw.get("bsce_gamma", 2.0)),
            bsce_norm=float(train_raw.get("bsce_norm", 2.0)),
        ),
        evaluation=EvaluationConfig(
            ece_bins=int(evaluation_raw.get("ece_bins", 15)),
            coverage_levels=tuple(
                float(item)
                for item in evaluation_raw.get("coverage_levels", [0.8, 0.9, 1.0])
            ),
        ),
        main_losses=tuple(root.get("main_losses", ["ce", "focal", "bsce_gra"])),
        ablation_losses=tuple(root.get("ablation_losses", ["bsce_gra_no_sg"])),
        seeds=tuple(int(item) for item in root.get("seeds", [0, 1, 2])),
    )
    _validate_config(config)
    return config


def _validate_config(config: ExperimentConfig) -> None:
    if config.data.image_size < 16:
        raise ValueError("data.image_size must be at least 16")
    if not 0.0 < config.data.val_fraction < 0.5:
        raise ValueError("data.val_fraction must lie between 0 and 0.5")
    if not config.seeds:
        raise ValueError("seeds must not be empty")
    if len(set(config.seeds)) != len(config.seeds):
        raise ValueError("seeds must be unique")
    if not 0.0 <= config.model.dropout < 1.0:
        raise ValueError("model.dropout must be in [0, 1)")
    if config.train.max_epochs < 1 or config.train.patience < 1:
        raise ValueError("train.max_epochs and train.patience must be positive")
    if config.train.learning_rate <= 0.0:
        raise ValueError("train.learning_rate must be positive")
    if any(not 0.0 < level <= 1.0 for level in config.evaluation.coverage_levels):
        raise ValueError("coverage_levels must lie in (0, 1]")
    if config.evaluation.ece_bins < 2:
        raise ValueError("evaluation.ece_bins must be at least 2")
