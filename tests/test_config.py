"""Configuration contract tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from calibration_medmnist.config import load_config


def test_default_config_has_expected_experiment_matrix() -> None:
    config = load_config(Path("configs/default.yaml"))
    assert config.loss_names() == ["ce", "focal", "bsce_gra", "bsce_gra_no_sg"]
    assert config.seeds == (0, 1, 2)
    assert config.data.image_size == 64
    assert config.evaluation.ece_bins == 15
    assert config.train.bsce_gamma == 2.0
    assert config.train.bsce_norm == 2.0


def test_missing_config_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Config file not found"):
        load_config(tmp_path / "missing.yaml")
