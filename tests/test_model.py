"""Model shape and validation tests."""

from __future__ import annotations

import pytest
import torch

from calibration_medmnist.config import ModelConfig
from calibration_medmnist.model import SmallCNN, count_parameters


def test_small_cnn_returns_two_logits_and_has_trainable_parameters() -> None:
    config = ModelConfig(channels=(4, 8), dropout=0.0, num_classes=2)
    model = SmallCNN(config)
    inputs = torch.randn(3, 1, 64, 64)
    outputs = model(inputs)
    assert outputs.shape == (3, 2)
    assert torch.isfinite(outputs).all()
    assert count_parameters(model) > 100


@pytest.mark.parametrize("dropout", [-0.1, 1.0])
def test_model_rejects_invalid_dropout(dropout: float) -> None:
    with pytest.raises(ValueError, match="dropout"):
        SmallCNN(ModelConfig(dropout=dropout))
