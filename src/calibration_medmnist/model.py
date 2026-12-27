"""Compact convolutional classifier for 64x64 grayscale chest images."""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import ModelConfig


class SmallCNN(nn.Module):
    """A three-block CNN with global average pooling and dropout."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if not 0.0 <= config.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if config.num_classes < 2:
            raise ValueError("num_classes must be at least two")
        layers: list[nn.Module] = []
        in_channels = 1
        for channels in config.channels:
            layers.extend(
                [
                    nn.Conv2d(
                        in_channels, channels, kernel_size=3, padding=1, bias=False
                    ),
                    nn.BatchNorm2d(channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2),
                ]
            )
            in_channels = channels
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(output_size=1),
            nn.Flatten(),
            nn.Dropout(config.dropout),
            nn.Linear(in_channels, config.num_classes),
        )
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Map normalized images (N, 1, H, W) to logits (N, C)."""
        return self.classifier(self.features(inputs))


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable model parameters."""
    return sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
