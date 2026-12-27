"""Calibration losses: cross-entropy, focal loss, BSCE-GRA, and ablation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import TrainConfig


class FocalLoss(nn.Module):
    """Multiclass focal loss with a fixed focusing parameter."""

    def __init__(self, gamma: float = 2.0) -> None:
        super().__init__()
        if gamma < 0.0:
            raise ValueError("gamma must be non-negative")
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return the mean focal loss for logits with shape (N, C)."""
        log_probabilities = F.log_softmax(logits, dim=1)
        target_log_prob = log_probabilities.gather(1, targets.unsqueeze(1)).squeeze(1)
        target_probability = target_log_prob.exp()
        loss = -(1.0 - target_probability).pow(self.gamma) * target_log_prob
        return loss.mean()


class BSCEGRALoss(nn.Module):
    """Gradient-reweighted cross-entropy using generalized Brier uncertainty.

    The weight is u = ||softmax(z) - one_hot(y)||_p ** gamma and the loss is
    -stop_gradient(u) * log(softmax(z)[y]). With p=2 and gamma=2, u is the
    standard summed Brier score.
    """

    def __init__(
        self, gamma: float = 2.0, norm_order: float = 2.0, detach_weight: bool = True
    ) -> None:
        super().__init__()
        if gamma <= 0.0:
            raise ValueError("gamma must be positive")
        if norm_order <= 0.0:
            raise ValueError("norm_order must be positive")
        self.gamma = gamma
        self.norm_order = norm_order
        self.detach_weight = detach_weight

    def uncertainty(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute the sample-wise generalized Brier weight."""
        probabilities = F.softmax(logits, dim=1)
        one_hot = F.one_hot(targets, num_classes=logits.size(1)).to(probabilities.dtype)
        difference = probabilities - one_hot
        norms = torch.linalg.vector_norm(difference, ord=self.norm_order, dim=1)
        return norms.pow(self.gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return the mean BSCE-GRA loss for logits with shape (N, C)."""
        uncertainty = self.uncertainty(logits, targets)
        if self.detach_weight:
            uncertainty = uncertainty.detach()
        cross_entropy = F.cross_entropy(logits, targets, reduction="none")
        return (uncertainty * cross_entropy).mean()


def build_loss(loss_name: str, config: TrainConfig) -> nn.Module:
    """Create a loss by CLI-safe identifier.

    Supported names are ce, focal, bsce_gra and the ablation bsce_gra_no_sg
    (identical weighting without stop-gradient).

    Raises:
        ValueError: The loss name is unknown.
    """
    if loss_name == "ce":
        return nn.CrossEntropyLoss()
    if loss_name == "focal":
        return FocalLoss(gamma=config.focal_gamma)
    if loss_name == "bsce_gra":
        return BSCEGRALoss(
            gamma=config.bsce_gamma,
            norm_order=config.bsce_norm,
            detach_weight=True,
        )
    if loss_name == "bsce_gra_no_sg":
        return BSCEGRALoss(
            gamma=config.bsce_gamma,
            norm_order=config.bsce_norm,
            detach_weight=False,
        )
    raise ValueError(f"Unknown loss: {loss_name}")
