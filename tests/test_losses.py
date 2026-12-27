"""Loss and gradient-correctness tests."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from calibration_medmnist.config import TrainConfig
from calibration_medmnist.losses import BSCEGRALoss, FocalLoss, build_loss


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    logits = torch.tensor(
        [[1.2, -0.4], [-0.3, 0.9], [0.2, 0.1], [0.5, -0.7]], dtype=torch.float32
    )
    labels = torch.tensor([0, 1, 1, 0], dtype=torch.long)
    return logits, labels


def test_focal_with_zero_gamma_equals_cross_entropy() -> None:
    logits, labels = _batch()
    torch.testing.assert_close(
        FocalLoss(gamma=0.0)(logits, labels), F.cross_entropy(logits, labels)
    )


def test_focal_matches_manual_weighting() -> None:
    logits, labels = _batch()
    probabilities = torch.softmax(logits, dim=1)
    target_probability = probabilities.gather(1, labels[:, None]).squeeze(1)
    manual = -(1.0 - target_probability).pow(2.0) * target_probability.log()
    torch.testing.assert_close(FocalLoss(gamma=2.0)(logits, labels), manual.mean())


def test_bsce_gra_uncertainty_is_brier_score_for_standard_setting() -> None:
    logits, labels = _batch()
    loss = BSCEGRALoss(gamma=2.0, norm_order=2.0)
    probabilities = torch.softmax(logits, dim=1)
    one_hot = F.one_hot(labels, num_classes=2).float()
    brier = ((probabilities - one_hot) ** 2).sum(dim=1)
    torch.testing.assert_close(loss.uncertainty(logits, labels), brier)


def test_bsce_gra_gradient_uses_stop_gradient_weight() -> None:
    logits, labels = _batch()
    logits.requires_grad_(True)
    loss = BSCEGRALoss(gamma=2.0, norm_order=2.0, detach_weight=True)
    value = loss(logits, labels)
    actual_grad = torch.autograd.grad(value, logits, retain_graph=True)[0]
    detached_weight = loss.uncertainty(logits.detach(), labels)
    ce_per_example = F.cross_entropy(logits, labels, reduction="none")
    ce_grad = torch.autograd.grad(ce_per_example.sum(), logits, retain_graph=True)[0]
    expected_grad = detached_weight[:, None] * ce_grad / labels.size(0)
    torch.testing.assert_close(actual_grad, expected_grad)
    assert value.item() == pytest.approx(
        (detached_weight * ce_per_example.detach()).mean().item(), abs=1e-6
    )


def test_removing_stop_gradient_changes_the_gradient() -> None:
    logits, labels = _batch()
    detached = BSCEGRALoss(gamma=2.0, norm_order=2.0, detach_weight=True)
    coupled = BSCEGRALoss(gamma=2.0, norm_order=2.0, detach_weight=False)
    logits_detached = logits.clone().requires_grad_(True)
    logits_coupled = logits.clone().requires_grad_(True)
    grad_detached = torch.autograd.grad(
        detached(logits_detached, labels), logits_detached
    )[0]
    grad_coupled = torch.autograd.grad(coupled(logits_coupled, labels), logits_coupled)[
        0
    ]
    assert not torch.allclose(grad_detached, grad_coupled)


def test_invalid_loss_name_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown loss"):
        build_loss("not_a_loss", TrainConfig())
