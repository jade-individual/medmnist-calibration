"""Metric definitions, calibration, and risk-coverage tests."""

from __future__ import annotations

import numpy as np
import pytest

from calibration_medmnist.metrics import (
    classification_metrics,
    fit_temperature,
    reliability_table,
    risk_at_coverage,
    risk_coverage_curve,
    temperature_nll,
)


def test_reliability_table_matches_a_manual_ece() -> None:
    probabilities = np.array([[0.8, 0.2], [0.3, 0.7], [0.6, 0.4]])
    labels = np.array([0, 1, 0])
    ece, table = reliability_table(probabilities, labels, n_bins=2)
    assert ece == pytest.approx(0.3, abs=1e-12)
    assert sum(entry["count"] for entry in table) == 3
    assert table[0]["count"] == 0
    assert table[1]["accuracy"] == pytest.approx(1.0)
    assert table[1]["confidence"] == pytest.approx(0.7)


def test_risk_coverage_curve_matches_a_hand_calculated_example() -> None:
    probabilities = np.array([[0.9, 0.1], [0.8, 0.2], [0.6, 0.4], [0.3, 0.7]])
    labels = np.array([1, 0, 1, 1])
    curve = risk_coverage_curve(labels, probabilities)
    assert curve["aurc"] == pytest.approx((1.0 + 0.5 + 1.0 / 3.0 + 0.5) / 4.0)
    assert curve["augrc"] == pytest.approx((1.0 + 1.0 + 1.0 + 2.0) / 16.0)
    risks = risk_at_coverage(curve, [0.5, 0.75, 1.0])
    assert risks["0.5"] == pytest.approx(0.5)
    assert risks["0.75"] == pytest.approx(1.0 / 3.0)
    assert risks["1"] == pytest.approx(0.5)


def test_task_metrics_use_pneumonia_as_positive_class() -> None:
    logits = np.array([[0.0, 3.0], [3.0, -2.0], [-2.0, 3.0], [2.0, 1.0]])
    labels = np.array([1, 0, 1, 1])
    metrics = classification_metrics(logits, labels, n_bins=5)
    assert metrics["confusion_matrix"] == [[1, 0], [1, 2]]
    assert metrics["sensitivity"] == pytest.approx(2.0 / 3.0)
    assert metrics["specificity"] == pytest.approx(1.0)
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert 0.0 <= metrics["ece"] <= 1.0
    assert sum(item["count"] for item in metrics["reliability"]) == 4


def test_temperature_nll_and_fit_improve_on_miscalibrated_logits() -> None:
    logits = np.array(
        [
            [5.0, -2.0],
            [-2.0, 5.0],
            [4.0, -1.0],
            [-1.0, 4.0],
            [3.0, -1.0],
            [-1.0, 3.0],
            [1.0, -1.0],
            [-1.0, 1.0],
        ]
    )
    labels = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    before = temperature_nll(logits, labels, 1.0)
    temperature = fit_temperature(logits, labels)
    after = temperature_nll(logits, labels, temperature)
    assert temperature > 0.0
    assert after <= before + 1e-9
    assert temperature_nll(np.zeros((2, 2)), np.array([0, 1]), 1.0) == pytest.approx(
        np.log(2.0)
    )


def test_perfect_confidence_has_near_zero_ece() -> None:
    logits = np.array([[80.0, -80.0], [-80.0, 80.0], [80.0, -80.0], [-80.0, 80.0]])
    labels = np.array([0, 1, 0, 1])
    metrics = classification_metrics(logits, labels, n_bins=15)
    assert metrics["accuracy"] == 1.0
    assert metrics["ece"] < 1e-10
    assert metrics["aurc"] == 0.0
    assert metrics["augrc"] == 0.0
