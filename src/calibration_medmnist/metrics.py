"""Task, calibration, efficiency, and selective-prediction metrics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

EPSILON = 1e-12


def _as_probabilities(logits: np.ndarray) -> np.ndarray:
    logits_array = np.asarray(logits, dtype=np.float64)
    if logits_array.ndim != 2 or logits_array.shape[1] < 2:
        raise ValueError("logits must have shape (N, C) with C >= 2")
    shifted = logits_array - logits_array.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def _validate_labels(labels: np.ndarray, n_samples: int, n_classes: int) -> np.ndarray:
    label_array = np.asarray(labels, dtype=np.int64).reshape(-1)
    if label_array.size != n_samples:
        raise ValueError(f"Expected {n_samples} labels, got {label_array.size}")
    if np.any(label_array < 0) or np.any(label_array >= n_classes):
        raise ValueError("labels contain an out-of-range class index")
    return label_array


def reliability_table(
    probabilities: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> tuple[float, list[dict[str, float | int | None]]]:
    """Compute equal-width ECE and per-bin reliability statistics.

    Args:
        probabilities: Array of shape (N, C) containing predicted probabilities.
        labels: Class indices with shape (N,).
        n_bins: Number of equal-width confidence bins.

    Returns:
        Tuple of ECE and a JSON-serializable list of bin statistics. Empty bins
        are retained with a count of zero.
    """
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] < 2:
        raise ValueError("probabilities must have shape (N, C) with C >= 2")
    if n_bins < 2:
        raise ValueError("n_bins must be at least two")
    y = _validate_labels(labels, probs.shape[0], probs.shape[1])
    predicted = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    correct = predicted == y
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(confidence, edges[1:-1]), 0, n_bins - 1)
    table: list[dict[str, float | int | None]] = []
    ece = 0.0
    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        count = int(mask.sum())
        if count == 0:
            table.append(
                {
                    "lower": float(edges[bin_id]),
                    "upper": float(edges[bin_id + 1]),
                    "count": 0,
                    "accuracy": None,
                    "confidence": None,
                    "gap": None,
                }
            )
            continue
        accuracy = float(correct[mask].mean())
        mean_confidence = float(confidence[mask].mean())
        gap = abs(accuracy - mean_confidence)
        ece += (count / probs.shape[0]) * gap
        table.append(
            {
                "lower": float(edges[bin_id]),
                "upper": float(edges[bin_id + 1]),
                "count": count,
                "accuracy": accuracy,
                "confidence": mean_confidence,
                "gap": gap,
            }
        )
    return float(ece), table


def adaptive_ece(
    probabilities: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> float:
    """Compute equal-frequency adaptive ECE for additional calibration evidence."""
    probs = np.asarray(probabilities, dtype=np.float64)
    y = _validate_labels(labels, probs.shape[0], probs.shape[1])
    confidence = probs.max(axis=1)
    predicted = probs.argmax(axis=1)
    order = np.argsort(confidence, kind="stable")
    total = probs.shape[0]
    error = 0.0
    for indices in np.array_split(order, n_bins):
        if indices.size == 0:
            continue
        gap = abs(
            float(np.mean(predicted[indices] == y[indices]))
            - float(np.mean(confidence[indices]))
        )
        error += (indices.size / total) * gap
    return float(error)


def risk_coverage_curve(
    labels: np.ndarray, probabilities: np.ndarray
) -> dict[str, Any]:
    """Compute selective and generalized risk curves by descending confidence.

    For k accepted samples, selective risk is cumulative errors divided by k
    and generalized risk is cumulative errors divided by all N test samples.
    AURC and AUGRC use the empirical step integral over k = 1..N, including
    the zero-coverage origin in the returned curve. Lower is better.
    """
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] < 2:
        raise ValueError("probabilities must have shape (N, C) with C >= 2")
    y = _validate_labels(labels, probs.shape[0], probs.shape[1])
    confidence = probs.max(axis=1)
    predicted = probs.argmax(axis=1)
    errors = (predicted != y).astype(np.float64)
    order = np.argsort(-confidence, kind="stable")
    cumulative_errors = np.cumsum(errors[order])
    accepted = np.arange(1, probs.shape[0] + 1, dtype=np.float64)
    coverage = accepted / probs.shape[0]
    selective_risk = cumulative_errors / accepted
    generalized_risk = cumulative_errors / probs.shape[0]
    return {
        "coverage": np.concatenate(([0.0], coverage)),
        "selective_risk": np.concatenate(([0.0], selective_risk)),
        "generalized_risk": np.concatenate(([0.0], generalized_risk)),
        "sorted_confidence": confidence[order],
        "sorted_errors": errors[order].astype(np.int8),
        "aurc": float(selective_risk.mean()),
        "augrc": float(generalized_risk.mean()),
    }


def risk_at_coverage(
    curve: dict[str, Any], coverage_levels: Sequence[float]
) -> dict[str, float]:
    """Return selective risk at requested coverage levels."""
    coverage = np.asarray(curve["coverage"], dtype=np.float64)
    risk = np.asarray(curve["selective_risk"], dtype=np.float64)
    values: dict[str, float] = {}
    n_total = coverage.size - 1
    for level in coverage_levels:
        if not 0.0 < level <= 1.0:
            raise ValueError("coverage level must lie in (0, 1]")
        accepted = max(1, int(np.ceil(level * n_total)))
        values[f"{level:g}"] = float(risk[accepted])
    return values


def classification_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
    coverage_levels: Sequence[float] = (0.8, 0.9, 1.0),
) -> dict[str, Any]:
    """Return task, calibration, and selective-prediction metrics.

    The positive class is index 1 (pneumonia). Sensitivity is recall for that
    class and specificity is recall for class 0. Brier score sums squared
    probability errors over both classes.
    """
    probs = _as_probabilities(logits)
    y = _validate_labels(labels, probs.shape[0], probs.shape[1])
    if probs.shape[1] != 2:
        raise ValueError("this project's metrics require exactly two classes")
    predicted = probs.argmax(axis=1)
    correct = predicted == y
    one_hot = np.eye(probs.shape[1], dtype=np.float64)[y]
    nll = float(-np.mean(np.log(np.clip(probs[np.arange(y.size), y], EPSILON, 1.0))))
    ece, table = reliability_table(probs, y, n_bins=n_bins)
    curve = risk_coverage_curve(y, probs)
    matrix = confusion_matrix(y, predicted, labels=[0, 1])
    (tn, fp), (fn, tp) = matrix
    sensitivity = float(tp / (tp + fn)) if (tp + fn) else float("nan")
    specificity = float(tn / (tn + fp)) if (tn + fp) else float("nan")
    return {
        "n": int(y.size),
        "accuracy": float(correct.mean()),
        "auroc": float(roc_auc_score(y, probs[:, 1])),
        "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "nll": nll,
        "brier": float(np.mean(np.sum((probs - one_hot) ** 2, axis=1))),
        "ece": float(ece),
        "adaptive_ece": adaptive_ece(probs, y, n_bins=n_bins),
        "mean_confidence": float(probs.max(axis=1).mean()),
        "overconfidence_gap": float(probs.max(axis=1).mean() - correct.mean()),
        "confusion_matrix": matrix.tolist(),
        "reliability": table,
        "aurc": curve["aurc"],
        "augrc": curve["augrc"],
        "risk_at_coverage": risk_at_coverage(curve, coverage_levels),
        "risk_curve": {
            "coverage": curve["coverage"].tolist(),
            "selective_risk": curve["selective_risk"].tolist(),
            "generalized_risk": curve["generalized_risk"].tolist(),
        },
    }


def temperature_nll(
    logits: np.ndarray, labels: np.ndarray, temperature: float
) -> float:
    """Compute mean negative log-likelihood after dividing logits by T."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    logits_array = np.asarray(logits, dtype=np.float64)
    if logits_array.ndim != 2:
        raise ValueError("logits must be a two-dimensional array")
    y = _validate_labels(labels, logits_array.shape[0], logits_array.shape[1])
    scaled = logits_array / float(temperature)
    normalizer = logsumexp(scaled, axis=1)
    nll = normalizer - scaled[np.arange(y.size), y]
    return float(np.mean(nll))


def fit_temperature(
    logits: np.ndarray,
    labels: np.ndarray,
    lower: float = 0.05,
    upper: float = 20.0,
) -> float:
    """Fit a scalar temperature by minimizing validation NLL only.

    Args:
        logits: Unscaled calibration-set logits with shape (N, C).
        labels: Calibration labels with shape (N,).
        lower: Lower bound of the positive temperature search interval.
        upper: Upper bound of the positive temperature search interval.

    Returns:
        The fitted positive temperature.
    """
    if lower <= 0.0 or upper <= lower:
        raise ValueError("temperature bounds must satisfy 0 < lower < upper")
    logits_array = np.asarray(logits, dtype=np.float64)
    y = _validate_labels(labels, logits_array.shape[0], logits_array.shape[1])

    def objective(log_temperature: float) -> float:
        return temperature_nll(logits_array, y, float(np.exp(log_temperature)))

    result = minimize_scalar(
        objective,
        bounds=(float(np.log(lower)), float(np.log(upper))),
        method="bounded",
        options={"xatol": 1e-6},
    )
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"Temperature optimization failed: {result.message}")
    return float(np.exp(result.x))


def logits_to_probabilities(logits: np.ndarray) -> np.ndarray:
    """Expose the stable softmax conversion for evaluation code and tests."""
    return _as_probabilities(logits)


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Return temperature-scaled probabilities."""
    return logits_to_probabilities(np.asarray(logits, dtype=np.float64) / temperature)


def collect_logits(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Collect logits and labels in loader order without computing gradients."""
    model.eval()
    logits_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            logits_list.append(logits.detach().cpu().numpy())
            labels_list.append(labels.numpy())
    if not logits_list:
        raise ValueError("Cannot collect logits from an empty DataLoader")
    return np.concatenate(logits_list), np.concatenate(labels_list).astype(np.int64)
