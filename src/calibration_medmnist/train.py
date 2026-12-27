"""Training loop, validation-only selection, and leakage-safe test evaluation."""

from __future__ import annotations

import copy
import csv
import json
import logging
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from .config import ExperimentConfig
from .data import DataBundle
from .losses import build_loss
from .metrics import classification_metrics, fit_temperature, temperature_nll
from .model import SmallCNN, count_parameters

LOGGER = logging.getLogger(__name__)


def set_global_seed(seed: int, num_threads: int) -> None:
    """Set all seeds used on the CPU and configure thread count."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(num_threads)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loader(
    dataset: torch.utils.data.Dataset,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int = 0,
) -> DataLoader:
    """Build a deterministic DataLoader."""
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator,
    )


@torch.inference_mode()
def _predict_loader(
    model: torch.nn.Module, loader: DataLoader, device: str
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    for images, labels in loader:
        logits = model(images.to(device))
        logits_parts.append(logits.detach().cpu().numpy())
        label_parts.append(labels.numpy())
    if not logits_parts:
        raise ValueError("loader must contain at least one batch")
    return (
        np.concatenate(logits_parts).astype(np.float64),
        np.concatenate(label_parts).astype(np.int64),
    )


def _validation_metrics(
    logits: np.ndarray, labels: np.ndarray
) -> tuple[float, float, float | None]:
    logits_tensor = torch.from_numpy(logits)
    labels_tensor = torch.from_numpy(labels)
    val_ce = float(F.cross_entropy(logits_tensor, labels_tensor).item())
    predictions = logits.argmax(axis=1)
    val_accuracy = float((predictions == labels).mean())
    val_auroc: float | None
    if np.unique(labels).size == 2:
        val_auroc = float(roc_auc_score(labels, logits[:, 1]))
    else:
        val_auroc = None
    return val_ce, val_accuracy, val_auroc


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_function: torch.nn.Module,
    device: str,
) -> float:
    """Train for one epoch and return the example-weighted mean objective."""
    model.train()
    total_loss = 0.0
    total_examples = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = loss_function(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * labels.size(0)
        total_examples += labels.size(0)
    if total_examples == 0:
        raise ValueError("training loader is empty")
    return total_loss / total_examples


def measure_inference_time(
    model: torch.nn.Module,
    dataset: torch.utils.data.Dataset,
    batch_size: int,
    num_threads: int,
    repeats: int = 3,
) -> float:
    """Return mean inference milliseconds per sample on CPU."""
    loader = make_loader(dataset, batch_size=batch_size, shuffle=False, seed=0)
    model.eval()
    torch.set_num_threads(num_threads)
    with torch.inference_mode():
        for _ in range(2):
            for images, _ in loader:
                model(images)
        start = time.perf_counter()
        for _ in range(repeats):
            for images, _ in loader:
                model(images)
        elapsed = time.perf_counter() - start
    return 1000.0 * elapsed / (repeats * len(dataset))


def _peak_rss_mb() -> float | None:
    """Return process peak working-set size in MB when psutil is available."""
    try:
        import psutil

        info = psutil.Process().memory_info()
        peak = getattr(info, "peak_wset", None)
        if peak is None:
            peak = info.rss
        return float(peak) / 1_000_000.0
    except (ImportError, OSError):
        return None


def _write_history(history: list[dict[str, Any]], path: Path) -> None:
    fieldnames = [
        "epoch",
        "train_objective",
        "val_ce",
        "val_accuracy",
        "val_auroc",
        "seconds",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def _save_predictions(
    path: Path,
    indices: np.ndarray,
    labels: np.ndarray,
    logits: np.ndarray,
    temperature: float,
) -> None:
    from .metrics import apply_temperature

    probabilities = apply_temperature(logits, temperature=1.0)
    calibrated = apply_temperature(logits, temperature=temperature)
    predicted = probabilities.argmax(axis=1)
    frame = pd.DataFrame(
        {
            "test_index": indices,
            "true_label": labels,
            "logit_0": logits[:, 0],
            "logit_1": logits[:, 1],
            "prob_normal": probabilities[:, 0],
            "prob_pneumonia": probabilities[:, 1],
            "confidence_pre": probabilities.max(axis=1),
            "pred_pre": predicted,
            "correct_pre": (predicted == labels).astype(np.int8),
            "confidence_post": calibrated.max(axis=1),
            "pred_post": calibrated.argmax(axis=1),
        }
    )
    frame.to_csv(path, index=False)


def run_training(
    config: ExperimentConfig,
    datasets: DataBundle,
    loss_name: str,
    seed: int,
    run_dir: str | Path,
    checkpoint_dir: str | Path,
) -> dict[str, Any]:
    """Run one loss/seed experiment and persist every trace.

    Model selection uses inner-validation cross-entropy. Temperature is fit
    only on official validation after training. The official test split is
    touched once, after both model selection and temperature fitting.
    """
    run_dir = Path(run_dir)
    checkpoint_dir = Path(checkpoint_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"{loss_name}_seed{seed}"
    device = "cpu"
    set_global_seed(seed, config.train.num_threads)
    torch.manual_seed(seed)
    model = SmallCNN(config.model).to(device)
    loss_function = build_loss(loss_name, config.train)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.train.learning_rate,
        weight_decay=config.train.weight_decay,
    )
    train_loader = make_loader(
        datasets.train,
        config.data.batch_size,
        shuffle=True,
        seed=seed + 1000,
        num_workers=config.data.num_workers,
    )
    val_loader = make_loader(
        datasets.val,
        config.data.batch_size,
        shuffle=False,
        seed=0,
        num_workers=config.data.num_workers,
    )
    calibration_loader = make_loader(
        datasets.calibration,
        config.data.batch_size,
        shuffle=False,
        seed=0,
        num_workers=config.data.num_workers,
    )
    test_loader = make_loader(
        datasets.test,
        config.data.batch_size,
        shuffle=False,
        seed=0,
        num_workers=config.data.num_workers,
    )

    history: list[dict[str, Any]] = []
    best_val_ce = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 1
    epochs_without_improvement = 0
    fit_start = time.perf_counter()
    epochs_run = 0
    for epoch in range(1, config.train.max_epochs + 1):
        epoch_start = time.perf_counter()
        train_objective = train_one_epoch(
            model, train_loader, optimizer, loss_function, device
        )
        val_logits, val_labels = _predict_loader(model, val_loader, device)
        val_ce, val_accuracy, val_auroc = _validation_metrics(val_logits, val_labels)
        elapsed = time.perf_counter() - epoch_start
        history.append(
            {
                "epoch": epoch,
                "train_objective": train_objective,
                "val_ce": val_ce,
                "val_accuracy": val_accuracy,
                "val_auroc": val_auroc,
                "seconds": elapsed,
            }
        )
        epochs_run = epoch
        LOGGER.info(
            "%-20s seed=%d epoch=%02d objective=%.4f val_ce=%.4f val_acc=%.4f",
            loss_name,
            seed,
            epoch,
            train_objective,
            val_ce,
            val_accuracy,
        )
        if val_ce < best_val_ce - 1e-6:
            best_val_ce = val_ce
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= config.train.patience:
            LOGGER.info("Early stop at epoch %d (best=%d)", epoch, best_epoch)
            break
    fit_seconds = time.perf_counter() - fit_start
    model.load_state_dict(best_state)
    model.eval()

    calibration_logits, calibration_labels = _predict_loader(
        model, calibration_loader, device
    )
    temperature = fit_temperature(calibration_logits, calibration_labels)
    test_logits, test_labels = _predict_loader(model, test_loader, device)
    LOGGER.info(
        "%-20s seed=%d best=%d temperature=%.3f",
        loss_name,
        seed,
        best_epoch,
        temperature,
    )
    metrics_pre = classification_metrics(
        test_logits,
        test_labels,
        n_bins=config.evaluation.ece_bins,
        coverage_levels=config.evaluation.coverage_levels,
    )
    metrics_post = classification_metrics(
        test_logits / temperature,
        test_labels,
        n_bins=config.evaluation.ece_bins,
        coverage_levels=config.evaluation.coverage_levels,
    )
    inference_ms = measure_inference_time(
        model,
        datasets.test,
        batch_size=config.data.batch_size,
        num_threads=config.train.num_threads,
    )
    metrics: dict[str, Any] = {
        "run_name": run_name,
        "loss": loss_name,
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_run": epochs_run,
        "best_val_ce": best_val_ce,
        "temperature": temperature,
        "calibration_nll_before": temperature_nll(
            calibration_logits, calibration_labels, 1.0
        ),
        "calibration_nll_after": temperature_nll(
            calibration_logits, calibration_labels, temperature
        ),
        "num_parameters": count_parameters(model),
        "fit_seconds": fit_seconds,
        "inference_ms_per_sample": inference_ms,
        "peak_rss_mb": _peak_rss_mb(),
        "sizes": {
            "train": len(datasets.train),
            "inner_val": len(datasets.val),
            "calibration": len(datasets.calibration),
            "test": len(datasets.test),
        },
        "metrics_pre": metrics_pre,
        "metrics_post": metrics_post,
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (run_dir / "config_resolved.json").write_text(
        json.dumps(config.to_dict(), indent=2), encoding="utf-8"
    )
    _write_history(history, run_dir / "history.csv")
    _save_predictions(
        run_dir / "predictions.csv",
        datasets.test_indices,
        test_labels,
        test_logits,
        temperature,
    )
    checkpoint = {
        "state_dict": model.state_dict(),
        "config": config.to_dict(),
        "loss_name": loss_name,
        "seed": seed,
        "best_epoch": best_epoch,
        "temperature": temperature,
    }
    torch.save(checkpoint, checkpoint_dir / f"{run_name}.pt")
    return metrics
