from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    jaccard_score,
    log_loss,
    roc_auc_score,
)


def tune_thresholds(
    targets: np.ndarray,
    probabilities: np.ndarray,
    minimum_positives: int = 5,
) -> np.ndarray:
    grid = np.linspace(0.05, 0.95, 19)
    thresholds = np.full(targets.shape[1], 0.5, dtype=np.float32)
    for label in range(targets.shape[1]):
        if targets[:, label].sum() < minimum_positives:
            continue
        scores = [
            f1_score(targets[:, label], probabilities[:, label] >= threshold, zero_division=0)
            for threshold in grid
        ]
        thresholds[label] = float(grid[int(np.argmax(scores))])
    return thresholds


def _precision_recall_at_k(
    targets: np.ndarray, probabilities: np.ndarray, k: int
) -> tuple[float, float]:
    k = min(k, targets.shape[1])
    top = np.argpartition(probabilities, -k, axis=1)[:, -k:]
    hits = np.take_along_axis(targets, top, axis=1).sum(axis=1)
    precision = np.mean(hits / k)
    positives = targets.sum(axis=1)
    recall = np.mean(np.divide(hits, positives, out=np.zeros_like(hits, dtype=float), where=positives > 0))
    return float(precision), float(recall)


def expected_calibration_error(
    targets: np.ndarray, probabilities: np.ndarray, bins: int = 10
) -> float:
    true = targets.ravel()
    predicted = probabilities.ravel()
    boundaries = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for lower, upper in zip(boundaries[:-1], boundaries[1:], strict=True):
        mask = (predicted >= lower) & (
            predicted <= upper if upper == 1.0 else predicted < upper
        )
        if mask.any():
            error += mask.mean() * abs(true[mask].mean() - predicted[mask].mean())
    return float(error)


def evaluate_multilabel(
    targets: np.ndarray,
    probabilities: np.ndarray,
    target_names: tuple[str, ...] | list[str],
    thresholds: np.ndarray | None = None,
) -> dict:
    targets = np.asarray(targets, dtype=np.int64)
    probabilities = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-7, 1 - 1e-7)
    thresholds = (
        np.full(targets.shape[1], 0.5)
        if thresholds is None
        else np.asarray(thresholds)
    )
    predictions = probabilities >= thresholds

    supported = np.asarray(
        [0 < targets[:, column].sum() < len(targets) for column in range(targets.shape[1])]
    )
    per_label = {}
    average_precisions = []
    roc_aucs = []
    brier_scores = []
    for column, name in enumerate(target_names):
        support = int(targets[:, column].sum())
        result = {"support": support, "threshold": float(thresholds[column])}
        if supported[column]:
            ap = average_precision_score(targets[:, column], probabilities[:, column])
            auc = roc_auc_score(targets[:, column], probabilities[:, column])
            brier = brier_score_loss(targets[:, column], probabilities[:, column])
            result.update({"auprc": float(ap), "roc_auc": float(auc), "brier": float(brier)})
            average_precisions.append(ap)
            roc_aucs.append(auc)
            brier_scores.append(brier)
        else:
            result["unsupported"] = True
        per_label[name] = result

    precision_at_3, recall_at_3 = _precision_recall_at_k(targets, probabilities, 3)
    precision_at_5, recall_at_5 = _precision_recall_at_k(targets, probabilities, 5)
    return {
        "macro_auprc": float(np.mean(average_precisions)),
        "micro_auprc": float(average_precision_score(targets.ravel(), probabilities.ravel())),
        "macro_roc_auc": float(np.mean(roc_aucs)),
        "micro_roc_auc": float(roc_auc_score(targets.ravel(), probabilities.ravel())),
        "sample_f1": float(f1_score(targets, predictions, average="samples", zero_division=0)),
        "sample_jaccard": float(
            jaccard_score(targets, predictions, average="samples", zero_division=0)
        ),
        "precision_at_3": precision_at_3,
        "recall_at_3": recall_at_3,
        "precision_at_5": precision_at_5,
        "recall_at_5": recall_at_5,
        "mean_brier": float(np.mean(brier_scores)),
        "binary_nll": float(log_loss(targets.ravel(), probabilities.ravel())),
        "expected_calibration_error": expected_calibration_error(targets, probabilities),
        "supported_labels": int(supported.sum()),
        "per_label": per_label,
    }


def cluster_bootstrap_interval(
    targets: np.ndarray,
    probabilities: np.ndarray,
    groups: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    iterations: int = 200,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    group_rows = {group: np.flatnonzero(groups == group) for group in unique_groups}
    values = []
    for _ in range(iterations):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        rows = np.concatenate([group_rows[group] for group in sampled])
        values.append(metric(targets[rows], probabilities[rows]))
    lower, median, upper = np.quantile(values, [0.025, 0.5, 0.975])
    return {"lower": float(lower), "median": float(median), "upper": float(upper)}
