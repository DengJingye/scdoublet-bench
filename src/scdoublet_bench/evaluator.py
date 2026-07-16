from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from .models import BootstrapInterval, EvaluationResult


def evaluate_predictions(
    result_path: Path,
    *,
    split_role: str,
    frozen_threshold: float | None = None,
    bootstrap_iterations: int = 200,
    bootstrap_seed: int = 20260713,
    runtime_seconds: float = 0.0,
    peak_memory_mb: float | None = None,
) -> EvaluationResult:
    obs_ids, scores, labels = _read_predictions(result_path)
    if len(np.unique(labels)) != 2:
        raise ValueError("evaluation requires singlets and doublets")
    if split_role == "development":
        threshold = _select_f1_threshold(scores, labels) if frozen_threshold is None else float(frozen_threshold)
        source = "development_optimized"
    elif split_role == "evaluation":
        if frozen_threshold is None:
            raise ValueError("evaluation requires threshold frozen on development")
        threshold = float(frozen_threshold)
        source = "frozen_from_development"
    else:
        raise ValueError("split_role must be development or evaluation")
    metrics, matrix = _metrics(scores, labels, threshold)
    intervals = _bootstrap(scores, labels, threshold, bootstrap_iterations, bootstrap_seed)
    identity = hashlib.sha256(f"{result_path}:{split_role}:{threshold}:{len(obs_ids)}".encode()).hexdigest()[:16]
    return EvaluationResult(
        evaluation_id="doublet-eval-" + identity,
        split_role=split_role,
        threshold=threshold,
        threshold_source=source,
        metrics=metrics,
        confusion_matrix=matrix,
        bootstrap_ci=intervals,
        runtime_seconds=runtime_seconds,
        peak_memory_mb=peak_memory_mb,
        limitations=["Synthetic doublet probes test engineering behavior and do not establish universal biological superiority."],
    )


def _read_predictions(path: Path):
    obs_ids, scores, labels = [], [], []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            obs_ids.append(row["obs_id"])
            scores.append(float(row["doublet_score"]))
            labels.append(row["ground_truth_doublet"].strip().casefold() == "true")
    score_array = np.asarray(scores, dtype=float)
    if not len(score_array) or not np.isfinite(score_array).all():
        raise ValueError("prediction scores are empty or non-finite")
    return obs_ids, score_array, np.asarray(labels, dtype=bool)


def _select_f1_threshold(scores, labels):
    ranked = []
    for threshold in np.unique(scores):
        calls = scores >= threshold
        ranked.append(((f1_score(labels, calls, zero_division=0), precision_score(labels, calls, zero_division=0), float(threshold)), float(threshold)))
    return max(ranked)[1]


def _metrics(scores, labels, threshold):
    calls = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, calls, labels=[False, True]).ravel()
    return {
        "auprc": float(average_precision_score(labels, scores)),
        "auroc": float(roc_auc_score(labels, scores)),
        "precision": float(precision_score(labels, calls, zero_division=0)),
        "recall": float(recall_score(labels, calls, zero_division=0)),
        "f1": float(f1_score(labels, calls, zero_division=0)),
    }, {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def _bootstrap(scores, labels, threshold, iterations, seed):
    if iterations <= 0:
        raise ValueError("bootstrap_iterations must be positive")
    rng = np.random.default_rng(seed)
    negative, positive = np.flatnonzero(~labels), np.flatnonzero(labels)
    values = {name: [] for name in ("auprc", "auroc", "precision", "recall", "f1")}
    for _ in range(iterations):
        indices = np.concatenate([rng.choice(negative, len(negative), replace=True), rng.choice(positive, len(positive), replace=True)])
        metrics, _ = _metrics(scores[indices], labels[indices], threshold)
        for name, value in metrics.items():
            values[name].append(value)
    estimates, _ = _metrics(scores, labels, threshold)
    return {name: BootstrapInterval(metric=name, estimate=estimates[name], lower=float(np.quantile(samples, 0.025)), upper=float(np.quantile(samples, 0.975)), bootstrap_iterations=iterations) for name, samples in values.items()}
