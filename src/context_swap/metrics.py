from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

LOGIT_CLIP_EPSILON = 1e-7


def signed_logit_change(original: float, perturbed: float) -> float:
    """Return perturbed-minus-original log odds with finite endpoint handling."""
    probabilities = np.asarray([original, perturbed], dtype=np.float64)
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Probabilities must be finite values in [0, 1].")
    clipped = np.clip(probabilities, LOGIT_CLIP_EPSILON, 1 - LOGIT_CLIP_EPSILON)
    logits = np.log(clipped) - np.log1p(-clipped)
    return float(logits[1] - logits[0])


def binary_classification_metrics(
    labels: list[int] | np.ndarray,
    probabilities: list[float] | np.ndarray,
) -> dict[str, float | int | None]:
    targets = np.asarray(labels, dtype=np.int64).reshape(-1)
    scores = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if targets.shape != scores.shape:
        raise ValueError("Labels and probabilities must have the same number of elements.")
    if targets.size == 0:
        raise ValueError("Cannot evaluate an empty dataset.")
    if not np.isin(targets, (0, 1)).all():
        raise ValueError("Camelyon17 labels must be binary values 0 or 1.")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Probabilities must be finite values in [0, 1].")

    has_both_classes = np.unique(targets).size == 2
    has_positive = bool((targets == 1).any())
    return {
        "count": int(targets.size),
        "positive_rate": float(targets.mean()),
        "brier_score": float(np.mean(np.square(scores - targets))),
        "auroc": float(roc_auc_score(targets, scores)) if has_both_classes else None,
        "auprc": float(average_precision_score(targets, scores)) if has_positive else None,
    }
