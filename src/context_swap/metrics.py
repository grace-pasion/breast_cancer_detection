from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

LOGIT_CLIP_EPSILON = 1e-7


def calibration_metrics(
    labels: list[int] | np.ndarray,
    probabilities: list[float] | np.ndarray,
    sample_weight: list[float] | np.ndarray | None = None,
) -> dict[str, float | None]:
    """Return calibration-in-the-large and slope from binary outcomes and scores."""
    targets = np.asarray(labels, dtype=np.int64).reshape(-1)
    scores = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if targets.shape != scores.shape:
        raise ValueError("Labels and probabilities must have the same number of elements.")
    if targets.size == 0:
        raise ValueError("Cannot evaluate an empty dataset.")
    if not np.isin(targets, (0, 1)).all():
        raise ValueError("Labels must be binary values 0 or 1.")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Probabilities must be finite values in [0, 1].")
    weights = (
        np.ones(targets.size, dtype=np.float64)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64).reshape(-1)
    )
    if weights.shape != targets.shape:
        raise ValueError("Sample weights must align with labels and probabilities.")
    if (
        not np.isfinite(weights).all()
        or np.any(weights < 0)
        or weights.sum() <= 0
    ):
        raise ValueError("Sample weights must be finite, non-negative, and non-zero.")
    if np.unique(targets[weights > 0]).size != 2:
        return {
            "calibration_in_the_large": None,
            "calibration_slope": None,
        }

    logits = np.log(
        np.clip(scores, LOGIT_CLIP_EPSILON, 1 - LOGIT_CLIP_EPSILON)
    ) - np.log1p(
        -np.clip(scores, LOGIT_CLIP_EPSILON, 1 - LOGIT_CLIP_EPSILON)
    )

    observed_rate = float(np.average(targets, weights=weights))
    lower, upper = -50.0, 50.0
    offset = 0.0
    for _ in range(50):
        fitted = 1.0 / (1.0 + np.exp(-np.clip(logits + offset, -50, 50)))
        calibrated_rate = float(np.average(fitted, weights=weights))
        residual = calibrated_rate - observed_rate
        if abs(residual) < 1e-10:
            break
        if residual < 0:
            lower = offset
        else:
            upper = offset
        derivative = float(np.average(fitted * (1 - fitted), weights=weights))
        candidate = offset - residual / derivative if derivative > 1e-12 else np.nan
        if not np.isfinite(candidate) or not lower < candidate < upper:
            candidate = (lower + upper) / 2
        offset = candidate
    calibration_in_the_large = offset

    logit_scale = float(np.std(logits[weights > 0]))
    if logit_scale <= 1e-12:
        calibration_slope = None
    else:
        standardized_logits = (logits - float(np.average(logits, weights=weights))) / logit_scale
        design = np.column_stack((np.ones(targets.size), standardized_logits))
        parameters = np.zeros(2, dtype=np.float64)
        converged = False
        for _ in range(100):
            linear_predictor = design @ parameters
            fitted = 1.0 / (1.0 + np.exp(-np.clip(linear_predictor, -50, 50)))
            gradient = design.T @ (weights * (fitted - targets))
            if np.linalg.norm(gradient, ord=np.inf) < 1e-8:
                converged = True
                break
            curvature = weights * fitted * (1 - fitted)
            hessian = design.T @ (curvature[:, None] * design)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            if np.linalg.norm(step, ord=np.inf) < 1e-7:
                converged = True
                break
            old_loss = float(
                np.sum(weights * (np.logaddexp(0, linear_predictor) - targets * linear_predictor))
            )
            step_size = 1.0
            while step_size >= 1e-8:
                candidate = parameters - step_size * step
                candidate_predictor = design @ candidate
                candidate_loss = float(
                    np.sum(
                        weights
                        * (
                            np.logaddexp(0, candidate_predictor)
                            - targets * candidate_predictor
                        )
                    )
                )
                if candidate_loss < old_loss:
                    parameters = candidate
                    break
                step_size /= 2
            else:
                break
            if np.linalg.norm(step_size * step, ord=np.inf) < 1e-8:
                converged = True
                break
        slope = float(parameters[1] / logit_scale)
        calibration_slope = (
            slope if converged and np.isfinite(slope) and abs(slope) < 1e4 else None
        )

    return {
        "calibration_in_the_large": float(calibration_in_the_large),
        "calibration_slope": calibration_slope,
    }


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
