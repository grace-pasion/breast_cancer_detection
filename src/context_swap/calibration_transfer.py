from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from context_swap.metrics import binary_classification_metrics
from context_swap.summarize import _assert_aligned, _read_predictions

METRICS = (
    "auroc",
    "auprc",
    "brier_score",
    "negative_log_likelihood",
    "expected_calibration_error",
)
DISCRIMINATION_METRICS = {"auroc", "auprc"}
CALIBRATION_BIN_COUNT = 10
METRICS_FIELDS = (
    "experiment",
    "training_seed",
    "validation_hospital",
    "test_hospital",
    "validation_samples",
    "validation_slides",
    "test_samples",
    "test_slides",
    "metric",
    "raw_test_value",
    "validation_calibrated_test_value",
    "calibrated_minus_raw",
    "raw_ci_lower",
    "raw_ci_upper",
    "calibrated_ci_lower",
    "calibrated_ci_upper",
    "difference_ci_lower",
    "difference_ci_upper",
    "valid_bootstrap_replicates",
    "requested_bootstrap_replicates",
)
CALIBRATOR_FIELDS = (
    "experiment",
    "training_seed",
    "calibrator",
    "temperature",
    "inverse_temperature",
    "validation_hospital",
    "validation_samples",
    "validation_slides",
    "validation_positive_rate",
    "validation_raw_nll",
    "validation_fitted_nll",
    "fit_status",
)
RELIABILITY_FIELDS = (
    "experiment",
    "test_probability",
    "bin",
    "lower",
    "upper",
    "count",
    "mean_probability",
    "observed_rate",
)
PROBABILITY_EPSILON = np.finfo(np.float64).eps


def _probability_logits(probabilities: np.ndarray) -> np.ndarray:
    scores = np.asarray(probabilities, dtype=np.float64)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Probabilities must be finite values in [0, 1].")
    clipped = np.clip(scores, PROBABILITY_EPSILON, 1 - PROBABILITY_EPSILON)
    return np.log(clipped) - np.log1p(-clipped)


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    probabilities = np.empty_like(logits, dtype=np.float64)
    nonnegative = logits >= 0
    probabilities[nonnegative] = 1.0 / (1.0 + np.exp(-logits[nonnegative]))
    exponentials = np.exp(logits[~nonnegative])
    probabilities[~nonnegative] = exponentials / (1.0 + exponentials)
    return probabilities


def _negative_log_likelihood(labels: np.ndarray, logits: np.ndarray) -> float:
    return float(np.mean(np.logaddexp(0.0, logits) - labels * logits))


def _fit_temperature(
    labels: np.ndarray, probabilities: np.ndarray
) -> tuple[float, float, float]:
    targets = np.asarray(labels, dtype=np.float64)
    logits = _probability_logits(probabilities)
    if targets.shape != logits.shape or targets.ndim != 1 or targets.size == 0:
        raise ValueError("Calibration labels and probabilities must be non-empty aligned vectors.")
    if not np.isin(targets, (0, 1)).all() or np.unique(targets).size != 2:
        raise ValueError("Temperature scaling requires both binary classes in validation.")

    def derivative(inverse_temperature: float) -> float:
        fitted = _sigmoid(inverse_temperature * logits)
        return float(np.mean((fitted - targets) * logits))

    if derivative(0.0) >= 0:
        raise ValueError(
            "Validation NLL has no positive finite inverse-temperature optimum; "
            "a rank-preserving temperature could not be fit."
        )

    lower = 0.0
    upper = 1.0
    while derivative(upper) < 0 and upper < 1_000_000:
        upper = min(upper * 2, 1_000_000)
    if derivative(upper) < 0:
        raise ValueError("Could not bracket the validation temperature optimum.")

    for _ in range(80):
        midpoint = (lower + upper) / 2
        if derivative(midpoint) < 0:
            lower = midpoint
        else:
            upper = midpoint
    inverse_temperature = (lower + upper) / 2
    if inverse_temperature <= 0 or not np.isfinite(inverse_temperature):
        raise RuntimeError("Temperature fitting produced an invalid inverse temperature.")

    raw_nll = _negative_log_likelihood(targets, logits)
    fitted_nll = _negative_log_likelihood(targets, inverse_temperature * logits)
    if fitted_nll > raw_nll + 1e-10:
        raise RuntimeError("Fitted temperature increased validation negative log-likelihood.")
    return 1.0 / inverse_temperature, raw_nll, fitted_nll


def _apply_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive.")
    return _sigmoid(_probability_logits(probabilities) / temperature)


def _expected_calibration_error(
    labels: np.ndarray,
    probabilities: np.ndarray,
    sample_weights: np.ndarray | None = None,
) -> float:
    targets = np.asarray(labels, dtype=np.float64)
    scores = np.asarray(probabilities, dtype=np.float64)
    weights = (
        np.ones(len(targets), dtype=np.float64)
        if sample_weights is None
        else np.asarray(sample_weights, dtype=np.float64)
    )
    if targets.shape != scores.shape or weights.shape != targets.shape:
        raise ValueError("Calibration labels, probabilities, and weights must align.")
    if weights.sum() <= 0:
        raise ValueError("Calibration weights must have a positive sum.")

    bin_indices = np.minimum(
        (scores * CALIBRATION_BIN_COUNT).astype(np.int64),
        CALIBRATION_BIN_COUNT - 1,
    )
    error = 0.0
    total_weight = float(weights.sum())
    for bin_index in range(CALIBRATION_BIN_COUNT):
        mask = (bin_indices == bin_index) & (weights > 0)
        if mask.any():
            bin_weight = float(weights[mask].sum())
            mean_probability = float(np.average(scores[mask], weights=weights[mask]))
            observed_rate = float(np.average(targets[mask], weights=weights[mask]))
            error += bin_weight / total_weight * abs(mean_probability - observed_rate)
    return error


def _metric_values(
    labels: np.ndarray,
    probabilities: np.ndarray,
    sample_weights: np.ndarray | None = None,
    include_discrimination: bool = True,
) -> dict[str, float | None]:
    targets = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(probabilities, dtype=np.float64)
    if targets.shape != scores.shape or targets.ndim != 1 or targets.size == 0:
        raise ValueError("Metric labels and probabilities must be non-empty aligned vectors.")
    if sample_weights is None:
        classification = binary_classification_metrics(targets, scores)
        auroc = classification["auroc"] if include_discrimination else None
        auprc = classification["auprc"] if include_discrimination else None
        brier_score = float(np.mean(np.square(scores - targets)))
        negative_log_likelihood = _negative_log_likelihood(
            targets.astype(np.float64), _probability_logits(scores)
        )
    else:
        weights = np.asarray(sample_weights, dtype=np.float64)
        if weights.shape != targets.shape or not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Bootstrap weights must be finite, non-negative, and aligned.")
        included = weights > 0
        if not included.any():
            raise ValueError("Bootstrap weights must include at least one sample.")
        sampled_targets = targets[included]
        sampled_scores = scores[included]
        sampled_weights = weights[included]
        if include_discrimination and np.unique(sampled_targets).size == 2:
            auroc = float(
                roc_auc_score(sampled_targets, sampled_scores, sample_weight=sampled_weights)
            )
        else:
            auroc = None
        if include_discrimination and (sampled_targets == 1).any():
            auprc = float(
                average_precision_score(
                    sampled_targets,
                    sampled_scores,
                    sample_weight=sampled_weights,
                )
            )
        else:
            auprc = None
        brier_score = float(
            np.average(np.square(sampled_scores - sampled_targets), weights=sampled_weights)
        )
        negative_log_likelihood = _negative_log_likelihood(
            sampled_targets.astype(np.float64),
            _probability_logits(sampled_scores),
        )

    return {
        "auroc": None if auroc is None else float(auroc),
        "auprc": None if auprc is None else float(auprc),
        "brier_score": brier_score,
        "negative_log_likelihood": negative_log_likelihood,
        "expected_calibration_error": _expected_calibration_error(
            targets, scores, sample_weights
        ),
    }


def _slide_group_indices(prediction_data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    pairs = np.column_stack(
        (prediction_data["hospital_ids"], prediction_data["slide_ids"])
    )
    unique_pairs, group_indices = np.unique(pairs, axis=0, return_inverse=True)
    return unique_pairs, group_indices


def _bootstrap_weights(
    unique_slide_pairs: np.ndarray,
    group_indices: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    sampled_counts = np.zeros(len(unique_slide_pairs), dtype=np.float64)
    for hospital_id in np.unique(unique_slide_pairs[:, 0]):
        hospital_groups = np.flatnonzero(unique_slide_pairs[:, 0] == hospital_id)
        sampled_groups = rng.choice(hospital_groups, size=len(hospital_groups), replace=True)
        sampled_counts += np.bincount(sampled_groups, minlength=len(unique_slide_pairs))
    return sampled_counts[group_indices]


def _interval(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    lower, upper = np.quantile(values, [0.025, 0.975])
    return float(lower), float(upper)


def _test_slide_bootstrap(
    prediction_data: dict[str, np.ndarray],
    raw_probabilities: np.ndarray,
    calibrated_probabilities: np.ndarray,
    replicates: int,
    rng: np.random.Generator,
) -> dict[str, dict[str, list[float]]]:
    unique_pairs, group_indices = _slide_group_indices(prediction_data)
    if len(unique_pairs) < 2:
        raise ValueError("Slide-cluster uncertainty requires at least two test slides.")

    distributions = {
        metric: {"raw": [], "calibrated": [], "difference": []} for metric in METRICS
    }
    labels = prediction_data["labels"]
    for _ in range(replicates):
        weights = _bootstrap_weights(unique_pairs, group_indices, rng)
        raw_metrics = _metric_values(labels, raw_probabilities, weights)
        calibrated_metrics = _metric_values(
            labels,
            calibrated_probabilities,
            weights,
            include_discrimination=False,
        )
        # Positive temperature scaling preserves rankings, so rank metrics share the same draw.
        calibrated_metrics["auroc"] = raw_metrics["auroc"]
        calibrated_metrics["auprc"] = raw_metrics["auprc"]
        for metric in METRICS:
            raw_value = raw_metrics[metric]
            calibrated_value = calibrated_metrics[metric]
            if raw_value is None or calibrated_value is None:
                continue
            distributions[metric]["raw"].append(raw_value)
            distributions[metric]["calibrated"].append(calibrated_value)
            distributions[metric]["difference"].append(calibrated_value - raw_value)
    return distributions


def _slide_count(prediction_data: dict[str, np.ndarray]) -> int:
    pairs = np.column_stack((prediction_data["hospital_ids"], prediction_data["slide_ids"]))
    return int(np.unique(pairs, axis=0).shape[0])


def _single_hospital(prediction_data: dict[str, np.ndarray], split_name: str) -> int:
    hospitals = np.unique(prediction_data["hospital_ids"])
    if len(hospitals) != 1:
        raise ValueError(f"{split_name} predictions must contain exactly one hospital.")
    return int(hospitals[0])


def _reliability_rows(
    experiment: str,
    probability_name: str,
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> list[dict[str, Any]]:
    bin_indices = np.minimum(
        (probabilities * CALIBRATION_BIN_COUNT).astype(np.int64),
        CALIBRATION_BIN_COUNT - 1,
    )
    rows = []
    for bin_index in range(CALIBRATION_BIN_COUNT):
        mask = bin_indices == bin_index
        rows.append(
            {
                "experiment": experiment,
                "test_probability": probability_name,
                "bin": bin_index,
                "lower": bin_index / CALIBRATION_BIN_COUNT,
                "upper": (bin_index + 1) / CALIBRATION_BIN_COUNT,
                "count": int(mask.sum()),
                "mean_probability": (
                    float(probabilities[mask].mean()) if mask.any() else None
                ),
                "observed_rate": float(labels[mask].mean()) if mask.any() else None,
            }
        )
    return rows


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def analyze_calibration_transfer(
    run_dir: Path,
    output_dir: Path,
    bootstrap_replicates: int = 500,
    seed: int = 42,
) -> dict[str, Path]:
    """Fit validation-only temperatures and evaluate their transfer to test once."""
    if bootstrap_replicates < 1 or seed < 0:
        raise ValueError("Bootstrap replicates must be positive and seed non-negative.")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")

    results_path = run_dir / "results.json"
    if not results_path.is_file():
        raise ValueError(f"Missing aggregated results file: {results_path}")
    result = json.loads(results_path.read_text())
    if result.get("dataset") != "Camelyon17-WILDS" or result.get("complete") is not True:
        raise ValueError(f"Run must be a complete Camelyon17-WILDS run: {run_dir}")
    training_seed = result.get("seed")
    if not isinstance(training_seed, int) or isinstance(training_seed, bool) or training_seed < 0:
        raise ValueError(f"Run has an invalid training seed: {run_dir}")
    experiments = result.get("experiments")
    if not isinstance(experiments, dict) or not experiments:
        raise ValueError(f"Run has no experiments: {run_dir}")

    validation_data: dict[str, dict[str, np.ndarray]] = {}
    calibrators: dict[str, dict[str, float | int]] = {}
    validation_reference: dict[str, np.ndarray] | None = None
    for experiment_name, experiment in sorted(experiments.items()):
        if not isinstance(experiment, dict):
            raise TypeError(f"Invalid experiment entry {experiment_name!r} in {results_path}.")
        prediction_data = _read_predictions(run_dir, experiment, "validation")
        if validation_reference is None:
            validation_reference = prediction_data
        else:
            _assert_aligned(
                validation_reference,
                prediction_data,
                f"{run_dir}/{experiment_name}/validation",
            )
        temperature, raw_nll, fitted_nll = _fit_temperature(
            prediction_data["labels"],
            prediction_data["probabilities"],
        )
        validation_hospital = _single_hospital(prediction_data, "Validation")
        validation_data[experiment_name] = prediction_data
        calibrators[experiment_name] = {
            "temperature": temperature,
            "inverse_temperature": 1.0 / temperature,
            "validation_hospital": validation_hospital,
            "validation_samples": len(prediction_data["labels"]),
            "validation_slides": _slide_count(prediction_data),
            "validation_positive_rate": float(prediction_data["labels"].mean()),
            "validation_raw_nll": raw_nll,
            "validation_fitted_nll": fitted_nll,
        }

    if validation_reference is None:
        raise RuntimeError("Validation predictions were not loaded.")
    validation_hospital = _single_hospital(validation_reference, "Validation")
    del validation_data

    test_reference: dict[str, np.ndarray] | None = None
    test_hospital: int | None = None
    metrics_rows: list[dict[str, Any]] = []
    calibrator_rows: list[dict[str, Any]] = []
    reliability_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)
    for experiment_name, experiment in sorted(experiments.items()):
        temperature = float(calibrators[experiment_name]["temperature"])
        prediction_data = _read_predictions(run_dir, experiment, "test")
        if test_reference is None:
            test_reference = prediction_data
            test_hospital = _single_hospital(prediction_data, "Test")
        else:
            _assert_aligned(
                test_reference,
                prediction_data,
                f"{run_dir}/{experiment_name}/test",
            )
        if test_hospital == validation_hospital:
            raise ValueError("Validation and test predictions must come from distinct hospitals.")

        raw_probabilities = prediction_data["probabilities"]
        calibrated_probabilities = _apply_temperature(raw_probabilities, temperature)
        raw_metrics = _metric_values(prediction_data["labels"], raw_probabilities)
        calibrated_metrics = _metric_values(
            prediction_data["labels"], calibrated_probabilities
        )
        for metric in DISCRIMINATION_METRICS:
            raw_value = raw_metrics[metric]
            calibrated_value = calibrated_metrics[metric]
            if raw_value is not None and calibrated_value is not None and not np.isclose(
                raw_value, calibrated_value, rtol=0, atol=1e-12
            ):
                raise RuntimeError(
                    f"Temperature scaling changed {metric} for {experiment_name}."
                )

        bootstrap = _test_slide_bootstrap(
            prediction_data,
            raw_probabilities,
            calibrated_probabilities,
            bootstrap_replicates,
            rng,
        )
        test_slides = _slide_count(prediction_data)
        for metric in METRICS:
            raw_value = raw_metrics[metric]
            calibrated_value = calibrated_metrics[metric]
            raw_ci = _interval(bootstrap[metric]["raw"])
            calibrated_ci = _interval(bootstrap[metric]["calibrated"])
            difference_ci = _interval(bootstrap[metric]["difference"])
            metrics_rows.append(
                {
                    "experiment": experiment_name,
                    "training_seed": training_seed,
                    "validation_hospital": validation_hospital,
                    "test_hospital": test_hospital,
                    "validation_samples": calibrators[experiment_name]["validation_samples"],
                    "validation_slides": calibrators[experiment_name]["validation_slides"],
                    "test_samples": len(prediction_data["labels"]),
                    "test_slides": test_slides,
                    "metric": metric,
                    "raw_test_value": raw_value,
                    "validation_calibrated_test_value": calibrated_value,
                    "calibrated_minus_raw": (
                        None
                        if raw_value is None or calibrated_value is None
                        else calibrated_value - raw_value
                    ),
                    "raw_ci_lower": raw_ci[0],
                    "raw_ci_upper": raw_ci[1],
                    "calibrated_ci_lower": calibrated_ci[0],
                    "calibrated_ci_upper": calibrated_ci[1],
                    "difference_ci_lower": difference_ci[0],
                    "difference_ci_upper": difference_ci[1],
                    "valid_bootstrap_replicates": len(bootstrap[metric]["difference"]),
                    "requested_bootstrap_replicates": bootstrap_replicates,
                }
            )

        calibrator_rows.append(
            {
                "experiment": experiment_name,
                "training_seed": training_seed,
                "calibrator": "temperature_scaling",
                **calibrators[experiment_name],
                "fit_status": "converged",
            }
        )
        reliability_rows.extend(
            _reliability_rows(
                experiment_name,
                "raw",
                prediction_data["labels"],
                raw_probabilities,
            )
        )
        reliability_rows.extend(
            _reliability_rows(
                experiment_name,
                "validation_temperature_scaled",
                prediction_data["labels"],
                calibrated_probabilities,
            )
        )

    if test_hospital is None:
        raise RuntimeError("Test predictions were not evaluated.")

    output_dir.mkdir(parents=True, exist_ok=False)
    metrics_path = output_dir / "calibration_transfer_metrics.csv"
    calibrators_path = output_dir / "validation_calibrators.csv"
    reliability_path = output_dir / "test_reliability_bins.csv"
    metadata_path = output_dir / "run_metadata.json"
    _write_csv(metrics_path, METRICS_FIELDS, metrics_rows)
    _write_csv(calibrators_path, CALIBRATOR_FIELDS, calibrator_rows)
    _write_csv(reliability_path, RELIABILITY_FIELDS, reliability_rows)
    metadata_path.write_text(
        json.dumps(
            {
                "analysis": "validation-to-test calibration transfer",
                "run_dir": str(run_dir.resolve()),
                "dataset": "Camelyon17-WILDS",
                "training_seed": training_seed,
                "validation_hospital": validation_hospital,
                "test_hospital": test_hospital,
                "experiment_count": len(experiments),
                "calibrator": "one-parameter temperature scaling per experiment",
                "fit_objective": "minimize validation binary negative log-likelihood",
                "fit_formula": "sigmoid(logit(probability) / temperature)",
                "validation_fit_metrics_are_in_sample": True,
                "test_predictions_loaded_after_all_calibrators_were_fitted": True,
                "test_evaluation": (
                    "one prespecified evaluation per condition; slide bootstrap "
                    "reuses cached test predictions and never refits calibration"
                ),
                "test_labels_used_for_calibration": False,
                "ece_bins": "10 equal-width probability bins",
                "bootstrap": {
                    "unit": "whole slide, sampled with replacement within hospital",
                    "replicates": bootstrap_replicates,
                    "seed": seed,
                    "interval": "percentile 95%",
                    "paired_comparison": "raw and validation-calibrated predictions on the same resampled test slides",
                    "uncertainty_scope": (
                        "conditional on the fitted validation calibrator and these "
                        "validation/test hospitals; not a hospital-population estimate"
                    ),
                },
                "outputs": {
                    "metrics": metrics_path.name,
                    "calibrators": calibrators_path.name,
                    "test_reliability_bins": reliability_path.name,
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return {
        "metrics": metrics_path,
        "calibrators": calibrators_path,
        "reliability_bins": reliability_path,
        "metadata": metadata_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    outputs = analyze_calibration_transfer(
        args.run_dir,
        args.output_dir,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
