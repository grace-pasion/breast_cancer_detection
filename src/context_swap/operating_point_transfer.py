from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from context_swap.summarize import (
    _assert_aligned,
    _read_predictions,
    _resample_slide_clusters,
)

DEFAULT_MODELS = ("baseline", "simclr", "cross-hospital")
DEFAULT_TARGET_SENSITIVITY = 0.95
RATE_METRICS = ("sensitivity", "specificity", "precision")
COUNT_METRICS = ("true_positive", "false_positive", "true_negative", "false_negative")
BOOTSTRAP_METRICS = (*RATE_METRICS, *COUNT_METRICS)
RESULT_FIELDS = (
    "run_name",
    "training_seed",
    "model",
    "target_validation_sensitivity",
    "validation_threshold",
    "threshold_ci_lower",
    "threshold_ci_upper",
    "validation_hospital",
    "test_hospital",
    "validation_sample_count",
    "validation_slide_count",
    "validation_sensitivity",
    "validation_specificity",
    "validation_precision",
    "validation_true_positive",
    "validation_false_positive",
    "validation_true_negative",
    "validation_false_negative",
    "test_sample_count",
    "test_slide_count",
    "test_sensitivity",
    "test_sensitivity_ci_lower",
    "test_sensitivity_ci_upper",
    "test_specificity",
    "test_specificity_ci_lower",
    "test_specificity_ci_upper",
    "test_precision",
    "test_precision_ci_lower",
    "test_precision_ci_upper",
    "test_true_positive",
    "test_false_positive",
    "test_true_negative",
    "test_false_negative",
    "test_true_positive_ci_lower",
    "test_true_positive_ci_upper",
    "test_false_positive_ci_lower",
    "test_false_positive_ci_upper",
    "test_true_negative_ci_lower",
    "test_true_negative_ci_upper",
    "test_false_negative_ci_lower",
    "test_false_negative_ci_upper",
    "valid_bootstrap_replicates",
    "requested_bootstrap_replicates",
)
COMPARISON_FIELDS = (
    "run_name",
    "training_seed",
    "reference_model",
    "model",
    "metric",
    "estimate_difference",
    "ci_lower",
    "ci_upper",
    "valid_bootstrap_replicates",
    "requested_bootstrap_replicates",
)


def _validate_target_sensitivity(target_sensitivity: float) -> None:
    if not math.isfinite(target_sensitivity) or not 0 < target_sensitivity <= 1:
        raise ValueError("Target sensitivity must be finite and in (0, 1].")


def _select_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    target_sensitivity: float,
) -> float:
    _validate_target_sensitivity(target_sensitivity)
    targets = np.asarray(labels)
    scores = np.asarray(probabilities, dtype=np.float64)
    if targets.ndim != 1 or scores.ndim != 1 or targets.shape != scores.shape or not len(targets):
        raise ValueError("Labels and probabilities must be aligned non-empty vectors.")
    if not np.isin(targets, (0, 1)).all():
        raise ValueError("Labels must be binary values 0 or 1.")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Probabilities must be finite values in [0, 1].")

    positive_scores = np.sort(scores[targets == 1])
    if not len(positive_scores):
        raise ValueError("Validation threshold selection requires positive examples.")
    required_positives = math.ceil(target_sensitivity * len(positive_scores))
    threshold_index = len(positive_scores) - required_positives
    return float(positive_scores[threshold_index])


def _operating_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float | int | None]:
    targets = np.asarray(labels)
    scores = np.asarray(probabilities, dtype=np.float64)
    if targets.ndim != 1 or scores.ndim != 1 or targets.shape != scores.shape or not len(targets):
        raise ValueError("Labels and probabilities must be aligned non-empty vectors.")
    if not np.isin(targets, (0, 1)).all():
        raise ValueError("Labels must be binary values 0 or 1.")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Probabilities must be finite values in [0, 1].")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be finite and in [0, 1].")

    predicted_positive = scores >= threshold
    actual_positive = targets == 1
    true_positive = int(np.count_nonzero(predicted_positive & actual_positive))
    false_positive = int(np.count_nonzero(predicted_positive & ~actual_positive))
    true_negative = int(np.count_nonzero(~predicted_positive & ~actual_positive))
    false_negative = int(np.count_nonzero(~predicted_positive & actual_positive))
    positive_count = true_positive + false_negative
    negative_count = true_negative + false_positive
    predicted_positive_count = true_positive + false_positive
    if not positive_count or not negative_count:
        raise ValueError("Operating metrics require both label classes.")

    return {
        "sensitivity": true_positive / positive_count,
        "specificity": true_negative / negative_count,
        "precision": (
            true_positive / predicted_positive_count if predicted_positive_count else None
        ),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
    }


def _slide_count(prediction_data: dict[str, np.ndarray]) -> int:
    pairs = np.column_stack(
        (prediction_data["hospital_ids"], prediction_data["slide_ids"])
    )
    return int(np.unique(pairs, axis=0).shape[0])


def _single_hospital(prediction_data: dict[str, np.ndarray], split_name: str) -> int:
    hospitals = np.unique(prediction_data["hospital_ids"])
    if len(hospitals) != 1:
        raise ValueError(f"{split_name} predictions must contain exactly one hospital.")
    return int(hospitals[0])


def _interval(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    lower, upper = np.quantile(values, [0.025, 0.975])
    return float(lower), float(upper)


def _bootstrap_operating_points(
    validation_reference: dict[str, np.ndarray],
    validation_predictions: dict[str, dict[str, np.ndarray]],
    test_reference: dict[str, np.ndarray],
    test_predictions: dict[str, dict[str, np.ndarray]],
    models: tuple[str, ...],
    target_sensitivity: float,
    bootstrap_replicates: int,
    rng: np.random.Generator,
) -> tuple[
    dict[str, dict[str, list[float]]],
    dict[str, list[float]],
    dict[str, dict[str, list[float]]],
]:
    metric_distributions = {
        model: {metric: [] for metric in BOOTSTRAP_METRICS} for model in models
    }
    threshold_distributions = {model: [] for model in models}
    comparison_distributions = {
        model: {metric: [] for metric in RATE_METRICS}
        for model in models
        if model != "baseline"
    }

    for _ in range(bootstrap_replicates):
        validation_indices = _resample_slide_clusters(validation_reference, rng)
        test_indices = _resample_slide_clusters(test_reference, rng)
        validation_labels = validation_reference["labels"][validation_indices]
        test_labels = test_reference["labels"][test_indices]
        if (
            np.unique(validation_labels).size != 2
            or np.unique(test_labels).size != 2
        ):
            continue

        thresholds: dict[str, float] = {}
        test_metrics: dict[str, dict[str, float | int | None]] = {}
        for model in models:
            thresholds[model] = _select_threshold(
                validation_labels,
                validation_predictions[model]["probabilities"][validation_indices],
                target_sensitivity,
            )
            test_metrics[model] = _operating_metrics(
                test_labels,
                test_predictions[model]["probabilities"][test_indices],
                thresholds[model],
            )

        for model in models:
            threshold_distributions[model].append(thresholds[model])
            for metric in BOOTSTRAP_METRICS:
                value = test_metrics[model][metric]
                if value is not None:
                    metric_distributions[model][metric].append(float(value))
        for model in comparison_distributions:
            for metric in RATE_METRICS:
                model_value = test_metrics[model][metric]
                baseline_value = test_metrics["baseline"][metric]
                if model_value is not None and baseline_value is not None:
                    comparison_distributions[model][metric].append(
                        float(model_value) - float(baseline_value)
                    )

    return metric_distributions, threshold_distributions, comparison_distributions


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def analyze_operating_point_transfer(
    run_dir: Path,
    output_dir: Path,
    models: tuple[str, ...] = DEFAULT_MODELS,
    target_sensitivity: float = DEFAULT_TARGET_SENSITIVITY,
    bootstrap_replicates: int = 500,
    seed: int = 42,
) -> dict[str, Path]:
    """Fit sensitivity-targeted thresholds on validation predictions and evaluate test once."""
    _validate_target_sensitivity(target_sensitivity)
    if bootstrap_replicates < 1:
        raise ValueError("Bootstrap replicate count must be at least one.")
    if seed < 0:
        raise ValueError("Seed must be non-negative.")
    if not models or len(set(models)) != len(models):
        raise ValueError("Models must be a non-empty list without duplicates.")
    if "baseline" not in models:
        raise ValueError("The baseline model must be included for paired comparisons.")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite operating-point outputs: {output_dir}")

    run_dir = run_dir.resolve()
    results_path = run_dir / "results.json"
    if not results_path.is_file():
        raise FileNotFoundError(f"Run metadata does not exist: {results_path}")
    results = json.loads(results_path.read_text(encoding="utf-8"))
    if not isinstance(results, dict):
        raise TypeError(f"{results_path} must contain a JSON object.")
    if results.get("dataset") != "Camelyon17-WILDS" or results.get("complete") is not True:
        raise ValueError(f"Run must be a complete Camelyon17-WILDS run: {run_dir}")
    training_seed = results.get("seed")
    if not isinstance(training_seed, int) or isinstance(training_seed, bool) or training_seed < 0:
        raise ValueError(f"Run has an invalid training seed: {run_dir}")
    experiments = results.get("experiments")
    if not isinstance(experiments, dict) or not experiments:
        raise TypeError(f"{results_path} must contain an experiments object.")
    missing_models = [model for model in models if model not in experiments]
    if missing_models:
        raise ValueError(f"Run is missing requested models: {missing_models}")

    validation_predictions: dict[str, dict[str, np.ndarray]] = {}
    validation_reference: dict[str, np.ndarray] | None = None
    for model in models:
        experiment = experiments[model]
        if not isinstance(experiment, dict):
            raise TypeError(f"Experiment metadata for {model} must be an object.")
        prediction_data = _read_predictions(run_dir, experiment, "validation")
        if validation_reference is None:
            validation_reference = prediction_data
        else:
            _assert_aligned(
                validation_reference,
                prediction_data,
                f"{run_dir}/{model}/validation",
            )
        validation_predictions[model] = prediction_data

    if validation_reference is None:
        raise RuntimeError("Validation predictions were not loaded.")
    validation_hospital = _single_hospital(validation_reference, "Validation")
    if _slide_count(validation_reference) < 2:
        raise ValueError("Validation slide-cluster uncertainty requires at least two slides.")
    validation_labels = validation_reference["labels"]
    if np.unique(validation_labels).size != 2:
        raise ValueError("Validation predictions must contain both label classes.")

    thresholds = {
        model: _select_threshold(
            validation_predictions[model]["labels"],
            validation_predictions[model]["probabilities"],
            target_sensitivity,
        )
        for model in models
    }
    validation_metrics = {
        model: _operating_metrics(
            validation_predictions[model]["labels"],
            validation_predictions[model]["probabilities"],
            thresholds[model],
        )
        for model in models
    }

    test_predictions: dict[str, dict[str, np.ndarray]] = {}
    test_reference: dict[str, np.ndarray] | None = None
    for model in models:
        prediction_data = _read_predictions(run_dir, experiments[model], "test")
        if test_reference is None:
            test_reference = prediction_data
        else:
            _assert_aligned(
                test_reference,
                prediction_data,
                f"{run_dir}/{model}/test",
            )
        test_predictions[model] = prediction_data

    if test_reference is None:
        raise RuntimeError("Test predictions were not loaded.")
    test_hospital = _single_hospital(test_reference, "Test")
    if validation_hospital == test_hospital:
        raise ValueError("Validation and test predictions must come from distinct hospitals.")
    if _slide_count(test_reference) < 2:
        raise ValueError("Test slide-cluster uncertainty requires at least two slides.")
    if np.unique(test_reference["labels"]).size != 2:
        raise ValueError("Test predictions must contain both label classes.")

    test_metrics = {
        model: _operating_metrics(
            test_predictions[model]["labels"],
            test_predictions[model]["probabilities"],
            thresholds[model],
        )
        for model in models
    }
    metric_distributions, threshold_distributions, comparison_distributions = (
        _bootstrap_operating_points(
            validation_reference,
            validation_predictions,
            test_reference,
            test_predictions,
            models,
            target_sensitivity,
            bootstrap_replicates,
            np.random.default_rng(seed),
        )
    )

    run_name = run_dir.name
    result_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    for model in models:
        threshold_ci = _interval(threshold_distributions[model])
        validation_row = validation_metrics[model]
        test_row = test_metrics[model]
        row: dict[str, Any] = {
            "run_name": run_name,
            "training_seed": training_seed,
            "model": model,
            "target_validation_sensitivity": target_sensitivity,
            "validation_threshold": thresholds[model],
            "threshold_ci_lower": threshold_ci[0],
            "threshold_ci_upper": threshold_ci[1],
            "validation_hospital": validation_hospital,
            "test_hospital": test_hospital,
            "validation_sample_count": len(validation_labels),
            "validation_slide_count": _slide_count(validation_reference),
            "test_sample_count": len(test_reference["labels"]),
            "test_slide_count": _slide_count(test_reference),
            "valid_bootstrap_replicates": min(
                len(metric_distributions[model][metric]) for metric in BOOTSTRAP_METRICS
            ),
            "requested_bootstrap_replicates": bootstrap_replicates,
        }
        for metric in BOOTSTRAP_METRICS:
            row[f"validation_{metric}"] = validation_row[metric]
            row[f"test_{metric}"] = test_row[metric]
            lower, upper = _interval(metric_distributions[model][metric])
            if metric in RATE_METRICS:
                row[f"test_{metric}_ci_lower"] = lower
                row[f"test_{metric}_ci_upper"] = upper
            else:
                row[f"test_{metric}_ci_lower"] = lower
                row[f"test_{metric}_ci_upper"] = upper
        result_rows.append(row)

        if model == "baseline":
            continue
        for metric in RATE_METRICS:
            baseline_value = test_metrics["baseline"][metric]
            model_value = test_metrics[model][metric]
            lower, upper = _interval(comparison_distributions[model][metric])
            comparison_rows.append(
                {
                    "run_name": run_name,
                    "training_seed": training_seed,
                    "reference_model": "baseline",
                    "model": model,
                    "metric": metric,
                    "estimate_difference": (
                        None
                        if baseline_value is None or model_value is None
                        else float(model_value) - float(baseline_value)
                    ),
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "valid_bootstrap_replicates": len(
                        comparison_distributions[model][metric]
                    ),
                    "requested_bootstrap_replicates": bootstrap_replicates,
                }
            )

    output_dir.mkdir(parents=True, exist_ok=False)
    results_output = output_dir / "operating_point_transfer.csv"
    comparisons_output = output_dir / "paired_test_differences.csv"
    metadata_output = output_dir / "run_metadata.json"
    _write_csv(results_output, RESULT_FIELDS, result_rows)
    _write_csv(comparisons_output, COMPARISON_FIELDS, comparison_rows)
    metadata_output.write_text(
        json.dumps(
            {
                "analysis": "validation-to-test operating-point transfer",
                "run_dir": str(run_dir),
                "dataset": "Camelyon17-WILDS",
                "training_seed": training_seed,
                "models": list(models),
                "validation_hospital": validation_hospital,
                "test_hospital": test_hospital,
                "target_validation_sensitivity": target_sensitivity,
                "threshold_rule": (
                    "highest observed positive validation probability whose "
                    "thresholded sensitivity meets the target; scores equal to "
                    "the threshold are classified positive"
                ),
                "validation_thresholds_fitted_before_test_predictions_loaded": True,
                "test_labels_used_to_select_threshold": False,
                "training_performed": False,
                "model_inference_performed": False,
                "bootstrap": {
                    "unit": "whole slides, sampled with replacement within each split",
                    "paired_across_models": True,
                    "validation_threshold_refit_each_replicate": True,
                    "validation_and_test_slides_resampled_independently": True,
                    "replicates": bootstrap_replicates,
                    "seed": seed,
                    "interval": "percentile 95%",
                    "invalid_replicates": (
                        "replicates omitting either label class from validation or "
                        "test are excluded"
                    ),
                    "uncertainty_scope": (
                        "conditional on these trained models and this validation/test "
                        "hospital pair; does not estimate training-seed or "
                        "hospital-population variability"
                    ),
                },
                "outputs": {
                    "metrics": results_output.name,
                    "paired_test_differences": comparisons_output.name,
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "metrics": results_output,
        "paired_differences": comparisons_output,
        "metadata": metadata_output,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument(
        "--target-sensitivity",
        type=float,
        default=DEFAULT_TARGET_SENSITIVITY,
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    outputs = analyze_operating_point_transfer(
        args.run_dir,
        args.output_dir,
        models=tuple(args.models),
        target_sensitivity=args.target_sensitivity,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
