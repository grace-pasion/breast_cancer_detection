from __future__ import annotations

import argparse
import csv
import html
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from context_swap.summarize import (
    _assert_aligned,
    _read_predictions,
)

DEFAULT_MODELS = ("baseline", "simclr", "cross-hospital")
DEFAULT_SPLITS = ("validation", "test")
COVERAGES = tuple(index / 20 for index in range(1, 21))
METRIC_FIELDS = (
    "run_name",
    "training_seed",
    "model",
    "split",
    "hospital_id",
    "metric",
    "coverage",
    "estimate",
    "ci_lower",
    "ci_upper",
    "valid_replicates",
    "sample_count",
    "slide_count",
)
COMPARISON_FIELDS = (
    "run_name",
    "training_seed",
    "reference_model",
    "model",
    "split",
    "hospital_id",
    "metric",
    "coverage",
    "estimate_difference",
    "ci_lower",
    "ci_upper",
    "valid_replicates",
    "sample_count",
    "slide_count",
)
MODEL_COLORS = {
    "baseline": "#1f77b4",
    "simclr": "#ff7f0e",
    "cross-hospital": "#2ca02c",
}


@dataclass(frozen=True)
class _PreparedPredictions:
    order: np.ndarray
    sorted_errors: np.ndarray
    group_starts: np.ndarray
    sample_count: int


def _validate_selective_inputs(
    labels: np.ndarray,
    probabilities: np.ndarray,
    coverages: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray]:
    targets = np.asarray(labels)
    scores = np.asarray(probabilities, dtype=np.float64)
    if targets.ndim != 1 or scores.ndim != 1:
        raise ValueError("Labels and probabilities must be one-dimensional.")
    if targets.size == 0 or targets.shape != scores.shape:
        raise ValueError("Labels and probabilities must have equal, non-zero lengths.")
    if not np.isin(targets, (0, 1)).all():
        raise ValueError("Labels must be binary values 0 or 1.")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Probabilities must be finite values in [0, 1].")
    if not coverages or any(not math.isfinite(value) or value <= 0 or value > 1 for value in coverages):
        raise ValueError("Coverages must be non-empty values in (0, 1].")
    return targets.astype(np.int64, copy=False), scores


def _prepare_selective_predictions(
    labels: np.ndarray,
    probabilities: np.ndarray,
    coverages: tuple[float, ...] = COVERAGES,
) -> _PreparedPredictions:
    targets, scores = _validate_selective_inputs(labels, probabilities, coverages)
    errors = ((scores >= 0.5) != targets).astype(np.float64)
    confidence = np.maximum(scores, 1.0 - scores)
    order = np.argsort(-confidence, kind="stable")
    sorted_confidence = confidence[order]
    group_starts = np.concatenate(
        ([0], np.flatnonzero(sorted_confidence[1:] != sorted_confidence[:-1]) + 1)
    )
    return _PreparedPredictions(
        order=order,
        sorted_errors=errors[order],
        group_starts=group_starts,
        sample_count=len(targets),
    )


def _harmonic_numbers(maximum: int) -> np.ndarray:
    values = np.zeros(maximum + 1, dtype=np.float64)
    values[1:] = np.cumsum(1.0 / np.arange(1, maximum + 1, dtype=np.float64))
    return values


def _weighted_selective_statistics(
    prepared: _PreparedPredictions,
    sample_weights: np.ndarray,
    coverages: tuple[float, ...],
    harmonic_numbers: np.ndarray,
) -> dict[str, Any]:
    weights = np.asarray(sample_weights)
    if weights.shape != (prepared.sample_count,):
        raise ValueError("Sample weights must match the prediction count.")
    if not np.issubdtype(weights.dtype, np.integer) or (weights < 0).any():
        raise ValueError("Sample weights must be non-negative integers.")
    sorted_weights = weights[prepared.order]
    group_weights = np.add.reduceat(sorted_weights, prepared.group_starts)
    group_errors = np.add.reduceat(
        sorted_weights * prepared.sorted_errors,
        prepared.group_starts,
    )
    included = group_weights > 0
    group_weights = group_weights[included].astype(np.int64, copy=False)
    group_errors = group_errors[included]
    total_count = int(group_weights.sum())
    if total_count == 0:
        raise ValueError("At least one prediction must have positive sample weight.")

    cumulative_weights = np.cumsum(group_weights)
    cumulative_errors = np.cumsum(group_errors)
    risks: dict[float, float] = {}
    for coverage in coverages:
        retained = min(total_count, max(1, math.ceil(coverage * total_count)))
        group_index = int(np.searchsorted(cumulative_weights, retained, side="left"))
        previous_count = (
            0 if group_index == 0 else int(cumulative_weights[group_index - 1])
        )
        previous_errors = (
            0.0 if group_index == 0 else float(cumulative_errors[group_index - 1])
        )
        group_weight = int(group_weights[group_index])
        group_error = float(group_errors[group_index])
        expected_errors = previous_errors + (
            (retained - previous_count) * group_error / group_weight
        )
        risks[coverage] = float(expected_errors / retained)

    previous_counts = cumulative_weights - group_weights
    previous_errors = cumulative_errors - group_errors
    group_error_rates = group_errors / group_weights
    harmonic_sums = (
        harmonic_numbers[cumulative_weights] - harmonic_numbers[previous_counts]
    )
    prefix_risk_sum = np.sum(
        group_error_rates * group_weights
        + (previous_errors - group_error_rates * previous_counts) * harmonic_sums
    )
    return {
        "risk_by_coverage": risks,
        "aurc": float(prefix_risk_sum / total_count),
        "sample_count": total_count,
    }


def selective_statistics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    coverages: tuple[float, ...] = COVERAGES,
) -> dict[str, Any]:
    """Return tie-averaged error risk at fixed coverages and the empirical AURC."""
    prepared = _prepare_selective_predictions(labels, probabilities, coverages)
    sample_count = prepared.sample_count
    return _weighted_selective_statistics(
        prepared,
        np.ones(sample_count, dtype=np.int64),
        coverages,
        _harmonic_numbers(sample_count),
    )


def _load_run_predictions(
    run_dir: Path,
    models: tuple[str, ...],
    splits: tuple[str, ...],
) -> tuple[dict[str, Any], dict[str, dict[str, dict[str, np.ndarray]]]]:
    results_path = run_dir / "results.json"
    if not results_path.is_file():
        raise FileNotFoundError(f"Run metadata does not exist: {results_path}")
    results = json.loads(results_path.read_text(encoding="utf-8"))
    if not isinstance(results, dict):
        raise TypeError(f"{results_path} must contain a JSON object.")
    experiments = results.get("experiments")
    if not isinstance(experiments, dict):
        raise TypeError(f"{results_path} must contain an experiments object.")
    if not models or len(set(models)) != len(models):
        raise ValueError("Models must be a non-empty list without duplicates.")
    if "baseline" not in models:
        raise ValueError("The baseline model must be included for paired comparisons.")
    if not splits or len(set(splits)) != len(splits):
        raise ValueError("Splits must be a non-empty list without duplicates.")
    invalid_splits = set(splits) - set(DEFAULT_SPLITS)
    if invalid_splits:
        raise ValueError(f"Unsupported splits: {sorted(invalid_splits)}")
    missing_models = [model for model in models if model not in experiments]
    if missing_models:
        raise ValueError(f"Run is missing requested models: {missing_models}")

    predictions: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for model in models:
        experiment = experiments[model]
        if not isinstance(experiment, dict):
            raise TypeError(f"Experiment metadata for {model} must be an object.")
        predictions[model] = {}
        for split in splits:
            predictions[model][split] = _read_predictions(run_dir, experiment, split)
    return results, predictions


def _bootstrap_statistics(
    prediction_data: dict[str, np.ndarray],
    models: tuple[str, ...],
    hospital_predictions: dict[str, dict[str, np.ndarray]],
    bootstrap_replicates: int,
    rng: np.random.Generator,
) -> dict[str, dict[str, np.ndarray]]:
    coverage_count = len(COVERAGES)
    distributions = {
        model: {
            "risk": np.empty((bootstrap_replicates, coverage_count), dtype=np.float64),
            "aurc": np.empty(bootstrap_replicates, dtype=np.float64),
        }
        for model in models
    }
    slide_groups = _group_slide_indices(prediction_data)
    prepared_predictions = {
        model: _prepare_selective_predictions(
            hospital_predictions[model]["labels"],
            hospital_predictions[model]["probabilities"],
        )
        for model in models
    }
    maximum_sample_count = sum(
        len(hospital_groups) * max(len(indices) for indices in hospital_groups)
        for hospital_groups in slide_groups
    )
    harmonic_numbers = _harmonic_numbers(maximum_sample_count)
    for replicate in range(bootstrap_replicates):
        sample_weights = _sample_slide_weights(slide_groups, rng)
        for model in models:
            statistics = _weighted_selective_statistics(
                prepared_predictions[model],
                sample_weights,
                COVERAGES,
                harmonic_numbers,
            )
            distributions[model]["risk"][replicate] = [
                statistics["risk_by_coverage"][coverage] for coverage in COVERAGES
            ]
            distributions[model]["aurc"][replicate] = statistics["aurc"]
    return distributions


def _group_slide_indices(
    prediction_data: dict[str, np.ndarray],
) -> list[list[np.ndarray]]:
    groups_by_hospital: dict[int, dict[int, list[int]]] = {}
    hospital_ids = prediction_data["hospital_ids"]
    slide_ids = prediction_data["slide_ids"]
    if hospital_ids.shape != slide_ids.shape:
        raise ValueError("Hospital and slide IDs must have the same number of entries.")
    for index, (hospital_id, slide_id) in enumerate(
        zip(hospital_ids, slide_ids, strict=True)
    ):
        groups_by_hospital.setdefault(int(hospital_id), {}).setdefault(
            int(slide_id), []
        ).append(index)
    return [
        [
            np.asarray(groups_by_hospital[hospital_id][slide_id], dtype=np.int64)
            for slide_id in sorted(groups_by_hospital[hospital_id])
        ]
        for hospital_id in sorted(groups_by_hospital)
    ]


def _sample_slide_weights(
    slide_groups: list[list[np.ndarray]],
    rng: np.random.Generator,
) -> np.ndarray:
    sample_count = sum(
        len(indices) for hospital_groups in slide_groups for indices in hospital_groups
    )
    sample_weights = np.zeros(sample_count, dtype=np.int64)
    for hospital_groups in slide_groups:
        sampled_positions = rng.integers(
            0,
            len(hospital_groups),
            size=len(hospital_groups),
        )
        multiplicities = np.bincount(sampled_positions, minlength=len(hospital_groups))
        for multiplicity, indices in zip(multiplicities, hospital_groups, strict=True):
            sample_weights[indices] = multiplicity
    return sample_weights


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_risk_coverage_svg(
    path: Path,
    rows: list[dict[str, Any]],
    models: tuple[str, ...],
    split_hospitals: list[tuple[str, int]],
) -> None:
    panel_width = 440
    panel_height = 340
    margin_x = 64
    margin_y = 52
    gap_x = 34
    gap_y = 42
    columns = min(2, max(1, len(split_hospitals)))
    panel_rows = math.ceil(len(split_hospitals) / columns)
    width = margin_x * 2 + columns * panel_width + (columns - 1) * gap_x
    height = margin_y * 2 + panel_rows * panel_height + (panel_rows - 1) * gap_y + 58
    fragments = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
        ),
        (
            "<style>text{font-family:Arial,sans-serif;fill:#222}"
            ".axis{stroke:#444;stroke-width:1}.grid{stroke:#ddd;stroke-width:1}"
            "</style>"
        ),
        '<rect width="100%" height="100%" fill="white"/>',
        (
            f'<text x="{width / 2}" y="28" text-anchor="middle" font-size="18">'
            "Selective risk versus coverage</text>"
        ),
    ]
    for panel_index, (split, hospital_id) in enumerate(split_hospitals):
        column = panel_index % columns
        row_index = panel_index // columns
        panel_x = margin_x + column * (panel_width + gap_x)
        panel_y = margin_y + row_index * (panel_height + gap_y)
        plot_left = panel_x + 54
        plot_top = panel_y + 28
        plot_width = panel_width - 76
        plot_height = panel_height - 82
        fragments.append(
            f'<text x="{panel_x + panel_width / 2}" y="{panel_y + 12}" '
            f'text-anchor="middle" font-size="14">{html.escape(split.title())} '
            f'(hospital {hospital_id})</text>'
        )
        for tick in range(6):
            fraction = tick / 5
            x = plot_left + plot_width * fraction
            y = plot_top + plot_height * (1 - fraction)
            fragments.extend(
                (
                    (
                        f'<line class="grid" x1="{plot_left}" y1="{y:.2f}" '
                        f'x2="{plot_left + plot_width}" y2="{y:.2f}"/>'
                    ),
                    (
                        f'<line class="grid" x1="{x:.2f}" y1="{plot_top}" '
                        f'x2="{x:.2f}" y2="{plot_top + plot_height}"/>'
                    ),
                    (
                        f'<text x="{x:.2f}" y="{plot_top + plot_height + 18}" '
                        f'text-anchor="middle" font-size="10">{fraction:.1f}</text>'
                    ),
                    (
                        f'<text x="{plot_left - 8}" y="{y + 3:.2f}" '
                        f'text-anchor="end" font-size="10">{fraction:.1f}</text>'
                    ),
                )
            )
        fragments.extend(
            (
                (
                    f'<line class="axis" x1="{plot_left}" y1="{plot_top + plot_height}" '
                    f'x2="{plot_left + plot_width}" y2="{plot_top + plot_height}"/>'
                ),
                (
                    f'<line class="axis" x1="{plot_left}" y1="{plot_top}" '
                    f'x2="{plot_left}" y2="{plot_top + plot_height}"/>'
                ),
                (
                    f'<text x="{plot_left + plot_width / 2}" '
                    f'y="{plot_top + plot_height + 36}" text-anchor="middle" font-size="11">'
                    "Retained coverage</text>"
                ),
                (
                    f'<text x="{panel_x + 11}" y="{plot_top + plot_height / 2}" '
                    f'text-anchor="middle" font-size="11" '
                    f'transform="rotate(-90 {panel_x + 11} '
                    f'{plot_top + plot_height / 2})">Selective error rate</text>'
                ),
            )
        )
        for model in models:
            model_rows = sorted(
                (
                    item
                    for item in rows
                    if item["split"] == split
                    and int(item["hospital_id"]) == hospital_id
                    and item["model"] == model
                    and item["metric"] == "selective_error_rate"
                ),
                key=lambda item: float(item["coverage"]),
            )
            if not model_rows:
                continue
            color = MODEL_COLORS.get(model, "#9467bd")
            points = [
                (
                    plot_left + plot_width * float(item["coverage"]),
                    plot_top + plot_height * (1 - float(item["estimate"])),
                )
                for item in model_rows
            ]
            upper_points = [
                (
                    plot_left + plot_width * float(item["coverage"]),
                    plot_top + plot_height * (1 - float(item["ci_upper"])),
                )
                for item in model_rows
            ]
            lower_points = [
                (
                    plot_left + plot_width * float(item["coverage"]),
                    plot_top + plot_height * (1 - float(item["ci_lower"])),
                )
                for item in reversed(model_rows)
            ]
            band_points = " ".join(
                f"{x:.2f},{y:.2f}" for x, y in (*upper_points, *lower_points)
            )
            line_points = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
            fragments.extend(
                (
                    f'<polygon points="{band_points}" fill="{color}" opacity="0.14"/>',
                    (
                        f'<polyline points="{line_points}" fill="none" stroke="{color}" '
                        'stroke-width="2"/>'
                    ),
                )
            )
            for x, y in points:
                fragments.append(
                    f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.2" fill="{color}"/>'
                )

    legend_y = height - 24
    total_legend_width = len(models) * 150
    legend_x = (width - total_legend_width) / 2
    for index, model in enumerate(models):
        x = legend_x + index * 150
        color = MODEL_COLORS.get(model, "#9467bd")
        fragments.extend(
            (
                (
                    f'<line x1="{x:.2f}" y1="{legend_y}" x2="{x + 24:.2f}" '
                    f'y2="{legend_y}" stroke="{color}" stroke-width="2"/>'
                ),
                (
                    f'<text x="{x + 30:.2f}" y="{legend_y + 4}" font-size="11">'
                    f"{html.escape(model)}</text>"
                ),
            )
        )
    fragments.append("</svg>")
    path.write_text("\n".join(fragments), encoding="utf-8")


def run_selective_prediction(
    run_dir: Path,
    output_dir: Path,
    models: tuple[str, ...] = DEFAULT_MODELS,
    splits: tuple[str, ...] = DEFAULT_SPLITS,
    bootstrap_replicates: int = 500,
    seed: int = 42,
) -> dict[str, Path]:
    """Analyze confidence-ranked errors from saved predictions; no models are trained."""
    if bootstrap_replicates < 1:
        raise ValueError("bootstrap_replicates must be at least one.")
    if seed < 0:
        raise ValueError("seed must be non-negative.")
    run_dir = run_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite selective-prediction outputs: {output_dir}")
    results, predictions = _load_run_predictions(run_dir, models, splits)
    rng = np.random.default_rng(seed)
    metric_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    split_hospitals: list[tuple[str, int]] = []
    sample_counts: dict[str, dict[str, int]] = {}
    slide_counts: dict[str, dict[str, int]] = {}

    for split in splits:
        reference = predictions["baseline"][split]
        for model in models:
            _assert_aligned(reference, predictions[model][split], f"{split} predictions for {model}")
        hospitals = sorted(int(value) for value in np.unique(reference["hospital_ids"]))
        sample_counts[split] = {}
        slide_counts[split] = {}
        for hospital_id in hospitals:
            split_hospitals.append((split, hospital_id))
            mask = reference["hospital_ids"] == hospital_id
            subset = {
                key: value[mask] for key, value in reference.items()
            }
            hospital_predictions = {
                model: {
                    key: value[mask]
                    for key, value in predictions[model][split].items()
                }
                for model in models
            }
            sample_count = len(subset["labels"])
            slide_count = len(
                np.unique(np.stack((subset["hospital_ids"], subset["slide_ids"]), axis=1), axis=0)
            )
            sample_counts[split][str(hospital_id)] = sample_count
            slide_counts[split][str(hospital_id)] = slide_count
            point_statistics = {
                model: selective_statistics(
                    hospital_predictions[model]["labels"],
                    hospital_predictions[model]["probabilities"],
                )
                for model in models
            }
            bootstrap = _bootstrap_statistics(
                subset,
                models,
                hospital_predictions,
                bootstrap_replicates,
                rng,
            )
            distributions = {
                model: {
                    "risk": values["risk"][:, :],
                    "aurc": values["aurc"],
                }
                for model, values in bootstrap.items()
            }
            for model in models:
                risk_distribution = distributions[model]["risk"]
                for coverage_index, coverage in enumerate(COVERAGES):
                    lower, upper = np.quantile(
                        risk_distribution[:, coverage_index],
                        [0.025, 0.975],
                    )
                    metric_rows.append(
                        {
                            "run_name": run_dir.name,
                            "training_seed": results.get("seed", ""),
                            "model": model,
                            "split": split,
                            "hospital_id": hospital_id,
                            "metric": "selective_error_rate",
                            "coverage": f"{coverage:.2f}",
                            "estimate": point_statistics[model]["risk_by_coverage"][coverage],
                            "ci_lower": float(lower),
                            "ci_upper": float(upper),
                            "valid_replicates": bootstrap_replicates,
                            "sample_count": sample_count,
                            "slide_count": slide_count,
                        }
                    )
                aurc_distribution = distributions[model]["aurc"]
                aurc_lower, aurc_upper = np.quantile(aurc_distribution, [0.025, 0.975])
                metric_rows.append(
                    {
                        "run_name": run_dir.name,
                        "training_seed": results.get("seed", ""),
                        "model": model,
                        "split": split,
                        "hospital_id": hospital_id,
                        "metric": "aurc",
                        "coverage": "",
                        "estimate": point_statistics[model]["aurc"],
                        "ci_lower": float(aurc_lower),
                        "ci_upper": float(aurc_upper),
                        "valid_replicates": bootstrap_replicates,
                        "sample_count": sample_count,
                        "slide_count": slide_count,
                    }
                )

            for model in models:
                if model == "baseline":
                    continue
                risk_difference = (
                    distributions[model]["risk"] - distributions["baseline"]["risk"]
                )
                aurc_difference = (
                    distributions[model]["aurc"] - distributions["baseline"]["aurc"]
                )
                for coverage_index, coverage in enumerate(COVERAGES):
                    lower, upper = np.quantile(
                        risk_difference[:, coverage_index],
                        [0.025, 0.975],
                    )
                    comparison_rows.append(
                        {
                            "run_name": run_dir.name,
                            "training_seed": results.get("seed", ""),
                            "reference_model": "baseline",
                            "model": model,
                            "split": split,
                            "hospital_id": hospital_id,
                            "metric": "selective_error_rate",
                            "coverage": f"{coverage:.2f}",
                            "estimate_difference": (
                                point_statistics[model]["risk_by_coverage"][coverage]
                                - point_statistics["baseline"]["risk_by_coverage"][coverage]
                            ),
                            "ci_lower": float(lower),
                            "ci_upper": float(upper),
                            "valid_replicates": bootstrap_replicates,
                            "sample_count": sample_count,
                            "slide_count": slide_count,
                        }
                    )
                aurc_lower, aurc_upper = np.quantile(aurc_difference, [0.025, 0.975])
                comparison_rows.append(
                    {
                        "run_name": run_dir.name,
                        "training_seed": results.get("seed", ""),
                        "reference_model": "baseline",
                        "model": model,
                        "split": split,
                        "hospital_id": hospital_id,
                        "metric": "aurc",
                        "coverage": "",
                        "estimate_difference": (
                            point_statistics[model]["aurc"] - point_statistics["baseline"]["aurc"]
                        ),
                        "ci_lower": float(aurc_lower),
                        "ci_upper": float(aurc_upper),
                        "valid_replicates": bootstrap_replicates,
                        "sample_count": sample_count,
                        "slide_count": slide_count,
                    }
                )

    output_dir.mkdir(parents=True, exist_ok=False)
    metrics_path = output_dir / "selective_metrics.csv"
    comparisons_path = output_dir / "paired_comparisons.csv"
    figure_path = output_dir / "risk-coverage.svg"
    metadata_path = output_dir / "run_metadata.json"
    _write_csv(metrics_path, METRIC_FIELDS, metric_rows)
    _write_csv(comparisons_path, COMPARISON_FIELDS, comparison_rows)
    _write_risk_coverage_svg(figure_path, metric_rows, models, split_hospitals)
    metadata = {
        "analysis": "confidence-ranked selective prediction",
        "run_name": run_dir.name,
        "run_dir": str(run_dir),
        "training_seed": results.get("seed"),
        "models": list(models),
        "splits": list(splits),
        "hospital_ids_by_split": {
            split: sorted(
                int(value)
                for value in np.unique(predictions["baseline"][split]["hospital_ids"])
            )
            for split in splits
        },
        "sample_counts": sample_counts,
        "slide_counts": slide_counts,
        "coverage_grid": list(COVERAGES),
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": seed,
        "bootstrap_interval": "percentile 95% interval",
        "bootstrap_unit": "whole slides resampled with replacement within hospital",
        "confidence": "max(p, 1 - p)",
        "predicted_class": "positive when p >= 0.5",
        "tie_handling": (
            "Expected error rate under uniform random selection within tied confidence groups."
        ),
        "aurc_definition": (
            "Mean expected selective error rate over every retained prefix; tied confidence "
            "groups are averaged rather than ordered arbitrarily."
        ),
        "comparison_definition": "model minus baseline; negative values favor the model",
        "training_performed": False,
        "test_usage": "descriptive reporting only; no model selection or threshold tuning",
        "limitations": [
            "Slide-bootstrap intervals describe within-run slide-sampling uncertainty only.",
            "Intervals do not capture training-seed or hospital-population uncertainty.",
            "This analysis does not establish clinical utility or performance across hospitals.",
        ],
        "outputs": {
            "selective_metrics": metrics_path.name,
            "paired_comparisons": comparisons_path.name,
            "risk_coverage_figure": figure_path.name,
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return {
        "selective_metrics": metrics_path,
        "paired_comparisons": comparisons_path,
        "risk_coverage_figure": figure_path,
        "metadata": metadata_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="Completed model names in results.json; baseline is required as the reference.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=DEFAULT_SPLITS,
        default=list(DEFAULT_SPLITS),
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    outputs = run_selective_prediction(
        args.run_dir,
        args.output_dir,
        models=tuple(args.models),
        splits=tuple(args.splits),
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
