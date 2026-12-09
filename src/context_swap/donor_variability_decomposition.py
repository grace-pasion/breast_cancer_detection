from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from context_swap.dose_response import PREDICTION_FIELDS, _slide_bootstrap_weights
from context_swap.dose_response_comparison import (
    SUPPORTED_MODELS,
    _contrast_name,
    _model_pairs,
    _select_models,
)

DONOR_MODES = ("random", "morphology-matched")
SPLIT = "validation"
SUMMARY_METRICS = (
    "mean_abs_probability_change",
    "donor_hospital_variance",
    "donor_patch_variance",
    "donor_hospital_share",
    "hospital_minus_donor_patch_variance",
)
PATCH_FIELDS = (
    "split",
    "interpretation",
    "model",
    "donor_mode",
    "dose",
    "actual_context_fraction",
    "sample_id",
    "slide_id",
    "hospital_id",
    "label",
    "mean_abs_probability_change",
    "donor_hospital_variance_raw",
    "donor_hospital_variance",
    "donor_patch_variance",
    "donor_hospital_share",
    "hospital_minus_donor_patch_variance",
    "donor_hospital_response_range",
    "donor_hospital_count",
    "donor_draws_per_hospital",
)
HOSPITAL_RESPONSE_FIELDS = (
    "split",
    "interpretation",
    "model",
    "donor_mode",
    "dose",
    "actual_context_fraction",
    "sample_id",
    "slide_id",
    "hospital_id",
    "donor_hospital",
    "mean_abs_probability_change",
    "sample_std_across_donor_patches",
    "min_abs_probability_change",
    "max_abs_probability_change",
    "selected_donor_patch_count",
    "donor_draw_count",
)
SUMMARY_FIELDS = (
    "split",
    "interpretation",
    "model",
    "donor_mode",
    "dose",
    "actual_context_fraction",
    "metric",
    "estimate",
    "ci_lower",
    "ci_upper",
    "valid_replicates",
    "patch_count",
    "slide_count",
    "donor_hospital_count",
    "donor_draws_per_hospital",
)
COMPARISON_FIELDS = (
    "split",
    "interpretation",
    "contrast",
    "donor_mode",
    "dose",
    "actual_context_fraction",
    "metric",
    "estimate",
    "ci_lower",
    "ci_upper",
    "valid_replicates",
    "patch_count",
    "slide_count",
    "donor_hospital_count",
    "donor_draws_per_hospital",
)


@dataclass(frozen=True)
class _Prediction:
    model: str
    split: str
    donor_mode: str
    donor_hospital: int | None
    donor_replicate: int | None
    dose: float
    actual_context_fraction: float
    sample_id: int
    slide_id: int
    donor_sample_id: int | None
    donor_slide_id: int | None
    hospital_id: int
    label: int
    probability: float
    abs_probability_change: float


@dataclass(frozen=True)
class _DonorResponse:
    model: str
    split: str
    donor_mode: str
    donor_hospital: int
    donor_replicate: int
    dose: float
    actual_context_fraction: float
    sample_id: int
    slide_id: int
    hospital_id: int
    label: int
    donor_sample_id: int
    donor_slide_id: int
    abs_probability_change: float


def _read_integer(value: str, field: str, line_number: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid {field} on predictions.csv line {line_number}.") from error


def _read_float(value: str, field: str, line_number: int) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid {field} on predictions.csv line {line_number}.") from error
    if not math.isfinite(result):
        raise ValueError(f"Non-finite {field} on predictions.csv line {line_number}.")
    return result


def _parse_prediction(row: dict[str, str], line_number: int) -> _Prediction:
    model = row["model"]
    split = row["split"]
    donor_mode = row["donor_mode"]
    dose = _read_float(row["dose"], "dose", line_number)
    fraction = _read_float(row["actual_context_fraction"], "actual_context_fraction", line_number)
    probability = _read_float(row["probability"], "probability", line_number)
    change = _read_float(row["abs_probability_change"], "abs_probability_change", line_number)
    label = _read_integer(row["label"], "label", line_number)
    if not 0 <= dose <= 1 or not 0 <= fraction <= 1:
        raise ValueError(f"Dose and context fraction must be in [0, 1] on line {line_number}.")
    if not 0 <= probability <= 1 or not 0 <= change <= 1 or label not in (0, 1):
        raise ValueError(f"Invalid label, probability, or probability change on line {line_number}.")

    original = donor_mode == "original"
    donor_fields = (
        row["donor_hospital"],
        row["donor_replicate"],
        row["donor_sample_id"],
        row["donor_slide_id"],
    )
    if original:
        if any(donor_fields):
            raise ValueError(f"Original rows must not have donor metadata on line {line_number}.")
        donor_hospital = donor_replicate = donor_sample_id = donor_slide_id = None
    else:
        if donor_mode not in DONOR_MODES or not all(donor_fields):
            raise ValueError(f"Invalid donor condition on predictions.csv line {line_number}.")
        donor_hospital = _read_integer(row["donor_hospital"], "donor_hospital", line_number)
        donor_replicate = _read_integer(row["donor_replicate"], "donor_replicate", line_number)
        donor_sample_id = _read_integer(row["donor_sample_id"], "donor_sample_id", line_number)
        donor_slide_id = _read_integer(row["donor_slide_id"], "donor_slide_id", line_number)
        if donor_replicate < 0:
            raise ValueError(f"Negative donor replicate on predictions.csv line {line_number}.")

    return _Prediction(
        model=model,
        split=split,
        donor_mode=donor_mode,
        donor_hospital=donor_hospital,
        donor_replicate=donor_replicate,
        dose=dose,
        actual_context_fraction=fraction,
        sample_id=_read_integer(row["sample_id"], "sample_id", line_number),
        slide_id=_read_integer(row["slide_id"], "slide_id", line_number),
        donor_sample_id=donor_sample_id,
        donor_slide_id=donor_slide_id,
        hospital_id=_read_integer(row["hospital_id"], "hospital_id", line_number),
        label=label,
        probability=probability,
        abs_probability_change=change,
    )


def _read_paired_responses(
    predictions_csv: Path,
    donor_modes: tuple[str, ...],
    models: tuple[str, ...] | None = None,
) -> list[_DonorResponse]:
    if not predictions_csv.is_file():
        raise FileNotFoundError(f"Repeated-donor predictions do not exist: {predictions_csv}")
    originals: dict[tuple[str, str, int], _Prediction] = {}
    interventions: dict[
        tuple[str, str, str, int, int, float, int], _Prediction
    ] = {}
    with predictions_csv.open(newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames is None or not set(PREDICTION_FIELDS).issubset(reader.fieldnames):
            raise ValueError(f"{predictions_csv} is missing required prediction columns.")
        for line_number, row in enumerate(reader, start=2):
            if row["model"] not in SUPPORTED_MODELS or row["split"] != SPLIT:
                continue
            mode = row["donor_mode"]
            if mode != "original" and mode not in DONOR_MODES:
                raise ValueError(
                    f"Unsupported donor mode on predictions.csv line {line_number}: {mode!r}."
                )
            if mode != "original" and mode not in donor_modes:
                continue
            prediction = _parse_prediction(row, line_number)
            if prediction.donor_mode == "original":
                key = (prediction.model, prediction.split, prediction.sample_id)
                if key in originals:
                    raise ValueError(f"Duplicate original prediction on line {line_number}.")
                if prediction.dose != 0 or prediction.actual_context_fraction != 0:
                    raise ValueError(f"Original rows must have zero dose on line {line_number}.")
                if prediction.abs_probability_change != 0:
                    raise ValueError(f"Original rows must have zero probability change on line {line_number}.")
                originals[key] = prediction
                continue
            if (
                prediction.donor_hospital is None
                or prediction.donor_replicate is None
            ):
                raise ValueError(f"Missing donor identity on predictions.csv line {line_number}.")
            key = (
                prediction.model,
                prediction.split,
                prediction.donor_mode,
                prediction.donor_hospital,
                prediction.donor_replicate,
                prediction.dose,
                prediction.sample_id,
            )
            if key in interventions:
                raise ValueError(f"Duplicate donor prediction on line {line_number}.")
            interventions[key] = prediction

    if not originals or not interventions:
        raise ValueError("No matching original and repeated-donor predictions were found.")
    available_models = {key[0] for key in originals} & {key[0] for key in interventions}
    selected_models = _select_models(available_models, models)
    originals = {
        key: prediction for key, prediction in originals.items() if key[0] in selected_models
    }
    interventions = {
        key: prediction
        for key, prediction in interventions.items()
        if key[0] in selected_models
    }
    original_ids_by_model: dict[str, set[int]] = {}
    for model in selected_models:
        sample_ids = {
            sample_id
            for original_model, split, sample_id in originals
            if original_model == model and split == SPLIT
        }
        if not sample_ids:
            raise ValueError(f"Original predictions are missing for {model}.")
        original_ids_by_model[model] = sample_ids
    reference_model = selected_models[0]
    source_ids = original_ids_by_model[reference_model]
    if any(sample_ids != source_ids for sample_ids in original_ids_by_model.values()):
        raise ValueError("Original source sample IDs are not aligned across models.")
    for sample_id in sorted(source_ids):
        reference = originals[(reference_model, SPLIT, sample_id)]
        for model in selected_models[1:]:
            candidate = originals[(model, SPLIT, sample_id)]
            if any(
                getattr(reference, field) != getattr(candidate, field)
                for field in ("slide_id", "hospital_id", "label")
            ):
                raise ValueError(f"Original split metadata differs for sample {sample_id}.")

    condition_keys = {key[1:] for key in interventions}
    donor_by_source: dict[tuple[str, str, str, int, int, int], tuple[int, int]] = {}
    paired_donor_by_source: dict[tuple[str, str, int, int, int], tuple[int, int]] = {}
    samples_by_condition: dict[tuple[str, str, int, int, float], set[int]] = defaultdict(set)
    grids: dict[tuple[str, str], set[tuple[int, int, float]]] = defaultdict(set)
    fractions_by_dose: dict[tuple[str, float], set[float]] = defaultdict(set)
    for key in sorted(condition_keys):
        predictions = {
            model: interventions.get((model, *key)) for model in selected_models
        }
        if any(prediction is None for prediction in predictions.values()):
            raise ValueError(f"Model predictions are not paired for donor condition {key}.")
        aligned_predictions = [
            prediction for prediction in predictions.values() if prediction is not None
        ]
        reference = aligned_predictions[0]
        fields = (
            "split",
            "donor_mode",
            "donor_hospital",
            "donor_replicate",
            "dose",
            "actual_context_fraction",
            "sample_id",
            "slide_id",
            "donor_sample_id",
            "donor_slide_id",
            "hospital_id",
            "label",
        )
        for prediction in aligned_predictions[1:]:
            if any(
                getattr(reference, field) != getattr(prediction, field)
                for field in fields
            ):
                mismatched_field = next(
                    field
                    for field in fields
                    if getattr(reference, field) != getattr(prediction, field)
                )
                raise ValueError(
                    f"Model predictions are not aligned by {mismatched_field} "
                    f"for condition {key}."
                )
        source_draw_key = (
            reference.split,
            reference.donor_mode,
            reference.donor_hospital,
            reference.donor_replicate,
            reference.sample_id,
        )
        for prediction in aligned_predictions:
            original = originals.get(
                (prediction.model, prediction.split, prediction.sample_id)
            )
            if original is None:
                raise ValueError(f"Missing original prediction for condition {key}.")
            if any(
                getattr(original, field) != getattr(prediction, field)
                for field in ("slide_id", "hospital_id", "label")
            ):
                raise ValueError(f"Original and donor source metadata differ for {key}.")
            if not math.isclose(
                prediction.abs_probability_change,
                abs(prediction.probability - original.probability),
                rel_tol=0.0,
                abs_tol=1e-7,
            ):
                raise ValueError(
                    f"Saved absolute probability changes are inconsistent for {key}."
                )
            if prediction.dose == 0 and prediction.probability != original.probability:
                raise ValueError(f"Zero-dose predictions must equal original predictions for {key}.")
            if (
                prediction.donor_hospital is None
                or prediction.donor_replicate is None
                or prediction.donor_sample_id is None
                or prediction.donor_slide_id is None
            ):
                raise ValueError(f"Missing donor identity for {key}.")
            donor_identity = (prediction.donor_sample_id, prediction.donor_slide_id)
            if (
                donor_by_source.setdefault(
                    (prediction.model, *source_draw_key), donor_identity
                )
                != donor_identity
            ):
                raise ValueError(
                    f"Donor selection changed across doses for source {source_draw_key}."
                )
            if (
                paired_donor_by_source.setdefault(source_draw_key, donor_identity)
                != donor_identity
            ):
                raise ValueError(
                    f"Donor selection differs between models for {source_draw_key}."
                )
            grids[(prediction.model, prediction.donor_mode)].add(
                (
                    int(prediction.donor_hospital),
                    int(prediction.donor_replicate),
                    prediction.dose,
                )
            )
        samples_by_condition[
            (
                reference.donor_mode,
                reference.donor_hospital,
                reference.donor_replicate,
                reference.dose,
            )
        ].add(reference.sample_id)
        fractions_by_dose[(reference.donor_mode, reference.dose)].add(
            reference.actual_context_fraction
        )

    incomplete = [
        key
        for key, samples in samples_by_condition.items()
        if samples != source_ids
    ]
    if incomplete:
        raise ValueError(f"Donor conditions do not include every original source sample: {incomplete[:3]}.")
    expected_grids = [
        grids[(model, mode)]
        for model in selected_models
        for mode in donor_modes
    ]
    if not expected_grids or any(grid != expected_grids[0] for grid in expected_grids[1:]):
        raise ValueError("Donor hospital, draw, and dose grids are not aligned across models/modes.")
    inconsistent_fractions = {
        key: sorted(values)
        for key, values in fractions_by_dose.items()
        if len(values) != 1
    }
    if inconsistent_fractions:
        raise ValueError(f"Actual context fractions are inconsistent by dose: {inconsistent_fractions}.")

    donor_hospitals = {
        prediction.donor_hospital
        for prediction in interventions.values()
        if prediction.donor_hospital is not None
    }
    donor_draws = {
        prediction.donor_replicate
        for prediction in interventions.values()
        if prediction.donor_replicate is not None
    }
    if len(donor_hospitals) < 2 or len(donor_draws) < 2:
        raise ValueError("At least two donor hospitals and two donor-patch draws are required.")

    responses: list[_DonorResponse] = []
    for prediction in interventions.values():
        if (
            prediction.donor_hospital is None
            or prediction.donor_replicate is None
            or prediction.donor_sample_id is None
            or prediction.donor_slide_id is None
        ):
            raise ValueError("A repeated-donor row is missing donor identity.")
        responses.append(
            _DonorResponse(
                model=prediction.model,
                split=prediction.split,
                donor_mode=prediction.donor_mode,
                donor_hospital=prediction.donor_hospital,
                donor_replicate=prediction.donor_replicate,
                dose=prediction.dose,
                actual_context_fraction=prediction.actual_context_fraction,
                sample_id=prediction.sample_id,
                slide_id=prediction.slide_id,
                hospital_id=prediction.hospital_id,
                label=prediction.label,
                donor_sample_id=prediction.donor_sample_id,
                donor_slide_id=prediction.donor_slide_id,
                abs_probability_change=prediction.abs_probability_change,
            )
        )
    return responses


def _variance_components(rows: list[_DonorResponse]) -> dict[str, float | int | None]:
    by_hospital: dict[int, dict[int, float]] = defaultdict(dict)
    for row in rows:
        if row.donor_replicate in by_hospital[row.donor_hospital]:
            raise ValueError("Duplicate donor hospital/draw in a per-patch condition.")
        by_hospital[row.donor_hospital][row.donor_replicate] = row.abs_probability_change
    draw_sets = [set(draws) for draws in by_hospital.values()]
    if len(by_hospital) < 2 or not draw_sets or any(draws != draw_sets[0] for draws in draw_sets):
        raise ValueError("Per-patch donor observations must have a balanced hospital/draw grid.")
    hospitals = sorted(by_hospital)
    draw_ids = sorted(draw_sets[0])
    hospital_count = len(hospitals)
    draw_count = len(draw_ids)
    if draw_count < 2:
        raise ValueError("At least two donor-patch draws per hospital are required.")
    values = np.asarray(
        [[by_hospital[hospital][draw] for draw in draw_ids] for hospital in hospitals],
        dtype=np.float64,
    )
    hospital_means = values.mean(axis=1)
    grand_mean = float(values.mean())
    within_sum_squares = float(((values - hospital_means[:, None]) ** 2).sum())
    ms_donor_patch = within_sum_squares / (hospital_count * (draw_count - 1))
    ms_donor_hospital = (
        draw_count * float(((hospital_means - grand_mean) ** 2).sum())
        / (hospital_count - 1)
    )
    hospital_variance_raw = (ms_donor_hospital - ms_donor_patch) / draw_count
    hospital_variance = max(0.0, hospital_variance_raw)
    total_variance = hospital_variance + ms_donor_patch
    hospital_share = hospital_variance / total_variance if total_variance > 0 else None
    return {
        "mean_abs_probability_change": grand_mean,
        "donor_hospital_variance_raw": hospital_variance_raw,
        "donor_hospital_variance": hospital_variance,
        "donor_patch_variance": ms_donor_patch,
        "donor_hospital_share": hospital_share,
        "hospital_minus_donor_patch_variance": hospital_variance - ms_donor_patch,
        "donor_hospital_response_range": float(hospital_means.max() - hospital_means.min()),
        "donor_hospital_count": hospital_count,
        "donor_draws_per_hospital": draw_count,
    }


def _per_patch_rows(
    responses: list[_DonorResponse],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str, float, int], list[_DonorResponse]] = defaultdict(list)
    hospital_grouped: dict[
        tuple[str, str, float, int, int], list[_DonorResponse]
    ] = defaultdict(list)
    for row in responses:
        grouped[(row.model, row.donor_mode, row.dose, row.sample_id)].append(row)
        hospital_grouped[
            (row.model, row.donor_mode, row.dose, row.sample_id, row.donor_hospital)
        ].append(row)

    patch_rows: list[dict[str, Any]] = []
    for key, rows in sorted(grouped.items()):
        first = rows[0]
        patch_rows.append(
            {
                "split": SPLIT,
                "interpretation": "descriptive_only",
                "model": first.model,
                "donor_mode": first.donor_mode,
                "dose": first.dose,
                "actual_context_fraction": first.actual_context_fraction,
                "sample_id": first.sample_id,
                "slide_id": first.slide_id,
                "hospital_id": first.hospital_id,
                "label": first.label,
                **_variance_components(rows),
            }
        )

    hospital_rows: list[dict[str, Any]] = []
    for key, rows in sorted(hospital_grouped.items()):
        first = rows[0]
        values = np.asarray(
            [row.abs_probability_change for row in rows],
            dtype=np.float64,
        )
        if len({row.donor_replicate for row in rows}) != len(rows):
            raise ValueError(f"Duplicate donor draws for per-patch hospital condition {key}.")
        hospital_rows.append(
            {
                "split": SPLIT,
                "interpretation": "descriptive_only",
                "model": first.model,
                "donor_mode": first.donor_mode,
                "dose": first.dose,
                "actual_context_fraction": first.actual_context_fraction,
                "sample_id": first.sample_id,
                "slide_id": first.slide_id,
                "hospital_id": first.hospital_id,
                "donor_hospital": first.donor_hospital,
                "mean_abs_probability_change": float(values.mean()),
                "sample_std_across_donor_patches": (
                    float(values.std(ddof=1)) if values.size > 1 else None
                ),
                "min_abs_probability_change": float(values.min()),
                "max_abs_probability_change": float(values.max()),
                "selected_donor_patch_count": len({row.donor_sample_id for row in rows}),
                "donor_draw_count": len(rows),
            }
        )
    return patch_rows, hospital_rows


def _metric_value(
    rows: list[dict[str, Any]],
    metric: str,
    weights: np.ndarray,
) -> float | None:
    total = float(weights.sum())
    if total <= 0:
        return None
    if metric == "donor_hospital_share":
        hospital_variance = float(
            np.average(
                [float(row["donor_hospital_variance"]) for row in rows],
                weights=weights,
            )
        )
        patch_variance = float(
            np.average(
                [float(row["donor_patch_variance"]) for row in rows],
                weights=weights,
            )
        )
        denominator = hospital_variance + patch_variance
        return hospital_variance / denominator if denominator > 0 else None
    return float(
        np.average(
            [float(row[metric]) for row in rows],
            weights=weights,
        )
    )


def _interval(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    lower, upper = np.quantile(values, [0.025, 0.975])
    return float(lower), float(upper)


def _aggregate_rows(
    patch_rows: list[dict[str, Any]],
    bootstrap_weights: np.ndarray,
    slide_index: dict[tuple[int, int], int],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in patch_rows:
        grouped[(str(row["model"]), str(row["donor_mode"]), float(row["dose"]))].append(row)

    summary_rows: list[dict[str, Any]] = []
    for (model, donor_mode, dose), rows in sorted(grouped.items()):
        row_slide_indices = np.asarray(
            [slide_index[(int(row["hospital_id"]), int(row["slide_id"]))] for row in rows],
            dtype=np.int64,
        )
        unit_weights = np.ones(len(rows), dtype=np.float64)
        for metric in SUMMARY_METRICS:
            estimate = _metric_value(rows, metric, unit_weights)
            distribution: list[float] = []
            if estimate is not None:
                for replicate in bootstrap_weights:
                    weights = replicate[row_slide_indices]
                    replicate_value = _metric_value(rows, metric, weights)
                    if replicate_value is not None and math.isfinite(replicate_value):
                        distribution.append(replicate_value)
            lower, upper = _interval(distribution)
            first = rows[0]
            summary_rows.append(
                {
                    "split": SPLIT,
                    "interpretation": "descriptive_only",
                    "model": model,
                    "donor_mode": donor_mode,
                    "dose": dose,
                    "actual_context_fraction": first["actual_context_fraction"],
                    "metric": metric,
                    "estimate": estimate,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "valid_replicates": len(distribution),
                    "patch_count": len(rows),
                    "slide_count": len(
                        {(int(row["hospital_id"]), int(row["slide_id"])) for row in rows}
                    ),
                    "donor_hospital_count": first["donor_hospital_count"],
                    "donor_draws_per_hospital": first["donor_draws_per_hospital"],
                }
            )
    return summary_rows


def _paired_comparison_rows(
    patch_rows: list[dict[str, Any]],
    bootstrap_weights: np.ndarray,
    slide_index: dict[tuple[int, int], int],
) -> list[dict[str, Any]]:
    models = tuple(
        model for model in SUPPORTED_MODELS if any(row["model"] == model for row in patch_rows)
    )
    grouped: dict[tuple[str, float], dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: {model: [] for model in models}
    )
    for row in patch_rows:
        grouped[(str(row["donor_mode"]), float(row["dose"]))][str(row["model"])].append(row)

    comparison_rows: list[dict[str, Any]] = []
    for (donor_mode, dose), model_rows in sorted(grouped.items()):
        for left_model, right_model in _model_pairs(models):
            left_rows = sorted(
                model_rows[left_model], key=lambda row: int(row["sample_id"])
            )
            right_rows = sorted(
                model_rows[right_model], key=lambda row: int(row["sample_id"])
            )
            if [row["sample_id"] for row in left_rows] != [
                row["sample_id"] for row in right_rows
            ]:
                raise ValueError(
                    f"Per-patch model summaries are not paired for {donor_mode}, dose {dose}."
                )
            indices = np.asarray(
                [
                    slide_index[(int(row["hospital_id"]), int(row["slide_id"]))]
                    for row in left_rows
                ],
                dtype=np.int64,
            )
            unit_weights = np.ones(len(left_rows), dtype=np.float64)
            for metric in SUMMARY_METRICS:
                left_estimate = _metric_value(left_rows, metric, unit_weights)
                right_estimate = _metric_value(right_rows, metric, unit_weights)
                estimate = (
                    right_estimate - left_estimate
                    if right_estimate is not None and left_estimate is not None
                    else None
                )
                distribution: list[float] = []
                for replicate in bootstrap_weights:
                    weights = replicate[indices]
                    left_value = _metric_value(left_rows, metric, weights)
                    right_value = _metric_value(right_rows, metric, weights)
                    if left_value is not None and right_value is not None:
                        difference = right_value - left_value
                        if math.isfinite(difference):
                            distribution.append(difference)
                lower, upper = _interval(distribution)
                first = left_rows[0]
                comparison_rows.append(
                    {
                        "split": SPLIT,
                        "interpretation": "descriptive_only",
                        "contrast": _contrast_name(left_model, right_model),
                        "donor_mode": donor_mode,
                        "dose": dose,
                        "actual_context_fraction": first["actual_context_fraction"],
                        "metric": metric,
                        "estimate": estimate,
                        "ci_lower": lower,
                        "ci_upper": upper,
                        "valid_replicates": len(distribution),
                        "patch_count": len(left_rows),
                        "slide_count": len(
                            {
                                (int(row["hospital_id"]), int(row["slide_id"]))
                                for row in left_rows
                            }
                        ),
                        "donor_hospital_count": first["donor_hospital_count"],
                        "donor_draws_per_hospital": first["donor_draws_per_hospital"],
                    }
                )
    return comparison_rows


def _write_share_svg(summary_rows: list[dict[str, Any]], path: Path) -> None:
    rows = [
        row
        for row in summary_rows
        if row["metric"] == "donor_hospital_share"
        and row["estimate"] is not None
    ]
    modes = sorted({str(row["donor_mode"]) for row in rows})
    models = tuple(
        model for model in SUPPORTED_MODELS if any(row["model"] == model for row in rows)
    )
    if not rows:
        raise ValueError("No nonzero response variance is available for the figure.")
    width, height = 900, 600
    left, right, top = 90, 850, 105
    panel_height = 360 / max(1, len(modes))
    doses = sorted({float(row["dose"]) for row in rows})
    x_min, x_max = min(doses), max(doses)
    if x_min == x_max:
        x_min, x_max = 0.0, 1.0
    x = lambda dose: left + (float(dose) - x_min) / (x_max - x_min) * (right - left)
    y = lambda value, low, high: high - float(value) * (high - low)
    colors = {
        "baseline": "#1565c0",
        "simclr": "#2e7d32",
        "cross-hospital": "#d84315",
        "cross-hospital-balanced": "#6a1b9a",
    }
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="450" y="34" text-anchor="middle" font-size="20" font-family="sans-serif" font-weight="bold">Donor-hospital share of context-response variance</text>',
        '<text x="450" y="58" text-anchor="middle" font-size="12" font-family="sans-serif">Validation split; repeated donor-patch draws; descriptive estimates</text>',
    ]
    for panel_index, mode in enumerate(modes):
        panel_top = top + panel_index * panel_height
        panel_bottom = panel_top + panel_height - 25
        panel_y = lambda value, panel_top=panel_top, panel_bottom=panel_bottom: y(
            value, panel_top, panel_bottom
        )
        lines.append(
            f'<text x="{left}" y="{panel_top - 12}" font-size="12" font-family="sans-serif" font-weight="bold">{mode} donors</text>'
        )
        for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
            lines.extend(
                [
                    f'<line x1="{left}" y1="{panel_y(tick):.2f}" x2="{right}" y2="{panel_y(tick):.2f}" stroke="#dddddd"/>',
                    f'<text x="{left - 10}" y="{panel_y(tick) + 4:.2f}" text-anchor="end" font-size="10" font-family="sans-serif">{tick:.2f}</text>',
                ]
            )
        lines.extend(
            [
                f'<line x1="{left}" y1="{panel_top}" x2="{left}" y2="{panel_bottom}" stroke="#333333"/>',
                f'<line x1="{left}" y1="{panel_bottom}" x2="{right}" y2="{panel_bottom}" stroke="#333333"/>',
            ]
        )
        for model in models:
            selected = sorted(
                (
                    row
                    for row in rows
                    if row["donor_mode"] == mode and row["model"] == model
                ),
                key=lambda row: float(row["dose"]),
            )
            coordinates = [
                (x(float(row["dose"])), panel_y(float(row["estimate"])))
                for row in selected
            ]
            if coordinates:
                points = " ".join(f"{px:.2f},{py:.2f}" for px, py in coordinates)
                lines.append(
                    f'<polyline points="{points}" fill="none" stroke="{colors[model]}" stroke-width="2.5"/>'
                )
            for row, (px, py) in zip(selected, coordinates, strict=True):
                if row["ci_lower"] is None or row["ci_upper"] is None:
                    continue
                low = panel_y(float(row["ci_lower"]))
                high = panel_y(float(row["ci_upper"]))
                lines.extend(
                    [
                        f'<line x1="{px:.2f}" y1="{low:.2f}" x2="{px:.2f}" y2="{high:.2f}" stroke="{colors[model]}" stroke-width="1"/>',
                        f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3.5" fill="{colors[model]}"/>',
                    ]
                )
        for dose in doses:
            lines.append(
                f'<text x="{x(dose):.2f}" y="{panel_bottom + 16}" text-anchor="middle" font-size="10" font-family="sans-serif">{dose:.2f}</text>'
            )
    legend_y = 500
    for index, model in enumerate(models):
        legend_x = 120 + index * (700 // max(1, len(models)))
        lines.extend(
            [
                f'<line x1="{legend_x}" y1="{legend_y}" x2="{legend_x + 22}" y2="{legend_y}" stroke="{colors[model]}" stroke-width="2.5"/>',
                f'<text x="{legend_x + 30}" y="{legend_y + 4}" font-size="11" font-family="sans-serif">{model}</text>',
            ]
        )
    lines.extend(
        [
            '<text x="450" y="555" text-anchor="middle" font-size="11" font-family="sans-serif">95% intervals resample source slides; they do not capture selection uncertainty from only three donor draws.</text>',
            "</svg>",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_donor_variability_decomposition(
    predictions_csv: Path,
    output_dir: Path,
    donor_modes: tuple[str, ...] = DONOR_MODES,
    bootstrap_replicates: int = 500,
    seed: int = 42,
    models: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    if not donor_modes or len(set(donor_modes)) != len(donor_modes):
        raise ValueError("Select one or more distinct donor modes.")
    if set(donor_modes) - set(DONOR_MODES):
        raise ValueError(f"Unsupported donor modes: {sorted(set(donor_modes) - set(DONOR_MODES))}.")
    if bootstrap_replicates < 1 or seed < 0:
        raise ValueError("Bootstrap replicates must be positive and seed non-negative.")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing output directory: {output_dir}")

    responses = _read_paired_responses(predictions_csv, donor_modes, models)
    selected_models = tuple(
        model for model in SUPPORTED_MODELS if any(response.model == model for response in responses)
    )
    patch_rows, hospital_rows = _per_patch_rows(responses)
    slide_keys = sorted(
        {(int(row["hospital_id"]), int(row["slide_id"])) for row in patch_rows}
    )
    slide_index = {key: index for index, key in enumerate(slide_keys)}
    _, bootstrap_weights = _slide_bootstrap_weights(
        np.arange(len(slide_keys), dtype=np.int64),
        bootstrap_replicates,
        seed,
    )
    summary_rows = _aggregate_rows(patch_rows, bootstrap_weights, slide_index)
    comparison_rows = _paired_comparison_rows(
        patch_rows,
        bootstrap_weights,
        slide_index,
    )

    if not patch_rows:
        raise ValueError("No paired donor responses were available for the requested modes.")
    output_dir.mkdir(parents=True)
    outputs = {
        "per_patch_components": "per_patch_variance_components.csv",
        "per_patch_hospital_responses": "per_patch_hospital_responses.csv",
        "summary": "variance_component_summary.csv",
        "paired_model_comparisons": "paired_model_comparisons.csv",
        "figure": "donor_variance_share.svg",
    }
    _write_csv(output_dir / outputs["per_patch_components"], PATCH_FIELDS, patch_rows)
    _write_csv(
        output_dir / outputs["per_patch_hospital_responses"],
        HOSPITAL_RESPONSE_FIELDS,
        hospital_rows,
    )
    _write_csv(output_dir / outputs["summary"], SUMMARY_FIELDS, summary_rows)
    _write_csv(
        output_dir / outputs["paired_model_comparisons"],
        COMPARISON_FIELDS,
        comparison_rows,
    )
    _write_share_svg(summary_rows, output_dir / outputs["figure"])

    draw_counts = sorted({int(row["donor_draws_per_hospital"]) for row in patch_rows})
    donor_hospital_counts = sorted(
        {int(row["donor_hospital_count"]) for row in patch_rows}
    )
    metadata = {
        "analysis": "descriptive donor-hospital versus donor-patch variability decomposition",
        "input_predictions_csv": str(predictions_csv),
        "models": list(selected_models),
        "model_contrasts": [
            _contrast_name(left, right) for left, right in _model_pairs(selected_models)
        ],
        "split": SPLIT,
        "source_hospitals": sorted({int(row["hospital_id"]) for row in patch_rows}),
        "donor_modes": list(donor_modes),
        "donor_hospitals": sorted(
            {
                response.donor_hospital
                for response in responses
            }
        ),
        "donor_draw_counts_per_hospital": draw_counts,
        "interpretation": "descriptive_only",
        "descriptive_reason": (
            "The alternate-fold artifact has only three donor-patch selections per "
            "hospital; results describe these selected hospitals, patches, and draws "
            "and do not support population-level donor-hospital or donor-patch claims."
        ),
        "response_measure": (
            "saved absolute probability change from each model's original-context "
            "prediction, averaged across donor-patch draws"
        ),
        "variance_decomposition": (
            "Balanced nested method-of-moments per source patch: donor-patch "
            "variance is the within-hospital mean square; raw donor-hospital "
            "variance is (between-hospital mean square - within-hospital mean "
            "square) / donor draws per hospital, truncated at zero for the "
            "nonnegative component and share."
        ),
        "share_estimand": (
            "For grouped and bootstrap summaries, mean donor-hospital variance "
            "divided by the sum of mean donor-hospital and donor-patch variance; "
            "the per-patch file reports each patch's corresponding ratio."
        ),
        "saved_change_validation_abs_tolerance": 1e-7,
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": seed,
        "bootstrap_interval": "percentile",
        "bootstrap_confidence_level": 0.95,
        "bootstrap_unit": "(held-out hospital_id, source slide_id) clusters",
        "bootstrap_resampling": (
            "The same source-slide resamples are used across models, donor modes, "
            "doses, components, and paired model contrasts."
        ),
        "uncertainty_scope": (
            "Intervals describe source-slide sampling conditional on the three "
            "selected donor-patch draws per hospital; they do not quantify uncertainty "
            "from selecting a new donor patch or a new donor hospital."
        ),
        "alignment_checks": [
            "original source sample IDs and slide/hospital/label metadata align across models",
            "donor source sample/slide identities align across models and remain fixed across doses",
            "every model/mode/hospital/draw/dose condition has complete source sample coverage",
            "donor hospital, draw, and dose grids are complete and aligned",
            "saved absolute probability changes agree with counterfactual and original probabilities",
        ],
        "training_or_model_inference": False,
        "outputs": outputs,
        "row_counts": {
            "per_patch_components": len(patch_rows),
            "per_patch_hospital_responses": len(hospital_rows),
            "summary": len(summary_rows),
            "paired_model_comparisons": len(comparison_rows),
        },
        "patch_count": len({row.sample_id for row in responses}),
        "slide_count": len(slide_keys),
        "donor_hospital_count": donor_hospital_counts,
        "split_roles": {SPLIT: "descriptive_only"},
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Decompose context-response variation across donor hospitals and donor-patch draws."
    )
    parser.add_argument("--predictions-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--donor-modes",
        nargs="+",
        choices=DONOR_MODES,
        default=list(DONOR_MODES),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=SUPPORTED_MODELS,
        help="Optional aligned model variants; defaults to all supported variants in the input.",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    metadata = run_donor_variability_decomposition(
        args.predictions_csv,
        args.output_dir,
        donor_modes=tuple(args.donor_modes),
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
        models=None if args.models is None else tuple(args.models),
    )
    print(f"Donor variability decomposition saved to {args.output_dir}")
    print(f"Interpretation: {metadata['interpretation']}")
    print(f"Donor-patch draws per hospital: {metadata['donor_draw_counts_per_hospital']}")


if __name__ == "__main__":
    main()
