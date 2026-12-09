from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from context_swap.dose_response import PREDICTION_FIELDS, _slide_bootstrap_weights

SUPPORTED_MODELS = (
    "baseline",
    "simclr",
    "cross-hospital",
    "cross-hospital-balanced",
)
SPLITS = ("validation", "test")
DONOR_MODES = ("random", "morphology-matched")
OUTPUT_PREFIX_FIELDS = (
    "split",
    "split_role",
    "donor_mode",
    "donor_hospital",
    "dose",
    "actual_context_fraction",
)
MODEL_OUTPUT_FIELDS = tuple(
    field
    for model in SUPPORTED_MODELS
    for field in (
        f"{model.replace('-', '_')}_mean_abs_probability_change",
        f"{model.replace('-', '_')}_ci_lower",
        f"{model.replace('-', '_')}_ci_upper",
    )
)
CONTRAST_OUTPUT_FIELDS = tuple(
    field
    for left, right in combinations(SUPPORTED_MODELS, 2)
    for field in (
        f"{right.replace('-', '_')}_minus_{left.replace('-', '_')}",
        f"{right.replace('-', '_')}_minus_{left.replace('-', '_')}_ci_lower",
        f"{right.replace('-', '_')}_minus_{left.replace('-', '_')}_ci_upper",
    )
)
OUTPUT_FIELDS = (
    *OUTPUT_PREFIX_FIELDS,
    *MODEL_OUTPUT_FIELDS,
    *CONTRAST_OUTPUT_FIELDS,
    "cross_minus_simclr",
    "difference_ci_lower",
    "difference_ci_upper",
    "valid_replicates",
    "patch_count",
    "slide_count",
    "donor_replicates",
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


@dataclass(frozen=True)
class _PairedShift:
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
    absolute_changes: dict[str, float]
    signed_changes: dict[str, float]
    transitions: dict[str, str]
    original_errors: dict[str, int]
    condition_errors: dict[str, int]


def _model_slug(model: str) -> str:
    return model.replace("-", "_")


def _model_pairs(models: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    return tuple(combinations(models, 2))


def _contrast_name(left: str, right: str) -> str:
    return f"{_model_slug(right)}_minus_{_model_slug(left)}"


def _select_models(
    available_models: set[str],
    requested_models: tuple[str, ...] | None = None,
) -> tuple[str, ...]:
    if requested_models is None:
        selected = tuple(model for model in SUPPORTED_MODELS if model in available_models)
    else:
        if not requested_models or len(set(requested_models)) != len(requested_models):
            raise ValueError("Select one or more distinct model variants.")
        unsupported = set(requested_models) - set(SUPPORTED_MODELS)
        if unsupported:
            raise ValueError(f"Unsupported model variants: {sorted(unsupported)}.")
        selected = requested_models
    if len(selected) < 2:
        raise ValueError("At least two aligned model variants are required.")
    missing = set(selected) - available_models
    if missing:
        raise ValueError(f"Predictions are missing model variants: {sorted(missing)}.")
    return selected


def _models_for_shifts(rows: list[_PairedShift]) -> tuple[str, ...]:
    if not rows:
        raise ValueError("No paired model predictions are available.")
    return tuple(rows[0].absolute_changes)


def _error_transition(original_error: int, condition_error: int) -> str:
    if original_error == 0 and condition_error == 1:
        return "correct_to_incorrect"
    if original_error == 1 and condition_error == 0:
        return "incorrect_to_correct"
    return "unchanged"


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
    mode = row["donor_mode"]
    dose = _read_float(row["dose"], "dose", line_number)
    fraction = _read_float(row["actual_context_fraction"], "actual_context_fraction", line_number)
    probability = _read_float(row["probability"], "probability", line_number)
    label = _read_integer(row["label"], "label", line_number)
    if not 0 <= dose <= 1 or not 0 <= fraction <= 1:
        raise ValueError(f"Dose and context fraction must be in [0, 1] on line {line_number}.")
    if not 0 <= probability <= 1 or label not in (0, 1):
        raise ValueError(f"Invalid label or probability on predictions.csv line {line_number}.")

    original = mode == "original"
    donor_hospital_text = row["donor_hospital"]
    donor_replicate_text = row["donor_replicate"]
    donor_sample_text = row["donor_sample_id"]
    donor_slide_text = row["donor_slide_id"]
    if original:
        if any((donor_hospital_text, donor_replicate_text, donor_sample_text, donor_slide_text)):
            raise ValueError(f"Original-context rows must not have donor metadata on line {line_number}.")
        donor_hospital = donor_replicate = donor_sample_id = donor_slide_id = None
    else:
        if not all((donor_hospital_text, donor_replicate_text, donor_sample_text, donor_slide_text)):
            raise ValueError(f"Counterfactual rows require donor metadata on line {line_number}.")
        donor_hospital = _read_integer(donor_hospital_text, "donor_hospital", line_number)
        donor_replicate = _read_integer(donor_replicate_text, "donor_replicate", line_number)
        donor_sample_id = _read_integer(donor_sample_text, "donor_sample_id", line_number)
        donor_slide_id = _read_integer(donor_slide_text, "donor_slide_id", line_number)
        if mode not in DONOR_MODES or donor_replicate < 0:
            raise ValueError(f"Unsupported donor condition on predictions.csv line {line_number}.")

    return _Prediction(
        model=model,
        split=split,
        donor_mode=mode,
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
    )


def _read_paired_shifts(
    predictions_csv: Path,
    split_names: tuple[str, ...],
    donor_modes: tuple[str, ...],
    models: tuple[str, ...] | None = None,
) -> list[_PairedShift]:
    if not predictions_csv.is_file():
        raise FileNotFoundError(f"Dose-response predictions do not exist: {predictions_csv}")
    with predictions_csv.open(newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames is None or not set(PREDICTION_FIELDS).issubset(reader.fieldnames):
            raise ValueError(f"{predictions_csv} is missing required dose-response columns.")
        originals: dict[tuple[str, str, int], _Prediction] = {}
        interventions: dict[
            tuple[str, str, str, int, int, float, int], _Prediction
        ] = {}
        for line_number, row in enumerate(reader, start=2):
            if row["model"] not in SUPPORTED_MODELS or row["split"] not in split_names:
                continue
            prediction = _parse_prediction(row, line_number)
            if prediction.donor_mode == "original":
                key = (prediction.model, prediction.split, prediction.sample_id)
                if key in originals:
                    raise ValueError(f"Duplicate original prediction on line {line_number}.")
                if prediction.dose != 0 or prediction.actual_context_fraction != 0:
                    raise ValueError(f"Original predictions must have zero dose on line {line_number}.")
                originals[key] = prediction
                continue
            if prediction.donor_mode not in donor_modes:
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
                raise ValueError(f"Duplicate counterfactual prediction on line {line_number}.")
            interventions[key] = prediction

    if not originals or not interventions:
        raise ValueError("No matching original and counterfactual predictions were found.")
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
    present_splits = {prediction.split for prediction in interventions.values()}
    if "validation" not in present_splits:
        raise ValueError("Validation predictions are required for the primary comparison.")
    missing_splits = set(split_names) - present_splits
    if missing_splits:
        raise ValueError(f"Requested splits have no counterfactual predictions: {sorted(missing_splits)}")
    present_conditions = {
        (prediction.split, prediction.donor_mode) for prediction in interventions.values()
    }
    missing_conditions = {
        (split, mode)
        for split in split_names
        for mode in donor_modes
        if (split, mode) not in present_conditions
    }
    if missing_conditions:
        raise ValueError(
            f"Requested split/donor-mode conditions are missing: {sorted(missing_conditions)}"
        )

    original_sample_ids_by_split: dict[str, set[int]] = {}
    for split in split_names:
        original_sample_sets = {
            model: {
                sample_id
                for (original_model, original_split, sample_id) in originals
                if original_model == model and original_split == split
            }
            for model in selected_models
        }
        if any(not sample_ids for sample_ids in original_sample_sets.values()):
            raise ValueError(f"Original predictions are missing for {split}.")
        reference_model = selected_models[0]
        reference_sample_ids = original_sample_sets[reference_model]
        if any(sample_ids != reference_sample_ids for sample_ids in original_sample_sets.values()):
            raise ValueError(f"Original sample IDs are not aligned between models for {split}.")
        original_sample_ids_by_split[split] = reference_sample_ids
        for sample_id in sorted(reference_sample_ids):
            reference = originals[(reference_model, split, sample_id)]
            for model in selected_models[1:]:
                candidate = originals[(model, split, sample_id)]
                if any(
                    getattr(reference, field) != getattr(candidate, field)
                    for field in ("slide_id", "hospital_id", "label")
                ):
                    raise ValueError(
                        f"Original split metadata is not aligned for {split} sample {sample_id}."
                    )

    paired: list[_PairedShift] = []
    donor_by_source: dict[tuple[str, str, int, int, int], tuple[int, int]] = {}
    source_samples_by_condition: dict[
        tuple[str, str, int, int, float], set[int]
    ] = defaultdict(set)
    fractions_by_dose: dict[tuple[str, str, float], set[float]] = defaultdict(set)
    seen_keys = {key[1:] for key in interventions}
    for paired_key in sorted(seen_keys):
        predictions = {
            model: interventions.get((model, *paired_key))
            for model in selected_models
        }
        if any(prediction is None for prediction in predictions.values()):
            raise ValueError(f"Unpaired model predictions for condition {paired_key}.")
        reference = predictions[selected_models[0]]
        if reference is None:
            raise ValueError(f"Unpaired model predictions for condition {paired_key}.")
        common_fields = (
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
        originals_for_sample: dict[str, _Prediction] = {}
        for model, prediction in predictions.items():
            if prediction is None:
                raise ValueError(f"Unpaired model predictions for condition {paired_key}.")
            for field in common_fields:
                left = getattr(reference, field)
                right = getattr(prediction, field)
                equal = (
                    math.isclose(left, right, rel_tol=0.0, abs_tol=1e-12)
                    if field in ("dose", "actual_context_fraction")
                    else left == right
                )
                if not equal:
                    raise ValueError(
                        f"Model predictions are not paired by {field} for condition {paired_key}."
                    )
            original = originals.get((model, prediction.split, prediction.sample_id))
            if original is None:
                raise ValueError(f"Missing original-context prediction for condition {paired_key}.")
            originals_for_sample[model] = original
            if (
                original.slide_id != reference.slide_id
                or original.hospital_id != reference.hospital_id
                or original.label != reference.label
            ):
                raise ValueError(f"Original and counterfactual sample metadata differ for {paired_key}.")
            if prediction.dose == 0 and not math.isclose(
                prediction.probability,
                original.probability,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    f"Zero-dose predictions must equal original predictions for {paired_key}."
                )
        if (
            reference.donor_hospital is None
            or reference.donor_replicate is None
            or reference.donor_sample_id is None
            or reference.donor_slide_id is None
        ):
            raise ValueError(f"Missing donor identity for condition {paired_key}.")
        source_draw_key = (
            reference.split,
            reference.donor_mode,
            reference.donor_hospital,
            reference.donor_replicate,
            reference.sample_id,
        )
        donor_identity = (reference.donor_sample_id, reference.donor_slide_id)
        previous_donor = donor_by_source.setdefault(source_draw_key, donor_identity)
        if previous_donor != donor_identity:
            raise ValueError(f"Donor selection changed across doses for source {source_draw_key}.")
        source_samples_by_condition[
            (
                reference.split,
                reference.donor_mode,
                reference.donor_hospital,
                reference.donor_replicate,
                reference.dose,
            )
        ].add(reference.sample_id)
        fractions_by_dose[
            (reference.split, reference.donor_mode, reference.dose)
        ].add(reference.actual_context_fraction)
        paired.append(
            _PairedShift(
                split=reference.split,
                donor_mode=reference.donor_mode,
                donor_hospital=int(reference.donor_hospital),
                donor_replicate=int(reference.donor_replicate),
                dose=reference.dose,
                actual_context_fraction=reference.actual_context_fraction,
                sample_id=reference.sample_id,
                slide_id=reference.slide_id,
                hospital_id=reference.hospital_id,
                label=reference.label,
                absolute_changes={
                    model: abs(prediction.probability - originals_for_sample[model].probability)
                    for model, prediction in predictions.items()
                    if prediction is not None
                },
                signed_changes={
                    model: prediction.probability - originals_for_sample[model].probability
                    for model, prediction in predictions.items()
                    if prediction is not None
                },
                transitions={
                    model: _error_transition(
                        int((originals_for_sample[model].probability >= 0.5) != bool(reference.label)),
                        int((prediction.probability >= 0.5) != bool(reference.label)),
                    )
                    for model, prediction in predictions.items()
                    if prediction is not None
                },
                original_errors={
                    model: int(
                        (originals_for_sample[model].probability >= 0.5)
                        != bool(reference.label)
                    )
                    for model in selected_models
                },
                condition_errors={
                    model: int(
                        (prediction.probability >= 0.5) != bool(reference.label)
                    )
                    for model, prediction in predictions.items()
                    if prediction is not None
                },
            )
        )

    condition_doses: dict[tuple[str, str, int, int], set[float]] = defaultdict(set)
    sample_sets_by_split_mode: dict[tuple[str, str], list[set[int]]] = defaultdict(list)
    condition_grids: dict[tuple[str, str], set[tuple[int, int, float]]] = defaultdict(set)
    for (split, mode, donor_hospital, replicate, dose), samples in source_samples_by_condition.items():
        condition_doses[(split, mode, donor_hospital, replicate)].add(dose)
        sample_sets_by_split_mode[(split, mode)].append(samples)
        condition_grids[(split, mode)].add((donor_hospital, replicate, dose))
    missing_zero = [condition for condition, doses in condition_doses.items() if 0.0 not in doses]
    if missing_zero:
        raise ValueError(f"Each donor condition must include the zero-dose reference: {missing_zero[:3]}")
    incomplete_samples = [
        (condition, sorted(original_sample_ids_by_split[condition[0]] - samples))
        for condition, samples in source_samples_by_condition.items()
        if samples != original_sample_ids_by_split[condition[0]]
    ]
    if incomplete_samples:
        raise ValueError(
            "Each requested donor/dose condition must include every original source sample: "
            f"{incomplete_samples[:3]}."
        )
    unaligned_samples = [
        key
        for key, sample_sets in sample_sets_by_split_mode.items()
        if any(samples != sample_sets[0] for samples in sample_sets[1:])
    ]
    if unaligned_samples:
        raise ValueError(
            "Source sample IDs must be identical across donor hospitals, draws, and doses: "
            f"{unaligned_samples}."
        )
    expected_grids = [
        condition_grids[(split, mode)]
        for split in split_names
        for mode in donor_modes
    ]
    if any(grid != expected_grids[0] for grid in expected_grids[1:]):
        raise ValueError(
            "Donor hospital, replicate, and dose conditions must match across requested "
            "splits and donor modes."
        )
    inconsistent_fractions = {
        key: sorted(values)
        for key, values in fractions_by_dose.items()
        if len(values) != 1
    }
    if inconsistent_fractions:
        raise ValueError(
            "Actual context fractions must be consistent within each split, donor mode, "
            f"and dose: {inconsistent_fractions}."
        )

    return paired


def _bootstrap_means(
    rows: list[_PairedShift],
    slide_index: dict[tuple[int, int], int],
    slide_weights: np.ndarray,
) -> tuple[
    dict[str, float],
    dict[str, dict[str, float | None]],
    int,
]:
    indices = np.asarray(
        [slide_index[(row.hospital_id, row.slide_id)] for row in rows],
        dtype=np.int64,
    )
    models = _models_for_shifts(rows)
    model_values = {
        model: np.asarray(
            [row.absolute_changes[model] for row in rows],
            dtype=np.float64,
        )
        for model in models
    }
    pairs = _model_pairs(models)
    contrast_values = {
        _contrast_name(left, right): model_values[right] - model_values[left]
        for left, right in pairs
    }
    distributions: dict[str, list[float]] = {
        **{model: [] for model in models},
        **{contrast: [] for contrast in contrast_values},
    }
    for replicate in slide_weights:
        weights = replicate[indices]
        total = int(weights.sum())
        if total == 0:
            continue
        for model, values in model_values.items():
            distributions[model].append(float(np.average(values, weights=weights)))
        for contrast, values in contrast_values.items():
            distributions[contrast].append(float(np.average(values, weights=weights)))

    intervals: dict[str, dict[str, float | None]] = {}
    for metric, values in distributions.items():
        if values:
            lower, upper = np.quantile(values, [0.025, 0.975])
            intervals[metric] = {"lower": float(lower), "upper": float(upper)}
        else:
            intervals[metric] = {"lower": None, "upper": None}
    point_estimates = {
        model: float(values.mean()) for model, values in model_values.items()
    }
    point_estimates.update(
        {
            contrast: float(values.mean())
            for contrast, values in contrast_values.items()
        }
    )
    legacy_contrast = "cross_hospital_minus_simclr"
    if legacy_contrast in point_estimates:
        point_estimates["difference"] = point_estimates[legacy_contrast]
        intervals["difference"] = intervals[legacy_contrast]
    valid_replicates = len(distributions[next(iter(contrast_values))])
    if valid_replicates == 0:
        raise ValueError("No valid slide-bootstrap replicates were available for a condition.")
    return point_estimates, intervals, valid_replicates


def _write_svg(
    rows: list[dict[str, Any]],
    path: Path,
    contrast_column: str,
    contrast_label: str,
) -> None:
    plot_rows = [
        row
        for row in rows
        if row["split"] == "validation" and row["donor_hospital"] == "all"
    ]
    modes = sorted({str(row["donor_mode"]) for row in plot_rows})
    if not plot_rows:
        raise ValueError("No pooled validation rows are available for the comparison figure.")
    colors = {"random": "#1565c0", "morphology-matched": "#d84315"}
    width, height = 900, 590
    left, right, top, bottom = 100, 860, 110, 475
    values = [
        bound
        for row in plot_rows
        for bound in (row["difference_ci_lower"], row["difference_ci_upper"])
        if bound is not None
    ]
    extent = max(max(abs(float(value)) for value in values), 0.02)
    y_min, y_max = -extent * 1.15, extent * 1.15
    dose_values = sorted({float(row["dose"]) for row in plot_rows})
    x_min, x_max = min(dose_values), max(dose_values)
    if x_min == x_max:
        x_min, x_max = 0.0, 1.0
    x = lambda dose: left + (float(dose) - x_min) / (x_max - x_min) * (right - left)
    y = lambda value: bottom - (float(value) - y_min) / (y_max - y_min) * (bottom - top)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="450" y="34" text-anchor="middle" font-size="21" font-family="sans-serif" font-weight="bold">Paired context-sensitivity contrast</text>',
        f'<text x="450" y="58" text-anchor="middle" font-size="13" font-family="sans-serif">Validation primary: {contrast_label.replace("_", " ")} mean absolute probability shift</text>',
    ]
    for tick in np.linspace(y_min, y_max, 5):
        lines.extend(
            [
                f'<line x1="{left}" y1="{y(tick):.2f}" x2="{right}" y2="{y(tick):.2f}" stroke="#dddddd"/>',
                f'<text x="{left - 12}" y="{y(tick) + 4:.2f}" text-anchor="end" font-size="11" font-family="sans-serif">{tick:.3f}</text>',
            ]
        )
    lines.extend(
        [
            f'<line x1="{left}" y1="{y(0):.2f}" x2="{right}" y2="{y(0):.2f}" stroke="#555555" stroke-dasharray="5,4"/>',
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#333333"/>',
            f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#333333"/>',
            '<text x="480" y="525" text-anchor="middle" font-size="13" font-family="sans-serif">Requested context replacement dose</text>',
            f'<text x="24" y="290" text-anchor="middle" font-size="13" font-family="sans-serif" transform="rotate(-90 24 290)">{contrast_label.replace("_", " ")} shift</text>',
        ]
    )
    for tick in np.linspace(x_min, x_max, min(5, max(2, len(dose_values)))):
        lines.append(
            f'<text x="{x(tick):.2f}" y="{bottom + 20}" text-anchor="middle" font-size="11" font-family="sans-serif">{tick:.2f}</text>'
        )
    for mode_index, mode in enumerate(modes):
        color = colors.get(mode, ("#2e7d32", "#6a1b9a", "#00838f")[mode_index % 3])
        selected = sorted(
            (row for row in plot_rows if row["donor_mode"] == mode),
            key=lambda row: float(row["dose"]),
        )
        coordinates = [
            (
                x(float(row["dose"])),
                y(float(row[contrast_column])),
                y(float(row[f"{contrast_column}_ci_lower"] if contrast_column != "cross_minus_simclr" else row["difference_ci_lower"])),
                y(float(row[f"{contrast_column}_ci_upper"] if contrast_column != "cross_minus_simclr" else row["difference_ci_upper"])),
            )
            for row in selected
        ]
        lines.append(
            f'<polyline points="{" ".join(f"{px:.2f},{py:.2f}" for px, py, _, _ in coordinates)}" fill="none" stroke="{color}" stroke-width="2.5"/>'
        )
        for px, py, low, high in coordinates:
            lines.extend(
                [
                    f'<line x1="{px:.2f}" y1="{low:.2f}" x2="{px:.2f}" y2="{high:.2f}" stroke="{color}" stroke-width="1.5"/>',
                    f'<circle cx="{px:.2f}" cy="{py:.2f}" r="4" fill="{color}"/>',
                ]
            )
        legend_y = top + 18 * mode_index
        lines.extend(
            [
                f'<line x1="{right - 150}" y1="{legend_y}" x2="{right - 130}" y2="{legend_y}" stroke="{color}" stroke-width="2.5"/>',
                f'<text x="{right - 124}" y="{legend_y + 4}" font-size="11" font-family="sans-serif">{mode}</text>',
            ]
        )
    lines.append(
        '<text x="480" y="560" text-anchor="middle" font-size="11" font-family="sans-serif">Negative values indicate smaller prediction shifts for the right-hand model; bars are 95% paired slide-bootstrap intervals.</text>'
    )
    lines.append("</svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_dose_response_comparison(
    predictions_csv: Path,
    output_dir: Path,
    split_names: tuple[str, ...] = ("validation", "test"),
    donor_modes: tuple[str, ...] = DONOR_MODES,
    bootstrap_replicates: int = 500,
    seed: int = 42,
    models: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    if not split_names or len(set(split_names)) != len(split_names):
        raise ValueError("Select one or more distinct evaluation splits.")
    if set(split_names) - set(SPLITS) or "validation" not in split_names:
        raise ValueError("The primary comparison requires validation; only validation and test are supported.")
    if not donor_modes or len(set(donor_modes)) != len(donor_modes):
        raise ValueError("Select one or more distinct donor modes.")
    if set(donor_modes) - set(DONOR_MODES):
        raise ValueError(f"Unsupported donor modes: {sorted(set(donor_modes) - set(DONOR_MODES))}.")
    if bootstrap_replicates < 1 or seed < 0:
        raise ValueError("Bootstrap replicates must be positive and seed non-negative.")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing output directory: {output_dir}")

    paired = _read_paired_shifts(predictions_csv, split_names, donor_modes, models)
    selected_models = _models_for_shifts(paired)
    model_pairs = _model_pairs(selected_models)
    output_dir.mkdir(parents=True)
    metric_rows: list[dict[str, Any]] = []
    bootstrap_by_split: dict[str, tuple[dict[tuple[int, int], int], np.ndarray]] = {}
    for split_name in split_names:
        split_rows = [row for row in paired if row.split == split_name]
        slide_keys = sorted({(row.hospital_id, row.slide_id) for row in split_rows})
        slide_index = {key: index for index, key in enumerate(slide_keys)}
        _, slide_weights = _slide_bootstrap_weights(
            np.arange(len(slide_keys), dtype=np.int64),
            bootstrap_replicates,
            seed + (0 if split_name == "validation" else 1_000_003),
        )
        bootstrap_by_split[split_name] = (slide_index, slide_weights)
        grouped: dict[tuple[str, str, str, float], list[_PairedShift]] = defaultdict(list)
        for row in split_rows:
            grouped[(row.donor_mode, str(row.donor_hospital), row.split, row.dose)].append(row)
            grouped[(row.donor_mode, "all", row.split, row.dose)].append(row)

        for (mode, donor_hospital, _, dose), rows in sorted(grouped.items()):
            point, intervals, valid_replicates = _bootstrap_means(
                rows,
                slide_index,
                slide_weights,
            )
            metric_row: dict[str, Any] = {
                "split": split_name,
                "split_role": "primary" if split_name == "validation" else "descriptive_only",
                "donor_mode": mode,
                "donor_hospital": donor_hospital,
                "dose": dose,
                "actual_context_fraction": rows[0].actual_context_fraction,
                "valid_replicates": valid_replicates,
                "patch_count": len({row.sample_id for row in rows}),
                "slide_count": len({(row.hospital_id, row.slide_id) for row in rows}),
                "donor_replicates": len({row.donor_replicate for row in rows}),
            }
            for model in selected_models:
                slug = _model_slug(model)
                metric_row[f"{slug}_mean_abs_probability_change"] = point[model]
                metric_row[f"{slug}_ci_lower"] = intervals[model]["lower"]
                metric_row[f"{slug}_ci_upper"] = intervals[model]["upper"]
            for left, right in model_pairs:
                contrast = _contrast_name(left, right)
                metric_row[contrast] = point[contrast]
                metric_row[f"{contrast}_ci_lower"] = intervals[contrast]["lower"]
                metric_row[f"{contrast}_ci_upper"] = intervals[contrast]["upper"]
            if "cross_hospital_minus_simclr" in point:
                metric_row["cross_minus_simclr"] = point["cross_hospital_minus_simclr"]
                metric_row["difference_ci_lower"] = intervals[
                    "cross_hospital_minus_simclr"
                ]["lower"]
                metric_row["difference_ci_upper"] = intervals[
                    "cross_hospital_minus_simclr"
                ]["upper"]
            metric_rows.append(metric_row)

    with (output_dir / "paired_dose_response.csv").open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(metric_rows)
    figure_path = output_dir / "paired_dose_response.svg"
    plotted_pair = (
        ("simclr", "cross-hospital")
        if ("simclr", "cross-hospital") in model_pairs
        else model_pairs[0]
    )
    plotted_contrast = _contrast_name(*plotted_pair)
    plotted_column = (
        "cross_minus_simclr"
        if plotted_pair == ("simclr", "cross-hospital")
        else plotted_contrast
    )
    _write_svg(metric_rows, figure_path, plotted_column, plotted_contrast)
    metadata = {
        "analysis": "paired multi-model context dose-response comparison",
        "input_predictions_csv": str(predictions_csv),
        "models": list(selected_models),
        "contrasts": [_contrast_name(left, right) for left, right in model_pairs],
        "primary_split": "validation",
        "test_interpretation": "descriptive_only",
        "donor_modes": list(donor_modes),
        "estimand": (
            "mean absolute per-patch probability change from original context; "
            "paired contrasts are the right-hand model minus the left-hand model"
        ),
        "interpretation": (
            "Negative contrasts indicate smaller context-induced prediction shifts "
            "for the right-hand model in each named contrast."
        ),
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": seed,
        "bootstrap_interval": "percentile",
        "bootstrap_confidence_level": 0.95,
        "bootstrap_unit": "(held-out hospital_id, slide_id) clusters",
        "bootstrap_resampling": (
            "The same slide resamples are used across models, donor hospitals, "
            "donor modes, doses, and the paired contrast within each split."
        ),
        "alignment_checks": [
            "original model sample IDs and slide/hospital/label metadata",
            "counterfactual model sample IDs and donor identities",
            "complete source sample coverage for every donor/dose condition",
            "consistent donor/replicate/dose grid across requested splits and modes",
            "consistent actual context fraction within each dose",
        ],
        "uncertainty_scope": (
            "Within-split slide-sampling uncertainty, conditional on the selected "
            "patches and donor draws; not training-seed or hospital-population uncertainty."
        ),
        "training_or_model_inference": False,
        "outputs": {
            "metrics": "paired_dose_response.csv",
            "figure": "paired_dose_response.svg",
        },
        "row_counts": {
            split_name: sum(row["split"] == split_name for row in metric_rows)
            for split_name in split_names
        },
        "split_roles": {
            split_name: "primary" if split_name == "validation" else "descriptive_only"
            for split_name in split_names
        },
        "slide_counts": {
            split_name: len(
                {
                    (row.hospital_id, row.slide_id)
                    for row in paired
                    if row.split == split_name
                }
            )
            for split_name in split_names
        },
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare paired SimCLR and cross-hospital dose-response predictions."
    )
    parser.add_argument("--predictions-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=SPLITS,
        default=["validation", "test"],
        help="Validation is primary; test estimates are descriptive only.",
    )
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
    metadata = run_dose_response_comparison(
        args.predictions_csv,
        args.output_dir,
        split_names=tuple(args.splits),
        donor_modes=tuple(args.donor_modes),
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
        models=None if args.models is None else tuple(args.models),
    )
    print(f"Paired dose-response comparison saved to {args.output_dir}")
    print(f"Primary split: {metadata['primary_split']}")
    print(f"Donor modes: {', '.join(metadata['donor_modes'])}")


if __name__ == "__main__":
    main()
