from __future__ import annotations

import argparse
import csv
import html
import itertools
import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from context_swap.fold_comparison import (
    PRIMARY_INTERACTION_CONDITIONS,
    PRIMARY_INTERACTION_FORMULA,
    _primary_interaction_value,
    _read_fold,
)
from context_swap.summarize import _assert_aligned, _read_predictions

CONTEXT_RESPONSE_MODELS = (
    "simclr-frozen",
    "simclr-hospital-projected",
    "cross-hospital-frozen",
    "cross-hospital-hospital-projected",
)
DOSE_RESPONSE_FIELDS = (
    "model",
    "split",
    "donor_mode",
    "donor_hospital",
    "donor_replicate",
    "dose",
    "actual_context_fraction",
    "sample_id",
    "slide_id",
    "hospital_id",
    "label",
    "probability",
    "abs_probability_change",
)
PAIRED_PREDICTION_FIELDS = (
    "model",
    "split",
    "donor_mode",
    "donor_hospital",
    "donor_replicate",
    "dose",
    "actual_context_fraction",
    "sample_id",
    "slide_id",
    "label",
    "original_probability",
    "perturbed_probability",
    "signed_probability_change",
    "absolute_probability_change",
    "original_error",
    "perturbed_error",
    "error_change",
)
SLIDE_RESPONSE_FIELDS = (
    "model",
    "split",
    "donor_mode",
    "donor_hospital",
    "donor_replicate",
    "dose",
    "actual_context_fraction",
    "slide_id",
    "source_sample_count",
    "source_negative_count",
    "source_positive_count",
    "mean_signed_probability_change",
    "mean_absolute_probability_change",
    "original_error_rate",
    "perturbed_error_rate",
    "mean_paired_error_change",
    "newly_incorrect_count",
    "corrected_count",
    "unchanged_error_status_count",
    "net_error_count_change",
)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _iter_dose_response_rows(path: Path) -> Iterator[tuple[int, dict[str, str]]]:
    with path.open(newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"Dose-response predictions have no header: {path}")
        missing_fields = sorted(set(DOSE_RESPONSE_FIELDS) - set(reader.fieldnames))
        if missing_fields:
            raise ValueError(
                f"Dose-response predictions are missing columns: {', '.join(missing_fields)}"
            )
        for line_number, row in enumerate(reader, start=2):
            split = row.get("split")
            if split not in {"validation", "test"}:
                raise ValueError(
                    f"Invalid split in dose-response row {line_number}: {split!r}."
                )
            if split == "validation":
                yield line_number, row


def _finite_float(value: str | None, field: str, line_number: int) -> float:
    if value is None:
        raise ValueError(f"Missing {field} in dose-response row {line_number}.")
    try:
        parsed = float(value)
    except ValueError as error:
        raise ValueError(
            f"Invalid {field} in dose-response row {line_number}: {value!r}."
        ) from error
    if not math.isfinite(parsed):
        raise ValueError(f"Non-finite {field} in dose-response row {line_number}.")
    return parsed


def _integer(value: str | None, field: str, line_number: int) -> int:
    if value is None:
        raise ValueError(f"Missing {field} in dose-response row {line_number}.")
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(
            f"Invalid {field} in dose-response row {line_number}: {value!r}."
        ) from error


def _parse_dose_response_row(row: dict[str, str], line_number: int) -> dict[str, Any]:
    model = row.get("model")
    donor_mode = row.get("donor_mode")
    if not model or not donor_mode:
        raise ValueError(f"Missing model or donor_mode in dose-response row {line_number}.")
    values: dict[str, Any] = {
        "model": model,
        "split": "validation",
        "donor_mode": donor_mode,
        "dose": _finite_float(row.get("dose"), "dose", line_number),
        "actual_context_fraction": _finite_float(
            row.get("actual_context_fraction"), "actual_context_fraction", line_number
        ),
        "sample_id": _integer(row.get("sample_id"), "sample_id", line_number),
        "slide_id": _integer(row.get("slide_id"), "slide_id", line_number),
        "hospital_id": _integer(row.get("hospital_id"), "hospital_id", line_number),
        "label": _integer(row.get("label"), "label", line_number),
        "probability": _finite_float(row.get("probability"), "probability", line_number),
        "abs_probability_change": _finite_float(
            row.get("abs_probability_change"), "abs_probability_change", line_number
        ),
    }
    if values["label"] not in (0, 1):
        raise ValueError(f"Non-binary label in dose-response row {line_number}.")
    if not 0 <= values["probability"] <= 1:
        raise ValueError(f"Probability outside [0, 1] in dose-response row {line_number}.")
    if not 0 <= values["abs_probability_change"] <= 1:
        raise ValueError(
            f"Absolute probability change outside [0, 1] in dose-response row {line_number}."
        )
    if not 0 <= values["dose"] <= 1 or not 0 <= values["actual_context_fraction"] <= 1:
        raise ValueError(f"Invalid dose or realized context fraction in row {line_number}.")
    if donor_mode == "original":
        if values["dose"] != 0 or values["actual_context_fraction"] != 0:
            raise ValueError(f"Original context row has non-zero dose in row {line_number}.")
        if row.get("donor_hospital") or row.get("donor_replicate"):
            raise ValueError(f"Original context row has donor metadata in row {line_number}.")
        values["donor_hospital"] = None
        values["donor_replicate"] = None
    else:
        values["donor_hospital"] = _integer(
            row.get("donor_hospital"), "donor_hospital", line_number
        )
        values["donor_replicate"] = _integer(
            row.get("donor_replicate"), "donor_replicate", line_number
        )
    return values


def _read_dose_response_metadata(
    dose_response_dir: Path,
    training_seed: int,
) -> dict[str, Any]:
    path = dose_response_dir / "run_metadata.json"
    if not path.is_file():
        raise ValueError(f"Missing dose-response metadata: {path}")
    metadata = json.loads(path.read_text())
    if not isinstance(metadata, dict):
        raise TypeError("Dose-response metadata must contain a JSON object.")
    if metadata.get("training_seed") != training_seed:
        raise ValueError(
            "Dose-response training seed does not match the primary prediction run."
        )
    evaluated_splits = metadata.get("evaluated_splits")
    if not isinstance(evaluated_splits, list):
        raise TypeError("Dose-response metadata has invalid evaluated splits.")
    if "validation" not in evaluated_splits:
        raise ValueError("Dose-response metadata does not include validation evaluation.")
    models = metadata.get("models")
    if not isinstance(models, list):
        raise TypeError("Dose-response metadata models must be a list.")
    model_names = [model.get("variant") for model in models if isinstance(model, dict)]
    if len(model_names) != len(models) or not all(
        isinstance(model, str) and model for model in model_names
    ):
        raise ValueError("Dose-response metadata contains invalid model entries.")
    doses = metadata.get("doses")
    if not isinstance(doses, list):
        raise TypeError("Dose-response metadata doses must be a list.")
    if not doses:
        raise ValueError("Dose-response metadata has no dose grid.")
    dose_fractions: dict[float, float] = {}
    for item in doses:
        if not isinstance(item, dict):
            raise TypeError("Dose-response metadata dose entries must be objects.")
        requested = item.get("requested")
        realized = item.get("realized_context_fraction")
        if not isinstance(requested, (float, int)) or not isinstance(realized, (float, int)):
            raise TypeError("Dose-response metadata contains invalid dose fractions.")
        dose_fractions[float(requested)] = float(realized)
    modes = metadata.get("donor_modes")
    hospitals = metadata.get("donor_hospitals")
    replicates = metadata.get("donor_replicates")
    if not isinstance(modes, list):
        raise TypeError("Dose-response metadata donor modes must be a list.")
    if not modes or not all(
        isinstance(mode, str) and mode for mode in modes
    ):
        raise ValueError("Dose-response metadata has invalid donor modes.")
    if not isinstance(hospitals, list):
        raise TypeError("Dose-response metadata donor hospitals must be a list.")
    if not hospitals or not all(
        isinstance(hospital, int) for hospital in hospitals
    ):
        raise ValueError("Dose-response metadata has invalid donor hospitals.")
    if not isinstance(replicates, int):
        raise TypeError("Dose-response metadata donor replicate count must be an integer.")
    if replicates < 1:
        raise ValueError("Dose-response metadata has an invalid donor replicate count.")
    return {
        "models": sorted(model_names),
        "doses": dose_fractions,
        "donor_modes": sorted(modes),
        "donor_hospitals": sorted(hospitals),
        "donor_replicates": replicates,
    }


def _read_original_context_predictions(
    path: Path,
    validation_reference: dict[str, np.ndarray],
) -> dict[tuple[str, int], dict[str, Any]]:
    validation_samples = {
        int(sample_id): (int(slide_id), int(hospital_id), int(label))
        for sample_id, slide_id, hospital_id, label in zip(
            validation_reference["sample_ids"],
            validation_reference["slide_ids"],
            validation_reference["hospital_ids"],
            validation_reference["labels"],
            strict=True,
        )
    }
    originals: dict[tuple[str, int], dict[str, Any]] = {}
    for line_number, row in _iter_dose_response_rows(path):
        if row.get("donor_mode") != "original":
            continue
        parsed = _parse_dose_response_row(row, line_number)
        sample_id = parsed["sample_id"]
        if sample_id not in validation_samples:
            raise ValueError(
                f"Dose-response sample {sample_id} is not in the primary validation predictions."
            )
        expected_metadata = validation_samples[sample_id]
        actual_metadata = (
            parsed["slide_id"],
            parsed["hospital_id"],
            parsed["label"],
        )
        if actual_metadata != expected_metadata:
            raise ValueError(
                f"Unaligned validation metadata for dose-response sample {sample_id}."
            )
        key = (parsed["model"], sample_id)
        if key in originals:
            raise ValueError(
                f"Duplicate original dose-response prediction for "
                f"model {parsed['model']} sample {sample_id}."
            )
        originals[key] = parsed
    if not originals:
        raise ValueError("Dose-response predictions contain no original validation rows.")

    models = sorted({model for model, _ in originals})
    reference_model = models[0]
    reference_ids = {
        sample_id for model, sample_id in originals if model == reference_model
    }
    reference_metadata = {
        sample_id: (
            originals[(reference_model, sample_id)]["slide_id"],
            originals[(reference_model, sample_id)]["hospital_id"],
            originals[(reference_model, sample_id)]["label"],
        )
        for sample_id in reference_ids
    }
    for model in models[1:]:
        model_ids = {sample_id for model_name, sample_id in originals if model_name == model}
        if model_ids != reference_ids:
            raise ValueError(
                f"Unaligned original validation sample IDs for dose-response model {model}."
            )
        for sample_id in sorted(reference_ids):
            current = originals[(model, sample_id)]
            current_metadata = (
                current["slide_id"],
                current["hospital_id"],
                current["label"],
            )
            if current_metadata != reference_metadata[sample_id]:
                raise ValueError(
                    f"Unaligned original validation metadata for model {model}, "
                    f"sample {sample_id}."
                )
    return originals


def _paired_context_prediction(
    row: dict[str, Any],
    original: dict[str, Any],
    line_number: int,
) -> dict[str, Any]:
    for field in ("slide_id", "hospital_id", "label"):
        if row[field] != original[field]:
            raise ValueError(
                f"Unaligned {field} in dose-response row {line_number} for "
                f"model {row['model']} sample {row['sample_id']}."
            )
    signed_change = float(row["probability"] - original["probability"])
    absolute_change = abs(signed_change)
    if not np.isclose(
        absolute_change,
        row["abs_probability_change"],
        rtol=1e-6,
        atol=1e-7,
    ):
        raise ValueError(
            f"Unaligned probability change in dose-response row {line_number} for "
            f"model {row['model']} sample {row['sample_id']}."
        )
    original_error = int((original["probability"] >= 0.5) != bool(row["label"]))
    perturbed_error = int((row["probability"] >= 0.5) != bool(row["label"]))
    return {
        **row,
        "original_probability": float(original["probability"]),
        "perturbed_probability": float(row["probability"]),
        "signed_probability_change": signed_change,
        "absolute_probability_change": absolute_change,
        "original_error": original_error,
        "perturbed_error": perturbed_error,
        "error_change": perturbed_error - original_error,
    }


def _context_response_slide_rows(
    path: Path,
    originals: dict[tuple[str, int], dict[str, Any]],
    validation_hospital: int,
    expected: dict[str, Any],
) -> tuple[list[dict[str, Any]], int]:
    aggregates: dict[tuple[str, str, int, int, float, int], dict[str, Any]] = {}
    seen_pairs: set[tuple[str, str, int, int, float, int]] = set()
    models: set[str] = set()
    doses: set[float] = set()
    condition_counts: dict[tuple[str, str, int, int, float], int] = {}
    paired_count = 0
    for line_number, row in _iter_dose_response_rows(path):
        if row.get("donor_mode") == "original":
            continue
        parsed = _parse_dose_response_row(row, line_number)
        if parsed["hospital_id"] != validation_hospital:
            raise ValueError(
                f"Dose-response row {line_number} is not from validation hospital "
                f"{validation_hospital}."
            )
        if parsed["model"] not in expected["models"]:
            raise ValueError(f"Unexpected dose-response model {parsed['model']!r}.")
        if parsed["donor_mode"] not in expected["donor_modes"]:
            raise ValueError(f"Unexpected donor mode {parsed['donor_mode']!r}.")
        if parsed["donor_hospital"] not in expected["donor_hospitals"]:
            raise ValueError(f"Unexpected donor hospital {parsed['donor_hospital']!r}.")
        if parsed["donor_replicate"] not in range(expected["donor_replicates"]):
            raise ValueError(f"Unexpected donor replicate {parsed['donor_replicate']!r}.")
        expected_fraction = expected["doses"].get(parsed["dose"])
        if expected_fraction is None or not np.isclose(
            expected_fraction,
            parsed["actual_context_fraction"],
            rtol=0,
            atol=1e-12,
        ):
            raise ValueError(
                f"Unexpected dose or realized context fraction in row {line_number}."
            )
        original = originals.get((parsed["model"], parsed["sample_id"]))
        if original is None:
            raise ValueError(
                f"Missing aligned original for model {parsed['model']} "
                f"sample {parsed['sample_id']}."
            )
        paired = _paired_context_prediction(parsed, original, line_number)
        key = (
            parsed["model"],
            parsed["donor_mode"],
            parsed["donor_hospital"],
            parsed["donor_replicate"],
            parsed["dose"],
            parsed["sample_id"],
        )
        if key in seen_pairs:
            raise ValueError(f"Duplicate paired dose-response prediction in row {line_number}.")
        seen_pairs.add(key)
        condition_key = key[:5]
        condition_counts[condition_key] = condition_counts.get(condition_key, 0) + 1
        group_key = (*key[:5], parsed["slide_id"])
        aggregate = aggregates.setdefault(
            group_key,
            {
                "model": parsed["model"],
                "split": "validation",
                "donor_mode": parsed["donor_mode"],
                "donor_hospital": parsed["donor_hospital"],
                "donor_replicate": parsed["donor_replicate"],
                "dose": parsed["dose"],
                "actual_context_fraction": parsed["actual_context_fraction"],
                "slide_id": parsed["slide_id"],
                "source_sample_count": 0,
                "source_negative_count": 0,
                "source_positive_count": 0,
                "sum_signed_probability_change": 0.0,
                "sum_absolute_probability_change": 0.0,
                "original_error_count": 0,
                "perturbed_error_count": 0,
                "newly_incorrect_count": 0,
                "corrected_count": 0,
                "unchanged_error_status_count": 0,
                "net_error_count_change": 0,
            },
        )
        if aggregate["actual_context_fraction"] != parsed["actual_context_fraction"]:
            raise ValueError(
                f"Inconsistent realized context fraction for dose-response group {group_key}."
            )
        aggregate["source_sample_count"] += 1
        aggregate["source_positive_count"] += int(parsed["label"] == 1)
        aggregate["source_negative_count"] += int(parsed["label"] == 0)
        aggregate["sum_signed_probability_change"] += paired["signed_probability_change"]
        aggregate["sum_absolute_probability_change"] += paired["absolute_probability_change"]
        aggregate["original_error_count"] += paired["original_error"]
        aggregate["perturbed_error_count"] += paired["perturbed_error"]
        aggregate["newly_incorrect_count"] += int(paired["error_change"] == 1)
        aggregate["corrected_count"] += int(paired["error_change"] == -1)
        aggregate["unchanged_error_status_count"] += int(paired["error_change"] == 0)
        aggregate["net_error_count_change"] += paired["error_change"]
        models.add(parsed["model"])
        doses.add(parsed["dose"])
        paired_count += 1

    original_models = sorted({model for model, _ in originals})
    if original_models != expected["models"]:
        raise ValueError("Original dose-response models do not match run metadata.")
    samples_per_model = {
        model: sum(1 for original_model, _ in originals if original_model == model)
        for model in original_models
    }
    expected_groups = set(
        itertools.product(
            expected["models"],
            expected["donor_modes"],
            expected["donor_hospitals"],
            range(expected["donor_replicates"]),
            expected["doses"],
        )
    )
    observed_groups = set(condition_counts)
    missing_groups = sorted(expected_groups - observed_groups)
    unexpected_groups = sorted(observed_groups - expected_groups)
    if missing_groups or unexpected_groups:
        raise ValueError(
            "Dose-response condition groups do not match metadata; "
            f"missing={missing_groups[:3]}, unexpected={unexpected_groups[:3]}."
        )
    incomplete_groups = [
        (key, count, samples_per_model[key[0]])
        for key, count in condition_counts.items()
        if count != samples_per_model[key[0]]
    ]
    if incomplete_groups:
        raise ValueError(
            "Dose-response condition has incomplete source-sample alignment: "
            f"{incomplete_groups[0]}."
        )

    missing_plot_models = sorted(set(CONTEXT_RESPONSE_MODELS) - models)
    if missing_plot_models:
        raise ValueError(
            "Dose-response predictions are missing primary context-response models: "
            + ", ".join(missing_plot_models)
        )
    if not aggregates:
        raise ValueError("Dose-response predictions contain no paired validation contexts.")

    rows: list[dict[str, Any]] = []
    for key in sorted(aggregates):
        aggregate = aggregates[key]
        count = int(aggregate["source_sample_count"])
        rows.append(
            {
                field: aggregate[field]
                for field in (
                    "model",
                    "split",
                    "donor_mode",
                    "donor_hospital",
                    "donor_replicate",
                    "dose",
                    "actual_context_fraction",
                    "slide_id",
                    "source_sample_count",
                    "source_negative_count",
                    "source_positive_count",
                )
            }
            | {
                "mean_signed_probability_change": (
                    aggregate["sum_signed_probability_change"] / count
                ),
                "mean_absolute_probability_change": (
                    aggregate["sum_absolute_probability_change"] / count
                ),
                "original_error_rate": aggregate["original_error_count"] / count,
                "perturbed_error_rate": aggregate["perturbed_error_count"] / count,
                "mean_paired_error_change": aggregate["net_error_count_change"] / count,
                "newly_incorrect_count": aggregate["newly_incorrect_count"],
                "corrected_count": aggregate["corrected_count"],
                "unchanged_error_status_count": aggregate[
                    "unchanged_error_status_count"
                ],
                "net_error_count_change": aggregate["net_error_count_change"],
            }
        )
    return rows, paired_count


def _write_paired_prediction_csv(
    path: Path,
    input_path: Path,
    originals: dict[tuple[str, int], dict[str, Any]],
    validation_hospital: int,
) -> None:
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=PAIRED_PREDICTION_FIELDS)
        writer.writeheader()
        for line_number, raw_row in _iter_dose_response_rows(input_path):
            if raw_row.get("donor_mode") == "original":
                continue
            parsed = _parse_dose_response_row(raw_row, line_number)
            if parsed["hospital_id"] != validation_hospital:
                raise ValueError(
                    f"Dose-response row {line_number} is not from validation hospital "
                    f"{validation_hospital}."
                )
            original = originals.get((parsed["model"], parsed["sample_id"]))
            if original is None:
                raise ValueError(
                    f"Missing aligned original for model {parsed['model']} "
                    f"sample {parsed['sample_id']}."
                )
            paired = _paired_context_prediction(parsed, original, line_number)
            writer.writerow(
                {field: paired[field] for field in PAIRED_PREDICTION_FIELDS}
            )


def _plot_slide_response_rows(
    slide_rows: list[dict[str, Any]],
) -> dict[str, dict[tuple[int, float], float]]:
    totals: dict[tuple[str, int, float], list[float]] = {}
    for row in slide_rows:
        model = str(row["model"])
        if model not in CONTEXT_RESPONSE_MODELS:
            continue
        key = (model, int(row["slide_id"]), float(row["dose"]))
        total = totals.setdefault(key, [0.0, 0.0])
        count = int(row["source_sample_count"])
        total[0] += float(row["mean_absolute_probability_change"]) * count
        total[1] += count
    return {
        model: {
            (slide_id, dose): values[0] / values[1]
            for (row_model, slide_id, dose), values in totals.items()
            if row_model == model and values[1] > 0
        }
        for model in CONTEXT_RESPONSE_MODELS
    }


def _write_influence_context_svg(
    path: Path,
    influence_summary: dict[str, Any],
    leave_one_slide_rows: list[dict[str, Any]],
    slide_response_rows: list[dict[str, Any]],
) -> None:
    width, height = 1260, 690
    plot_data = _plot_slide_response_rows(slide_response_rows)
    all_response_values = [
        value
        for values in plot_data.values()
        for value in values.values()
    ]
    response_max = max(all_response_values, default=0.0)
    if response_max <= 0:
        response_max = 1.0
    response_max *= 1.1
    interaction_values = [
        float(influence_summary["full_estimate"])
    ] if influence_summary["full_estimate"] is not None else []
    interaction_values.extend(
        float(row["leave_one_slide_estimate"])
        for row in leave_one_slide_rows
        if row["leave_one_slide_estimate"] is not None
    )
    interaction_min = min(interaction_values, default=-1e-3)
    interaction_max = max(interaction_values, default=1e-3)
    padding = max((interaction_max - interaction_min) * 0.12, 1e-5)
    interaction_min -= padding
    interaction_max += padding
    if interaction_min >= 0:
        interaction_min = -padding
    if interaction_max <= 0:
        interaction_max = padding

    elements = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
        ),
        "<title>Primary interaction and slide-level context response</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Arial, sans-serif" fill="#222">',
        (
            '<text x="35" y="34" font-size="21" font-weight="bold">'
            "Slide influence and context-response heterogeneity</text>"
        ),
        (
            '<text x="35" y="57" font-size="12">'
            "Validation hospital only; slide-level context values average across donor conditions.</text>"
        ),
        (
            '<text x="35" y="90" font-size="15" font-weight="bold">'
            "Primary AUROC interaction</text>"
        ),
    ]
    if influence_summary["full_estimate"] is not None:
        elements.append(
            f'<text x="35" y="112" font-size="12">Full estimate: '
            f'{float(influence_summary["full_estimate"]):.6f}</text>'
        )

    x0, x1 = 185.0, 475.0
    y0, row_step = 155.0, 34.0
    def x_scale(value: float) -> float:
        return x0 + (value - interaction_min) / (interaction_max - interaction_min) * (
            x1 - x0
        )

    zero_x = x_scale(0.0)
    elements.append(
        f'<line x1="{zero_x:.2f}" y1="132" x2="{zero_x:.2f}" y2="548" '
        'stroke="#555" stroke-dasharray="4 4"/>'
    )
    estimate_rows: list[tuple[str, float | None, str]] = [
        ("Full", influence_summary["full_estimate"], "#111111")
    ]
    estimate_rows.extend(
        (
            f"Omit {row['omitted_slide_id']}",
            (
                None
                if row["leave_one_slide_estimate"] is None
                else float(row["leave_one_slide_estimate"])
            ),
            "#2b6f9c",
        )
        for row in leave_one_slide_rows
    )
    for index, (label, value, color) in enumerate(estimate_rows):
        y = y0 + index * row_step
        elements.append(
            f'<text x="35" y="{y + 4:.2f}" font-size="11">{html.escape(label)}</text>'
        )
        if value is None:
            elements.append(
                f'<text x="{x0:.2f}" y="{y + 4:.2f}" font-size="10" fill="#a33">'
                "undefined AUROC</text>"
            )
        elif label == "Full":
            elements.append(
                f'<rect x="{x_scale(value) - 5:.2f}" y="{y - 5:.2f}" width="10" '
                f'height="10" fill="{color}"/>'
            )
        else:
            elements.append(
                f'<circle cx="{x_scale(value):.2f}" cy="{y:.2f}" r="4" fill="{color}"/>'
            )
    for tick in np.linspace(interaction_min, interaction_max, 4):
        x = x_scale(float(tick))
        elements.extend(
            [
                f'<line x1="{x:.2f}" y1="548" x2="{x:.2f}" y2="554" stroke="#333"/>',
                (
                    f'<text x="{x:.2f}" y="571" text-anchor="middle" font-size="10">'
                    f"{tick:.4f}</text>"
                ),
            ]
        )
    elements.append(
        '<text x="330" y="593" text-anchor="middle" font-size="11">'
        "AUROC interaction (zero marked by dashed line)</text>"
    )
    elements.append(
        '<text x="35" y="625" font-size="10" fill="#555">'
        "Leave-one-slide values are influence diagnostics, not confidence intervals.</text>"
    )

    elements.extend(
        [
            (
                '<text x="535" y="90" font-size="15" font-weight="bold">'
                "Spread in mean absolute probability change by source slide</text>"
            ),
            (
                '<text x="535" y="110" font-size="11">'
                "Each dot is one source slide; line is the median across slides.</text>"
            ),
        ]
    )
    panel_positions = ((545.0, 130.0), (895.0, 130.0), (545.0, 390.0), (895.0, 390.0))
    colors = ("#1f77b4", "#d9822b", "#2a8b57", "#8a63a8")
    dose_values = sorted(
        {
            dose
            for values in plot_data.values()
            for _, dose in values
        }
    )
    for model, (panel_x, panel_y), color in zip(
        CONTEXT_RESPONSE_MODELS, panel_positions, colors, strict=True
    ):
        panel_width, panel_height = 320.0, 235.0
        graph_x0, graph_x1 = panel_x + 45, panel_x + panel_width - 12
        graph_y0, graph_y1 = panel_y + 36, panel_y + panel_height - 37
        values = plot_data[model]
        elements.append(
            f'<text x="{panel_x + 4:.2f}" y="{panel_y + 16:.2f}" font-size="12" '
            f'font-weight="bold">{html.escape(model)}</text>'
        )
        for y_fraction in (0.0, 0.5, 1.0):
            y = graph_y1 - y_fraction * (graph_y1 - graph_y0)
            value = y_fraction * response_max
            elements.extend(
                [
                    (
                        f'<line x1="{graph_x0:.2f}" y1="{y:.2f}" '
                        f'x2="{graph_x1:.2f}" y2="{y:.2f}" stroke="#ddd"/>'
                    ),
                    (
                        f'<text x="{graph_x0 - 5:.2f}" y="{y + 3:.2f}" '
                        f'text-anchor="end" font-size="9">{value:.3f}</text>'
                    ),
                ]
            )
        for dose in dose_values:
            x = graph_x0 + dose * (graph_x1 - graph_x0)
            slide_values = sorted(
                value for (slide_id, row_dose), value in values.items() if row_dose == dose
            )
            if slide_values:
                median = float(np.median(slide_values))
                median_y = graph_y1 - median / response_max * (graph_y1 - graph_y0)
                elements.append(
                    f'<line x1="{x:.2f}" y1="{median_y - 4:.2f}" '
                    f'x2="{x:.2f}" y2="{median_y + 4:.2f}" stroke="#111" stroke-width="2"/>'
                )
            for slide_id in sorted(
                slide_id for slide_id, row_dose in values if row_dose == dose
            ):
                slide_value = values[(slide_id, dose)]
                jitter = ((slide_id * 37) % 7 - 3) * 1.0
                y = graph_y1 - slide_value / response_max * (graph_y1 - graph_y0)
                elements.append(
                    f'<circle cx="{x + jitter:.2f}" cy="{y:.2f}" r="3" '
                    f'fill="{color}" fill-opacity="0.55"/>'
                )
            elements.append(
                f'<text x="{x:.2f}" y="{graph_y1 + 16:.2f}" text-anchor="middle" '
                f'font-size="9">{dose * 100:.0f}</text>'
            )
        elements.extend(
            [
                (
                    f'<text x="{(graph_x0 + graph_x1) / 2:.2f}" '
                    f'y="{graph_y1 + 31:.2f}" text-anchor="middle" font-size="9">'
                    "Requested context dose (%)</text>"
                ),
                (
                    f'<text x="{panel_x + 5:.2f}" '
                    f'y="{(graph_y0 + graph_y1) / 2:.2f}" font-size="9" '
                    f'transform="rotate(-90 {panel_x + 5:.2f} '
                    f'{(graph_y0 + graph_y1) / 2:.2f})">Mean |Δp|</text>'
                ),
            ]
        )
    elements.extend(
        [
            (
                '<text x="535" y="665" font-size="10" fill="#555">'
                "Slide-level context values average per-patch changes across available "
                "donor hospitals/modes; error-change tables retain each donor condition.</text>"
            ),
            "</g></svg>",
        ]
    )
    path.write_text("\n".join(elements) + "\n")


def analyze_slide_influence(
    run_dir: Path,
    output_dir: Path,
    dose_response_dir: Path | None = None,
) -> dict[str, Path]:
    """Measure validation-slide influence and optional paired context-response heterogeneity."""
    run_dir = run_dir.resolve()
    resolved_output = output_dir.resolve()
    if resolved_output == run_dir or run_dir in resolved_output.parents:
        raise ValueError("Output directory must not be the run directory or inside it.")
    resolved_dose_response_dir = (
        None if dose_response_dir is None else dose_response_dir.resolve()
    )
    if resolved_dose_response_dir is not None and (
        resolved_output == resolved_dose_response_dir
        or resolved_dose_response_dir in resolved_output.parents
    ):
        raise ValueError(
            "Output directory must not be the dose-response directory or inside it."
        )
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing output directory: {output_dir}")

    run = _read_fold(run_dir)
    missing_conditions = sorted(set(PRIMARY_INTERACTION_CONDITIONS) - set(run["experiments"]))
    if missing_conditions:
        raise ValueError(
            "Run is missing primary interaction conditions: "
            + ", ".join(missing_conditions)
        )

    predictions: dict[str, dict[str, np.ndarray]] = {}
    for condition in PRIMARY_INTERACTION_CONDITIONS:
        prediction = _read_predictions(run_dir, run["experiments"][condition], "validation")
        if predictions:
            _assert_aligned(
                next(iter(predictions.values())),
                prediction,
                f"{run_dir}/{condition}/validation",
            )
        predictions[condition] = prediction

    reference = predictions[PRIMARY_INTERACTION_CONDITIONS[0]]
    hospital_ids = np.unique(reference["hospital_ids"])
    if len(hospital_ids) != 1:
        raise ValueError(
            f"Validation predictions must contain exactly one hospital; "
            f"found {hospital_ids.tolist()}."
        )

    full_estimate = _primary_interaction_value(predictions)
    labels = reference["labels"]
    slide_ids = reference["slide_ids"]
    leave_one_slide_rows: list[dict[str, Any]] = []
    for slide_id in sorted(int(value) for value in np.unique(slide_ids)):
        retained_indices = np.flatnonzero(slide_ids != slide_id)
        retained_labels = labels[retained_indices]
        estimate = _primary_interaction_value(predictions, retained_indices)
        status = "complete" if estimate is not None else "undefined_auroc"
        change = (
            float(estimate - full_estimate)
            if estimate is not None and full_estimate is not None
            else None
        )
        leave_one_slide_rows.append(
            {
                "validation_hospital": int(hospital_ids[0]),
                "seed": run["seed"],
                "omitted_slide_id": slide_id,
                "omitted_sample_count": int(np.count_nonzero(slide_ids == slide_id)),
                "remaining_sample_count": len(retained_indices),
                "remaining_negative_count": int(np.count_nonzero(retained_labels == 0)),
                "remaining_positive_count": int(np.count_nonzero(retained_labels == 1)),
                "status": status,
                "leave_one_slide_estimate": estimate,
                "change_from_full_estimate": change,
                "absolute_change": abs(change) if change is not None else None,
            }
        )

    valid_rows = [
        row
        for row in leave_one_slide_rows
        if row["leave_one_slide_estimate"] is not None
    ]
    valid_estimates = [float(row["leave_one_slide_estimate"]) for row in valid_rows]
    influential_rows = [
        row for row in valid_rows if row["absolute_change"] is not None
    ]
    influential_rows.sort(
        key=lambda row: (-float(row["absolute_change"]), int(row["omitted_slide_id"]))
    )
    summary = {
        "validation_hospital": int(hospital_ids[0]),
        "seed": run["seed"],
        "status": "complete" if full_estimate is not None else "undefined_full_auroc",
        "formula": PRIMARY_INTERACTION_FORMULA,
        "full_estimate": full_estimate,
        "total_slide_count": len(leave_one_slide_rows),
        "valid_omission_count": len(valid_rows),
        "invalid_omission_count": len(leave_one_slide_rows) - len(valid_rows),
        "leave_one_slide_min": min(valid_estimates) if valid_estimates else None,
        "leave_one_slide_max": max(valid_estimates) if valid_estimates else None,
        "leave_one_slide_range": (
            max(valid_estimates) - min(valid_estimates) if valid_estimates else None
        ),
        "most_influential_slide_id": (
            influential_rows[0]["omitted_slide_id"] if influential_rows else None
        ),
        "most_influential_absolute_change": (
            influential_rows[0]["absolute_change"] if influential_rows else None
        ),
    }

    context_response_rows: list[dict[str, Any]] | None = None
    paired_context_rows: int | None = None
    context_models: list[str] | None = None
    context_doses: list[float] | None = None
    context_input_path: Path | None = None
    context_originals: dict[tuple[str, int], dict[str, Any]] | None = None
    dose_response_configuration: dict[str, Any] | None = None
    if resolved_dose_response_dir is not None:
        context_input_path = resolved_dose_response_dir / "predictions.csv"
        if not context_input_path.is_file():
            raise ValueError(f"Missing dose-response prediction file: {context_input_path}")
        dose_response_configuration = _read_dose_response_metadata(
            resolved_dose_response_dir,
            run["seed"],
        )
        context_originals = _read_original_context_predictions(context_input_path, reference)
        context_response_rows, paired_context_rows = (
            _context_response_slide_rows(
                context_input_path,
                context_originals,
                int(hospital_ids[0]),
                dose_response_configuration,
            )
        )
        context_models = dose_response_configuration["models"]
        context_doses = sorted(dose_response_configuration["doses"])

    output_dir.mkdir(parents=True)
    leave_one_slide_path = output_dir / "primary_interaction_leave_one_slide_out.csv"
    summary_path = output_dir / "primary_interaction_influence_summary.csv"
    metadata_path = output_dir / "run_metadata.json"
    outputs = {
        "leave_one_slide_out": leave_one_slide_path,
        "summary": summary_path,
        "metadata": metadata_path,
    }
    _write_csv(
        leave_one_slide_path,
        [
            "validation_hospital",
            "seed",
            "omitted_slide_id",
            "omitted_sample_count",
            "remaining_sample_count",
            "remaining_negative_count",
            "remaining_positive_count",
            "status",
            "leave_one_slide_estimate",
            "change_from_full_estimate",
            "absolute_change",
        ],
        leave_one_slide_rows,
    )
    _write_csv(
        summary_path,
        [
            "validation_hospital",
            "seed",
            "status",
            "formula",
            "full_estimate",
            "total_slide_count",
            "valid_omission_count",
            "invalid_omission_count",
            "leave_one_slide_min",
            "leave_one_slide_max",
            "leave_one_slide_range",
            "most_influential_slide_id",
            "most_influential_absolute_change",
        ],
        [summary],
    )
    context_metadata: dict[str, Any] | None = None
    if (
        context_response_rows is not None
        and paired_context_rows is not None
        and context_models is not None
        and context_doses is not None
        and context_input_path is not None
        and context_originals is not None
    ):
        paired_predictions_path = output_dir / "context_response_paired_predictions.csv"
        slide_response_path = output_dir / "context_response_by_slide.csv"
        figure_path = output_dir / "slide_influence_context_response.svg"
        _write_paired_prediction_csv(
            paired_predictions_path,
            context_input_path,
            context_originals,
            int(hospital_ids[0]),
        )
        _write_csv(slide_response_path, list(SLIDE_RESPONSE_FIELDS), context_response_rows)
        _write_influence_context_svg(
            figure_path,
            summary,
            leave_one_slide_rows,
            context_response_rows,
        )
        context_metadata = {
            "dose_response_dir": str(resolved_dose_response_dir),
            "validation_models": context_models,
            "requested_doses": context_doses,
            "paired_prediction_rows": paired_context_rows,
            "slide_summary_rows": len(context_response_rows),
            "error_threshold": 0.5,
            "error_change_definition": (
                "perturbed_error - original_error; -1 means corrected, "
                "+1 means newly incorrect, and 0 means unchanged error status"
            ),
            "patch_level_output": paired_predictions_path.name,
            "slide_level_output": slide_response_path.name,
            "figure": figure_path.name,
            "figure_aggregation": (
                "For the four primary context/projection conditions, average "
                "per-patch absolute probability changes across available donor "
                "modes and donor hospitals within each slide and dose; dots are "
                "slides and the line is their median."
            ),
            "test_rows_used": False,
        }
        outputs.update(
            {
                "paired_context_predictions": paired_predictions_path,
                "context_response_by_slide": slide_response_path,
                "figure": figure_path,
            }
        )
    metadata = {
        "dataset": "Camelyon17-WILDS",
        "run_dir": str(run_dir),
        "seed": run["seed"],
        "validation_hospital": int(hospital_ids[0]),
        "sample_count": len(labels),
        "slide_count": len(leave_one_slide_rows),
        "primary_interaction_conditions": list(PRIMARY_INTERACTION_CONDITIONS),
        "primary_interaction_formula": PRIMARY_INTERACTION_FORMULA,
        "analysis": (
            "leave-one-validation-slide-out influence"
            if context_metadata is None
            else "leave-one-validation-slide-out influence and paired "
            "validation context-response heterogeneity"
        ),
        "validation_only": True,
        "test_predictions_loaded": False,
        "invalid_omissions_are_reported": True,
        "context_response": context_metadata,
        "interpretation": (
            "Leave-one-slide-out estimates are influence diagnostics, not "
            "confidence intervals or estimates of training-seed or "
            "hospital-population variability. Context-response summaries "
            "describe sampled validation patches and donor conditions only."
        ),
    }
    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dose-response-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    outputs = analyze_slide_influence(
        args.run_dir,
        args.output_dir,
        dose_response_dir=args.dose_response_dir,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
