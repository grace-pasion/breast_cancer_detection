from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from context_swap.dose_response import _slide_bootstrap_weights
from context_swap.dose_response_comparison import (
    DONOR_MODES,
    SPLITS,
    SUPPORTED_MODELS,
    _contrast_name,
    _model_pairs,
    _models_for_shifts,
    _PairedShift,
    _read_paired_shifts,
)

METRICS = (
    "mean_signed_shift",
    "positive_shift_fraction",
    "negative_shift_fraction",
    "zero_shift_fraction",
    "directional_consistency_fraction",
)
SIGN_TOLERANCE = 1e-12
OUTPUT_FIELDS = (
    "split",
    "split_role",
    "donor_mode",
    "donor_hospital",
    "dose",
    "actual_context_fraction",
    "label_group",
    "model",
    "metric",
    "estimate",
    "ci_lower",
    "ci_upper",
    "valid_replicates",
    "patch_count",
    "observation_count",
    "slide_count",
    "donor_replicates",
)
PATCH_FIELDS = (
    "split",
    "split_role",
    "donor_mode",
    "donor_hospital",
    "donor_replicate",
    "dose",
    "actual_context_fraction",
    "sample_id",
    "slide_id",
    "hospital_id",
    "label",
    "model",
    "signed_probability_shift",
    "absolute_probability_shift",
    "shift_direction",
)


def _direction(value: float) -> str:
    if value > SIGN_TOLERANCE:
        return "positive"
    if value < -SIGN_TOLERANCE:
        return "negative"
    return "zero"


def _metric_values(values: np.ndarray, weights: np.ndarray) -> dict[str, float | None]:
    positive = values > SIGN_TOLERANCE
    negative = values < -SIGN_TOLERANCE
    zero = ~(positive | negative)
    total_weight = float(weights.sum())
    positive_fraction = float(np.average(positive, weights=weights))
    negative_fraction = float(np.average(negative, weights=weights))
    nonzero_weights = weights * (positive | negative)
    nonzero_weight = float(nonzero_weights.sum())
    consistency = None
    if nonzero_weight > 0:
        positive_nonzero = float(
            np.average(positive, weights=nonzero_weights)
        )
        negative_nonzero = float(
            np.average(negative, weights=nonzero_weights)
        )
        consistency = max(positive_nonzero, negative_nonzero)
    if total_weight <= 0:
        raise ValueError("Cannot summarize an empty weighted sample.")
    return {
        "mean_signed_shift": float(np.average(values, weights=weights)),
        "positive_shift_fraction": positive_fraction,
        "negative_shift_fraction": negative_fraction,
        "zero_shift_fraction": float(np.average(zero, weights=weights)),
        "directional_consistency_fraction": consistency,
    }


def _bootstrap_group(
    rows: list[_PairedShift],
    slide_index: dict[tuple[int, int], int],
    slide_weights: np.ndarray,
) -> tuple[
    dict[str, dict[str, float | None]],
    dict[str, dict[str, dict[str, float | None]]],
]:
    indices = np.asarray(
        [slide_index[(row.hospital_id, row.slide_id)] for row in rows],
        dtype=np.int64,
    )
    models = _models_for_shifts(rows)
    model_values = {
        model: np.asarray([row.signed_changes[model] for row in rows], dtype=np.float64)
        for model in models
    }
    estimates = {
        model: _metric_values(values, np.ones(len(values), dtype=np.float64))
        for model, values in model_values.items()
    }
    pairs = _model_pairs(models)
    contrasts = {
        _contrast_name(left, right): {
            metric: (
                None
                if estimates[left][metric] is None or estimates[right][metric] is None
                else float(estimates[right][metric] - estimates[left][metric])
            )
            for metric in METRICS
        }
        for left, right in pairs
    }
    estimates.update(contrasts)
    distributions: dict[str, dict[str, list[float]]] = {
        entity: {metric: [] for metric in METRICS}
        for entity in (*models, *contrasts)
    }
    for replicate in slide_weights:
        weights = replicate[indices].astype(np.float64, copy=False)
        if weights.sum() == 0:
            continue
        by_model = {
            model: _metric_values(values, weights)
            for model, values in model_values.items()
        }
        by_model.update(
            {
                _contrast_name(left, right): {
                    metric: (
                        None
                        if by_model[left][metric] is None or by_model[right][metric] is None
                        else float(by_model[right][metric] - by_model[left][metric])
                    )
                    for metric in METRICS
                }
                for left, right in pairs
            }
        )
        for entity, metrics in by_model.items():
            for metric, value in metrics.items():
                if value is not None and math.isfinite(value):
                    distributions[entity][metric].append(value)

    intervals: dict[str, dict[str, dict[str, float | None]]] = {}
    for entity, metrics in distributions.items():
        intervals[entity] = {}
        for metric, values in metrics.items():
            if values:
                lower, upper = np.quantile(values, [0.025, 0.975])
                intervals[entity][metric] = {
                    "lower": float(lower),
                    "upper": float(upper),
                    "valid_replicates": len(values),
                }
            else:
                intervals[entity][metric] = {
                    "lower": None,
                    "upper": None,
                    "valid_replicates": 0,
                }
    return estimates, intervals


def _write_svg(rows: list[dict[str, Any]], output_path: Path) -> None:
    plot_rows = [
        row
        for row in rows
        if row["split"] == "validation"
        and row["donor_hospital"] == "all"
        and row["label_group"] in ("0", "1")
        and row["model"] == "cross_hospital_minus_simclr"
        and row["metric"] == "mean_signed_shift"
    ]
    if not plot_rows:
        raise ValueError("No validation model contrasts are available for the figure.")
    width, height = 960, 600
    left, right, top, bottom = 105, 870, 95, 475
    finite_values = [
        float(value)
        for row in plot_rows
        for value in (row["ci_lower"], row["ci_upper"], row["estimate"])
        if value is not None
    ]
    extent = max(max(abs(value) for value in finite_values) * 1.15, 0.01)
    x_values = sorted({float(row["dose"]) for row in plot_rows})
    x_min, x_max = min(x_values), max(x_values)
    if x_min == x_max:
        x_min, x_max = 0.0, 1.0
    x = lambda value: left + (float(value) - x_min) / (x_max - x_min) * (right - left)
    y = lambda value: bottom - (float(value) + extent) / (2 * extent) * (bottom - top)
    colors = {"0": "#1565c0", "1": "#d84315"}
    dash = {"random": "", "morphology-matched": "6,4"}
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="480" y="34" text-anchor="middle" font-size="21" font-family="sans-serif" font-weight="bold">Directional context response by label</text>',
        '<text x="480" y="58" text-anchor="middle" font-size="13" font-family="sans-serif">Validation: cross-hospital minus SimCLR signed probability shift</text>',
    ]
    for tick in np.linspace(-extent, extent, 5):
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
            '<text x="25" y="290" text-anchor="middle" font-size="13" font-family="sans-serif" transform="rotate(-90 25 290)">Cross-hospital − SimCLR signed shift</text>',
        ]
    )
    for tick in np.linspace(x_min, x_max, min(5, max(2, len(x_values)))):
        lines.append(
            f'<text x="{x(tick):.2f}" y="{bottom + 20}" text-anchor="middle" font-size="11" font-family="sans-serif">{tick:.2f}</text>'
        )
    series = sorted(
        {
            (str(row["donor_mode"]), str(row["label_group"]))
            for row in plot_rows
        }
    )
    for series_index, (mode, label) in enumerate(series):
        selected = sorted(
            (
                row
                for row in plot_rows
                if row["donor_mode"] == mode and row["label_group"] == label
            ),
            key=lambda row: float(row["dose"]),
        )
        coords = [
            (
                x(float(row["dose"])),
                y(float(row["estimate"])),
                None if row["ci_lower"] is None else y(float(row["ci_lower"])),
                None if row["ci_upper"] is None else y(float(row["ci_upper"])),
            )
            for row in selected
        ]
        color = colors[label]
        dash_attr = f' stroke-dasharray="{dash.get(mode, "")}"' if dash.get(mode) else ""
        lines.append(
            f'<polyline points="{" ".join(f"{px:.2f},{py:.2f}" for px, py, _, _ in coords)}" fill="none" stroke="{color}" stroke-width="2.5"{dash_attr}/>'
        )
        for px, py, lower, upper in coords:
            if lower is not None and upper is not None:
                lines.append(
                    f'<line x1="{px:.2f}" y1="{lower:.2f}" x2="{px:.2f}" y2="{upper:.2f}" stroke="{color}" stroke-width="1.3"/>'
                )
            lines.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3.5" fill="{color}"/>')
        legend_y = top + series_index * 18
        label_text = "normal" if label == "0" else "tumor"
        lines.extend(
            [
                f'<line x1="{right - 190}" y1="{legend_y}" x2="{right - 168}" y2="{legend_y}" stroke="{color}" stroke-width="2.5"{dash_attr}/>',
                f'<text x="{right - 162}" y="{legend_y + 4}" font-size="11" font-family="sans-serif">{label_text}, {mode}</text>',
            ]
        )
    lines.extend(
        [
            '<text x="480" y="558" text-anchor="middle" font-size="11" font-family="sans-serif">Negative shifts lower tumor probability; intervals resample held-out slides.</text>',
            "</svg>",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _patch_rows(rows: list[_PairedShift]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in rows:
        for model, signed in row.signed_changes.items():
            output.append(
                {
                    "split": row.split,
                    "split_role": (
                        "primary" if row.split == "validation" else "descriptive_only"
                    ),
                    "donor_mode": row.donor_mode,
                    "donor_hospital": row.donor_hospital,
                    "donor_replicate": row.donor_replicate,
                    "dose": row.dose,
                    "actual_context_fraction": row.actual_context_fraction,
                    "sample_id": row.sample_id,
                    "slide_id": row.slide_id,
                    "hospital_id": row.hospital_id,
                    "label": row.label,
                    "model": model,
                    "signed_probability_shift": signed,
                    "absolute_probability_shift": abs(signed),
                    "shift_direction": _direction(signed),
                }
            )
    return output


def run_signed_context_response(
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
        raise ValueError("The primary analysis requires validation; only validation and test are supported.")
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
    output_dir.mkdir(parents=True)
    metric_rows: list[dict[str, Any]] = []
    for split_name in split_names:
        split_rows = [row for row in paired if row.split == split_name]
        slide_keys = sorted({(row.hospital_id, row.slide_id) for row in split_rows})
        slide_index = {key: index for index, key in enumerate(slide_keys)}
        _, slide_weights = _slide_bootstrap_weights(
            np.arange(len(slide_keys), dtype=np.int64),
            bootstrap_replicates,
            seed + (0 if split_name == "validation" else 1_000_003),
        )
        grouped: dict[tuple[str, str, float, str], list[_PairedShift]] = defaultdict(list)
        for row in split_rows:
            label_groups = (str(row.label), "all")
            for label_group in label_groups:
                grouped[
                    (row.donor_mode, str(row.donor_hospital), row.dose, label_group)
                ].append(row)
                grouped[(row.donor_mode, "all", row.dose, label_group)].append(row)

        for (mode, donor_hospital, dose, label_group), rows in sorted(grouped.items()):
            if label_group != "all":
                rows = [row for row in rows if str(row.label) == label_group]
            estimates, intervals = _bootstrap_group(rows, slide_index, slide_weights)
            common = {
                "split": split_name,
                "split_role": (
                    "primary" if split_name == "validation" else "descriptive_only"
                ),
                "donor_mode": mode,
                "donor_hospital": donor_hospital,
                "dose": dose,
                "actual_context_fraction": rows[0].actual_context_fraction,
                "label_group": label_group,
                "patch_count": len({row.sample_id for row in rows}),
                "observation_count": len(rows),
                "slide_count": len({(row.hospital_id, row.slide_id) for row in rows}),
                "donor_replicates": len(
                    {(row.donor_hospital, row.donor_replicate) for row in rows}
                ),
            }
            for model, metrics in estimates.items():
                for metric, estimate in metrics.items():
                    interval = intervals[model][metric]
                    metric_rows.append(
                        {
                            **common,
                            "model": model,
                            "metric": metric,
                            "estimate": estimate,
                            "ci_lower": interval["lower"],
                            "ci_upper": interval["upper"],
                            "valid_replicates": interval["valid_replicates"],
                        }
                    )

    with (output_dir / "signed_context_response.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output_file:
        writer = csv.DictWriter(output_file, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(metric_rows)
    patch_output = _patch_rows(paired)
    with (output_dir / "patch_signed_responses.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output_file:
        writer = csv.DictWriter(output_file, fieldnames=PATCH_FIELDS)
        writer.writeheader()
        writer.writerows(patch_output)
    _write_svg(metric_rows, output_dir / "signed_context_response.svg")
    metadata = {
        "analysis": "signed probability response to context replacement",
        "input_predictions_csv": str(predictions_csv),
        "models": list(selected_models),
        "contrasts": [
            _contrast_name(left, right)
            for left, right in _model_pairs(selected_models)
        ],
        "primary_split": "validation",
        "test_interpretation": "descriptive_only",
        "donor_modes": list(donor_modes),
        "estimand": (
            "Context probability minus original-context probability, summarized "
            "by model, donor condition, requested dose, and label; positive values "
            "increase tumor probability."
        ),
        "paired_contrast": (
            "right-hand model minus left-hand model for each metric, using the "
            "same source patches and slide-bootstrap weights"
        ),
        "metrics": list(METRICS),
        "direction_tolerance": SIGN_TOLERANCE,
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": seed,
        "bootstrap_interval": "percentile",
        "bootstrap_confidence_level": 0.95,
        "bootstrap_unit": "(held-out hospital_id, slide_id) clusters",
        "bootstrap_resampling": (
            "Slide weights are shared across models, donor hospitals, donor modes, "
            "doses, labels, and paired model contrasts within each split."
        ),
        "uncertainty_scope": (
            "Slide-sampling uncertainty conditional on selected patches and donor "
            "draws; does not estimate training-seed or hospital-population variability. "
            "Label-stratified intervals omit bootstrap samples containing no rows "
            "for that label."
        ),
        "training_or_model_inference": False,
        "alignment_checks": [
            "paired original and counterfactual predictions for every selected model",
            "aligned source sample, label, slide, and held-out hospital metadata",
            "identical donor selections across models and doses",
            "complete source-patch coverage and matching donor/dose grids",
        ],
        "outputs": {
            "metrics": "signed_context_response.csv",
            "patch_responses": "patch_signed_responses.csv",
            "figure": "signed_context_response.svg",
        },
        "row_counts": {
            split_name: sum(row["split"] == split_name for row in metric_rows)
            for split_name in split_names
        },
        "split_roles": {
            split_name: (
                "primary" if split_name == "validation" else "descriptive_only"
            )
            for split_name in split_names
        },
        "donor_hospitals": sorted({row.donor_hospital for row in paired}),
        "doses": sorted({row.dose for row in paired}),
        "patch_response_rows": len(patch_output),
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
        description="Analyze signed prediction shifts under context replacement."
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
    metadata = run_signed_context_response(
        args.predictions_csv,
        args.output_dir,
        split_names=tuple(args.splits),
        donor_modes=tuple(args.donor_modes),
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
        models=None if args.models is None else tuple(args.models),
    )
    print(f"Signed context-response analysis saved to {args.output_dir}")
    print(f"Primary split: {metadata['primary_split']}")


if __name__ == "__main__":
    main()
