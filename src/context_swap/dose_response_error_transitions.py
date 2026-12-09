from __future__ import annotations

import argparse
import csv
import json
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

TRANSITIONS = (
    "correct_to_incorrect",
    "incorrect_to_correct",
    "unchanged",
)
METRICS = (
    *TRANSITIONS,
    "condition_error_rate",
)
METRIC_FIELDS = (
    "split",
    "split_role",
    "donor_mode",
    "donor_hospital",
    "dose",
    "actual_context_fraction",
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
CONTRAST_FIELDS = (
    "split",
    "split_role",
    "donor_mode",
    "donor_hospital",
    "dose",
    "actual_context_fraction",
    "contrast",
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
    "model",
    "original_error",
    "condition_error",
    "transition",
)


def _metric_values(rows: list[_PairedShift], model: str, metric: str) -> np.ndarray:
    if model not in rows[0].transitions:
        raise ValueError(f"Unsupported model: {model}")
    if metric not in METRICS:
        raise ValueError(f"Unsupported transition metric: {metric}")
    if metric == "condition_error_rate":
        return np.asarray(
            [row.condition_errors[model] for row in rows],
            dtype=np.float64,
        )
    return np.asarray(
        [row.transitions[model] == metric for row in rows],
        dtype=np.float64,
    )


def _bootstrap_metric(
    rows: list[_PairedShift],
    metric: str,
    slide_index: dict[tuple[int, int], int],
    slide_weights: np.ndarray,
) -> tuple[dict[str, float], dict[str, dict[str, float]], int]:
    indices = np.asarray(
        [slide_index[(row.hospital_id, row.slide_id)] for row in rows],
        dtype=np.int64,
    )
    model_values = {
        model: _metric_values(rows, model, metric)
        for model in _models_for_shifts(rows)
    }
    models = tuple(model_values)
    pairs = _model_pairs(models)
    distributions: dict[str, list[float]] = {
        **{model: [] for model in models},
        **{_contrast_name(left, right): [] for left, right in pairs},
    }
    for replicate in slide_weights:
        weights = replicate[indices]
        if weights.sum() == 0:
            continue
        for model in models:
            distributions[model].append(
                float(np.average(model_values[model], weights=weights))
            )
        for left, right in pairs:
            contrast = _contrast_name(left, right)
            difference = model_values[right] - model_values[left]
            distributions[contrast].append(float(np.average(difference, weights=weights)))
    intervals: dict[str, dict[str, float]] = {}
    for name, values in distributions.items():
        if not values:
            raise ValueError(f"No valid slide-bootstrap replicates for {metric}.")
        lower, upper = np.quantile(values, [0.025, 0.975])
        intervals[name] = {"lower": float(lower), "upper": float(upper)}
    estimates = {
        model: float(values.mean())
        for model, values in model_values.items()
    }
    for left, right in pairs:
        contrast = _contrast_name(left, right)
        estimates[contrast] = float(
            (model_values[right] - model_values[left]).mean()
        )
    return estimates, intervals, len(distributions[_contrast_name(*pairs[0])])


def _metadata(row: _PairedShift) -> dict[str, Any]:
    return {
        "split": row.split,
        "split_role": "primary" if row.split == "validation" else "descriptive_only",
        "donor_mode": row.donor_mode,
        "donor_hospital": str(row.donor_hospital),
        "dose": row.dose,
        "actual_context_fraction": row.actual_context_fraction,
    }


def _summary_rows(
    paired: list[_PairedShift],
    split_names: tuple[str, ...],
    bootstrap_replicates: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metric_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    for split_name in split_names:
        split_rows = [row for row in paired if row.split == split_name]
        slide_keys = sorted({(row.hospital_id, row.slide_id) for row in split_rows})
        slide_index = {key: index for index, key in enumerate(slide_keys)}
        _, slide_weights = _slide_bootstrap_weights(
            np.arange(len(slide_keys), dtype=np.int64),
            bootstrap_replicates,
            seed + (0 if split_name == "validation" else 1_000_003),
        )
        grouped: dict[tuple[str, str, float], list[_PairedShift]] = defaultdict(list)
        for row in split_rows:
            grouped[(row.donor_mode, str(row.donor_hospital), row.dose)].append(row)
            grouped[(row.donor_mode, "all", row.dose)].append(row)

        for (donor_mode, donor_hospital, dose), rows in sorted(grouped.items()):
            for metric in METRICS:
                estimates, intervals, valid_replicates = _bootstrap_metric(
                    rows,
                    metric,
                    slide_index,
                    slide_weights,
                )
                shared = {
                    **_metadata(rows[0]),
                    "donor_mode": donor_mode,
                    "donor_hospital": donor_hospital,
                    "dose": dose,
                    "patch_count": len({row.sample_id for row in rows}),
                    "observation_count": len(rows),
                    "slide_count": len({(row.hospital_id, row.slide_id) for row in rows}),
                    "donor_replicates": len({row.donor_replicate for row in rows}),
                }
                for model in _models_for_shifts(rows):
                    metric_rows.append(
                        {
                            **shared,
                            "model": model,
                            "metric": metric,
                            "estimate": estimates[model],
                            "ci_lower": intervals[model]["lower"],
                            "ci_upper": intervals[model]["upper"],
                            "valid_replicates": valid_replicates,
                        }
                    )
                for left, right in _model_pairs(_models_for_shifts(rows)):
                    contrast = _contrast_name(left, right)
                    contrast_rows.append(
                        {
                            **shared,
                            "contrast": contrast,
                            "metric": metric,
                            "estimate": estimates[contrast],
                            "ci_lower": intervals[contrast]["lower"],
                            "ci_upper": intervals[contrast]["upper"],
                            "valid_replicates": valid_replicates,
                        }
                    )
    return metric_rows, contrast_rows


def _patch_rows(paired: list[_PairedShift]) -> list[dict[str, Any]]:
    patch_rows = []
    for row in paired:
        shared = {
            **_metadata(row),
            "donor_replicate": row.donor_replicate,
            "sample_id": row.sample_id,
            "slide_id": row.slide_id,
            "hospital_id": row.hospital_id,
        }
        for model in row.transitions:
            patch_rows.append(
                {
                    **shared,
                    "model": model,
                    "original_error": row.original_errors[model],
                    "condition_error": row.condition_errors[model],
                    "transition": row.transitions[model],
                }
            )
    return patch_rows


def _write_svg(metric_rows: list[dict[str, Any]], path: Path) -> None:
    plot_rows = [
        row
        for row in metric_rows
        if row["split"] == "validation"
        and row["donor_hospital"] == "all"
        and row["metric"] in TRANSITIONS
    ]
    modes = sorted({str(row["donor_mode"]) for row in plot_rows})
    if not plot_rows:
        raise ValueError("No pooled validation rows available for the transition figure.")
    models = tuple(
        model for model in SUPPORTED_MODELS
        if any(row["model"] == model for row in plot_rows)
    )
    width, height = 960, 620
    left, right, top = 90, 900, 100
    dose_values = sorted({float(row["dose"]) for row in plot_rows})
    x_min, x_max = min(dose_values), max(dose_values)
    if x_min == x_max:
        x_min, x_max = 0.0, 1.0
    x = lambda dose: left + (float(dose) - x_min) / (x_max - x_min) * (right - left)
    colors = {
        "correct_to_incorrect": "#c62828",
        "incorrect_to_correct": "#2e7d32",
        "unchanged": "#1565c0",
    }
    dash_patterns = ("", "7,4", "2,3", "9,3,2,3")
    dashes = dict(zip(models, dash_patterns, strict=False))
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="480" y="34" text-anchor="middle" font-size="21" font-family="sans-serif" font-weight="bold">Prediction correctness transitions across context doses</text>',
        '<text x="480" y="58" text-anchor="middle" font-size="13" font-family="sans-serif">Validation primary; pooled donor hospitals; error bars are 95% slide-bootstrap intervals</text>',
    ]
    panels = max(1, len(modes))
    panel_height = 380 / panels
    for panel_index, mode in enumerate(modes):
        panel_top = top + panel_index * panel_height
        panel_bottom = panel_top + panel_height - 25
        panel_y = lambda rate, panel_top=panel_top, panel_bottom=panel_bottom: (
            panel_bottom - float(rate) * (panel_bottom - panel_top)
        )
        lines.append(
            f'<text x="{left}" y="{panel_top - 13}" font-size="13" font-family="sans-serif" font-weight="bold">{mode} donors</text>'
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
        for transition in TRANSITIONS:
            for model in models:
                selected = sorted(
                    (
                        row
                        for row in plot_rows
                        if row["donor_mode"] == mode
                        and row["metric"] == transition
                        and row["model"] == model
                    ),
                    key=lambda row: float(row["dose"]),
                )
                if not selected:
                    continue
                coords = [
                    (x(float(row["dose"])), panel_y(float(row["estimate"])))
                    for row in selected
                ]
                dash = dashes[model]
                dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
                points = " ".join(f"{px:.2f},{py:.2f}" for px, py in coords)
                lines.append(
                    f'<polyline points="{points}" fill="none" stroke="{colors[transition]}" stroke-width="2"{dash_attr}/>'
                )
                for row, (px, py) in zip(selected, coords, strict=True):
                    low = panel_y(float(row["ci_lower"]))
                    high = panel_y(float(row["ci_upper"]))
                    lines.extend(
                        [
                            f'<line x1="{px:.2f}" y1="{low:.2f}" x2="{px:.2f}" y2="{high:.2f}" stroke="{colors[transition]}" stroke-width="1"/>',
                            f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3.5" fill="{colors[transition]}"/>',
                        ]
                    )
        for dose in dose_values:
            lines.append(
                f'<text x="{x(dose):.2f}" y="{panel_bottom + 17}" text-anchor="middle" font-size="10" font-family="sans-serif">{dose:.2f}</text>'
            )
    legend_y = 515
    legend_items = [
        (transition, model)
        for transition in TRANSITIONS
        for model in models
    ]
    for index, (transition, model) in enumerate(legend_items):
        legend_x = 95 + (index % 3) * 285
        y_pos = legend_y + (index // 3) * 20
        dash = dashes[model]
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.extend(
            [
                f'<line x1="{legend_x}" y1="{y_pos}" x2="{legend_x + 22}" y2="{y_pos}" stroke="{colors[transition]}" stroke-width="2"{dash_attr}/>',
                f'<text x="{legend_x + 28}" y="{y_pos + 4}" font-size="10" font-family="sans-serif">{transition.replace("_", " ")} / {model}</text>',
            ]
        )
    lines.extend(
        [
            '<text x="480" y="580" text-anchor="middle" font-size="11" font-family="sans-serif">Rates use paired patch × donor-draw observations; line styles distinguish model variants.</text>',
            "</svg>",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_dose_response_error_transitions(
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
        raise ValueError("Validation is required as the primary split.")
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
    metric_rows, contrast_rows = _summary_rows(
        paired,
        split_names,
        bootstrap_replicates,
        seed,
    )
    patch_rows = _patch_rows(paired)
    output_dir.mkdir(parents=True)
    outputs = {
        "patches": "patch_error_transitions.csv",
        "metrics": "error_transition_rates.csv",
        "paired_contrasts": "paired_error_transition_contrasts.csv",
        "figure": "dose_response_error_transitions.svg",
    }
    for key, rows, fields in (
        ("patches", patch_rows, PATCH_FIELDS),
        ("metrics", metric_rows, METRIC_FIELDS),
        ("paired_contrasts", contrast_rows, CONTRAST_FIELDS),
    ):
        with (output_dir / outputs[key]).open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    _write_svg(metric_rows, output_dir / outputs["figure"])
    metadata = {
        "analysis": "paired dose-response prediction correctness transitions",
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
            "fraction of paired patch-by-donor-draw observations with each "
            "original-to-counterfactual correctness transition, plus counterfactual "
            "error rate; each paired contrast is the right-hand model minus the left-hand model"
        ),
        "classification_threshold": 0.5,
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": seed,
        "bootstrap_interval": "percentile",
        "bootstrap_confidence_level": 0.95,
        "bootstrap_unit": "(held-out hospital_id, slide_id) clusters",
        "bootstrap_resampling": (
            "The same slide resamples are used across models, donor hospitals, "
            "donor modes, doses, and paired model contrasts within each split."
        ),
        "pairing": (
            "Selected models share source patch, donor hospital, donor replicate, "
            "donor sample/slide, dose, label, and held-out slide."
        ),
        "uncertainty_scope": (
            "Within-split slide-sampling uncertainty, conditional on selected patches "
            "and donor draws; not training-seed or hospital-population uncertainty."
        ),
        "training_or_model_inference": False,
        "outputs": outputs,
        "row_counts": {
            "patches": len(patch_rows),
            "metrics": len(metric_rows),
            "paired_contrasts": len(contrast_rows),
        },
        "split_roles": {
            split: "primary" if split == "validation" else "descriptive_only"
            for split in split_names
        },
        "slide_counts": {
            split: len(
                {(row.hospital_id, row.slide_id) for row in paired if row.split == split}
            )
            for split in split_names
        },
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize correctness transitions in paired dose-response predictions."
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
    metadata = run_dose_response_error_transitions(
        args.predictions_csv,
        args.output_dir,
        split_names=tuple(args.splits),
        donor_modes=tuple(args.donor_modes),
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
        models=None if args.models is None else tuple(args.models),
    )
    print(f"Dose-response error transitions saved to {args.output_dir}")
    print(f"Primary split: {metadata['primary_split']}")
    print(f"Donor modes: {', '.join(metadata['donor_modes'])}")


if __name__ == "__main__":
    main()
