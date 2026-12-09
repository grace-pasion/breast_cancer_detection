from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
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

PATH_TOLERANCE = 1e-12
METRICS = (
    "mean_total_variation",
    "mean_absolute_endpoint_shift",
    "mean_signed_endpoint_shift",
    "mean_path_efficiency",
    "mean_direction_reversals",
    "nonmonotone_fraction",
    "zero_response_fraction",
)
SUMMARY_FIELDS = (
    "split",
    "split_role",
    "donor_mode",
    "donor_hospital",
    "label_group",
    "max_dose",
    "max_actual_context_fraction",
    "model",
    "metric",
    "estimate",
    "ci_lower",
    "ci_upper",
    "valid_replicates",
    "patch_count",
    "trajectory_count",
    "slide_count",
    "donor_draw_count",
)
TRAJECTORY_FIELDS = (
    "split",
    "split_role",
    "donor_mode",
    "donor_hospital",
    "donor_replicate",
    "sample_id",
    "slide_id",
    "hospital_id",
    "label",
    "model",
    "dose_count",
    "max_dose",
    "max_actual_context_fraction",
    "endpoint_signed_shift",
    "endpoint_absolute_shift",
    "total_variation",
    "path_efficiency",
    "direction_reversals",
    "nonmonotone",
    "zero_response",
)
DOSE_FIELDS = (
    "split",
    "split_role",
    "donor_mode",
    "donor_hospital",
    "donor_replicate",
    "sample_id",
    "slide_id",
    "hospital_id",
    "label",
    "model",
    "dose",
    "actual_context_fraction",
    "signed_shift",
)


@dataclass(frozen=True)
class _PathMetrics:
    endpoint_signed_shift: float
    endpoint_absolute_shift: float
    total_variation: float
    path_efficiency: float | None
    direction_reversals: int
    nonmonotone: bool | None
    zero_response: bool


@dataclass(frozen=True)
class _PairedTrajectory:
    split: str
    donor_mode: str
    donor_hospital: int
    donor_replicate: int
    sample_id: int
    slide_id: int
    hospital_id: int
    label: int
    max_dose: float
    max_actual_context_fraction: float
    dose_count: int
    models: dict[str, _PathMetrics]


def _path_metrics(values: np.ndarray) -> _PathMetrics:
    if values.ndim != 1 or values.size < 2:
        raise ValueError("A dose trajectory requires at least two ordered responses.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Dose trajectory responses must be finite.")
    increments = np.diff(values)
    total_variation = float(np.abs(increments).sum())
    endpoint_signed = float(values[-1] - values[0])
    endpoint_absolute = abs(endpoint_signed)
    active = total_variation > PATH_TOLERANCE
    nonzero_directions = np.sign(increments[np.abs(increments) > PATH_TOLERANCE])
    reversals = int(np.count_nonzero(nonzero_directions[1:] != nonzero_directions[:-1]))
    return _PathMetrics(
        endpoint_signed_shift=endpoint_signed,
        endpoint_absolute_shift=endpoint_absolute,
        total_variation=total_variation,
        path_efficiency=endpoint_absolute / total_variation if active else None,
        direction_reversals=reversals,
        nonmonotone=(reversals > 0) if active else None,
        zero_response=not active,
    )


def _make_trajectories(
    paired_rows: list[_PairedShift],
) -> tuple[list[_PairedTrajectory], list[dict[str, Any]]]:
    groups: dict[tuple[str, str, int, int, int], list[_PairedShift]] = defaultdict(list)
    for row in paired_rows:
        groups[
            (
                row.split,
                row.donor_mode,
                row.donor_hospital,
                row.donor_replicate,
                row.sample_id,
            )
        ].append(row)

    trajectories: list[_PairedTrajectory] = []
    dose_rows: list[dict[str, Any]] = []
    for key, rows in sorted(groups.items()):
        rows.sort(key=lambda row: row.dose)
        doses = [row.dose for row in rows]
        fractions = [row.actual_context_fraction for row in rows]
        if len(rows) < 2 or len(set(doses)) != len(doses):
            raise ValueError(f"Incomplete or duplicated dose trajectory for {key}.")
        if doses[0] != 0.0:
            raise ValueError(f"Dose trajectory is missing its zero-dose reference for {key}.")
        if any(
            right <= left + PATH_TOLERANCE
            for left, right in pairwise(fractions)
        ):
            raise ValueError(
                f"Actual context fractions must increase with dose for trajectory {key}."
            )
        first = rows[0]
        trajectories.append(
            _PairedTrajectory(
                split=first.split,
                donor_mode=first.donor_mode,
                donor_hospital=first.donor_hospital,
                donor_replicate=first.donor_replicate,
                sample_id=first.sample_id,
                slide_id=first.slide_id,
                hospital_id=first.hospital_id,
                label=first.label,
                max_dose=rows[-1].dose,
                max_actual_context_fraction=rows[-1].actual_context_fraction,
                dose_count=len(rows),
                models={
                    model: _path_metrics(
                        np.asarray(
                            [row.signed_changes[model] for row in rows],
                            dtype=np.float64,
                        )
                    )
                    for model in _models_for_shifts(rows)
                },
            )
        )
        for model in _models_for_shifts(rows):
            values = np.asarray(
                [row.signed_changes[model] for row in rows],
                dtype=np.float64,
            )
            for row, value in zip(rows, values, strict=True):
                dose_rows.append(
                    {
                        "split": row.split,
                        "split_role": (
                            "primary" if row.split == "validation" else "descriptive_only"
                        ),
                        "donor_mode": row.donor_mode,
                        "donor_hospital": row.donor_hospital,
                        "donor_replicate": row.donor_replicate,
                        "sample_id": row.sample_id,
                        "slide_id": row.slide_id,
                        "hospital_id": row.hospital_id,
                        "label": row.label,
                        "model": model,
                        "dose": row.dose,
                        "actual_context_fraction": row.actual_context_fraction,
                        "signed_shift": float(value),
                    }
                )
    return trajectories, dose_rows


def _trajectory_metric_values(
    paths: list[_PairedTrajectory],
    model: str,
    metric: str,
) -> np.ndarray:
    if model not in paths[0].models:
        raise ValueError(f"Unsupported model: {model}")
    if metric not in METRICS:
        raise ValueError(f"Unsupported path metric: {metric}")
    metric_field = {
        "mean_total_variation": "total_variation",
        "mean_absolute_endpoint_shift": "endpoint_absolute_shift",
        "mean_signed_endpoint_shift": "endpoint_signed_shift",
        "mean_path_efficiency": "path_efficiency",
        "mean_direction_reversals": "direction_reversals",
        "nonmonotone_fraction": "nonmonotone",
        "zero_response_fraction": "zero_response",
    }[metric]
    values = [
        getattr(path.models[model], metric_field)
        for path in paths
    ]
    return np.asarray(
        [np.nan if value is None else float(value) for value in values],
        dtype=np.float64,
    )


def _metric_value(values: np.ndarray, weights: np.ndarray) -> float | None:
    if values.size != weights.size:
        raise ValueError("Metric values and bootstrap weights are not aligned.")
    valid = np.isfinite(values)
    if not np.any(valid):
        return None
    valid_weights = weights[valid]
    if float(valid_weights.sum()) <= 0:
        return None
    return float(np.average(values[valid], weights=valid_weights))


def _bootstrap_group(
    paths: list[_PairedTrajectory],
    slide_index: dict[tuple[int, int], int],
    slide_weights: np.ndarray,
) -> tuple[
    dict[str, dict[str, float | None]],
    dict[str, dict[str, dict[str, float | None]]],
]:
    indices = np.asarray(
        [slide_index[(path.hospital_id, path.slide_id)] for path in paths],
        dtype=np.int64,
    )
    models = tuple(paths[0].models)
    pairs = _model_pairs(models)
    model_values = {
        model: {
            metric: _trajectory_metric_values(paths, model, metric)
            for metric in METRICS
        }
        for model in models
    }
    estimates: dict[str, dict[str, float | None]] = {
        entity: {} for entity in (*models, *(_contrast_name(left, right) for left, right in pairs))
    }
    for metric in METRICS:
        weights = np.ones(len(paths), dtype=np.float64)
        for model in models:
            estimates[model][metric] = _metric_value(model_values[model][metric], weights)
        for left, right in pairs:
            left_values = model_values[left][metric]
            right_values = model_values[right][metric]
            common_valid = np.isfinite(left_values) & np.isfinite(right_values)
            differences = np.full(len(paths), np.nan, dtype=np.float64)
            differences[common_valid] = right_values[common_valid] - left_values[common_valid]
            estimates[_contrast_name(left, right)][metric] = _metric_value(
                differences,
                weights,
            )

    distributions: dict[str, dict[str, list[float]]] = {
        entity: {metric: [] for metric in METRICS}
        for entity in estimates
    }
    for replicate in slide_weights:
        weights = replicate[indices].astype(np.float64, copy=False)
        if weights.sum() == 0:
            continue
        for metric in METRICS:
            for model in models:
                value = _metric_value(model_values[model][metric], weights)
                if value is not None and math.isfinite(value):
                    distributions[model][metric].append(value)
            for left, right in pairs:
                left_values = model_values[left][metric]
                right_values = model_values[right][metric]
                common_valid = np.isfinite(left_values) & np.isfinite(right_values)
                differences = np.full(len(paths), np.nan, dtype=np.float64)
                differences[common_valid] = right_values[common_valid] - left_values[common_valid]
                value = _metric_value(differences, weights)
                if value is not None and math.isfinite(value):
                    distributions[_contrast_name(left, right)][metric].append(value)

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


def _summary_rows(
    trajectories: list[_PairedTrajectory],
    split_names: tuple[str, ...],
    bootstrap_replicates: int,
    seed: int,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for split_name in split_names:
        split_paths = [path for path in trajectories if path.split == split_name]
        slide_keys = sorted(
            {(path.hospital_id, path.slide_id) for path in split_paths}
        )
        slide_index = {key: index for index, key in enumerate(slide_keys)}
        _, slide_weights = _slide_bootstrap_weights(
            np.arange(len(slide_keys), dtype=np.int64),
            bootstrap_replicates,
            seed + (0 if split_name == "validation" else 1_000_003),
        )
        grouped: dict[tuple[str, str, str], list[_PairedTrajectory]] = defaultdict(list)
        for path in split_paths:
            for label_group in (str(path.label), "all"):
                grouped[
                    (path.donor_mode, str(path.donor_hospital), label_group)
                ].append(path)
                grouped[(path.donor_mode, "all", label_group)].append(path)

        for (mode, donor_hospital, label_group), group_paths in sorted(grouped.items()):
            if label_group != "all":
                group_paths = [
                    path for path in group_paths if str(path.label) == label_group
                ]
            estimates, intervals = _bootstrap_group(
                group_paths,
                slide_index,
                slide_weights,
            )
            first = group_paths[0]
            common = {
                "split": split_name,
                "split_role": (
                    "primary" if split_name == "validation" else "descriptive_only"
                ),
                "donor_mode": mode,
                "donor_hospital": donor_hospital,
                "label_group": label_group,
                "max_dose": first.max_dose,
                "max_actual_context_fraction": first.max_actual_context_fraction,
                "patch_count": len({path.sample_id for path in group_paths}),
                "trajectory_count": len(group_paths),
                "slide_count": len(
                    {(path.hospital_id, path.slide_id) for path in group_paths}
                ),
                "donor_draw_count": len(
                    {
                        (path.donor_hospital, path.donor_replicate)
                        for path in group_paths
                    }
                ),
            }
            for model, metrics in estimates.items():
                for metric, estimate in metrics.items():
                    interval = intervals[model][metric]
                    output.append(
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
    return output


def _write_svg(rows: list[dict[str, Any]], output_path: Path) -> None:
    plot_rows = [
        row
        for row in rows
        if row["split"] == "validation"
        and row["donor_hospital"] == "all"
        and row["label_group"] == "all"
        and row["metric"] == "nonmonotone_fraction"
        and row["model"] in SUPPORTED_MODELS
    ]
    if not plot_rows:
        raise ValueError("No validation non-monotonicity summaries are available.")
    modes = sorted({str(row["donor_mode"]) for row in plot_rows})
    width, height = 900, 520
    left, right, top, bottom = 105, 850, 90, 405
    y = lambda value: bottom - float(value) * (bottom - top)
    models = tuple(
        model for model in SUPPORTED_MODELS
        if any(row["model"] == model for row in plot_rows)
    )
    colors = {
        "baseline": "#1565c0",
        "simclr": "#ff7f0e",
        "cross-hospital": "#d84315",
        "cross-hospital-balanced": "#6a1b9a",
    }
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="450" y="34" text-anchor="middle" font-size="21" font-family="sans-serif" font-weight="bold">Non-monotone context-response paths</text>',
        '<text x="450" y="58" text-anchor="middle" font-size="13" font-family="sans-serif">Validation; non-monotone fraction among nonzero-response trajectories</text>',
    ]
    for tick in np.linspace(0, 1, 5):
        lines.extend(
            [
                f'<line x1="{left}" y1="{y(tick):.2f}" x2="{right}" y2="{y(tick):.2f}" stroke="#dddddd"/>',
                f'<text x="{left - 12}" y="{y(tick) + 4:.2f}" text-anchor="end" font-size="11" font-family="sans-serif">{tick:.2f}</text>',
            ]
        )
    lines.extend(
        [
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#333333"/>',
            f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#333333"/>',
            '<text x="24" y="250" text-anchor="middle" font-size="13" font-family="sans-serif" transform="rotate(-90 24 250)">Fraction of trajectories</text>',
        ]
    )
    x_positions = {
        model: left + (index + 1) * (right - left) / (len(models) + 1)
        for index, model in enumerate(models)
    }
    for model in models:
        x_center = x_positions[model]
        model_rows = [row for row in plot_rows if row["model"] == model]
        for mode_index, mode in enumerate(modes):
            row = next(row for row in model_rows if row["donor_mode"] == mode)
            x = x_center + (mode_index - (len(modes) - 1) / 2) * 70
            value = row["estimate"]
            low, high = row["ci_lower"], row["ci_upper"]
            if value is None:
                continue
            top_y = y(high) if high is not None else y(value)
            bottom_y = y(low) if low is not None else y(value)
            color = colors[model]
            lines.extend(
                [
                    f'<rect x="{x - 20:.2f}" y="{y(value):.2f}" width="40" height="{bottom - y(value):.2f}" fill="{color}" opacity="0.72"/>',
                    f'<line x1="{x:.2f}" y1="{top_y:.2f}" x2="{x:.2f}" y2="{bottom_y:.2f}" stroke="#222222" stroke-width="1.5"/>',
                    f'<line x1="{x - 6:.2f}" y1="{top_y:.2f}" x2="{x + 6:.2f}" y2="{top_y:.2f}" stroke="#222222"/>',
                    f'<line x1="{x - 6:.2f}" y1="{bottom_y:.2f}" x2="{x + 6:.2f}" y2="{bottom_y:.2f}" stroke="#222222"/>',
                    f'<text x="{x:.2f}" y="{bottom + 20}" text-anchor="middle" font-size="10" font-family="sans-serif">{mode.replace("morphology-matched", "matched")}</text>',
                ]
            )
    lines.extend(
        [
            *[
                f'<text x="{x_positions[model]}" y="{bottom + 50}" text-anchor="middle" font-size="12" font-family="sans-serif">{model.replace("-", " ").title()}</text>'
                for model in models
            ],
            '<text x="450" y="495" text-anchor="middle" font-size="11" font-family="sans-serif">Intervals are paired slide-bootstrap 95% percentile intervals; zero-response paths are reported separately.</text>',
            "</svg>",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_dose_path_consistency(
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

    paired_rows = _read_paired_shifts(predictions_csv, split_names, donor_modes, models)
    selected_models = _models_for_shifts(paired_rows)
    trajectories, dose_rows = _make_trajectories(paired_rows)
    output_dir.mkdir(parents=True)
    summary_rows = _summary_rows(
        trajectories,
        split_names,
        bootstrap_replicates,
        seed,
    )
    with (output_dir / "dose_path_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output_file:
        writer = csv.DictWriter(output_file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary_rows)

    path_rows: list[dict[str, Any]] = []
    for path in trajectories:
        for model, metrics in path.models.items():
            path_rows.append(
                {
                    "split": path.split,
                    "split_role": (
                        "primary" if path.split == "validation" else "descriptive_only"
                    ),
                    "donor_mode": path.donor_mode,
                    "donor_hospital": path.donor_hospital,
                    "donor_replicate": path.donor_replicate,
                    "sample_id": path.sample_id,
                    "slide_id": path.slide_id,
                    "hospital_id": path.hospital_id,
                    "label": path.label,
                    "model": model,
                    "dose_count": path.dose_count,
                    "max_dose": path.max_dose,
                    "max_actual_context_fraction": path.max_actual_context_fraction,
                    "endpoint_signed_shift": metrics.endpoint_signed_shift,
                    "endpoint_absolute_shift": metrics.endpoint_absolute_shift,
                    "total_variation": metrics.total_variation,
                    "path_efficiency": metrics.path_efficiency,
                    "direction_reversals": metrics.direction_reversals,
                    "nonmonotone": metrics.nonmonotone,
                    "zero_response": metrics.zero_response,
                }
            )
    with (output_dir / "patch_path_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output_file:
        writer = csv.DictWriter(output_file, fieldnames=TRAJECTORY_FIELDS)
        writer.writeheader()
        writer.writerows(path_rows)
    with (output_dir / "patch_dose_trajectories.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output_file:
        writer = csv.DictWriter(output_file, fieldnames=DOSE_FIELDS)
        writer.writeheader()
        writer.writerows(dose_rows)
    _write_svg(summary_rows, output_dir / "dose_path_consistency.svg")

    metadata = {
        "analysis": "patch-level dose-response path consistency",
        "input_predictions_csv": str(predictions_csv),
        "models": list(selected_models),
        "contrasts": [
            _contrast_name(left, right)
            for left, right in _model_pairs(selected_models)
        ],
        "primary_split": "validation",
        "test_interpretation": "descriptive_only",
        "donor_modes": list(donor_modes),
        "estimands": {
            "response_path": (
                "Signed prediction shift from original context, ordered by requested "
                "dose after validating increasing realized context fractions."
            ),
            "total_variation": (
                "Sum of absolute changes in signed probability shift between adjacent "
                "saved doses, including the zero-dose reference."
            ),
            "path_efficiency": (
                "Absolute endpoint shift divided by total variation; undefined for "
                "zero-response trajectories."
            ),
            "direction_reversals": (
                "Sign changes between nonzero adjacent-dose increments; increments "
                "within the numeric tolerance are ignored."
            ),
            "paired_contrast": (
                "right-hand model minus left-hand model for each path metric"
            ),
        },
        "path_tolerance": PATH_TOLERANCE,
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": seed,
        "bootstrap_interval": "percentile",
        "bootstrap_confidence_level": 0.95,
        "bootstrap_unit": "(held-out hospital_id, slide_id) clusters",
        "bootstrap_resampling": (
            "Shared slide weights across models, donor hospitals, donor modes, "
            "labels, and paired contrasts."
        ),
        "uncertainty_scope": (
            "Slide-sampling uncertainty conditional on selected patches and donor "
            "draws; not variability across training seeds, hospitals, or fresh donors."
        ),
        "training_or_model_inference": False,
        "alignment_checks": [
            "aligned source patches, labels, slides, and held-out hospitals",
            "paired donor identities and dose conditions across models",
            "complete identical dose grid with a zero-dose reference per trajectory",
            "increasing realized context fraction with requested dose",
        ],
        "outputs": {
            "summary": "dose_path_metrics.csv",
            "per_patch_metrics": "patch_path_metrics.csv",
            "per_patch_dose_responses": "patch_dose_trajectories.csv",
            "figure": "dose_path_consistency.svg",
        },
        "summary_rows": {
            split_name: sum(row["split"] == split_name for row in summary_rows)
            for split_name in split_names
        },
        "trajectory_rows": len(path_rows),
        "dose_response_rows": len(dose_rows),
        "split_roles": {
            split_name: (
                "primary" if split_name == "validation" else "descriptive_only"
            )
            for split_name in split_names
        },
        "slide_counts": {
            split_name: len(
                {
                    (path.hospital_id, path.slide_id)
                    for path in trajectories
                    if path.split == split_name
                }
            )
            for split_name in split_names
        },
        "dose_grid": sorted({row.dose for row in paired_rows}),
        "maximum_actual_context_fraction": max(
            row.actual_context_fraction for row in paired_rows
        ),
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure dose-path consistency in paired context-response predictions."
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
    metadata = run_dose_path_consistency(
        args.predictions_csv,
        args.output_dir,
        split_names=tuple(args.splits),
        donor_modes=tuple(args.donor_modes),
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
        models=None if args.models is None else tuple(args.models),
    )
    print(f"Dose-path analysis saved to {args.output_dir}")
    print(f"Primary split: {metadata['primary_split']}")


if __name__ == "__main__":
    main()
