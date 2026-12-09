from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
from typing import Any

import numpy as np

from context_swap.metrics import binary_classification_metrics

METRICS = ("auroc", "auprc")
SUMMARY_METRICS = (*METRICS, "brier_score")
SPLITS = ("validation", "test")
CALIBRATION_BIN_COUNT = 10
PRIMARY_SPLIT = "validation"
PRIMARY_METRIC = "auroc"
PRIMARY_EXPERIMENTS = (
    "simclr-frozen",
    "simclr-hospital-projected",
    "cross-hospital-frozen",
    "cross-hospital-hospital-projected",
)
PRIMARY_FORMULA = (
    "(cross-hospital-hospital-projected - cross-hospital-frozen) - "
    "(simclr-hospital-projected - simclr-frozen)"
)


def _scale(value: float, minimum: float, maximum: float, left: float, width: float) -> float:
    return left + width * (value - minimum) / (maximum - minimum)


def _calibration_bins(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> list[dict[str, float | int]]:
    bin_indices = np.minimum(
        (probabilities * CALIBRATION_BIN_COUNT).astype(np.int64),
        CALIBRATION_BIN_COUNT - 1,
    )
    rows = []
    for bin_index in range(CALIBRATION_BIN_COUNT):
        mask = bin_indices == bin_index
        if not mask.any():
            continue
        rows.append(
            {
                "bin": bin_index,
                "lower": bin_index / CALIBRATION_BIN_COUNT,
                "upper": (bin_index + 1) / CALIBRATION_BIN_COUNT,
                "count": int(mask.sum()),
                "mean_probability": float(probabilities[mask].mean()),
                "observed_rate": float(labels[mask].mean()),
            }
        )
    return rows


def _normalized_configurations(result: dict[str, Any]) -> dict[str, Any]:
    configurations = result.get("configuration_by_variant")
    if not isinstance(configurations, dict) or not configurations:
        raise ValueError("Aggregated results must include configuration_by_variant.")
    return {
        variant: {
            key: value for key, value in configuration.items() if key not in {"seed", "output_dir"}
        }
        for variant, configuration in sorted(configurations.items())
    }


def _read_predictions(
    run_dir: Path,
    experiment: dict[str, Any],
    split_name: str,
) -> dict[str, np.ndarray]:
    split_result = experiment.get(split_name)
    if not isinstance(split_result, dict):
        raise TypeError(f"Experiment is missing {split_name} results.")
    relative_path = split_result.get("predictions_file")
    if not isinstance(relative_path, str):
        raise TypeError(f"Experiment is missing its {split_name} prediction artifact.")
    path = Path(relative_path)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe prediction artifact path: {relative_path}")
    artifact_path = run_dir / path
    if not artifact_path.is_file():
        raise ValueError(f"Prediction artifact does not exist: {artifact_path}")

    with np.load(artifact_path, allow_pickle=False) as artifact:
        required = ("sample_ids", "hospital_ids", "slide_ids", "labels", "probabilities")
        missing = [key for key in required if key not in artifact]
        if missing:
            raise ValueError(f"{artifact_path} is missing arrays: {missing}")
        values = {key: np.asarray(artifact[key]) for key in required}
    if any(array.ndim != 1 for array in values.values()):
        raise ValueError(f"Prediction arrays in {artifact_path} must be one-dimensional.")
    lengths = {len(array) for array in values.values()}
    if len(lengths) != 1 or not lengths or next(iter(lengths)) == 0:
        raise ValueError(f"Prediction arrays in {artifact_path} must have equal non-zero lengths.")
    if len(np.unique(values["sample_ids"])) != len(values["sample_ids"]):
        raise ValueError(f"Sample IDs in {artifact_path} must be unique.")
    for identifier in ("sample_ids", "hospital_ids", "slide_ids"):
        if not np.issubdtype(values[identifier].dtype, np.integer):
            raise ValueError(f"{identifier} in {artifact_path} must contain integers.")
    if not np.isin(values["labels"], (0, 1)).all():
        raise ValueError(f"Labels in {artifact_path} must be binary.")
    probabilities = values["probabilities"].astype(np.float64, copy=False)
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError(f"Probabilities in {artifact_path} must be finite values in [0, 1].")
    values["probabilities"] = probabilities
    return values


def _assert_aligned(
    reference: dict[str, np.ndarray],
    candidate: dict[str, np.ndarray],
    context: str,
) -> None:
    for key in ("sample_ids", "hospital_ids", "slide_ids", "labels"):
        if not np.array_equal(reference[key], candidate[key]):
            raise ValueError(f"Unaligned {key} in {context}; paired comparison is invalid.")


def _resample_slide_clusters(
    prediction_data: dict[str, np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    clusters_by_hospital: dict[int, dict[int, list[int]]] = {}
    hospital_ids = prediction_data["hospital_ids"]
    slide_ids = prediction_data["slide_ids"]
    if len(hospital_ids) != len(slide_ids):
        raise ValueError("Hospital and slide IDs must have the same number of entries.")
    for index in range(len(hospital_ids)):
        hospital_id = hospital_ids[index]
        slide_id = slide_ids[index]
        clusters_by_hospital.setdefault(int(hospital_id), {}).setdefault(
            int(slide_id), []
        ).append(index)

    sampled_indices: list[int] = []
    for slide_groups in clusters_by_hospital.values():
        slide_ids = sorted(slide_groups)
        sampled_slide_positions = rng.integers(0, len(slide_ids), size=len(slide_ids))
        for slide_position in sampled_slide_positions:
            sampled_indices.extend(slide_groups[slide_ids[int(slide_position)]])
    return np.asarray(sampled_indices, dtype=np.int64)


def _comparison_pairs(experiment_names: set[str]) -> list[tuple[str, str]]:
    pairs = (
        [("baseline", name) for name in sorted(experiment_names - {"baseline"})]
        if "baseline" in experiment_names
        else []
    )
    if {"cross-hospital", "cross-hospital-balanced"} <= experiment_names:
        pairs.append(("cross-hospital", "cross-hospital-balanced"))
    if {"vit-baseline", "ijepa"} <= experiment_names:
        pairs.append(("vit-baseline", "ijepa"))
    for comparison in sorted(experiment_names):
        suffix = "-hospital-projected"
        if comparison.endswith(suffix):
            reference = f"{comparison[: -len(suffix)]}-frozen"
            if reference in experiment_names:
                pairs.append((reference, comparison))
        suffix = "-random-projected"
        if comparison.endswith(suffix):
            reference = f"{comparison[: -len(suffix)]}-frozen"
            if reference in experiment_names:
                pairs.append((reference, comparison))
        suffix = "-hospital-added"
        if comparison.endswith(suffix):
            reference = f"{comparison[: -len(suffix)]}-frozen"
            if reference in experiment_names:
                pairs.append((reference, comparison))
    return pairs


def _bootstrap_metric_distributions(
    per_seed_predictions: list[dict[str, dict[str, np.ndarray]]],
    replicates: int,
    rng: np.random.Generator,
) -> dict[str, dict[str, np.ndarray]]:
    if replicates < 1:
        raise ValueError("Bootstrap replicate count must be at least one.")
    experiment_names = sorted(per_seed_predictions[0])
    values = {
        experiment_name: {metric: [] for metric in METRICS} for experiment_name in experiment_names
    }
    seed_count = len(per_seed_predictions)
    for _ in range(replicates):
        selected_seeds = rng.integers(0, seed_count, size=seed_count)
        valid_metrics = {metric: True for metric in METRICS}
        replicate_values = {
            experiment_name: {metric: [] for metric in METRICS}
            for experiment_name in experiment_names
        }
        for seed_index in selected_seeds:
            seed_predictions = per_seed_predictions[int(seed_index)]
            reference = seed_predictions[experiment_names[0]]
            sample_indices = _resample_slide_clusters(reference, rng)
            labels = reference["labels"][sample_indices]
            for experiment_name in experiment_names:
                scores = seed_predictions[experiment_name]["probabilities"][sample_indices]
                metrics = binary_classification_metrics(
                    labels, scores
                )
                for metric in METRICS:
                    metric_value = metrics[metric]
                    if metric_value is not None:
                        replicate_values[experiment_name][metric].append(float(metric_value))
                    else:
                        valid_metrics[metric] = False
        for experiment_name in experiment_names:
            for metric in METRICS:
                method_values = replicate_values[experiment_name][metric]
                if valid_metrics[metric] and len(method_values) == seed_count:
                    values[experiment_name][metric].append(float(np.mean(method_values)))
    return {
        experiment_name: {
            metric: np.asarray(metric_values, dtype=np.float64)
            for metric, metric_values in metrics.items()
        }
        for experiment_name, metrics in values.items()
    }


def _primary_interaction(
    predictions: dict[int, dict[str, dict[str, dict[str, np.ndarray]]]],
    bootstrap_by_split: dict[str, dict[str, dict[str, np.ndarray]]],
) -> dict[str, Any] | None:
    experiment_names = set(next(iter(predictions.values())))
    if not set(PRIMARY_EXPERIMENTS).issubset(experiment_names):
        return None

    seed_interactions: list[float] = []
    for seed_predictions in predictions.values():
        scores: dict[str, float] = {}
        for experiment_name in PRIMARY_EXPERIMENTS:
            data = seed_predictions[experiment_name][PRIMARY_SPLIT]
            metric = binary_classification_metrics(data["labels"], data["probabilities"])[
                PRIMARY_METRIC
            ]
            if metric is None:
                break
            scores[experiment_name] = float(metric)
        if len(scores) == len(PRIMARY_EXPERIMENTS):
            seed_interactions.append(
                (scores["cross-hospital-hospital-projected"] - scores["cross-hospital-frozen"])
                - (scores["simclr-hospital-projected"] - scores["simclr-frozen"])
            )
    if not seed_interactions:
        return None

    distributions = bootstrap_by_split[PRIMARY_SPLIT]
    required_distributions = [distributions[name][PRIMARY_METRIC] for name in PRIMARY_EXPERIMENTS]
    if not required_distributions[0].size or any(
        values.size != required_distributions[0].size for values in required_distributions[1:]
    ):
        return None
    bootstrap_interactions = (
        required_distributions[3]
        - required_distributions[2]
        - required_distributions[1]
        + required_distributions[0]
    )
    lower, upper = np.quantile(bootstrap_interactions, [0.025, 0.975])
    return {
        "split": PRIMARY_SPLIT,
        "metric": PRIMARY_METRIC,
        "n_seeds": len(seed_interactions),
        "estimate": float(np.mean(seed_interactions)),
        "ci_95_lower": float(lower),
        "ci_95_upper": float(upper),
        "bootstrap_replicates": len(bootstrap_interactions),
        "formula": PRIMARY_FORMULA,
        "interpretation": (
            "Positive values mean the hospital-direction projection has a more favorable "
            "AUROC effect after cross-hospital context swapping than after ordinary SimCLR."
        ),
    }


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


SEED_COLORS = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#CC79A7",
    "#D55E00",
    "#56B4E9",
    "#6F4E7C",
    "#333333",
)


def _svg_start(width: int, height: int, title: str, subtitle: str) -> list[str]:
    return [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img">'
        ),
        '<rect width="100%" height="100%" fill="#fbfcfe"/>',
        (
            "<style>text{font-family:Inter,Segoe UI,Arial,sans-serif;fill:#253247}"
            ".title{font-size:23px;font-weight:700}.subtitle{font-size:12px;fill:#667085}"
            ".facet{font-size:15px;font-weight:700}.label{font-size:11px}"
            ".tick{font-size:10px;fill:#667085}.grid{stroke:#e6eaf0;stroke-width:1}"
            ".axis{stroke:#9aa5b1;stroke-width:1}.zero{stroke:#8994a3;stroke-dasharray:4 4}"
            "</style>"
        ),
        f'<text class="title" x="30" y="34">{html.escape(title)}</text>',
        f'<text class="subtitle" x="30" y="56">{html.escape(subtitle)}</text>',
    ]


def _svg_text(
    x: float,
    y: float,
    value: str,
    css_class: str = "label",
    anchor: str = "start",
) -> str:
    return (
        f'<text class="{css_class}" x="{x:.1f}" y="{y:.1f}" '
        f'text-anchor="{anchor}">{html.escape(value)}</text>'
    )


def _format_stat(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.4f}"


def _plot_performance(
    path: Path,
    split_name: str,
    summary_rows: list[dict[str, Any]],
    per_seed_rows: list[dict[str, Any]],
    seeds: list[int],
) -> None:
    experiments = sorted({row["experiment"] for row in summary_rows if row["split"] == split_name})
    row_height = 31
    width = 1420
    height = 126 + row_height * len(experiments) + 32
    panel_lefts = {"auroc": 310, "auprc": 890}
    panel_width = 430
    row_top = 116
    svg = _svg_start(
        width,
        height,
        f"{split_name.title()}-hospital performance",
        "Colored dots are individual seeds; the dark interval is mean ± SD across seeds (not a confidence interval).",
    )
    for seed_index, run_seed in enumerate(seeds):
        x = 35 + seed_index * 105
        color = SEED_COLORS[seed_index % len(SEED_COLORS)]
        svg.append(f'<circle cx="{x}" cy="79" r="4" fill="{color}"/>')
        svg.append(_svg_text(x + 9, 83, f"seed {run_seed}", "tick"))
    for metric, panel_left in panel_lefts.items():
        svg.append(_svg_text(panel_left + panel_width / 2, 101, metric.upper(), "facet", "middle"))
        for tick in range(5):
            value = tick / 4
            x = panel_left + panel_width * value
            svg.append(
                f'<line class="grid" x1="{x:.1f}" y1="108" x2="{x:.1f}" '
                f'y2="{row_top + len(experiments) * row_height - 7:.1f}"/>'
            )
            svg.append(_svg_text(x, 109, f"{value:.2f}", "tick", "middle"))
        for index, experiment in enumerate(experiments):
            y = row_top + index * row_height
            if metric == "auroc":
                svg.append(_svg_text(294, y + 4, experiment, "label", "end"))
            summary = next(
                (
                    row
                    for row in summary_rows
                    if row["experiment"] == experiment
                    and row["split"] == split_name
                    and row["metric"] == metric
                ),
                None,
            )
            if summary is None or summary["mean"] is None:
                svg.append(_svg_text(panel_left + 8, y + 4, "not defined", "tick"))
                continue
            mean = float(summary["mean"])
            deviation = float(summary["std"] or 0.0)
            svg.append(
                f'<line x1="{_scale(min(1.0, max(0.0, mean - deviation)), 0, 1, panel_left, panel_width):.1f}" y1="{y}" '
                f'x2="{_scale(min(1.0, max(0.0, mean + deviation)), 0, 1, panel_left, panel_width):.1f}" y2="{y}" '
                'stroke="#27364b" stroke-width="3" stroke-linecap="round"/>'
            )
            for seed_index, run_seed in enumerate(seeds):
                seed_row = next(
                    (
                        row
                        for row in per_seed_rows
                        if row["seed"] == run_seed
                        and row["experiment"] == experiment
                        and row["split"] == split_name
                    ),
                    None,
                )
                score = seed_row.get(metric) if seed_row else None
                if score is not None:
                    jitter = (seed_index - (len(seeds) - 1) / 2) * min(
                        3.0, 16.0 / max(1, len(seeds))
                    )
                    svg.append(
                        f'<circle cx="{_scale(float(score), 0, 1, panel_left, panel_width):.1f}" cy="{y + jitter:.1f}" '
                        f'r="3.3" fill="{SEED_COLORS[seed_index % len(SEED_COLORS)]}" '
                        'stroke="white" stroke-width="0.8"/>'
                    )
            svg.append(
                f'<circle cx="{_scale(mean, 0, 1, panel_left, panel_width):.1f}" cy="{y}" r="5" fill="#fbfcfe" '
                'stroke="#172b4d" stroke-width="2"/>'
            )
    svg.append("</svg>")
    path.write_text("\n".join(svg) + "\n")


def _plot_paired_effects(
    path: Path,
    split_name: str,
    difference_rows: list[dict[str, Any]],
) -> None:
    rows_by_metric = {
        metric: [
            row for row in difference_rows if row["split"] == split_name and row["metric"] == metric
        ]
        for metric in METRICS
    }
    row_height = 30
    max_rows = max((len(rows) for rows in rows_by_metric.values()), default=0)
    width = 1500
    height = 132 + row_height * max_rows
    panel_lefts = {"auroc": 430, "auprc": 1100}
    panel_width = 330
    row_top = 118
    svg = _svg_start(
        width,
        height,
        f"Paired method effects — {split_name}",
        "Points are mean metric differences; horizontal bars are paired 95% bootstrap intervals. Positive favors the comparison method.",
    )
    for metric, panel_left in panel_lefts.items():
        rows = rows_by_metric[metric]
        svg.append(_svg_text(panel_left + panel_width / 2, 99, metric.upper(), "facet", "middle"))
        extent = max(
            [abs(float(row[key])) for row in rows for key in ("ci_95_lower", "ci_95_upper")]
            or [0.1]
        )
        limit = min(1.0, max(0.05, extent * 1.15))
        ticks = np.linspace(-limit, limit, 5)
        for tick in ticks:
            x = panel_left + panel_width * (float(tick) + limit) / (2 * limit)
            line_class = "zero" if abs(float(tick)) < 1e-10 else "grid"
            svg.append(
                f'<line class="{line_class}" x1="{x:.1f}" y1="106" x2="{x:.1f}" '
                f'y2="{row_top + len(rows) * row_height - 5:.1f}"/>'
            )
            svg.append(_svg_text(x, 108, f"{tick:+.2f}", "tick", "middle"))
        for index, row in enumerate(rows):
            y = row_top + index * row_height
            if metric == "auroc":
                label = f"{row['reference']} vs. {row['comparison']}"
                svg.append(_svg_text(405, y + 4, label, "label", "end"))
            low = float(row["ci_95_lower"])
            high = float(row["ci_95_upper"])
            delta = float(row["mean_delta"])
            color = "#7b8794" if low <= 0 <= high else "#00876c" if delta > 0 else "#c34e52"
            svg.append(
                f'<line x1="{_scale(min(limit, max(-limit, low)), -limit, limit, panel_left, panel_width):.1f}" y1="{y}" '
                f'x2="{_scale(min(limit, max(-limit, high)), -limit, limit, panel_left, panel_width):.1f}" y2="{y}" '
                f'stroke="{color}" stroke-width="3" stroke-linecap="round"/>'
            )
            svg.append(
                f'<circle cx="{_scale(min(limit, max(-limit, delta)), -limit, limit, panel_left, panel_width):.1f}" cy="{y}" r="5" fill="{color}" '
                'stroke="white" stroke-width="1"/>'
            )
    svg.append("</svg>")
    path.write_text("\n".join(svg) + "\n")


def _plot_context_sensitivity(
    path: Path,
    split_name: str,
    context_rows: list[dict[str, Any]],
    context_summary_rows: list[dict[str, Any]],
    seeds: list[int],
) -> None:
    metrics = sorted({row["metric"] for row in context_summary_rows if row["split"] == split_name})
    if not metrics:
        return
    width = max(850, 500 + 430 * len(metrics))
    row_height = 29
    height = 125 + row_height * len(
        {row["experiment"] for row in context_summary_rows if row["split"] == split_name}
    )
    panel_lefts = [330 + 430 * index for index in range(len(metrics))]
    panel_width = 320
    experiments = sorted(
        {row["experiment"] for row in context_summary_rows if row["split"] == split_name}
    )
    row_top = 117
    svg = _svg_start(
        width,
        height,
        f"Context sensitivity — {split_name}",
        "Lower probability change and feature displacement indicate less sensitivity to donor-ring changes; points show seeds.",
    )
    for seed_index, run_seed in enumerate(seeds):
        x = 35 + seed_index * 105
        svg.append(
            f'<circle cx="{x}" cy="79" r="4" fill="{SEED_COLORS[seed_index % len(SEED_COLORS)]}"/>'
        )
        svg.append(_svg_text(x + 9, 83, f"seed {run_seed}", "tick"))
    for metric_index, metric in enumerate(metrics):
        panel_left = panel_lefts[metric_index]
        svg.append(
            _svg_text(
                panel_left + panel_width / 2, 100, metric.replace("_", " "), "facet", "middle"
            )
        )
        values = [
            float(row["mean"])
            for row in context_summary_rows
            if row["split"] == split_name and row["metric"] == metric and row["mean"] is not None
        ]
        observed_values = [
            float(row["value"])
            for row in context_rows
            if row["split"] == split_name and row["metric"] == metric
        ]
        deviations = [
            float(row["std"] or 0.0)
            for row in context_summary_rows
            if row["split"] == split_name and row["metric"] == metric
        ]
        low_value = min(
            [0.0, *observed_values]
            + [value - deviation for value, deviation in zip(values, deviations)]
        )
        high_value = max(
            [0.0, *observed_values]
            + [value + deviation for value, deviation in zip(values, deviations)]
        )
        padding = max((high_value - low_value) * 0.08, 0.01)
        low_value -= padding
        high_value += padding
        for tick in np.linspace(low_value, high_value, 5):
            x = panel_left + panel_width * (float(tick) - low_value) / (high_value - low_value)
            svg.append(
                f'<line class="grid" x1="{x:.1f}" y1="107" x2="{x:.1f}" '
                f'y2="{row_top + len(experiments) * row_height - 5:.1f}"/>'
            )
            svg.append(_svg_text(x, 108, f"{tick:.2f}", "tick", "middle"))
        for index, experiment in enumerate(experiments):
            y = row_top + index * row_height
            if metric_index == 0:
                svg.append(_svg_text(315, y + 4, experiment, "label", "end"))
            summary = next(
                (
                    row
                    for row in context_summary_rows
                    if row["experiment"] == experiment
                    and row["split"] == split_name
                    and row["metric"] == metric
                ),
                None,
            )
            if summary is None or summary["mean"] is None:
                continue
            mean = float(summary["mean"])
            deviation = float(summary["std"] or 0.0)
            svg.append(
                f'<line x1="{_scale(mean - deviation, low_value, high_value, panel_left, panel_width):.1f}" y1="{y}" '
                f'x2="{_scale(mean + deviation, low_value, high_value, panel_left, panel_width):.1f}" y2="{y}" '
                'stroke="#27364b" stroke-width="3" stroke-linecap="round"/>'
            )
            for seed_index, run_seed in enumerate(seeds):
                seed_row = next(
                    (
                        row
                        for row in context_rows
                        if row["seed"] == run_seed
                        and row["experiment"] == experiment
                        and row["split"] == split_name
                        and row["metric"] == metric
                    ),
                    None,
                )
                if seed_row:
                    jitter = (seed_index - (len(seeds) - 1) / 2) * min(
                        3.0, 16.0 / max(1, len(seeds))
                    )
                    svg.append(
                        f'<circle cx="{_scale(float(seed_row["value"]), low_value, high_value, panel_left, panel_width):.1f}" '
                        f'cy="{y + jitter:.1f}" r="3.2" '
                        f'fill="{SEED_COLORS[seed_index % len(SEED_COLORS)]}" '
                        'stroke="white" stroke-width="0.8"/>'
                    )
            svg.append(
                f'<circle cx="{_scale(mean, low_value, high_value, panel_left, panel_width):.1f}" cy="{y}" r="5" fill="#fbfcfe" '
                'stroke="#172b4d" stroke-width="2"/>'
            )
    svg.append("</svg>")
    path.write_text("\n".join(svg) + "\n")


def _plot_site_performance(
    path: Path,
    split_name: str,
    hospital_summary_rows: list[dict[str, Any]],
    hospital_seed_rows: list[dict[str, Any]],
) -> None:
    experiments = sorted(
        {row["experiment"] for row in hospital_summary_rows if row["split"] == split_name}
    )
    hospitals = sorted(
        {row["hospital_id"] for row in hospital_summary_rows if row["split"] == split_name}
    )
    row_height = 30
    width = 1420
    height = 126 + row_height * len(experiments) + 35
    panel_lefts = {"auroc": 310, "auprc": 890}
    panel_width = 430
    row_top = 116
    site_colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#6F4E7C")
    svg = _svg_start(
        width,
        height,
        f"Performance by held-out hospital — {split_name}",
        "Hospital-colored dots show per-seed scores; outlined markers and intervals show mean ± SD.",
    )
    for hospital_index, hospital_id in enumerate(hospitals):
        x = 35 + hospital_index * 130
        color = site_colors[hospital_index % len(site_colors)]
        svg.append(f'<circle cx="{x}" cy="79" r="4" fill="{color}"/>')
        svg.append(_svg_text(x + 9, 83, f"hospital {hospital_id}", "tick"))
    for metric, panel_left in panel_lefts.items():
        svg.append(_svg_text(panel_left + panel_width / 2, 101, metric.upper(), "facet", "middle"))
        for tick in range(5):
            value = tick / 4
            x = panel_left + panel_width * value
            svg.append(
                f'<line class="grid" x1="{x:.1f}" y1="108" x2="{x:.1f}" '
                f'y2="{row_top + len(experiments) * row_height - 7:.1f}"/>'
            )
            svg.append(_svg_text(x, 109, f"{value:.2f}", "tick", "middle"))
        for experiment_index, experiment in enumerate(experiments):
            row_y = row_top + experiment_index * row_height
            if metric == "auroc":
                svg.append(_svg_text(294, row_y + 4, experiment, "label", "end"))
            for hospital_index, hospital_id in enumerate(hospitals):
                summary = next(
                    (
                        row
                        for row in hospital_summary_rows
                        if row["experiment"] == experiment
                        and row["split"] == split_name
                        and row["metric"] == metric
                        and row["hospital_id"] == hospital_id
                    ),
                    None,
                )
                if summary is None or summary["mean"] is None:
                    continue
                color = site_colors[hospital_index % len(site_colors)]
                y = row_y + (hospital_index - (len(hospitals) - 1) / 2) * min(
                    8.0, 20.0 / max(1, len(hospitals))
                )
                mean = float(summary["mean"])
                deviation = float(summary["std"] or 0.0)
                svg.append(
                    f'<line x1="{_scale(min(1.0, max(0.0, mean - deviation)), 0, 1, panel_left, panel_width):.1f}" y1="{y:.1f}" '
                    f'x2="{_scale(min(1.0, max(0.0, mean + deviation)), 0, 1, panel_left, panel_width):.1f}" y2="{y:.1f}" '
                    f'stroke="{color}" stroke-width="2.5"/>'
                )
                seed_values = [
                    row["value"]
                    for row in hospital_seed_rows
                    if row["experiment"] == experiment
                    and row["split"] == split_name
                    and row["metric"] == metric
                    and row["hospital_id"] == hospital_id
                    and row["seed"] is not None
                    and row["value"] is not None
                ]
                for seed_index, value in enumerate(seed_values):
                    jitter = (seed_index - (len(seed_values) - 1) / 2) * min(
                        3.0, 16.0 / max(1, len(seed_values))
                    )
                    svg.append(
                        f'<circle cx="{_scale(float(value), 0, 1, panel_left, panel_width):.1f}" cy="{y + jitter:.1f}" '
                        f'r="3.3" fill="{color}" stroke="white" stroke-width="0.8"/>'
                    )
                svg.append(
                    f'<circle cx="{_scale(mean, 0, 1, panel_left, panel_width):.1f}" cy="{y:.1f}" r="5" fill="#fbfcfe" '
                    f'stroke="{color}" stroke-width="2"/>'
                )
    svg.append("</svg>")
    path.write_text("\n".join(svg) + "\n")


def _plot_morphology_match_quality(
    path: Path,
    summary_rows: list[dict[str, Any]],
) -> None:
    rows = sorted(
        summary_rows,
        key=lambda row: (row["variant"], row["donor_type"] != "matched"),
    )
    width = 1150
    row_height = 54
    height = 145 + row_height * len(rows)
    plot_left, plot_width, row_top = 360, 690, 125
    max_distance = max((float(row["q95"]) for row in rows), default=1.0)
    max_distance = max(max_distance * 1.08, 0.01)
    svg = _svg_start(
        width,
        height,
        "Morphology-matched donor quality audit",
        "Training-pool descriptor distances only; each random donor is drawn from the same donor hospital as its matched counterpart. Descriptive, not an inferential test.",
    )
    for tick in range(6):
        value = max_distance * tick / 5
        x = plot_left + plot_width * value / max_distance
        svg.append(
            f'<line class="grid" x1="{x:.1f}" y1="112" x2="{x:.1f}" '
            f'y2="{row_top + len(rows) * row_height - 12:.1f}"/>'
        )
        svg.append(_svg_text(x, 113, f"{value:.2f}", "tick", "middle"))
    svg.append(
        _svg_text(plot_left + plot_width / 2, 94, "4 × 4 ring-occupancy descriptor distance", "facet", "middle")
    )
    for index, row in enumerate(rows):
        y = row_top + index * row_height
        label = f"{row['variant']} — {row['donor_type']} donor"
        svg.append(_svg_text(plot_left - 14, y + 4, label, "label", "end"))
        color = "#00876c" if row["donor_type"] == "matched" else "#627d98"
        x05 = _scale(float(row["q05"]), 0, max_distance, plot_left, plot_width)
        x25 = _scale(float(row["q25"]), 0, max_distance, plot_left, plot_width)
        x50 = _scale(float(row["median"]), 0, max_distance, plot_left, plot_width)
        x75 = _scale(float(row["q75"]), 0, max_distance, plot_left, plot_width)
        x95 = _scale(float(row["q95"]), 0, max_distance, plot_left, plot_width)
        svg.append(
            f'<line x1="{x05:.1f}" y1="{y}" x2="{x95:.1f}" y2="{y}" '
            f'stroke="{color}" stroke-width="2"/>'
        )
        svg.append(
            f'<rect x="{x25:.1f}" y="{y - 9}" width="{max(1.0, x75 - x25):.1f}" '
            f'height="18" rx="3" fill="{color}" fill-opacity="0.22" '
            f'stroke="{color}" stroke-width="1.5"/>'
        )
        svg.append(
            f'<line x1="{x50:.1f}" y1="{y - 10}" x2="{x50:.1f}" y2="{y + 10}" '
            f'stroke="{color}" stroke-width="2.5"/>'
        )
        svg.append(
            _svg_text(
                plot_left + plot_width + 12,
                y + 4,
                f"n≈{float(row['pair_count']):.0f} pairs/seed",
                "tick",
            )
        )
    svg.append("</svg>")
    path.write_text("\n".join(svg) + "\n")


def _plot_brier_scores(
    path: Path,
    split_name: str,
    summary_rows: list[dict[str, Any]],
    per_seed_rows: list[dict[str, Any]],
    seeds: list[int],
) -> None:
    rows = [
        row
        for row in summary_rows
        if row["split"] == split_name and row["metric"] == "brier_score"
    ]
    experiments = [row["experiment"] for row in rows]
    observed = [
        float(row["mean"]) + float(row["std"] or 0.0)
        for row in rows
        if row["mean"] is not None
    ]
    maximum = min(1.0, max(0.1, max(observed, default=0.1) * 1.15))
    panel_left = 310
    panel_width = 760
    row_height = 30
    row_top = 115
    width = 1150
    height = 126 + row_height * len(experiments) + 32
    svg = _svg_start(
        width,
        height,
        f"Brier score — {split_name}",
        "Lower is better. Colored dots are seeds; dark intervals show mean ± SD across seeds.",
    )
    for seed_index, run_seed in enumerate(seeds):
        x = 35 + seed_index * 105
        svg.append(
            f'<circle cx="{x}" cy="79" r="4" fill="{SEED_COLORS[seed_index % len(SEED_COLORS)]}"/>'
        )
        svg.append(_svg_text(x + 9, 83, f"seed {run_seed}", "tick"))
    svg.append(_svg_text(panel_left + panel_width / 2, 100, "Brier score", "facet", "middle"))
    for tick in range(5):
        value = maximum * tick / 4
        x = panel_left + panel_width * value / maximum
        svg.append(
            f'<line class="grid" x1="{x:.1f}" y1="108" x2="{x:.1f}" '
            f'y2="{row_top + len(experiments) * row_height - 5:.1f}"/>'
        )
        svg.append(_svg_text(x, 109, f"{value:.2f}", "tick", "middle"))
    for index, experiment in enumerate(experiments):
        y = row_top + index * row_height
        svg.append(_svg_text(294, y + 4, experiment, "label", "end"))
        summary = next(row for row in rows if row["experiment"] == experiment)
        if summary["mean"] is None:
            svg.append(_svg_text(panel_left + 8, y + 4, "not defined", "tick"))
            continue
        mean = float(summary["mean"])
        deviation = float(summary["std"] or 0.0)
        svg.append(
            f'<line x1="{_scale(max(0.0, mean - deviation), 0, maximum, panel_left, panel_width):.1f}" '
            f'y1="{y}" x2="{_scale(min(maximum, mean + deviation), 0, maximum, panel_left, panel_width):.1f}" '
            f'y2="{y}" stroke="#27364b" stroke-width="3" stroke-linecap="round"/>'
        )
        for seed_index, run_seed in enumerate(seeds):
            seed_row = next(
                (
                    row
                    for row in per_seed_rows
                    if row["seed"] == run_seed
                    and row["experiment"] == experiment
                    and row["split"] == split_name
                ),
                None,
            )
            score = seed_row.get("brier_score") if seed_row else None
            if score is not None:
                jitter = (seed_index - (len(seeds) - 1) / 2) * min(
                    3.0, 16.0 / max(1, len(seeds))
                )
                svg.append(
                    f'<circle cx="{_scale(float(score), 0, maximum, panel_left, panel_width):.1f}" '
                    f'cy="{y + jitter:.1f}" r="3.3" '
                    f'fill="{SEED_COLORS[seed_index % len(SEED_COLORS)]}" '
                    'stroke="white" stroke-width="0.8"/>'
                )
        svg.append(
            f'<circle cx="{_scale(mean, 0, maximum, panel_left, panel_width):.1f}" '
            f'cy="{y}" r="5" fill="#fbfcfe" stroke="#172b4d" stroke-width="2"/>'
        )
    svg.append("</svg>")
    path.write_text("\n".join(svg) + "\n")


def _plot_reliability(
    path: Path,
    split_name: str,
    calibration_rows: list[dict[str, Any]],
) -> None:
    rows = [row for row in calibration_rows if row["split"] == split_name]
    experiments = sorted({row["experiment"] for row in rows})
    width, height = 1220, 760
    plot_left, plot_top, plot_size = 82, 100, 590
    svg = _svg_start(
        width,
        height,
        f"Probability calibration — {split_name}",
        "Each curve averages occupied equal-width probability bins across seeds; the dashed diagonal is perfect calibration.",
    )
    for tick in range(6):
        value = tick / 5
        x = plot_left + plot_size * value
        y = plot_top + plot_size * (1 - value)
        svg.append(
            f'<line class="grid" x1="{x:.1f}" y1="{plot_top}" '
            f'x2="{x:.1f}" y2="{plot_top + plot_size}"/>'
        )
        svg.append(
            f'<line class="grid" x1="{plot_left}" y1="{y:.1f}" '
            f'x2="{plot_left + plot_size}" y2="{y:.1f}"/>'
        )
        svg.append(_svg_text(x, plot_top + plot_size + 22, f"{value:.1f}", "tick", "middle"))
        svg.append(_svg_text(plot_left - 12, y + 4, f"{value:.1f}", "tick", "end"))
    svg.append(
        f'<line x1="{plot_left}" y1="{plot_top + plot_size}" '
        f'x2="{plot_left + plot_size}" y2="{plot_top}" stroke="#7b8794" '
        'stroke-width="1.5" stroke-dasharray="6 5"/>'
    )
    svg.append(
        _svg_text(plot_left + plot_size / 2, plot_top + plot_size + 52, "Mean predicted probability", "facet", "middle")
    )
    svg.append(
        f'<text class="facet" x="22" y="{plot_top + plot_size / 2}" '
        f'transform="rotate(-90 22 {plot_top + plot_size / 2})" text-anchor="middle">'
        "Observed positive rate</text>"
    )
    for experiment_index, experiment in enumerate(experiments):
        color = f"hsl({(experiment_index * 137.508) % 360:.1f},60%,40%)"
        experiment_rows = sorted(
            (row for row in rows if row["experiment"] == experiment),
            key=lambda row: row["mean_probability"],
        )
        if experiment_rows:
            points = " ".join(
                f'{plot_left + plot_size * float(row["mean_probability"]):.1f},'
                f'{plot_top + plot_size * (1 - float(row["observed_rate"])):.1f}'
                for row in experiment_rows
            )
            svg.append(
                f'<polyline points="{points}" fill="none" stroke="{color}" '
                'stroke-width="2" stroke-linejoin="round"/>'
            )
            for row in experiment_rows:
                x = plot_left + plot_size * float(row["mean_probability"])
                y = plot_top + plot_size * (1 - float(row["observed_rate"]))
                svg.append(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{color}" '
                    'stroke="white" stroke-width="0.8"/>'
                )
        legend_y = 105 + experiment_index * 28
        svg.append(
            f'<line x1="730" y1="{legend_y}" x2="760" y2="{legend_y}" '
            f'stroke="{color}" stroke-width="3"/>'
        )
        svg.append(_svg_text(770, legend_y + 4, experiment, "label"))
    svg.append("</svg>")
    path.write_text("\n".join(svg) + "\n")


def _write_html_report(
    path: Path,
    seeds: list[int],
    outputs: dict[str, Path],
    summary_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    primary_result: dict[str, Any] | None,
) -> None:
    images = [
        ("performance_validation", "OOD validation performance"),
        ("performance_test", "Held-out test performance"),
        ("paired_validation", "Paired effects on OOD validation"),
        ("paired_test", "Paired effects on held-out test"),
        ("context_validation", "Validation context sensitivity"),
        ("context_test", "Test context sensitivity"),
        ("hospital_validation", "Validation performance by hospital"),
        ("hospital_test", "Test performance by hospital"),
        ("brier_validation", "Validation Brier score"),
        ("brier_test", "Test Brier score"),
        ("calibration_validation", "Validation reliability diagram"),
        ("calibration_test", "Test reliability diagram"),
        ("morphology_match_plot", "Morphology donor matching audit"),
    ]
    image_sections = []
    for key, title in images:
        image_path = outputs.get(key)
        if image_path is not None:
            image_sections.append(
                f"<figure><h2>{html.escape(title)}</h2>"
                f'<img src="{html.escape(image_path.name)}" alt="{html.escape(title)}">'
                "</figure>"
            )
    summary_table_rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(row['experiment']))}</td>"
        f"<td>{html.escape(str(row['split']))}</td>"
        f"<td>{html.escape(str(row['metric']).upper())}</td>"
        f"<td>{_format_stat(row['mean'])}</td>"
        f"<td>{_format_stat(row['std'])}</td>"
        f"<td>{row['n_seeds']}</td>"
        "</tr>"
        for row in summary_rows
    )
    paired_table_rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(row['reference']))} vs. "
        f"{html.escape(str(row['comparison']))}</td>"
        f"<td>{html.escape(str(row['split']))}</td>"
        f"<td>{html.escape(str(row['metric']).upper())}</td>"
        f"<td>{float(row['mean_delta']):+.4f}</td>"
        f"<td>[{float(row['ci_95_lower']):+.4f}, {float(row['ci_95_upper']):+.4f}]</td>"
        f"<td>{row['bootstrap_replicates']}</td>"
        "</tr>"
        for row in paired_rows
    )
    csv_links = "".join(
        f'<a class="pill" href="{html.escape(output.name)}">{html.escape(name.replace("_", " "))}</a>'
        for name, output in outputs.items()
        if output.suffix == ".csv"
    )
    if primary_result is None:
        primary_section = (
            '<section class="card"><h2>Primary comparison</h2>'
            "<p>Not available: this run lacks one or more required frozen-encoder "
            "SimCLR/cross-hospital projection conditions, AUROC is undefined, or no valid "
            "slide-cluster bootstrap replicates were available.</p></section>"
        )
    else:
        primary_section = (
            '<section class="card"><h2>Primary comparison: validation AUROC interaction</h2>'
            "<p>Difference-in-differences for hospital-direction projection, comparing "
            "cross-hospital context-swapped SimCLR with ordinary SimCLR.</p>"
            f"<p><code>{html.escape(str(primary_result['formula']))}</code></p>"
            f"<p>Estimate: {float(primary_result['estimate']):+.4f}; paired 95% slide-cluster bootstrap "
            f"interval: [{float(primary_result['ci_95_lower']):+.4f}, "
            f"{float(primary_result['ci_95_upper']):+.4f}]; "
            f"seeds: {primary_result['n_seeds']}; valid replicates: "
            f"{primary_result['bootstrap_replicates']}.</p>"
            f"<p>{html.escape(str(primary_result['interpretation']))}</p></section>"
        )
    path.write_text(
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>Camelyon17 analysis report</title>"
        "<style>"
        "body{margin:0;background:#f3f6fa;color:#243247;font:15px/1.55 Inter,Segoe UI,Arial,sans-serif}"
        "main{max-width:1500px;margin:auto;padding:32px}"
        ".hero{background:linear-gradient(120deg,#102a43,#176b87);color:white;padding:32px;border-radius:18px}"
        ".hero p{max-width:900px;color:#e5edf3}.pill{display:inline-block;margin:4px;padding:7px 12px;"
        "background:#e8f1f7;color:#17516c;border-radius:999px;text-decoration:none}"
        "figure,.card{background:white;border:1px solid #e4e9ef;border-radius:14px;padding:20px;"
        "margin:20px 0;box-shadow:0 6px 20px #2432470c}figure img{width:100%;height:auto}"
        "h1{margin-top:0;font-size:30px}h2{font-size:19px;margin:0 0 12px}table{border-collapse:collapse;"
        "width:100%;font-size:13px}th,td{text-align:left;padding:8px;border-bottom:1px solid #e7ebf0}"
        "th{background:#f7f9fb} .note{font-size:13px;color:#5e6b7b}"
        "@media(max-width:700px){main{padding:12px}.hero{padding:22px}table{display:block;overflow:auto}}"
        "</style></head><body><main>"
        '<section class="hero"><h1>Camelyon17 cross-hospital analysis</h1>'
        f"<p>Seeds analyzed: {html.escape(', '.join(map(str, seeds)))}. "
        "All method comparisons use aligned predictions on the same held-out examples. "
        "The test hospital is for final reporting, not method selection.</p>"
        f'<p class="note">Seed-level points are shown directly; mean ± SD describes run variability. '
        f"Paired intervals resample seeds and whole held-out slide clusters, using the same slide draws "
        f"for every method. Replicates with undefined AUROC/AUPRC are excluded; their valid count is reported. "
        f"With one seed, intervals reflect slide resampling only and do not estimate seed variability.</p>"
        f"{csv_links}</section>"
        + primary_section
        + "".join(image_sections)
        + '<section class="card"><h2>Per-seed metric summary</h2><table><thead><tr>'
        "<th>Experiment</th><th>Split</th><th>Metric</th><th>Mean</th><th>SD</th><th>Seeds</th>"
        "</tr></thead><tbody>"
        + summary_table_rows
        + "</tbody></table></section>"
        + '<section class="card"><h2>Paired effects</h2><table><thead><tr>'
        "<th>Contrast</th><th>Split</th><th>Metric</th><th>Mean Δ</th>"
        "<th>Paired 95% cluster-bootstrap interval</th><th>Valid resamples</th>"
        "</tr></thead><tbody>"
        + paired_table_rows
        + "</tbody></table></section></main></body></html>\n"
    )


def summarize_runs(
    run_dirs: list[Path],
    output_dir: Path,
    bootstrap_replicates: int = 500,
    seed: int = 42,
) -> dict[str, Path]:
    """Validate runs and emit metrics, paired contrasts, hospital analyses, and a report."""
    if not run_dirs:
        raise ValueError("Provide at least one completed run directory.")
    if bootstrap_replicates < 1 or seed < 0:
        raise ValueError("Bootstrap replicate count must be positive and seed non-negative.")

    runs: list[tuple[int, Path, dict[str, Any]]] = []
    seen_seeds: set[int] = set()
    expected_configurations: dict[str, Any] | None = None
    expected_experiments: set[str] | None = None
    for run_dir in run_dirs:
        results_path = run_dir / "results.json"
        if not results_path.is_file():
            raise ValueError(f"Missing aggregated results file: {results_path}")
        result = json.loads(results_path.read_text())
        if result.get("dataset") != "Camelyon17-WILDS" or result.get("complete") is not True:
            raise ValueError(f"Run must be a complete Camelyon17-WILDS run: {run_dir}")
        run_seed = result.get("seed")
        if (
            not isinstance(run_seed, int)
            or isinstance(run_seed, bool)
            or run_seed < 0
            or run_seed in seen_seeds
        ):
            raise ValueError(
                f"Run seeds must be unique integers; invalid or repeated seed: {run_seed}"
            )
        seen_seeds.add(run_seed)

        configurations = _normalized_configurations(result)
        if expected_configurations is None:
            expected_configurations = configurations
        elif configurations != expected_configurations:
            raise ValueError("Runs have different experiment configurations.")
        experiments = result.get("experiments")
        if not isinstance(experiments, dict) or not experiments:
            raise ValueError(f"Run has no experiments: {run_dir}")
        experiment_names = set(experiments)
        if expected_experiments is None:
            expected_experiments = experiment_names
        elif experiment_names != expected_experiments:
            raise ValueError("Runs do not contain the same experiment families.")
        runs.append((run_seed, run_dir, experiments))

    runs.sort(key=lambda item: item[0])
    assert expected_experiments is not None
    predictions: dict[int, dict[str, dict[str, dict[str, np.ndarray]]]] = {}
    split_references: dict[str, dict[str, np.ndarray]] = {}
    for run_seed, run_dir, experiments in runs:
        predictions[run_seed] = {}
        for experiment_name, experiment in experiments.items():
            predictions[run_seed][experiment_name] = {}
            for split_name in SPLITS:
                values = _read_predictions(run_dir, experiment, split_name)
                split_reference = split_references.setdefault(split_name, values)
                _assert_aligned(
                    split_reference, values, f"{run_dir}/{experiment_name}/{split_name}"
                )
                predictions[run_seed][experiment_name][split_name] = values

    output_dir.mkdir(parents=True, exist_ok=True)
    per_seed_rows: list[dict[str, Any]] = []
    values_by_method: dict[tuple[str, str, str], list[float]] = {}
    for run_seed, _, _ in runs:
        for experiment_name in sorted(expected_experiments):
            for split_name in SPLITS:
                data = predictions[run_seed][experiment_name][split_name]
                metrics = binary_classification_metrics(data["labels"], data["probabilities"])
                per_seed_rows.append(
                    {
                        "seed": run_seed,
                        "experiment": experiment_name,
                        "split": split_name,
                        **metrics,
                    }
                )
                for metric in SUMMARY_METRICS:
                    value = metrics[metric]
                    if value is not None:
                        values_by_method.setdefault(
                            (experiment_name, split_name, metric), []
                        ).append(float(value))

    summary_rows: list[dict[str, Any]] = []
    for experiment_name in sorted(expected_experiments):
        for split_name in SPLITS:
            for metric in SUMMARY_METRICS:
                values = values_by_method.get((experiment_name, split_name, metric), [])
                summary_rows.append(
                    {
                        "experiment": experiment_name,
                        "split": split_name,
                        "metric": metric,
                        "n_seeds": len(values),
                        "mean": float(np.mean(values)) if values else None,
                        "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                    }
                )

    hospital_seed_rows: list[dict[str, Any]] = []
    hospital_values: dict[tuple[str, str, int, str], list[float]] = {}
    calibration_seed_rows: list[dict[str, Any]] = []
    calibration_values: dict[tuple[str, str, int], list[dict[str, float | int]]] = {}
    morphology_audit_rows: list[dict[str, Any]] = []
    morphology_hospital_rows: list[dict[str, Any]] = []
    context_rows: list[dict[str, Any]] = []
    context_values: dict[tuple[str, str, str], list[float]] = {}
    context_metric_names = {
        "mean_absolute_probability_change",
        "mean_feature_cosine_distance",
        "mean_hospital_direction_alignment",
    }
    for run_seed, _, experiments in runs:
        audits_by_variant: dict[str, dict[str, Any]] = {}
        for experiment_name, experiment in experiments.items():
            diagnostics = experiment.get("training_diagnostics", {})
            audit = diagnostics.get("morphology_match_audit")
            if audit is None:
                continue
            variant = str(experiment.get("pretraining_variant", experiment_name))
            if variant in audits_by_variant and audits_by_variant[variant] != audit:
                raise ValueError(f"Inconsistent morphology matching audits for {variant}, seed {run_seed}.")
            audits_by_variant[variant] = audit
        for variant, audit in sorted(audits_by_variant.items()):
            pair_count = int(audit["pair_count"])
            for donor_type in ("matched", "random"):
                distribution = audit[donor_type]
                morphology_audit_rows.append(
                    {
                        "seed": run_seed,
                        "variant": variant,
                        "donor_type": donor_type,
                        "pair_count": pair_count,
                        **distribution,
                        "mean_distance_reduction": float(audit["mean_distance_reduction"]),
                        "matched_better_fraction": float(audit["matched_better_fraction"]),
                    }
                )
            for pair in audit["hospital_pair_counts"]:
                morphology_hospital_rows.append(
                    {"seed": run_seed, "variant": variant, **pair}
                )
        for experiment_name, experiment in experiments.items():
            for split_name in SPLITS:
                data = predictions[run_seed][experiment_name][split_name]
                for bin_row in _calibration_bins(data["labels"], data["probabilities"]):
                    calibration_row = {
                        "seed": run_seed,
                        "experiment": experiment_name,
                        "split": split_name,
                        **bin_row,
                    }
                    calibration_seed_rows.append(calibration_row)
                    calibration_values.setdefault(
                        (experiment_name, split_name, int(bin_row["bin"])), []
                    ).append(bin_row)
                for hospital_id in np.unique(data["hospital_ids"]):
                    mask = data["hospital_ids"] == hospital_id
                    metrics = binary_classification_metrics(
                        data["labels"][mask],
                        data["probabilities"][mask],
                    )
                    for metric in SUMMARY_METRICS:
                        value = metrics[metric]
                        hospital_seed_rows.append(
                            {
                                "seed": run_seed,
                                "experiment": experiment_name,
                                "split": split_name,
                                "hospital_id": int(hospital_id),
                                "metric": metric,
                                "count": metrics["count"],
                                "positive_rate": metrics["positive_rate"],
                                "value": value,
                            }
                        )
                        if value is not None:
                            hospital_values.setdefault(
                                (experiment_name, split_name, int(hospital_id), metric), []
                            ).append(float(value))
                context_metrics = experiment[split_name].get("context_sensitivity", {})
                for metric in context_metric_names:
                    value = context_metrics.get(metric)
                    if isinstance(value, (int, float)) and np.isfinite(value):
                        context_rows.append(
                            {
                                "seed": run_seed,
                                "experiment": experiment_name,
                                "split": split_name,
                                "metric": metric,
                                "value": float(value),
                            }
                        )
                        context_values.setdefault((experiment_name, split_name, metric), []).append(
                            float(value)
                        )

    hospital_summary_rows = []
    hospital_groups = sorted(
        {
            (row["experiment"], row["split"], row["hospital_id"], row["metric"])
            for row in hospital_seed_rows
        }
    )
    for experiment_name, split_name, hospital_id, metric in hospital_groups:
        values = hospital_values.get((experiment_name, split_name, hospital_id, metric), [])
        hospital_summary_rows.append(
            {
                "experiment": experiment_name,
                "split": split_name,
                "hospital_id": hospital_id,
                "metric": metric,
                "n_seeds": len(values),
                "mean": float(np.mean(values)) if values else None,
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            }
        )
    context_summary_rows = [
        {
            "experiment": experiment_name,
            "split": split_name,
            "metric": metric,
            "n_seeds": len(values),
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        }
        for (experiment_name, split_name, metric), values in sorted(context_values.items())
    ]
    calibration_summary_rows = [
        {
            "experiment": experiment_name,
            "split": split_name,
            "bin": bin_index,
            "lower": bin_index / CALIBRATION_BIN_COUNT,
            "upper": (bin_index + 1) / CALIBRATION_BIN_COUNT,
            "n_seeds": len(values),
            "mean_count": float(np.mean([row["count"] for row in values])),
            "mean_probability": float(np.mean([row["mean_probability"] for row in values])),
            "observed_rate": float(np.mean([row["observed_rate"] for row in values])),
        }
        for (experiment_name, split_name, bin_index), values in sorted(calibration_values.items())
    ]
    morphology_summary_rows = []
    morphology_groups = sorted(
        {(row["variant"], row["donor_type"]) for row in morphology_audit_rows}
    )
    for variant, donor_type in morphology_groups:
        rows = [
            row
            for row in morphology_audit_rows
            if row["variant"] == variant and row["donor_type"] == donor_type
        ]
        morphology_summary_rows.append(
            {
                "variant": variant,
                "donor_type": donor_type,
                "n_seeds": len(rows),
                "pair_count": float(np.mean([row["pair_count"] for row in rows])),
                **{
                    statistic: float(np.mean([row[statistic] for row in rows]))
                    for statistic in ("mean", "q05", "q25", "median", "q75", "q95")
                },
                "mean_distance_reduction": float(
                    np.mean([row["mean_distance_reduction"] for row in rows])
                ),
                "matched_better_fraction": float(
                    np.mean([row["matched_better_fraction"] for row in rows])
                ),
            }
        )

    rng = np.random.default_rng(seed)
    difference_rows: list[dict[str, Any]] = []
    bootstrap_by_split = {
        split_name: _bootstrap_metric_distributions(
            [
                {
                    experiment_name: predictions[run_seed][experiment_name][split_name]
                    for experiment_name in sorted(expected_experiments)
                }
                for run_seed, _, _ in runs
            ],
            bootstrap_replicates,
            rng,
        )
        for split_name in SPLITS
    }
    primary_result = _primary_interaction(predictions, bootstrap_by_split)
    for reference_name, comparison_name in _comparison_pairs(expected_experiments):
        for split_name in SPLITS:
            for metric in METRICS:
                deltas = []
                for run_seed, _, _ in runs:
                    labels = predictions[run_seed][reference_name][split_name]["labels"]
                    reference_scores = predictions[run_seed][reference_name][split_name][
                        "probabilities"
                    ]
                    comparison_scores = predictions[run_seed][comparison_name][split_name][
                        "probabilities"
                    ]
                    reference_metric = binary_classification_metrics(labels, reference_scores)[
                        metric
                    ]
                    comparison_metric = binary_classification_metrics(labels, comparison_scores)[
                        metric
                    ]
                    if reference_metric is not None and comparison_metric is not None:
                        deltas.append(float(comparison_metric) - float(reference_metric))
                if not deltas:
                    continue
                reference_bootstrap = bootstrap_by_split[split_name][reference_name][metric]
                comparison_bootstrap = bootstrap_by_split[split_name][comparison_name][metric]
                if not len(reference_bootstrap) or len(reference_bootstrap) != len(
                    comparison_bootstrap
                ):
                    continue
                bootstrap_deltas = comparison_bootstrap - reference_bootstrap
                lower, upper = np.quantile(bootstrap_deltas, [0.025, 0.975])
                difference_rows.append(
                    {
                        "reference": reference_name,
                        "comparison": comparison_name,
                        "split": split_name,
                        "metric": metric,
                        "n_seeds": len(deltas),
                        "mean_delta": float(np.mean(deltas)),
                        "ci_95_lower": float(lower),
                        "ci_95_upper": float(upper),
                        "bootstrap_replicates": len(bootstrap_deltas),
                    }
                )

    per_seed_path = output_dir / "metrics_by_seed.csv"
    summary_path = output_dir / "metrics_summary.csv"
    differences_path = output_dir / "paired_differences.csv"
    hospital_seed_path = output_dir / "hospital_metrics_by_seed.csv"
    hospital_summary_path = output_dir / "hospital_metrics_summary.csv"
    context_path = output_dir / "context_sensitivity_by_seed.csv"
    context_summary_path = output_dir / "context_sensitivity_summary.csv"
    calibration_seed_path = output_dir / "calibration_bins_by_seed.csv"
    calibration_summary_path = output_dir / "calibration_bins_summary.csv"
    morphology_audit_path = output_dir / "morphology_match_quality.csv"
    morphology_summary_path = output_dir / "morphology_match_summary.csv"
    morphology_hospital_path = output_dir / "morphology_hospital_pairs.csv"
    primary_path = output_dir / "primary_comparison.csv"
    _write_csv(
        per_seed_path,
        [
            "seed",
            "experiment",
            "split",
            "count",
            "positive_rate",
            "auroc",
            "auprc",
            "brier_score",
        ],
        per_seed_rows,
    )
    _write_csv(
        summary_path,
        ["experiment", "split", "metric", "n_seeds", "mean", "std"],
        summary_rows,
    )
    _write_csv(
        differences_path,
        [
            "reference",
            "comparison",
            "split",
            "metric",
            "n_seeds",
            "mean_delta",
            "ci_95_lower",
            "ci_95_upper",
            "bootstrap_replicates",
        ],
        difference_rows,
    )
    _write_csv(
        hospital_seed_path,
        [
            "seed",
            "experiment",
            "split",
            "hospital_id",
            "metric",
            "count",
            "positive_rate",
            "value",
        ],
        hospital_seed_rows,
    )
    _write_csv(
        hospital_summary_path,
        ["experiment", "split", "hospital_id", "metric", "n_seeds", "mean", "std"],
        hospital_summary_rows,
    )
    _write_csv(
        context_path,
        ["seed", "experiment", "split", "metric", "value"],
        context_rows,
    )
    _write_csv(
        context_summary_path,
        ["experiment", "split", "metric", "n_seeds", "mean", "std"],
        context_summary_rows,
    )
    _write_csv(
        calibration_seed_path,
        [
            "seed",
            "experiment",
            "split",
            "bin",
            "lower",
            "upper",
            "count",
            "mean_probability",
            "observed_rate",
        ],
        calibration_seed_rows,
    )
    _write_csv(
        calibration_summary_path,
        [
            "experiment",
            "split",
            "bin",
            "lower",
            "upper",
            "n_seeds",
            "mean_count",
            "mean_probability",
            "observed_rate",
        ],
        calibration_summary_rows,
    )
    _write_csv(
        morphology_audit_path,
        [
            "seed",
            "variant",
            "donor_type",
            "pair_count",
            "mean",
            "q05",
            "q25",
            "median",
            "q75",
            "q95",
            "mean_distance_reduction",
            "matched_better_fraction",
        ],
        morphology_audit_rows,
    )
    _write_csv(
        morphology_summary_path,
        [
            "variant",
            "donor_type",
            "n_seeds",
            "pair_count",
            "mean",
            "q05",
            "q25",
            "median",
            "q75",
            "q95",
            "mean_distance_reduction",
            "matched_better_fraction",
        ],
        morphology_summary_rows,
    )
    _write_csv(
        morphology_hospital_path,
        ["seed", "variant", "source_hospital", "donor_hospital", "pair_count"],
        morphology_hospital_rows,
    )
    primary_rows = [primary_result] if primary_result is not None else []
    _write_csv(
        primary_path,
        [
            "split",
            "metric",
            "n_seeds",
            "estimate",
            "ci_95_lower",
            "ci_95_upper",
            "bootstrap_replicates",
            "formula",
            "interpretation",
        ],
        primary_rows,
    )

    outputs = {
        "per_seed": per_seed_path,
        "summary": summary_path,
        "paired_differences": differences_path,
        "hospital_by_seed": hospital_seed_path,
        "hospital_summary": hospital_summary_path,
        "context_by_seed": context_path,
        "context_summary": context_summary_path,
        "calibration_by_seed": calibration_seed_path,
        "calibration_summary": calibration_summary_path,
        "primary_comparison": primary_path,
        "morphology_match_quality": morphology_audit_path,
        "morphology_match_summary": morphology_summary_path,
        "morphology_hospital_pairs": morphology_hospital_path,
    }
    if morphology_summary_rows:
        morphology_plot_path = output_dir / "morphology-match-quality.svg"
        _plot_morphology_match_quality(morphology_plot_path, morphology_summary_rows)
        outputs["morphology_match_plot"] = morphology_plot_path
    for split_name in SPLITS:
        performance_path = output_dir / f"performance-{split_name}.svg"
        _plot_performance(
            performance_path, split_name, summary_rows, per_seed_rows, sorted(seen_seeds)
        )
        outputs[f"performance_{split_name}"] = performance_path
        paired_path = output_dir / f"paired-effects-{split_name}.svg"
        _plot_paired_effects(paired_path, split_name, difference_rows)
        outputs[f"paired_{split_name}"] = paired_path
        site_path = output_dir / f"hospital-performance-{split_name}.svg"
        _plot_site_performance(site_path, split_name, hospital_summary_rows, hospital_seed_rows)
        outputs[f"hospital_{split_name}"] = site_path
        brier_path = output_dir / f"brier-score-{split_name}.svg"
        _plot_brier_scores(
            brier_path,
            split_name,
            summary_rows,
            per_seed_rows,
            sorted(seen_seeds),
        )
        outputs[f"brier_{split_name}"] = brier_path
        calibration_path = output_dir / f"calibration-{split_name}.svg"
        _plot_reliability(calibration_path, split_name, calibration_summary_rows)
        outputs[f"calibration_{split_name}"] = calibration_path
        if any(row["split"] == split_name for row in context_summary_rows):
            context_plot_path = output_dir / f"context-sensitivity-{split_name}.svg"
            _plot_context_sensitivity(
                context_plot_path,
                split_name,
                context_rows,
                context_summary_rows,
                sorted(seen_seeds),
            )
            outputs[f"context_{split_name}"] = context_plot_path
    report_path = output_dir / "analysis-report.html"
    _write_html_report(
        report_path,
        sorted(seen_seeds),
        outputs,
        summary_rows,
        difference_rows,
        primary_result,
    )
    outputs["report"] = report_path
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    outputs = summarize_runs(
        args.run_dirs,
        args.output_dir,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
