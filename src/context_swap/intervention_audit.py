from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from context_swap.cue_reliance import _cue_views, _validate_official_split
from context_swap.data import (
    load_camelyon17,
    swap_context,
    swap_context_feathered,
)
from context_swap.mechanism import (
    _find_checkpoint,
    _load_checkpoint_model,
    _model_outputs,
)
from context_swap.seam_sensitivity import _select_paired_inputs
from context_swap.train import _resolve_device

MODELS = (
    "simclr-frozen",
    "simclr-hospital-projected",
    "cross-hospital-frozen",
    "cross-hospital-hospital-projected",
)
SUPPORTED_MODELS = (*MODELS, "cross-hospital-balanced")
CONDITIONS = (
    "original",
    "center_only",
    "context_only",
    "hard_swap",
    "feather_4px",
    "feather_8px",
)
FEATHER_WIDTHS = {"feather_4px": 4, "feather_8px": 8}
METRICS = ("auroc", "auprc", "brier_score", "mean_abs_probability_change")
ERROR_THRESHOLD = 0.5
PREDICTION_FIELDS = (
    "model",
    "condition",
    "feather_width_pixels",
    "training_seed",
    "analysis_seed",
    "split",
    "sample_id",
    "slide_id",
    "source_hospital",
    "label",
    "donor_hospital",
    "donor_sample_id",
    "donor_slide_id",
    "original_probability",
    "probability",
    "absolute_probability_change",
    "error_threshold",
    "original_error",
    "condition_error",
    "error_transition",
)


def _select_models(models: tuple[str, ...] | None) -> tuple[str, ...]:
    if models is None:
        return MODELS
    if not models or len(set(models)) != len(models):
        raise ValueError("Select one or more distinct model variants.")
    unsupported = set(models) - set(SUPPORTED_MODELS)
    if unsupported:
        raise ValueError(f"Unsupported model variants: {sorted(unsupported)}.")
    requested = set(models)
    return tuple(model for model in SUPPORTED_MODELS if model in requested)


def _models_in_rows(rows: list[dict[str, Any]]) -> tuple[str, ...]:
    present = {str(row["model"]) for row in rows}
    return tuple(model for model in SUPPORTED_MODELS if model in present)


def _prediction_probabilities(
    model: torch.nn.Module,
    images: list[torch.Tensor],
    device: torch.device,
) -> np.ndarray:
    if not images:
        raise ValueError("Cannot infer predictions for an empty image batch.")
    with torch.inference_mode():
        _, probabilities = _model_outputs(model, torch.stack(images), device)
    values = probabilities.detach().cpu().numpy().astype(np.float64, copy=False).reshape(-1)
    if len(values) != len(images):
        raise ValueError("Model prediction count does not match the input image count.")
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Model predictions must be finite probabilities in [0, 1].")
    return values


def _error_transition(original_error: int, condition_error: int) -> str:
    if original_error == 0 and condition_error == 1:
        return "newly_incorrect"
    if original_error == 1 and condition_error == 0:
        return "corrected"
    if original_error == 1:
        return "unchanged_incorrect"
    return "unchanged_correct"


def _assert_prediction_alignment(rows: list[dict[str, Any]]) -> None:
    references: dict[int, list[tuple[int, int, int, int, int]]] = {}
    for model in _models_in_rows(rows):
        for condition in CONDITIONS:
            for donor_hospital in sorted(
                {int(row["donor_hospital"]) for row in rows}
            ):
                selected = [
                    row
                    for row in rows
                    if row["model"] == model
                    and row["condition"] == condition
                    and int(row["donor_hospital"]) == donor_hospital
                ]
                if not selected:
                    raise ValueError(
                        f"No predictions for {model}/{condition}/hospital-{donor_hospital}."
                    )
                identities = [
                    (
                        int(row["sample_id"]),
                        int(row["slide_id"]),
                        int(row["label"]),
                        int(row["donor_hospital"]),
                        int(row["donor_sample_id"]),
                    )
                    for row in selected
                ]
                if len(set(identities)) != len(identities):
                    raise ValueError(
                        f"Duplicate paired predictions for "
                        f"{model}/{condition}/hospital-{donor_hospital}."
                    )
                reference = references.setdefault(donor_hospital, identities)
                if identities != reference:
                    raise ValueError(
                        f"Unaligned patch/donor pairs for "
                        f"{model}/{condition}/hospital-{donor_hospital}."
                    )


def _slide_bootstrap_weights(
    slide_ids: np.ndarray,
    replicates: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if replicates < 1:
        raise ValueError("Bootstrap replicate count must be positive.")
    unique_slides = np.unique(np.asarray(slide_ids, dtype=np.int64))
    if not unique_slides.size:
        raise ValueError("Cannot bootstrap an empty set of validation slides.")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(unique_slides), size=(replicates, len(unique_slides)))
    weights = np.zeros((replicates, len(unique_slides)), dtype=np.int64)
    for index, draw in enumerate(draws):
        weights[index] = np.bincount(draw, minlength=len(unique_slides))
    return unique_slides, weights


def _weighted_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    changes: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float | None]:
    if not (labels.shape == probabilities.shape == changes.shape == weights.shape):
        raise ValueError("Metric inputs and slide weights must align.")
    included = weights > 0
    if not included.any():
        return {metric: None for metric in METRICS}
    targets = labels[included]
    scores = probabilities[included]
    sample_weights = weights[included].astype(np.float64)
    return {
        "auroc": (
            float(roc_auc_score(targets, scores, sample_weight=sample_weights))
            if np.unique(targets).size == 2
            else None
        ),
        "auprc": (
            float(average_precision_score(targets, scores, sample_weight=sample_weights))
            if np.any(targets == 1)
            else None
        ),
        "brier_score": float(np.average(np.square(scores - targets), weights=sample_weights)),
        "mean_abs_probability_change": float(
            np.average(changes[included], weights=sample_weights)
        ),
    }


def _percentile_summary(
    estimate: float | None,
    replicates: list[float | None],
    requested_replicates: int,
) -> dict[str, float | int | None]:
    values = np.asarray([value for value in replicates if value is not None], dtype=np.float64)
    lower, upper = (
        np.quantile(values, [0.025, 0.975]).tolist()
        if estimate is not None and values.size
        else (None, None)
    )
    return {
        "estimate": estimate,
        "ci_95_lower": lower,
        "ci_95_upper": upper,
        "bootstrap_replicates": requested_replicates,
        "valid_replicates": int(values.size),
    }


def _write_metrics(
    output_dir: Path,
    rows: list[dict[str, Any]],
    bootstrap_replicates: int,
    seed: int,
) -> list[dict[str, Any]]:
    _assert_prediction_alignment(rows)
    models = _models_in_rows(rows)
    donor_hospitals = sorted({int(row["donor_hospital"]) for row in rows})
    reference_rows = [
        row
        for row in rows
        if row["model"] == models[0]
        and row["condition"] == "original"
        and int(row["donor_hospital"]) == donor_hospitals[0]
    ]
    labels = np.asarray([int(row["label"]) for row in reference_rows], dtype=np.int64)
    slides = np.asarray([int(row["slide_id"]) for row in reference_rows], dtype=np.int64)
    unique_slides, slide_weights = _slide_bootstrap_weights(
        slides, bootstrap_replicates, seed
    )
    slide_positions = np.searchsorted(unique_slides, slides)
    if not np.array_equal(unique_slides[slide_positions], slides):
        raise ValueError("Validation prediction slides do not match the bootstrap sample.")

    point: dict[tuple[str, str, int], dict[str, float | None]] = {}
    bootstrap: dict[
        tuple[str, str, int], dict[str, list[float | None]]
    ] = {}
    for model in models:
        for condition in CONDITIONS:
            for donor_hospital in donor_hospitals:
                selected = [
                    row
                    for row in rows
                    if row["model"] == model
                    and row["condition"] == condition
                    and int(row["donor_hospital"]) == donor_hospital
                ]
                condition_labels = np.asarray(
                    [int(row["label"]) for row in selected], dtype=np.int64
                )
                condition_slides = np.asarray(
                    [int(row["slide_id"]) for row in selected], dtype=np.int64
                )
                if not np.array_equal(condition_labels, labels) or not np.array_equal(
                    condition_slides, slides
                ):
                    raise ValueError("Labels or slide IDs differ between paired conditions.")
                probabilities = np.asarray(
                    [float(row["probability"]) for row in selected], dtype=np.float64
                )
                changes = np.asarray(
                    [float(row["absolute_probability_change"]) for row in selected],
                    dtype=np.float64,
                )
                key = (model, condition, donor_hospital)
                point[key] = _weighted_metrics(
                    labels,
                    probabilities,
                    changes,
                    np.ones(len(labels), dtype=np.int64),
                )
                bootstrap[key] = {metric: [] for metric in METRICS}
                for replicate_weights in slide_weights:
                    result = _weighted_metrics(
                        labels,
                        probabilities,
                        changes,
                        replicate_weights[slide_positions],
                    )
                    for metric in METRICS:
                        bootstrap[key][metric].append(result[metric])

    metric_fields = (
        "model",
        "condition",
        "donor_hospital",
        "metric",
        "estimate",
        "ci_95_lower",
        "ci_95_upper",
        "unique_source_slides",
        "source_count",
        "bootstrap_replicates",
        "valid_replicates",
    )
    metric_rows: list[dict[str, Any]] = []
    with (output_dir / "audit_metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=metric_fields)
        writer.writeheader()
        for model in models:
            for condition in CONDITIONS:
                for donor_hospital in donor_hospitals:
                    key = (model, condition, donor_hospital)
                    for metric in METRICS:
                        row = {
                            "model": model,
                            "condition": condition,
                            "donor_hospital": donor_hospital,
                            "metric": metric,
                            **_percentile_summary(
                                point[key][metric],
                                bootstrap[key][metric],
                                bootstrap_replicates,
                            ),
                            "unique_source_slides": len(unique_slides),
                            "source_count": len(labels),
                        }
                        writer.writerow(row)
                        metric_rows.append(row)

    paired_fields = (
        "model",
        "donor_hospital",
        "reference_condition",
        "comparison_condition",
        "metric",
        "estimate",
        "ci_95_lower",
        "ci_95_upper",
        "bootstrap_replicates",
        "valid_replicates",
    )
    with (output_dir / "paired_changes.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=paired_fields)
        writer.writeheader()
        for model in models:
            for donor_hospital in donor_hospitals:
                reference_key = (model, "original", donor_hospital)
                for condition in CONDITIONS[1:]:
                    comparison_key = (model, condition, donor_hospital)
                    for metric in METRICS:
                        reference_value = point[reference_key][metric]
                        comparison_value = point[comparison_key][metric]
                        estimate = (
                            comparison_value - reference_value
                            if reference_value is not None and comparison_value is not None
                            else None
                        )
                        differences = [
                            comparison_draw - reference_draw
                            if comparison_draw is not None and reference_draw is not None
                            else None
                            for reference_draw, comparison_draw in zip(
                                bootstrap[reference_key][metric],
                                bootstrap[comparison_key][metric],
                                strict=True,
                            )
                        ]
                        writer.writerow(
                            {
                                "model": model,
                                "donor_hospital": donor_hospital,
                                "reference_condition": "original",
                                "comparison_condition": condition,
                                "metric": metric,
                                **_percentile_summary(
                                    estimate, differences, bootstrap_replicates
                                ),
                            }
                        )
    return metric_rows


def _write_svg(output_path: Path, metric_rows: list[dict[str, Any]]) -> None:
    models = _models_in_rows(metric_rows)
    panel_rows = math.ceil(len(models) / 2)
    width = 1200
    legend_y = 72 + panel_rows * 330 + 20
    height = legend_y + 38
    colors = {0: "#2b6cb0", 3: "#c05621", 4: "#2f855a"}
    conditions = list(CONDITIONS)
    labels = {
        "original": "Original",
        "center_only": "Center only",
        "context_only": "Context only",
        "hard_swap": "Hard swap",
        "feather_4px": "4 px feather",
        "feather_8px": "8 px feather",
    }
    panel_width, panel_height = 540, 300
    pieces = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="white"/>',
        (
            '<text x="600" y="28" text-anchor="middle" font-family="sans-serif" '
            'font-size="19">Matched context interventions on the official validation split</text>'
        ),
    ]
    for model_index, model in enumerate(models):
        column, row_index = model_index % 2, model_index // 2
        left, top = 80 + column * 580, 72 + row_index * 330
        plot_left, plot_top = left + 52, top + 32
        plot_width, plot_height = panel_width - 75, panel_height - 82
        pieces.append(
            f'<text x="{left + panel_width / 2:.1f}" y="{top + 15}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="14">{html.escape(model)}</text>'
        )
        for tick in range(6):
            value = tick / 5
            y = plot_top + plot_height * (1 - value)
            pieces.extend(
                (
                    (
                        f'<line x1="{plot_left}" y1="{y:.1f}" '
                        f'x2="{plot_left + plot_width}" y2="{y:.1f}" stroke="#dddddd"/>'
                    ),
                    (
                        f'<text x="{plot_left - 8}" y="{y + 4:.1f}" text-anchor="end" '
                        f'font-family="sans-serif" font-size="10">{value:.1f}</text>'
                    ),
                )
            )
        x_positions = np.linspace(plot_left + 12, plot_left + plot_width - 12, len(conditions))
        for donor_hospital in sorted(colors):
            points: list[str] = []
            for condition_index, condition in enumerate(conditions):
                result = next(
                    (
                        item
                        for item in metric_rows
                        if item["model"] == model
                        and item["condition"] == condition
                        and int(item["donor_hospital"]) == donor_hospital
                        and item["metric"] == "auroc"
                    ),
                    None,
                )
                if result is None or result["estimate"] is None:
                    continue
                x = x_positions[condition_index] + (donor_hospital - 3) * 2
                y = plot_top + plot_height * (1 - float(result["estimate"]))
                lower, upper = result["ci_95_lower"], result["ci_95_upper"]
                if lower is not None and upper is not None:
                    y1 = plot_top + plot_height * (1 - float(upper))
                    y2 = plot_top + plot_height * (1 - float(lower))
                    pieces.append(
                        f'<line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y2:.1f}" '
                        f'stroke="{colors[donor_hospital]}" stroke-width="1.5"/>'
                    )
                points.append(f"{x:.1f},{y:.1f}")
                pieces.append(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" '
                    f'fill="{colors[donor_hospital]}"/>'
                )
            if points:
                pieces.append(
                    f'<polyline points="{" ".join(points)}" fill="none" '
                    f'stroke="{colors[donor_hospital]}" stroke-width="1.5"/>'
                )
        for index, condition in enumerate(conditions):
            pieces.append(
                f'<text x="{x_positions[index]:.1f}" y="{plot_top + plot_height + 18}" '
                f'text-anchor="middle" font-family="sans-serif" font-size="9">'
                f'{html.escape(labels[condition])}</text>'
            )
        pieces.append(
            f'<text x="{plot_left - 42}" y="{plot_top + plot_height / 2:.1f}" '
            f'text-anchor="middle" transform="rotate(-90 {plot_left - 42} '
            f'{plot_top + plot_height / 2:.1f})" font-family="sans-serif" font-size="11">'
            "Validation AUROC (slide-bootstrap 95% CI)</text>"
        )
    for index, donor_hospital in enumerate(sorted(colors)):
        x = 420 + index * 130
        pieces.extend(
            (
                (
                    f'<line x1="{x}" y1="{legend_y}" x2="{x + 20}" y2="{legend_y}" '
                    f'stroke="{colors[donor_hospital]}" stroke-width="3"/>'
                ),
                (
                    f'<text x="{x + 26}" y="{legend_y + 4}" font-family="sans-serif" '
                    f'font-size="11">Donor hospital {donor_hospital}</text>'
                ),
            )
        )
    pieces.extend(
        (
            (
                f'<text x="600" y="{legend_y + 18}" text-anchor="middle" font-family="sans-serif" '
                'font-size="10">Mean-filled views are artificial perturbations; intervals '
                'describe sampled-slide uncertainty only.</text>'
            ),
            "</svg>",
        )
    )
    output_path.write_text("\n".join(pieces) + "\n")


def run_intervention_audit(
    data_dir: Path,
    run_dir: Path,
    output_dir: Path,
    sample_count: int = 512,
    batch_size: int = 64,
    device_name: str = "auto",
    bootstrap_replicates: int = 500,
    seed: int = 42,
    models: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Compare cue masks and context-swap seams on identical validation pairs."""
    if sample_count < 0:
        raise ValueError("Sample count must be non-negative; zero selects the full split.")
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    if bootstrap_replicates < 1:
        raise ValueError("Bootstrap replicate count must be positive.")
    if seed < 0:
        raise ValueError("Analysis seed must be non-negative.")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing output directory: {output_dir}")
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")

    selected_models = _select_models(models)
    checkpoints = {name: _find_checkpoint(run_dir, name) for name in selected_models}
    training_seeds: dict[str, int] = {}
    for model_name, (checkpoint_path, checkpoint) in checkpoints.items():
        if checkpoint.get("variant") != model_name:
            raise ValueError(f"Checkpoint variant does not match {model_name}: {checkpoint_path}")
        if not isinstance(checkpoint.get("seed"), int):
            raise TypeError(f"Checkpoint has no integer training seed: {checkpoint_path}")
        training_seeds[model_name] = int(checkpoint["seed"])
    if len(set(training_seeds.values())) != 1:
        raise ValueError("Intervention audit checkpoints have different training seeds.")
    training_seed = training_seeds[selected_models[0]]

    splits = load_camelyon17(data_dir, download=False)
    _validate_official_split(splits)
    source, donors = splits.validation, splits.train
    paired_inputs = _select_paired_inputs(source, donors, sample_count, seed)
    device = _resolve_device(device_name)
    output_dir.mkdir(parents=True)

    metadata: dict[str, Any] = {
        "analysis": "matched cue-mask and context-swap intervention audit",
        "models": list(selected_models),
        "non_factorial_models": [
            model for model in selected_models if model == "cross-hospital-balanced"
        ],
        "model_comparison_scope": (
            "Intervention-condition contrasts are estimated within each model; "
            "the balanced classifier is not a projection-factorial cell."
        ),
        "checkpoints": {
            model_name: str(path) for model_name, (path, _) in checkpoints.items()
        },
        "training_seed": training_seed,
        "analysis_seed": seed,
        "split": "official WILDS validation hospital 1",
        "training_donor_hospitals": sorted(set(donors.hospital_ids)),
        "sample_count": len({pair.source_index for pair in paired_inputs}),
        "paired_source_donor_count": len(paired_inputs),
        "conditions": {
            "original": "unmodified validation image",
            "center_only": (
                "preserve the 32x32 center; fill the surrounding ring with the "
                "visible center's per-channel mean"
            ),
            "context_only": (
                "preserve the surrounding ring; fill the 32x32 center with the "
                "visible ring's per-channel mean"
            ),
            "hard_swap": "preserve the center and replace the outer ring with a training donor",
            "feather_4px": "hard swap with a 4-pixel feathered boundary",
            "feather_8px": "hard swap with an 8-pixel feathered boundary",
        },
        "donor_sampling": (
            "one donor per selected validation source and training hospital; "
            "same donor pairs are reused across all models and conditions; "
            "donor labels are not used"
        ),
        "bootstrap": {
            "replicates": bootstrap_replicates,
            "seed": seed,
            "cluster": "validation slide",
            "paired_across": ["models", "conditions", "donor hospitals", "source-donor pairs"],
        },
        "device": str(device),
        "training_performed": False,
        "test_split_used": False,
        "interpretation": (
            "Mean-filled views are artificial perturbations; feathering comparisons "
            "diagnose sensitivity to the swap boundary and do not establish causality."
        ),
        "outputs": {
            "predictions": "predictions.csv",
            "metrics": "audit_metrics.csv",
            "paired_changes": "paired_changes.csv",
            "figure": "intervention_audit.svg",
        },
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )

    prediction_rows: list[dict[str, Any]] = []
    for model_name, (_, checkpoint) in checkpoints.items():
        model = _load_checkpoint_model(checkpoint, device)
        for start in range(0, len(paired_inputs), batch_size):
            pair_chunk = paired_inputs[start : start + batch_size]
            source_batch = [source[pair.source_index][0] for pair in pair_chunk]
            donor_batch = [donors[pair.donor_index][0] for pair in pair_chunk]
            cue_batches = [_cue_views(image) for image in source_batch]
            condition_images: dict[str, list[torch.Tensor]] = {
                "original": source_batch,
                "center_only": [views["center_only"] for views in cue_batches],
                "context_only": [views["context_only"] for views in cue_batches],
                "hard_swap": [
                    swap_context(source_image, donor_image)
                    for source_image, donor_image in zip(source_batch, donor_batch, strict=True)
                ],
                **{
                    condition: [
                        swap_context_feathered(source_image, donor_image, width)
                        for source_image, donor_image in zip(
                            source_batch, donor_batch, strict=True
                        )
                    ]
                    for condition, width in FEATHER_WIDTHS.items()
                },
            }
            probabilities = {
                condition: _prediction_probabilities(model, images, device)
                for condition, images in condition_images.items()
            }
            for pair_index, pair in enumerate(pair_chunk):
                _, label, source_hospital = source[pair.source_index]
                donor_hospital = donors.hospital_ids[pair.donor_index]
                if donor_hospital != pair.donor_hospital:
                    raise ValueError("Selected donor hospital changed during inference.")
                original_probability = float(probabilities["original"][pair_index])
                original_error = int((original_probability >= ERROR_THRESHOLD) != bool(label))
                for condition in CONDITIONS:
                    probability = float(probabilities[condition][pair_index])
                    condition_error = int((probability >= ERROR_THRESHOLD) != bool(label))
                    prediction_rows.append(
                        {
                            "model": model_name,
                            "condition": condition,
                            "feather_width_pixels": FEATHER_WIDTHS.get(condition, 0),
                            "training_seed": training_seed,
                            "analysis_seed": seed,
                            "split": "validation",
                            "sample_id": source.sample_ids[pair.source_index],
                            "slide_id": source.slide_ids[pair.source_index],
                            "source_hospital": source_hospital,
                            "label": label,
                            "donor_hospital": donor_hospital,
                            "donor_sample_id": donors.sample_ids[pair.donor_index],
                            "donor_slide_id": donors.slide_ids[pair.donor_index],
                            "original_probability": original_probability,
                            "probability": probability,
                            "absolute_probability_change": abs(
                                probability - original_probability
                            ),
                            "error_threshold": ERROR_THRESHOLD,
                            "original_error": original_error,
                            "condition_error": condition_error,
                            "error_transition": _error_transition(
                                original_error, condition_error
                            ),
                        }
                    )

    with (output_dir / "predictions.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(prediction_rows)
    _assert_prediction_alignment(prediction_rows)
    metric_rows = _write_metrics(
        output_dir, prediction_rows, bootstrap_replicates, seed
    )
    _write_svg(output_dir / "intervention_audit.svg", metric_rows)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare mean-filled cue views and hard/feathered context swaps "
            "on matched validation patches."
        )
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--sample-count",
        type=int,
        default=512,
        help="Validation source count; use 0 for the full split.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=SUPPORTED_MODELS,
        help="Checkpoint variants to analyze; defaults to the original four projection-study models.",
    )
    args = parser.parse_args()
    metadata = run_intervention_audit(
        args.data_dir,
        args.run_dir,
        args.output_dir,
        sample_count=args.sample_count,
        batch_size=args.batch_size,
        device_name=args.device,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
        models=None if args.models is None else tuple(args.models),
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
