from __future__ import annotations

import argparse
import csv
import html
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from context_swap.data import CENTER_SIZE, CamelyonSplits, load_camelyon17
from context_swap.mechanism import (
    _find_checkpoint,
    _load_checkpoint_model,
    _model_outputs,
)
from context_swap.train import _resolve_device

MODELS = (
    "simclr-frozen",
    "simclr-hospital-projected",
    "cross-hospital-frozen",
    "cross-hospital-hospital-projected",
)
SUPPORTED_MODELS = (*MODELS, "cross-hospital-balanced")
CONDITIONS = ("original", "center_only", "context_only")
METRICS = ("auroc", "auprc", "brier_score", "mean_abs_probability_change")
ERROR_TRANSITIONS = (
    "corrected",
    "newly_incorrect",
    "unchanged_correct",
    "unchanged_incorrect",
)
ERROR_THRESHOLD = 0.5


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

PREDICTION_FIELDS = (
    "model",
    "condition",
    "training_seed",
    "analysis_seed",
    "split",
    "sample_id",
    "slide_id",
    "source_hospital",
    "label",
    "original_probability",
    "probability",
    "absolute_probability_change",
    "error_threshold",
    "original_error",
    "condition_error",
    "error_transition",
)


def _cue_views(image: torch.Tensor) -> dict[str, torch.Tensor]:
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError(f"Expected an RGB CHW image, got shape {tuple(image.shape)}.")
    if not image.is_floating_point() or not torch.isfinite(image).all():
        raise ValueError("Cue-reliance views require finite floating-point image values.")
    height, width = image.shape[1:]
    if height != width or CENTER_SIZE > height or CENTER_SIZE % 2:
        raise ValueError("Expected a square image large enough for the fixed center mask.")

    start = (height - CENTER_SIZE) // 2
    end = start + CENTER_SIZE
    center_mask = torch.zeros((height, width), dtype=torch.bool, device=image.device)
    center_mask[start:end, start:end] = True
    context_mask = ~center_mask

    center_mean = image[:, center_mask].mean(dim=1)
    context_mean = image[:, context_mask].mean(dim=1)
    center_only = image.clone()
    center_only[:, context_mask] = center_mean[:, None]
    context_only = image.clone()
    context_only[:, center_mask] = context_mean[:, None]
    return {
        "original": image,
        "center_only": center_only,
        "context_only": context_only,
    }


def _select_validation_indices(
    source_count: int,
    sample_count: int,
    seed: int,
) -> list[int]:
    if sample_count < 0:
        raise ValueError("Sample count must be non-negative; zero selects the full split.")
    if seed < 0:
        raise ValueError("Analysis seed must be non-negative.")
    if source_count < 1:
        raise ValueError("The validation split must contain at least one source image.")
    selected_count = source_count if sample_count == 0 else min(sample_count, source_count)
    if selected_count == source_count:
        return list(range(source_count))
    return random.Random(seed).sample(range(source_count), selected_count)


def _validate_official_split(splits: CamelyonSplits) -> None:
    training_hospitals = set(splits.train.hospital_ids)
    validation_hospitals = set(splits.validation.hospital_ids)
    if training_hospitals != {0, 3, 4} or validation_hospitals != {1}:
        raise ValueError(
            "Cue-reliance analysis requires the official split: training hospitals "
            f"0/3/4 and validation hospital 1; received "
            f"{sorted(training_hospitals)} and {sorted(validation_hospitals)}."
        )


def _validate_prediction_alignment(rows: list[dict[str, Any]]) -> None:
    reference: list[tuple[int, int, int, int]] | None = None
    for model in _models_in_rows(rows):
        for condition in CONDITIONS:
            selected = [
                row for row in rows if row["model"] == model and row["condition"] == condition
            ]
            if not selected:
                raise ValueError(f"No prediction rows for {model}/{condition}.")
            identities = [
                (
                    int(row["sample_id"]),
                    int(row["slide_id"]),
                    int(row["source_hospital"]),
                    int(row["label"]),
                )
                for row in selected
            ]
            if len(set(identities)) != len(identities):
                raise ValueError(f"Duplicate validation predictions for {model}/{condition}.")
            if reference is None:
                reference = identities
            elif identities != reference:
                raise ValueError(
                    f"Unaligned validation predictions for {model}/{condition}; "
                    "paired comparisons are invalid."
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
        "mean_abs_probability_change": float(np.average(changes[included], weights=sample_weights)),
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


def _write_metric_outputs(
    output_dir: Path,
    rows: list[dict[str, Any]],
    bootstrap_replicates: int,
    seed: int,
) -> list[dict[str, Any]]:
    _validate_prediction_alignment(rows)
    models = _models_in_rows(rows)
    reference = [
        row for row in rows if row["model"] == models[0] and row["condition"] == "original"
    ]
    labels = np.asarray([int(row["label"]) for row in reference], dtype=np.int64)
    slides = np.asarray([int(row["slide_id"]) for row in reference], dtype=np.int64)
    unique_slides, slide_weights = _slide_bootstrap_weights(slides, bootstrap_replicates, seed)
    slide_positions = np.searchsorted(unique_slides, slides)
    if not np.array_equal(unique_slides[slide_positions], slides):
        raise ValueError("Validation prediction slides do not match the bootstrap sample.")

    point: dict[str, dict[str, dict[str, float | None]]] = {}
    bootstrap: dict[str, dict[str, dict[str, list[float | None]]]] = {}
    for model in models:
        point[model] = {}
        bootstrap[model] = {}
        for condition in CONDITIONS:
            selected = [
                row for row in rows if row["model"] == model and row["condition"] == condition
            ]
            condition_labels = np.asarray([int(row["label"]) for row in selected], dtype=np.int64)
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
            point[model][condition] = _weighted_metrics(
                labels,
                probabilities,
                changes,
                np.ones(len(labels), dtype=np.int64),
            )
            bootstrap[model][condition] = {metric: [] for metric in METRICS}
            for replicate_weights in slide_weights:
                result = _weighted_metrics(
                    labels,
                    probabilities,
                    changes,
                    replicate_weights[slide_positions],
                )
                for metric in METRICS:
                    bootstrap[model][condition][metric].append(result[metric])

    metric_rows: list[dict[str, Any]] = []
    with (output_dir / "cue_metrics.csv").open("w", newline="") as file:
        fields = (
            "model",
            "condition",
            "metric",
            "estimate",
            "ci_95_lower",
            "ci_95_upper",
            "unique_source_slides",
            "source_count",
            "bootstrap_replicates",
            "valid_replicates",
        )
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for model in models:
            for condition in CONDITIONS:
                for metric in METRICS:
                    summary = _percentile_summary(
                        point[model][condition][metric],
                        bootstrap[model][condition][metric],
                        bootstrap_replicates,
                    )
                    row = {
                        "model": model,
                        "condition": condition,
                        "metric": metric,
                        **summary,
                        "unique_source_slides": len(unique_slides),
                        "source_count": len(labels),
                    }
                    writer.writerow(row)
                    metric_rows.append(row)

    with (output_dir / "cue_paired_changes.csv").open("w", newline="") as file:
        fields = (
            "model",
            "reference_condition",
            "comparison_condition",
            "metric",
            "estimate",
            "ci_95_lower",
            "ci_95_upper",
            "bootstrap_replicates",
            "valid_replicates",
        )
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for model in models:
            for condition in CONDITIONS[1:]:
                for metric in METRICS:
                    reference_value = point[model]["original"][metric]
                    comparison_value = point[model][condition][metric]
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
                            bootstrap[model]["original"][metric],
                            bootstrap[model][condition][metric],
                            strict=True,
                        )
                    ]
                    row = {
                        "model": model,
                        "reference_condition": "original",
                        "comparison_condition": condition,
                        "metric": metric,
                        **_percentile_summary(estimate, differences, bootstrap_replicates),
                    }
                    writer.writerow(row)
    return metric_rows


def _error_transition(original_error: int, condition_error: int) -> str:
    if original_error == 0 and condition_error == 1:
        return "newly_incorrect"
    if original_error == 1 and condition_error == 0:
        return "corrected"
    return "unchanged_incorrect" if original_error else "unchanged_correct"


def _write_error_transition_outputs(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    grouped: dict[tuple[str, str, int], Counter[str]] = defaultdict(Counter)
    slide_grouped: dict[tuple[str, str, int, int], Counter[str]] = defaultdict(Counter)
    for row in rows:
        key = (
            str(row["model"]),
            str(row["condition"]),
            int(row["label"]),
            int(row["slide_id"]),
        )
        transition = str(row["error_transition"])
        grouped[key[:3]][transition] += 1
        slide_grouped[key][transition] += 1

    def write(path: Path, include_slide: bool) -> None:
        fields = (
            (
                "model",
                "condition",
                "label",
                "slide_id",
                "transition",
                "count",
                "denominator",
                "rate",
            )
            if include_slide
            else ("model", "condition", "label", "transition", "count", "denominator", "rate")
        )
        counters = slide_grouped if include_slide else grouped
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for key, counts in sorted(counters.items()):
                model, condition, label = key[:3]
                slide_id = key[3] if include_slide else None
                denominator = sum(counts.values())
                for transition in ERROR_TRANSITIONS:
                    row = {
                        "model": model,
                        "condition": condition,
                        "label": label,
                        "transition": transition,
                        "count": counts[transition],
                        "denominator": denominator,
                        "rate": counts[transition] / denominator if denominator else 0.0,
                    }
                    if include_slide:
                        row["slide_id"] = slide_id
                    writer.writerow(row)

    write(output_dir / "error_transitions.csv", include_slide=False)
    write(output_dir / "slide_error_transitions.csv", include_slide=True)


def _write_svg(output_path: Path, metric_rows: list[dict[str, Any]]) -> None:
    models = _models_in_rows(metric_rows)
    width, height = 1000, 610
    left, top, plot_width, plot_height = 105, 55, 820, 390
    conditions = ("original", "center_only", "context_only")
    labels = {"original": "Original", "center_only": "Center only", "context_only": "Context only"}
    colors = {
        "simclr-frozen": "#2b6cb0",
        "simclr-hospital-projected": "#63b3ed",
        "cross-hospital-frozen": "#c05621",
        "cross-hospital-hospital-projected": "#ed8936",
        "cross-hospital-balanced": "#6a1b9a",
    }
    x_positions = np.linspace(left + 70, left + plot_width - 70, len(conditions))
    pieces = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="white"/>',
        (
            '<text x="500" y="28" text-anchor="middle" font-family="sans-serif" '
            'font-size="18">Official validation AUROC under cue ablation</text>'
        ),
    ]
    for tick in range(6):
        value = tick / 5
        y = top + plot_height * (1 - value)
        pieces.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" '
            f'y2="{y:.1f}" stroke="#dddddd"/>'
        )
        pieces.append(
            f'<text x="{left - 12}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="12">{value:.1f}</text>'
        )
    pieces.extend(
        (
            (
                f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" '
                'stroke="#333333"/>'
            ),
            (
                f'<line x1="{left}" y1="{top + plot_height}" '
                f'x2="{left + plot_width}" y2="{top + plot_height}" stroke="#333333"/>'
            ),
            (
                f'<text x="24" y="{top + plot_height / 2}" text-anchor="middle" '
                f'transform="rotate(-90 24 {top + plot_height / 2})" '
                'font-family="sans-serif" font-size="13">AUROC (slide-bootstrap 95% CI)</text>'
            ),
        )
    )
    for x, condition in zip(x_positions, conditions, strict=True):
        pieces.append(
            f'<text x="{x:.1f}" y="{top + plot_height + 24}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="13">{labels[condition]}</text>'
        )
    for model_index, model in enumerate(models):
        points: list[str] = []
        for condition_index, condition in enumerate(conditions):
            row = next(
                (
                    item
                    for item in metric_rows
                    if item["model"] == model
                    and item["condition"] == condition
                    and item["metric"] == "auroc"
                ),
                None,
            )
            if row is None or row["estimate"] is None:
                continue
            x = x_positions[condition_index] + (model_index - (len(models) - 1) / 2) * 11
            y = top + plot_height * (1 - float(row["estimate"]))
            lower, upper = row["ci_95_lower"], row["ci_95_upper"]
            if lower is not None and upper is not None:
                y1 = top + plot_height * (1 - float(upper))
                y2 = top + plot_height * (1 - float(lower))
                pieces.append(
                    f'<line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y2:.1f}" '
                    f'stroke="{colors[model]}" stroke-width="2"/>'
                )
            points.append(f"{x:.1f},{y:.1f}")
            pieces.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{colors[model]}"/>')
        if points:
            pieces.append(
                f'<polyline points="{" ".join(points)}" fill="none" '
                f'stroke="{colors[model]}" stroke-width="2"/>'
            )
    for index, model in enumerate(models):
        x = left + 55 + (index % 2) * 390
        y = top + plot_height + 65 + (index // 2) * 24
        pieces.append(
            f'<line x1="{x}" y1="{y}" x2="{x + 25}" y2="{y}" '
            f'stroke="{colors[model]}" stroke-width="3"/>'
        )
        pieces.append(
            f'<text x="{x + 33}" y="{y + 4}" font-family="sans-serif" '
            f'font-size="12">{html.escape(model)}</text>'
        )
    pieces.extend(
        (
            (
                '<text x="500" y="590" text-anchor="middle" font-family="sans-serif" '
                'font-size="11">Masked views use per-image channel means as neutral fills; '
                "interpret as cue-reliance perturbations, not natural-image performance.</text>"
            ),
            "</svg>",
        )
    )
    output_path.write_text("\n".join(pieces) + "\n")


def run_cue_reliance(
    data_dir: Path,
    run_dir: Path,
    output_dir: Path,
    sample_count: int = 512,
    batch_size: int = 64,
    device_name: str = "auto",
    bootstrap_replicates: int = 500,
    seed: int | None = None,
    models: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Evaluate tumor-cue reliance on paired official-validation views without training."""
    if sample_count < 0:
        raise ValueError("Sample count must be non-negative; zero selects the full split.")
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    if bootstrap_replicates < 1:
        raise ValueError("Bootstrap replicate count must be positive.")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing output directory: {output_dir}")
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")

    selected_models = _select_models(models)
    checkpoints = {model: _find_checkpoint(run_dir, model) for model in selected_models}
    training_seeds: dict[str, int] = {}
    for model_name, (_, checkpoint) in checkpoints.items():
        if checkpoint.get("variant") != model_name:
            raise ValueError(f"Checkpoint variant does not match {model_name}.")
        model_seed = checkpoint.get("seed")
        if isinstance(model_seed, bool) or not isinstance(model_seed, int):
            raise TypeError(f"Checkpoint for {model_name} must contain an integer seed.")
        training_seeds[model_name] = model_seed
    if len(set(training_seeds.values())) != 1:
        raise ValueError("Primary cue-reliance checkpoints have different training seeds.")
    training_seed = training_seeds[selected_models[0]]
    analysis_seed = training_seed if seed is None else seed
    if analysis_seed < 0:
        raise ValueError("Analysis seed must be non-negative.")

    splits = load_camelyon17(data_dir, download=False)
    _validate_official_split(splits)
    source = splits.validation
    selected_indices = _select_validation_indices(len(source), sample_count, analysis_seed)
    device = _resolve_device(device_name)
    output_dir.mkdir(parents=True)

    rows: list[dict[str, Any]] = []
    for model_name, (_, checkpoint) in checkpoints.items():
        model = _load_checkpoint_model(checkpoint, device)
        for batch_start in range(0, len(selected_indices), batch_size):
            batch_indices = selected_indices[batch_start : batch_start + batch_size]
            source_batch = [source[index] for index in batch_indices]
            labels = [item[1] for item in source_batch]
            views = [_cue_views(item[0]) for item in source_batch]
            original_probabilities: np.ndarray | None = None
            condition_probabilities: dict[str, np.ndarray] = {}
            for condition in CONDITIONS:
                images = torch.stack([view[condition] for view in views])
                _, probabilities = _model_outputs(model, images, device)
                values = (
                    probabilities.detach().cpu().numpy().astype(np.float64, copy=False).reshape(-1)
                )
                if len(values) != len(batch_indices):
                    raise ValueError("Model prediction count does not match the validation batch.")
                if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
                    raise ValueError("Model predictions must be finite probabilities in [0, 1].")
                condition_probabilities[condition] = values
                if condition == "original":
                    original_probabilities = values
            if original_probabilities is None:
                raise RuntimeError("The original validation predictions were not computed.")

            for condition in CONDITIONS:
                probabilities = condition_probabilities[condition]
                for batch_position, source_index in enumerate(batch_indices):
                    label = int(labels[batch_position])
                    original_error = int(
                        (original_probabilities[batch_position] >= ERROR_THRESHOLD) != bool(label)
                    )
                    condition_error = int(
                        (probabilities[batch_position] >= ERROR_THRESHOLD) != bool(label)
                    )
                    rows.append(
                        {
                            "model": model_name,
                            "condition": condition,
                            "training_seed": training_seed,
                            "analysis_seed": analysis_seed,
                            "split": "validation",
                            "sample_id": source.sample_ids[source_index],
                            "slide_id": source.slide_ids[source_index],
                            "source_hospital": source.hospital_ids[source_index],
                            "label": label,
                            "original_probability": float(original_probabilities[batch_position]),
                            "probability": float(probabilities[batch_position]),
                            "absolute_probability_change": float(
                                abs(
                                    probabilities[batch_position]
                                    - original_probabilities[batch_position]
                                )
                            ),
                            "error_threshold": ERROR_THRESHOLD,
                            "original_error": original_error,
                            "condition_error": condition_error,
                            "error_transition": _error_transition(original_error, condition_error),
                        }
                    )
        del model

    _validate_prediction_alignment(rows)
    with (output_dir / "predictions.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    metric_rows = _write_metric_outputs(output_dir, rows, bootstrap_replicates, analysis_seed)
    _write_error_transition_outputs(output_dir, rows)
    _write_svg(output_dir / "cue_reliance.svg", metric_rows)
    metadata: dict[str, Any] = {
        "analysis": "official-split cue-reliance inference",
        "models": list(selected_models),
        "non_factorial_models": [
            model for model in selected_models if model == "cross-hospital-balanced"
        ],
        "model_comparison_scope": (
            "Condition contrasts are estimated within each model. "
            "The balanced classifier is not a cell in the four-model projection factorial."
        ),
        "conditions": {
            "original": "unmodified validation image",
            "center_only": (
                f"preserve the central {CENTER_SIZE}x{CENTER_SIZE} pixels; "
                "replace the outer ring with the visible center's per-channel mean"
            ),
            "context_only": (
                f"preserve the outer ring; replace the central {CENTER_SIZE}x{CENTER_SIZE} "
                "pixels with the visible ring's per-channel mean"
            ),
        },
        "checkpoints": {model_name: str(path) for model_name, (path, _) in checkpoints.items()},
        "training_seed": training_seed,
        "analysis_seed": analysis_seed,
        "split": "official validation hospital 1; training hospitals 0/3/4",
        "source_count": len(selected_indices),
        "validation_split_count": len(source),
        "validation_slides": len({source.slide_ids[index] for index in selected_indices}),
        "source_sampling": (
            "uniform sample without replacement using the analysis seed; "
            "sample_count=0 includes all validation examples in split order"
        ),
        "error_threshold": ERROR_THRESHOLD,
        "bootstrap": {
            "replicates": bootstrap_replicates,
            "seed": analysis_seed,
            "cluster": "validation slide",
            "paired_across": ["models", "conditions", "validation samples"],
            "scope": "within-run slide-sampling uncertainty only",
        },
        "device": str(device),
        "training_performed": False,
        "test_split_used": False,
        "interpretation": (
            "Mean-filled masks are artificial perturbations. Treat results as cue-reliance "
            "diagnostics, not standalone natural-image performance or evidence of causality."
        ),
        "outputs": {
            "predictions": "predictions.csv",
            "metrics": "cue_metrics.csv",
            "paired_changes": "cue_paired_changes.csv",
            "error_transitions": "error_transitions.csv",
            "slide_error_transitions": "slide_error_transitions.csv",
            "figure": "cue_reliance.svg",
        },
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Measure center/context cue reliance on official validation images "
            "using existing checkpoints; no training or test evaluation."
        )
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--sample-count",
        type=int,
        default=512,
        help="Validation source count; use 0 for the full validation split.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=SUPPORTED_MODELS,
        help="Checkpoint variants to analyze; defaults to the original four projection-study models.",
    )
    args = parser.parse_args()
    metadata = run_cue_reliance(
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
    print(
        f"Saved official-validation cue-reliance analysis "
        f"({metadata['source_count']} sources) to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
