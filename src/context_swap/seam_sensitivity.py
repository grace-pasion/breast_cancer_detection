from __future__ import annotations

import argparse
import csv
import html
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from context_swap.data import (
    CamelyonSplits,
    HospitalImageDataset,
    load_camelyon17,
    swap_context,
    swap_context_feathered,
)
from context_swap.generalization import build_hospital_fold
from context_swap.mechanism import (
    _find_checkpoint,
    _load_checkpoint_model,
    _model_outputs,
)
from context_swap.train import _resolve_device

MODELS = ("simclr-frozen", "cross-hospital-frozen")
SUPPORTED_MODELS = (*MODELS, "cross-hospital-balanced")
CONDITIONS = ("original", "hard_swap", "feather_4px", "feather_8px")
FEATHER_WIDTHS = {"feather_4px": 4, "feather_8px": 8}
METRICS = ("auroc", "auprc", "brier_score", "mean_abs_probability_change")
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
    "abs_probability_change",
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


@dataclass(frozen=True)
class _PairedInput:
    source_index: int
    donor_index: int
    donor_hospital: int


def _load_splits(
    data_dir: Path,
    run_dir: Path,
    download: bool = False,
) -> tuple[CamelyonSplits, dict[str, Any]]:
    official = load_camelyon17(data_dir, download=download)
    metadata_path = run_dir / "fold_metadata.json"
    if not metadata_path.exists():
        return official, {"split_type": "official"}

    fold = json.loads(metadata_path.read_text())
    required = ("validation_hospital", "test_hospital")
    if any(key not in fold for key in required):
        raise ValueError(f"Fold metadata must include {required}.")
    splits = build_hospital_fold(
        official,
        int(fold["validation_hospital"]),
        int(fold["test_hospital"]),
    )
    expected_training_hospitals = sorted(map(int, fold.get("training_hospitals", [])))
    actual_training_hospitals = sorted(set(splits.train.hospital_ids))
    if expected_training_hospitals and expected_training_hospitals != actual_training_hospitals:
        raise ValueError(
            "Reconstructed training hospitals do not match fold_metadata.json: "
            f"{actual_training_hospitals} != {expected_training_hospitals}."
        )
    return splits, {"split_type": "hospital-fold", **fold}


def _select_paired_inputs(
    source: HospitalImageDataset,
    donors: HospitalImageDataset,
    sample_count: int,
    seed: int,
) -> list[_PairedInput]:
    if sample_count < 0:
        raise ValueError("Sample count must be non-negative; zero selects the full split.")
    if seed < 0:
        raise ValueError("Analysis seed must be non-negative.")
    if not len(source) or not len(donors):
        raise ValueError("Validation sources and training donors must both be non-empty.")

    source_hospitals = set(source.hospital_ids)
    donor_hospitals = sorted(set(donors.hospital_ids))
    if source_hospitals & set(donor_hospitals):
        raise ValueError("Validation centers and training donor hospitals must be disjoint.")
    if not donor_hospitals:
        raise ValueError("At least one training donor hospital is required.")

    donors_by_hospital: dict[int, list[int]] = {
        hospital_id: [
            index for index, value in enumerate(donors.hospital_ids) if value == hospital_id
        ]
        for hospital_id in donor_hospitals
    }
    if any(not indices for indices in donors_by_hospital.values()):
        raise ValueError("Every selected donor hospital must have an eligible training image.")

    rng = random.Random(seed)
    selected_count = len(source) if sample_count == 0 else min(sample_count, len(source))
    source_indices = rng.sample(range(len(source)), selected_count)
    return [
        _PairedInput(source_index, donor_index, donor_hospital)
        for source_index in source_indices
        for donor_hospital in donor_hospitals
        for donor_index in (rng.choice(donors_by_hospital[donor_hospital]),)
    ]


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


def _slide_bootstrap_weights(
    slide_ids: np.ndarray,
    replicates: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if replicates < 1:
        raise ValueError("Bootstrap replicate count must be positive.")
    unique_slides = np.unique(np.asarray(slide_ids, dtype=np.int64))
    if not unique_slides.size:
        raise ValueError("Cannot bootstrap an empty set of slides.")
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(unique_slides), size=(replicates, len(unique_slides)))
    weights = np.zeros((replicates, len(unique_slides)), dtype=np.int64)
    for index, draw in enumerate(sampled):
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
        "brier_score": float(
            np.average(np.square(scores - targets), weights=sample_weights)
        ),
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
        if estimate is not None and len(values)
        else (None, None)
    )
    return {
        "estimate": estimate,
        "ci_95_lower": lower,
        "ci_95_upper": upper,
        "bootstrap_replicates": requested_replicates,
        "valid_replicates": len(values),
    }


def _paired_identity(row: dict[str, Any]) -> tuple[int, int, int]:
    return (int(row["sample_id"]), int(row["donor_hospital"]), int(row["donor_sample_id"]))


def _assert_prediction_alignment(rows: list[dict[str, Any]]) -> None:
    reference: list[tuple[int, int, int]] | None = None
    for model in _models_in_rows(rows):
        for condition in CONDITIONS:
            identities = [
                _paired_identity(row)
                for row in rows
                if row["model"] == model and row["condition"] == condition
            ]
            if not identities:
                raise ValueError(f"No prediction rows for {model}/{condition}.")
            if len(set(identities)) != len(identities):
                raise ValueError(f"Duplicate source/donor pairs for {model}/{condition}.")
            if reference is None:
                reference = identities
            elif identities != reference:
                raise ValueError(
                    f"Unaligned source/donor pairs for {model}/{condition}; "
                    "paired comparison is invalid."
                )


def _write_metrics(
    output_dir: Path,
    rows: list[dict[str, Any]],
    bootstrap_replicates: int,
    seed: int,
) -> list[dict[str, Any]]:
    _assert_prediction_alignment(rows)
    models = _models_in_rows(rows)
    reference_rows = [
        row for row in rows if row["model"] == models[0] and row["condition"] == CONDITIONS[0]
    ]
    slides = np.asarray([int(row["slide_id"]) for row in reference_rows], dtype=np.int64)
    labels = np.asarray([int(row["label"]) for row in reference_rows], dtype=np.int64)
    unique_slides, slide_weights = _slide_bootstrap_weights(slides, bootstrap_replicates, seed)
    slide_positions = np.searchsorted(unique_slides, slides)
    if not np.array_equal(unique_slides[slide_positions], slides):
        raise ValueError("Prediction slides do not match the bootstrap slide sample.")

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
            probabilities = np.asarray(
                [float(row["probability"]) for row in selected], dtype=np.float64
            )
            changes = np.asarray(
                [float(row["abs_probability_change"]) for row in selected], dtype=np.float64
            )
            if not np.array_equal(condition_labels, labels):
                raise ValueError("Labels differ between paired seam conditions.")
            if not np.array_equal(
                np.asarray([int(row["slide_id"]) for row in selected], dtype=np.int64),
                slides,
            ):
                raise ValueError("Slide IDs differ between paired seam conditions.")
            point[model][condition] = _weighted_metrics(
                condition_labels,
                probabilities,
                changes,
                np.ones(len(labels), dtype=np.int64),
            )
            bootstrap[model][condition] = {metric: [] for metric in METRICS}
            for replicate_weights in slide_weights:
                row_weights = replicate_weights[slide_positions]
                result = _weighted_metrics(
                    condition_labels, probabilities, changes, row_weights
                )
                for metric in METRICS:
                    bootstrap[model][condition][metric].append(result[metric])

    metric_rows: list[dict[str, Any]] = []
    with (output_dir / "seam_metrics.csv").open("w", newline="") as file:
        fields = (
            "model",
            "condition",
            "metric",
            "estimate",
            "ci_95_lower",
            "ci_95_upper",
            "unique_source_slides",
            "paired_source_donor_count",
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
                        "paired_source_donor_count": len(labels),
                    }
                    writer.writerow(row)
                    metric_rows.append(row)

    comparison_conditions = (
        ("original", "hard_swap"),
        ("hard_swap", "feather_4px"),
        ("hard_swap", "feather_8px"),
        ("original", "feather_4px"),
        ("original", "feather_8px"),
    )
    with (output_dir / "seam_paired_changes.csv").open("w", newline="") as file:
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
            for reference, comparison in comparison_conditions:
                for metric in METRICS:
                    estimate_values = [
                        value
                        for value in (
                            point[model][reference][metric],
                            point[model][comparison][metric],
                        )
                    ]
                    estimate = (
                        estimate_values[1] - estimate_values[0]
                        if all(value is not None for value in estimate_values)
                        else None
                    )
                    differences = [
                        comparison_value - reference_value
                        if comparison_value is not None and reference_value is not None
                        else None
                        for reference_value, comparison_value in zip(
                            bootstrap[model][reference][metric],
                            bootstrap[model][comparison][metric],
                        )
                    ]
                    writer.writerow(
                        {
                            "model": model,
                            "reference_condition": reference,
                            "comparison_condition": comparison,
                            "metric": metric,
                            **_percentile_summary(
                                estimate, differences, bootstrap_replicates
                            ),
                        }
                    )
    return metric_rows


def _write_svg(output_path: Path, metric_rows: list[dict[str, Any]]) -> None:
    models = _models_in_rows(metric_rows)
    width, height = 960, 520
    left, top, plot_width, plot_height = 100, 50, 790, 340
    conditions = list(CONDITIONS)
    colors = {
        "simclr-frozen": "#2b6cb0",
        "cross-hospital-frozen": "#c05621",
        "cross-hospital-balanced": "#6a1b9a",
    }
    x_positions = np.linspace(left + 45, left + plot_width - 45, len(conditions))
    pieces = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="white"/>',
        (
            '<text x="480" y="28" text-anchor="middle" font-family="sans-serif" '
            'font-size="18">Validation AUROC by context-swap seam condition</text>'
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
                'font-family="sans-serif" font-size="13">'
                'AUROC (slide-bootstrap 95% CI)</text>'
            ),
        )
    )
    condition_labels = {
        "original": "Original",
        "hard_swap": "Hard swap",
        "feather_4px": "4 px feather",
        "feather_8px": "8 px feather",
    }
    for x, condition in zip(x_positions, conditions):
        pieces.append(
            f'<text x="{x:.1f}" y="{top + plot_height + 24}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="12">{condition_labels[condition]}</text>'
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
            x = x_positions[condition_index] + (model_index - (len(models) - 1) / 2) * 12
            y = top + plot_height * (1 - float(row["estimate"]))
            lower = row["ci_95_lower"]
            upper = row["ci_95_upper"]
            if lower is not None and upper is not None:
                y1 = top + plot_height * (1 - float(upper))
                y2 = top + plot_height * (1 - float(lower))
                pieces.append(
                    f'<line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y2:.1f}" '
                    f'stroke="{colors[model]}" stroke-width="2"/>'
                )
            points.append(f"{x:.1f},{y:.1f}")
            pieces.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{colors[model]}"/>'
            )
        if points:
            pieces.append(
                f'<polyline points="{" ".join(points)}" fill="none" '
                f'stroke="{colors[model]}" stroke-width="2"/>'
            )
    for index, model in enumerate(models):
        y = top + plot_height + 65 + index * 22
        pieces.extend(
            (
                (
                    f'<line x1="{left + 230}" y1="{y}" x2="{left + 255}" y2="{y}" '
                    f'stroke="{colors[model]}" stroke-width="3"/>'
                ),
                (
                    f'<text x="{left + 263}" y="{y + 4}" font-family="sans-serif" '
                    f'font-size="12">{html.escape(model)}</text>'
                ),
            )
        )
    pieces.append("</svg>")
    output_path.write_text("\n".join(pieces) + "\n")


def run_seam_sensitivity(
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
    """Compare hard and feathered context swaps on paired validation inputs."""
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
    checkpoints: dict[str, tuple[Path, dict[str, Any]]] = {
        model_name: _find_checkpoint(run_dir, model_name) for model_name in selected_models
    }
    training_seeds: dict[str, int] = {}
    for model_name, (checkpoint_path, checkpoint) in checkpoints.items():
        if checkpoint.get("variant") != model_name:
            raise ValueError(f"Checkpoint variant does not match {model_name}: {checkpoint_path}")
        if not isinstance(checkpoint.get("seed"), int):
            raise TypeError(f"Checkpoint does not contain an integer training seed: {checkpoint_path}")
        training_seeds[model_name] = int(checkpoint["seed"])
    if len(set(training_seeds.values())) != 1:
        raise ValueError("SimCLR and cross-hospital checkpoints have different training seeds.")
    training_seed = training_seeds[selected_models[0]]
    analysis_seed = training_seed if seed is None else seed
    if analysis_seed < 0:
        raise ValueError("Analysis seed must be non-negative.")

    splits, split_metadata = _load_splits(data_dir, run_dir)
    source, donors = splits.validation, splits.train
    paired_inputs = _select_paired_inputs(source, donors, sample_count, analysis_seed)
    device = _resolve_device(device_name)
    output_dir.mkdir(parents=True)

    source_indices = list(dict.fromkeys(pair.source_index for pair in paired_inputs))
    source_images = {index: source[index][0] for index in source_indices}
    original_by_model: dict[str, dict[int, float]] = {}
    loaded_models: dict[str, torch.nn.Module] = {}
    for model_name, (_, checkpoint) in checkpoints.items():
        model = _load_checkpoint_model(checkpoint, device)
        loaded_models[model_name] = model
        original_probabilities: dict[int, float] = {}
        for start in range(0, len(source_indices), batch_size):
            indices = source_indices[start : start + batch_size]
            probabilities = _prediction_probabilities(
                model, [source_images[index] for index in indices], device
            )
            original_probabilities.update(
                {index: float(probability) for index, probability in zip(indices, probabilities)}
            )
        original_by_model[model_name] = original_probabilities

    metadata: dict[str, Any] = {
        "analysis": "paired seam-sensitivity inference",
        "models": list(selected_models),
        "non_factorial_models": [
            model for model in selected_models if model == "cross-hospital-balanced"
        ],
        "model_comparison_scope": (
            "Seam-condition contrasts are estimated within each model; "
            "the balanced classifier is not a projection-factorial cell."
        ),
        "checkpoints": {
            model_name: str(path) for model_name, (path, _) in checkpoints.items()
        },
        "training_seed": training_seed,
        "analysis_seed": analysis_seed,
        "split": "validation",
        "split_metadata": split_metadata,
        "source_count": len(source_indices),
        "paired_source_donor_count": len(paired_inputs),
        "donor_hospitals": sorted(set(donors.hospital_ids)),
        "conditions": {
            "original": {"feather_width_pixels": 0},
            "hard_swap": {"feather_width_pixels": 0},
            **{
                condition: {"feather_width_pixels": width}
                for condition, width in FEATHER_WIDTHS.items()
            },
        },
        "donor_sampling": (
            "one donor selected per validation source and training donor hospital "
            "with the analysis seed; the same donor pairs are reused across models "
            "and all seam conditions; donor labels are not used"
        ),
        "outputs": {
            "predictions": "predictions.csv",
            "metrics": "seam_metrics.csv",
            "paired_changes": "seam_paired_changes.csv",
            "figure": "seam_sensitivity.svg",
        },
        "bootstrap": {
            "replicates": bootstrap_replicates,
            "seed": analysis_seed,
            "cluster": "validation slide",
            "paired_across": ["models", "conditions", "source-donor pairs"],
        },
        "device": str(device),
        "training_performed": False,
        "test_split_used": False,
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )

    prediction_rows: list[dict[str, Any]] = []
    pair_chunks = [
        paired_inputs[start : start + batch_size]
        for start in range(0, len(paired_inputs), batch_size)
    ]
    for model_name, model in loaded_models.items():
        original_probabilities = original_by_model[model_name]
        for pair_chunk in pair_chunks:
            source_batch = [source_images[pair.source_index] for pair in pair_chunk]
            donor_batch = [donors[pair.donor_index][0] for pair in pair_chunk]
            condition_probabilities: dict[str, np.ndarray] = {
                "original": np.asarray(
                    [original_probabilities[pair.source_index] for pair in pair_chunk],
                    dtype=np.float64,
                )
            }
            condition_images: dict[str, list[torch.Tensor]] = {
                "hard_swap": [
                    swap_context(source_image, donor_image)
                    for source_image, donor_image in zip(source_batch, donor_batch)
                ],
                **{
                    condition: [
                        swap_context_feathered(source_image, donor_image, width)
                        for source_image, donor_image in zip(source_batch, donor_batch)
                    ]
                    for condition, width in FEATHER_WIDTHS.items()
                },
            }
            for condition, images in condition_images.items():
                condition_probabilities[condition] = _prediction_probabilities(
                    model, images, device
                )

            for pair_index, pair in enumerate(pair_chunk):
                _, label, source_hospital = source[pair.source_index]
                donor_hospital = donors.hospital_ids[pair.donor_index]
                if donor_hospital != pair.donor_hospital:
                    raise ValueError("Selected donor hospital changed during paired inference.")
                original_probability = original_probabilities[pair.source_index]
                for condition in CONDITIONS:
                    probability = float(condition_probabilities[condition][pair_index])
                    prediction_rows.append(
                        {
                            "model": model_name,
                            "condition": condition,
                            "feather_width_pixels": FEATHER_WIDTHS.get(condition, 0),
                            "training_seed": training_seed,
                            "analysis_seed": analysis_seed,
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
                            "abs_probability_change": abs(probability - original_probability),
                        }
                    )

    with (output_dir / "predictions.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(prediction_rows)
    _assert_prediction_alignment(prediction_rows)
    metric_rows = _write_metrics(
        output_dir, prediction_rows, bootstrap_replicates, analysis_seed
    )
    _write_svg(output_dir / "seam_sensitivity.svg", metric_rows)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare hard and feathered context swaps without retraining."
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
        help="Checkpoint variants to analyze; defaults to SimCLR-frozen and cross-hospital-frozen.",
    )
    args = parser.parse_args()
    metadata = run_seam_sensitivity(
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
