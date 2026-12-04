from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import brier_score_loss, roc_auc_score
from torch import nn
from torch.nn import functional as F

from context_swap import projection_frontier, seam_sensitivity
from context_swap.data import (
    CamelyonSplits,
    HospitalImageDataset,
    swap_context,
    swap_context_feathered,
)
from context_swap.models import SimCLRModel
from context_swap.train import (
    _hospital_direction,
    _project_features,
    _resolve_device,
)

VARIANTS = ("simclr", "cross-hospital")
STRENGTHS = (0.0, 0.5, 1.0)
CONDITIONS = ("original", "hard_swap", "feather_4px", "feather_8px")
FEATHER_WIDTHS = {"feather_4px": 4, "feather_8px": 8}
METRICS = ("auroc", "brier_score", "mean_abs_probability_change")

PREDICTION_FIELDS = (
    "variant",
    "direction",
    "strength",
    "condition",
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


def _extract_image_features(
    encoder: nn.Module,
    images: list[torch.Tensor],
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    if not images:
        raise ValueError("Cannot extract features from an empty image list.")
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    batches: list[torch.Tensor] = []
    encoder.eval()
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            image_batch = torch.stack(images[start : start + batch_size]).to(
                device, non_blocking=True
            )
            features = encoder(image_batch).detach().cpu()
            if features.ndim != 2 or features.shape[0] != len(image_batch):
                raise ValueError("Encoder must return one feature vector per input image.")
            if not torch.isfinite(features).all():
                raise ValueError("Encoder features must be finite.")
            batches.append(features)
    return torch.cat(batches)


def _paired_context_features(
    encoder: nn.Module,
    source: HospitalImageDataset,
    donors: HospitalImageDataset,
    paired_inputs: list[seam_sensitivity._PairedInput],
    batch_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    source_indices = list(dict.fromkeys(pair.source_index for pair in paired_inputs))
    source_images = {index: source[index][0] for index in source_indices}
    original_by_source: dict[int, torch.Tensor] = {}
    source_features = _extract_image_features(
        encoder,
        [source_images[index] for index in source_indices],
        batch_size,
        device,
    )
    original_by_source.update(zip(source_indices, source_features, strict=True))
    paired_features: dict[str, torch.Tensor] = {
        "original": torch.stack([original_by_source[pair.source_index] for pair in paired_inputs])
    }

    def swapped_images(
        pairs: list[seam_sensitivity._PairedInput], condition: str
    ) -> list[torch.Tensor]:
        images: list[torch.Tensor] = []
        for pair in pairs:
            source_image = source_images[pair.source_index]
            donor_image = donors[pair.donor_index][0]
            if donors.hospital_ids[pair.donor_index] != pair.donor_hospital:
                raise ValueError("Selected donor hospital changed during paired inference.")
            if condition == "hard_swap":
                images.append(swap_context(source_image, donor_image))
            else:
                images.append(
                    swap_context_feathered(source_image, donor_image, FEATHER_WIDTHS[condition])
                )
        return images

    for condition in CONDITIONS[1:]:
        condition_batches: list[torch.Tensor] = []
        for start in range(0, len(paired_inputs), batch_size):
            pair_batch = paired_inputs[start : start + batch_size]
            condition_batches.append(
                _extract_image_features(
                    encoder,
                    swapped_images(pair_batch, condition),
                    batch_size,
                    device,
                )
            )
        paired_features[condition] = torch.cat(condition_batches)
    return paired_features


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
        "brier_score": float(brier_score_loss(targets, scores, sample_weight=sample_weights)),
        "mean_abs_probability_change": float(np.average(changes[included], weights=sample_weights)),
    }


def _summary(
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


def _assert_prediction_alignment(rows: list[dict[str, Any]]) -> None:
    reference: list[tuple[int, int, int]] | None = None
    for variant in VARIANTS:
        for direction in ("hospital", "random"):
            for strength in STRENGTHS:
                for condition in CONDITIONS:
                    identities = [
                        (
                            int(row["sample_id"]),
                            int(row["donor_hospital"]),
                            int(row["donor_sample_id"]),
                        )
                        for row in rows
                        if row["variant"] == variant
                        and row["direction"] == direction
                        and row["strength"] == strength
                        and row["condition"] == condition
                    ]
                    if not identities:
                        raise ValueError(
                            f"No predictions for {variant}/{direction}/{strength}/{condition}."
                        )
                    if len(set(identities)) != len(identities):
                        raise ValueError(
                            f"Duplicate source/donor pairs for "
                            f"{variant}/{direction}/{strength}/{condition}."
                        )
                    if reference is None:
                        reference = identities
                    elif identities != reference:
                        raise ValueError(
                            f"Unaligned source/donor pairs for "
                            f"{variant}/{direction}/{strength}/{condition}."
                        )


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _summarize_predictions(
    rows: list[dict[str, Any]],
    bootstrap_replicates: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    _assert_prediction_alignment(rows)
    groups: dict[tuple[str, str, float, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[
            (
                str(row["variant"]),
                str(row["direction"]),
                float(row["strength"]),
                str(row["condition"]),
            )
        ].append(row)

    reference = groups[(VARIANTS[0], "hospital", STRENGTHS[0], "original")]
    slides = np.asarray([int(row["slide_id"]) for row in reference], dtype=np.int64)
    labels = np.asarray([int(row["label"]) for row in reference], dtype=np.int64)
    unique_slides, slide_weights = seam_sensitivity._slide_bootstrap_weights(
        slides, bootstrap_replicates, seed
    )
    slide_positions = np.searchsorted(unique_slides, slides)
    if not np.array_equal(unique_slides[slide_positions], slides):
        raise ValueError("Prediction slides do not match the bootstrap slide sample.")

    point: dict[tuple[str, str, float, str], dict[str, float | None]] = {}
    bootstrap: dict[tuple[str, str, float, str], dict[str, list[float | None]]] = {}
    for key, selected in groups.items():
        group_labels = np.asarray([int(row["label"]) for row in selected], dtype=np.int64)
        group_slides = np.asarray([int(row["slide_id"]) for row in selected], dtype=np.int64)
        probabilities = np.asarray(
            [float(row["probability"]) for row in selected], dtype=np.float64
        )
        changes = np.asarray(
            [float(row["abs_probability_change"]) for row in selected], dtype=np.float64
        )
        if not np.array_equal(group_labels, labels) or not np.array_equal(group_slides, slides):
            raise ValueError("Labels or slide IDs differ between paired analysis conditions.")
        point[key] = _weighted_metrics(
            group_labels,
            probabilities,
            changes,
            np.ones(len(labels), dtype=np.int64),
        )
        bootstrap[key] = {metric: [] for metric in METRICS}
        for replicate_weights in slide_weights:
            values = _weighted_metrics(
                group_labels,
                probabilities,
                changes,
                replicate_weights[slide_positions],
            )
            for metric in METRICS:
                bootstrap[key][metric].append(values[metric])

    metric_rows: list[dict[str, Any]] = []
    for key, values in point.items():
        variant, direction, strength, condition = key
        for metric in METRICS:
            metric_rows.append(
                {
                    "variant": variant,
                    "direction": direction,
                    "strength": strength,
                    "condition": condition,
                    "metric": metric,
                    **_summary(values[metric], bootstrap[key][metric], bootstrap_replicates),
                    "unique_source_slides": len(unique_slides),
                    "paired_source_donor_count": len(slides),
                }
            )

    effects: list[dict[str, Any]] = []
    interactions: list[dict[str, Any]] = []
    for variant in VARIANTS:
        for direction in ("hospital", "random"):
            for strength in STRENGTHS:
                original_key = (variant, direction, strength, "original")
                for condition in CONDITIONS[1:]:
                    condition_key = (variant, direction, strength, condition)
                    for metric in METRICS:
                        reference_value = point[original_key][metric]
                        comparison_value = point[condition_key][metric]
                        estimate = (
                            comparison_value - reference_value
                            if reference_value is not None and comparison_value is not None
                            else None
                        )
                        replicate_differences = [
                            comparison - baseline
                            if comparison is not None and baseline is not None
                            else None
                            for baseline, comparison in zip(
                                bootstrap[original_key][metric],
                                bootstrap[condition_key][metric],
                                strict=True,
                            )
                        ]
                        effects.append(
                            {
                                "variant": variant,
                                "direction": direction,
                                "strength": strength,
                                "condition": condition,
                                "reference_strength": strength,
                                "reference_condition": "original",
                                "metric": metric,
                                **_summary(estimate, replicate_differences, bootstrap_replicates),
                            }
                        )

                    if strength == STRENGTHS[0]:
                        continue
                    baseline_original = (variant, direction, STRENGTHS[0], "original")
                    baseline_condition = (variant, direction, STRENGTHS[0], condition)
                    for metric in METRICS:
                        estimate = None
                        if all(
                            point[key][metric] is not None
                            for key in (
                                original_key,
                                condition_key,
                                baseline_original,
                                baseline_condition,
                            )
                        ):
                            estimate = (
                                float(point[condition_key][metric])
                                - float(point[original_key][metric])
                                - float(point[baseline_condition][metric])
                                + float(point[baseline_original][metric])
                            )
                        replicate_interactions = [
                            (condition_value - original_value)
                            - (baseline_condition_value - baseline_original_value)
                            if None
                            not in (
                                condition_value,
                                original_value,
                                baseline_condition_value,
                                baseline_original_value,
                            )
                            else None
                            for condition_value, original_value, baseline_condition_value, baseline_original_value in zip(
                                bootstrap[condition_key][metric],
                                bootstrap[original_key][metric],
                                bootstrap[baseline_condition][metric],
                                bootstrap[baseline_original][metric],
                                strict=True,
                            )
                        ]
                        interactions.append(
                            {
                                "variant": variant,
                                "direction": direction,
                                "strength": strength,
                                "condition": condition,
                                "reference_strength": STRENGTHS[0],
                                "reference_condition": "original",
                                "metric": metric,
                                **_summary(estimate, replicate_interactions, bootstrap_replicates),
                            }
                        )

    return metric_rows, effects, interactions


def run_context_projection_analysis(
    splits: CamelyonSplits,
    run_dir: Path,
    output_dir: Path,
    sample_count: int = 512,
    max_train_per_hospital: int = 512,
    batch_size: int = 64,
    num_workers: int = 4,
    device_name: str = "auto",
    bootstrap_replicates: int = 500,
    seed: int | None = None,
    split_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if sample_count < 0:
        raise ValueError(
            "Sample count must be non-negative; zero selects the full validation split."
        )
    if max_train_per_hospital < 2:
        raise ValueError("At least two training samples per hospital are required.")
    if batch_size < 1 or num_workers < 0:
        raise ValueError("Batch size must be positive and worker count non-negative.")
    if bootstrap_replicates < 1:
        raise ValueError("Bootstrap replicate count must be positive.")
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")

    checkpoints: dict[str, tuple[Path, dict[str, Any]]] = {}
    for variant in VARIANTS:
        checkpoint_path = projection_frontier._find_checkpoint(run_dir, variant)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or checkpoint.get("variant") != variant:
            raise ValueError(f"Checkpoint variant does not match {variant}: {checkpoint_path}")
        if not isinstance(checkpoint.get("seed"), int) or isinstance(checkpoint.get("seed"), bool):
            raise TypeError(
                f"Checkpoint does not contain an integer training seed: {checkpoint_path}"
            )
        state_dict = checkpoint.get("state_dict")
        if not isinstance(state_dict, dict):
            raise TypeError(f"Checkpoint has no valid state_dict: {checkpoint_path}")
        checkpoints[variant] = (checkpoint_path, checkpoint)
    training_seeds = {int(checkpoint["seed"]) for _, checkpoint in checkpoints.values()}
    if len(training_seeds) != 1:
        raise ValueError("SimCLR and cross-hospital checkpoints have different training seeds.")
    training_seed = next(iter(training_seeds))
    analysis_seed = training_seed if seed is None else seed
    if analysis_seed < 0:
        raise ValueError("Analysis seed must be non-negative.")

    source, donors = splits.validation, splits.train
    paired_inputs = seam_sensitivity._select_paired_inputs(
        source, donors, sample_count, analysis_seed
    )
    training_indices = projection_frontier._select_training_indices(
        donors, max_train_per_hospital, analysis_seed
    )
    training_hospitals = [donors.hospital_ids[index] for index in training_indices]
    device = _resolve_device(device_name)
    output_dir.mkdir(parents=True)

    prediction_rows: list[dict[str, Any]] = []
    variant_metadata: dict[str, dict[str, Any]] = {}
    for variant_index, variant in enumerate(VARIANTS):
        checkpoint_path, checkpoint = checkpoints[variant]
        model = SimCLRModel()
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        encoder = model.encoder.to(device).eval()
        training_features, training_labels = projection_frontier._extract_features(
            encoder,
            donors,
            training_indices,
            batch_size,
            num_workers,
            analysis_seed,
            device,
        )
        hospital_direction = _hospital_direction(training_features, training_hospitals)
        random_generator = torch.Generator().manual_seed(analysis_seed + variant_index)
        random_direction = F.normalize(
            torch.randn(hospital_direction.shape, generator=random_generator), dim=0
        )
        context_features = _paired_context_features(
            encoder, source, donors, paired_inputs, batch_size, device
        )

        for direction_name, direction in (
            ("hospital", hospital_direction),
            ("random", random_direction),
        ):
            for strength in STRENGTHS:
                projected_training = _project_features(training_features, direction, strength)
                head = projection_frontier._fit_tumor_head(
                    projected_training, training_labels, analysis_seed
                )
                original_probabilities = projection_frontier._predict_probabilities(
                    head,
                    _project_features(context_features["original"], direction, strength),
                )
                for condition in CONDITIONS:
                    probabilities = (
                        original_probabilities
                        if condition == "original"
                        else projection_frontier._predict_probabilities(
                            head,
                            _project_features(context_features[condition], direction, strength),
                        )
                    )
                    changes = np.abs(probabilities - original_probabilities)
                    for pair_index, pair in enumerate(paired_inputs):
                        _, label, source_hospital = source[pair.source_index]
                        prediction_rows.append(
                            {
                                "variant": variant,
                                "direction": direction_name,
                                "strength": strength,
                                "condition": condition,
                                "training_seed": training_seed,
                                "analysis_seed": analysis_seed,
                                "split": "validation",
                                "sample_id": source.sample_ids[pair.source_index],
                                "slide_id": source.slide_ids[pair.source_index],
                                "source_hospital": source_hospital,
                                "label": label,
                                "donor_hospital": pair.donor_hospital,
                                "donor_sample_id": donors.sample_ids[pair.donor_index],
                                "donor_slide_id": donors.slide_ids[pair.donor_index],
                                "original_probability": float(original_probabilities[pair_index]),
                                "probability": float(probabilities[pair_index]),
                                "abs_probability_change": float(changes[pair_index]),
                            }
                        )
        variant_metadata[variant] = {
            "checkpoint": str(checkpoint_path),
            "training_seed": training_seed,
            "training_samples": len(training_indices),
            "training_hospitals": sorted(set(training_hospitals)),
        }
        del encoder, model

    _assert_prediction_alignment(prediction_rows)
    metric_rows, effects, interactions = _summarize_predictions(
        prediction_rows, bootstrap_replicates, analysis_seed
    )
    _write_csv(output_dir / "predictions.csv", PREDICTION_FIELDS, prediction_rows)
    _write_csv(
        output_dir / "context_projection_metrics.csv",
        (
            "variant",
            "direction",
            "strength",
            "condition",
            "metric",
            "estimate",
            "ci_95_lower",
            "ci_95_upper",
            "unique_source_slides",
            "paired_source_donor_count",
            "bootstrap_replicates",
            "valid_replicates",
        ),
        metric_rows,
    )
    _write_csv(
        output_dir / "context_effects.csv",
        (
            "variant",
            "direction",
            "strength",
            "condition",
            "reference_strength",
            "reference_condition",
            "metric",
            "estimate",
            "ci_95_lower",
            "ci_95_upper",
            "bootstrap_replicates",
            "valid_replicates",
        ),
        effects,
    )
    _write_csv(
        output_dir / "context_projection_interactions.csv",
        (
            "variant",
            "direction",
            "strength",
            "condition",
            "reference_strength",
            "reference_condition",
            "metric",
            "estimate",
            "ci_95_lower",
            "ci_95_upper",
            "bootstrap_replicates",
            "valid_replicates",
        ),
        interactions,
    )
    metadata = {
        "analysis": "paired context-by-projection interaction",
        "variants": variant_metadata,
        "directions": ["hospital", "random"],
        "random_direction_seeds": {
            variant: analysis_seed + index for index, variant in enumerate(VARIANTS)
        },
        "strengths": list(STRENGTHS),
        "conditions": {
            "original": {"feather_width_pixels": 0},
            "hard_swap": {"feather_width_pixels": 0},
            **{
                condition: {"feather_width_pixels": width}
                for condition, width in FEATHER_WIDTHS.items()
            },
        },
        "training_seed": training_seed,
        "analysis_seed": analysis_seed,
        "split": "validation",
        "split_metadata": split_metadata or {"split_type": "provided"},
        "source_count": len({pair.source_index for pair in paired_inputs}),
        "paired_source_donor_count": len(paired_inputs),
        "donor_hospitals": sorted(set(donors.hospital_ids)),
        "donor_sampling": (
            "one donor selected per validation source and training donor hospital; "
            "the same source/donor pairs are reused across variants, directions, "
            "projection strengths, and context conditions; donor labels are not used"
        ),
        "projection": (
            "Hospital direction estimated from sampled training features and hospital IDs only; "
            "random direction has the same feature dimensionality and strength grid."
        ),
        "tumor_heads": "Lightweight logistic-regression heads fitted on projected training features.",
        "bootstrap": {
            "replicates": bootstrap_replicates,
            "seed": analysis_seed,
            "cluster": "validation source slide",
            "paired_across": [
                "variants",
                "directions",
                "strengths",
                "conditions",
                "source-donor pairs",
            ],
        },
        "device": str(device),
        "training_performed": False,
        "test_split_used": False,
        "interpretation": (
            "Intervals describe validation-slide sampling uncertainty conditional on "
            "the selected checkpoints, source patches, and donor patches; they do not "
            "capture training-seed or hospital-population uncertainty."
        ),
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Measure the interaction between context swaps and hospital-direction "
            "projection without model training."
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
    parser.add_argument("--max-train-per-hospital", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()

    splits, split_metadata = seam_sensitivity._load_splits(
        args.data_dir, args.run_dir, download=args.allow_download
    )
    metadata = run_context_projection_analysis(
        splits,
        args.run_dir,
        args.output_dir,
        sample_count=args.sample_count,
        max_train_per_hospital=args.max_train_per_hospital,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device_name=args.device,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
        split_metadata=split_metadata,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
