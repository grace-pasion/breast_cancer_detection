from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from context_swap.config import ExperimentConfig
from context_swap.data import CamelyonSplits, load_camelyon17, swap_context
from context_swap.generalization import build_hospital_fold
from context_swap.metrics import signed_logit_change
from context_swap.models import BinaryClassifier, load_binary_classifier_checkpoint
from context_swap.train import (
    _hospital_direction,
    _hospital_probe_split,
    _resolve_device,
    _training_features,
)

PAIR_FIELDS = (
    "variant",
    "training_seed",
    "analysis_seed",
    "sample_id",
    "slide_id",
    "source_hospital",
    "label",
    "donor_hospital",
    "donor_sample_id",
    "original_probability",
    "swapped_probability",
    "signed_probability_change",
    "signed_logit_change",
    "absolute_probability_change",
    "feature_displacement_l2",
    "feature_cosine_distance",
    "hospital_direction_alignment",
    "random_direction_alignment",
)
SUMMARY_FIELDS = (
    "variant",
    "split",
    "donor_hospital",
    "pair_count",
    "mean_absolute_probability_change",
    "mean_feature_displacement_l2",
    "mean_feature_cosine_distance",
    "mean_hospital_direction_alignment",
    "mean_random_direction_alignment",
)


def _find_checkpoint(run_dir: Path, variant: str) -> tuple[Path, dict[str, Any]]:
    matches: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted(run_dir.rglob(f"{variant}-classifier.pt")):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("state_dict"), dict):
            raise TypeError(f"Checkpoint has no classifier state dictionary: {path}")
        if checkpoint.get("variant") == variant:
            matches.append((path, checkpoint))
    if not matches:
        raise FileNotFoundError(f"No classifier checkpoint for {variant!r} under {run_dir}.")
    if len(matches) > 1:
        raise ValueError(f"Multiple classifier checkpoints found for {variant!r} under {run_dir}.")
    return matches[0]


def _load_splits(data_dir: Path, run_dir: Path) -> tuple[CamelyonSplits, dict[str, Any]]:
    official = load_camelyon17(data_dir, download=False)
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


def _model_outputs(
    model: BinaryClassifier,
    images: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    images = images.to(device, non_blocking=True)
    raw_features = model.encoder(images)
    features_for_head = raw_features
    if model.hospital_direction is not None:
        direction = F.normalize(model.hospital_direction.to(device), dim=0)
        features_for_head = raw_features - (raw_features @ direction[:, None]) * direction[None, :]
    probabilities = torch.sigmoid(model.head(features_for_head).squeeze(1))
    return raw_features.cpu(), probabilities.cpu()


def _direction_alignment(displacement: torch.Tensor, direction: torch.Tensor) -> float | None:
    norm = torch.linalg.vector_norm(displacement)
    if norm <= torch.finfo(displacement.dtype).eps:
        return None
    return float(torch.dot(displacement / norm, F.normalize(direction, dim=0)).abs().item())


def _load_checkpoint_model(checkpoint: dict[str, Any], device: torch.device) -> BinaryClassifier:
    model = load_binary_classifier_checkpoint(checkpoint)
    model.to(device)
    model.eval()
    return model


def _write_summary(
    output_dir: Path,
    variant: str,
    grouped_rows: dict[int, list[dict[str, Any]]],
) -> None:
    def mean_defined(rows: list[dict[str, Any]], field: str) -> float | str:
        values = [row[field] for row in rows if row[field] is not None]
        return float(np.mean(values)) if values else ""

    with (output_dir / "mechanism_summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for donor_hospital, rows in sorted(grouped_rows.items()):
            writer.writerow(
                {
                    "variant": variant,
                    "split": "validation",
                    "donor_hospital": donor_hospital,
                    "pair_count": len(rows),
                    "mean_absolute_probability_change": float(
                        np.mean([row["absolute_probability_change"] for row in rows])
                    ),
                    "mean_feature_displacement_l2": float(
                        np.mean([row["feature_displacement_l2"] for row in rows])
                    ),
                    "mean_feature_cosine_distance": float(
                        np.mean([row["feature_cosine_distance"] for row in rows])
                    ),
                    "mean_hospital_direction_alignment": mean_defined(
                        rows, "hospital_direction_alignment"
                    ),
                    "mean_random_direction_alignment": mean_defined(
                        rows, "random_direction_alignment"
                    ),
                }
            )


def run_context_mechanism(
    data_dir: Path,
    run_dir: Path,
    output_dir: Path,
    variant: str = "cross-hospital-frozen",
    sample_count: int = 512,
    donors_per_hospital: int = 1,
    batch_size: int = 64,
    num_workers: int = 4,
    device_name: str = "auto",
    seed: int | None = None,
) -> dict[str, Any]:
    """Measure paired prediction and raw-feature changes under training-only ring swaps."""
    if sample_count < 1:
        raise ValueError("Sample count must be at least one.")
    if donors_per_hospital < 1:
        raise ValueError("Donors per hospital must be at least one.")
    if batch_size < 1 or num_workers < 0:
        raise ValueError("Batch size must be positive and worker count non-negative.")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing output directory: {output_dir}")
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")

    checkpoint_path, checkpoint = _find_checkpoint(run_dir, variant)
    if not isinstance(checkpoint.get("seed"), int):
        raise TypeError(f"Checkpoint does not contain an integer training seed: {checkpoint_path}")
    training_seed = int(checkpoint["seed"])
    analysis_seed = training_seed if seed is None else seed
    device = _resolve_device(device_name)
    splits, split_metadata = _load_splits(data_dir, run_dir)
    source = splits.validation
    train_donors = splits.train
    donor_hospitals = sorted(set(train_donors.hospital_ids))
    if len(donor_hospitals) < 2:
        raise ValueError("Mechanism analysis requires at least two training hospitals.")
    if set(source.hospital_ids) & set(donor_hospitals):
        raise ValueError("Validation centers and training donor hospitals must be disjoint.")
    donors_by_hospital: dict[int, list[int]] = defaultdict(list)
    for index, hospital_id in enumerate(train_donors.hospital_ids):
        donors_by_hospital[hospital_id].append(index)
    for hospital_id in donor_hospitals:
        if len(donors_by_hospital[hospital_id]) < donors_per_hospital:
            raise ValueError(
                f"Requested {donors_per_hospital} donors from hospital {hospital_id}, "
                f"but only {len(donors_by_hospital[hospital_id])} are available."
            )

    config = ExperimentConfig(
        data_dir=data_dir,
        output_dir=run_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=analysis_seed,
        device=device_name,
        download=False,
    )
    model = _load_checkpoint_model(checkpoint, device)
    training_features, training_hospital_ids = _training_features(
        model.encoder, train_donors, config, device
    )
    direction_indices, probe_holdout_indices = _hospital_probe_split(
        training_hospital_ids, analysis_seed
    )
    direction_hospital_ids = [training_hospital_ids[index] for index in direction_indices]
    hospital_direction = _hospital_direction(
        training_features[direction_indices], direction_hospital_ids
    )
    random_direction = F.normalize(
        torch.randn(
            hospital_direction.shape,
            generator=torch.Generator().manual_seed(analysis_seed),
        ),
        dim=0,
    )

    rng = random.Random(analysis_seed)
    source_indices = rng.sample(range(len(source)), min(sample_count, len(source)))
    original_features: dict[int, torch.Tensor] = {}
    original_probabilities: dict[int, float] = {}
    with torch.inference_mode():
        for start in range(0, len(source_indices), batch_size):
            batch_indices = source_indices[start : start + batch_size]
            images = torch.stack([source[index][0] for index in batch_indices])
            features, probabilities = _model_outputs(model, images, device)
            for offset, index in enumerate(batch_indices):
                original_features[index] = features[offset]
                original_probabilities[index] = float(probabilities[offset])

    output_dir.mkdir(parents=True)
    metadata = {
        "variant": variant,
        "checkpoint": str(checkpoint_path),
        "training_seed": training_seed,
        "analysis_seed": analysis_seed,
        "split": "validation",
        "split_metadata": split_metadata,
        "validation_sample_count": len(source_indices),
        "donor_hospitals": donor_hospitals,
        "donors_per_hospital_per_center": donors_per_hospital,
        "hospital_direction_training_samples": len(direction_indices),
        "hospital_probe_holdout_samples": len(probe_holdout_indices),
        "training_direction_method": (
            "leading right singular vector of centered hospital centroids "
            "from the 80% training portion of up to 512 unaugmented training "
            "images per hospital"
        ),
        "direction_features": "raw encoder features before any classifier projection",
        "random_direction_seed": analysis_seed,
        "device": str(device),
        "retraining": False,
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    grouped_rows: dict[int, list[dict[str, Any]]] = defaultdict(list)
    batch_images: list[torch.Tensor] = []
    batch_metadata: list[tuple[int, int, int]] = []

    def flush_batch(writer: csv.DictWriter[str]) -> None:
        if not batch_images:
            return
        with torch.inference_mode():
            swapped_features, swapped_probabilities = _model_outputs(
                model, torch.stack(batch_images), device
            )
        for offset, (source_index, donor_hospital, donor_index) in enumerate(batch_metadata):
            displacement = swapped_features[offset] - original_features[source_index]
            hospital_alignment = _direction_alignment(displacement, hospital_direction)
            random_alignment = _direction_alignment(displacement, random_direction)
            row: dict[str, Any] = {
                "variant": variant,
                "training_seed": training_seed,
                "analysis_seed": analysis_seed,
                "sample_id": source.sample_ids[source_index],
                "slide_id": source.slide_ids[source_index],
                "source_hospital": source.hospital_ids[source_index],
                "label": source[source_index][1],
                "donor_hospital": donor_hospital,
                "donor_sample_id": train_donors.sample_ids[donor_index],
                "original_probability": original_probabilities[source_index],
                "swapped_probability": float(swapped_probabilities[offset]),
                "signed_probability_change": (
                    float(swapped_probabilities[offset]) - original_probabilities[source_index]
                ),
                "signed_logit_change": signed_logit_change(
                    original_probabilities[source_index],
                    float(swapped_probabilities[offset]),
                ),
                "absolute_probability_change": abs(
                    float(swapped_probabilities[offset]) - original_probabilities[source_index]
                ),
                "feature_displacement_l2": float(torch.linalg.vector_norm(displacement)),
                "feature_cosine_distance": float(
                    1
                    - F.cosine_similarity(
                        original_features[source_index].unsqueeze(0),
                        swapped_features[offset].unsqueeze(0),
                    )[0]
                ),
                "hospital_direction_alignment": hospital_alignment,
                "random_direction_alignment": random_alignment,
            }
            writer.writerow(row)
            grouped_rows[donor_hospital].append(row)
        batch_images.clear()
        batch_metadata.clear()

    with (output_dir / "mechanism_pairs.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=PAIR_FIELDS)
        writer.writeheader()
        for source_index in source_indices:
            source_image = source[source_index][0]
            for donor_hospital in donor_hospitals:
                donor_indices = rng.sample(donors_by_hospital[donor_hospital], donors_per_hospital)
                for donor_index in donor_indices:
                    donor_image = train_donors[donor_index][0]
                    batch_images.append(swap_context(source_image, donor_image))
                    batch_metadata.append((source_index, donor_hospital, donor_index))
                    if len(batch_images) >= batch_size:
                        flush_batch(writer)
        flush_batch(writer)

    _write_summary(output_dir, variant, grouped_rows)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze context-induced prediction and feature changes without retraining."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant", default="cross-hospital-frozen")
    parser.add_argument("--sample-count", type=int, default=512)
    parser.add_argument("--donors-per-hospital", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    metadata = run_context_mechanism(
        args.data_dir,
        args.run_dir,
        args.output_dir,
        variant=args.variant,
        sample_count=args.sample_count,
        donors_per_hospital=args.donors_per_hospital,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device_name=args.device,
        seed=args.seed,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
