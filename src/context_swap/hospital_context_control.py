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
from context_swap.data import HospitalImageDataset, swap_context
from context_swap.mechanism import (
    PAIR_FIELDS,
    _find_checkpoint,
    _load_checkpoint_model,
    _load_splits,
    _model_outputs,
)
from context_swap.mechanism_performance import (
    _bootstrap_sample_ids,
    _read_pairs,
    _validate_pair_alignment,
    run_mechanism_performance,
)
from context_swap.train import (
    _hospital_direction,
    _hospital_probe_split,
    _resolve_device,
    _training_features,
)


def _read_original_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"Mechanism pair file is empty: {path}")
    return rows


def _load_mechanism_metadata(path: Path, expected_variant: str) -> dict[str, Any]:
    metadata_path = path.with_name("run_metadata.json")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Mechanism metadata is missing: {metadata_path}")
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("variant") != expected_variant or metadata.get("split") != "validation":
        raise ValueError(
            f"{metadata_path} must describe validation results for {expected_variant!r}."
        )
    return metadata


def _sample_same_hospital_donors(
    source: HospitalImageDataset,
    sample_ids: list[str],
    samples: dict[str, tuple[int, int, int]],
    seed: int,
) -> dict[str, int]:
    indices_by_slide: dict[int, list[int]] = defaultdict(list)
    index_by_sample_id = {
        int(sample_id): index for index, sample_id in enumerate(source.sample_ids)
    }
    if len(index_by_sample_id) != len(source.sample_ids):
        raise ValueError("Validation sample IDs must be unique.")
    for index, slide_id in enumerate(source.slide_ids):
        indices_by_slide[slide_id].append(index)
    if len(indices_by_slide) < 2:
        raise ValueError("Same-hospital donors require at least two validation slides.")

    rng = random.Random(seed)
    donors: dict[str, int] = {}
    slides = sorted(indices_by_slide)
    for sample_id in sample_ids:
        sample_key = int(sample_id)
        if sample_key not in index_by_sample_id:
            raise ValueError(f"Sample {sample_id} from the mechanism file is absent in validation.")
        source_index = index_by_sample_id[sample_key]
        source_slide, source_hospital, source_label = samples[sample_id]
        if (
            source.slide_ids[source_index] != source_slide
            or source.hospital_ids[source_index] != source_hospital
            or source[source_index][1] != source_label
        ):
            raise ValueError(f"Validation metadata does not match mechanism sample {sample_id}.")
        eligible_slides = [slide_id for slide_id in slides if slide_id != source_slide]
        donor_slide = rng.choice(eligible_slides)
        donors[sample_id] = rng.choice(indices_by_slide[donor_slide])
    return donors


def _alignments(
    displacement: torch.Tensor,
    hospital_direction: torch.Tensor,
    random_direction: torch.Tensor,
) -> tuple[float | None, float | None]:
    norm = torch.linalg.vector_norm(displacement)
    if norm <= torch.finfo(displacement.dtype).eps:
        return None, None
    normalized = displacement / norm
    hospital_alignment = torch.dot(normalized, F.normalize(hospital_direction, dim=0)).abs()
    random_alignment = torch.dot(normalized, F.normalize(random_direction, dim=0)).abs()
    return float(hospital_alignment), float(random_alignment)


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=PAIR_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _mean_context_metric(
    rows: list[dict[str, Any]],
    selected_sample_ids: list[str],
    metric: str,
) -> float | None:
    rows_by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        rows_by_sample[str(row["sample_id"])].append(row)
    values: list[float] = []
    for sample_id in selected_sample_ids:
        for row in rows_by_sample[sample_id]:
            value = row.get(metric)
            if value is not None and value != "":
                values.append(float(value))
    return float(np.mean(values)) if values else None


def _write_sensitivity_summary(
    path: Path,
    model_data: dict[str, dict[str, Any]],
    same_hospital_rows: dict[str, list[dict[str, Any]]],
    samples: dict[str, tuple[int, int, int]],
    bootstrap_replicates: int,
    seed: int,
) -> None:
    sensitivity_metrics = (
        "absolute_probability_change",
        "feature_cosine_distance",
        "hospital_direction_alignment",
        "random_direction_alignment",
    )
    conditions: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for variant, data in model_data.items():
        conditions[variant] = {
            "same_hospital": same_hospital_rows[variant],
            "cross_hospital": [
                row
                for row in data["pairs"].values()
                if row["donor_hospital"] != row["source_hospital"]
            ],
        }

    point: dict[str, dict[str, dict[str, float | None]]] = {
        variant: {
            origin: {
                metric: _mean_context_metric(rows, list(samples), metric)
                for metric in sensitivity_metrics
            }
            for origin, rows in variant_conditions.items()
        }
        for variant, variant_conditions in conditions.items()
    }
    rng = np.random.default_rng(seed)
    bootstrap: dict[str, list[dict[str, dict[str, float | None]]]] = {
        variant: [] for variant in model_data
    }
    for _ in range(bootstrap_replicates):
        selected_sample_ids = _bootstrap_sample_ids(samples, rng)
        for variant, variant_conditions in conditions.items():
            bootstrap[variant].append(
                {
                    origin: {
                        metric: _mean_context_metric(rows, selected_sample_ids, metric)
                        for metric in sensitivity_metrics
                    }
                    for origin, rows in variant_conditions.items()
                }
            )

    fields = (
        "contrast",
        "variant",
        "donor_origin",
        "metric",
        "estimate",
        "ci_95_lower",
        "ci_95_upper",
        "unique_centers",
        "pair_count",
        "bootstrap_replicates",
        "valid_replicates",
    )
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        def write_summary_row(
            contrast: str,
            variant: str,
            donor_origin: str,
            metric: str,
            estimate: float | None,
            replicate_values: list[float | None],
            pair_count: int,
        ) -> None:
            valid = np.asarray(
                [value for value in replicate_values if value is not None],
                dtype=np.float64,
            )
            lower, upper = (
                np.quantile(valid, [0.025, 0.975]).tolist()
                if estimate is not None and len(valid)
                else (None, None)
            )
            writer.writerow(
                {
                    "contrast": contrast,
                    "variant": variant,
                    "donor_origin": donor_origin,
                    "metric": metric,
                    "estimate": estimate,
                    "ci_95_lower": lower,
                    "ci_95_upper": upper,
                    "unique_centers": len(samples),
                    "pair_count": pair_count,
                    "bootstrap_replicates": bootstrap_replicates,
                    "valid_replicates": len(valid),
                }
            )

        for variant, variant_conditions in conditions.items():
            for origin, rows in variant_conditions.items():
                for metric in sensitivity_metrics:
                    write_summary_row(
                        "mean",
                        variant,
                        origin,
                        metric,
                        point[variant][origin][metric],
                        [result[origin][metric] for result in bootstrap[variant]],
                        len(rows),
                    )
            for metric in sensitivity_metrics:
                delta_values = [
                    (
                        result["cross_hospital"][metric] - result["same_hospital"][metric]
                        if result["cross_hospital"][metric] is not None
                        and result["same_hospital"][metric] is not None
                        else None
                    )
                    for result in bootstrap[variant]
                ]
                cross_point = point[variant]["cross_hospital"][metric]
                same_point = point[variant]["same_hospital"][metric]
                estimate = (
                    cross_point - same_point
                    if cross_point is not None and same_point is not None
                    else None
                )
                write_summary_row(
                    "cross_hospital_minus_same_hospital",
                    variant,
                    "paired-origin-difference",
                    metric,
                    estimate,
                    delta_values,
                    len(variant_conditions["cross_hospital"])
                    + len(variant_conditions["same_hospital"]),
                )

        if {"simclr-frozen", "cross-hospital-frozen"} <= set(conditions):
            simclr_variant = "simclr-frozen"
            cross_variant = "cross-hospital-frozen"
            for metric in sensitivity_metrics:
                interaction_values: list[float | None] = []
                for cross_result, simclr_result in zip(
                    bootstrap[cross_variant], bootstrap[simclr_variant], strict=True
                ):
                    values = (
                        cross_result["cross_hospital"][metric],
                        cross_result["same_hospital"][metric],
                        simclr_result["cross_hospital"][metric],
                        simclr_result["same_hospital"][metric],
                    )
                    if all(value is not None for value in values):
                        numeric = [float(value) for value in values]
                        interaction_values.append(numeric[0] - numeric[1] - numeric[2] + numeric[3])
                    else:
                        interaction_values.append(None)
                cross_origin_change = (
                    point[cross_variant]["cross_hospital"][metric]
                    - point[cross_variant]["same_hospital"][metric]
                    if point[cross_variant]["cross_hospital"][metric] is not None
                    and point[cross_variant]["same_hospital"][metric] is not None
                    else None
                )
                simclr_origin_change = (
                    point[simclr_variant]["cross_hospital"][metric]
                    - point[simclr_variant]["same_hospital"][metric]
                    if point[simclr_variant]["cross_hospital"][metric] is not None
                    and point[simclr_variant]["same_hospital"][metric] is not None
                    else None
                )
                estimate = (
                    cross_origin_change - simclr_origin_change
                    if cross_origin_change is not None and simclr_origin_change is not None
                    else None
                )
                write_summary_row(
                    "pretraining_x_donor_origin_interaction",
                    "cross-hospital-frozen_minus_simclr-frozen",
                    "cross_hospital_minus_same_hospital",
                    metric,
                    estimate,
                    interaction_values,
                    len(conditions[cross_variant]["cross_hospital"])
                    + len(conditions[cross_variant]["same_hospital"]),
                )


def run_hospital_context_control(
    data_dir: Path,
    run_dir: Path,
    simclr_pairs_path: Path,
    cross_hospital_pairs_path: Path,
    output_dir: Path,
    bootstrap_replicates: int = 500,
    batch_size: int = 64,
    device_name: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Add a same-validation-hospital donor control to paired cross-hospital context results."""
    if bootstrap_replicates < 1:
        raise ValueError("Bootstrap replicate count must be at least one.")
    if batch_size < 1 or seed < 0:
        raise ValueError("Batch size must be positive and seed non-negative.")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing output directory: {output_dir}")
    for path in (simclr_pairs_path, cross_hospital_pairs_path):
        if not path.is_file():
            raise FileNotFoundError(f"Mechanism pair file does not exist: {path}")

    simclr_variant, simclr_data = _read_pairs(simclr_pairs_path)
    cross_variant, cross_data = _read_pairs(cross_hospital_pairs_path)
    if (simclr_variant, cross_variant) != ("simclr-frozen", "cross-hospital-frozen"):
        raise ValueError(
            "The control requires simclr-frozen and cross-hospital-frozen mechanism files."
        )
    _validate_pair_alignment(simclr_data, cross_data)
    simclr_metadata = _load_mechanism_metadata(simclr_pairs_path, simclr_variant)
    cross_metadata = _load_mechanism_metadata(cross_hospital_pairs_path, cross_variant)
    if simclr_metadata.get("analysis_seed") != cross_metadata.get("analysis_seed"):
        raise ValueError("The mechanism files must use the same analysis seed.")
    analysis_seed = int(simclr_metadata["analysis_seed"])
    if seed != analysis_seed:
        raise ValueError(
            f"Donor selection seed {seed} must match the mechanism analysis seed {analysis_seed}."
        )

    splits, split_metadata = _load_splits(data_dir, run_dir)
    source = splits.validation
    source_hospitals = set(source.hospital_ids)
    pair_source_hospitals = {
        source_hospital for _, source_hospital, _ in simclr_data["samples"].values()
    }
    if len(source_hospitals) != 1 or pair_source_hospitals != source_hospitals:
        raise ValueError(
            "Mechanism samples must belong to the single validation hospital in the selected run."
        )
    validation_hospital = next(iter(source_hospitals))
    existing_donor_hospitals = {row["donor_hospital"] for row in simclr_data["pairs"].values()}
    if validation_hospital in existing_donor_hospitals:
        raise ValueError("The input mechanism files already contain validation-hospital donors.")

    sample_ids = list(simclr_data["samples"])
    same_hospital_donors = _sample_same_hospital_donors(
        source,
        sample_ids,
        simclr_data["samples"],
        analysis_seed,
    )
    device = _resolve_device(device_name)
    variants = {
        simclr_variant: (simclr_pairs_path, simclr_data),
        cross_variant: (cross_hospital_pairs_path, cross_data),
    }
    checkpoints: dict[str, dict[str, Any]] = {}
    for variant, (_, data) in variants.items():
        checkpoint_path, checkpoint = _find_checkpoint(run_dir, variant)
        if int(checkpoint.get("seed", -1)) != int(simclr_metadata["training_seed"]):
            raise ValueError(f"Checkpoint seed does not match mechanism output for {variant}.")
        if int(checkpoint.get("seed", -1)) != int(cross_metadata["training_seed"]):
            raise ValueError("SimCLR and cross-hospital checkpoints must have the same seed.")
        checkpoints[variant] = {"path": checkpoint_path, "checkpoint": checkpoint, **data}

    sample_index_by_id = {
        int(sample_id): index for index, sample_id in enumerate(source.sample_ids)
    }
    same_hospital_rows: list[dict[str, Any]] = []
    same_hospital_rows_by_variant: dict[str, list[dict[str, Any]]] = {}
    combined_paths: dict[str, Path] = {}
    output_dir.mkdir(parents=True)

    for variant, checkpoint_data in checkpoints.items():
        model = _load_checkpoint_model(checkpoint_data["checkpoint"], device)
        config = ExperimentConfig(
            data_dir=data_dir,
            output_dir=run_dir,
            batch_size=batch_size,
            num_workers=0,
            seed=analysis_seed,
            device=device_name,
            download=False,
        )
        training_features, training_hospital_ids = _training_features(
            model.encoder, splits.train, config, device
        )
        direction_train_indices, _ = _hospital_probe_split(training_hospital_ids, analysis_seed)
        hospital_direction = _hospital_direction(
            training_features[direction_train_indices],
            [training_hospital_ids[index] for index in direction_train_indices],
        )
        random_direction = F.normalize(
            torch.randn(
                hospital_direction.shape,
                generator=torch.Generator().manual_seed(analysis_seed),
            ),
            dim=0,
        )

        model_rows: list[dict[str, Any]] = []
        for start in range(0, len(sample_ids), batch_size):
            batch_sample_ids = sample_ids[start : start + batch_size]
            source_indices = [sample_index_by_id[int(sample_id)] for sample_id in batch_sample_ids]
            donor_indices = [same_hospital_donors[sample_id] for sample_id in batch_sample_ids]
            source_images = torch.stack([source[index][0] for index in source_indices])
            swapped_images = torch.stack(
                [
                    swap_context(source[source_index][0], source[donor_index][0])
                    for source_index, donor_index in zip(source_indices, donor_indices, strict=True)
                ]
            )
            with torch.inference_mode():
                original_features, original_probabilities = _model_outputs(
                    model, source_images, device
                )
                swapped_features, swapped_probabilities = _model_outputs(
                    model, swapped_images, device
                )
            for offset, sample_id in enumerate(batch_sample_ids):
                saved_original = checkpoint_data["original_probabilities"][sample_id]
                if not np.isclose(
                    float(original_probabilities[offset]),
                    saved_original,
                    rtol=0,
                    atol=1e-4,
                ):
                    raise ValueError(
                        f"Recomputed original probability does not align for sample {sample_id} "
                        f"and {variant}."
                    )
                displacement = swapped_features[offset] - original_features[offset]
                hospital_alignment, random_alignment = _alignments(
                    displacement, hospital_direction, random_direction
                )
                source_index = source_indices[offset]
                donor_index = donor_indices[offset]
                row: dict[str, Any] = {
                    "variant": variant,
                    "training_seed": checkpoint_data["checkpoint"]["seed"],
                    "analysis_seed": analysis_seed,
                    "sample_id": source.sample_ids[source_index],
                    "slide_id": source.slide_ids[source_index],
                    "source_hospital": source.hospital_ids[source_index],
                    "label": source[source_index][1],
                    "donor_hospital": source.hospital_ids[donor_index],
                    "donor_sample_id": source.sample_ids[donor_index],
                    "original_probability": float(original_probabilities[offset]),
                    "swapped_probability": float(swapped_probabilities[offset]),
                    "absolute_probability_change": abs(
                        float(swapped_probabilities[offset]) - float(original_probabilities[offset])
                    ),
                    "feature_displacement_l2": float(torch.linalg.vector_norm(displacement)),
                    "feature_cosine_distance": float(
                        1
                        - F.cosine_similarity(
                            original_features[offset].unsqueeze(0),
                            swapped_features[offset].unsqueeze(0),
                        )[0]
                    ),
                    "hospital_direction_alignment": hospital_alignment,
                    "random_direction_alignment": random_alignment,
                }
                model_rows.append(row)
        same_hospital_rows.extend(model_rows)
        same_hospital_rows_by_variant[variant] = model_rows

        source_pair_path = variants[variant][0]
        combined_rows = _read_original_rows(source_pair_path) + model_rows
        combined_path = output_dir / f"{variant}-with-same-hospital-control.csv"
        _write_rows(combined_path, combined_rows)
        combined_paths[variant] = combined_path

    _write_rows(output_dir / "same_hospital_pairs.csv", same_hospital_rows)
    _write_sensitivity_summary(
        output_dir / "context_sensitivity_summary.csv",
        {variant: {"pairs": data["pairs"]} for variant, (_, data) in variants.items()},
        same_hospital_rows_by_variant,
        simclr_data["samples"],
        bootstrap_replicates,
        analysis_seed,
    )
    performance_metadata = run_mechanism_performance(
        combined_paths[simclr_variant],
        combined_paths[cross_variant],
        output_dir / "performance",
        bootstrap_replicates=bootstrap_replicates,
        seed=analysis_seed,
    )
    metadata = {
        "variants": [simclr_variant, cross_variant],
        "training_seed": int(simclr_metadata["training_seed"]),
        "analysis_seed": analysis_seed,
        "validation_hospital": validation_hospital,
        "validation_sample_count": len(sample_ids),
        "same_hospital_donor_count": len(same_hospital_donors),
        "same_hospital_donor_rule": (
            "sample a donor slide uniformly from other validation slides, then a patch uniformly "
            "from that slide; donor labels are not used for selection or evaluation"
        ),
        "donor_labels_used": False,
        "cross_hospital_donors": sorted(existing_donor_hospitals),
        "split_metadata": split_metadata,
        "bootstrap_replicates": bootstrap_replicates,
        "device": str(device),
        "test_split_used": False,
        "training_performed": False,
        "performance_analysis": performance_metadata,
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add a same-validation-hospital donor control to context-swap analysis."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--simclr-pairs", type=Path, required=True)
    parser.add_argument("--cross-hospital-pairs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    metadata = run_hospital_context_control(
        args.data_dir,
        args.run_dir,
        args.simclr_pairs,
        args.cross_hospital_pairs,
        args.output_dir,
        bootstrap_replicates=args.bootstrap_replicates,
        batch_size=args.batch_size,
        device_name=args.device,
        seed=args.seed,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
