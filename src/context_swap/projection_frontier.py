from __future__ import annotations

import argparse
import csv
import html
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import Dataset, Subset

from context_swap.data import (
    CamelyonSplits,
    HospitalImageDataset,
    LabeledViewDataset,
    load_camelyon17,
)
from context_swap.metrics import binary_classification_metrics
from context_swap.models import SimCLRModel
from context_swap.train import (
    _hospital_direction,
    _hospital_probe_accuracy,
    _hospital_probe_split,
    _loader,
    _project_features,
    _resolve_device,
)

DEFAULT_STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)
SIMCLR_VARIANTS = (
    "simclr",
    "same-hospital",
    "cross-hospital",
    "hospital-diverse",
    "morphology-matched",
)
CSV_FIELDS = (
    "variant",
    "direction",
    "strength",
    "hospital_probe_accuracy",
    "removed_training_variance_fraction",
    "validation_count",
    "validation_positive_rate",
    "validation_auroc",
    "validation_auprc",
    "validation_brier_score",
    "test_count",
    "test_positive_rate",
    "test_auroc",
    "test_auprc",
    "test_brier_score",
)


def _validate_strengths(strengths: list[float] | tuple[float, ...]) -> tuple[float, ...]:
    if not strengths:
        raise ValueError("At least one projection strength is required.")
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in strengths):
        raise ValueError("Projection strengths must be finite values between zero and one.")
    if len(set(strengths)) != len(strengths):
        raise ValueError("Projection strengths must be unique.")
    return tuple(sorted(strengths))


def _select_training_indices(
    dataset: HospitalImageDataset,
    max_per_hospital: int,
    seed: int,
) -> list[int]:
    if max_per_hospital < 2:
        raise ValueError("At least two training samples per hospital are required.")
    grouped_indices: dict[int, list[int]] = {}
    for index, hospital_id in enumerate(dataset.hospital_ids):
        grouped_indices.setdefault(hospital_id, []).append(index)
    if len(grouped_indices) < 2:
        raise ValueError("Projection frontier analysis requires at least two training hospitals.")

    sample_count = min(max_per_hospital, min(map(len, grouped_indices.values())))
    if sample_count < 2:
        raise ValueError("At least two training samples per hospital are required.")
    sampler = random.Random(seed)
    selected: list[int] = []
    for hospital_id in sorted(grouped_indices):
        indices = grouped_indices[hospital_id]
        selected.extend(
            sampler.sample(indices, sample_count) if len(indices) > sample_count else indices
        )
    return selected


def _select_evaluation_indices(dataset: HospitalImageDataset, sample_count: int, seed: int) -> list[int]:
    if sample_count < 0:
        raise ValueError("Evaluation sample count must be non-negative.")
    count = len(dataset) if sample_count == 0 else min(sample_count, len(dataset))
    if count < 2:
        raise ValueError("At least two evaluation samples are required.")
    return random.Random(seed).sample(range(len(dataset)), count)


@torch.inference_mode()
def _extract_features(
    encoder: nn.Module,
    dataset: HospitalImageDataset,
    indices: list[int],
    batch_size: int,
    num_workers: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, np.ndarray]:
    if not indices:
        raise ValueError("Cannot extract features from an empty sample.")
    subset: Dataset = Subset(LabeledViewDataset(dataset, augment=False), indices)
    loader = _loader(
        subset,
        batch_size,
        num_workers,
        shuffle=False,
        seed=seed,
        device=device,
    )
    encoder.eval()
    feature_batches: list[torch.Tensor] = []
    label_batches: list[torch.Tensor] = []
    for images, labels, _ in loader:
        feature_batches.append(encoder(images.to(device, non_blocking=True)).cpu())
        label_batches.append(labels.to(dtype=torch.int64).cpu())
    return torch.cat(feature_batches), torch.cat(label_batches).numpy()


def _fit_tumor_head(
    features: torch.Tensor,
    labels: np.ndarray,
    seed: int,
) -> Pipeline:
    if np.unique(labels).size != 2:
        raise ValueError("Tumor-head training sample must contain both tumor classes.")
    head = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=300, random_state=seed),
    )
    head.fit(features.numpy(), labels)
    return head


def _predict_probabilities(head: Pipeline, features: torch.Tensor) -> np.ndarray:
    probabilities = head.predict_proba(features.numpy())
    classes = head.named_steps["logisticregression"].classes_
    positive_index = int(np.flatnonzero(classes == 1)[0])
    return probabilities[:, positive_index]


def _evaluate_feature_frontier(
    *,
    variant: str,
    training_features: torch.Tensor,
    training_labels: np.ndarray,
    training_hospitals: list[int],
    validation_features: torch.Tensor,
    validation_labels: np.ndarray,
    strengths: tuple[float, ...],
    seed: int,
    test_features: torch.Tensor | None = None,
    test_labels: np.ndarray | None = None,
    test_strength: float | None = None,
) -> list[dict[str, Any]]:
    if training_features.ndim != 2 or validation_features.ndim != 2:
        raise ValueError("Training and validation features must be 2D matrices.")
    if training_features.shape[1] != validation_features.shape[1]:
        raise ValueError("Training and validation feature dimensions must match.")
    if training_features.shape[0] != len(training_labels) or len(training_labels) != len(
        training_hospitals
    ):
        raise ValueError("Training features, labels, and hospital IDs must be aligned.")
    if validation_features.shape[0] != len(validation_labels):
        raise ValueError("Validation features and labels must be aligned.")
    if np.unique(validation_labels).size != 2:
        raise ValueError("Validation sample must contain both tumor classes to measure AUROC.")
    if not torch.isfinite(training_features).all() or not torch.isfinite(validation_features).all():
        raise ValueError("Features must contain only finite values.")
    if not np.isin(training_labels, (0, 1)).all() or not np.isin(
        validation_labels, (0, 1)
    ).all():
        raise ValueError("Tumor labels must be binary values 0 or 1.")
    if test_strength is not None:
        if test_strength not in strengths:
            raise ValueError("Test strength must be included in the validation strength grid.")
        if test_features is None or test_labels is None:
            raise ValueError("Test features and labels are required when test strength is set.")
        if test_features.shape[0] != len(test_labels):
            raise ValueError("Test features and labels must be aligned.")
        if test_features.shape[1] != training_features.shape[1]:
            raise ValueError("Training and test feature dimensions must match.")
        if not torch.isfinite(test_features).all() or not np.isin(test_labels, (0, 1)).all():
            raise ValueError("Test features must be finite and labels must be binary.")
        if np.unique(test_labels).size != 2:
            raise ValueError("Test sample must contain both tumor classes to measure AUROC.")

    probe_train_indices, _ = _hospital_probe_split(training_hospitals, seed)
    hospital_direction = _hospital_direction(
        training_features[probe_train_indices],
        [training_hospitals[index] for index in probe_train_indices],
    )
    generator = torch.Generator().manual_seed(seed)
    random_direction = torch.randn(hospital_direction.shape, generator=generator)
    random_direction = torch.nn.functional.normalize(random_direction, dim=0)

    total_variance = training_features.var(dim=0, unbiased=False).sum()
    if total_variance <= torch.finfo(training_features.dtype).eps:
        raise ValueError("Cannot measure projection variance for constant training features.")

    rows: list[dict[str, Any]] = []
    for direction_name, direction in (
        ("hospital", hospital_direction),
        ("random", random_direction),
    ):
        direction_variance = (training_features @ direction).var(unbiased=False)
        for strength in strengths:
            projected_training = _project_features(training_features, direction, strength)
            projected_validation = _project_features(validation_features, direction, strength)
            head = _fit_tumor_head(projected_training, training_labels, seed)
            validation_probabilities = _predict_probabilities(head, projected_validation)
            validation_metrics = binary_classification_metrics(
                validation_labels, validation_probabilities
            )
            row: dict[str, Any] = {
                "variant": variant,
                "direction": direction_name,
                "strength": strength,
                "hospital_probe_accuracy": _hospital_probe_accuracy(
                    projected_training, training_hospitals, seed
                ),
                "removed_training_variance_fraction": float(
                    (strength**2 * direction_variance / total_variance).item()
                ),
                **{
                    f"validation_{key}": value
                    for key, value in validation_metrics.items()
                },
                "test_count": None,
                "test_positive_rate": None,
                "test_auroc": None,
                "test_auprc": None,
                "test_brier_score": None,
            }
            if test_strength == strength and test_features is not None and test_labels is not None:
                test_probabilities = _predict_probabilities(
                    head, _project_features(test_features, direction, strength)
                )
                test_metrics = binary_classification_metrics(test_labels, test_probabilities)
                row.update({f"test_{key}": value for key, value in test_metrics.items()})
            rows.append(row)
    return rows


def _find_checkpoint(run_dir: Path, variant: str) -> Path:
    candidates = (
        run_dir / variant / f"{variant}-simclr.pt",
        run_dir / f"{variant}-simclr.pt",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    expected = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"Could not find the {variant} SimCLR checkpoint; checked {expected}.")


def _load_encoder(checkpoint_path: Path, variant: str, device: torch.device) -> nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("variant") != variant:
        raise ValueError(
            f"Checkpoint variant {checkpoint.get('variant')!r} does not match {variant!r}."
        )
    state_dict = checkpoint.get("state_dict")
    if not isinstance(state_dict, dict):
        raise TypeError(f"Checkpoint has no valid state_dict: {checkpoint_path}")
    model = SimCLRModel()
    model.load_state_dict(state_dict, strict=True)
    return model.encoder.to(device).eval()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _write_frontier_svg(path: Path, rows: list[dict[str, Any]]) -> None:
    variants = list(dict.fromkeys(row["variant"] for row in rows))
    width = 760
    panel_height = 360
    height = 72 + panel_height * len(variants)
    left, right, top, bottom = 82, 34, 62, 58
    plot_width = width - left - right
    plot_height = panel_height - top - bottom
    svg = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="white"/>',
        (
            '<style>text{font-family:Arial,sans-serif;fill:#222} '
            '.small{font-size:12px}.axis{font-size:13px}.title{font-size:19px;font-weight:bold}</style>'
        ),
        '<text x="30" y="30" class="title">Validation tumor AUROC vs training hospital-probe accuracy</text>',
    ]
    for panel_index, variant in enumerate(variants):
        panel_top = 54 + panel_index * panel_height
        plot_top = panel_top + top
        panel_rows = [row for row in rows if row["variant"] == variant]
        for tick in range(0, 11, 2):
            value = tick / 10
            x = left + value * plot_width
            y = plot_top + plot_height - value * plot_height
            svg.extend(
                [
                    (
                        f'<line x1="{x:.1f}" y1="{plot_top}" x2="{x:.1f}" '
                        f'y2="{plot_top + plot_height}" stroke="#e5e5e5"/>'
                    ),
                    (
                        f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" '
                        f'y2="{y:.1f}" stroke="#e5e5e5"/>'
                    ),
                    (
                        f'<text x="{x:.1f}" y="{plot_top + plot_height + 20}" '
                        f'text-anchor="middle" class="small">{value:.1f}</text>'
                    ),
                    (
                        f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" '
                        f'class="small">{value:.1f}</text>'
                    ),
                ]
            )
        svg.extend(
            [
                (
                    f'<text x="{left + plot_width / 2:.1f}" y="{panel_top + panel_height - 12}" '
                    f'text-anchor="middle" class="axis">Training hospital-probe accuracy</text>'
                ),
                (
                    f'<text transform="translate(22 {plot_top + plot_height / 2:.1f}) rotate(-90)" '
                    f'text-anchor="middle" class="axis">Validation AUROC</text>'
                ),
                (
                    f'<text x="{left}" y="{panel_top + 20}" class="axis">'
                    f'{html.escape(variant)}</text>'
                ),
            ]
        )
        for direction_index, direction_name in enumerate(("hospital", "random")):
            series = sorted(
                (row for row in panel_rows if row["direction"] == direction_name),
                key=lambda row: row["strength"],
            )
            color = "#1f77b4" if direction_name == "hospital" else "#d95f02"
            points: list[tuple[float, float, dict[str, Any]]] = []
            for row in series:
                auroc = row["validation_auroc"]
                if auroc is None:
                    continue
                x = left + float(row["hospital_probe_accuracy"]) * plot_width
                y = plot_top + plot_height - float(auroc) * plot_height
                points.append((x, y, row))
            if len(points) > 1:
                coordinates = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in points)
                svg.append(
                    f'<polyline points="{coordinates}" fill="none" stroke="{color}" '
                    'stroke-width="1.5" opacity="0.7"/>'
                )
            for point_index, (x, y, row) in enumerate(points):
                shape = (
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}"/>'
                    if direction_index == 0
                    else f'<rect x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" height="8" '
                    f'fill="{color}"/>'
                )
                offset = -10 if point_index % 2 == 0 else 16
                svg.extend(
                    [
                        shape,
                        (
                            f'<text x="{x + 6:.1f}" y="{y + offset:.1f}" class="small">'
                            f'{float(row["strength"]):g}</text>'
                        ),
                    ]
                )
        legend_y = panel_top + 23
        svg.extend(
            [
                f'<circle cx="{left + plot_width - 190}" cy="{legend_y - 4}" r="5" fill="#1f77b4"/>',
                (
                    f'<text x="{left + plot_width - 178}" y="{legend_y}" class="small">'
                    'hospital direction</text>'
                ),
                (
                    f'<rect x="{left + plot_width - 75}" y="{legend_y - 8}" width="8" height="8" '
                    'fill="#d95f02"/>'
                ),
                f'<text x="{left + plot_width - 62}" y="{legend_y}" class="small">random direction</text>',
            ]
        )
    svg.append("</svg>")
    path.write_text("\n".join(svg) + "\n")


def run_projection_frontier(
    splits: CamelyonSplits,
    run_dir: Path,
    output_dir: Path,
    variants: tuple[str, ...] = ("simclr", "cross-hospital"),
    strengths: tuple[float, ...] = DEFAULT_STRENGTHS,
    sample_count: int = 512,
    max_train_per_hospital: int = 512,
    batch_size: int = 64,
    num_workers: int = 4,
    device: str = "auto",
    seed: int = 42,
    test_strength: float | None = None,
) -> list[dict[str, Any]]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")
    if not variants or len(set(variants)) != len(variants):
        raise ValueError("Select one or more unique SimCLR variants.")
    unknown_variants = set(variants) - set(SIMCLR_VARIANTS)
    if unknown_variants:
        raise ValueError(f"Unsupported SimCLR variants: {sorted(unknown_variants)}")
    if seed < 0:
        raise ValueError("Seed must be non-negative.")
    if batch_size < 1 or num_workers < 0:
        raise ValueError("Batch size must be positive and num_workers non-negative.")
    if max_train_per_hospital < 2:
        raise ValueError("At least two training samples per hospital are required.")
    if sample_count < 0:
        raise ValueError("Evaluation sample count must be non-negative.")
    strength_grid = _validate_strengths(strengths)
    if test_strength is not None and test_strength not in strength_grid:
        raise ValueError("Test strength must be included in the validation strength grid.")

    training_indices = _select_training_indices(splits.train, max_train_per_hospital, seed)
    validation_indices = _select_evaluation_indices(splits.validation, sample_count, seed + 1)
    test_indices = (
        _select_evaluation_indices(splits.test, sample_count, seed + 2)
        if test_strength is not None
        else None
    )
    training_hospitals = [splits.train.hospital_ids[index] for index in training_indices]
    probe_train_indices, probe_test_indices = _hospital_probe_split(training_hospitals, seed)
    device_value = _resolve_device(device)
    result_rows: list[dict[str, Any]] = []
    variant_metadata: dict[str, dict[str, Any]] = {}

    for variant in variants:
        checkpoint_path = _find_checkpoint(run_dir, variant)
        encoder = _load_encoder(checkpoint_path, variant, device_value)
        training_features, training_labels = _extract_features(
            encoder,
            splits.train,
            training_indices,
            batch_size,
            num_workers,
            seed,
            device_value,
        )
        validation_features, validation_labels = _extract_features(
            encoder,
            splits.validation,
            validation_indices,
            batch_size,
            num_workers,
            seed + 1,
            device_value,
        )
        test_features: torch.Tensor | None = None
        test_labels: np.ndarray | None = None
        if test_indices is not None:
            test_features, test_labels = _extract_features(
                encoder,
                splits.test,
                test_indices,
                batch_size,
                num_workers,
                seed + 2,
                device_value,
            )
        result_rows.extend(
            _evaluate_feature_frontier(
                variant=variant,
                training_features=training_features,
                training_labels=training_labels,
                training_hospitals=[
                    splits.train.hospital_ids[index] for index in training_indices
                ],
                validation_features=validation_features,
                validation_labels=validation_labels,
                strengths=strength_grid,
                seed=seed,
                test_features=test_features,
                test_labels=test_labels,
                test_strength=test_strength,
            )
        )
        variant_metadata[variant] = {
            "checkpoint": str(checkpoint_path),
            "training_samples": len(training_indices),
            "training_hospitals": sorted(
                {splits.train.hospital_ids[index] for index in training_indices}
            ),
            "validation_samples": len(validation_indices),
            "validation_hospitals": sorted(
                {splits.validation.hospital_ids[index] for index in validation_indices}
            ),
            "test_samples": len(test_indices) if test_indices is not None else 0,
            "test_hospitals": (
                sorted({splits.test.hospital_ids[index] for index in test_indices})
                if test_indices is not None
                else []
            ),
        }
        del encoder

    output_dir.mkdir(parents=True)
    _write_csv(output_dir / "projection_frontier.csv", result_rows)
    _write_frontier_svg(output_dir / "projection_frontier.svg", result_rows)
    metadata = {
        "analysis": "partial hospital-direction projection frontier",
        "seed": seed,
        "strengths": list(strength_grid),
        "test_strength": test_strength,
        "selection_split": "validation",
        "test_evaluation": (
            "Only the explicitly selected strength and its matched random-direction control."
            if test_strength is not None
            else "Not evaluated; pass --test-strength after choosing a strength on validation."
        ),
        "training": "Frozen-encoder feature extraction and logistic heads only; no pretraining or fine-tuning.",
        "probe": "Direction estimated from 80% of sampled training features; probe evaluated on the held-out 20%.",
        "hospital_probe_training_sample_ids": [
            splits.train.sample_ids[training_indices[index]] for index in probe_train_indices
        ],
        "hospital_probe_evaluation_sample_ids": [
            splits.train.sample_ids[training_indices[index]] for index in probe_test_indices
        ],
        "selected_samples": {
            "training": [
                {
                    "sample_id": splits.train.sample_ids[index],
                    "slide_id": splits.train.slide_ids[index],
                    "hospital_id": splits.train.hospital_ids[index],
                }
                for index in training_indices
            ],
            "validation": [
                {
                    "sample_id": splits.validation.sample_ids[index],
                    "slide_id": splits.validation.slide_ids[index],
                    "hospital_id": splits.validation.hospital_ids[index],
                }
                for index in validation_indices
            ],
            "test": [
                {
                    "sample_id": splits.test.sample_ids[index],
                    "slide_id": splits.test.slide_ids[index],
                    "hospital_id": splits.test.hospital_ids[index],
                }
                for index in test_indices or ()
            ],
        },
        "variants": variant_metadata,
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    return result_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate partial hospital-direction projection strengths without model training."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=SIMCLR_VARIANTS,
        default=["simclr", "cross-hospital"],
    )
    parser.add_argument("--strengths", nargs="+", type=float, default=list(DEFAULT_STRENGTHS))
    parser.add_argument("--test-strength", type=float)
    parser.add_argument("--sample-count", type=int, default=512)
    parser.add_argument("--max-train-per-hospital", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()

    splits = load_camelyon17(args.data_dir, download=args.allow_download)
    run_projection_frontier(
        splits,
        args.run_dir,
        args.output_dir,
        variants=tuple(args.variants),
        strengths=tuple(args.strengths),
        sample_count=args.sample_count,
        max_train_per_hospital=args.max_train_per_hospital,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
        seed=args.seed,
        test_strength=args.test_strength,
    )


if __name__ == "__main__":
    main()
