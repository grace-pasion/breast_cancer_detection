from __future__ import annotations

import argparse
import csv
import html
import json
import random
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from context_swap.data import (
    CamelyonSplits,
    HospitalImageDataset,
    MorphologyMatchedDonorSampler,
    context_replacement_fraction,
    load_camelyon17,
    swap_context_dose,
)
from context_swap.generalization import build_hospital_fold
from context_swap.metrics import binary_classification_metrics, calibration_metrics
from context_swap.models import BinaryClassifier, load_binary_classifier_checkpoint

DonorMode = Literal["random", "morphology-matched"]
DEFAULT_DOSES = (0.0, 0.25, 0.5, 0.75, 1.0)
BOOTSTRAP_METRICS = (
    "auroc",
    "auprc",
    "brier_score",
    "calibration_in_the_large",
    "calibration_slope",
    "mean_abs_probability_change",
    "mean_feature_cosine_distance",
)
RELIABILITY_BIN_COUNT = 10
METRIC_FIELDS = (
    "model",
    "split",
    "donor_mode",
    "donor_hospital",
    "donor_replicate",
    "dose",
    "actual_context_fraction",
    "count",
    "positive_rate",
    "auroc",
    "auprc",
    "brier_score",
    "calibration_in_the_large",
    "calibration_slope",
    "mean_abs_probability_change",
    "mean_feature_cosine_distance",
    *(
        field
        for metric in BOOTSTRAP_METRICS
        for field in (
            f"{metric}_ci_lower",
            f"{metric}_ci_upper",
            f"{metric}_ci_valid_replicates",
        )
    ),
)
RELIABILITY_FIELDS = (
    "model",
    "split",
    "donor_mode",
    "donor_hospital",
    "donor_replicate",
    "dose",
    "actual_context_fraction",
    "bin_index",
    "bin_lower",
    "bin_upper",
    "count",
    "mean_probability",
    "mean_probability_ci_lower",
    "mean_probability_ci_upper",
    "mean_probability_ci_valid_replicates",
    "observed_rate",
    "observed_rate_ci_lower",
    "observed_rate_ci_upper",
    "observed_rate_ci_valid_replicates",
)
CALIBRATION_FIELDS = (
    "model",
    "split",
    "donor_mode",
    "donor_hospital",
    "donor_replicate",
    "dose",
    "actual_context_fraction",
    "count",
    "positive_rate",
    "calibration_in_the_large",
    "calibration_slope",
    "calibration_in_the_large_ci_lower",
    "calibration_in_the_large_ci_upper",
    "calibration_in_the_large_ci_valid_replicates",
    "calibration_slope_ci_lower",
    "calibration_slope_ci_upper",
    "calibration_slope_ci_valid_replicates",
)
DONOR_SENSITIVITY_FIELDS = (
    "model",
    "split",
    "donor_mode",
    "donor_hospital",
    "dose",
    "actual_context_fraction",
    "metric",
    "donor_replicates",
    "valid_donor_replicates",
    "mean",
    "sample_std",
    "min",
    "max",
)
PREDICTION_FIELDS = (
    "model",
    "split",
    "donor_mode",
    "donor_hospital",
    "donor_replicate",
    "dose",
    "actual_context_fraction",
    "sample_id",
    "slide_id",
    "donor_sample_id",
    "donor_slide_id",
    "hospital_id",
    "label",
    "probability",
    "abs_probability_change",
    "feature_cosine_distance",
)


class _DoseViewDataset(Dataset[tuple[torch.Tensor, int, int, int, int]]):
    def __init__(
        self,
        source: HospitalImageDataset,
        source_indices: list[int],
        dose: float | None = None,
        donors: HospitalImageDataset | None = None,
        donor_indices: list[int] | None = None,
    ) -> None:
        if (donors is None) != (donor_indices is None):
            raise ValueError("Donor data and donor indices must be provided together.")
        if donor_indices is not None and len(donor_indices) != len(source_indices):
            raise ValueError("Source and donor index lists must have equal lengths.")
        self.source = source
        self.source_indices = source_indices
        self.dose = dose
        self.donors = donors
        self.donor_indices = donor_indices

    def __len__(self) -> int:
        return len(self.source_indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int, int, int]:
        source_index = self.source_indices[index]
        image, label, hospital_id = self.source[source_index]
        if self.dose is not None:
            if self.donors is None or self.donor_indices is None:
                raise ValueError("A context dose requires donor images.")
            donor_image, _, _ = self.donors[self.donor_indices[index]]
            image = swap_context_dose(image, donor_image, self.dose)
        return (
            image,
            label,
            hospital_id,
            self.source.slide_ids[source_index],
            self.source.sample_ids[source_index],
        )


@dataclass
class _Predictions:
    labels: np.ndarray
    hospitals: np.ndarray
    slides: np.ndarray
    samples: np.ndarray
    probabilities: np.ndarray
    features: np.ndarray | None = None
    feature_distances: np.ndarray | None = None


def _slide_bootstrap_weights(
    slides: np.ndarray,
    bootstrap_replicates: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if bootstrap_replicates < 1:
        raise ValueError("Bootstrap replicate count must be positive.")
    slide_values = np.unique(np.asarray(slides, dtype=np.int64))
    if slide_values.size == 0:
        raise ValueError("Cannot bootstrap an empty set of slides.")
    rng = np.random.default_rng(seed)
    sampled_slide_indices = rng.integers(
        0,
        slide_values.size,
        size=(bootstrap_replicates, slide_values.size),
    )
    weights = np.zeros(
        (bootstrap_replicates, slide_values.size),
        dtype=np.int64,
    )
    for replicate, indices in enumerate(sampled_slide_indices):
        weights[replicate] = np.bincount(indices, minlength=slide_values.size)
    return slide_values, weights


def _bootstrap_metric_intervals(
    labels: np.ndarray,
    probabilities: np.ndarray,
    slides: np.ndarray,
    slide_values: np.ndarray,
    slide_weights: np.ndarray,
    mean_values: dict[str, np.ndarray],
) -> dict[str, float | int | None]:
    if not (labels.shape == probabilities.shape == slides.shape):
        raise ValueError("Labels, probabilities, and slide IDs must align.")
    if slide_weights.ndim != 2 or slide_weights.shape[1] != len(slide_values):
        raise ValueError("Bootstrap slide weights do not match the slide IDs.")
    slide_indices = np.searchsorted(slide_values, slides)
    if np.any(slide_indices >= len(slide_values)) or not np.array_equal(
        slide_values[slide_indices],
        slides,
    ):
        raise ValueError("Prediction slides do not match the bootstrap slide sample.")
    for name, values in mean_values.items():
        if values.shape != labels.shape:
            raise ValueError(f"Bootstrap values for {name} do not align with labels.")

    distributions: dict[str, list[float]] = {
        metric: [] for metric in BOOTSTRAP_METRICS
    }
    for replicate_weights in slide_weights:
        weights = replicate_weights[slide_indices]
        included = weights > 0
        replicate_labels = labels[included]
        replicate_probabilities = probabilities[included]
        replicate_weights = weights[included]
        if replicate_labels.size == 0:
            continue
        if np.unique(replicate_labels).size == 2:
            distributions["auroc"].append(
                float(
                    roc_auc_score(
                        replicate_labels,
                        replicate_probabilities,
                        sample_weight=replicate_weights,
                    )
                )
            )
        if np.any(replicate_labels == 1):
            distributions["auprc"].append(
                float(
                    average_precision_score(
                        replicate_labels,
                        replicate_probabilities,
                        sample_weight=replicate_weights,
                    )
                )
            )
        calibration = calibration_metrics(
            replicate_labels,
            replicate_probabilities,
            sample_weight=replicate_weights,
        )
        for metric in ("calibration_in_the_large", "calibration_slope"):
            value = calibration[metric]
            if value is not None:
                distributions[metric].append(value)
        distributions["brier_score"].append(
            float(
                np.average(
                    np.square(replicate_probabilities - replicate_labels),
                    weights=replicate_weights,
                )
            )
        )
        for metric, values in mean_values.items():
            distributions[metric].append(
                float(np.average(values[included], weights=replicate_weights))
            )

    intervals: dict[str, float | int | None] = {}
    for metric, values in distributions.items():
        if values:
            lower, upper = np.quantile(values, [0.025, 0.975])
            intervals[f"{metric}_ci_lower"] = float(lower)
            intervals[f"{metric}_ci_upper"] = float(upper)
        else:
            intervals[f"{metric}_ci_lower"] = None
            intervals[f"{metric}_ci_upper"] = None
        intervals[f"{metric}_ci_valid_replicates"] = len(values)
    return intervals


def _bootstrap_calibration_intervals(
    labels: np.ndarray,
    probabilities: np.ndarray,
    slides: np.ndarray,
    slide_values: np.ndarray,
    slide_weights: np.ndarray,
) -> dict[str, float | int | None]:
    if not (labels.shape == probabilities.shape == slides.shape):
        raise ValueError("Calibration labels, probabilities, and slide IDs must align.")
    if slide_weights.ndim != 2 or slide_weights.shape[1] != len(slide_values):
        raise ValueError("Calibration bootstrap weights do not match the slide IDs.")
    slide_indices = np.searchsorted(slide_values, slides)
    if np.any(slide_indices >= len(slide_values)) or not np.array_equal(
        slide_values[slide_indices],
        slides,
    ):
        raise ValueError("Calibration prediction slides do not match the bootstrap sample.")

    distributions: dict[str, list[float]] = {
        "calibration_in_the_large": [],
        "calibration_slope": [],
    }
    for replicate_weights in slide_weights:
        weights = replicate_weights[slide_indices]
        included = weights > 0
        if np.unique(labels[included]).size != 2:
            continue
        calibration = calibration_metrics(
            labels[included],
            probabilities[included],
            sample_weight=weights[included],
        )
        for metric, value in calibration.items():
            if value is not None:
                distributions[metric].append(value)

    intervals: dict[str, float | int | None] = {}
    for metric, values in distributions.items():
        if values:
            lower, upper = np.quantile(values, [0.025, 0.975])
            intervals[f"{metric}_ci_lower"] = float(lower)
            intervals[f"{metric}_ci_upper"] = float(upper)
        else:
            intervals[f"{metric}_ci_lower"] = None
            intervals[f"{metric}_ci_upper"] = None
        intervals[f"{metric}_ci_valid_replicates"] = len(values)
    return intervals


def _predict(
    model: BinaryClassifier,
    dataset: Dataset[tuple[torch.Tensor, int, int, int, int]],
    batch_size: int,
    num_workers: int,
    device: torch.device,
    reference_features: np.ndarray | None = None,
    capture_features: bool = False,
) -> _Predictions:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    labels: list[np.ndarray] = []
    hospitals: list[np.ndarray] = []
    slides: list[np.ndarray] = []
    samples: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    features: list[np.ndarray] = []
    feature_distances: list[np.ndarray] = []
    offset = 0
    model.eval()
    with torch.inference_mode():
        for images, batch_labels, batch_hospitals, batch_slides, batch_samples in loader:
            images = images.to(device, non_blocking=True)
            representations = model.forward_features(images)
            batch_probabilities = torch.sigmoid(model.head(representations).squeeze(1))
            labels.append(batch_labels.numpy().astype(np.int64, copy=False))
            hospitals.append(batch_hospitals.numpy().astype(np.int64, copy=False))
            slides.append(batch_slides.numpy().astype(np.int64, copy=False))
            samples.append(batch_samples.numpy().astype(np.int64, copy=False))
            probabilities.append(batch_probabilities.cpu().numpy())
            batch_features = representations.cpu().numpy()
            if capture_features:
                features.append(batch_features)
            if reference_features is not None:
                reference = torch.as_tensor(
                    reference_features[offset : offset + len(batch_features)],
                    device=device,
                )
                feature_distances.append(
                    (1 - F.cosine_similarity(representations, reference, dim=1))
                    .cpu()
                    .numpy()
                )
            offset += len(batch_features)

    if offset == 0:
        raise ValueError("Cannot evaluate an empty dataset.")
    if reference_features is not None and offset != len(reference_features):
        raise ValueError("Reference features do not align with the evaluation dataset.")
    return _Predictions(
        labels=np.concatenate(labels),
        hospitals=np.concatenate(hospitals),
        slides=np.concatenate(slides),
        samples=np.concatenate(samples),
        probabilities=np.concatenate(probabilities),
        features=np.concatenate(features) if features else None,
        feature_distances=np.concatenate(feature_distances) if feature_distances else None,
    )


def _load_checkpoints(run_dir: Path, variants: list[str]) -> list[tuple[str, Path, dict[str, Any]]]:
    found: dict[str, tuple[Path, dict[str, Any]]] = {}
    for path in sorted(run_dir.rglob("*-classifier.pt")):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("state_dict"), dict):
            raise TypeError(f"Checkpoint has no classifier state dictionary: {path}")
        variant = checkpoint.get("variant")
        if not isinstance(variant, str):
            raise TypeError(f"Checkpoint does not identify its variant: {path}")
        if variant not in variants:
            continue
        if variant in found:
            raise ValueError(f"Multiple classifier checkpoints found for variant {variant}.")
        found[variant] = (path, checkpoint)
    missing = [variant for variant in variants if variant not in found]
    if missing:
        raise FileNotFoundError(
            f"Missing classifier checkpoints for {missing} under {run_dir}."
        )
    return [(variant, *found[variant]) for variant in variants]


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


def _choose_donors(
    mode: DonorMode,
    source: HospitalImageDataset,
    source_indices: list[int],
    train_donors: HospitalImageDataset,
    donor_hospital: int,
    morphology_sampler: MorphologyMatchedDonorSampler,
    seed: int,
) -> list[int]:
    candidates = [
        index
        for index, hospital_id in enumerate(train_donors.hospital_ids)
        if hospital_id == donor_hospital
    ]
    if not candidates:
        raise ValueError(f"No training donors are available from hospital {donor_hospital}.")
    source_hospitals = {source.hospital_ids[index] for index in source_indices}
    if source_hospitals != {next(iter(source_hospitals))}:
        raise ValueError("Dose-response evaluation requires each held-out split to contain one hospital.")
    source_hospital = next(iter(source_hospitals))
    if source_hospital == donor_hospital:
        raise ValueError("Donors must come from training hospitals other than the held-out hospital.")
    rng = random.Random(seed)
    if mode == "random":
        return [rng.choice(candidates) for _ in source_indices]
    return [
        morphology_sampler.sample_for_hospital(
            source_hospital,
            source[index][0],
            donor_hospital,
            rng,
        )
        for index in source_indices
    ]


def _prediction_rows(
    model: str,
    split_name: str,
    mode: str,
    donor_hospital: int | None,
    dose: float,
    actual_fraction: float,
    predictions: _Predictions,
    reference: _Predictions | None,
    donor_replicate: int | None = None,
    donor_sample_ids: np.ndarray | None = None,
    donor_slide_ids: np.ndarray | None = None,
) -> Iterator[dict[str, Any]]:
    if (donor_sample_ids is None) != (donor_slide_ids is None):
        raise ValueError("Donor sample and slide IDs must be provided together.")
    if donor_sample_ids is not None and (
        donor_sample_ids.shape != predictions.samples.shape
        or donor_slide_ids is None
        or donor_slide_ids.shape != predictions.samples.shape
        or donor_replicate is None
    ):
        raise ValueError("Donor metadata must align with predictions and identify its draw.")
    if reference is None:
        probability_changes = np.zeros_like(predictions.probabilities)
        feature_distances = np.zeros_like(predictions.probabilities)
    else:
        if not np.array_equal(predictions.samples, reference.samples):
            raise ValueError("Counterfactual predictions are not aligned to the original samples.")
        if not np.array_equal(predictions.labels, reference.labels):
            raise ValueError("Counterfactual labels differ from the original samples.")
        if not np.array_equal(predictions.hospitals, reference.hospitals):
            raise ValueError("Counterfactual hospital IDs differ from the original samples.")
        if not np.array_equal(predictions.slides, reference.slides):
            raise ValueError("Counterfactual slide IDs differ from the original samples.")
        probability_changes = np.abs(predictions.probabilities - reference.probabilities)
        feature_distances = predictions.feature_distances
        if feature_distances is None:
            raise ValueError("Counterfactual feature distances were not computed.")
    for index in range(len(predictions.labels)):
        yield {
            "model": model,
            "split": split_name,
            "donor_mode": mode,
            "donor_hospital": "" if donor_hospital is None else donor_hospital,
            "donor_replicate": "" if donor_replicate is None else donor_replicate,
            "dose": dose,
            "actual_context_fraction": actual_fraction,
            "sample_id": int(predictions.samples[index]),
            "slide_id": int(predictions.slides[index]),
            "donor_sample_id": (
                "" if donor_sample_ids is None else int(donor_sample_ids[index])
            ),
            "donor_slide_id": (
                "" if donor_slide_ids is None else int(donor_slide_ids[index])
            ),
            "hospital_id": int(predictions.hospitals[index]),
            "label": int(predictions.labels[index]),
            "probability": float(predictions.probabilities[index]),
            "abs_probability_change": float(probability_changes[index]),
            "feature_cosine_distance": float(feature_distances[index]),
        }


def _metric_row(
    model: str,
    split_name: str,
    mode: str,
    donor_hospital: int | None,
    dose: float,
    actual_fraction: float,
    predictions: _Predictions,
    reference: _Predictions | None,
    donor_replicate: int | None,
    slide_values: np.ndarray,
    slide_weights: np.ndarray,
) -> dict[str, Any]:
    metrics = binary_classification_metrics(predictions.labels, predictions.probabilities)
    calibration = calibration_metrics(predictions.labels, predictions.probabilities)
    if reference is None:
        probability_changes = np.zeros_like(predictions.probabilities)
        feature_distances = np.zeros_like(predictions.probabilities)
    else:
        if not np.array_equal(predictions.samples, reference.samples):
            raise ValueError("Counterfactual predictions are not aligned to the original samples.")
        if not np.array_equal(predictions.labels, reference.labels):
            raise ValueError("Counterfactual labels differ from the original samples.")
        if not np.array_equal(predictions.hospitals, reference.hospitals):
            raise ValueError("Counterfactual hospital IDs differ from the original samples.")
        if not np.array_equal(predictions.slides, reference.slides):
            raise ValueError("Counterfactual slide IDs differ from the original samples.")
        if predictions.feature_distances is None:
            raise ValueError("Counterfactual feature distances were not computed.")
        probability_changes = np.abs(
            predictions.probabilities - reference.probabilities
        )
        feature_distances = predictions.feature_distances
    bootstrap_intervals = _bootstrap_metric_intervals(
        predictions.labels,
        predictions.probabilities,
        predictions.slides,
        slide_values,
        slide_weights,
        {
            "mean_abs_probability_change": probability_changes,
            "mean_feature_cosine_distance": feature_distances,
        },
    )
    return {
        "model": model,
        "split": split_name,
        "donor_mode": mode,
        "donor_hospital": "" if donor_hospital is None else donor_hospital,
        "donor_replicate": "" if donor_replicate is None else donor_replicate,
        "dose": dose,
        "actual_context_fraction": actual_fraction,
        **metrics,
        **calibration,
        "mean_abs_probability_change": float(probability_changes.mean()),
        "mean_feature_cosine_distance": float(feature_distances.mean()),
        **bootstrap_intervals,
    }


def _reliability_bin_rows(
    model: str,
    split_name: str,
    mode: str,
    donor_hospital: int | None,
    dose: float,
    actual_fraction: float,
    predictions: _Predictions,
    donor_replicate: int | None,
    slide_values: np.ndarray,
    slide_weights: np.ndarray,
) -> list[dict[str, Any]]:
    labels = predictions.labels
    probabilities = predictions.probabilities
    slides = predictions.slides
    if not (labels.shape == probabilities.shape == slides.shape):
        raise ValueError("Reliability labels, probabilities, and slides must align.")
    if slide_weights.ndim != 2 or slide_weights.shape[1] != len(slide_values):
        raise ValueError("Reliability bootstrap weights do not match the slide IDs.")
    slide_indices = np.searchsorted(slide_values, slides)
    if np.any(slide_indices >= len(slide_values)) or not np.array_equal(
        slide_values[slide_indices],
        slides,
    ):
        raise ValueError("Reliability prediction slides do not match the bootstrap sample.")
    bin_edges = np.linspace(0.0, 1.0, RELIABILITY_BIN_COUNT + 1)
    bin_indices = np.minimum(
        (probabilities * RELIABILITY_BIN_COUNT).astype(np.int64),
        RELIABILITY_BIN_COUNT - 1,
    )
    sample_weights = slide_weights[:, slide_indices]

    rows: list[dict[str, Any]] = []
    for bin_index in range(RELIABILITY_BIN_COUNT):
        selected = bin_indices == bin_index
        count = int(selected.sum())
        mean_probability = (
            float(probabilities[selected].mean()) if count else None
        )
        observed_rate = float(labels[selected].mean()) if count else None
        if selected.any():
            bin_weights = sample_weights[:, selected]
            bootstrap_counts = bin_weights.sum(axis=1)
            valid = bootstrap_counts > 0
            bin_bootstrap_predictions = (
                bin_weights @ probabilities[selected]
            )[valid] / bootstrap_counts[valid]
            bin_bootstrap_outcomes = (bin_weights @ labels[selected])[valid] / (
                bootstrap_counts[valid]
            )
        else:
            bin_bootstrap_predictions = np.asarray([], dtype=np.float64)
            bin_bootstrap_outcomes = np.asarray([], dtype=np.float64)
        prediction_intervals = (
            np.quantile(bin_bootstrap_predictions, [0.025, 0.975])
            if bin_bootstrap_predictions.size
            else (None, None)
        )
        outcome_intervals = (
            np.quantile(bin_bootstrap_outcomes, [0.025, 0.975])
            if bin_bootstrap_outcomes.size
            else (None, None)
        )
        rows.append(
            {
                "model": model,
                "split": split_name,
                "donor_mode": mode,
                "donor_hospital": "" if donor_hospital is None else donor_hospital,
                "donor_replicate": (
                    "" if donor_replicate is None else donor_replicate
                ),
                "dose": dose,
                "actual_context_fraction": actual_fraction,
                "bin_index": bin_index,
                "bin_lower": float(bin_edges[bin_index]),
                "bin_upper": float(bin_edges[bin_index + 1]),
                "count": count,
                "mean_probability": mean_probability,
                "mean_probability_ci_lower": (
                    float(prediction_intervals[0])
                    if prediction_intervals[0] is not None
                    else None
                ),
                "mean_probability_ci_upper": (
                    float(prediction_intervals[1])
                    if prediction_intervals[1] is not None
                    else None
                ),
                "mean_probability_ci_valid_replicates": int(
                    bin_bootstrap_predictions.size
                ),
                "observed_rate": observed_rate,
                "observed_rate_ci_lower": (
                    float(outcome_intervals[0])
                    if outcome_intervals[0] is not None
                    else None
                ),
                "observed_rate_ci_upper": (
                    float(outcome_intervals[1])
                    if outcome_intervals[1] is not None
                    else None
                ),
                "observed_rate_ci_valid_replicates": int(
                    bin_bootstrap_outcomes.size
                ),
            }
        )
    return rows


def _donor_sensitivity_rows(
    metrics: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, int, float], list[dict[str, Any]]] = defaultdict(list)
    for metric_row in metrics:
        if metric_row["donor_mode"] == "original":
            continue
        key = (
            str(metric_row["model"]),
            str(metric_row["split"]),
            str(metric_row["donor_mode"]),
            int(metric_row["donor_hospital"]),
            float(metric_row["dose"]),
        )
        grouped[key].append(metric_row)

    summary_rows: list[dict[str, Any]] = []
    for key, rows in sorted(grouped.items()):
        model, split_name, mode, donor_hospital, dose = key
        actual_fraction = float(rows[0]["actual_context_fraction"])
        for metric in BOOTSTRAP_METRICS:
            values = np.asarray(
                [row[metric] for row in rows if row[metric] is not None],
                dtype=np.float64,
            )
            summary_rows.append(
                {
                    "model": model,
                    "split": split_name,
                    "donor_mode": mode,
                    "donor_hospital": donor_hospital,
                    "dose": dose,
                    "actual_context_fraction": actual_fraction,
                    "metric": metric,
                    "donor_replicates": len(rows),
                    "valid_donor_replicates": int(values.size),
                    "mean": float(values.mean()) if values.size else None,
                    "sample_std": (
                        float(values.std(ddof=1)) if values.size > 1 else None
                    ),
                    "min": float(values.min()) if values.size else None,
                    "max": float(values.max()) if values.size else None,
                }
            )
    return summary_rows


def _write_dose_response_svg(
    metrics: list[dict[str, Any]],
    path: Path,
    donor_replicates: int,
) -> None:
    series_keys = sorted(
        {
            (row["model"], row["donor_mode"], row["donor_hospital"])
            for row in metrics
            if row["donor_mode"] != "original" and row["auroc"] is not None
        },
        key=lambda item: (item[0], item[1], item[2]),
    )
    palette = (
        "#1565c0",
        "#d84315",
        "#2e7d32",
        "#6a1b9a",
        "#00838f",
        "#ad1457",
        "#5d4037",
        "#455a64",
        "#ef6c00",
        "#283593",
        "#558b2f",
        "#c62828",
    )
    width = 1320
    legend_y = 575
    legend_rows = (len(series_keys) + 2) // 3
    height = max(720, legend_y + legend_rows * 25 + 55)
    panel_lefts = {"validation": 85, "test": 705}
    plot_width, plot_height, plot_top = 480, 360, 105
    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="white"/>',
        (
            '<text x="660" y="34" text-anchor="middle" font-family="sans-serif" '
            'font-size="23" font-weight="bold">Context dose-response by held-out hospital</text>'
        ),
        (
            '<text x="660" y="59" text-anchor="middle" font-family="sans-serif" '
            f'font-size="12">Line: mean across {donor_replicates} donor draws; '
            'dots and whiskers: individual draws and slide-bootstrap intervals</text>'
        ),
    ]
    for split_name, left in panel_lefts.items():
        panel_rows = [
            row
            for row in metrics
            if row["split"] == split_name and row["donor_mode"] != "original"
        ]
        if not panel_rows:
            continue
        x0, y0 = left, plot_top
        parts.append(
            f'<text x="{x0 + plot_width / 2}" y="83" text-anchor="middle" '
            f'font-family="sans-serif" font-size="17" font-weight="bold">'
            f'{html.escape(split_name.title())}</text>'
        )
        for tick in range(0, 11, 2):
            y = y0 + plot_height * (1 - tick / 10)
            parts.append(
                f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + plot_width}" y2="{y:.1f}" '
                'stroke="#dddddd"/>'
            )
            parts.append(
                f'<text x="{x0 - 12}" y="{y + 4:.1f}" text-anchor="end" '
                f'font-family="sans-serif" font-size="11">{tick / 10:.1f}</text>'
            )
        parts.extend(
            [
                f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + plot_height}" stroke="#333"/>',
                (
                    f'<line x1="{x0}" y1="{y0 + plot_height}" '
                    f'x2="{x0 + plot_width}" y2="{y0 + plot_height}" stroke="#333"/>'
                ),
            ]
        )
        doses = sorted({float(row["dose"]) for row in panel_rows})
        for dose in doses:
            fraction_rows = [
                row for row in panel_rows if float(row["dose"]) == dose
            ]
            fraction = float(fraction_rows[0]["actual_context_fraction"])
            x = x0 + fraction * plot_width
            parts.extend(
                [
                    (
                        f'<line x1="{x:.1f}" y1="{y0 + plot_height}" '
                        f'x2="{x:.1f}" y2="{y0 + plot_height + 5}" stroke="#333"/>'
                    ),
                    (
                        f'<text x="{x:.1f}" y="{y0 + plot_height + 20}" text-anchor="middle" '
                        f'font-family="sans-serif" font-size="10">{fraction:.0%}</text>'
                    ),
                ]
            )
        parts.append(
            f'<text x="{x0 + plot_width / 2}" y="{y0 + plot_height + 40}" '
            'text-anchor="middle" font-family="sans-serif" font-size="12">'
            'Realized context replaced</text>'
        )
        for series_index, key in enumerate(series_keys):
            rows = sorted(
                (
                    row for row in panel_rows
                    if (row["model"], row["donor_mode"], row["donor_hospital"]) == key
                    and row["auroc"] is not None
                ),
                key=lambda row: (
                    float(row["dose"]),
                    int(row["donor_replicate"]),
                ),
            )
            if not rows:
                continue
            dash = ' stroke-dasharray="6 4"' if key[1] == "morphology-matched" else ""
            color = palette[series_index % len(palette)]
            mean_points: list[tuple[float, float]] = []
            for dose in sorted({float(row["dose"]) for row in rows}):
                dose_rows = [row for row in rows if float(row["dose"]) == dose]
                fraction = float(dose_rows[0]["actual_context_fraction"])
                x = x0 + fraction * plot_width
                mean_auroc = float(np.mean([float(row["auroc"]) for row in dose_rows]))
                mean_y = y0 + (1 - mean_auroc) * plot_height
                mean_points.append((x, mean_y))
                for row in dose_rows:
                    replicate = int(row["donor_replicate"])
                    x_offset = (
                        0.0
                        if donor_replicates == 1
                        else 12.0
                        * (replicate / (donor_replicates - 1) - 0.5)
                    )
                    draw_x = x + x_offset
                    draw_y = y0 + (1 - float(row["auroc"])) * plot_height
                    lower = row["auroc_ci_lower"]
                    upper = row["auroc_ci_upper"]
                    if lower is not None and upper is not None:
                        lower_y = y0 + (1 - float(upper)) * plot_height
                        upper_y = y0 + (1 - float(lower)) * plot_height
                        parts.extend(
                            [
                                (
                                    f'<line x1="{draw_x:.1f}" y1="{lower_y:.1f}" '
                                    f'x2="{draw_x:.1f}" y2="{upper_y:.1f}" '
                                    f'stroke="{color}" stroke-width="1" stroke-opacity="0.5"/>'
                                ),
                                (
                                    f'<line x1="{draw_x - 2:.1f}" y1="{lower_y:.1f}" '
                                    f'x2="{draw_x + 2:.1f}" y2="{lower_y:.1f}" '
                                    f'stroke="{color}" stroke-opacity="0.5"/>'
                                ),
                                (
                                    f'<line x1="{draw_x - 2:.1f}" y1="{upper_y:.1f}" '
                                    f'x2="{draw_x + 2:.1f}" y2="{upper_y:.1f}" '
                                    f'stroke="{color}" stroke-opacity="0.5"/>'
                                ),
                                (
                                    f'<circle cx="{draw_x:.1f}" cy="{draw_y:.1f}" '
                                    f'r="2" fill="{color}" fill-opacity="0.5"/>'
                                ),
                            ]
                        )
            point_list = " ".join(
                f"{x:.1f},{y:.1f}" for x, y in mean_points
            )
            parts.append(
                f'<polyline points="{point_list}" fill="none" stroke="{color}" '
                f'stroke-width="2"{dash}/>'
            )
    for index, key in enumerate(series_keys):
        column, row_index = index % 3, index // 3
        x, y = 55 + column * 425, legend_y + row_index * 25
        color = palette[index % len(palette)]
        dash = ' stroke-dasharray="6 4"' if key[1] == "morphology-matched" else ""
        parts.append(
            f'<line x1="{x}" y1="{y - 4}" x2="{x + 28}" y2="{y - 4}" '
            f'stroke="{color}" stroke-width="2"{dash}/>'
        )
        label = f"{key[0]} · {key[1]} · donor H{key[2]}"
        parts.append(
            f'<text x="{x + 36}" y="{y}" font-family="sans-serif" font-size="11">'
            f'{html.escape(label)}</text>'
        )
    parts.extend(
        [
            (
                f'<text x="660" y="{height - 16}" text-anchor="middle" font-family="sans-serif" '
                'font-size="10">Individual-draw whiskers are 95% slide-bootstrap intervals, '
                'conditional on that draw; spread of dots shows donor variation. '
                'Random donors are solid; occupancy-matched donors are dashed.</text>'
            ),
            "</svg>",
        ]
    )
    path.write_text("\n".join(parts) + "\n")


def _write_calibration_dose_response_svg(
    metrics: list[dict[str, Any]],
    path: Path,
    donor_replicates: int,
) -> None:
    series_keys = sorted(
        {
            (row["model"], row["donor_mode"], row["donor_hospital"])
            for row in metrics
            if row["donor_mode"] != "original"
        },
        key=lambda item: (item[0], item[1], item[2]),
    )
    palette = (
        "#1565c0",
        "#d84315",
        "#2e7d32",
        "#6a1b9a",
        "#00838f",
        "#ad1457",
        "#5d4037",
        "#455a64",
        "#ef6c00",
        "#283593",
        "#558b2f",
        "#c62828",
    )
    metric_specs = (
        ("calibration_in_the_large", "Calibration-in-the-large", 0.0),
        ("calibration_slope", "Calibration slope", 1.0),
    )
    panel_lefts = {"validation": 100, "test": 755}
    panel_tops = {metric_specs[0][0]: 115, metric_specs[1][0]: 470}
    plot_width, plot_height = 500, 245
    legend_y = 785
    legend_rows = (len(series_keys) + 2) // 3
    height = max(850, legend_y + legend_rows * 22 + 48)
    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1410" height="{height}" '
            f'viewBox="0 0 1410 {height}">'
        ),
        '<rect width="100%" height="100%" fill="white"/>',
        (
            '<text x="705" y="34" text-anchor="middle" font-family="sans-serif" '
            'font-size="23" font-weight="bold">Calibration under context replacement</text>'
        ),
        (
            '<text x="705" y="59" text-anchor="middle" font-family="sans-serif" '
            f'font-size="12">Mean line across {donor_replicates} donor draws; '
            'whiskers are conditional 95% slide-bootstrap intervals</text>'
        ),
    ]

    for metric, title, ideal in metric_specs:
        for split_name, left in panel_lefts.items():
            rows = [
                row
                for row in metrics
                if row["split"] == split_name
                and row["donor_mode"] != "original"
                and row[metric] is not None
            ]
            if not rows:
                continue
            values = [float(row[metric]) for row in rows]
            for row in rows:
                lower = row[f"{metric}_ci_lower"]
                upper = row[f"{metric}_ci_upper"]
                if lower is not None:
                    values.append(float(lower))
                if upper is not None:
                    values.append(float(upper))
            minimum, maximum = min([*values, ideal]), max([*values, ideal])
            padding = max((maximum - minimum) * 0.08, 0.05)
            y_min, y_max = minimum - padding, maximum + padding
            x0, y0 = left, panel_tops[metric]
            parts.append(
                f'<text x="{x0 + plot_width / 2}" y="{y0 - 20}" text-anchor="middle" '
                f'font-family="sans-serif" font-size="16" font-weight="bold">'
                f'{html.escape(split_name.title())}: {html.escape(title)}</text>'
            )
            for tick_index in range(5):
                fraction = tick_index / 4
                value = y_min + fraction * (y_max - y_min)
                y = y0 + plot_height * (1 - fraction)
                parts.extend(
                    [
                        (
                            f'<line x1="{x0}" y1="{y:.1f}" '
                            f'x2="{x0 + plot_width}" y2="{y:.1f}" stroke="#dddddd"/>'
                        ),
                        (
                            f'<text x="{x0 - 9}" y="{y + 4:.1f}" text-anchor="end" '
                            f'font-family="sans-serif" font-size="10">{value:.2f}</text>'
                        ),
                    ]
                )
            ideal_y = y0 + (1 - (ideal - y_min) / (y_max - y_min)) * plot_height
            parts.extend(
                [
                    (
                        f'<line x1="{x0}" y1="{ideal_y:.1f}" '
                        f'x2="{x0 + plot_width}" y2="{ideal_y:.1f}" '
                        'stroke="#555" stroke-dasharray="3 4"/>'
                    ),
                    (
                        f'<line x1="{x0}" y1="{y0}" x2="{x0}" '
                        f'y2="{y0 + plot_height}" stroke="#333"/>'
                    ),
                    (
                        f'<line x1="{x0}" y1="{y0 + plot_height}" '
                        f'x2="{x0 + plot_width}" y2="{y0 + plot_height}" stroke="#333"/>'
                    ),
                ]
            )
            doses = sorted({float(row["dose"]) for row in rows})
            fractions = {
                dose: float(
                    next(row for row in rows if float(row["dose"]) == dose)[
                        "actual_context_fraction"
                    ]
                )
                for dose in doses
            }
            for dose in doses:
                fraction = fractions[dose]
                x = x0 + fraction * plot_width
                parts.append(
                    f'<text x="{x:.1f}" y="{y0 + plot_height + 17}" '
                    f'text-anchor="middle" font-family="sans-serif" font-size="10">'
                    f'{fraction:.0%}</text>'
                )
            parts.append(
                f'<text x="{x0 + plot_width / 2}" y="{y0 + plot_height + 34}" '
                'text-anchor="middle" font-family="sans-serif" font-size="11">'
                'Realized context replaced</text>'
            )

            for series_index, key in enumerate(series_keys):
                series_rows = [
                    row
                    for row in rows
                    if (row["model"], row["donor_mode"], row["donor_hospital"]) == key
                ]
                if not series_rows:
                    continue
                color = palette[series_index % len(palette)]
                dash = (
                    ' stroke-dasharray="6 4"'
                    if key[1] == "morphology-matched"
                    else ""
                )
                mean_points: list[tuple[float, float]] = []
                for dose in sorted({float(row["dose"]) for row in series_rows}):
                    dose_rows = [
                        row for row in series_rows if float(row["dose"]) == dose
                    ]
                    fraction = fractions[dose]
                    x = x0 + fraction * plot_width
                    draw_values = [float(row[metric]) for row in dose_rows]
                    mean_value = float(np.mean(draw_values))
                    mean_y = y0 + (1 - (mean_value - y_min) / (y_max - y_min)) * plot_height
                    mean_points.append((x, mean_y))
                    for row in dose_rows:
                        value = float(row[metric])
                        draw_y = y0 + (1 - (value - y_min) / (y_max - y_min)) * plot_height
                        lower = row[f"{metric}_ci_lower"]
                        upper = row[f"{metric}_ci_upper"]
                        replicate = int(row["donor_replicate"])
                        x_offset = (
                            0.0
                            if donor_replicates == 1
                            else 8.0
                            * (replicate / (donor_replicates - 1) - 0.5)
                        )
                        draw_x = x + x_offset
                        if lower is not None and upper is not None:
                            lower_y = y0 + (
                                1 - (float(upper) - y_min) / (y_max - y_min)
                            ) * plot_height
                            upper_y = y0 + (
                                1 - (float(lower) - y_min) / (y_max - y_min)
                            ) * plot_height
                            parts.append(
                                f'<line x1="{draw_x:.1f}" y1="{lower_y:.1f}" '
                                f'x2="{draw_x:.1f}" y2="{upper_y:.1f}" '
                                f'stroke="{color}" stroke-opacity="0.5"/>'
                            )
                        parts.append(
                            f'<circle cx="{draw_x:.1f}" cy="{draw_y:.1f}" r="2" '
                            f'fill="{color}" fill-opacity="0.5"/>'
                        )
                point_list = " ".join(
                    f"{x:.1f},{y:.1f}" for x, y in mean_points
                )
                parts.append(
                    f'<polyline points="{point_list}" fill="none" stroke="{color}" '
                    f'stroke-width="2"{dash}/>'
                )

    for index, key in enumerate(series_keys):
        column, row_index = index % 3, index // 3
        x, y = 55 + column * 445, legend_y + row_index * 22
        color = palette[index % len(palette)]
        dash = ' stroke-dasharray="6 4"' if key[1] == "morphology-matched" else ""
        parts.append(
            f'<line x1="{x}" y1="{y - 4}" x2="{x + 25}" y2="{y - 4}" '
            f'stroke="{color}" stroke-width="2"{dash}/>'
        )
        label = f"{key[0]} · {key[1]} · donor H{key[2]}"
        parts.append(
            f'<text x="{x + 32}" y="{y}" font-family="sans-serif" font-size="10">'
            f'{html.escape(label)}</text>'
        )
    parts.extend(
        [
            (
                f'<text x="705" y="{height - 14}" text-anchor="middle" '
                'font-family="sans-serif" font-size="10">Ideal calibration-in-the-large is 0; '
                'ideal slope is 1. Whiskers are conditional on each donor draw. '
                'Random donors are solid; occupancy-matched donors are dashed.</text>'
            ),
            "</svg>",
        ]
    )
    path.write_text("\n".join(parts) + "\n")


def run_calibration_from_predictions(
    predictions_path: Path,
    output_dir: Path,
    split_names: tuple[str, ...] = ("validation",),
    models: list[str] | None = None,
    bootstrap_replicates: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Summarize saved dose-response predictions without loading models or images."""
    if not predictions_path.is_file():
        raise FileNotFoundError(f"Predictions CSV does not exist: {predictions_path}")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing output directory: {output_dir}")
    if not split_names or any(name not in ("validation", "test") for name in split_names):
        raise ValueError("Evaluation splits must be validation, test, or both.")
    if len(set(split_names)) != len(split_names):
        raise ValueError("Evaluation splits must not contain duplicates.")
    if bootstrap_replicates < 1 or seed < 0:
        raise ValueError("Bootstrap replicate count must be positive and seed non-negative.")
    if models is not None and (not models or len(set(models)) != len(models)):
        raise ValueError("Model filters must be non-empty and must not contain duplicates.")

    grouped: dict[tuple[str, str, str, str, str, float, float], list[dict[str, str]]] = (
        defaultdict(list)
    )
    with predictions_path.open(newline="") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames is None or not set(PREDICTION_FIELDS).issubset(
            reader.fieldnames
        ):
            raise ValueError(
                f"Predictions CSV is missing required columns: {predictions_path}"
            )
        for row in reader:
            split_name = row["split"]
            if split_name not in split_names or (
                models is not None and row["model"] not in models
            ):
                continue
            key = (
                row["model"],
                split_name,
                row["donor_mode"],
                row["donor_hospital"],
                row["donor_replicate"],
                float(row["dose"]),
                float(row["actual_context_fraction"]),
            )
            grouped[key].append(row)
    if not grouped:
        raise ValueError("No prediction rows matched the requested splits and models.")

    output_dir.mkdir(parents=True)
    calibration_rows: list[dict[str, Any]] = []
    reliability_rows: list[dict[str, Any]] = []
    reference_by_split: dict[str, tuple[np.ndarray, ...]] = {}
    bootstrap_by_split: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    sample_count_by_split: dict[str, int] = {}
    for key, rows in grouped.items():
        model, split_name, mode, donor_hospital_text, donor_replicate_text, dose, fraction = key
        ordered = sorted(rows, key=lambda row: int(row["sample_id"]))
        samples = np.asarray([int(row["sample_id"]) for row in ordered], dtype=np.int64)
        labels = np.asarray([int(row["label"]) for row in ordered], dtype=np.int64)
        hospitals = np.asarray(
            [int(row["hospital_id"]) for row in ordered], dtype=np.int64
        )
        slides = np.asarray([int(row["slide_id"]) for row in ordered], dtype=np.int64)
        probabilities = np.asarray(
            [float(row["probability"]) for row in ordered], dtype=np.float64
        )
        if np.unique(samples).size != samples.size:
            raise ValueError(f"Duplicate sample IDs in calibration condition {key}.")
        alignment = (samples, labels, hospitals, slides)
        if split_name in reference_by_split:
            if any(
                not np.array_equal(reference, observed)
                for reference, observed in zip(
                    reference_by_split[split_name],
                    alignment,
                    strict=True,
                )
            ):
                raise ValueError(
                    f"Prediction rows are not sample/label/hospital/slide aligned "
                    f"within {split_name}: {key}."
                )
        else:
            reference_by_split[split_name] = alignment
            bootstrap_by_split[split_name] = _slide_bootstrap_weights(
                slides,
                bootstrap_replicates,
                seed + {"validation": 0, "test": 1_000_003}[split_name],
            )
            sample_count_by_split[split_name] = len(labels)

        predictions = _Predictions(
            labels=labels,
            hospitals=hospitals,
            slides=slides,
            samples=samples,
            probabilities=probabilities,
        )
        slide_values, slide_weights = bootstrap_by_split[split_name]
        calibration = calibration_metrics(labels, probabilities)
        intervals = _bootstrap_calibration_intervals(
            labels,
            probabilities,
            slides,
            slide_values,
            slide_weights,
        )
        donor_hospital = (
            int(donor_hospital_text) if donor_hospital_text else None
        )
        donor_replicate = (
            int(donor_replicate_text) if donor_replicate_text else None
        )
        record = {
            "model": model,
            "split": split_name,
            "donor_mode": mode,
            "donor_hospital": "" if donor_hospital is None else donor_hospital,
            "donor_replicate": (
                "" if donor_replicate is None else donor_replicate
            ),
            "dose": dose,
            "actual_context_fraction": fraction,
            "count": len(labels),
            "positive_rate": float(labels.mean()),
            **calibration,
            **{
                field: value
                for field, value in intervals.items()
                if field.startswith(
                    ("calibration_in_the_large_", "calibration_slope_")
                )
            },
        }
        calibration_rows.append(record)
        reliability_rows.extend(
            _reliability_bin_rows(
                model,
                split_name,
                mode,
                donor_hospital,
                dose,
                fraction,
                predictions,
                donor_replicate,
                slide_values,
                slide_weights,
            )
        )

    with (output_dir / "calibration_metrics.csv").open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=CALIBRATION_FIELDS)
        writer.writeheader()
        writer.writerows(calibration_rows)
    with (output_dir / "reliability_bins.csv").open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=RELIABILITY_FIELDS)
        writer.writeheader()
        writer.writerows(reliability_rows)
    _write_calibration_dose_response_svg(
        calibration_rows,
        output_dir / "dose-response-calibration.svg",
        1,
    )
    metadata = {
        "predictions_csv": str(predictions_path),
        "output_dir": str(output_dir),
        "models": sorted({row["model"] for row in calibration_rows}),
        "evaluated_splits": list(split_names),
        "selected_splits": sorted(reference_by_split),
        "sample_count": sample_count_by_split,
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": seed,
        "bootstrap_unit": (
            "whole held-out slides sampled with replacement; identical slide "
            "resamples are used across all included conditions within each split"
        ),
        "training_or_model_inference": False,
        "outputs": [
            "calibration_metrics.csv",
            "reliability_bins.csv",
            "dose-response-calibration.svg",
        ],
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    return metadata


def calibration_main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize calibration from saved context dose-response predictions."
    )
    parser.add_argument("--predictions-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--models",
        nargs="+",
        help="Optional model variants to include; defaults to all in the predictions file.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("validation", "test"),
        default=["validation"],
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    metadata = run_calibration_from_predictions(
        args.predictions_csv,
        args.output_dir,
        split_names=tuple(args.splits),
        models=args.models,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    print(f"Calibration summary saved to {args.output_dir}")
    print(f"Models: {', '.join(metadata['models'])}")
    print(f"Splits: {', '.join(metadata['selected_splits'])}")


def run_dose_response(
    data_dir: Path,
    run_dir: Path,
    output_dir: Path,
    variants: list[str] | None = None,
    doses: tuple[float, ...] = DEFAULT_DOSES,
    split_names: tuple[str, ...] = ("validation", "test"),
    sample_count: int = 512,
    batch_size: int = 64,
    num_workers: int = 4,
    device_name: str = "auto",
    seed: int | None = None,
    bootstrap_replicates: int = 500,
    donor_replicates: int = 1,
) -> dict[str, Any]:
    if sample_count < 0:
        raise ValueError("Sample count must be non-negative; use 0 for the full split.")
    if batch_size < 1 or num_workers < 0:
        raise ValueError("Batch size must be positive and worker count must be non-negative.")
    if bootstrap_replicates < 1:
        raise ValueError("Bootstrap replicate count must be positive.")
    if donor_replicates < 1:
        raise ValueError("Donor replicate count must be positive.")
    if not doses or len(set(doses)) != len(doses):
        raise ValueError("Provide at least one unique context dose.")
    ordered_doses = tuple(sorted(doses))
    if any(not np.isfinite(dose) or not 0 <= dose <= 1 for dose in ordered_doses):
        raise ValueError("Context doses must be finite values between 0 and 1.")
    if any(name not in ("validation", "test") for name in split_names) or not split_names:
        raise ValueError("Evaluation splits must be validation, test, or both.")
    if len(set(split_names)) != len(split_names):
        raise ValueError("Evaluation splits must not contain duplicates.")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing output directory: {output_dir}")
    selected_variants = variants or ["baseline", "cross-hospital"]
    if len(set(selected_variants)) != len(selected_variants):
        raise ValueError("Model variants must not contain duplicates.")
    checkpoints = _load_checkpoints(run_dir, selected_variants)
    checkpoint_seeds = {int(checkpoint["seed"]) for _, _, checkpoint in checkpoints}
    if len(checkpoint_seeds) != 1:
        raise ValueError(f"Selected checkpoints have inconsistent training seeds: {checkpoint_seeds}.")
    training_seed = next(iter(checkpoint_seeds))
    analysis_seed = training_seed if seed is None else seed
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA was requested but is unavailable: {device_name}")

    splits, split_metadata = _load_splits(data_dir, run_dir)
    train_donors = splits.train
    donor_hospitals = sorted(set(train_donors.hospital_ids))
    if len(donor_hospitals) < 2:
        raise ValueError("Dose-response analysis requires training donors from multiple hospitals.")
    morphology_sampler = MorphologyMatchedDonorSampler(
        train_donors,
        seed=analysis_seed,
        pool_per_hospital=256,
        nearest_candidates=8,
    )
    source_splits = {
        "validation": splits.validation,
        "test": splits.test,
    }
    output_dir.mkdir(parents=True)
    metric_rows: list[dict[str, Any]] = []
    reliability_rows: list[dict[str, Any]] = []
    predictions_file = (output_dir / "predictions.csv").open("w", newline="")
    prediction_writer = csv.DictWriter(predictions_file, fieldnames=PREDICTION_FIELDS)
    prediction_writer.writeheader()
    modes: tuple[DonorMode, ...] = ("random", "morphology-matched")
    realized_fractions = {
        dose: context_replacement_fraction(96, 96, dose)
        for dose in ordered_doses
    }

    try:
        for variant, checkpoint_path, checkpoint in checkpoints:
            model = load_binary_classifier_checkpoint(checkpoint)
            model.to(device)
            for split_name in split_names:
                source = source_splits[split_name]
                count = len(source) if sample_count == 0 else min(sample_count, len(source))
                if count == 0:
                    raise ValueError(f"The {split_name} split is empty.")
                split_seed_offset = {"validation": 0, "test": 1_000_003}[split_name]
                source_indices = random.Random(analysis_seed + split_seed_offset).sample(
                    range(len(source)), count
                )
                source_slides = np.asarray(
                    [source.slide_ids[index] for index in source_indices],
                    dtype=np.int64,
                )
                slide_values, slide_weights = _slide_bootstrap_weights(
                    source_slides,
                    bootstrap_replicates,
                    analysis_seed + split_seed_offset + 2_000_003,
                )
                original_dataset = _DoseViewDataset(source, source_indices)
                original = _predict(
                    model,
                    original_dataset,
                    batch_size,
                    num_workers,
                    device,
                    capture_features=True,
                )
                if original.features is None:
                    raise ValueError("Original feature representations were not captured.")
                metric_rows.append(
                    _metric_row(
                        variant,
                        split_name,
                        "original",
                        None,
                        0.0,
                        0.0,
                        original,
                        None,
                        None,
                        slide_values,
                        slide_weights,
                    )
                )
                reliability_rows.extend(
                    _reliability_bin_rows(
                        variant,
                        split_name,
                        "original",
                        None,
                        0.0,
                        0.0,
                        original,
                        None,
                        slide_values,
                        slide_weights,
                    )
                )
                prediction_writer.writerows(
                    _prediction_rows(
                        variant,
                        split_name,
                        "original",
                        None,
                        0.0,
                        0.0,
                        original,
                        None,
                    )
                )
                for mode_index, mode in enumerate(modes):
                    for donor_hospital in donor_hospitals:
                        for donor_replicate in range(donor_replicates):
                            donor_indices = _choose_donors(
                                mode,
                                source,
                                source_indices,
                                train_donors,
                                donor_hospital,
                                morphology_sampler,
                                analysis_seed
                                + split_seed_offset
                                + mode_index * 10_007
                                + donor_hospital * 101
                                + donor_replicate * 1_000_033,
                            )
                            donor_sample_ids = np.asarray(
                                [
                                    train_donors.sample_ids[index]
                                    for index in donor_indices
                                ],
                                dtype=np.int64,
                            )
                            donor_slide_ids = np.asarray(
                                [
                                    train_donors.slide_ids[index]
                                    for index in donor_indices
                                ],
                                dtype=np.int64,
                            )
                            for dose in ordered_doses:
                                actual_fraction = realized_fractions[dose]
                                if dose == 0:
                                    counterfactual = original
                                else:
                                    view_dataset = _DoseViewDataset(
                                        source,
                                        source_indices,
                                        dose,
                                        train_donors,
                                        donor_indices,
                                    )
                                    counterfactual = _predict(
                                        model,
                                        view_dataset,
                                        batch_size,
                                        num_workers,
                                        device,
                                        reference_features=original.features,
                                    )
                                metric_rows.append(
                                    _metric_row(
                                        variant,
                                        split_name,
                                        mode,
                                        donor_hospital,
                                        dose,
                                        actual_fraction,
                                        counterfactual,
                                        None if dose == 0 else original,
                                        donor_replicate,
                                        slide_values,
                                        slide_weights,
                                    )
                                )
                                reliability_rows.extend(
                                    _reliability_bin_rows(
                                        variant,
                                        split_name,
                                        mode,
                                        donor_hospital,
                                        dose,
                                        actual_fraction,
                                        counterfactual,
                                        donor_replicate,
                                        slide_values,
                                        slide_weights,
                                    )
                                )
                                prediction_writer.writerows(
                                    _prediction_rows(
                                        variant,
                                        split_name,
                                        mode,
                                        donor_hospital,
                                        dose,
                                        actual_fraction,
                                        counterfactual,
                                        None if dose == 0 else original,
                                        donor_replicate,
                                        donor_sample_ids,
                                        donor_slide_ids,
                                    )
                                )
    finally:
        predictions_file.close()

    with (output_dir / "metrics.csv").open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(metric_rows)
    with (output_dir / "reliability_bins.csv").open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=RELIABILITY_FIELDS)
        writer.writeheader()
        writer.writerows(reliability_rows)
    donor_summary = _donor_sensitivity_rows(metric_rows)
    with (output_dir / "donor_sensitivity.csv").open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=DONOR_SENSITIVITY_FIELDS)
        writer.writeheader()
        writer.writerows(donor_summary)
    _write_dose_response_svg(
        metric_rows,
        output_dir / "dose-response-auroc.svg",
        donor_replicates,
    )
    _write_calibration_dose_response_svg(
        metric_rows,
        output_dir / "dose-response-calibration.svg",
        donor_replicates,
    )
    metadata = {
        "training_seed": training_seed,
        "analysis_seed": analysis_seed,
        "device": str(device),
        "run_dir": str(run_dir),
        "splits": split_metadata,
        "models": [
            {"variant": variant, "checkpoint": str(path)}
            for variant, path, _ in checkpoints
        ],
        "evaluated_splits": list(split_names),
        "requested_sample_count": sample_count,
        "dose_sample_count": {
            split_name: (
                len(source_splits[split_name])
                if sample_count == 0
                else min(sample_count, len(source_splits[split_name]))
            )
            for split_name in split_names
        },
        "donor_hospitals": donor_hospitals,
        "doses": [
            {"requested": dose, "realized_context_fraction": realized_fractions[dose]}
            for dose in ordered_doses
        ],
        "donor_modes": list(modes),
        "donor_replicates": donor_replicates,
        "donor_selection": (
            "Each replicate draws donors independently per source patch and hospital; "
            "the selected donor is reused across all context doses."
        ),
        "donor_selection_seed_by_split": {
            split_name: analysis_seed
            + {"validation": 0, "test": 1_000_003}[split_name]
            for split_name in split_names
        },
        "donor_selection_seed_formula": (
            "split seed + mode index * 10007 + donor hospital * 101 + "
            "donor replicate * 1000033"
        ),
        "metrics": (
            "AUROC, AUPRC, Brier score, calibration-in-the-large, calibration slope, "
            "same-patch probability change, feature cosine distance"
        ),
        "reliability_bins": {
            "count": RELIABILITY_BIN_COUNT,
            "edges": "fixed equal-width bins over [0, 1], with probability 1 included in the final bin",
            "intervals": "paired 95% slide-cluster bootstrap intervals for mean probability and observed rate",
        },
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed_by_split": {
            split_name: analysis_seed
            + {"validation": 0, "test": 1_000_003}[split_name]
            + 2_000_003
            for split_name in split_names
        },
        "bootstrap_unit": (
            "whole held-out slides sampled with replacement; identical slide resamples "
            "are used across all models, doses, and donor conditions within each split"
        ),
        "confidence_intervals": (
            "95% percentile slide-cluster bootstrap intervals; conditional on the "
            "sampled held-out patches and selected donor patches"
        ),
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate held-out context dose-response using existing classifiers."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--models", nargs="+", default=["baseline", "cross-hospital"])
    parser.add_argument("--doses", nargs="+", type=float, default=list(DEFAULT_DOSES))
    parser.add_argument("--splits", nargs="+", choices=("validation", "test"), default=["validation", "test"])
    parser.add_argument(
        "--sample-count",
        type=int,
        default=512,
        help="Patches per held-out hospital; use 0 to evaluate the full split.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=500,
        help="Number of paired whole-slide bootstrap replicates.",
    )
    parser.add_argument(
        "--donor-replicates",
        type=int,
        default=1,
        help="Number of independent donor selections per source patch and hospital.",
    )
    args = parser.parse_args()
    output_dir = args.output_dir or args.run_dir / "dose-response"
    metadata = run_dose_response(
        args.data_dir,
        args.run_dir,
        output_dir,
        variants=args.models,
        doses=tuple(args.doses),
        split_names=tuple(args.splits),
        sample_count=args.sample_count,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device_name=args.device,
        seed=args.seed,
        bootstrap_replicates=args.bootstrap_replicates,
        donor_replicates=args.donor_replicates,
    )
    print(f"Dose-response analysis saved to {output_dir}")
    print(f"Models: {', '.join(model['variant'] for model in metadata['models'])}")
    print(f"Device: {metadata['device']}")
