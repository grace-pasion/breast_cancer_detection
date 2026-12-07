from __future__ import annotations

import argparse
import csv
import json
import random
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from context_swap.data import HospitalImageDataset, load_camelyon17
from context_swap.models import (
    BinaryClassifier,
    IJEPAEncoder,
    ResNet18,
    load_binary_classifier_checkpoint,
)
from context_swap.train import _resolve_device

METRIC_FIELDS = (
    "model",
    "checkpoint",
    "checkpoint_variant",
    "training_seed",
    "encoder",
    "layer",
    "task",
    "balanced_accuracy",
    "roc_auc",
    "probe_converged",
    "probe_iterations",
    "train_samples",
    "test_samples",
    "train_slides",
    "test_slides",
)

MANIFEST_FIELDS = (
    "sample_id",
    "hospital_id",
    "slide_id",
    "label",
    "probe_split",
)


def _sample_training_indices(
    training: HospitalImageDataset,
    max_samples_per_hospital: int,
    seed: int,
) -> list[int]:
    if max_samples_per_hospital < 1:
        raise ValueError("Maximum samples per hospital must be positive.")
    grouped_indices: dict[int, list[int]] = {}
    for index, hospital_id in enumerate(training.hospital_ids):
        grouped_indices.setdefault(hospital_id, []).append(index)
    if len(grouped_indices) < 2:
        raise ValueError("Representation probes require at least two training hospitals.")

    sampler = random.Random(seed)
    selected: list[int] = []
    for hospital_id in sorted(grouped_indices):
        indices = grouped_indices[hospital_id]
        selected.extend(
            sampler.sample(indices, min(len(indices), max_samples_per_hospital))
        )
    return sorted(selected)


def _slide_held_out_split(
    hospital_ids: np.ndarray,
    labels: np.ndarray,
    slide_ids: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not (hospital_ids.shape == labels.shape == slide_ids.shape):
        raise ValueError("Hospital, label, and slide arrays must have matching shapes.")
    if hospital_ids.ndim != 1 or len(hospital_ids) < 4:
        raise ValueError("Slide-held-out probes need at least four aligned samples.")

    group_codes_by_key: dict[tuple[int, int], int] = {}
    groups = np.asarray(
        [
            group_codes_by_key.setdefault((int(hospital), int(slide)), len(group_codes_by_key))
            for hospital, slide in zip(hospital_ids, slide_ids, strict=True)
        ],
        dtype=np.int64,
    )
    if len(group_codes_by_key) < 2:
        raise ValueError("Slide-held-out probes require at least two distinct slides.")

    expected_hospitals = set(np.unique(hospital_ids).tolist())
    expected_labels = set(np.unique(labels).tolist())
    splitter = GroupShuffleSplit(n_splits=128, test_size=0.2, random_state=seed)
    for train_indices, test_indices in splitter.split(
        np.zeros(len(labels)), labels, groups
    ):
        if (
            set(np.unique(hospital_ids[train_indices]).tolist()) == expected_hospitals
            and set(np.unique(hospital_ids[test_indices]).tolist()) == expected_hospitals
            and set(np.unique(labels[train_indices]).tolist()) == expected_labels
            and set(np.unique(labels[test_indices]).tolist()) == expected_labels
        ):
            train_groups = set(groups[train_indices].tolist())
            test_groups = set(groups[test_indices].tolist())
            if train_groups.isdisjoint(test_groups):
                return train_indices, test_indices

    raise ValueError(
        "Could not find a slide-held-out split containing every hospital and label in "
        "both probe partitions; increase the sample limit or use data with more slides."
    )


def _feature_modules(encoder: nn.Module) -> tuple[str, dict[str, nn.Module]]:
    if isinstance(encoder, ResNet18):
        return "resnet18", {
            "stem": encoder.stem,
            "layer1": encoder.layer1,
            "layer2": encoder.layer2,
            "layer3": encoder.layer3,
            "layer4": encoder.layer4,
            "encoder_output": encoder,
        }
    if isinstance(encoder, IJEPAEncoder):
        block_count = len(encoder.transformer)
        if block_count < 1:
            raise ValueError("I-JEPA encoder must contain at least one transformer block.")
        stage_indices = sorted(
            {
                min(block_count - 1, round((stage + 1) * block_count / 4) - 1)
                for stage in range(4)
            }
        )
        modules = {
            f"transformer_block_{index + 1:02d}": encoder.transformer[index]
            for index in stage_indices
        }
        modules["encoder_output"] = encoder
        return "ijepa_vit", modules
    raise TypeError(
        "Representation probes support ResNet18 and IJEPAEncoder checkpoints; "
        f"received {type(encoder).__name__}."
    )


def _pool_feature(activation: torch.Tensor) -> torch.Tensor:
    if activation.ndim == 4:
        return F.adaptive_avg_pool2d(activation, (1, 1)).flatten(1)
    if activation.ndim == 3:
        return activation.mean(dim=1)
    if activation.ndim == 2:
        return activation
    raise ValueError(f"Expected a feature map, token sequence, or feature matrix; got {activation.shape}.")


def _extract_layer_features(
    classifier: BinaryClassifier,
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], np.ndarray, np.ndarray]:
    _, modules = _feature_modules(classifier.encoder)
    captured: dict[str, torch.Tensor] = {}
    batches: dict[str, list[torch.Tensor]] = {name: [] for name in modules}
    labels: list[int] = []
    hospitals: list[int] = []

    def make_hook(name: str) -> Any:
        def capture(*args: Any) -> None:
            output = args[-1]
            if not isinstance(output, torch.Tensor):
                raise TypeError(f"Encoder stage {name} did not return a tensor.")
            captured[name] = output

        return capture

    hooks = [module.register_forward_hook(make_hook(name)) for name, module in modules.items()]
    classifier = classifier.to(device).eval()
    try:
        with torch.inference_mode():
            for images, batch_labels, batch_hospitals in loader:
                captured.clear()
                classifier(images.to(device, non_blocking=True))
                if set(captured) != set(modules):
                    missing = sorted(set(modules) - set(captured))
                    raise RuntimeError(f"Encoder forward pass did not produce stages: {missing}.")
                for name, activation in captured.items():
                    features = _pool_feature(activation).detach()
                    if name == "encoder_output" and classifier.hospital_direction is not None:
                        direction = classifier.hospital_direction
                        features = features + classifier.hospital_direction_scale * (
                            features @ direction[:, None]
                        ) * direction[None, :]
                    if not torch.isfinite(features).all():
                        raise ValueError(f"Non-finite features were produced at stage {name}.")
                    batches[name].append(features.cpu())
                labels.extend(int(value) for value in batch_labels.tolist())
                hospitals.extend(int(value) for value in batch_hospitals.tolist())
    finally:
        for hook in hooks:
            hook.remove()

    return (
        {name: torch.cat(values) for name, values in batches.items()},
        np.asarray(labels, dtype=np.int64),
        np.asarray(hospitals, dtype=np.int64),
    )


def _fit_probe(
    features: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    targets: np.ndarray,
    task: str,
    seed: int,
    context: str,
) -> tuple[float, float, bool, int]:
    probe = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=seed, class_weight="balanced"),
    )
    with warnings.catch_warnings(record=True) as captured_warnings:
        warnings.simplefilter("always", ConvergenceWarning)
        probe.fit(features[train_indices], targets[train_indices])
    converged = not any(
        issubclass(item.category, ConvergenceWarning) for item in captured_warnings
    )
    iterations = int(np.max(probe[-1].n_iter_))
    if not converged:
        warnings.warn(
            f"Logistic probe did not converge after {iterations} iterations ({context}).",
            RuntimeWarning,
            stacklevel=2,
        )
    predictions = probe.predict(features[test_indices])
    probabilities = probe.predict_proba(features[test_indices])
    classes = probe[-1].classes_
    balanced_accuracy = float(balanced_accuracy_score(targets[test_indices], predictions))
    if task == "tumor":
        positive = np.flatnonzero(classes == 1)
        if len(positive) != 1:
            raise ValueError("Tumor probes require labels encoded as 0 and 1.")
        roc_auc = float(roc_auc_score(targets[test_indices], probabilities[:, positive[0]]))
    elif len(classes) == 2:
        roc_auc = float(
            roc_auc_score(
                targets[test_indices],
                probabilities[:, 1],
            )
        )
    else:
        roc_auc = float(
            roc_auc_score(
                targets[test_indices],
                probabilities,
                labels=classes,
                multi_class="ovr",
                average="macro",
            )
        )
    return balanced_accuracy, roc_auc, converged, iterations


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_representation_probes(
    training: HospitalImageDataset,
    checkpoints: list[tuple[str, Path]],
    output_dir: Path,
    max_samples_per_hospital: int = 512,
    batch_size: int = 64,
    seed: int = 42,
    device: str = "auto",
    num_workers: int = 0,
) -> dict[str, Any]:
    """Compare training-only hospital and tumor probes across encoder stages."""
    if not checkpoints:
        raise ValueError("At least one named classifier checkpoint is required.")
    if len({name for name, _ in checkpoints}) != len(checkpoints):
        raise ValueError("Checkpoint model names must be unique.")
    if any(not name.strip() for name, _ in checkpoints):
        raise ValueError("Checkpoint model names must not be empty.")
    if batch_size < 1 or num_workers < 0:
        raise ValueError("Batch size must be positive and worker count must be non-negative.")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")
    for name, checkpoint_path in checkpoints:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint for {name}: {checkpoint_path}")

    selected_indices = _sample_training_indices(
        training,
        max_samples_per_hospital=max_samples_per_hospital,
        seed=seed,
    )
    selected = Subset(training, selected_indices)
    loader = DataLoader(selected, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    sample_hospitals = np.asarray(
        [training.hospital_ids[index] for index in selected_indices], dtype=np.int64
    )
    sample_slides = np.asarray(
        [training.slide_ids[index] for index in selected_indices], dtype=np.int64
    )
    sample_ids = np.asarray(
        [training.sample_ids[index] for index in selected_indices], dtype=np.int64
    )

    resolved_device = _resolve_device(device)
    metric_rows: list[dict[str, Any]] = []
    encoder_names: dict[str, str] = {}
    checkpoint_metadata: list[dict[str, Any]] = []
    labels: np.ndarray | None = None
    probe_train: np.ndarray | None = None
    probe_test: np.ndarray | None = None
    for model_name, checkpoint_path in checkpoints:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        classifier = load_binary_classifier_checkpoint(checkpoint)
        encoder_name, _ = _feature_modules(classifier.encoder)
        encoder_names[model_name] = encoder_name
        features_by_layer, extracted_labels, extracted_hospitals = _extract_layer_features(
            classifier, loader, resolved_device
        )
        if not np.array_equal(sample_hospitals, extracted_hospitals):
            raise ValueError("Extracted labels or hospitals do not align with selected samples.")
        if labels is None:
            labels = extracted_labels
            if set(np.unique(labels).tolist()) != {0, 1}:
                raise ValueError("Training-only tumor probes require both binary labels 0 and 1.")
            probe_train, probe_test = _slide_held_out_split(
                sample_hospitals, labels, sample_slides, seed
            )
        elif not np.array_equal(labels, extracted_labels):
            raise ValueError("Extracted labels changed between checkpoint feature passes.")
        if probe_train is None or probe_test is None:
            raise RuntimeError("Probe split was not initialized.")

        for layer, tensor in features_by_layer.items():
            feature_array = tensor.numpy()
            for task, targets in (("hospital", sample_hospitals), ("tumor", labels)):
                balanced_accuracy, roc_auc, converged, iterations = _fit_probe(
                    feature_array,
                    probe_train,
                    probe_test,
                    targets,
                    task,
                    seed,
                    f"{model_name}/{layer}/{task}",
                )
                metric_rows.append(
                    {
                        "model": model_name,
                        "checkpoint": str(checkpoint_path.resolve()),
                        "checkpoint_variant": checkpoint.get("variant", model_name),
                        "training_seed": checkpoint.get("seed"),
                        "encoder": encoder_name,
                        "layer": layer,
                        "task": task,
                        "balanced_accuracy": balanced_accuracy,
                        "roc_auc": roc_auc,
                        "probe_converged": converged,
                        "probe_iterations": iterations,
                        "train_samples": len(probe_train),
                        "test_samples": len(probe_test),
                        "train_slides": len(
                            {
                                (int(sample_hospitals[index]), int(sample_slides[index]))
                                for index in probe_train
                            }
                        ),
                        "test_slides": len(
                            {
                                (int(sample_hospitals[index]), int(sample_slides[index]))
                                for index in probe_test
                            }
                        ),
                    }
                )
        checkpoint_metadata.append(
            {
                "model": model_name,
                "path": str(checkpoint_path.resolve()),
                "variant": checkpoint.get("variant", model_name),
                "training_seed": checkpoint.get("seed"),
                "encoder": encoder_name,
            }
        )

    if labels is None or probe_train is None or probe_test is None:
        raise RuntimeError("No checkpoint features were analyzed.")
    output_dir.mkdir(parents=True)
    _write_csv(output_dir / "layer_probe_metrics.csv", METRIC_FIELDS, metric_rows)
    train_indices = set(probe_train.tolist())
    manifest_rows = [
        {
            "sample_id": int(sample_ids[index]),
            "hospital_id": int(sample_hospitals[index]),
            "slide_id": int(sample_slides[index]),
            "label": int(labels[index]),
            "probe_split": "train" if index in train_indices else "test",
        }
        for index in range(len(selected_indices))
    ]
    _write_csv(output_dir / "sample_manifest.csv", MANIFEST_FIELDS, manifest_rows)
    metadata = {
        "analysis": "layer-wise representation probes",
        "analysis_split": "official training split only",
        "validation_accessed": False,
        "test_accessed": False,
        "seed": seed,
        "max_samples_per_hospital": max_samples_per_hospital,
        "batch_size": batch_size,
        "device": str(resolved_device),
        "probe_split": "deterministic 80/20 GroupShuffleSplit by (hospital_id, slide_id)",
        "probe_train_samples": len(probe_train),
        "probe_test_samples": len(probe_test),
        "probe_train_slides": len(
            {
                (int(sample_hospitals[index]), int(sample_slides[index]))
                for index in probe_train
            }
        ),
        "probe_test_slides": len(
            {
                (int(sample_hospitals[index]), int(sample_slides[index]))
                for index in probe_test
            }
        ),
        "sample_count_by_hospital": {
            str(hospital): int(np.count_nonzero(sample_hospitals == hospital))
            for hospital in sorted(np.unique(sample_hospitals))
        },
        "checkpoints": checkpoint_metadata,
        "metrics_file": "layer_probe_metrics.csv",
        "sample_manifest": "sample_manifest.csv",
        "uncertainty_note": (
            "Single slide-group holdout; probe scores are descriptive and do not estimate "
            "training-seed or hospital-population uncertainty."
        ),
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    return metadata


def _parse_checkpoint(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Checkpoints must use MODEL_NAME=PATH.")
    name, path = value.split("=", 1)
    if not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError("Checkpoint model name and path must be non-empty.")
    return name.strip(), Path(path).expanduser()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run training-only, slide-held-out hospital and tumor probes across encoder stages."
        )
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        action="append",
        type=_parse_checkpoint,
        required=True,
        metavar="MODEL_NAME=PATH",
    )
    parser.add_argument("--max-samples-per-hospital", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download Camelyon17-WILDS if the local dataset is missing.",
    )
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")
    if args.max_samples_per_hospital < 1:
        parser.error("--max-samples-per-hospital must be positive.")

    splits = load_camelyon17(args.data_dir, download=args.download)
    metadata = run_representation_probes(
        splits.train,
        args.checkpoint,
        args.output_dir,
        max_samples_per_hospital=args.max_samples_per_hospital,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
        num_workers=args.num_workers,
    )
    print(
        f"Wrote {metadata['analysis']} for {metadata['probe_train_samples']} training "
        f"patches and {metadata['probe_train_slides']} training slides to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
