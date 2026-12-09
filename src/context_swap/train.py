from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler

from context_swap.config import ExperimentConfig
from context_swap.data import (
    CamelyonSplits,
    HospitalImageDataset,
    IJEPAViewDataset,
    LabeledViewDataset,
    PairMode,
    SensitivityDataset,
    SimCLRPairDataset,
)
from context_swap.losses import nt_xent_loss
from context_swap.metrics import binary_classification_metrics
from context_swap.models import BinaryClassifier, IJEPAEncoder, IJEPAModel, SimCLRModel


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device


def _loader(
    dataset: Dataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    seed: int,
    device: torch.device,
    sampler: WeightedRandomSampler | None = None,
) -> DataLoader:
    if sampler is not None and shuffle:
        raise ValueError("A loader cannot shuffle and use a sampler at the same time.")
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        generator=generator,
    )


def _pretrain_simclr(
    model: SimCLRModel,
    dataset: HospitalImageDataset,
    swap_mode: PairMode | None,
    config: ExperimentConfig,
    device: torch.device,
) -> dict[str, Any]:
    pairs = SimCLRPairDataset(dataset, swap_mode, seed=config.seed)
    augmentation_diagnostics: dict[str, Any] = {}
    if pairs.morphology_donors is not None:
        augmentation_diagnostics["morphology_match_audit"] = (
            pairs.morphology_donors.matching_audit(config.seed)
        )
    loader = _loader(
        pairs,
        config.batch_size,
        config.num_workers,
        shuffle=True,
        seed=config.seed,
        device=device,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    model.train()
    for epoch in range(config.pretrain_epochs):
        losses: list[float] = []
        for first, second, _, _ in loader:
            if first.shape[0] < 2:
                continue
            first = first.to(device, non_blocking=True)
            second = second.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = nt_xent_loss(model(first), model(second), config.temperature)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().item()))
        if not losses:
            raise ValueError("SimCLR needs at least two training examples in a batch.")
        print(f"  pretrain epoch {epoch + 1}/{config.pretrain_epochs}: loss={np.mean(losses):.4f}")
    return augmentation_diagnostics


def _pretrain_ijepa(
    model: IJEPAModel,
    dataset: HospitalImageDataset,
    config: ExperimentConfig,
    device: torch.device,
) -> dict[str, Any]:
    loader = _loader(
        IJEPAViewDataset(dataset),
        config.batch_size,
        config.num_workers,
        shuffle=True,
        seed=config.seed,
        device=device,
    )
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=config.learning_rate,
    )
    total_steps = config.pretrain_epochs * len(loader)
    if total_steps == 0:
        raise ValueError("The training split is empty; I-JEPA pretraining cannot run.")

    model.train()
    step = 0
    for epoch in range(config.pretrain_epochs):
        losses: list[float] = []
        for images, _, _ in loader:
            images = images.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = model(images)
            loss.backward()
            optimizer.step()

            progress = step / max(1, total_steps - 1)
            momentum = 1 - (1 - 0.996) * (1 + math.cos(math.pi * progress)) / 2
            model.update_target_encoder(momentum)
            step += 1
            losses.append(float(loss.detach().item()))
        if not losses:
            raise ValueError("The training split is empty; no I-JEPA updates were performed.")
        print(f"  pretrain epoch {epoch + 1}/{config.pretrain_epochs}: loss={np.mean(losses):.4f}")
    return {
        "pretraining_context": "original Camelyon17 training image; no context swap",
        "ijepa_architecture": {
            "architecture": "ViT-Base/16",
            "input_size": model.context_encoder.image_size,
            "patch_size": model.context_encoder.patch_size,
            "embedding_dim": model.encoder_embed_dim,
            "context_depth": model.encoder_depth,
            "attention_heads": model.encoder_heads,
            "predictor_attention_heads": model.encoder_heads,
            "predictor_embedding_dim": model.predictor_embed_dim,
            "predictor_depth": model.predictor_depth,
            "position_embedding": "fixed 2D sine-cosine",
            "mlp_ratio": 4,
            "layer_norm_epsilon": 1e-6,
            "target_block_count": model.target_block_count,
            "target_scale_range": list(model.target_scale_range),
            "target_aspect_ratio_range": list(model.target_aspect_ratio_range),
            "context_scale_range": list(model.context_scale_range),
            "context_aspect_ratio_range": [1.0, 1.0],
            "target_encoder_momentum": [0.996, 1.0],
        },
        "pretraining_objective": "smooth L1 between target and predicted embeddings",
        "pretraining_augmentations": (
            "random resized crop, scale 0.3-1.0, aspect ratio 0.75-1.333; "
            "no color, flip, or blur transforms"
        ),
    }


def _fit_classifier(
    model: BinaryClassifier,
    dataset: HospitalImageDataset,
    config: ExperimentConfig,
    device: torch.device,
    freeze_encoder: bool = False,
    hospital_balanced_sampling: bool = False,
) -> None:
    if freeze_encoder:
        for parameter in model.encoder.parameters():
            parameter.requires_grad_(False)
    training_data = LabeledViewDataset(dataset, augment=True)
    sampler = _hospital_balanced_sampler(dataset, config.seed) if hospital_balanced_sampling else None
    loader = _loader(
        training_data,
        config.batch_size,
        config.num_workers,
        shuffle=sampler is None,
        seed=config.seed,
        device=device,
        sampler=sampler,
    )
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=config.learning_rate)
    criterion = nn.BCEWithLogitsLoss()
    for epoch in range(config.classifier_epochs):
        model.train()
        if freeze_encoder:
            model.encoder.eval()
        losses: list[float] = []
        for images, labels, _ in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, dtype=torch.float32, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().item()))
        if not losses:
            raise ValueError("The training split is empty; no classifier updates were performed.")
        print(
            f"  classifier epoch {epoch + 1}/{config.classifier_epochs}: loss={np.mean(losses):.4f}"
        )


def _hospital_balanced_sampler(
    dataset: HospitalImageDataset,
    seed: int,
) -> WeightedRandomSampler:
    """Sample with replacement so each training hospital has equal expected weight."""
    counts = Counter(dataset.hospital_ids)
    if len(counts) < 2:
        raise ValueError("Hospital-balanced sampling requires at least two training hospitals.")
    weights = torch.tensor(
        [1.0 / counts[hospital_id] for hospital_id in dataset.hospital_ids],
        dtype=torch.double,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return WeightedRandomSampler(
        weights,
        num_samples=len(dataset),
        replacement=True,
        generator=generator,
    )


@torch.inference_mode()
def _predict(
    model: BinaryClassifier,
    dataset: HospitalImageDataset,
    config: ExperimentConfig,
    device: torch.device,
) -> tuple[dict[str, float | int | None], dict[str, np.ndarray]]:
    loader = _loader(
        LabeledViewDataset(dataset, augment=False),
        config.batch_size,
        config.num_workers,
        shuffle=False,
        seed=config.seed,
        device=device,
    )
    model.eval()
    labels: list[int] = []
    hospital_ids: list[int] = []
    probabilities: list[float] = []
    for images, batch_labels, batch_hospitals in loader:
        logits = model(images.to(device, non_blocking=True))
        probabilities.extend(torch.sigmoid(logits).cpu().tolist())
        labels.extend(batch_labels.tolist())
        hospital_ids.extend(batch_hospitals.tolist())
    if len(dataset.sample_ids) != len(labels):
        raise ValueError("Prediction count does not match the stable sample ID count.")
    if len(dataset.slide_ids) != len(labels):
        raise ValueError("Prediction count does not match the slide ID count.")
    metrics = binary_classification_metrics(labels, probabilities)
    prediction_data = {
        "sample_ids": np.asarray(dataset.sample_ids, dtype=np.int64),
        "hospital_ids": np.asarray(hospital_ids, dtype=np.int64),
        "slide_ids": np.asarray(dataset.slide_ids, dtype=np.int64),
        "labels": np.asarray(labels, dtype=np.int8),
        "probabilities": np.asarray(probabilities, dtype=np.float32),
    }
    return metrics, prediction_data


@torch.inference_mode()
def _context_sensitivity(
    model: BinaryClassifier,
    source: HospitalImageDataset,
    train_donors: HospitalImageDataset,
    config: ExperimentConfig,
    device: torch.device,
    hospital_direction: torch.Tensor | None = None,
) -> dict[str, float | int]:
    dataset = SensitivityDataset(
        source=source,
        train_donors=train_donors,
        sample_count=config.sensitivity_samples,
        contexts_per_center=config.sensitivity_contexts,
        seed=config.seed,
    )
    loader = _loader(
        dataset,
        batch_size=max(1, min(config.batch_size, 32)),
        num_workers=config.num_workers,
        shuffle=False,
        seed=config.seed,
        device=device,
    )
    model.eval()
    changes: list[float] = []
    feature_cosine_distances: list[float] = []
    direction_alignments: list[float] = []
    for images in loader:
        batch_size, views, channels, height, width = images.shape
        flattened = images.reshape(batch_size * views, channels, height, width).to(
            device, non_blocking=True
        )
        features = model.forward_features(flattened).reshape(batch_size, views, -1)
        logits = model.head(features.reshape(batch_size * views, -1)).squeeze(1)
        probabilities = torch.sigmoid(logits).reshape(batch_size, views)
        per_center = (probabilities[:, 1:] - probabilities[:, :1]).abs().mean(dim=1)
        changes.extend(per_center.cpu().tolist())
        deltas = features[:, 1:] - features[:, :1]
        cosine_distances = 1 - F.cosine_similarity(
            features[:, :1], features[:, 1:], dim=-1
        )
        feature_cosine_distances.extend(cosine_distances.mean(dim=1).cpu().tolist())
        if hospital_direction is not None:
            normalized_deltas = F.normalize(deltas, dim=-1)
            alignments = (normalized_deltas @ hospital_direction.to(device)).abs().mean(dim=1)
            direction_alignments.extend(alignments.cpu().tolist())
    metrics: dict[str, float | int] = {
        "mean_absolute_probability_change": float(np.mean(changes)),
        "mean_feature_cosine_distance": float(np.mean(feature_cosine_distances)),
        "center_count": len(changes),
        "contexts_per_center": config.sensitivity_contexts,
    }
    if hospital_direction is not None:
        metrics["mean_hospital_direction_alignment"] = float(np.mean(direction_alignments))
    return metrics


def _variant_swap_mode(variant: str) -> PairMode | None:
    if variant in ("baseline", "vit-baseline", "simclr", "ijepa"):
        return None
    if variant in (
        "same-hospital",
        "cross-hospital",
        "hospital-diverse",
        "morphology-matched",
    ):
        return variant
    raise ValueError(f"Unknown experiment variant: {variant}")


@torch.inference_mode()
def _training_features(
    encoder: nn.Module,
    dataset: HospitalImageDataset,
    config: ExperimentConfig,
    device: torch.device,
    max_per_hospital: int = 512,
) -> tuple[torch.Tensor, list[int]]:
    grouped_indices: dict[int, list[int]] = {}
    for index, hospital_id in enumerate(dataset.hospital_ids):
        grouped_indices.setdefault(hospital_id, []).append(index)
    if len(grouped_indices) < 2:
        raise ValueError("Hospital-direction analysis requires at least two training hospitals.")

    sampler = random.Random(config.seed)
    sample_count = min(max_per_hospital, min(map(len, grouped_indices.values())))
    if sample_count < 2:
        raise ValueError("Hospital-direction analysis requires at least two images per hospital.")
    selected_indices: list[int] = []
    for hospital_id in sorted(grouped_indices):
        indices = grouped_indices[hospital_id]
        if len(indices) > sample_count:
            selected_indices.extend(sampler.sample(indices, sample_count))
        else:
            selected_indices.extend(indices)

    subset = Subset(LabeledViewDataset(dataset, augment=False), selected_indices)
    loader = _loader(
        subset,
        config.batch_size,
        config.num_workers,
        shuffle=False,
        seed=config.seed,
        device=device,
    )
    encoder.eval()
    feature_batches: list[torch.Tensor] = []
    hospital_ids: list[int] = []
    for images, _, batch_hospitals in loader:
        feature_batches.append(encoder(images.to(device, non_blocking=True)).cpu())
        hospital_ids.extend(int(value) for value in batch_hospitals.tolist())
    return torch.cat(feature_batches), hospital_ids


def _hospital_direction(features: torch.Tensor, hospital_ids: list[int]) -> torch.Tensor:
    hospitals = sorted(set(hospital_ids))
    if len(hospitals) < 2:
        raise ValueError("Hospital-direction estimation requires at least two hospitals.")
    centroids = torch.stack(
        [
            features[torch.tensor([value == hospital for value in hospital_ids])].mean(dim=0)
            for hospital in hospitals
        ]
    )
    centered_centroids = centroids - centroids.mean(dim=0, keepdim=True)
    _, singular_values, right_vectors = torch.linalg.svd(centered_centroids, full_matrices=False)
    if not singular_values.numel() or singular_values[0] <= torch.finfo(features.dtype).eps:
        raise ValueError("Training hospital centroids do not define a non-zero direction.")
    direction = F.normalize(right_vectors[0], dim=0)
    if not torch.isfinite(direction).all() or torch.linalg.vector_norm(direction) == 0:
        raise ValueError("Could not estimate a finite hospital direction from training features.")
    return direction


def _hospital_probe_split(hospital_ids: list[int], seed: int) -> tuple[list[int], list[int]]:
    grouped_indices: dict[int, list[int]] = {}
    for index, hospital_id in enumerate(hospital_ids):
        grouped_indices.setdefault(hospital_id, []).append(index)
    train_indices: list[int] = []
    test_indices: list[int] = []
    sampler = random.Random(seed)
    for hospital_id in sorted(grouped_indices):
        indices = grouped_indices[hospital_id].copy()
        if len(indices) < 2:
            raise ValueError(
                f"Hospital probe needs at least two training feature samples per hospital; "
                f"hospital {hospital_id} has {len(indices)}."
            )
        sampler.shuffle(indices)
        test_count = max(1, round(len(indices) * 0.2))
        test_count = min(test_count, len(indices) - 1)
        test_indices.extend(indices[:test_count])
        train_indices.extend(indices[test_count:])
    return train_indices, test_indices


def _hospital_probe_accuracy(
    features: torch.Tensor,
    hospital_ids: list[int],
    seed: int,
) -> float:
    train_indices, test_indices = _hospital_probe_split(hospital_ids, seed)
    labels = np.asarray(hospital_ids)
    feature_array = features.numpy()
    probe = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=300, random_state=seed),
    )
    probe.fit(feature_array[train_indices], labels[train_indices])
    predictions = probe.predict(feature_array[test_indices])
    return float(np.mean(predictions == labels[test_indices]))


def _projection_vector(mode: str, hospital_direction: torch.Tensor, seed: int) -> torch.Tensor | None:
    if mode == "none":
        return None
    if mode in ("hospital", "hospital-added"):
        return hospital_direction
    if mode == "random":
        generator = torch.Generator().manual_seed(seed)
        random_direction = torch.randn(hospital_direction.shape, generator=generator)
        return F.normalize(random_direction, dim=0)
    raise ValueError(f"Unknown projection mode: {mode}")


def _project_features(
    features: torch.Tensor,
    direction: torch.Tensor,
    strength: float = 1.0,
) -> torch.Tensor:
    if not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Projection strength must be finite and between zero and one.")
    direction = F.normalize(direction, dim=0)
    return features - strength * (features @ direction[:, None]) * direction[None, :]


def _add_direction_component(features: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    direction = F.normalize(direction, dim=0)
    return features + (features @ direction[:, None]) * direction[None, :]


def _projection_variance_fraction(features: torch.Tensor, direction: torch.Tensor) -> float:
    direction = F.normalize(direction, dim=0)
    total_variance = features.var(dim=0, unbiased=False).sum()
    if total_variance <= torch.finfo(features.dtype).eps:
        raise ValueError("Cannot measure projection variance for constant training features.")
    removed_variance = (features @ direction).var(unbiased=False)
    return float((removed_variance / total_variance).item())


def _run_projection_modes(
    variant: str,
    splits: CamelyonSplits,
    config: ExperimentConfig,
    device: torch.device,
    pretrained_encoder: nn.Module | None,
    hospital_direction: torch.Tensor | None,
    features: torch.Tensor | None,
    sampled_hospitals: list[int] | None,
    probe_before: float | None,
    training_diagnostics: dict[str, Any],
    projection_modes: tuple[str, ...],
) -> dict[str, Any]:
    experiment_results: dict[str, Any] = {}
    for training_mode in projection_modes:
        _seed_everything(config.seed)
        classifier_encoder = deepcopy(pretrained_encoder) if pretrained_encoder is not None else None
        projection_mode = "none" if training_mode == "finetune" else training_mode
        projection = (
            _projection_vector(projection_mode, hospital_direction, config.seed)
            if hospital_direction is not None
            else None
        )
        direction_scale = 1.0 if projection_mode == "hospital-added" else -1.0
        classifier = BinaryClassifier(
            classifier_encoder,
            projection,
            hospital_direction_scale=direction_scale,
        ).to(device)
        freeze_encoder = training_mode != "finetune"
        _fit_classifier(classifier, splits.train, config, device, freeze_encoder)

        experiment_name = (
            variant
            if training_mode == "finetune"
            else f"{variant}-frozen"
            if projection_mode == "none"
            else f"{variant}-hospital-added"
            if projection_mode == "hospital-added"
            else f"{variant}-{projection_mode}-projected"
        )
        classifier_path = config.output_dir / f"{experiment_name}-classifier.pt"
        classifier_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "variant": experiment_name,
                "state_dict": classifier.state_dict(),
                "seed": config.seed,
                "projection_mode": projection_mode,
                "hospital_direction_scale": (
                    classifier.hospital_direction_scale if projection is not None else None
                ),
                "freeze_encoder": freeze_encoder,
            },
            classifier_path,
        )

        applied_probe_accuracy: float | None = None
        probe_after_direction_transform: float | None = None
        if variant not in ("baseline", "vit-baseline"):
            if projection_mode == "none":
                applied_probe_accuracy = probe_before
                probe_after_direction_transform = probe_before
            elif projection_mode == "hospital-added":
                assert projection is not None and features is not None and sampled_hospitals is not None
                probe_after_direction_transform = _hospital_probe_accuracy(
                    _add_direction_component(features, projection),
                    sampled_hospitals,
                    config.seed,
                )
            else:
                assert projection is not None and features is not None and sampled_hospitals is not None
                applied_probe_accuracy = _hospital_probe_accuracy(
                    _project_features(features, projection),
                    sampled_hospitals,
                    config.seed,
                )
                probe_after_direction_transform = applied_probe_accuracy
        result: dict[str, Any] = {
            "variant": experiment_name,
            "pretraining_variant": variant,
            "projection_mode": projection_mode,
            "training_diagnostics": {
                **training_diagnostics,
                "hospital_probe_accuracy_after_applied_projection": (
                    applied_probe_accuracy
                    if projection_mode != "hospital-added"
                    else None
                ),
                "hospital_probe_accuracy_after_direction_transform": (
                    probe_after_direction_transform
                ),
                "applied_projection_variance_fraction": (
                    _projection_variance_fraction(features, projection)
                    if projection is not None
                    and features is not None
                    and projection_mode != "hospital-added"
                    else 0.0
                )
                if variant not in ("baseline", "vit-baseline")
                else None,
                "downstream_training_mode": (
                    "fine-tuned" if training_mode == "finetune" else "frozen-encoder-linear-head"
                ),
            },
        }
        for split_name, split in (("validation", splits.validation), ("test", splits.test)):
            split_metrics, prediction_data = _predict(classifier, split, config, device)
            prediction_path = config.output_dir / f"{experiment_name}-{split_name}-predictions.npz"
            np.savez_compressed(prediction_path, **prediction_data)
            result[split_name] = {
                **split_metrics,
                "predictions_file": prediction_path.name,
            }
            result[split_name]["context_sensitivity"] = _context_sensitivity(
                classifier,
                split,
                splits.train,
                config,
                device,
                hospital_direction if freeze_encoder else None,
            )
            print(
                f"  {experiment_name} {split_name}: "
                f"{json.dumps(result[split_name], sort_keys=True)}"
            )
        experiment_results[experiment_name] = result
    return experiment_results


def _read_logged_simclr_results(log_path: Path, output_dir: Path) -> dict[str, Any]:
    line_pattern = re.compile(r"^(simclr(?:-frozen)?) (validation|test): (\{.*\})$")
    split_results: dict[str, dict[str, dict[str, Any]]] = {}
    for line in log_path.read_text().splitlines():
        match = line_pattern.match(line.strip())
        if match is None:
            continue
        experiment_name, split_name, serialized = match.groups()
        experiment_splits = split_results.setdefault(experiment_name, {})
        if split_name in experiment_splits:
            raise ValueError(f"Duplicate {split_name} results for {experiment_name} in {log_path}.")
        experiment_splits[split_name] = json.loads(serialized)

    expected_experiments = {"simclr", "simclr-frozen"}
    if set(split_results) != expected_experiments or any(
        set(splits) != {"validation", "test"} for splits in split_results.values()
    ):
        raise ValueError(f"{log_path} does not contain complete fine-tuned and frozen SimCLR metrics.")

    results: dict[str, Any] = {}
    for experiment_name, splits in split_results.items():
        for split_result in splits.values():
            prediction_file = Path(split_result.get("predictions_file", ""))
            if (
                not prediction_file.name
                or prediction_file.is_absolute()
                or ".." in prediction_file.parts
                or not (output_dir / prediction_file).is_file()
            ):
                raise ValueError(
                    f"Missing or invalid prediction artifact for {experiment_name}: "
                    f"{prediction_file}"
                )
        results[experiment_name] = {
            "variant": experiment_name,
            "pretraining_variant": "simclr",
            "projection_mode": "none",
            "training_diagnostics": {
                "downstream_training_mode": (
                    "fine-tuned" if experiment_name == "simclr" else "frozen-encoder-linear-head"
                )
            },
            **splits,
        }
    return results


def resume_simclr_projections(
    splits: CamelyonSplits,
    config: ExperimentConfig,
    checkpoint_path: Path,
    prior_log_path: Path,
) -> dict[str, Any]:
    """Continue SimCLR projection controls from its completed pretraining checkpoint."""
    if config.variants != ("simclr",):
        raise ValueError("SimCLR projection recovery requires variants=('simclr',).")
    if not config.output_dir.is_dir():
        raise ValueError(f"SimCLR output directory does not exist: {config.output_dir}")
    results_path = config.output_dir / "results.json"
    if results_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing results: {results_path}")
    for artifact in (
        "simclr-hospital-projected-classifier.pt",
        "simclr-random-projected-classifier.pt",
        "simclr-hospital-projected-validation-predictions.npz",
        "simclr-hospital-projected-test-predictions.npz",
        "simclr-random-projected-validation-predictions.npz",
        "simclr-random-projected-test-predictions.npz",
    ):
        if (config.output_dir / artifact).exists():
            raise FileExistsError(
                f"Refusing to overwrite existing projection output: {config.output_dir / artifact}"
            )
    if not checkpoint_path.is_file() or not prior_log_path.is_file():
        raise FileNotFoundError("The SimCLR checkpoint and prior training log must both exist.")

    experiments = _read_logged_simclr_results(prior_log_path, config.output_dir)
    device = _resolve_device(config.device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("variant") != "simclr" or checkpoint.get("seed") != config.seed:
        raise ValueError("The saved SimCLR checkpoint does not match the requested variant and seed.")
    contrastive_model = SimCLRModel()
    contrastive_model.load_state_dict(checkpoint["state_dict"], strict=True)
    pretrained_encoder = contrastive_model.encoder.to(device)
    del contrastive_model

    _seed_everything(config.seed)
    features, sampled_hospitals = _training_features(
        pretrained_encoder, splits.train, config, device
    )
    probe_train_indices, probe_test_indices = _hospital_probe_split(
        sampled_hospitals, config.seed
    )
    direction_hospitals = [sampled_hospitals[index] for index in probe_train_indices]
    hospital_direction = _hospital_direction(
        features[probe_train_indices], direction_hospitals
    )
    probe_before = _hospital_probe_accuracy(features, sampled_hospitals, config.seed)
    probe_after_hospital = _hospital_probe_accuracy(
        _project_features(features, hospital_direction), sampled_hospitals, config.seed
    )
    training_diagnostics = {
        "hospital_probe_accuracy_before_projection": probe_before,
        "hospital_probe_accuracy_after_hospital_projection": probe_after_hospital,
        "hospital_direction_training_samples": len(probe_train_indices),
        "hospital_probe_evaluation_samples": len(probe_test_indices),
        "hospital_direction_hospitals": sorted(set(sampled_hospitals)),
        "hospital_projection_variance_fraction": _projection_variance_fraction(
            features, hospital_direction
        ),
    }
    experiments.update(
        _run_projection_modes(
            "simclr",
            splits,
            config,
            device,
            pretrained_encoder,
            hospital_direction,
            features,
            sampled_hospitals,
            probe_before,
            training_diagnostics,
            ("hospital", "random"),
        )
    )
    results: dict[str, Any] = {
        "dataset": "Camelyon17-WILDS",
        "seed": config.seed,
        "device": str(device),
        "configuration": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(config).items()
        },
        "experiments": experiments,
    }
    temporary_path = results_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    temporary_path.replace(results_path)
    return results


def resume_ijepa_classifier(
    splits: CamelyonSplits,
    config: ExperimentConfig,
    checkpoint_path: Path,
) -> dict[str, Any]:
    """Train and evaluate the fine-tuned classifier from saved I-JEPA pretraining."""
    if config.variants != ("ijepa",):
        raise ValueError("I-JEPA classifier recovery requires variants=('ijepa',).")
    if config.output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output directory: {config.output_dir}"
        )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing I-JEPA checkpoint: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("variant") != "ijepa" or checkpoint.get("seed") != config.seed:
        raise ValueError("The saved I-JEPA checkpoint does not match the requested variant and seed.")
    architecture = checkpoint.get("configuration")
    if not isinstance(architecture, dict):
        raise TypeError("The saved I-JEPA checkpoint has no architecture configuration.")

    device = _resolve_device(config.device)
    ijepa_model = IJEPAModel()
    ijepa_model.load_state_dict(checkpoint["state_dict"], strict=True)
    pretrained_encoder = ijepa_model.context_encoder.to(device)
    del checkpoint, ijepa_model

    training_diagnostics = {
        "pretraining_method": "I-JEPA; loaded from completed pretraining checkpoint",
        "ijepa_architecture": architecture,
        "pretraining_checkpoint": str(checkpoint_path),
        "downstream_resumed_from_checkpoint": True,
    }
    experiments = _run_projection_modes(
        "ijepa",
        splits,
        config,
        device,
        pretrained_encoder,
        hospital_direction=None,
        features=None,
        sampled_hospitals=None,
        probe_before=None,
        training_diagnostics=training_diagnostics,
        projection_modes=("finetune",),
    )
    results: dict[str, Any] = {
        "dataset": "Camelyon17-WILDS",
        "seed": config.seed,
        "device": str(device),
        "source_checkpoint": str(checkpoint_path),
        "configuration": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(config).items()
        },
        "experiments": experiments,
    }
    config.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = config.output_dir / "results.json"
    temporary_path = results_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    temporary_path.replace(results_path)
    return results


def resume_ijepa_projection_controls(
    splits: CamelyonSplits,
    config: ExperimentConfig,
    checkpoint_path: Path,
) -> dict[str, Any]:
    """Fit frozen I-JEPA heads and projection controls from saved pretraining."""
    if config.variants != ("ijepa",):
        raise ValueError("I-JEPA projection recovery requires variants=('ijepa',).")
    if not config.output_dir.is_dir():
        raise ValueError(f"I-JEPA output directory does not exist: {config.output_dir}")
    results_path = config.output_dir / "results.json"
    if not results_path.is_file():
        raise FileNotFoundError(f"Completed I-JEPA classifier results are missing: {results_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing I-JEPA checkpoint: {checkpoint_path}")

    results = json.loads(results_path.read_text())
    if results.get("seed") != config.seed or "ijepa" not in results.get("experiments", {}):
        raise ValueError("Existing I-JEPA results do not match the requested seed and model.")
    if results["experiments"]["ijepa"].get("training_diagnostics", {}).get(
        "downstream_training_mode"
    ) != "fine-tuned":
        raise ValueError("Projection controls require completed fine-tuned I-JEPA results.")
    control_names = (
        "ijepa-frozen",
        "ijepa-hospital-projected",
        "ijepa-random-projected",
    )
    existing_controls = set(results["experiments"]) & set(control_names)
    if existing_controls:
        raise FileExistsError(f"I-JEPA projection controls already exist: {sorted(existing_controls)}")
    artifact_names = [
        f"{name}-{suffix}"
        for name in control_names
        for suffix in (
            "classifier.pt",
            "validation-predictions.npz",
            "test-predictions.npz",
        )
    ]
    existing_artifacts = [
        name for name in artifact_names if (config.output_dir / name).exists()
    ]
    if existing_artifacts:
        raise FileExistsError(
            f"I-JEPA projection artifacts already exist: {sorted(existing_artifacts)}"
        )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("variant") != "ijepa" or checkpoint.get("seed") != config.seed:
        raise ValueError("The saved I-JEPA checkpoint does not match the requested variant and seed.")
    architecture = checkpoint.get("configuration")
    if not isinstance(architecture, dict):
        raise TypeError("The saved I-JEPA checkpoint has no architecture configuration.")

    device = _resolve_device(config.device)
    ijepa_model = IJEPAModel()
    ijepa_model.load_state_dict(checkpoint["state_dict"], strict=True)
    pretrained_encoder = ijepa_model.context_encoder.to(device)
    del checkpoint, ijepa_model

    _seed_everything(config.seed)
    features, sampled_hospitals = _training_features(
        pretrained_encoder, splits.train, config, device
    )
    probe_train_indices, probe_test_indices = _hospital_probe_split(
        sampled_hospitals, config.seed
    )
    hospital_direction = _hospital_direction(
        features[probe_train_indices],
        [sampled_hospitals[index] for index in probe_train_indices],
    )
    probe_before = _hospital_probe_accuracy(features, sampled_hospitals, config.seed)
    training_diagnostics = {
        "pretraining_method": "I-JEPA; loaded from completed pretraining checkpoint",
        "ijepa_architecture": architecture,
        "pretraining_checkpoint": str(checkpoint_path),
        "downstream_resumed_from_checkpoint": True,
        "downstream_training_mode": "frozen-encoder-linear-head",
        "hospital_probe_accuracy_before_projection": probe_before,
        "hospital_direction_training_samples": len(probe_train_indices),
        "hospital_probe_evaluation_samples": len(probe_test_indices),
        "hospital_direction_hospitals": sorted(set(sampled_hospitals)),
        "hospital_projection_variance_fraction": _projection_variance_fraction(
            features, hospital_direction
        ),
    }
    experiments = _run_projection_modes(
        "ijepa",
        splits,
        config,
        device,
        pretrained_encoder,
        hospital_direction,
        features,
        sampled_hospitals,
        probe_before,
        training_diagnostics,
        ("none", "hospital", "random"),
    )
    results["experiments"].update(experiments)
    temporary_path = results_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    temporary_path.replace(results_path)
    return results


def resume_hospital_addition(
    splits: CamelyonSplits,
    config: ExperimentConfig,
    checkpoint_path: Path,
) -> dict[str, Any]:
    """Train and evaluate a hospital-component-boosted head from a saved SimCLR encoder."""
    variant = config.variants[0] if len(config.variants) == 1 else None
    supported_variants = {
        "simclr",
        "same-hospital",
        "cross-hospital",
        "hospital-diverse",
        "morphology-matched",
    }
    if variant not in supported_variants:
        raise ValueError(
            "Hospital-addition recovery requires exactly one saved SimCLR-family variant."
        )
    if config.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {config.output_dir}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing pretrained checkpoint: {checkpoint_path}")

    device = _resolve_device(config.device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("variant") != variant or checkpoint.get("seed") != config.seed:
        raise ValueError("The saved checkpoint does not match the requested variant and seed.")
    contrastive_model = SimCLRModel()
    contrastive_model.load_state_dict(checkpoint["state_dict"], strict=True)
    pretrained_encoder = contrastive_model.encoder.to(device)
    del contrastive_model

    _seed_everything(config.seed)
    features, sampled_hospitals = _training_features(
        pretrained_encoder, splits.train, config, device
    )
    probe_train_indices, probe_test_indices = _hospital_probe_split(
        sampled_hospitals, config.seed
    )
    hospital_direction = _hospital_direction(
        features[probe_train_indices],
        [sampled_hospitals[index] for index in probe_train_indices],
    )
    probe_before = _hospital_probe_accuracy(features, sampled_hospitals, config.seed)
    training_diagnostics = {
        "pretraining_method": "SimCLR",
        "hospital_probe_accuracy_before_projection": probe_before,
        "hospital_direction_training_samples": len(probe_train_indices),
        "hospital_probe_evaluation_samples": len(probe_test_indices),
        "hospital_direction_hospitals": sorted(set(sampled_hospitals)),
        "hospital_projection_variance_fraction": _projection_variance_fraction(
            features, hospital_direction
        ),
    }
    experiments = _run_projection_modes(
        variant,
        splits,
        config,
        device,
        pretrained_encoder,
        hospital_direction,
        features,
        sampled_hospitals,
        probe_before,
        training_diagnostics,
        ("hospital-added",),
    )
    results: dict[str, Any] = {
        "dataset": "Camelyon17-WILDS",
        "seed": config.seed,
        "device": str(device),
        "source_checkpoint": str(checkpoint_path),
        "configuration": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(config).items()
        },
        "experiments": experiments,
    }
    config.output_dir.mkdir(parents=True, exist_ok=True)
    (config.output_dir / "results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n"
    )
    return results


def resume_hospital_balanced_classifier(
    splits: CamelyonSplits,
    config: ExperimentConfig,
    checkpoint_path: Path,
    source_run_dir: Path,
) -> dict[str, Any]:
    """Fine-tune a hospital-balanced classifier and create a non-destructive run bundle."""
    if config.variants != ("cross-hospital",):
        raise ValueError("Hospital-balanced recovery requires variants=('cross-hospital',).")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing pretrained checkpoint: {checkpoint_path}")

    source_run_dir = source_run_dir.resolve()
    output_dir = config.output_dir.resolve()
    if (
        output_dir == source_run_dir
        or output_dir in source_run_dir.parents
        or source_run_dir in output_dir.parents
    ):
        raise ValueError("The output run and source run must be separate, non-nested directories.")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")
    if (
        set(splits.train.hospital_ids) != {0, 3, 4}
        or set(splits.validation.hospital_ids) != {1}
        or set(splits.test.hospital_ids) != {2}
    ):
        raise ValueError(
            "Hospital-balanced recovery requires the official split: training hospitals "
            "0/3/4, validation hospital 1, and test hospital 2."
        )

    source_results_path = source_run_dir / "results.json"
    if not source_results_path.is_file():
        raise FileNotFoundError(f"Source run metadata does not exist: {source_results_path}")
    source_results = json.loads(source_results_path.read_text(encoding="utf-8"))
    if (
        not isinstance(source_results, dict)
        or source_results.get("dataset") != "Camelyon17-WILDS"
        or source_results.get("complete") is not True
        or source_results.get("seed") != config.seed
    ):
        raise ValueError(
            "The source must be a complete Camelyon17-WILDS run with the requested seed."
        )
    experiments = source_results.get("experiments")
    configurations = source_results.get("configuration_by_variant")
    if (
        not isinstance(experiments, dict)
        or "baseline" not in experiments
        or "cross-hospital" not in experiments
        or not isinstance(configurations, dict)
        or not configurations
    ):
        raise ValueError(
            "The source run must contain baseline and cross-hospital results and "
            "configuration_by_variant metadata."
        )
    if "cross-hospital-balanced" in experiments:
        raise ValueError("The source run already contains cross-hospital-balanced.")

    source_roots = set(configurations)
    for experiment in experiments.values():
        if not isinstance(experiment, dict):
            raise TypeError("Source experiment metadata must contain objects.")
        for split_name in ("validation", "test"):
            split_result = experiment.get(split_name)
            if not isinstance(split_result, dict):
                raise TypeError(f"Source experiment is missing {split_name} results.")
            relative_path = split_result.get("predictions_file")
            if not isinstance(relative_path, str):
                raise TypeError(f"Source experiment is missing its {split_name} predictions.")
            prediction_path = Path(relative_path)
            if (
                prediction_path.is_absolute()
                or ".." in prediction_path.parts
                or len(prediction_path.parts) < 2
                or not (source_run_dir / prediction_path).is_file()
            ):
                raise ValueError(f"Missing or invalid source prediction path: {relative_path}")
            source_roots.add(prediction_path.parts[0])

    for root_name in source_roots:
        root_path = Path(root_name)
        if (
            root_path.is_absolute()
            or len(root_path.parts) != 1
            or root_name in ("", ".", "..", "cross-hospital-balanced")
            or not (source_run_dir / root_name).is_dir()
        ):
            raise ValueError(f"Invalid source artifact directory: {root_name}")

    for split_name, split in (("validation", splits.validation), ("test", splits.test)):
        for reference_name in ("baseline", "cross-hospital"):
            reference = experiments[reference_name][split_name]
            reference_path = source_run_dir / reference["predictions_file"]
            with np.load(reference_path, allow_pickle=False) as artifact:
                for key, expected in (
                    ("sample_ids", split.sample_ids),
                    ("hospital_ids", split.hospital_ids),
                    ("slide_ids", split.slide_ids),
                ):
                    if key not in artifact or not np.array_equal(
                        np.asarray(expected, dtype=np.int64), artifact[key]
                    ):
                        raise ValueError(
                            f"The source run's {reference_name} {split_name} {key} "
                            "do not align with the loaded official split."
                        )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("variant") != "cross-hospital"
        or checkpoint.get("seed") != config.seed
        or not isinstance(checkpoint.get("state_dict"), dict)
    ):
        raise ValueError("The saved checkpoint must be a cross-hospital SimCLR checkpoint.")

    device = _resolve_device(config.device)
    contrastive_model = SimCLRModel()
    contrastive_model.load_state_dict(checkpoint["state_dict"], strict=True)
    pretrained_encoder = contrastive_model.encoder.to(device)
    del contrastive_model

    _seed_everything(config.seed)
    classifier = BinaryClassifier(pretrained_encoder).to(device)
    _fit_classifier(
        classifier,
        splits.train,
        config,
        device,
        hospital_balanced_sampling=True,
    )

    output_dir.mkdir(parents=True)
    condition_dir = output_dir / "cross-hospital-balanced"
    condition_dir.mkdir()
    hospital_counts = Counter(splits.train.hospital_ids)
    training_diagnostics = {
        "pretraining_method": "SimCLR; loaded from completed cross-hospital checkpoint",
        "pretraining_checkpoint": str(checkpoint_path.resolve()),
        "downstream_training_mode": "fine-tuned with equal expected hospital sampling weight",
        "hospital_balanced_sampling": True,
        "hospital_sample_counts": {
            str(hospital_id): count for hospital_id, count in sorted(hospital_counts.items())
        },
        "expected_sampling_probability_by_hospital": {
            str(hospital_id): 1 / len(hospital_counts) for hospital_id in sorted(hospital_counts)
        },
    }
    classifier_path = condition_dir / "cross-hospital-balanced-classifier.pt"
    torch.save(
        {
            "variant": "cross-hospital-balanced",
            "state_dict": classifier.state_dict(),
            "seed": config.seed,
            "pretraining_variant": "cross-hospital",
            "hospital_balanced_sampling": True,
            "freeze_encoder": False,
        },
        classifier_path,
    )

    balanced_result: dict[str, Any] = {
        "variant": "cross-hospital-balanced",
        "pretraining_variant": "cross-hospital",
        "projection_mode": "none",
        "training_diagnostics": training_diagnostics,
    }
    for split_name, split in (("validation", splits.validation), ("test", splits.test)):
        split_metrics, prediction_data = _predict(classifier, split, config, device)
        prediction_path = condition_dir / f"cross-hospital-balanced-{split_name}-predictions.npz"
        np.savez_compressed(prediction_path, **prediction_data)
        for reference_name in ("baseline", "cross-hospital"):
            reference = experiments[reference_name][split_name]
            reference_path = source_run_dir / reference["predictions_file"]
            with np.load(reference_path, allow_pickle=False) as artifact:
                for key in ("sample_ids", "hospital_ids", "slide_ids", "labels"):
                    if key not in artifact or not np.array_equal(
                        prediction_data[key], artifact[key]
                    ):
                        raise ValueError(
                            f"Balanced-model {split_name} predictions are not aligned with "
                            f"the source run's {reference_name} {key}."
                        )
        balanced_result[split_name] = {
            **split_metrics,
            "predictions_file": prediction_path.relative_to(output_dir).as_posix(),
            "context_sensitivity": _context_sensitivity(
                classifier,
                split,
                splits.train,
                config,
                device,
            ),
        }

    for root_name in sorted(source_roots):
        (output_dir / root_name).symlink_to(
            source_run_dir / root_name,
            target_is_directory=True,
        )
    combined_results = deepcopy(source_results)
    combined_results["experiments"]["cross-hospital-balanced"] = balanced_result
    combined_results.setdefault("supplemental_conditions", []).append(
        {
            "name": "cross-hospital-balanced",
            "source_run_dir": str(source_run_dir),
            "training_method": "classifier fine-tuning with hospital-balanced sampling",
        }
    )
    results_path = output_dir / "results.json"
    temporary_path = results_path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(combined_results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(results_path)
    return combined_results


def run_variant(
    variant: str,
    splits: CamelyonSplits,
    config: ExperimentConfig,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Train one experiment family and its projection-control classifiers."""
    if variant not in config.variants:
        raise ValueError(f"Variant {variant!r} is not selected in the experiment config.")
    _seed_everything(config.seed)
    device = device or _resolve_device(config.device)
    print(f"\n== {variant} on {device} ==")

    hospital_direction: torch.Tensor | None = None
    features: torch.Tensor | None = None
    sampled_hospitals: list[int] | None = None
    probe_before: float | None = None
    training_diagnostics: dict[str, Any] = {}
    augmentation_diagnostics: dict[str, Any] = {}
    if variant == "baseline":
        pretrained_encoder = None
        projection_modes = ("finetune",)
    elif variant == "vit-baseline":
        pretrained_encoder = IJEPAEncoder().to(device)
        training_diagnostics = {
            "pretraining_method": "none; supervised training from random initialization",
            "encoder_architecture": "ViT-Base/16",
            "encoder_input_size": pretrained_encoder.image_size,
            "encoder_patch_size": pretrained_encoder.patch_size,
        }
        projection_modes = ("finetune",)
    else:
        if variant == "ijepa":
            ijepa_model = IJEPAModel().to(device)
            ijepa_diagnostics = _pretrain_ijepa(ijepa_model, splits.train, config, device)
            pretrained_encoder = ijepa_model.context_encoder
            checkpoint = config.output_dir / "ijepa.pt"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "variant": variant,
                    "state_dict": ijepa_model.state_dict(),
                    "seed": config.seed,
                    "configuration": ijepa_diagnostics["ijepa_architecture"],
                },
                checkpoint,
            )
            del ijepa_model
        else:
            contrastive_model = SimCLRModel().to(device)
            augmentation_diagnostics = _pretrain_simclr(
                contrastive_model,
                splits.train,
                _variant_swap_mode(variant),
                config,
                device,
            )
            pretrained_encoder = contrastive_model.encoder
            checkpoint = config.output_dir / f"{variant}-simclr.pt"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "variant": variant,
                    "state_dict": contrastive_model.state_dict(),
                    "seed": config.seed,
                },
                checkpoint,
            )
            del contrastive_model

        features, sampled_hospitals = _training_features(
            pretrained_encoder, splits.train, config, device
        )
        probe_train_indices, probe_test_indices = _hospital_probe_split(
            sampled_hospitals, config.seed
        )
        direction_hospitals = [sampled_hospitals[index] for index in probe_train_indices]
        hospital_direction = _hospital_direction(
            features[probe_train_indices], direction_hospitals
        )
        probe_before = _hospital_probe_accuracy(features, sampled_hospitals, config.seed)
        probe_after_hospital = _hospital_probe_accuracy(
            _project_features(features, hospital_direction), sampled_hospitals, config.seed
        )
        training_diagnostics = {
            **augmentation_diagnostics,
            **(ijepa_diagnostics if variant == "ijepa" else {}),
            "pretraining_method": "I-JEPA" if variant == "ijepa" else "SimCLR",
            "hospital_probe_accuracy_before_projection": probe_before,
            "hospital_probe_accuracy_after_hospital_projection": probe_after_hospital,
            "hospital_direction_training_samples": len(probe_train_indices),
            "hospital_probe_evaluation_samples": len(probe_test_indices),
            "hospital_direction_hospitals": sorted(set(sampled_hospitals)),
            "hospital_projection_variance_fraction": _projection_variance_fraction(
                features, hospital_direction
            ),
        }
        projection_modes = (
            ("finetune", "none", "hospital", "random", "hospital-added")
            if variant
            in (
                "simclr",
                "ijepa",
                "cross-hospital",
                "hospital-diverse",
                "morphology-matched",
            )
            else ("finetune",)
        )
    return _run_projection_modes(
        variant,
        splits,
        config,
        device,
        pretrained_encoder,
        hospital_direction,
        features,
        sampled_hospitals,
        probe_before,
        training_diagnostics,
        projection_modes,
    )


def run_experiment(
    splits: CamelyonSplits,
    config: ExperimentConfig,
) -> dict[str, Any]:
    """Run selected variants and write a cumulative results.json file."""
    device = _resolve_device(config.device)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {
        "dataset": "Camelyon17-WILDS",
        "seed": config.seed,
        "device": str(device),
        "configuration": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(config).items()
        },
        "experiments": {},
    }
    results_path = config.output_dir / "results.json"
    for variant in config.variants:
        results["experiments"].update(run_variant(variant, splits, config, device))
        results_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    return results
