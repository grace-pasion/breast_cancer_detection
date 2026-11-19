from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from context_swap.config import ExperimentConfig
from context_swap.data import (
    CamelyonSplits,
    HospitalImageDataset,
    LabeledViewDataset,
    SensitivityDataset,
    SimCLRPairDataset,
    SwapMode,
)
from context_swap.losses import nt_xent_loss
from context_swap.metrics import binary_classification_metrics
from context_swap.models import BinaryClassifier, SimCLRModel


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
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        generator=generator,
    )


def _pretrain_simclr(
    model: SimCLRModel,
    dataset: HospitalImageDataset,
    swap_mode: SwapMode | None,
    config: ExperimentConfig,
    device: torch.device,
) -> None:
    pairs = SimCLRPairDataset(dataset, swap_mode)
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


def _fit_classifier(
    model: BinaryClassifier,
    dataset: HospitalImageDataset,
    config: ExperimentConfig,
    device: torch.device,
) -> None:
    training_data = LabeledViewDataset(dataset, augment=True)
    loader = _loader(
        training_data,
        config.batch_size,
        config.num_workers,
        shuffle=True,
        seed=config.seed,
        device=device,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    criterion = nn.BCEWithLogitsLoss()
    for epoch in range(config.classifier_epochs):
        model.train()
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
            f"  classifier epoch {epoch + 1}/{config.classifier_epochs}: "
            f"loss={np.mean(losses):.4f}"
        )


@torch.inference_mode()
def _predict(
    model: BinaryClassifier,
    dataset: HospitalImageDataset,
    config: ExperimentConfig,
    device: torch.device,
) -> dict[str, float | int | None]:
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
    probabilities: list[float] = []
    for images, batch_labels, _ in loader:
        logits = model(images.to(device, non_blocking=True))
        probabilities.extend(torch.sigmoid(logits).cpu().tolist())
        labels.extend(batch_labels.tolist())
    return binary_classification_metrics(labels, probabilities)


@torch.inference_mode()
def _context_sensitivity(
    model: BinaryClassifier,
    source: HospitalImageDataset,
    train_donors: HospitalImageDataset,
    config: ExperimentConfig,
    device: torch.device,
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
    for images in loader:
        batch_size, views, channels, height, width = images.shape
        logits = model(
            images.reshape(batch_size * views, channels, height, width).to(
                device, non_blocking=True
            )
        )
        probabilities = torch.sigmoid(logits).reshape(batch_size, views)
        per_center = (probabilities[:, 1:] - probabilities[:, :1]).abs().mean(dim=1)
        changes.extend(per_center.cpu().tolist())
    return {
        "mean_absolute_probability_change": float(np.mean(changes)),
        "center_count": len(changes),
        "contexts_per_center": config.sensitivity_contexts,
    }


def _variant_swap_mode(variant: str) -> SwapMode | None:
    if variant == "baseline":
        return None
    if variant == "simclr":
        return None
    if variant in ("same-hospital", "cross-hospital"):
        return variant
    raise ValueError(f"Unknown experiment variant: {variant}")


def run_variant(
    variant: str,
    splits: CamelyonSplits,
    config: ExperimentConfig,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Train and evaluate one experiment variant."""
    if variant not in config.variants:
        raise ValueError(f"Variant {variant!r} is not selected in the experiment config.")
    _seed_everything(config.seed)
    device = device or _resolve_device(config.device)
    print(f"\n== {variant} on {device} ==")

    encoder = None
    if variant != "baseline":
        swap_mode = _variant_swap_mode(variant)
        contrastive_model = SimCLRModel().to(device)
        _pretrain_simclr(contrastive_model, splits.train, swap_mode, config, device)
        encoder = contrastive_model.encoder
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

    classifier = BinaryClassifier(encoder).to(device)
    _fit_classifier(classifier, splits.train, config, device)
    classifier_path = config.output_dir / f"{variant}-classifier.pt"
    classifier_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "variant": variant,
            "state_dict": classifier.state_dict(),
            "seed": config.seed,
        },
        classifier_path,
    )

    results: dict[str, Any] = {"variant": variant}
    for split_name, split in (("validation", splits.validation), ("test", splits.test)):
        results[split_name] = _predict(classifier, split, config, device)
        results[split_name]["context_sensitivity"] = _context_sensitivity(
            classifier, split, splits.train, config, device
        )
        print(f"  {split_name}: {json.dumps(results[split_name], sort_keys=True)}")
    return results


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
        results["experiments"][variant] = run_variant(variant, splits, config, device)
        results_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    return results
