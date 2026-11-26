from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from context_swap.config import ExperimentConfig
from context_swap.data import (
    CamelyonSplits,
    LabeledViewDataset,
    augment_image,
    load_camelyon17,
)
from context_swap.generalization import build_hospital_fold
from context_swap.metrics import binary_classification_metrics
from context_swap.models import BinaryClassifier, SimCLRModel
from context_swap.train import _loader, _resolve_device, _seed_everything

_H_STAIN = torch.tensor([0.650, 0.704, 0.286])
_E_STAIN = torch.tensor([0.072, 0.990, 0.105])
_H_STAIN = _H_STAIN / torch.linalg.vector_norm(_H_STAIN)
_E_STAIN = _E_STAIN / torch.linalg.vector_norm(_E_STAIN)
_OTHER_STAIN = torch.linalg.cross(_H_STAIN, _E_STAIN)
_OTHER_STAIN = _OTHER_STAIN / torch.linalg.vector_norm(_OTHER_STAIN)
_HED_BASIS = torch.stack((_H_STAIN, _E_STAIN, _OTHER_STAIN), dim=1)
_HED_BASIS_INVERSE = torch.linalg.inv(_HED_BASIS)


def hed_stain_jitter(image: torch.Tensor, strength: float = 0.15) -> torch.Tensor:
    """Randomly scale H&E optical-density concentrations using a fixed stain basis."""
    if image.ndim != 3 or image.shape[0] != 3 or not image.is_floating_point():
        raise ValueError("Expected a floating-point RGB image with shape (3, height, width).")
    if not 0 <= strength <= 0.5:
        raise ValueError("H&E stain jitter strength must be between zero and 0.5.")

    basis = _HED_BASIS.to(device=image.device, dtype=image.dtype)
    inverse = _HED_BASIS_INVERSE.to(device=image.device, dtype=image.dtype)
    optical_density = -torch.log(image.clamp_min(1 / 255))
    concentrations = inverse @ optical_density.reshape(3, -1)
    scales = torch.empty((2, 1), device=image.device, dtype=image.dtype).uniform_(
        1 - strength, 1 + strength
    )
    concentrations[:2] *= scales
    reconstructed = basis @ concentrations
    return torch.exp(-reconstructed.reshape_as(image)).clamp(0, 1)


class _HEDTrainingDataset(Dataset[tuple[torch.Tensor, int, int]]):
    def __init__(self, base: Dataset, strength: float) -> None:
        self.base = base
        self.strength = strength

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        image, label, hospital_id = self.base[index]
        image = hed_stain_jitter(augment_image(image), self.strength)
        return image, label, hospital_id


def train_hed_classifier(
    splits: CamelyonSplits,
    config: ExperimentConfig,
    pretrained_encoder: nn.Module,
    output_dir: Path,
    strength: float = 0.15,
) -> dict[str, Any]:
    """Fine-tune a cross-hospital encoder with H&E jitter and export held-out predictions."""
    if strength < 0 or strength > 0.5:
        raise ValueError("H&E stain jitter strength must be between zero and 0.5.")
    experiment_name = "cross-hospital-hed-aug"
    expected_artifacts = (
        output_dir / f"{experiment_name}-classifier.pt",
        output_dir / f"{experiment_name}-validation-predictions.npz",
        output_dir / f"{experiment_name}-test-predictions.npz",
    )
    existing = [path for path in expected_artifacts if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite H&E experiment artifacts: {existing}")

    _seed_everything(config.seed)
    device = _resolve_device(config.device)
    model = BinaryClassifier(deepcopy(pretrained_encoder)).to(device)
    train_data = _HEDTrainingDataset(splits.train, strength)
    train_loader = _loader(
        train_data,
        config.batch_size,
        config.num_workers,
        shuffle=True,
        seed=config.seed,
        device=device,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=1e-4,
    )
    criterion = nn.BCEWithLogitsLoss()
    for epoch in range(config.classifier_epochs):
        model.train()
        losses: list[float] = []
        for images, labels, _ in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, dtype=torch.float32, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().item()))
        if not losses:
            raise ValueError("No classifier updates were performed for H&E augmentation.")
        print(
            f"  {experiment_name} epoch {epoch + 1}/{config.classifier_epochs}: "
            f"loss={np.mean(losses):.4f}"
        )

    torch.save(
        {
            "variant": experiment_name,
            "state_dict": model.state_dict(),
            "seed": config.seed,
            "augmentation": "fixed-basis-H&E-concentration-jitter",
            "augmentation_strength": strength,
        },
        expected_artifacts[0],
    )
    result: dict[str, Any] = {
        "variant": experiment_name,
        "pretraining_variant": "cross-hospital",
        "projection_mode": "none",
        "training_diagnostics": {
            "downstream_training_mode": "full",
            "stain_augmentation": "fixed-basis-H&E-concentration-jitter",
            "stain_augmentation_strength": strength,
            "augmentation_applied_to": "training-images-only",
        },
    }
    for split_name, split, artifact_path in (
        ("validation", splits.validation, expected_artifacts[1]),
        ("test", splits.test, expected_artifacts[2]),
    ):
        loader = _loader(
            LabeledViewDataset(split, augment=False),
            config.batch_size,
            config.num_workers,
            shuffle=False,
            seed=config.seed,
            device=device,
        )
        labels: list[int] = []
        hospitals: list[int] = []
        probabilities: list[float] = []
        model.eval()
        with torch.inference_mode():
            for images, batch_labels, batch_hospitals in loader:
                logits = model(images.to(device, non_blocking=True))
                probabilities.extend(torch.sigmoid(logits).cpu().tolist())
                labels.extend(batch_labels.tolist())
                hospitals.extend(batch_hospitals.tolist())
        metrics = binary_classification_metrics(labels, probabilities)
        np.savez_compressed(
            artifact_path,
            sample_ids=np.asarray(split.sample_ids, dtype=np.int64),
            hospital_ids=np.asarray(hospitals, dtype=np.int64),
            slide_ids=np.asarray(split.slide_ids, dtype=np.int64),
            labels=np.asarray(labels, dtype=np.int8),
            probabilities=np.asarray(probabilities, dtype=np.float32),
        )
        result[split_name] = {
            **metrics,
            "predictions_file": artifact_path.name,
        }
    return result


def run_hed_augmentation(
    data_dir: Path,
    run_dir: Path,
    seed: int,
    strength: float = 0.15,
) -> dict[str, Any]:
    """Add an H&E augmentation control to a completed generalization pilot."""
    metadata_path = run_dir / "fold_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Pilot fold metadata is missing: {metadata_path}")
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("seed") != seed:
        raise ValueError("Pilot fold seed does not match the requested H&E experiment seed.")

    output_dir = run_dir / "cross-hospital"
    results_path = output_dir / "results.json"
    checkpoint_path = output_dir / "cross-hospital-simclr.pt"
    if not results_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError("The completed cross-hospital results and checkpoint are required.")
    results = json.loads(results_path.read_text())
    existing_experiments = results.get("experiments", {})
    if "cross-hospital-hed-aug" in existing_experiments:
        raise FileExistsError("The H&E augmentation experiment already exists in this pilot.")
    if "cross-hospital-stain-classifier" not in existing_experiments:
        raise ValueError("The pilot is missing the stain-jitter comparison arm.")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("variant") != "cross-hospital" or checkpoint.get("seed") != seed:
        raise ValueError("Cross-hospital checkpoint does not match the requested pilot seed.")
    simclr = SimCLRModel()
    simclr.load_state_dict(checkpoint["state_dict"], strict=True)

    config = ExperimentConfig(
        data_dir=data_dir,
        output_dir=output_dir,
        variants=("cross-hospital",),
        seed=seed,
        device="cuda",
        download=False,
    )
    official_splits = load_camelyon17(data_dir, download=False)
    splits = build_hospital_fold(
        official_splits,
        validation_hospital=int(metadata["validation_hospital"]),
        test_hospital=int(metadata["test_hospital"]),
    )
    if sorted(set(splits.train.hospital_ids)) != metadata["training_hospitals"]:
        raise ValueError("Reconstructed training hospitals do not match pilot metadata.")
    experiment = train_hed_classifier(
        splits,
        config,
        simclr.encoder,
        output_dir,
        strength=strength,
    )
    results["experiments"]["cross-hospital-hed-aug"] = experiment
    temporary_path = results_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    temporary_path.replace(results_path)
    return experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add H&E stain-concentration augmentation to a completed pilot."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--strength", type=float, default=0.15)
    args = parser.parse_args()
    result = run_hed_augmentation(
        args.data_dir,
        args.run_dir,
        args.seed,
        strength=args.strength,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
