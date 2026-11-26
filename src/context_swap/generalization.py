from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from context_swap.aggregate import aggregate_results
from context_swap.config import ExperimentConfig
from context_swap.data import (
    CamelyonSplits,
    HospitalImageDataset,
    SimCLRPairDataset,
    augment_image,
    load_camelyon17,
)
from context_swap.losses import nt_xent_loss
from context_swap.metrics import binary_classification_metrics
from context_swap.models import BinaryClassifier, SimCLRModel
from context_swap.train import _loader, _resolve_device, _seed_everything, run_experiment

SpatialView = Literal["full", "center", "context"]
FineTuneMode = Literal["full", "layer4", "frozen"]


class _HospitalUnion(Dataset[tuple[torch.Tensor, int, int]]):
    def __init__(self, datasets: tuple[HospitalImageDataset, ...]) -> None:
        self.datasets = datasets
        self.references: list[tuple[int, int]] = []
        self.hospital_ids: list[int] = []
        self.slide_ids: list[int] = []
        for dataset_index, dataset in enumerate(datasets):
            for item_index, hospital_id in enumerate(dataset.hospital_ids):
                self.references.append((dataset_index, item_index))
                self.hospital_ids.append(hospital_id)
                self.slide_ids.append(dataset.slide_ids[item_index])
        self.sample_ids = list(range(len(self.references)))

    def __len__(self) -> int:
        return len(self.references)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        dataset_index, item_index = self.references[index]
        return self.datasets[dataset_index][item_index]


class _HospitalSelection(Dataset[tuple[torch.Tensor, int, int]]):
    def __init__(self, base: _HospitalUnion, indices: list[int]) -> None:
        if not indices:
            raise ValueError("A hospital fold cannot contain an empty split.")
        self.base = base
        self.indices = indices
        self.hospital_ids = [base.hospital_ids[index] for index in indices]
        self.slide_ids = [base.slide_ids[index] for index in indices]
        self.sample_ids = [base.sample_ids[index] for index in indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        return self.base[self.indices[index]]


def build_hospital_fold(
    official_splits: CamelyonSplits,
    validation_hospital: int,
    test_hospital: int,
) -> CamelyonSplits:
    """Repartition official WILDS data by hospital, keeping validation/test hospitals disjoint."""
    if validation_hospital == test_hospital:
        raise ValueError("Validation and test hospitals must be different.")
    union = _HospitalUnion(
        (official_splits.train, official_splits.validation, official_splits.test)
    )
    hospitals = sorted(set(union.hospital_ids))
    for hospital_id in (validation_hospital, test_hospital):
        if hospital_id not in hospitals:
            raise ValueError(
                f"Requested hospital {hospital_id} is absent; available hospitals are {hospitals}."
            )
    training_hospitals = [value for value in hospitals if value not in (validation_hospital, test_hospital)]
    if len(training_hospitals) < 2:
        raise ValueError("Hospital-fold training requires at least two training hospitals.")

    indices_by_hospital = {
        hospital_id: [
            index for index, value in enumerate(union.hospital_ids) if value == hospital_id
        ]
        for hospital_id in hospitals
    }
    train_indices = [
        index for hospital_id in training_hospitals for index in indices_by_hospital[hospital_id]
    ]
    return CamelyonSplits(
        train=_HospitalSelection(union, train_indices),  # type: ignore[arg-type]
        validation=_HospitalSelection(union, indices_by_hospital[validation_hospital]),  # type: ignore[arg-type]
        test=_HospitalSelection(union, indices_by_hospital[test_hospital]),  # type: ignore[arg-type]
    )


def stain_style_jitter(image: torch.Tensor, strength: float = 0.15) -> torch.Tensor:
    """Apply bounded per-channel optical-density jitter as a stain-style augmentation."""
    if not 0 <= strength <= 0.5:
        raise ValueError("Stain-style jitter strength must be between zero and 0.5.")
    optical_density = -torch.log(image.clamp_min(1 / 255))
    channel_scale = torch.empty((3, 1, 1), device=image.device).uniform_(
        1 - strength, 1 + strength
    )
    channel_shift = torch.empty((3, 1, 1), device=image.device).uniform_(
        -strength, strength
    )
    return torch.exp(-(optical_density * channel_scale + channel_shift)).clamp(0, 1)


def _spatial_view(image: torch.Tensor, view: SpatialView) -> torch.Tensor:
    if view == "full":
        return image
    start = (image.shape[-1] - 32) // 2
    end = start + 32
    if view == "center":
        masked = torch.zeros_like(image)
        masked[:, start:end, start:end] = image[:, start:end, start:end]
        return masked
    if view == "context":
        masked = image.clone()
        masked[:, start:end, start:end] = 0
        return masked
    raise ValueError(f"Unknown spatial view: {view}")


class _AugmentedViews(Dataset[tuple[torch.Tensor, int, int]]):
    def __init__(
        self,
        base: HospitalImageDataset | _HospitalSelection,
        spatial_view: SpatialView = "full",
        augment: bool = False,
        stain_style: bool = False,
    ) -> None:
        self.base = base
        self.spatial_view = spatial_view
        self.augment = augment
        self.stain_style = stain_style

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        image, label, hospital_id = self.base[index]
        image = _spatial_view(image, self.spatial_view)
        if self.augment:
            image = augment_image(image)
        if self.stain_style:
            image = stain_style_jitter(image)
        return image, label, hospital_id


class _StainPairDataset(Dataset[tuple[torch.Tensor, torch.Tensor, int, int]]):
    def __init__(self, base: SimCLRPairDataset) -> None:
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        first, second, label, hospital_id = self.base[index]
        return (
            stain_style_jitter(first),
            stain_style_jitter(second),
            label,
            hospital_id,
        )


def _pretrain_stain_style(
    model: SimCLRModel,
    dataset: HospitalImageDataset | _HospitalSelection,
    config: ExperimentConfig,
    device: torch.device,
) -> None:
    pairs = _StainPairDataset(
        SimCLRPairDataset(dataset, "cross-hospital", seed=config.seed)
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
            raise ValueError("Stain-style SimCLR requires at least two images per batch.")
        print(f"  stain-style pretrain epoch {epoch + 1}/{config.pretrain_epochs}: loss={np.mean(losses):.4f}")


def _train_classifier_control(
    name: str,
    splits: CamelyonSplits,
    config: ExperimentConfig,
    pretrained_encoder: nn.Module,
    fine_tune_mode: FineTuneMode,
    spatial_view: SpatialView = "full",
    stain_style: bool = False,
) -> dict[str, Any]:
    _seed_everything(config.seed)
    device = _resolve_device(config.device)
    model = BinaryClassifier(deepcopy(pretrained_encoder)).to(device)
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(fine_tune_mode == "full")
    if fine_tune_mode == "layer4":
        for parameter in model.encoder.layer4.parameters():
            parameter.requires_grad_(True)
    elif fine_tune_mode not in ("full", "frozen"):
        raise ValueError(f"Unknown fine-tuning mode: {fine_tune_mode}")

    train_data = _AugmentedViews(
        splits.train,
        spatial_view=spatial_view,
        augment=True,
        stain_style=stain_style,
    )
    loader = _loader(
        train_data,
        config.batch_size,
        config.num_workers,
        shuffle=True,
        seed=config.seed,
        device=device,
    )
    trainable_encoder = [
        parameter for parameter in model.encoder.parameters() if parameter.requires_grad
    ]
    parameter_groups: list[dict[str, Any]] = [
        {"params": model.head.parameters(), "lr": config.learning_rate}
    ]
    if trainable_encoder:
        parameter_groups.append(
            {
                "params": trainable_encoder,
                "lr": config.learning_rate * (0.1 if fine_tune_mode == "layer4" else 1.0),
            }
        )
    optimizer = torch.optim.AdamW(parameter_groups, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    for epoch in range(config.classifier_epochs):
        model.train()
        if fine_tune_mode == "frozen":
            model.encoder.eval()
        elif fine_tune_mode == "layer4":
            model.encoder.eval()
            model.encoder.layer4.train()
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
            raise ValueError(f"No classifier updates were performed for {name}.")
        print(
            f"  {name} classifier epoch {epoch + 1}/{config.classifier_epochs}: "
            f"loss={np.mean(losses):.4f}"
        )

    classifier_path = config.output_dir / f"{name}-classifier.pt"
    torch.save(
        {
            "variant": name,
            "state_dict": model.state_dict(),
            "seed": config.seed,
            "fine_tune_mode": fine_tune_mode,
            "spatial_view": spatial_view,
            "stain_style": stain_style,
        },
        classifier_path,
    )
    result: dict[str, Any] = {
        "variant": name,
        "pretraining_variant": "cross-hospital",
        "projection_mode": "none",
        "training_diagnostics": {
            "downstream_training_mode": fine_tune_mode,
            "spatial_view": spatial_view,
            "stain_style_augmentation": stain_style,
        },
    }
    for split_name, split in (("validation", splits.validation), ("test", splits.test)):
        evaluation_data = _AugmentedViews(split, spatial_view=spatial_view)
        eval_loader = _loader(
            evaluation_data,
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
            for images, batch_labels, batch_hospitals in eval_loader:
                logits = model(images.to(device, non_blocking=True))
                probabilities.extend(torch.sigmoid(logits).cpu().tolist())
                labels.extend(batch_labels.tolist())
                hospitals.extend(batch_hospitals.tolist())
        metrics = binary_classification_metrics(labels, probabilities)
        prediction_file = f"{name}-{split_name}-predictions.npz"
        np.savez_compressed(
            config.output_dir / prediction_file,
            sample_ids=np.asarray(split.sample_ids, dtype=np.int64),
            hospital_ids=np.asarray(hospitals, dtype=np.int64),
            slide_ids=np.asarray(split.slide_ids, dtype=np.int64),
            labels=np.asarray(labels, dtype=np.int8),
            probabilities=np.asarray(probabilities, dtype=np.float32),
        )
        result[split_name] = {**metrics, "predictions_file": prediction_file}
    return result


def _run_cross_hospital_controls(
    splits: CamelyonSplits,
    config: ExperimentConfig,
    output_dir: Path,
) -> dict[str, Any]:
    checkpoint_path = output_dir / "cross-hospital-simclr.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("variant") != "cross-hospital" or checkpoint.get("seed") != config.seed:
        raise ValueError("Cross-hospital checkpoint does not match the selected seed.")
    simclr = SimCLRModel()
    simclr.load_state_dict(checkpoint["state_dict"], strict=True)
    encoder = simclr.encoder
    device = _resolve_device(config.device)
    encoder = encoder.to(device)

    controls = {
        "cross-hospital-layer4": ("layer4", "full", False),
        "cross-hospital-stain-classifier": ("full", "full", True),
        "cross-hospital-center-only": ("full", "center", False),
        "cross-hospital-context-only": ("full", "context", False),
    }
    experiments: dict[str, Any] = {}
    for name, (fine_tune_mode, spatial_view, stain_style) in controls.items():
        experiments[name] = _train_classifier_control(
            name,
            splits,
            config,
            encoder,
            fine_tune_mode,  # type: ignore[arg-type]
            spatial_view,  # type: ignore[arg-type]
            stain_style,
        )

    stain_model = SimCLRModel().to(device)
    _seed_everything(config.seed)
    _pretrain_stain_style(stain_model, splits.train, config, device)
    stain_checkpoint = output_dir / "cross-hospital-stain-simclr.pt"
    torch.save(
        {
            "variant": "cross-hospital-stain",
            "state_dict": stain_model.state_dict(),
            "seed": config.seed,
        },
        stain_checkpoint,
    )
    experiments["cross-hospital-stain"] = _train_classifier_control(
        "cross-hospital-stain",
        splits,
        config,
        stain_model.encoder,
        "full",
        stain_style=True,
    )
    results_path = output_dir / "results.json"
    results = json.loads(results_path.read_text())
    results["experiments"].update(experiments)
    results_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    del simclr, stain_model
    return experiments


def run_generalization_fold(
    data_dir: Path,
    run_dir: Path,
    validation_hospital: int,
    test_hospital: int,
    seed: int,
    variants: tuple[str, ...] = ("baseline", "cross-hospital"),
    download: bool = False,
) -> dict[str, Any]:
    """Run a new hospital-held-out fold and cross-hospital robustness controls."""
    allowed_variants = {"baseline", "simclr", "cross-hospital"}
    if not variants or len(set(variants)) != len(variants):
        raise ValueError("Select one or more distinct variants.")
    unknown = set(variants) - allowed_variants
    if unknown:
        raise ValueError(f"Unsupported generalization variants: {sorted(unknown)}")
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing run: {run_dir}")
    official_splits = load_camelyon17(data_dir, download=download)
    splits = build_hospital_fold(official_splits, validation_hospital, test_hospital)
    training_hospitals = sorted(set(splits.train.hospital_ids))
    run_dir.mkdir(parents=True)
    metadata = {
        "seed": seed,
        "training_hospitals": training_hospitals,
        "validation_hospital": validation_hospital,
        "test_hospital": test_hospital,
        "split_counts": {
            "train": len(splits.train),
            "validation": len(splits.validation),
            "test": len(splits.test),
        },
    }
    (run_dir / "fold_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )

    for variant in variants:
        output_dir = run_dir / variant
        config = ExperimentConfig(
            data_dir=data_dir,
            output_dir=output_dir,
            variants=(variant,),
            seed=seed,
            device="cuda",
            download=download,
        )
        run_experiment(splits, config)
        if variant == "cross-hospital":
            _run_cross_hospital_controls(splits, config, output_dir)

    aggregate = aggregate_results(run_dir, variants)
    return {"aggregated_results": aggregate, **metadata}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run cross-hospital generalization folds and targeted robustness ablations."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--validation-hospital", type=int, required=True)
    parser.add_argument("--test-hospital", type=int, required=True)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=("baseline", "simclr", "cross-hospital"),
        default=["baseline", "cross-hospital"],
    )
    args = parser.parse_args()
    outputs = run_generalization_fold(
        args.data_dir,
        args.run_dir,
        args.validation_hospital,
        args.test_hospital,
        args.seed,
        tuple(args.variants),
    )
    for name, value in outputs.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
