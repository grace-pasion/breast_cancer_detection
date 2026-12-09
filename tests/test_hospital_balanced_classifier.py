from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

import context_swap.models as model_module
import context_swap.train as train_module
from context_swap.config import ExperimentConfig
from context_swap.data import CamelyonSplits, HospitalImageDataset
from context_swap.models import load_binary_classifier_checkpoint
from context_swap.summarize import _read_predictions


class _FakeSubset(Dataset):
    metadata_fields: ClassVar[list[str]] = ["hospital", "slide"]

    def __init__(self, hospitals: list[int], labels: list[int]) -> None:
        self.metadata_array = torch.tensor(
            [[hospital, index] for index, hospital in enumerate(hospitals)]
        )
        self.labels = labels
        self.images = [torch.zeros((3, 96, 96)) for _ in labels]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, torch.Tensor]:
        return self.images[index], self.labels[index], self.metadata_array[index]


class _TinyEncoder(nn.Module):
    output_dim = 3

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return images.mean(dim=(2, 3))


class _TinySimCLR(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = _TinyEncoder()


def _prediction_data(dataset: HospitalImageDataset) -> dict[str, np.ndarray]:
    labels = np.asarray([dataset[index][1] for index in range(len(dataset))], dtype=np.int8)
    return {
        "sample_ids": np.asarray(dataset.sample_ids, dtype=np.int64),
        "hospital_ids": np.asarray(dataset.hospital_ids, dtype=np.int64),
        "slide_ids": np.asarray(dataset.slide_ids, dtype=np.int64),
        "labels": labels,
        "probabilities": np.full(len(dataset), 0.5, dtype=np.float32),
    }


def _write_source_run(
    source_dir: Path,
    splits: CamelyonSplits,
) -> bytes:
    experiments: dict[str, dict[str, dict[str, str]]] = {}
    for model_name in ("baseline", "cross-hospital"):
        model_dir = source_dir / model_name
        model_dir.mkdir(parents=True)
        experiments[model_name] = {}
        for split_name in ("validation", "test"):
            dataset = getattr(splits, split_name)
            prediction_path = model_dir / f"{model_name}-{split_name}-predictions.npz"
            np.savez_compressed(prediction_path, **_prediction_data(dataset))
            experiments[model_name][split_name] = {
                "predictions_file": prediction_path.relative_to(source_dir).as_posix()
            }

    results = {
        "dataset": "Camelyon17-WILDS",
        "seed": 42,
        "complete": True,
        "experiments": experiments,
        "configuration_by_variant": {
            "baseline": {"classifier_epochs": 20},
            "cross-hospital": {"classifier_epochs": 20},
        },
    }
    results_path = source_dir / "results.json"
    results_path.write_text(json.dumps(results), encoding="utf-8")
    return results_path.read_bytes()


def _splits() -> CamelyonSplits:
    return CamelyonSplits(
        train=HospitalImageDataset(_FakeSubset([0, 0, 3, 3, 4, 4], [0, 1, 0, 1, 0, 1])),
        validation=HospitalImageDataset(_FakeSubset([1, 1], [0, 1])),
        test=HospitalImageDataset(_FakeSubset([2, 2], [0, 1])),
    )


def test_hospital_balanced_sampler_equalizes_total_weight_and_is_reproducible() -> None:
    dataset = HospitalImageDataset(_FakeSubset([0] * 2 + [3] * 10 + [4] * 50, [0] * 62))

    sampler = train_module._hospital_balanced_sampler(dataset, seed=7)
    hospital_weight = {
        hospital_id: sum(
            float(weight)
            for weight, sample_hospital in zip(
                sampler.weights.tolist(), dataset.hospital_ids, strict=True
            )
            if sample_hospital == hospital_id
        )
        for hospital_id in (0, 3, 4)
    }
    first_draws = list(sampler)
    repeated_draws = list(train_module._hospital_balanced_sampler(dataset, seed=7))

    assert hospital_weight == pytest.approx({0: 1.0, 3: 1.0, 4: 1.0})
    assert first_draws == repeated_draws


def test_hospital_balanced_sampler_requires_multiple_hospitals() -> None:
    dataset = HospitalImageDataset(_FakeSubset([0, 0], [0, 1]))

    with pytest.raises(ValueError, match="at least two training hospitals"):
        train_module._hospital_balanced_sampler(dataset, seed=0)


def test_resume_hospital_balanced_classifier_adds_supplemental_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    splits = _splits()
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    original_results = _write_source_run(source_dir, splits)
    checkpoint_path = tmp_path / "cross-hospital-simclr.pt"
    torch.save(
        {
            "variant": "cross-hospital",
            "seed": 42,
            "state_dict": _TinySimCLR().state_dict(),
        },
        checkpoint_path,
    )
    config = ExperimentConfig(
        output_dir=tmp_path / "balanced-follow-up",
        variants=("cross-hospital",),
        classifier_epochs=1,
        batch_size=2,
        num_workers=0,
        device="cpu",
    )
    fit_options: list[bool] = []

    def capture_fit(*_args: object, hospital_balanced_sampling: bool) -> None:
        fit_options.append(hospital_balanced_sampling)

    monkeypatch.setattr(train_module, "SimCLRModel", _TinySimCLR)
    monkeypatch.setattr(model_module, "ResNet18", _TinyEncoder)
    monkeypatch.setattr(
        train_module,
        "_fit_classifier",
        capture_fit,
    )
    monkeypatch.setattr(
        train_module,
        "_predict",
        lambda _model, dataset, _config, _device: (
            {"auroc": 0.5, "auprc": 0.5, "brier_score": 0.25, "count": len(dataset)},
            _prediction_data(dataset),
        ),
    )
    monkeypatch.setattr(
        train_module,
        "_context_sensitivity",
        lambda *_args, **_kwargs: {
            "mean_absolute_probability_change": 0.0,
            "mean_feature_cosine_distance": 0.0,
            "center_count": 1,
            "contexts_per_center": 1,
        },
    )

    results = train_module.resume_hospital_balanced_classifier(
        splits,
        config,
        checkpoint_path,
        source_dir,
    )

    condition_dir = config.output_dir / "cross-hospital-balanced"
    assert fit_options == [True]
    assert set(results["experiments"]) == {
        "baseline",
        "cross-hospital",
        "cross-hospital-balanced",
    }
    assert results["experiments"]["cross-hospital-balanced"]["training_diagnostics"][
        "hospital_sample_counts"
    ] == {"0": 2, "3": 2, "4": 2}
    assert (condition_dir / "cross-hospital-balanced-classifier.pt").is_file()
    assert (condition_dir / "cross-hospital-balanced-validation-predictions.npz").is_file()
    assert (config.output_dir / "baseline").is_symlink()
    assert (config.output_dir / "cross-hospital").is_symlink()
    balanced_validation = _read_predictions(
        config.output_dir,
        results["experiments"]["cross-hospital-balanced"],
        "validation",
    )
    assert balanced_validation["sample_ids"].tolist() == splits.validation.sample_ids
    assert (source_dir / "results.json").read_bytes() == original_results
    with (config.output_dir / "results.json").open() as file:
        saved_results = json.load(file)
    assert saved_results["complete"] is True
    assert saved_results["supplemental_conditions"][0]["name"] == "cross-hospital-balanced"
    checkpoint = torch.load(
        condition_dir / "cross-hospital-balanced-classifier.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert load_binary_classifier_checkpoint(checkpoint)
