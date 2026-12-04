from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from context_swap import mechanism
from context_swap.data import CamelyonSplits, HospitalImageDataset


class _FakeSubset(Dataset):
    metadata_fields: ClassVar[list[str]] = ["hospital", "slide"]

    def __init__(self, hospitals: list[int], labels: list[int]) -> None:
        self.metadata_array = torch.tensor(
            [[hospital, index] for index, hospital in enumerate(hospitals)]
        )
        self.images = []
        for index, hospital in enumerate(hospitals):
            image = torch.zeros((3, 96, 96))
            image[0] = hospital / 4
            image[1] = index / max(1, len(hospitals))
            self.images.append(image)
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, torch.Tensor]:
        return self.images[index], self.labels[index], self.metadata_array[index]


class _TinyEncoder(nn.Module):
    output_dim = 3

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return images.mean(dim=(2, 3))


class _TinyClassifier(nn.Module):
    def __init__(self, hospital_direction: torch.Tensor | None = None) -> None:
        super().__init__()
        self.encoder = _TinyEncoder()
        self.register_buffer("hospital_direction", hospital_direction)
        self.head = nn.Linear(3, 1)


def test_context_mechanism_writes_paired_validation_and_donor_hospital_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    splits = CamelyonSplits(
        train=HospitalImageDataset(_FakeSubset([0, 0, 3, 3], [0, 1, 0, 1])),
        validation=HospitalImageDataset(_FakeSubset([1, 1], [0, 1])),
        test=HospitalImageDataset(_FakeSubset([2, 2], [0, 1])),
    )
    run_dir = tmp_path / "run"
    variant = "cross-hospital-hospital-projected"
    checkpoint_dir = run_dir / variant
    checkpoint_dir.mkdir(parents=True)
    torch.save(
        {
            "variant": variant,
            "seed": 17,
            "state_dict": _TinyClassifier(torch.tensor([1.0, 0.0, 0.0])).state_dict(),
        },
        checkpoint_dir / f"{variant}-classifier.pt",
    )
    monkeypatch.setattr(mechanism, "load_camelyon17", lambda *_args, **_kwargs: splits)
    def load_tiny_checkpoint(checkpoint: dict[str, Any]) -> _TinyClassifier:
        state = checkpoint["state_dict"]
        model = _TinyClassifier(state.get("hospital_direction"))
        model.load_state_dict(state, strict=True)
        return model

    monkeypatch.setattr(
        mechanism,
        "load_binary_classifier_checkpoint",
        load_tiny_checkpoint,
    )
    output_dir = tmp_path / "mechanism"

    metadata = mechanism.run_context_mechanism(
        tmp_path,
        run_dir,
        output_dir,
        variant=variant,
        sample_count=2,
        batch_size=2,
        num_workers=0,
        device_name="cpu",
    )

    with (output_dir / "mechanism_pairs.csv").open(newline="") as file:
        pairs = list(csv.DictReader(file))
    with (output_dir / "mechanism_summary.csv").open(newline="") as file:
        summary = list(csv.DictReader(file))
    saved_metadata = json.loads((output_dir / "run_metadata.json").read_text())

    assert len(pairs) == 4
    assert {row["donor_hospital"] for row in pairs} == {"0", "3"}
    assert {row["sample_id"] for row in pairs} == {"0", "1"}
    for row in pairs:
        expected_change = float(row["swapped_probability"]) - float(row["original_probability"])
        assert float(row["signed_probability_change"]) == pytest.approx(expected_change)
        assert float(row["signed_logit_change"]) == pytest.approx(
            mechanism.signed_logit_change(
                float(row["original_probability"]), float(row["swapped_probability"])
            )
        )
    assert len(summary) == 2
    assert metadata["retraining"] is False
    assert metadata["training_seed"] == 17
    assert metadata["hospital_direction_training_samples"] == 2
    assert metadata["hospital_probe_holdout_samples"] == 2
    assert saved_metadata["split"] == "validation"

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        mechanism.run_context_mechanism(tmp_path, run_dir, output_dir)


def test_context_mechanism_requires_validation_and_training_hospitals_disjoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    splits = CamelyonSplits(
        train=HospitalImageDataset(_FakeSubset([0, 0, 3, 3], [0, 1, 0, 1])),
        validation=HospitalImageDataset(_FakeSubset([0, 0], [0, 1])),
        test=HospitalImageDataset(_FakeSubset([2, 2], [0, 1])),
    )
    run_dir = tmp_path / "run"
    checkpoint_dir = run_dir / "cross-hospital"
    checkpoint_dir.mkdir(parents=True)
    torch.save(
        {
            "variant": "cross-hospital",
            "seed": 17,
            "state_dict": _TinyClassifier().state_dict(),
        },
        checkpoint_dir / "cross-hospital-classifier.pt",
    )
    monkeypatch.setattr(mechanism, "load_camelyon17", lambda *_args, **_kwargs: splits)
    monkeypatch.setattr(mechanism, "BinaryClassifier", _TinyClassifier)

    with pytest.raises(ValueError, match="must be disjoint"):
        mechanism.run_context_mechanism(
            tmp_path,
            run_dir,
            tmp_path / "mechanism",
            variant="cross-hospital",
            sample_count=1,
            num_workers=0,
            device_name="cpu",
        )
