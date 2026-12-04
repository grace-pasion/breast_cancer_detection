from __future__ import annotations

import csv
from pathlib import Path
from typing import ClassVar
from xml.etree import ElementTree

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from context_swap.data import CamelyonSplits, HospitalImageDataset
from context_swap.projection_frontier import (
    _evaluate_feature_frontier,
    run_projection_frontier,
)
from context_swap.train import _project_features


class _FakeSubset(Dataset):
    metadata_fields: ClassVar[list[str]] = ["hospital", "slide"]

    def __init__(self, hospitals: list[int], labels: list[int]) -> None:
        self.metadata_array = torch.tensor(
            [[hospital, index // 2] for index, hospital in enumerate(hospitals)]
        )
        self.labels = labels
        self.images = []
        for hospital, label in zip(hospitals, labels, strict=True):
            image = torch.empty((3, 96, 96), dtype=torch.float32)
            image[0].fill_(0.2 + 0.15 * hospital + 0.4 * label)
            image[1].fill_(0.3 + 0.2 * label)
            image[2].fill_(0.4 + 0.1 * hospital)
            self.images.append(image)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, torch.Tensor]:
        return self.images[index], self.labels[index], self.metadata_array[index]


class _TinyEncoder(nn.Module):
    output_dim = 3

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return images.mean(dim=(-2, -1))


class _TinySimCLR(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = _TinyEncoder()
        self.projector = nn.Linear(3, 2)


def _feature_data() -> tuple[torch.Tensor, np.ndarray, list[int], torch.Tensor, np.ndarray]:
    generator = torch.Generator().manual_seed(7)
    hospitals = [0] * 12 + [3] * 12 + [4] * 12
    labels = np.tile(np.asarray([0, 1], dtype=np.int64), 18)
    hospital_offsets = torch.tensor(
        [[-2.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]]
    )
    train_hospital_indices = torch.tensor([0] * 12 + [1] * 12 + [2] * 12)
    train_label_values = torch.tensor(labels, dtype=torch.float32)
    training = (
        torch.randn(36, 3, generator=generator) * 0.15
        + hospital_offsets[train_hospital_indices]
        + torch.stack((torch.zeros(36), train_label_values * 1.5, torch.zeros(36)), dim=1)
    )
    validation_labels = np.tile(np.asarray([0, 1], dtype=np.int64), 8)
    validation = torch.randn(16, 3, generator=generator) * 0.15
    validation[:, 1] += torch.tensor(validation_labels, dtype=torch.float32) * 1.5
    return training, labels, hospitals, validation, validation_labels


def test_project_features_interpolates_between_identity_and_full_removal() -> None:
    features = torch.tensor([[2.0, 3.0], [-4.0, 5.0]])
    direction = torch.tensor([1.0, 0.0])

    assert torch.equal(_project_features(features, direction, 0), features)
    assert torch.equal(
        _project_features(features, direction, 0.5),
        torch.tensor([[1.0, 3.0], [-2.0, 5.0]]),
    )
    assert torch.equal(
        _project_features(features, direction, 1),
        torch.tensor([[0.0, 3.0], [0.0, 5.0]]),
    )


@pytest.mark.parametrize("strength", [-0.1, 1.1, float("nan")])
def test_project_features_rejects_invalid_strength(strength: float) -> None:
    with pytest.raises(ValueError, match="between zero and one"):
        _project_features(torch.ones(2, 2), torch.tensor([1.0, 0.0]), strength)


def test_frontier_reports_validation_grid_and_only_selected_test_strength() -> None:
    training, labels, hospitals, validation, validation_labels = _feature_data()
    test = validation.clone()
    test_labels = validation_labels.copy()

    rows = _evaluate_feature_frontier(
        variant="simclr",
        training_features=training,
        training_labels=labels,
        training_hospitals=hospitals,
        validation_features=validation,
        validation_labels=validation_labels,
        strengths=(0.0, 0.5, 1.0),
        seed=7,
        test_features=test,
        test_labels=test_labels,
        test_strength=0.5,
    )

    assert len(rows) == 6
    assert {row["direction"] for row in rows} == {"hospital", "random"}
    assert all(row["validation_auroc"] is not None for row in rows)
    assert all(
        (row["test_auroc"] is not None) == (row["strength"] == 0.5)
        for row in rows
    )
    no_projection_rows = [row for row in rows if row["strength"] == 0]
    assert no_projection_rows[0]["validation_auroc"] == no_projection_rows[1]["validation_auroc"]
    assert no_projection_rows[0]["hospital_probe_accuracy"] == no_projection_rows[1][
        "hospital_probe_accuracy"
    ]


def test_frontier_analysis_loads_frozen_encoder_and_writes_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import context_swap.projection_frontier as frontier

    training_hospitals = [hospital for hospital in (0, 3, 4) for _ in range(8)]
    training_labels = [index % 2 for index in range(len(training_hospitals))]
    heldout_labels = [index % 2 for index in range(12)]
    splits = CamelyonSplits(
        train=HospitalImageDataset(_FakeSubset(training_hospitals, training_labels)),
        validation=HospitalImageDataset(_FakeSubset([1] * 12, heldout_labels)),
        test=HospitalImageDataset(_FakeSubset([2] * 12, heldout_labels)),
    )
    monkeypatch.setattr(frontier, "SimCLRModel", _TinySimCLR)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    checkpoint_path = run_dir / "simclr-simclr.pt"
    torch.save(
        {
            "variant": "simclr",
            "state_dict": _TinySimCLR().state_dict(),
        },
        checkpoint_path,
    )
    output_dir = tmp_path / "frontier"

    rows = run_projection_frontier(
        splits,
        run_dir,
        output_dir,
        variants=("simclr",),
        strengths=(0.0, 1.0),
        sample_count=12,
        max_train_per_hospital=8,
        batch_size=6,
        num_workers=0,
        device="cpu",
        seed=7,
        test_strength=1.0,
    )

    assert len(rows) == 4
    with (output_dir / "projection_frontier.csv").open(newline="") as input_file:
        saved_rows = list(csv.DictReader(input_file))
    assert len(saved_rows) == 4
    assert all(row["test_auroc"] for row in saved_rows if row["strength"] == "1.0")
    assert all(not row["test_auroc"] for row in saved_rows if row["strength"] == "0.0")
    svg_root = ElementTree.parse(output_dir / "projection_frontier.svg").getroot()
    assert svg_root.tag.endswith("svg")
    metadata = (output_dir / "run_metadata.json").read_text()
    assert '"selection_split": "validation"' in metadata
    assert "no pretraining or fine-tuning" in metadata
