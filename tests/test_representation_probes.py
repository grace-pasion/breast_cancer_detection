from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from context_swap.data import HospitalImageDataset
from context_swap.models import (
    BinaryClassifier,
    IJEPAEncoder,
    ResNet18,
    load_binary_classifier_checkpoint,
)
from context_swap.representation_probes import (
    _extract_layer_features,
    _slide_held_out_split,
    run_representation_probes,
)


class _TrainingSubset(Dataset):
    metadata_fields: ClassVar[list[str]] = ["hospital", "slide"]

    def __init__(self) -> None:
        self.metadata_array = torch.tensor(
            [
                [hospital, slide]
                for hospital in (0, 3, 4)
                for slide in range(6)
                for _ in range(2)
            ]
        )
        self.labels = [patch % 2 for patch in range(12)] * 3
        self.images = [
            torch.full((3, 96, 96), index / 40, dtype=torch.float32)
            for index in range(len(self.labels))
        ]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, torch.Tensor]:
        return self.images[index], self.labels[index], self.metadata_array[index]


def _grouped_training_data() -> HospitalImageDataset:
    return HospitalImageDataset(_TrainingSubset())


def test_slide_held_out_split_keeps_each_hospital_and_label_in_both_partitions() -> None:
    hospitals = np.repeat(np.asarray([0, 3, 4]), 12)
    labels = np.tile(np.asarray([0, 1]), 18)
    slides = np.repeat(np.arange(18), 2)

    train, test = _slide_held_out_split(hospitals, labels, slides, seed=42)

    train_groups = {(int(hospitals[index]), int(slides[index])) for index in train}
    test_groups = {(int(hospitals[index]), int(slides[index])) for index in test}
    assert train_groups.isdisjoint(test_groups)
    assert set(hospitals[train]) == {0, 3, 4}
    assert set(hospitals[test]) == {0, 3, 4}
    assert set(labels[train]) == {0, 1}
    assert set(labels[test]) == {0, 1}


def test_slide_held_out_split_rejects_too_few_usable_slides() -> None:
    hospitals = np.asarray([0, 0, 3, 3])
    labels = np.asarray([0, 1, 0, 1])
    slides = np.asarray([1, 1, 2, 2])

    with pytest.raises(ValueError, match="Could not find a slide-held-out split"):
        _slide_held_out_split(hospitals, labels, slides, seed=42)


def test_layer_feature_extractor_captures_resnet_stages() -> None:
    subset = _grouped_training_data()
    loader = DataLoader(torch.utils.data.Subset(subset, [0, 1]), batch_size=2)
    classifier = BinaryClassifier(encoder=ResNet18())

    features, labels, hospitals = _extract_layer_features(
        classifier, loader, torch.device("cpu")
    )

    assert set(features) == {"stem", "layer1", "layer2", "layer3", "layer4", "encoder_output"}
    assert {
        name: value.shape[1]
        for name, value in features.items()
    } == {
        "stem": 64,
        "layer1": 64,
        "layer2": 128,
        "layer3": 256,
        "layer4": 512,
        "encoder_output": 512,
    }
    assert labels.tolist() == [0, 1]
    assert hospitals.tolist() == [0, 0]


def test_layer_feature_extractor_captures_ijepa_transformer_stages() -> None:
    subset = _grouped_training_data()
    loader = DataLoader(torch.utils.data.Subset(subset, [0, 1]), batch_size=2)
    encoder = IJEPAEncoder(embed_dim=48, depth=4, heads=3)
    classifier = BinaryClassifier(encoder=encoder)

    features, _, _ = _extract_layer_features(classifier, loader, torch.device("cpu"))

    assert set(features) == {
        "transformer_block_01",
        "transformer_block_02",
        "transformer_block_03",
        "transformer_block_04",
        "encoder_output",
    }
    assert all(value.shape == (2, 48) for value in features.values())


def test_ijepa_projection_checkpoint_loads_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def small_encoder() -> IJEPAEncoder:
        return IJEPAEncoder(embed_dim=48, depth=1, heads=3)

    original_encoder = small_encoder()
    checkpoint = {
        "variant": "ijepa-hospital-projected",
        "state_dict": BinaryClassifier(
            original_encoder,
            hospital_direction=torch.ones(original_encoder.output_dim),
        ).state_dict(),
    }
    monkeypatch.setattr("context_swap.models.IJEPAEncoder", small_encoder)

    classifier = load_binary_classifier_checkpoint(checkpoint)

    assert isinstance(classifier.encoder, IJEPAEncoder)
    assert classifier.encoder.output_dim == 48
    assert classifier.hospital_direction is not None


def test_run_representation_probes_writes_training_only_outputs(tmp_path: Path) -> None:
    training = _grouped_training_data()
    checkpoint_path = tmp_path / "baseline.pt"
    torch.save(
        {
            "variant": "baseline",
            "seed": 42,
            "state_dict": BinaryClassifier(encoder=ResNet18()).state_dict(),
        },
        checkpoint_path,
    )
    output_dir = tmp_path / "probes"

    metadata = run_representation_probes(
        training,
        [("baseline", checkpoint_path)],
        output_dir,
        max_samples_per_hospital=12,
        batch_size=6,
        seed=42,
        device="cpu",
    )

    assert metadata["analysis_split"] == "official training split only"
    assert metadata["validation_accessed"] is False
    assert metadata["test_accessed"] is False
    with (output_dir / "layer_probe_metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12
    assert {row["task"] for row in rows} == {"hospital", "tumor"}
    assert {row["layer"] for row in rows} == {
        "stem",
        "layer1",
        "layer2",
        "layer3",
        "layer4",
        "encoder_output",
    }

    with (output_dir / "sample_manifest.csv").open(newline="") as stream:
        manifest = list(csv.DictReader(stream))
    train_groups = {
        (row["hospital_id"], row["slide_id"])
        for row in manifest
        if row["probe_split"] == "train"
    }
    test_groups = {
        (row["hospital_id"], row["slide_id"])
        for row in manifest
        if row["probe_split"] == "test"
    }
    assert train_groups.isdisjoint(test_groups)
    saved_metadata = json.loads((output_dir / "run_metadata.json").read_text())
    assert saved_metadata["test_accessed"] is False
