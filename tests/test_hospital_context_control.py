from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import ClassVar

import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from context_swap import hospital_context_control
from context_swap.data import CamelyonSplits, HospitalImageDataset
from context_swap.mechanism import PAIR_FIELDS


class _FakeSubset(Dataset):
    metadata_fields: ClassVar[list[str]] = ["hospital", "slide"]

    def __init__(
        self,
        hospitals: list[int],
        labels: list[int],
        slides: list[int] | None = None,
    ) -> None:
        slide_ids = slides if slides is not None else list(range(len(hospitals)))
        self.metadata_array = torch.tensor(
            [[hospital, slide_ids[index]] for index, hospital in enumerate(hospitals)]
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
    def __init__(self) -> None:
        super().__init__()
        self.encoder = _TinyEncoder()
        self.register_buffer("hospital_direction", None)
        self.head = nn.Linear(3, 1)
        with torch.no_grad():
            self.head.weight.copy_(torch.tensor([[0.5, -0.25, 0.3]]))
            self.head.bias.fill_(0.1)


def _fake_model_outputs(
    model: _TinyClassifier,
    images: torch.Tensor,
    _device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    features = model.encoder(images)
    return features, torch.sigmoid(model.head(features).squeeze(1))


def _write_mechanism_inputs(
    tmp_path: Path,
    splits: CamelyonSplits,
) -> tuple[Path, Path, Path]:
    run_dir = tmp_path / "run"
    train_dir = run_dir / "training"
    train_dir.mkdir(parents=True)
    torch.save({"placeholder": torch.tensor(1)}, train_dir / "unused.pt")
    pair_paths: list[Path] = []
    for variant in ("simclr-frozen", "cross-hospital-frozen"):
        checkpoint_dir = run_dir / variant
        checkpoint_dir.mkdir()
        torch.save(
            {"variant": variant, "seed": 42, "state_dict": _TinyClassifier().state_dict()},
            checkpoint_dir / f"{variant}-classifier.pt",
        )
        output_dir = tmp_path / f"mechanism-{variant}"
        output_dir.mkdir()
        (output_dir / "run_metadata.json").write_text(
            json.dumps(
                {
                    "variant": variant,
                    "split": "validation",
                    "analysis_seed": 42,
                    "training_seed": 42,
                }
            )
        )
        path = output_dir / "mechanism_pairs.csv"
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=PAIR_FIELDS)
            writer.writeheader()
            for sample_index, (image, label, _) in enumerate(splits.validation.subset):
                original_probability = float(
                    _fake_model_outputs(_TinyClassifier(), image.unsqueeze(0), torch.device("cpu"))[
                        1
                    ][0].detach()
                )
                for donor_hospital in (0, 3):
                    writer.writerow(
                        {
                            "variant": variant,
                            "training_seed": 42,
                            "analysis_seed": 42,
                            "sample_id": sample_index,
                            "slide_id": splits.validation.slide_ids[sample_index],
                            "source_hospital": splits.validation.hospital_ids[sample_index],
                            "label": label,
                            "donor_hospital": donor_hospital,
                            "donor_sample_id": donor_hospital * 10 + sample_index,
                            "original_probability": original_probability,
                            "swapped_probability": original_probability,
                            "absolute_probability_change": 0.0,
                            "feature_displacement_l2": 0.0,
                            "feature_cosine_distance": 0.0,
                            "hospital_direction_alignment": 0.0,
                            "random_direction_alignment": 0.0,
                        }
                    )
        pair_paths.append(path)
    return run_dir, pair_paths[0], pair_paths[1]


def test_hospital_context_control_adds_validation_donors_and_origin_interaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    splits = CamelyonSplits(
        train=HospitalImageDataset(_FakeSubset([0, 0, 3, 3], [0, 1, 0, 1])),
        validation=HospitalImageDataset(_FakeSubset([1, 1, 1, 1], [0, 1, 0, 1])),
        test=HospitalImageDataset(_FakeSubset([2, 2], [0, 1])),
    )
    run_dir, simclr_pairs, cross_pairs = _write_mechanism_inputs(tmp_path, splits)
    monkeypatch.setattr(
        hospital_context_control,
        "_load_splits",
        lambda *_args, **_kwargs: (splits, {"split_type": "official"}),
    )
    monkeypatch.setattr(
        hospital_context_control,
        "_load_checkpoint_model",
        lambda *_args, **_kwargs: _TinyClassifier(),
    )
    monkeypatch.setattr(hospital_context_control, "_model_outputs", _fake_model_outputs)
    output_dir = tmp_path / "control"

    metadata = hospital_context_control.run_hospital_context_control(
        tmp_path,
        run_dir,
        simclr_pairs,
        cross_pairs,
        output_dir,
        bootstrap_replicates=10,
        batch_size=2,
        device_name="cpu",
        seed=42,
    )

    with (output_dir / "same_hospital_pairs.csv").open(newline="") as file:
        control_rows = list(csv.DictReader(file))
    with (output_dir / "performance" / "paired_metric_changes.csv").open(newline="") as file:
        changes = list(csv.DictReader(file))
    with (output_dir / "run_metadata.json").open() as file:
        saved_metadata = json.load(file)

    assert len(control_rows) == 8
    assert {row["donor_hospital"] for row in control_rows} == {"1"}
    for row in control_rows:
        donor_index = int(row["donor_sample_id"])
        assert splits.validation.slide_ids[donor_index] != int(row["slide_id"])
    assert any(row["contrast"] == "pretraining_x_donor_origin_interaction" for row in changes)
    assert metadata["training_performed"] is False
    assert metadata["test_split_used"] is False
    assert saved_metadata["validation_hospital"] == 1

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        hospital_context_control.run_hospital_context_control(
            tmp_path, run_dir, simclr_pairs, cross_pairs, output_dir
        )


def test_hospital_context_control_rejects_sources_without_independent_donor_slides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    splits = CamelyonSplits(
        train=HospitalImageDataset(_FakeSubset([0, 0, 3, 3], [0, 1, 0, 1])),
        validation=HospitalImageDataset(_FakeSubset([1, 1], [0, 1], slides=[0, 0])),
        test=HospitalImageDataset(_FakeSubset([2, 2], [0, 1])),
    )
    run_dir, simclr_pairs, cross_pairs = _write_mechanism_inputs(tmp_path, splits)
    monkeypatch.setattr(
        hospital_context_control,
        "_load_splits",
        lambda *_args, **_kwargs: (splits, {"split_type": "official"}),
    )

    with pytest.raises(ValueError, match="at least two validation slides"):
        hospital_context_control.run_hospital_context_control(
            tmp_path,
            run_dir,
            simclr_pairs,
            cross_pairs,
            tmp_path / "control",
            bootstrap_replicates=5,
        )
