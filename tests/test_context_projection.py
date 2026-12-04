from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import ClassVar

import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from context_swap import context_projection
from context_swap.data import CamelyonSplits, HospitalImageDataset


class _FakeSubset(Dataset):
    metadata_fields: ClassVar[list[str]] = ["hospital", "slide"]

    def __init__(self, hospitals: list[int], labels: list[int], slide_offset: int) -> None:
        self.metadata_array = torch.tensor(
            [[hospital, slide_offset + index // 2] for index, hospital in enumerate(hospitals)]
        )
        self.labels = labels
        self.images = []
        for index, (hospital, label) in enumerate(zip(hospitals, labels, strict=True)):
            image = torch.empty((3, 96, 96), dtype=torch.float32)
            image[0].fill_(0.1 + 0.2 * hospital + 0.5 * label + 0.001 * index)
            image[1].fill_(0.2 + 0.3 * label)
            image[2].fill_(0.4 + 0.1 * hospital)
            self.images.append(image)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, torch.Tensor]:
        return self.images[index], self.labels[index], self.metadata_array[index]


class _TinyEncoder(nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return images.mean(dim=(-2, -1))


class _TinySimCLR(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = _TinyEncoder()
        self.projector = nn.Linear(3, 2)


def _splits() -> CamelyonSplits:
    train_hospitals = [hospital for hospital in (0, 3) for _ in range(8)]
    train_labels = [index % 2 for index in range(len(train_hospitals))]
    validation_labels = [index % 2 for index in range(8)]
    return CamelyonSplits(
        train=HospitalImageDataset(_FakeSubset(train_hospitals, train_labels, slide_offset=0)),
        validation=HospitalImageDataset(_FakeSubset([1] * 8, validation_labels, slide_offset=10)),
        test=HospitalImageDataset(_FakeSubset([2] * 4, [0, 1, 0, 1], slide_offset=20)),
    )


def test_context_projection_summaries_report_paired_context_and_interaction_effects() -> None:
    splits = _splits()
    rows: list[dict[str, object]] = []
    pairs = context_projection.seam_sensitivity._select_paired_inputs(
        splits.validation, splits.train, sample_count=4, seed=3
    )
    for variant in context_projection.VARIANTS:
        for direction in ("hospital", "random"):
            for strength in context_projection.STRENGTHS:
                for condition in context_projection.CONDITIONS:
                    for pair in pairs:
                        original = 0.25 + 0.1 * pair.source_index
                        delta = 0.0 if condition == "original" else 0.03 * (1 - strength)
                        rows.append(
                            {
                                "variant": variant,
                                "direction": direction,
                                "strength": strength,
                                "condition": condition,
                                "sample_id": splits.validation.sample_ids[pair.source_index],
                                "donor_hospital": pair.donor_hospital,
                                "donor_sample_id": splits.train.sample_ids[pair.donor_index],
                                "slide_id": splits.validation.slide_ids[pair.source_index],
                                "label": splits.validation[pair.source_index][1],
                                "probability": original + delta,
                                "abs_probability_change": delta,
                            }
                        )

    metrics, effects, interactions = context_projection._summarize_predictions(
        rows, bootstrap_replicates=20, seed=8
    )

    sensitivity_effect = next(
        row
        for row in effects
        if row["variant"] == "simclr"
        and row["direction"] == "hospital"
        and row["strength"] == 0.5
        and row["condition"] == "hard_swap"
        and row["metric"] == "mean_abs_probability_change"
    )
    sensitivity_interaction = next(
        row
        for row in interactions
        if row["variant"] == "simclr"
        and row["direction"] == "hospital"
        and row["strength"] == 0.5
        and row["condition"] == "hard_swap"
        and row["metric"] == "mean_abs_probability_change"
    )

    assert len(metrics) == 2 * 2 * 3 * 4 * len(context_projection.METRICS)
    assert sensitivity_effect["estimate"] == pytest.approx(0.015)
    assert sensitivity_interaction["estimate"] == pytest.approx(-0.015)
    assert sensitivity_interaction["valid_replicates"] == 20


def test_context_projection_run_reuses_pairs_and_never_uses_test_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    splits = _splits()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    output_dir = tmp_path / "context-projection"
    monkeypatch.setattr(context_projection, "SimCLRModel", _TinySimCLR)
    monkeypatch.setattr(
        context_projection.projection_frontier,
        "_find_checkpoint",
        lambda directory, variant: directory / f"{variant}-simclr.pt",
    )
    for variant in context_projection.VARIANTS:
        torch.save(
            {
                "variant": variant,
                "seed": 42,
                "state_dict": _TinySimCLR().state_dict(),
            },
            run_dir / f"{variant}-simclr.pt",
        )

    metadata = context_projection.run_context_projection_analysis(
        splits,
        run_dir,
        output_dir,
        sample_count=4,
        max_train_per_hospital=4,
        batch_size=4,
        num_workers=0,
        device_name="cpu",
        bootstrap_replicates=10,
        seed=42,
    )

    with (output_dir / "predictions.csv").open(newline="") as file:
        predictions = list(csv.DictReader(file))
    with (output_dir / "context_projection_interactions.csv").open(newline="") as file:
        interactions = list(csv.DictReader(file))
    saved_metadata = json.loads((output_dir / "run_metadata.json").read_text())

    expected_count = (
        len(context_projection.VARIANTS)
        * 2
        * len(context_projection.STRENGTHS)
        * len(context_projection.CONDITIONS)
        * 4
        * 2
    )
    assert len(predictions) == expected_count
    assert {row["split"] for row in predictions} == {"validation"}
    assert {row["training_seed"] for row in predictions} == {"42"}
    assert metadata["training_performed"] is False
    assert metadata["test_split_used"] is False
    assert saved_metadata["source_count"] == 4
    assert len(interactions) == 2 * 2 * 2 * 3 * len(context_projection.METRICS)
    assert all(
        row["condition"] != "original" and row["reference_strength"] == "0.0"
        for row in interactions
    )

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        context_projection.run_context_projection_analysis(
            splits, run_dir, output_dir, device_name="cpu"
        )
