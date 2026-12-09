from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import ClassVar
from xml.etree import ElementTree

import pytest
import torch
from torch.utils.data import Dataset

from context_swap import seam_sensitivity
from context_swap.data import (
    CamelyonSplits,
    HospitalImageDataset,
    swap_context,
    swap_context_dose,
    swap_context_feathered,
)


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
        self.labels = labels
        self.images = [
            torch.full(
                (3, 96, 96),
                0.1 + 0.7 * label + 0.01 * hospital + 0.001 * index,
            )
            for index, (hospital, label) in enumerate(zip(hospitals, labels))
        ]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, torch.Tensor]:
        return self.images[index], self.labels[index], self.metadata_array[index]


def _splits() -> CamelyonSplits:
    return CamelyonSplits(
        train=HospitalImageDataset(
            _FakeSubset([0, 0, 3, 3], [0, 1, 0, 1], slides=[1, 1, 2, 2])
        ),
        validation=HospitalImageDataset(
            _FakeSubset([1, 1, 1, 1], [0, 1, 0, 1], slides=[10, 10, 11, 11])
        ),
        test=HospitalImageDataset(_FakeSubset([2, 2], [0, 1], slides=[20, 20])),
    )


def test_feathered_swap_preserves_center_and_blends_only_a_bounded_ring() -> None:
    source = torch.full((3, 96, 96), 0.2)
    donor = torch.full((3, 96, 96), 0.8)
    start = 32
    end = start + 32

    feathered = swap_context_feathered(source, donor, 4)

    assert torch.equal(feathered[:, start:end, start:end], source[:, start:end, start:end])
    assert torch.all((feathered >= 0) & (feathered <= 1))
    assert 0.2 < feathered[0, start - 1, start] < 0.8
    assert 0.2 < feathered[0, start - 4, start] < 0.8
    assert torch.equal(feathered[:, start - 5, start], donor[:, start - 5, start])


def test_hard_swap_remains_the_existing_exact_context_replacement() -> None:
    source = torch.rand((3, 96, 96))
    donor = torch.rand_like(source)

    hard_swap = swap_context(source, donor)
    assert torch.equal(hard_swap[:, 32:64, 32:64], source[:, 32:64, 32:64])
    assert torch.equal(hard_swap[:, :32], donor[:, :32])
    assert torch.equal(swap_context_dose(source, donor, 1), hard_swap)


@pytest.mark.parametrize(
    ("width", "error"),
    [(0, ValueError), (-1, ValueError), (33, ValueError), (True, TypeError)],
)
def test_feathered_swap_rejects_invalid_widths(width: int, error: type[Exception]) -> None:
    image = torch.zeros((3, 96, 96))

    with pytest.raises(error, match="Feather width"):
        swap_context_feathered(image, image, width)


def test_paired_input_selection_is_seeded_and_uses_each_training_hospital() -> None:
    splits = _splits()

    first = seam_sensitivity._select_paired_inputs(
        splits.validation, splits.train, sample_count=3, seed=42
    )
    second = seam_sensitivity._select_paired_inputs(
        splits.validation, splits.train, sample_count=3, seed=42
    )

    assert first == second
    assert len(first) == 6
    assert {pair.donor_hospital for pair in first} == {0, 3}
    assert {pair.source_index for pair in first} <= {0, 1, 2, 3}


def test_seam_analysis_writes_aligned_paired_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected_models = seam_sensitivity.SUPPORTED_MODELS
    assert seam_sensitivity._select_models(None) == seam_sensitivity.MODELS
    splits = _splits()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    monkeypatch.setattr(
        seam_sensitivity,
        "_load_splits",
        lambda *_args, **_kwargs: (splits, {"split_type": "official"}),
    )

    def find_checkpoint(directory: Path, variant: str) -> tuple[Path, dict[str, object]]:
        return directory / f"{variant}.pt", {"variant": variant, "seed": 42}

    def model_outputs(
        _model: torch.nn.Module,
        images: torch.Tensor,
        _device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return images.mean(dim=(2, 3)), images.mean(dim=(1, 2, 3))

    monkeypatch.setattr(seam_sensitivity, "_find_checkpoint", find_checkpoint)
    monkeypatch.setattr(
        seam_sensitivity,
        "_load_checkpoint_model",
        lambda _checkpoint, _device: torch.nn.Identity(),
    )
    monkeypatch.setattr(seam_sensitivity, "_model_outputs", model_outputs)
    output_dir = tmp_path / "seam-analysis"

    metadata = seam_sensitivity.run_seam_sensitivity(
        tmp_path,
        run_dir,
        output_dir,
        sample_count=4,
        batch_size=2,
        device_name="cpu",
        bootstrap_replicates=10,
        seed=42,
        models=selected_models,
    )

    with (output_dir / "predictions.csv").open(newline="") as file:
        predictions = list(csv.DictReader(file))
    with (output_dir / "seam_metrics.csv").open(newline="") as file:
        metrics = list(csv.DictReader(file))
    with (output_dir / "seam_paired_changes.csv").open(newline="") as file:
        changes = list(csv.DictReader(file))
    saved_metadata = json.loads((output_dir / "run_metadata.json").read_text())

    assert len(predictions) == 4 * 2 * len(selected_models) * len(
        seam_sensitivity.CONDITIONS
    )
    assert len(metrics) == len(selected_models) * len(seam_sensitivity.CONDITIONS) * 4
    assert len(changes) == len(selected_models) * 5 * 4
    assert {row["model"] for row in predictions} == set(selected_models)
    assert metadata["training_performed"] is False
    assert metadata["test_split_used"] is False
    assert metadata["models"] == list(selected_models)
    assert metadata["non_factorial_models"] == ["cross-hospital-balanced"]
    assert saved_metadata["analysis_seed"] == 42
    assert set(saved_metadata["outputs"].values()) == {
        "predictions.csv",
        "seam_metrics.csv",
        "seam_paired_changes.csv",
        "seam_sensitivity.svg",
    }
    assert (output_dir / "seam_sensitivity.svg").is_file()
    ElementTree.parse(output_dir / "seam_sensitivity.svg")
    assert {row["split"] for row in predictions} == {"validation"}
    assert len(
        {
            (
                row["model"],
                row["condition"],
                row["sample_id"],
                row["donor_hospital"],
                row["donor_sample_id"],
            )
            for row in predictions
        }
    ) == len(predictions)

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        seam_sensitivity.run_seam_sensitivity(
            tmp_path, run_dir, output_dir, device_name="cpu"
        )


def test_seam_analysis_rejects_misaligned_model_training_seeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    monkeypatch.setattr(
        seam_sensitivity,
        "_find_checkpoint",
        lambda directory, variant: (
            directory / f"{variant}.pt",
            {"variant": variant, "seed": 42 if variant == "simclr-frozen" else 43},
        ),
    )

    with pytest.raises(ValueError, match="different training seeds"):
        seam_sensitivity.run_seam_sensitivity(
            tmp_path, run_dir, tmp_path / "output", device_name="cpu"
        )
