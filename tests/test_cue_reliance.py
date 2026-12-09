from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest
import torch

from context_swap import cue_reliance
from context_swap.data import CENTER_SIZE


class _FakeImageDataset:
    def __init__(
        self,
        hospitals: list[int],
        labels: list[int],
        slides: list[int],
        images: list[torch.Tensor] | None = None,
    ) -> None:
        self.hospital_ids = hospitals
        self.sample_ids = list(range(len(hospitals)))
        self.slide_ids = slides
        self.labels = labels
        self.images = images or [
            torch.full((3, 96, 96), 0.1 + 0.7 * label + 0.01 * index)
            for index, label in enumerate(labels)
        ]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        return self.images[index], self.labels[index], self.hospital_ids[index]


class _TestSplitMustNotBeAccessed:
    @property
    def test(self) -> object:
        raise AssertionError("The test split must not be accessed.")


def _official_splits() -> SimpleNamespace:
    train = _FakeImageDataset([0, 3, 4], [0, 1, 0], [1, 2, 3])
    validation = _FakeImageDataset(
        [1, 1, 1, 1],
        [0, 1, 0, 1],
        [10, 10, 11, 11],
    )
    return SimpleNamespace(
        train=train,
        validation=validation,
        test=_TestSplitMustNotBeAccessed(),
    )


def test_cue_views_preserve_visible_regions_and_fill_with_visible_means() -> None:
    image = torch.rand((3, 96, 96))
    original = image.clone()
    views = cue_reliance._cue_views(image)
    start = (96 - CENTER_SIZE) // 2
    end = start + CENTER_SIZE
    center_mask = torch.zeros((96, 96), dtype=torch.bool)
    center_mask[start:end, start:end] = True

    assert torch.equal(views["center_only"][:, center_mask], image[:, center_mask])
    assert torch.equal(views["context_only"][:, ~center_mask], image[:, ~center_mask])
    assert torch.allclose(
        views["center_only"][:, ~center_mask],
        image[:, center_mask].mean(dim=1)[:, None].expand(-1, int((~center_mask).sum())),
    )
    assert torch.allclose(
        views["context_only"][:, center_mask],
        image[:, ~center_mask].mean(dim=1)[:, None].expand(-1, int(center_mask.sum())),
    )
    assert torch.equal(image, original)


def test_validation_sampling_is_reproducible_without_replacement() -> None:
    first = cue_reliance._select_validation_indices(10, 5, 42)
    second = cue_reliance._select_validation_indices(10, 5, 42)

    assert first == second
    assert len(set(first)) == 5
    assert cue_reliance._select_validation_indices(4, 0, 42) == [0, 1, 2, 3]


def test_cue_analysis_writes_paired_validation_artifacts_without_test_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected_models = cue_reliance.SUPPORTED_MODELS
    assert cue_reliance._select_models(None) == cue_reliance.MODELS
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    splits = _official_splits()
    monkeypatch.setattr(cue_reliance, "load_camelyon17", lambda *_args, **_kwargs: splits)

    def find_checkpoint(directory: Path, model: str) -> tuple[Path, dict[str, object]]:
        return directory / f"{model}.pt", {"variant": model, "seed": 42}

    def model_outputs(
        _model: torch.nn.Module,
        images: torch.Tensor,
        _device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        probabilities = torch.sigmoid((images.mean(dim=(1, 2, 3)) - 0.5) * 8)
        return images.mean(dim=(2, 3)), probabilities

    monkeypatch.setattr(cue_reliance, "_find_checkpoint", find_checkpoint)
    monkeypatch.setattr(
        cue_reliance, "_load_checkpoint_model", lambda _checkpoint, _device: torch.nn.Identity()
    )
    monkeypatch.setattr(cue_reliance, "_model_outputs", model_outputs)
    monkeypatch.setattr(cue_reliance, "_resolve_device", lambda _device_name: torch.device("cpu"))
    output_dir = tmp_path / "cue-analysis"

    metadata = cue_reliance.run_cue_reliance(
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
    with (output_dir / "cue_metrics.csv").open(newline="") as file:
        metrics = list(csv.DictReader(file))
    with (output_dir / "cue_paired_changes.csv").open(newline="") as file:
        changes = list(csv.DictReader(file))
    saved_metadata = json.loads((output_dir / "run_metadata.json").read_text())

    assert len(predictions) == 4 * len(selected_models) * len(cue_reliance.CONDITIONS)
    assert len(metrics) == len(selected_models) * len(cue_reliance.CONDITIONS) * 4
    assert len(changes) == len(selected_models) * 2 * 4
    assert {row["model"] for row in predictions} == set(selected_models)
    assert {row["split"] for row in predictions} == {"validation"}
    assert {row["condition"] for row in predictions} == set(cue_reliance.CONDITIONS)
    assert len({(row["model"], row["condition"], row["sample_id"]) for row in predictions}) == len(
        predictions
    )
    assert metadata["training_performed"] is False
    assert metadata["test_split_used"] is False
    assert metadata["models"] == list(selected_models)
    assert metadata["non_factorial_models"] == ["cross-hospital-balanced"]
    assert saved_metadata["analysis_seed"] == 42
    assert (output_dir / "error_transitions.csv").is_file()
    assert (output_dir / "slide_error_transitions.csv").is_file()
    ElementTree.parse(output_dir / "cue_reliance.svg")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        cue_reliance.run_cue_reliance(tmp_path, run_dir, output_dir, device_name="cpu")


def test_cue_analysis_rejects_non_official_validation_split(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    splits = _official_splits()
    splits.validation.hospital_ids = [4, 4, 4, 4]
    monkeypatch.setattr(cue_reliance, "load_camelyon17", lambda *_args, **_kwargs: splits)
    monkeypatch.setattr(
        cue_reliance,
        "_find_checkpoint",
        lambda directory, model: (
            directory / f"{model}.pt",
            {"variant": model, "seed": 42},
        ),
    )

    with pytest.raises(ValueError, match="requires the official split"):
        cue_reliance.run_cue_reliance(tmp_path, run_dir, tmp_path / "output", device_name="cpu")


def test_error_transition_definitions_cover_correction_and_regression() -> None:
    assert cue_reliance._error_transition(1, 0) == "corrected"
    assert cue_reliance._error_transition(0, 1) == "newly_incorrect"
    assert cue_reliance._error_transition(0, 0) == "unchanged_correct"
    assert cue_reliance._error_transition(1, 1) == "unchanged_incorrect"
