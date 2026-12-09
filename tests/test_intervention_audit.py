from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from xml.etree import ElementTree

import pytest
import torch
from torch.utils.data import Dataset

from context_swap import intervention_audit
from context_swap.data import HospitalImageDataset


class _FakeSubset(Dataset):
    metadata_fields: ClassVar[list[str]] = ["hospital", "slide"]

    def __init__(
        self,
        hospitals: list[int],
        labels: list[int],
        slides: list[int],
    ) -> None:
        self.metadata_array = torch.tensor(
            [[hospital, slides[index]] for index, hospital in enumerate(hospitals)]
        )
        self.labels = labels
        self.images = [
            torch.full((3, 96, 96), 0.1 + 0.7 * label + 0.01 * index)
            for index, label in enumerate(labels)
        ]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, torch.Tensor]:
        return self.images[index], self.labels[index], self.metadata_array[index]


class _FakeSplits:
    def __init__(self) -> None:
        self.train = HospitalImageDataset(
            _FakeSubset(
                [0, 0, 3, 3, 4, 4],
                [0, 1, 0, 1, 0, 1],
                [1, 1, 2, 2, 3, 3],
            )
        )
        self.validation = HospitalImageDataset(
            _FakeSubset(
                [1, 1, 1, 1],
                [0, 1, 0, 1],
                [10, 10, 11, 11],
            )
        )

    @property
    def test(self) -> object:
        raise AssertionError("The test split must not be accessed.")


def _splits() -> SimpleNamespace:
    return SimpleNamespace(
        train=HospitalImageDataset(
            _FakeSubset(
                [0, 0, 3, 3, 4, 4],
                [0, 1, 0, 1, 0, 1],
                [1, 1, 2, 2, 3, 3],
            )
        ),
        validation=HospitalImageDataset(
            _FakeSubset(
                [1, 1, 1, 1],
                [0, 1, 0, 1],
                [10, 10, 11, 11],
            )
        ),
        test=object(),
    )


def test_paired_input_selection_reuses_sources_and_samples_each_training_hospital() -> None:
    splits = _splits()
    first = intervention_audit._select_paired_inputs(
        splits.validation, splits.train, sample_count=3, seed=42
    )
    second = intervention_audit._select_paired_inputs(
        splits.validation, splits.train, sample_count=3, seed=42
    )

    assert first == second
    assert len(first) == 9
    assert {pair.donor_hospital for pair in first} == {0, 3, 4}
    assert len({pair.source_index for pair in first}) == 3


def test_intervention_audit_writes_paired_validation_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected_models = intervention_audit.SUPPORTED_MODELS
    assert intervention_audit._select_models(None) == intervention_audit.MODELS
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    splits = _FakeSplits()
    monkeypatch.setattr(intervention_audit, "load_camelyon17", lambda *_args, **_kwargs: splits)

    def find_checkpoint(directory: Path, variant: str) -> tuple[Path, dict[str, object]]:
        return directory / f"{variant}.pt", {"variant": variant, "seed": 42}

    def model_outputs(
        _model: torch.nn.Module,
        images: torch.Tensor,
        _device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        probabilities = torch.sigmoid((images.mean(dim=(1, 2, 3)) - 0.5) * 8)
        return images.mean(dim=(2, 3)), probabilities

    monkeypatch.setattr(intervention_audit, "_find_checkpoint", find_checkpoint)
    monkeypatch.setattr(
        intervention_audit,
        "_load_checkpoint_model",
        lambda _checkpoint, _device: torch.nn.Identity(),
    )
    monkeypatch.setattr(intervention_audit, "_model_outputs", model_outputs)
    monkeypatch.setattr(
        intervention_audit, "_resolve_device", lambda _device_name: torch.device("cpu")
    )
    output_dir = tmp_path / "intervention-audit"

    metadata = intervention_audit.run_intervention_audit(
        tmp_path,
        run_dir,
        output_dir,
        sample_count=4,
        batch_size=3,
        device_name="cpu",
        bootstrap_replicates=10,
        seed=42,
        models=selected_models,
    )

    with (output_dir / "predictions.csv").open(newline="") as file:
        predictions = list(csv.DictReader(file))
    with (output_dir / "audit_metrics.csv").open(newline="") as file:
        metrics = list(csv.DictReader(file))
    with (output_dir / "paired_changes.csv").open(newline="") as file:
        changes = list(csv.DictReader(file))
    saved_metadata = json.loads((output_dir / "run_metadata.json").read_text())

    expected_prediction_count = (
        4
        * len(selected_models)
        * len(intervention_audit.CONDITIONS)
        * 3
    )
    assert len(predictions) == expected_prediction_count
    assert len(metrics) == len(selected_models) * len(
        intervention_audit.CONDITIONS
    ) * 3 * len(intervention_audit.METRICS)
    assert len(changes) == len(selected_models) * 5 * 3 * len(
        intervention_audit.METRICS
    )
    assert {row["model"] for row in predictions} == set(selected_models)
    assert {row["split"] for row in predictions} == {"validation"}
    assert {row["condition"] for row in predictions} == set(intervention_audit.CONDITIONS)
    assert {int(row["donor_hospital"]) for row in predictions} == {0, 3, 4}
    assert metadata["training_performed"] is False
    assert metadata["test_split_used"] is False
    assert metadata["models"] == list(selected_models)
    assert metadata["non_factorial_models"] == ["cross-hospital-balanced"]
    assert saved_metadata["sample_count"] == 4
    assert saved_metadata["paired_source_donor_count"] == 12
    assert (output_dir / "intervention_audit.svg").is_file()
    ElementTree.parse(output_dir / "intervention_audit.svg")

    for model in selected_models:
        for condition in intervention_audit.CONDITIONS:
            for donor_hospital in (0, 3, 4):
                group = [
                    row
                    for row in predictions
                    if row["model"] == model
                    and row["condition"] == condition
                    and int(row["donor_hospital"]) == donor_hospital
                ]
                assert len(group) == 4
                assert len({row["sample_id"] for row in group}) == 4

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        intervention_audit.run_intervention_audit(
            tmp_path, run_dir, output_dir, device_name="cpu"
        )


def test_intervention_audit_rejects_misaligned_training_seeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    monkeypatch.setattr(
        intervention_audit,
        "_find_checkpoint",
        lambda directory, variant: (
            directory / f"{variant}.pt",
            {"variant": variant, "seed": 42 if variant == intervention_audit.MODELS[0] else 43},
        ),
    )

    with pytest.raises(ValueError, match="different training seeds"):
        intervention_audit.run_intervention_audit(
            tmp_path, run_dir, tmp_path / "output", device_name="cpu"
        )


def test_prediction_alignment_rejects_missing_intervention_row() -> None:
    rows = [
        {
            "model": model,
            "condition": condition,
            "sample_id": sample_id,
            "slide_id": sample_id // 2,
            "label": sample_id % 2,
            "donor_hospital": donor_hospital,
            "donor_sample_id": donor_hospital * 10 + sample_id,
        }
        for model in intervention_audit.MODELS
        for condition in intervention_audit.CONDITIONS
        for donor_hospital in (0, 3, 4)
        for sample_id in (1, 2)
    ]
    rows.pop()

    with pytest.raises(ValueError, match="Unaligned patch/donor pairs"):
        intervention_audit._assert_prediction_alignment(rows)


def test_error_transition_labels_corrections_and_regressions() -> None:
    assert intervention_audit._error_transition(0, 1) == "newly_incorrect"
    assert intervention_audit._error_transition(1, 0) == "corrected"
    assert intervention_audit._error_transition(0, 0) == "unchanged_correct"
    assert intervention_audit._error_transition(1, 1) == "unchanged_incorrect"
