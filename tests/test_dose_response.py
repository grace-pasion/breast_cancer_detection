from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, ClassVar
from xml.etree import ElementTree

import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from context_swap import dose_response
from context_swap.data import CamelyonSplits, HospitalImageDataset


class _FakeSubset(Dataset):
    metadata_fields: ClassVar[list[str]] = ["hospital", "slide"]

    def __init__(self, hospitals: list[int], labels: list[int]) -> None:
        self.metadata_array = torch.tensor(
            [[hospital, index] for index, hospital in enumerate(hospitals)]
        )
        self.images = [
            torch.full((3, 96, 96), index / max(1, len(hospitals)))
            for index in range(len(hospitals))
        ]
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, torch.Tensor]:
        return self.images[index], self.labels[index], self.metadata_array[index]


class _TinyClassifier(nn.Module):
    def __init__(self, hospital_direction: torch.Tensor | None = None) -> None:
        super().__init__()
        self.register_buffer("hospital_direction", hospital_direction)
        self.head = nn.Linear(3, 1)

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        return images.mean(dim=(2, 3))


def test_dose_response_writes_aligned_metrics_predictions_and_figure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    splits = CamelyonSplits(
        train=HospitalImageDataset(_FakeSubset([0, 0, 3, 3], [0, 1, 0, 1])),
        validation=HospitalImageDataset(_FakeSubset([1, 1], [0, 1])),
        test=HospitalImageDataset(_FakeSubset([2, 2], [0, 1])),
    )
    run_dir = tmp_path / "run"
    checkpoint_dir = run_dir / "baseline"
    checkpoint_dir.mkdir(parents=True)
    model = _TinyClassifier()
    torch.save(
        {
            "variant": "baseline",
            "seed": 17,
            "state_dict": model.state_dict(),
        },
        checkpoint_dir / "baseline-classifier.pt",
    )
    def load_tiny_checkpoint(checkpoint: dict[str, Any]) -> _TinyClassifier:
        state = checkpoint["state_dict"]
        model = _TinyClassifier(state.get("hospital_direction"))
        model.load_state_dict(state, strict=True)
        return model

    monkeypatch.setattr(
        dose_response,
        "load_binary_classifier_checkpoint",
        load_tiny_checkpoint,
    )
    monkeypatch.setattr(dose_response, "load_camelyon17", lambda *_args, **_kwargs: splits)
    output_dir = tmp_path / "dose-response"

    metadata = dose_response.run_dose_response(
        tmp_path,
        run_dir,
        output_dir,
        variants=["baseline"],
        doses=(0.0, 1.0),
        split_names=("test",),
        sample_count=2,
        batch_size=2,
        num_workers=0,
        device_name="cpu",
    )

    with (output_dir / "metrics.csv").open(newline="") as metrics_file:
        metrics = list(csv.DictReader(metrics_file))
    with (output_dir / "predictions.csv").open(newline="") as predictions_file:
        predictions = list(csv.DictReader(predictions_file))
    assert len(metrics) == 9
    assert len(predictions) == 18
    assert {row["donor_hospital"] for row in metrics if row["donor_hospital"]} == {"0", "3"}
    assert {row["sample_id"] for row in predictions} == {"0", "1"}
    assert metadata["training_seed"] == 17
    assert json.loads((output_dir / "run_metadata.json").read_text())["device"] == "cpu"
    ElementTree.parse(output_dir / "dose-response-auroc.svg")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        dose_response.run_dose_response(tmp_path, run_dir, output_dir, variants=["baseline"])
