from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, ClassVar
from xml.etree import ElementTree

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from context_swap import dose_response
from context_swap.data import CamelyonSplits, HospitalImageDataset
from context_swap.metrics import calibration_metrics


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


def test_calibration_metrics_estimate_logistic_intercept_and_slope() -> None:
    labels: list[int] = []
    probabilities: list[float] = []
    for probability in np.linspace(0.1, 0.9, 9):
        positive_count = round(float(probability) * 100)
        labels.extend([1] * positive_count + [0] * (100 - positive_count))
        probabilities.extend([float(probability)] * 100)

    metrics = calibration_metrics(labels, probabilities)

    assert metrics["calibration_in_the_large"] == pytest.approx(0.0, abs=0.01)
    assert metrics["calibration_slope"] == pytest.approx(1.0, abs=0.03)


def test_calibration_metrics_are_undefined_without_both_classes_or_score_variation() -> None:
    single_class = calibration_metrics([0, 0], [0.2, 0.8])
    constant_scores = calibration_metrics([0, 1], [0.5, 0.5])

    assert single_class == {
        "calibration_in_the_large": None,
        "calibration_slope": None,
    }
    assert constant_scores["calibration_in_the_large"] == pytest.approx(0.0)
    assert constant_scores["calibration_slope"] is None


def test_saved_prediction_calibration_analysis_needs_no_inference(
    tmp_path: Path,
) -> None:
    predictions_path = tmp_path / "predictions.csv"
    records: list[dict[str, Any]] = []
    for mode, donor_hospital, dose, probabilities in (
        ("original", "", 0.0, [0.2, 0.8]),
        ("random", 0, 1.0, [0.35, 0.65]),
    ):
        for sample_id, (label, probability) in enumerate(
            zip((0, 1), probabilities, strict=True)
        ):
            records.append(
                {
                    "model": "baseline",
                    "split": "validation",
                    "donor_mode": mode,
                    "donor_hospital": donor_hospital,
                    "donor_replicate": "" if mode == "original" else 0,
                    "dose": dose,
                    "actual_context_fraction": dose,
                    "sample_id": sample_id,
                    "slide_id": 10 + sample_id,
                    "donor_sample_id": "" if mode == "original" else 20 + sample_id,
                    "donor_slide_id": "" if mode == "original" else 30 + sample_id,
                    "hospital_id": 1,
                    "label": label,
                    "probability": probability,
                    "abs_probability_change": 0.0,
                    "feature_cosine_distance": 0.0,
                }
            )
    with predictions_path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=dose_response.PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(records)

    output_dir = tmp_path / "calibration"
    metadata = dose_response.run_calibration_from_predictions(
        predictions_path,
        output_dir,
        split_names=("validation",),
        bootstrap_replicates=20,
        seed=3,
    )

    with (output_dir / "calibration_metrics.csv").open(newline="") as metrics_file:
        metrics = list(csv.DictReader(metrics_file))
    with (output_dir / "reliability_bins.csv").open(newline="") as reliability_file:
        reliability = list(csv.DictReader(reliability_file))
    assert len(metrics) == 2
    assert len(reliability) == 2 * dose_response.RELIABILITY_BIN_COUNT
    assert metadata["training_or_model_inference"] is False
    assert metadata["selected_splits"] == ["validation"]
    assert all(int(row["calibration_in_the_large_ci_valid_replicates"]) > 0 for row in metrics)
    ElementTree.parse(output_dir / "dose-response-calibration.svg")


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
    cross_hospital_dir = run_dir / "cross-hospital"
    cross_hospital_dir.mkdir()
    torch.save(
        {
            "variant": "cross-hospital",
            "seed": 17,
            "state_dict": model.state_dict(),
        },
        cross_hospital_dir / "cross-hospital-classifier.pt",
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
    bootstrap_weights_seen: list[np.ndarray] = []
    original_bootstrap = dose_response._bootstrap_metric_intervals

    def record_bootstrap_weights(*args: Any, **kwargs: Any) -> dict[str, Any]:
        bootstrap_weights_seen.append(args[4].copy())
        return original_bootstrap(*args, **kwargs)

    monkeypatch.setattr(
        dose_response,
        "_bootstrap_metric_intervals",
        record_bootstrap_weights,
    )
    output_dir = tmp_path / "dose-response"

    metadata = dose_response.run_dose_response(
        tmp_path,
        run_dir,
        output_dir,
        variants=["baseline", "cross-hospital"],
        doses=(0.0, 1.0),
        split_names=("test",),
        sample_count=2,
        batch_size=2,
        num_workers=0,
        device_name="cpu",
        bootstrap_replicates=50,
        donor_replicates=2,
    )

    with (output_dir / "metrics.csv").open(newline="") as metrics_file:
        metrics = list(csv.DictReader(metrics_file))
    with (output_dir / "predictions.csv").open(newline="") as predictions_file:
        predictions = list(csv.DictReader(predictions_file))
    with (output_dir / "reliability_bins.csv").open(newline="") as reliability_file:
        reliability = list(csv.DictReader(reliability_file))
    with (output_dir / "donor_sensitivity.csv").open(newline="") as summary_file:
        donor_summary = list(csv.DictReader(summary_file))
    assert len(metrics) == 34
    assert len(predictions) == 68
    assert len(reliability) == len(metrics) * dose_response.RELIABILITY_BIN_COUNT
    assert len(donor_summary) == 112
    assert len(bootstrap_weights_seen) == len(metrics)
    assert all(
        np.array_equal(bootstrap_weights_seen[0], weights)
        for weights in bootstrap_weights_seen[1:]
    )
    assert {row["donor_hospital"] for row in metrics if row["donor_hospital"]} == {"0", "3"}
    assert {row["sample_id"] for row in predictions} == {"0", "1"}
    assert metadata["training_seed"] == 17
    assert metadata["bootstrap_replicates"] == 50
    assert metadata["donor_replicates"] == 2
    saved_metadata = json.loads((output_dir / "run_metadata.json").read_text())
    assert saved_metadata["device"] == "cpu"
    assert saved_metadata["donor_replicates"] == 2
    assert "donor_selection_seed_formula" in saved_metadata
    assert all(int(row["brier_score_ci_valid_replicates"]) == 50 for row in metrics)
    assert all(int(row["auroc_ci_valid_replicates"]) > 0 for row in metrics)
    assert all(
        int(row["calibration_in_the_large_ci_valid_replicates"]) > 0
        for row in metrics
    )
    assert "auroc_ci_lower" in metrics[0]
    assert "auprc_ci_upper" in metrics[0]
    assert "calibration_slope_ci_lower" in metrics[0]
    first_reliability_rows = [
        row
        for row in reliability
        if row["model"] == "baseline"
        and row["split"] == "test"
        and row["donor_mode"] == "original"
    ]
    assert len(first_reliability_rows) == dose_response.RELIABILITY_BIN_COUNT
    assert sum(int(row["count"]) for row in first_reliability_rows) == 2
    assert all(
        0 < int(row["observed_rate_ci_valid_replicates"]) <= 50
        for row in first_reliability_rows
        if int(row["count"]) > 0
    )
    svg_path = output_dir / "dose-response-auroc.svg"
    svg_text = svg_path.read_text()
    assert "mean across 2 donor draws" in svg_text
    assert "95% slide-bootstrap intervals" in svg_text
    assert 'r="2"' in svg_text
    ElementTree.parse(svg_path)
    calibration_svg = output_dir / "dose-response-calibration.svg"
    assert "Calibration under context replacement" in calibration_svg.read_text()
    ElementTree.parse(calibration_svg)
    selected_donors: dict[tuple[str, str], set[str]] = {}
    for row in predictions:
        if row["donor_mode"] != "random" or row["donor_hospital"] != "0":
            continue
        key = (row["donor_replicate"], row["sample_id"])
        selected_donors.setdefault(key, set()).add(row["donor_sample_id"])
    assert all(len(sample_ids) == 1 for sample_ids in selected_donors.values())
    assert any(
        selected_donors[("0", sample_id)] != selected_donors[("1", sample_id)]
        for sample_id in ("0", "1")
    )
    sensitivity_row = next(
        row
        for row in donor_summary
        if row["model"] == "baseline"
        and row["donor_mode"] == "random"
        and row["donor_hospital"] == "0"
        and row["dose"] == "1.0"
        and row["metric"] == "auroc"
    )
    matching_metrics = [
        float(row["auroc"])
        for row in metrics
        if row["model"] == "baseline"
        and row["donor_mode"] == "random"
        and row["donor_hospital"] == "0"
        and row["dose"] == "1.0"
    ]
    assert float(sensitivity_row["mean"]) == pytest.approx(np.mean(matching_metrics))
    assert float(sensitivity_row["sample_std"]) == pytest.approx(
        np.std(matching_metrics, ddof=1)
    )

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        dose_response.run_dose_response(tmp_path, run_dir, output_dir, variants=["baseline"])


def test_slide_bootstrap_resamples_whole_slides_reproducibly() -> None:
    slides = np.asarray([10, 10, 20, 20, 30, 30])
    slide_values, weights = dose_response._slide_bootstrap_weights(
        slides,
        bootstrap_replicates=20,
        seed=7,
    )
    repeated_values, repeated_weights = dose_response._slide_bootstrap_weights(
        slides,
        bootstrap_replicates=20,
        seed=7,
    )

    assert slide_values.tolist() == [10, 20, 30]
    assert np.array_equal(slide_values, repeated_values)
    assert np.array_equal(weights, repeated_weights)
    assert np.all(weights.sum(axis=1) == 3)
    assert np.all((weights >= 0) & (weights <= 3))
