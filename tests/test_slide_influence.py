from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from context_swap.slide_influence import analyze_slide_influence

CONDITIONS = (
    "simclr-frozen",
    "simclr-hospital-projected",
    "cross-hospital-frozen",
    "cross-hospital-hospital-projected",
)


def _write_run(
    run_dir: Path,
    labels: np.ndarray,
    slide_ids: np.ndarray,
    probabilities: dict[str, np.ndarray],
) -> None:
    run_dir.mkdir()
    experiments = {}
    sample_ids = np.arange(len(labels), dtype=np.int64)
    hospital_ids = np.full(len(labels), 1, dtype=np.int64)
    for condition in CONDITIONS:
        prediction_file = f"{condition}-validation.npz"
        np.savez_compressed(
            run_dir / prediction_file,
            sample_ids=sample_ids,
            hospital_ids=hospital_ids,
            slide_ids=slide_ids,
            labels=labels,
            probabilities=probabilities[condition],
        )
        experiments[condition] = {
            "validation": {"predictions_file": prediction_file},
            "test": {"predictions_file": "intentionally-not-created.npz"},
        }
    (run_dir / "results.json").write_text(
        json.dumps(
            {
                "dataset": "Camelyon17-WILDS",
                "seed": 42,
                "complete": True,
                "experiments": experiments,
            }
        )
    )


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def test_slide_influence_reports_full_and_leave_one_out_range(tmp_path: Path) -> None:
    labels = np.asarray([0, 0, 1, 1, 0, 1], dtype=np.int8)
    slide_ids = np.asarray([10, 10, 10, 20, 20, 20], dtype=np.int64)
    perfect = np.asarray([0.1, 0.2, 0.8, 0.9, 0.3, 0.7])
    probabilities = {
        "simclr-frozen": perfect,
        "simclr-hospital-projected": 1 - perfect,
        "cross-hospital-frozen": np.full(len(labels), 0.5),
        "cross-hospital-hospital-projected": perfect,
    }
    run_dir = tmp_path / "run"
    _write_run(run_dir, labels, slide_ids, probabilities)

    outputs = analyze_slide_influence(run_dir, tmp_path / "analysis")

    summary = _read_rows(outputs["summary"])[0]
    estimates = _read_rows(outputs["leave_one_slide_out"])
    assert float(summary["full_estimate"]) == pytest.approx(1.5)
    assert summary["status"] == "complete"
    assert summary["valid_omission_count"] == "2"
    assert summary["invalid_omission_count"] == "0"
    valid_estimates = [float(row["leave_one_slide_estimate"]) for row in estimates]
    assert float(summary["leave_one_slide_min"]) == pytest.approx(min(valid_estimates))
    assert float(summary["leave_one_slide_max"]) == pytest.approx(max(valid_estimates))
    assert float(summary["leave_one_slide_range"]) == pytest.approx(
        max(valid_estimates) - min(valid_estimates)
    )
    influential = max(estimates, key=lambda row: abs(float(row["change_from_full_estimate"])))
    assert summary["most_influential_slide_id"] == influential["omitted_slide_id"]
    metadata = json.loads(outputs["metadata"].read_text())
    assert metadata["validation_only"] is True
    assert metadata["test_predictions_loaded"] is False
    assert all(path.is_file() for path in outputs.values())


def test_slide_influence_marks_single_class_omission_invalid(tmp_path: Path) -> None:
    labels = np.asarray([0, 0, 1, 1, 1, 1], dtype=np.int8)
    slide_ids = np.asarray([10, 10, 10, 20, 20, 20], dtype=np.int64)
    probabilities = {
        condition: np.asarray([0.1, 0.2, 0.8, 0.9, 0.7, 0.6])
        for condition in CONDITIONS
    }
    run_dir = tmp_path / "run"
    _write_run(run_dir, labels, slide_ids, probabilities)

    outputs = analyze_slide_influence(run_dir, tmp_path / "analysis")

    estimates = _read_rows(outputs["leave_one_slide_out"])
    invalid = next(row for row in estimates if row["omitted_slide_id"] == "10")
    assert invalid["status"] == "undefined_auroc"
    assert invalid["leave_one_slide_estimate"] == ""
    assert invalid["change_from_full_estimate"] == ""
    assert invalid["remaining_negative_count"] == "0"
    summary = _read_rows(outputs["summary"])[0]
    assert summary["valid_omission_count"] == "1"
    assert summary["invalid_omission_count"] == "1"


def test_slide_influence_requires_all_primary_conditions(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "results.json").write_text(
        json.dumps(
            {
                "dataset": "Camelyon17-WILDS",
                "seed": 42,
                "complete": True,
                "experiments": {"simclr-frozen": {}},
            }
        )
    )

    with pytest.raises(ValueError, match="missing primary interaction conditions"):
        analyze_slide_influence(run_dir, tmp_path / "analysis")
    assert not (tmp_path / "analysis").exists()
