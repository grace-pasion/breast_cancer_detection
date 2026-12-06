from __future__ import annotations

import csv
import json
from pathlib import Path
from xml.etree import ElementTree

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


def _write_dose_response(
    path: Path,
    labels: np.ndarray,
    slide_ids: np.ndarray,
    *,
    misalign_slide: bool = False,
) -> None:
    fields = (
        "model",
        "split",
        "donor_mode",
        "donor_hospital",
        "donor_replicate",
        "dose",
        "actual_context_fraction",
        "sample_id",
        "slide_id",
        "hospital_id",
        "label",
        "probability",
        "abs_probability_change",
    )
    original_probabilities = np.asarray([0.2, 0.3, 0.8, 0.7, 0.4, 0.6])
    target_probabilities = 1 - original_probabilities
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for model in CONDITIONS:
            for sample_id, (label, slide_id, probability) in enumerate(
                zip(labels, slide_ids, original_probabilities, strict=True)
            ):
                writer.writerow(
                    {
                        "model": model,
                        "split": "validation",
                        "donor_mode": "original",
                        "donor_hospital": "",
                        "donor_replicate": "",
                        "dose": 0.0,
                        "actual_context_fraction": 0.0,
                        "sample_id": sample_id,
                        "slide_id": slide_id,
                        "hospital_id": 1,
                        "label": label,
                        "probability": probability,
                        "abs_probability_change": 0.0,
                    }
                )
            for donor_mode in ("random", "morphology-matched"):
                for donor_hospital in (0, 3):
                    for dose in (0.0, 0.5, 1.0):
                        probabilities = (
                            original_probabilities * (1 - dose)
                            + target_probabilities * dose
                        )
                        for sample_id, (
                            label,
                            slide_id,
                            probability,
                            original_probability,
                        ) in enumerate(
                            zip(
                                labels,
                                slide_ids,
                                probabilities,
                                original_probabilities,
                                strict=True,
                            )
                        ):
                            if (
                                misalign_slide
                                and model == CONDITIONS[0]
                                and dose == 1
                                and sample_id == 0
                            ):
                                slide_id = int(slide_id) + 99
                            writer.writerow(
                                {
                                    "model": model,
                                    "split": "validation",
                                    "donor_mode": donor_mode,
                                    "donor_hospital": donor_hospital,
                                    "donor_replicate": 0,
                                    "dose": dose,
                                    "actual_context_fraction": dose,
                                    "sample_id": sample_id,
                                    "slide_id": slide_id,
                                    "hospital_id": 1,
                                    "label": label,
                                    "probability": probability,
                                    "abs_probability_change": abs(
                                        probability - original_probability
                                    ),
                                }
                            )
        writer.writerow({"split": "test"})
    (path.parent / "run_metadata.json").write_text(
        json.dumps(
            {
                "training_seed": 42,
                "evaluated_splits": ["validation", "test"],
                "models": [{"variant": model} for model in CONDITIONS],
                "doses": [
                        {"requested": dose, "realized_context_fraction": dose}
                        for dose in (0.0, 0.5, 1.0)
                ],
                "donor_modes": ["random", "morphology-matched"],
                "donor_hospitals": [0, 3],
                "donor_replicates": 1,
            }
        )
    )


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


def test_context_response_reports_paired_patch_and_slide_summaries(tmp_path: Path) -> None:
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
    dose_response_dir = tmp_path / "dose-response"
    dose_response_dir.mkdir()
    _write_dose_response(
        dose_response_dir / "predictions.csv",
        labels,
        slide_ids,
    )

    outputs = analyze_slide_influence(
        run_dir,
        tmp_path / "analysis",
        dose_response_dir=dose_response_dir,
    )

    slide_rows = _read_rows(outputs["context_response_by_slide"])
    slide10 = next(
        row
        for row in slide_rows
        if row["model"] == "simclr-frozen"
        and row["donor_mode"] == "random"
        and row["donor_hospital"] == "0"
        and row["dose"] == "1.0"
        and row["slide_id"] == "10"
    )
    assert slide10["source_sample_count"] == "3"
    assert float(slide10["mean_absolute_probability_change"]) == pytest.approx(
        0.5333333333
    )
    assert float(slide10["mean_paired_error_change"]) == pytest.approx(1.0)
    assert slide10["newly_incorrect_count"] == "3"
    assert slide10["corrected_count"] == "0"

    paired_rows = _read_rows(outputs["paired_context_predictions"])
    paired = next(
        row
        for row in paired_rows
        if row["model"] == "simclr-frozen"
        and row["donor_mode"] == "random"
        and row["donor_hospital"] == "0"
        and row["dose"] == "1.0"
        and row["sample_id"] == "0"
    )
    assert paired["split"] == "validation"
    assert paired["error_change"] == "1"
    assert paired["original_error"] == "0"
    assert paired["perturbed_error"] == "1"
    ElementTree.parse(outputs["figure"])
    metadata = json.loads(outputs["metadata"].read_text())
    assert metadata["context_response"]["test_rows_used"] is False
    assert metadata["context_response"]["error_threshold"] == 0.5


def test_context_response_rejects_misaligned_slide_metadata(tmp_path: Path) -> None:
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
    dose_response_dir = tmp_path / "dose-response"
    dose_response_dir.mkdir()
    _write_dose_response(
        dose_response_dir / "predictions.csv",
        labels,
        slide_ids,
        misalign_slide=True,
    )

    with pytest.raises(ValueError, match="Unaligned slide_id"):
        analyze_slide_influence(
            run_dir,
            tmp_path / "analysis",
            dose_response_dir=dose_response_dir,
        )
    assert not (tmp_path / "analysis").exists()


def test_context_response_outputs_are_deterministic(tmp_path: Path) -> None:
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
    dose_response_dir = tmp_path / "dose-response"
    dose_response_dir.mkdir()
    _write_dose_response(
        dose_response_dir / "predictions.csv",
        labels,
        slide_ids,
    )

    first = analyze_slide_influence(
        run_dir,
        tmp_path / "analysis-first",
        dose_response_dir=dose_response_dir,
    )
    second = analyze_slide_influence(
        run_dir,
        tmp_path / "analysis-second",
        dose_response_dir=dose_response_dir,
    )

    assert first.keys() == second.keys()
    assert all(first[name].read_bytes() == second[name].read_bytes() for name in first)
