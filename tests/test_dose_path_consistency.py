from __future__ import annotations

import csv
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

from context_swap.dose_path_consistency import (
    _path_metrics,
    run_dose_path_consistency,
)
from context_swap.dose_response import PREDICTION_FIELDS


def _write_predictions(
    path: Path,
    models: tuple[str, ...] = ("simclr", "cross-hospital"),
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    originals = ((0, 0.2), (1, 0.8), (0, 0.3), (1, 0.7))
    shifts = {
        "baseline": (
            (0.0, 0.08, 0.16),
            (0.0, 0.10, 0.04),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        ),
        "simclr": (
            (0.0, 0.1, 0.2),
            (0.0, 0.15, 0.05),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        ),
        "cross-hospital": (
            (0.0, 0.2, 0.1),
            (0.0, 0.05, 0.1),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        ),
        "cross-hospital-balanced": (
            (0.0, 0.03, 0.06),
            (0.0, 0.04, 0.02),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        ),
    }
    for split, heldout_hospital in (("validation", 1), ("test", 2)):
        for model in models:
            for sample_id, (label, original_probability) in enumerate(originals):
                slide_id = 10 + sample_id // 2
                rows.append(
                    {
                        "model": model,
                        "split": split,
                        "donor_mode": "original",
                        "donor_hospital": "",
                        "donor_replicate": "",
                        "dose": 0.0,
                        "actual_context_fraction": 0.0,
                        "sample_id": sample_id,
                        "slide_id": slide_id,
                        "donor_sample_id": "",
                        "donor_slide_id": "",
                        "hospital_id": heldout_hospital,
                        "label": label,
                        "probability": original_probability,
                        "abs_probability_change": 0.0,
                        "feature_cosine_distance": 0.0,
                    }
                )
                for donor_hospital in (0, 3):
                    for dose_index, dose in enumerate((0.0, 0.5, 1.0)):
                        signed = shifts[model][sample_id][dose_index]
                        rows.append(
                            {
                                "model": model,
                                "split": split,
                                "donor_mode": "random",
                                "donor_hospital": donor_hospital,
                                "donor_replicate": 0,
                                "dose": dose,
                                "actual_context_fraction": dose,
                                "sample_id": sample_id,
                                "slide_id": slide_id,
                                "donor_sample_id": 100 + donor_hospital * 10 + sample_id,
                                "donor_slide_id": 200 + donor_hospital,
                                "hospital_id": heldout_hospital,
                                "label": label,
                                "probability": original_probability + signed,
                                "abs_probability_change": abs(signed),
                                "feature_cosine_distance": 0.0,
                            }
                        )
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def test_path_metrics_distinguish_monotone_reversal_and_zero_paths() -> None:
    monotone = _path_metrics(np.asarray([0.0, 0.1, 0.2]))
    assert monotone.total_variation == pytest.approx(0.2)
    assert monotone.endpoint_absolute_shift == pytest.approx(0.2)
    assert monotone.path_efficiency == pytest.approx(1.0)
    assert monotone.direction_reversals == 0
    assert monotone.nonmonotone is False

    reversal = _path_metrics(np.asarray([0.0, 0.2, 0.1]))
    assert reversal.total_variation == pytest.approx(0.3)
    assert reversal.endpoint_absolute_shift == pytest.approx(0.1)
    assert reversal.path_efficiency == pytest.approx(1 / 3)
    assert reversal.direction_reversals == 1
    assert reversal.nonmonotone is True

    unchanged = _path_metrics(np.asarray([0.0, 0.0, 0.0]))
    assert unchanged.total_variation == 0.0
    assert unchanged.path_efficiency is None
    assert unchanged.nonmonotone is None
    assert unchanged.zero_response is True


def test_dose_path_analysis_reports_paired_bootstrap_and_patch_paths(
    tmp_path: Path,
) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    _write_predictions(predictions_csv)
    output_dir = tmp_path / "dose-path"

    metadata = run_dose_path_consistency(
        predictions_csv,
        output_dir,
        donor_modes=("random",),
        bootstrap_replicates=50,
        seed=17,
    )

    with (output_dir / "patch_path_metrics.csv").open(
        newline="", encoding="utf-8"
    ) as metrics_file:
        paths = list(csv.DictReader(metrics_file))
    simclr_reversal = next(
        row for row in paths
        if row["split"] == "validation"
        and row["donor_hospital"] == "0"
        and row["sample_id"] == "1"
        and row["model"] == "simclr"
    )
    assert float(simclr_reversal["total_variation"]) == pytest.approx(0.25)
    assert int(simclr_reversal["direction_reversals"]) == 1
    assert simclr_reversal["nonmonotone"] == "True"

    cross_monotone = next(
        row for row in paths
        if row["split"] == "validation"
        and row["donor_hospital"] == "0"
        and row["sample_id"] == "1"
        and row["model"] == "cross-hospital"
    )
    assert float(cross_monotone["path_efficiency"]) == pytest.approx(1.0)
    assert cross_monotone["nonmonotone"] == "False"

    with (output_dir / "dose_path_metrics.csv").open(
        newline="", encoding="utf-8"
    ) as summary_file:
        summaries = list(csv.DictReader(summary_file))
    contrast = next(
        row for row in summaries
        if row["split"] == "validation"
        and row["donor_hospital"] == "all"
        and row["label_group"] == "all"
        and row["model"] == "cross_hospital_minus_simclr"
        and row["metric"] == "mean_total_variation"
    )
    assert float(contrast["estimate"]) == pytest.approx(-0.0125)
    assert contrast["split_role"] == "primary"
    assert contrast["donor_draw_count"] == "2"
    assert int(contrast["valid_replicates"]) == 50

    with (output_dir / "patch_dose_trajectories.csv").open(
        newline="", encoding="utf-8"
    ) as dose_file:
        dose_rows = list(csv.DictReader(dose_file))
    assert len(dose_rows) == metadata["dose_response_rows"]
    assert len({row["actual_context_fraction"] for row in dose_rows}) == 3
    assert any(row["split_role"] == "descriptive_only" for row in dose_rows)
    assert metadata["training_or_model_inference"] is False
    assert metadata["split_roles"]["test"] == "descriptive_only"
    assert metadata["bootstrap_seed"] == 17
    ElementTree.parse(output_dir / "dose_path_consistency.svg")
    saved = json.loads((output_dir / "run_metadata.json").read_text())
    assert saved["alignment_checks"]


def test_dose_path_analysis_rejects_missing_dose_rows(
    tmp_path: Path,
) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    rows = _write_predictions(predictions_csv)
    missing = next(
        row
        for row in rows
        if row["model"] == "cross-hospital"
        and row["split"] == "validation"
        and row["donor_mode"] == "random"
        and row["donor_hospital"] == 0
        and row["sample_id"] == 0
        and row["dose"] == 0.5
    )
    rows.remove(missing)
    with predictions_csv.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="Unpaired model predictions"):
        run_dose_path_consistency(
            predictions_csv,
            tmp_path / "dose-path",
            donor_modes=("random",),
            bootstrap_replicates=10,
        )

def test_dose_path_analysis_rejects_nonincreasing_actual_context_fraction(
    tmp_path: Path,
) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    rows = _write_predictions(predictions_csv)
    for row in rows:
        if (
            row["split"] == "validation"
            and row["donor_mode"] == "random"
            and row["dose"] == 1.0
        ):
            row["actual_context_fraction"] = 0.25
    with predictions_csv.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="Actual context fractions must increase"):
        run_dose_path_consistency(
            predictions_csv,
            tmp_path / "dose-path",
            donor_modes=("random",),
            bootstrap_replicates=10,
        )


def test_dose_path_analysis_includes_balanced_model_contrasts(
    tmp_path: Path,
) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    models = (
        "baseline",
        "simclr",
        "cross-hospital",
        "cross-hospital-balanced",
    )
    _write_predictions(predictions_csv, models=models)
    output_dir = tmp_path / "dose-path"

    metadata = run_dose_path_consistency(
        predictions_csv,
        output_dir,
        split_names=("validation",),
        donor_modes=("random",),
        bootstrap_replicates=10,
    )

    assert "cross_hospital_balanced_minus_baseline" in metadata["contrasts"]
    assert "cross_hospital_balanced_minus_cross_hospital" in metadata["contrasts"]
    with (output_dir / "dose_path_metrics.csv").open(
        newline="", encoding="utf-8"
    ) as metrics_file:
        rows = list(csv.DictReader(metrics_file))
    assert any(
        row["model"] == "cross_hospital_balanced_minus_cross_hospital"
        and row["metric"] == "mean_total_variation"
        for row in rows
    )
