from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pytest

from context_swap.dose_response import PREDICTION_FIELDS
from context_swap.dose_response_comparison import run_dose_response_comparison


def _write_predictions(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split, heldout_hospital in (("validation", 1), ("test", 2)):
        for model in ("simclr", "cross-hospital"):
            for sample_id, (label, original_probability) in enumerate(
                ((0, 0.2), (1, 0.8), (0, 0.3), (1, 0.7))
            ):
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
                        "slide_id": 10 + sample_id // 2,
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
                    for dose in (0.0, 0.5, 1.0):
                        shift = dose * (0.1 if model == "simclr" else 0.05)
                        probability = (
                            original_probability + shift
                            if label == 0
                            else original_probability - shift
                        )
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
                                "slide_id": 10 + sample_id // 2,
                                "donor_sample_id": 100 + donor_hospital * 10 + sample_id,
                                "donor_slide_id": 200 + donor_hospital,
                                "hospital_id": heldout_hospital,
                                "label": label,
                                "probability": probability,
                                "abs_probability_change": shift,
                                "feature_cosine_distance": 0.0,
                            }
                        )
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def test_paired_dose_comparison_bootstraps_slides_and_marks_test_descriptive(
    tmp_path: Path,
) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    _write_predictions(predictions_csv)
    output_dir = tmp_path / "comparison"

    metadata = run_dose_response_comparison(
        predictions_csv,
        output_dir,
        donor_modes=("random",),
        bootstrap_replicates=50,
        seed=7,
    )

    with (output_dir / "paired_dose_response.csv").open(
        newline="", encoding="utf-8"
    ) as metrics_file:
        rows = list(csv.DictReader(metrics_file))
    pooled_validation = next(
        row
        for row in rows
        if row["split"] == "validation"
        and row["donor_hospital"] == "all"
        and row["dose"] == "1.0"
    )
    assert float(pooled_validation["simclr_mean_abs_probability_change"]) == pytest.approx(0.1)
    assert float(pooled_validation["cross_hospital_mean_abs_probability_change"]) == pytest.approx(
        0.05
    )
    assert float(pooled_validation["cross_minus_simclr"]) == pytest.approx(-0.05)
    assert float(pooled_validation["difference_ci_lower"]) == pytest.approx(-0.05)
    assert float(pooled_validation["difference_ci_upper"]) == pytest.approx(-0.05)
    assert pooled_validation["split_role"] == "primary"
    assert pooled_validation["patch_count"] == "4"
    assert pooled_validation["slide_count"] == "2"
    assert int(pooled_validation["valid_replicates"]) == 50

    test_row = next(row for row in rows if row["split"] == "test")
    assert test_row["split_role"] == "descriptive_only"
    assert metadata["primary_split"] == "validation"
    assert metadata["test_interpretation"] == "descriptive_only"
    assert metadata["training_or_model_inference"] is False
    assert metadata["bootstrap_unit"] == "(held-out hospital_id, slide_id) clusters"
    ElementTree.parse(output_dir / "paired_dose_response.svg")
    saved_metadata = json.loads((output_dir / "run_metadata.json").read_text())
    assert saved_metadata["split_roles"]["test"] == "descriptive_only"


def test_paired_dose_comparison_rejects_mismatched_donor_selection(
    tmp_path: Path,
) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    rows = _write_predictions(predictions_csv)
    cross_row = next(
        row
        for row in rows
        if row["model"] == "cross-hospital"
        and row["split"] == "validation"
        and row["donor_mode"] == "random"
        and row["donor_hospital"] == 0
        and row["dose"] == 1.0
    )
    cross_row["donor_sample_id"] += 1
    with predictions_csv.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="not paired by donor_sample_id"):
        run_dose_response_comparison(
            predictions_csv,
            tmp_path / "comparison",
            donor_modes=("random",),
            bootstrap_replicates=10,
        )


def test_paired_dose_comparison_requires_validation_primary(
    tmp_path: Path,
) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    _write_predictions(predictions_csv)

    with pytest.raises(ValueError, match="requires validation"):
        run_dose_response_comparison(
            predictions_csv,
            tmp_path / "comparison",
            split_names=("test",),
            donor_modes=("random",),
        )
