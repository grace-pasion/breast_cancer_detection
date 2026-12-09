from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pytest

from context_swap.donor_variability_decomposition import (
    run_donor_variability_decomposition,
)
from context_swap.dose_response import PREDICTION_FIELDS


def _write_repeated_predictions(
    path: Path,
    models: tuple[str, ...] = ("baseline", "cross-hospital"),
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    hospital_response = {0: 0.1, 1: 0.4, 3: 0.7}
    draw_response = (0.1, 0.3, 0.5)
    model_scales = {
        "baseline": 1.0,
        "simclr": 0.8,
        "cross-hospital": 0.5,
        "cross-hospital-balanced": 0.4,
    }
    for model in models:
        model_scale = model_scales[model]
        for sample_id in range(4):
            slide_id = 10 + sample_id // 2
            rows.append(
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
                    "donor_sample_id": "",
                    "donor_slide_id": "",
                    "hospital_id": 4,
                    "label": 0,
                    "probability": 0.1,
                    "abs_probability_change": 0.0,
                    "feature_cosine_distance": 0.0,
                }
            )
            for donor_mode in ("random", "morphology-matched"):
                for donor_hospital in (0, 1, 3):
                    for donor_replicate in range(3):
                        donor_sample_id = (
                            1000
                            + donor_hospital * 100
                            + donor_replicate * 10
                            + sample_id
                        )
                        for dose in (0.0, 0.5, 1.0):
                            if dose == 0:
                                response = 0.0
                            elif sample_id < 2:
                                response = hospital_response[donor_hospital] * dose
                            else:
                                response = draw_response[donor_replicate] * dose
                            response *= model_scale
                            rows.append(
                                {
                                    "model": model,
                                    "split": "validation",
                                    "donor_mode": donor_mode,
                                    "donor_hospital": donor_hospital,
                                    "donor_replicate": donor_replicate,
                                    "dose": dose,
                                    "actual_context_fraction": dose,
                                    "sample_id": sample_id,
                                    "slide_id": slide_id,
                                    "donor_sample_id": donor_sample_id,
                                    "donor_slide_id": 200 + donor_hospital,
                                    "hospital_id": 4,
                                    "label": 0,
                                    "probability": 0.1 + response,
                                    "abs_probability_change": response,
                                    "feature_cosine_distance": 0.0,
                                }
                            )
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as input_file:
        return list(csv.DictReader(input_file))


def test_decomposes_hospital_and_donor_patch_variance_with_paired_slide_bootstrap(
    tmp_path: Path,
) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    _write_repeated_predictions(predictions_csv)
    output_dir = tmp_path / "decomposition"

    metadata = run_donor_variability_decomposition(
        predictions_csv,
        output_dir,
        donor_modes=("random",),
        bootstrap_replicates=80,
        seed=17,
    )

    patch_rows = _read_csv(output_dir / "per_patch_variance_components.csv")
    hospital_rows = _read_csv(output_dir / "per_patch_hospital_responses.csv")
    patch_by_key = {
        (row["model"], row["sample_id"], row["dose"]): row
        for row in patch_rows
        if row["donor_mode"] == "random"
    }
    hospital_dominated = patch_by_key[("baseline", "0", "1.0")]
    assert float(hospital_dominated["donor_hospital_variance"]) == pytest.approx(0.09)
    assert float(hospital_dominated["donor_patch_variance"]) == pytest.approx(0.0)
    assert float(hospital_dominated["donor_hospital_share"]) == pytest.approx(1.0)

    draw_dominated = patch_by_key[("baseline", "2", "1.0")]
    assert float(draw_dominated["donor_hospital_variance_raw"]) < 0
    assert float(draw_dominated["donor_hospital_variance"]) == pytest.approx(0.0)
    assert float(draw_dominated["donor_patch_variance"]) == pytest.approx(0.04)
    assert float(draw_dominated["donor_hospital_share"]) == pytest.approx(0.0)

    hospital_summary = next(
        row
        for row in hospital_rows
        if row["model"] == "baseline"
        and row["donor_mode"] == "random"
        and row["sample_id"] == "0"
        and row["dose"] == "1.0"
        and row["donor_hospital"] == "1"
    )
    assert float(hospital_summary["mean_abs_probability_change"]) == pytest.approx(0.4)
    assert hospital_summary["donor_draw_count"] == "3"

    summaries = _read_csv(output_dir / "variance_component_summary.csv")
    baseline_hospital_share = next(
        row
        for row in summaries
        if row["model"] == "baseline"
        and row["donor_mode"] == "random"
        and row["dose"] == "1.0"
        and row["metric"] == "donor_hospital_share"
    )
    assert float(baseline_hospital_share["estimate"]) == pytest.approx(0.6923076923)
    assert baseline_hospital_share["valid_replicates"] == "80"
    assert baseline_hospital_share["interpretation"] == "descriptive_only"
    zero_dose_share = next(
        row
        for row in summaries
        if row["model"] == "baseline"
        and row["donor_mode"] == "random"
        and row["dose"] == "0.0"
        and row["metric"] == "donor_hospital_share"
    )
    assert zero_dose_share["estimate"] == ""
    assert zero_dose_share["valid_replicates"] == "0"

    comparisons = _read_csv(output_dir / "paired_model_comparisons.csv")
    hospital_variance_contrast = next(
        row
        for row in comparisons
        if row["donor_mode"] == "random"
        and row["dose"] == "1.0"
        and row["metric"] == "donor_hospital_variance"
    )
    assert float(hospital_variance_contrast["estimate"]) == pytest.approx(-0.03375)
    assert hospital_variance_contrast["valid_replicates"] == "80"
    assert hospital_variance_contrast["interpretation"] == "descriptive_only"

    assert metadata["interpretation"] == "descriptive_only"
    assert metadata["donor_draw_counts_per_hospital"] == [3]
    assert metadata["training_or_model_inference"] is False
    assert metadata["bootstrap_unit"] == "(held-out hospital_id, source slide_id) clusters"
    assert metadata["row_counts"]["per_patch_components"] == len(patch_rows)
    ElementTree.parse(output_dir / "donor_variance_share.svg")
    assert json.loads((output_dir / "run_metadata.json").read_text())["interpretation"] == (
        "descriptive_only"
    )


def test_rejects_missing_repeated_donor_prediction(tmp_path: Path) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    rows = _write_repeated_predictions(predictions_csv)
    rows = [
        row
        for row in rows
        if not (
            row["model"] == "cross-hospital"
            and row["donor_mode"] == "random"
            and row["donor_hospital"] == 1
            and row["donor_replicate"] == 2
            and row["dose"] == 1.0
            and row["sample_id"] == 0
        )
    ]
    with predictions_csv.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="not paired for donor condition"):
        run_donor_variability_decomposition(
            predictions_csv,
            tmp_path / "decomposition",
            donor_modes=("random",),
            bootstrap_replicates=10,
        )


def test_rejects_donor_selection_that_changes_across_doses(tmp_path: Path) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    rows = _write_repeated_predictions(predictions_csv)
    for row in rows:
        if (
            row["model"] == "baseline"
            and row["donor_mode"] == "random"
            and row["donor_hospital"] == 0
            and row["donor_replicate"] == 0
            and row["dose"] == 1.0
            and row["sample_id"] == 0
        ):
            row["donor_sample_id"] = int(row["donor_sample_id"]) + 1
    with predictions_csv.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="not aligned by donor_sample_id"):
        run_donor_variability_decomposition(
            predictions_csv,
            tmp_path / "decomposition",
            donor_modes=("random",),
            bootstrap_replicates=10,
        )


def test_variability_decomposition_includes_balanced_model_contrasts(
    tmp_path: Path,
) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    models = (
        "baseline",
        "simclr",
        "cross-hospital",
        "cross-hospital-balanced",
    )
    _write_repeated_predictions(predictions_csv, models=models)
    output_dir = tmp_path / "decomposition-balanced"

    metadata = run_donor_variability_decomposition(
        predictions_csv,
        output_dir,
        donor_modes=("random",),
        bootstrap_replicates=10,
    )

    assert metadata["models"] == list(models)
    assert "cross_hospital_balanced_minus_baseline" in metadata["model_contrasts"]
    assert "cross_hospital_balanced_minus_cross_hospital" in metadata["model_contrasts"]
    assert metadata["source_hospitals"] == [4]
    assert "alternate_fold_validation_hospital" not in metadata
    contrasts = _read_csv(output_dir / "paired_model_comparisons.csv")
    assert any(
        row["contrast"] == "cross_hospital_balanced_minus_baseline"
        for row in contrasts
    )
    assert any(
        row["contrast"] == "cross_hospital_balanced_minus_cross_hospital"
        for row in contrasts
    )
