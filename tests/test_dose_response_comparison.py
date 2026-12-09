from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np
import pytest

from context_swap.dose_response import PREDICTION_FIELDS
from context_swap.dose_response_comparison import (
    _bootstrap_means,
    _PairedShift,
    run_dose_response_comparison,
)
from context_swap.dose_response_error_transitions import (
    run_dose_response_error_transitions,
)


def _write_predictions(
    path: Path,
    transitions: bool = False,
    models: tuple[str, ...] = ("simclr", "cross-hospital"),
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    samples = (
        ((0, 0.2), (1, 0.8), (0, 0.8), (1, 0.2))
        if transitions
        else ((0, 0.2), (1, 0.8), (0, 0.3), (1, 0.7))
    )
    model_shifts = {
        "baseline": 0.08,
        "simclr": 0.1,
        "cross-hospital": 0.05,
        "cross-hospital-balanced": 0.03,
    }
    transition_probabilities = {
        "baseline": (0.8, 0.2, 0.2, 0.8),
        "simclr": (0.8, 0.2, 0.2, 0.8),
        "cross-hospital": (0.3, 0.75, 0.7, 0.3),
        "cross-hospital-balanced": (0.3, 0.75, 0.7, 0.3),
    }
    for split, heldout_hospital in (("validation", 1), ("test", 2)):
        for model in models:
            for sample_id, (label, original_probability) in enumerate(samples):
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
                        shift = dose * model_shifts[model]
                        if transitions and dose == 1.0:
                            probability = transition_probabilities[model][sample_id]
                        else:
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
    assert metadata["estimand"].startswith("mean absolute per-patch probability change")
    assert metadata["bootstrap_replicates"] == 50
    assert metadata["bootstrap_seed"] == 7
    assert metadata["bootstrap_interval"] == "percentile"
    assert metadata["bootstrap_confidence_level"] == 0.95
    assert metadata["alignment_checks"]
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


def test_paired_dose_comparison_rejects_missing_source_samples(tmp_path: Path) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    rows = _write_predictions(predictions_csv)
    rows = [
        row
        for row in rows
        if not (
            row["split"] == "validation"
            and row["donor_mode"] == "random"
            and row["sample_id"] == 0
        )
    ]
    with predictions_csv.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="every original source sample"):
        run_dose_response_comparison(
            predictions_csv,
            tmp_path / "comparison",
            donor_modes=("random",),
            bootstrap_replicates=10,
        )


def test_paired_dose_comparison_rejects_mismatched_original_split_metadata(
    tmp_path: Path,
) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    rows = _write_predictions(predictions_csv)
    cross_original = next(
        row
        for row in rows
        if row["model"] == "cross-hospital"
        and row["split"] == "validation"
        and row["donor_mode"] == "original"
        and row["sample_id"] == 0
    )
    cross_original["hospital_id"] = 4
    with predictions_csv.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="Original split metadata is not aligned"):
        run_dose_response_comparison(
            predictions_csv,
            tmp_path / "comparison",
            donor_modes=("random",),
            bootstrap_replicates=10,
        )


def test_paired_dose_comparison_rejects_mismatched_original_sample_ids(
    tmp_path: Path,
) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    rows = _write_predictions(predictions_csv)
    cross_original = next(
        row
        for row in rows
        if row["model"] == "cross-hospital"
        and row["split"] == "validation"
        and row["donor_mode"] == "original"
        and row["sample_id"] == 0
    )
    cross_original["sample_id"] = 99
    with predictions_csv.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="Original sample IDs are not aligned"):
        run_dose_response_comparison(
            predictions_csv,
            tmp_path / "comparison",
            donor_modes=("random",),
            bootstrap_replicates=10,
        )


def test_paired_dose_comparison_rejects_split_mismatch_in_model_rows(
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
        and row["sample_id"] == 0
    )
    test_counterpart = next(
        row
        for row in rows
        if row["model"] == "cross-hospital"
        and row["split"] == "test"
        and row["donor_mode"] == "random"
        and row["donor_hospital"] == 0
        and row["dose"] == 1.0
        and row["sample_id"] == 0
    )
    rows.remove(test_counterpart)
    cross_row["split"] = "test"
    with predictions_csv.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="not paired by hospital_id"):
        run_dose_response_comparison(
            predictions_csv,
            tmp_path / "comparison",
            donor_modes=("random",),
            bootstrap_replicates=10,
        )


def test_paired_dose_comparison_rejects_incomplete_donor_dose_grid(
    tmp_path: Path,
) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    rows = _write_predictions(predictions_csv)
    rows = [
        row
        for row in rows
        if not (
            row["split"] == "validation"
            and row["donor_mode"] == "random"
            and row["donor_hospital"] == 3
            and row["dose"] == 0.5
        )
    ]
    with predictions_csv.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="conditions must match across requested splits"):
        run_dose_response_comparison(
            predictions_csv,
            tmp_path / "comparison",
            donor_modes=("random",),
            bootstrap_replicates=10,
        )


def test_paired_bootstrap_uses_shared_slide_weights_for_model_difference() -> None:
    rows = [
        _PairedShift(
            split="validation",
            donor_mode="random",
            donor_hospital=0,
            donor_replicate=0,
            dose=1.0,
            actual_context_fraction=1.0,
            sample_id=sample_id,
            slide_id=slide_id,
            hospital_id=1,
            label=0,
            absolute_changes={
                "simclr": simclr_change,
                "cross-hospital": cross_change,
            },
            signed_changes={
                "simclr": simclr_change,
                "cross-hospital": cross_change,
            },
            transitions={
                "simclr": "unchanged",
                "cross-hospital": "unchanged",
            },
            original_errors={"simclr": 0, "cross-hospital": 0},
            condition_errors={"simclr": 0, "cross-hospital": 0},
        )
        for sample_id, slide_id, simclr_change, cross_change in (
            (0, 10, 0.1, 0.2),
            (1, 10, 0.1, 0.2),
            (2, 20, 0.4, 0.2),
            (3, 20, 0.4, 0.2),
        )
    ]
    slide_weights = np.asarray([[2, 0], [0, 2], [1, 1]], dtype=np.int64)

    estimates, intervals, valid_replicates = _bootstrap_means(
        rows,
        {(1, 10): 0, (1, 20): 1},
        slide_weights,
    )

    assert estimates["difference"] == pytest.approx(-0.05)
    assert intervals["difference"]["lower"] == pytest.approx(-0.1925)
    assert intervals["difference"]["upper"] == pytest.approx(0.0925)
    assert valid_replicates == 3


def test_error_transitions_report_paired_rates_and_slide_bootstrap(
    tmp_path: Path,
) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    _write_predictions(predictions_csv, transitions=True)
    output_dir = tmp_path / "transitions"

    metadata = run_dose_response_error_transitions(
        predictions_csv,
        output_dir,
        donor_modes=("random",),
        bootstrap_replicates=50,
        seed=7,
    )

    with (output_dir / "error_transition_rates.csv").open(
        newline="", encoding="utf-8"
    ) as metrics_file:
        rows = list(csv.DictReader(metrics_file))
    validation = {
        (row["model"], row["metric"]): row
        for row in rows
        if row["split"] == "validation"
        and row["donor_hospital"] == "all"
        and row["dose"] == "1.0"
    }
    assert float(validation[("simclr", "correct_to_incorrect")]["estimate"]) == pytest.approx(
        0.5
    )
    assert float(validation[("simclr", "incorrect_to_correct")]["estimate"]) == pytest.approx(
        0.5
    )
    assert float(validation[("cross-hospital", "unchanged")]["estimate"]) == pytest.approx(
        1.0
    )
    assert float(validation[("cross-hospital", "condition_error_rate")]["estimate"]) == pytest.approx(
        0.5
    )
    assert float(validation[("simclr", "condition_error_rate")]["estimate"]) == pytest.approx(
        0.5
    )
    assert validation[("simclr", "correct_to_incorrect")]["patch_count"] == "4"
    assert validation[("simclr", "correct_to_incorrect")]["slide_count"] == "2"
    assert validation[("simclr", "correct_to_incorrect")]["valid_replicates"] == "50"

    with (output_dir / "paired_error_transition_contrasts.csv").open(
        newline="", encoding="utf-8"
    ) as contrasts_file:
        contrasts = list(csv.DictReader(contrasts_file))
    paired_validation = {
        row["metric"]: row
        for row in contrasts
        if row["split"] == "validation"
        and row["donor_hospital"] == "all"
        and row["dose"] == "1.0"
    }
    assert float(paired_validation["correct_to_incorrect"]["estimate"]) == pytest.approx(
        -0.5
    )
    assert float(paired_validation["incorrect_to_correct"]["estimate"]) == pytest.approx(
        -0.5
    )
    assert float(paired_validation["unchanged"]["estimate"]) == pytest.approx(1.0)
    assert float(paired_validation["condition_error_rate"]["estimate"]) == pytest.approx(0.0)
    assert paired_validation["condition_error_rate"]["split_role"] == "primary"
    assert any(row["split_role"] == "descriptive_only" for row in contrasts)

    with (output_dir / "patch_error_transitions.csv").open(
        newline="", encoding="utf-8"
    ) as patches_file:
        patches = list(csv.DictReader(patches_file))
    zero_dose = [
        row
        for row in patches
        if row["split"] == "validation"
        and row["donor_hospital"] == "0"
        and row["dose"] == "0.0"
    ]
    assert {row["transition"] for row in zero_dose} == {"unchanged"}
    assert metadata["training_or_model_inference"] is False
    assert metadata["bootstrap_unit"] == "(held-out hospital_id, slide_id) clusters"
    assert metadata["bootstrap_replicates"] == 50
    assert metadata["classification_threshold"] == 0.5
    assert metadata["split_roles"]["test"] == "descriptive_only"
    ElementTree.parse(output_dir / "dose_response_error_transitions.svg")
    saved_metadata = json.loads((output_dir / "run_metadata.json").read_text())
    assert saved_metadata["row_counts"]["patches"] == len(patches)


def test_balanced_model_comparisons_are_included_in_saved_prediction_analyses(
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

    dose_output = tmp_path / "dose-comparison"
    dose_metadata = run_dose_response_comparison(
        predictions_csv,
        dose_output,
        donor_modes=("random",),
        bootstrap_replicates=10,
    )
    assert "cross_hospital_balanced_minus_baseline" in dose_metadata["contrasts"]
    assert "cross_hospital_balanced_minus_cross_hospital" in dose_metadata["contrasts"]
    dose_rows = list(
        csv.DictReader(
            (dose_output / "paired_dose_response.csv").open(
                newline="", encoding="utf-8"
            )
        )
    )
    dose_row = next(
        row
        for row in dose_rows
        if row["split"] == "validation"
        and row["donor_hospital"] == "all"
        and row["dose"] == "1.0"
    )
    assert float(dose_row["cross_hospital_balanced_minus_baseline"]) == pytest.approx(
        -0.05
    )
    assert float(dose_row["cross_hospital_balanced_minus_cross_hospital"]) == pytest.approx(
        -0.02
    )

    transition_output = tmp_path / "error-transitions"
    transition_metadata = run_dose_response_error_transitions(
        predictions_csv,
        transition_output,
        donor_modes=("random",),
        bootstrap_replicates=10,
    )
    assert "cross_hospital_balanced_minus_baseline" in transition_metadata["contrasts"]
    contrasts = list(
        csv.DictReader(
            (transition_output / "paired_error_transition_contrasts.csv").open(
                newline="", encoding="utf-8"
            )
        )
    )
    assert any(
        row["contrast"] == "cross_hospital_balanced_minus_cross_hospital"
        for row in contrasts
    )


def test_error_transitions_reject_incomplete_donor_dose_condition(
    tmp_path: Path,
) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    rows = _write_predictions(predictions_csv, transitions=True)
    rows = [
        row
        for row in rows
        if not (
            row["split"] == "validation"
            and row["donor_mode"] == "random"
            and row["donor_hospital"] == 3
            and row["dose"] == 0.5
        )
    ]
    with predictions_csv.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="conditions must match across requested splits"):
        run_dose_response_error_transitions(
            predictions_csv,
            tmp_path / "transitions",
            donor_modes=("random",),
            bootstrap_replicates=10,
        )
