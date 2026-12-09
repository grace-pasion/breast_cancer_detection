from __future__ import annotations

import csv
import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

from context_swap.dose_response import PREDICTION_FIELDS
from context_swap.dose_response_comparison import run_dose_response_comparison
from context_swap.signed_context_response import run_signed_context_response


def _write_predictions(
    path: Path,
    models: tuple[str, ...] = ("simclr", "cross-hospital"),
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    originals = ((0, 0.2), (0, 0.3), (1, 0.7), (1, 0.8))
    signed_shifts = {
        "baseline": (0.08, -0.08, 0.06, -0.06),
        "simclr": (0.10, -0.10, 0.10, -0.10),
        "cross-hospital": (0.20, -0.20, 0.05, -0.05),
        "cross-hospital-balanced": (0.04, -0.04, 0.03, -0.03),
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
                    for dose in (0.0, 0.5, 1.0):
                        shift = signed_shifts[model][sample_id] * dose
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
                                "probability": original_probability + shift,
                                "abs_probability_change": abs(shift),
                                "feature_cosine_distance": 0.0,
                            }
                        )
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def test_signed_context_response_distinguishes_direction_and_label(
    tmp_path: Path,
) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    _write_predictions(predictions_csv)
    output_dir = tmp_path / "signed"

    metadata = run_signed_context_response(
        predictions_csv,
        output_dir,
        donor_modes=("random",),
        bootstrap_replicates=40,
        seed=7,
    )

    with (output_dir / "signed_context_response.csv").open(
        newline="", encoding="utf-8"
    ) as metrics_file:
        rows = list(csv.DictReader(metrics_file))
    normal = next(
        row for row in rows
        if row["split"] == "validation"
        and row["donor_hospital"] == "all"
        and row["dose"] == "1.0"
        and row["label_group"] == "0"
        and row["model"] == "simclr"
        and row["metric"] == "mean_signed_shift"
    )
    assert float(normal["estimate"]) == pytest.approx(0.0)
    assert float(normal["ci_lower"]) == pytest.approx(0.0)
    assert float(normal["ci_upper"]) == pytest.approx(0.0)

    tumor = next(
        row for row in rows
        if row["split"] == "validation"
        and row["donor_hospital"] == "all"
        and row["dose"] == "1.0"
        and row["label_group"] == "1"
        and row["model"] == "cross-hospital"
        and row["metric"] == "mean_signed_shift"
    )
    assert float(tumor["estimate"]) == pytest.approx(0.0)

    contrast = next(
        row for row in rows
        if row["split"] == "validation"
        and row["donor_hospital"] == "all"
        and row["dose"] == "1.0"
        and row["label_group"] == "0"
        and row["model"] == "cross_hospital_minus_simclr"
        and row["metric"] == "positive_shift_fraction"
    )
    assert float(contrast["estimate"]) == pytest.approx(0.0)
    assert contrast["split_role"] == "primary"
    assert contrast["donor_replicates"] == "2"
    assert 0 < int(contrast["valid_replicates"]) <= 40

    with (output_dir / "patch_signed_responses.csv").open(
        newline="", encoding="utf-8"
    ) as patch_file:
        patch_rows = list(csv.DictReader(patch_file))
    assert len(patch_rows) == metadata["patch_response_rows"]
    assert {row["shift_direction"] for row in patch_rows} == {
        "positive",
        "negative",
        "zero",
    }
    assert any(
        row["split_role"] == "descriptive_only" for row in patch_rows
    )
    assert metadata["training_or_model_inference"] is False
    assert metadata["test_interpretation"] == "descriptive_only"
    assert metadata["split_roles"]["test"] == "descriptive_only"
    ElementTree.parse(output_dir / "signed_context_response.svg")
    saved_metadata = json.loads((output_dir / "run_metadata.json").read_text())
    assert saved_metadata["bootstrap_seed"] == 7


def test_zero_dose_directional_consistency_is_undefined(
    tmp_path: Path,
) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    _write_predictions(predictions_csv)
    output_dir = tmp_path / "signed"

    run_signed_context_response(
        predictions_csv,
        output_dir,
        split_names=("validation",),
        donor_modes=("random",),
        bootstrap_replicates=10,
    )

    with (output_dir / "signed_context_response.csv").open(
        newline="", encoding="utf-8"
    ) as metrics_file:
        rows = list(csv.DictReader(metrics_file))
    consistency = next(
        row for row in rows
        if row["donor_hospital"] == "all"
        and row["dose"] == "0.0"
        and row["label_group"] == "all"
        and row["model"] == "simclr"
        and row["metric"] == "directional_consistency_fraction"
    )
    assert consistency["estimate"] == ""
    assert consistency["ci_lower"] == ""
    assert consistency["ci_upper"] == ""
    assert consistency["valid_replicates"] == "0"


def test_signed_context_response_uses_shared_paired_parser(
    tmp_path: Path,
) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    rows = _write_predictions(predictions_csv)
    condition = next(
        row for row in rows
        if row["model"] == "cross-hospital"
        and row["split"] == "validation"
        and row["donor_mode"] == "random"
        and row["dose"] == 1.0
    )
    condition["donor_sample_id"] = int(condition["donor_sample_id"]) + 100
    with predictions_csv.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="not paired by donor_sample_id"):
        run_signed_context_response(
            predictions_csv,
            tmp_path / "signed",
            donor_modes=("random",),
            bootstrap_replicates=10,
        )


def test_shared_pair_reader_keeps_absolute_and_signed_shifts(
    tmp_path: Path,
) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    _write_predictions(predictions_csv)
    output_dir = tmp_path / "comparison"

    run_dose_response_comparison(
        predictions_csv,
        output_dir,
        split_names=("validation",),
        donor_modes=("random",),
        bootstrap_replicates=10,
    )

    with (output_dir / "paired_dose_response.csv").open(
        newline="", encoding="utf-8"
    ) as metrics_file:
        rows = list(csv.DictReader(metrics_file))
    full_dose = next(
        row for row in rows
        if row["donor_hospital"] == "all" and row["dose"] == "1.0"
    )
    assert float(full_dose["simclr_mean_abs_probability_change"]) == pytest.approx(
        0.1
    )


def test_signed_context_response_includes_balanced_model_contrasts(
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
    output_dir = tmp_path / "signed"

    metadata = run_signed_context_response(
        predictions_csv,
        output_dir,
        split_names=("validation",),
        donor_modes=("random",),
        bootstrap_replicates=10,
    )

    assert "cross_hospital_balanced_minus_baseline" in metadata["contrasts"]
    assert "cross_hospital_balanced_minus_cross_hospital" in metadata["contrasts"]
    with (output_dir / "signed_context_response.csv").open(
        newline="", encoding="utf-8"
    ) as metrics_file:
        rows = list(csv.DictReader(metrics_file))
    assert any(
        row["model"] == "cross_hospital_balanced_minus_cross_hospital"
        and row["metric"] == "mean_signed_shift"
        for row in rows
    )
