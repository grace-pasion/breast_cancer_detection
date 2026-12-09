from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from context_swap.context_instability import (
    _paired_patches,
    run_context_instability,
)
from context_swap.donor_instability_audit import run_donor_instability_audit
from context_swap.dose_response import PREDICTION_FIELDS


def _write_predictions(
    path: Path,
    *,
    misaligned_donor: bool = False,
    missing_donor: bool = False,
    donor_specific: bool = False,
    models: tuple[str, ...] = ("simclr", "cross-hospital"),
) -> None:
    labels = (0, 1, 0, 1)
    original_probabilities = (0.9, 0.9, 0.1, 0.1)
    context_probabilities = (0.1, 0.9, 0.1, 0.9)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        for split, source_hospital in (("validation", 1), ("test", 2)):
            for model in models:
                for sample_id, (label, original_probability) in enumerate(
                    zip(labels, original_probabilities, strict=True), start=1
                ):
                    slide_id = 10 if sample_id <= 2 else 11
                    writer.writerow(
                        {
                            "model": model,
                            "split": split,
                            "donor_mode": "original",
                            "dose": 0.0,
                            "actual_context_fraction": 0.0,
                            "sample_id": sample_id,
                            "slide_id": slide_id,
                            "hospital_id": source_hospital,
                            "label": label,
                            "probability": original_probability,
                        }
                    )
                    if missing_donor and split == "validation" and sample_id == 1:
                        continue
                    for donor_hospital in (0, 3):
                        donor_sample_id = sample_id * 100 + donor_hospital
                        context_probability = context_probabilities[sample_id - 1]
                        if donor_specific:
                            donor_probabilities = (
                                (0.1, 0.9, 0.1, 0.9)
                                if donor_hospital == 0
                                else original_probabilities
                            )
                            context_probability = donor_probabilities[sample_id - 1]
                        if (
                            misaligned_donor
                            and model == "cross-hospital"
                            and split == "validation"
                            and sample_id == 1
                            and donor_hospital == 0
                        ):
                            donor_sample_id += 1
                        writer.writerow(
                            {
                                "model": model,
                                "split": split,
                                "donor_mode": "random",
                                "donor_hospital": donor_hospital,
                                "donor_replicate": 0,
                                "dose": 1.0,
                                "actual_context_fraction": 1.0,
                                "sample_id": sample_id,
                                "slide_id": slide_id,
                                "donor_sample_id": donor_sample_id,
                                "donor_slide_id": donor_hospital * 10,
                                "hospital_id": source_hospital,
                                "label": label,
                                "probability": context_probability,
                            }
                        )


def test_context_instability_outputs_paired_risk_rankings_and_slide_intervals(
    tmp_path: Path,
) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    _write_predictions(predictions_csv)

    patches, donor_hospitals = _paired_patches(predictions_csv, ("validation", "test"))
    assert donor_hospitals == {"validation": [0, 3], "test": [0, 3]}
    assert len(patches) == 16
    simclr_patch = next(
        patch
        for patch in patches
        if patch.model == "simclr"
        and patch.split == "validation"
        and patch.sample_id == 1
    )
    assert simclr_patch.instability == pytest.approx(0.8)
    assert simclr_patch.context_count == 2

    outputs = run_context_instability(
        predictions_csv,
        tmp_path / "instability",
        bootstrap_replicates=12,
        seed=7,
    )
    with (tmp_path / "instability" / "instability_metrics.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        metrics = list(csv.DictReader(file))
    with (tmp_path / "instability" / "instability_vs_confidence.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        comparisons = list(csv.DictReader(file))
    with (tmp_path / "instability" / "per_patch_instability.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        patch_rows = list(csv.DictReader(file))
    metadata = json.loads(
        (tmp_path / "instability" / "run_metadata.json").read_text(encoding="utf-8")
    )

    simclr_validation = [
        row
        for row in metrics
        if row["model"] == "simclr" and row["split"] == "validation"
    ]
    confidence_risk = next(
        row
        for row in simclr_validation
        if row["ranking"] == "confidence"
        and row["metric"] == "selective_error_rate"
        and row["coverage"] == "0.50"
    )
    instability_risk = next(
        row
        for row in simclr_validation
        if row["ranking"] == "instability"
        and row["metric"] == "selective_error_rate"
        and row["coverage"] == "0.50"
    )
    aurc_difference = next(
        row
        for row in comparisons
        if row["model"] == "simclr"
        and row["split"] == "validation"
        and row["metric"] == "aurc"
    )
    assert float(confidence_risk["estimate"]) == pytest.approx(0.5)
    assert float(instability_risk["estimate"]) == pytest.approx(0.0)
    assert float(aurc_difference["estimate_difference"]) < 0
    assert {row["split_role"] for row in metrics if row["split"] == "validation"} == {
        "primary"
    }
    assert {row["split_role"] for row in metrics if row["split"] == "test"} == {
        "descriptive_only"
    }
    assert {int(row["valid_replicates"]) for row in metrics} == {12}
    assert len(patch_rows) == 16
    assert {row["donor_hospitals"] for row in patch_rows} == {"0;3"}
    assert outputs["training_or_model_inference"] is False
    assert metadata["paired_comparison"] == "instability ranking minus confidence ranking"


def test_paired_contexts_allow_patch_specific_donor_sample_ids(tmp_path: Path) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    _write_predictions(predictions_csv)

    patches, _ = _paired_patches(predictions_csv, ("validation",))

    assert len(patches) == 8
    assert len(
        {
            patch.sample_id
            for patch in patches
            if patch.model == "simclr" and patch.split == "validation"
        }
    ) == 4


def test_paired_contexts_reject_model_donor_misalignment(tmp_path: Path) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    _write_predictions(predictions_csv, misaligned_donor=True)

    with pytest.raises(ValueError, match="Model donor contexts are not paired"):
        _paired_patches(predictions_csv, ("validation",))


def test_paired_contexts_reject_incomplete_donor_hospital_coverage(
    tmp_path: Path,
) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    _write_predictions(predictions_csv, missing_donor=True)

    with pytest.raises(ValueError, match="does not have contexts"):
        _paired_patches(predictions_csv, ("validation",))


def test_donor_instability_audit_detects_donor_specific_and_conditional_signal(
    tmp_path: Path,
) -> None:
    predictions_csv = tmp_path / "predictions.csv"
    _write_predictions(predictions_csv, donor_specific=True)

    patches, _ = _paired_patches(predictions_csv, ("validation",))
    sample_one = next(
        patch
        for patch in patches
        if patch.model == "simclr" and patch.sample_id == 1
    )
    assert dict(sample_one.donor_instabilities) == pytest.approx({0: 0.8, 3: 0.0})

    output_dir = tmp_path / "donor-audit"
    metadata = run_donor_instability_audit(
        predictions_csv,
        output_dir,
        split_names=("validation",),
        bootstrap_replicates=12,
        seed=7,
    )
    with (output_dir / "donor_instability_metrics.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        metrics = list(csv.DictReader(file))
    with (output_dir / "confidence_stratified_auc.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        conditional = list(csv.DictReader(file))

    donor_zero_aurc = next(
        row
        for row in metrics
        if row["model"] == "simclr"
        and row["split"] == "validation"
        and row["instability_source"] == "donor_0"
        and row["ranking"] == "instability"
        and row["metric"] == "aurc"
    )
    donor_three_aurc = next(
        row
        for row in metrics
        if row["model"] == "simclr"
        and row["split"] == "validation"
        and row["instability_source"] == "donor_3"
        and row["ranking"] == "instability"
        and row["metric"] == "aurc"
    )
    donor_zero_auc = next(
        row
        for row in conditional
        if row["model"] == "simclr"
        and row["instability_source"] == "donor_0"
        and row["confidence_lower"] == "0.90"
    )
    donor_three_auc = next(
        row
        for row in conditional
        if row["model"] == "simclr"
        and row["instability_source"] == "donor_3"
        and row["confidence_lower"] == "0.90"
    )
    assert float(donor_zero_aurc["estimate"]) < float(donor_three_aurc["estimate"])
    assert float(donor_zero_auc["estimate_auc"]) == pytest.approx(1.0)
    assert float(donor_three_auc["estimate_auc"]) == pytest.approx(0.5)
    assert {row["status"] for row in conditional} <= {
        "ok",
        "insufficient_class_variation",
    }
    assert metadata["training_or_model_inference"] is False


def test_context_analyses_accept_cross_hospital_balanced_variant(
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

    instability_dir = tmp_path / "instability-balanced"
    instability_metadata = run_context_instability(
        predictions_csv,
        instability_dir,
        split_names=("validation",),
        bootstrap_replicates=10,
    )
    assert instability_metadata["models"] == list(models)
    with (instability_dir / "instability_metrics.csv").open(
        newline="", encoding="utf-8"
    ) as metrics_file:
        instability_rows = list(csv.DictReader(metrics_file))
    assert any(row["model"] == "cross-hospital-balanced" for row in instability_rows)

    audit_dir = tmp_path / "donor-audit-balanced"
    audit_metadata = run_donor_instability_audit(
        predictions_csv,
        audit_dir,
        split_names=("validation",),
        bootstrap_replicates=10,
    )
    assert audit_metadata["models"] == list(models)
    with (audit_dir / "donor_instability_metrics.csv").open(
        newline="", encoding="utf-8"
    ) as metrics_file:
        audit_rows = list(csv.DictReader(metrics_file))
    assert any(row["model"] == "cross-hospital-balanced" for row in audit_rows)
