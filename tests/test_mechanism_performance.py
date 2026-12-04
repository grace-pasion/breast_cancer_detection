from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest

from context_swap.mechanism_performance import run_mechanism_performance
from context_swap.metrics import signed_logit_change


def _write_pairs(path: Path, variant: str, offset: float = 0.0) -> None:
    fields = (
        "variant",
        "sample_id",
        "slide_id",
        "source_hospital",
        "label",
        "donor_hospital",
        "donor_sample_id",
        "original_probability",
        "swapped_probability",
    )
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for sample_id, (slide_id, label, probability) in enumerate(
            ((10, 0, 0.1), (10, 1, 0.9), (11, 0, 0.2), (11, 1, 0.8))
        ):
            for donor_hospital in (0, 3):
                writer.writerow(
                    {
                        "variant": variant,
                        "sample_id": sample_id,
                        "slide_id": slide_id,
                        "source_hospital": 1,
                        "label": label,
                        "donor_hospital": donor_hospital,
                        "donor_sample_id": 1000 + sample_id * 10 + donor_hospital,
                        "original_probability": probability,
                        "swapped_probability": min(0.99, max(0.01, probability + offset)),
                    }
                )


def test_mechanism_performance_outputs_paired_slide_bootstrap(
    tmp_path: Path,
) -> None:
    simclr_pairs = tmp_path / "simclr.csv"
    cross_pairs = tmp_path / "cross.csv"
    _write_pairs(simclr_pairs, "simclr-frozen", offset=0.1)
    _write_pairs(cross_pairs, "cross-hospital-frozen", offset=-0.05)
    output_dir = tmp_path / "performance"

    metadata = run_mechanism_performance(
        simclr_pairs,
        cross_pairs,
        output_dir,
        bootstrap_replicates=25,
        seed=7,
    )

    with (output_dir / "performance_metrics.csv").open(newline="") as file:
        metrics = list(csv.DictReader(file))
    with (output_dir / "paired_metric_changes.csv").open(newline="") as file:
        changes = list(csv.DictReader(file))
    with (output_dir / "directional_context_bias.csv").open(newline="") as file:
        directional = list(csv.DictReader(file))
    saved_metadata = json.loads((output_dir / "run_metadata.json").read_text())

    original_auroc = next(
        row
        for row in metrics
        if row["variant"] == "simclr-frozen"
        and row["condition"] == "original"
        and row["metric"] == "auroc"
    )
    assert float(original_auroc["estimate"]) == pytest.approx(1.0)
    assert int(original_auroc["valid_replicates"]) == 25
    assert {row["condition"] for row in metrics} == {
        "original",
        "donor_hospital_0",
        "donor_hospital_3",
        "swapped_all_donors",
    }
    assert any(
        row["contrast"] == "cross-hospital-frozen_minus_simclr-frozen"
        and row["reference_condition"] == "simclr-frozen:original"
        and row["metric"] == "brier_score"
        for row in changes
    )
    assert metadata["paired"] is True
    assert metadata["bootstrap_replicates"] == 25
    assert saved_metadata["bootstrap_unit"].startswith("whole validation slides")
    assert len(directional) == 16
    cross_hospital_probability_change = next(
        row
        for row in directional
        if row["variant"] == "cross-hospital-frozen"
        and row["donor_hospital"] == "3"
        and row["source_label"] == "1"
        and row["metric"] == "signed_probability_change"
    )
    assert float(cross_hospital_probability_change["estimate"]) == pytest.approx(-0.05)
    assert float(cross_hospital_probability_change["ci_95_lower"]) == pytest.approx(-0.05)
    assert float(cross_hospital_probability_change["ci_95_upper"]) == pytest.approx(-0.05)
    assert int(cross_hospital_probability_change["valid_replicates"]) == 25
    cross_hospital_logit_change = next(
        row
        for row in directional
        if row["variant"] == "cross-hospital-frozen"
        and row["donor_hospital"] == "3"
        and row["source_label"] == "1"
        and row["metric"] == "signed_logit_change"
    )
    expected_logit_change = (
        signed_logit_change(0.9, 0.85) + signed_logit_change(0.8, 0.75)
    ) / 2
    assert float(cross_hospital_logit_change["estimate"]) == pytest.approx(
        expected_logit_change
    )
    assert float(cross_hospital_logit_change["estimate"]) < 0
    assert saved_metadata["directional_context_bias"]["logit_clip_epsilon"] == 1e-7

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_mechanism_performance(simclr_pairs, cross_pairs, output_dir)


def test_signed_logit_change_handles_probability_endpoints() -> None:
    change = signed_logit_change(0.0, 1.0)

    assert math.isfinite(change)
    assert change > 0
    assert signed_logit_change(1.0, 0.0) == pytest.approx(-change)


def test_mechanism_performance_rejects_misaligned_donor_pairs(tmp_path: Path) -> None:
    simclr_pairs = tmp_path / "simclr.csv"
    cross_pairs = tmp_path / "cross.csv"
    _write_pairs(simclr_pairs, "simclr-frozen")
    _write_pairs(cross_pairs, "cross-hospital-frozen")
    rows = list(csv.DictReader(cross_pairs.open()))
    rows[0]["donor_sample_id"] = "different-donor"
    with cross_pairs.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="aligned donor pairs"):
        run_mechanism_performance(
            simclr_pairs,
            cross_pairs,
            tmp_path / "performance",
            bootstrap_replicates=5,
        )
