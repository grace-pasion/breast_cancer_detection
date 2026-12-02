from __future__ import annotations

import csv
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

from context_swap.selective_prediction import (
    COVERAGES,
    _group_slide_indices,
    _harmonic_numbers,
    _prepare_selective_predictions,
    _sample_slide_weights,
    _weighted_selective_statistics,
    run_selective_prediction,
    selective_statistics,
)


def _write_run(run_dir: Path, misaligned: bool = False) -> None:
    labels = np.asarray([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
    hospitals = np.asarray([1, 1, 1, 1, 4, 4, 4, 4], dtype=np.int64)
    slides = np.asarray([10, 10, 11, 11, 40, 40, 41, 41], dtype=np.int64)
    baseline_probabilities = np.asarray([0.1, 0.9, 0.2, 0.8] * 2)
    simclr_probabilities = np.asarray([0.9, 0.9, 0.2, 0.8] * 2)
    experiments = {}
    for model, probabilities in (
        ("baseline", baseline_probabilities),
        ("simclr", simclr_probabilities),
    ):
        model_dir = run_dir / model
        model_dir.mkdir(parents=True, exist_ok=True)
        experiments[model] = {}
        for split in ("validation", "test"):
            path = model_dir / f"{model}-{split}-predictions.npz"
            sample_ids = np.arange(len(labels), dtype=np.int64)
            sample_hospitals = hospitals.copy()
            sample_slides = slides.copy()
            sample_labels = labels.copy()
            if misaligned and model == "simclr":
                sample_ids = sample_ids[::-1].copy()
            np.savez(
                path,
                sample_ids=sample_ids,
                hospital_ids=sample_hospitals,
                slide_ids=sample_slides,
                labels=sample_labels,
                probabilities=probabilities,
            )
            experiments[model][split] = {
                "predictions_file": str(path.relative_to(run_dir))
            }
    (run_dir / "results.json").write_text(
        json.dumps({"seed": 17, "experiments": experiments}),
        encoding="utf-8",
    )


def test_selective_statistics_averages_tied_confidence() -> None:
    stats = selective_statistics(
        np.asarray([0, 1]),
        np.asarray([0.8, 0.8]),
        coverages=(0.5, 1.0),
    )

    assert stats["risk_by_coverage"] == pytest.approx({0.5: 0.5, 1.0: 0.5})
    assert stats["aurc"] == pytest.approx(0.5)


def test_selective_statistics_perfect_predictions_have_zero_risk() -> None:
    stats = selective_statistics(
        np.asarray([0, 1, 0, 1]),
        np.asarray([0.1, 0.9, 0.4, 0.6]),
        coverages=(0.5, 0.9, 1.0),
    )

    assert all(value == 0 for value in stats["risk_by_coverage"].values())
    assert stats["aurc"] == 0


def test_precomputed_bootstrap_sampler_resamples_whole_slides_within_hospital() -> None:
    data = {
        "hospital_ids": np.asarray([1, 1, 1, 4, 4, 4, 4]),
        "slide_ids": np.asarray([10, 10, 11, 40, 41, 41, 41]),
    }
    slide_groups = _group_slide_indices(data)
    sample_weights = _sample_slide_weights(slide_groups, np.random.default_rng(7))

    for hospital_id in (1, 4):
        slide_ids = data["slide_ids"][data["hospital_ids"] == hospital_id]
        hospital_slides = np.unique(slide_ids)
        draw_counts = []
        for slide_id in hospital_slides:
            slide_indices = np.flatnonzero(
                (data["hospital_ids"] == hospital_id) & (data["slide_ids"] == slide_id)
            )
            counts = set(sample_weights[slide_indices])
            assert len(counts) == 1
            draw_counts.append(counts.pop())
        assert sum(draw_counts) == len(hospital_slides)


def test_weighted_bootstrap_metrics_match_expanded_slide_draws() -> None:
    labels = np.asarray([0, 1, 1, 0])
    probabilities = np.asarray([0.8, 0.9, 0.4, 0.7])
    weights = np.asarray([2, 0, 1, 3])
    prepared = _prepare_selective_predictions(labels, probabilities)
    weighted = _weighted_selective_statistics(
        prepared,
        weights,
        (0.25, 0.5, 1.0),
        _harmonic_numbers(int(weights.sum())),
    )
    expanded = selective_statistics(
        np.repeat(labels, weights),
        np.repeat(probabilities, weights),
        (0.25, 0.5, 1.0),
    )

    assert weighted["risk_by_coverage"] == pytest.approx(expanded["risk_by_coverage"])
    assert weighted["aurc"] == pytest.approx(expanded["aurc"])


@pytest.mark.parametrize(
    ("labels", "probabilities", "coverages", "message"),
    [
        (np.asarray([]), np.asarray([]), (0.5,), "equal, non-zero lengths"),
        (np.asarray([0, 2]), np.asarray([0.1, 0.9]), (0.5,), "binary"),
        (np.asarray([0, 1]), np.asarray([0.1, np.nan]), (0.5,), r"\[0, 1\]"),
        (np.asarray([0, 1]), np.asarray([0.1, 0.9]), (0.0,), r"\(0, 1\]"),
    ],
)
def test_selective_statistics_rejects_invalid_inputs(
    labels: np.ndarray,
    probabilities: np.ndarray,
    coverages: tuple[float, ...],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        selective_statistics(labels, probabilities, coverages)


def test_run_selective_prediction_writes_paired_slide_bootstrap_outputs(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_run(run_dir)
    output_dir = tmp_path / "selective-prediction"

    outputs = run_selective_prediction(
        run_dir,
        output_dir,
        models=("baseline", "simclr"),
        bootstrap_replicates=12,
        seed=7,
    )

    with outputs["selective_metrics"].open(newline="", encoding="utf-8") as file:
        metrics = list(csv.DictReader(file))
    with outputs["paired_comparisons"].open(newline="", encoding="utf-8") as file:
        comparisons = list(csv.DictReader(file))
    metadata = json.loads(outputs["metadata"].read_text(encoding="utf-8"))
    ElementTree.parse(outputs["risk_coverage_figure"])

    assert len(metrics) == 2 * 2 * 2 * (len(COVERAGES) + 1)
    assert len(comparisons) == 2 * 2 * (len(COVERAGES) + 1)
    assert {row["hospital_id"] for row in metrics} == {"1", "4"}
    assert {int(row["valid_replicates"]) for row in metrics} == {12}
    assert {int(row["valid_replicates"]) for row in comparisons} == {12}
    assert metadata["training_performed"] is False
    assert metadata["bootstrap_unit"].startswith("whole slides")
    assert metadata["test_usage"].startswith("descriptive")
    simclr_full_coverage = next(
        row
        for row in metrics
        if row["model"] == "simclr"
        and row["split"] == "validation"
        and row["hospital_id"] == "1"
        and row["metric"] == "selective_error_rate"
        and row["coverage"] == "1.00"
    )
    assert float(simclr_full_coverage["estimate"]) == pytest.approx(0.25)
    assert "hospital 1" in outputs["risk_coverage_figure"].read_text(encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_selective_prediction(
            run_dir,
            output_dir,
            models=("baseline", "simclr"),
            bootstrap_replicates=2,
        )


def test_run_selective_prediction_rejects_unaligned_models(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_run(run_dir, misaligned=True)

    with pytest.raises(ValueError, match="Unaligned sample_ids"):
        run_selective_prediction(
            run_dir,
            tmp_path / "selective-prediction",
            models=("baseline", "simclr"),
            splits=("validation",),
            bootstrap_replicates=2,
        )
