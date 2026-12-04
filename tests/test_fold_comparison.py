from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from context_swap.fold_comparison import compare_validation_folds


def _write_run(
    run_dir: Path,
    hospital_id: int,
    seed: int,
    experiment_names: tuple[str, ...] = ("baseline", "cross-hospital"),
) -> None:
    run_dir.mkdir()
    experiments = {}
    labels = np.asarray([0, 0, 1, 1, 0, 1], dtype=np.int8)
    sample_ids = np.arange(len(labels), dtype=np.int64)
    slide_ids = np.asarray([10, 10, 10, 20, 20, 20], dtype=np.int64)
    hospital_ids = np.full(len(labels), hospital_id, dtype=np.int64)
    baseline = np.asarray([0.2, 0.8, 0.3, 0.7, 0.4, 0.6], dtype=np.float32)
    cross_hospital = np.asarray([0.1, 0.2, 0.8, 0.9, 0.3, 0.7], dtype=np.float32)

    for name in experiment_names:
        prediction_file = f"{name}-validation.npz"
        probabilities = baseline if name == "baseline" else cross_hospital
        np.savez_compressed(
            run_dir / prediction_file,
            sample_ids=sample_ids,
            hospital_ids=hospital_ids,
            slide_ids=slide_ids,
            labels=labels,
            probabilities=probabilities,
        )
        experiments[name] = {
            "validation": {"predictions_file": prediction_file},
            "test": {"predictions_file": "intentionally-not-created.npz"},
        }
    (run_dir / "results.json").write_text(
        json.dumps(
            {
                "dataset": "Camelyon17-WILDS",
                "seed": seed,
                "complete": True,
                "experiments": experiments,
            }
        )
    )


def test_compare_validation_folds_reports_separate_metrics_and_never_reads_test(
    tmp_path: Path,
) -> None:
    first_run = tmp_path / "hospital-1"
    second_run = tmp_path / "hospital-4"
    _write_run(first_run, hospital_id=1, seed=42)
    _write_run(second_run, hospital_id=4, seed=43)
    first_results_path = first_run / "results.json"
    first_results = json.loads(first_results_path.read_text())
    first_results["experiments"]["fold-specific-only"] = {
        "validation": {"predictions_file": "missing-validation.npz"},
        "test": {"predictions_file": "missing-test.npz"},
    }
    first_results_path.write_text(json.dumps(first_results))

    outputs = compare_validation_folds(
        [first_run, second_run],
        tmp_path / "comparison",
        bootstrap_replicates=10,
        seed=7,
    )

    metrics = list(csv.DictReader(outputs["validation_metrics"].open()))
    differences = list(csv.DictReader(outputs["paired_validation_differences"].open()))
    directions = list(csv.DictReader(outputs["direction_consistency"].open()))
    assert {row["validation_hospital"] for row in metrics} == {"1", "4"}
    assert len(metrics) == 2 * 2 * 3
    assert len(differences) == 2 * 3
    auroc = next(
        row
        for row in differences
        if row["validation_hospital"] == "1"
        and row["metric"] == "auroc"
    )
    assert float(auroc["difference"]) > 0
    assert auroc["bootstrap_replicates"] == "10"
    auroc_direction = next(
        row
        for row in directions
        if row["comparison"] == "cross-hospital" and row["metric"] == "auroc"
    )
    assert auroc_direction["same_direction"] == "True"
    metadata = json.loads(outputs["metadata"].read_text())
    assert metadata["validation_only"] is True
    assert metadata["test_predictions_loaded"] is False
    assert metadata["cross_fold_pooled_estimate"] is False
    assert metadata["excluded_experiments_by_fold"] == [
        {"validation_hospital": 1, "experiments": ["fold-specific-only"]},
        {"validation_hospital": 4, "experiments": []},
    ]
    assert all(path.is_file() for path in outputs.values())


def test_compare_validation_folds_requires_distinct_hospitals_and_common_baseline(
    tmp_path: Path,
) -> None:
    first_run = tmp_path / "first"
    second_run = tmp_path / "second"
    _write_run(first_run, hospital_id=1, seed=42)
    _write_run(second_run, hospital_id=1, seed=43)
    with pytest.raises(ValueError, match="distinct validation hospital"):
        compare_validation_folds(
            [first_run, second_run],
            tmp_path / "duplicate-hospital",
            bootstrap_replicates=2,
        )

    other_run = tmp_path / "other-condition"
    _write_run(other_run, hospital_id=4, seed=43, experiment_names=("simclr",))
    with pytest.raises(ValueError, match="share the baseline"):
        compare_validation_folds(
            [first_run, other_run],
            tmp_path / "no-common-baseline",
            bootstrap_replicates=2,
        )


def test_compare_validation_folds_rejects_misaligned_shared_predictions(
    tmp_path: Path,
) -> None:
    first_run = tmp_path / "hospital-1"
    second_run = tmp_path / "hospital-4"
    _write_run(first_run, hospital_id=1, seed=42)
    _write_run(second_run, hospital_id=4, seed=43)
    prediction_path = second_run / "cross-hospital-validation.npz"
    with np.load(prediction_path) as artifact:
        arrays = {key: artifact[key] for key in artifact.files}
    arrays["sample_ids"] = arrays["sample_ids"] + 1
    np.savez_compressed(prediction_path, **arrays)

    with pytest.raises(ValueError, match="Unaligned sample_ids"):
        compare_validation_folds(
            [first_run, second_run],
            tmp_path / "misaligned-comparison",
            bootstrap_replicates=2,
        )
