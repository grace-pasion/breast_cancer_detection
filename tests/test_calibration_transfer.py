from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from context_swap import calibration_transfer


def _write_predictions(
    path: Path,
    hospital_id: int,
    first_slide_id: int,
    first_sample_id: int,
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    sample_count = len(labels)
    np.savez_compressed(
        path,
        sample_ids=np.arange(first_sample_id, first_sample_id + sample_count),
        hospital_ids=np.full(sample_count, hospital_id, dtype=np.int64),
        slide_ids=np.repeat(
            np.arange(first_slide_id, first_slide_id + sample_count // 4),
            4,
        ),
        labels=labels,
        probabilities=probabilities,
    )


def _make_run(run_dir: Path) -> Path:
    run_dir.mkdir()
    labels = np.tile(np.array([0, 1, 0, 1], dtype=np.int64), 4)
    probabilities = np.tile(np.array([0.05, 0.95, 0.25, 0.75]), 4)
    _write_predictions(
        run_dir / "model-validation.npz",
        hospital_id=1,
        first_slide_id=10,
        first_sample_id=0,
        labels=labels,
        probabilities=probabilities,
    )
    _write_predictions(
        run_dir / "model-test.npz",
        hospital_id=2,
        first_slide_id=20,
        first_sample_id=100,
        labels=1 - labels,
        probabilities=probabilities,
    )
    (run_dir / "results.json").write_text(
        json.dumps(
            {
                "dataset": "Camelyon17-WILDS",
                "complete": True,
                "seed": 42,
                "experiments": {
                    "model-a": {
                        "validation": {
                            "predictions_file": "model-validation.npz",
                        },
                        "test": {
                            "predictions_file": "model-test.npz",
                        },
                    },
                    "model-b": {
                        "validation": {
                            "predictions_file": "model-validation.npz",
                        },
                        "test": {
                            "predictions_file": "model-test.npz",
                        },
                    }
                },
            }
        )
    )
    return run_dir


def test_temperature_fit_uses_validation_before_test_is_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = _make_run(tmp_path / "run")
    output_dir = tmp_path / "calibration-transfer"
    original_read = calibration_transfer._read_predictions
    reads: list[str] = []

    def recording_read(
        input_run: Path,
        experiment: dict[str, object],
        split_name: str,
    ) -> dict[str, np.ndarray]:
        reads.append(split_name)
        return original_read(input_run, experiment, split_name)

    monkeypatch.setattr(calibration_transfer, "_read_predictions", recording_read)

    outputs = calibration_transfer.analyze_calibration_transfer(
        run_dir,
        output_dir,
        bootstrap_replicates=20,
        seed=7,
    )

    assert reads == ["validation", "validation", "test", "test"]
    with outputs["metrics"].open(newline="") as stream:
        metrics = {row["metric"]: row for row in csv.DictReader(stream)}
    assert set(metrics) == {
        "auroc",
        "auprc",
        "brier_score",
        "negative_log_likelihood",
        "expected_calibration_error",
    }
    for metric in ("auroc", "auprc"):
        assert metrics[metric]["raw_test_value"] == metrics[metric][
            "validation_calibrated_test_value"
        ]
        assert float(metrics[metric]["calibrated_minus_raw"]) == 0.0
    assert all(int(row["valid_bootstrap_replicates"]) == 20 for row in metrics.values())

    with outputs["calibrators"].open(newline="") as stream:
        calibrators = list(csv.DictReader(stream))
    assert len(calibrators) == 2
    calibrator = calibrators[0]
    assert 0 < float(calibrator["temperature"]) < 1
    assert float(calibrator["validation_fitted_nll"]) < float(
        calibrator["validation_raw_nll"]
    )

    metadata = json.loads(outputs["metadata"].read_text())
    assert metadata["test_labels_used_for_calibration"] is False
    assert metadata["test_predictions_loaded_after_all_calibrators_were_fitted"] is True
    with outputs["reliability_bins"].open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 40


def test_temperature_scaling_preserves_probability_order() -> None:
    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    probabilities = np.array([0.1, 0.3, 0.6, 0.9])

    temperature, raw_nll, fitted_nll = calibration_transfer._fit_temperature(
        labels, probabilities
    )
    calibrated = calibration_transfer._apply_temperature(probabilities, temperature)

    assert temperature > 0
    assert fitted_nll < raw_nll
    assert np.array_equal(np.argsort(probabilities), np.argsort(calibrated))


def test_validation_fit_requires_both_classes() -> None:
    with pytest.raises(ValueError, match="both binary classes"):
        calibration_transfer._fit_temperature(
            np.ones(4, dtype=np.int64),
            np.array([0.2, 0.4, 0.6, 0.8]),
        )


def test_slide_bootstrap_weights_keep_each_slide_together() -> None:
    prediction_data = {
        "hospital_ids": np.array([1, 1, 1, 1, 2, 2, 2, 2]),
        "slide_ids": np.array([10, 10, 11, 11, 20, 20, 21, 21]),
    }
    slide_pairs, group_indices = calibration_transfer._slide_group_indices(prediction_data)

    weights = calibration_transfer._bootstrap_weights(
        slide_pairs,
        group_indices,
        np.random.default_rng(42),
    )

    assert weights[0] == weights[1]
    assert weights[2] == weights[3]
    assert weights[4] == weights[5]
    assert weights[6] == weights[7]
    assert weights[:4].sum() == 4
    assert weights[4:].sum() == 4
