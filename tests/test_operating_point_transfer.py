from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from context_swap import operating_point_transfer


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


def _make_run(run_dir: Path, misaligned: bool = False) -> Path:
    run_dir.mkdir()
    labels = np.tile(np.asarray([0, 1, 0, 1], dtype=np.int64), 4)
    base_probabilities = np.tile(np.asarray([0.1, 0.9, 0.2, 0.8]), 4)
    models = {
        "baseline": base_probabilities,
        "simclr": np.tile(np.asarray([0.8, 0.9, 0.2, 0.7]), 4),
        "cross-hospital": np.tile(np.asarray([0.3, 0.6, 0.1, 0.95]), 4),
    }
    experiments = {}
    for model, probabilities in models.items():
        model_dir = run_dir / model
        model_dir.mkdir()
        experiments[model] = {}
        for split, hospital_id, slide_id, sample_id in (
            ("validation", 1, 10, 0),
            ("test", 2, 20, 100),
        ):
            path = model_dir / f"{model}-{split}.npz"
            sample_ids = np.arange(sample_id, sample_id + len(labels), dtype=np.int64)
            if misaligned and model == "simclr" and split == "validation":
                sample_ids = sample_ids[::-1].copy()
            _write_predictions(
                path,
                hospital_id,
                slide_id,
                sample_id,
                labels,
                probabilities,
            )
            if misaligned and model == "simclr" and split == "validation":
                with np.load(path) as archive:
                    values = {key: archive[key] for key in archive.files}
                values["sample_ids"] = sample_ids
                np.savez_compressed(path, **values)
            experiments[model][split] = {
                "predictions_file": str(path.relative_to(run_dir))
            }

    (run_dir / "results.json").write_text(
        json.dumps(
            {
                "dataset": "Camelyon17-WILDS",
                "complete": True,
                "seed": 42,
                "experiments": experiments,
            }
        ),
        encoding="utf-8",
    )
    return run_dir


def test_threshold_meets_target_and_includes_ties() -> None:
    labels = np.asarray([0, 1, 1, 1, 1])
    probabilities = np.asarray([0.7, 0.2, 0.8, 0.8, 0.9])

    threshold = operating_point_transfer._select_threshold(
        labels,
        probabilities,
        target_sensitivity=0.5,
    )
    metrics = operating_point_transfer._operating_metrics(
        labels,
        probabilities,
        threshold,
    )

    assert threshold == pytest.approx(0.8)
    assert metrics["sensitivity"] == pytest.approx(0.75)
    assert metrics["true_positive"] == 3


@pytest.mark.parametrize("target", [0.0, -0.1, 1.01, float("nan")])
def test_threshold_rejects_invalid_sensitivity_target(target: float) -> None:
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        operating_point_transfer._select_threshold(
            np.asarray([0, 1]),
            np.asarray([0.2, 0.8]),
            target,
        )


def test_operating_point_transfer_refits_validation_thresholds_in_paired_bootstrap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = _make_run(tmp_path / "run")
    output_dir = tmp_path / "operating-point-transfer"
    original_read = operating_point_transfer._read_predictions
    reads: list[str] = []

    def recording_read(
        input_run: Path,
        experiment: dict[str, object],
        split_name: str,
    ) -> dict[str, np.ndarray]:
        reads.append(split_name)
        return original_read(input_run, experiment, split_name)

    monkeypatch.setattr(operating_point_transfer, "_read_predictions", recording_read)
    outputs = operating_point_transfer.analyze_operating_point_transfer(
        run_dir,
        output_dir,
        target_sensitivity=0.75,
        bootstrap_replicates=20,
        seed=7,
    )

    assert reads == ["validation"] * 3 + ["test"] * 3
    with outputs["metrics"].open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert {row["model"] for row in rows} == {
        "baseline",
        "simclr",
        "cross-hospital",
    }
    for row in rows:
        assert float(row["validation_sensitivity"]) >= 0.75
        assert int(row["valid_bootstrap_replicates"]) == 20
        assert int(row["requested_bootstrap_replicates"]) == 20
        assert (
            int(row["test_true_positive"])
            + int(row["test_false_positive"])
            + int(row["test_true_negative"])
            + int(row["test_false_negative"])
            == int(row["test_sample_count"])
        )
        assert float(row["test_sensitivity_ci_lower"]) <= float(
            row["test_sensitivity_ci_upper"]
        )

    with outputs["paired_differences"].open(newline="", encoding="utf-8") as file:
        comparisons = list(csv.DictReader(file))
    assert len(comparisons) == 2 * len(operating_point_transfer.RATE_METRICS)
    assert {row["reference_model"] for row in comparisons} == {"baseline"}
    assert {int(row["valid_bootstrap_replicates"]) for row in comparisons} == {20}

    metadata = json.loads(outputs["metadata"].read_text(encoding="utf-8"))
    assert metadata["validation_thresholds_fitted_before_test_predictions_loaded"] is True
    assert metadata["test_labels_used_to_select_threshold"] is False
    assert metadata["training_performed"] is False
    assert metadata["bootstrap"]["validation_threshold_refit_each_replicate"] is True


def test_operating_point_transfer_rejects_unaligned_validation_models(
    tmp_path: Path,
) -> None:
    run_dir = _make_run(tmp_path / "run", misaligned=True)

    with pytest.raises(ValueError, match="Unaligned sample_ids"):
        operating_point_transfer.analyze_operating_point_transfer(
            run_dir,
            tmp_path / "operating-point-transfer",
            bootstrap_replicates=2,
        )
