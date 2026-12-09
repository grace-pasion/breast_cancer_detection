from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from context_swap.analysis_completeness import (
    ANALYSES,
    BALANCED_MODEL,
    REQUIRED_MODELS,
    check_manifest,
    main,
)


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_analysis_bundle(root: Path) -> Path:
    run_dir = root / "balanced-run"
    run_dir.mkdir()
    experiments: dict[str, dict[str, dict[str, Any]]] = {}
    for model in REQUIRED_MODELS:
        experiments[model] = {}
        for split in ("validation", "test"):
            prediction_path = run_dir / model / f"{split}.npz"
            prediction_path.parent.mkdir(parents=True, exist_ok=True)
            prediction_path.write_bytes(b"test artifact")
            experiments[model][split] = {
                "predictions_file": prediction_path.relative_to(run_dir).as_posix(),
                "auroc": 0.75,
            }
    results_path = run_dir / "results.json"
    results_path.write_text(json.dumps({"seed": 42, "experiments": experiments}), encoding="utf-8")
    checkpoint = run_dir / BALANCED_MODEL / f"{BALANCED_MODEL}-classifier.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_bytes(b"test checkpoint")

    analysis_dirs: dict[str, str] = {}
    for requirement in ANALYSES:
        directory = root / requirement.key
        directory.mkdir()
        analysis_dirs[requirement.key] = directory.name
        if requirement.key == "performance-summary":
            seed_rows = [
                {"seed": 42, "experiment": model, "split": split, "metric": "auroc"}
                for model in REQUIRED_MODELS
                for split in ("validation", "test")
            ]
            _write_csv(directory / "metrics_by_seed.csv", list(seed_rows[0]), seed_rows)
            summary_rows = [
                {"experiment": row["experiment"], "split": row["split"], "metric": row["metric"]}
                for row in seed_rows
            ]
            _write_csv(
                directory / "metrics_summary.csv",
                ["experiment", "split", "metric"],
                summary_rows,
            )
            hospital_rows = [
                {
                    "experiment": model,
                    "split": split,
                    "hospital_id": 1 if split == "validation" else 2,
                }
                for model in REQUIRED_MODELS
                for split in ("validation", "test")
            ]
            _write_csv(
                directory / "hospital_metrics_summary.csv",
                list(hospital_rows[0]),
                hospital_rows,
            )
            contrast_rows = [
                {"reference": reference, "comparison": BALANCED_MODEL, "split": split}
                for reference in ("baseline", "cross-hospital")
                for split in ("validation", "test")
            ]
            _write_csv(
                directory / "paired_differences.csv",
                list(contrast_rows[0]),
                contrast_rows,
            )
            (directory / "analysis-report.html").write_text("<html/>", encoding="utf-8")
            continue

        metadata: dict[str, Any] = {}
        if requirement.analysis is not None:
            metadata["analysis"] = requirement.analysis
        if requirement.key != "calibration-transfer":
            metadata["models"] = list(requirement.models)
        if requirement.key == "dose-response":
            metadata["models"] = [
                {
                    "variant": model,
                    "checkpoint": str((run_dir / model / f"{model}-classifier.pt").resolve()),
                }
                for model in requirement.models
            ]
            metadata["splits"] = {"split_type": "official"}
        if requirement.key == "representation-probes":
            metadata.pop("models")
            metadata["checkpoints"] = [
                {
                    "model": model,
                    "path": str((run_dir / model / f"{model}-classifier.pt").resolve()),
                    "training_seed": 42,
                }
                for model in requirement.models
            ]
            metadata["seed"] = 42
            metadata["analysis_split"] = "official training split only"
            metadata["validation_accessed"] = False
            metadata["test_accessed"] = False
        elif not requirement.uses_dose_predictions:
            metadata["training_seed"] = 42
        if requirement.key == "dose-response":
            metadata["evaluated_splits"] = list(requirement.splits)
        elif requirement.splits != ("training",):
            if requirement.key in ("calibration-transfer", "operating-point-transfer"):
                metadata["validation_hospital"] = 1
                metadata["test_hospital"] = 2
            elif requirement.splits == ("validation",):
                metadata["split"] = "validation"
            else:
                metadata["splits"] = list(requirement.splits)
        if requirement.key == "calibration-transfer":
            metadata["test_labels_used_for_calibration"] = False
            metadata["test_predictions_loaded_after_all_calibrators_were_fitted"] = True
        if requirement.key == "operating-point-transfer":
            metadata["validation_hospital"] = 1
            metadata["test_hospital"] = 2
            metadata["target_validation_sensitivity"] = 0.95
            metadata["validation_thresholds_fitted_before_test_predictions_loaded"] = True
            metadata["test_labels_used_to_select_threshold"] = False
        if requirement.key == "selective-prediction":
            metadata["hospital_ids_by_split"] = {"validation": [1], "test": [2]}
        if requirement.donor_modes:
            metadata["donor_modes"] = list(requirement.donor_modes)
        if requirement.uses_dose_predictions:
            metadata["input_predictions_csv"] = str(
                (root / "dose-response" / "predictions.csv").resolve()
            )
        if requirement.key in (
            "calibration-transfer",
            "operating-point-transfer",
            "selective-prediction",
            "dose-response",
        ):
            metadata["run_dir"] = str(run_dir.resolve())
        if requirement.key in (
            "cue-reliance",
            "seam-sensitivity",
            "intervention-audit",
        ):
            metadata["checkpoints"] = {
                model: str((run_dir / model / f"{model}-classifier.pt").resolve())
                for model in requirement.models
            }

        output_names = list(requirement.outputs)
        if not output_names:
            output_names = ["metrics.csv"]
            metadata["outputs"] = {"metrics": output_names[0]}
        elif requirement.key not in ("dose-response", "representation-probes"):
            metadata["outputs"] = {
                f"output_{index}": name for index, name in enumerate(output_names)
            }

        for name in output_names:
            output_path = directory / name
            if output_path.suffix.lower() == ".csv":
                model_field = "experiment" if requirement.key == "calibration-transfer" else "model"
                if requirement.training_only:
                    rows = [{model_field: model} for model in requirement.models]
                else:
                    rows = [
                        {model_field: model, "split": split}
                        for model in requirement.models
                        for split in requirement.splits
                    ]
                if requirement.key == "dose-response":
                    rows = [
                        {"model": model, "split": split}
                        for model in requirement.models
                        for split in ("validation", "test")
                    ]
                _write_csv(output_path, [model_field, "split"], rows)
            else:
                output_path.write_text("test artifact", encoding="utf-8")

        if requirement.key == "representation-probes":
            metadata["metrics_file"] = "layer_probe_metrics.csv"
            metadata["sample_manifest"] = "sample_manifest.csv"
            metadata.pop("outputs", None)
        (directory / "run_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    manifest_path = root / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "expected_seed": 42,
                "model_run_dir": run_dir.name,
                "analyses": analysis_dirs,
            }
        ),
        encoding="utf-8",
    )
    return manifest_path


def test_complete_synthetic_analysis_bundle_passes(tmp_path: Path) -> None:
    manifest = _write_analysis_bundle(tmp_path)

    assert check_manifest(manifest) == []


def test_incomplete_bundle_reports_missing_artifacts_and_wrong_seed(tmp_path: Path) -> None:
    manifest = _write_analysis_bundle(tmp_path)
    run_dir = tmp_path / "balanced-run"
    (run_dir / BALANCED_MODEL / "test.npz").unlink()
    operating_metadata = tmp_path / "operating-point-transfer" / "run_metadata.json"
    metadata = json.loads(operating_metadata.read_text(encoding="utf-8"))
    metadata["training_seed"] = 7
    operating_metadata.write_text(json.dumps(metadata), encoding="utf-8")

    errors = check_manifest(manifest)

    assert any("missing cross-hospital-balanced/test prediction file" in error for error in errors)
    assert any("operating-point-transfer metadata seeds are [7]" in error for error in errors)


def test_manifest_missing_required_analysis_fails(tmp_path: Path) -> None:
    manifest = _write_analysis_bundle(tmp_path)
    value = json.loads(manifest.read_text(encoding="utf-8"))
    del value["analyses"]["cue-reliance"]
    manifest.write_text(json.dumps(value), encoding="utf-8")

    errors = check_manifest(manifest)

    assert "manifest is missing analysis path: cue-reliance" in errors


def test_malformed_analysis_metadata_fails_with_path(tmp_path: Path) -> None:
    manifest = _write_analysis_bundle(tmp_path)
    metadata = tmp_path / "dose-response-comparison" / "run_metadata.json"
    metadata.write_text("{", encoding="utf-8")

    errors = check_manifest(manifest)

    assert any("cannot read dose-response-comparison metadata" in error for error in errors)


def test_cli_exits_nonzero_for_incomplete_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "expected_seed": 42,
                "model_run_dir": "missing-run",
                "analyses": {},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["checker", "--manifest", str(manifest)])

    with pytest.raises(SystemExit) as error:
        main()

    assert error.value.code == 1
    assert "Analysis closeout incomplete" in capsys.readouterr().err
