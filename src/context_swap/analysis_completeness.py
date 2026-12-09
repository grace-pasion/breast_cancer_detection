from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUIRED_MODELS = ("baseline", "simclr", "cross-hospital", "cross-hospital-balanced")
BALANCED_MODEL = "cross-hospital-balanced"
OFFICIAL_SPLITS = ("validation", "test")
REQUIRED_DONOR_MODES = ("random", "morphology-matched")


@dataclass(frozen=True)
class AnalysisRequirement:
    key: str
    analysis: str | None
    models: tuple[str, ...]
    splits: tuple[str, ...]
    outputs: tuple[str, ...] = ()
    donor_modes: tuple[str, ...] = ()
    training_only: bool = False
    uses_dose_predictions: bool = False


ANALYSES = (
    AnalysisRequirement(
        "performance-summary",
        None,
        REQUIRED_MODELS,
        OFFICIAL_SPLITS,
        outputs=(
            "metrics_by_seed.csv",
            "metrics_summary.csv",
            "hospital_metrics_summary.csv",
            "paired_differences.csv",
            "analysis-report.html",
        ),
    ),
    AnalysisRequirement(
        "calibration-transfer",
        "validation-to-test calibration transfer",
        REQUIRED_MODELS,
        OFFICIAL_SPLITS,
    ),
    AnalysisRequirement(
        "operating-point-transfer",
        "validation-to-test operating-point transfer",
        REQUIRED_MODELS,
        OFFICIAL_SPLITS,
    ),
    AnalysisRequirement(
        "selective-prediction",
        "confidence-ranked selective prediction",
        ("baseline", "cross-hospital", BALANCED_MODEL),
        OFFICIAL_SPLITS,
    ),
    AnalysisRequirement(
        "dose-response",
        None,
        REQUIRED_MODELS,
        OFFICIAL_SPLITS,
        outputs=(
            "predictions.csv",
            "metrics.csv",
            "reliability_bins.csv",
            "donor_sensitivity.csv",
            "dose-response-auroc.svg",
            "dose-response-calibration.svg",
        ),
        donor_modes=REQUIRED_DONOR_MODES,
    ),
    AnalysisRequirement(
        "dose-response-comparison",
        "paired multi-model context dose-response comparison",
        REQUIRED_MODELS,
        OFFICIAL_SPLITS,
        donor_modes=REQUIRED_DONOR_MODES,
        uses_dose_predictions=True,
    ),
    AnalysisRequirement(
        "signed-context-response",
        "signed probability response to context replacement",
        REQUIRED_MODELS,
        OFFICIAL_SPLITS,
        donor_modes=REQUIRED_DONOR_MODES,
        uses_dose_predictions=True,
    ),
    AnalysisRequirement(
        "dose-path-consistency",
        "patch-level dose-response path consistency",
        REQUIRED_MODELS,
        OFFICIAL_SPLITS,
        donor_modes=REQUIRED_DONOR_MODES,
        uses_dose_predictions=True,
    ),
    AnalysisRequirement(
        "dose-response-error-transitions",
        "paired dose-response prediction correctness transitions",
        REQUIRED_MODELS,
        OFFICIAL_SPLITS,
        donor_modes=REQUIRED_DONOR_MODES,
        uses_dose_predictions=True,
    ),
    AnalysisRequirement(
        "context-instability",
        "context-instability selective prediction",
        REQUIRED_MODELS,
        OFFICIAL_SPLITS,
        uses_dose_predictions=True,
    ),
    AnalysisRequirement(
        "donor-instability-audit",
        "donor-specific context-instability and confidence-miss audit",
        REQUIRED_MODELS,
        OFFICIAL_SPLITS,
        uses_dose_predictions=True,
    ),
    AnalysisRequirement(
        "donor-variability-decomposition",
        "descriptive donor-hospital versus donor-patch variability decomposition",
        REQUIRED_MODELS,
        ("validation",),
        donor_modes=REQUIRED_DONOR_MODES,
        uses_dose_predictions=True,
    ),
    AnalysisRequirement(
        "representation-probes",
        "layer-wise representation probes",
        ("baseline", "cross-hospital", BALANCED_MODEL),
        ("training",),
        outputs=("layer_probe_metrics.csv", "sample_manifest.csv"),
        training_only=True,
    ),
    AnalysisRequirement(
        "cue-reliance",
        "official-split cue-reliance inference",
        (BALANCED_MODEL,),
        ("validation",),
    ),
    AnalysisRequirement(
        "seam-sensitivity",
        "paired seam-sensitivity inference",
        (BALANCED_MODEL,),
        ("validation",),
    ),
    AnalysisRequirement(
        "intervention-audit",
        "matched cue-mask and context-swap intervention audit",
        (BALANCED_MODEL,),
        ("validation",),
    ),
)


def _read_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return None, str(error)
    if not isinstance(value, dict):
        return None, "expected a JSON object"
    return value, None


def _resolve_path(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def _output_paths(directory: Path, metadata: dict[str, Any]) -> list[Path]:
    outputs = metadata.get("outputs")
    values: list[str] = []

    def collect(value: Any) -> None:
        if isinstance(value, str) and value.strip():
            values.append(value)
        elif isinstance(value, list):
            for item in value:
                collect(item)
        elif isinstance(value, dict):
            for item in value.values():
                collect(item)

    collect(outputs)
    return [_resolve_path(directory, value) for value in values]


def _metadata_models(metadata: dict[str, Any]) -> set[str]:
    models: set[str] = set()
    for field in ("models", "checkpoints"):
        value = metadata.get(field)
        if isinstance(value, list):
            for item in value:
                if isinstance(item, str):
                    models.add(item)
                elif isinstance(item, dict):
                    for name_field in ("model", "variant", "name"):
                        name = item.get(name_field)
                        if isinstance(name, str):
                            models.add(name)
        elif isinstance(value, dict):
            models.update(str(name) for name in value)
    return models


def _csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    try:
        with path.open(newline="", encoding="utf-8") as input_file:
            reader = csv.DictReader(input_file)
            if reader.fieldnames is None:
                return [], []
            return list(reader.fieldnames), list(reader)
    except (OSError, csv.Error):
        return [], []


def _output_models(paths: list[Path]) -> set[str]:
    models: set[str] = set()
    for path in paths:
        if path.suffix.lower() != ".csv" or not path.is_file():
            continue
        fields, rows = _csv_rows(path)
        for field in ("model", "experiment", "variant"):
            if field in fields:
                models.update(row[field] for row in rows if row.get(field))
        for model in REQUIRED_MODELS:
            slug = model.replace("-", "_")
            model_fields = [field for field in fields if field.startswith(f"{slug}_")]
            if any(row.get(field) not in (None, "") for row in rows for field in model_fields):
                models.add(model)
    return models


def _declared_splits(metadata: dict[str, Any]) -> set[str]:
    splits: set[str] = set()
    for field in ("evaluated_splits", "splits"):
        value = metadata.get(field)
        if isinstance(value, list):
            splits.update(str(split) for split in value)
    roles = metadata.get("split_roles")
    if isinstance(roles, dict):
        splits.update(str(split) for split in roles)
    for field in ("primary_split", "split"):
        value = metadata.get(field)
        if isinstance(value, str):
            lowered = value.lower()
            for split in (*OFFICIAL_SPLITS, "training"):
                if split in lowered:
                    splits.add(split)
    if "validation_hospital" in metadata:
        splits.add("validation")
    if "test_hospital" in metadata:
        splits.add("test")
    analysis_split = metadata.get("analysis_split")
    if isinstance(analysis_split, str) and "train" in analysis_split.lower():
        splits.add("training")
    return splits


def _metadata_seed_values(metadata: dict[str, Any]) -> set[int]:
    seeds: set[int] = set()
    for field in ("training_seed", "seed"):
        value = metadata.get(field)
        if isinstance(value, int) and not isinstance(value, bool):
            seeds.add(value)
    checkpoints = metadata.get("checkpoints")
    if isinstance(checkpoints, list):
        for checkpoint in checkpoints:
            if isinstance(checkpoint, dict):
                value = checkpoint.get("training_seed")
                if isinstance(value, int) and not isinstance(value, bool):
                    seeds.add(value)
    return seeds


def _checkpoint_paths(metadata: dict[str, Any]) -> dict[str, str]:
    checkpoints: dict[str, str] = {}
    for field in ("models", "checkpoints"):
        value = metadata.get(field)
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    model = item.get("model", item.get("variant"))
                    path = item.get("path", item.get("checkpoint"))
                    if isinstance(model, str) and isinstance(path, str):
                        checkpoints[model] = path
        elif isinstance(value, dict):
            for model, path in value.items():
                if isinstance(model, str) and isinstance(path, str):
                    checkpoints[model] = path
    return checkpoints


def _analysis_input_seed(metadata: dict[str, Any], directory: Path) -> int | None:
    input_path = metadata.get("input_predictions_csv")
    if not isinstance(input_path, str):
        return None
    predictions_path = _resolve_path(directory, input_path)
    source_metadata, _ = _read_json(predictions_path.parent / "run_metadata.json")
    if source_metadata is None:
        return None
    seeds = _metadata_seed_values(source_metadata)
    return next(iter(seeds)) if len(seeds) == 1 else None


def _check_performance_summary(directory: Path, seed: int) -> list[str]:
    errors: list[str] = []
    required_files = (
        "metrics_summary.csv",
        "hospital_metrics_summary.csv",
        "paired_differences.csv",
        "analysis-report.html",
    )
    for name in required_files:
        if not (directory / name).is_file():
            errors.append(f"missing performance-summary output: {directory / name}")

    summary_path = directory / "metrics_summary.csv"
    if summary_path.is_file():
        _, rows = _csv_rows(summary_path)
        for model in REQUIRED_MODELS:
            for split in OFFICIAL_SPLITS:
                if not any(
                    row.get("experiment") == model and row.get("split") == split for row in rows
                ):
                    errors.append(f"performance summary lacks {model}/{split} metrics")

    seed_path = directory / "metrics_by_seed.csv"
    if seed_path.is_file():
        _, rows = _csv_rows(seed_path)
        for model in REQUIRED_MODELS:
            for split in OFFICIAL_SPLITS:
                if not any(
                    row.get("experiment") == model
                    and row.get("split") == split
                    and row.get("seed") == str(seed)
                    for row in rows
                ):
                    errors.append(f"performance summary lacks seed {seed} for {model}/{split}")

    hospital_path = directory / "hospital_metrics_summary.csv"
    if hospital_path.is_file():
        _, rows = _csv_rows(hospital_path)
        for model in REQUIRED_MODELS:
            for split in OFFICIAL_SPLITS:
                if not any(
                    row.get("experiment") == model
                    and row.get("split") == split
                    and row.get("hospital_id") == ("1" if split == "validation" else "2")
                    for row in rows
                ):
                    errors.append(
                        f"per-hospital summary lacks {model}/{split} for the official held-out hospital"
                    )

    differences_path = directory / "paired_differences.csv"
    if differences_path.is_file():
        _, rows = _csv_rows(differences_path)
        expected_pairs = (
            frozenset(("baseline", BALANCED_MODEL)),
            frozenset(("cross-hospital", BALANCED_MODEL)),
        )
        for split in OFFICIAL_SPLITS:
            for pair in expected_pairs:
                if not any(
                    row.get("split") == split
                    and frozenset((row.get("reference", ""), row.get("comparison", ""))) == pair
                    for row in rows
                ):
                    errors.append(
                        f"paired performance summary lacks {sorted(pair)} contrast on {split}"
                    )

    return errors


def _check_model_run(directory: Path, seed: int) -> list[str]:
    errors: list[str] = []
    results_path = directory / "results.json"
    results, error = _read_json(results_path)
    if results is None:
        return [f"cannot read model run results {results_path}: {error}"]
    if results.get("seed") != seed:
        errors.append(f"model run seed is {results.get('seed')!r}, expected {seed}")
    experiments = results.get("experiments")
    if not isinstance(experiments, dict):
        return errors + ["model run results have no experiments object"]

    for model in REQUIRED_MODELS:
        experiment = experiments.get(model)
        if not isinstance(experiment, dict):
            errors.append(f"model run is missing experiment {model}")
            continue
        for split in OFFICIAL_SPLITS:
            split_result = experiment.get(split)
            if not isinstance(split_result, dict):
                errors.append(f"model run is missing {model}/{split} results")
                continue
            prediction_file = split_result.get("predictions_file")
            if not isinstance(prediction_file, str) or not prediction_file.strip():
                errors.append(f"model run is missing {model}/{split} predictions_file metadata")
            elif not _resolve_path(directory, prediction_file).is_file():
                errors.append(f"missing {model}/{split} prediction file: {prediction_file}")
            if not isinstance(split_result.get("auroc"), (int, float)):
                errors.append(f"model run is missing numeric {model}/{split} AUROC")

    checkpoint = directory / BALANCED_MODEL / f"{BALANCED_MODEL}-classifier.pt"
    if not checkpoint.is_file():
        errors.append(f"missing balanced classifier checkpoint: {checkpoint}")
    return errors


def _check_analysis(
    requirement: AnalysisRequirement,
    directory: Path,
    model_run_dir: Path,
    dose_response_dir: Path,
    seed: int,
) -> list[str]:
    if requirement.key == "performance-summary":
        return _check_performance_summary(directory, seed)

    errors: list[str] = []
    metadata_path = directory / "run_metadata.json"
    metadata, error = _read_json(metadata_path)
    if metadata is None:
        return [f"cannot read {requirement.key} metadata {metadata_path}: {error}"]
    if requirement.analysis is not None and metadata.get("analysis") != requirement.analysis:
        errors.append(
            f"{requirement.key} metadata analysis is {metadata.get('analysis')!r}, "
            f"expected {requirement.analysis!r}"
        )

    output_paths = _output_paths(directory, metadata)
    for output in output_paths:
        if not output.is_file():
            errors.append(f"{requirement.key} metadata references missing output: {output}")
    for filename in requirement.outputs:
        if not (directory / filename).is_file():
            errors.append(f"missing {requirement.key} output: {directory / filename}")
    if not output_paths and not requirement.outputs:
        errors.append(f"{requirement.key} metadata has no output file references")

    if requirement.models:
        declared_models = _metadata_models(metadata)
        output_models = _output_models(
            output_paths + [directory / name for name in requirement.outputs]
        )
        if requirement.key == "calibration-transfer":
            declared_models.update(output_models)
        for model in requirement.models:
            if model not in declared_models:
                errors.append(f"{requirement.key} metadata does not declare model {model}")
            if model not in output_models:
                errors.append(f"{requirement.key} output rows do not contain model {model}")

    declared_splits = _declared_splits(metadata)
    for split in requirement.splits:
        if split not in declared_splits:
            errors.append(f"{requirement.key} metadata does not declare split {split}")

    if requirement.donor_modes:
        modes = metadata.get("donor_modes")
        if not isinstance(modes, list):
            errors.append(f"{requirement.key} metadata has no donor_modes list")
        else:
            for mode in requirement.donor_modes:
                if mode not in modes:
                    errors.append(f"{requirement.key} metadata does not include donor mode {mode}")

    if requirement.key in ("calibration-transfer", "operating-point-transfer"):
        for field, expected_hospital in (("validation_hospital", 1), ("test_hospital", 2)):
            if metadata.get(field) != expected_hospital:
                errors.append(
                    f"{requirement.key} metadata {field} is {metadata.get(field)!r}, "
                    f"expected official hospital {expected_hospital}"
                )
    if requirement.key == "calibration-transfer":
        if metadata.get("test_labels_used_for_calibration") is not False:
            errors.append(
                "calibration-transfer must declare test_labels_used_for_calibration=false"
            )
        if metadata.get("test_predictions_loaded_after_all_calibrators_were_fitted") is not True:
            errors.append(
                "calibration-transfer must declare that test predictions were loaded after fitting"
            )
    if requirement.key == "operating-point-transfer":
        if metadata.get("target_validation_sensitivity") != 0.95:
            errors.append("operating-point-transfer target must be 0.95 validation sensitivity")
        if metadata.get("validation_thresholds_fitted_before_test_predictions_loaded") is not True:
            errors.append(
                "operating-point-transfer must fit thresholds before loading test predictions"
            )
        if metadata.get("test_labels_used_to_select_threshold") is not False:
            errors.append(
                "operating-point-transfer must declare test labels were not used for threshold selection"
            )
    if requirement.key == "selective-prediction":
        hospital_ids = metadata.get("hospital_ids_by_split")
        if not isinstance(hospital_ids, dict):
            errors.append("selective-prediction metadata has no hospital_ids_by_split mapping")
        else:
            for split, expected_hospital in (("validation", 1), ("test", 2)):
                if hospital_ids.get(split) != [expected_hospital]:
                    errors.append(
                        f"selective-prediction {split} hospitals are "
                        f"{hospital_ids.get(split)!r}, expected [{expected_hospital}]"
                    )

    seeds = _metadata_seed_values(metadata)
    if not seeds:
        input_seed = _analysis_input_seed(metadata, directory)
        if input_seed is not None:
            seeds.add(input_seed)
    if not seeds:
        errors.append(f"{requirement.key} metadata does not establish the training seed")
    elif seeds != {seed}:
        errors.append(f"{requirement.key} metadata seeds are {sorted(seeds)}, expected [{seed}]")

    if requirement.training_only:
        if metadata.get("validation_accessed") is not False:
            errors.append(f"{requirement.key} must declare validation_accessed=false")
        if metadata.get("test_accessed") is not False:
            errors.append(f"{requirement.key} must declare test_accessed=false")

    if requirement.key in {
        "dose-response",
        "representation-probes",
        "cue-reliance",
        "seam-sensitivity",
        "intervention-audit",
    }:
        checkpoint = _checkpoint_paths(metadata).get(BALANCED_MODEL)
        if checkpoint is None:
            errors.append(f"{requirement.key} metadata does not identify the balanced checkpoint")
        elif (
            _resolve_path(directory, checkpoint)
            != (model_run_dir / BALANCED_MODEL / f"{BALANCED_MODEL}-classifier.pt").resolve()
        ):
            errors.append(f"{requirement.key} uses a different balanced classifier checkpoint")

    if requirement.key == "dose-response":
        split_metadata = metadata.get("splits")
        if not isinstance(split_metadata, dict):
            errors.append("dose-response metadata has no split metadata")
        elif split_metadata.get("split_type") != "official" and (
            split_metadata.get("validation_hospital") != 1
            or split_metadata.get("test_hospital") != 2
        ):
            errors.append("dose-response metadata does not identify the official hospitals 1/2")

    if requirement.uses_dose_predictions:
        input_path = metadata.get("input_predictions_csv")
        expected_input = dose_response_dir / "predictions.csv"
        if not isinstance(input_path, str):
            errors.append(f"{requirement.key} metadata has no input_predictions_csv")
        elif _resolve_path(directory, input_path) != expected_input.resolve():
            errors.append(f"{requirement.key} predictions input does not match {expected_input}")
        elif not expected_input.is_file():
            errors.append(f"{requirement.key} input predictions do not exist: {expected_input}")

    run_dir_value = metadata.get("run_dir")
    if (
        isinstance(run_dir_value, str)
        and requirement.key
        in {
            "calibration-transfer",
            "operating-point-transfer",
            "selective-prediction",
            "dose-response",
        }
        and _resolve_path(directory, run_dir_value) != model_run_dir.resolve()
    ):
        errors.append(f"{requirement.key} uses a different model run directory")

    return errors


def check_manifest(manifest_path: Path) -> list[str]:
    manifest_path = manifest_path.expanduser().resolve()
    manifest, error = _read_json(manifest_path)
    if manifest is None:
        return [f"cannot read manifest {manifest_path}: {error}"]

    seed = manifest.get("expected_seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        return ["manifest expected_seed must be a non-negative integer"]
    base = manifest_path.parent
    model_run_value = manifest.get("model_run_dir")
    analysis_values = manifest.get("analyses")
    if not isinstance(model_run_value, str) or not model_run_value.strip():
        return ["manifest model_run_dir must be a non-empty path"]
    if not isinstance(analysis_values, dict):
        return ["manifest analyses must be an object mapping analysis names to paths"]

    model_run_dir = _resolve_path(base, model_run_value)
    analysis_dirs: dict[str, Path] = {}
    errors: list[str] = []
    for requirement in ANALYSES:
        value = analysis_values.get(requirement.key)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"manifest is missing analysis path: {requirement.key}")
        else:
            analysis_dirs[requirement.key] = _resolve_path(base, value)
    errors.extend(_check_model_run(model_run_dir, seed))
    dose_response_dir = analysis_dirs.get("dose-response", base / "missing-dose-response")
    for requirement in ANALYSES:
        directory = analysis_dirs.get(requirement.key)
        if directory is not None:
            errors.extend(
                _check_analysis(requirement, directory, model_run_dir, dose_response_dir, seed)
            )
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Check that the hospital-balanced closeout run and every required "
            "analysis have matching artifacts and metadata."
        )
    )
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    errors = check_manifest(args.manifest)
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        print(f"Analysis closeout incomplete: {len(errors)} issue(s).", file=sys.stderr)
        raise SystemExit(1)
    print("Analysis closeout artifacts and metadata are complete.")


if __name__ == "__main__":
    main()
