from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from context_swap.config import VARIANTS


def aggregate_results(run_dir: Path, variants: tuple[str, ...] = VARIANTS) -> Path:
    """Combine selected per-family Slurm outputs into one comparison file."""
    if not variants or len(set(variants)) != len(variants):
        raise ValueError("Select one or more distinct variants.")
    unknown_variants = set(variants) - set(VARIANTS)
    if unknown_variants:
        raise ValueError(f"Unknown variants: {sorted(unknown_variants)}")

    experiments: dict[str, Any] = {}
    configurations: dict[str, Any] = {}
    seed: int | None = None
    shared_configuration: dict[str, Any] | None = None
    completed_variants: list[str] = []
    missing_variants: list[str] = []

    for variant in variants:
        result_path = run_dir / variant / "results.json"
        if not result_path.is_file():
            missing_variants.append(variant)
            continue
        result = json.loads(result_path.read_text())
        if result.get("dataset") != "Camelyon17-WILDS":
            raise ValueError(f"Unexpected dataset name in {result_path}.")
        if seed is None:
            seed = result["seed"]
        elif result["seed"] != seed:
            raise ValueError("Variant results have different random seeds.")
        configuration = result.get("configuration")
        if not isinstance(configuration, dict):
            raise TypeError(f"Missing configuration in {result_path}.")
        comparable_configuration = {
            key: value
            for key, value in configuration.items()
            if key not in {"seed", "output_dir", "variants"}
        }
        if shared_configuration is None:
            shared_configuration = comparable_configuration
        elif comparable_configuration != shared_configuration:
            raise ValueError("Variant results have different experiment configurations.")
        family_experiments = result.get("experiments", {})
        if not family_experiments:
            raise ValueError(f"No experiment results found in {result_path}.")
        if variant not in family_experiments:
            raise ValueError(f"Base experiment {variant!r} is missing from {result_path}.")
        for experiment_name, experiment_result in family_experiments.items():
            if experiment_name in experiments:
                raise ValueError(f"Duplicate experiment result {experiment_name!r}.")
            for split_name in ("validation", "test"):
                split_result = experiment_result.get(split_name, {})
                prediction_file = split_result.get("predictions_file")
                if prediction_file is not None:
                    prediction_path = Path(prediction_file)
                    if prediction_path.is_absolute() or ".." in prediction_path.parts:
                        raise ValueError(f"Unsafe prediction path in {result_path}: {prediction_file}")
                    if not (result_path.parent / prediction_path).is_file():
                        raise ValueError(
                            f"Prediction artifact {prediction_file!r} is missing for "
                            f"{experiment_name!r} in {result_path}."
                        )
                    split_result["predictions_file"] = (
                        Path(variant) / prediction_path
                    ).as_posix()
            experiments[experiment_name] = experiment_result
        configurations[variant] = result["configuration"]
        completed_variants.append(variant)

    if not completed_variants:
        raise ValueError(f"No completed experiment results found in {run_dir}.")

    output_path = run_dir / "results.json"
    temporary_path = run_dir / "results.json.tmp"
    temporary_path.write_text(
        json.dumps(
            {
                "dataset": "Camelyon17-WILDS",
                "seed": seed,
                "expected_variants": list(variants),
                "complete": not missing_variants,
                "completed_variants": completed_variants,
                "missing_variants": missing_variants,
                "experiments": experiments,
                "configuration_by_variant": configurations,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    temporary_path.replace(output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=VARIANTS,
        default=list(VARIANTS),
        help="Expected variant families for this run.",
    )
    args = parser.parse_args()
    result_path = aggregate_results(args.run_dir, tuple(args.variants))
    print(f"Combined results written to {result_path}")


if __name__ == "__main__":
    main()
