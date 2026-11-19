from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from context_swap.config import VARIANTS


def aggregate_results(run_dir: Path) -> Path:
    """Combine the per-variant Slurm outputs into one comparison file."""
    experiments: dict[str, Any] = {}
    configurations: dict[str, Any] = {}
    seed: int | None = None

    for variant in VARIANTS:
        result_path = run_dir / variant / "results.json"
        if not result_path.is_file():
            raise FileNotFoundError(f"Missing completed variant results: {result_path}")
        result = json.loads(result_path.read_text())
        if result.get("dataset") != "Camelyon17-WILDS":
            raise ValueError(f"Unexpected dataset name in {result_path}.")
        if seed is None:
            seed = result["seed"]
        elif result["seed"] != seed:
            raise ValueError("Variant results have different random seeds.")
        if variant not in result.get("experiments", {}):
            raise ValueError(f"Variant {variant!r} is missing from {result_path}.")
        experiments[variant] = result["experiments"][variant]
        configurations[variant] = result["configuration"]

    output_path = run_dir / "results.json"
    temporary_path = run_dir / "results.json.tmp"
    temporary_path.write_text(
        json.dumps(
            {
                "dataset": "Camelyon17-WILDS",
                "seed": seed,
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
    args = parser.parse_args()
    result_path = aggregate_results(args.run_dir)
    print(f"Combined results written to {result_path}")


if __name__ == "__main__":
    main()
