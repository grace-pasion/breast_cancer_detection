from __future__ import annotations

import argparse
from pathlib import Path

from context_swap.aggregate import aggregate_results
from context_swap.config import VARIANTS
from context_swap.summarize import summarize_runs


def analyze_run(
    run_dir: Path,
    variants: tuple[str, ...] = VARIANTS,
    output_dir: Path | None = None,
    bootstrap_replicates: int = 500,
    seed: int = 42,
) -> dict[str, Path]:
    """Aggregate selected Slurm outputs and produce their comparison report."""
    aggregate_path = aggregate_results(run_dir, variants)
    outputs = summarize_runs(
        [run_dir],
        output_dir or run_dir / "analysis",
        bootstrap_replicates=bootstrap_replicates,
        seed=seed,
    )
    return {"aggregated_results": aggregate_path, **outputs}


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
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    outputs = analyze_run(
        args.run_dir,
        variants=tuple(args.variants),
        output_dir=args.output_dir,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
