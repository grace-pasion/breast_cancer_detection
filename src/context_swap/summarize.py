from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
from typing import Any

import numpy as np

from context_swap.metrics import binary_classification_metrics

METRICS = ("auroc", "auprc")
SPLITS = ("validation", "test")


def _normalized_configurations(result: dict[str, Any]) -> dict[str, Any]:
    configurations = result.get("configuration_by_variant")
    if not isinstance(configurations, dict) or not configurations:
        raise ValueError("Aggregated results must include configuration_by_variant.")
    return {
        variant: {
            key: value
            for key, value in configuration.items()
            if key not in {"seed", "output_dir"}
        }
        for variant, configuration in sorted(configurations.items())
    }


def _read_predictions(
    run_dir: Path,
    experiment: dict[str, Any],
    split_name: str,
) -> dict[str, np.ndarray]:
    split_result = experiment.get(split_name)
    if not isinstance(split_result, dict):
        raise TypeError(f"Experiment is missing {split_name} results.")
    relative_path = split_result.get("predictions_file")
    if not isinstance(relative_path, str):
        raise TypeError(f"Experiment is missing its {split_name} prediction artifact.")
    path = Path(relative_path)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe prediction artifact path: {relative_path}")
    artifact_path = run_dir / path
    if not artifact_path.is_file():
        raise ValueError(f"Prediction artifact does not exist: {artifact_path}")

    with np.load(artifact_path, allow_pickle=False) as artifact:
        required = ("sample_ids", "hospital_ids", "labels", "probabilities")
        missing = [key for key in required if key not in artifact]
        if missing:
            raise ValueError(f"{artifact_path} is missing arrays: {missing}")
        values = {key: np.asarray(artifact[key]) for key in required}
    if any(array.ndim != 1 for array in values.values()):
        raise ValueError(f"Prediction arrays in {artifact_path} must be one-dimensional.")
    lengths = {len(array) for array in values.values()}
    if len(lengths) != 1 or not lengths or next(iter(lengths)) == 0:
        raise ValueError(f"Prediction arrays in {artifact_path} must have equal non-zero lengths.")
    if len(np.unique(values["sample_ids"])) != len(values["sample_ids"]):
        raise ValueError(f"Sample IDs in {artifact_path} must be unique.")
    if not np.isin(values["labels"], (0, 1)).all():
        raise ValueError(f"Labels in {artifact_path} must be binary.")
    probabilities = values["probabilities"].astype(np.float64, copy=False)
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError(f"Probabilities in {artifact_path} must be finite values in [0, 1].")
    values["probabilities"] = probabilities
    return values


def _assert_aligned(
    reference: dict[str, np.ndarray],
    candidate: dict[str, np.ndarray],
    context: str,
) -> None:
    for key in ("sample_ids", "hospital_ids", "labels"):
        if not np.array_equal(reference[key], candidate[key]):
            raise ValueError(f"Unaligned {key} in {context}; paired comparison is invalid.")


def _comparison_pairs(experiment_names: set[str]) -> list[tuple[str, str]]:
    if "baseline" not in experiment_names:
        raise ValueError("Every run must include the baseline experiment.")
    pairs = [("baseline", name) for name in sorted(experiment_names - {"baseline"})]
    for comparison in sorted(experiment_names):
        suffix = "-hospital-projected"
        if comparison.endswith(suffix):
            reference = f"{comparison[:-len(suffix)]}-frozen"
            if reference in experiment_names:
                pairs.append((reference, comparison))
        suffix = "-random-projected"
        if comparison.endswith(suffix):
            reference = f"{comparison[:-len(suffix)]}-frozen"
            if reference in experiment_names:
                pairs.append((reference, comparison))
    return pairs


def _bootstrap_metric_distributions(
    per_seed_predictions: list[dict[str, dict[str, np.ndarray]]],
    replicates: int,
    rng: np.random.Generator,
) -> dict[str, dict[str, np.ndarray]]:
    if replicates < 1:
        raise ValueError("Bootstrap replicate count must be at least one.")
    experiment_names = sorted(per_seed_predictions[0])
    values = {
        experiment_name: {metric: [] for metric in METRICS}
        for experiment_name in experiment_names
    }
    seed_count = len(per_seed_predictions)
    for _ in range(replicates):
        selected_seeds = rng.integers(0, seed_count, size=seed_count)
        replicate_values = {
            experiment_name: {metric: [] for metric in METRICS}
            for experiment_name in experiment_names
        }
        for seed_index in selected_seeds:
            seed_predictions = per_seed_predictions[int(seed_index)]
            labels = seed_predictions[experiment_names[0]]["labels"]
            class_indices = [np.flatnonzero(labels == label) for label in (0, 1)]
            sample_indices = np.concatenate(
                [
                    rng.choice(indices, size=len(indices), replace=True)
                    for indices in class_indices
                    if len(indices)
                ]
            )
            for experiment_name in experiment_names:
                scores = seed_predictions[experiment_name]["probabilities"]
                metrics = binary_classification_metrics(
                    labels[sample_indices], scores[sample_indices]
                )
                for metric in METRICS:
                    metric_value = metrics[metric]
                    if metric_value is not None:
                        replicate_values[experiment_name][metric].append(float(metric_value))
        for experiment_name in experiment_names:
            for metric in METRICS:
                method_values = replicate_values[experiment_name][metric]
                if method_values:
                    values[experiment_name][metric].append(float(np.mean(method_values)))
    return {
        experiment_name: {
            metric: np.asarray(metric_values, dtype=np.float64)
            for metric, metric_values in metrics.items()
        }
        for experiment_name, metrics in values.items()
    }


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_auroc_svg(path: Path, rows: list[dict[str, Any]], split_name: str) -> None:
    plot_rows = [row for row in rows if row["split"] == split_name and row["metric"] == "auroc"]
    width = 1000
    row_height = 30
    height = 80 + row_height * len(plot_rows)
    left, right = 300, 930
    plot_width = right - left
    svg = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="white"/>',
        (
            f'<text x="{left}" y="28" font-family="sans-serif" font-size="18">'
            f'{html.escape(split_name.title())} AUROC across seeds</text>'
        ),
    ]
    for tick in range(0, 11, 2):
        x = left + plot_width * tick / 10
        svg.append(f'<line x1="{x:.1f}" y1="45" x2="{x:.1f}" y2="{height - 20}" stroke="#ddd"/>')
        svg.append(
            f'<text x="{x:.1f}" y="{height - 4}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="11">{tick / 10:.1f}</text>'
        )
    for index, row in enumerate(plot_rows):
        y = 62 + index * row_height
        mean = row["mean"]
        deviation = row["std"] or 0
        if mean is None:
            continue
        lower = max(0.0, mean - deviation)
        upper = min(1.0, mean + deviation)
        x = left + plot_width * mean
        svg.append(
            f'<text x="{left - 10}" y="{y + 4}" text-anchor="end" '
            f'font-family="sans-serif" font-size="12">{html.escape(row["experiment"])}</text>'
        )
        svg.append(
            f'<line x1="{left + plot_width * lower:.1f}" y1="{y}" '
            f'x2="{left + plot_width * upper:.1f}" y2="{y}" stroke="#276fbf" stroke-width="2"/>'
        )
        svg.append(
            f'<circle cx="{x:.1f}" cy="{y}" r="4" fill="#276fbf"/>'
        )
    svg.append("</svg>")
    path.write_text("\n".join(svg) + "\n")


def summarize_runs(
    run_dirs: list[Path],
    output_dir: Path,
    bootstrap_replicates: int = 500,
    seed: int = 42,
) -> dict[str, Path]:
    """Validate repeated runs and emit per-seed, aggregate, paired, and plot outputs."""
    if len(run_dirs) < 2:
        raise ValueError("At least two independent run directories are required.")
    if bootstrap_replicates < 1 or seed < 0:
        raise ValueError("Bootstrap replicate count must be positive and seed non-negative.")

    runs: list[tuple[int, Path, dict[str, Any]]] = []
    seen_seeds: set[int] = set()
    expected_configurations: dict[str, Any] | None = None
    expected_experiments: set[str] | None = None
    for run_dir in run_dirs:
        results_path = run_dir / "results.json"
        if not results_path.is_file():
            raise ValueError(f"Missing aggregated results file: {results_path}")
        result = json.loads(results_path.read_text())
        if result.get("dataset") != "Camelyon17-WILDS" or result.get("complete") is not True:
            raise ValueError(f"Run must be a complete Camelyon17-WILDS run: {run_dir}")
        run_seed = result.get("seed")
        if not isinstance(run_seed, int) or run_seed in seen_seeds:
            raise ValueError(f"Run seeds must be unique integers; invalid or repeated seed: {run_seed}")
        seen_seeds.add(run_seed)

        configurations = _normalized_configurations(result)
        if expected_configurations is None:
            expected_configurations = configurations
        elif configurations != expected_configurations:
            raise ValueError("Runs have different experiment configurations.")
        experiments = result.get("experiments")
        if not isinstance(experiments, dict) or not experiments:
            raise ValueError(f"Run has no experiments: {run_dir}")
        experiment_names = set(experiments)
        if expected_experiments is None:
            expected_experiments = experiment_names
        elif experiment_names != expected_experiments:
            raise ValueError("Runs do not contain the same experiment families.")
        runs.append((run_seed, run_dir, experiments))

    runs.sort(key=lambda item: item[0])
    assert expected_experiments is not None
    predictions: dict[int, dict[str, dict[str, dict[str, np.ndarray]]]] = {}
    split_references: dict[str, dict[str, np.ndarray]] = {}
    for run_seed, run_dir, experiments in runs:
        predictions[run_seed] = {}
        for experiment_name, experiment in experiments.items():
            predictions[run_seed][experiment_name] = {}
            for split_name in SPLITS:
                values = _read_predictions(run_dir, experiment, split_name)
                split_reference = split_references.setdefault(split_name, values)
                _assert_aligned(split_reference, values, f"{run_dir}/{experiment_name}/{split_name}")
                predictions[run_seed][experiment_name][split_name] = values

    output_dir.mkdir(parents=True, exist_ok=True)
    per_seed_rows: list[dict[str, Any]] = []
    values_by_method: dict[tuple[str, str, str], list[float]] = {}
    for run_seed, _, _ in runs:
        for experiment_name in sorted(expected_experiments):
            for split_name in SPLITS:
                data = predictions[run_seed][experiment_name][split_name]
                metrics = binary_classification_metrics(data["labels"], data["probabilities"])
                per_seed_rows.append(
                    {
                        "seed": run_seed,
                        "experiment": experiment_name,
                        "split": split_name,
                        **metrics,
                    }
                )
                for metric in METRICS:
                    value = metrics[metric]
                    if value is not None:
                        values_by_method.setdefault(
                            (experiment_name, split_name, metric), []
                        ).append(float(value))

    summary_rows: list[dict[str, Any]] = []
    for experiment_name in sorted(expected_experiments):
        for split_name in SPLITS:
            for metric in METRICS:
                values = values_by_method.get((experiment_name, split_name, metric), [])
                summary_rows.append(
                    {
                        "experiment": experiment_name,
                        "split": split_name,
                        "metric": metric,
                        "n_seeds": len(values),
                        "mean": float(np.mean(values)) if values else None,
                        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    }
                )

    rng = np.random.default_rng(seed)
    difference_rows: list[dict[str, Any]] = []
    bootstrap_by_split = {
        split_name: _bootstrap_metric_distributions(
            [
                {
                    experiment_name: predictions[run_seed][experiment_name][split_name]
                    for experiment_name in sorted(expected_experiments)
                }
                for run_seed, _, _ in runs
            ],
            bootstrap_replicates,
            rng,
        )
        for split_name in SPLITS
    }
    for reference_name, comparison_name in _comparison_pairs(expected_experiments):
        for split_name in SPLITS:
            for metric in METRICS:
                deltas = []
                for run_seed, _, _ in runs:
                    labels = predictions[run_seed][reference_name][split_name]["labels"]
                    reference_scores = predictions[run_seed][reference_name][split_name][
                        "probabilities"
                    ]
                    comparison_scores = predictions[run_seed][comparison_name][split_name][
                        "probabilities"
                    ]
                    reference_metric = binary_classification_metrics(labels, reference_scores)[metric]
                    comparison_metric = binary_classification_metrics(labels, comparison_scores)[metric]
                    if reference_metric is not None and comparison_metric is not None:
                        deltas.append(float(comparison_metric) - float(reference_metric))
                if not deltas:
                    continue
                reference_bootstrap = bootstrap_by_split[split_name][reference_name][metric]
                comparison_bootstrap = bootstrap_by_split[split_name][comparison_name][metric]
                if not len(reference_bootstrap) or len(reference_bootstrap) != len(
                    comparison_bootstrap
                ):
                    continue
                bootstrap_deltas = comparison_bootstrap - reference_bootstrap
                lower, upper = np.quantile(bootstrap_deltas, [0.025, 0.975])
                difference_rows.append(
                    {
                        "reference": reference_name,
                        "comparison": comparison_name,
                        "split": split_name,
                        "metric": metric,
                        "n_seeds": len(deltas),
                        "mean_delta": float(np.mean(deltas)),
                        "ci_95_lower": float(lower),
                        "ci_95_upper": float(upper),
                    }
                )

    per_seed_path = output_dir / "metrics_by_seed.csv"
    summary_path = output_dir / "metrics_summary.csv"
    differences_path = output_dir / "paired_differences.csv"
    _write_csv(
        per_seed_path,
        ["seed", "experiment", "split", "count", "positive_rate", "auroc", "auprc"],
        per_seed_rows,
    )
    _write_csv(
        summary_path,
        ["experiment", "split", "metric", "n_seeds", "mean", "std"],
        summary_rows,
    )
    _write_csv(
        differences_path,
        [
            "reference",
            "comparison",
            "split",
            "metric",
            "n_seeds",
            "mean_delta",
            "ci_95_lower",
            "ci_95_upper",
        ],
        difference_rows,
    )
    plot_paths = {}
    for split_name in SPLITS:
        plot_path = output_dir / f"auroc-{split_name}.svg"
        _write_auroc_svg(plot_path, summary_rows, split_name)
        plot_paths[split_name] = plot_path
    return {
        "per_seed": per_seed_path,
        "summary": summary_path,
        "paired_differences": differences_path,
        **{f"auroc_{split}": path for split, path in plot_paths.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    outputs = summarize_runs(
        args.run_dirs,
        args.output_dir,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
