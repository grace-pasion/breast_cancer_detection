from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
from typing import Any

import numpy as np

from context_swap.metrics import binary_classification_metrics
from context_swap.summarize import (
    _assert_aligned,
    _read_predictions,
    _resample_slide_clusters,
)

METRICS = ("auroc", "auprc", "brier_score")


def _read_fold(run_dir: Path) -> dict[str, Any]:
    results_path = run_dir / "results.json"
    if not results_path.is_file():
        raise ValueError(f"Missing aggregated results file: {results_path}")
    result = json.loads(results_path.read_text())
    if result.get("dataset") != "Camelyon17-WILDS" or result.get("complete") is not True:
        raise ValueError(f"Run must be a complete Camelyon17-WILDS run: {run_dir}")
    seed = result.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"Run has an invalid seed: {run_dir}")
    experiments = result.get("experiments")
    if not isinstance(experiments, dict) or not experiments:
        raise ValueError(f"Run has no experiments: {run_dir}")

    for experiment_name, experiment in experiments.items():
        if not isinstance(experiment, dict):
            raise TypeError(f"Invalid experiment entry {experiment_name!r} in {results_path}.")
    return {
        "run_dir": run_dir,
        "seed": seed,
        "experiments": experiments,
    }


def _bootstrap_differences(
    reference: dict[str, np.ndarray],
    comparison: dict[str, np.ndarray],
    replicates: int,
    rng: np.random.Generator,
) -> dict[str, dict[str, float | int | None]]:
    distributions: dict[str, list[float]] = {metric: [] for metric in METRICS}
    for _ in range(replicates):
        indices = _resample_slide_clusters(reference, rng)
        labels = reference["labels"][indices]
        reference_metrics = binary_classification_metrics(
            labels, reference["probabilities"][indices]
        )
        comparison_metrics = binary_classification_metrics(
            labels, comparison["probabilities"][indices]
        )
        for metric in METRICS:
            reference_value = reference_metrics[metric]
            comparison_value = comparison_metrics[metric]
            if reference_value is not None and comparison_value is not None:
                distributions[metric].append(float(comparison_value) - float(reference_value))

    summaries: dict[str, dict[str, float | int | None]] = {}
    for metric, values in distributions.items():
        summaries[metric] = {
            "lower": float(np.quantile(values, 0.025)) if values else None,
            "upper": float(np.quantile(values, 0.975)) if values else None,
            "valid_replicates": len(values),
        }
    return summaries


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_report(
    path: Path,
    metric_rows: list[dict[str, Any]],
    difference_rows: list[dict[str, Any]],
    direction_rows: list[dict[str, Any]],
) -> None:
    def table(headers: tuple[str, ...], rows: list[dict[str, Any]]) -> str:
        header_html = "".join(f"<th>{html.escape(header)}</th>" for header in headers)
        row_html = "".join(
            "<tr>"
            + "".join(f"<td>{html.escape(str(row.get(header, '')))}</td>" for header in headers)
            + "</tr>"
            for row in rows
        )
        return f"<table><thead><tr>{header_html}</tr></thead><tbody>{row_html}</tbody></table>"

    sections = [
        "<h2>Validation metrics by fold</h2>",
        table(
            ("validation_hospital", "seed", "experiment", "metric", "value", "sample_count"),
            metric_rows,
        ),
        "<h2>Within-fold paired differences from baseline</h2>",
        table(
            (
                "validation_hospital",
                "comparison",
                "metric",
                "difference",
                "ci_lower",
                "ci_upper",
                "valid_replicates",
            ),
            difference_rows,
        ),
        "<h2>Direction consistency across folds</h2>",
        table(
            (
                "comparison",
                "metric",
                "fold_count",
                "improved_folds",
                "worsened_folds",
                "unchanged_folds",
                "undefined_folds",
                "same_direction",
            ),
            direction_rows,
        ),
        (
            "<p>All metrics use validation predictions only. AUROC and AUPRC are "
            "higher-is-better; Brier score is lower-is-better. Each fold is reported "
            "separately; no cross-fold pooled estimate is calculated. Paired "
            "intervals resample validation slides within a fold and do not capture "
            "training-seed or hospital-population uncertainty. The folds use "
            "different training hospitals and may use different seeds, so direction "
            "consistency is descriptive, not an inferential test.</p>"
        ),
    ]
    path.write_text(
        "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\">"
        "<title>Fold-aware validation comparison</title>"
        "<style>body{font:15px sans-serif;max-width:1100px;margin:2rem auto}"
        "table{border-collapse:collapse;margin:1rem 0 2rem}th,td{border:1px solid "
        "#bbb;padding:.4rem .6rem;text-align:left}th{background:#eee}</style>"
        "<body><h1>Fold-aware validation comparison</h1>"
        + "".join(sections)
        + "</body></html>\n"
    )


def compare_validation_folds(
    run_dirs: list[Path],
    output_dir: Path,
    bootstrap_replicates: int = 200,
    seed: int = 42,
) -> dict[str, Path]:
    """Compare common conditions on distinct validation hospitals, without pooling folds."""
    if len(run_dirs) < 2:
        raise ValueError("Provide at least two completed run directories.")
    if bootstrap_replicates < 1 or seed < 0:
        raise ValueError("Bootstrap replicate count must be positive and seed non-negative.")
    resolved_output = output_dir.resolve()
    resolved_runs = [run_dir.resolve() for run_dir in run_dirs]
    if len(set(resolved_runs)) != len(resolved_runs):
        raise ValueError("Run directories must be distinct.")
    if any(resolved_output == run_dir or run_dir in resolved_output.parents for run_dir in resolved_runs):
        raise ValueError("Output directory must not be a run directory or inside one.")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing output directory: {output_dir}")

    folds = [_read_fold(run_dir) for run_dir in resolved_runs]
    common_experiments = set(folds[0]["experiments"])
    for fold in folds[1:]:
        common_experiments.intersection_update(fold["experiments"])
    if "baseline" not in common_experiments or len(common_experiments) < 2:
        raise ValueError(
            "Runs must share the baseline and at least one additional experiment condition."
        )
    experiment_names = sorted(common_experiments)
    for fold in folds:
        validation: dict[str, dict[str, np.ndarray]] = {}
        for experiment_name in experiment_names:
            prediction = _read_predictions(
                fold["run_dir"],
                fold["experiments"][experiment_name],
                "validation",
            )
            if validation:
                _assert_aligned(
                    next(iter(validation.values())),
                    prediction,
                    f"{fold['run_dir']}/{experiment_name}/validation",
                )
            validation[experiment_name] = prediction
        reference = validation["baseline"]
        hospital_ids = np.unique(reference["hospital_ids"])
        if len(hospital_ids) != 1:
            raise ValueError(
                f"Validation predictions in {fold['run_dir']} must contain exactly one "
                f"hospital; found {hospital_ids.tolist()}."
            )
        fold["validation"] = validation
        fold["validation_hospital"] = int(hospital_ids[0])
        fold["sample_count"] = len(reference["labels"])

    folds.sort(key=lambda fold: (fold["validation_hospital"], fold["seed"]))
    validation_hospitals = [fold["validation_hospital"] for fold in folds]
    if len(set(validation_hospitals)) != len(validation_hospitals):
        raise ValueError("Each run must use a distinct validation hospital.")

    metric_rows: list[dict[str, Any]] = []
    difference_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)

    for fold in folds:
        predictions = fold["validation"]
        baseline = predictions["baseline"]
        metrics_by_experiment: dict[str, dict[str, float | int | None]] = {}
        for experiment_name in experiment_names:
            data = predictions[experiment_name]
            _assert_aligned(baseline, data, f"{fold['run_dir']}/{experiment_name}/validation")
            metrics = binary_classification_metrics(data["labels"], data["probabilities"])
            metrics_by_experiment[experiment_name] = metrics
            for metric in METRICS:
                metric_rows.append(
                    {
                        "validation_hospital": fold["validation_hospital"],
                        "seed": fold["seed"],
                        "experiment": experiment_name,
                        "metric": metric,
                        "value": metrics[metric],
                        "sample_count": fold["sample_count"],
                        "positive_rate": metrics["positive_rate"],
                    }
                )

        for experiment_name in experiment_names:
            if experiment_name == "baseline":
                continue
            comparison = predictions[experiment_name]
            intervals = _bootstrap_differences(
                baseline,
                comparison,
                bootstrap_replicates,
                rng,
            )
            for metric in METRICS:
                reference_value = metrics_by_experiment["baseline"][metric]
                comparison_value = metrics_by_experiment[experiment_name][metric]
                difference = (
                    float(comparison_value) - float(reference_value)
                    if reference_value is not None and comparison_value is not None
                    else None
                )
                interval = intervals[metric]
                difference_rows.append(
                    {
                        "validation_hospital": fold["validation_hospital"],
                        "seed": fold["seed"],
                        "reference": "baseline",
                        "comparison": experiment_name,
                        "metric": metric,
                        "difference": difference,
                        "ci_lower": interval["lower"],
                        "ci_upper": interval["upper"],
                        "valid_replicates": interval["valid_replicates"],
                        "bootstrap_replicates": bootstrap_replicates,
                    }
                )

    direction_rows: list[dict[str, Any]] = []
    contrasts = sorted({row["comparison"] for row in difference_rows})
    for comparison in contrasts:
        for metric in METRICS:
            rows = [
                row
                for row in difference_rows
                if row["comparison"] == comparison and row["metric"] == metric
            ]
            signs: list[str] = []
            for row in rows:
                difference = row["difference"]
                if difference is None:
                    signs.append("undefined")
                    continue
                oriented_difference = -float(difference) if metric == "brier_score" else float(difference)
                if oriented_difference > 0:
                    signs.append("improved")
                elif oriented_difference < 0:
                    signs.append("worsened")
                else:
                    signs.append("unchanged")
            direction_rows.append(
                {
                    "comparison": comparison,
                    "metric": metric,
                    "fold_count": len(rows),
                    "improved_folds": signs.count("improved"),
                    "worsened_folds": signs.count("worsened"),
                    "unchanged_folds": signs.count("unchanged"),
                    "undefined_folds": signs.count("undefined"),
                    "same_direction": len(set(signs)) == 1
                    and signs[0] in {"improved", "worsened"},
                }
            )

    output_dir.mkdir(parents=True)
    metrics_path = output_dir / "validation_metrics.csv"
    differences_path = output_dir / "paired_validation_differences.csv"
    directions_path = output_dir / "direction_consistency.csv"
    report_path = output_dir / "fold_comparison.html"
    metadata_path = output_dir / "run_metadata.json"
    _write_csv(
        metrics_path,
        [
            "validation_hospital",
            "seed",
            "experiment",
            "metric",
            "value",
            "sample_count",
            "positive_rate",
        ],
        metric_rows,
    )
    _write_csv(
        differences_path,
        [
            "validation_hospital",
            "seed",
            "reference",
            "comparison",
            "metric",
            "difference",
            "ci_lower",
            "ci_upper",
            "valid_replicates",
            "bootstrap_replicates",
        ],
        difference_rows,
    )
    _write_csv(
        directions_path,
        [
            "comparison",
            "metric",
            "fold_count",
            "improved_folds",
            "worsened_folds",
            "unchanged_folds",
            "undefined_folds",
            "same_direction",
        ],
        direction_rows,
    )
    _write_report(report_path, metric_rows, difference_rows, direction_rows)
    metadata_path.write_text(
        json.dumps(
            {
                "dataset": "Camelyon17-WILDS",
                "folds": [
                    {
                        "run_dir": str(fold["run_dir"]),
                        "seed": fold["seed"],
                        "validation_hospital": fold["validation_hospital"],
                        "sample_count": fold["sample_count"],
                    }
                    for fold in folds
                ],
                "experiments": experiment_names,
                "excluded_experiments_by_fold": [
                    {
                        "validation_hospital": fold["validation_hospital"],
                        "experiments": sorted(
                            set(fold["experiments"]) - set(experiment_names)
                        ),
                    }
                    for fold in folds
                ],
                "metrics": list(METRICS),
                "bootstrap_replicates": bootstrap_replicates,
                "bootstrap_seed": seed,
                "validation_only": True,
                "test_predictions_loaded": False,
                "cross_fold_pooled_estimate": False,
                "interpretation": (
                    "Direction consistency is descriptive. Fold training hospitals "
                    "and seeds may differ; slide-bootstrap intervals are conditional "
                    "on each validation fold."
                ),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return {
        "validation_metrics": metrics_path,
        "paired_validation_differences": differences_path,
        "direction_consistency": directions_path,
        "report": report_path,
        "metadata": metadata_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    outputs = compare_validation_folds(
        args.run_dirs,
        args.output_dir,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
