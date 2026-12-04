from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from context_swap.metrics import (
    LOGIT_CLIP_EPSILON,
    binary_classification_metrics,
    signed_logit_change,
)

METRICS = ("auroc", "auprc", "brier_score")
DIRECTIONAL_METRICS = ("signed_probability_change", "signed_logit_change")
REQUIRED_FIELDS = {
    "sample_id",
    "slide_id",
    "source_hospital",
    "label",
    "donor_hospital",
    "donor_sample_id",
    "original_probability",
    "swapped_probability",
}


def _read_pairs(path: Path) -> tuple[str, dict[str, dict[str, Any]]]:
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        missing = REQUIRED_FIELDS - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}.")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Mechanism pair file is empty: {path}")

    variant = rows[0].get("variant", "")
    if not variant or any(row.get("variant") != variant for row in rows):
        raise ValueError(f"Mechanism pair file has missing or inconsistent variants: {path}")

    pairs: dict[str, dict[str, Any]] = {}
    samples: dict[str, tuple[int, int, int]] = {}
    original_by_sample: dict[str, float] = {}
    for row in rows:
        sample_id = row["sample_id"]
        donor_hospital = int(row["donor_hospital"])
        donor_sample_id = row["donor_sample_id"]
        key = f"{sample_id}\x1f{donor_hospital}\x1f{donor_sample_id}"
        if key in pairs:
            raise ValueError(f"Duplicate sample/donor pair {key!r} in {path}.")

        metadata = (
            int(row["slide_id"]),
            int(row["source_hospital"]),
            int(row["label"]),
        )
        if metadata[2] not in (0, 1):
            raise ValueError(f"Non-binary label for sample {sample_id} in {path}.")
        if sample_id in samples and samples[sample_id] != metadata:
            raise ValueError(f"Inconsistent slide/hospital/label metadata for sample {sample_id}.")
        samples[sample_id] = metadata

        original_probability = float(row["original_probability"])
        swapped_probability = float(row["swapped_probability"])
        if (
            not math.isfinite(original_probability)
            or not math.isfinite(swapped_probability)
            or not 0 <= original_probability <= 1
            or not 0 <= swapped_probability <= 1
        ):
            raise ValueError(f"Invalid probability for sample {sample_id} in {path}.")
        if sample_id in original_by_sample and not math.isclose(
            original_by_sample[sample_id], original_probability, rel_tol=0, abs_tol=1e-7
        ):
            raise ValueError(f"Inconsistent original predictions for sample {sample_id} in {path}.")
        original_by_sample[sample_id] = original_probability
        pair = {
            "sample_id": sample_id,
            "slide_id": metadata[0],
            "source_hospital": metadata[1],
            "label": metadata[2],
            "donor_hospital": donor_hospital,
            "donor_sample_id": donor_sample_id,
            "original_probability": original_probability,
            "swapped_probability": swapped_probability,
            "signed_probability_change": swapped_probability - original_probability,
            "signed_logit_change": signed_logit_change(
                original_probability, swapped_probability
            ),
        }
        for field in (
            "absolute_probability_change",
            "feature_displacement_l2",
            "feature_cosine_distance",
            "hospital_direction_alignment",
            "random_direction_alignment",
        ):
            value = row.get(field, "")
            pair[field] = float(value) if value != "" else None
        pairs[key] = pair

    return variant, {
        "pairs": pairs,
        "samples": samples,
        "original_probabilities": original_by_sample,
    }


def _validate_pair_alignment(
    reference: dict[str, Any],
    comparison: dict[str, Any],
) -> None:
    if reference["samples"] != comparison["samples"]:
        raise ValueError(
            "SimCLR and cross-hospital files do not contain aligned validation samples."
        )
    if reference["pairs"].keys() != comparison["pairs"].keys():
        raise ValueError("SimCLR and cross-hospital files do not contain aligned donor pairs.")


def _conditions(pairs: dict[str, dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_donor_hospital: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in pairs.values():
        by_donor_hospital[row["donor_hospital"]].append(row)
    conditions = {
        f"donor_hospital_{hospital_id}": rows
        for hospital_id, rows in sorted(by_donor_hospital.items())
    }
    conditions["swapped_all_donors"] = list(pairs.values())
    source_hospitals = {row["source_hospital"] for row in pairs.values()}
    if len(source_hospitals) == 1:
        source_hospital = next(iter(source_hospitals))
        cross_hospital_rows = [
            row for row in pairs.values() if row["donor_hospital"] != source_hospital
        ]
        if source_hospital in by_donor_hospital and cross_hospital_rows:
            conditions["swapped_cross_hospital_donors"] = cross_hospital_rows
    return conditions


def _bootstrap_sample_ids(
    samples: dict[str, tuple[int, int, int]],
    rng: np.random.Generator,
) -> list[str]:
    clusters: dict[int, dict[int, list[str]]] = defaultdict(lambda: defaultdict(list))
    for sample_id, (slide_id, hospital_id, _) in samples.items():
        clusters[hospital_id][slide_id].append(sample_id)
    selected: list[str] = []
    for slide_groups in clusters.values():
        slide_ids = sorted(slide_groups)
        for position in rng.integers(0, len(slide_ids), size=len(slide_ids)):
            selected.extend(slide_groups[slide_ids[int(position)]])
    return selected


def _metric_values(
    labels: list[int],
    probabilities: list[float],
) -> dict[str, float | None]:
    metrics = binary_classification_metrics(labels, probabilities)
    return {metric: metrics[metric] for metric in METRICS}


def _evaluate_conditions(
    sample_ids: list[str],
    samples: dict[str, tuple[int, int, int]],
    original_probabilities: dict[str, float],
    conditions: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, float | None]]:
    output: dict[str, dict[str, float | None]] = {}
    labels = [samples[sample_id][2] for sample_id in sample_ids]
    original_scores = [original_probabilities[sample_id] for sample_id in sample_ids]
    output["original"] = _metric_values(labels, original_scores)

    for condition, rows in conditions.items():
        rows_by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            rows_by_sample[row["sample_id"]].append(row)
        condition_labels: list[int] = []
        scores: list[float] = []
        for sample_id in sample_ids:
            for row in rows_by_sample[sample_id]:
                condition_labels.append(samples[sample_id][2])
                scores.append(row["swapped_probability"])
        output[condition] = _metric_values(condition_labels, scores)
    return output


def _summarize_metric(
    point: float | None,
    replicates: list[float | None],
    bootstrap_replicates: int,
) -> dict[str, float | int | None]:
    valid = np.asarray([value for value in replicates if value is not None], dtype=np.float64)
    if point is None or not len(valid):
        lower = upper = None
    else:
        lower, upper = np.quantile(valid, [0.025, 0.975]).tolist()
    return {
        "estimate": point,
        "ci_95_lower": lower,
        "ci_95_upper": upper,
        "bootstrap_replicates": bootstrap_replicates,
        "valid_replicates": len(valid),
    }


def _directional_sample_values(
    pairs: dict[str, dict[str, Any]],
) -> tuple[dict[tuple[int, int, str], dict[str, float]], dict[tuple[int, int], int]]:
    values_by_center: dict[tuple[int, int, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    pair_counts: Counter[tuple[int, int]] = Counter()
    for row in pairs.values():
        group = (row["donor_hospital"], row["label"])
        sample_id = row["sample_id"]
        values_by_center[(*group, "signed_probability_change")][sample_id].append(
            row["signed_probability_change"]
        )
        values_by_center[(*group, "signed_logit_change")][sample_id].append(
            row["signed_logit_change"]
        )
        pair_counts[group] += 1
    return (
        {
            group: {
                sample_id: float(np.mean(sample_values))
                for sample_id, sample_values in by_sample.items()
            }
            for group, by_sample in values_by_center.items()
        },
        dict(pair_counts),
    )


def _weighted_directional_estimates(
    sample_values: dict[tuple[int, int, str], dict[str, float]],
    selected_sample_ids: list[str],
) -> dict[tuple[int, int, str], float | None]:
    weights = Counter(selected_sample_ids)
    estimates: dict[tuple[int, int, str], float | None] = {}
    for group, values_by_sample in sample_values.items():
        included = [
            (value, weights[sample_id])
            for sample_id, value in values_by_sample.items()
            if weights[sample_id]
        ]
        total_weight = sum(weight for _, weight in included)
        estimates[group] = (
            sum(value * weight for value, weight in included) / total_weight
            if total_weight
            else None
        )
    return estimates


def _write_directional_context_bias(
    output_dir: Path,
    model_data: dict[str, dict[str, Any]],
    bootstrap_sample_ids: list[list[str]],
    bootstrap_replicates: int,
) -> dict[str, Any]:
    output_path = output_dir / "directional_context_bias.csv"
    fields = (
        "variant",
        "donor_hospital",
        "source_label",
        "metric",
        "estimate",
        "ci_95_lower",
        "ci_95_upper",
        "unique_centers",
        "prediction_count",
        "bootstrap_replicates",
        "valid_replicates",
    )
    rows_written = 0
    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for variant, data in model_data.items():
            sample_values, pair_counts = _directional_sample_values(data["pairs"])
            point_estimates = _weighted_directional_estimates(
                sample_values, list(data["samples"])
            )
            replicate_estimates = [
                _weighted_directional_estimates(sample_values, sample_ids)
                for sample_ids in bootstrap_sample_ids
            ]
            for group, center_values in sorted(sample_values.items()):
                donor_hospital, source_label, metric = group
                summary = _summarize_metric(
                    point_estimates[group],
                    [replicate[group] for replicate in replicate_estimates],
                    bootstrap_replicates,
                )
                writer.writerow(
                    {
                        "variant": variant,
                        "donor_hospital": donor_hospital,
                        "source_label": source_label,
                        "metric": metric,
                        **summary,
                        "unique_centers": len(center_values),
                        "prediction_count": pair_counts[(donor_hospital, source_label)],
                    }
                )
                rows_written += 1
    return {
        "output": output_path.name,
        "rows": rows_written,
        "metrics": list(DIRECTIONAL_METRICS),
        "change_definition": "context-swapped minus original prediction",
        "positive_change_interpretation": "shift toward a tumor prediction",
        "logit_clip_epsilon": LOGIT_CLIP_EPSILON,
    }


def _write_analysis(
    output_dir: Path,
    model_data: dict[str, dict[str, Any]],
    bootstrap_values: dict[str, list[dict[str, dict[str, float | None]]]],
    point_values: dict[str, dict[str, dict[str, float | None]]],
    bootstrap_replicates: int,
    seed: int,
) -> dict[str, Any]:
    metric_path = output_dir / "performance_metrics.csv"
    difference_path = output_dir / "paired_metric_changes.csv"
    model_names = list(model_data)

    with metric_path.open("w", newline="") as file:
        fields = (
            "variant",
            "condition",
            "metric",
            "estimate",
            "ci_95_lower",
            "ci_95_upper",
            "unique_centers",
            "prediction_count",
            "bootstrap_replicates",
            "valid_replicates",
        )
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for variant in model_names:
            conditions = ["original", *model_data[variant]["conditions"]]
            for condition in conditions:
                for metric in METRICS:
                    summary = _summarize_metric(
                        point_values[variant][condition][metric],
                        [result[condition][metric] for result in bootstrap_values[variant]],
                        bootstrap_replicates,
                    )
                    count = (
                        len(model_data[variant]["samples"])
                        if condition == "original"
                        else len(model_data[variant]["conditions"][condition])
                    )
                    writer.writerow(
                        {
                            "variant": variant,
                            "condition": condition,
                            "metric": metric,
                            **summary,
                            "unique_centers": len(model_data[variant]["samples"]),
                            "prediction_count": count,
                        }
                    )

    with difference_path.open("w", newline="") as file:
        fields = (
            "contrast",
            "reference_condition",
            "comparison_condition",
            "metric",
            "estimate",
            "ci_95_lower",
            "ci_95_upper",
            "bootstrap_replicates",
            "valid_replicates",
        )
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for variant in model_names:
            swapped_conditions = list(model_data[variant]["conditions"])
            for condition in swapped_conditions:
                for metric in METRICS:
                    delta = [
                        result[condition][metric] - result["original"][metric]
                        if result[condition][metric] is not None
                        and result["original"][metric] is not None
                        else None
                        for result in bootstrap_values[variant]
                    ]
                    point_reference = point_values[variant]["original"][metric]
                    point_comparison = point_values[variant][condition][metric]
                    estimate = (
                        point_comparison - point_reference
                        if point_comparison is not None and point_reference is not None
                        else None
                    )
                    writer.writerow(
                        {
                            "contrast": f"{condition}_minus_original_for_{variant}",
                            "reference_condition": "original",
                            "comparison_condition": condition,
                            "metric": metric,
                            **_summarize_metric(estimate, delta, bootstrap_replicates),
                        }
                    )

        if len(model_names) == 2:
            simclr_name, cross_hospital_name = model_names
            conditions = ["original", *model_data[simclr_name]["conditions"]]
            for condition in conditions:
                for metric in METRICS:
                    delta = [
                        (cross_result[condition][metric] - simclr_result[condition][metric])
                        if cross_result[condition][metric] is not None
                        and simclr_result[condition][metric] is not None
                        else None
                        for cross_result, simclr_result in zip(
                            bootstrap_values[cross_hospital_name],
                            bootstrap_values[simclr_name],
                            strict=True,
                        )
                    ]
                    point_reference = point_values[simclr_name][condition][metric]
                    point_comparison = point_values[cross_hospital_name][condition][metric]
                    estimate = (
                        point_comparison - point_reference
                        if point_comparison is not None and point_reference is not None
                        else None
                    )
                    writer.writerow(
                        {
                            "contrast": f"{cross_hospital_name}_minus_{simclr_name}",
                            "reference_condition": f"{simclr_name}:{condition}",
                            "comparison_condition": f"{cross_hospital_name}:{condition}",
                            "metric": metric,
                            **_summarize_metric(estimate, delta, bootstrap_replicates),
                        }
                    )

            source_hospitals = {
                hospital_id for _, hospital_id, _ in model_data[simclr_name]["samples"].values()
            }
            if (
                simclr_name == "simclr-frozen"
                and cross_hospital_name == "cross-hospital-frozen"
                and len(source_hospitals) == 1
            ):
                same_hospital_condition = f"donor_hospital_{next(iter(source_hospitals))}"
                interaction_conditions = ("swapped_cross_hospital_donors", same_hospital_condition)
                if all(
                    condition in model_data[simclr_name]["conditions"]
                    and condition in model_data[cross_hospital_name]["conditions"]
                    for condition in interaction_conditions
                ):
                    cross_condition, same_condition = interaction_conditions
                    for metric in METRICS:
                        delta = []
                        for cross_result, simclr_result in zip(
                            bootstrap_values[cross_hospital_name],
                            bootstrap_values[simclr_name],
                            strict=True,
                        ):
                            values = (
                                cross_result[cross_condition][metric],
                                cross_result[same_condition][metric],
                                simclr_result[cross_condition][metric],
                                simclr_result[same_condition][metric],
                            )
                            if not all(value is not None for value in values):
                                delta.append(None)
                            else:
                                numeric_values = [float(value) for value in values]
                                cross_origin_change = numeric_values[0] - numeric_values[1]
                                simclr_origin_change = numeric_values[2] - numeric_values[3]
                                delta.append(cross_origin_change - simclr_origin_change)
                        point_values_for_interaction = (
                            point_values[cross_hospital_name][cross_condition][metric],
                            point_values[cross_hospital_name][same_condition][metric],
                            point_values[simclr_name][cross_condition][metric],
                            point_values[simclr_name][same_condition][metric],
                        )
                        if all(value is not None for value in point_values_for_interaction):
                            numeric_point_values = [
                                float(value) for value in point_values_for_interaction
                            ]
                            estimate = (
                                numeric_point_values[0]
                                - numeric_point_values[1]
                                - numeric_point_values[2]
                                + numeric_point_values[3]
                            )
                        else:
                            estimate = None
                        writer.writerow(
                            {
                                "contrast": "pretraining_x_donor_origin_interaction",
                                "reference_condition": (
                                    f"{simclr_name}:cross_hospital_minus_same_hospital"
                                ),
                                "comparison_condition": (
                                    f"{cross_hospital_name}:cross_hospital_minus_same_hospital"
                                ),
                                "metric": metric,
                                **_summarize_metric(estimate, delta, bootstrap_replicates),
                            }
                        )

    metadata = {
        "variants": model_names,
        "validation_hospital_ids": sorted(
            {
                hospital_id
                for model in model_data.values()
                for _, hospital_id, _ in model["samples"].values()
            }
        ),
        "center_count": len(next(iter(model_data.values()))["samples"]),
        "donor_hospitals": sorted(
            {row["donor_hospital"] for row in next(iter(model_data.values()))["pairs"].values()}
        ),
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": seed,
        "bootstrap_unit": "whole validation slides sampled with replacement within hospital",
        "paired": True,
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    return metadata


def run_mechanism_performance(
    simclr_pairs: Path,
    cross_hospital_pairs: Path,
    output_dir: Path,
    bootstrap_replicates: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare original and context-swapped validation performance with paired slide bootstrap."""
    if bootstrap_replicates < 1:
        raise ValueError("Bootstrap replicate count must be at least one.")
    if seed < 0:
        raise ValueError("Bootstrap seed must be non-negative.")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing output directory: {output_dir}")

    simclr_variant, simclr = _read_pairs(simclr_pairs)
    cross_variant, cross_hospital = _read_pairs(cross_hospital_pairs)
    if simclr_variant == cross_variant:
        raise ValueError("The pair files must represent two different model variants.")
    _validate_pair_alignment(simclr, cross_hospital)

    model_data = {simclr_variant: simclr, cross_variant: cross_hospital}
    for data in model_data.values():
        data["conditions"] = _conditions(data["pairs"])
    point_values = {
        variant: _evaluate_conditions(
            list(data["samples"]),
            data["samples"],
            data["original_probabilities"],
            data["conditions"],
        )
        for variant, data in model_data.items()
    }

    rng = np.random.default_rng(seed)
    bootstrap_values: dict[str, list[dict[str, dict[str, float | None]]]] = {
        variant: [] for variant in model_data
    }
    bootstrap_sample_ids: list[list[str]] = []
    reference_data = next(iter(model_data.values()))
    for _ in range(bootstrap_replicates):
        sample_ids = _bootstrap_sample_ids(reference_data["samples"], rng)
        bootstrap_sample_ids.append(sample_ids)
        for variant, data in model_data.items():
            bootstrap_values[variant].append(
                _evaluate_conditions(
                    sample_ids,
                    data["samples"],
                    data["original_probabilities"],
                    data["conditions"],
                )
            )

    output_dir.mkdir(parents=True)
    metadata = _write_analysis(
        output_dir,
        model_data,
        bootstrap_values,
        point_values,
        bootstrap_replicates,
        seed,
    )
    metadata["directional_context_bias"] = _write_directional_context_bias(
        output_dir,
        model_data,
        bootstrap_sample_ids,
        bootstrap_replicates,
    )
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate original versus context-swapped predictions with slide bootstrap."
    )
    parser.add_argument("--simclr-pairs", type=Path, required=True)
    parser.add_argument("--cross-hospital-pairs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    metadata = run_mechanism_performance(
        args.simclr_pairs,
        args.cross_hospital_pairs,
        args.output_dir,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
