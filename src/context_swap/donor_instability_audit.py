from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from context_swap.context_instability import (
    COMPARISON_FIELDS,
    METRIC_FIELDS,
    SPLITS,
    _paired_patches,
    _Patch,
    _summarize_group,
)
from context_swap.dose_response_comparison import SUPPORTED_MODELS
from context_swap.selective_prediction import _group_slide_indices, _sample_slide_weights

CONFIDENCE_BOUNDS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
DONOR_METRIC_FIELDS = (
    *METRIC_FIELDS[:4],
    "instability_source",
    "donor_hospital",
    *METRIC_FIELDS[4:],
)
DONOR_COMPARISON_FIELDS = (
    *COMPARISON_FIELDS[:4],
    "instability_source",
    "donor_hospital",
    *COMPARISON_FIELDS[4:],
)
CONDITIONAL_AUC_FIELDS = (
    "model",
    "split",
    "split_role",
    "hospital_id",
    "instability_source",
    "donor_hospital",
    "confidence_lower",
    "confidence_upper",
    "patch_count",
    "error_count",
    "correct_count",
    "slide_count",
    "estimate_auc",
    "ci_lower",
    "ci_upper",
    "valid_replicates",
    "requested_replicates",
    "status",
)


def _score_sources(
    patches: list[_Patch],
) -> list[tuple[str, int | None]]:
    donor_hospitals = patches[0].donor_hospitals
    return [("pooled", None)] + [
        (f"donor_{hospital_id}", hospital_id) for hospital_id in donor_hospitals
    ]


def _patch_scores(
    patches: list[_Patch],
    donor_hospital: int | None,
) -> np.ndarray:
    if donor_hospital is None:
        return np.asarray([patch.instability for patch in patches], dtype=np.float64)
    return np.asarray(
        [
            dict(patch.donor_instabilities)[donor_hospital]
            for patch in patches
        ],
        dtype=np.float64,
    )


def _confidence_band_indices(confidence: np.ndarray) -> tuple[np.ndarray, ...]:
    indices = np.searchsorted(CONFIDENCE_BOUNDS[1:], confidence, side="right")
    indices = np.minimum(indices, len(CONFIDENCE_BOUNDS) - 2)
    return tuple(
        np.flatnonzero(indices == band_index)
        for band_index in range(len(CONFIDENCE_BOUNDS) - 1)
    )


def _weighted_auc(
    labels: np.ndarray,
    scores: np.ndarray,
    weights: np.ndarray,
) -> float | None:
    included = weights > 0
    weighted_labels = labels[included]
    if np.unique(weighted_labels).size != 2:
        return None
    return float(
        roc_auc_score(
            weighted_labels,
            scores[included],
            sample_weight=weights[included],
        )
    )


def _conditional_auc_rows(
    patches: list[_Patch],
    bootstrap_replicates: int,
    seed: int,
) -> list[dict[str, Any]]:
    labels = np.asarray([patch.label for patch in patches], dtype=np.int64)
    probabilities = np.asarray([patch.probability for patch in patches], dtype=np.float64)
    errors = ((probabilities >= 0.5) != labels).astype(np.int64)
    confidence = np.maximum(probabilities, 1.0 - probabilities)
    band_indices = _confidence_band_indices(confidence)
    prediction_data = {
        "hospital_ids": np.asarray([patch.hospital_id for patch in patches], dtype=np.int64),
        "slide_ids": np.asarray([patch.slide_id for patch in patches], dtype=np.int64),
    }
    slide_groups = _group_slide_indices(prediction_data)
    rng = np.random.default_rng(seed)
    bootstrap_weights = [
        _sample_slide_weights(slide_groups, rng)
        for _ in range(bootstrap_replicates)
    ]
    split = patches[0].split
    split_role = "primary" if split == "validation" else "descriptive_only"
    model = patches[0].model
    hospital_id = patches[0].hospital_id
    rows: list[dict[str, Any]] = []

    for source_name, donor_hospital in _score_sources(patches):
        instability = _patch_scores(patches, donor_hospital)
        for band_index, indices in enumerate(band_indices):
            band_labels = errors[indices]
            band_scores = instability[indices]
            point_estimate = _weighted_auc(
                band_labels,
                band_scores,
                np.ones(len(indices), dtype=np.int64),
            )
            estimates = [
                auc
                for sample_weights in bootstrap_weights
                if (
                    auc := _weighted_auc(
                        band_labels,
                        band_scores,
                        sample_weights[indices],
                    )
                )
                is not None
            ]
            if point_estimate is None:
                status = "insufficient_class_variation"
                lower: float | str = ""
                upper: float | str = ""
            elif not estimates:
                status = "no_valid_bootstrap_replicates"
                lower = ""
                upper = ""
            else:
                status = "ok"
                lower, upper = (
                    float(value)
                    for value in np.quantile(estimates, [0.025, 0.975])
                )
            rows.append(
                {
                    "model": model,
                    "split": split,
                    "split_role": split_role,
                    "hospital_id": hospital_id,
                    "instability_source": source_name,
                    "donor_hospital": "" if donor_hospital is None else donor_hospital,
                    "confidence_lower": f"{CONFIDENCE_BOUNDS[band_index]:.2f}",
                    "confidence_upper": f"{CONFIDENCE_BOUNDS[band_index + 1]:.2f}",
                    "patch_count": len(indices),
                    "error_count": int(band_labels.sum()),
                    "correct_count": int(len(indices) - band_labels.sum()),
                    "slide_count": len({patches[index].slide_id for index in indices}),
                    "estimate_auc": "" if point_estimate is None else point_estimate,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "valid_replicates": len(estimates),
                    "requested_replicates": bootstrap_replicates,
                    "status": status,
                }
            )
    return rows


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_donor_instability_audit(
    predictions_csv: Path,
    output_dir: Path,
    split_names: tuple[str, ...] = ("validation", "test"),
    bootstrap_replicates: int = 500,
    seed: int = 42,
    models: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    if not split_names or len(set(split_names)) != len(split_names):
        raise ValueError("Select one or more distinct evaluation splits.")
    if set(split_names) - set(SPLITS) or "validation" not in split_names:
        raise ValueError("Validation is required as the primary split.")
    if bootstrap_replicates < 1 or seed < 0:
        raise ValueError("Bootstrap replicates must be positive and seed non-negative.")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing output directory: {output_dir}")

    patches, donor_hospitals_by_split = _paired_patches(
        predictions_csv,
        split_names,
        models,
    )
    selected_models = tuple(
        model for model in SUPPORTED_MODELS if any(patch.model == model for patch in patches)
    )
    metric_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    conditional_rows: list[dict[str, Any]] = []
    sample_counts: dict[str, dict[str, dict[str, int]]] = {}
    for split in split_names:
        sample_counts[split] = {}
        hospital_ids = sorted(
            {patch.hospital_id for patch in patches if patch.split == split}
        )
        for hospital_id in hospital_ids:
            sample_counts[split][str(hospital_id)] = {}
            for model_index, model in enumerate(selected_models):
                group = sorted(
                    (
                        patch
                        for patch in patches
                        if patch.split == split
                        and patch.hospital_id == hospital_id
                        and patch.model == model
                    ),
                    key=lambda patch: patch.sample_id,
                )
                seed_for_group = (
                    seed
                    + SPLITS.index(split) * 1_000_003
                    + model_index * 100_003
                )
                for source_name, donor_hospital in _score_sources(group):
                    score_values = _patch_scores(group, donor_hospital)
                    ranked_group = [
                        replace(patch, instability=float(score))
                        for patch, score in zip(group, score_values, strict=True)
                    ]
                    metrics, comparisons = _summarize_group(
                        ranked_group,
                        bootstrap_replicates,
                        seed_for_group,
                    )
                    metric_rows.extend(
                        {
                            **row,
                            "instability_source": source_name,
                            "donor_hospital": (
                                "" if donor_hospital is None else donor_hospital
                            ),
                        }
                        for row in metrics
                    )
                    comparison_rows.extend(
                        {
                            **row,
                            "instability_source": source_name,
                            "donor_hospital": (
                                "" if donor_hospital is None else donor_hospital
                            ),
                        }
                        for row in comparisons
                    )
                conditional_rows.extend(
                    _conditional_auc_rows(
                        group,
                        bootstrap_replicates,
                        seed_for_group,
                    )
                )
                sample_counts[split][str(hospital_id)][model] = len(group)

    output_dir.mkdir(parents=True, exist_ok=False)
    metrics_path = output_dir / "donor_instability_metrics.csv"
    comparisons_path = output_dir / "donor_instability_comparisons.csv"
    conditional_path = output_dir / "confidence_stratified_auc.csv"
    metadata_path = output_dir / "run_metadata.json"
    _write_csv(metrics_path, DONOR_METRIC_FIELDS, metric_rows)
    _write_csv(comparisons_path, DONOR_COMPARISON_FIELDS, comparison_rows)
    _write_csv(conditional_path, CONDITIONAL_AUC_FIELDS, conditional_rows)

    split_roles = {
        split: "primary" if split == "validation" else "descriptive_only"
        for split in split_names
    }
    metadata = {
        "analysis": "donor-specific context-instability and confidence-miss audit",
        "input_predictions_csv": str(predictions_csv),
        "models": list(selected_models),
        "primary_split": "validation",
        "split_roles": split_roles,
        "test_usage": "descriptive only; no model selection or threshold tuning",
        "donor_hospitals_by_split": donor_hospitals_by_split,
        "donor_instability_score": (
            "mean absolute probability change from the original-context prediction "
            "within each full-context random donor hospital"
        ),
        "pooled_instability_score": (
            "mean absolute probability change across all full-context random donor rows"
        ),
        "risk_comparison": "donor-specific instability ranking minus confidence ranking",
        "confidence_bands": [
            [CONFIDENCE_BOUNDS[index], CONFIDENCE_BOUNDS[index + 1]]
            for index in range(len(CONFIDENCE_BOUNDS) - 1)
        ],
        "conditional_auc": (
            "within each fixed confidence band, AUROC of instability for distinguishing "
            "original prediction errors from correct predictions; 0.5 is chance"
        ),
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": seed,
        "bootstrap_unit": "whole source slides resampled with replacement within hospital",
        "uncertainty_scope": (
            "Within-split slide-sampling uncertainty conditional on selected patches "
            "and donor contexts; not training-seed or hospital-population uncertainty."
        ),
        "training_or_model_inference": False,
        "sample_counts": sample_counts,
        "outputs": {
            "metrics": metrics_path.name,
            "comparisons": comparisons_path.name,
            "confidence_stratified_auc": conditional_path.name,
        },
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Audit donor-specific instability rankings and their error signal "
            "within confidence bands."
        )
    )
    parser.add_argument("--predictions-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=SPLITS,
        default=["validation", "test"],
        help="Validation is primary; test estimates are descriptive only.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=SUPPORTED_MODELS,
        help="Optional aligned model variants; defaults to all supported variants in the input.",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    metadata = run_donor_instability_audit(
        args.predictions_csv,
        args.output_dir,
        split_names=tuple(args.splits),
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
        models=None if args.models is None else tuple(args.models),
    )
    print(f"Donor-instability audit saved to {args.output_dir}")
    print(f"Primary split: {metadata['primary_split']}")
    print(f"Donor hospitals: {metadata['donor_hospitals_by_split']}")


if __name__ == "__main__":
    main()
