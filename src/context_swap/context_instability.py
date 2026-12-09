from __future__ import annotations

import argparse
import csv
import html
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from context_swap.dose_response import PREDICTION_FIELDS
from context_swap.dose_response_comparison import (
    SUPPORTED_MODELS,
    _select_models,
)
from context_swap.selective_prediction import (
    COVERAGES,
    _group_slide_indices,
    _harmonic_numbers,
    _prepare_selective_predictions,
    _PreparedPredictions,
    _sample_slide_weights,
    _weighted_selective_statistics,
)

SPLITS = ("validation", "test")
RANKINGS = ("confidence", "instability", "random")
METRIC_FIELDS = (
    "model",
    "split",
    "split_role",
    "hospital_id",
    "ranking",
    "metric",
    "coverage",
    "estimate",
    "ci_lower",
    "ci_upper",
    "valid_replicates",
    "sample_count",
    "slide_count",
)
COMPARISON_FIELDS = (
    "model",
    "split",
    "split_role",
    "hospital_id",
    "comparison",
    "metric",
    "coverage",
    "estimate_difference",
    "ci_lower",
    "ci_upper",
    "valid_replicates",
    "sample_count",
    "slide_count",
)
PATCH_FIELDS = (
    "model",
    "split",
    "split_role",
    "hospital_id",
    "sample_id",
    "slide_id",
    "label",
    "original_probability",
    "original_error",
    "confidence_score",
    "instability_score",
    "donor_context_count",
    "donor_hospitals",
)
MODEL_COLORS = {
    "baseline": "#1565c0",
    "simclr": "#ff7f0e",
    "cross-hospital": "#d84315",
    "cross-hospital-balanced": "#6a1b9a",
}


@dataclass(frozen=True)
class _Source:
    model: str
    split: str
    hospital_id: int
    sample_id: int
    slide_id: int
    label: int
    probability: float


@dataclass(frozen=True)
class _Context:
    model: str
    split: str
    hospital_id: int
    sample_id: int
    slide_id: int
    label: int
    donor_hospital: int
    donor_replicate: int
    donor_sample_id: int
    donor_slide_id: int
    probability: float


@dataclass(frozen=True)
class _Patch:
    model: str
    split: str
    hospital_id: int
    sample_id: int
    slide_id: int
    label: int
    probability: float
    confidence: float
    instability: float
    donor_hospitals: tuple[int, ...]
    donor_instabilities: tuple[tuple[int, float], ...]
    context_count: int


def _read_int(row: dict[str, str], field: str, line_number: int) -> int:
    try:
        return int(row[field])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid {field} on predictions.csv line {line_number}.") from error


def _read_probability(row: dict[str, str], line_number: int) -> float:
    try:
        probability = float(row["probability"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid probability on predictions.csv line {line_number}.") from error
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError(f"Probability must be finite and in [0, 1] on line {line_number}.")
    return probability


def _read_dose_response(
    predictions_csv: Path,
    splits: tuple[str, ...],
) -> tuple[dict[tuple[str, str, int, int], _Source], dict[tuple[str, str, int, int, int, int], _Context]]:
    if not predictions_csv.is_file():
        raise FileNotFoundError(f"Dose-response predictions do not exist: {predictions_csv}")
    sources: dict[tuple[str, str, int, int], _Source] = {}
    contexts: dict[tuple[str, str, int, int, int, int], _Context] = {}
    with predictions_csv.open(newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames is None or not set(PREDICTION_FIELDS).issubset(reader.fieldnames):
            raise ValueError(f"{predictions_csv} is missing required dose-response columns.")
        for line_number, row in enumerate(reader, start=2):
            model, split = row["model"], row["split"]
            if model not in SUPPORTED_MODELS or split not in splits:
                continue
            mode = row["donor_mode"]
            if mode == "original":
                if float(row["dose"]) != 0:
                    raise ValueError(f"Original-context rows must have zero dose on line {line_number}.")
                hospital_id = _read_int(row, "hospital_id", line_number)
                sample_id = _read_int(row, "sample_id", line_number)
                label = _read_int(row, "label", line_number)
                if label not in (0, 1):
                    raise ValueError(f"Label must be binary on predictions.csv line {line_number}.")
                source = _Source(
                    model=model,
                    split=split,
                    hospital_id=hospital_id,
                    sample_id=sample_id,
                    slide_id=_read_int(row, "slide_id", line_number),
                    label=label,
                    probability=_read_probability(row, line_number),
                )
                key = (model, split, hospital_id, sample_id)
                if key in sources:
                    raise ValueError(f"Duplicate original prediction on line {line_number}.")
                sources[key] = source
                continue
            if mode != "random":
                continue
            try:
                dose = float(row["dose"])
                actual_fraction = float(row["actual_context_fraction"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid dose on predictions.csv line {line_number}.") from error
            if dose != 1.0:
                continue
            if not math.isclose(actual_fraction, 1.0, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(f"Full-replacement rows must have actual fraction 1 on line {line_number}.")
            hospital_id = _read_int(row, "hospital_id", line_number)
            sample_id = _read_int(row, "sample_id", line_number)
            donor_hospital = _read_int(row, "donor_hospital", line_number)
            donor_replicate = _read_int(row, "donor_replicate", line_number)
            if donor_replicate < 0:
                raise ValueError(f"Donor replicate must be non-negative on line {line_number}.")
            label = _read_int(row, "label", line_number)
            if label not in (0, 1):
                raise ValueError(f"Label must be binary on predictions.csv line {line_number}.")
            context = _Context(
                model=model,
                split=split,
                hospital_id=hospital_id,
                sample_id=sample_id,
                slide_id=_read_int(row, "slide_id", line_number),
                label=label,
                donor_hospital=donor_hospital,
                donor_replicate=donor_replicate,
                donor_sample_id=_read_int(row, "donor_sample_id", line_number),
                donor_slide_id=_read_int(row, "donor_slide_id", line_number),
                probability=_read_probability(row, line_number),
            )
            key = (
                model,
                split,
                hospital_id,
                sample_id,
                donor_hospital,
                donor_replicate,
            )
            if key in contexts:
                raise ValueError(f"Duplicate full-replacement prediction on line {line_number}.")
            contexts[key] = context

    return sources, contexts


def _paired_patches(
    predictions_csv: Path,
    split_names: tuple[str, ...],
    models: tuple[str, ...] | None = None,
) -> tuple[list[_Patch], dict[str, list[int]]]:
    sources, contexts = _read_dose_response(predictions_csv, split_names)
    available_models = {key[0] for key in sources} & {key[0] for key in contexts}
    selected_models = _select_models(available_models, models)
    patches: list[_Patch] = []
    donor_hospitals_by_split: dict[str, list[int]] = {}
    for split in split_names:
        source_sets = {
            model: {
                (hospital_id, sample_id)
                for (source_model, source_split, hospital_id, sample_id) in sources
                if source_model == model and source_split == split
            }
            for model in selected_models
        }
        reference_model = selected_models[0]
        reference_source_set = source_sets[reference_model]
        if not reference_source_set or any(
            sample_set != reference_source_set for sample_set in source_sets.values()
        ):
            raise ValueError(f"Original predictions are missing or unaligned for {split}.")
        context_sets = {
            model: {
                key[2:]
                for key in contexts
                if key[0] == model and key[1] == split
            }
            for model in selected_models
        }
        reference_context_set = context_sets[reference_model]
        if not reference_context_set or any(
            context_set != reference_context_set for context_set in context_sets.values()
        ):
            raise ValueError(f"Full-replacement donor predictions are missing or unaligned for {split}.")

        model_draws: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
        contexts_by_patch: dict[tuple[str, int, int, int], list[_Context]] = defaultdict(list)
        for key in sorted(reference_context_set):
            hospital_id, sample_id, donor_hospital, donor_replicate = key
            common = (
                "hospital_id",
                "sample_id",
                "slide_id",
                "label",
                "donor_hospital",
                "donor_replicate",
                "donor_sample_id",
                "donor_slide_id",
            )
            reference_context = contexts[(reference_model, split, *key)]
            for model in selected_models:
                context = contexts[(model, split, *key)]
                if any(
                    getattr(reference_context, field) != getattr(context, field)
                    for field in common
                ):
                    raise ValueError(
                        f"Model donor contexts are not paired for {split} sample {sample_id}."
                    )
                source = sources.get((model, split, hospital_id, sample_id))
                if source is None or (
                    source.slide_id != context.slide_id or source.label != context.label
                ):
                    raise ValueError(f"Original and counterfactual rows are unaligned for {split} sample {sample_id}.")
                contexts_by_patch[(model, hospital_id, sample_id, context.donor_hospital)].append(context)
            model_draws[(hospital_id, sample_id)].add((donor_hospital, donor_replicate))

        hospitals = sorted({key[2] for key in reference_context_set})
        if len(hospitals) < 2:
            raise ValueError(f"At least two donor hospitals are required for instability in {split}.")
        source_hospitals = {hospital_id for hospital_id, _ in reference_source_set}
        if source_hospitals.intersection(hospitals):
            raise ValueError(f"Source hospitals cannot also be donor hospitals in {split}.")
        donor_hospitals_by_split[split] = hospitals
        expected_draws: dict[tuple[int, int], set[tuple[int, int]]] = {}
        for hospital_id, sample_id in reference_source_set:
            draws = model_draws[(hospital_id, sample_id)]
            donor_ids = {donor_hospital for donor_hospital, _ in draws}
            if donor_ids != set(hospitals):
                raise ValueError(
                    f"Sample {sample_id} does not have contexts from every donor hospital in {split}."
                )
            expected_draws[(hospital_id, sample_id)] = draws
        draw_sets_by_hospital: dict[int, set[tuple[tuple[int, int], ...]]] = defaultdict(set)
        for (hospital_id, sample_id), draws in expected_draws.items():
            draw_sets_by_hospital[hospital_id].add(tuple(sorted(draws)))
        if any(len(draw_sets) != 1 for draw_sets in draw_sets_by_hospital.values()):
            raise ValueError(f"Donor contexts must be consistent across source patches in {split}.")

        for model in selected_models:
            for hospital_id, sample_id in sorted(source_sets[model]):
                source = sources[(model, split, hospital_id, sample_id)]
                sample_contexts = [
                    context
                    for donor_hospital in hospitals
                    for context in contexts_by_patch[(model, hospital_id, sample_id, donor_hospital)]
                ]
                shifts = [
                    abs(context.probability - source.probability)
                    for context in sample_contexts
                ]
                donor_instabilities = tuple(
                    (
                        donor_hospital,
                        float(
                            np.mean(
                                [
                                    abs(context.probability - source.probability)
                                    for context in contexts_by_patch[
                                        (model, hospital_id, sample_id, donor_hospital)
                                    ]
                                ]
                            )
                        ),
                    )
                    for donor_hospital in hospitals
                )
                patches.append(
                    _Patch(
                        model=model,
                        split=split,
                        hospital_id=hospital_id,
                        sample_id=sample_id,
                        slide_id=source.slide_id,
                        label=source.label,
                        probability=source.probability,
                        confidence=max(source.probability, 1.0 - source.probability),
                        instability=float(np.mean(shifts)),
                        donor_hospitals=tuple(hospitals),
                        donor_instabilities=donor_instabilities,
                        context_count=len(sample_contexts),
                    )
                )
    return patches, donor_hospitals_by_split


def _prepare_by_risk_score(labels: np.ndarray, scores: np.ndarray) -> _PreparedPredictions:
    if labels.ndim != 1 or scores.ndim != 1 or labels.shape != scores.shape or labels.size == 0:
        raise ValueError("Labels and risk scores must be aligned non-empty vectors.")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("Labels must be binary.")
    if not np.isfinite(scores).all():
        raise ValueError("Risk scores must be finite.")
    order = np.argsort(scores, kind="stable")
    ordered_scores = scores[order]
    group_starts = np.concatenate(
        ([0], np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1]) + 1)
    )
    return _PreparedPredictions(
        order=order,
        sorted_errors=np.asarray([], dtype=np.float64),
        group_starts=group_starts,
        sample_count=len(labels),
    )


def _prepare_instability_ranking(
    labels: np.ndarray,
    probabilities: np.ndarray,
    instability: np.ndarray,
) -> _PreparedPredictions:
    prepared = _prepare_by_risk_score(labels, instability)
    errors = ((probabilities >= 0.5) != labels).astype(np.float64)
    return _PreparedPredictions(
        order=prepared.order,
        sorted_errors=errors[prepared.order],
        group_starts=prepared.group_starts,
        sample_count=prepared.sample_count,
    )


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _summarize_group(
    patches: list[_Patch],
    bootstrap_replicates: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    labels = np.asarray([patch.label for patch in patches], dtype=np.int64)
    probabilities = np.asarray([patch.probability for patch in patches], dtype=np.float64)
    instability = np.asarray([patch.instability for patch in patches], dtype=np.float64)
    prediction_data = {
        "hospital_ids": np.asarray([patch.hospital_id for patch in patches], dtype=np.int64),
        "slide_ids": np.asarray([patch.slide_id for patch in patches], dtype=np.int64),
    }
    slide_groups = _group_slide_indices(prediction_data)
    maximum_sample_count = sum(
        len(hospital_groups) * max(len(indices) for indices in hospital_groups)
        for hospital_groups in slide_groups
    )
    harmonic_numbers = _harmonic_numbers(maximum_sample_count)
    prepared = {
        "confidence": _prepare_selective_predictions(labels, probabilities),
        "instability": _prepare_instability_ranking(labels, probabilities, instability),
        "random": _prepare_instability_ranking(labels, probabilities, np.zeros(len(labels))),
    }
    unit_weights = np.ones(len(labels), dtype=np.int64)
    point_statistics = {
        ranking: _weighted_selective_statistics(
            ranking_data,
            unit_weights,
            COVERAGES,
            harmonic_numbers,
        )
        for ranking, ranking_data in prepared.items()
    }
    bootstrap = {
        ranking: {
            "risk": np.empty((bootstrap_replicates, len(COVERAGES)), dtype=np.float64),
            "aurc": np.empty(bootstrap_replicates, dtype=np.float64),
        }
        for ranking in RANKINGS
    }
    rng = np.random.default_rng(seed)
    for replicate_index in range(bootstrap_replicates):
        sample_weights = _sample_slide_weights(slide_groups, rng)
        for ranking, ranking_data in prepared.items():
            statistics = _weighted_selective_statistics(
                ranking_data,
                sample_weights,
                COVERAGES,
                harmonic_numbers,
            )
            bootstrap[ranking]["risk"][replicate_index] = [
                statistics["risk_by_coverage"][coverage] for coverage in COVERAGES
            ]
            bootstrap[ranking]["aurc"][replicate_index] = statistics["aurc"]

    model = patches[0].model
    split = patches[0].split
    hospital_id = patches[0].hospital_id
    split_role = "primary" if split == "validation" else "descriptive_only"
    slide_count = len({patch.slide_id for patch in patches})
    metric_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    for ranking in RANKINGS:
        for coverage_index, coverage in enumerate(COVERAGES):
            low, high = np.quantile(
                bootstrap[ranking]["risk"][:, coverage_index],
                [0.025, 0.975],
            )
            metric_rows.append(
                {
                    "model": model,
                    "split": split,
                    "split_role": split_role,
                    "hospital_id": hospital_id,
                    "ranking": ranking,
                    "metric": "selective_error_rate",
                    "coverage": f"{coverage:.2f}",
                    "estimate": point_statistics[ranking]["risk_by_coverage"][coverage],
                    "ci_lower": float(low),
                    "ci_upper": float(high),
                    "valid_replicates": bootstrap_replicates,
                    "sample_count": len(patches),
                    "slide_count": slide_count,
                }
            )
        low, high = np.quantile(bootstrap[ranking]["aurc"], [0.025, 0.975])
        metric_rows.append(
            {
                "model": model,
                "split": split,
                "split_role": split_role,
                "hospital_id": hospital_id,
                "ranking": ranking,
                "metric": "aurc",
                "coverage": "",
                "estimate": point_statistics[ranking]["aurc"],
                "ci_lower": float(low),
                "ci_upper": float(high),
                "valid_replicates": bootstrap_replicates,
                "sample_count": len(patches),
                "slide_count": slide_count,
            }
        )
    for metric, coverage_index in (
        [("selective_error_rate", index) for index in range(len(COVERAGES))]
        + [("aurc", -1)]
    ):
        confidence_distribution = (
            bootstrap["confidence"]["aurc"]
            if coverage_index == -1
            else bootstrap["confidence"]["risk"][:, coverage_index]
        )
        instability_distribution = (
            bootstrap["instability"]["aurc"]
            if coverage_index == -1
            else bootstrap["instability"]["risk"][:, coverage_index]
        )
        difference_distribution = instability_distribution - confidence_distribution
        if coverage_index == -1:
            point_difference = (
                point_statistics["instability"]["aurc"]
                - point_statistics["confidence"]["aurc"]
            )
            coverage = ""
        else:
            coverage_value = COVERAGES[coverage_index]
            point_difference = (
                point_statistics["instability"]["risk_by_coverage"][coverage_value]
                - point_statistics["confidence"]["risk_by_coverage"][coverage_value]
            )
            coverage = f"{coverage_value:.2f}"
        low, high = np.quantile(difference_distribution, [0.025, 0.975])
        comparison_rows.append(
            {
                "model": model,
                "split": split,
                "split_role": split_role,
                "hospital_id": hospital_id,
                "comparison": "instability_minus_confidence",
                "metric": metric,
                "coverage": coverage,
                "estimate_difference": point_difference,
                "ci_lower": float(low),
                "ci_upper": float(high),
                "valid_replicates": bootstrap_replicates,
                "sample_count": len(patches),
                "slide_count": slide_count,
            }
        )
    return metric_rows, comparison_rows


def _write_risk_coverage_svg(path: Path, rows: list[dict[str, Any]]) -> None:
    models = tuple(
        model for model in SUPPORTED_MODELS if any(row["model"] == model for row in rows)
    )
    panels = sorted(
        {
            (str(row["split"]), int(row["hospital_id"]))
            for row in rows
            if row["metric"] == "selective_error_rate"
        }
    )
    panel_width, panel_height = 450, 340
    columns = min(2, max(1, len(panels)))
    panel_rows = math.ceil(len(panels) / columns)
    margin, gap = 58, 34
    width = max(
        900,
        margin * 2 + columns * panel_width + (columns - 1) * gap,
    )
    height = margin * 2 + panel_rows * panel_height + (panel_rows - 1) * gap + 70
    fragments = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:Arial,sans-serif;fill:#222}.axis{stroke:#444}.grid{stroke:#ddd}</style>',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="28" text-anchor="middle" font-size="18">Context instability as an error-risk ranking</text>',
    ]
    for panel_index, (split, hospital_id) in enumerate(panels):
        column, row_index = panel_index % columns, panel_index // columns
        panel_x = margin + column * (panel_width + gap)
        panel_y = margin + row_index * (panel_height + gap)
        left, top = panel_x + 54, panel_y + 28
        plot_width, plot_height = panel_width - 78, panel_height - 82
        fragments.append(
            f'<text x="{panel_x + panel_width / 2}" y="{panel_y + 12}" text-anchor="middle" font-size="14">{html.escape(split.title())} (hospital {hospital_id})</text>'
        )
        for tick in range(6):
            fraction = tick / 5
            px = left + plot_width * fraction
            py = top + plot_height * (1 - fraction)
            fragments.extend(
                (
                    f'<line class="grid" x1="{left}" y1="{py:.2f}" x2="{left + plot_width}" y2="{py:.2f}"/>',
                    f'<line class="grid" x1="{px:.2f}" y1="{top}" x2="{px:.2f}" y2="{top + plot_height}"/>',
                    f'<text x="{px:.2f}" y="{top + plot_height + 17}" text-anchor="middle" font-size="10">{fraction:.1f}</text>',
                    f'<text x="{left - 8}" y="{py + 3:.2f}" text-anchor="end" font-size="10">{fraction:.1f}</text>',
                )
            )
        fragments.extend(
            (
                f'<line class="axis" x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" y2="{top + plot_height}"/>',
                f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}"/>',
                f'<text x="{left + plot_width / 2}" y="{top + plot_height + 34}" text-anchor="middle" font-size="11">Retained coverage</text>',
                f'<text x="{panel_x + 10}" y="{top + plot_height / 2}" text-anchor="middle" font-size="11" transform="rotate(-90 {panel_x + 10} {top + plot_height / 2})">Selective error rate</text>',
            )
        )
        for model in models:
            for ranking in RANKINGS:
                curve = sorted(
                    (
                        item
                        for item in rows
                        if item["split"] == split
                        and int(item["hospital_id"]) == hospital_id
                        and item["model"] == model
                        and item["ranking"] == ranking
                        and item["metric"] == "selective_error_rate"
                    ),
                    key=lambda item: float(item["coverage"]),
                )
                if not curve:
                    continue
                color = MODEL_COLORS[model]
                coordinates = [
                    (
                        left + plot_width * float(item["coverage"]),
                        top + plot_height * (1 - float(item["estimate"])),
                    )
                    for item in curve
                ]
                upper = [
                    (
                        left + plot_width * float(item["coverage"]),
                        top + plot_height * (1 - float(item["ci_upper"])),
                    )
                    for item in curve
                ]
                lower = [
                    (
                        left + plot_width * float(item["coverage"]),
                        top + plot_height * (1 - float(item["ci_lower"])),
                    )
                    for item in reversed(curve)
                ]
                band = " ".join(f"{px:.2f},{py:.2f}" for px, py in (*upper, *lower))
                points = " ".join(f"{px:.2f},{py:.2f}" for px, py in coordinates)
                dash = {"confidence": "", "instability": "6,4", "random": "2,3"}[ranking]
                dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
                fragments.extend(
                    (
                        f'<polygon points="{band}" fill="{color}" opacity="0.08"/>',
                        f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"{dash_attr}/>',
                    )
                )
    legend_y = height - 31
    legend_items = [(model, ranking) for model in models for ranking in RANKINGS]
    total_width = len(legend_items) * 124
    legend_x = (width - total_width) / 2
    for index, (model, ranking) in enumerate(legend_items):
        x = legend_x + index * 124
        dash = {"confidence": "", "instability": "6,4", "random": "2,3"}[ranking]
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        color = MODEL_COLORS[model]
        fragments.extend(
            (
                f'<line x1="{x:.2f}" y1="{legend_y}" x2="{x + 20:.2f}" y2="{legend_y}" stroke="{color}" stroke-width="2"{dash_attr}/>',
                f'<text x="{x + 24:.2f}" y="{legend_y + 4}" font-size="10">{model} / {ranking}</text>',
            )
        )
    fragments.extend(
        (
            f'<text x="{width / 2}" y="{height - 8}" text-anchor="middle" font-size="10">Lower error is better. Test panel is descriptive only.</text>',
            "</svg>",
        )
    )
    path.write_text("\n".join(fragments) + "\n", encoding="utf-8")


def run_context_instability(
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
    patches, donor_hospitals = _paired_patches(predictions_csv, split_names, models)
    selected_models = tuple(
        model for model in SUPPORTED_MODELS if any(patch.model == model for patch in patches)
    )
    metric_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    group_counts: dict[str, dict[str, dict[str, int]]] = {}
    for split in split_names:
        group_counts[split] = {}
        hospital_ids = sorted({patch.hospital_id for patch in patches if patch.split == split})
        for hospital_id in hospital_ids:
            group_counts[split][str(hospital_id)] = {}
            for model in selected_models:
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
                metrics, comparisons = _summarize_group(
                    group,
                    bootstrap_replicates,
                    seed + SPLITS.index(split) * 1_000_003,
                )
                metric_rows.extend(metrics)
                comparison_rows.extend(comparisons)
                group_counts[split][str(hospital_id)][model] = len(group)

    role_by_split = {
        split: "primary" if split == "validation" else "descriptive_only"
        for split in split_names
    }
    patch_rows = [
        {
            "model": patch.model,
            "split": patch.split,
            "split_role": role_by_split[patch.split],
            "hospital_id": patch.hospital_id,
            "sample_id": patch.sample_id,
            "slide_id": patch.slide_id,
            "label": patch.label,
            "original_probability": patch.probability,
            "original_error": int((patch.probability >= 0.5) != bool(patch.label)),
            "confidence_score": patch.confidence,
            "instability_score": patch.instability,
            "donor_context_count": patch.context_count,
            "donor_hospitals": ";".join(str(value) for value in patch.donor_hospitals),
        }
        for patch in patches
    ]
    output_dir.mkdir(parents=True, exist_ok=False)
    metric_path = output_dir / "instability_metrics.csv"
    comparison_path = output_dir / "instability_vs_confidence.csv"
    patch_path = output_dir / "per_patch_instability.csv"
    figure_path = output_dir / "risk_coverage.svg"
    metadata_path = output_dir / "run_metadata.json"
    _write_csv(metric_path, METRIC_FIELDS, metric_rows)
    _write_csv(comparison_path, COMPARISON_FIELDS, comparison_rows)
    _write_csv(patch_path, PATCH_FIELDS, patch_rows)
    _write_risk_coverage_svg(figure_path, metric_rows)
    metadata = {
        "analysis": "context-instability selective prediction",
        "input_predictions_csv": str(predictions_csv),
        "models": list(selected_models),
        "primary_split": "validation",
        "test_usage": "descriptive only; no model selection or threshold tuning",
        "split_roles": role_by_split,
        "instability_score": (
            "mean absolute probability change from the original-context prediction "
            "across full-ring random donors from the training hospitals"
        ),
        "donor_mode": "random",
        "context_dose": 1.0,
        "donor_hospitals_by_split": donor_hospitals,
        "confidence_score": "max(p, 1 - p) from the original-context prediction",
        "error_threshold": 0.5,
        "risk_rankings": {
            "confidence": "retain highest confidence first",
            "instability": "retain lowest instability first",
            "random": "one tied-score group; expected risk under random retention order",
        },
        "coverage_grid": list(COVERAGES),
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": seed,
        "bootstrap_unit": "whole source slides resampled with replacement within hospital",
        "paired_comparison": "instability ranking minus confidence ranking",
        "uncertainty_scope": (
            "Within-split slide-sampling uncertainty conditional on the selected "
            "patches and donor contexts; not training-seed or hospital-population uncertainty."
        ),
        "training_or_model_inference": False,
        "sample_counts": group_counts,
        "outputs": {
            "metrics": metric_path.name,
            "comparison": comparison_path.name,
            "per_patch_scores": patch_path.name,
            "figure": figure_path.name,
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare context-instability and confidence error-risk rankings."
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
    metadata = run_context_instability(
        args.predictions_csv,
        args.output_dir,
        split_names=tuple(args.splits),
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
        models=None if args.models is None else tuple(args.models),
    )
    print(f"Context-instability analysis saved to {args.output_dir}")
    print(f"Primary split: {metadata['primary_split']}")
    print(f"Models: {', '.join(metadata['models'])}")


if __name__ == "__main__":
    main()
