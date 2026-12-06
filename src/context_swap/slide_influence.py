from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from context_swap.fold_comparison import (
    PRIMARY_INTERACTION_CONDITIONS,
    PRIMARY_INTERACTION_FORMULA,
    _primary_interaction_value,
    _read_fold,
)
from context_swap.summarize import _assert_aligned, _read_predictions


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def analyze_slide_influence(run_dir: Path, output_dir: Path) -> dict[str, Path]:
    """Measure leave-one-validation-slide-out influence on the primary interaction."""
    run_dir = run_dir.resolve()
    resolved_output = output_dir.resolve()
    if resolved_output == run_dir or run_dir in resolved_output.parents:
        raise ValueError("Output directory must not be the run directory or inside it.")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing output directory: {output_dir}")

    run = _read_fold(run_dir)
    missing_conditions = sorted(set(PRIMARY_INTERACTION_CONDITIONS) - set(run["experiments"]))
    if missing_conditions:
        raise ValueError(
            "Run is missing primary interaction conditions: "
            + ", ".join(missing_conditions)
        )

    predictions: dict[str, dict[str, np.ndarray]] = {}
    for condition in PRIMARY_INTERACTION_CONDITIONS:
        prediction = _read_predictions(run_dir, run["experiments"][condition], "validation")
        if predictions:
            _assert_aligned(
                next(iter(predictions.values())),
                prediction,
                f"{run_dir}/{condition}/validation",
            )
        predictions[condition] = prediction

    reference = predictions[PRIMARY_INTERACTION_CONDITIONS[0]]
    hospital_ids = np.unique(reference["hospital_ids"])
    if len(hospital_ids) != 1:
        raise ValueError(
            f"Validation predictions must contain exactly one hospital; "
            f"found {hospital_ids.tolist()}."
        )

    full_estimate = _primary_interaction_value(predictions)
    labels = reference["labels"]
    slide_ids = reference["slide_ids"]
    leave_one_slide_rows: list[dict[str, Any]] = []
    for slide_id in sorted(int(value) for value in np.unique(slide_ids)):
        retained_indices = np.flatnonzero(slide_ids != slide_id)
        retained_labels = labels[retained_indices]
        estimate = _primary_interaction_value(predictions, retained_indices)
        status = "complete" if estimate is not None else "undefined_auroc"
        change = (
            float(estimate - full_estimate)
            if estimate is not None and full_estimate is not None
            else None
        )
        leave_one_slide_rows.append(
            {
                "validation_hospital": int(hospital_ids[0]),
                "seed": run["seed"],
                "omitted_slide_id": slide_id,
                "omitted_sample_count": int(np.count_nonzero(slide_ids == slide_id)),
                "remaining_sample_count": len(retained_indices),
                "remaining_negative_count": int(np.count_nonzero(retained_labels == 0)),
                "remaining_positive_count": int(np.count_nonzero(retained_labels == 1)),
                "status": status,
                "leave_one_slide_estimate": estimate,
                "change_from_full_estimate": change,
                "absolute_change": abs(change) if change is not None else None,
            }
        )

    valid_rows = [
        row
        for row in leave_one_slide_rows
        if row["leave_one_slide_estimate"] is not None
    ]
    valid_estimates = [float(row["leave_one_slide_estimate"]) for row in valid_rows]
    influential_rows = [
        row for row in valid_rows if row["absolute_change"] is not None
    ]
    influential_rows.sort(
        key=lambda row: (-float(row["absolute_change"]), int(row["omitted_slide_id"]))
    )
    summary = {
        "validation_hospital": int(hospital_ids[0]),
        "seed": run["seed"],
        "status": "complete" if full_estimate is not None else "undefined_full_auroc",
        "formula": PRIMARY_INTERACTION_FORMULA,
        "full_estimate": full_estimate,
        "total_slide_count": len(leave_one_slide_rows),
        "valid_omission_count": len(valid_rows),
        "invalid_omission_count": len(leave_one_slide_rows) - len(valid_rows),
        "leave_one_slide_min": min(valid_estimates) if valid_estimates else None,
        "leave_one_slide_max": max(valid_estimates) if valid_estimates else None,
        "leave_one_slide_range": (
            max(valid_estimates) - min(valid_estimates) if valid_estimates else None
        ),
        "most_influential_slide_id": (
            influential_rows[0]["omitted_slide_id"] if influential_rows else None
        ),
        "most_influential_absolute_change": (
            influential_rows[0]["absolute_change"] if influential_rows else None
        ),
    }

    output_dir.mkdir(parents=True)
    leave_one_slide_path = output_dir / "primary_interaction_leave_one_slide_out.csv"
    summary_path = output_dir / "primary_interaction_influence_summary.csv"
    metadata_path = output_dir / "run_metadata.json"
    _write_csv(
        leave_one_slide_path,
        [
            "validation_hospital",
            "seed",
            "omitted_slide_id",
            "omitted_sample_count",
            "remaining_sample_count",
            "remaining_negative_count",
            "remaining_positive_count",
            "status",
            "leave_one_slide_estimate",
            "change_from_full_estimate",
            "absolute_change",
        ],
        leave_one_slide_rows,
    )
    _write_csv(
        summary_path,
        [
            "validation_hospital",
            "seed",
            "status",
            "formula",
            "full_estimate",
            "total_slide_count",
            "valid_omission_count",
            "invalid_omission_count",
            "leave_one_slide_min",
            "leave_one_slide_max",
            "leave_one_slide_range",
            "most_influential_slide_id",
            "most_influential_absolute_change",
        ],
        [summary],
    )
    metadata_path.write_text(
        json.dumps(
            {
                "dataset": "Camelyon17-WILDS",
                "run_dir": str(run_dir),
                "seed": run["seed"],
                "validation_hospital": int(hospital_ids[0]),
                "sample_count": len(labels),
                "slide_count": len(leave_one_slide_rows),
                "primary_interaction_conditions": list(PRIMARY_INTERACTION_CONDITIONS),
                "primary_interaction_formula": PRIMARY_INTERACTION_FORMULA,
                "analysis": "leave-one-validation-slide-out influence",
                "validation_only": True,
                "test_predictions_loaded": False,
                "invalid_omissions_are_reported": True,
                "interpretation": (
                    "Leave-one-slide-out estimates are influence diagnostics, not "
                    "confidence intervals or estimates of training-seed or "
                    "hospital-population variability."
                ),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return {
        "leave_one_slide_out": leave_one_slide_path,
        "summary": summary_path,
        "metadata": metadata_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    outputs = analyze_slide_influence(args.run_dir, args.output_dir)
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
