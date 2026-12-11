"""Generate paper figures from the archived official-seed-42 result tables."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE_ROOT = Path("/home/gpasion0/nobackup/archive/context-swap/runs")
MODEL_COLORS = {
    "Baseline": "#333333",
    "SimCLR": "#0072B2",
    "Cross-hospital": "#D55E00",
    "Cross-hospital-balanced": "#009E73",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    }
)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader)


def require_columns(
    rows: list[dict[str, str]], required: set[str], path: Path
) -> None:
    if not rows:
        raise ValueError(f"CSV has no data rows: {path}")
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(f"{path} is missing required columns: {', '.join(sorted(missing))}")


def metric_lookup(path: Path) -> dict[tuple[str, str], float]:
    rows = read_rows(path)
    require_columns(rows, {"experiment", "split", "metric", "mean"}, path)
    return {
        (row["experiment"], row["split"]): float(row["mean"])
        for row in rows
        if row["metric"] == "auroc" and row["split"] in {"validation", "test"}
    }


def save_figure(figure: plt.Figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf", ".svg"):
        figure.savefig(
            output_path.with_suffix(suffix),
            dpi=600,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(figure)
    print(output_path.with_suffix(".png"))
    print(output_path.with_suffix(".pdf"))
    print(output_path.with_suffix(".svg"))


def plot_model_performance(archive_root: Path, output_dir: Path) -> None:
    official = metric_lookup(
        archive_root
        / "official-all-model-analysis-seed42-20261204"
        / "metrics_summary.csv"
    )
    balanced = metric_lookup(
        archive_root
        / "hospital-balanced-analyses-official-seed42-20261209"
        / "performance-summary"
        / "metrics_summary.csv"
    )
    vit = metric_lookup(
        archive_root
        / "vit-baseline-official-seed42-20261206"
        / "analysis"
        / "metrics_summary.csv"
    )
    metrics = {**official, **balanced, **vit}

    conditions = [
        ("Baseline", "baseline"),
        ("SimCLR", "simclr"),
        ("Same-hospital", "same-hospital"),
        ("Cross-hospital", "cross-hospital"),
        ("Hospital-diverse", "hospital-diverse"),
        ("Morphology-matched", "morphology-matched"),
        ("SimCLR / frozen", "simclr-frozen"),
        ("SimCLR / hospital direction removed", "simclr-hospital-projected"),
        ("SimCLR / random direction removed", "simclr-random-projected"),
        ("Cross-hospital / frozen", "cross-hospital-frozen"),
        (
            "Cross-hospital / hospital direction removed",
            "cross-hospital-hospital-projected",
        ),
        ("Cross-hospital / random direction removed", "cross-hospital-random-projected"),
        ("Hospital-diverse / frozen", "hospital-diverse-frozen"),
        (
            "Hospital-diverse / hospital direction removed",
            "hospital-diverse-hospital-projected",
        ),
        ("Hospital-diverse / random direction removed", "hospital-diverse-random-projected"),
        ("Morphology-matched / frozen", "morphology-matched-frozen"),
        (
            "Morphology-matched / hospital direction removed",
            "morphology-matched-hospital-projected",
        ),
        (
            "Morphology-matched / random direction removed",
            "morphology-matched-random-projected",
        ),
        ("I-JEPA", "ijepa"),
        ("I-JEPA / frozen", "ijepa-frozen"),
        ("I-JEPA / hospital direction removed", "ijepa-hospital-projected"),
        ("I-JEPA / random direction removed", "ijepa-random-projected"),
        ("Random-initialized ViT-B/16", "vit-baseline"),
        ("Cross-hospital-balanced", "cross-hospital-balanced"),
    ]
    missing = [
        f"{name} ({split})"
        for name, condition in conditions
        for split in ("validation", "test")
        if (condition, split) not in metrics
    ]
    if missing:
        raise ValueError(f"Missing AUROC rows in model summaries: {', '.join(missing)}")

    primary_conditions = sorted(
        conditions[:22],
        key=lambda item: metrics[(item[1], "test")],
        reverse=True,
    )
    conditions = primary_conditions + conditions[22:]
    figure_height = max(8.5, len(conditions) * 0.34)
    figure, axis = plt.subplots(figsize=(10.2, figure_height))
    y_positions = list(range(len(conditions)))
    for index, (name, condition) in enumerate(conditions):
        validation = metrics[(condition, "validation")]
        test = metrics[(condition, "test")]
        axis.plot(
            [validation, test],
            [index, index],
            color="#C4C9CE",
            linewidth=1.1,
            zorder=1,
        )
        axis.scatter(
            validation,
            index,
            color="#0072B2",
            marker="o",
            s=34,
            zorder=2,
            label="Validation hospital 1" if index == 0 else None,
        )
        axis.scatter(
            test,
            index,
            color="#D55E00",
            marker="s",
            s=34,
            zorder=2,
            label="Test hospital 2" if index == 0 else None,
        )
        if condition in {"simclr", "hospital-diverse", "cross-hospital-balanced"}:
            axis.annotate(
                f"{test:.3f}",
                (test, index),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=7,
                color="#8F3B00",
            )

    axis.set_yticks(y_positions)
    axis.set_yticklabels([name for name, _ in conditions])
    axis.invert_yaxis()
    axis.axhline(21.5, color="#777777", linewidth=0.8)
    axis.set_xlim(0.35, 1.01)
    axis.set_xlabel("AUROC")
    axis.set_title("Validation and held-out test performance across model conditions")
    axis.axvline(0.5, color="#777777", linestyle=":", linewidth=0.9)
    axis.grid(axis="x", alpha=0.2)
    axis.legend(frameon=False, loc="lower right", ncol=2)
    figure.text(
        0.5,
        0.005,
        "Official split, training seed 42. The first 22 rows are sorted by test AUROC; "
        "ViT and hospital-balanced are separate follow-ups below the divider. "
        "Single-run estimates; no across-seed intervals.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0.0, 0.02, 1.0, 1.0))
    save_figure(figure, output_dir / "model_performance_auroc")


def plot_primary_interaction(archive_root: Path, output_dir: Path) -> None:
    path = (
        archive_root
        / "context-swap-resub-b200-20261122-5h"
        / "analysis"
        / "primary_comparison.csv"
    )
    rows = read_rows(path)
    require_columns(
        rows,
        {"split", "metric", "estimate", "ci_95_lower", "ci_95_upper"},
        path,
    )
    row = next(
        (
            candidate
            for candidate in rows
            if candidate["split"] == "validation" and candidate["metric"] == "auroc"
        ),
        None,
    )
    if row is None:
        raise ValueError(f"No validation AUROC interaction in {path}")

    estimate = float(row["estimate"])
    lower = float(row["ci_95_lower"])
    upper = float(row["ci_95_upper"])
    figure, axis = plt.subplots(figsize=(7.1, 2.7))
    axis.axvline(0, color="#555555", linestyle="--", linewidth=1)
    axis.errorbar(
        estimate,
        0,
        xerr=[[estimate - lower], [upper - estimate]],
        fmt="o",
        color="#0072B2",
        ecolor="#0072B2",
        elinewidth=2,
        capsize=5,
        markersize=7,
    )
    axis.set_yticks([0], ["Projection × pretraining interaction"])
    axis.set_xlim(-0.002, 0.002)
    axis.set_ylim(-0.7, 0.7)
    axis.set_xlabel("Validation AUROC interaction (95% slide-bootstrap CI)")
    axis.set_title("The primary interaction estimate was close to zero")
    axis.grid(axis="x", alpha=0.2)
    axis.text(
        0.02,
        0.82,
        f"{estimate:+.5f} [{lower:+.5f}, {upper:+.5f}]",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=8,
    )
    figure.text(
        0.5,
        0.01,
        "Official validation hospital 1, seed 42; 500 paired slide-cluster "
        "bootstrap replicates. The interval includes zero.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    save_figure(figure, output_dir / "primary_projection_interaction")


def plot_hospital_direction(archive_root: Path, output_dir: Path) -> None:
    metrics_path = (
        archive_root
        / "official-all-model-analysis-seed42-20261204"
        / "metrics_summary.csv"
    )
    metrics = metric_lookup(metrics_path)
    conditions = {
        "SimCLR": ("simclr-frozen", "simclr-hospital-projected"),
        "Cross-hospital": (
            "cross-hospital-frozen",
            "cross-hospital-hospital-projected",
        ),
    }

    figure, axes = plt.subplots(1, 2, figsize=(9.2, 4.3), sharey=True)
    for axis, split in zip(axes, ("validation", "test"), strict=True):
        for label, (unprojected, projected) in conditions.items():
            values = [metrics[(unprojected, split)], metrics[(projected, split)]]
            axis.plot(
                [0, 1],
                values,
                marker="o",
                linewidth=1.8,
                markersize=6,
                label=label,
                color=MODEL_COLORS[label],
            )
            for x, value in enumerate(values):
                axis.annotate(
                    f"{value:.3f}",
                    (x, value),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )
        axis.set_xticks([0, 1], ["No projection", "Hospital direction removed"])
        axis.set_title(split.capitalize())
        axis.set_ylim(0.62, 0.91)
        axis.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("AUROC")
    axes[1].legend(frameon=False, loc="lower left")
    figure.suptitle("Hospital-direction projection changed AUROC very little")
    figure.text(
        0.5,
        0.01,
        "Frozen-head conditions; official split, seed 42. The primary validation "
        "interaction was near zero and its reported interval included zero.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.06, 1, 0.94))
    save_figure(figure, output_dir / "hospital_direction_auroc.png")


def plot_projection_frontier(archive_root: Path, output_dir: Path) -> None:
    path = (
        archive_root
        / "projection-frontier-all-five-official-seed42-20261204-cpu"
        / "projection_frontier.csv"
    )
    rows = read_rows(path)
    require_columns(
        rows,
        {
            "variant",
            "direction",
            "strength",
            "hospital_probe_accuracy",
            "validation_auroc",
        },
        path,
    )
    variants = {
        "simclr": "SimCLR",
        "same-hospital": "Same-hospital",
        "cross-hospital": "Cross-hospital",
        "hospital-diverse": "Hospital-diverse",
        "morphology-matched": "Morphology-matched",
    }
    colors = {
        "simclr": "#0072B2",
        "same-hospital": "#56B4E9",
        "cross-hospital": "#D55E00",
        "hospital-diverse": "#CC79A7",
        "morphology-matched": "#009E73",
    }
    styles = {"hospital": "-", "random": "--"}
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))

    for variant, label in variants.items():
        for direction in ("hospital", "random"):
            selected = sorted(
                (
                    row
                    for row in rows
                    if row["variant"] == variant and row["direction"] == direction
                ),
                key=lambda row: float(row["strength"]),
            )
            if not selected:
                raise ValueError(f"No {variant}/{direction} rows in {path}")
            strengths = [float(row["strength"]) for row in selected]
            direction_label = "hospital" if direction == "hospital" else "random control"
            legend_label = f"{label} — {direction_label}"
            axes[0].plot(
                strengths,
                [float(row["hospital_probe_accuracy"]) for row in selected],
                marker="o",
                linestyle=styles[direction],
                color=colors[variant],
                label=legend_label,
            )
            axes[1].plot(
                strengths,
                [float(row["validation_auroc"]) for row in selected],
                marker="o",
                linestyle=styles[direction],
                color=colors[variant],
                label=legend_label,
            )

    axes[0].set_title("Training-only hospital-probe accuracy")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0.35, 0.9)
    axes[1].set_title("Validation AUROC")
    axes[1].set_ylabel("AUROC")
    axes[1].set_ylim(0.70, 0.86)
    for axis in axes:
        axis.set_xlabel("Projection strength")
        axis.set_xticks([0, 0.25, 0.5, 0.75, 1])
        axis.grid(alpha=0.2)
    axes[1].legend(frameon=False, fontsize=7, loc="best", ncol=2)
    figure.suptitle("Projection strength changed hospital probes more than validation AUROC")
    figure.text(
        0.5,
        0.01,
        "512-patch validation frontier; random-direction projections are controls. "
        "Descriptive estimates without bootstrap intervals.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.06, 1, 0.94))
    save_figure(figure, output_dir / "projection_frontier.png")


def dose_summaries(
    paths: list[Path], model: str, split: str, metric: str
) -> list[tuple[float, float, float, float]]:
    required = {
        "model",
        "split",
        "donor_mode",
        "donor_hospital",
        "dose",
        "actual_context_fraction",
        metric,
    }
    per_hospital: dict[tuple[float, str], list[float]] = defaultdict(list)
    actual_fraction: dict[float, list[float]] = defaultdict(list)
    for path in paths:
        rows = read_rows(path)
        require_columns(rows, required, path)
        for row in rows:
            if (
                row["model"] == model
                and row["split"] == split
                and row["donor_mode"] == "random"
                and row["donor_hospital"] != ""
                and row[metric] != ""
            ):
                dose = float(row["dose"])
                per_hospital[(dose, row["donor_hospital"])].append(float(row[metric]))
                actual_fraction[dose].append(float(row["actual_context_fraction"]))

    by_dose: dict[float, list[float]] = defaultdict(list)
    for (dose, _), values in per_hospital.items():
        by_dose[dose].append(sum(values) / len(values))

    summaries = []
    for dose, hospital_means in sorted(by_dose.items()):
        x = sum(actual_fraction[dose]) / len(actual_fraction[dose])
        center = sum(hospital_means) / len(hospital_means)
        summaries.append((x, center, min(hospital_means), max(hospital_means)))
    return summaries


def plot_context_dose_response(archive_root: Path, output_dir: Path) -> None:
    official_dose = (
        archive_root
        / "context-swap-resub-b200-20261122-5h"
        / "dose-response-official-all-22-conditions-seed42-20261204"
        / "metrics.csv"
    )
    balanced_dose = (
        archive_root
        / "hospital-balanced-analyses-official-seed42-20261209"
        / "dose-response-balanced"
        / "metrics.csv"
    )
    series = [
        ("baseline", "Baseline", [official_dose], "#333333"),
        ("simclr", "SimCLR", [official_dose], MODEL_COLORS["SimCLR"]),
        (
            "cross-hospital",
            "Cross-hospital",
            [official_dose],
            MODEL_COLORS["Cross-hospital"],
        ),
        (
            "cross-hospital-balanced",
            "Cross-hospital-balanced",
            [balanced_dose],
            MODEL_COLORS["Cross-hospital-balanced"],
        ),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    panels = [
        (axes[0, 0], "validation", "auroc", "Validation AUROC"),
        (axes[0, 1], "test", "auroc", "Test AUROC"),
        (
            axes[1, 0],
            "validation",
            "mean_abs_probability_change",
            "Validation mean absolute probability change",
        ),
        (
            axes[1, 1],
            "test",
            "mean_abs_probability_change",
            "Test mean absolute probability change",
        ),
    ]

    for axis, split, metric, title in panels:
        for model, label, paths, color in series:
            summaries = dose_summaries(paths, model, split, metric)
            if not summaries:
                raise ValueError(f"No {metric} rows for {model} on {split}")
            doses = [item[0] * 100 for item in summaries]
            means = [item[1] for item in summaries]
            lower = [item[2] for item in summaries]
            upper = [item[3] for item in summaries]
            axis.plot(
                doses,
                means,
                marker="o",
                markersize=4.5,
                linewidth=1.7,
                color=color,
                label=label,
            )
            axis.fill_between(doses, lower, upper, color=color, alpha=0.10, linewidth=0)
        axis.set_title(title)
        axis.set_xticks([0, 25, 50, 75, 100])
        axis.grid(alpha=0.2)
    axes[0, 0].set_ylabel("AUROC")
    axes[1, 0].set_ylabel("Mean absolute probability change")
    axes[1, 0].set_xlabel("Observed context replacement (%)")
    axes[1, 1].set_xlabel("Observed context replacement (%)")
    axes[0, 0].axhline(0.5, color="#777777", linestyle=":", linewidth=0.8)
    axes[0, 1].axhline(0.5, color="#777777", linestyle=":", linewidth=0.8)
    axes[0, 1].legend(frameon=False, fontsize=8, loc="best")
    figure.suptitle("Context replacement had model- and split-dependent effects")
    figure.text(
        0.5,
        0.01,
        "Lines average donor-hospital means; shaded bands show the range across "
        "training donor hospitals, not confidence intervals.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.95))
    save_figure(figure, output_dir / "context_dose_response")


def plot_calibration_transfer(archive_root: Path, output_dir: Path) -> None:
    official_path = (
        archive_root
        / "context-swap-resub-b200-20261122-5h"
        / "validation-to-test-calibration-transfer-official-seed42-20261206-cpu"
        / "calibration_transfer_metrics.csv"
    )
    balanced_path = (
        archive_root
        / "hospital-balanced-analyses-official-seed42-20261209"
        / "calibration-transfer"
        / "calibration_transfer_metrics.csv"
    )
    rows = []
    for path in (official_path, balanced_path):
        source_rows = read_rows(path)
        require_columns(
            source_rows,
            {"experiment", "metric", "calibrated_minus_raw", "difference_ci_lower", "difference_ci_upper"},
            path,
        )
        rows.extend(
            row
            for row in source_rows
            if row["metric"] == "brier_score"
            and row["experiment"] in {
                "baseline",
                "simclr",
                "cross-hospital",
                "cross-hospital-balanced",
            }
        )

    labels = {
        "baseline": "Baseline",
        "simclr": "SimCLR",
        "cross-hospital": "Cross-hospital",
        "cross-hospital-balanced": "Cross-hospital-balanced",
    }
    ordered_models = list(labels)
    by_model = {row["experiment"]: row for row in rows}
    missing = [model for model in ordered_models if model not in by_model]
    if missing:
        raise ValueError(f"Missing Brier calibration rows: {', '.join(missing)}")

    figure, axis = plt.subplots(figsize=(7.4, 3.7))
    for index, model in enumerate(ordered_models):
        row = by_model[model]
        estimate = float(row["calibrated_minus_raw"])
        lower = float(row["difference_ci_lower"])
        upper = float(row["difference_ci_upper"])
        axis.errorbar(
            estimate,
            index,
            xerr=[[estimate - lower], [upper - estimate]],
            fmt="o",
            color=MODEL_COLORS[labels[model]],
            ecolor=MODEL_COLORS[labels[model]],
            capsize=4,
            markersize=6,
        )
    axis.axvline(0, color="#555555", linestyle="--", linewidth=1)
    axis.set_yticks(range(len(ordered_models)), [labels[model] for model in ordered_models])
    axis.invert_yaxis()
    axis.set_xlabel("Calibrated − raw test Brier score (95% paired slide-bootstrap CI)")
    axis.set_title("Validation-fitted temperature scaling changed test calibration")
    axis.grid(axis="x", alpha=0.2)
    figure.text(
        0.5,
        0.01,
        "Negative values indicate lower Brier score after calibration. "
        "Temperatures were fitted on validation hospital 1 and frozen for test hospital 2.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    save_figure(figure, output_dir / "calibration_transfer_brier")


def plot_operating_point_transfer(archive_root: Path, output_dir: Path) -> None:
    path = (
        archive_root
        / "hospital-balanced-analyses-official-seed42-20261209"
        / "operating-point-transfer-four-models"
        / "operating_point_transfer.csv"
    )
    rows = read_rows(path)
    require_columns(
        rows,
        {
            "model",
            "target_validation_sensitivity",
            "test_sensitivity",
            "test_sensitivity_ci_lower",
            "test_sensitivity_ci_upper",
        },
        path,
    )
    models = [
        ("baseline", "Baseline"),
        ("simclr", "SimCLR"),
        ("cross-hospital", "Cross-hospital"),
        ("cross-hospital-balanced", "Cross-hospital-balanced"),
    ]
    by_model = {row["model"]: row for row in rows}
    missing = [model for model, _ in models if model not in by_model]
    if missing:
        raise ValueError(f"Missing operating-point rows: {', '.join(missing)}")

    figure, axis = plt.subplots(figsize=(7.4, 3.7))
    for index, (model, label) in enumerate(models):
        row = by_model[model]
        estimate = float(row["test_sensitivity"])
        lower = float(row["test_sensitivity_ci_lower"])
        upper = float(row["test_sensitivity_ci_upper"])
        axis.errorbar(
            estimate,
            index,
            xerr=[[estimate - lower], [upper - estimate]],
            fmt="o",
            color=MODEL_COLORS[label],
            ecolor=MODEL_COLORS[label],
            capsize=4,
            markersize=6,
        )
    axis.axvline(0.95, color="#555555", linestyle="--", linewidth=1, label="Validation target")
    axis.set_xlim(0, 1)
    axis.set_yticks(range(len(models)), [label for _, label in models])
    axis.invert_yaxis()
    axis.set_xlabel("Test sensitivity (95% paired slide-bootstrap CI)")
    axis.set_title("A 95% validation-sensitivity target did not transfer uniformly")
    axis.grid(axis="x", alpha=0.2)
    axis.legend(frameon=False, loc="lower right")
    figure.text(
        0.5,
        0.01,
        "Thresholds selected separately on validation hospital 1 and frozen for "
        "test hospital 2; patch-level operating points are not clinical thresholds.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    save_figure(figure, output_dir / "operating_point_transfer_sensitivity")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create PNG, PDF, and SVG figures from archived breast-cancer experiment results."
    )
    parser.add_argument(
        "--archive-root",
        type=Path,
        default=DEFAULT_ARCHIVE_ROOT,
        help="Root directory containing the archived context-swap run folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPOSITORY_ROOT / "docs" / "figures" / "results",
        help="Directory for generated PNG, PDF, and SVG files.",
    )
    args = parser.parse_args()

    plot_model_performance(args.archive_root, args.output_dir)
    plot_primary_interaction(args.archive_root, args.output_dir)
    plot_hospital_direction(args.archive_root, args.output_dir)
    plot_projection_frontier(args.archive_root, args.output_dir)
    plot_context_dose_response(args.archive_root, args.output_dir)
    plot_calibration_transfer(args.archive_root, args.output_dir)
    plot_operating_point_transfer(args.archive_root, args.output_dir)


if __name__ == "__main__":
    main()
