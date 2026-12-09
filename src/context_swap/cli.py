from __future__ import annotations

import argparse
from pathlib import Path

from context_swap.config import VARIANTS, ExperimentConfig
from context_swap.data import load_camelyon17
from context_swap.train import (
    resume_hospital_addition,
    resume_hospital_balanced_classifier,
    resume_ijepa_classifier,
    resume_ijepa_projection_controls,
    resume_simclr_projections,
    run_experiment,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare supervised ResNet/ViT, SimCLR, I-JEPA, and context-swap tumor classifiers "
            "on Camelyon17-WILDS."
        )
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=VARIANTS,
        default=list(VARIANTS),
        help="Experiment families to run. The default runs all eight families.",
    )
    parser.add_argument("--pretrain-epochs", type=int, default=50)
    parser.add_argument("--classifier-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sensitivity-samples", type=int, default=512)
    parser.add_argument("--sensitivity-contexts", type=int, default=5)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a torch device.")
    parser.add_argument(
        "--download",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Download Camelyon17-WILDS if it is not already present.",
    )
    parser.add_argument(
        "--prepare-data-only",
        action="store_true",
        help="Download and load the official splits, then exit without training.",
    )
    parser.add_argument(
        "--resume-simclr-checkpoint",
        type=Path,
        help="Resume missing SimCLR projection controls from a saved pretraining checkpoint.",
    )
    parser.add_argument(
        "--prior-training-log",
        type=Path,
        help="SimCLR stdout log containing the already completed fine-tuned and frozen results.",
    )
    parser.add_argument(
        "--resume-hospital-addition-checkpoint",
        type=Path,
        help="Train a hospital-component-boosted classifier from a saved SimCLR-family checkpoint.",
    )
    parser.add_argument(
        "--resume-hospital-balanced-classifier-checkpoint",
        type=Path,
        help="Fine-tune a hospital-balanced classifier from the cross-hospital SimCLR checkpoint.",
    )
    parser.add_argument(
        "--hospital-balanced-source-run-dir",
        type=Path,
        help="Completed official run whose artifacts are reused in the supplemental result bundle.",
    )
    parser.add_argument(
        "--resume-ijepa-checkpoint",
        type=Path,
        help="Skip I-JEPA pretraining and train/evaluate its fine-tuned classifier from a saved checkpoint.",
    )
    parser.add_argument(
        "--resume-ijepa-controls-checkpoint",
        type=Path,
        help="Fit frozen I-JEPA heads and projection controls into an existing completed I-JEPA run.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = ExperimentConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        variants=tuple(args.variants),
        pretrain_epochs=args.pretrain_epochs,
        classifier_epochs=args.classifier_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        temperature=args.temperature,
        num_workers=args.num_workers,
        seed=args.seed,
        sensitivity_samples=args.sensitivity_samples,
        sensitivity_contexts=args.sensitivity_contexts,
        device=args.device,
        download=args.download,
    )
    splits = load_camelyon17(config.data_dir, download=config.download)
    print(
        f"Loaded Camelyon17-WILDS: train={len(splits.train):,}, "
        f"validation={len(splits.validation):,}, test={len(splits.test):,}"
    )
    if args.prepare_data_only:
        if (
            args.resume_simclr_checkpoint is not None
            or args.prior_training_log is not None
            or args.resume_hospital_addition_checkpoint is not None
            or args.resume_hospital_balanced_classifier_checkpoint is not None
            or args.hospital_balanced_source_run_dir is not None
            or args.resume_ijepa_checkpoint is not None
            or args.resume_ijepa_controls_checkpoint is not None
        ):
            parser.error("Checkpoint recovery cannot be combined with --prepare-data-only.")
        for split_name, split in (
            ("train", splits.train),
            ("validation", splits.validation),
            ("test", splits.test),
        ):
            image, label, hospital_id = split[0]
            print(
                f"  {split_name} sample: shape={tuple(image.shape)}, "
                f"label={label}, hospital={hospital_id}"
            )
        print("Dataset preparation complete; no model training was started.")
        return
    if (args.resume_simclr_checkpoint is None) != (args.prior_training_log is None):
        parser.error("--resume-simclr-checkpoint and --prior-training-log must be used together.")
    if (args.resume_hospital_balanced_classifier_checkpoint is None) != (
        args.hospital_balanced_source_run_dir is None
    ):
        parser.error(
            "--resume-hospital-balanced-classifier-checkpoint and "
            "--hospital-balanced-source-run-dir must be used together."
        )
    recovery_checkpoints = (
        args.resume_simclr_checkpoint,
        args.resume_hospital_addition_checkpoint,
        args.resume_hospital_balanced_classifier_checkpoint,
        args.resume_ijepa_checkpoint,
        args.resume_ijepa_controls_checkpoint,
    )
    if sum(checkpoint is not None for checkpoint in recovery_checkpoints) > 1:
        parser.error("Select only one checkpoint recovery option.")
    if args.resume_simclr_checkpoint is not None and args.prior_training_log is not None:
        results = resume_simclr_projections(
            splits,
            config,
            args.resume_simclr_checkpoint,
            args.prior_training_log,
        )
        print(f"\nSaved metrics to {config.output_dir / 'results.json'}")
        print(f"Completed variants: {', '.join(results['experiments'])}")
        return
    if args.resume_hospital_addition_checkpoint is not None:
        if args.prior_training_log is not None:
            parser.error("Hospital addition cannot be combined with --prior-training-log.")
        if len(config.variants) != 1:
            parser.error("Hospital addition recovery requires exactly one --variants entry.")
        results = resume_hospital_addition(
            splits,
            config,
            args.resume_hospital_addition_checkpoint,
        )
        print(f"\nSaved metrics to {config.output_dir / 'results.json'}")
        print(f"Completed variants: {', '.join(results['experiments'])}")
        return
    if args.resume_hospital_balanced_classifier_checkpoint is not None:
        if args.prior_training_log is not None:
            parser.error("Hospital-balanced recovery cannot be combined with --prior-training-log.")
        if args.hospital_balanced_source_run_dir is None:
            parser.error("--hospital-balanced-source-run-dir is required for this recovery.")
        if config.variants != ("cross-hospital",):
            parser.error("Hospital-balanced recovery requires exactly --variants cross-hospital.")
        results = resume_hospital_balanced_classifier(
            splits,
            config,
            args.resume_hospital_balanced_classifier_checkpoint,
            args.hospital_balanced_source_run_dir,
        )
        print(f"\nSaved metrics to {config.output_dir / 'results.json'}")
        print(f"Completed experiments: {', '.join(results['experiments'])}")
        return
    if args.resume_ijepa_checkpoint is not None:
        if config.variants != ("ijepa",):
            parser.error("I-JEPA classifier recovery requires exactly --variants ijepa.")
        if args.prior_training_log is not None:
            parser.error("I-JEPA recovery cannot be combined with --prior-training-log.")
        results = resume_ijepa_classifier(
            splits,
            config,
            args.resume_ijepa_checkpoint,
        )
        print(f"\nSaved metrics to {config.output_dir / 'results.json'}")
        print(f"Completed variants: {', '.join(results['experiments'])}")
        return
    if args.resume_ijepa_controls_checkpoint is not None:
        if config.variants != ("ijepa",):
            parser.error("I-JEPA projection recovery requires exactly --variants ijepa.")
        if args.prior_training_log is not None:
            parser.error("I-JEPA projection recovery cannot be combined with --prior-training-log.")
        results = resume_ijepa_projection_controls(
            splits,
            config,
            args.resume_ijepa_controls_checkpoint,
        )
        print(f"\nSaved metrics to {config.output_dir / 'results.json'}")
        print(f"Completed variants: {', '.join(results['experiments'])}")
        return
    results = run_experiment(splits, config)
    print(f"\nSaved metrics to {config.output_dir / 'results.json'}")
    print(f"Completed variants: {', '.join(results['experiments'])}")
