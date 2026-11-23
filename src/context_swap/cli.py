from __future__ import annotations

import argparse
from pathlib import Path

from context_swap.config import VARIANTS, ExperimentConfig
from context_swap.data import load_camelyon17
from context_swap.train import run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare supervised, context-swap, hospital-diverse, and morphology-matched SimCLR models "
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
        help="Pretraining families to run. The default runs all six families.",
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
    return parser


def main() -> None:
    args = build_parser().parse_args()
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
    results = run_experiment(splits, config)
    print(f"\nSaved metrics to {config.output_dir / 'results.json'}")
    print(f"Completed variants: {', '.join(results['experiments'])}")
