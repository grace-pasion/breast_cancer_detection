from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

VARIANTS = (
    "baseline",
    "vit-baseline",
    "simclr",
    "ijepa",
    "same-hospital",
    "cross-hospital",
    "hospital-diverse",
    "morphology-matched",
)


@dataclass(frozen=True)
class ExperimentConfig:
    data_dir: Path = Path("data")
    output_dir: Path = Path("outputs")
    variants: tuple[str, ...] = VARIANTS
    pretrain_epochs: int = 50
    classifier_epochs: int = 20
    batch_size: int = 128
    learning_rate: float = 3e-4
    temperature: float = 0.5
    num_workers: int = 4
    seed: int = 42
    sensitivity_samples: int = 512
    sensitivity_contexts: int = 5
    device: str = "auto"
    download: bool = True

    def __post_init__(self) -> None:
        unknown = set(self.variants) - set(VARIANTS)
        if unknown:
            raise ValueError(f"Unknown experiment variants: {sorted(unknown)}")
        if not self.variants:
            raise ValueError("Select at least one experiment variant.")
        for name in ("pretrain_epochs", "classifier_epochs", "batch_size", "sensitivity_contexts"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least one.")
        if self.num_workers < 0 or self.sensitivity_samples < 1:
            raise ValueError("num_workers must be non-negative and sensitivity_samples at least one.")
        if self.seed < 0:
            raise ValueError("seed must be non-negative.")
        if self.learning_rate <= 0 or self.temperature <= 0:
            raise ValueError("learning_rate and temperature must be greater than zero.")
