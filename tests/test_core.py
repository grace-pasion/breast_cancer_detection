from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from context_swap.aggregate import aggregate_results
from context_swap.cli import main as cli_main
from context_swap.config import ExperimentConfig
from context_swap.data import (
    CamelyonSplits,
    DonorSampler,
    HospitalImageDataset,
    SensitivityDataset,
    SimCLRPairDataset,
    image_to_tensor,
    load_camelyon17,
    swap_context,
)
from context_swap.losses import nt_xent_loss
from context_swap.metrics import binary_classification_metrics
from context_swap.models import ResNet18
from context_swap.train import run_experiment


class FakeWildsSubset(Dataset):
    metadata_fields: ClassVar[list[str]] = ["hospital", "slide"]

    def __init__(self, hospitals: list[int], labels: list[int]) -> None:
        self.metadata_array = torch.tensor([[hospital, index] for index, hospital in enumerate(hospitals)])
        self.images = [
            torch.full((3, 96, 96), index / max(1, len(hospitals)), dtype=torch.float32)
            for index in range(len(hospitals))
        ]
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, torch.Tensor]:
        return self.images[index], self.labels[index], self.metadata_array[index]


def test_image_to_tensor_converts_hwc_uint8_to_rgb_float() -> None:
    image = np.full((96, 96, 3), 255, dtype=np.uint8)
    tensor = image_to_tensor(image)

    assert tensor.shape == (3, 96, 96)
    assert tensor.dtype == torch.float32
    assert torch.all(tensor == 1)


def test_swap_context_preserves_center_and_replaces_only_the_ring() -> None:
    source = torch.zeros((3, 96, 96))
    donor = torch.ones((3, 96, 96))
    start = (96 - 32) // 2
    source[:, start : start + 32, start : start + 32] = 0.25

    swapped = swap_context(source, donor)

    assert torch.equal(swapped[:, start : start + 32, start : start + 32], source[:, start : start + 32, start : start + 32])
    assert torch.all(swapped[:, :start] == 1)
    assert torch.all(swapped[:, start + 32 :] == 1)
    assert torch.equal(source[:, :start], torch.zeros_like(source[:, :start]))


def test_donor_sampler_respects_hospital_and_excludes_source() -> None:
    sampler = DonorSampler([0, 0, 1, 1])

    same_hospital = sampler.sample(0, 0, "same-hospital")
    cross_hospital = sampler.sample(0, 0, "cross-hospital")

    assert same_hospital == 1
    assert cross_hospital in (2, 3)


def test_donor_sampler_reports_unavailable_donor() -> None:
    sampler = DonorSampler([0])

    with pytest.raises(ValueError, match="No eligible training donor"):
        sampler.sample(0, 0, "same-hospital")


def test_hospital_dataset_reads_wilds_metadata() -> None:
    dataset = HospitalImageDataset(FakeWildsSubset([0, 3], [0, 1]))

    _, label, hospital = dataset[1]

    assert label == 1
    assert hospital == 3


def test_load_camelyon17_uses_official_wilds_splits(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    requested: dict[str, object] = {}
    requested_splits: list[str] = []

    class FakeCamelyon:
        def get_subset(self, split: str) -> FakeWildsSubset:
            requested_splits.append(split)
            return FakeWildsSubset([0, 3], [0, 1])

    def fake_get_dataset(**kwargs: object) -> FakeCamelyon:
        requested.update(kwargs)
        return FakeCamelyon()

    monkeypatch.setattr("wilds.get_dataset", fake_get_dataset)

    splits = load_camelyon17(tmp_path, download=False)

    assert requested["dataset"] == "camelyon17"
    assert requested["root_dir"] == str(tmp_path)
    assert requested["download"] is False
    assert requested_splits == ["train", "val", "test"]
    assert len(splits.train) == len(splits.validation) == len(splits.test) == 2


def test_prepare_data_only_does_not_start_training(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    splits = CamelyonSplits(
        train=HospitalImageDataset(FakeWildsSubset([0], [0])),
        validation=HospitalImageDataset(FakeWildsSubset([1], [1])),
        test=HospitalImageDataset(FakeWildsSubset([2], [0])),
    )
    monkeypatch.setattr("context_swap.cli.load_camelyon17", lambda *_args, **_kwargs: splits)

    def fail_if_training_starts(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Training must not start in prepare-data-only mode.")

    monkeypatch.setattr("context_swap.cli.run_experiment", fail_if_training_starts)
    monkeypatch.setattr(
        sys,
        "argv",
        ["context-swap", "--data-dir", str(tmp_path), "--prepare-data-only", "--no-download"],
    )

    cli_main()

    assert "Dataset preparation complete; no model training was started." in capsys.readouterr().out


def test_aggregate_results_combines_all_variants(tmp_path: Path) -> None:
    for variant in ("baseline", "simclr", "same-hospital", "cross-hospital"):
        variant_dir = tmp_path / variant
        variant_dir.mkdir()
        (variant_dir / "results.json").write_text(
            json.dumps(
                {
                    "dataset": "Camelyon17-WILDS",
                    "seed": 42,
                    "configuration": {"variants": [variant]},
                    "experiments": {variant: {"validation": {"auroc": 0.8}}},
                }
            )
        )

    output_path = aggregate_results(tmp_path)
    combined = json.loads(output_path.read_text())

    assert set(combined["experiments"]) == {
        "baseline",
        "simclr",
        "same-hospital",
        "cross-hospital",
    }
    assert combined["seed"] == 42


def test_nt_xent_is_finite_and_differentiable() -> None:
    first = torch.randn(4, 8, requires_grad=True)
    second = torch.randn(4, 8, requires_grad=True)

    loss = nt_xent_loss(first, second)
    loss.backward()

    assert torch.isfinite(loss)
    assert first.grad is not None
    assert second.grad is not None


def test_nt_xent_rejects_single_pair() -> None:
    with pytest.raises(ValueError, match="at least two"):
        nt_xent_loss(torch.randn(1, 4), torch.randn(1, 4))


def test_binary_metrics_return_auroc_and_auprc() -> None:
    metrics = binary_classification_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])

    assert metrics["auroc"] == 1.0
    assert metrics["auprc"] == 1.0
    assert metrics["count"] == 4


def test_binary_metrics_mark_auroc_undefined_for_one_class() -> None:
    metrics = binary_classification_metrics([0, 0], [0.1, 0.2])

    assert metrics["auroc"] is None
    assert metrics["auprc"] is None


def test_resnet18_emits_512_dimensional_features() -> None:
    model = ResNet18().eval()

    with torch.inference_mode():
        features = model(torch.rand(2, 3, 32, 32))

    assert features.shape == (2, 512)


def test_baseline_experiment_writes_metrics_and_checkpoints(tmp_path: Path) -> None:
    splits = CamelyonSplits(
        train=HospitalImageDataset(FakeWildsSubset([0, 0, 3, 3], [0, 1, 0, 1])),
        validation=HospitalImageDataset(FakeWildsSubset([1, 1], [0, 1])),
        test=HospitalImageDataset(FakeWildsSubset([2, 2], [0, 1])),
    )
    config = ExperimentConfig(
        output_dir=tmp_path,
        variants=("baseline",),
        classifier_epochs=1,
        batch_size=4,
        num_workers=0,
        sensitivity_samples=1,
        sensitivity_contexts=1,
        device="cpu",
    )

    results = run_experiment(splits, config)

    assert results["experiments"]["baseline"]["validation"]["auroc"] is not None
    assert results["experiments"]["baseline"]["test"]["context_sensitivity"]["center_count"] == 1
    assert (tmp_path / "baseline-classifier.pt").is_file()
    assert json.loads((tmp_path / "results.json").read_text())["experiments"]["baseline"]


def test_context_swap_experiment_pretrains_and_saves_checkpoints(tmp_path: Path) -> None:
    splits = CamelyonSplits(
        train=HospitalImageDataset(FakeWildsSubset([0, 0, 3, 3], [0, 1, 0, 1])),
        validation=HospitalImageDataset(FakeWildsSubset([1, 1], [0, 1])),
        test=HospitalImageDataset(FakeWildsSubset([2, 2], [0, 1])),
    )
    config = ExperimentConfig(
        output_dir=tmp_path,
        variants=("cross-hospital",),
        pretrain_epochs=1,
        classifier_epochs=1,
        batch_size=4,
        num_workers=0,
        sensitivity_samples=1,
        sensitivity_contexts=1,
        device="cpu",
    )

    results = run_experiment(splits, config)

    assert results["experiments"]["cross-hospital"]["test"]["auprc"] is not None
    assert (tmp_path / "cross-hospital-simclr.pt").is_file()
    assert (tmp_path / "cross-hospital-classifier.pt").is_file()


def test_sensitivity_dataset_uses_only_training_donors() -> None:
    source = HospitalImageDataset(FakeWildsSubset([1], [1]))
    train = HospitalImageDataset(FakeWildsSubset([0, 3], [0, 1]))
    dataset = SensitivityDataset(source, train, sample_count=1, contexts_per_center=2, seed=3)

    views = dataset[0]

    assert views.shape == (3, 3, 96, 96)
    assert dataset.donor_indices[0][0] in (0, 1)
    assert dataset.donor_indices[0][1] in (0, 1)
    assert len(set(dataset.donor_indices[0])) == 2


def test_sensitivity_dataset_samples_centers_reproducibly() -> None:
    source = HospitalImageDataset(FakeWildsSubset([1] * 8, [index % 2 for index in range(8)]))
    train = HospitalImageDataset(FakeWildsSubset([0, 3], [0, 1]))

    first = SensitivityDataset(source, train, sample_count=3, contexts_per_center=1, seed=7)
    second = SensitivityDataset(source, train, sample_count=3, contexts_per_center=1, seed=7)

    assert first.indices == second.indices
    assert first.indices == random.Random(7).sample(range(8), 3)
    assert first.indices != [0, 1, 2]


def test_simclr_pair_dataset_returns_two_views_and_original_label() -> None:
    base = HospitalImageDataset(FakeWildsSubset([0, 0], [1, 0]))

    first, second, label, hospital = SimCLRPairDataset(base, "same-hospital")[0]

    assert first.shape == second.shape == (3, 96, 96)
    assert label == 1
    assert hospital == 0
