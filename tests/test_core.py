from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter
from itertools import pairwise
from pathlib import Path
from typing import Any, ClassVar
from xml.etree import ElementTree

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

import context_swap.data as context_data
import context_swap.train as context_train
from context_swap.aggregate import aggregate_results
from context_swap.analyze import analyze_run
from context_swap.cli import main as cli_main
from context_swap.config import ExperimentConfig
from context_swap.data import (
    CamelyonSplits,
    DonorSampler,
    HospitalImageDataset,
    IJEPAViewDataset,
    MorphologyMatchedDonorSampler,
    SensitivityDataset,
    SimCLRPairDataset,
    context_replacement_fraction,
    context_replacement_mask,
    image_to_tensor,
    load_camelyon17,
    swap_context,
    swap_context_dose,
)
from context_swap.losses import nt_xent_loss
from context_swap.metrics import binary_classification_metrics
from context_swap.models import (
    BinaryClassifier,
    IJEPAEncoder,
    IJEPAModel,
    ResNet18,
    SimCLRModel,
    load_binary_classifier_checkpoint,
)
from context_swap.summarize import _comparison_pairs, _resample_slide_clusters, summarize_runs
from context_swap.train import _hospital_probe_split, resume_simclr_projections, run_experiment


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


def test_context_dose_is_nested_and_preserves_the_center() -> None:
    source = torch.zeros((3, 96, 96))
    donor = torch.ones_like(source)
    start = (96 - 32) // 2
    center = (slice(None), slice(start, start + 32), slice(start, start + 32))
    doses = (0.0, 0.25, 0.5, 0.75, 1.0)
    masks = [context_replacement_mask(96, 96, dose) for dose in doses]

    assert torch.equal(swap_context_dose(source, donor, 0), source)
    assert torch.equal(swap_context_dose(source, donor, 1), swap_context(source, donor))
    assert all(torch.all(~smaller | larger) for smaller, larger in pairwise(masks))
    assert all(torch.equal(swap_context_dose(source, donor, dose)[center], source[center]) for dose in doses)
    assert all(
        abs(context_replacement_fraction(96, 96, dose) - dose) < 0.04
        for dose in doses[1:-1]
    )


@pytest.mark.parametrize("dose", [-0.1, 1.1, float("nan")])
def test_context_dose_rejects_invalid_values(dose: float) -> None:
    image = torch.zeros((3, 96, 96))

    with pytest.raises(ValueError, match="dose must be finite"):
        swap_context_dose(image, image, dose)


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


def test_donor_sampler_selects_distinct_non_source_hospitals() -> None:
    sampler = DonorSampler([0, 0, 3, 3, 4, 4])

    donors = sampler.sample_distinct_hospital_donors(0, 0)
    donor_hospitals = [sampler.hospital_ids[index] for index in donors]

    assert len(set(donor_hospitals)) == 2
    assert 0 not in donor_hospitals
    assert set(donor_hospitals) == {3, 4}


def test_cross_hospital_donor_sampling_balances_hospitals() -> None:
    sampler = DonorSampler([0] * 2 + [3] * 20 + [4] * 200)
    random_state = random.getstate()
    random.seed(17)
    try:
        counts = Counter(
            sampler.hospital_ids[sampler.sample(0, 0, "cross-hospital")]
            for _ in range(2000)
        )
    finally:
        random.setstate(random_state)

    assert 900 < counts[3] < 1100
    assert 900 < counts[4] < 1100


def test_donor_sampler_requires_two_distinct_non_source_hospitals() -> None:
    sampler = DonorSampler([0, 0, 3, 3])

    with pytest.raises(ValueError, match="needs 2 donor hospitals"):
        sampler.sample_distinct_hospital_donors(0, 0)


def test_hospital_diverse_pair_keeps_center_and_changes_both_contexts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = HospitalImageDataset(FakeWildsSubset([0, 0, 3, 3, 4, 4], [0, 1, 0, 1, 0, 1]))
    monkeypatch.setattr(context_data, "augment_image", lambda image: image)

    first, second, label, hospital = SimCLRPairDataset(base, "hospital-diverse")[0]
    start = (96 - 32) // 2
    center = (slice(None), slice(start, start + 32), slice(start, start + 32))

    assert label == 0
    assert hospital == 0
    assert torch.equal(first[center], second[center])
    assert torch.equal(first[center], base[0][0][center])
    assert first[0, 0, 0] != second[0, 0, 0]


def test_morphology_matched_pair_uses_a_non_source_hospital_and_preserves_center(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = HospitalImageDataset(FakeWildsSubset([0, 0, 3, 3, 4, 4], [0, 1, 0, 1, 0, 1]))
    monkeypatch.setattr(context_data, "augment_image", lambda image: image)

    first, second, _, hospital = SimCLRPairDataset(
        base, "morphology-matched", seed=9
    )[0]
    start = (96 - 32) // 2
    center = (slice(None), slice(start, start + 32), slice(start, start + 32))
    donor_value = second[0, 0, 0].item()

    assert hospital == 0
    assert torch.equal(first[center], second[center])
    assert donor_value in tuple(base[index][0][0, 0, 0].item() for index in range(2, 6))
    assert donor_value != first[0, 0, 0].item()


def test_morphology_sampler_prefers_matching_ring_occupancy() -> None:
    subset = FakeWildsSubset([0, 0, 3, 3, 4, 4], [0, 1, 0, 1, 0, 1])
    subset.images = [
        torch.ones((3, 96, 96)),
        torch.ones((3, 96, 96)),
        torch.ones((3, 96, 96)),
        torch.zeros((3, 96, 96)),
        torch.ones((3, 96, 96)),
        torch.zeros((3, 96, 96)),
    ]
    base = HospitalImageDataset(subset)
    sampler = MorphologyMatchedDonorSampler(
        base,
        seed=4,
        pool_per_hospital=2,
        nearest_candidates=1,
    )

    donor_index = sampler.sample(0, 0, base[0][0])
    audit = sampler.matching_audit(seed=4)

    assert donor_index in (2, 4)
    assert audit["matched"]["mean"] < audit["random"]["mean"]
    assert len(audit["hospital_pair_counts"]) == 6


def test_morphology_sampler_can_restrict_donors_to_a_training_hospital() -> None:
    base = HospitalImageDataset(FakeWildsSubset([0, 0, 3, 3, 4, 4], [0, 1, 0, 1, 0, 1]))
    sampler = MorphologyMatchedDonorSampler(base, seed=4, pool_per_hospital=2)

    donor_index = sampler.sample_for_hospital(1, base[0][0], 4, random.Random(12))

    assert base.hospital_ids[donor_index] == 4
    with pytest.raises(ValueError, match="another hospital"):
        sampler.sample_for_hospital(4, base[0][0], 4)


def test_hospital_dataset_reads_wilds_metadata() -> None:
    dataset = HospitalImageDataset(FakeWildsSubset([0, 3], [0, 1]))

    _, label, hospital = dataset[1]

    assert label == 1
    assert hospital == 3


def test_hospital_dataset_preserves_wilds_global_sample_indices() -> None:
    subset = FakeWildsSubset([0, 3], [0, 1])
    subset.indices = np.asarray([17, 29])

    dataset = HospitalImageDataset(subset)

    assert dataset.sample_ids == [17, 29]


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
    for variant in (
        "baseline",
        "vit-baseline",
        "simclr",
        "ijepa",
        "same-hospital",
        "cross-hospital",
        "hospital-diverse",
        "morphology-matched",
    ):
        variant_dir = tmp_path / variant
        variant_dir.mkdir()
        experiments = {variant: {"validation": {"auroc": 0.8}}}
        if variant == "simclr":
            (variant_dir / "simclr-validation-predictions.npz").touch()
            experiments[variant]["validation"]["predictions_file"] = (
                "simclr-validation-predictions.npz"
            )
            experiments["simclr-hospital-projected"] = {
                "validation": {"auroc": 0.82}
            }
        (variant_dir / "results.json").write_text(
            json.dumps(
                {
                    "dataset": "Camelyon17-WILDS",
                    "seed": 42,
                    "configuration": {"variants": [variant]},
                    "experiments": experiments,
                }
            )
        )

    output_path = aggregate_results(tmp_path)
    combined = json.loads(output_path.read_text())

    assert set(combined["experiments"]) == {
        "baseline",
        "vit-baseline",
        "simclr",
        "ijepa",
        "simclr-hospital-projected",
        "same-hospital",
        "cross-hospital",
        "hospital-diverse",
        "morphology-matched",
    }
    assert combined["seed"] == 42
    assert combined["complete"] is True
    assert (
        combined["experiments"]["simclr"]["validation"]["predictions_file"]
        == "simclr/simclr-validation-predictions.npz"
    )


def test_aggregate_results_marks_incomplete_slurm_chains(tmp_path: Path) -> None:
    selected_variants = (
        "baseline",
        "vit-baseline",
        "simclr",
        "ijepa",
        "same-hospital",
        "cross-hospital",
        "hospital-diverse",
    )
    for variant in selected_variants:
        variant_dir = tmp_path / variant
        variant_dir.mkdir()
        (variant_dir / "results.json").write_text(
            json.dumps(
                {
                    "dataset": "Camelyon17-WILDS",
                    "seed": 42,
                    "configuration": {"variants": [variant]},
                    "experiments": {variant: {}},
                }
            )
        )

    output_path = aggregate_results(tmp_path)
    combined = json.loads(output_path.read_text())

    assert combined["complete"] is False
    assert combined["missing_variants"] == ["morphology-matched"]

    selected_path = aggregate_results(tmp_path, selected_variants)
    selected = json.loads(selected_path.read_text())
    assert selected["complete"] is True
    assert selected["expected_variants"] == list(selected_variants)
    assert selected["missing_variants"] == []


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
    assert metrics["brier_score"] == pytest.approx(0.025)
    assert metrics["count"] == 4


def test_slide_cluster_resampling_keeps_clusters_and_hospital_namespaces() -> None:
    data = {
        "hospital_ids": np.asarray([1, 1, 1, 1, 2, 2, 2, 2]),
        "slide_ids": np.asarray([0, 0, 1, 1, 0, 0, 1, 1]),
    }

    sampled = _resample_slide_clusters(data, np.random.default_rng(4))
    counts = Counter(
        (int(data["hospital_ids"][index]), int(data["slide_ids"][index]))
        for index in sampled
    )

    assert len(sampled) == 8
    assert all(count in (0, 2, 4) for count in counts.values())
    assert {hospital_id for hospital_id, _ in counts} == {1, 2}


def test_hospital_probe_split_is_disjoint_and_stratified() -> None:
    hospital_ids = [0] * 10 + [3] * 10 + [4] * 10

    train_indices, test_indices = _hospital_probe_split(hospital_ids, seed=7)

    assert set(train_indices).isdisjoint(test_indices)
    assert set(train_indices) | set(test_indices) == set(range(len(hospital_ids)))
    assert {hospital_ids[index] for index in train_indices} == {0, 3, 4}
    assert {hospital_ids[index] for index in test_indices} == {0, 3, 4}


def test_binary_metrics_mark_auroc_undefined_for_one_class() -> None:
    metrics = binary_classification_metrics([0, 0], [0.1, 0.2])

    assert metrics["auroc"] is None
    assert metrics["auprc"] is None


def test_resnet18_emits_512_dimensional_features() -> None:
    model = ResNet18().eval()

    with torch.inference_mode():
        features = model(torch.rand(2, 3, 32, 32))

    assert features.shape == (2, 512)


def test_ijepa_view_dataset_returns_fixed_resolution_crops_from_original_split() -> None:
    base = HospitalImageDataset(FakeWildsSubset([0], [1]))
    dataset = IJEPAViewDataset(base)

    image, label, hospital_id = dataset[0]

    assert dataset.base is base
    assert image.shape == (3, 224, 224)
    assert label == 1
    assert hospital_id == 0


def test_ijepa_predicts_masked_target_embeddings_and_updates_ema() -> None:
    model = IJEPAModel(
        embed_dim=48,
        depth=1,
        heads=3,
        predictor_embed_dim=24,
        predictor_depth=1,
    )
    images = torch.rand(2, 3, 96, 96)
    target_parameter = next(model.target_encoder.parameters())
    target_before = target_parameter.detach().clone()
    context_parameter = next(model.context_encoder.parameters())
    context_indices, target_indices = model._sample_masks(2, images.device)

    loss = model(images)
    loss.backward()

    assert torch.isfinite(loss)
    assert target_indices.shape[:2] == (2, 4)
    assert target_indices.shape[2] >= 10
    assert all(
        set(context.tolist()).isdisjoint(targets.flatten().tolist())
        for context, targets in zip(context_indices, target_indices, strict=True)
    )
    assert all(
        torch.unique(block // 14).numel() * torch.unique(block % 14).numel()
        == len(block)
        for sample in target_indices
        for block in sample
    )
    assert context_parameter.grad is not None
    assert all(parameter.grad is None for parameter in model.target_encoder.parameters())
    with torch.no_grad():
        context_parameter.add_(1)
    expected = target_before * 0.5 + context_parameter * 0.5
    model.update_target_encoder(momentum=0.5)

    assert torch.allclose(target_parameter, expected)


def test_binary_classifier_projection_removes_direction_component() -> None:
    model = BinaryClassifier(hospital_direction=torch.ones(512)).eval()
    images = torch.rand(2, 3, 32, 32)

    with torch.inference_mode():
        features = model.forward_features(images)
        direction = model.hospital_direction

    assert direction is not None
    assert torch.allclose(features @ direction, torch.zeros(2), atol=1e-5)

    additive_model = BinaryClassifier(
        hospital_direction=torch.ones(512),
        hospital_direction_scale=1.0,
    ).eval()
    restored_model = load_binary_classifier_checkpoint(
        {
            "state_dict": additive_model.state_dict(),
            "hospital_direction_scale": 1.0,
        }
    ).eval()
    with torch.inference_mode():
        assert torch.equal(
            restored_model.forward_features(images),
            additive_model.forward_features(images),
        )


def test_binary_classifier_checkpoint_loads_ijepa_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def small_encoder() -> IJEPAEncoder:
        return IJEPAEncoder(embed_dim=48, depth=1, heads=3)

    original_encoder = small_encoder()
    checkpoint = {
        "variant": "ijepa-hospital-projected",
        "state_dict": BinaryClassifier(
            original_encoder,
            hospital_direction=torch.ones(original_encoder.output_dim),
        ).state_dict(),
    }
    monkeypatch.setattr("context_swap.models.IJEPAEncoder", small_encoder)

    model = load_binary_classifier_checkpoint(checkpoint)

    assert isinstance(model.encoder, IJEPAEncoder)
    assert model.encoder.output_dim == 48
    assert model.hospital_direction is not None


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
    predictions = np.load(
        tmp_path / "baseline-validation-predictions.npz",
        allow_pickle=False,
    )
    assert predictions["sample_ids"].tolist() == [0, 1]
    assert predictions["labels"].tolist() == [0, 1]
    assert predictions["hospital_ids"].tolist() == [1, 1]
    assert predictions["probabilities"].shape == (2,)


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
    assert "cross-hospital-hospital-projected" in results["experiments"]
    assert "cross-hospital-random-projected" in results["experiments"]
    assert "cross-hospital-hospital-added" in results["experiments"]
    diagnostics = results["experiments"]["cross-hospital-hospital-projected"][
        "training_diagnostics"
    ]
    assert 0 <= diagnostics["hospital_probe_accuracy_before_projection"] <= 1
    assert 0 <= diagnostics["hospital_probe_accuracy_after_hospital_projection"] <= 1
    assert 0 < diagnostics["applied_projection_variance_fraction"] <= 1
    assert "mean_feature_cosine_distance" in results["experiments"]["cross-hospital"]["test"][
        "context_sensitivity"
    ]
    assert (tmp_path / "cross-hospital-simclr.pt").is_file()
    assert (tmp_path / "cross-hospital-classifier.pt").is_file()
    assert (tmp_path / "cross-hospital-hospital-projected-classifier.pt").is_file()
    assert (tmp_path / "cross-hospital-random-projected-classifier.pt").is_file()
    added_checkpoint = torch.load(
        tmp_path / "cross-hospital-hospital-added-classifier.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert added_checkpoint["hospital_direction_scale"] == 1.0


def test_classifier_can_add_the_per_example_hospital_direction_component() -> None:
    class IdentityEncoder(torch.nn.Module):
        output_dim = 2

        def forward(self, features: torch.Tensor) -> torch.Tensor:
            return features

    direction = torch.tensor([1.0, 0.0])
    features = torch.tensor([[2.0, 3.0], [-4.0, 5.0]])
    classifier = BinaryClassifier(
        encoder=IdentityEncoder(),
        hospital_direction=direction,
        hospital_direction_scale=1.0,
    )

    assert torch.equal(
        classifier.forward_features(features),
        torch.tensor([[4.0, 3.0], [-8.0, 5.0]]),
    )


def test_resume_hospital_addition_uses_saved_encoder_and_writes_results(
    tmp_path: Path,
) -> None:
    splits = CamelyonSplits(
        train=HospitalImageDataset(FakeWildsSubset([0, 0, 3, 3], [0, 1, 0, 1])),
        validation=HospitalImageDataset(FakeWildsSubset([1, 1], [0, 1])),
        test=HospitalImageDataset(FakeWildsSubset([2, 2], [0, 1])),
    )
    config = ExperimentConfig(
        output_dir=tmp_path / "addition",
        variants=("simclr",),
        pretrain_epochs=1,
        classifier_epochs=1,
        batch_size=4,
        num_workers=0,
        sensitivity_samples=1,
        sensitivity_contexts=1,
        device="cpu",
    )
    checkpoint_path = tmp_path / "simclr-simclr.pt"
    model = SimCLRModel()
    torch.save(
        {"variant": "simclr", "state_dict": model.state_dict(), "seed": config.seed},
        checkpoint_path,
    )

    results = context_train.resume_hospital_addition(splits, config, checkpoint_path)

    assert set(results["experiments"]) == {"simclr-hospital-added"}
    assert (config.output_dir / "results.json").is_file()
    assert (config.output_dir / "simclr-hospital-added-classifier.pt").is_file()


def test_resume_ijepa_classifier_skips_pretraining_and_writes_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    splits = CamelyonSplits(
        train=HospitalImageDataset(
            FakeWildsSubset([0, 0, 3, 3, 4, 4], [0, 1, 0, 1, 0, 1])
        ),
        validation=HospitalImageDataset(FakeWildsSubset([1, 1], [0, 1])),
        test=HospitalImageDataset(FakeWildsSubset([2, 2], [0, 1])),
    )
    config = ExperimentConfig(
        output_dir=tmp_path / "resumed",
        variants=("ijepa",),
        classifier_epochs=1,
        batch_size=6,
        num_workers=0,
        sensitivity_samples=1,
        sensitivity_contexts=1,
        device="cpu",
    )
    architecture = {"architecture": "ViT-Base/16", "patch_size": 16}
    checkpoint_path = tmp_path / "ijepa.pt"
    pretrained_model = IJEPAModel(
        embed_dim=48,
        depth=1,
        heads=3,
        predictor_embed_dim=24,
        predictor_depth=1,
    )
    torch.save(
        {
            "variant": "ijepa",
            "seed": config.seed,
            "configuration": architecture,
            "state_dict": pretrained_model.state_dict(),
        },
        checkpoint_path,
    )
    monkeypatch.setattr(
        "context_swap.train.IJEPAModel",
        lambda: IJEPAModel(
            embed_dim=48,
            depth=1,
            heads=3,
            predictor_embed_dim=24,
            predictor_depth=1,
        ),
    )
    monkeypatch.setattr(
        context_train,
        "_pretrain_ijepa",
        lambda *_args, **_kwargs: pytest.fail("I-JEPA pretraining must not run during recovery."),
    )

    results = context_train.resume_ijepa_classifier(splits, config, checkpoint_path)

    experiment = results["experiments"]["ijepa"]
    assert experiment["training_diagnostics"]["downstream_resumed_from_checkpoint"] is True
    assert experiment["training_diagnostics"]["ijepa_architecture"] == architecture
    assert experiment["validation"]["predictions_file"] == "ijepa-validation-predictions.npz"
    assert experiment["test"]["predictions_file"] == "ijepa-test-predictions.npz"
    assert (config.output_dir / "ijepa-classifier.pt").is_file()
    assert (config.output_dir / "results.json").is_file()


def test_resume_ijepa_projection_controls_merges_into_completed_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_dir = tmp_path / "ijepa"
    output_dir.mkdir()
    config = ExperimentConfig(
        output_dir=output_dir,
        variants=("ijepa",),
        batch_size=6,
        num_workers=0,
        sensitivity_samples=1,
        sensitivity_contexts=1,
        device="cpu",
    )
    splits = CamelyonSplits(
        train=HospitalImageDataset(
            FakeWildsSubset([0, 0, 3, 3, 4, 4], [0, 1, 0, 1, 0, 1])
        ),
        validation=HospitalImageDataset(FakeWildsSubset([1, 1], [0, 1])),
        test=HospitalImageDataset(FakeWildsSubset([2, 2], [0, 1])),
    )
    architecture = {"architecture": "ViT-Base/16", "patch_size": 16}
    checkpoint_path = tmp_path / "ijepa.pt"
    pretrained_model = IJEPAModel(
        embed_dim=48,
        depth=1,
        heads=3,
        predictor_embed_dim=24,
        predictor_depth=1,
    )
    torch.save(
        {
            "variant": "ijepa",
            "seed": config.seed,
            "configuration": architecture,
            "state_dict": pretrained_model.state_dict(),
        },
        checkpoint_path,
    )
    (output_dir / "results.json").write_text(
        json.dumps(
            {
                "seed": config.seed,
                "experiments": {
                    "ijepa": {
                        "training_diagnostics": {"downstream_training_mode": "fine-tuned"}
                    }
                },
            }
        )
    )
    monkeypatch.setattr(
        "context_swap.train.IJEPAModel",
        lambda: IJEPAModel(
            embed_dim=48,
            depth=1,
            heads=3,
            predictor_embed_dim=24,
            predictor_depth=1,
        ),
    )
    monkeypatch.setattr(
        context_train,
        "_training_features",
        lambda *_args, **_kwargs: (
            torch.randn(6, 48),
            [0, 0, 3, 3, 4, 4],
        ),
    )
    monkeypatch.setattr(context_train, "_hospital_probe_accuracy", lambda *_args: 0.5)
    captured: dict[str, Any] = {}

    def fake_projection_modes(*args: Any, **kwargs: Any) -> dict[str, Any]:
        captured["projection_modes"] = args[-1]
        return {
            name: {"variant": name}
            for name in (
                "ijepa-frozen",
                "ijepa-hospital-projected",
                "ijepa-random-projected",
            )
        }

    monkeypatch.setattr(context_train, "_run_projection_modes", fake_projection_modes)

    results = context_train.resume_ijepa_projection_controls(
        splits, config, checkpoint_path
    )

    assert captured["projection_modes"] == ("none", "hospital", "random")
    assert set(results["experiments"]) == {
        "ijepa",
        "ijepa-frozen",
        "ijepa-hospital-projected",
        "ijepa-random-projected",
    }
    persisted = json.loads((output_dir / "results.json").read_text())
    assert persisted["experiments"]["ijepa"]["training_diagnostics"] == {
        "downstream_training_mode": "fine-tuned"
    }


def test_resume_simclr_projections_reuses_checkpoint_and_completed_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_dir = tmp_path / "simclr"
    output_dir.mkdir()
    splits = CamelyonSplits(
        train=HospitalImageDataset(FakeWildsSubset([0, 0, 3, 3], [0, 1, 0, 1])),
        validation=HospitalImageDataset(FakeWildsSubset([1, 1], [0, 1])),
        test=HospitalImageDataset(FakeWildsSubset([2, 2], [0, 1])),
    )
    config = ExperimentConfig(
        output_dir=output_dir,
        variants=("simclr",),
        pretrain_epochs=1,
        classifier_epochs=1,
        batch_size=4,
        num_workers=0,
        sensitivity_samples=1,
        sensitivity_contexts=1,
        device="cpu",
    )
    checkpoint_path = output_dir / "simclr-simclr.pt"
    model = SimCLRModel()
    torch.save(
        {"variant": "simclr", "state_dict": model.state_dict(), "seed": config.seed},
        checkpoint_path,
    )
    prior_log_path = tmp_path / "prior.out"
    prior_lines: list[str] = []
    for experiment in ("simclr", "simclr-frozen"):
        for split_name in ("validation", "test"):
            prediction_file = f"{experiment}-{split_name}-predictions.npz"
            np.savez_compressed(
                output_dir / prediction_file,
                sample_ids=np.array([0, 1]),
                hospital_ids=np.array([1, 1]),
                slide_ids=np.array([0, 1]),
                labels=np.array([0, 1]),
                probabilities=np.array([0.2, 0.8]),
            )
            metrics = {
                "auroc": 0.75,
                "predictions_file": prediction_file,
                "context_sensitivity": {
                    "center_count": 1,
                    "contexts_per_center": 1,
                    "mean_absolute_probability_change": 0.1,
                    "mean_feature_cosine_distance": 0.2,
                },
            }
            prior_lines.append(f"  {experiment} {split_name}: {json.dumps(metrics)}")
    prior_log_path.write_text("\n".join(prior_lines))
    monkeypatch.setattr(
        "context_swap.train._pretrain_simclr",
        lambda *args: pytest.fail("The completed pretraining checkpoint must be reused."),
    )

    results = resume_simclr_projections(
        splits,
        config,
        checkpoint_path,
        prior_log_path,
    )

    assert set(results["experiments"]) == {
        "simclr",
        "simclr-frozen",
        "simclr-hospital-projected",
        "simclr-random-projected",
    }
    assert results["experiments"]["simclr"]["validation"]["auroc"] == 0.75
    assert results["experiments"]["simclr-hospital-projected"]["validation"][
        "predictions_file"
    ] == "simclr-hospital-projected-validation-predictions.npz"
    assert (output_dir / "results.json").is_file()


def test_morphology_matched_experiment_runs_and_saves_predictions(tmp_path: Path) -> None:
    splits = CamelyonSplits(
        train=HospitalImageDataset(
            FakeWildsSubset([0, 0, 3, 3, 4, 4], [0, 1, 0, 1, 0, 1])
        ),
        validation=HospitalImageDataset(FakeWildsSubset([1, 1], [0, 1])),
        test=HospitalImageDataset(FakeWildsSubset([2, 2], [0, 1])),
    )
    config = ExperimentConfig(
        output_dir=tmp_path,
        variants=("morphology-matched",),
        pretrain_epochs=1,
        classifier_epochs=1,
        batch_size=6,
        num_workers=0,
        sensitivity_samples=1,
        sensitivity_contexts=1,
        device="cpu",
    )

    results = run_experiment(splits, config)

    assert "morphology-matched-hospital-projected" in results["experiments"]
    assert (tmp_path / "morphology-matched-validation-predictions.npz").is_file()
    assert (tmp_path / "morphology-matched-hospital-projected-test-predictions.npz").is_file()


def test_ijepa_tumor_experiment_runs_and_saves_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    splits = CamelyonSplits(
        train=HospitalImageDataset(
            FakeWildsSubset([0, 0, 3, 3, 4, 4], [0, 1, 0, 1, 0, 1])
        ),
        validation=HospitalImageDataset(FakeWildsSubset([1, 1], [0, 1])),
        test=HospitalImageDataset(FakeWildsSubset([2, 2], [0, 1])),
    )
    config = ExperimentConfig(
        output_dir=tmp_path,
        variants=("ijepa",),
        pretrain_epochs=1,
        classifier_epochs=1,
        batch_size=6,
        num_workers=0,
        sensitivity_samples=1,
        sensitivity_contexts=1,
        device="cpu",
    )
    monkeypatch.setattr(
        "context_swap.train.IJEPAModel",
        lambda: IJEPAModel(
            embed_dim=48,
            depth=1,
            heads=3,
            predictor_embed_dim=24,
            predictor_depth=1,
            target_block_count=2,
        ),
    )
    observed_datasets: list[IJEPAViewDataset] = []
    real_loader = context_train._loader

    def observe_first_loader(
        dataset: Dataset, *args: Any, **kwargs: Any
    ) -> DataLoader:
        if isinstance(dataset, IJEPAViewDataset) and not observed_datasets:
            observed_datasets.append(dataset)
        return real_loader(dataset, *args, **kwargs)

    monkeypatch.setattr(context_train, "_loader", observe_first_loader)

    results = run_experiment(splits, config)

    assert observed_datasets
    assert observed_datasets[0].base is splits.train
    assert observed_datasets[0][0][0].shape == (3, 224, 224)
    assert "ijepa-hospital-projected" in results["experiments"]
    assert (tmp_path / "ijepa.pt").is_file()
    assert (tmp_path / "ijepa-validation-predictions.npz").is_file()
    assert (tmp_path / "ijepa-hospital-projected-test-predictions.npz").is_file()


def test_vit_baseline_uses_supervised_random_initialization(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    splits = CamelyonSplits(
        train=HospitalImageDataset(
            FakeWildsSubset([0, 0, 3, 3, 4, 4], [0, 1, 0, 1, 0, 1])
        ),
        validation=HospitalImageDataset(FakeWildsSubset([1, 1], [0, 1])),
        test=HospitalImageDataset(FakeWildsSubset([2, 2], [0, 1])),
    )
    config = ExperimentConfig(
        output_dir=tmp_path,
        variants=("vit-baseline",),
        pretrain_epochs=1,
        classifier_epochs=1,
        batch_size=6,
        num_workers=0,
        sensitivity_samples=1,
        sensitivity_contexts=1,
        device="cpu",
    )
    monkeypatch.setattr(
        "context_swap.train.IJEPAEncoder",
        lambda: IJEPAEncoder(embed_dim=48, depth=1, heads=3),
    )

    results = run_experiment(splits, config)

    diagnostics = results["experiments"]["vit-baseline"]["training_diagnostics"]
    assert diagnostics["pretraining_method"].startswith("none;")
    assert diagnostics["encoder_architecture"] == "ViT-Base/16"
    assert diagnostics["encoder_patch_size"] == 16
    assert (tmp_path / "vit-baseline-classifier.pt").is_file()


def test_sensitivity_dataset_uses_only_training_donors() -> None:
    source = HospitalImageDataset(FakeWildsSubset([1], [1]))
    train = HospitalImageDataset(FakeWildsSubset([0, 3], [0, 1]))
    dataset = SensitivityDataset(source, train, sample_count=1, contexts_per_center=2, seed=3)

    views = dataset[0]

    assert views.shape == (3, 3, 96, 96)
    assert dataset.donor_indices[0][0] in (0, 1)
    assert dataset.donor_indices[0][1] in (0, 1)
    assert len(set(dataset.donor_indices[0])) == 2


def test_sensitivity_dataset_balances_donors_across_hospitals() -> None:
    source = HospitalImageDataset(FakeWildsSubset([1], [1]))
    train = HospitalImageDataset(
        FakeWildsSubset([0] * 2 + [3] * 4 + [4] * 6, [index % 2 for index in range(12)])
    )
    dataset = SensitivityDataset(source, train, sample_count=1, contexts_per_center=5, seed=3)

    donor_hospitals = [train.hospital_ids[index] for index in dataset.donor_indices[0]]

    assert sorted(Counter(donor_hospitals).values()) == [1, 2, 2]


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


def _write_summary_run(run_dir: Path, seed: int) -> None:
    labels = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int8)
    sample_ids = np.arange(8, dtype=np.int64)
    slide_ids = np.asarray([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int64)
    experiments = {}
    for experiment_name, probabilities in (
        ("baseline", [0.1, 0.3, 0.6, 0.7, 0.4, 0.5, 0.8, 0.9]),
        ("simclr", [0.05, 0.1, 0.2, 0.25, 0.7, 0.8, 0.9, 0.95]),
    ):
        experiments[experiment_name] = {}
        for split_name, hospital_id in (("validation", 1), ("test", 2)):
            filename = f"{experiment_name}-{split_name}.npz"
            np.savez_compressed(
                run_dir / filename,
                sample_ids=sample_ids,
                hospital_ids=np.full(8, hospital_id, dtype=np.int64),
                slide_ids=slide_ids,
                labels=labels,
                probabilities=np.asarray(probabilities, dtype=np.float32),
            )
            experiments[experiment_name][split_name] = {
                "predictions_file": filename,
                "context_sensitivity": {
                    "mean_absolute_probability_change": 0.1,
                    "mean_feature_cosine_distance": 0.2,
                },
            }
    experiments["simclr"]["training_diagnostics"] = {
        "morphology_match_audit": {
            "pair_count": 4,
            "matched": {
                "mean": 0.1,
                "q05": 0.0,
                "q25": 0.05,
                "median": 0.1,
                "q75": 0.15,
                "q95": 0.2,
            },
            "random": {
                "mean": 0.3,
                "q05": 0.1,
                "q25": 0.2,
                "median": 0.3,
                "q75": 0.4,
                "q95": 0.5,
            },
            "mean_distance_reduction": 0.2,
            "matched_better_fraction": 0.75,
            "hospital_pair_counts": [
                {"source_hospital": 0, "donor_hospital": 3, "pair_count": 4}
            ],
        }
    }
    (run_dir / "results.json").write_text(
        json.dumps(
            {
                "dataset": "Camelyon17-WILDS",
                "seed": seed,
                "complete": True,
                "configuration_by_variant": {
                    variant: {
                        "seed": seed,
                        "output_dir": f"/runs/{seed}/{variant}",
                        "classifier_epochs": 1,
                    }
                    for variant in ("baseline", "simclr")
                },
                "experiments": experiments,
            }
        )
    )


def test_summarize_runs_writes_paired_metrics_and_checks_alignment(tmp_path: Path) -> None:
    first_run = tmp_path / "run-42"
    second_run = tmp_path / "run-43"
    first_run.mkdir()
    second_run.mkdir()
    _write_summary_run(first_run, 42)
    _write_summary_run(second_run, 43)

    outputs = summarize_runs(
        [first_run, second_run],
        tmp_path / "summary",
        bootstrap_replicates=20,
        seed=3,
    )

    summary_rows = list(csv.DictReader(outputs["summary"].open()))
    simclr_validation = next(
        row
        for row in summary_rows
        if row["experiment"] == "simclr"
        and row["split"] == "validation"
        and row["metric"] == "auroc"
    )
    difference_rows = list(csv.DictReader(outputs["paired_differences"].open()))
    assert float(simclr_validation["mean"]) == 1.0
    assert any(
        row["reference"] == "baseline"
        and row["comparison"] == "simclr"
        and row["metric"] == "auroc"
        for row in difference_rows
    )
    assert all(row["bootstrap_replicates"] == "20" for row in difference_rows)
    assert all(path.is_file() for path in outputs.values())
    assert "context_validation" in outputs
    assert "morphology_match_plot" in outputs
    for chart_key in (
        "performance_validation",
        "paired_validation",
        "hospital_validation",
        "context_validation",
        "brier_validation",
        "calibration_validation",
        "morphology_match_plot",
    ):
        ElementTree.parse(outputs[chart_key])
    with outputs["report"].open() as report:
        report_text = report.read()
        assert "Held-out test performance" in report_text
        assert "whole held-out slide clusters" in report_text
        assert "valid count is reported" in report_text
    assert len(list(csv.DictReader(outputs["hospital_summary"].open()))) == 12
    assert len(list(csv.DictReader(outputs["calibration_summary"].open()))) > 0
    morphology_rows = list(csv.DictReader(outputs["morphology_match_quality"].open()))
    assert {row["donor_type"] for row in morphology_rows} == {"matched", "random"}

    with np.load(second_run / "simclr-test.npz") as artifact:
        np.savez_compressed(
            second_run / "simclr-test.npz",
            sample_ids=artifact["sample_ids"] + 1,
            hospital_ids=artifact["hospital_ids"],
            slide_ids=artifact["slide_ids"],
            labels=artifact["labels"],
            probabilities=artifact["probabilities"],
        )
    with pytest.raises(ValueError, match="Unaligned sample_ids"):
        summarize_runs(
            [first_run, second_run],
            tmp_path / "misaligned-summary",
            bootstrap_replicates=2,
        )
    with np.load(second_run / "simclr-test.npz") as artifact:
        np.savez_compressed(
            second_run / "simclr-test.npz",
            sample_ids=artifact["sample_ids"] - 1,
            hospital_ids=artifact["hospital_ids"],
            slide_ids=artifact["slide_ids"] + 1,
            labels=artifact["labels"],
            probabilities=artifact["probabilities"],
        )
    with pytest.raises(ValueError, match="Unaligned slide_ids"):
        summarize_runs(
            [first_run, second_run],
            tmp_path / "misaligned-slide-summary",
            bootstrap_replicates=2,
        )


def test_summarize_runs_rejects_duplicate_seeds_and_configuration_mismatch(
    tmp_path: Path,
) -> None:
    duplicate_runs = [tmp_path / "duplicate-1", tmp_path / "duplicate-2"]
    for run_dir in duplicate_runs:
        run_dir.mkdir()
        _write_summary_run(run_dir, 42)

    with pytest.raises(ValueError, match="unique integers"):
        summarize_runs(duplicate_runs, tmp_path / "duplicate-summary", bootstrap_replicates=2)

    mismatched_runs = [tmp_path / "config-42", tmp_path / "config-43"]
    for run_dir, run_seed in zip(mismatched_runs, (42, 43)):
        run_dir.mkdir()
        _write_summary_run(run_dir, run_seed)
    result_path = mismatched_runs[1] / "results.json"
    result = json.loads(result_path.read_text())
    result["configuration_by_variant"]["baseline"]["classifier_epochs"] = 2
    result_path.write_text(json.dumps(result))

    with pytest.raises(ValueError, match="different experiment configurations"):
        summarize_runs(mismatched_runs, tmp_path / "config-summary", bootstrap_replicates=2)


def test_summarize_runs_rejects_missing_and_invalid_prediction_artifacts(
    tmp_path: Path,
) -> None:
    missing_run = tmp_path / "missing-artifact"
    missing_run.mkdir()
    _write_summary_run(missing_run, 42)
    (missing_run / "simclr-test.npz").unlink()

    with pytest.raises(ValueError, match="Prediction artifact does not exist"):
        summarize_runs([missing_run], tmp_path / "missing-summary", bootstrap_replicates=2)

    invalid_run = tmp_path / "invalid-probabilities"
    invalid_run.mkdir()
    _write_summary_run(invalid_run, 43)
    prediction_path = invalid_run / "simclr-test.npz"
    with np.load(prediction_path) as artifact:
        prediction_data = {key: artifact[key] for key in artifact.files}
    prediction_data["probabilities"] = prediction_data["probabilities"].copy()
    prediction_data["probabilities"][0] = 1.1
    np.savez_compressed(prediction_path, **prediction_data)

    with pytest.raises(ValueError, match="finite values in \\[0, 1\\]"):
        summarize_runs([invalid_run], tmp_path / "invalid-summary", bootstrap_replicates=2)


def test_comparison_pairs_allow_projection_analysis_without_baseline() -> None:
    assert _comparison_pairs(
        {"simclr-frozen", "simclr-hospital-projected", "simclr-random-projected"}
    ) == [
        ("simclr-frozen", "simclr-hospital-projected"),
        ("simclr-frozen", "simclr-random-projected"),
    ]
    assert _comparison_pairs({"simclr-frozen", "simclr-hospital-added"}) == [
        ("simclr-frozen", "simclr-hospital-added")
    ]
    assert _comparison_pairs({"baseline", "vit-baseline", "ijepa"}) == [
        ("baseline", "ijepa"),
        ("baseline", "vit-baseline"),
        ("vit-baseline", "ijepa"),
    ]


def test_summarize_runs_supports_exploratory_single_seed_reports(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-42"
    run_dir.mkdir()
    _write_summary_run(run_dir, 42)

    outputs = summarize_runs(
        [run_dir],
        tmp_path / "single-seed-summary",
        bootstrap_replicates=5,
    )

    summary_rows = list(csv.DictReader(outputs["summary"].open()))
    assert all(row["std"] == "" for row in summary_rows)
    with outputs["report"].open() as report:
        report_text = report.read()
        assert "do not estimate seed variability" in report_text
        assert "Primary comparison" in report_text


def test_analyze_run_reports_primary_validation_auroc_interaction(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    labels = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int8)
    sample_ids = np.arange(len(labels), dtype=np.int64)
    experiment_scores = {
        "baseline": [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9],
        "simclr": [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9],
        "simclr-frozen": [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9],
        "simclr-hospital-projected": [0.1, 0.2, 0.3, 0.7, 0.4, 0.6, 0.8, 0.9],
        "simclr-random-projected": [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9],
        "same-hospital": [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9],
        "cross-hospital": [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9],
        "cross-hospital-frozen": [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9],
        "cross-hospital-hospital-projected": [
            0.1,
            0.2,
            0.7,
            0.8,
            0.4,
            0.6,
            0.9,
            0.95,
        ],
        "cross-hospital-random-projected": [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9],
        "hospital-diverse": [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9],
    }
    family_experiments = {
        "baseline": ("baseline",),
        "simclr": (
            "simclr",
            "simclr-frozen",
            "simclr-hospital-projected",
            "simclr-random-projected",
        ),
        "same-hospital": ("same-hospital",),
        "cross-hospital": (
            "cross-hospital",
            "cross-hospital-frozen",
            "cross-hospital-hospital-projected",
            "cross-hospital-random-projected",
        ),
        "hospital-diverse": ("hospital-diverse",),
    }
    variants = tuple(family_experiments)
    for variant, experiment_names in family_experiments.items():
        variant_dir = run_dir / variant
        variant_dir.mkdir()
        results = {}
        for experiment_name in experiment_names:
            results[experiment_name] = {}
            for split_name, hospital_id in (("validation", 1), ("test", 2)):
                prediction_name = f"{experiment_name}-{split_name}.npz"
                np.savez_compressed(
                    variant_dir / prediction_name,
                    sample_ids=sample_ids,
                    hospital_ids=np.full(len(labels), hospital_id, dtype=np.int64),
                    slide_ids=np.asarray([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int64),
                    labels=labels,
                    probabilities=np.asarray(experiment_scores[experiment_name]),
                )
                results[experiment_name][split_name] = {
                    "predictions_file": prediction_name,
                    "context_sensitivity": {},
                }
        (variant_dir / "results.json").write_text(
            json.dumps(
                {
                    "dataset": "Camelyon17-WILDS",
                    "seed": 42,
                    "configuration": {
                        "seed": 42,
                        "variants": [variant],
                        "output_dir": str(variant_dir),
                        "pretrain_epochs": 50,
                        "classifier_epochs": 20,
                    },
                    "experiments": results,
                }
            )
        )

    outputs = analyze_run(
        run_dir,
        variants=variants,
        output_dir=tmp_path / "analysis",
        bootstrap_replicates=20,
        seed=3,
    )

    aggregated = json.loads(outputs["aggregated_results"].read_text())
    primary_rows = list(csv.DictReader(outputs["primary_comparison"].open()))
    assert aggregated["complete"] is True
    assert len(primary_rows) == 1
    assert primary_rows[0]["split"] == "validation"
    assert primary_rows[0]["metric"] == "auroc"
    assert float(primary_rows[0]["estimate"]) == pytest.approx(-0.125)
    assert primary_rows[0]["n_seeds"] == "1"
    with outputs["report"].open() as report:
        assert "validation AUROC interaction" in report.read()
