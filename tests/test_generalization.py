from __future__ import annotations

from typing import ClassVar

import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from context_swap.config import ExperimentConfig
from context_swap.data import CamelyonSplits, HospitalImageDataset
from context_swap.generalization import (
    _HospitalUnion,
    _spatial_view,
    _train_classifier_control,
    build_hospital_fold,
    stain_style_jitter,
)
from context_swap.hed_augmentation import hed_stain_jitter, train_hed_classifier
from context_swap.summarize import _read_predictions


class TinyEncoder(nn.Module):
    output_dim = 3

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, 3, kernel_size=1)
        self.layer4 = nn.Conv2d(3, 3, kernel_size=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.layer4(self.stem(images)).mean(dim=(-2, -1))


class FakeSubset(Dataset):
    metadata_fields: ClassVar[list[str]] = ["hospital", "slide"]

    def __init__(self, hospitals: list[int]) -> None:
        self.metadata_array = torch.tensor([[hospital, index] for index, hospital in enumerate(hospitals)])
        self.images = [torch.rand(3, 96, 96) for _ in hospitals]

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, torch.Tensor]:
        return self.images[index], index % 2, self.metadata_array[index]


def _dataset(hospitals: list[int]) -> HospitalImageDataset:
    return HospitalImageDataset(FakeSubset(hospitals))


def test_build_hospital_fold_keeps_validation_and_test_hospitals_separate() -> None:
    official = CamelyonSplits(
        train=_dataset([0, 0, 3, 3, 4, 4]),
        validation=_dataset([1, 1]),
        test=_dataset([2, 2]),
    )

    fold = build_hospital_fold(official, validation_hospital=4, test_hospital=2)

    assert set(fold.train.hospital_ids) == {0, 1, 3}
    assert set(fold.validation.hospital_ids) == {4}
    assert set(fold.test.hospital_ids) == {2}
    assert len(set(fold.train.sample_ids + fold.validation.sample_ids + fold.test.sample_ids)) == 10


def test_build_hospital_fold_rejects_duplicate_or_missing_holdouts() -> None:
    official = CamelyonSplits(
        train=_dataset([0, 0, 3, 3]),
        validation=_dataset([1, 1]),
        test=_dataset([2, 2]),
    )

    with pytest.raises(ValueError, match="different"):
        build_hospital_fold(official, validation_hospital=2, test_hospital=2)
    with pytest.raises(ValueError, match="absent"):
        build_hospital_fold(official, validation_hospital=4, test_hospital=2)


def test_hospital_union_ids_are_unique_across_source_splits() -> None:
    union = _HospitalUnion((_dataset([0, 0]), _dataset([1, 1])))

    assert union.sample_ids == [0, 1, 2, 3]
    assert union.hospital_ids == [0, 0, 1, 1]


def test_spatial_views_keep_only_the_selected_region() -> None:
    image = torch.ones(3, 96, 96)
    center = _spatial_view(image, "center")
    context = _spatial_view(image, "context")

    assert torch.all(center[:, 32:64, 32:64] == 1)
    assert torch.count_nonzero(center[:, :32, :]) == 0
    assert torch.count_nonzero(context[:, 32:64, 32:64]) == 0
    assert torch.all(context[:, :32, :] == 1)


def test_stain_style_jitter_preserves_rgb_shape_and_valid_range() -> None:
    image = torch.rand(3, 96, 96)

    jittered = stain_style_jitter(image)

    assert jittered.shape == image.shape
    assert torch.isfinite(jittered).all()
    assert torch.all((jittered >= 0) & (jittered <= 1))


def test_stain_style_jitter_rejects_unbounded_strength() -> None:
    with pytest.raises(ValueError, match="between zero and 0.5"):
        stain_style_jitter(torch.rand(3, 96, 96), strength=0.6)


def test_hed_stain_jitter_preserves_image_when_strength_is_zero() -> None:
    image = torch.rand(3, 96, 96) * 0.9 + 0.05

    jittered = hed_stain_jitter(image, strength=0)

    assert torch.allclose(jittered, image, atol=1e-5)


def test_hed_stain_jitter_is_bounded_and_validates_inputs() -> None:
    image = torch.rand(3, 96, 96)

    jittered = hed_stain_jitter(image)

    assert jittered.shape == image.shape
    assert torch.isfinite(jittered).all()
    assert torch.all((jittered >= 0) & (jittered <= 1))
    with pytest.raises(ValueError, match="between zero and 0.5"):
        hed_stain_jitter(image, strength=0.6)
    with pytest.raises(ValueError, match="shape"):
        hed_stain_jitter(torch.rand(96, 96))


def test_finetune_control_writes_analyzer_compatible_predictions(tmp_path) -> None:
    splits = CamelyonSplits(
        train=_dataset([0, 0, 3, 3, 1, 1]),
        validation=_dataset([4, 4]),
        test=_dataset([2, 2]),
    )
    output_dir = tmp_path / "cross-hospital"
    output_dir.mkdir()
    config = ExperimentConfig(
        output_dir=output_dir,
        variants=("cross-hospital",),
        classifier_epochs=1,
        batch_size=2,
        num_workers=0,
        seed=17,
        device="cpu",
    )

    result = _train_classifier_control(
        "cross-hospital-layer4",
        splits,
        config,
        TinyEncoder(),
        "layer4",
    )

    validation = _read_predictions(output_dir, result, "validation")
    test = _read_predictions(output_dir, result, "test")
    assert len(validation["labels"]) == len(splits.validation)
    assert set(validation["hospital_ids"].tolist()) == {4}
    assert set(test["hospital_ids"].tolist()) == {2}


def test_hed_control_writes_analyzer_compatible_predictions(tmp_path) -> None:
    splits = CamelyonSplits(
        train=_dataset([0, 0, 3, 3, 1, 1]),
        validation=_dataset([4, 4]),
        test=_dataset([2, 2]),
    )
    config = ExperimentConfig(
        output_dir=tmp_path,
        variants=("cross-hospital",),
        classifier_epochs=1,
        batch_size=2,
        num_workers=0,
        seed=17,
        device="cpu",
    )

    result = train_hed_classifier(splits, config, TinyEncoder(), tmp_path, strength=0.15)

    validation = _read_predictions(tmp_path, result, "validation")
    test = _read_predictions(tmp_path, result, "test")
    assert len(validation["labels"]) == len(splits.validation)
    assert set(validation["hospital_ids"].tolist()) == {4}
    assert set(test["hospital_ids"].tolist()) == {2}
