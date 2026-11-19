from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

SwapMode = Literal["same-hospital", "cross-hospital", "any"]
IMAGE_SIZE = 96
CENTER_SIZE = 32


def image_to_tensor(image: object) -> torch.Tensor:
    """Convert a Camelyon image to a float RGB tensor in [0, 1]."""
    if isinstance(image, Image.Image):
        image = np.array(image.convert("RGB"), copy=True)

    if isinstance(image, torch.Tensor):
        tensor = image.detach()
        if tensor.ndim != 3:
            raise ValueError(f"Expected a three-dimensional image, got shape {tuple(tensor.shape)}")
        if tensor.shape[0] not in (1, 3) and tensor.shape[-1] in (1, 3):
            tensor = tensor.permute(2, 0, 1)
        if tensor.shape[0] == 1:
            tensor = tensor.repeat(3, 1, 1)
        tensor = tensor.to(dtype=torch.float32)
        if tensor.numel() and tensor.max().item() > 1:
            tensor = tensor / 255.0
    else:
        array = np.asarray(image)
        if array.ndim != 3:
            raise ValueError(f"Expected a three-dimensional image, got shape {array.shape}")
        if array.shape[-1] in (1, 3):
            array = np.transpose(array, (2, 0, 1))
        tensor = torch.from_numpy(np.array(array, copy=True)).to(dtype=torch.float32)
        if tensor.numel() and tensor.max().item() > 1:
            tensor = tensor / 255.0
        if tensor.shape[0] == 1:
            tensor = tensor.repeat(3, 1, 1)

    if tensor.shape[0] != 3:
        raise ValueError(f"Expected an RGB image, got shape {tuple(tensor.shape)}")
    if tensor.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(
            f"Expected a {IMAGE_SIZE}x{IMAGE_SIZE} Camelyon image, "
            f"got {tensor.shape[1]}x{tensor.shape[2]}"
        )
    return tensor.clamp_(0, 1)


def swap_context(center_image: torch.Tensor, donor_image: torch.Tensor) -> torch.Tensor:
    """Keep the original center and replace its surrounding ring with a donor's."""
    if center_image.shape != donor_image.shape:
        raise ValueError(
            f"Source and donor image shapes must match, got "
            f"{tuple(center_image.shape)} and {tuple(donor_image.shape)}"
        )
    if center_image.ndim != 3 or center_image.shape[0] != 3:
        raise ValueError(f"Expected RGB CHW images, got shape {tuple(center_image.shape)}")
    height, width = center_image.shape[1:]
    if height != width or CENTER_SIZE > height or CENTER_SIZE % 2:
        raise ValueError(f"Cannot place a {CENTER_SIZE}x{CENTER_SIZE} center in {height}x{width}")

    start = (height - CENTER_SIZE) // 2
    end = start + CENTER_SIZE
    swapped = donor_image.clone()
    swapped[:, start:end, start:end] = center_image[:, start:end, start:end]
    return swapped


def _subset_hospital_ids(subset: object) -> list[int]:
    parent = getattr(subset, "dataset", None)
    metadata = getattr(subset, "metadata_array", None)
    indices = getattr(subset, "indices", None)
    if metadata is None and parent is not None:
        metadata = getattr(parent, "metadata_array", None)
        if metadata is not None and indices is not None:
            metadata = metadata[indices]
    if metadata is None:
        raise ValueError("The WILDS subset does not expose metadata_array needed for hospital grouping.")

    fields = getattr(subset, "metadata_fields", None)
    if fields is None and parent is not None:
        fields = getattr(parent, "metadata_fields", None)
    if fields is None:
        raise ValueError("The WILDS dataset does not expose metadata_fields.")
    field_names = [str(field).lower() for field in fields]
    hospital_fields = [i for i, field in enumerate(field_names) if "hospital" in field]
    if len(hospital_fields) != 1:
        raise ValueError(f"Expected one hospital metadata field, found {list(fields)}.")

    values = torch.as_tensor(metadata)
    if values.ndim == 1:
        if len(fields) != 1:
            raise ValueError("Hospital metadata is one-dimensional but metadata_fields has multiple fields.")
        hospital_values = values
    else:
        hospital_values = values[:, hospital_fields[0]]
    if hospital_values.numel() != len(subset):  # type: ignore[arg-type]
        raise ValueError("Hospital metadata length does not match the WILDS subset length.")
    return [int(value) for value in hospital_values.tolist()]


class HospitalImageDataset(Dataset[tuple[torch.Tensor, int, int]]):
    """A WILDS split that exposes each image, label, and hospital ID."""

    def __init__(self, subset: Dataset) -> None:
        self.subset = subset
        self.hospital_ids = _subset_hospital_ids(subset)

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        item = self.subset[index]
        if not isinstance(item, (tuple, list)) or len(item) < 2:
            raise ValueError("Expected each WILDS item to contain an image and a label.")
        image, label = item[0], item[1]
        return image_to_tensor(image), int(torch.as_tensor(label).item()), self.hospital_ids[index]


class DonorSampler:
    """Select training-only donor images according to a hospital-swap mode."""

    def __init__(self, hospital_ids: list[int]) -> None:
        if not hospital_ids:
            raise ValueError("Cannot sample donors from an empty training split.")
        self.hospital_ids = hospital_ids
        grouped: dict[int, list[int]] = defaultdict(list)
        self.position_by_index = [0] * len(hospital_ids)
        for index, hospital_id in enumerate(hospital_ids):
            self.position_by_index[index] = len(grouped[hospital_id])
            grouped[hospital_id].append(index)
        self.by_hospital = dict(grouped)

    def sample(self, source_index: int, source_hospital: int, mode: SwapMode) -> int:
        if not 0 <= source_index < len(self.hospital_ids):
            raise ValueError(f"Source index {source_index} is outside the training split.")
        if self.hospital_ids[source_index] != source_hospital:
            raise ValueError(
                f"Source index {source_index} belongs to hospital "
                f"{self.hospital_ids[source_index]}, not {source_hospital}."
            )

        if mode == "same-hospital":
            candidates = self.by_hospital[source_hospital]
            if len(candidates) < 2:
                raise ValueError(
                    f"No eligible training donor for sample {source_index} "
                    f"from hospital {source_hospital} in mode {mode!r}."
                )
            position = random.randrange(len(candidates) - 1)
            if position >= self.position_by_index[source_index]:
                position += 1
            return candidates[position]
        elif mode == "cross-hospital":
            candidates = [
                indices
                for hospital_id, indices in self.by_hospital.items()
                if hospital_id != source_hospital
            ]
            candidate_count = sum(len(indices) for indices in candidates)
            if candidate_count == 0:
                raise ValueError(
                    f"No eligible training donor for sample {source_index} "
                    f"from hospital {source_hospital} in mode {mode!r}."
                )
            position = random.randrange(candidate_count)
            for indices in candidates:
                if position < len(indices):
                    return indices[position]
                position -= len(indices)
        elif mode == "any":
            if len(self.hospital_ids) < 2:
                raise ValueError(
                    f"No eligible training donor for sample {source_index} "
                    f"from hospital {source_hospital} in mode {mode!r}."
                )
            position = random.randrange(len(self.hospital_ids) - 1)
            return position + (position >= source_index)
        else:
            raise ValueError(f"Unknown context-swap mode: {mode}")

        raise RuntimeError("Failed to select an eligible training donor.")


def augment_image(image: torch.Tensor) -> torch.Tensor:
    """Apply label-preserving flips, right-angle rotations, and mild color jitter."""
    if random.random() < 0.5:
        image = image.flip(-1)
    if random.random() < 0.5:
        image = image.flip(-2)
    image = torch.rot90(image, random.randrange(4), dims=(-2, -1))

    brightness = random.uniform(0.8, 1.2)
    contrast = random.uniform(0.8, 1.2)
    saturation = random.uniform(0.8, 1.2)
    image = image * brightness
    channel_mean = image.mean(dim=(-2, -1), keepdim=True)
    image = (image - channel_mean) * contrast + channel_mean
    grayscale = (
        image[0:1] * 0.2989 + image[1:2] * 0.5870 + image[2:3] * 0.1140
    )
    image = (image - grayscale) * saturation + grayscale
    return image.clamp(0, 1)


class LabeledViewDataset(Dataset[tuple[torch.Tensor, int, int]]):
    def __init__(self, base: HospitalImageDataset, augment: bool) -> None:
        self.base = base
        self.augment = augment

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        image, label, hospital_id = self.base[index]
        if self.augment:
            image = augment_image(image)
        return image, label, hospital_id


class SimCLRPairDataset(Dataset[tuple[torch.Tensor, torch.Tensor, int, int]]):
    def __init__(
        self,
        base: HospitalImageDataset,
        swap_mode: SwapMode | None,
    ) -> None:
        self.base = base
        self.swap_mode = swap_mode
        self.donors = DonorSampler(base.hospital_ids) if swap_mode is not None else None

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        image, label, hospital_id = self.base[index]
        if self.swap_mode is None:
            second_image = image
        else:
            assert self.donors is not None
            donor_index = self.donors.sample(index, hospital_id, self.swap_mode)
            donor_image, _, _ = self.base[donor_index]
            second_image = swap_context(image, donor_image)
        return augment_image(image), augment_image(second_image), label, hospital_id


class SensitivityDataset(Dataset[torch.Tensor]):
    """Build validation/test centers using only donors from the training split."""

    def __init__(
        self,
        source: HospitalImageDataset,
        train_donors: HospitalImageDataset,
        sample_count: int,
        contexts_per_center: int,
        seed: int,
    ) -> None:
        self.source = source
        self.train_donors = train_donors
        self.contexts_per_center = contexts_per_center
        rng = random.Random(seed)
        self.indices = rng.sample(range(len(source)), min(sample_count, len(source)))
        if contexts_per_center > len(train_donors):
            raise ValueError(
                f"Requested {contexts_per_center} contexts but only "
                f"{len(train_donors)} training donors are available."
            )
        self.donor_indices = [
            rng.sample(range(len(train_donors)), contexts_per_center)
            for _ in self.indices
        ]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> torch.Tensor:
        source_image, _, _ = self.source[self.indices[index]]
        images = [source_image]
        for donor_index in self.donor_indices[index]:
            donor_image, _, _ = self.train_donors[donor_index]
            images.append(swap_context(source_image, donor_image))
        return torch.stack(images)


class CamelyonSplits:
    def __init__(
        self,
        train: HospitalImageDataset,
        validation: HospitalImageDataset,
        test: HospitalImageDataset,
    ) -> None:
        self.train = train
        self.validation = validation
        self.test = test


def load_camelyon17(data_dir: Path, download: bool = True) -> CamelyonSplits:
    """Load the official WILDS hospital-based train, validation, and test splits."""
    try:
        from wilds import get_dataset
    except ImportError as error:
        raise RuntimeError(
            "WILDS is required to download Camelyon17. Install this project with "
            "`pip install -e .` and try again."
        ) from error

    dataset = get_dataset(
        dataset="camelyon17",
        root_dir=str(data_dir),
        download=download,
    )
    return CamelyonSplits(
        train=HospitalImageDataset(dataset.get_subset("train")),
        validation=HospitalImageDataset(dataset.get_subset("val")),
        test=HospitalImageDataset(dataset.get_subset("test")),
    )
