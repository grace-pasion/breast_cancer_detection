from __future__ import annotations

import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset

SwapMode = Literal["same-hospital", "cross-hospital", "any"]
PairMode = SwapMode | Literal["hospital-diverse", "morphology-matched"]
IMAGE_SIZE = 96
CENTER_SIZE = 32
IJEPA_IMAGE_SIZE = 224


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
    _validate_context_images(center_image, donor_image)
    height = center_image.shape[1]
    start = (height - CENTER_SIZE) // 2
    end = start + CENTER_SIZE
    swapped = donor_image.clone()
    swapped[:, start:end, start:end] = center_image[:, start:end, start:end]
    return swapped


def swap_context_feathered(
    source_image: torch.Tensor,
    donor_image: torch.Tensor,
    feather_width: int,
) -> torch.Tensor:
    """Blend donor context into source context near the preserved center boundary."""
    _validate_context_images(source_image, donor_image)
    if not source_image.is_floating_point() or not donor_image.is_floating_point():
        raise ValueError("Feathered context swaps require floating-point images.")
    if source_image.device != donor_image.device or source_image.dtype != donor_image.dtype:
        raise ValueError("Source and donor images must have matching devices and dtypes.")
    if isinstance(feather_width, bool) or not isinstance(feather_width, int):
        raise TypeError("Feather width must be an integer number of pixels.")
    if not 1 <= feather_width <= (source_image.shape[1] - CENTER_SIZE) // 2:
        raise ValueError(
            "Feather width must be positive and no larger than the outer context width."
        )

    height, width = source_image.shape[1:]
    start = (height - CENTER_SIZE) // 2
    end = start + CENTER_SIZE
    rows = torch.arange(height, device=source_image.device)
    columns = torch.arange(width, device=source_image.device)
    row_distance = torch.where(
        rows < start,
        start - rows,
        torch.where(rows >= end, rows - end + 1, 0),
    )
    column_distance = torch.where(
        columns < start,
        start - columns,
        torch.where(columns >= end, columns - end + 1, 0),
    )
    distance = torch.maximum(row_distance[:, None], column_distance[None, :])
    blend = (distance.to(source_image.dtype) / (feather_width + 1)).clamp_(0, 1)
    blend = blend.square() * (3 - 2 * blend)
    blend[distance == 0] = 0

    result = source_image + blend.unsqueeze(0) * (donor_image - source_image)
    result[:, start:end, start:end] = source_image[:, start:end, start:end]
    return result


def _validate_context_images(center_image: torch.Tensor, donor_image: torch.Tensor) -> None:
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


def context_replacement_mask(height: int, width: int, dose: float) -> torch.Tensor:
    """Return a nested outer-to-inner context mask approximating the requested dose."""
    if not math.isfinite(dose) or not 0 <= dose <= 1:
        raise ValueError("Context replacement dose must be finite and between 0 and 1.")
    if height != width or CENTER_SIZE > height or CENTER_SIZE % 2:
        raise ValueError(f"Cannot place a {CENTER_SIZE}x{CENTER_SIZE} center in {height}x{width}")

    start = (height - CENTER_SIZE) // 2
    end = start + CENTER_SIZE
    rows = torch.arange(height)
    columns = torch.arange(width)
    row_distance = torch.where(
        rows < start,
        start - rows,
        torch.where(rows >= end, rows - end + 1, 0),
    )
    column_distance = torch.where(
        columns < start,
        start - columns,
        torch.where(columns >= end, columns - end + 1, 0),
    )
    distance = torch.maximum(row_distance[:, None], column_distance[None, :])
    outer_context = distance > 0
    if dose == 0:
        return torch.zeros_like(outer_context)
    if dose == 1:
        return outer_context

    target_pixels = round(float(outer_context.sum()) * dose)
    best_mask = torch.zeros_like(outer_context)
    best_key = (target_pixels, 0)
    for shell in range(max(height, width), 0, -1):
        candidate = distance >= shell
        replaced_pixels = int(candidate.sum())
        key = (abs(replaced_pixels - target_pixels), int(replaced_pixels > target_pixels))
        if key < best_key:
            best_mask = candidate
            best_key = key
    return best_mask


def context_replacement_fraction(height: int, width: int, dose: float) -> float:
    """Return the realized fraction of outer-context pixels selected at a dose."""
    mask = context_replacement_mask(height, width, dose)
    outer_pixels = height * width - CENTER_SIZE * CENTER_SIZE
    return float(mask.sum()) / outer_pixels if outer_pixels else 0.0


def swap_context_dose(
    center_image: torch.Tensor,
    donor_image: torch.Tensor,
    dose: float,
) -> torch.Tensor:
    """Replace a dose of the outer ring while preserving the original center."""
    _validate_context_images(center_image, donor_image)
    mask = context_replacement_mask(*center_image.shape[1:], dose).to(center_image.device)
    if dose == 0:
        return center_image.clone()
    return torch.where(mask.unsqueeze(0), donor_image, center_image)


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


def _subset_slide_ids(subset: object) -> list[int]:
    parent = getattr(subset, "dataset", None)
    metadata = getattr(subset, "metadata_array", None)
    indices = getattr(subset, "indices", None)
    if metadata is None and parent is not None:
        metadata = getattr(parent, "metadata_array", None)
        if metadata is not None and indices is not None:
            metadata = metadata[indices]
    if metadata is None:
        raise ValueError("The WILDS subset does not expose metadata_array needed for slide grouping.")

    fields = getattr(subset, "metadata_fields", None)
    if fields is None and parent is not None:
        fields = getattr(parent, "metadata_fields", None)
    if fields is None:
        raise ValueError("The WILDS dataset does not expose metadata_fields.")
    field_names = [str(field).lower() for field in fields]
    slide_fields = [i for i, field in enumerate(field_names) if "slide" in field]
    if len(slide_fields) != 1:
        raise ValueError(f"Expected one slide metadata field, found {list(fields)}.")

    values = torch.as_tensor(metadata)
    if values.ndim == 1:
        if len(fields) != 1:
            raise ValueError("Slide metadata is one-dimensional but metadata_fields has multiple fields.")
        slide_values = values
    else:
        slide_values = values[:, slide_fields[0]]
    if slide_values.numel() != len(subset):  # type: ignore[arg-type]
        raise ValueError("Slide metadata length does not match the WILDS subset length.")
    return [int(value) for value in slide_values.tolist()]


def _subset_sample_ids(subset: object) -> list[int]:
    indices = getattr(subset, "indices", None)
    if indices is None:
        return list(range(len(subset)))  # type: ignore[arg-type]

    values = np.asarray(indices)
    if values.dtype == np.bool_:
        parent = getattr(subset, "dataset", None)
        if parent is None or values.size != len(parent):
            raise ValueError("Boolean subset indices must match the parent dataset length.")
        sample_ids = np.flatnonzero(values).tolist()
    else:
        sample_ids = values.reshape(-1).tolist()
    if len(sample_ids) != len(subset):  # type: ignore[arg-type]
        raise ValueError("Sample index length does not match the WILDS subset length.")
    normalized = [int(value) for value in sample_ids]
    if len(set(normalized)) != len(normalized):
        raise ValueError("WILDS subset sample indices must be unique.")
    return normalized


class HospitalImageDataset(Dataset[tuple[torch.Tensor, int, int]]):
    """A WILDS split that exposes each image, label, and hospital ID."""

    def __init__(self, subset: Dataset) -> None:
        self.subset = subset
        self.hospital_ids = _subset_hospital_ids(subset)
        self.slide_ids = _subset_slide_ids(subset)
        self.sample_ids = _subset_sample_ids(subset)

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
            eligible_hospitals = sorted(
                hospital_id
                for hospital_id in self.by_hospital
                if hospital_id != source_hospital
            )
            if not eligible_hospitals:
                raise ValueError(
                    f"No eligible training donor for sample {source_index} "
                    f"from hospital {source_hospital} in mode {mode!r}."
                )
            donor_hospital = random.choice(eligible_hospitals)
            return random.choice(self.by_hospital[donor_hospital])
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

    def sample_distinct_hospital_donors(
        self,
        source_index: int,
        source_hospital: int,
        count: int = 2,
    ) -> list[int]:
        if not 0 <= source_index < len(self.hospital_ids):
            raise ValueError(f"Source index {source_index} is outside the training split.")
        if self.hospital_ids[source_index] != source_hospital:
            raise ValueError(
                f"Source index {source_index} belongs to hospital "
                f"{self.hospital_ids[source_index]}, not {source_hospital}."
            )
        if count < 2:
            raise ValueError("Hospital-diverse pairs require at least two distinct donors.")
        eligible_hospitals = sorted(
            hospital_id
            for hospital_id in self.by_hospital
            if hospital_id != source_hospital
        )
        if len(eligible_hospitals) < count:
            raise ValueError(
                f"Hospital-diverse sampling needs {count} donor hospitals distinct from "
                f"source hospital {source_hospital}, found {len(eligible_hospitals)}."
            )
        selected_hospitals = random.sample(eligible_hospitals, count)
        return [
            random.choice(self.by_hospital[hospital_id])
            for hospital_id in selected_hospitals
        ]


def _ring_tissue_descriptor(image: torch.Tensor) -> torch.Tensor:
    if image.shape != (3, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Expected a 3x{IMAGE_SIZE}x{IMAGE_SIZE} image.")
    tissue_mask = (image.amin(dim=0) < 0.9).to(torch.float32)
    start = (IMAGE_SIZE - CENTER_SIZE) // 2
    tissue_mask[start : start + CENTER_SIZE, start : start + CENTER_SIZE] = 0
    return F.adaptive_avg_pool2d(tissue_mask[None, None], (4, 4)).reshape(-1)


class MorphologyMatchedDonorSampler:
    """Choose a cross-hospital donor with similar coarse ring tissue occupancy."""

    def __init__(
        self,
        base: HospitalImageDataset,
        seed: int,
        pool_per_hospital: int = 256,
        nearest_candidates: int = 8,
    ) -> None:
        if pool_per_hospital < 1 or nearest_candidates < 1:
            raise ValueError("Morphology candidate-pool and nearest-candidate sizes must be positive.")
        grouped: dict[int, list[int]] = defaultdict(list)
        for index, hospital_id in enumerate(base.hospital_ids):
            grouped[hospital_id].append(index)
        if len(grouped) < 2:
            raise ValueError("Morphology-matched sampling requires at least two training hospitals.")

        sample_count = min(pool_per_hospital, min(map(len, grouped.values())))
        if sample_count < 1:
            raise ValueError("Morphology-matched sampling requires non-empty hospital groups.")
        rng = random.Random(seed)
        self.hospital_ids = base.hospital_ids
        self.nearest_candidates = nearest_candidates
        self.candidate_indices_by_hospital: dict[int, list[int]] = {}
        self.descriptors_by_hospital: dict[int, torch.Tensor] = {}
        for hospital_id in sorted(grouped):
            candidates = grouped[hospital_id]
            selected = (
                rng.sample(candidates, sample_count)
                if len(candidates) > sample_count
                else candidates.copy()
            )
            descriptors = [
                _ring_tissue_descriptor(base[index][0])
                for index in selected
            ]
            self.candidate_indices_by_hospital[hospital_id] = selected
            self.descriptors_by_hospital[hospital_id] = torch.stack(descriptors)

    def matching_audit(self, seed: int) -> dict[str, object]:
        """Compare nearest-neighbor donors with random donors from the same other hospital."""
        rng = random.Random(seed)
        matched_distances: list[float] = []
        random_distances: list[float] = []
        hospital_pair_counts: list[dict[str, int]] = []
        for source_hospital in sorted(self.candidate_indices_by_hospital):
            source_descriptors = self.descriptors_by_hospital[source_hospital]
            for donor_hospital in sorted(self.candidate_indices_by_hospital):
                if donor_hospital == source_hospital:
                    continue
                donor_descriptors = self.descriptors_by_hospital[donor_hospital]
                pair_count = len(source_descriptors)
                for source_descriptor in source_descriptors:
                    distances = torch.linalg.vector_norm(
                        donor_descriptors - source_descriptor,
                        dim=1,
                    )
                    ranked = sorted(
                        range(len(distances)),
                        key=lambda index: (
                            float(distances[index]),
                            self.candidate_indices_by_hospital[donor_hospital][index],
                        ),
                    )
                    nearest = ranked[: min(self.nearest_candidates, len(ranked))]
                    matched_index = rng.choice(nearest)
                    random_index = rng.randrange(len(distances))
                    matched_distances.append(float(distances[matched_index]))
                    random_distances.append(float(distances[random_index]))
                hospital_pair_counts.append(
                    {
                        "source_hospital": source_hospital,
                        "donor_hospital": donor_hospital,
                        "pair_count": pair_count,
                    }
                )

        matched = np.asarray(matched_distances, dtype=np.float64)
        random_baseline = np.asarray(random_distances, dtype=np.float64)
        if matched.size == 0:
            raise ValueError("Morphology matching audit found no eligible cross-hospital pairs.")

        def summarize(values: np.ndarray) -> dict[str, float]:
            return {
                "mean": float(values.mean()),
                "q05": float(np.quantile(values, 0.05)),
                "q25": float(np.quantile(values, 0.25)),
                "median": float(np.median(values)),
                "q75": float(np.quantile(values, 0.75)),
                "q95": float(np.quantile(values, 0.95)),
            }

        return {
            "pair_count": int(matched.size),
            "matched": summarize(matched),
            "random": summarize(random_baseline),
            "mean_distance_reduction": float(random_baseline.mean() - matched.mean()),
            "matched_better_fraction": float(np.mean(matched < random_baseline)),
            "hospital_pair_counts": hospital_pair_counts,
        }

    def sample(self, source_index: int, source_hospital: int, source_image: torch.Tensor) -> int:
        if not 0 <= source_index < len(self.hospital_ids):
            raise ValueError(f"Source index {source_index} is outside the training split.")
        if self.hospital_ids[source_index] != source_hospital:
            raise ValueError(
                f"Source index {source_index} belongs to hospital "
                f"{self.hospital_ids[source_index]}, not {source_hospital}."
            )
        eligible_hospitals = sorted(
            hospital_id
            for hospital_id in self.candidate_indices_by_hospital
            if hospital_id != source_hospital
        )
        if not eligible_hospitals:
            raise ValueError(
                f"No eligible cross-hospital morphology donor for source hospital {source_hospital}."
            )
        donor_hospital = random.choice(eligible_hospitals)
        return self.sample_for_hospital(source_hospital, source_image, donor_hospital)

    def sample_for_hospital(
        self,
        source_hospital: int,
        source_image: torch.Tensor,
        donor_hospital: int,
        rng: random.Random | None = None,
    ) -> int:
        """Choose a morphology-matched donor from one specified training hospital."""
        if donor_hospital == source_hospital:
            raise ValueError("Morphology-matched donors must come from another hospital.")
        if donor_hospital not in self.candidate_indices_by_hospital:
            raise ValueError(
                f"Hospital {donor_hospital} has no training candidates for morphology matching."
            )
        if source_image.shape != (3, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"Expected a 3x{IMAGE_SIZE}x{IMAGE_SIZE} source image.")
        source_descriptor = _ring_tissue_descriptor(source_image)
        descriptors = self.descriptors_by_hospital[donor_hospital]
        distances = torch.linalg.vector_norm(descriptors - source_descriptor, dim=1)
        ranked = sorted(
            range(len(distances)),
            key=lambda index: (
                float(distances[index]),
                self.candidate_indices_by_hospital[donor_hospital][index],
            ),
        )
        nearest = ranked[: min(self.nearest_candidates, len(ranked))]
        candidate_indices = self.candidate_indices_by_hospital[donor_hospital]
        chooser = rng if rng is not None else random
        return candidate_indices[chooser.choice(nearest)]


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


class IJEPAViewDataset(Dataset[tuple[torch.Tensor, int, int]]):
    """Paper-style random-resized-crop views without color or flip augmentation."""

    def __init__(
        self,
        base: HospitalImageDataset,
        crop_scale: tuple[float, float] = (0.3, 1.0),
        aspect_ratio: tuple[float, float] = (0.75, 4 / 3),
    ) -> None:
        self.base = base
        self.crop_scale = crop_scale
        self.aspect_ratio = aspect_ratio

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        image, label, hospital_id = self.base[index]
        height, width = image.shape[-2:]
        area = height * width
        crop_height = crop_width = min(height, width)
        top = (height - crop_height) // 2
        left = (width - crop_width) // 2
        for _ in range(10):
            target_area = area * random.uniform(*self.crop_scale)
            ratio = math.exp(
                random.uniform(math.log(self.aspect_ratio[0]), math.log(self.aspect_ratio[1]))
            )
            proposed_width = round(math.sqrt(target_area * ratio))
            proposed_height = round(math.sqrt(target_area / ratio))
            if 0 < proposed_height <= height and 0 < proposed_width <= width:
                crop_height, crop_width = proposed_height, proposed_width
                top = random.randint(0, height - crop_height)
                left = random.randint(0, width - crop_width)
                break
        crop = image[:, top : top + crop_height, left : left + crop_width]
        image_view = F.interpolate(
            crop.unsqueeze(0),
            size=(IJEPA_IMAGE_SIZE, IJEPA_IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).squeeze(0)
        return image_view, label, hospital_id


class SimCLRPairDataset(Dataset[tuple[torch.Tensor, torch.Tensor, int, int]]):
    def __init__(
        self,
        base: HospitalImageDataset,
        swap_mode: PairMode | None,
        seed: int = 42,
        morphology_neighbors: int = 8,
    ) -> None:
        self.base = base
        self.swap_mode = swap_mode
        self.donors = (
            DonorSampler(base.hospital_ids)
            if swap_mode is not None and swap_mode != "morphology-matched"
            else None
        )
        self.morphology_donors = (
            MorphologyMatchedDonorSampler(
                base,
                seed=seed,
                nearest_candidates=morphology_neighbors,
            )
            if swap_mode == "morphology-matched"
            else None
        )

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        image, label, hospital_id = self.base[index]
        if self.swap_mode == "hospital-diverse":
            assert self.donors is not None
            donor_indices = self.donors.sample_distinct_hospital_donors(index, hospital_id)
            donor_images = [self.base[donor_index][0] for donor_index in donor_indices]
            first_image = swap_context(image, donor_images[0])
            second_image = swap_context(image, donor_images[1])
        elif self.swap_mode == "morphology-matched":
            assert self.morphology_donors is not None
            donor_index = self.morphology_donors.sample(index, hospital_id, image)
            donor_image, _, _ = self.base[donor_index]
            first_image = image
            second_image = swap_context(image, donor_image)
        elif self.swap_mode is None:
            first_image = image
            second_image = image
        else:
            assert self.donors is not None
            donor_index = self.donors.sample(index, hospital_id, self.swap_mode)
            donor_image, _, _ = self.base[donor_index]
            first_image = image
            second_image = swap_context(image, donor_image)
        return augment_image(first_image), augment_image(second_image), label, hospital_id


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
        donors_by_hospital: dict[int, list[int]] = defaultdict(list)
        for donor_index, hospital_id in enumerate(train_donors.hospital_ids):
            donors_by_hospital[hospital_id].append(donor_index)
        hospital_ids = sorted(donors_by_hospital)
        base_count, remainder = divmod(contexts_per_center, len(hospital_ids))
        self.donor_indices = []
        for _ in self.indices:
            extra_hospitals = set(rng.sample(hospital_ids, remainder))
            selected_donors: list[int] = []
            for hospital_id in hospital_ids:
                donor_count = base_count + (hospital_id in extra_hospitals)
                candidates = donors_by_hospital[hospital_id]
                if donor_count > len(candidates):
                    raise ValueError(
                        f"Requested {donor_count} contexts from hospital {hospital_id}, "
                        f"but only {len(candidates)} training donors are available."
                    )
                selected_donors.extend(rng.sample(candidates, donor_count))
            rng.shuffle(selected_donors)
            self.donor_indices.append(selected_donors)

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
