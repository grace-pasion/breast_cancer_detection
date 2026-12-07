from __future__ import annotations

import math
import random
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, input_channels: int, channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            input_channels, channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.shortcut: nn.Module
        if stride != 1 or input_channels != channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(input_channels, channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(inputs)
        outputs = F.relu(self.bn1(self.conv1(inputs)), inplace=True)
        outputs = self.bn2(self.conv2(outputs))
        return F.relu(outputs + residual, inplace=True)


class ResNet18(nn.Module):
    """A standard four-stage ResNet-18 feature encoder."""

    output_dim = 512

    def __init__(self) -> None:
        super().__init__()
        self.in_channels = 64
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = self._make_layer(64, blocks=2, stride=1)
        self.layer2 = self._make_layer(128, blocks=2, stride=2)
        self.layer3 = self._make_layer(256, blocks=2, stride=2)
        self.layer4 = self._make_layer(512, blocks=2, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self._initialize_weights()

    def _make_layer(self, channels: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [BasicBlock(self.in_channels, channels, stride)]
        self.in_channels = channels
        layers.extend(BasicBlock(channels, channels) for _ in range(blocks - 1))
        return nn.Sequential(*layers)

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.stem(images)
        features = self.layer1(features)
        features = self.layer2(features)
        features = self.layer3(features)
        features = self.layer4(features)
        return torch.flatten(self.pool(features), start_dim=1)


class SimCLRModel(nn.Module):
    def __init__(self, projection_dim: int = 128) -> None:
        super().__init__()
        self.encoder = ResNet18()
        self.projector = nn.Sequential(
            nn.Linear(self.encoder.output_dim, self.encoder.output_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.encoder.output_dim, projection_dim),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.projector(self.encoder(images)), dim=1)


def _sincos_position_embedding(grid_size: int, dimension: int) -> torch.Tensor:
    if dimension % 4:
        raise ValueError("2D sine-cosine embeddings require a dimension divisible by four.")
    coordinates = torch.arange(grid_size, dtype=torch.float32)
    rows, columns = torch.meshgrid(coordinates, coordinates, indexing="ij")
    frequencies = torch.arange(dimension // 4, dtype=torch.float32) / (dimension // 4)
    frequencies = 1.0 / (10000**frequencies)

    def encode(position: torch.Tensor) -> torch.Tensor:
        angles = position.reshape(-1, 1) * frequencies
        return torch.cat((angles.sin(), angles.cos()), dim=1)

    return torch.cat((encode(rows), encode(columns)), dim=1).unsqueeze(0)


class IJEPAEncoderBlock(nn.Module):
    def __init__(self, dimension: int, heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dimension, eps=1e-6)
        self.attention = nn.MultiheadAttention(
            dimension, heads, dropout=0.0, bias=True, batch_first=True
        )
        self.norm2 = nn.LayerNorm(dimension, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(dimension, dimension * 4),
            nn.GELU(),
            nn.Linear(dimension * 4, dimension),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.attention.in_proj_weight, std=0.02)
        if self.attention.in_proj_bias is not None:
            nn.init.zeros_(self.attention.in_proj_bias)
        nn.init.trunc_normal_(self.attention.out_proj.weight, std=0.02)
        nn.init.zeros_(self.attention.out_proj.bias)
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        normalized = self.norm1(tokens)
        attended, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        tokens = tokens + attended
        return tokens + self.mlp(self.norm2(tokens))


class IJEPAEncoder(nn.Module):
    """ViT-Base/16 encoder used for both I-JEPA and its supervised control."""

    image_size = 224
    patch_size = 16
    grid_size = image_size // patch_size

    def __init__(
        self,
        embed_dim: int = 768,
        depth: int = 12,
        heads: int = 12,
    ) -> None:
        super().__init__()
        if embed_dim % heads or embed_dim % 4 or self.image_size % self.patch_size:
            raise ValueError("Invalid ViT dimensions or image/patch sizes.")
        self.output_dim = embed_dim
        self.depth = depth
        self.heads = heads
        self.patch_embed = nn.Conv2d(
            3, embed_dim, kernel_size=self.patch_size, stride=self.patch_size
        )
        self.register_buffer(
            "position_embedding",
            _sincos_position_embedding(self.grid_size, embed_dim),
            persistent=True,
        )
        self.transformer = nn.ModuleList(IJEPAEncoderBlock(embed_dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        nn.init.trunc_normal_(self.patch_embed.weight, std=0.02)
        nn.init.zeros_(self.patch_embed.bias)
        for index, block in enumerate(self.transformer, start=1):
            scale = math.sqrt(2 * index)
            block.attention.out_proj.weight.data.div_(scale)
            block.mlp[-1].weight.data.div_(scale)

        self.register_buffer(
            "image_mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1),
            persistent=False,
        )

    def patch_tokens(self, images: torch.Tensor) -> torch.Tensor:
        if images.shape[-2:] != (self.image_size, self.image_size):
            images = F.interpolate(
                images,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        images = (images - self.image_mean) / self.image_std
        return self.patch_embed(images).flatten(2).transpose(1, 2)

    def forward_tokens(
        self,
        images: torch.Tensor,
        token_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tokens = self.patch_tokens(images)
        positions = self.position_embedding.expand(images.shape[0], -1, -1)
        if token_indices is not None:
            indices = token_indices.unsqueeze(-1).expand(-1, -1, self.output_dim)
            tokens = tokens.gather(1, indices)
            positions = positions.gather(1, indices)
        tokens = tokens + positions
        for block in self.transformer:
            tokens = block(tokens)
        return self.norm(tokens)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.forward_tokens(images).mean(dim=1)


class IJEPAModel(nn.Module):
    """I-JEPA with a ViT-B/16 encoder and the paper's narrow ViT predictor."""

    def __init__(
        self,
        embed_dim: int = 768,
        depth: int = 12,
        heads: int = 12,
        predictor_embed_dim: int = 384,
        predictor_depth: int = 12,
        target_block_count: int = 4,
    ) -> None:
        super().__init__()
        if target_block_count < 1:
            raise ValueError("target_block_count must be at least one.")
        if predictor_embed_dim % heads or predictor_embed_dim % 4:
            raise ValueError("Predictor dimensions must be divisible by heads and four.")
        self.target_block_count = target_block_count
        self.target_scale_range = (0.15, 0.20)
        self.target_aspect_ratio_range = (0.75, 1.5)
        self.context_scale_range = (0.85, 1.0)
        self.min_context_tokens = 10
        self.encoder_depth = depth
        self.encoder_heads = heads
        self.encoder_embed_dim = embed_dim
        self.context_encoder = IJEPAEncoder(embed_dim, depth, heads)
        self.target_encoder = deepcopy(self.context_encoder)
        for parameter in self.target_encoder.parameters():
            parameter.requires_grad_(False)

        self.predictor_embed_dim = predictor_embed_dim
        self.predictor_depth = predictor_depth
        self.predictor_embed = nn.Linear(embed_dim, predictor_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_embed_dim))
        self.register_buffer(
            "predictor_position_embedding",
            _sincos_position_embedding(IJEPAEncoder.grid_size, predictor_embed_dim),
            persistent=True,
        )
        self.predictor = nn.ModuleList(
            IJEPAEncoderBlock(predictor_embed_dim, heads)
            for _ in range(predictor_depth)
        )
        self.predictor_norm = nn.LayerNorm(predictor_embed_dim, eps=1e-6)
        self.predictor_projection = nn.Linear(predictor_embed_dim, embed_dim)
        for module in (self.predictor_embed, self.predictor_projection):
            nn.init.trunc_normal_(module.weight, std=0.02)
            nn.init.zeros_(module.bias)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        for index, block in enumerate(self.predictor, start=1):
            scale = math.sqrt(2 * index)
            block.attention.out_proj.weight.data.div_(scale)
            block.mlp[-1].weight.data.div_(scale)

    @staticmethod
    def _sample_block_size(
        grid_size: int,
        scale_range: tuple[float, float],
        aspect_ratio_range: tuple[float, float],
    ) -> tuple[int, int]:
        scale = random.uniform(*scale_range)
        aspect_ratio = random.uniform(*aspect_ratio_range)
        patch_count = int(grid_size * grid_size * scale)
        height = round(math.sqrt(patch_count * aspect_ratio))
        width = round(math.sqrt(patch_count / aspect_ratio))
        while height >= grid_size:
            height -= 1
        while width >= grid_size:
            width -= 1
        return max(1, height), max(1, width)

    def _sample_masks(
        self, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        grid_size = self.context_encoder.grid_size
        target_height, target_width = self._sample_block_size(
            grid_size, self.target_scale_range, self.target_aspect_ratio_range
        )
        context_height, context_width = self._sample_block_size(
            grid_size, self.context_scale_range, (1.0, 1.0)
        )
        context_masks: list[list[int]] = []
        target_masks: list[list[list[int]]] = []
        for _ in range(batch_size):
            targets_for_image: list[list[int]] = []
            target_union: set[int] = set()
            for _ in range(self.target_block_count):
                top = random.randrange(grid_size - target_height)
                left = random.randrange(grid_size - target_width)
                target = [
                    row * grid_size + column
                    for row in range(top, top + target_height)
                    for column in range(left, left + target_width)
                ]
                targets_for_image.append(target)
                target_union.update(target)

            visible_context: list[int] = []
            for _ in range(20):
                top = random.randrange(grid_size - context_height)
                left = random.randrange(grid_size - context_width)
                visible_context = [
                    row * grid_size + column
                    for row in range(top, top + context_height)
                    for column in range(left, left + context_width)
                    if row * grid_size + column not in target_union
                ]
                if len(visible_context) >= self.min_context_tokens:
                    break
            if len(visible_context) < self.min_context_tokens:
                raise ValueError("Could not sample a valid non-overlapping I-JEPA context block.")
            context_masks.append(visible_context)
            target_masks.append(targets_for_image)

        context_keep = min(map(len, context_masks))
        target_keep = min(len(mask) for image_masks in target_masks for mask in image_masks)
        context_indices = torch.tensor(
            [mask[:context_keep] for mask in context_masks], dtype=torch.long, device=device
        )
        target_indices = torch.tensor(
            [
                [mask[:target_keep] for mask in image_masks]
                for image_masks in target_masks
            ],
            dtype=torch.long,
            device=device,
        )
        return context_indices, target_indices

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        context_indices, target_indices = self._sample_masks(images.shape[0], images.device)
        context_tokens = self.context_encoder.forward_tokens(images, context_indices)
        with torch.no_grad():
            target_tokens = self.target_encoder.forward_tokens(images)
            target_tokens = F.layer_norm(target_tokens, (target_tokens.shape[-1],))

        context_positions = self.predictor_position_embedding[0][context_indices]
        context = self.predictor_embed(context_tokens) + context_positions
        batch_size, block_count, target_count = target_indices.shape
        context = context[:, None].expand(-1, block_count, -1, -1).reshape(
            batch_size * block_count, context.shape[1], self.predictor_embed_dim
        )
        context_positions_for_targets = self.predictor_position_embedding[0][target_indices]
        target_queries = (self.mask_token + context_positions_for_targets).reshape(
            batch_size * block_count, target_count, self.predictor_embed_dim
        )
        predictor_tokens = torch.cat((context, target_queries), dim=1)
        for block in self.predictor:
            predictor_tokens = block(predictor_tokens)
        predictions = self.predictor_projection(
            self.predictor_norm(predictor_tokens[:, -target_count:])
        )

        batch_indices = torch.arange(images.shape[0], device=images.device)
        batch_indices = batch_indices[:, None, None].expand_as(target_indices)
        targets = target_tokens[batch_indices, target_indices].reshape_as(predictions)
        return F.smooth_l1_loss(predictions, targets)

    @torch.no_grad()
    def update_target_encoder(self, momentum: float) -> None:
        if not 0 <= momentum <= 1:
            raise ValueError("EMA momentum must be between zero and one.")
        for target, context in zip(
            self.target_encoder.parameters(), self.context_encoder.parameters(), strict=True
        ):
            target.mul_(momentum).add_(context, alpha=1 - momentum)


class BinaryClassifier(nn.Module):
    def __init__(
        self,
        encoder: ResNet18 | IJEPAEncoder | None = None,
        hospital_direction: torch.Tensor | None = None,
        hospital_direction_scale: float = -1.0,
    ) -> None:
        super().__init__()
        self.encoder = encoder or ResNet18()
        self.hospital_direction_scale = hospital_direction_scale
        if hospital_direction is not None:
            if hospital_direction.shape != (self.encoder.output_dim,):
                raise ValueError(
                    f"Expected a hospital direction with shape ({self.encoder.output_dim},), "
                    f"got {tuple(hospital_direction.shape)}."
                )
            hospital_direction = F.normalize(hospital_direction.detach(), dim=0)
        self.register_buffer("hospital_direction", hospital_direction)
        self.head = nn.Linear(self.encoder.output_dim, 1)

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        features = self.encoder(images)
        if self.hospital_direction is not None:
            features = features + self.hospital_direction_scale * (
                features @ self.hospital_direction[:, None]
            ) * (
                self.hospital_direction[None, :]
            )
        return features

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(images)).squeeze(1)


def load_binary_classifier_checkpoint(checkpoint: Mapping[str, Any]) -> BinaryClassifier:
    state = checkpoint["state_dict"]
    direction_scale = checkpoint.get("hospital_direction_scale")
    variant = checkpoint.get("variant")
    encoder = (
        IJEPAEncoder()
        if variant in ("ijepa", "vit-baseline")
        or (isinstance(variant, str) and variant.startswith("ijepa-"))
        else None
    )
    model = BinaryClassifier(
        encoder=encoder,
        hospital_direction=state.get("hospital_direction"),
        hospital_direction_scale=(
            direction_scale if direction_scale is not None else -1.0
        ),
    )
    model.load_state_dict(state, strict=True)
    return model
