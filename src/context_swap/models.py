from __future__ import annotations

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


class BinaryClassifier(nn.Module):
    def __init__(
        self,
        encoder: ResNet18 | None = None,
        hospital_direction: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder or ResNet18()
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
            features = features - (features @ self.hospital_direction[:, None]) * (
                self.hospital_direction[None, :]
            )
        return features

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(images)).squeeze(1)
