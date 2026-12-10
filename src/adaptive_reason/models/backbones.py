"""Neural network backbones and ensemble wrappers for ADAPTIVE-REASON.

Provides unified feature extraction (`extract_features`), normalization-parameter
inspection (`get_norm_parameters` for TTA/Tent), FLOP estimation, and optional
Deep Ensemble wrapping for epistemic uncertainty quantification.
"""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn

from adaptive_reason.utils.config import ModelConfig


class BaseContinualModel(nn.Module):
    """Common interface for continual learning backbones."""

    feature_dim: int
    num_classes: int

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor, task_id: int | None = None) -> torch.Tensor:
        raise NotImplementedError

    def get_norm_parameters(self) -> list[nn.Parameter]:
        """Return trainable affine parameters of normalization layers (for Tent/EATA)."""
        params: list[nn.Parameter] = []
        for module in self.modules():
            if isinstance(
                module,
                (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm),
            ):
                if module.weight is not None and module.weight.requires_grad:
                    params.append(module.weight)
                if module.bias is not None and module.bias.requires_grad:
                    params.append(module.bias)
        return params

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def parameter_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())

    def estimate_forward_flops(self, batch_size: int) -> float:
        """Analytic estimate of forward-pass floating-point operations (2 * MACs)."""
        total_macs = 0.0
        for module in self.modules():
            if isinstance(module, nn.Linear):
                total_macs += float(module.in_features * module.out_features)
            elif isinstance(module, nn.Conv2d):
                # Approximate spatial output area conservatively if not cached.
                k = module.kernel_size[0] * module.kernel_size[1]
                total_macs += float(module.in_channels * module.out_channels * k * 64)
        return 2.0 * total_macs * float(batch_size)


class ContinualMLP(BaseContinualModel):
    """Configurable MLP supporting BatchNorm/LayerNorm and MC-Dropout uncertainty."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        num_classes: int,
        dropout: float = 0.1,
        norm_type: str = "batch",
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes

        layers: list[nn.Module] = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            if norm_type == "batch":
                layers.append(nn.BatchNorm1d(h_dim))
            elif norm_type == "layer":
                layers.append(nn.LayerNorm(h_dim))
            layers.append(nn.ReLU(inplace=False))
            if dropout > 0.0:
                layers.append(nn.Dropout(p=dropout))
            prev_dim = h_dim

        self.encoder = nn.Sequential(*layers)
        self.feature_dim = prev_dim
        self.classifier = nn.Linear(prev_dim, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim > 2:
            x = x.reshape(x.shape[0], -1)
        return self.encoder(x)

    def forward(self, x: torch.Tensor, task_id: int | None = None) -> torch.Tensor:
        feats = self.extract_features(x)
        return self.classifier(feats)


def _make_norm2d(channels: int, norm_type: str) -> nn.Module:
    if norm_type == "batch":
        return nn.BatchNorm2d(channels)
    if norm_type == "group":
        groups = min(8, channels)
        while channels % groups != 0 and groups > 1:
            groups -= 1
        return nn.GroupNorm(groups, channels)
    return nn.Identity()


class ContinualCNN(BaseContinualModel):
    """Compact CNN backbone for MNIST/CIFAR-scale continual learning benchmarks."""

    def __init__(
        self,
        input_channels: int = 1,
        num_classes: int = 10,
        dropout: float = 0.1,
        norm_type: str = "batch",
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            _make_norm2d(32, norm_type),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            _make_norm2d(64, norm_type),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(64 * 4, 128),
            nn.ReLU(inplace=False),
            nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity(),
        )
        self.feature_dim = 128
        self.classifier = nn.Linear(128, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor, task_id: int | None = None) -> torch.Tensor:
        return self.classifier(self.extract_features(x))


class _BasicResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, norm_type: str = "batch") -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = _make_norm2d(out_ch, norm_type)
        self.relu = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = _make_norm2d(out_ch, norm_type)

        if stride != 1 or in_ch != out_ch:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                _make_norm2d(out_ch, norm_type),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class ResNet18Backbone(BaseContinualModel):
    """CIFAR/DomainNet-ready ResNet-18 supporting BatchNorm or GroupNorm (SAR-compatible)."""

    def __init__(
        self,
        input_channels: int = 3,
        num_classes: int = 100,
        dropout: float = 0.0,
        norm_type: str = "batch",
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, stride=1, padding=1, bias=False),
            _make_norm2d(64, norm_type),
            nn.ReLU(inplace=False),
        )
        self.layer1 = self._make_layer(64, 64, stride=1, norm_type=norm_type)
        self.layer2 = self._make_layer(64, 128, stride=2, norm_type=norm_type)
        self.layer3 = self._make_layer(128, 256, stride=2, norm_type=norm_type)
        self.layer4 = self._make_layer(256, 512, stride=2, norm_type=norm_type)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.drop = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.feature_dim = 512
        self.classifier = nn.Linear(512, num_classes)

    @staticmethod
    def _make_layer(in_ch: int, out_ch: int, stride: int, norm_type: str) -> nn.Sequential:
        return nn.Sequential(
            _BasicResBlock(in_ch, out_ch, stride=stride, norm_type=norm_type),
            _BasicResBlock(out_ch, out_ch, stride=1, norm_type=norm_type),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        h = self.pool(h).flatten(1)
        return self.drop(h)

    def forward(self, x: torch.Tensor, task_id: int | None = None) -> torch.Tensor:
        return self.classifier(self.extract_features(x))


class DeepEnsembleModel(BaseContinualModel):
    """Deep Ensemble wrapper maintaining M independently initialized backbones."""

    def __init__(self, members: Iterable[BaseContinualModel]) -> None:
        super().__init__()
        member_list = list(members)
        if not member_list:
            raise ValueError("DeepEnsembleModel requires at least one member.")
        self.members = nn.ModuleList(member_list)
        self.feature_dim = member_list[0].feature_dim
        self.num_classes = member_list[0].num_classes

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        feats = [m.extract_features(x) for m in self.members]
        return torch.stack(feats, dim=0).mean(dim=0)

    def member_logits(self, x: torch.Tensor, task_id: int | None = None) -> torch.Tensor:
        """Return stacked logits of shape [M, B, C]."""
        return torch.stack([m(x, task_id=task_id) for m in self.members], dim=0)

    def forward(self, x: torch.Tensor, task_id: int | None = None) -> torch.Tensor:
        # Mean logits across ensemble members for standard cross-entropy updates.
        return self.member_logits(x, task_id=task_id).mean(dim=0)


def build_model(config: ModelConfig, device: torch.device) -> BaseContinualModel:
    """Factory function constructing a single backbone or Deep Ensemble."""

    def _build_single() -> BaseContinualModel:
        if config.architecture == "mlp":
            return ContinualMLP(
                input_dim=config.input_dim,
                hidden_dims=list(config.hidden_dims),
                num_classes=config.num_classes,
                dropout=config.dropout,
                norm_type=config.norm_type,
            )
        if config.architecture == "cnn":
            return ContinualCNN(
                input_channels=config.input_channels,
                num_classes=config.num_classes,
                dropout=config.dropout,
                norm_type=config.norm_type,
            )
        if config.architecture == "resnet18":
            return ResNet18Backbone(
                input_channels=config.input_channels,
                num_classes=config.num_classes,
                dropout=config.dropout,
                norm_type=config.norm_type,
            )
        raise ValueError(f"Unsupported architecture: '{config.architecture}'.")

    if config.ensemble_size > 1:
        model: BaseContinualModel = DeepEnsembleModel(
            [_build_single() for _ in range(config.ensemble_size)]
        )
    else:
        model = _build_single()
    return model.to(device)
