from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Tuple

import torch
import torch.nn as nn


def _scaled_channels(channels: int, alpha: float) -> int:
    """Scale channels by width multiplier alpha."""
    return max(1, int(channels * alpha))


class ConvBNReLU6(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
        )


class DepthwiseSeparableConv(nn.Module):
    """Depthwise 3x3 conv followed by pointwise 1x1 conv."""

    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.depthwise = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.ReLU6(inplace=True),
        )
        self.pointwise = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


@dataclass(frozen=True)
class MobileNetV1Config:
    alpha: float = 1.0
    num_classes: int = 10
    base_resolution: int = 32
    rho: float = 1.0

    @property
    def input_resolution(self) -> int:
        return max(8, int(self.base_resolution * self.rho))


class MobileNetV1(nn.Module):
    """
    MobileNet V1 (Howard et al., 2017) with:
      - depthwise separable convolutions
      - BatchNorm + ReLU6 after every conv
      - width multiplier alpha
      - resolution multiplier rho (handled in data pipeline)
    """

    def __init__(self, config: MobileNetV1Config) -> None:
        super().__init__()
        self.config = config
        alpha = config.alpha

        first_stride = 1 if config.input_resolution <= 64 else 2
        in_channels = _scaled_channels(32, alpha)
        self.stem = ConvBNReLU6(3, in_channels, stride=first_stride)

        # (output_channels, stride)
        blocks_cfg: List[Tuple[int, int]] = [
            (64, 1),
            (128, 2),
            (128, 1),
            (256, 2),
            (256, 1),
            (512, 2),
            (512, 1),
            (512, 1),
            (512, 1),
            (512, 1),
            (512, 1),
            (1024, 2),
            (1024, 1),
        ]

        layers: List[nn.Module] = []
        for out_channels, stride in blocks_cfg:
            scaled_out = _scaled_channels(out_channels, alpha)
            layers.append(DepthwiseSeparableConv(in_channels, scaled_out, stride))
            in_channels = scaled_out
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(in_channels, config.num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def feature_shapes(
    model: nn.Module, input_shape: Iterable[int] = (1, 3, 32, 32)
) -> List[Tuple[str, Tuple[int, ...]]]:
    """Return module output shapes to aid report writing/debugging."""
    out: List[Tuple[str, Tuple[int, ...]]] = []
    hooks = []

    def _hook(name: str):
        def fn(_m: nn.Module, _inp: tuple[torch.Tensor], output: torch.Tensor) -> None:
            out.append((name, tuple(output.shape)))

        return fn

    for name, module in model.named_modules():
        if len(list(module.children())) == 0:
            hooks.append(module.register_forward_hook(_hook(name)))

    model.eval()
    with torch.no_grad():
        _ = model(torch.randn(*input_shape))
    for h in hooks:
        h.remove()
    return out
