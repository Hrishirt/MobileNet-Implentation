from __future__ import annotations

import torch.nn as nn


class StandardConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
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


class StandardConvNet(nn.Module):
    """
    Reference model that mirrors MobileNet stage widths/strides but
    replaces depthwise separable blocks with standard 3x3 convolutions.
    """

    def __init__(self, num_classes: int = 10, alpha: float = 1.0) -> None:
        super().__init__()
        c = lambda x: max(1, int(x * alpha))

        blocks_cfg = [
            (c(32), 1),
            (c(64), 1),
            (c(128), 2),
            (c(128), 1),
            (c(256), 2),
            (c(256), 1),
            (c(512), 2),
            (c(512), 1),
            (c(512), 1),
            (c(512), 1),
            (c(512), 1),
            (c(512), 1),
            (c(1024), 2),
            (c(1024), 1),
        ]

        layers = []
        in_channels = 3
        for out_channels, stride in blocks_cfg:
            layers.append(StandardConvBlock(in_channels, out_channels, stride))
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(in_channels, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)
