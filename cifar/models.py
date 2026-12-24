"""Models for 32x32 images: a CIFAR-style ResNet-18 with configurable initialization."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from trainkit.config import ModelConfig


class BasicBlock(nn.Module):
    """Two 3x3 convolutions with a skip connection: out = relu(F(x) + shortcut(x))."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # When the shape changes (new stage), a 1x1 convolution matches the skip connection to it.
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet(nn.Module):
    """ResNet for 32x32 inputs: a 3x3 stem with no max-pooling, then 4 stages of residual blocks."""

    def __init__(self, blocks_per_stage: tuple[int, ...], num_classes: int = 10, width: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        stages = []
        in_channels = width
        for i, n_blocks in enumerate(blocks_per_stage):
            out_channels = width * 2**i
            stride = 1 if i == 0 else 2  # each new stage halves the image size
            for j in range(n_blocks):
                stages.append(BasicBlock(in_channels, out_channels, stride if j == 0 else 1))
                in_channels = out_channels
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(in_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stages(self.stem(x))
        return self.head(torch.flatten(self.pool(x), 1))


def resnet18(num_classes: int = 10, width: int = 64) -> ResNet:
    return ResNet((2, 2, 2, 2), num_classes=num_classes, width=width)


INIT_SCHEMES = ("kaiming", "xavier", "pytorch")


@torch.no_grad()
def init_weights(model: ResNet, scheme: str = "kaiming", zero_init_residual: bool = False) -> None:
    """Re-initialize the weights of a ResNet.

    kaiming: scaled for ReLU, so activations keep roughly the same size through the layers.
    xavier:  derived for tanh/linear layers; slightly too small for ReLU networks.
    pytorch: keep PyTorch's default initialization (a baseline to compare against).

    For kaiming and xavier, the classifier head starts near zero, so every class gets
    about the same score and the loss at step 0 is close to ln(num_classes).

    zero_init_residual sets the last BatchNorm scale in every block to zero, so each
    block starts as the identity and the network starts out effectively shallow.
    """
    if scheme not in INIT_SCHEMES:
        raise ValueError(f"init must be one of {INIT_SCHEMES}, got {scheme!r}")

    if scheme != "pytorch":
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                if scheme == "kaiming":
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                else:
                    nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(model.head.weight, std=0.01)
        nn.init.zeros_(model.head.bias)

    if zero_init_residual:
        for m in model.modules():
            if isinstance(m, BasicBlock):
                nn.init.zeros_(m.bn2.weight)


def build_model(cfg: ModelConfig) -> nn.Module:
    if cfg.name == "resnet18":
        model = resnet18(cfg.num_classes, cfg.width)
    else:
        raise ValueError(f"unknown model {cfg.name!r}")
    init_weights(model, cfg.init, cfg.zero_init_residual)
    return model
