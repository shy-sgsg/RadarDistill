"""Matched dense readouts for the D2-A-R7-UV V-A study."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


N_DOPPLER = 130
N_RANGE = 32
WIDTH = 32
MODEL_IDS = {"V-FFT-Dense", "V-DPCA-Dense"}


class _PeriodicDopplerRangeConv(nn.Module):
    """3x3 convolution with periodic Doppler and zero-padded range axes."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=0)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        features = F.pad(features, (1, 1, 0, 0), mode="constant", value=0.0)
        features = F.pad(features, (0, 0, 1, 1), mode="circular")
        return self.conv(features)


class _ResidualBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.conv1 = _PeriodicDopplerRangeConv(width, width)
        self.conv2 = _PeriodicDopplerRangeConv(width, width)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        residual = F.gelu(self.conv1(features))
        residual = self.conv2(residual)
        return F.gelu(features + residual)


class VFeatureDense(nn.Module):
    """Width-32 dense reader for a frozen one-channel physical feature map.

    The input is `[B, 1, 130, 32]` in `[Doppler, range]` order. The same
    architecture and trainable parameter count are used for the FFT and DPCA
    feature maps; the model contains no trainable physical frontend.
    """

    def __init__(self, model_id: str) -> None:
        super().__init__()
        if model_id not in MODEL_IDS:
            raise ValueError(f"model_id must be one of {sorted(MODEL_IDS)}")
        self.model_id = model_id
        self.width = WIDTH
        self.stem = _PeriodicDopplerRangeConv(1, WIDTH)
        self.residual_blocks = nn.ModuleList(_ResidualBlock(WIDTH) for _ in range(2))
        self.head = nn.Conv2d(WIDTH, 1, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if (
            not isinstance(features, torch.Tensor)
            or features.ndim != 4
            or features.shape[1:] != (1, N_DOPPLER, N_RANGE)
        ):
            raise ValueError("VFeatureDense expects [B,1,130,32] feature maps")
        if torch.is_complex(features) or not torch.is_floating_point(features):
            raise ValueError("VFeatureDense input must be real floating-point")
        if not torch.isfinite(features).all():
            raise ValueError("VFeatureDense input must be finite")
        values = F.gelu(self.stem(features))
        for block in self.residual_blocks:
            values = block(values)
        return self.head(values)[:, 0]


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(int(parameter.numel()) for parameter in model.parameters() if parameter.requires_grad)
