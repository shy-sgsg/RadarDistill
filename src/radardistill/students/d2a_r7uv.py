"""Matched truth-only Dense CUT learners for D2-A-R7-U/V."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


N_CHANNELS = 3
N_PULSES = 130
N_RANGES = 32
WIDTH = 32


def _validate_complex_iq(iq: torch.Tensor) -> None:
    if not isinstance(iq, torch.Tensor) or iq.ndim != 4:
        raise ValueError("complex IQ must have shape [B,3,130,32]")
    if iq.shape[1:] != (N_CHANNELS, N_PULSES, N_RANGES) or not torch.is_complex(iq):
        raise ValueError("complex IQ must have shape [B,3,130,32]")
    if not torch.isfinite(iq.real).all() or not torch.isfinite(iq.imag).all():
        raise ValueError("complex IQ must be finite")


def raw_iq_to_features(iq: torch.Tensor) -> torch.Tensor:
    """Split complex IQ into [real ch0..2, imaginary ch0..2] float features."""
    _validate_complex_iq(iq)
    return torch.cat((iq.real, iq.imag), dim=1)


def fft_power_features(iq: torch.Tensor) -> torch.Tensor:
    """Return R7-T B1 native unnormalized noncoherent power as log1p features."""
    _validate_complex_iq(iq)
    spectrum = torch.fft.fftshift(torch.fft.fft(iq, dim=2), dim=2)
    power = spectrum.abs().square().sum(dim=1)
    return torch.log1p(power).unsqueeze(1)


class _TemporalResidualBlock(nn.Module):
    def __init__(self, width: int, dilation: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            width,
            width,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.gelu(features + self.conv(features))


class URawDense(nn.Module):
    """Raw-IQ TCN with per-range temporal processing and dense Doppler logits."""

    model_id = "U-RawDense"

    def __init__(self, width: int = WIDTH) -> None:
        super().__init__()
        if width != WIDTH:
            raise ValueError(f"U-RawDense width is frozen at {WIDTH}")
        self.width = width
        self.stem = nn.Conv1d(6, width, kernel_size=3, padding=1)
        self.temporal_blocks = nn.ModuleList(
            _TemporalResidualBlock(width, dilation)
            for dilation in (1, 2, 4, 8, 16, 32)
        )
        self.time_projection = nn.Linear(N_PULSES, N_PULSES, bias=False)
        self.head = nn.Conv1d(width, 1, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4 or features.shape[1:] != (6, N_PULSES, N_RANGES):
            raise ValueError("U-RawDense expects [B,6,130,32] real-valued input")
        if torch.is_complex(features) or not torch.is_floating_point(features):
            raise ValueError("U-RawDense input must be real floating-point features")
        if not torch.isfinite(features).all():
            raise ValueError("U-RawDense input must be finite")
        batch_size = features.shape[0]
        # Each range cell becomes an independent sequence; no range convolution occurs.
        sequences = features.permute(0, 3, 1, 2).reshape(batch_size * N_RANGES, 6, N_PULSES)
        sequences = F.gelu(self.stem(sequences))
        for block in self.temporal_blocks:
            sequences = block(sequences)
        # nn.Linear acts on the last (slow-time) axis and shares its matrix across features/ranges.
        sequences = self.time_projection(sequences)
        logits = self.head(sequences).reshape(batch_size, N_RANGES, N_PULSES)
        return logits.transpose(1, 2).contiguous()


class _DopplerRangeConv2d(nn.Module):
    """3x3 convolution with periodic Doppler and zero range boundary handling."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=0)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        features = F.pad(features, (1, 1, 0, 0), mode="constant", value=0.0)
        features = F.pad(features, (0, 0, 1, 1), mode="circular")
        return self.conv(features)


class _DenseResidualBlock2d(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.conv1 = _DopplerRangeConv2d(width, width)
        self.conv2 = _DopplerRangeConv2d(width, width)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        residual = F.gelu(self.conv1(features))
        residual = self.conv2(residual)
        return F.gelu(features + residual)


class UFFTDense(nn.Module):
    """Fixed R7-T FFT power front-end followed by a small dense CNN."""

    model_id = "U-FFTDense"

    def __init__(self, width: int = WIDTH) -> None:
        super().__init__()
        if width != WIDTH:
            raise ValueError(f"U-FFTDense width is frozen at {WIDTH}")
        self.width = width
        self.stem = _DopplerRangeConv2d(1, width)
        self.residual_blocks = nn.ModuleList(_DenseResidualBlock2d(width) for _ in range(2))
        self.head = nn.Conv2d(width, 1, kernel_size=1)

    def forward(self, iq: torch.Tensor) -> torch.Tensor:
        features = fft_power_features(iq)
        features = F.gelu(self.stem(features))
        for block in self.residual_blocks:
            features = block(features)
        return self.head(features)[:, 0]


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(int(parameter.numel()) for parameter in model.parameters() if parameter.requires_grad)
