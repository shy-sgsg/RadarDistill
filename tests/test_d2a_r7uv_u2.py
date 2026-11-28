from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml

from radardistill.students.d2a_r7uv import (
    UFFTDense,
    URawDense,
    fft_power_features,
    raw_iq_to_features,
)
from radardistill.training.d2a_r7uv import (
    generate_u1_pair_batch,
    truth_only_dense_loss,
)


@pytest.mark.parametrize("batch_size", [1, 3])
def test_dense_students_return_native_shape_and_matched_parameter_counts(batch_size):
    torch.manual_seed(31)
    iq = torch.randn(batch_size, 3, 130, 32) + 1j * torch.randn(batch_size, 3, 130, 32)
    iq = iq.to(torch.complex64)
    raw_model = URawDense()
    fft_model = UFFTDense()
    raw_logits = raw_model(raw_iq_to_features(iq))
    fft_logits = fft_model(iq)

    assert raw_logits.shape == fft_logits.shape == (batch_size, 130, 32)
    assert torch.isfinite(raw_logits).all()
    assert torch.isfinite(fft_logits).all()
    raw_parameters = sum(parameter.numel() for parameter in raw_model.parameters())
    fft_parameters = sum(parameter.numel() for parameter in fft_model.parameters())
    assert raw_parameters == 36165
    assert fft_parameters == 37345
    assert abs(raw_parameters - fft_parameters) / max(raw_parameters, fft_parameters) < 0.04


def test_raw_iq_channel_order_is_real_then_imaginary_by_receive_channel():
    iq = torch.zeros(1, 3, 130, 32, dtype=torch.complex64)
    for channel in range(3):
        iq[:, channel].real.fill_(channel + 1)
        iq[:, channel].imag.fill_(channel + 4)

    features = raw_iq_to_features(iq)

    assert features.shape == (1, 6, 130, 32)
    assert features[0, :, 0, 0].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


def test_fixed_fft_features_match_r7t_power_and_ignore_common_phase():
    generator = torch.Generator().manual_seed(9)
    real = torch.randn(2, 3, 130, 32, generator=generator)
    imag = torch.randn(2, 3, 130, 32, generator=generator)
    iq = torch.complex(real, imag)
    phase = 0.73
    rotated = iq * torch.exp(torch.tensor(1j * phase, dtype=torch.complex64))

    features = fft_power_features(iq)
    rotated_features = fft_power_features(rotated)
    spectrum = np.fft.fftshift(np.fft.fft(iq.numpy(), axis=2), axes=2)
    expected = np.log1p(np.sum(np.abs(spectrum) ** 2, axis=1))

    assert features.shape == (2, 1, 130, 32)
    assert np.allclose(features[:, 0].numpy(), expected, rtol=2e-5, atol=2e-5)
    assert torch.allclose(features, rotated_features, rtol=2e-5, atol=2e-5)


def test_truth_only_dense_loss_has_registered_terms_and_gradient_directions():
    logits_h0 = torch.zeros(2, 3, 4, requires_grad=True)
    logits_h1 = torch.zeros(2, 3, 4, requires_grad=True)
    target_doppler = torch.tensor([1, 2])
    target_range = torch.tensor([3, 0])

    losses = truth_only_dense_loss(logits_h0, logits_h1, target_doppler, target_range)
    manual_h0 = F.binary_cross_entropy_with_logits(logits_h0, torch.zeros_like(logits_h0))
    positive = logits_h1[torch.arange(2), target_doppler, target_range]
    manual_positive = F.binary_cross_entropy_with_logits(positive, torch.ones_like(positive))
    background = logits_h1.clone()
    background[torch.arange(2), target_doppler, target_range] = 0.0
    background_mask = torch.ones_like(background, dtype=torch.bool)
    background_mask[torch.arange(2), target_doppler, target_range] = False
    manual_background = F.binary_cross_entropy_with_logits(
        logits_h1[background_mask], torch.zeros_like(logits_h1[background_mask])
    )

    assert torch.allclose(losses["h0_background"], manual_h0)
    assert torch.allclose(losses["h1_target_positive"], manual_positive)
    assert torch.allclose(losses["h1_background"], manual_background)
    assert torch.allclose(losses["total"], 0.5 * manual_h0 + 0.25 * manual_positive + 0.25 * manual_background)
    losses["total"].backward()
    assert torch.isfinite(logits_h0.grad).all() and torch.all(logits_h0.grad > 0)
    assert logits_h1.grad[0, 1, 3] < 0
    assert logits_h1.grad[1, 2, 0] < 0
    assert logits_h1.grad[0, 0, 0] > 0


def test_u1_pair_batch_replays_same_noise_and_truth():
    repo = Path(__file__).resolve().parents[1]
    source_config = yaml.safe_load((repo / "experiments/D2-A-E001/config.yaml").read_text())
    seed = 202611280000000
    plan = {
        "batch_seed": seed,
        "count": 2,
        "scene_ids": [f"d2a-scene-{seed}-{index}" for index in range(2)],
        "snr_db": [-10.0, 10.0],
    }

    first = generate_u1_pair_batch(source_config, plan)
    second = generate_u1_pair_batch(source_config, plan)

    assert first.iq_h0.shape == first.iq_h1.shape == (2, 3, 130, 32)
    assert first.scene_ids == second.scene_ids == plan["scene_ids"]
    assert np.array_equal(first.iq_h0, second.iq_h0)
    assert np.array_equal(first.iq_h1, second.iq_h1)
    assert np.array_equal(first.target_range_cell, second.target_range_cell)
    assert np.array_equal(first.target_doppler_hz, second.target_doppler_hz)
    assert np.all(np.isfinite(first.target_range_cell))
    assert np.all(np.isfinite(first.target_doppler_hz))
