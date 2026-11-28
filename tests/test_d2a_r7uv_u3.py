from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
import torch

from radardistill.evaluation.d2a_r7uv_u1 import target_cut_indices
from radardistill.students.d2a_r7uv import (
    UFFTDense,
    URawDense,
    fft_power_features,
    raw_iq_to_features,
)
from radardistill.training.d2a_r7uv import generate_u1_pair_batch, truth_only_dense_loss


def _complex_noise(seed: int, batch_size: int = 2) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    real = torch.randn(batch_size, 3, 130, 32, generator=generator)
    imag = torch.randn(batch_size, 3, 130, 32, generator=generator)
    return torch.complex(real, imag)


def test_single_tone_sign_wrap_fftshift_range_and_cut_indices():
    prf_hz = 1300.0
    n_pulses = 130
    pulse = torch.arange(n_pulses, dtype=torch.float64)
    expected = {150.0: 150.0, -220.0: -220.0, 660.0: -640.0}
    axes = np.fft.fftshift(np.fft.fftfreq(n_pulses, d=1.0 / prf_hz))

    for injected_hz, aliased_hz in expected.items():
        iq = torch.zeros(1, 3, n_pulses, 32, dtype=torch.complex128)
        iq[0, 1, :, 7] = torch.exp(1j * 2.0 * torch.pi * injected_hz * pulse / prf_hz)
        features = fft_power_features(iq)
        doppler_index, range_index = np.unravel_index(
            int(torch.argmax(features[0, 0]).item()), (n_pulses, 32)
        )
        expected_doppler = int(np.argmin(np.abs(axes - aliased_hz)))
        assert (doppler_index, range_index) == (expected_doppler, 7)

        mapped_range, mapped_doppler = target_cut_indices(
            np.asarray([7.4]),
            np.asarray([injected_hz]),
            np.arange(32, dtype=np.float64),
            axes,
            prf_hz=prf_hz,
        )
        assert mapped_range.tolist() == [7]
        assert mapped_doppler.tolist() == [expected_doppler]


def test_fft_dense_output_translates_circularly_with_frequency_shift():
    iq = _complex_noise(73, batch_size=1)
    shift_bins = 9
    pulse = torch.arange(130, dtype=torch.float32)
    modulation = torch.exp(2j * torch.pi * shift_bins * pulse / 130.0).to(torch.complex64)
    shifted_iq = iq * modulation.view(1, 1, 130, 1)
    model = UFFTDense().eval()

    original_features = fft_power_features(iq)
    shifted_features = fft_power_features(shifted_iq)
    with torch.no_grad():
        original_logits = model(iq)
        shifted_logits = model(shifted_iq)

    assert torch.allclose(shifted_features, torch.roll(original_features, shift_bins, dims=2), atol=2e-4, rtol=2e-5)
    assert torch.allclose(shifted_logits, torch.roll(original_logits, shift_bins, dims=1), atol=2e-4, rtol=2e-5)


def test_both_models_have_finite_nonzero_parameter_gradients():
    torch.manual_seed(17)
    iq_h0 = _complex_noise(18)
    iq_h1 = _complex_noise(19)
    target_doppler = torch.tensor([21, 86])
    target_range = torch.tensor([7, 24])
    models_and_inputs = [
        (URawDense(), raw_iq_to_features(iq_h0), raw_iq_to_features(iq_h1)),
        (UFFTDense(), iq_h0, iq_h1),
    ]

    for model, x_h0, x_h1 in models_and_inputs:
        model.zero_grad(set_to_none=True)
        losses = truth_only_dense_loss(
            model(x_h0), model(x_h1), target_doppler, target_range
        )
        assert torch.isfinite(losses["total"])
        losses["total"].backward()
        gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
        assert gradients and all(gradient is not None for gradient in gradients)
        assert all(torch.isfinite(gradient).all() for gradient in gradients)
        assert sum(float(gradient.abs().sum()) for gradient in gradients) > 0.0


def test_model_state_dict_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(23)
    iq = _complex_noise(29, batch_size=1)
    for model_type in (URawDense, UFFTDense):
        model = model_type().eval()
        features = raw_iq_to_features(iq) if model_type is URawDense else iq
        with torch.no_grad():
            expected = model(features)
        checkpoint = tmp_path / f"{model.model_id}.pt"
        torch.save({"state_dict": model.state_dict()}, checkpoint)
        restored = model_type().eval()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        restored.load_state_dict(state["state_dict"])
        with torch.no_grad():
            actual = restored(features)
        assert torch.equal(actual, expected)


def test_full_registered_u1_batch_replays_committed_truth_metadata():
    repo = Path(__file__).resolve().parents[1]
    manifest = json.loads((repo / "experiments/D2-A-R7-UV/U1/scene_manifest.json").read_text())
    source_config = yaml.safe_load((repo / "experiments/D2-A-E001/config.yaml").read_text())
    registered = manifest["splits"]["train"]["batches"][0]

    generated = generate_u1_pair_batch(source_config, registered)

    assert len(generated.scene_ids) == 32
    for field, observed in (
        ("target_range_cell", generated.target_range_cell),
        ("target_doppler_hz", generated.target_doppler_hz),
        ("target_radial_velocity_mps", generated.target_radial_velocity_mps),
    ):
        expected = np.asarray([row[field] for row in registered["h1_truth_records"]])
        assert np.array_equal(observed, expected)
