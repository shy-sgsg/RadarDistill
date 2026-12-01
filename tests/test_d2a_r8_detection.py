import numpy as np
import pytest
from pathlib import Path
import yaml
from sklearn.exceptions import ConvergenceWarning

from radardistill.evaluation.d2a_r8 import (
    build_r8_feature_maps,
    ca_cfar_alpha,
    ca_cfar_score_map,
    extract_patches,
    fit_patch_mlp,
    interferometric_phase_planes,
    mlp_parameter_count,
    threshold_from_calibration,
)
from radardistill.simulation.d2a_r8 import make_r8_signal_config


ROOT = Path(__file__).resolve().parents[1]


def test_r8_interferometric_phase_is_wrap_safe_and_encoded_as_sine_cosine():
    near_positive_pi = np.exp(1j * (np.pi - 0.01))
    near_negative_pi = np.exp(-1j * (np.pi - 0.01))
    x0 = np.ones((1, 2), dtype=np.complex128)
    x1 = np.asarray([[np.conj(near_positive_pi), np.conj(near_negative_pi)]])

    phase_planes = interferometric_phase_planes(x0, x1)

    assert phase_planes.shape == (2, 1, 2)
    assert np.linalg.norm(phase_planes[:, 0, 0] - phase_planes[:, 0, 1]) < 0.03


def test_r8_patch_extractor_keeps_doppler_periodic_and_clips_physical_range_edges():
    features = np.zeros((4, 4, 3), dtype=np.float32)
    features[0] = np.arange(12, dtype=np.float32).reshape(4, 3)

    patch = extract_patches(features, np.asarray([0]), np.asarray([0]))

    assert patch.shape == (1, 36)
    # Top-left local sample wraps to the last Doppler bin but clips range at 0.
    assert patch[0, 0] == features[0, 3, 0]


def test_r8_ca_cfar_tracks_clipped_reference_count_and_analytic_alpha():
    score, reference_count = ca_cfar_score_map(np.ones((130, 32), dtype=np.float64))

    assert score.shape == (130, 32)
    assert reference_count[65, 16] == 68
    assert reference_count[65, 0] == 38
    assert ca_cfar_alpha(68, 0.01) > ca_cfar_alpha(68, 0.05)
    assert ca_cfar_alpha(reference_count[65, 0], 0.01) > 0.0


def test_r8_calibration_quantile_is_conservative_for_strict_greater_than():
    values = np.arange(1000, dtype=np.float64)

    threshold = threshold_from_calibration(values, 0.01)

    assert threshold == 990.0
    assert np.mean(values > threshold) <= 0.01


def test_r8_all_learned_representations_have_same_609_parameter_budget():
    assert mlp_parameter_count(input_features=36, hidden_units=16) == 609


def test_r8_feature_maps_have_common_four_plane_shape():
    source = yaml.safe_load((ROOT / "experiments/D2-A-E001/config.yaml").read_text())
    signal_config = make_r8_signal_config(source)
    iq = np.ones((2, 130, 32), dtype=np.complex64)

    maps = build_r8_feature_maps(iq, signal_config)

    assert set(maps) == {
        "learn_dpca_power",
        "learn_dpca_phase",
        "learn_mag_phase",
        "learn_raw_complex",
    }
    assert all(value.shape == (4, 130, 32) and np.isfinite(value).all() for value in maps.values())


def test_r8_fitted_patch_mlp_scores_inputs_and_has_frozen_parameter_count():
    rng = np.random.default_rng(8)
    samples = rng.normal(size=(64, 36)).astype(np.float32)
    labels = np.asarray([0, 1] * 32, dtype=np.int64)
    with pytest.warns(ConvergenceWarning):
        model = fit_patch_mlp(samples, labels, seed=8, hidden_units=16, epochs=2, batch_size=16)

    scores = model.score_patches(samples[:5])

    assert model.parameter_count == 609
    assert scores.shape == (5,)
    assert np.isfinite(scores).all()

