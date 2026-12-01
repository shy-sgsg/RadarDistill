from pathlib import Path

import numpy as np
import yaml

from radardistill.d2a_baselines import dpca_difference
from radardistill.simulation.d2a import synthesize_scatterer_echoes
from radardistill.simulation.d2a_r8 import generate_r8_scene, make_r8_signal_config


ROOT = Path(__file__).resolve().parents[1]


def _configs():
    experiment = yaml.safe_load((ROOT / "experiments/D2-A-R8/config.yaml").read_text())
    source = yaml.safe_load((ROOT / "experiments/D2-A-E001/config.yaml").read_text())
    return experiment, source


def test_r8_scene_is_deterministic_paired_and_at_requested_scnr():
    experiment, source = _configs()
    first = generate_r8_scene(
        1234567, -10.0, "homogeneous", 0.0, "ideal", source, experiment
    )
    second = generate_r8_scene(
        1234567, -10.0, "homogeneous", 0.0, "ideal", source, experiment
    )

    assert first.iq_h0.shape == (2, 130, 32)
    assert np.array_equal(first.iq_h0, second.iq_h0)
    assert np.array_equal(first.iq_h1, second.iq_h1)
    np.testing.assert_allclose(first.iq_h1 - first.iq_h0, first.target_signal_iq, rtol=2e-6, atol=2e-6)
    assert abs(first.realized_scnr_db - (-10.0)) < 1e-5
    assert first.base_scene_id == second.base_scene_id


def test_r8_ideal_geometry_dpca_suppresses_static_clutter_by_at_least_10_db():
    experiment, source = _configs()
    signal = make_r8_signal_config(source)
    positions = np.asarray([[0.0, 73149.4, 0.0]])
    reflectivity = np.asarray([1.0 + 0.25j])
    pulse_times = np.arange(130, dtype=np.float64) / 1300.0
    clutter = synthesize_scatterer_echoes(
        positions,
        reflectivity,
        pulse_times,
        signal,
        platform_position_xyz_m=np.asarray(source["platform"]["initial_position_xyz_m"]),
        platform_velocity_xyz_mps=np.asarray(source["platform"]["velocity_xyz_mps"]),
    ).iq
    residual = dpca_difference(clutter, signal)
    ratio_db = 10.0 * np.log10(np.mean(np.abs(clutter[0]) ** 2) / np.mean(np.abs(residual) ** 2))

    assert ratio_db > 10.0


def test_r8_channel_errors_preserve_h0_h1_pairing_and_requested_scnr():
    experiment, source = _configs()
    scene = generate_r8_scene(
        1234568, -5.0, "compound_gaussian", 0.01, "mild", source, experiment
    )

    np.testing.assert_allclose(scene.iq_h1 - scene.iq_h0, scene.target_signal_iq, rtol=2e-6, atol=2e-6)
    assert abs(scene.realized_scnr_db - (-5.0)) < 1e-5
    assert scene.motion_error_fraction != 0.0
    assert scene.system_error_phase_rad != 0.0


def test_r8_clutter_models_differ_and_range_edge_preserves_power_step():
    experiment, source = _configs()
    homogeneous = generate_r8_scene(
        1234580, -10.0, "homogeneous", 0.0, "ideal", source, experiment
    )
    compound = generate_r8_scene(
        1234580, -10.0, "compound_gaussian", 0.0, "ideal", source, experiment
    )
    assert not np.array_equal(homogeneous.clutter_iq, compound.clutter_iq)

    range_edge_power = []
    for seed in range(1234600, 1234616):
        scene = generate_r8_scene(
            seed, -10.0, "range_edge", 0.0, "ideal", source, experiment
        )
        per_range_power = np.mean(np.abs(scene.clutter_iq) ** 2, axis=(0, 1))
        range_edge_power.append(per_range_power)
    values = np.asarray(range_edge_power)
    step_db = 10.0 * np.log10(values[:, 16:].mean() / values[:, :16].mean())

    assert step_db > 5.0
