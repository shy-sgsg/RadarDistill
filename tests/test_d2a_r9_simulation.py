from pathlib import Path

import numpy as np
import yaml

from radardistill.simulation.d2a_r8 import generate_r8_scene
from radardistill.simulation.d2a_r9 import generate_r9_scene, rd_cut_component_powers


ROOT = Path(__file__).resolve().parents[1]


def _configs():
    experiment = yaml.safe_load((ROOT / "experiments/D2-A-R9/config.yaml").read_text())
    source = yaml.safe_load((ROOT / "experiments/D2-A-E001/config.yaml").read_text())
    return experiment, source


def test_rd_cut_component_powers_uses_truth_indices_and_both_channels():
    target = np.zeros((2, 4, 5), dtype=np.complex128)
    background = np.zeros_like(target)
    target[0, :, 2] = 1.0
    target[1, :, 2] = 2.0
    background[0, :, 2] = 0.1
    background[1, :, 2] = 0.5

    target_power, background_power = rd_cut_component_powers(
        target, background, doppler_index=2, range_index=2
    )

    assert target_power == 80.0
    assert np.isclose(background_power, 4.16)


def test_generate_r9_scene_realizes_every_requested_rd_cut_scnr():
    experiment, source = _configs()
    scenes = [
        generate_r9_scene(
            1234567,
            scnr,
            "homogeneous",
            0.0,
            "ideal",
            source,
            experiment,
        )
        for scnr in experiment["target"]["scnr_db"]
    ]

    assert len({scene.base_scene_id for scene in scenes}) == 6
    for requested, scene in zip(experiment["target"]["scnr_db"], scenes):
        assert scene.requested_scnr_db == requested
        assert abs(scene.realized_rd_cut_scnr_db - requested) <= 0.05
        assert abs(scene.realized_scnr_db - requested) <= 0.05
        assert scene.rd_cut_target_power > 0.0
        assert scene.rd_cut_background_power > 0.0
        assert np.isfinite(scene.realized_full_cpi_scnr_db)


def test_r9_h0_h1_share_background_and_target_component():
    experiment, source = _configs()
    seed = 1234568
    base = generate_r8_scene(
        seed, 0.0, "range_edge", 0.05, "severe", source, experiment
    )
    scene = generate_r9_scene(
        seed, 12.0, "range_edge", 0.05, "severe", source, experiment
    )

    np.testing.assert_array_equal(scene.iq_h0, base.iq_h0)
    np.testing.assert_allclose(
        scene.iq_h1 - scene.iq_h0,
        scene.target_signal_iq,
        rtol=2e-6,
        atol=2e-6,
    )
    assert scene.motion_error_fraction == base.motion_error_fraction
    assert scene.system_error_phase_rad == base.system_error_phase_rad
