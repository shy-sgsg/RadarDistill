import numpy as np

from radardistill.d2a_baselines import run_b1
from radardistill.d2a_dense_detection import physical_grid, run_ca_cfar_dense, run_fft_dense


def _config():
    return {
        "radar": {"prf_hz": 1300.0, "pulse_count": 130, "channel_count": 3, "range_bin_count": 32},
        "waveform": {"range_cell_m": 2.99792458},
        "range_grid": {"axis_start_m": 73149.4, "count": 32},
        "dense_detector": {
            "ca_cfar": {
                "guard_half_width_range": 1,
                "guard_half_width_doppler": 1,
                "training_half_width_range": 4,
                "training_half_width_doppler": 8,
            }
        },
    }


def _iq_with_power_map(power):
    power = np.asarray(power, dtype=np.float64)
    spectrum = np.zeros((3, 130, 32), dtype=np.complex128)
    spectrum[0] = np.sqrt(power)
    return np.fft.ifft(np.fft.ifftshift(spectrum, axes=1), axis=1)


def test_physical_grid_has_native_axes_and_detector_specific_masks():
    grid = physical_grid(_config())

    assert grid.range_axis.shape == (32,)
    assert grid.range_axis_cell.shape == (32,)
    assert grid.doppler_axis_hz.shape == (130,)
    assert grid.range_axis_cell[0] == 0.0
    assert grid.range_axis[0] == 73149.4
    np.testing.assert_allclose(grid.range_axis[1] - grid.range_axis[0], 2.99792458)
    assert grid.doppler_axis_hz[0] == -650.0
    assert grid.doppler_axis_hz[65] == 0.0
    assert grid.doppler_axis_hz[-1] == 640.0
    assert grid.fft_valid_cut_mask.shape == (130, 32)
    assert int(grid.fft_valid_cut_mask.sum()) == 4160
    assert int(grid.ca_cfar_valid_cut_mask.sum()) == 3120
    assert np.all(grid.ca_cfar_valid_cut_mask[:, 4:28])
    assert not np.any(grid.ca_cfar_valid_cut_mask[:, :4])
    assert not np.any(grid.ca_cfar_valid_cut_mask[:, 28:])


def test_fft_dense_score_matches_existing_b1_and_uses_all_native_cuts():
    rng = np.random.default_rng(101)
    iq = rng.normal(size=(3, 130, 32)) + 1j * rng.normal(size=(3, 130, 32))

    result = run_fft_dense(iq, _config())

    np.testing.assert_allclose(result.score_map, run_b1(iq, 1300.0).rd_power, rtol=1e-13, atol=1e-12)
    assert result.score_map.shape == (130, 32)
    assert int(result.valid_cut_mask.sum()) == 4160
    assert result.metadata["fft_size"] == 130
    assert result.metadata["zero_padding"] is False
    assert result.score_definition == "B1 sum of per-channel slow-time FFT powers"


def test_threshold_exceedance_candidates_and_cpi_decision_are_distinct():
    power = np.zeros((130, 32), dtype=np.float64)
    power[10, 10] = 10.0
    power[10, 11] = 8.0
    power[0, 20] = 9.0
    power[129, 20] = 7.0  # Doppler neighbors wrap across the PRF boundary.

    result = run_fft_dense(_iq_with_power_map(power), _config(), threshold=5.0)

    assert int(result.binary_detection_map.sum()) == 4
    assert result.cpi_detection is True
    assert [(c.doppler_index, c.range_index) for c in result.candidate_list] == [(10, 10), (0, 20)]
    assert all(candidate.local_peak_passed for candidate in result.candidate_list)

    no_detection = run_fft_dense(_iq_with_power_map(power), _config(), threshold=10.0)
    assert not np.any(no_detection.binary_detection_map)
    assert no_detection.candidate_list == ()
    assert no_detection.cpi_detection is False


def test_ca_cfar_uses_144_reference_cells_wraps_doppler_and_masks_range_edges():
    power = np.ones((130, 32), dtype=np.float64)
    power[129, 20] = 100.0

    result = run_ca_cfar_dense(_iq_with_power_map(power), _config())

    assert result.score_map.shape == (130, 32)
    assert int(result.valid_cut_mask.sum()) == 3120
    assert result.metadata["training_cell_count"] == 144
    assert result.metadata["doppler_boundary"] == "periodic"
    assert not np.any(result.valid_cut_mask[:, :4])
    assert not np.any(result.valid_cut_mask[:, 28:])
    assert np.isclose(result.score_map[0, 20], 1.0, rtol=1e-12, atol=1e-12)  # k=129 is in the wrapped guard region.
    assert result.score_map[3, 20] < 1.0  # k=129 contributes outside the guard.
    assert np.all(result.score_map[~result.valid_cut_mask] == 0.0)


def test_zero_iq_is_finite_and_produces_no_exceedance_or_candidate():
    iq = np.zeros((3, 130, 32), dtype=np.complex128)

    for detector in (run_fft_dense, run_ca_cfar_dense):
        result = detector(iq, _config(), threshold=0.0)
        assert np.isfinite(result.score_map).all()
        assert not np.any(result.binary_detection_map)
        assert result.candidate_list == ()
        assert result.cpi_detection is False


def test_public_phase_and_amplitude_scaling_follow_score_definitions():
    rng = np.random.default_rng(303)
    iq = rng.normal(size=(3, 130, 32)) + 1j * rng.normal(size=(3, 130, 32))
    scale = 3.0 * np.exp(0.73j)

    fft = run_fft_dense(iq, _config())
    fft_rotated = run_fft_dense(iq * np.exp(1.21j), _config())
    fft_scaled = run_fft_dense(iq * scale, _config())
    cfar = run_ca_cfar_dense(iq, _config())
    cfar_rotated = run_ca_cfar_dense(iq * np.exp(1.21j), _config())
    cfar_scaled = run_ca_cfar_dense(iq * scale, _config())

    np.testing.assert_allclose(fft_rotated.score_map, fft.score_map, rtol=1e-12, atol=1e-11)
    np.testing.assert_allclose(fft_scaled.score_map, 9.0 * fft.score_map, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(cfar_rotated.score_map, cfar.score_map, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(cfar_scaled.score_map, cfar.score_map, rtol=1e-10, atol=1e-10)


def test_ideal_tone_localizes_at_expected_physical_range_and_doppler():
    config = _config()
    grid = physical_grid(config)
    range_index = 9
    frequency_hz = 120.0
    pulse = np.arange(130, dtype=np.float64)
    gains = np.asarray([1.0, 0.4j, -0.25 + 0.1j])
    iq = np.zeros((3, 130, 32), dtype=np.complex128)
    iq[:, :, range_index] = gains[:, None] * np.exp(2j * np.pi * frequency_hz * pulse / 1300.0)[None, :]

    result = run_fft_dense(iq, config)
    doppler_index, range_bin = np.unravel_index(np.argmax(result.score_map), result.score_map.shape)

    assert range_bin == range_index
    assert grid.doppler_axis_hz[doppler_index] == frequency_hz
    assert result.range_axis[range_bin] == 73149.4 + range_index * 2.99792458
