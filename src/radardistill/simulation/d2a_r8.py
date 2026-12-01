"""Controlled two-channel GMTI scenes for the D2-A-R8 input study."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np

from radardistill.simulation.d2a import synthesize_scatterer_echoes


@dataclass(frozen=True)
class R8Scene:
    """Matched two-channel H0/H1 range-compressed IQ and physical truth."""

    iq_h0: np.ndarray
    iq_h1: np.ndarray
    clutter_iq: np.ndarray
    noise_iq: np.ndarray
    target_signal_iq: np.ndarray
    truth_range_cell: float
    truth_doppler_hz: float
    truth_range_index: int
    truth_doppler_index: int
    requested_scnr_db: float
    realized_scnr_db: float
    base_scene_id: str
    clutter_id: str
    motion_error_fraction: float
    system_error_id: str
    system_error_gain_db: float
    system_error_phase_rad: float
    system_error_range_delay_cell: float
    target_range_half: str


def make_r8_signal_config(source_config: dict[str, Any]) -> dict[str, Any]:
    """Copy E001 signal geometry while selecting its first two receive centers."""
    result = deepcopy(source_config)
    result["radar"]["channel_count"] = 2
    result["channels"]["positions_xyz_m"] = result["channels"]["positions_xyz_m"][:2]
    result["range_grid"]["count"] = int(result["radar"]["range_bin_count"])
    if len(result["channels"]["positions_xyz_m"]) != 2:
        raise ValueError("R8 requires exactly two configured receive phase centers")
    return result


def _target_position(
    range_cell: float,
    azimuth_deg: float,
    source_config: dict[str, Any],
) -> tuple[np.ndarray, float]:
    platform = np.asarray(source_config["platform"]["initial_position_xyz_m"], dtype=np.float64)
    range_start = float(source_config["range_grid"]["axis_start_m"])
    range_cell_m = float(source_config["waveform"]["range_cell_m"])
    slant_range = range_start + range_cell * range_cell_m
    if slant_range <= abs(float(platform[2])):
        raise ValueError("target slant range must exceed platform altitude")
    horizontal_range = np.sqrt(slant_range**2 - platform[2] ** 2)
    azimuth = np.deg2rad(azimuth_deg)
    position = np.asarray(
        [
            platform[0] + horizontal_range * np.cos(azimuth),
            platform[1] + horizontal_range * np.sin(azimuth),
            0.0,
        ],
        dtype=np.float64,
    )
    return position, horizontal_range / slant_range


def _apply_receive_error(
    components: tuple[np.ndarray, ...],
    gain_db: float,
    phase_rad: float,
    delay_cells: float,
) -> tuple[np.ndarray, ...]:
    """Apply the same channel-1 gain, phase, and fractional range delay to all components."""
    gain = 10.0 ** (gain_db / 20.0) * np.exp(1j * phase_rad)
    outputs: list[np.ndarray] = []
    for component in components:
        values = np.asarray(component, dtype=np.complex128).copy()
        if values.ndim != 3 or values.shape[0] != 2:
            raise ValueError("R8 components must have shape (2, pulses, range)")
        if gain_db != 0.0 or phase_rad != 0.0 or delay_cells != 0.0:
            range_axis = np.arange(values.shape[-1], dtype=np.float64)
            for pulse in range(values.shape[1]):
                row = values[1, pulse]
                shifted = np.interp(
                    range_axis - delay_cells,
                    range_axis,
                    row.real,
                    left=0.0,
                    right=0.0,
                ) + 1j * np.interp(
                    range_axis - delay_cells,
                    range_axis,
                    row.imag,
                    left=0.0,
                    right=0.0,
                )
                values[1, pulse] = shifted * gain
        outputs.append(values.astype(np.complex64))
    return tuple(outputs)


def generate_r8_scene(
    seed: int,
    scnr_db: float,
    clutter_id: str,
    motion_error_rms: float,
    system_id: str,
    source_config: dict[str, Any],
    experiment_config: dict[str, Any],
) -> R8Scene:
    """Generate a deterministic, paired H0/H1 scene with controlled mismatches."""
    if clutter_id not in experiment_config["clutter"]["distributions"]:
        raise ValueError(f"unknown R8 clutter distribution: {clutter_id}")
    system_levels = experiment_config["system_error"]["levels"]
    if system_id not in system_levels:
        raise ValueError(f"unknown R8 system-error level: {system_id}")
    if motion_error_rms not in experiment_config["motion_error"]["relative_platform_speed_rms"]:
        raise ValueError("motion_error_rms must be one of the frozen R8 levels")
    if not np.isfinite(scnr_db):
        raise ValueError("scnr_db must be finite")

    seed_sequence = np.random.SeedSequence(int(seed))
    rng_clutter, rng_noise, rng_target, rng_error = [
        np.random.default_rng(child) for child in seed_sequence.spawn(4)
    ]
    signal_config = make_r8_signal_config(source_config)
    radar = signal_config["radar"]
    waveform = signal_config["waveform"]
    range_grid = signal_config["range_grid"]
    clutter_cfg = experiment_config["clutter"]
    count = int(clutter_cfg["scatterer_count"])
    pulse_count = int(radar["pulse_count"])
    range_count = int(radar["range_bin_count"])
    prf_hz = float(radar["prf_hz"])
    pulse_times = np.arange(pulse_count, dtype=np.float64) / prf_hz

    platform = np.asarray(signal_config["platform"]["initial_position_xyz_m"], dtype=np.float64)
    nominal_velocity = np.asarray(signal_config["platform"]["velocity_xyz_mps"], dtype=np.float64)
    motion_delta = float(rng_error.normal(0.0, motion_error_rms)) if motion_error_rms else 0.0
    actual_velocity = nominal_velocity * (1.0 + motion_delta)
    range_start = float(range_grid["axis_start_m"])
    range_cell_m = float(waveform["range_cell_m"])
    scatterer_range_cells = rng_clutter.uniform(0.0, float(range_count), size=count)
    scatterer_az_low, scatterer_az_high = signal_config["clutter"]["azimuth_interval_deg"]
    scatterer_azimuths = rng_clutter.uniform(scatterer_az_low, scatterer_az_high, size=count)
    slant_ranges = range_start + scatterer_range_cells * range_cell_m
    ground_ranges = np.sqrt(np.maximum(slant_ranges**2 - platform[2] ** 2, 0.0))
    azimuth_radians = np.deg2rad(scatterer_azimuths)
    positions = np.column_stack(
        (
            platform[0] + ground_ranges * np.cos(azimuth_radians),
            platform[1] + ground_ranges * np.sin(azimuth_radians),
            np.zeros(count),
        )
    )
    reflectivity = (
        rng_clutter.standard_normal(count) + 1j * rng_clutter.standard_normal(count)
    ) / np.sqrt(2.0)
    if clutter_id == "compound_gaussian":
        shape = float(clutter_cfg["distributions"][clutter_id]["gamma_shape"])
        texture = rng_clutter.gamma(shape=shape, scale=1.0 / shape, size=count)
        reflectivity *= np.sqrt(texture)
    elif clutter_id == "range_edge":
        edge = float(clutter_cfg["distributions"][clutter_id]["transition_cell"])
        excess_db = float(clutter_cfg["distributions"][clutter_id]["high_side_excess_db"])
        reflectivity *= np.where(scatterer_range_cells >= edge, 10.0 ** (excess_db / 20.0), 1.0)

    clutter_response = synthesize_scatterer_echoes(
        positions,
        reflectivity,
        pulse_times,
        signal_config,
        platform_position_xyz_m=platform,
        platform_velocity_xyz_mps=actual_velocity,
    )
    raw_clutter_power = float(np.mean(np.abs(clutter_response.iq.astype(np.complex128)) ** 2))
    if not np.isfinite(raw_clutter_power) or raw_clutter_power <= 0.0:
        raise RuntimeError("R8 clutter response has zero or invalid power")
    noise_power = 1.0
    requested_cnr = float(clutter_cfg["pre_error_cnr_db"])
    clutter_iq = clutter_response.iq * np.sqrt(noise_power * 10.0 ** (requested_cnr / 10.0) / raw_clutter_power)
    noise_iq = (
        rng_noise.standard_normal((2, pulse_count, range_count))
        + 1j * rng_noise.standard_normal((2, pulse_count, range_count))
    ) / np.sqrt(2.0)
    noise_iq = noise_iq.astype(np.complex64)

    target_cfg = experiment_config["target"]
    target_range = float(rng_target.uniform(*target_cfg["range_cell_interval"]))
    target_azimuth = float(rng_target.uniform(*target_cfg["azimuth_deg_interval"]))
    phase = float(rng_target.uniform(*target_cfg["phase_interval_rad"]))
    position, cos_elevation = _target_position(target_range, target_azimuth, signal_config)
    radial_unit = np.asarray(
        [np.cos(np.deg2rad(target_azimuth)), np.sin(np.deg2rad(target_azimuth)), 0.0],
        dtype=np.float64,
    )
    target_velocity = float(target_cfg["radial_velocity_mps"]) / cos_elevation * radial_unit
    target_response = synthesize_scatterer_echoes(
        position[None, :],
        np.asarray([np.exp(1j * phase)], dtype=np.complex128),
        pulse_times,
        signal_config,
        platform_position_xyz_m=platform,
        platform_velocity_xyz_mps=actual_velocity,
        scatterer_velocity_xyz_mps=target_velocity[None, :],
    )
    target_iq = target_response.iq

    system_cfg = system_levels[system_id]
    gain_db = float(rng_error.normal(0.0, float(system_cfg["gain_std_db"])))
    phase_rad = float(rng_error.normal(0.0, np.deg2rad(float(system_cfg["phase_std_deg"]))))
    delay_cells = float(rng_error.normal(0.0, float(system_cfg["range_delay_std_cell"])))
    clutter_iq, noise_iq, target_iq = _apply_receive_error(
        (clutter_iq, noise_iq, target_iq), gain_db, phase_rad, delay_cells
    )
    background_power = float(
        np.mean(np.abs(clutter_iq.astype(np.complex128)) ** 2)
        + np.mean(np.abs(noise_iq.astype(np.complex128)) ** 2)
    )
    target_power = float(np.mean(np.abs(target_iq.astype(np.complex128)) ** 2))
    target_scale = np.sqrt(background_power * 10.0 ** (float(scnr_db) / 10.0) / target_power)
    target_iq = np.asarray(target_iq * target_scale, dtype=np.complex64)
    realized_scnr = 10.0 * np.log10(
        np.mean(np.abs(target_iq.astype(np.complex128)) ** 2) / background_power
    )
    iq_h0 = np.asarray(clutter_iq + noise_iq, dtype=np.complex64)
    iq_h1 = np.asarray(iq_h0 + target_iq, dtype=np.complex64)

    truth_range_cell = float(np.mean(target_response.range_cell[:, :, 0]))
    mean_path = np.mean(target_response.path_length_m[:, :, 0], axis=0)
    wavelength = float(waveform["propagation_speed_mps"]) / float(waveform["carrier_hz"])
    instantaneous_doppler = -np.diff(mean_path) * prf_hz / wavelength
    raw_doppler = float(np.mean(instantaneous_doppler))
    truth_doppler_hz = float((raw_doppler + prf_hz / 2.0) % prf_hz - prf_hz / 2.0)
    doppler_axis = np.fft.fftshift(np.fft.fftfreq(pulse_count, d=1.0 / prf_hz))
    truth_doppler_index = int(np.argmin(np.abs(doppler_axis - truth_doppler_hz)))
    truth_range_index = int(np.clip(np.rint(truth_range_cell), 0, range_count - 1))
    scene_id = (
        f"r8-{int(seed)}-{clutter_id}-m{motion_error_rms:g}-s{system_id}-scnr{scnr_db:g}"
    )
    return R8Scene(
        iq_h0=iq_h0,
        iq_h1=iq_h1,
        clutter_iq=clutter_iq,
        noise_iq=noise_iq,
        target_signal_iq=target_iq,
        truth_range_cell=truth_range_cell,
        truth_doppler_hz=truth_doppler_hz,
        truth_range_index=truth_range_index,
        truth_doppler_index=truth_doppler_index,
        requested_scnr_db=float(scnr_db),
        realized_scnr_db=float(realized_scnr),
        base_scene_id=scene_id,
        clutter_id=clutter_id,
        motion_error_fraction=motion_delta,
        system_error_id=system_id,
        system_error_gain_db=gain_db,
        system_error_phase_rad=phase_rad,
        system_error_range_delay_cell=delay_cells,
        target_range_half="low" if truth_range_cell < float(range_count) / 2.0 else "high",
    )
