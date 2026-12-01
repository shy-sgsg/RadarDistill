"""RD truth-CUT-SCNR controlled scenes for D2-A-R9."""

from __future__ import annotations

from dataclasses import fields, dataclass
from typing import Any

import numpy as np

from radardistill.simulation.d2a_r8 import R8Scene, generate_r8_scene


@dataclass(frozen=True)
class R9Scene(R8Scene):
    """R8 paired physical scene with explicit two-channel RD CUT SCNR."""

    realized_rd_cut_scnr_db: float
    realized_full_cpi_scnr_db: float
    rd_cut_target_power: float
    rd_cut_background_power: float


def rd_cut_component_powers(
    target_iq: np.ndarray,
    background_iq: np.ndarray,
    *,
    doppler_index: int,
    range_index: int,
) -> tuple[float, float]:
    """Measure summed two-channel target and H0 powers at one raw RD CUT.

    The Doppler transform is the same unwindowed, unpadded FFT used by R8
    feature extraction. Both powers are measured before DPCA or detection.
    """
    target = np.asarray(target_iq)
    background = np.asarray(background_iq)
    if (
        target.ndim != 3
        or background.shape != target.shape
        or target.shape[0] != 2
        or not np.iscomplexobj(target)
        or not np.iscomplexobj(background)
        or np.any(~np.isfinite(target))
        or np.any(~np.isfinite(background))
    ):
        raise ValueError("target_iq and background_iq must be finite complex arrays with shape (2,pulses,range)")
    doppler = int(doppler_index)
    range_cell = int(range_index)
    if not 0 <= doppler < target.shape[1] or not 0 <= range_cell < target.shape[2]:
        raise ValueError("RD CUT indices must lie within the physical map")

    target_rd = np.fft.fftshift(np.fft.fft(target, axis=1), axes=1)
    background_rd = np.fft.fftshift(np.fft.fft(background, axis=1), axes=1)
    target_power = float(np.sum(np.abs(target_rd[:, doppler, range_cell]) ** 2, dtype=np.float64))
    background_power = float(np.sum(np.abs(background_rd[:, doppler, range_cell]) ** 2, dtype=np.float64))
    if (
        not np.isfinite(target_power)
        or not np.isfinite(background_power)
        or target_power <= 0.0
        or background_power <= 0.0
    ):
        raise ValueError("RD CUT target and H0 background powers must be positive and finite")
    return target_power, background_power


def generate_r9_scene(
    seed: int,
    scnr_db: float,
    clutter_id: str,
    motion_error_rms: float,
    system_id: str,
    source_config: dict[str, Any],
    experiment_config: dict[str, Any],
) -> R9Scene:
    """Generate an R8 scene and scale its target to the requested RD CUT SCNR."""
    requested = float(scnr_db)
    allowed = tuple(float(value) for value in experiment_config["target"]["scnr_db"])
    if not np.isfinite(requested) or requested not in allowed:
        raise ValueError(f"scnr_db must be one of the frozen R9 levels: {allowed}")

    base = generate_r8_scene(
        seed=seed,
        scnr_db=0.0,
        clutter_id=clutter_id,
        motion_error_rms=motion_error_rms,
        system_id=system_id,
        source_config=source_config,
        experiment_config=experiment_config,
    )
    target_power, background_power = rd_cut_component_powers(
        base.target_signal_iq,
        base.iq_h0,
        doppler_index=base.truth_doppler_index,
        range_index=base.truth_range_index,
    )
    scale = np.sqrt(background_power * 10.0 ** (requested / 10.0) / target_power)
    target_signal_iq = np.asarray(
        base.target_signal_iq.astype(np.complex128) * scale,
        dtype=np.complex64,
    )
    iq_h1 = np.asarray(base.iq_h0 + target_signal_iq, dtype=np.complex64)
    realized_target_power, realized_background_power = rd_cut_component_powers(
        target_signal_iq,
        base.iq_h0,
        doppler_index=base.truth_doppler_index,
        range_index=base.truth_range_index,
    )
    realized_rd_cut_scnr_db = float(
        10.0 * np.log10(realized_target_power / realized_background_power)
    )

    target_mean_power = float(np.mean(np.abs(target_signal_iq.astype(np.complex128)) ** 2))
    background_mean_power = float(
        np.mean(np.abs(base.clutter_iq.astype(np.complex128)) ** 2)
        + np.mean(np.abs(base.noise_iq.astype(np.complex128)) ** 2)
    )
    realized_full_cpi_scnr_db = float(10.0 * np.log10(target_mean_power / background_mean_power))
    base_scene_id = (
        base.base_scene_id.replace("r8-", "r9-", 1).rsplit("-scnr", 1)[0]
        + f"-rdcut-scnr{requested:g}"
    )

    inherited = {item.name: getattr(base, item.name) for item in fields(R8Scene)}
    inherited.update(
        {
            "iq_h1": iq_h1,
            "target_signal_iq": target_signal_iq,
            "requested_scnr_db": requested,
            "realized_scnr_db": realized_rd_cut_scnr_db,
            "base_scene_id": base_scene_id,
        }
    )
    return R9Scene(
        **inherited,
        realized_rd_cut_scnr_db=realized_rd_cut_scnr_db,
        realized_full_cpi_scnr_db=realized_full_cpi_scnr_db,
        rd_cut_target_power=realized_target_power,
        rd_cut_background_power=realized_background_power,
    )
