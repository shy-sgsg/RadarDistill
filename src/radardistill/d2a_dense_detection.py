"""Physical CUT maps and deterministic dense classical detectors for D2-A."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PhysicalGrid:
    """Native physical range-Doppler grid; map order is Doppler, then range."""

    range_axis: np.ndarray  # meters
    range_axis_cell: np.ndarray
    doppler_axis_hz: np.ndarray
    fft_valid_cut_mask: np.ndarray
    ca_cfar_valid_cut_mask: np.ndarray
    prf_hz: float


@dataclass(frozen=True)
class DenseCandidate:
    """One thresholded, locally maximal physical CUT."""

    doppler_index: int
    range_index: int
    score: float
    range_cell: float
    range_m: float
    doppler_hz: float
    local_peak_passed: bool


@dataclass(frozen=True)
class DenseDetectionResult:
    """Dense CUT scores and explicitly separate threshold/candidate/CPI outputs."""

    detector_id: str
    score_map: np.ndarray
    valid_cut_mask: np.ndarray
    range_axis: np.ndarray
    range_axis_cell: np.ndarray
    doppler_axis_hz: np.ndarray
    threshold: float | None
    binary_detection_map: np.ndarray | None
    candidate_list: tuple[DenseCandidate, ...]
    cpi_detection: bool
    score_definition: str
    normalization_definition: str
    metadata: dict[str, Any]


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def physical_grid(config: dict[str, Any]) -> PhysicalGrid:
    """Return the unpadded FFT axes and both detector-specific CUT masks."""
    try:
        radar = config["radar"]
        waveform = config["waveform"]
        range_grid = config["range_grid"]
        pulse_count = _positive_integer(radar["pulse_count"], "radar.pulse_count")
        range_count = _positive_integer(range_grid["count"], "range_grid.count")
        prf_hz = float(radar["prf_hz"])
        range_cell_m = float(waveform["range_cell_m"])
        axis_start_m = float(range_grid["axis_start_m"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("config is missing valid D2-A physical grid values") from exc
    if not np.isfinite(prf_hz) or prf_hz <= 0.0:
        raise ValueError("radar.prf_hz must be positive and finite")
    if not np.isfinite(range_cell_m) or range_cell_m <= 0.0:
        raise ValueError("waveform.range_cell_m must be positive and finite")
    if not np.isfinite(axis_start_m):
        raise ValueError("range_grid.axis_start_m must be finite")
    if int(radar.get("range_bin_count", range_count)) != range_count:
        raise ValueError("radar.range_bin_count and range_grid.count must agree")
    range_axis_cell = np.arange(range_count, dtype=np.float64)
    range_axis = axis_start_m + range_axis_cell * range_cell_m
    doppler_axis_hz = np.fft.fftshift(
        np.fft.fftfreq(pulse_count, d=1.0 / prf_hz)
    ).astype(np.float64)
    full_mask = np.ones((pulse_count, range_count), dtype=bool)

    cfar = config.get("dense_detector", {}).get("ca_cfar", {})
    train_range = _positive_integer(
        cfar.get("training_half_width_range", 4), "training_half_width_range"
    )
    valid_range = np.arange(range_count) >= train_range
    valid_range &= np.arange(range_count) < range_count - train_range
    cfar_mask = np.broadcast_to(valid_range[None, :], full_mask.shape).copy()
    return PhysicalGrid(
        range_axis=range_axis,
        range_axis_cell=range_axis_cell,
        doppler_axis_hz=doppler_axis_hz,
        fft_valid_cut_mask=full_mask,
        ca_cfar_valid_cut_mask=cfar_mask,
        prf_hz=prf_hz,
    )


def _as_iq(iq: Any, config: dict[str, Any]) -> np.ndarray:
    values = np.asarray(iq)
    if values.ndim != 3 or not np.iscomplexobj(values):
        raise ValueError("iq must be complex with shape [channel, pulse, range]")
    if np.any(~np.isfinite(values)):
        raise ValueError("iq must contain finite complex samples")
    radar = config.get("radar", {})
    expected = (
        int(radar.get("channel_count", values.shape[0])),
        int(radar.get("pulse_count", values.shape[1])),
        int(radar.get("range_bin_count", config.get("range_grid", {}).get("count", values.shape[2]))),
    )
    if values.shape != expected:
        raise ValueError(f"iq shape {values.shape} does not match configured {expected}")
    return values.astype(np.complex128, copy=False)


def _make_result(
    *,
    detector_id: str,
    score_map: np.ndarray,
    valid_cut_mask: np.ndarray,
    grid: PhysicalGrid,
    score_definition: str,
    normalization_definition: str,
    metadata: dict[str, Any],
    threshold: float | None,
) -> DenseDetectionResult:
    result = DenseDetectionResult(
        detector_id=detector_id,
        score_map=np.asarray(score_map, dtype=np.float64),
        valid_cut_mask=np.asarray(valid_cut_mask, dtype=bool),
        range_axis=grid.range_axis,
        range_axis_cell=grid.range_axis_cell,
        doppler_axis_hz=grid.doppler_axis_hz,
        threshold=None,
        binary_detection_map=None,
        candidate_list=(),
        cpi_detection=False,
        score_definition=score_definition,
        normalization_definition=normalization_definition,
        metadata={
            "axis_order": "doppler,range",
            "native_doppler_cells": int(grid.doppler_axis_hz.size),
            "native_range_cells": int(grid.range_axis.size),
            "valid_cut_count": int(np.count_nonzero(valid_cut_mask)),
            "fft_size": int(grid.doppler_axis_hz.size),
            "zero_padding": False,
            "threshold_comparison": "greater_than",
            **metadata,
        },
    )
    if not np.isfinite(result.score_map).all():
        raise ValueError("detector score map must be finite")
    if result.score_map.shape != result.valid_cut_mask.shape:
        raise ValueError("score map and valid CUT mask must have identical shapes")
    return result if threshold is None else apply_dense_threshold(result, threshold)


def run_fft_dense(
    iq: Any, config: dict[str, Any], threshold: float | None = None
) -> DenseDetectionResult:
    """Compute the original-grid B1 sum of per-channel slow-time FFT powers."""
    values = _as_iq(iq, config)
    grid = physical_grid(config)
    spectrum = np.fft.fftshift(np.fft.fft(values, axis=1), axes=1)
    score_map = np.sum(np.abs(spectrum) ** 2, axis=0, dtype=np.float64)
    return _make_result(
        detector_id="B1_FFT_DENSE",
        score_map=score_map,
        valid_cut_mask=grid.fft_valid_cut_mask,
        grid=grid,
        score_definition="B1 sum of per-channel slow-time FFT powers",
        normalization_definition="unnormalized native-length DFT power; no channel phase summation",
        metadata={"channel_combination": "noncoherent_sum_power", "doppler_boundary": "periodic"},
        threshold=threshold,
    )


def _cfar_parameters(config: dict[str, Any], pulse_count: int) -> tuple[int, int, int, int]:
    try:
        params = config.get("dense_detector", {}).get("ca_cfar", {})
        guard_range = _positive_integer(params.get("guard_half_width_range", 1), "guard_half_width_range")
        guard_doppler = _positive_integer(
            params.get("guard_half_width_doppler", 1), "guard_half_width_doppler"
        )
        train_range = _positive_integer(
            params.get("training_half_width_range", 4), "training_half_width_range"
        )
        train_doppler = _positive_integer(
            params.get("training_half_width_doppler", 8), "training_half_width_doppler"
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("invalid dense_detector.ca_cfar parameters") from exc
    if guard_range >= train_range or guard_doppler >= train_doppler:
        raise ValueError("CA-CFAR training half-widths must exceed guard half-widths")
    if 2 * train_doppler + 1 > pulse_count:
        raise ValueError("CA-CFAR Doppler training window must not repeat physical cells")
    return guard_range, guard_doppler, train_range, train_doppler


def _safe_ratio(cut_power: np.ndarray, reference_power: np.ndarray) -> np.ndarray:
    """Finite ratio with explicit all-zero and zero-reference behavior."""
    maximum = np.finfo(np.float64).max
    output = np.zeros_like(cut_power, dtype=np.float64)
    positive_cut = cut_power > 0.0
    zero_reference = reference_power <= 0.0
    output[positive_cut & zero_reference] = maximum
    positive_reference = ~zero_reference
    saturate = positive_reference & positive_cut & (reference_power < cut_power / maximum)
    ordinary = positive_reference & ~saturate
    output[saturate] = maximum
    np.divide(cut_power, reference_power, out=output, where=ordinary)
    return output


def _aligned_neighbor(matrix: np.ndarray, doppler_offset: int, range_offset: int) -> tuple[np.ndarray, np.ndarray]:
    """Align each CUT with its periodic-Doppler/nonperiodic-range neighbor."""
    shifted = np.roll(matrix, shift=-doppler_offset, axis=0)
    n_doppler, n_range = matrix.shape
    aligned = np.zeros_like(matrix)
    valid = np.zeros(matrix.shape, dtype=bool)
    dest_start = max(0, -range_offset)
    dest_stop = min(n_range, n_range - range_offset)
    source_start = dest_start + range_offset
    source_stop = dest_stop + range_offset
    if dest_stop > dest_start:
        aligned[:, dest_start:dest_stop] = shifted[:, source_start:source_stop]
        valid[:, dest_start:dest_stop] = True
    return aligned, valid


def run_ca_cfar_dense(
    iq: Any, config: dict[str, Any], threshold: float | None = None
) -> DenseDetectionResult:
    """Compute one CA-CFAR ratio map on the B1 native CUT grid."""
    values = _as_iq(iq, config)
    grid = physical_grid(config)
    n_doppler, n_range = grid.fft_valid_cut_mask.shape
    guard_r, guard_d, train_r, train_d = _cfar_parameters(config, n_doppler)
    spectrum = np.fft.fftshift(np.fft.fft(values, axis=1), axes=1)
    power = np.sum(np.abs(spectrum) ** 2, axis=0, dtype=np.float64)
    training_sum = np.zeros_like(power)
    training_count = (2 * train_r + 1) * (2 * train_d + 1) - (2 * guard_r + 1) * (2 * guard_d + 1)
    for doppler_offset in range(-train_d, train_d + 1):
        for range_offset in range(-train_r, train_r + 1):
            if abs(doppler_offset) <= guard_d and abs(range_offset) <= guard_r:
                continue
            neighbor, _ = _aligned_neighbor(power, doppler_offset, range_offset)
            training_sum += neighbor
    reference_mean = training_sum / float(training_count)
    score_map = _safe_ratio(power, reference_mean)
    valid_mask = grid.ca_cfar_valid_cut_mask
    score_map[~valid_mask] = 0.0
    return _make_result(
        detector_id="B1_CA_CFAR_DENSE",
        score_map=score_map,
        valid_cut_mask=valid_mask,
        grid=grid,
        score_definition="B1 CUT power divided by mean CA-CFAR training-cell power",
        normalization_definition="local mean over a 9x17 ring excluding the 3x3 guard; zero-reference saturates at max float64",
        metadata={
            "channel_combination": "noncoherent_sum_power",
            "guard_half_width_range": guard_r,
            "guard_half_width_doppler": guard_d,
            "training_half_width_range": train_r,
            "training_half_width_doppler": train_d,
            "training_cell_count": int(training_count),
            "doppler_boundary": "periodic",
            "range_boundary": "invalid_cut_without_full_training_window",
            "zero_reference_rule": "0_over_0_is_0; positive_over_0_saturates_at_max_float64",
        },
        threshold=threshold,
    )


def _local_peak_mask(score_map: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    n_doppler, n_range = score_map.shape
    current_flat = np.arange(n_doppler * n_range, dtype=np.int64).reshape(score_map.shape)
    local_peak = valid_mask.copy()
    lower_tie_neighbor = np.zeros(score_map.shape, dtype=bool)
    for doppler_offset in (-1, 0, 1):
        for range_offset in (-1, 0, 1):
            if doppler_offset == 0 and range_offset == 0:
                continue
            neighbor_score, neighbor_valid = _aligned_neighbor(
                score_map, doppler_offset, range_offset
            )
            neighbor_doppler = (np.arange(n_doppler)[:, None] + doppler_offset) % n_doppler
            neighbor_range = np.arange(n_range)[None, :] + range_offset
            neighbor_flat = neighbor_doppler * n_range + neighbor_range
            lower_tie_neighbor |= (
                neighbor_valid
                & valid_mask
                & (neighbor_score == score_map)
                & (neighbor_flat < current_flat)
            )
            local_peak &= ~neighbor_valid | (score_map >= neighbor_score)
    return local_peak & ~lower_tie_neighbor


def local_peak_mask(score_map: Any, valid_cut_mask: Any) -> np.ndarray:
    """Return deterministic 3x3 local peaks on periodic Doppler/nonperiodic range."""
    scores = np.asarray(score_map, dtype=np.float64)
    valid = np.asarray(valid_cut_mask, dtype=bool)
    if scores.ndim != 2 or scores.shape != valid.shape or scores.size == 0:
        raise ValueError("score_map and valid_cut_mask must be matching nonempty 2D arrays")
    if np.any(~np.isfinite(scores)) or not np.any(valid):
        raise ValueError("score_map must be finite and valid_cut_mask must include a CUT")
    return _local_peak_mask(scores, valid)


def apply_dense_threshold(result: DenseDetectionResult, threshold: float) -> DenseDetectionResult:
    """Return a copy with strict CUT exceedance, candidate, and CPI outputs."""
    if isinstance(threshold, (bool, np.bool_)) or not np.isfinite(threshold):
        raise ValueError("threshold must be a finite real scalar")
    threshold = float(threshold)
    binary = result.valid_cut_mask & (result.score_map > threshold)
    peaks = binary & local_peak_mask(result.score_map, result.valid_cut_mask)
    doppler_index, range_index = np.where(peaks)
    order = sorted(
        range(len(doppler_index)),
        key=lambda i: (-float(result.score_map[doppler_index[i], range_index[i]]),
                       int(doppler_index[i]) * result.score_map.shape[1] + int(range_index[i])),
    )
    candidates = tuple(
        DenseCandidate(
            doppler_index=int(doppler_index[i]),
            range_index=int(range_index[i]),
            score=float(result.score_map[doppler_index[i], range_index[i]]),
            range_cell=float(result.range_axis_cell[range_index[i]]),
            range_m=float(result.range_axis[range_index[i]]),
            doppler_hz=float(result.doppler_axis_hz[doppler_index[i]]),
            local_peak_passed=True,
        )
        for i in order
    )
    return DenseDetectionResult(
        detector_id=result.detector_id,
        score_map=result.score_map,
        valid_cut_mask=result.valid_cut_mask,
        range_axis=result.range_axis,
        range_axis_cell=result.range_axis_cell,
        doppler_axis_hz=result.doppler_axis_hz,
        threshold=threshold,
        binary_detection_map=binary,
        candidate_list=candidates,
        cpi_detection=bool(np.any(binary)),
        score_definition=result.score_definition,
        normalization_definition=result.normalization_definition,
        metadata={**result.metadata, "threshold_comparison": "greater_than"},
    )
