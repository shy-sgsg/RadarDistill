"""Streaming U5 evaluation primitives for D2-A-R7-U/V."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
from scipy.stats import beta as beta_distribution

from radardistill.d2a_dense_detection import (
    DenseDetectionResult,
    _cfar_parameters,
    _safe_ratio,
    physical_grid,
)
from radardistill.evaluation.d2a_r7t import (
    _cluster_bootstrap_ci,
    estimate_dense_peak_parameters,
    summarize_h0_event_counts,
    summarize_h1_parameter_errors,
)
from radardistill.students.d2a_r7uv import UFFTDense, URawDense, raw_iq_to_features

METHODS = ("B0", "B1", "U-RawDense", "U-FFTDense")
WORKPOINTS = ("cell_pfa_1e-2", "cell_pfa_1e-3", "cpi_pfa_0.01")
PAIRS = (
    ("U-FFTDense", "B1"),
    ("U-RawDense", "B0"),
    ("U-FFTDense", "U-RawDense"),
    ("U-RawDense", "B1"),
    ("U-FFTDense", "B0"),
    ("B1", "B0"),
)
SCORE_DTYPES = {"B0": np.dtype("float64"), "B1": np.dtype("float64"),
                "U-RawDense": np.dtype("float32"), "U-FFTDense": np.dtype("float32")}


def method_valid_masks(config: dict[str, Any]) -> dict[str, np.ndarray]:
    grid = physical_grid(config)
    return {
        "B0": grid.fft_valid_cut_mask,
        "B1": grid.ca_cfar_valid_cut_mask,
        "U-RawDense": grid.fft_valid_cut_mask,
        "U-FFTDense": grid.fft_valid_cut_mask,
    }


def score_classical_batch(iq: np.ndarray, config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Vectorized B0/B1 scoring, preserving R7-T arithmetic and physical masks."""
    values = np.asarray(iq)
    if values.ndim != 4 or not np.iscomplexobj(values) or not np.isfinite(values).all():
        raise ValueError("iq must be finite complex [batch,channel,pulse,range]")
    started = time.perf_counter()
    values = values.astype(np.complex128, copy=False)
    spectrum = np.fft.fftshift(np.fft.fft(values, axis=2), axes=2)
    power = np.sum(np.abs(spectrum) ** 2, axis=1, dtype=np.float64)
    fft_seconds = time.perf_counter() - started

    grid = physical_grid(config)
    if power.shape[1:] != grid.fft_valid_cut_mask.shape:
        raise ValueError("generated IQ shape disagrees with the frozen R7-T physical grid")
    started = time.perf_counter()
    n_doppler, n_range = grid.fft_valid_cut_mask.shape
    guard_r, guard_d, train_r, train_d = _cfar_parameters(config, n_doppler)
    training_sum = np.zeros_like(power)
    training_count = (2 * train_r + 1) * (2 * train_d + 1) - (2 * guard_r + 1) * (2 * guard_d + 1)
    for doppler_offset in range(-train_d, train_d + 1):
        for range_offset in range(-train_r, train_r + 1):
            if abs(doppler_offset) <= guard_d and abs(range_offset) <= guard_r:
                continue
            shifted = np.roll(power, shift=-doppler_offset, axis=1)
            dest_start = max(0, -range_offset)
            dest_stop = min(n_range, n_range - range_offset)
            source_start = dest_start + range_offset
            source_stop = dest_stop + range_offset
            if dest_stop > dest_start:
                training_sum[:, :, dest_start:dest_stop] += shifted[:, :, source_start:source_stop]
    reference_mean = training_sum / float(training_count)
    cfar_scores = _safe_ratio(power, reference_mean)
    cfar_scores[:, ~grid.ca_cfar_valid_cut_mask] = 0.0
    cfar_seconds = time.perf_counter() - started
    if not np.isfinite(power).all() or not np.isfinite(cfar_scores).all():
        raise FloatingPointError("classical dense scores must be finite")
    return power, cfar_scores, {"B0": fft_seconds, "B1": fft_seconds + cfar_seconds}


def score_all_methods(
    iq: np.ndarray,
    config: dict[str, Any],
    models: dict[str, torch.nn.Module],
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute all four native score maps for one shared CPI batch."""
    b0, b1, timings = score_classical_batch(iq, config)
    values = np.asarray(iq, dtype=np.complex64)
    if values.ndim != 4 or values.shape[1:] != (3, 130, 32):
        raise ValueError("U-RawDense/U-FFTDense require registered [B,3,130,32] IQ")
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    raw_tensor = torch.from_numpy(np.ascontiguousarray(values)).to(device=device)
    with torch.inference_mode():
        raw_features = raw_iq_to_features(raw_tensor)
        raw_scores = models["U-RawDense"](raw_features)
    torch.cuda.synchronize(device)
    timings["U-RawDense"] = time.perf_counter() - started

    torch.cuda.synchronize(device)
    started = time.perf_counter()
    fft_tensor = torch.from_numpy(np.ascontiguousarray(values)).to(device=device)
    with torch.inference_mode():
        fft_scores = models["U-FFTDense"](fft_tensor)
    torch.cuda.synchronize(device)
    timings["U-FFTDense"] = time.perf_counter() - started
    scores = {
        "B0": b0,
        "B1": b1,
        "U-RawDense": raw_scores.detach().cpu().numpy().astype(np.float32, copy=False),
        "U-FFTDense": fft_scores.detach().cpu().numpy().astype(np.float32, copy=False),
    }
    expected_shape = (len(values), 130, 32)
    for method, maps in scores.items():
        if maps.shape != expected_shape or not np.isfinite(maps).all():
            raise ValueError(f"{method} returned invalid score maps")
    return scores, timings


def batched_local_peak_mask(scores: Any, valid_mask: Any) -> np.ndarray:
    """Batch equivalent of R7-T local_peak_mask, including flat-index tie order."""
    values = np.asarray(scores, dtype=np.float64)
    mask = np.asarray(valid_mask, dtype=bool)
    if values.ndim != 3 or values.shape[1:] != mask.shape or values.shape[0] == 0:
        raise ValueError("scores must be [batch,doppler,range] and match valid_mask")
    if not np.isfinite(values).all() or not np.any(mask):
        raise ValueError("scores must be finite and valid_mask nonempty")
    batch, n_doppler, n_range = values.shape
    current_flat = np.arange(n_doppler * n_range, dtype=np.int64).reshape(mask.shape)
    local_peak = np.broadcast_to(mask, values.shape).copy()
    lower_tie_neighbor = np.zeros(values.shape, dtype=bool)
    doppler_indices = np.arange(n_doppler)[:, None]
    range_indices = np.arange(n_range)[None, :]
    for doppler_offset in (-1, 0, 1):
        for range_offset in (-1, 0, 1):
            if doppler_offset == 0 and range_offset == 0:
                continue
            shifted = np.roll(values, shift=-doppler_offset, axis=1)
            neighbor = np.zeros_like(values)
            neighbor_valid = np.zeros(mask.shape, dtype=bool)
            dest_start = max(0, -range_offset)
            dest_stop = min(n_range, n_range - range_offset)
            source_start = dest_start + range_offset
            source_stop = dest_stop + range_offset
            if dest_stop > dest_start:
                neighbor[:, :, dest_start:dest_stop] = shifted[:, :, source_start:source_stop]
                neighbor_valid[:, dest_start:dest_stop] = True
            neighbor_doppler = (doppler_indices + doppler_offset) % n_doppler
            neighbor_range = range_indices + range_offset
            neighbor_flat = neighbor_doppler * n_range + neighbor_range
            lower_tie_neighbor |= (
                neighbor_valid[None, :, :]
                & mask[None, :, :]
                & (neighbor == values)
                & (neighbor_flat[None, :, :] < current_flat[None, :, :])
            )
            local_peak &= ~neighbor_valid[None, :, :] | (values >= neighbor)
    return local_peak & ~lower_tie_neighbor


def higher_quantile_inplace(values: np.ndarray, target_pfa: float) -> tuple[float, int]:
    """Exact observed order statistic matching np.quantile(method='higher')."""
    if values.ndim != 1 or values.size == 0 or not 0.0 < target_pfa < 1.0:
        raise ValueError("quantile input or target Pfa is invalid")
    order_index = int(math.ceil((values.size - 1) * (1.0 - target_pfa)))
    values.partition(order_index)
    return float(values[order_index]), order_index


def count_equal_stream(values: np.ndarray, target: float, chunk: int = 1_000_000) -> int:
    return sum(int(np.count_nonzero(values[start : start + chunk] == target))
               for start in range(0, values.size, chunk))


def make_result(method: str, score_map: np.ndarray, config: dict[str, Any]) -> DenseDetectionResult:
    grid = physical_grid(config)
    mask = method_valid_masks(config)[method]
    detector_id = {"B0": "B1_FFT_DENSE", "B1": "B1_CA_CFAR_DENSE",
                   "U-RawDense": "U_RAW_DENSE", "U-FFTDense": "U_FFT_DENSE"}[method]
    return DenseDetectionResult(
        detector_id=detector_id,
        score_map=np.asarray(score_map, dtype=np.float64),
        valid_cut_mask=mask,
        range_axis=grid.range_axis,
        range_axis_cell=grid.range_axis_cell,
        doppler_axis_hz=grid.doppler_axis_hz,
        threshold=None,
        binary_detection_map=None,
        candidate_list=(),
        cpi_detection=False,
        score_definition=f"U5 registered {method} native score map",
        normalization_definition="inherited R7-T for B0/B1; raw logit for students",
        metadata={"axis_order": "doppler,range", "zero_padding": False,
                       "threshold_comparison": "greater_than"},
    )


def clopper_pearson_interval(successes: int, trials: int, confidence: float = 0.95) -> list[float | None]:
    if trials <= 0 or successes < 0 or successes > trials or not 0.0 < confidence < 1.0:
        raise ValueError("invalid exact-binomial interval inputs")
    alpha = 1.0 - confidence
    lower = 0.0 if successes == 0 else float(
        beta_distribution.ppf(alpha / 2.0, successes, trials - successes + 1)
    )
    upper = 1.0 if successes == trials else float(
        beta_distribution.ppf(1.0 - alpha / 2.0, successes + 1, trials - successes)
    )
    return [lower, upper]


def exact_equal_weight_mixture_interval(
    successes_by_snr: dict[str, int], trials_by_snr: dict[str, int], confidence: float = 0.95
) -> list[float]:
    """Bonferroni exact-binomial interval for the equal-weight SNR mixture rate."""
    keys = sorted(successes_by_snr, key=float)
    if keys != sorted(trials_by_snr, key=float) or len(keys) != 3:
        raise ValueError("the frozen mixture interval requires the three registered SNR strata")
    component_confidence = 1.0 - (1.0 - confidence) / len(keys)
    intervals = [
        clopper_pearson_interval(int(successes_by_snr[key]), int(trials_by_snr[key]), component_confidence)
        for key in keys
    ]
    return [float(np.mean([value[0] for value in intervals])),
            float(np.mean([value[1] for value in intervals]))]


def compact_h0_event_summary(
    false_cut_counts: dict[str, np.ndarray],
    candidate_counts: dict[str, np.ndarray],
    fixed_counts: dict[str, np.ndarray],
    random_counts: dict[str, np.ndarray],
    *,
    valid_cuts: int,
    thresholds_by_snr: dict[str, float],
    bootstrap_seed: int,
    bootstrap_replicates: int = 2000,
    confidence: float = 0.95,
) -> dict[str, Any]:
    summary = summarize_h0_event_counts(
        false_cut_counts,
        candidate_counts,
        fixed_counts,
        random_counts,
        valid_cuts_per_cpi=valid_cuts,
        nominal_cells_per_cpi=4160,
        bootstrap_seed=bootstrap_seed,
        bootstrap_replicates=bootstrap_replicates,
        confidence=confidence,
    )
    pooled = summary["pooled"]
    pooled["mean_false_candidates_per_cpi"] = float(
        pooled["false_candidate_count"] / pooled["n_h0_scenes"]
    )
    cpi_events = {key: (np.asarray(value, dtype=np.int64) > 0).astype(np.float64)
                  for key, value in false_cut_counts.items()}
    summary["pooled"]["pfa_cpi_scene_cluster_bootstrap_ci"] = _cluster_bootstrap_ci(
        cpi_events,
        confidence=confidence,
        seed=bootstrap_seed + 4,
        replicates=bootstrap_replicates,
    )
    cpi_success_by_snr: dict[str, int] = {}
    trials_by_snr: dict[str, int] = {}
    for snr, row in summary["per_snr"].items():
        cpi_success = int(row["false_cpi_count"])
        n_cpi = int(row["n_h0_scenes"])
        cpi_success_by_snr[snr] = cpi_success
        trials_by_snr[snr] = n_cpi
        row["pfa_cpi_exact_interval95"] = clopper_pearson_interval(cpi_success, n_cpi, confidence)
        random_n = int(row["random_cut_n_false"])
        row["random_cut_exact_interval95"] = clopper_pearson_interval(random_n, n_cpi, confidence)
        row["threshold"] = float(thresholds_by_snr[snr])
        for key in ("false_cut_exceedances_per_cpi", "false_candidate_counts_per_cpi", "random_cut_false_per_cpi"):
            row.pop(key, None)
        candidate = row.get("candidate", {})
        candidate.pop("false_candidate_counts_per_cpi", None)
    pooled = summary["pooled"]
    pooled["pfa_cpi_exact_equal_weight_mixture_interval95"] = exact_equal_weight_mixture_interval(
        cpi_success_by_snr, trials_by_snr, confidence
    )
    pooled["pfa_cpi_exact_equal_weight_mixture_interval_method"] = (
        "mean of three per-SNR two-sided Clopper-Pearson intervals with Bonferroni component confidence"
    )
    pooled["thresholds_by_snr"] = {key: float(value) for key, value in thresholds_by_snr.items()}
    return summary


def paired_bootstrap_interval(
    left: np.ndarray,
    right: np.ndarray,
    *,
    metric: str,
    seed: int,
    replicates: int = 2000,
    confidence: float = 0.95,
) -> dict[str, Any]:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.ndim != 1 or b.shape != a.shape or a.size == 0 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("paired bootstrap inputs must be matching finite vectors")
    if metric not in {"difference", "rmse_ratio"}:
        raise ValueError("metric must be difference or rmse_ratio")
    rng = np.random.default_rng(int(seed))
    estimates = np.empty(replicates, dtype=np.float64)
    for start in range(0, replicates, 128):
        count = min(128, replicates - start)
        indices = rng.integers(0, a.size, size=(count, a.size))
        sampled_a = a[indices]
        sampled_b = b[indices]
        if metric == "difference":
            estimates[start : start + count] = np.mean(sampled_a - sampled_b, axis=1)
        else:
            rms_a = np.sqrt(np.mean(np.square(sampled_a), axis=1))
            rms_b = np.sqrt(np.mean(np.square(sampled_b), axis=1))
            estimates[start : start + count] = np.divide(
                rms_a,
                rms_b,
                out=np.full(count, np.nan, dtype=np.float64),
                where=rms_b > 0.0,
            )
    if not np.isfinite(estimates).all():
        raise FloatingPointError("paired bootstrap produced a non-finite estimate")
    alpha = 1.0 - confidence
    point = float(np.mean(a - b)) if metric == "difference" else float(np.sqrt(np.mean(a * a)) / np.sqrt(np.mean(b * b)))
    return {
        "metric": metric,
        "left_minus_right_point": point if metric == "difference" else None,
        "left_over_right_point": point if metric == "rmse_ratio" else None,
        "ci95": [float(np.quantile(estimates, alpha / 2.0)), float(np.quantile(estimates, 1.0 - alpha / 2.0))],
        "replicates": int(replicates),
        "seed": int(seed),
        "percentile_method": "NumPy linear quantile",
    }


def estimate_top_parameters(iq: np.ndarray, result: DenseDetectionResult, config: dict[str, Any]) -> dict[str, Any]:
    """Use the shared R7-T FFT/local refinement on the result's global valid-score top CUT."""
    return estimate_dense_peak_parameters(iq, result, config)


def summarize_h1_errors(
    truth_range: np.ndarray,
    predicted_range: np.ndarray,
    truth_doppler: np.ndarray,
    predicted_doppler: np.ndarray,
    detected: np.ndarray,
    prf_hz: float,
) -> dict[str, Any]:
    return summarize_h1_parameter_errors(
        truth_range=truth_range,
        predicted_range=predicted_range,
        truth_doppler=truth_doppler,
        predicted_doppler=predicted_doppler,
        detection_mask=detected,
        prf_hz=prf_hz,
        range_gate_cells=1.0,
        doppler_gate_hz=20.0,
    )
