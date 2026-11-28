"""Scoring helpers for the D2-A-R7-UV V-A comparisons."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from radardistill.d2a_baselines import dpca_difference, run_b3
from radardistill.d2a_dense_detection import DenseDetectionResult, physical_grid
from radardistill.evaluation.d2a_r7uv_u5 import score_classical_batch


METHODS_VA = ("B0", "B1", "B3", "U-FFTDense", "V-FFT-Dense", "V-DPCA-Dense")


def _validated_iq(iq: Any) -> np.ndarray:
    values = np.asarray(iq)
    if values.ndim != 4 or values.shape[1:] != (3, 130, 32):
        raise ValueError("IQ must have registered [batch,3,130,32] shape")
    if not np.iscomplexobj(values) or not np.isfinite(values).all():
        raise ValueError("IQ must contain finite complex values")
    return values


def fft_power_map(iq: Any) -> np.ndarray:
    """Return R7-T noncoherent three-channel native FFT power maps."""
    values = _validated_iq(iq).astype(np.complex128, copy=False)
    spectrum = np.fft.fftshift(np.fft.fft(values, axis=2), axes=2)
    return np.sum(np.abs(spectrum) ** 2, axis=1, dtype=np.float64)


def dpca_power_map(iq: Any, config: dict[str, Any]) -> np.ndarray:
    """Return the exact channel-0/1 DPCA native FFT map used by R7-B B3."""
    values = _validated_iq(iq)
    difference = dpca_difference(values, config, channel_pair=(0, 1))
    spectrum = np.fft.fftshift(np.fft.fft(difference, axis=1), axes=1)
    return np.abs(spectrum) ** 2


def v_feature_maps(iq: Any, config: dict[str, Any]) -> dict[str, np.ndarray]:
    """Create both frozen V-A one-channel feature maps as float32 log power."""
    fft_power = fft_power_map(iq)
    dpca_power = dpca_power_map(iq, config)
    return {
        "V-FFT-Dense": np.log1p(fft_power).astype(np.float32, copy=False),
        "V-DPCA-Dense": np.log1p(dpca_power).astype(np.float32, copy=False),
    }


def method_valid_masks_v(config: dict[str, Any]) -> dict[str, np.ndarray]:
    grid = physical_grid(config)
    return {
        "B0": grid.fft_valid_cut_mask,
        "B1": grid.ca_cfar_valid_cut_mask,
        "B3": grid.fft_valid_cut_mask,
        "U-FFTDense": grid.fft_valid_cut_mask,
        "V-FFT-Dense": grid.fft_valid_cut_mask,
        "V-DPCA-Dense": grid.fft_valid_cut_mask,
    }


def result_for_method(method: str, score_map: np.ndarray, config: dict[str, Any]) -> DenseDetectionResult:
    if method not in METHODS_VA:
        raise ValueError(f"unknown V-A method {method!r}")
    grid = physical_grid(config)
    valid_mask = method_valid_masks_v(config)[method]
    detector_id = {
        "B0": "B1_FFT_DENSE",
        "B1": "B1_CA_CFAR_DENSE",
        "B3": "R7_B3_DPCA_DENSE",
        "U-FFTDense": "U_FFT_DENSE",
        "V-FFT-Dense": "V_FFT_DENSE",
        "V-DPCA-Dense": "V_DPCA_DENSE",
    }[method]
    scores = np.asarray(score_map, dtype=np.float64)
    if scores.shape != valid_mask.shape or not np.isfinite(scores).all():
        raise ValueError(f"{method} score map is not a finite native CUT map")
    return DenseDetectionResult(
        detector_id=detector_id,
        score_map=scores,
        valid_cut_mask=valid_mask,
        range_axis=grid.range_axis,
        range_axis_cell=grid.range_axis_cell,
        doppler_axis_hz=grid.doppler_axis_hz,
        threshold=None,
        binary_detection_map=None,
        candidate_list=(),
        cpi_detection=False,
        score_definition=f"R7-UV V-A registered native dense score map for {method}",
        normalization_definition="raw FFT power or frozen truth-trained dense score; no score normalization",
        metadata={"axis_order": "doppler,range", "zero_padding": False, "threshold_comparison": "greater_than"},
    )


def _score_model(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    if not torch.cuda.is_available() or device.type != "cuda":
        raise RuntimeError("V-A neural scoring requires the registered CUDA device")
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    model.to(device=device, dtype=torch.float32)
    input_tensor = input_tensor.to(device=device, non_blocking=False)
    with torch.inference_mode():
        scores = model(input_tensor)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    result = scores.detach().cpu().numpy()
    model.to(device="cpu")
    del input_tensor, scores
    return result, elapsed


def score_v_a_batch(
    iq: Any,
    source_config: dict[str, Any],
    models: dict[str, torch.nn.Module],
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Score one common IQ batch with all six registered V-A methods.

    Neural models move to CUDA one at a time and return to CPU before the next
    model is resident. The caller owns IQ lifetime and H0/H1 truth separation.
    """
    values = _validated_iq(iq)
    b0, b1, classical_times = score_classical_batch(values, source_config)
    timings = {"B0": float(classical_times["B0"]), "B1": float(classical_times["B1"])}

    started = time.perf_counter()
    b3 = run_b3(values, float(source_config["radar"]["prf_hz"]), source_config).rd_power
    timings["B3"] = time.perf_counter() - started

    iq_tensor = torch.from_numpy(np.ascontiguousarray(values.astype(np.complex64, copy=False)))
    if "U-FFTDense" not in models:
        raise ValueError("missing frozen U-FFTDense checkpoint")
    u_scores, timings["U-FFTDense"] = _score_model(models["U-FFTDense"], iq_tensor, device)

    frontend_started = time.perf_counter()
    fft_features = np.log1p(fft_power_map(values)).astype(np.float32, copy=False)
    fft_frontend_elapsed = time.perf_counter() - frontend_started
    frontend_started = time.perf_counter()
    dpca_features = np.log1p(dpca_power_map(values, source_config)).astype(np.float32, copy=False)
    dpca_frontend_elapsed = time.perf_counter() - frontend_started
    score_maps: dict[str, np.ndarray] = {
        "B0": b0,
        "B1": b1,
        "B3": b3,
        "U-FFTDense": u_scores.astype(np.float32, copy=False),
    }
    for method, features, frontend_elapsed in (
        ("V-FFT-Dense", fft_features, fft_frontend_elapsed),
        ("V-DPCA-Dense", dpca_features, dpca_frontend_elapsed),
    ):
        if method not in models:
            raise ValueError(f"missing frozen checkpoint/model for {method}")
        feature_tensor = torch.from_numpy(np.ascontiguousarray(features[:, None, :, :]))
        scores, readout_elapsed = _score_model(models[method], feature_tensor, device)
        timings[method] = frontend_elapsed + readout_elapsed
        timings[f"{method}_frontend"] = frontend_elapsed
        timings[f"{method}_readout"] = readout_elapsed
        score_maps[method] = scores.astype(np.float32, copy=False)

    expected = (len(values), 130, 32)
    for method in METHODS_VA:
        if score_maps[method].shape != expected or not np.isfinite(score_maps[method]).all():
            raise FloatingPointError(f"{method} returned invalid native score maps")
    return score_maps, timings
