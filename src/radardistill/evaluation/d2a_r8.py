"""Matched dense-CUT feature and detector paths for D2-A-R8."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from radardistill.d2a_baselines import dpca_difference


FEATURE_METHODS = (
    "learn_dpca_power",
    "learn_dpca_phase",
    "learn_mag_phase",
    "learn_raw_complex",
)


def interferometric_phase_planes(rd0: np.ndarray, rd1: np.ndarray) -> np.ndarray:
    """Return wrap-safe ``sin`` and ``cos`` planes for ``angle(X0*conj(X1))``."""
    first = np.asarray(rd0)
    second = np.asarray(rd1)
    if first.shape != second.shape or first.ndim != 2:
        raise ValueError("interferometric inputs must be same-shaped two-dimensional RD maps")
    if not np.iscomplexobj(first) or not np.iscomplexobj(second):
        raise ValueError("interferometric inputs must be complex")
    phase = np.angle(first * np.conj(second))
    return np.stack((np.sin(phase), np.cos(phase)), axis=0).astype(np.float32)


def build_r8_feature_maps(iq: np.ndarray, signal_config: dict[str, Any]) -> dict[str, np.ndarray]:
    """Build four fixed-width 4-plane representations from two-channel pulse IQ."""
    values = np.asarray(iq)
    if values.ndim != 3 or values.shape[0] != 2 or not np.iscomplexobj(values):
        raise ValueError("R8 IQ must be complex with shape (2, pulses, range)")
    if np.any(~np.isfinite(values)):
        raise ValueError("R8 IQ must be finite")
    rd = np.fft.fftshift(np.fft.fft(values, axis=1), axes=1)
    rd0, rd1 = rd[0], rd[1]
    phase = interferometric_phase_planes(rd0, rd1)
    dpca = dpca_difference(values, signal_config)
    dpca_rd = np.fft.fftshift(np.fft.fft(dpca, axis=0), axes=0)
    dpca_log_power = np.log10(np.abs(dpca_rd) ** 2 + 1e-12).astype(np.float32)
    log_magnitude_0 = np.log10(np.abs(rd0) + 1e-12).astype(np.float32)
    log_magnitude_1 = np.log10(np.abs(rd1) + 1e-12).astype(np.float32)

    height, width = rd0.shape
    dpca_only = np.zeros((4, height, width), dtype=np.float32)
    dpca_only[0] = dpca_log_power

    dpca_phase = np.zeros_like(dpca_only)
    dpca_phase[0] = dpca_log_power
    dpca_phase[1:3] = phase

    magnitude_phase = np.stack(
        (log_magnitude_0, log_magnitude_1, phase[0], phase[1]), axis=0
    ).astype(np.float32)
    raw_complex = np.stack(
        (rd0.real, rd0.imag, rd1.real, rd1.imag), axis=0
    ).astype(np.float32)
    maps = {
        "learn_dpca_power": dpca_only,
        "learn_dpca_phase": dpca_phase,
        "learn_mag_phase": magnitude_phase,
        "learn_raw_complex": raw_complex,
    }
    if any(feature.shape != (4, height, width) or np.any(~np.isfinite(feature)) for feature in maps.values()):
        raise RuntimeError("R8 feature maps must be finite with a common four-plane shape")
    return maps


def extract_patches(
    feature_maps: np.ndarray,
    doppler_indices: np.ndarray,
    range_indices: np.ndarray,
) -> np.ndarray:
    """Extract flattened 3×3 patches; Doppler wraps and range edge values repeat."""
    features = np.asarray(feature_maps)
    doppler = np.asarray(doppler_indices, dtype=np.int64).reshape(-1)
    ranges = np.asarray(range_indices, dtype=np.int64).reshape(-1)
    if features.ndim != 3 or features.shape[0] != 4:
        raise ValueError("feature_maps must have shape (4, doppler, range)")
    if doppler.shape != ranges.shape or doppler.size == 0:
        raise ValueError("doppler and range index arrays must be same-shaped and nonempty")
    height, width = features.shape[1:]
    if np.any(doppler < 0) or np.any(doppler >= height) or np.any(ranges < 0) or np.any(ranges >= width):
        raise ValueError("CUT indices must lie on the physical RD grid")
    patch_planes: list[np.ndarray] = []
    for doppler_offset in (-1, 0, 1):
        neighbor_doppler = (doppler + doppler_offset) % height
        for range_offset in (-1, 0, 1):
            neighbor_range = np.clip(ranges + range_offset, 0, width - 1)
            patch_planes.append(features[:, neighbor_doppler, neighbor_range].T)
    return np.concatenate(patch_planes, axis=1).astype(np.float32, copy=False)


def all_cut_patches(feature_maps: np.ndarray) -> np.ndarray:
    """Return one 36-value vector for every native physical RD CUT."""
    features = np.asarray(feature_maps)
    if features.ndim != 3:
        raise ValueError("feature_maps must have shape (planes, doppler, range)")
    doppler, ranges = np.meshgrid(
        np.arange(features.shape[1], dtype=np.int64),
        np.arange(features.shape[2], dtype=np.int64),
        indexing="ij",
    )
    return extract_patches(features, doppler.ravel(), ranges.ravel())


def ca_cfar_score_map(
    dpca_power: np.ndarray,
    doppler_training_radius: int = 5,
    range_training_radius: int = 3,
    guard_radius: tuple[int, int] = (1, 1),
) -> tuple[np.ndarray, np.ndarray]:
    """Return 2D CA-CFAR CUT/reference-mean ratio and available reference count.

    Doppler is periodic. Range is not: out-of-grid reference cells are omitted.
    The CUT and rectangular guard region are excluded from the reference ring.
    """
    power = np.asarray(dpca_power, dtype=np.float64)
    if power.ndim != 2 or min(power.shape) <= 0 or np.any(~np.isfinite(power)) or np.any(power < 0.0):
        raise ValueError("dpca_power must be a finite nonnegative two-dimensional map")
    doppler_guard, range_guard = (int(value) for value in guard_radius)
    doppler_training_radius = int(doppler_training_radius)
    range_training_radius = int(range_training_radius)
    if min(doppler_guard, range_guard) < 0 or min(doppler_training_radius, range_training_radius) <= 0:
        raise ValueError("training radii must be positive and guard radii nonnegative")
    if doppler_training_radius <= doppler_guard or range_training_radius <= range_guard:
        raise ValueError("training radii must extend beyond the guard region")

    height, width = power.shape
    def range_window_sum(values: np.ndarray, radius: int) -> np.ndarray:
        window = 2 * radius + 1
        padded = np.pad(values, ((0, 0), (radius, radius)), mode="constant")
        cumulative = np.cumsum(padded, axis=1, dtype=np.float64)
        cumulative = np.pad(cumulative, ((0, 0), (1, 0)), mode="constant")
        return cumulative[:, window:] - cumulative[:, :-window]

    def doppler_window_sum(values: np.ndarray, radius: int) -> np.ndarray:
        total = np.zeros_like(values)
        for offset in range(-radius, radius + 1):
            total += np.roll(values, shift=-offset, axis=0)
        return total

    outer_sum = doppler_window_sum(range_window_sum(power, range_training_radius), doppler_training_radius)
    guard_sum = doppler_window_sum(range_window_sum(power, range_guard), doppler_guard)
    reference_sum = outer_sum - guard_sum

    range_axis = np.arange(width)
    outer_range_count = np.zeros(width, dtype=np.int32)
    guard_range_count = np.zeros(width, dtype=np.int32)
    for offset in range(-range_training_radius, range_training_radius + 1):
        outer_range_count += ((range_axis + offset >= 0) & (range_axis + offset < width)).astype(np.int32)
    for offset in range(-range_guard, range_guard + 1):
        guard_range_count += ((range_axis + offset >= 0) & (range_axis + offset < width)).astype(np.int32)
    reference_count_by_range = (
        (2 * doppler_training_radius + 1) * outer_range_count
        - (2 * doppler_guard + 1) * guard_range_count
    )
    reference_count = np.broadcast_to(reference_count_by_range, power.shape).copy()
    reference_mean = np.divide(
        reference_sum,
        reference_count,
        out=np.zeros_like(reference_sum),
        where=reference_count > 0,
    )
    score = np.divide(power, reference_mean, out=np.zeros_like(power), where=reference_mean > 0)
    return score, reference_count


def ca_cfar_alpha(reference_count: int | np.ndarray, pfa: float) -> float | np.ndarray:
    """CA-CFAR square-law alpha for independent exponential reference cells."""
    count = np.asarray(reference_count, dtype=np.float64)
    if count.size == 0 or np.any(~np.isfinite(count)) or np.any(count <= 0.0):
        raise ValueError("reference_count must be positive and finite")
    if not np.isfinite(pfa) or not 0.0 < pfa < 1.0:
        raise ValueError("pfa must lie strictly between zero and one")
    alpha = count * np.expm1(-np.log(float(pfa)) / count)
    return float(alpha) if alpha.ndim == 0 else alpha


def threshold_from_calibration(scores: np.ndarray, pfa: float) -> float:
    """Fit a conservative empirical threshold using the higher sample quantile."""
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if values.size == 0 or np.any(~np.isfinite(values)):
        raise ValueError("calibration scores must be a nonempty finite vector")
    if not np.isfinite(pfa) or not 0.0 < pfa < 1.0:
        raise ValueError("pfa must lie strictly between zero and one")
    return float(np.quantile(values, 1.0 - float(pfa), method="higher"))


def mlp_parameter_count(input_features: int = 36, hidden_units: int = 16) -> int:
    """Count weights and biases for the fixed one-hidden-layer binary MLP."""
    inputs = int(input_features)
    hidden = int(hidden_units)
    if inputs <= 0 or hidden <= 0:
        raise ValueError("input_features and hidden_units must be positive")
    return inputs * hidden + hidden + hidden + 1


@dataclass
class FittedPatchMLP:
    scaler: StandardScaler
    model: MLPClassifier

    @property
    def parameter_count(self) -> int:
        return int(sum(weight.size for weight in self.model.coefs_) + sum(bias.size for bias in self.model.intercepts_))

    def score_map(self, feature_maps: np.ndarray) -> np.ndarray:
        patches = all_cut_patches(feature_maps)
        scores = self.model.predict_proba(self.scaler.transform(patches))[:, 1]
        return scores.reshape(np.asarray(feature_maps).shape[1:])

    def score_patches(self, patches: np.ndarray) -> np.ndarray:
        values = np.asarray(patches, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != 36:
            raise ValueError("patches must have shape (examples,36)")
        return self.model.predict_proba(self.scaler.transform(values))[:, 1]


def fit_patch_mlp(
    samples: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int = 8808,
    hidden_units: int = 16,
    epochs: int = 40,
    batch_size: int = 1024,
    learning_rate: float = 1e-3,
    alpha: float = 1e-4,
) -> FittedPatchMLP:
    """Fit one standardized fixed-budget MLP on already balanced training patches."""
    values = np.asarray(samples, dtype=np.float32)
    target = np.asarray(labels, dtype=np.int64).reshape(-1)
    if values.ndim != 2 or values.shape[0] != target.size or values.shape[1] != 36:
        raise ValueError("samples must have shape (examples,36) and match labels")
    if target.size == 0 or set(np.unique(target)) != {0, 1} or np.any(~np.isfinite(values)):
        raise ValueError("training requires finite samples from both binary classes")
    scaler = StandardScaler(copy=True)
    standardized = scaler.fit_transform(values).astype(np.float32, copy=False)
    model = MLPClassifier(
        hidden_layer_sizes=(int(hidden_units),),
        activation="relu",
        solver="adam",
        alpha=float(alpha),
        batch_size=int(batch_size),
        learning_rate_init=float(learning_rate),
        max_iter=int(epochs),
        shuffle=True,
        random_state=int(seed),
        tol=0.0,
        n_iter_no_change=int(epochs) + 1,
        early_stopping=False,
        verbose=False,
    )
    model.fit(standardized, target)
    return FittedPatchMLP(scaler=scaler, model=model)
