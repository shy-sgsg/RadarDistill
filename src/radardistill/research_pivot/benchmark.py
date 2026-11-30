"""Synthetic civilian sensor benchmark and fixed evaluation utilities.

The fallback benchmark represents a multi-sensor condition-monitoring problem.
It is synthetic and is not a substitute for public or operational sensor data.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss

SENSOR_NAMES = ("pressure_kpa", "bearing_temp_c", "flow_l_min", "vibration_mm_s")
SENSOR_RATES_HZ = {name: 1.0 for name in SENSOR_NAMES}
LABEL_NAMES = {0: "stable", 1: "single_component_fault", 2: "compound_fault"}
N_RUNS = 120
CYCLES_PER_RUN = 20
SAMPLES_PER_CYCLE = 60
DATA_SEED = 20261130
SPLIT_SEED = 20261201
SPLIT_COUNTS = {"train": 84, "validation": 18, "test": 18}


@dataclass(frozen=True)
class Dataset:
    signals: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    sample_ids: np.ndarray


def generate_synthetic_cycles(seed: int = DATA_SEED) -> Dataset:
    """Generate 2,400 labelled 60-second cycles from four physical sensors.

    Two latent component stresses determine the target: zero threshold crossings
    is stable, one is a single-component fault, and two is a compound fault.
    A run-specific calibration offset induces within-run dependence, so runs are
    the split unit. Raw sensor samples contain a nuisance operating load and
    measurement noise. The latent variables, run ID, and cycle index are not
    returned as model features.
    """
    rng = np.random.default_rng(seed)
    n = N_RUNS * CYCLES_PER_RUN
    group_ids = np.repeat(np.arange(N_RUNS, dtype=np.int32), CYCLES_PER_RUN)
    run_offset = rng.normal(0.0, 0.12, size=(N_RUNS, 2))
    latent = rng.normal(0.0, 1.0, size=(n, 2)) + run_offset[group_ids]
    stress_a, stress_b = latent[:, 0], latent[:, 1]
    exceed_a = np.abs(stress_a) > 0.75
    exceed_b = np.abs(stress_b) > 0.75
    labels = (exceed_a.astype(np.int8) + exceed_b.astype(np.int8)).astype(np.int64)

    load = rng.normal(0.0, 1.0, size=n)
    t = np.linspace(0.0, 1.0, SAMPLES_PER_CYCLE, endpoint=False, dtype=np.float32)
    sin1 = np.sin(2.0 * np.pi * t)[None, :]
    cos1 = np.cos(2.0 * np.pi * t)[None, :]
    sin2 = np.sin(4.0 * np.pi * t)[None, :]
    noise = rng.normal(0.0, 1.0, size=(n, len(SENSOR_NAMES), SAMPLES_PER_CYCLE))
    signals = np.empty((n, len(SENSOR_NAMES), SAMPLES_PER_CYCLE), dtype=np.float32)
    signals[:, 0, :] = (
        100.0 + 7.0 * stress_a[:, None] + 3.0 * load[:, None]
        + 0.8 * sin1 + 0.65 * noise[:, 0, :]
    )
    signals[:, 1, :] = (
        50.0 + 4.0 * stress_b[:, None] + 1.2 * load[:, None]
        + 0.35 * t[None, :] + 0.5 * noise[:, 1, :]
    )
    signals[:, 2, :] = (
        25.0 + 2.5 * (stress_a + stress_b)[:, None] + 2.0 * load[:, None]
        + 0.7 * cos1 + 0.55 * noise[:, 2, :]
    )
    signals[:, 3, :] = (
        1.5 + 0.7 * (stress_a - stress_b)[:, None] + 0.4 * np.abs(load[:, None])
        + 0.25 * sin2 + 0.35 * noise[:, 3, :]
    )
    return Dataset(
        signals=signals.astype(np.float32, copy=False),
        labels=labels,
        groups=group_ids,
        sample_ids=np.arange(n, dtype=np.int32),
    )


def engineer_features(signals: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Summarize each measured channel using mean, SD, slope, and range."""
    if signals.ndim != 3 or signals.shape[1] != len(SENSOR_NAMES):
        raise ValueError(f"expected (cycles, {len(SENSOR_NAMES)}, samples), got {signals.shape}")
    n, _, m = signals.shape
    t = np.linspace(-0.5, 0.5, m, dtype=np.float64)
    denom = float(np.dot(t, t))
    means = signals.mean(axis=2)
    stds = signals.std(axis=2, ddof=1)
    slopes = np.einsum("nct,t->nc", signals - means[:, :, None], t) / denom
    ranges = signals.max(axis=2) - signals.min(axis=2)
    blocks = (means, stds, slopes, ranges)
    names = [f"{sensor}_{stat}" for sensor in SENSOR_NAMES for stat in ("mean", "std", "slope", "range")]
    # Keep each sensor's four summaries adjacent and aligned with feature names.
    x = np.stack([np.column_stack([a[:, j] for a in blocks]) for j in range(len(SENSOR_NAMES))], axis=1).reshape(n, -1)
    return x.astype(np.float64), names


def make_group_splits(groups: np.ndarray, seed: int = SPLIT_SEED) -> dict[int, str]:
    """Assign whole independent runs to train/validation/test deterministically."""
    unique = np.unique(groups)
    expected = sum(SPLIT_COUNTS.values())
    if len(unique) != expected:
        raise ValueError(f"expected {expected} runs, got {len(unique)}")
    order = np.random.default_rng(seed).permutation(unique)
    bounds = (SPLIT_COUNTS["train"], SPLIT_COUNTS["train"] + SPLIT_COUNTS["validation"])
    assignment: dict[int, str] = {}
    for i, group in enumerate(order):
        split = "train" if i < bounds[0] else "validation" if i < bounds[1] else "test"
        assignment[int(group)] = split
    return assignment


def expected_calibration_error(y: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> float:
    confidence = probabilities.max(axis=1)
    prediction = probabilities.argmax(axis=1)
    correct = prediction == y
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        mask = (confidence >= edges[i]) & (confidence < edges[i + 1])
        if i == bins - 1:
            mask |= confidence == 1.0
        if np.any(mask):
            ece += float(mask.mean()) * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
    return ece


def classification_metrics(y: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    classes = np.arange(len(LABEL_NAMES))
    prediction = probabilities.argmax(axis=1)
    cm = confusion_matrix(y, prediction, labels=classes)
    denominator = cm.sum(axis=1)
    recalls = np.divide(np.diag(cm), denominator, out=np.zeros_like(denominator, dtype=float), where=denominator > 0)
    one_hot = np.eye(len(classes), dtype=float)[y]
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, prediction)),
        "macro_f1": float(f1_score(y, prediction, labels=classes, average="macro", zero_division=0)),
        "class_recall": {LABEL_NAMES[int(c)]: float(recalls[c]) for c in classes},
        "confusion_matrix": cm.tolist(),
        "nll": float(log_loss(y, probabilities, labels=classes)),
        "multiclass_brier": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
        "top_label_ece_10": expected_calibration_error(y, probabilities, bins=10),
    }
