"""Frozen U4 schedule, replay-order, extension, and CUDA preflight helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from statistics import median
from typing import Any

import numpy as np
import torch


def cosine_learning_rate(
    update: int,
    *,
    start_lr: float,
    end_lr: float,
    horizon_updates: int,
) -> float:
    """Cosine rate indexed by 1-based update over the frozen full horizon."""
    if isinstance(update, bool) or not isinstance(update, int):
        raise ValueError("update must be an integer")
    if isinstance(horizon_updates, bool) or not isinstance(horizon_updates, int) or horizon_updates < 2:
        raise ValueError("horizon_updates must be an integer of at least two")
    if not 1 <= update <= horizon_updates:
        raise ValueError("update must lie in [1, horizon_updates]")
    if not math.isfinite(start_lr) or not math.isfinite(end_lr) or start_lr <= 0 or end_lr <= 0:
        raise ValueError("learning-rate endpoints must be finite and positive")
    if end_lr > start_lr:
        raise ValueError("end_lr must not exceed start_lr")
    progress = (update - 1) / (horizon_updates - 1)
    return end_lr + 0.5 * (start_lr - end_lr) * (1.0 + math.cos(math.pi * progress))


def build_update_batch_order(*, batch_count: int, update_count: int, seed: int) -> list[int]:
    """Shuffle registered training batches per traversal with a shared fixed seed."""
    if isinstance(batch_count, bool) or not isinstance(batch_count, int) or batch_count <= 0:
        raise ValueError("batch_count must be a positive integer")
    if isinstance(update_count, bool) or not isinstance(update_count, int) or update_count <= 0:
        raise ValueError("update_count must be a positive integer")
    rng = np.random.default_rng(int(seed))
    order: list[int] = []
    while len(order) < update_count:
        order.extend(int(index) for index in rng.permutation(batch_count))
    return order[:update_count]


def decide_synchronized_extension(
    validation_by_model: Mapping[str, Mapping[int, float]],
    *,
    previous_updates: Sequence[int],
    recent_updates: Sequence[int],
    relative_improvement_threshold: float,
) -> dict[str, Any]:
    """Apply the frozen two-window validation rule; any model extends both."""
    if set(validation_by_model) != {"U-RawDense", "U-FFTDense"}:
        raise ValueError("validation_by_model must contain both registered models exactly")
    if len(previous_updates) != 5 or len(recent_updates) != 5:
        raise ValueError("extension rule requires exactly five values in each frozen window")
    if not math.isfinite(relative_improvement_threshold) or relative_improvement_threshold < 0:
        raise ValueError("relative_improvement_threshold must be finite and nonnegative")
    model_results: dict[str, dict[str, float | bool]] = {}
    for model_id, history in validation_by_model.items():
        try:
            previous = [float(history[int(update)]) for update in previous_updates]
            recent = [float(history[int(update)]) for update in recent_updates]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{model_id} is missing a frozen extension-window validation loss") from exc
        if any(not math.isfinite(value) or value <= 0 for value in (*previous, *recent)):
            raise ValueError(f"{model_id} extension-window losses must be finite and positive")
        previous_median = float(median(previous))
        recent_median = float(median(recent))
        improvement = (previous_median - recent_median) / previous_median
        above_threshold = improvement > relative_improvement_threshold and not math.isclose(
            improvement,
            relative_improvement_threshold,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        model_results[str(model_id)] = {
            "previous_median": previous_median,
            "recent_median": recent_median,
            "relative_improvement": improvement,
            "triggers_extension": above_threshold,
        }
    return {
        "extend_both": any(bool(result["triggers_extension"]) for result in model_results.values()),
        "models": model_results,
    }



def verify_replayed_truth(batch: Any, plan: Mapping[str, Any], *, atol: float = 1e-12) -> None:
    """Reject any U4 replay whose continuous H1 truth differs from U1 metadata."""
    records = plan.get("h1_truth_records")
    if not isinstance(records, list) or len(records) != len(batch.scene_ids):
        raise RuntimeError("U4 registered batch must contain one U1 truth record per scene")
    for field, observed in (
        ("target_range_cell", batch.target_range_cell),
        ("target_doppler_hz", batch.target_doppler_hz),
        ("target_radial_velocity_mps", batch.target_radial_velocity_mps),
    ):
        expected = np.asarray([record[field] for record in records], dtype=np.float64)
        actual = np.asarray(observed, dtype=np.float64)
        if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=0.0, atol=atol):
            raise RuntimeError(f"U4 replayed {field} differs from the frozen U1 truth manifest")

def require_aisar_cuda0(*, expected_name_fragment: str, torch_module: Any = torch) -> dict[str, Any]:
    """Require a usable CUDA:0 with the expected GPU; never return a CPU device."""
    if not expected_name_fragment.strip():
        raise ValueError("expected_name_fragment must be nonempty")
    if not torch_module.cuda.is_available():
        raise RuntimeError("required CUDA device cuda:0 is unavailable")
    if int(torch_module.cuda.device_count()) < 1:
        raise RuntimeError("required CUDA device cuda:0 is unavailable (device count is zero)")
    torch_module.cuda.set_device(0)
    name = str(torch_module.cuda.get_device_name(0))
    if expected_name_fragment.casefold() not in name.casefold():
        raise RuntimeError(
            f"cuda:0 GPU mismatch: expected {expected_name_fragment!r}, observed {name!r}"
        )
    properties = torch_module.cuda.get_device_properties(0)
    free_bytes, total_bytes = torch_module.cuda.mem_get_info(0)
    probe = torch_module.zeros((1,), dtype=torch_module.float32, device="cuda:0")
    _ = float(probe.sum().item())
    torch_module.cuda.synchronize(0)
    del probe
    return {
        "device": "cuda:0",
        "gpu_name": name,
        "compute_capability": [int(properties.major), int(properties.minor)],
        "device_total_memory_bytes": int(properties.total_memory),
        "cuda_free_memory_bytes_before_probe": int(free_bytes),
        "cuda_total_memory_bytes": int(total_bytes),
        "torch_version": str(torch_module.__version__),
        "torch_cuda_build": str(torch_module.version.cuda),
    }
