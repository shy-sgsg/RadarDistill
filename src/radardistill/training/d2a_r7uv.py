"""On-demand U1 paired scenes and truth-only dense detection loss."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from radardistill.evaluation.d2a_r7d import make_no_clutter_pair
from radardistill.simulation.d2a import generate_d2a_paired_batch


@dataclass(frozen=True)
class U1PairedBatch:
    scene_ids: list[str]
    snr_db: np.ndarray
    iq_h0: np.ndarray
    iq_h1: np.ndarray
    target_range_cell: np.ndarray
    target_doppler_hz: np.ndarray
    target_radial_velocity_mps: np.ndarray


def generate_u1_pair_batch(
    source_config: dict[str, Any],
    batch_plan: dict[str, Any],
    *,
    velocity_interval_mps: tuple[float, float] = (-15.0, 15.0),
    velocity_child_index: int = 3,
    discarded_clutter_scatterer_count: int = 1,
) -> U1PairedBatch:
    """Replay one registered U1 H0/H1 base-scene batch without persisting IQ."""
    try:
        seed = int(batch_plan["batch_seed"])
        scene_ids = [str(value) for value in batch_plan["scene_ids"]]
        snr_db = np.asarray(batch_plan["snr_db"], dtype=np.float64)
        count = int(batch_plan.get("count", len(scene_ids)))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("U1 batch plan must contain seed, scene IDs, count, and SNR values") from exc
    if count <= 0 or len(scene_ids) != count or snr_db.shape != (count,):
        raise ValueError("U1 batch count, scene IDs, and SNR values must align")
    if len(set(scene_ids)) != count or not np.isfinite(snr_db).all():
        raise ValueError("U1 scene IDs must be unique and SNR values finite")
    if not np.isfinite(velocity_interval_mps).all() or velocity_interval_mps[0] >= velocity_interval_mps[1]:
        raise ValueError("target velocity interval must be increasing and finite")
    if velocity_child_index != 3:
        raise ValueError("U1 target velocity SeedSequence child is frozen at index 3")
    if discarded_clutter_scatterer_count != 1:
        raise ValueError("U1 discarded clutter scatterer count is frozen at one")

    generator_config = copy.deepcopy(source_config)
    generator_config["clutter"]["scatterer_count"] = discarded_clutter_scatterer_count
    velocity_child = np.random.SeedSequence(seed).spawn(4)[velocity_child_index]
    velocity = np.random.default_rng(velocity_child).uniform(
        float(velocity_interval_mps[0]), float(velocity_interval_mps[1]), size=count
    )
    generated = generate_d2a_paired_batch(
        count,
        seed,
        snr_db,
        0.0,
        generator_config,
        scenario_id="separated",
        target_radial_velocity_mps=velocity,
    )
    iq_h0, iq_h1 = make_no_clutter_pair(generated)
    expected_h1 = np.asarray(generated.noise_iq + generated.target_signal_iq, dtype=np.complex64)
    if not np.array_equal(iq_h0, generated.noise_iq) or not np.array_equal(iq_h1, expected_h1):
        raise RuntimeError("U1 paired data failed common-noise reconstruction")
    if [str(value) for value in generated.base_scene_id] != scene_ids:
        raise RuntimeError("U1 generator scene IDs differ from the frozen batch plan")
    if not np.array_equal(np.asarray(generated.snr_db, dtype=np.float64), snr_db):
        raise RuntimeError("U1 generator SNR values differ from the frozen batch plan")
    return U1PairedBatch(
        scene_ids=scene_ids,
        snr_db=np.asarray(generated.snr_db, dtype=np.float64),
        iq_h0=iq_h0,
        iq_h1=iq_h1,
        target_range_cell=np.asarray(generated.truth_target_range_cell, dtype=np.float64),
        target_doppler_hz=np.asarray(generated.truth_target_doppler_hz, dtype=np.float64),
        target_radial_velocity_mps=np.asarray(generated.truth_target_radial_velocity_mps, dtype=np.float64),
    )


def _per_cpi_masked_mean(values: torch.Tensor, mask: torch.Tensor, term_name: str) -> torch.Tensor:
    denominators = mask.sum(dim=(-2, -1))
    if torch.any(denominators == 0):
        raise ValueError(f"{term_name} has a CPI with no valid CUTs")
    per_cpi = (values * mask.to(dtype=values.dtype)).sum(dim=(-2, -1)) / denominators.to(dtype=values.dtype)
    return per_cpi.mean()


def truth_only_dense_loss(
    logits_h0: torch.Tensor,
    logits_h1: torch.Tensor,
    target_doppler_index: torch.Tensor | np.ndarray,
    target_range_index: torch.Tensor | np.ndarray,
    *,
    valid_cut_mask: torch.Tensor | np.ndarray | None = None,
) -> dict[str, torch.Tensor]:
    """Compute the registered H0/H1 truth-only loss; no teacher or SNR input."""
    if logits_h0.ndim != 3 or logits_h1.shape != logits_h0.shape:
        raise ValueError("H0 and H1 logits must share [B,D,R] shape")
    if not torch.is_floating_point(logits_h0) or not torch.is_floating_point(logits_h1):
        raise ValueError("dense logits must be floating-point tensors")
    if not torch.isfinite(logits_h0).all() or not torch.isfinite(logits_h1).all():
        raise ValueError("dense logits must be finite")
    batch_size, n_doppler, n_range = logits_h0.shape
    if batch_size <= 0 or n_doppler <= 0 or n_range <= 1:
        raise ValueError("dense logits must have positive dimensions and at least two CUTs")

    target_doppler = torch.as_tensor(target_doppler_index, dtype=torch.long, device=logits_h1.device)
    target_range = torch.as_tensor(target_range_index, dtype=torch.long, device=logits_h1.device)
    if target_doppler.shape != (batch_size,) or target_range.shape != (batch_size,):
        raise ValueError("one target Doppler/range index is required per H1 CPI")
    if torch.any((target_doppler < 0) | (target_doppler >= n_doppler)):
        raise ValueError("target Doppler index is outside the dense map")
    if torch.any((target_range < 0) | (target_range >= n_range)):
        raise ValueError("target range index is outside the dense map")

    if valid_cut_mask is None:
        valid = torch.ones_like(logits_h0, dtype=torch.bool)
    else:
        valid = torch.as_tensor(valid_cut_mask, dtype=torch.bool, device=logits_h0.device)
        if valid.shape == (n_doppler, n_range):
            valid = valid.unsqueeze(0).expand(batch_size, -1, -1)
        if valid.shape != logits_h0.shape:
            raise ValueError("valid CUT mask must have [D,R] or [B,D,R] shape")
    rows = torch.arange(batch_size, device=logits_h1.device)
    if torch.any(~valid[rows, target_doppler, target_range]):
        raise ValueError("the H1 target CUT must be valid")
    target_mask = torch.zeros_like(valid)
    target_mask[rows, target_doppler, target_range] = True
    h1_background_mask = valid & ~target_mask

    h0_elementwise = F.binary_cross_entropy_with_logits(
        logits_h0, torch.zeros_like(logits_h0), reduction="none"
    )
    h0_background = _per_cpi_masked_mean(h0_elementwise, valid, "H0 background")
    positive_logits = logits_h1[rows, target_doppler, target_range]
    h1_target_positive = F.binary_cross_entropy_with_logits(
        positive_logits, torch.ones_like(positive_logits), reduction="mean"
    )
    h1_elementwise = F.binary_cross_entropy_with_logits(
        logits_h1, torch.zeros_like(logits_h1), reduction="none"
    )
    h1_background = _per_cpi_masked_mean(h1_elementwise, h1_background_mask, "H1 background")
    total = 0.5 * h0_background + 0.25 * h1_target_positive + 0.25 * h1_background
    return {
        "total": total,
        "h0_background": h0_background,
        "h1_target_positive": h1_target_positive,
        "h1_background": h1_background,
    }
