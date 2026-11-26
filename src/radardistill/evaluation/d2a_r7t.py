"""Protocol, physics diagnostics, and scene-cluster statistics for D2-A-R7-T."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.stats import beta as beta_distribution

from radardistill.d2a_dense_detection import (
    DenseDetectionResult,
    physical_grid,
    run_ca_cfar_dense,
    run_fft_dense,
)
from radardistill.evaluation.d2a_r7_metrics import (
    dense_h0_summary,
    exact_binomial_upper,
    sparse_h0_summary,
)
from radardistill.evaluation.d2a_r7d import (
    calibrate_score_threshold,
    make_no_clutter_pair,
    summarize_parameter_errors,
)
from radardistill.simulation.d2a import generate_d2a_paired_batch


def _snr_key(value: Any) -> str:
    return f"{float(value):.1f}"


def _target_key(value: float) -> str:
    if value in (0.01, 0.001):
        return f"{value:.0e}"
    return f"{value:.1e}"


def _positive_count(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def build_seed_manifest(config: dict[str, Any]) -> dict[str, Any]:
    """Expand frozen split/SNR seed ranges and reject overlap before generation."""
    try:
        experiment_id = str(config["experiment"]["id"])
        snr_source = config.get("data", config.get("physics", {}))
        snr_values = [float(value) for value in snr_source["snr_db"]]
        splits = config["splits"]
        counts = splits["counts_per_snr"]
        bases = splits["seed_base_by_split"]
        snr_stride = _positive_count(splits["snr_seed_stride"], "snr_seed_stride")
        split_stride = _positive_count(splits["split_seed_stride"], "split_seed_stride")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("config is missing a valid split seed schedule") from exc
    if not snr_values or len(set(snr_values)) != len(snr_values):
        raise ValueError("data.snr_db must contain distinct conditions")
    if set(counts) != set(bases):
        raise ValueError("every split must have exactly one seed base")
    if len(set(int(value) for value in bases.values())) != len(bases):
        raise ValueError("split seed bases must be distinct")

    ranges: list[tuple[int, int, str, str]] = []
    output_splits: dict[str, Any] = {}
    total = 0
    for split_index, (split_name, count_value) in enumerate(counts.items()):
        count = _positive_count(count_value, f"{split_name} count_per_snr")
        base = int(bases[split_name])
        if base < 0 or count > snr_stride:
            raise ValueError("seed bases must be nonnegative and each split count must fit its SNR stride")
        by_snr: dict[str, Any] = {}
        for snr_index, snr in enumerate(snr_values):
            start = base + snr_index * snr_stride
            end = start + count - 1
            by_snr[_snr_key(snr)] = {
                "count": count,
                "first_seed": start,
                "last_seed": end,
                "snr_db": snr,
            }
            ranges.append((start, end, split_name, _snr_key(snr)))
            total += count
        output_splits[split_name] = {
            "count_per_snr": count,
            "seed_base": base,
            "by_snr": by_snr,
        }

    ordered = sorted(ranges)
    if any(left[1] >= right[0] for left, right in zip(ordered, ordered[1:])):
        raise ValueError("formal split/SNR scene seed ranges overlap")
    if split_stride < max(counts.values()) * len(snr_values):
        raise ValueError("split_seed_stride is too small to reserve disjoint blocks")
    return {
        "experiment_id": experiment_id,
        "snr_db": snr_values,
        "formal_cpi_total": int(total),
        "splits": output_splits,
        "scene_identity_template": str(splits.get("scene_identity", "d2a-scene-{batch_seed}-{index}")),
        "split_independence_check": "PASS",
        "seed_range_count": len(ranges),
    }


def _score_strata(scores_by_snr: dict[Any, Any], valid_mask: Any) -> tuple[dict[str, np.ndarray], np.ndarray]:
    mask = np.asarray(valid_mask, dtype=bool)
    if mask.ndim != 2 or not np.any(mask):
        raise ValueError("valid_mask must be a nonempty [doppler,range] mask")
    normalized: dict[str, np.ndarray] = {}
    for snr, raw in scores_by_snr.items():
        key = _snr_key(snr)
        scores = np.asarray(raw, dtype=np.float64)
        if scores.ndim == 2:
            scores = scores[None, ...]
        if scores.ndim != 3 or scores.shape[1:] != mask.shape or scores.shape[0] == 0:
            raise ValueError(f"scores for SNR {key} must have shape [scenes,doppler,range]")
        if not np.isfinite(scores).all():
            raise ValueError(f"scores for SNR {key} must be finite")
        if key in normalized:
            raise ValueError(f"duplicate SNR key {key}")
        normalized[key] = scores
    if not normalized:
        raise ValueError("at least one SNR stratum is required")
    return normalized, mask


def calibrate_dense_thresholds(
    calibration_scores_by_snr: dict[Any, Any],
    valid_cut_mask: Any,
    *,
    target_pfas: tuple[float, ...] = (0.01, 0.001),
) -> dict[str, Any]:
    """Fit only from H0-CAL maps using a single pooled and per-SNR threshold."""
    scores, mask = _score_strata(calibration_scores_by_snr, valid_cut_mask)
    targets = tuple(float(value) for value in target_pfas)
    if not targets or any(not 0.0 < value < 1.0 for value in targets):
        raise ValueError("target_pfas must contain values strictly between zero and one")
    if len(set(targets)) != len(targets):
        raise ValueError("target_pfas must be distinct")
    global_population = np.concatenate([value[:, mask].reshape(-1) for value in scores.values()])
    global_thresholds: dict[str, float] = {}
    condition_thresholds: dict[str, dict[str, float]] = {}
    for target in targets:
        target_key = _target_key(target)
        global_thresholds[target_key] = calibrate_score_threshold(global_population, target)
        condition_thresholds[target_key] = {
            snr: calibrate_score_threshold(values[:, mask].reshape(-1), target)
            for snr, values in scores.items()
        }
    return {
        "calibration_source": "H0-CALIBRATION only",
        "quantile_method": "higher",
        "comparator": "strict_greater_than",
        "global_fixed_threshold": global_thresholds,
        "condition_known_diagnostic": {
            snr: {target_key: condition_thresholds[target_key][snr] for target_key in global_thresholds}
            for snr in scores
        },
        "calibration_scenes_by_snr": {snr: int(len(values)) for snr, values in scores.items()},
        "valid_cuts_per_scene": int(mask.sum()),
    }


def wrap_doppler_error(predicted_hz: Any, truth_hz: Any, prf_hz: float) -> np.ndarray | float:
    """Return signed Doppler error in the half-open PRF interval [-PRF/2, PRF/2)."""
    if not np.isfinite(prf_hz) or prf_hz <= 0.0:
        raise ValueError("prf_hz must be positive and finite")
    predicted = np.asarray(predicted_hz, dtype=np.float64)
    truth = np.asarray(truth_hz, dtype=np.float64)
    if np.any(~np.isfinite(predicted)) or np.any(~np.isfinite(truth)):
        raise ValueError("Doppler values must be finite")
    error = np.remainder(predicted - truth + prf_hz / 2.0, prf_hz) - prf_hz / 2.0
    return float(error) if error.ndim == 0 else error


def _cluster_bootstrap_ci(
    values_by_stratum: dict[str, np.ndarray],
    *,
    confidence: float,
    seed: int,
    replicates: int,
) -> list[float] | None:
    arrays = [np.asarray(value, dtype=np.float64) for value in values_by_stratum.values()]
    total = sum(array.size for array in arrays)
    if total == 0 or sum(float(np.sum(array)) for array in arrays) == 0.0:
        return None
    rng = np.random.default_rng(int(seed))
    bootstrap = np.empty(replicates, dtype=np.float64)
    alpha = 1.0 - confidence
    for start in range(0, replicates, 128):
        size = min(128, replicates - start)
        aggregate = np.zeros(size, dtype=np.float64)
        for array in arrays:
            indices = rng.integers(0, array.size, size=(size, array.size))
            aggregate += np.mean(array[indices], axis=1) * (array.size / total)
        bootstrap[start : start + size] = aggregate
    return [
        float(np.quantile(bootstrap, alpha / 2.0)),
        float(np.quantile(bootstrap, 1.0 - alpha / 2.0)),
    ]


def summarize_h0_strata(
    scores_by_snr: dict[Any, Any],
    thresholds_by_snr: dict[Any, float],
    valid_cut_mask: Any,
    *,
    random_cut_seed: int,
    bootstrap_seed: int = 1707,
    bootstrap_replicates: int = 2000,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Summarize H0 by SNR and pooled mixture without pretending cells are independent."""
    scores, mask = _score_strata(scores_by_snr, valid_cut_mask)
    thresholds = {_snr_key(snr): float(value) for snr, value in thresholds_by_snr.items()}
    if set(scores) != set(thresholds):
        raise ValueError("each H0 SNR stratum must have exactly one frozen threshold")
    if bootstrap_replicates <= 0 or not 0.0 < confidence < 1.0:
        raise ValueError("bootstrap settings are invalid")
    valid_count = int(mask.sum())
    per_snr: dict[str, Any] = {}
    false_maps: dict[str, np.ndarray] = {}
    false_counts: dict[str, np.ndarray] = {}
    random_events: dict[str, np.ndarray] = {}
    valid_flat = np.flatnonzero(mask.reshape(-1))
    for index, (snr, values) in enumerate(scores.items()):
        threshold = thresholds[snr]
        if not np.isfinite(threshold):
            raise ValueError("thresholds must be finite")
        events = (values > threshold) & mask[None, :, :]
        false_maps[snr] = events
        counts = events.reshape(len(events), -1).sum(axis=1).astype(np.int64)
        false_counts[snr] = counts
        per_snr[snr] = dense_h0_summary(
            values,
            threshold,
            mask,
            random_cut_seed=int(random_cut_seed) + index * 1009,
            comparison="greater_than",
            confidence=confidence,
            bootstrap_seed=int(bootstrap_seed) + index * 1009,
            bootstrap_replicates=bootstrap_replicates,
        )
        random_rng = np.random.default_rng(int(random_cut_seed) + index * 1009)
        selected = valid_flat[random_rng.integers(0, len(valid_flat), size=len(values))]
        random_events[snr] = events.reshape(len(events), -1)[np.arange(len(events)), selected].astype(np.float64)

    total_scenes = sum(len(values) for values in scores.values())
    total_valid = total_scenes * valid_count
    total_false = sum(int(counts.sum()) for counts in false_counts.values())
    total_cpi_false = sum(int(np.count_nonzero(counts)) for counts in false_counts.values())
    rates_by_stratum = {
        snr: counts.astype(np.float64) / valid_count for snr, counts in false_counts.items()
    }
    pooled_ci = _cluster_bootstrap_ci(
        rates_by_stratum,
        confidence=confidence,
        seed=bootstrap_seed + 1,
        replicates=bootstrap_replicates,
    )
    random_n_false = sum(int(events.sum()) for events in random_events.values())
    random_ci = _cluster_bootstrap_ci(
        random_events,
        confidence=confidence,
        seed=bootstrap_seed + 2,
        replicates=bootstrap_replicates,
    )

    alpha_per_fixed_cut = (1.0 - confidence) / (len(scores) * valid_count)
    fixed_cut_counts = np.zeros(mask.size, dtype=np.int64)
    fixed_cut_upper_max = 0.0
    for snr, events in false_maps.items():
        stratum_counts = events.reshape(len(events), -1).sum(axis=0).astype(np.int64)
        fixed_cut_counts += stratum_counts
        n_scenes = len(events)
        upper = np.ones(stratum_counts.shape, dtype=np.float64)
        not_all = stratum_counts < n_scenes
        upper[not_all] = beta_distribution.ppf(
            1.0 - alpha_per_fixed_cut,
            stratum_counts[not_all] + 1,
            n_scenes - stratum_counts[not_all],
        )
        fixed_cut_upper_max = max(fixed_cut_upper_max, float(np.max(upper[mask.reshape(-1)])))
    fixed_cut_mixture_pfa = fixed_cut_counts[mask.reshape(-1)] / total_scenes
    pooled = {
        "n_h0_scenes": int(total_scenes),
        "valid_cuts_per_scene": valid_count,
        "valid_cut_count": int(total_valid),
        "false_cut_count": int(total_false),
        "pfa_cell_pooled": float(total_false / total_valid),
        "pfa_cell_scene_cluster_bootstrap_ci": pooled_ci,
        "false_cpi_count": int(total_cpi_false),
        "pfa_cpi": float(total_cpi_false / total_scenes),
        "mean_false_cut_exceedances_per_cpi": float(total_false / total_scenes),
        "random_cut_mixture_n_false": int(random_n_false),
        "random_cut_mixture_pfa": float(random_n_false / total_scenes),
        "random_cut_mixture_scene_cluster_ci": random_ci,
        "random_cut_mixture_exact_interval": "NOT_APPLICABLE_MIXED_STRATA",
        "fixed_cut_mixture_pfa_min_median_max": [
            float(np.min(fixed_cut_mixture_pfa)),
            float(np.median(fixed_cut_mixture_pfa)),
            float(np.max(fixed_cut_mixture_pfa)),
        ],
        "fixed_cut_bonferroni_cp_upper_max_over_snr_and_cuts": fixed_cut_upper_max,
        "fixed_cut_family_size": int(len(scores) * valid_count),
        "confidence": float(confidence),
        "threshold_comparison": "greater_than",
    }
    return {"pooled": pooled, "per_snr": per_snr}


def summarize_h0_event_counts(
    false_cut_counts_by_snr: dict[Any, Any],
    false_candidate_counts_by_snr: dict[Any, Any],
    fixed_cut_false_counts_by_snr: dict[Any, Any],
    random_cut_false_by_snr: dict[Any, Any],
    *,
    valid_cuts_per_cpi: int,
    nominal_cells_per_cpi: int,
    bootstrap_seed: int = 1707,
    bootstrap_replicates: int = 2000,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Aggregate streamed H0 events without retaining score maps or IQ."""
    inputs = (false_cut_counts_by_snr, false_candidate_counts_by_snr,
              fixed_cut_false_counts_by_snr, random_cut_false_by_snr)
    normalized: list[dict[str, np.ndarray]] = []
    for mapping in inputs:
        values = {_snr_key(snr): np.asarray(value) for snr, value in mapping.items()}
        if not values:
            raise ValueError("each H0 count mapping must contain SNR strata")
        normalized.append(values)
    cut_counts, candidate_counts, fixed_counts, random_counts = normalized
    expected_keys = set(cut_counts)
    if any(set(mapping) != expected_keys for mapping in normalized[1:]):
        raise ValueError("all streamed H0 count mappings must share SNR strata")
    n_valid = _positive_count(valid_cuts_per_cpi, "valid_cuts_per_cpi")
    n_nominal = _positive_count(nominal_cells_per_cpi, "nominal_cells_per_cpi")
    if bootstrap_replicates <= 0 or not 0.0 < confidence < 1.0:
        raise ValueError("bootstrap settings are invalid")

    per_snr: dict[str, Any] = {}
    rates_by_snr: dict[str, np.ndarray] = {}
    candidate_rates_by_snr: dict[str, np.ndarray] = {}
    random_events_by_snr: dict[str, np.ndarray] = {}
    scene_total = 0
    total_false_cuts = 0
    total_false_cpis = 0
    total_candidates = 0
    family_size = len(expected_keys) * n_valid
    alpha_per_fixed_cut = (1.0 - confidence) / family_size
    fixed_mixture_counts = np.zeros(n_valid, dtype=np.int64)
    fixed_cut_upper_max = 0.0

    for index, snr in enumerate(sorted(expected_keys, key=float)):
        cut = np.asarray(cut_counts[snr])
        candidate = np.asarray(candidate_counts[snr])
        fixed = np.asarray(fixed_counts[snr])
        random = np.asarray(random_counts[snr])
        if cut.ndim != 1 or cut.size == 0 or candidate.shape != cut.shape or random.shape != cut.shape:
            raise ValueError(f"H0 scene counts for SNR {snr} must be matching nonempty vectors")
        if fixed.shape != (n_valid,):
            raise ValueError(f"fixed CUT counts for SNR {snr} must have {n_valid} values")
        if any(np.any(~np.isfinite(value)) or np.any(value < 0) or np.any(value != np.floor(value))
               for value in (cut, candidate, fixed, random)):
            raise ValueError("streamed H0 event counts must be finite nonnegative integers")
        cut = cut.astype(np.int64)
        candidate = candidate.astype(np.int64)
        fixed = fixed.astype(np.int64)
        random = random.astype(np.int64)
        if np.any(cut > n_valid) or np.any(candidate > cut) or np.any(random > 1):
            raise ValueError("streamed H0 event counts exceed their per-CPI denominators")
        if int(fixed.sum()) != int(cut.sum()):
            raise ValueError("per-CUT false counts must sum to per-CPI false CUT counts")
        n_scenes = int(cut.size)
        scene_total += n_scenes
        false_n = int(cut.sum())
        cpi_false = int(np.count_nonzero(cut))
        candidate_n = int(candidate.sum())
        total_false_cuts += false_n
        total_false_cpis += cpi_false
        total_candidates += candidate_n
        fixed_mixture_counts += fixed
        rates_by_snr[snr] = cut.astype(np.float64) / n_valid
        candidate_rates_by_snr[snr] = candidate.astype(np.float64)
        random_events_by_snr[snr] = random.astype(np.float64)

        pfa_by_cut = fixed.astype(np.float64) / n_scenes
        per_cut_upper = np.ones(n_valid, dtype=np.float64)
        not_all = fixed < n_scenes
        per_cut_upper[not_all] = beta_distribution.ppf(
            confidence,
            fixed[not_all] + 1,
            n_scenes - fixed[not_all],
        )
        bonf_upper = np.ones(n_valid, dtype=np.float64)
        bonf_upper[not_all] = beta_distribution.ppf(
            1.0 - alpha_per_fixed_cut,
            fixed[not_all] + 1,
            n_scenes - fixed[not_all],
        )
        cut_ci = _cluster_bootstrap_ci(
            {snr: rates_by_snr[snr]},
            confidence=confidence,
            seed=bootstrap_seed + index * 1009,
            replicates=bootstrap_replicates,
        )
        random_n = int(random.sum())
        candidate_summary = sparse_h0_summary(candidate, n_nominal)
        candidate_summary["false_candidate_count"] = candidate_n
        per_snr[snr] = {
            "n_h0_scenes": n_scenes,
            "valid_cuts_per_scene": n_valid,
            "valid_cut_count": n_scenes * n_valid,
            "false_cut_count": false_n,
            "pfa_cell_pooled": false_n / (n_scenes * n_valid),
            "pfa_cell_scene_cluster_bootstrap_ci": cut_ci,
            "false_cpi_count": cpi_false,
            "pfa_cpi": cpi_false / n_scenes,
            "pfa_cpi_one_sided_cp_upper": exact_binomial_upper(cpi_false, n_scenes, confidence),
            "mean_false_cut_exceedances_per_cpi": false_n / n_scenes,
            "random_cut_n_false": random_n,
            "random_cut_pfa": random_n / n_scenes,
            "random_cut_one_sided_cp_upper": exact_binomial_upper(random_n, n_scenes, confidence),
            "fixed_cut_pfa_min_median_max": [
                float(np.min(pfa_by_cut)), float(np.median(pfa_by_cut)), float(np.max(pfa_by_cut))
            ],
            "fixed_cut_cp_upper_max": float(np.max(per_cut_upper)),
            "fixed_cut_bonferroni_cp_upper_max_over_snr_and_cuts": float(np.max(bonf_upper)),
            "candidate": candidate_summary,
            "false_cut_exceedances_per_cpi": cut.tolist(),
            "false_candidate_counts_per_cpi": candidate.tolist(),
            "random_cut_false_per_cpi": random.tolist(),
        }
        fixed_cut_upper_max = max(fixed_cut_upper_max, float(np.max(bonf_upper)))

    if scene_total == 0:
        raise ValueError("no H0 scenes were provided")
    pooled_ci = _cluster_bootstrap_ci(
        rates_by_snr,
        confidence=confidence,
        seed=bootstrap_seed + 1,
        replicates=bootstrap_replicates,
    )
    random_ci = _cluster_bootstrap_ci(
        random_events_by_snr,
        confidence=confidence,
        seed=bootstrap_seed + 2,
        replicates=bootstrap_replicates,
    )
    candidate_ci = _cluster_bootstrap_ci(
        candidate_rates_by_snr,
        confidence=confidence,
        seed=bootstrap_seed + 3,
        replicates=bootstrap_replicates,
    )
    random_total = sum(int(value.sum()) for value in random_counts.values())
    fixed_mix_rate = fixed_mixture_counts.astype(np.float64) / scene_total
    pooled = {
        "n_h0_scenes": int(scene_total),
        "valid_cuts_per_scene": n_valid,
        "valid_cut_count": int(scene_total * n_valid),
        "false_cut_count": int(total_false_cuts),
        "pfa_cell_pooled": float(total_false_cuts / (scene_total * n_valid)),
        "pfa_cell_scene_cluster_bootstrap_ci": pooled_ci,
        "false_cpi_count": int(total_false_cpis),
        "pfa_cpi": float(total_false_cpis / scene_total),
        "mean_false_cut_exceedances_per_cpi": float(total_false_cuts / scene_total),
        "false_candidate_count": int(total_candidates),
        "candidate_scene_cluster_ci_mean_count": candidate_ci,
        "random_cut_mixture_n_false": int(random_total),
        "random_cut_mixture_pfa": float(random_total / scene_total),
        "random_cut_mixture_scene_cluster_ci": random_ci,
        "random_cut_mixture_exact_interval": "NOT_APPLICABLE_MIXED_STRATA",
        "fixed_cut_mixture_pfa_min_median_max": [
            float(np.min(fixed_mix_rate)), float(np.median(fixed_mix_rate)), float(np.max(fixed_mix_rate))
        ],
        "fixed_cut_bonferroni_cp_upper_max_over_snr_and_cuts": fixed_cut_upper_max,
        "fixed_cut_family_size": int(family_size),
        "confidence": float(confidence),
        "threshold_comparison": "greater_than",
    }
    return {"pooled": pooled, "per_snr": per_snr}


def summarize_fixed_cut_statistics(
    *,
    detector_id: str,
    threshold_mode: str,
    target_pfa_cell: float,
    false_counts_by_snr: dict[Any, Any],
    n_scenes_by_snr: dict[Any, int],
    thresholds_by_snr: dict[Any, float],
    valid_cut_mask: Any,
    doppler_axis_hz: Any,
    range_axis_cell: Any,
    range_axis: Any,
    confidence: float = 0.95,
) -> list[dict[str, Any]]:
    """Return exact per-CUT rates/CIs and a Bonferroni familywise upper bound."""
    mask = np.asarray(valid_cut_mask, dtype=bool)
    doppler_axis = np.asarray(doppler_axis_hz, dtype=np.float64)
    range_cells = np.asarray(range_axis_cell, dtype=np.float64)
    ranges_m = np.asarray(range_axis, dtype=np.float64)
    if mask.ndim != 2 or not np.any(mask):
        raise ValueError("valid_cut_mask must be a nonempty 2D mask")
    if doppler_axis.shape != (mask.shape[0],) or range_cells.shape != (mask.shape[1],) or ranges_m.shape != (mask.shape[1],):
        raise ValueError("physical axes must match valid_cut_mask")
    if not 0.0 < confidence < 1.0 or not np.isfinite(target_pfa_cell) or not 0.0 < target_pfa_cell < 1.0:
        raise ValueError("confidence and target_pfa_cell must be between zero and one")
    counts_by_snr = {_snr_key(snr): np.asarray(values) for snr, values in false_counts_by_snr.items()}
    scenes_by_snr = {_snr_key(snr): int(value) for snr, value in n_scenes_by_snr.items()}
    thresholds = {_snr_key(snr): float(value) for snr, value in thresholds_by_snr.items()}
    if not counts_by_snr or set(counts_by_snr) != set(scenes_by_snr) or set(counts_by_snr) != set(thresholds):
        raise ValueError("fixed-CUT counts, sample sizes, and thresholds must share SNR strata")
    valid_flat = np.flatnonzero(mask.reshape(-1))
    cut_count = int(valid_flat.size)
    family_size = int(len(counts_by_snr) * cut_count)
    alpha = 1.0 - confidence
    family_alpha = alpha / family_size
    rows: list[dict[str, Any]] = []
    n_range = int(mask.shape[1])
    for snr in sorted(counts_by_snr, key=float):
        values = counts_by_snr[snr]
        n_scenes = _positive_count(scenes_by_snr[snr], f"{snr} n_scenes")
        threshold = thresholds[snr]
        if values.shape != (cut_count,) or not np.isfinite(threshold):
            raise ValueError(f"fixed-CUT counts or threshold are invalid for SNR {snr}")
        if np.any(~np.isfinite(values)) or np.any(values < 0) or np.any(values != np.floor(values)) or np.any(values > n_scenes):
            raise ValueError(f"fixed-CUT counts must be integers between zero and n_scenes for SNR {snr}")
        values = values.astype(np.int64)
        lower_bounds = np.zeros(cut_count, dtype=np.float64)
        positive = values > 0
        lower_bounds[positive] = beta_distribution.ppf(
            alpha / 2.0, values[positive], n_scenes - values[positive] + 1
        )
        upper_bounds = np.ones(cut_count, dtype=np.float64)
        not_all = values < n_scenes
        upper_bounds[not_all] = beta_distribution.ppf(
            1.0 - alpha / 2.0, values[not_all] + 1, n_scenes - values[not_all]
        )
        family_upper_bounds = np.ones(cut_count, dtype=np.float64)
        family_upper_bounds[not_all] = beta_distribution.ppf(
            1.0 - family_alpha, values[not_all] + 1, n_scenes - values[not_all]
        )
        for local_index, flat_index in enumerate(valid_flat):
            events = int(values[local_index])
            doppler_index, range_index = divmod(int(flat_index), n_range)
            rows.append({
                "experiment_id": "D2-A-R7-T",
                "detector_id": str(detector_id),
                "threshold_mode": str(threshold_mode),
                "target_pfa_cell": float(target_pfa_cell),
                "threshold": threshold,
                "snr_db": snr,
                "sample_count": n_scenes,
                "valid_cuts_per_cpi": cut_count,
                "cut_flat_index": int(flat_index),
                "doppler_index": doppler_index,
                "range_index": range_index,
                "doppler_hz": float(doppler_axis[doppler_index]),
                "range_cell": float(range_cells[range_index]),
                "range_m": float(ranges_m[range_index]),
                "false_event_count": events,
                "pfa_fixed_cut": float(events / n_scenes),
                "cp95_lower": float(lower_bounds[local_index]),
                "cp95_upper": float(upper_bounds[local_index]),
                "bonferroni_family_size": family_size,
                "bonferroni_one_sided_cp_upper95": float(family_upper_bounds[local_index]),
                "confidence": float(confidence),
            })
    return rows


def _log_parabolic_offset(left: float, center: float, right: float) -> float:
    tiny = np.finfo(np.float64).tiny
    values = np.log(np.maximum(np.asarray([left, center, right], dtype=np.float64), tiny))
    denominator = float(values[0] - 2.0 * values[1] + values[2])
    if not np.isfinite(denominator) or abs(denominator) <= 1e-14:
        return 0.0
    offset = 0.5 * float(values[0] - values[2]) / denominator
    if not np.isfinite(offset):
        return 0.0
    return float(np.clip(offset, -0.5, 0.5))


def estimate_dense_peak_parameters(
    iq: Any, result: DenseDetectionResult, config: dict[str, Any]
) -> dict[str, Any]:
    """Refine the selected physical CUT with native range and 4x noncoherent FFTs."""
    values = np.asarray(iq)
    if values.ndim != 3 or not np.iscomplexobj(values) or np.any(~np.isfinite(values)):
        raise ValueError("iq must be finite complex [channel,pulse,range]")
    if result.score_map.ndim != 2 or result.score_map.shape != result.valid_cut_mask.shape:
        raise ValueError("detector result must contain matching 2D scores and valid mask")
    valid_indices = np.flatnonzero(result.valid_cut_mask.reshape(-1))
    if valid_indices.size == 0:
        raise ValueError("detector result has no valid physical CUTs")
    flat_scores = result.score_map.reshape(-1)
    flat_index = int(valid_indices[np.argmax(flat_scores[valid_indices])])
    n_doppler, n_range = result.score_map.shape
    doppler_index, range_index = divmod(flat_index, n_range)

    raw_b1_map = (
        result.score_map
        if result.detector_id == "B1_FFT_DENSE"
        else run_fft_dense(values, config).score_map
    )
    range_offset = 0.0
    if 0 < range_index < n_range - 1:
        range_offset = _log_parabolic_offset(
            raw_b1_map[doppler_index, range_index - 1],
            raw_b1_map[doppler_index, range_index],
            raw_b1_map[doppler_index, range_index + 1],
        )

    prf_hz = float(config["radar"]["prf_hz"])
    n_pulse = values.shape[1]
    nfft = 4 * n_pulse
    spectrum = np.fft.fftshift(
        np.fft.fft(values[:, :, range_index], n=nfft, axis=1), axes=1
    )
    doppler_power = np.sum(np.abs(spectrum) ** 2, axis=0, dtype=np.float64)
    peak_index = int(np.argmax(doppler_power))
    doppler_offset = _log_parabolic_offset(
        doppler_power[(peak_index - 1) % nfft],
        doppler_power[peak_index],
        doppler_power[(peak_index + 1) % nfft],
    )
    doppler_axis = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / prf_hz))
    doppler_estimate = float(doppler_axis[peak_index] + doppler_offset * prf_hz / nfft)
    doppler_estimate = float((doppler_estimate + prf_hz / 2.0) % prf_hz - prf_hz / 2.0)
    return {
        "selected_doppler_index": int(doppler_index),
        "selected_range_index": int(range_index),
        "selected_score": float(result.score_map[doppler_index, range_index]),
        "range_cell": float(result.range_axis_cell[range_index] + range_offset),
        "range_refinement_offset_cells": float(range_offset),
        "doppler_hz": doppler_estimate,
        "doppler_refinement_offset_bins": float(doppler_offset),
        "doppler_fft_size": int(nfft),
        "score_map_cut_count": int(np.count_nonzero(result.valid_cut_mask)),
    }


def summarize_h1_parameter_errors(
    *,
    truth_range: Any,
    predicted_range: Any,
    truth_doppler: Any,
    predicted_doppler: Any,
    detection_mask: Any,
    prf_hz: float,
    range_gate_cells: float = 1.0,
    doppler_gate_hz: float = 20.0,
) -> dict[str, Any]:
    """Report all-H1 and CPI-detected errors plus frozen joint-success gates."""
    return summarize_parameter_errors(
        truth_range=truth_range,
        predicted_range=predicted_range,
        truth_doppler=truth_doppler,
        predicted_doppler=predicted_doppler,
        prf_hz=prf_hz,
        detection_mask=detection_mask,
        range_gate_cells=range_gate_cells,
        doppler_gate_hz=doppler_gate_hz,
    )


def summarize_profile_ml_reference(
    *, truth_range: Any, predicted_range: Any, truth_doppler: Any, predicted_doppler: Any, prf_hz: float
) -> dict[str, Any]:
    """Report profile-ML parameter errors without inventing detection capability."""
    range_true = np.asarray(truth_range, dtype=np.float64)
    if range_true.ndim != 1 or range_true.size == 0:
        raise ValueError("truth_range must be a nonempty vector")
    summary = summarize_parameter_errors(
        truth_range=truth_range,
        predicted_range=predicted_range,
        truth_doppler=truth_doppler,
        predicted_doppler=predicted_doppler,
        prf_hz=prf_hz,
        detection_mask=np.ones(range_true.shape, dtype=bool),
    )
    return {
        "detector_id": "PROFILE_ML_PARAMETER_ONLY",
        "sample_count": int(range_true.size),
        "detection": {
            "pd": "NOT_APPLICABLE",
            "pfa_cell": "NOT_APPLICABLE",
            "pfa_cpi": "NOT_APPLICABLE",
            "candidate_rate": "NOT_APPLICABLE",
        },
        "parameter_estimation": summary["all_h1"],
    }


def _correlation(left: np.ndarray, right: np.ndarray, mask: np.ndarray | None = None) -> float | None:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if mask is not None:
        selected = np.asarray(mask, dtype=bool)
        a = a[selected]
        b = b[selected]
    else:
        a = a.reshape(-1)
        b = b.reshape(-1)
    if a.size < 2 or float(np.std(a)) == 0.0 or float(np.std(b)) == 0.0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _tone_scene(prf_hz: float, frequency_hz: float, range_index: int) -> np.ndarray:
    pulse = np.arange(130, dtype=np.float64)
    gains = np.asarray([1.0, 0.4j, -0.25 + 0.1j], dtype=np.complex128)
    iq = np.zeros((3, 130, 32), dtype=np.complex128)
    iq[:, :, range_index] = gains[:, None] * np.exp(
        2j * np.pi * frequency_hz * pulse / prf_hz
    )[None, :]
    return iq


def run_physics_diagnostics(
    config: dict[str, Any], *, diagnostic_seed: int = 8_700_000_000, noise_scenes: int = 64
) -> dict[str, Any]:
    """Run deterministic physical checks and measure native H0 CUT dependence."""
    if noise_scenes < 2:
        raise ValueError("noise_scenes must be at least two")
    started = time.perf_counter()
    grid = physical_grid(config)
    zero = np.zeros((3, 130, 32), dtype=np.complex128)
    zero_fft = run_fft_dense(zero, config, threshold=0.0)
    zero_cfar = run_ca_cfar_dense(zero, config, threshold=0.0)
    zero_pass = (
        np.isfinite(zero_fft.score_map).all()
        and np.isfinite(zero_cfar.score_map).all()
        and not zero_fft.cpi_detection
        and not zero_cfar.cpi_detection
        and len(zero_fft.candidate_list) == 0
        and len(zero_cfar.candidate_list) == 0
    )

    target_batch = generate_d2a_paired_batch(
        1,
        seed=int(diagnostic_seed) + 1,
        snr_db=0.0,
        cnr_db=10.0,
        config=config,
        scenario_id="separated",
        target_radial_velocity_mps=4.0,
    )
    target_iq = target_batch.target_signal_iq[0]
    target_result = run_fft_dense(target_iq, config)
    target_doppler_index, target_range_index = np.unravel_index(
        int(np.argmax(target_result.score_map)), target_result.score_map.shape
    )
    target_range_error = float(target_range_index - target_batch.truth_target_range_cell[0])
    target_doppler_error = float(
        wrap_doppler_error(
            grid.doppler_axis_hz[target_doppler_index],
            target_batch.truth_target_doppler_hz[0],
            grid.prf_hz,
        )
    )
    ideal_target_pass = abs(target_range_error) <= 1.0 and abs(target_doppler_error) <= 15.0

    base_frequency = 630.0
    frequency_shift = 20.0
    tone = _tone_scene(grid.prf_hz, base_frequency, 9)
    shifted_tone = tone * np.exp(
        2j * np.pi * frequency_shift * np.arange(130, dtype=np.float64) / grid.prf_hz
    )[None, :, None]
    base_map = run_fft_dense(tone, config)
    shifted_map = run_fft_dense(shifted_tone, config)
    _, base_range = np.unravel_index(int(np.argmax(base_map.score_map)), base_map.score_map.shape)
    shifted_doppler_index, shifted_range = np.unravel_index(
        int(np.argmax(shifted_map.score_map)), shifted_map.score_map.shape
    )
    expected_wrapped_frequency = float(
        (base_frequency + frequency_shift + grid.prf_hz / 2.0) % grid.prf_hz - grid.prf_hz / 2.0
    )
    shifted_frequency_error = float(
        wrap_doppler_error(
            grid.doppler_axis_hz[shifted_doppler_index], expected_wrapped_frequency, grid.prf_hz
        )
    )
    frequency_pass = (
        base_range == 9
        and shifted_range == 9
        and grid.doppler_axis_hz[np.argmax(np.max(base_map.score_map, axis=1))] == base_frequency
        and abs(shifted_frequency_error) < 1e-9
    )

    rng = np.random.default_rng(int(diagnostic_seed) + 2)
    noise_iq = rng.normal(size=(3, 130, 32)) + 1j * rng.normal(size=(3, 130, 32))
    phase = 1.21
    amplitude = 3.0 * np.exp(0.73j)
    fft_base = run_fft_dense(noise_iq, config)
    fft_phase = run_fft_dense(noise_iq * np.exp(1j * phase), config)
    fft_scaled = run_fft_dense(noise_iq * amplitude, config)
    cfar_base = run_ca_cfar_dense(noise_iq, config)
    cfar_phase = run_ca_cfar_dense(noise_iq * np.exp(1j * phase), config)
    cfar_scaled = run_ca_cfar_dense(noise_iq * amplitude, config)
    fft_phase_max_abs_error = float(np.max(np.abs(fft_phase.score_map - fft_base.score_map)))
    fft_scale_relative_error = float(
        np.max(np.abs(fft_scaled.score_map - 9.0 * fft_base.score_map)) / np.max(fft_base.score_map)
    )
    cfar_phase_max_abs_error = float(np.max(np.abs(cfar_phase.score_map - cfar_base.score_map)))
    cfar_scale_max_abs_error = float(np.max(np.abs(cfar_scaled.score_map - cfar_base.score_map)))
    scale_pass = (
        fft_phase_max_abs_error < 1e-10
        and fft_scale_relative_error < 1e-12
        and cfar_phase_max_abs_error < 1e-10
        and cfar_scale_max_abs_error < 1e-10
    )

    diagnostic_batch = generate_d2a_paired_batch(
        noise_scenes,
        seed=int(diagnostic_seed),
        snr_db=0.0,
        cnr_db=10.0,
        config=config,
        scenario_id="separated",
    )
    h0, _ = make_no_clutter_pair(diagnostic_batch)
    fft_maps = np.stack([run_fft_dense(scene, config).score_map for scene in h0])
    cfar_maps = np.stack([run_ca_cfar_dense(scene, config).score_map for scene in h0])
    cfar_mask = physical_grid(config).ca_cfar_valid_cut_mask

    def neighbor_correlations(values: np.ndarray, mask: np.ndarray) -> dict[str, float | None]:
        doppler_neighbor = np.roll(values, 1, axis=1)
        doppler_mask = mask & np.roll(mask, 1, axis=0)
        range_left = values[:, :, :-1]
        range_right = values[:, :, 1:]
        range_mask = mask[:, :-1] & mask[:, 1:]
        return {
            "adjacent_doppler_periodic": _correlation(values, doppler_neighbor, np.broadcast_to(doppler_mask, values.shape)),
            "adjacent_range": _correlation(range_left, range_right, np.broadcast_to(range_mask[None, :, :], range_left.shape)),
        }

    fft_valid = physical_grid(config).fft_valid_cut_mask
    scene_means = np.mean(fft_maps[:, fft_valid], axis=1)
    lag1_scene_corr = _correlation(scene_means[:-1], scene_means[1:])
    nfft4 = np.fft.fftshift(np.fft.fft(tone, n=4 * 130, axis=1), axes=1)
    oversampled_frequency_count = int(nfft4.shape[1])

    return {
        "experiment_id": "D2-A-R7-T",
        "device": "CPU",
        "diagnostic_seed": int(diagnostic_seed),
        "native_cut_count": int(fft_valid.sum()),
        "ca_cfar_valid_cut_count": int(cfar_mask.sum()),
        "zero_padded_frequency_samples": oversampled_frequency_count,
        "physical_cut_count_after_zero_padding": int(fft_valid.sum()),
        "checks": {
            "zero_iq": {
                "passed": bool(zero_pass),
                "fft_finite": bool(np.isfinite(zero_fft.score_map).all()),
                "cfar_finite": bool(np.isfinite(zero_cfar.score_map).all()),
                "fft_exceedances": int(np.count_nonzero(zero_fft.binary_detection_map)),
                "cfar_exceedances": int(np.count_nonzero(zero_cfar.binary_detection_map)),
            },
            "ideal_target": {
                "passed": bool(ideal_target_pass),
                "target_truth_range_cell": float(target_batch.truth_target_range_cell[0]),
                "detected_range_index": int(target_range_index),
                "range_error_cells": target_range_error,
                "target_truth_doppler_hz": float(target_batch.truth_target_doppler_hz[0]),
                "detected_doppler_hz": float(grid.doppler_axis_hz[target_doppler_index]),
                "wrapped_doppler_error_hz": target_doppler_error,
            },
            "frequency_shift_and_prf_wrap": {
                "passed": bool(frequency_pass),
                "base_frequency_hz": base_frequency,
                "frequency_shift_hz": frequency_shift,
                "expected_wrapped_frequency_hz": expected_wrapped_frequency,
                "detected_wrapped_frequency_hz": float(grid.doppler_axis_hz[shifted_doppler_index]),
                "wrapped_error_hz": shifted_frequency_error,
                "base_range_index": int(base_range),
                "shifted_range_index": int(shifted_range),
            },
            "public_phase_and_amplitude_scale": {
                "passed": bool(scale_pass),
                "fft_public_phase_max_abs_error": fft_phase_max_abs_error,
                "fft_scale_expected_factor": 9.0,
                "fft_scale_relative_error": fft_scale_relative_error,
                "cfar_public_phase_max_abs_error": cfar_phase_max_abs_error,
                "cfar_scale_max_abs_error": cfar_scale_max_abs_error,
            },
        },
        "noise_correlations": {
            "fit_sample_count": int(noise_scenes),
            "fft_score_map": neighbor_correlations(fft_maps, fft_valid),
            "ca_cfar_score_map": neighbor_correlations(cfar_maps, cfar_mask),
            "fft_scene_mean_lag1_correlation": lag1_scene_corr,
            "independence_interpretation": "diagnostic_only; formal independence is supported by disjoint SeedSequence roots and unique scene IDs",
        },
        "runtime_seconds": float(time.perf_counter() - started),
    }
