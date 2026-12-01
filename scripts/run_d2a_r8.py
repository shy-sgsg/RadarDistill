#!/usr/bin/env python3
"""Run the frozen D2-A-R8 dual-channel representation comparison."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import sklearn
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from radardistill.evaluation.d2a_r8 import (  # noqa: E402
    FEATURE_METHODS,
    build_r8_feature_maps,
    ca_cfar_alpha,
    ca_cfar_score_map,
    extract_patches,
    fit_patch_mlp,
    threshold_from_calibration,
)
from radardistill.simulation.d2a_r8 import (  # noqa: E402
    R8Scene,
    generate_r8_scene,
    make_r8_signal_config,
)


PFA_POINTS = (0.05, 0.01, 0.001)
CALIBRATED_METHOD = "dpca_ca_cfar_calibrated"
ANALYTIC_METHOD = "dpca_ca_cfar_analytic"
METHODS = (ANALYTIC_METHOD, CALIBRATED_METHOD, *FEATURE_METHODS)
CAL_METHODS = (CALIBRATED_METHOD, *FEATURE_METHODS)
PFA_TAGS = {0.05: "0p05", 0.01: "0p01", 0.001: "0p001"}
SEED_STARTS = {
    "train": 1_000_000,
    "calibration": 3_000_000,
    "verification": 4_000_000,
    "development": 5_000_000,
}
BOOTSTRAP_SEED = 2_026_120_108


def load_configs(root: Path = ROOT) -> tuple[dict[str, Any], dict[str, Any]]:
    experiment = yaml.safe_load((root / "experiments/D2-A-R8/config.yaml").read_text(encoding="utf-8"))
    source = yaml.safe_load((root / "experiments/D2-A-E001/config.yaml").read_text(encoding="utf-8"))
    return experiment, source


def full_factor_grid(config: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "scnr_db": float(scnr),
            "clutter_id": str(clutter),
            "motion_error_rms": float(motion),
            "system_id": str(system),
        }
        for scnr, clutter, motion, system in itertools.product(
            config["target"]["scnr_db"],
            config["clutter"]["distributions"],
            config["motion_error"]["relative_platform_speed_rms"],
            config["system_error"]["levels"],
        )
    ]


def h0_factor_grid(config: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "clutter_id": str(clutter),
            "motion_error_rms": float(motion),
            "system_id": str(system),
        }
        for clutter, motion, system in itertools.product(
            config["clutter"]["distributions"],
            config["motion_error"]["relative_platform_speed_rms"],
            config["system_error"]["levels"],
        )
    ]


def scene_seed(split: str, condition_index: int, scene_index: int, per_condition: int) -> int:
    if split not in SEED_STARTS:
        raise ValueError(f"unknown R8 split: {split}")
    condition_index, scene_index, per_condition = int(condition_index), int(scene_index), int(per_condition)
    if min(condition_index, scene_index) < 0 or per_condition <= 0 or scene_index >= per_condition:
        raise ValueError("condition/scene index is outside the requested R8 split allocation")
    return SEED_STARTS[split] + condition_index * per_condition + scene_index


def random_cut(seed: int, doppler_count: int = 130, range_count: int = 32) -> tuple[int, int]:
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), BOOTSTRAP_SEED]))
    return int(rng.integers(0, doppler_count)), int(rng.integers(0, range_count))


def sample_negative_cuts(
    rng: np.random.Generator,
    target_doppler_index: int,
    target_range_index: int,
    *,
    count: int = 8,
    doppler_count: int = 130,
    range_count: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    doppler, ranges = np.meshgrid(
        np.arange(doppler_count), np.arange(range_count), indexing="ij"
    )
    doppler_distance = np.minimum(
        (doppler - int(target_doppler_index)) % doppler_count,
        (int(target_doppler_index) - doppler) % doppler_count,
    )
    valid = ~((doppler_distance <= 1) & (np.abs(ranges - int(target_range_index)) <= 1))
    eligible = np.flatnonzero(valid)
    chosen = rng.choice(eligible, size=int(count), replace=False)
    return (chosen // range_count).astype(np.int64), (chosen % range_count).astype(np.int64)


def training_row_count(config: dict[str, Any]) -> int:
    count = len(full_factor_grid(config)) * int(config["splits"]["train_pairs_per_full_factor_cell"])
    per_scene = (
        int(config["methods"]["learned"]["negative_patches_per_h0"])
        + int(config["methods"]["learned"]["negative_patches_per_h1"])
        + int(config["methods"]["learned"]["positive_oversampling"])
    )
    return count * per_scene


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_json_safe(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write an empty R8 result file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _git_sha(root: Path) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True, text=True, capture_output=True
    )
    return completed.stdout.strip()


def environment_record(root: Path) -> dict[str, Any]:
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            gpu = subprocess.run([nvidia_smi, "-L"], text=True, capture_output=True, timeout=5).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            gpu = "unavailable"
    else:
        gpu = "not_installed"
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as handle:
            cpu_model = next(
                (line.split(":", 1)[1].strip() for line in handle if line.startswith("model name")),
                platform.processor() or "unknown",
            )
    except OSError:
        cpu_model = platform.processor() or "unknown"
    try:
        available_memory = int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        available_memory = None
    return {
        "git_sha": _git_sha(root),
        "python": sys.version,
        "platform": platform.platform(),
        "cpu_model": cpu_model,
        "logical_cpu_count": os.cpu_count(),
        "available_memory_bytes_at_start": available_memory,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "pyyaml": yaml.__version__,
        "device": "cpu",
        "cuda_requested": False,
        "nvidia_smi_list": gpu,
    }


def _scene_args(condition: dict[str, Any], seed: int, scnr_db: float) -> dict[str, Any]:
    return {
        "seed": seed,
        "scnr_db": scnr_db,
        "clutter_id": condition["clutter_id"],
        "motion_error_rms": condition["motion_error_rms"],
        "system_id": condition["system_id"],
    }


def _dpca_power_from_features(feature_maps: dict[str, np.ndarray]) -> np.ndarray:
    # The registered feature is log10(power + 1e-12); invert only for the CA statistic.
    return np.maximum(np.power(10.0, feature_maps["learn_dpca_power"][0].astype(np.float64)) - 1e-12, 0.0)


def _score_maps(
    iq: np.ndarray,
    signal_config: dict[str, Any],
    models: dict[str, Any],
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    features = build_r8_feature_maps(iq, signal_config)
    ca_score, reference_count = ca_cfar_score_map(_dpca_power_from_features(features))
    scores = {method: models[method].score_map(features[method]) for method in FEATURE_METHODS}
    scores[CALIBRATED_METHOD] = ca_score
    return scores, reference_count, ca_score


def _score_calibration_cut(
    iq: np.ndarray,
    signal_config: dict[str, Any],
    models: dict[str, Any],
    cut: tuple[int, int],
) -> dict[str, float]:
    features = build_r8_feature_maps(iq, signal_config)
    ca_score, _ = ca_cfar_score_map(_dpca_power_from_features(features))
    doppler, ranges = np.asarray([cut[0]]), np.asarray([cut[1]])
    values = {CALIBRATED_METHOD: float(ca_score[cut])}
    for method in FEATURE_METHODS:
        patch = extract_patches(features[method], doppler, ranges)
        values[method] = float(models[method].score_patches(patch)[0])
    return values


def _detection_tensor(
    scores: dict[str, np.ndarray],
    reference_count: np.ndarray,
    thresholds: dict[str, dict[str, float]],
) -> np.ndarray:
    shape = (len(METHODS), len(PFA_POINTS), *reference_count.shape)
    detected = np.zeros(shape, dtype=np.bool_)
    for pfa_index, pfa in enumerate(PFA_POINTS):
        detected[0, pfa_index] = scores[CALIBRATED_METHOD] > ca_cfar_alpha(reference_count, pfa)
        for method_index, method in enumerate(METHODS[1:], start=1):
            detected[method_index, pfa_index] = scores[method] > thresholds[method][str(pfa)]
    return detected


def _target_region(detections: np.ndarray, scene: R8Scene) -> tuple[bool, bool]:
    doppler = (scene.truth_doppler_index + np.arange(-1, 2)) % detections.shape[0]
    ranges = np.clip(scene.truth_range_index + np.arange(-1, 2), 0, detections.shape[1] - 1)
    region = detections[np.ix_(doppler, ranges)]
    truth_cut = bool(detections[scene.truth_doppler_index, scene.truth_range_index])
    return bool(np.any(region)), truth_cut


def _scene_metadata(scene: R8Scene, condition: dict[str, Any], seed: int) -> dict[str, Any]:
    return {
        "base_scene_id": scene.base_scene_id,
        "scene_seed": int(seed),
        "clutter_id": condition["clutter_id"],
        "motion_error_rms": condition["motion_error_rms"],
        "motion_error_realized_fraction": scene.motion_error_fraction,
        "system_id": condition["system_id"],
        "system_error_gain_db": scene.system_error_gain_db,
        "system_error_phase_rad": scene.system_error_phase_rad,
        "system_error_range_delay_cell": scene.system_error_range_delay_cell,
    }


def _factor_key(fields: dict[str, Any]) -> str:
    return json.dumps(fields, sort_keys=True, separators=(",", ":"))


def _main_effect_groups(
    metadata: list[dict[str, Any]], *, include_scnr: bool, include_range_half: bool
) -> list[tuple[str, str, np.ndarray]]:
    groups: list[tuple[str, str, np.ndarray]] = []
    groups.append(("pooled", "all", np.ones(len(metadata), dtype=np.bool_)))
    factors = ["clutter_id", "motion_error_rms", "system_id"]
    if include_scnr:
        factors.insert(0, "scnr_db")
    if include_range_half:
        factors.append("target_range_half")
    for factor in factors:
        source_rows = metadata
        group_name = factor
        if factor == "target_range_half":
            source_rows = [row for row in metadata if row["clutter_id"] == "range_edge"]
            group_name = "range_edge_target_half"
        levels = sorted({str(row[factor]) for row in source_rows})
        for level in levels:
            mask = np.asarray(
                [
                    str(row[factor]) == level
                    and (factor != "target_range_half" or row["clutter_id"] == "range_edge")
                    for row in metadata
                ],
                dtype=np.bool_,
            )
            groups.append((group_name, level, mask))
    full_factors = [*factors]
    if "target_range_half" in full_factors:
        full_factors.remove("target_range_half")
    unique_keys = sorted({_factor_key({field: row[field] for field in full_factors}) for row in metadata})
    for key in unique_keys:
        mask = np.asarray(
            [_factor_key({field: row[field] for field in full_factors}) == key for row in metadata],
            dtype=np.bool_,
        )
        groups.append(("full_factor" if include_scnr else "full_nuisance", key, mask))
    return groups


def _bootstrap_intervals(matrix: np.ndarray, replicates: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(matrix, dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]
    n, columns = values.shape
    if n < 2:
        nan = np.full(columns, np.nan, dtype=np.float64)
        return nan, nan
    rng = np.random.default_rng(seed)
    probabilities = np.full(n, 1.0 / n, dtype=np.float64)
    bootstrap = np.empty((replicates, columns), dtype=np.float32)
    batch = min(100, replicates)
    for start in range(0, replicates, batch):
        end = min(start + batch, replicates)
        weights = rng.multinomial(n, probabilities, size=end - start).astype(np.float32)
        bootstrap[start:end] = weights @ values / n
    return (
        np.quantile(bootstrap, 0.025, axis=0).astype(np.float64),
        np.quantile(bootstrap, 0.975, axis=0).astype(np.float64),
    )


def _exact_interval(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    from scipy.stats import beta

    if total <= 0:
        return float("nan"), float("nan")
    alpha = 1.0 - confidence
    lower = 0.0 if successes == 0 else float(beta.ppf(alpha / 2.0, successes, total - successes + 1))
    upper = 1.0 if successes == total else float(beta.ppf(1.0 - alpha / 2.0, successes + 1, total - successes))
    return lower, upper


def _group_rows_h0(
    metadata: list[dict[str, Any]],
    false_count: np.ndarray,
    random_false: np.ndarray,
    cpi_false: np.ndarray,
    thresholds: dict[str, dict[str, float]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    groups = _main_effect_groups(metadata, include_scnr=False, include_range_half=False)
    rows: list[dict[str, Any]] = []
    calibration_n = len(h0_factor_grid(config)) * int(config["splits"]["h0_calibration_per_nuisance_cell"])
    bootstrap_replicates = int(config["analysis"]["bootstrap_replicates"])
    bootstrap_group_types = {"pooled", "clutter_id", "motion_error_rms", "system_id"}
    for group_index, (group_type, group_key, mask) in enumerate(groups):
        idx = np.flatnonzero(mask)
        counts = false_count[idx]
        random_values = random_false[idx]
        cpi_values = cpi_false[idx]
        cell_fraction = counts.reshape(len(idx), -1).astype(np.float64) / 4160.0
        flat_cell = counts.mean(axis=0).reshape(-1) / 4160.0
        flat_random = random_values.mean(axis=0).reshape(-1)
        flat_cpi = cpi_values.mean(axis=0).reshape(-1)
        dense_low = dense_high = np.full(len(METHODS) * len(PFA_POINTS), np.nan)
        if group_type in bootstrap_group_types:
            dense_low, dense_high = _bootstrap_intervals(
                cell_fraction,
                bootstrap_replicates,
                BOOTSTRAP_SEED + group_index,
            )
        for method_index, method in enumerate(METHODS):
            for pfa_index, pfa in enumerate(PFA_POINTS):
                column = method_index * len(PFA_POINTS) + pfa_index
                random_count = int(random_values[:, method_index, pfa_index].sum())
                random_ci = _exact_interval(random_count, len(idx))
                cpi_count = int(cpi_values[:, method_index, pfa_index].sum())
                cpi_ci = _exact_interval(cpi_count, len(idx))
                threshold = (
                    ca_cfar_alpha(68, pfa)
                    if method == ANALYTIC_METHOD
                    else thresholds[method][str(pfa)]
                )
                rows.append(
                    {
                        "split": "h0_verification",
                        "method": method,
                        "pfa_target": pfa,
                        "group_type": group_type,
                        "group_key": group_key,
                        "n_scenes": len(idx),
                        "n_calibration_scenes": 0 if method == ANALYTIC_METHOD else calibration_n,
                        "threshold": float(threshold),
                        "threshold_source": "per_cut_ca_alpha_uses_available_N_threshold_field_is_nominal_N68" if method == ANALYTIC_METHOD else "independent_h0_calibration_random_cut",
                        "analytic_ca_alpha_nominal_n68": float(ca_cfar_alpha(68, pfa)) if method == ANALYTIC_METHOD else None,
                        "pfa_cell_dense": float(flat_cell[column]),
                        "pfa_cell_cluster_ci_low": float(dense_low[column]) if group_type in bootstrap_group_types else None,
                        "pfa_cell_cluster_ci_high": float(dense_high[column]) if group_type in bootstrap_group_types else None,
                        "pfa_cell_cluster_ci_method": "scene_bootstrap" if group_type in bootstrap_group_types else "not_computed_for_full_cell",
                        "pfa_random_cut": float(flat_random[column]),
                        "pfa_random_cut_exact_ci_low": random_ci[0],
                        "pfa_random_cut_exact_ci_high": random_ci[1],
                        "pfa_cpi": float(flat_cpi[column]),
                        "pfa_cpi_exact_ci_low": cpi_ci[0],
                        "pfa_cpi_exact_ci_high": cpi_ci[1],
                        "mean_false_cuts_per_cpi": float(counts.mean(axis=0)[method_index, pfa_index]),
                        "pd_target_region": None,
                        "pd_truth_cut": None,
                        "paired_pd_difference_vs_calibrated_ca": None,
                        "paired_pd_difference_ci_low": None,
                        "paired_pd_difference_ci_high": None,
                    }
                )
    return rows


def _group_rows_h1(
    metadata: list[dict[str, Any]],
    region_hit: np.ndarray,
    truth_hit: np.ndarray,
    thresholds: dict[str, dict[str, float]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    groups = _main_effect_groups(metadata, include_scnr=True, include_range_half=True)
    rows: list[dict[str, Any]] = []
    calibration_n = len(h0_factor_grid(config)) * int(config["splits"]["h0_calibration_per_nuisance_cell"])
    bootstrap_replicates = int(config["analysis"]["bootstrap_replicates"])
    bootstrap_group_types = {
        "pooled",
        "scnr_db",
        "clutter_id",
        "motion_error_rms",
        "system_id",
        "range_edge_target_half",
    }
    calibrated_index = METHODS.index(CALIBRATED_METHOD)
    for group_index, (group_type, group_key, mask) in enumerate(groups):
        idx = np.flatnonzero(mask)
        region = region_hit[idx]
        truth = truth_hit[idx]
        region_mean = region.mean(axis=0).reshape(-1)
        truth_mean = truth.mean(axis=0).reshape(-1)
        if group_type in bootstrap_group_types:
            differences = region.astype(np.float32) - region[:, calibrated_index : calibrated_index + 1, :].astype(np.float32)
            difference_low, difference_high = _bootstrap_intervals(
                differences.reshape(len(idx), -1),
                bootstrap_replicates,
                BOOTSTRAP_SEED + 10_000 + group_index,
            )
        else:
            difference_low = difference_high = np.full(len(METHODS) * len(PFA_POINTS), np.nan)
        for method_index, method in enumerate(METHODS):
            for pfa_index, pfa in enumerate(PFA_POINTS):
                column = method_index * len(PFA_POINTS) + pfa_index
                region_count = int(region[:, method_index, pfa_index].sum())
                truth_count = int(truth[:, method_index, pfa_index].sum())
                region_ci = _exact_interval(region_count, len(idx))
                truth_ci = _exact_interval(truth_count, len(idx))
                threshold = (
                    ca_cfar_alpha(68, pfa)
                    if method == ANALYTIC_METHOD
                    else thresholds[method][str(pfa)]
                )
                rows.append(
                    {
                        "split": "h1_development",
                        "method": method,
                        "pfa_target": pfa,
                        "group_type": group_type,
                        "group_key": group_key,
                        "n_scenes": len(idx),
                        "n_calibration_scenes": 0 if method == ANALYTIC_METHOD else calibration_n,
                        "threshold": float(threshold),
                        "threshold_source": "per_cut_ca_alpha_uses_available_N_threshold_field_is_nominal_N68" if method == ANALYTIC_METHOD else "independent_h0_calibration_random_cut",
                        "analytic_ca_alpha_nominal_n68": float(ca_cfar_alpha(68, pfa)) if method == ANALYTIC_METHOD else None,
                        "pfa_cell_dense": None,
                        "pfa_cell_cluster_ci_low": None,
                        "pfa_cell_cluster_ci_high": None,
                        "pfa_cell_cluster_ci_method": None,
                        "pfa_random_cut": None,
                        "pfa_random_cut_exact_ci_low": None,
                        "pfa_random_cut_exact_ci_high": None,
                        "pfa_cpi": None,
                        "pfa_cpi_exact_ci_low": None,
                        "pfa_cpi_exact_ci_high": None,
                        "mean_false_cuts_per_cpi": None,
                        "pd_target_region": float(region_mean[column]),
                        "pd_target_region_exact_ci_low": region_ci[0],
                        "pd_target_region_exact_ci_high": region_ci[1],
                        "pd_truth_cut": float(truth_mean[column]),
                        "pd_truth_cut_exact_ci_low": truth_ci[0],
                        "pd_truth_cut_exact_ci_high": truth_ci[1],
                        "paired_pd_difference_vs_calibrated_ca": float(
                            region_mean[column] - region_mean[calibrated_index * len(PFA_POINTS) + pfa_index]
                        ),
                        "paired_pd_difference_ci_low": float(difference_low[column]) if group_type in bootstrap_group_types else None,
                        "paired_pd_difference_ci_high": float(difference_high[column]) if group_type in bootstrap_group_types else None,
                        "paired_difference_ci_method": "scene_bootstrap" if group_type in bootstrap_group_types else "not_computed_for_full_cell",
                        "realized_scnr_db_mean": float(np.mean([metadata[i]["realized_scnr_db"] for i in idx])),
                    }
                )
    return rows


def _write_scene_rows(
    path: Path,
    base_rows: list[dict[str, Any]],
    values: np.ndarray,
    pfa_points: tuple[float, ...],
    metric_names: tuple[str, ...],
) -> None:
    rows: list[dict[str, Any]] = []
    for index, base in enumerate(base_rows):
        row = dict(base)
        for method_index, method in enumerate(METHODS):
            for pfa_index, pfa in enumerate(pfa_points):
                tag = PFA_TAGS[pfa]
                for metric_index, metric_name in enumerate(metric_names):
                    row[f"{method}__{tag}__{metric_name}"] = int(
                        values[index, method_index, pfa_index, metric_index]
                    )
        rows.append(row)
    _write_csv(path, rows)


def _generate_training_data(
    root: Path,
    config: dict[str, Any],
    source: dict[str, Any],
    signal_config: dict[str, Any],
) -> tuple[dict[str, np.ndarray], np.ndarray, list[dict[str, Any]]]:
    conditions = full_factor_grid(config)
    per_cell = int(config["splits"]["train_pairs_per_full_factor_cell"])
    count = len(conditions) * per_cell
    learned_cfg = config["methods"]["learned"]
    negative_h0 = int(learned_cfg["negative_patches_per_h0"])
    negative_h1 = int(learned_cfg["negative_patches_per_h1"])
    positive_repeats = int(learned_cfg["positive_oversampling"])
    rows_per_scene = negative_h0 + negative_h1 + positive_repeats
    samples = {
        method: np.empty((count * rows_per_scene, 36), dtype=np.float32)
        for method in FEATURE_METHODS
    }
    labels = np.zeros(count * rows_per_scene, dtype=np.int8)
    manifests: list[dict[str, Any]] = []
    feature_start = negative_h0 + negative_h1
    started = time.perf_counter()
    flat_index = 0
    for condition_index, condition in enumerate(conditions):
        for scene_index in range(per_cell):
            seed = scene_seed("train", condition_index, scene_index, per_cell)
            scene = generate_r8_scene(
                **_scene_args(condition, seed, condition["scnr_db"]),
                source_config=source,
                experiment_config=config,
            )
            rng = np.random.default_rng(np.random.SeedSequence([seed, 0xD2A8]))
            neg_doppler, neg_range = sample_negative_cuts(
                rng,
                scene.truth_doppler_index,
                scene.truth_range_index,
                count=negative_h1,
            )
            h0_features = build_r8_feature_maps(scene.iq_h0, signal_config)
            h1_features = build_r8_feature_maps(scene.iq_h1, signal_config)
            positive_doppler = np.asarray([scene.truth_doppler_index], dtype=np.int64)
            positive_range = np.asarray([scene.truth_range_index], dtype=np.int64)
            row_start = flat_index * rows_per_scene
            labels[row_start + feature_start : row_start + rows_per_scene] = 1
            for method in FEATURE_METHODS:
                h0_patch = extract_patches(h0_features[method], neg_doppler, neg_range)
                h1_negative = extract_patches(h1_features[method], neg_doppler, neg_range)
                positive = extract_patches(h1_features[method], positive_doppler, positive_range)
                samples[method][row_start : row_start + negative_h0] = h0_patch[:negative_h0]
                samples[method][row_start + negative_h0 : row_start + negative_h0 + negative_h1] = h1_negative
                samples[method][row_start + feature_start : row_start + rows_per_scene] = positive[0]
            manifests.append(
                {
                    "base_scene_id": scene.base_scene_id,
                    "scene_seed": seed,
                    **condition,
                    "realized_scnr_db": scene.realized_scnr_db,
                }
            )
            flat_index += 1
            if flat_index % 1024 == 0 or flat_index == count:
                print(f"training scene patches {flat_index}/{count} ({time.perf_counter()-started:.1f}s)", flush=True)
    if flat_index != count or int(labels.sum()) != count * positive_repeats:
        raise RuntimeError("R8 training split did not match its frozen scene/label count")
    expected_rows = training_row_count(config)
    if any(array.shape != (expected_rows, 36) for array in samples.values()):
        raise RuntimeError("R8 training patches do not match the frozen balanced row count")
    tolerance = float(config["target"]["normalization_tolerance_db"])
    bad_scnr = sum(
        abs(float(row["realized_scnr_db"]) - float(row["scnr_db"])) > tolerance
        for row in manifests
    )
    if bad_scnr / max(1, len(manifests)) > 0.01:
        raise RuntimeError("more than 1% of R8 training scenes failed the frozen SCNR tolerance")
    return samples, labels, manifests


def _fit_models(
    root: Path,
    config: dict[str, Any],
    samples: dict[str, np.ndarray],
    labels: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    learned_cfg = config["methods"]["learned"]
    models: dict[str, Any] = {}
    histories: dict[str, Any] = {}
    for method in FEATURE_METHODS:
        start = time.perf_counter()
        model = fit_patch_mlp(
            samples[method],
            labels,
            seed=int(learned_cfg["seed"]),
            hidden_units=int(learned_cfg["hidden_units"]),
            epochs=int(learned_cfg["epochs"]),
            batch_size=int(learned_cfg["batch_size"]),
            learning_rate=float(learned_cfg["learning_rate"]),
            alpha=float(learned_cfg["l2_alpha"]),
        )
        elapsed = time.perf_counter() - start
        expected_parameters = int(learned_cfg["parameter_count"])
        if model.parameter_count != expected_parameters:
            raise RuntimeError(f"{method} has {model.parameter_count} parameters, expected {expected_parameters}")
        if model.model.n_iter_ != int(learned_cfg["epochs"]):
            raise RuntimeError(f"{method} stopped at {model.model.n_iter_} epochs before the frozen budget")
        models[method] = model
        histories[method] = {
            "parameters": model.parameter_count,
            "epochs_completed": int(model.model.n_iter_),
            "optimizer_updates": int(model.model.n_iter_ * np.ceil(len(labels) / int(learned_cfg["batch_size"]))),
            "training_examples_per_epoch": int(len(labels)),
            "training_example_exposures": int(len(labels) * model.model.n_iter_),
            "positive_training_examples_per_epoch": int(labels.sum()),
            "negative_training_examples_per_epoch": int(len(labels) - labels.sum()),
            "final_loss": float(model.model.loss_),
            "loss_curve": [float(item) for item in model.model.loss_curve_],
            "fit_seconds": float(elapsed),
        }
        print(f"fit {method}: {elapsed:.1f}s, loss={model.model.loss_:.6f}", flush=True)
    return models, histories


def _calibrate_thresholds(
    config: dict[str, Any],
    source: dict[str, Any],
    signal_config: dict[str, Any],
    models: dict[str, Any],
) -> tuple[dict[str, dict[str, float]], list[dict[str, Any]]]:
    conditions = h0_factor_grid(config)
    per_cell = int(config["splits"]["h0_calibration_per_nuisance_cell"])
    total = len(conditions) * per_cell
    calibration_scores = np.empty((total, len(CAL_METHODS)), dtype=np.float64)
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    flat_index = 0
    for condition_index, condition in enumerate(conditions):
        for scene_index in range(per_cell):
            seed = scene_seed("calibration", condition_index, scene_index, per_cell)
            cut = random_cut(seed, int(config["radar"]["pulses"]), int(config["radar"]["range_cells"]))
            scene = generate_r8_scene(
                **_scene_args(condition, seed, 0.0),
                source_config=source,
                experiment_config=config,
            )
            values = _score_calibration_cut(scene.iq_h0, signal_config, models, cut)
            for method_index, method in enumerate(CAL_METHODS):
                calibration_scores[flat_index, method_index] = values[method]
            rows.append(
                {
                    "base_scene_id": scene.base_scene_id,
                    "scene_seed": seed,
                    **condition,
                    "random_cut_doppler_index": cut[0],
                    "random_cut_range_index": cut[1],
                    **{f"score__{method}": values[method] for method in CAL_METHODS},
                }
            )
            flat_index += 1
            if flat_index % 1024 == 0 or flat_index == total:
                print(f"H0 calibration scenes {flat_index}/{total} ({time.perf_counter()-started:.1f}s)", flush=True)
    if flat_index != total:
        raise RuntimeError("R8 H0 calibration split count mismatch")
    thresholds = {
        method: {
            str(pfa): threshold_from_calibration(calibration_scores[:, method_index], pfa)
            for pfa in PFA_POINTS
        }
        for method_index, method in enumerate(CAL_METHODS)
    }
    return thresholds, rows


def _verify_h0(
    config: dict[str, Any],
    source: dict[str, Any],
    signal_config: dict[str, Any],
    models: dict[str, Any],
    thresholds: dict[str, dict[str, float]],
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    conditions = h0_factor_grid(config)
    per_cell = int(config["splits"]["h0_verification_per_nuisance_cell"])
    total = len(conditions) * per_cell
    metadata: list[dict[str, Any]] = []
    false_count = np.zeros((total, len(METHODS), len(PFA_POINTS)), dtype=np.int32)
    random_false = np.zeros_like(false_count, dtype=np.bool_)
    cpi_false = np.zeros_like(false_count, dtype=np.bool_)
    started = time.perf_counter()
    flat_index = 0
    for condition_index, condition in enumerate(conditions):
        for scene_index in range(per_cell):
            seed = scene_seed("verification", condition_index, scene_index, per_cell)
            cut = random_cut(seed, int(config["radar"]["pulses"]), int(config["radar"]["range_cells"]))
            scene = generate_r8_scene(
                **_scene_args(condition, seed, 0.0),
                source_config=source,
                experiment_config=config,
            )
            scores, reference_count, _ = _score_maps(scene.iq_h0, signal_config, models)
            detection = _detection_tensor(scores, reference_count, thresholds)
            false_count[flat_index] = detection.reshape(len(METHODS), len(PFA_POINTS), -1).sum(axis=2)
            random_false[flat_index] = detection[:, :, cut[0], cut[1]]
            cpi_false[flat_index] = false_count[flat_index] > 0
            metadata.append(_scene_metadata(scene, condition, seed))
            flat_index += 1
            if flat_index % 512 == 0 or flat_index == total:
                print(f"H0 verification scenes {flat_index}/{total} ({time.perf_counter()-started:.1f}s)", flush=True)
    return metadata, false_count, random_false, cpi_false


def _evaluate_h1(
    config: dict[str, Any],
    source: dict[str, Any],
    signal_config: dict[str, Any],
    models: dict[str, Any],
    thresholds: dict[str, dict[str, float]],
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    conditions = full_factor_grid(config)
    per_cell = int(config["splits"]["h1_development_per_full_factor_cell"])
    total = len(conditions) * per_cell
    metadata: list[dict[str, Any]] = []
    region_hit = np.zeros((total, len(METHODS), len(PFA_POINTS)), dtype=np.bool_)
    truth_hit = np.zeros_like(region_hit)
    started = time.perf_counter()
    flat_index = 0
    for condition_index, condition in enumerate(conditions):
        for scene_index in range(per_cell):
            seed = scene_seed("development", condition_index, scene_index, per_cell)
            scene = generate_r8_scene(
                **_scene_args(condition, seed, condition["scnr_db"]),
                source_config=source,
                experiment_config=config,
            )
            scores, reference_count, _ = _score_maps(scene.iq_h1, signal_config, models)
            detections = _detection_tensor(scores, reference_count, thresholds)
            for method_index in range(len(METHODS)):
                for pfa_index in range(len(PFA_POINTS)):
                    region_hit[flat_index, method_index, pfa_index], truth_hit[flat_index, method_index, pfa_index] = _target_region(
                        detections[method_index, pfa_index], scene
                    )
            metadata.append(
                {
                    **_scene_metadata(scene, condition, seed),
                    "scnr_db": condition["scnr_db"],
                    "realized_scnr_db": scene.realized_scnr_db,
                    "truth_range_cell": scene.truth_range_cell,
                    "truth_doppler_hz": scene.truth_doppler_hz,
                    "truth_range_index": scene.truth_range_index,
                    "truth_doppler_index": scene.truth_doppler_index,
                    "target_range_half": scene.target_range_half,
                }
            )
            flat_index += 1
            if flat_index % 512 == 0 or flat_index == total:
                print(f"H1 development scenes {flat_index}/{total} ({time.perf_counter()-started:.1f}s)", flush=True)
    tolerance = float(config["target"]["normalization_tolerance_db"])
    bad_scnr = sum(
        abs(float(row["realized_scnr_db"]) - float(row["scnr_db"])) > tolerance
        for row in metadata
    )
    if bad_scnr / max(1, len(metadata)) > 0.01:
        raise RuntimeError("more than 1% of R8 H1 development scenes failed the frozen SCNR tolerance")
    return metadata, region_hit, truth_hit


def _save_verification_scene_files(
    out: Path,
    h0_metadata: list[dict[str, Any]],
    false_count: np.ndarray,
    random_false: np.ndarray,
    cpi_false: np.ndarray,
    h1_metadata: list[dict[str, Any]],
    region_hit: np.ndarray,
    truth_hit: np.ndarray,
) -> None:
    h0_rows: list[dict[str, Any]] = []
    for index, metadata in enumerate(h0_metadata):
        row = dict(metadata)
        for method_index, method in enumerate(METHODS):
            for pfa_index, pfa in enumerate(PFA_POINTS):
                tag = PFA_TAGS[pfa]
                row[f"{method}__{tag}__false_cuts"] = int(false_count[index, method_index, pfa_index])
                row[f"{method}__{tag}__random_cut_false"] = int(random_false[index, method_index, pfa_index])
                row[f"{method}__{tag}__false_cpi"] = int(cpi_false[index, method_index, pfa_index])
        h0_rows.append(row)
    _write_csv(out / "h0_verification_scenes.csv", h0_rows)

    h1_rows: list[dict[str, Any]] = []
    for index, metadata in enumerate(h1_metadata):
        row = dict(metadata)
        for method_index, method in enumerate(METHODS):
            for pfa_index, pfa in enumerate(PFA_POINTS):
                tag = PFA_TAGS[pfa]
                row[f"{method}__{tag}__target_region_hit"] = int(region_hit[index, method_index, pfa_index])
                row[f"{method}__{tag}__truth_cut_hit"] = int(truth_hit[index, method_index, pfa_index])
        h1_rows.append(row)
    _write_csv(out / "h1_development_scenes.csv", h1_rows)


def _resource_summary() -> dict[str, Any]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    max_rss = int(usage.ru_maxrss)
    return {
        "process_max_rss_kib": max_rss,
        "process_max_rss_bytes": max_rss * 1024,
        "user_cpu_seconds": float(usage.ru_utime),
        "system_cpu_seconds": float(usage.ru_stime),
    }


def _full_run_estimates(config: dict[str, Any], timings: dict[str, float]) -> dict[str, Any]:
    full_count = len(full_factor_grid(config))
    h0_count = len(h0_factor_grid(config))
    train_scenes = full_count * int(config["splits"]["train_pairs_per_full_factor_cell"])
    cal_scenes = h0_count * int(config["splits"]["h0_calibration_per_nuisance_cell"])
    verification_scenes = h0_count * int(config["splits"]["h0_verification_per_nuisance_cell"])
    h1_scenes = full_count * int(config["splits"]["h1_development_per_full_factor_cell"])
    total_scenes = train_scenes + cal_scenes + verification_scenes + h1_scenes
    feature_passes = 2 * train_scenes + cal_scenes + verification_scenes + h1_scenes
    cfar_maps = cal_scenes + verification_scenes + h1_scenes
    full_score_maps = 4 * (verification_scenes + h1_scenes)
    row_count = training_row_count(config)
    small_fit_rows = 4096
    fit_seconds = timings["small_mlp_fit_seconds"]
    projected_fit_seconds = (
        fit_seconds
        * 4
        * (row_count / small_fit_rows)
        * (int(config["methods"]["learned"]["epochs"]) / 2)
    )
    total_seconds = (
        total_scenes * timings["generation_seconds_per_scene"]
        + feature_passes * timings["feature_seconds_per_map"]
        + cfar_maps * timings["cfar_seconds_per_map"]
        + full_score_maps * timings["mlp_full_map_seconds_per_model"]
        + projected_fit_seconds
    )
    total_seconds = total_seconds * 1.25 + 180.0
    return {
        "train_paired_scenes": train_scenes,
        "h0_calibration_scenes": cal_scenes,
        "h0_verification_scenes": verification_scenes,
        "h1_development_scenes": h1_scenes,
        "total_synthesized_scenes": total_scenes,
        "feature_map_passes": feature_passes,
        "ca_cfar_maps": cfar_maps,
        "learned_full_map_inferences": full_score_maps,
        "balanced_training_rows_per_model": row_count,
        "estimated_training_seconds_all_four_models": projected_fit_seconds,
        "estimated_total_seconds_with_25pct_margin": total_seconds,
        "estimated_total_hours_with_25pct_margin": total_seconds / 3600.0,
    }


def run_preflight(root: Path, config: dict[str, Any], source: dict[str, Any], sample_scenes: int) -> dict[str, Any]:
    signal_config = make_r8_signal_config(source)
    conditions = full_factor_grid(config)
    generation_times: list[float] = []
    feature_times: list[float] = []
    cfar_times: list[float] = []
    last_features: dict[str, np.ndarray] | None = None
    for index in range(sample_scenes):
        condition = conditions[index % len(conditions)]
        seed = 8_500_000 + index
        start = time.perf_counter()
        scene = generate_r8_scene(
            **_scene_args(condition, seed, condition["scnr_db"]),
            source_config=source,
            experiment_config=config,
        )
        generation_times.append(time.perf_counter() - start)
        start = time.perf_counter()
        features_h0 = build_r8_feature_maps(scene.iq_h0, signal_config)
        last_features = build_r8_feature_maps(scene.iq_h1, signal_config)
        feature_times.append((time.perf_counter() - start) / 2.0)
        start = time.perf_counter()
        ca_cfar_score_map(_dpca_power_from_features(last_features))
        cfar_times.append(time.perf_counter() - start)
        if index == 0 and not np.isfinite(features_h0[FEATURE_METHODS[0]]).all():
            raise RuntimeError("R8 preflight generated nonfinite features")

    rng = np.random.default_rng(8808)
    fit_x = rng.normal(size=(4096, 36)).astype(np.float32)
    fit_y = np.asarray([0, 1] * 2048, dtype=np.int64)
    fit_start = time.perf_counter()
    model = fit_patch_mlp(fit_x, fit_y, seed=8808, epochs=2, batch_size=1024)
    fit_seconds = time.perf_counter() - fit_start
    inference_start = time.perf_counter()
    model.score_map(last_features[FEATURE_METHODS[0]])
    inference_seconds = time.perf_counter() - inference_start
    timings = {
        "generation_seconds_per_scene": float(np.mean(generation_times)),
        "feature_seconds_per_map": float(np.mean(feature_times)),
        "cfar_seconds_per_map": float(np.mean(cfar_times)),
        "small_mlp_fit_seconds": float(fit_seconds),
        "mlp_full_map_seconds_per_model": float(inference_seconds),
    }
    projected = _full_run_estimates(config, timings)
    maximum_hours = float(config["resource_limits"]["maximum_preflight_full_run_estimate_hours"])
    status = "preflight_passed" if projected["estimated_total_hours_with_25pct_margin"] <= maximum_hours else "stop_estimate_exceeds_budget"
    result = {
        "status": status,
        "preflight_is_not_training_data": True,
        "sample_scenes": int(sample_scenes),
        "sample_seed_range": [8_500_000, 8_500_000 + int(sample_scenes) - 1],
        "timings": timings,
        "projection": projected,
        "maximum_allowed_projected_hours": maximum_hours,
        "resource": _resource_summary(),
    }
    _write_json(root / "experiments/D2-A-R8/preflight.json", result)
    return result


def _check_split_ranges(config: dict[str, Any]) -> dict[str, int]:
    sizes = {
        "train": len(full_factor_grid(config)) * int(config["splits"]["train_pairs_per_full_factor_cell"]),
        "calibration": len(h0_factor_grid(config)) * int(config["splits"]["h0_calibration_per_nuisance_cell"]),
        "verification": len(h0_factor_grid(config)) * int(config["splits"]["h0_verification_per_nuisance_cell"]),
        "development": len(full_factor_grid(config)) * int(config["splits"]["h1_development_per_full_factor_cell"]),
    }
    ranges = {
        split: (SEED_STARTS[split], SEED_STARTS[split] + count - 1)
        for split, count in sizes.items()
    }
    for left, right in itertools.combinations(ranges, 2):
        if max(ranges[left][0], ranges[right][0]) <= min(ranges[left][1], ranges[right][1]):
            raise RuntimeError(f"R8 split seed ranges overlap: {left} and {right}")
    return sizes


def run_experiment(root: Path, config: dict[str, Any], source: dict[str, Any]) -> None:
    out = root / "experiments/D2-A-R8"
    out.mkdir(parents=True, exist_ok=True)
    preflight_path = out / "preflight.json"
    if not preflight_path.exists():
        raise RuntimeError("R8 full run requires a completed preflight.json")
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    if preflight.get("status") != "preflight_passed":
        raise RuntimeError("R8 preflight did not pass its frozen resource limit")
    split_sizes = _check_split_ranges(config)
    environment = environment_record(root)
    environment["protocol_version"] = config["experiment"]["protocol_version"]
    _write_json(out / "environment.json", environment)
    signal_config = make_r8_signal_config(source)
    all_start = time.perf_counter()

    train_start = time.perf_counter()
    train_samples, labels, train_manifest = _generate_training_data(root, config, source, signal_config)
    _write_csv(out / "training_scene_manifest.csv", train_manifest)
    models, training_history = _fit_models(root, config, train_samples, labels)
    import joblib

    joblib.dump(models, out / "models.joblib", compress=3)
    del train_samples, labels
    training_history["paired_scene_count"] = split_sizes["train"]
    training_history["unique_patch_examples_per_arm"] = int(
        split_sizes["train"]
        * (
            int(config["methods"]["learned"]["negative_patches_per_h0"])
            + int(config["methods"]["learned"]["negative_patches_per_h1"])
            + 1
        )
    )
    training_history["paired_scene_passes_per_arm"] = int(
        split_sizes["train"] * int(config["methods"]["learned"]["epochs"])
    )
    training_history["training_stage_seconds"] = float(time.perf_counter() - train_start)
    _write_json(out / "training_history.json", training_history)

    calibration_start = time.perf_counter()
    thresholds, calibration_rows = _calibrate_thresholds(config, source, signal_config, models)
    _write_csv(out / "calibration_scores.csv", calibration_rows)
    _write_json(
        out / "thresholds.json",
        {
            "calibration_scene_count": len(calibration_rows),
            "one_uniform_random_physical_cut_per_scene": True,
            "threshold_comparison": "strict_score_greater_than_threshold",
            "thresholds": thresholds,
            "analytic_ca_alpha": {
                str(pfa): float(ca_cfar_alpha(68, pfa)) for pfa in PFA_POINTS
            },
        },
    )
    del calibration_rows
    calibration_seconds = time.perf_counter() - calibration_start

    verification_start = time.perf_counter()
    h0_metadata, false_count, random_false, cpi_false = _verify_h0(
        config, source, signal_config, models, thresholds
    )
    verification_seconds = time.perf_counter() - verification_start

    development_start = time.perf_counter()
    h1_metadata, region_hit, truth_hit = _evaluate_h1(
        config, source, signal_config, models, thresholds
    )
    development_seconds = time.perf_counter() - development_start

    _save_verification_scene_files(
        out,
        h0_metadata,
        false_count,
        random_false,
        cpi_false,
        h1_metadata,
        region_hit,
        truth_hit,
    )
    result_rows = _group_rows_h0(
        h0_metadata, false_count, random_false, cpi_false, thresholds, config
    ) + _group_rows_h1(h1_metadata, region_hit, truth_hit, thresholds, config)
    _write_csv(out / "result.csv", result_rows)

    runtime = {
        "training_generation_and_fit_seconds": float(training_history["training_stage_seconds"]),
        "calibration_seconds": float(calibration_seconds),
        "h0_verification_seconds": float(verification_seconds),
        "h1_development_seconds": float(development_seconds),
        "total_seconds": float(time.perf_counter() - all_start),
    }
    scnr_tolerance = float(config["target"]["normalization_tolerance_db"])
    train_scnr_deviation = np.asarray(
        [abs(float(row["realized_scnr_db"]) - float(row["scnr_db"])) for row in train_manifest]
    )
    h1_scnr_deviation = np.asarray(
        [abs(float(row["realized_scnr_db"]) - float(row["scnr_db"])) for row in h1_metadata]
    )
    metrics = {
        "experiment": config["experiment"],
        "status": "completed_exploratory_development",
        "methods": list(METHODS),
        "learned_methods": {
            method: {
                "parameters": training_history[method]["parameters"],
                "optimizer_updates": training_history[method]["optimizer_updates"],
                "training_example_exposures": training_history[method]["training_example_exposures"],
                "final_loss": training_history[method]["final_loss"],
            }
            for method in FEATURE_METHODS
        },
        "factors": {
            "full_h1_factor_cells": len(full_factor_grid(config)),
            "h0_nuisance_cells": len(h0_factor_grid(config)),
            "requested_scnr_db": config["target"]["scnr_db"],
            "clutter_models": list(config["clutter"]["distributions"]),
            "motion_error_rms": config["motion_error"]["relative_platform_speed_rms"],
            "system_error_levels": list(config["system_error"]["levels"]),
        },
        "sample_counts": {
            "paired_train_scenes": split_sizes["train"],
            "h0_calibration_scenes": split_sizes["calibration"],
            "h0_verification_scenes": split_sizes["verification"],
            "h1_development_scenes": split_sizes["development"],
            "h0_verification_native_cuts": split_sizes["verification"] * 4160,
        },
        "thresholds": thresholds,
        "scnr_realization": {
            "tolerance_db": scnr_tolerance,
            "train_fraction_outside_tolerance": float(np.mean(train_scnr_deviation > scnr_tolerance)),
            "train_max_abs_deviation_db": float(np.max(train_scnr_deviation)),
            "h1_development_fraction_outside_tolerance": float(np.mean(h1_scnr_deviation > scnr_tolerance)),
            "h1_development_max_abs_deviation_db": float(np.max(h1_scnr_deviation)),
        },
        "runtime": runtime,
        "resource": _resource_summary(),
        "result_table_rows": len(result_rows),
        "scene_summary_files": ["h0_verification_scenes.csv", "h1_development_scenes.csv"],
        "no_final_blind": True,
        "pfa_1e_minus_6_qualification": "NOT_VERIFIED",
    }
    _write_json(out / "metrics.json", metrics)
    _write_json(
        out / "run_completion.json",
        {
            "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git_sha": environment["git_sha"],
            "runtime": runtime,
            "resource": _resource_summary(),
        },
    )
    print(f"R8 run complete in {runtime['total_seconds'] / 3600.0:.2f} hours", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true", help="measure CPU throughput and full-run feasibility")
    mode.add_argument("--run", action="store_true", help="run the frozen training/calibration/verification/development splits")
    parser.add_argument("--sample-scenes", type=int, default=128)
    args = parser.parse_args()
    if args.sample_scenes <= 0:
        parser.error("--sample-scenes must be positive")
    config, source = load_configs()
    if args.preflight:
        result = run_preflight(ROOT, config, source, args.sample_scenes)
        print(json.dumps(_json_safe(result), indent=2, ensure_ascii=False), flush=True)
        if result["status"] != "preflight_passed":
            raise SystemExit(2)
    else:
        run_experiment(ROOT, config, source)


if __name__ == "__main__":
    main()
