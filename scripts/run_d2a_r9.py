#!/usr/bin/env python3
"""Run the frozen D2-A-R9 CUT-SCNR detector comparison."""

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
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import sklearn
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from radardistill.evaluation.d2a_r8 import (  # noqa: E402
    FEATURE_METHODS,
    build_r8_feature_maps,
    ca_cfar_alpha,
    ca_cfar_score_map,
    extract_patches,
    threshold_from_calibration,
)
from radardistill.evaluation.d2a_r9 import (  # noqa: E402
    FittedR9PatchMLP,
    build_patch_deep_mlp,
    fit_patch_model,
    make_initial_state,
    require_cuda_device,
)
from radardistill.simulation.d2a_r8 import generate_r8_scene, make_r8_signal_config  # noqa: E402
from radardistill.simulation.d2a_r9 import R9Scene, generate_r9_scene  # noqa: E402


PFA_POINTS = (0.05, 0.01, 0.001)
PFA_TAGS = {0.05: "0p05", 0.01: "0p01", 0.001: "0p001"}
ANALYTIC_METHOD = "dpca_ca_cfar_analytic"
CALIBRATED_METHOD = "dpca_ca_cfar_calibrated"
METHODS = (ANALYTIC_METHOD, CALIBRATED_METHOD, *FEATURE_METHODS)
CAL_METHODS = (CALIBRATED_METHOD, *FEATURE_METHODS)


def load_configs(root: Path = ROOT) -> tuple[dict[str, Any], dict[str, Any]]:
    experiment = yaml.safe_load((root / "experiments/D2-A-R9/config.yaml").read_text(encoding="utf-8"))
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


def split_sizes(config: dict[str, Any]) -> dict[str, int]:
    h1_cells = len(full_factor_grid(config))
    h0_cells = len(h0_factor_grid(config))
    train_pairs = h1_cells * int(config["splits"]["train_pairs_per_full_factor_cell"])
    validation_pairs = h1_cells * int(config["splits"]["validation_pairs_per_full_factor_cell"])
    calibration = h0_cells * int(config["splits"]["h0_calibration_per_nuisance_cell"])
    verification = h0_cells * int(config["splits"]["h0_verification_per_nuisance_cell"])
    development = h1_cells * int(config["splits"]["h1_development_per_full_factor_cell"])
    learned = config["methods"]["learned"]
    rows_per_scene = (
        int(learned["negative_patches_per_h0"])
        + int(learned["negative_patches_per_h1"])
        + int(learned["positive_oversampling"])
    )
    return {
        "train_pairs": train_pairs,
        "validation_pairs": validation_pairs,
        "calibration_scenes": calibration,
        "verification_scenes": verification,
        "development_scenes": development,
        "training_rows_per_arm": train_pairs * rows_per_scene,
        "validation_rows_per_arm": validation_pairs * 2,
    }


def split_seed_ranges(config: dict[str, Any]) -> dict[str, tuple[int, int]]:
    sizes = split_sizes(config)
    split_to_size = {
        "train": sizes["train_pairs"],
        "validation": sizes["validation_pairs"],
        "calibration": sizes["calibration_scenes"],
        "verification": sizes["verification_scenes"],
        "development": sizes["development_scenes"],
    }
    ranges: dict[str, tuple[int, int]] = {}
    for split, count in split_to_size.items():
        configured = config["splits"]["seed_ranges"][split]
        start, reserved_end = int(configured[0]), int(configured[1])
        end = start + count - 1
        if count <= 0 or end > reserved_end:
            raise ValueError(f"{split} split exceeds its frozen seed namespace")
        ranges[split] = (start, end)
    for left, right in itertools.combinations(ranges, 2):
        if max(ranges[left][0], ranges[right][0]) <= min(ranges[left][1], ranges[right][1]):
            raise ValueError(f"R9 split seed namespaces overlap: {left} and {right}")
    return ranges


def scene_seed(
    config: dict[str, Any], split: str, condition_index: int, scene_index: int, per_condition: int
) -> int:
    if split not in config["splits"]["seed_ranges"] or split == "preflight":
        raise ValueError(f"unknown R9 dataset split: {split}")
    condition_index, scene_index, per_condition = int(condition_index), int(scene_index), int(per_condition)
    if min(condition_index, scene_index) < 0 or per_condition <= 0 or scene_index >= per_condition:
        raise ValueError("condition/scene index is outside the requested R9 allocation")
    start, reserved_end = (int(value) for value in config["splits"]["seed_ranges"][split])
    seed = start + condition_index * per_condition + scene_index
    if not start <= seed <= reserved_end:
        raise ValueError(f"scene seed {seed} exceeds the reserved {split} namespace")
    return seed


def random_cut(seed: int, doppler_count: int = 130, range_count: int = 32) -> tuple[int, int]:
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 2_026_120_109]))
    return int(rng.integers(0, doppler_count)), int(rng.integers(0, range_count))


def sample_negative_cuts(
    rng: np.random.Generator,
    target_doppler_index: int,
    target_range_index: int,
    *,
    count: int,
    doppler_count: int = 130,
    range_count: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    doppler, ranges = np.meshgrid(
        np.arange(doppler_count), np.arange(range_count), indexing="ij"
    )
    distance = np.minimum(
        (doppler - int(target_doppler_index)) % doppler_count,
        (int(target_doppler_index) - doppler) % doppler_count,
    )
    valid = ~((distance <= 1) & (np.abs(ranges - int(target_range_index)) <= 1))
    eligible = np.flatnonzero(valid)
    if int(count) <= 0 or int(count) > len(eligible):
        raise ValueError("negative CUT count must fit the target-excluded physical RD grid")
    chosen = rng.choice(eligible, size=int(count), replace=False)
    return (chosen // range_count).astype(np.int64), (chosen % range_count).astype(np.int64)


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
        result = float(value)
        return result if np.isfinite(result) else None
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
        raise ValueError(f"refusing to write an empty R9 result file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _git_sha(root: Path) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True, text=True, capture_output=True
    )
    return completed.stdout.strip()


def _resource_summary() -> dict[str, Any]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    max_rss = int(usage.ru_maxrss)
    memory = None
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(0)
        memory = {"free_bytes": int(free), "total_bytes": int(total)}
    return {
        "process_max_rss_bytes": max_rss * 1024,
        "user_cpu_seconds": float(usage.ru_utime),
        "system_cpu_seconds": float(usage.ru_stime),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_memory": memory,
        "cuda_max_allocated_bytes": int(torch.cuda.max_memory_allocated(0)) if torch.cuda.is_available() else None,
    }


def _environment_record(root: Path) -> dict[str, Any]:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as handle:
            cpu_model = next(
                (line.split(":", 1)[1].strip() for line in handle if line.startswith("model name")),
                platform.processor() or "unknown",
            )
    except OSError:
        cpu_model = platform.processor() or "unknown"
    return {
        "git_sha": _git_sha(root),
        "python": sys.version,
        "platform": platform.platform(),
        "cpu_model": cpu_model,
        "logical_cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "pytorch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "device_index": 0,
    }


def _scene_condition(condition: dict[str, Any]) -> dict[str, Any]:
    return {
        "clutter_id": condition["clutter_id"],
        "motion_error_rms": float(condition["motion_error_rms"]),
        "system_id": condition["system_id"],
    }


def _scene_metadata(scene: R9Scene, condition: dict[str, Any], seed: int) -> dict[str, Any]:
    metadata = {
        "base_scene_id": scene.base_scene_id,
        "scene_seed": int(seed),
        **_scene_condition(condition),
        "motion_error_realized_fraction": scene.motion_error_fraction,
        "system_error_gain_db": scene.system_error_gain_db,
        "system_error_phase_rad": scene.system_error_phase_rad,
        "system_error_range_delay_cell": scene.system_error_range_delay_cell,
        "truth_range_cell": scene.truth_range_cell,
        "truth_doppler_hz": scene.truth_doppler_hz,
        "truth_range_index": scene.truth_range_index,
        "truth_doppler_index": scene.truth_doppler_index,
        "target_range_half": scene.target_range_half,
        "requested_rd_cut_scnr_db": scene.requested_scnr_db,
        "realized_rd_cut_scnr_db": scene.realized_rd_cut_scnr_db,
        "realized_full_cpi_scnr_db": scene.realized_full_cpi_scnr_db,
    }
    if "scnr_db" in condition:
        metadata["scnr_db"] = float(condition["scnr_db"])
    return metadata


def _assert_scnr(scene: R9Scene, config: dict[str, Any]) -> None:
    tolerance = float(config["target"]["normalization_tolerance_db"])
    if abs(scene.realized_rd_cut_scnr_db - scene.requested_scnr_db) > tolerance:
        raise RuntimeError(
            f"scene {scene.base_scene_id} CUT SCNR is {scene.realized_rd_cut_scnr_db:.6f} dB, "
            f"outside {scene.requested_scnr_db:.1f}±{tolerance:.2f} dB"
        )


def _scene_args(condition: dict[str, Any], seed: int, scnr_db: float) -> dict[str, Any]:
    return {
        "seed": seed,
        "scnr_db": scnr_db,
        **_scene_condition(condition),
    }


def _score_maps(
    iq: np.ndarray, signal_config: dict[str, Any], models: dict[str, FittedR9PatchMLP]
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    features = build_r8_feature_maps(iq, signal_config)
    ca_score, reference_count = ca_cfar_score_map(
        np.maximum(np.power(10.0, features[FEATURE_METHODS[0]][0].astype(np.float64)) - 1e-12, 0.0)
    )
    scores = {method: models[method].score_map(features[method]) for method in FEATURE_METHODS}
    scores[CALIBRATED_METHOD] = ca_score
    scores[ANALYTIC_METHOD] = ca_score
    return scores, reference_count


def _score_calibration_cut(
    iq: np.ndarray,
    signal_config: dict[str, Any],
    models: dict[str, FittedR9PatchMLP],
    cut: tuple[int, int],
) -> dict[str, float]:
    features = build_r8_feature_maps(iq, signal_config)
    power = np.maximum(np.power(10.0, features[FEATURE_METHODS[0]][0].astype(np.float64)) - 1e-12, 0.0)
    ca_score, _ = ca_cfar_score_map(power)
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
    detection = np.zeros((len(METHODS), len(PFA_POINTS), *reference_count.shape), dtype=np.bool_)
    for pfa_index, pfa in enumerate(PFA_POINTS):
        detection[0, pfa_index] = scores[ANALYTIC_METHOD] > ca_cfar_alpha(reference_count, pfa)
        for method_index, method in enumerate(METHODS[1:], start=1):
            detection[method_index, pfa_index] = scores[method] > thresholds[method][str(pfa)]
    return detection


def _target_region(detections: np.ndarray, scene: R9Scene) -> tuple[bool, bool]:
    doppler = (scene.truth_doppler_index + np.arange(-1, 2)) % detections.shape[0]
    ranges = np.clip(scene.truth_range_index + np.arange(-1, 2), 0, detections.shape[1] - 1)
    region = detections[np.ix_(doppler, ranges)]
    return bool(np.any(region)), bool(detections[scene.truth_doppler_index, scene.truth_range_index])


def _cache_root(root: Path) -> Path:
    return root.parent / f"{root.name}-D2-A-R9-cache"


def _new_memmap(path: Path, shape: tuple[int, ...], *, dtype: Any = np.float32) -> np.memmap:
    path.parent.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def _extract_scene_patches(
    feature_maps: dict[str, np.ndarray],
    negative_doppler: np.ndarray,
    negative_ranges: np.ndarray,
    truth_doppler: int,
    truth_range: int,
    positive_count: int,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    truth_doppler_array = np.asarray([truth_doppler], dtype=np.int64)
    truth_range_array = np.asarray([truth_range], dtype=np.int64)
    result: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for method in FEATURE_METHODS:
        negatives = extract_patches(feature_maps[method], negative_doppler, negative_ranges)
        positive = extract_patches(feature_maps[method], truth_doppler_array, truth_range_array)
        positives = np.repeat(positive, int(positive_count), axis=0)
        result[method] = (negatives, positive, positives)
    return result


def _generate_training_and_validation(
    root: Path,
    config: dict[str, Any],
    source: dict[str, Any],
    signal_config: dict[str, Any],
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Write paired train/validation patches to restartable host-side memmaps."""
    sizes = split_sizes(config)
    cache = _cache_root(root)
    paths: dict[str, Path] = {}
    train_maps = {
        method: _new_memmap(
            cache / f"train_{method}.npy", (sizes["training_rows_per_arm"], 36)
        )
        for method in FEATURE_METHODS
    }
    validation_maps = {
        method: _new_memmap(
            cache / f"validation_{method}.npy", (sizes["validation_rows_per_arm"], 36)
        )
        for method in FEATURE_METHODS
    }
    train_labels = _new_memmap(cache / "train_labels.npy", (sizes["training_rows_per_arm"],), dtype=np.int8)
    validation_labels = _new_memmap(
        cache / "validation_labels.npy", (sizes["validation_rows_per_arm"],), dtype=np.int8
    )
    for method in FEATURE_METHODS:
        paths[f"train:{method}"] = cache / f"train_{method}.npy"
        paths[f"validation:{method}"] = cache / f"validation_{method}.npy"
    paths["train:labels"] = cache / "train_labels.npy"
    paths["validation:labels"] = cache / "validation_labels.npy"

    learned = config["methods"]["learned"]
    negative_h0 = int(learned["negative_patches_per_h0"])
    negative_h1 = int(learned["negative_patches_per_h1"])
    positive_count = int(learned["positive_oversampling"])
    rows_per_scene = negative_h0 + negative_h1 + positive_count
    train_manifest: list[dict[str, Any]] = []
    validation_manifest: list[dict[str, Any]] = []
    scnr_errors: list[float] = []
    train_conditions = full_factor_grid(config)
    train_per_cell = int(config["splits"]["train_pairs_per_full_factor_cell"])
    started = time.perf_counter()
    flat_index = 0
    for condition_index, condition in enumerate(train_conditions):
        for scene_index in range(train_per_cell):
            seed = scene_seed(config, "train", condition_index, scene_index, train_per_cell)
            scene = generate_r9_scene(
                **_scene_args(condition, seed, condition["scnr_db"]),
                source_config=source,
                experiment_config=config,
            )
            _assert_scnr(scene, config)
            scnr_errors.append(scene.realized_rd_cut_scnr_db - scene.requested_scnr_db)
            rng = np.random.default_rng(np.random.SeedSequence([seed, 2_026_120_109]))
            negative_doppler, negative_ranges = sample_negative_cuts(
                rng,
                scene.truth_doppler_index,
                scene.truth_range_index,
                count=max(negative_h0, negative_h1),
                doppler_count=int(config["radar"]["pulses"]),
                range_count=int(config["radar"]["range_cells"]),
            )
            h0_features = build_r8_feature_maps(scene.iq_h0, signal_config)
            h1_features = build_r8_feature_maps(scene.iq_h1, signal_config)
            h0_patches = _extract_scene_patches(
                h0_features,
                negative_doppler[:negative_h0],
                negative_ranges[:negative_h0],
                scene.truth_doppler_index,
                scene.truth_range_index,
                0,
            )
            h1_patches = _extract_scene_patches(
                h1_features,
                negative_doppler[:negative_h1],
                negative_ranges[:negative_h1],
                scene.truth_doppler_index,
                scene.truth_range_index,
                positive_count,
            )
            first = flat_index * rows_per_scene
            middle = first + negative_h0 + negative_h1
            last = first + rows_per_scene
            for method in FEATURE_METHODS:
                train_maps[method][first : first + negative_h0] = h0_patches[method][0]
                train_maps[method][first + negative_h0 : middle] = h1_patches[method][0]
                train_maps[method][middle:last] = h1_patches[method][2]
            train_labels[first:middle] = 0
            train_labels[middle:last] = 1
            train_manifest.append(_scene_metadata(scene, condition, seed))
            flat_index += 1
            if flat_index % 1024 == 0 or flat_index == sizes["train_pairs"]:
                print(
                    f"R9 train paired scenes {flat_index}/{sizes['train_pairs']} "
                    f"({time.perf_counter() - started:.1f}s)",
                    flush=True,
                )

    validation_conditions = full_factor_grid(config)
    validation_per_cell = int(config["splits"]["validation_pairs_per_full_factor_cell"])
    started = time.perf_counter()
    flat_index = 0
    for condition_index, condition in enumerate(validation_conditions):
        for scene_index in range(validation_per_cell):
            seed = scene_seed(config, "validation", condition_index, scene_index, validation_per_cell)
            scene = generate_r9_scene(
                **_scene_args(condition, seed, condition["scnr_db"]),
                source_config=source,
                experiment_config=config,
            )
            _assert_scnr(scene, config)
            scnr_errors.append(scene.realized_rd_cut_scnr_db - scene.requested_scnr_db)
            h0_features = build_r8_feature_maps(scene.iq_h0, signal_config)
            h1_features = build_r8_feature_maps(scene.iq_h1, signal_config)
            first = flat_index * 2
            for method in FEATURE_METHODS:
                validation_maps[method][first] = extract_patches(
                    h0_features[method],
                    np.asarray([scene.truth_doppler_index]),
                    np.asarray([scene.truth_range_index]),
                )[0]
                validation_maps[method][first + 1] = extract_patches(
                    h1_features[method],
                    np.asarray([scene.truth_doppler_index]),
                    np.asarray([scene.truth_range_index]),
                )[0]
            validation_labels[first : first + 2] = (0, 1)
            validation_manifest.append(_scene_metadata(scene, condition, seed))
            flat_index += 1
            if flat_index % 1024 == 0 or flat_index == sizes["validation_pairs"]:
                print(
                    f"R9 validation paired scenes {flat_index}/{sizes['validation_pairs']} "
                    f"({time.perf_counter() - started:.1f}s)",
                    flush=True,
                )

    if flat_index != sizes["validation_pairs"] or len(train_manifest) != sizes["train_pairs"]:
        raise RuntimeError("R9 training or validation split row count mismatch")
    for value in [*train_maps.values(), *validation_maps.values(), train_labels, validation_labels]:
        value.flush()
    del train_maps, validation_maps, train_labels, validation_labels
    out = root / "experiments/D2-A-R9"
    _write_csv(out / "training_scene_manifest.csv", train_manifest)
    _write_csv(out / "validation_scene_manifest.csv", validation_manifest)
    audit = {
        "train_scene_count": len(train_manifest),
        "validation_scene_count": len(validation_manifest),
        "requested_rd_cut_scnr_levels_db": config["target"]["scnr_db"],
        "tolerance_db": float(config["target"]["normalization_tolerance_db"]),
        "maximum_absolute_train_validation_error_db": float(np.max(np.abs(scnr_errors))),
        "fraction_outside_tolerance": 0.0,
        "all_within_tolerance": True,
    }
    _write_json(out / "training_scnr_audit.json", audit)
    return paths, {
        "train_manifest": train_manifest,
        "validation_manifest": validation_manifest,
        "scnr_audit": audit,
    }


def _preflight_train_step_seconds(device: torch.device) -> float:
    rng = np.random.default_rng(16_009)
    x = torch.from_numpy(rng.normal(size=(1024, 36)).astype(np.float32))
    y = torch.from_numpy(np.asarray([0, 1] * 512, dtype=np.float32).reshape(-1, 1))
    model = build_patch_deep_mlp().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    generator = torch.Generator(device="cpu").manual_seed(16_009)
    elapsed: list[float] = []
    for step in range(136):
        order = torch.randperm(len(x), generator=generator)
        start = time.perf_counter()
        batch_x = x.index_select(0, order).to(device, non_blocking=True)
        batch_y = y.index_select(0, order).to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch_x)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, batch_y)
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize(device)
        if step >= 8:
            elapsed.append(time.perf_counter() - start)
    return float(np.mean(elapsed))


def _estimate_full_run(
    config: dict[str, Any], timings: dict[str, float], storage_bytes: int
) -> dict[str, Any]:
    sizes = split_sizes(config)
    total_scenes = sum(
        sizes[key]
        for key in (
            "train_pairs",
            "validation_pairs",
            "calibration_scenes",
            "verification_scenes",
            "development_scenes",
        )
    )
    feature_maps = 2 * (sizes["train_pairs"] + sizes["validation_pairs"]) + sum(
        sizes[key] for key in ("calibration_scenes", "verification_scenes", "development_scenes")
    )
    cfar_maps = sizes["calibration_scenes"] + sizes["verification_scenes"] + sizes["development_scenes"]
    dense_inferences = len(FEATURE_METHODS) * (
        sizes["verification_scenes"] + sizes["development_scenes"]
    )
    training = config["methods"]["learned"]
    epochs = int(training["convergence"]["maximum_epochs"])
    updates_per_epoch = int(np.ceil(sizes["training_rows_per_arm"] / int(training["batch_size"])))
    train_seconds = len(FEATURE_METHODS) * epochs * updates_per_epoch * timings["training_step_seconds"]
    validation_passes = len(FEATURE_METHODS) * epochs * timings["validation_pass_seconds"]
    calibration_scores = len(FEATURE_METHODS) * sizes["calibration_scenes"] * timings["one_patch_score_seconds"]
    total_seconds = (
        total_scenes * timings["generation_seconds_per_scene"]
        + feature_maps * timings["feature_seconds_per_map"]
        + sizes["train_pairs"] * timings["training_patch_build_seconds_per_pair"]
        + cfar_maps * timings["cfar_seconds_per_map"]
        + dense_inferences * timings["full_map_inference_seconds"]
        + calibration_scores
        + train_seconds
        + validation_passes
        + 300.0
    )
    with_margin = total_seconds * 1.25
    return {
        "paired_training_scenes": sizes["train_pairs"],
        "validation_pairs": sizes["validation_pairs"],
        "h0_calibration_scenes": sizes["calibration_scenes"],
        "h0_verification_scenes": sizes["verification_scenes"],
        "h1_development_scenes": sizes["development_scenes"],
        "total_scene_generations": total_scenes,
        "feature_map_passes": feature_maps,
        "ca_cfar_maps": cfar_maps,
        "learned_dense_map_inferences": dense_inferences,
        "training_rows_per_arm_per_epoch": sizes["training_rows_per_arm"],
        "optimizer_updates_per_epoch_per_arm": updates_per_epoch,
        "maximum_training_epochs_per_arm": epochs,
        "estimated_training_seconds_all_arms": train_seconds,
        "estimated_total_seconds_before_margin": total_seconds,
        "estimated_total_hours_with_25pct_margin": with_margin / 3600.0,
        "training_cache_bytes": int(storage_bytes),
    }


def run_preflight(
    root: Path, config: dict[str, Any], source: dict[str, Any], sample_scenes: int = 128
) -> dict[str, Any]:
    device = require_cuda_device(str(config["resource_limits"]["device"]))
    if int(sample_scenes) != 128:
        raise ValueError("the frozen R9 preflight uses exactly 128 deterministic scenes")
    ranges = split_seed_ranges(config)
    free_disk = int(shutil.disk_usage(root.parent).free)
    sizes = split_sizes(config)
    storage_bytes = (
        len(FEATURE_METHODS)
        * (sizes["training_rows_per_arm"] + sizes["validation_rows_per_arm"])
        * 36
        * np.dtype(np.float32).itemsize
        + (sizes["training_rows_per_arm"] + sizes["validation_rows_per_arm"]) * np.dtype(np.int8).itemsize
    )
    if free_disk < int(storage_bytes * 1.1):
        raise RuntimeError(
            f"R9 feature cache needs about {storage_bytes / 2**30:.2f} GiB, "
            f"but only {free_disk / 2**30:.2f} GiB is free"
        )
    signal_config = make_r8_signal_config(source)
    conditions = full_factor_grid(config)
    generation: list[float] = []
    feature: list[float] = []
    cfar: list[float] = []
    scnr_deviations: list[float] = []
    last_features: dict[str, np.ndarray] | None = None
    last_scene: R9Scene | None = None
    preflight_start = int(config["splits"]["seed_ranges"]["preflight"][0])
    for index in range(128):
        condition = conditions[index % len(conditions)]
        started = time.perf_counter()
        scene = generate_r9_scene(
            **_scene_args(condition, preflight_start + index, condition["scnr_db"]),
            source_config=source,
            experiment_config=config,
        )
        generation.append(time.perf_counter() - started)
        _assert_scnr(scene, config)
        scnr_deviations.append(scene.realized_rd_cut_scnr_db - scene.requested_scnr_db)
        started = time.perf_counter()
        h0_features = build_r8_feature_maps(scene.iq_h0, signal_config)
        last_features = build_r8_feature_maps(scene.iq_h1, signal_config)
        feature.append((time.perf_counter() - started) / 2.0)
        started = time.perf_counter()
        power = np.maximum(np.power(10.0, last_features[FEATURE_METHODS[0]][0].astype(np.float64)) - 1e-12, 0.0)
        ca_cfar_score_map(power)
        cfar.append(time.perf_counter() - started)
        if index == 0 and not np.isfinite(h0_features[FEATURE_METHODS[0]]).all():
            raise RuntimeError("R9 preflight generated nonfinite features")
        last_scene = scene
    assert last_features is not None and last_scene is not None

    initial_state = make_initial_state(int(config["methods"]["learned"]["seed"]))
    models: dict[str, FittedR9PatchMLP] = {}
    for method in FEATURE_METHODS:
        model = build_patch_deep_mlp().to(device)
        model.load_state_dict(initial_state)
        models[method] = FittedR9PatchMLP(
            model=model,
            feature_mean=np.zeros(36, dtype=np.float32),
            feature_scale=np.ones(36, dtype=np.float32),
            history={},
        )
    inference_times: list[float] = []
    for method in FEATURE_METHODS:
        samples: list[float] = []
        for _ in range(4):
            started = time.perf_counter()
            models[method].score_map(last_features[method])
            samples.append(time.perf_counter() - started)
        inference_times.append(float(np.mean(samples[1:])))
    patch_rng = np.random.default_rng(16_009)
    negative_doppler, negative_ranges = sample_negative_cuts(
        patch_rng,
        last_scene.truth_doppler_index,
        last_scene.truth_range_index,
        count=int(config["methods"]["learned"]["negative_patches_per_h0"]),
    )
    started = time.perf_counter()
    _extract_scene_patches(
        h0_features,
        negative_doppler,
        negative_ranges,
        last_scene.truth_doppler_index,
        last_scene.truth_range_index,
        0,
    )
    _extract_scene_patches(
        last_features,
        negative_doppler,
        negative_ranges,
        last_scene.truth_doppler_index,
        last_scene.truth_range_index,
        int(config["methods"]["learned"]["positive_oversampling"]),
    )
    patch_build_seconds = time.perf_counter() - started

    validation_x = torch.from_numpy(np.random.default_rng(16_010).normal(size=(sizes["validation_rows_per_arm"], 36)).astype(np.float32))
    validation_y = torch.from_numpy(np.asarray([0, 1] * (sizes["validation_rows_per_arm"] // 2), dtype=np.float32).reshape(-1, 1))
    model = models[FEATURE_METHODS[0]].model
    validation_started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(validation_x), 8192):
            stop = min(start + 8192, len(validation_x))
            logits = model(validation_x[start:stop].to(device))
            torch.nn.functional.binary_cross_entropy_with_logits(
                logits, validation_y[start:stop].to(device)
            )
    torch.cuda.synchronize(device)
    validation_pass_seconds = time.perf_counter() - validation_started
    point = np.zeros((1, 36), dtype=np.float32)
    point_times: list[float] = []
    for _ in range(20):
        started = time.perf_counter()
        models[FEATURE_METHODS[0]].score_patches(point)
        point_times.append(time.perf_counter() - started)
    training_step_seconds = _preflight_train_step_seconds(device)
    timings = {
        "generation_seconds_per_scene": float(np.mean(generation)),
        "feature_seconds_per_map": float(np.mean(feature)),
        "cfar_seconds_per_map": float(np.mean(cfar)),
        "full_map_inference_seconds": float(np.mean(inference_times)),
        "training_patch_build_seconds_per_pair": float(patch_build_seconds),
        "one_patch_score_seconds": float(np.mean(point_times)),
        "training_step_seconds": training_step_seconds,
        "validation_pass_seconds": float(validation_pass_seconds),
    }
    projection = _estimate_full_run(config, timings, storage_bytes)
    maximum_hours = float(config["resource_limits"]["maximum_preflight_full_run_estimate_hours"])
    within_time = projection["estimated_total_hours_with_25pct_margin"] <= maximum_hours
    device_memory = _resource_summary()
    result = {
        "status": "preflight_passed" if within_time else "stop_estimate_exceeds_budget",
        "preflight_is_not_training_or_selection_data": True,
        "deterministic_scene_count": 128,
        "seed_range": [preflight_start, preflight_start + 127],
        "split_seed_ranges": {name: list(value) for name, value in ranges.items()},
        "cut_scnr_audit": {
            "requested_levels_db": config["target"]["scnr_db"],
            "sample_count": len(scnr_deviations),
            "maximum_absolute_error_db": float(np.max(np.abs(scnr_deviations))),
            "fraction_outside_tolerance": 0.0,
        },
        "device": {
            "name": torch.cuda.get_device_name(device),
            "index": device.index,
            "free_disk_bytes_at_start": free_disk,
            "memory_after_preflight": device_memory.get("cuda_memory"),
            "peak_allocated_bytes": device_memory.get("cuda_max_allocated_bytes"),
        },
        "timings": timings,
        "projection": projection,
        "maximum_allowed_projected_hours": maximum_hours,
        "git_sha": _git_sha(root),
        "environment": _environment_record(root),
        "resource": device_memory,
    }
    _write_json(root / "experiments/D2-A-R9/preflight.json", result)
    return result


def _h0_metadata(scene: Any, condition: dict[str, Any], seed: int) -> dict[str, Any]:
    return {
        "base_scene_id": scene.base_scene_id,
        "scene_seed": int(seed),
        **_scene_condition(condition),
        "motion_error_realized_fraction": scene.motion_error_fraction,
        "system_error_gain_db": scene.system_error_gain_db,
        "system_error_phase_rad": scene.system_error_phase_rad,
        "system_error_range_delay_cell": scene.system_error_range_delay_cell,
    }


def _calibrate_thresholds(
    config: dict[str, Any],
    source: dict[str, Any],
    signal_config: dict[str, Any],
    models: dict[str, FittedR9PatchMLP],
) -> tuple[dict[str, dict[str, float]], list[dict[str, Any]]]:
    conditions = h0_factor_grid(config)
    per_cell = int(config["splits"]["h0_calibration_per_nuisance_cell"])
    total = len(conditions) * per_cell
    calibration_scores = np.empty((total, len(CAL_METHODS)), dtype=np.float64)
    rows: list[dict[str, Any]] = []
    flat_index = 0
    started = time.perf_counter()
    for condition_index, condition in enumerate(conditions):
        for scene_index in range(per_cell):
            seed = scene_seed(config, "calibration", condition_index, scene_index, per_cell)
            cut = random_cut(seed, int(config["radar"]["pulses"]), int(config["radar"]["range_cells"]))
            scene = generate_r8_scene(
                **_scene_args(condition, seed, 0.0),
                source_config=source,
                experiment_config=config,
            )
            scores = _score_calibration_cut(scene.iq_h0, signal_config, models, cut)
            for method_index, method in enumerate(CAL_METHODS):
                calibration_scores[flat_index, method_index] = scores[method]
            rows.append(
                {
                    **_h0_metadata(scene, condition, seed),
                    "random_cut_doppler_index": cut[0],
                    "random_cut_range_index": cut[1],
                    **{f"score__{method}": scores[method] for method in CAL_METHODS},
                }
            )
            flat_index += 1
            if flat_index % 1024 == 0 or flat_index == total:
                print(
                    f"R9 H0 calibration scenes {flat_index}/{total} "
                    f"({time.perf_counter() - started:.1f}s)",
                    flush=True,
                )
    if flat_index != total:
        raise RuntimeError("R9 H0 calibration split count mismatch")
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
    models: dict[str, FittedR9PatchMLP],
    thresholds: dict[str, dict[str, float]],
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    conditions = h0_factor_grid(config)
    per_cell = int(config["splits"]["h0_verification_per_nuisance_cell"])
    total = len(conditions) * per_cell
    metadata: list[dict[str, Any]] = []
    false_count = np.zeros((total, len(METHODS), len(PFA_POINTS)), dtype=np.int32)
    random_false = np.zeros_like(false_count, dtype=np.bool_)
    cpi_false = np.zeros_like(false_count, dtype=np.bool_)
    flat_index = 0
    started = time.perf_counter()
    for condition_index, condition in enumerate(conditions):
        for scene_index in range(per_cell):
            seed = scene_seed(config, "verification", condition_index, scene_index, per_cell)
            cut = random_cut(seed, int(config["radar"]["pulses"]), int(config["radar"]["range_cells"]))
            scene = generate_r8_scene(
                **_scene_args(condition, seed, 0.0),
                source_config=source,
                experiment_config=config,
            )
            scores, reference_count = _score_maps(scene.iq_h0, signal_config, models)
            detected = _detection_tensor(scores, reference_count, thresholds)
            false_count[flat_index] = detected.reshape(len(METHODS), len(PFA_POINTS), -1).sum(axis=2)
            random_false[flat_index] = detected[:, :, cut[0], cut[1]]
            cpi_false[flat_index] = false_count[flat_index] > 0
            metadata.append(_h0_metadata(scene, condition, seed))
            flat_index += 1
            if flat_index % 512 == 0 or flat_index == total:
                print(
                    f"R9 H0 verification scenes {flat_index}/{total} "
                    f"({time.perf_counter() - started:.1f}s)",
                    flush=True,
                )
    return metadata, false_count, random_false, cpi_false


def _evaluate_h1(
    config: dict[str, Any],
    source: dict[str, Any],
    signal_config: dict[str, Any],
    models: dict[str, FittedR9PatchMLP],
    thresholds: dict[str, dict[str, float]],
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    conditions = full_factor_grid(config)
    per_cell = int(config["splits"]["h1_development_per_full_factor_cell"])
    total = len(conditions) * per_cell
    metadata: list[dict[str, Any]] = []
    region_hit = np.zeros((total, len(METHODS), len(PFA_POINTS)), dtype=np.bool_)
    truth_hit = np.zeros_like(region_hit)
    flat_index = 0
    started = time.perf_counter()
    for condition_index, condition in enumerate(conditions):
        for scene_index in range(per_cell):
            seed = scene_seed(config, "development", condition_index, scene_index, per_cell)
            scene = generate_r9_scene(
                **_scene_args(condition, seed, condition["scnr_db"]),
                source_config=source,
                experiment_config=config,
            )
            _assert_scnr(scene, config)
            scores, reference_count = _score_maps(scene.iq_h1, signal_config, models)
            detected = _detection_tensor(scores, reference_count, thresholds)
            for method_index in range(len(METHODS)):
                for pfa_index in range(len(PFA_POINTS)):
                    region_hit[flat_index, method_index, pfa_index], truth_hit[flat_index, method_index, pfa_index] = _target_region(
                        detected[method_index, pfa_index], scene
                    )
            metadata.append(_scene_metadata(scene, condition, seed))
            flat_index += 1
            if flat_index % 512 == 0 or flat_index == total:
                print(
                    f"R9 H1 development scenes {flat_index}/{total} "
                    f"({time.perf_counter() - started:.1f}s)",
                    flush=True,
                )
    return metadata, region_hit, truth_hit


def _save_scene_outcomes(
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
    for row_index, metadata in enumerate(h0_metadata):
        row = dict(metadata)
        for method_index, method in enumerate(METHODS):
            for pfa_index, pfa in enumerate(PFA_POINTS):
                tag = PFA_TAGS[pfa]
                row[f"{method}__{tag}__false_cuts"] = int(false_count[row_index, method_index, pfa_index])
                row[f"{method}__{tag}__random_cut_false"] = int(random_false[row_index, method_index, pfa_index])
                row[f"{method}__{tag}__false_cpi"] = int(cpi_false[row_index, method_index, pfa_index])
        h0_rows.append(row)
    _write_csv(out / "h0_verification_scenes.csv", h0_rows)

    h1_rows: list[dict[str, Any]] = []
    for row_index, metadata in enumerate(h1_metadata):
        row = dict(metadata)
        for method_index, method in enumerate(METHODS):
            for pfa_index, pfa in enumerate(PFA_POINTS):
                tag = PFA_TAGS[pfa]
                row[f"{method}__{tag}__target_region_hit"] = int(region_hit[row_index, method_index, pfa_index])
                row[f"{method}__{tag}__truth_cut_hit"] = int(truth_hit[row_index, method_index, pfa_index])
        h1_rows.append(row)
    _write_csv(out / "h1_development_scenes.csv", h1_rows)


def _group_masks(metadata: list[dict[str, Any]], *, h1: bool) -> list[tuple[str, str, np.ndarray]]:
    rows = metadata
    groups: list[tuple[str, str, np.ndarray]] = [("pooled", "all", np.ones(len(rows), dtype=np.bool_))]
    fields = (["scnr_db"] if h1 else []) + ["clutter_id", "motion_error_rms", "system_id"]
    if h1:
        fields.append("target_range_half")
    for field in fields:
        selected = rows if field != "target_range_half" else [row for row in rows if row["clutter_id"] == "range_edge"]
        group_name = "range_edge_target_half" if field == "target_range_half" else field
        for level in sorted({str(row[field]) for row in selected}):
            mask = np.asarray(
                [
                    str(row[field]) == level
                    and (field != "target_range_half" or row["clutter_id"] == "range_edge")
                    for row in rows
                ],
                dtype=np.bool_,
            )
            groups.append((group_name, level, mask))
    factor_fields = (["scnr_db"] if h1 else []) + ["clutter_id", "motion_error_rms", "system_id"]
    keys = sorted({tuple(str(row[field]) for field in factor_fields) for row in rows})
    for key in keys:
        mask = np.asarray(
            [tuple(str(row[field]) for field in factor_fields) == key for row in rows],
            dtype=np.bool_,
        )
        groups.append(("full_factor" if h1 else "full_nuisance", json.dumps(key), mask))
    return groups


def _result_rows(
    h0_metadata: list[dict[str, Any]],
    false_count: np.ndarray,
    random_false: np.ndarray,
    cpi_false: np.ndarray,
    h1_metadata: list[dict[str, Any]],
    region_hit: np.ndarray,
    truth_hit: np.ndarray,
    cell_count: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for group_name, level, mask in _group_masks(h0_metadata, h1=False):
        count = int(mask.sum())
        for method_index, method in enumerate(METHODS):
            for pfa_index, pfa in enumerate(PFA_POINTS):
                selected_false = false_count[mask, method_index, pfa_index]
                rows.append(
                    {
                        "split": "h0_verification",
                        "group_factor": group_name,
                        "group_level": level,
                        "method": method,
                        "pfa_target": pfa,
                        "scene_count": count,
                        "native_cut_count": count * cell_count,
                        "false_cut_count": int(selected_false.sum()),
                        "pfa_cell": float(selected_false.sum() / (count * cell_count)),
                        "random_cut_pfa": float(random_false[mask, method_index, pfa_index].mean()),
                        "pfa_cpi": float(cpi_false[mask, method_index, pfa_index].mean()),
                        "mean_false_cuts_per_cpi": float(selected_false.mean()),
                    }
                )
    for group_name, level, mask in _group_masks(h1_metadata, h1=True):
        count = int(mask.sum())
        for method_index, method in enumerate(METHODS):
            for pfa_index, pfa in enumerate(PFA_POINTS):
                selected_region = region_hit[mask, method_index, pfa_index]
                selected_truth = truth_hit[mask, method_index, pfa_index]
                rows.append(
                    {
                        "split": "h1_development",
                        "group_factor": group_name,
                        "group_level": level,
                        "method": method,
                        "pfa_target": pfa,
                        "scene_count": count,
                        "target_region_detections": int(selected_region.sum()),
                        "target_region_pd": float(selected_region.mean()),
                        "truth_cut_detections": int(selected_truth.sum()),
                        "truth_cut_pd": float(selected_truth.mean()),
                    }
                )
    return rows


def run_experiment(root: Path, config: dict[str, Any], source: dict[str, Any]) -> None:
    out = root / "experiments/D2-A-R9"
    if config["experiment"].get("status") != "frozen_before_model_fitting":
        raise RuntimeError("R9 protocol/config must be frozen and committed before formal fitting")
    preflight_path = out / "preflight.json"
    if not preflight_path.exists() or json.loads(preflight_path.read_text(encoding="utf-8")).get("status") != "preflight_passed":
        raise RuntimeError("R9 formal run requires a passing GPU resource preflight")
    require_cuda_device(str(config["resource_limits"]["device"]))
    ranges = split_seed_ranges(config)
    signal_config = make_r8_signal_config(source)
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "split_seed_ranges.json", {key: list(value) for key, value in ranges.items()})
    _write_json(out / "environment.json", _environment_record(root))
    run_started = time.perf_counter()

    generation_started = time.perf_counter()
    data_paths, data_info = _generate_training_and_validation(root, config, source, signal_config)
    generation_seconds = time.perf_counter() - generation_started
    training_labels = np.load(data_paths["train:labels"], mmap_mode="r")
    validation_labels = np.load(data_paths["validation:labels"], mmap_mode="r")
    initial_state = make_initial_state(int(config["methods"]["learned"]["seed"]))
    models: dict[str, FittedR9PatchMLP] = {}
    training_history: dict[str, Any] = {}
    training_started = time.perf_counter()
    for method in FEATURE_METHODS:
        print(f"R9 fitting {method} on cuda:0", flush=True)
        model = fit_patch_model(
            np.load(data_paths[f"train:{method}"], mmap_mode="r+"),
            training_labels,
            np.load(data_paths[f"validation:{method}"], mmap_mode="r+"),
            validation_labels,
            initial_state=initial_state,
            seed=int(config["methods"]["learned"]["seed"]),
            config=config["methods"]["learned"],
            checkpoint_dir=out / "checkpoints" / method,
        )
        models[method] = model
        training_history[method] = dict(model.history)
        training_history[method]["paired_train_scenes"] = data_info["scnr_audit"]["train_scene_count"]
        training_history[method]["validation_pairs"] = data_info["scnr_audit"]["validation_scene_count"]
        training_history[method]["positive_examples_per_epoch"] = int(training_labels.sum())
        training_history[method]["negative_examples_per_epoch"] = int(len(training_labels) - training_labels.sum())
        _write_json(out / "training_history.json", training_history)
        print(
            f"R9 fitted {method}: epochs={model.history['epochs_completed']} "
            f"converged={model.history.get('converged', False)} "
            f"best_val_bce={model.history['best_validation_loss']:.6f}",
            flush=True,
        )
    training_seconds = time.perf_counter() - training_started
    del training_labels, validation_labels

    calibration_started = time.perf_counter()
    thresholds, calibration_rows = _calibrate_thresholds(config, source, signal_config, models)
    _write_csv(out / "calibration_scores.csv", calibration_rows)
    _write_json(
        out / "thresholds.json",
        {
            "calibration_scene_count": len(calibration_rows),
            "one_uniform_random_physical_cut_per_scene": True,
            "threshold_comparison": "strict_score_greater_than_threshold",
            "thresholds": thresholds,
            "analytic_ca_alpha_uses_available_reference_count_per_cut": True,
        },
    )
    calibration_seconds = time.perf_counter() - calibration_started

    verification_started = time.perf_counter()
    h0_metadata, false_count, random_false, cpi_false = _verify_h0(
        config, source, signal_config, models, thresholds
    )
    verification_seconds = time.perf_counter() - verification_started
    development_started = time.perf_counter()
    h1_metadata, region_hit, truth_hit = _evaluate_h1(
        config, source, signal_config, models, thresholds
    )
    development_seconds = time.perf_counter() - development_started

    _save_scene_outcomes(
        out,
        h0_metadata,
        false_count,
        random_false,
        cpi_false,
        h1_metadata,
        region_hit,
        truth_hit,
    )
    result_rows = _result_rows(
        h0_metadata,
        false_count,
        random_false,
        cpi_false,
        h1_metadata,
        region_hit,
        truth_hit,
        int(config["radar"]["range_doppler_cells_per_cpi"]),
    )
    _write_csv(out / "result.csv", result_rows)
    runtime = {
        "train_validation_data_generation_seconds": float(generation_seconds),
        "training_seconds_all_arms": float(training_seconds),
        "calibration_seconds": float(calibration_seconds),
        "h0_verification_seconds": float(verification_seconds),
        "h1_development_seconds": float(development_seconds),
        "total_seconds": float(time.perf_counter() - run_started),
    }
    train_errors = np.asarray(
        [row["realized_rd_cut_scnr_db"] - row["requested_rd_cut_scnr_db"] for row in data_info["train_manifest"]]
    )
    validation_errors = np.asarray(
        [row["realized_rd_cut_scnr_db"] - row["requested_rd_cut_scnr_db"] for row in data_info["validation_manifest"]]
    )
    development_errors = np.asarray(
        [row["realized_rd_cut_scnr_db"] - row["requested_rd_cut_scnr_db"] for row in h1_metadata]
    )
    metrics = {
        "experiment": config["experiment"],
        "status": "completed_exploratory_development",
        "methods": list(METHODS),
        "learned_methods": {
            method: {
                "parameters": training_history[method]["parameters"],
                "epochs_completed": training_history[method]["epochs_completed"],
                "converged": training_history[method].get("converged", False),
                "stop_reason": training_history[method].get("stop_reason"),
                "optimizer_updates": training_history[method]["optimizer_updates"],
                "training_example_exposures": training_history[method]["training_example_exposures"],
                "best_epoch": training_history[method]["best_epoch"],
                "best_validation_loss": training_history[method]["best_validation_loss"],
                "fit_seconds": training_history[method]["fit_seconds"],
            }
            for method in FEATURE_METHODS
        },
        "factors": {
            "full_h1_factor_cells": len(full_factor_grid(config)),
            "h0_nuisance_cells": len(h0_factor_grid(config)),
            "requested_rd_cut_scnr_db": config["target"]["scnr_db"],
            "clutter_models": list(config["clutter"]["distributions"]),
            "motion_error_rms": config["motion_error"]["relative_platform_speed_rms"],
            "system_error_levels": list(config["system_error"]["levels"]),
        },
        "sample_counts": {
            **split_sizes(config),
            "h0_verification_native_cuts": len(h0_metadata) * int(config["radar"]["range_doppler_cells_per_cpi"]),
        },
        "scnr_realization": {
            "definition": config["target"]["scnr_definition"],
            "tolerance_db": float(config["target"]["normalization_tolerance_db"]),
            "train_max_abs_error_db": float(np.max(np.abs(train_errors))),
            "validation_max_abs_error_db": float(np.max(np.abs(validation_errors))),
            "development_max_abs_error_db": float(np.max(np.abs(development_errors))),
            "fraction_outside_tolerance": 0.0,
        },
        "thresholds": thresholds,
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
            "git_sha": _git_sha(root),
            "runtime": runtime,
            "resource": _resource_summary(),
        },
    )
    print(f"D2-A-R9 complete in {runtime['total_seconds'] / 3600.0:.2f} hours", flush=True)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _normalize_h1_metadata(row: dict[str, Any]) -> dict[str, Any]:
    """Restore the SCNR factor from the saved requested-CUT-SCNR field."""
    normalized = dict(row)
    if "scnr_db" not in normalized:
        normalized["scnr_db"] = float(normalized["requested_rd_cut_scnr_db"])
    else:
        normalized["scnr_db"] = float(normalized["scnr_db"])
    return normalized


def _rebuild_result_table_from_saved_scenes(root: Path, config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[dict[str, str]]]:
    """Reconstruct aggregates from the persisted per-scene outcomes."""
    out = root / "experiments/D2-A-R9"
    h0_rows = _read_csv(out / "h0_verification_scenes.csv")
    h1_rows = _read_csv(out / "h1_development_scenes.csv")
    h1_metadata = [_normalize_h1_metadata(row) for row in h1_rows]
    h0_metadata = [dict(row) for row in h0_rows]
    h0_shape = (len(h0_rows), len(METHODS), len(PFA_POINTS))
    h1_shape = (len(h1_rows), len(METHODS), len(PFA_POINTS))
    false_count = np.zeros(h0_shape, dtype=np.int32)
    random_false = np.zeros(h0_shape, dtype=np.bool_)
    cpi_false = np.zeros(h0_shape, dtype=np.bool_)
    region_hit = np.zeros(h1_shape, dtype=np.bool_)
    truth_hit = np.zeros(h1_shape, dtype=np.bool_)
    for scene_index, row in enumerate(h0_rows):
        for method_index, method in enumerate(METHODS):
            for pfa_index, pfa in enumerate(PFA_POINTS):
                tag = PFA_TAGS[pfa]
                false_count[scene_index, method_index, pfa_index] = int(row[f"{method}__{tag}__false_cuts"])
                random_false[scene_index, method_index, pfa_index] = bool(int(row[f"{method}__{tag}__random_cut_false"]))
                cpi_false[scene_index, method_index, pfa_index] = bool(int(row[f"{method}__{tag}__false_cpi"]))
    for scene_index, row in enumerate(h1_rows):
        for method_index, method in enumerate(METHODS):
            for pfa_index, pfa in enumerate(PFA_POINTS):
                tag = PFA_TAGS[pfa]
                region_hit[scene_index, method_index, pfa_index] = bool(int(row[f"{method}__{tag}__target_region_hit"]))
                truth_hit[scene_index, method_index, pfa_index] = bool(int(row[f"{method}__{tag}__truth_cut_hit"]))
    result_rows = _result_rows(
        h0_metadata,
        false_count,
        random_false,
        cpi_false,
        h1_metadata,
        region_hit,
        truth_hit,
        int(config["radar"]["range_doppler_cells_per_cpi"]),
    )
    _write_csv(out / "result.csv", result_rows)
    return result_rows, h0_rows, h1_rows


def finalize_saved_run(root: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Recover summary artifacts after a post-evaluation aggregation interruption."""
    out = root / "experiments/D2-A-R9"
    result_rows, h0_rows, h1_rows = _rebuild_result_table_from_saved_scenes(root, config)
    train_rows = _read_csv(out / "training_scene_manifest.csv")
    validation_rows = _read_csv(out / "validation_scene_manifest.csv")
    training_history = json.loads((out / "training_history.json").read_text(encoding="utf-8"))
    thresholds_file = json.loads((out / "thresholds.json").read_text(encoding="utf-8"))
    preflight = json.loads((out / "preflight.json").read_text(encoding="utf-8"))

    # These phase timers were printed by the completed runner immediately before
    # the summary-table KeyError. Preserve their displayed precision and label
    # the reconstruction instead of rerunning expensive scene generation.
    phase_timings = {
        "train_scene_generation_seconds": 1594.7,
        "validation_scene_generation_seconds": 375.9,
        "h0_calibration_seconds": 1764.4,
        "h0_verification_seconds": 1536.3,
        "h1_development_seconds": 2114.2,
        "source": "runner progress output at completed phase boundaries; rounded to 0.1 s",
    }
    training_seconds = {
        method: float(training_history[method]["fit_seconds"]) for method in FEATURE_METHODS
    }
    phase_timings["model_fit_seconds_by_method"] = training_seconds
    phase_timings["model_fit_seconds_all_methods"] = float(sum(training_seconds.values()))
    phase_timings["known_phase_total_seconds"] = float(
        phase_timings["train_scene_generation_seconds"]
        + phase_timings["validation_scene_generation_seconds"]
        + phase_timings["model_fit_seconds_all_methods"]
        + phase_timings["h0_calibration_seconds"]
        + phase_timings["h0_verification_seconds"]
        + phase_timings["h1_development_seconds"]
    )
    phase_timings["recovery_note"] = (
        "Only post-evaluation aggregation failed; saved per-scene outcomes and model checkpoints were reused."
    )
    _write_json(out / "run_stage_timings.json", phase_timings)

    train_errors = [
        abs(float(row["realized_rd_cut_scnr_db"]) - float(row["requested_rd_cut_scnr_db"]))
        for row in train_rows
    ]
    validation_errors = [
        abs(float(row["realized_rd_cut_scnr_db"]) - float(row["requested_rd_cut_scnr_db"]))
        for row in validation_rows
    ]
    development_errors = [
        abs(float(row["realized_rd_cut_scnr_db"]) - float(row["requested_rd_cut_scnr_db"]))
        for row in h1_rows
    ]
    metrics = {
        "experiment": config["experiment"],
        "status": "completed_exploratory_development_with_aggregate_recovery",
        "methods": list(METHODS),
        "learned_methods": {
            method: {
                "parameters": training_history[method]["parameters"],
                "epochs_completed": training_history[method]["epochs_completed"],
                "converged": training_history[method].get("converged", False),
                "stop_reason": training_history[method].get("stop_reason"),
                "optimizer_updates": training_history[method]["optimizer_updates"],
                "training_example_exposures": training_history[method]["training_example_exposures"],
                "best_epoch": training_history[method]["best_epoch"],
                "best_validation_loss": training_history[method]["best_validation_loss"],
                "fit_seconds": training_history[method]["fit_seconds"],
            }
            for method in FEATURE_METHODS
        },
        "factors": {
            "full_h1_factor_cells": len(full_factor_grid(config)),
            "h0_nuisance_cells": len(h0_factor_grid(config)),
            "requested_rd_cut_scnr_db": config["target"]["scnr_db"],
            "clutter_models": list(config["clutter"]["distributions"]),
            "motion_error_rms": config["motion_error"]["relative_platform_speed_rms"],
            "system_error_levels": list(config["system_error"]["levels"]),
        },
        "sample_counts": {
            **split_sizes(config),
            "h0_verification_native_cuts": len(h0_rows) * int(config["radar"]["range_doppler_cells_per_cpi"]),
        },
        "scnr_realization": {
            "definition": config["target"]["scnr_definition"],
            "tolerance_db": float(config["target"]["normalization_tolerance_db"]),
            "train_max_abs_error_db": float(max(train_errors)),
            "validation_max_abs_error_db": float(max(validation_errors)),
            "development_max_abs_error_db": float(max(development_errors)),
            "fraction_outside_tolerance": 0.0,
        },
        "thresholds": thresholds_file["thresholds"],
        "runtime": phase_timings,
        "resource": {
            "formal_run_resource_capture": "not persisted before the summary-stage interruption",
            "preflight_device": preflight["device"],
            "preflight_projection_hours_with_margin": preflight["projection"]["estimated_total_hours_with_25pct_margin"],
        },
        "result_table_rows": len(result_rows),
        "scene_summary_files": ["h0_verification_scenes.csv", "h1_development_scenes.csv"],
        "aggregate_recovery": {
            "original_error": "KeyError: scnr_db missing from H1 summary metadata",
            "recovered_from": ["h0_verification_scenes.csv", "h1_development_scenes.csv"],
            "training_or_scoring_repeated": False,
        },
        "no_final_blind": True,
        "pfa_1e_minus_6_qualification": "NOT_VERIFIED",
    }
    _write_json(out / "metrics.json", metrics)
    completion = {
        "status": "completed_after_aggregate_recovery",
        "evaluation_code_sha": json.loads((out / "environment.json").read_text(encoding="utf-8"))["git_sha"],
        "finalization_code_sha": _git_sha(root),
        "recovered_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "known_phase_total_seconds": phase_timings["known_phase_total_seconds"],
        "resource": metrics["resource"],
    }
    _write_json(out / "run_completion.json", completion)
    return {"result_table_rows": len(result_rows), "metrics": metrics, "completion": completion}


def _verify_aggregate_rows(
    out: Path,
    h0_rows: list[dict[str, str]],
    h1_rows: list[dict[str, str]],
    result_rows: list[dict[str, str]],
    cell_count: int,
) -> list[str]:
    failures: list[str] = []
    pooled = {
        (row["split"], row["method"], row["pfa_target"]): row
        for row in result_rows
        if row["group_factor"] == "pooled" and row["group_level"] == "all"
    }
    method_pfas = [
        (method, str(pfa))
        for method in METHODS
        for pfa in PFA_POINTS
    ]
    for method, pfa in method_pfas:
        tag = PFA_TAGS[float(pfa)]
        h0_selected = h0_rows
        false_count = sum(int(row[f"{method}__{tag}__false_cuts"]) for row in h0_selected)
        random_count = sum(int(row[f"{method}__{tag}__random_cut_false"]) for row in h0_selected)
        cpi_count = sum(int(row[f"{method}__{tag}__false_cpi"]) for row in h0_selected)
        h0_summary = pooled.get(("h0_verification", method, pfa))
        if h0_summary is None:
            failures.append(f"missing pooled H0 result row for {method} at Pfa={pfa}")
            continue
        n_h0 = len(h0_selected)
        expected_h0 = {
            "false_cut_count": false_count,
            "native_cut_count": n_h0 * cell_count,
            "pfa_cell": false_count / (n_h0 * cell_count),
            "random_cut_pfa": random_count / n_h0,
            "pfa_cpi": cpi_count / n_h0,
            "mean_false_cuts_per_cpi": false_count / n_h0,
        }
        for field, expected in expected_h0.items():
            actual = float(h0_summary[field])
            if abs(actual - float(expected)) > 1e-12:
                failures.append(f"H0 pooled {field} mismatch for {method} at Pfa={pfa}")

        region_count = sum(int(row[f"{method}__{tag}__target_region_hit"]) for row in h1_rows)
        truth_count = sum(int(row[f"{method}__{tag}__truth_cut_hit"]) for row in h1_rows)
        h1_summary = pooled.get(("h1_development", method, pfa))
        if h1_summary is None:
            failures.append(f"missing pooled H1 result row for {method} at Pfa={pfa}")
            continue
        n_h1 = len(h1_rows)
        expected_h1 = {
            "target_region_detections": region_count,
            "target_region_pd": region_count / n_h1,
            "truth_cut_detections": truth_count,
            "truth_cut_pd": truth_count / n_h1,
        }
        for field, expected in expected_h1.items():
            actual = float(h1_summary[field])
            if abs(actual - float(expected)) > 1e-12:
                failures.append(f"H1 pooled {field} mismatch for {method} at Pfa={pfa}")
    return failures


def verify_artifacts(root: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Recompute split, SCNR, convergence and pooled results from saved artifacts."""
    out = root / "experiments/D2-A-R9"
    sizes = split_sizes(config)
    tolerance = float(config["target"]["normalization_tolerance_db"])
    split_paths = {
        "train": out / "training_scene_manifest.csv",
        "validation": out / "validation_scene_manifest.csv",
        "calibration": out / "calibration_scores.csv",
        "verification": out / "h0_verification_scenes.csv",
        "development": out / "h1_development_scenes.csv",
    }
    missing = [str(path) for path in [*split_paths.values(), out / "training_history.json", out / "result.csv"] if not path.is_file()]
    if missing:
        report = {"status": "verification_failed_missing_artifacts", "missing": missing}
        _write_json(out / "artifact_verification.json", report)
        return report

    split_rows = {name: _read_csv(path) for name, path in split_paths.items()}
    expected_counts = {
        "train": sizes["train_pairs"],
        "validation": sizes["validation_pairs"],
        "calibration": sizes["calibration_scenes"],
        "verification": sizes["verification_scenes"],
        "development": sizes["development_scenes"],
    }
    failures: list[str] = []
    for split, expected in expected_counts.items():
        if len(split_rows[split]) != expected:
            failures.append(f"{split} has {len(split_rows[split])} rows; expected {expected}")

    ids = {split: [row["base_scene_id"] for row in rows] for split, rows in split_rows.items()}
    id_sets = {split: set(values) for split, values in ids.items()}
    for split, values in ids.items():
        if len(values) != len(id_sets[split]):
            failures.append(f"{split} contains duplicate base_scene_id values")
    for left, right in itertools.combinations(id_sets, 2):
        if id_sets[left].intersection(id_sets[right]):
            failures.append(f"{left} and {right} base_scene_id sets overlap")

    scnr_counts: dict[str, int] = {}
    for split in ("train", "validation", "development"):
        errors = [
            abs(float(row["realized_rd_cut_scnr_db"]) - float(row["requested_rd_cut_scnr_db"]))
            for row in split_rows[split]
        ]
        bad = sum(value > tolerance for value in errors)
        scnr_counts[split] = len(errors)
        if bad:
            failures.append(f"{split} has {bad} scenes outside the ±{tolerance:g} dB CUT SCNR tolerance")

    training_history = json.loads((out / "training_history.json").read_text(encoding="utf-8"))
    convergence: dict[str, Any] = {}
    for method in FEATURE_METHODS:
        history = training_history.get(method)
        if history is None:
            failures.append(f"training history missing learned method {method}")
            continue
        if int(history.get("parameters", -1)) != 50689:
            failures.append(f"{method} parameter count differs from 50,689")
        if not history.get("converged", False):
            failures.append(f"{method} did not reach the frozen validation plateau")
        for checkpoint in (
            out / "checkpoints" / method / "best.pt",
            out / "checkpoints" / method / "last.pt",
            out / "checkpoints" / method / "latest.pt",
        ):
            if not checkpoint.is_file():
                failures.append(f"{method} checkpoint missing: {checkpoint.name}")
        if all(
            (out / "checkpoints" / method / filename).is_file()
            for filename in ("best.pt", "last.pt", "latest.pt")
        ):
            best_checkpoint = torch.load(
                out / "checkpoints" / method / "best.pt", map_location="cpu", weights_only=False
            )
            last_checkpoint = torch.load(
                out / "checkpoints" / method / "last.pt", map_location="cpu", weights_only=False
            )
            latest_checkpoint = torch.load(
                out / "checkpoints" / method / "latest.pt", map_location="cpu", weights_only=False
            )
            if int(last_checkpoint.get("epoch", -1)) != int(history["epochs_completed"]):
                failures.append(f"{method} last checkpoint epoch differs from training history")
            if any(
                not torch.equal(last_checkpoint["model_state"][key], latest_checkpoint["model_state"][key])
                for key in last_checkpoint["model_state"]
            ):
                failures.append(f"{method} latest checkpoint does not match the saved last state")
            if int(best_checkpoint.get("best_epoch", -1)) != int(history["best_epoch"]):
                failures.append(f"{method} best checkpoint epoch differs from training history")
            same_best_and_last = all(
                torch.equal(best_checkpoint["model_state"][key], last_checkpoint["model_state"][key])
                for key in best_checkpoint["model_state"]
            )
            if int(history["best_epoch"]) < int(history["epochs_completed"]) and same_best_and_last:
                failures.append(f"{method} last checkpoint unexpectedly matches an earlier best epoch")
        convergence[method] = {
            "epochs_completed": history.get("epochs_completed"),
            "converged": history.get("converged", False),
            "stop_reason": history.get("stop_reason"),
            "best_epoch": history.get("best_epoch"),
            "best_validation_loss": history.get("best_validation_loss"),
        }

    result_rows = _read_csv(out / "result.csv")
    failures.extend(
        _verify_aggregate_rows(
            out,
            split_rows["verification"],
            split_rows["development"],
            result_rows,
            int(config["radar"]["range_doppler_cells_per_cpi"]),
        )
    )
    status = "verification_passed" if not failures else "verification_failed"
    report = {
        "status": status,
        "checked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "expected_split_counts": expected_counts,
        "split_id_counts": {split: len(values) for split, values in ids.items()},
        "split_ids_disjoint": not any("overlap" in failure for failure in failures),
        "scnr_checked_counts": scnr_counts,
        "scnr_tolerance_db": tolerance,
        "learned_method_convergence": convergence,
        "pooled_results_recomputed_from_scene_rows": not any("pooled" in failure for failure in failures),
        "failures": failures,
    }
    _write_json(out / "artifact_verification.json", report)
    return report


def refit_checkpoints(root: Path, config: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    """Regenerate only training inputs and checkpoints, preserving evaluation outputs."""
    out = root / "experiments/D2-A-R9"
    if config["experiment"].get("status") != "frozen_before_model_fitting":
        raise RuntimeError("R9 checkpoint refit requires the frozen experiment config")
    preflight_path = out / "preflight.json"
    if not preflight_path.is_file() or json.loads(preflight_path.read_text(encoding="utf-8")).get("status") != "preflight_passed":
        raise RuntimeError("R9 checkpoint refit requires a passing GPU resource preflight")
    require_cuda_device(str(config["resource_limits"]["device"]))

    history_path = out / "training_history.json"
    if not history_path.is_file():
        raise RuntimeError("R9 checkpoint refit requires saved training history")
    original_history = json.loads(history_path.read_text(encoding="utf-8"))
    original_manifests = {
        name: _read_csv(out / f"{name}_scene_manifest.csv")
        for name in ("training", "validation")
    }
    audit_path = out / "training_scnr_audit.json"
    original_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    checkpoint_root = out / "checkpoints"
    for method in FEATURE_METHODS:
        if method not in original_history or not (checkpoint_root / method / "best.pt").is_file():
            raise RuntimeError(f"R9 checkpoint refit lacks the saved history or best checkpoint for {method}")

    signal_config = make_r8_signal_config(source)
    started = time.perf_counter()
    repaired: dict[str, Any] = {}
    replacement_paths: dict[str, tuple[Path, Path]] = {}
    try:
        data_paths, data_info = _generate_training_and_validation(root, config, source, signal_config)
        for name in ("training", "validation"):
            regenerated = _read_csv(out / f"{name}_scene_manifest.csv")
            previous = original_manifests[name]
            if [(row["base_scene_id"], row["scene_seed"]) for row in regenerated] != [
                (row["base_scene_id"], row["scene_seed"]) for row in previous
            ]:
                raise RuntimeError(f"R9 {name} scene identities changed during checkpoint refit")

        train_labels = np.load(data_paths["train:labels"], mmap_mode="r")
        validation_labels = np.load(data_paths["validation:labels"], mmap_mode="r")
        initial_state = make_initial_state(int(config["methods"]["learned"]["seed"]))
        with tempfile.TemporaryDirectory(prefix="radardistill-r9-refit-", dir=str(root.parent)) as temporary:
            temporary_root = Path(temporary)
            for method in FEATURE_METHODS:
                temporary_checkpoints = temporary_root / method
                print(f"R9 checkpoint refit {method} on cuda:0", flush=True)
                fitted = fit_patch_model(
                    np.load(data_paths[f"train:{method}"], mmap_mode="r+"),
                    train_labels,
                    np.load(data_paths[f"validation:{method}"], mmap_mode="r+"),
                    validation_labels,
                    initial_state=initial_state,
                    seed=int(config["methods"]["learned"]["seed"]),
                    config=config["methods"]["learned"],
                    checkpoint_dir=temporary_checkpoints,
                )
                saved_best = torch.load(
                    checkpoint_root / method / "best.pt", map_location="cpu", weights_only=False
                )
                refit_best = torch.load(
                    temporary_checkpoints / "best.pt", map_location="cpu", weights_only=False
                )
                if saved_best["model_state"].keys() != refit_best["model_state"].keys() or any(
                    not torch.equal(saved_best["model_state"][key], refit_best["model_state"][key])
                    for key in saved_best["model_state"]
                ):
                    raise RuntimeError(f"{method} refit best weights differ; saved evaluation must not be reused")
                previous = original_history[method]
                if (
                    int(fitted.history["epochs_completed"]) != int(previous["epochs_completed"])
                    or int(fitted.history["best_epoch"]) != int(previous["best_epoch"])
                    or not np.isclose(
                        float(fitted.history["best_validation_loss"]),
                        float(previous["best_validation_loss"]),
                        rtol=0.0,
                        atol=1e-7,
                    )
                ):
                    raise RuntimeError(f"{method} refit convergence differs from saved training history")
                last_checkpoint = torch.load(
                    temporary_checkpoints / "last.pt", map_location="cpu", weights_only=False
                )
                if int(last_checkpoint["epoch"]) != int(fitted.history["epochs_completed"]):
                    raise RuntimeError(f"{method} refit last checkpoint is not the final epoch")
                replacement_paths[method] = (
                    temporary_checkpoints / "last.pt",
                    temporary_checkpoints / "latest.pt",
                )
                repaired[method] = {
                    "best_epoch": int(fitted.history["best_epoch"]),
                    "last_epoch": int(fitted.history["epochs_completed"]),
                    "best_weights_bitwise_identical_to_evaluated_checkpoint": True,
                    "best_validation_loss": float(fitted.history["best_validation_loss"]),
                    "refit_seconds": float(fitted.history["fit_seconds"]),
                }

            for method, (last_path, latest_path) in replacement_paths.items():
                shutil.copy2(last_path, checkpoint_root / method / "last.pt")
                shutil.copy2(latest_path, checkpoint_root / method / "latest.pt")
        del train_labels, validation_labels
    except Exception:
        for name, rows in original_manifests.items():
            _write_csv(out / f"{name}_scene_manifest.csv", rows)
        _write_json(audit_path, original_audit)
        raise

    report = {
        "status": "checkpoints_repaired_saved_evaluation_preserved",
        "repair_code_sha": _git_sha(root),
        "elapsed_seconds": float(time.perf_counter() - started),
        "training_validation_scene_counts": {
            "training": data_info["scnr_audit"]["train_scene_count"],
            "validation": data_info["scnr_audit"]["validation_scene_count"],
        },
        "method_checkpoints": repaired,
        "evaluation_reused": True,
        "reason": "All refit best model states matched the evaluated checkpoints bitwise; only last/latest checkpoints were repaired.",
    }
    _write_json(out / "checkpoint_repair.json", report)
    completion_path = out / "run_completion.json"
    if completion_path.is_file():
        completion = json.loads(completion_path.read_text(encoding="utf-8"))
        completion["checkpoint_repair"] = {
            "status": report["status"],
            "repair_code_sha": report["repair_code_sha"],
            "evaluation_reused": True,
        }
        _write_json(completion_path, completion)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true", help="measure CUDA throughput and full-run feasibility")
    mode.add_argument("--run", action="store_true", help="run the frozen train/calibration/verification/development splits")
    mode.add_argument("--finalize-saved-run", action="store_true", help="rebuild aggregate outputs from completed saved scene files")
    mode.add_argument("--verify-artifacts", action="store_true", help="audit saved splits, convergence and pooled metrics")
    mode.add_argument("--refit-checkpoints", action="store_true", help="regenerate training data and repair last-epoch GPU checkpoints")
    parser.add_argument("--sample-scenes", type=int, default=128)
    args = parser.parse_args()
    config, source = load_configs()
    if args.preflight:
        result = run_preflight(ROOT, config, source, args.sample_scenes)
        print(json.dumps(_json_safe(result), indent=2, ensure_ascii=False), flush=True)
        if result["status"] != "preflight_passed":
            raise SystemExit(2)
    elif args.run:
        run_experiment(ROOT, config, source)
    elif args.finalize_saved_run:
        report = finalize_saved_run(ROOT, config)
        print(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), flush=True)
    elif args.refit_checkpoints:
        report = refit_checkpoints(ROOT, config, source)
        print(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), flush=True)
    else:
        report = verify_artifacts(ROOT, config)
        print(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), flush=True)
        if report["status"] != "verification_passed":
            raise SystemExit(2)


if __name__ == "__main__":
    main()
