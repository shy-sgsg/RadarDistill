#!/usr/bin/env python3
"""Execute the frozen D2-A-R7-U/V U5 calibration and independent evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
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
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from radardistill.d2a_dense_detection import local_peak_mask, physical_grid, run_ca_cfar_dense, run_fft_dense
from radardistill.evaluation.d2a_r7d import make_no_clutter_pair
from radardistill.evaluation.d2a_r7uv_u5 import (
    METHODS,
    PAIRS,
    SCORE_DTYPES,
    WORKPOINTS,
    batched_local_peak_mask,
    clopper_pearson_interval,
    compact_h0_event_summary,
    count_equal_stream,
    estimate_top_parameters,
    higher_quantile_inplace,
    make_result,
    method_valid_masks,
    paired_bootstrap_interval,
    score_all_methods,
    score_classical_batch,
    summarize_h1_errors,
)
from radardistill.evaluation.d2a_r7t import wrap_doppler_error
from radardistill.simulation.d2a import generate_d2a_paired_batch
from radardistill.students.d2a_r7uv import UFFTDense, URawDense

EXPERIMENT = ROOT / "experiments/D2-A-R7-UV"
U5_DIR = EXPERIMENT / "U5"
CONFIG_PATH = EXPERIMENT / "master_config.yaml"
MANIFEST_PATH = EXPERIMENT / "U1/scene_manifest.json"
SOURCE_CONFIG_PATH = ROOT / "experiments/D2-A-E001/config.yaml"
SNR_KEYS = ("-10.0", "0.0", "10.0")
SNR_VALUES = (-10.0, 0.0, 10.0)
N_CAL_PER_SNR = 32768
N_VER_PER_SNR = 32768
N_H1_PER_SNR = 2048
BATCH_SIZE = 32
CONFIDENCE = 0.95
BOOTSTRAP_REPLICATES = 2000
RANDOM_CUT_SEED = 2026112805
H0_BOOTSTRAP_SEED = 2026112806
H1_BOOTSTRAP_SEED = 2026112807


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False, default=_json_default)
        stream.write("\n")
    os.replace(temporary, path)


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"expected a YAML mapping in {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON mapping in {path}")
    return value


def _load_models(device: torch.device) -> tuple[dict[str, torch.nn.Module], dict[str, str]]:
    manifest = _load_json(EXPERIMENT / "U4/checkpoint_manifest.json")
    models: dict[str, torch.nn.Module] = {}
    hashes: dict[str, str] = {}
    for method, model_type in (("U-RawDense", URawDense), ("U-FFTDense", UFFTDense)):
        relative = manifest["models"][method]["checkpoints"]["best"]["path"]
        checkpoint = EXPERIMENT / "U4" / relative
        digest = _sha256(checkpoint)
        expected = manifest["models"][method]["checkpoints"]["best"]["sha256"]
        if digest != expected:
            raise RuntimeError(f"{method} best checkpoint hash differs from the committed U4 manifest")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if payload.get("model_id") != method or int(payload.get("update", -1)) != 9600:
            raise RuntimeError(f"{method} checkpoint identity/update does not match frozen U4 selection")
        if payload.get("protocol_version") != "1.6":
            raise RuntimeError(f"{method} checkpoint protocol version is unexpected")
        model = model_type()
        model.load_state_dict(payload["model_state"], strict=True)
        model.to(device=device, dtype=torch.float32)
        model.eval()
        models[method] = model
        hashes[method] = digest
    return models, hashes


def _check_device(device_name: str) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("U5 requires the frozen CUDA device; refusing CPU fallback")
    if torch.cuda.device_count() < 1:
        raise RuntimeError("U5 requires CUDA device 0")
    actual = torch.cuda.get_device_name(0)
    if actual != device_name:
        raise RuntimeError(f"U5 requires {device_name}; CUDA:0 reports {actual}")
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True,
    )
    fields = [item.strip() for item in smi.stdout.strip().split(",")]
    if len(fields) != 5 or fields[0] != device_name:
        raise RuntimeError("nvidia-smi and PyTorch disagree on the required CUDA device")
    return {
        "device": "cuda:0",
        "gpu_name": actual,
        "compute_capability": [int(props.major), int(props.minor)],
        "torch_version": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_total_memory_bytes": int(total_bytes),
        "cuda_free_memory_bytes": int(free_bytes),
        "nvidia_smi": {
            "gpu_name": fields[0], "driver_version": fields[1],
            "memory_total_mib": int(fields[2]), "memory_used_mib": int(fields[3]),
            "gpu_utilization_percent": int(fields[4]),
        },
    }


def _velocity(seed: int, count: int, limits: list[float]) -> np.ndarray:
    child = np.random.SeedSequence(int(seed)).spawn(4)[3]
    return np.random.default_rng(child).uniform(float(limits[0]), float(limits[1]), size=count)


def _generate_batch(planned: dict[str, Any], source_config: dict[str, Any], config: dict[str, Any]):
    seed = int(planned["batch_seed"])
    count = int(planned["count"])
    snr = np.asarray(planned["snr_db"], dtype=np.float64)
    if snr.shape != (count,) or not np.isfinite(snr).all():
        raise RuntimeError("U1 batch SNR list disagrees with its registered count")
    velocity = _velocity(seed, count, config["physics"]["target_velocity_mps"])
    generated = generate_d2a_paired_batch(
        count,
        seed,
        snr,
        0.0,
        source_config,
        scenario_id="separated",
        target_radial_velocity_mps=velocity,
    )
    h0, h1 = make_no_clutter_pair(generated)
    expected_h1 = np.asarray(generated.noise_iq + generated.target_signal_iq, dtype=np.complex64)
    if not np.array_equal(h0, generated.noise_iq) or not np.array_equal(h1, expected_h1):
        raise RuntimeError(f"U1 replay seed {seed} violates paired no-clutter IQ construction")
    ids = [str(item) for item in planned["scene_ids"]]
    if [str(item) for item in generated.base_scene_id] != ids:
        raise RuntimeError(f"U1 replay seed {seed} produced scene identities outside its manifest")
    if not np.array_equal(np.asarray(generated.snr_db, dtype=np.float64), snr):
        raise RuntimeError(f"U1 replay seed {seed} changed the frozen SNR labels")
    return generated, h0, h1


def _prepare_configs(config: dict[str, Any]) -> dict[str, Any]:
    source = _load_yaml(SOURCE_CONFIG_PATH)
    source["clutter"]["scatterer_count"] = 1
    checks = (
        (int(source["radar"]["channel_count"]), int(config["physics"]["channels"])),
        (int(source["radar"]["pulse_count"]), int(config["physics"]["pulses"])),
        (int(source["radar"]["range_bin_count"]), int(config["physics"]["range_cells"])),
        (float(source["radar"]["prf_hz"]), float(config["physics"]["prf_hz"])),
    )
    if any(left != right for left, right in checks):
        raise RuntimeError("source radar config no longer matches the frozen U1 physical setup")
    return source


def _fidelity_gate(
    manifest: dict[str, Any], source_config: dict[str, Any], config: dict[str, Any], output: Path
) -> dict[str, Any]:
    if output.exists():
        return _load_json(output)
    planned = manifest["splits"]["train"]["batches"][0]
    generated, h0, _ = _generate_batch(planned, source_config, config)
    fft_batch, cfar_batch, _ = score_classical_batch(h0, source_config)
    fft_max = 0.0
    cfar_max = 0.0
    peak_mismatch_count = 0
    grid = physical_grid(source_config)
    fft_peaks = batched_local_peak_mask(fft_batch, grid.fft_valid_cut_mask)
    cfar_peaks = batched_local_peak_mask(cfar_batch, grid.ca_cfar_valid_cut_mask)
    for index in range(len(h0)):
        reference_fft = run_fft_dense(h0[index], source_config).score_map
        reference_cfar = run_ca_cfar_dense(h0[index], source_config).score_map
        fft_max = max(fft_max, float(np.max(np.abs(fft_batch[index] - reference_fft))))
        cfar_max = max(cfar_max, float(np.max(np.abs(cfar_batch[index] - reference_cfar))))
        if not np.allclose(fft_batch[index], reference_fft, rtol=1e-12, atol=1e-12):
            raise RuntimeError(f"batched B0 differs from R7-T on registered train CPI {index}")
        if not np.allclose(cfar_batch[index], reference_cfar, rtol=1e-12, atol=1e-12):
            raise RuntimeError(f"batched B1 differs from R7-T on registered train CPI {index}")
        if not np.array_equal(fft_peaks[index], local_peak_mask(reference_fft, grid.fft_valid_cut_mask)):
            peak_mismatch_count += 1
        if not np.array_equal(cfar_peaks[index], local_peak_mask(reference_cfar, grid.ca_cfar_valid_cut_mask)):
            peak_mismatch_count += 1
    if peak_mismatch_count:
        raise RuntimeError(f"batched R7-T candidate masks differed in {peak_mismatch_count} score maps")
    result = {
        "status": "PASS",
        "data_source": "first registered U1 Train batch; not a U5 evaluation split",
        "scene_count": int(len(h0)),
        "batch_seed": int(planned["batch_seed"]),
        "b0_max_abs_score_difference": fft_max,
        "b1_max_abs_score_difference": cfar_max,
        "local_peak_mask_mismatch_count": peak_mismatch_count,
        "comparison": "all 32 B0/B1 score maps and deterministic local-peak masks against unchanged R7-T single-CPI functions; score rtol=1e-12, atol=1e-12",
        "iq_persisted": False,
    }
    _write_json(output, result)
    del generated, h0
    return result


def _iter_split_batches(split: dict[str, Any]):
    batches = split.get("batches")
    if not isinstance(batches, list) or not batches:
        raise ValueError("U1 split has no registered generation batches")
    yield from batches


def _snr_key(value: float) -> str:
    return f"{float(value):.1f}"


def _status_update(stage: str, status: str, detail: dict[str, Any] | None = None) -> None:
    current = _load_json(U5_DIR / "status.json") if (U5_DIR / "status.json").exists() else {
        "experiment_id": "D2-A-R7-UV", "status": "U5_RUNNING", "stages": {}
    }
    current["status"] = "U5_RUNNING" if status != "complete" else current.get("status", "U5_RUNNING")
    current.setdefault("stages", {})[stage] = {"status": status, **(detail or {})}
    _write_json(U5_DIR / "status.json", current)


def _calibrate(
    manifest: dict[str, Any], source_config: dict[str, Any], config: dict[str, Any],
    models: dict[str, torch.nn.Module], device: torch.device,
    checkpoint_hashes: dict[str, str], runtime: dict[str, Any],
) -> None:
    output = U5_DIR / "thresholds.json"
    if output.exists():
        raise FileExistsError("U5 thresholds already exist; calibration is immutable")
    scratch = U5_DIR / ".calibration_scratch"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    masks = method_valid_masks(source_config)
    n_valid = {method: int(np.count_nonzero(masks[method])) for method in METHODS}
    total_scenes = int(manifest["splits"]["h0_calibration"]["count"])
    if total_scenes != N_CAL_PER_SNR * len(SNR_KEYS):
        raise RuntimeError("H0-CAL total differs from the frozen U1 split")
    score_files: dict[str, np.memmap] = {}
    maxima = {method: np.empty(total_scenes, dtype=np.float64) for method in METHODS}
    offsets = {snr: 0 for snr in SNR_KEYS}
    for method in METHODS:
        path = scratch / f"{method.replace('-', '_')}.scores.dat"
        score_files[method] = np.memmap(
            path, mode="w+", dtype=SCORE_DTYPES[method], shape=(total_scenes * n_valid[method],)
        )
    started = time.perf_counter()
    batch_count = 0
    split = manifest["splits"]["h0_calibration"]
    for planned in _iter_split_batches(split):
        generated, h0, _ = _generate_batch(planned, source_config, config)
        snr_values = np.asarray(planned["snr_db"], dtype=np.float64)
        if not np.all(snr_values == snr_values[0]):
            raise RuntimeError("H0-CAL registered batches must be single-SNR chunks")
        snr = _snr_key(float(snr_values[0]))
        if snr not in offsets:
            raise RuntimeError(f"unregistered H0-CAL SNR {snr}")
        base = SNR_KEYS.index(snr) * N_CAL_PER_SNR + offsets[snr]
        scores, score_times = score_all_methods(h0, source_config, models, device)
        runtime["score_seconds"]["H0-CAL"] = {
            key: runtime["score_seconds"].get("H0-CAL", {}).get(key, 0.0) + float(value)
            for key, value in score_times.items()
        }
        count = len(h0)
        for method in METHODS:
            mask = masks[method]
            valid_scores = scores[method][:, mask]
            start = base * n_valid[method]
            stop = (base + count) * n_valid[method]
            score_files[method][start:stop] = valid_scores.reshape(-1).astype(SCORE_DTYPES[method], copy=False)
            maxima[method][base : base + count] = np.max(valid_scores, axis=1)
        offsets[snr] += count
        batch_count += 1
        if batch_count % 128 == 0 or batch_count == len(split["batches"]):
            completed = sum(offsets.values())
            print(f"U5 H0-CAL {completed}/{total_scenes} CPI; replay and score elapsed {time.perf_counter()-started:.1f}s", flush=True)
        del generated, h0, scores
    if any(offsets[snr] != N_CAL_PER_SNR for snr in SNR_KEYS):
        raise RuntimeError(f"H0-CAL replay counts differ from frozen strata: {offsets}")
    thresholds: dict[str, Any] = {
        "protocol_version": "1.6",
        "operational_protocol": "U5/protocol_amendment_v1.6.md",
        "status": "FROZEN_FROM_H0_CAL_ONLY",
        "fitted_on_split": "H0-CAL",
        "u1_manifest_sha256": _sha256(MANIFEST_PATH),
        "u5_code_git_sha": _git_sha(),
        "best_checkpoint_sha256": checkpoint_hashes,
        "snr_db": list(SNR_VALUES),
        "method_valid_cut_counts": n_valid,
        "calibration_cpi_count_by_snr": {snr: N_CAL_PER_SNR for snr in SNR_KEYS},
        "quantile_method": "higher",
        "comparator": "strict_greater_than",
        "workpoints": {},
    }
    pfas = {"cell_pfa_1e-2": 0.01, "cell_pfa_1e-3": 0.001}
    for method in METHODS:
        file = score_files[method]
        file.flush()
        n_scores = int(file.size)
        method_result: dict[str, Any] = {}
        for workpoint, target in pfas.items():
            threshold, order_index = higher_quantile_inplace(file, target)
            tie_count = count_equal_stream(file, threshold)
            method_result[workpoint] = {
                "threshold": threshold,
                "target_pfa_cell": target,
                "calibration_statistic": "all valid CUT scores equally pooled over registered equal-size SNR strata",
                "calibration_statistic_count": n_scores,
                "higher_quantile_order_index_zero_based": order_index,
                "calibration_threshold_tie_count": tie_count,
            }
        cpi_threshold = float(np.quantile(maxima[method], 0.99, method="higher"))
        method_result["cpi_pfa_0.01"] = {
            "threshold": cpi_threshold,
            "target_pfa_cpi": 0.01,
            "calibration_statistic": "one maximum valid CUT score per H0-CAL CPI, all registered SNR strata pooled equally",
            "calibration_statistic_count": int(maxima[method].size),
            "higher_quantile_order_index_zero_based": int(math.ceil((maxima[method].size - 1) * 0.99)),
            "calibration_threshold_tie_count": int(np.count_nonzero(maxima[method] == cpi_threshold)),
        }
        thresholds["workpoints"][method] = method_result
    for file in score_files.values():
        file.flush()
        file._mmap.close()
    score_files.clear()
    del file
    shutil.rmtree(scratch)
    thresholds["calibration_runtime_seconds"] = float(time.perf_counter() - started)
    _write_json(output, thresholds)
    runtime["stage_wall_seconds"]["H0-CAL"] = thresholds["calibration_runtime_seconds"]
    _write_json(U5_DIR / "runtime.json", runtime)
    _status_update("calibrate", "complete", {"threshold_file": str(output.relative_to(ROOT)), "cpi": total_scenes})
    print("U5 H0-CAL thresholds frozen from calibration data only.", flush=True)


def _thresholds_by_workpoint(threshold_data: dict[str, Any], method: str, workpoint: str) -> float:
    try:
        return float(threshold_data["workpoints"][method][workpoint]["threshold"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"missing frozen threshold for {method}/{workpoint}") from exc


def _make_h0_accumulator(method: str, masks: dict[str, np.ndarray]):
    n_valid = int(np.count_nonzero(masks[method]))
    return {
        snr: {
            "false_cut_counts": np.empty(N_VER_PER_SNR, dtype=np.int32),
            "candidate_counts": np.empty(N_VER_PER_SNR, dtype=np.int32),
            "fixed_counts": np.zeros(n_valid, dtype=np.int64),
            "random_counts": np.empty(N_VER_PER_SNR, dtype=np.int8),
            "ties": 0,
            "offset": 0,
        }
        for snr in SNR_KEYS
    }


def _verify_h0(
    manifest: dict[str, Any], source_config: dict[str, Any], config: dict[str, Any],
    models: dict[str, torch.nn.Module], device: torch.device,
    threshold_data: dict[str, Any], runtime: dict[str, Any],
) -> None:
    output = U5_DIR / "h0_verification.json"
    counts_path = U5_DIR / "h0_verification_counts.npz"
    if output.exists() or counts_path.exists():
        raise FileExistsError("U5 H0-VER result already exists; verification output is immutable")
    masks = method_valid_masks(source_config)
    valid_flat = {method: np.flatnonzero(masks[method].reshape(-1)) for method in METHODS}
    accumulators = {
        method: {workpoint: _make_h0_accumulator(method, masks) for workpoint in WORKPOINTS}
        for method in METHODS
    }
    random_local = {}
    for method in METHODS:
        for snr_index, snr in enumerate(SNR_KEYS):
            rng = np.random.default_rng(RANDOM_CUT_SEED + snr_index * 1009)
            random_local[(method, snr)] = rng.integers(0, len(valid_flat[method]), size=N_VER_PER_SNR)
    split = manifest["splits"]["h0_verification"]
    offsets = {snr: 0 for snr in SNR_KEYS}
    score_seconds = {method: 0.0 for method in METHODS}
    post_seconds = {method: 0.0 for method in METHODS}
    started = time.perf_counter()
    for batch_index, planned in enumerate(_iter_split_batches(split), 1):
        generated, h0, _ = _generate_batch(planned, source_config, config)
        snr_values = np.asarray(planned["snr_db"], dtype=np.float64)
        if not np.all(snr_values == snr_values[0]):
            raise RuntimeError("H0-VER registered batches must be single-SNR chunks")
        snr = _snr_key(float(snr_values[0]))
        base = offsets[snr]
        scores, timings = score_all_methods(h0, source_config, models, device)
        for method, seconds in timings.items():
            score_seconds[method] += float(seconds)
        count = len(h0)
        for method in METHODS:
            mask = masks[method]
            flat_indices = valid_flat[method]
            score_maps = scores[method]
            peaks = batched_local_peak_mask(score_maps, mask)
            valid_scores = score_maps.reshape(count, -1)[:, flat_indices]
            start_post = time.perf_counter()
            for workpoint in WORKPOINTS:
                threshold = _thresholds_by_workpoint(threshold_data, method, workpoint)
                events = valid_scores > threshold
                candidate_map = peaks & (score_maps > threshold)
                candidate_counts = candidate_map.reshape(count, -1).sum(axis=1).astype(np.int32)
                false_counts = events.sum(axis=1).astype(np.int32)
                if not np.array_equal(false_counts > 0, candidate_counts > 0):
                    raise RuntimeError(f"H0 CPI-any and local-peak-any disagree for {method}/{workpoint}")
                acc = accumulators[method][workpoint][snr]
                acc["false_cut_counts"][base : base + count] = false_counts
                acc["candidate_counts"][base : base + count] = candidate_counts
                acc["fixed_counts"] += events.sum(axis=0, dtype=np.int64)
                local_indices = random_local[(method, snr)][base : base + count]
                acc["random_counts"][base : base + count] = events[np.arange(count), local_indices].astype(np.int8)
                if workpoint.startswith("cell_"):
                    acc["ties"] += int(np.count_nonzero(valid_scores == threshold))
                else:
                    acc["ties"] += int(np.count_nonzero(np.max(valid_scores, axis=1) == threshold))
            post_seconds[method] += time.perf_counter() - start_post
        offsets[snr] += count
        if batch_index % 128 == 0 or batch_index == len(split["batches"]):
            print(f"U5 H0-VER {sum(offsets.values())}/{split['count']} CPI; elapsed {time.perf_counter()-started:.1f}s", flush=True)
        del generated, h0, scores
    if any(offsets[snr] != N_VER_PER_SNR for snr in SNR_KEYS):
        raise RuntimeError(f"H0-VER replay counts differ from frozen strata: {offsets}")

    summaries: dict[str, Any] = {method: {} for method in METHODS}
    npz_payload: dict[str, np.ndarray] = {}
    for method in METHODS:
        n_valid = len(valid_flat[method])
        npz_payload[f"valid_flat_{method}"] = valid_flat[method].astype(np.int32)
        for workpoint in WORKPOINTS:
            acc = accumulators[method][workpoint]
            cut = {snr: acc[snr]["false_cut_counts"] for snr in SNR_KEYS}
            candidate = {snr: acc[snr]["candidate_counts"] for snr in SNR_KEYS}
            fixed = {snr: acc[snr]["fixed_counts"] for snr in SNR_KEYS}
            random = {snr: acc[snr]["random_counts"] for snr in SNR_KEYS}
            thresholds_by_snr = {snr: _thresholds_by_workpoint(threshold_data, method, workpoint) for snr in SNR_KEYS}
            summary = compact_h0_event_summary(
                cut, candidate, fixed, random,
                valid_cuts=n_valid,
                thresholds_by_snr=thresholds_by_snr,
                bootstrap_seed=H0_BOOTSTRAP_SEED,
                bootstrap_replicates=BOOTSTRAP_REPLICATES,
                confidence=CONFIDENCE,
            )
            summary["threshold_tie_count_in_verification_statistic"] = int(sum(acc[snr]["ties"] for snr in SNR_KEYS))
            summary["threshold_tie_count_by_snr"] = {snr: int(acc[snr]["ties"]) for snr in SNR_KEYS}
            summary["thresholds"] = thresholds_by_snr
            summaries[method][workpoint] = summary
            for snr in SNR_KEYS:
                prefix = f"{method}__{workpoint}__{snr}"
                npz_payload[f"false_cut__{prefix}"] = cut[snr]
                npz_payload[f"candidate__{prefix}"] = candidate[snr]
                npz_payload[f"random_cut__{prefix}"] = random[snr]
                npz_payload[f"fixed_cut__{prefix}"] = fixed[snr]
    result = {
        "protocol_version": "1.6",
        "u5_code_git_sha": _git_sha(),
        "u1_manifest_sha256": _sha256(MANIFEST_PATH),
        "thresholds_file_sha256": _sha256(U5_DIR / "thresholds.json"),
        "methods": summaries,
        "statistical_notes": {
            "valid_cuts_are_clustered_by_cpi": True,
            "pooled_rates_use_equal_weight_registered_snr_strata": True,
            "fixed_cut_familywise_correction": "Bonferroni over SNR x valid physical CUT",
            "random_cut": "one deterministic random valid CUT per independent CPI and method-specific valid mask",
        },
    }
    tmp_npz = counts_path.with_name("h0_verification_counts.tmp.npz")
    np.savez_compressed(tmp_npz, **npz_payload)
    os.replace(tmp_npz, counts_path)
    _write_json(output, result)
    runtime["score_seconds"]["H0-VER"] = score_seconds
    runtime["postprocessing_seconds"]["H0-VER"] = post_seconds
    runtime["stage_wall_seconds"]["H0-VER"] = float(time.perf_counter() - started)
    _write_json(U5_DIR / "runtime.json", runtime)
    _status_update("verify", "complete", {"cpi": int(split["count"]), "methods": len(METHODS)})
    print("U5 H0-VER summary and compact CPI/CUT event counts written.", flush=True)


def _validate_h1_truth(generated: Any, planned: dict[str, Any]) -> list[dict[str, Any]]:
    records = planned.get("h1_truth_records")
    if not isinstance(records, list) or len(records) != int(planned["count"]):
        raise RuntimeError("H1-DEV batch lacks the registered truth records")
    arrays = {
        "target_range_cell": np.asarray(generated.truth_target_range_cell, dtype=np.float64),
        "target_doppler_hz": np.asarray(generated.truth_target_doppler_hz, dtype=np.float64),
        "target_radial_velocity_mps": np.asarray(generated.truth_target_radial_velocity_mps, dtype=np.float64),
    }
    for field, actual in arrays.items():
        expected = np.asarray([float(row[field]) for row in records], dtype=np.float64)
        if not np.array_equal(actual, expected):
            raise RuntimeError(f"H1-DEV replay truth differs from U1 manifest field {field}")
    return records


def _empty_h1_arrays() -> dict[str, list[Any]]:
    return {
        "detected": [], "correct": [], "near": [], "joint": [], "candidate_count": [],
        "range_error": [], "doppler_error": [], "truth_range": [], "truth_doppler": [],
        "pred_range": [], "pred_doppler": [], "wrong_range": [], "wrong_doppler_gate": [],
        "wrong_doppler_cell": [],
    }


def _h1_pairwise_bootstrap(records: dict[str, Any]) -> dict[str, Any]:
    metrics = ("correct", "near", "joint", "range_error", "doppler_error")
    output: dict[str, Any] = {}
    snr_index = {snr: index for index, snr in enumerate(SNR_KEYS)}
    for mode_index, workpoint in enumerate(WORKPOINTS):
        output[workpoint] = {}
        for snr in SNR_KEYS:
            output[workpoint][snr] = {}
            for pair_index, (left, right) in enumerate(PAIRS):
                pair_key = f"{left} minus {right}"
                result: dict[str, Any] = {}
                for metric_index, metric in enumerate(metrics):
                    seed = (
                        H1_BOOTSTRAP_SEED
                        + 100000 * mode_index
                        + 1000 * snr_index[snr]
                        + 10 * pair_index
                        + metric_index
                    )
                    bootstrap_metric = "rmse_ratio" if metric in {"range_error", "doppler_error"} else "difference"
                    result[metric] = paired_bootstrap_interval(
                        np.asarray(records[left][workpoint][snr][metric]),
                        np.asarray(records[right][workpoint][snr][metric]),
                        metric=bootstrap_metric,
                        seed=seed,
                        replicates=BOOTSTRAP_REPLICATES,
                        confidence=CONFIDENCE,
                    )
                output[workpoint][snr][pair_key] = result
    return output


def _evaluate_h1(
    manifest: dict[str, Any], source_config: dict[str, Any], config: dict[str, Any],
    models: dict[str, torch.nn.Module], device: torch.device,
    threshold_data: dict[str, Any], runtime: dict[str, Any],
) -> None:
    metrics_path = U5_DIR / "h1_development_metrics.json"
    csv_path = U5_DIR / "h1_scene_results.csv"
    if metrics_path.exists():
        raise FileExistsError("U5 H1-DEV result already exists; development output is immutable")
    if not (U5_DIR / "h0_verification.json").exists():
        raise RuntimeError("H1-DEV is sequenced after the one-time H0-VER evaluation")
    masks = method_valid_masks(source_config)
    valid_flat = {method: np.flatnonzero(masks[method].reshape(-1)) for method in METHODS}
    data = {
        method: {workpoint: {snr: _empty_h1_arrays() for snr in SNR_KEYS} for workpoint in WORKPOINTS}
        for method in METHODS
    }
    split = manifest["splits"]["h1_development"]
    offsets = {snr: 0 for snr in SNR_KEYS}
    score_seconds = {method: 0.0 for method in METHODS}
    post_seconds = {method: 0.0 for method in METHODS}
    representative_maps: dict[str, dict[str, np.ndarray]] = {}
    representative_meta: dict[str, dict[str, Any]] = {}
    started = time.perf_counter()
    temporary_csv = csv_path.with_name(csv_path.name + ".tmp")
    fields = [
        "scene_id", "batch_seed", "snr_db", "method_id", "workpoint", "threshold",
        "candidate_count", "detected", "selected_doppler_index", "selected_range_index",
        "selected_score", "native_range_error_cells", "native_wrapped_doppler_error_hz",
        "target_near_candidate", "top_candidate_correct", "wrong_range_gate",
        "wrong_doppler_gate", "wrong_doppler_native_cell", "target_native_doppler_index",
        "top_score_doppler_index", "top_score_range_index", "top_score_estimated_range_cell",
        "top_score_estimated_doppler_hz", "top_score_range_error_cells",
        "top_score_wrapped_doppler_error_hz", "joint_success",
        "truth_range_cell", "truth_doppler_hz",
    ]
    grid = physical_grid(source_config)
    prf = float(source_config["radar"]["prf_hz"])
    range_axis = grid.range_axis_cell
    doppler_axis = grid.doppler_axis_hz
    with temporary_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for batch_index, planned in enumerate(_iter_split_batches(split), 1):
            generated, _, h1 = _generate_batch(planned, source_config, config)
            truth_rows = _validate_h1_truth(generated, planned)
            snr_values = np.asarray(planned["snr_db"], dtype=np.float64)
            if not np.all(snr_values == snr_values[0]):
                raise RuntimeError("H1-DEV registered batches must be single-SNR chunks")
            snr = _snr_key(float(snr_values[0]))
            base = offsets[snr]
            scores, timings = score_all_methods(h1, source_config, models, device)
            for method, seconds in timings.items():
                score_seconds[method] += float(seconds)
            count = len(h1)
            if offsets[snr] == 0:
                representative_maps[snr] = {
                    method: scores[method][0].astype(np.float32, copy=True) for method in METHODS
                }
                representative_meta[snr] = {
                    "scene_id": str(planned["scene_ids"][0]),
                    "batch_seed": int(planned["batch_seed"]),
                    "snr_db": float(snr_values[0]),
                    "truth_range_cell": float(truth_rows[0]["target_range_cell"]),
                    "truth_doppler_hz": float(truth_rows[0]["target_doppler_hz"]),
                }
            for method in METHODS:
                method_start = time.perf_counter()
                mask = masks[method]
                flats = valid_flat[method]
                score_maps = scores[method]
                peaks = batched_local_peak_mask(score_maps, mask)
                result_by_scene = [make_result(method, score_maps[index], source_config) for index in range(count)]
                for index in range(count):
                    scene_id = str(planned["scene_ids"][index])
                    batch_seed = int(planned["batch_seed"])
                    truth_range = float(truth_rows[index]["target_range_cell"])
                    truth_doppler = float(truth_rows[index]["target_doppler_hz"])
                    target_doppler_index = int(
                        np.argmin(np.abs(wrap_doppler_error(doppler_axis, truth_doppler, prf)))
                    )
                    flat_score = score_maps[index].reshape(-1)
                    top_flat = int(flats[np.argmax(flat_score[flats])])
                    top_doppler, top_range = divmod(top_flat, score_maps[index].shape[1])
                    estimate = estimate_top_parameters(h1[index], result_by_scene[index], source_config)
                    estimated_range = float(estimate["range_cell"])
                    estimated_doppler = float(estimate["doppler_hz"])
                    estimate_range_error = estimated_range - truth_range
                    estimate_doppler_error = float(wrap_doppler_error(estimated_doppler, truth_doppler, prf))
                    truth_values = (truth_range, truth_doppler, estimated_range, estimated_doppler,
                                    estimate_range_error, estimate_doppler_error)
                    if not np.isfinite(truth_values).all():
                        raise FloatingPointError("H1 truth or shared parameter estimate is non-finite")
                    peak_map = peaks[index]
                    for workpoint in WORKPOINTS:
                        threshold = _thresholds_by_workpoint(threshold_data, method, workpoint)
                        candidate_map = peak_map & (score_maps[index] > threshold)
                        candidate_flat = np.flatnonzero(candidate_map.reshape(-1))
                        candidate_count = int(candidate_flat.size)
                        detected = candidate_count > 0
                        selected_flat: int | None = None
                        native_range_error: float | None = None
                        native_doppler_error: float | None = None
                        correct = False
                        near_candidate = False
                        wrong_range: bool | None = None
                        wrong_doppler_gate: bool | None = None
                        wrong_doppler_cell: bool | None = None
                        if detected:
                            candidate_scores = flat_score[candidate_flat]
                            selected_flat = int(candidate_flat[np.argmax(candidate_scores)])
                            if selected_flat != top_flat:
                                raise RuntimeError("highest thresholded local peak differs from global score top")
                            selected_doppler, selected_range = divmod(selected_flat, score_maps[index].shape[1])
                            native_range_error = float(range_axis[selected_range] - truth_range)
                            native_doppler_error = float(
                                wrap_doppler_error(doppler_axis[selected_doppler], truth_doppler, prf)
                            )
                            correct = abs(native_range_error) <= 1.0 and abs(native_doppler_error) <= 20.0
                            wrong_range = abs(native_range_error) > 1.0
                            wrong_doppler_gate = abs(native_doppler_error) > 20.0
                            wrong_doppler_cell = selected_doppler != target_doppler_index
                            all_candidate_d = candidate_flat // score_maps[index].shape[1]
                            all_candidate_r = candidate_flat % score_maps[index].shape[1]
                            all_range_error = range_axis[all_candidate_r] - truth_range
                            all_doppler_error = wrap_doppler_error(doppler_axis[all_candidate_d], truth_doppler, prf)
                            near_candidate = bool(np.any(
                                (np.abs(all_range_error) <= 1.0) & (np.abs(all_doppler_error) <= 20.0)
                            ))
                        else:
                            selected_doppler = None
                            selected_range = None
                        joint = detected and abs(estimate_range_error) <= 1.0 and abs(estimate_doppler_error) <= 20.0
                        arrays = data[method][workpoint][snr]
                        arrays["detected"].append(bool(detected))
                        arrays["correct"].append(bool(correct))
                        arrays["near"].append(bool(near_candidate))
                        arrays["joint"].append(bool(joint))
                        arrays["candidate_count"].append(candidate_count)
                        arrays["range_error"].append(estimate_range_error)
                        arrays["doppler_error"].append(estimate_doppler_error)
                        arrays["truth_range"].append(truth_range)
                        arrays["truth_doppler"].append(truth_doppler)
                        arrays["pred_range"].append(estimated_range)
                        arrays["pred_doppler"].append(estimated_doppler)
                        arrays["wrong_range"].append(bool(wrong_range) if wrong_range is not None else False)
                        arrays["wrong_doppler_gate"].append(bool(wrong_doppler_gate) if wrong_doppler_gate is not None else False)
                        arrays["wrong_doppler_cell"].append(bool(wrong_doppler_cell) if wrong_doppler_cell is not None else False)
                        writer.writerow({
                            "scene_id": scene_id,
                            "batch_seed": batch_seed,
                            "snr_db": float(snr_values[index]),
                            "method_id": method,
                            "workpoint": workpoint,
                            "threshold": threshold,
                            "candidate_count": candidate_count,
                            "detected": int(detected),
                            "selected_doppler_index": selected_doppler,
                            "selected_range_index": selected_range,
                            "selected_score": None if selected_flat is None else float(flat_score[selected_flat]),
                            "native_range_error_cells": native_range_error,
                            "native_wrapped_doppler_error_hz": native_doppler_error,
                            "target_near_candidate": int(near_candidate),
                            "top_candidate_correct": int(correct),
                            "wrong_range_gate": wrong_range,
                            "wrong_doppler_gate": wrong_doppler_gate,
                            "wrong_doppler_native_cell": wrong_doppler_cell,
                            "target_native_doppler_index": target_doppler_index,
                            "top_score_doppler_index": top_doppler,
                            "top_score_range_index": top_range,
                            "top_score_estimated_range_cell": estimated_range,
                            "top_score_estimated_doppler_hz": estimated_doppler,
                            "top_score_range_error_cells": estimate_range_error,
                            "top_score_wrapped_doppler_error_hz": estimate_doppler_error,
                            "joint_success": int(joint),
                            "truth_range_cell": truth_range,
                            "truth_doppler_hz": truth_doppler,
                        })
                post_seconds[method] += time.perf_counter() - method_start
            offsets[snr] += count
            if batch_index % 16 == 0 or batch_index == len(split["batches"]):
                print(f"U5 H1-DEV {sum(offsets.values())}/{split['count']} CPI; elapsed {time.perf_counter()-started:.1f}s", flush=True)
            del generated, h1, scores
    if any(offsets[snr] != N_H1_PER_SNR for snr in SNR_KEYS):
        temporary_csv.unlink(missing_ok=True)
        raise RuntimeError(f"H1-DEV replay counts differ from frozen strata: {offsets}")
    os.replace(temporary_csv, csv_path)

    summaries: dict[str, Any] = {method: {} for method in METHODS}
    for method in METHODS:
        for workpoint in WORKPOINTS:
            summaries[method][workpoint] = {}
            for snr in SNR_KEYS:
                row = data[method][workpoint][snr]
                if len(row["detected"]) != N_H1_PER_SNR:
                    raise RuntimeError(f"H1-DEV {method}/{workpoint}/{snr} count mismatch")
                detected = np.asarray(row["detected"], dtype=bool)
                correct = np.asarray(row["correct"], dtype=bool)
                near = np.asarray(row["near"], dtype=bool)
                joint = np.asarray(row["joint"], dtype=bool)
                n = int(len(detected))
                correct_n = int(correct.sum())
                detected_n = int(detected.sum())
                near_n = int(near.sum())
                joint_n = int(joint.sum())
                parameter_errors = summarize_h1_errors(
                    np.asarray(row["truth_range"]),
                    np.asarray(row["pred_range"]),
                    np.asarray(row["truth_doppler"]),
                    np.asarray(row["pred_doppler"]),
                    detected,
                    prf,
                )
                if int(parameter_errors["joint_success_count"]) != joint_n:
                    raise RuntimeError("H1 Joint summary disagrees with per-scene gate aggregation")
                summaries[method][workpoint][snr] = {
                    "n_h1": n,
                    "threshold": _thresholds_by_workpoint(threshold_data, method, workpoint),
                    "detected_cpi_count": detected_n,
                    "pd_any_candidate": detected_n / n,
                    "pd_any_candidate_exact_ci95": clopper_pearson_interval(detected_n, n, CONFIDENCE),
                    "correct_associated_detection_count": correct_n,
                    "correct_associated_pd": correct_n / n,
                    "correct_associated_pd_exact_ci95": clopper_pearson_interval(correct_n, n, CONFIDENCE),
                    "top_candidate_correct_count": correct_n,
                    "top_candidate_accuracy_all_h1": correct_n / n,
                    "target_near_candidate_count": near_n,
                    "target_near_candidate_recall": near_n / n,
                    "target_near_candidate_recall_exact_ci95": clopper_pearson_interval(near_n, n, CONFIDENCE),
                    "null_output_count": n - detected_n,
                    "candidate_count_mean": float(np.mean(row["candidate_count"])),
                    "wrong_range_gate_count_among_selected": int(np.asarray(row["wrong_range"]).sum()),
                    "wrong_range_gate_rate_among_selected": (
                        float(np.asarray(row["wrong_range"]).sum() / detected_n) if detected_n else None
                    ),
                    "wrong_doppler_gate_count_among_selected": int(np.asarray(row["wrong_doppler_gate"]).sum()),
                    "wrong_doppler_gate_rate_among_selected": (
                        float(np.asarray(row["wrong_doppler_gate"]).sum() / detected_n) if detected_n else None
                    ),
                    "wrong_doppler_native_cell_count_among_selected": int(np.asarray(row["wrong_doppler_cell"]).sum()),
                    "wrong_doppler_native_cell_rate_among_selected": (
                        float(np.asarray(row["wrong_doppler_cell"]).sum() / detected_n) if detected_n else None
                    ),
                    "parameter_errors": parameter_errors,
                }
    comparisons = _h1_pairwise_bootstrap(data)
    representative_path = U5_DIR / "h1_representative_scores.npz"
    representative_payload: dict[str, np.ndarray] = {}
    for snr, maps in representative_maps.items():
        for method, score_map in maps.items():
            representative_payload[f"score__{method}__{snr}"] = score_map
    np.savez_compressed(representative_path.with_name("h1_representative_scores.tmp.npz"), **representative_payload)
    os.replace(representative_path.with_name("h1_representative_scores.tmp.npz"), representative_path)
    result = {
        "protocol_version": "1.6",
        "u5_code_git_sha": _git_sha(),
        "u1_manifest_sha256": _sha256(MANIFEST_PATH),
        "thresholds_file_sha256": _sha256(U5_DIR / "thresholds.json"),
        "h0_verification_sha256": _sha256(U5_DIR / "h0_verification.json"),
        "methods": summaries,
        "paired_bootstrap_comparisons": comparisons,
        "paired_scene_bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES,
            "confidence": CONFIDENCE,
            "seed_base": H1_BOOTSTRAP_SEED,
            "sampling_unit": "H1 CPI/scene; paired by common scene identity within each SNR",
            "comparison_pairs": [f"{left} minus {right}" for left, right in PAIRS],
        },
        "parameter_estimator": "R7-T estimate_dense_peak_parameters; common native FFT range and 4x Doppler refinement",
        "all_h1_parameter_error_source": "unthresholded top-score diagnostic, including scenes whose final thresholded output is null",
        "association_gate": {"range_error_abs_cells_max": 1.0, "wrapped_doppler_error_abs_hz_max": 20.0},
        "wrong_doppler_cell_definition": "selected native Doppler index differs from closest native frequency cell to truth",
        "representative_score_maps": {
            "file": str(representative_path.relative_to(ROOT)),
            "selection": "first registered H1-DEV manifest scene in each SNR, fixed by manifest order before U5 scoring",
            "scenes": representative_meta,
            "map_keys": [f"score__{method}__<snr_key>" for method in METHODS],
        },
        "iq_persisted": False,
    }
    _write_json(metrics_path, result)
    runtime["score_seconds"]["H1-DEV"] = score_seconds
    runtime["postprocessing_seconds"]["H1-DEV"] = post_seconds
    runtime["stage_wall_seconds"]["H1-DEV"] = float(time.perf_counter() - started)
    runtime["total_cpi_scored_by_method"] = int(
        manifest["splits"]["h0_calibration"]["count"]
        + manifest["splits"]["h0_verification"]["count"]
        + manifest["splits"]["h1_development"]["count"]
    )
    runtime["evaluation_device_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(device))
    runtime["timing_boundary"] = (
        "score time includes IQ host-to-device transfer for students and each native score frontend; "
        "postprocessing includes thresholding/candidate selection and H1 parameter refinement; "
        "shared simulator generation and disk I/O excluded"
    )
    _write_json(U5_DIR / "runtime.json", runtime)
    _status_update(
        "develop", "complete",
        {"cpi": int(split["count"]), "scene_table": str(csv_path.relative_to(ROOT))},
    )
    current = _load_json(U5_DIR / "status.json")
    current["status"] = "U5_COMPLETE"
    _write_json(U5_DIR / "status.json", current)
    print("U5 H1-DEV metrics, paired bootstrap, and per-scene records written.", flush=True)


def _runtime_template(environment: dict[str, Any]) -> dict[str, Any]:
    return {
        "device": environment,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_model": next(
            (line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
             if line.lower().startswith("model name")),
            platform.processor() or "NOT_RECORDED",
        ),
        "logical_cpu_count": os.cpu_count(),
        "process_peak_rss_bytes_at_start": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
        "method_parameter_counts": {"B0": 0, "B1": 0},
        "score_seconds": {},
        "postprocessing_seconds": {},
        "stage_wall_seconds": {},
        "timing_boundary": "methods are evaluated on the same host; simulator generation is shared and timed separately",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "calibrate", "verify", "develop"), default="all")
    args = parser.parse_args(argv)
    U5_DIR.mkdir(parents=True, exist_ok=True)
    config = _load_yaml(CONFIG_PATH)
    if str(config["experiment"]["protocol_version"]) != "1.6":
        raise RuntimeError("U5 runner requires frozen master protocol v1.6")
    if str(config["experiment"].get("status", "")) not in {"u4_complete", "u5_in_progress"}:
        raise RuntimeError("master config does not authorize U5 after completed U4")
    manifest = _load_json(MANIFEST_PATH)
    audit = _load_json(EXPERIMENT / "U1/split_audit.json")
    u5_cfg = config.get("u5", {})
    if not bool(audit.get("passed")) or int(manifest.get("generation_batch_size", -1)) != BATCH_SIZE:
        raise RuntimeError("U1 split audit or generation batch size does not match the frozen U5 contract")
    if int(config["u1"]["generation_batch_size"]) != BATCH_SIZE:
        raise RuntimeError("master config generation batch size differs from the frozen U5 runner")
    expected_u5 = {
        "cell_pfa_targets": [0.01, 0.001],
        "cpi_pfa_target": 0.01,
        "threshold_quantile": "higher",
        "deterministic_algorithms": True,
        "cudnn_benchmark": False,
        "allow_tf32": False,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "confidence": CONFIDENCE,
        "random_cut_seed": RANDOM_CUT_SEED,
        "h0_bootstrap_seed": H0_BOOTSTRAP_SEED,
        "h1_bootstrap_seed": H1_BOOTSTRAP_SEED,
        "h0_cpi_bootstrap_seed": H0_BOOTSTRAP_SEED + 4,
    }
    if any(u5_cfg.get(key) != value for key, value in expected_u5.items()):
        raise RuntimeError("master config U5 thresholds/statistics differ from the frozen operational supplement")
    device_info = _check_device(str(config["training"]["device_required"]).split(" cuda:")[0].replace("AISAR ", "NVIDIA "))
    # The exact marketing string in the config is AISAR-specific; the frozen U4 evidence names the device.
    if device_info["gpu_name"] != "NVIDIA GeForce RTX 3050 Laptop GPU":
        raise RuntimeError("U5 must run on the frozen NVIDIA GeForce RTX 3050 Laptop GPU")
    device = torch.device("cuda:0")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats(device)
    source_config = _prepare_configs(config)
    fidelity = _fidelity_gate(manifest, source_config, config, U5_DIR / "implementation_fidelity.json")
    if fidelity.get("status") != "PASS":
        raise RuntimeError("R7-T batched B0/B1 implementation fidelity gate did not pass")
    models, checkpoint_hashes = _load_models(device)
    runtime = _load_json(U5_DIR / "runtime.json") if (U5_DIR / "runtime.json").exists() else _runtime_template(device_info)
    runtime["u5_code_git_sha"] = _git_sha()
    runtime["u1_manifest_sha256"] = _sha256(MANIFEST_PATH)
    runtime["best_checkpoint_sha256"] = checkpoint_hashes
    runtime["method_parameter_counts"] = {
        "B0": 0, "B1": 0,
        "U-RawDense": sum(int(parameter.numel()) for parameter in models["U-RawDense"].parameters()),
        "U-FFTDense": sum(int(parameter.numel()) for parameter in models["U-FFTDense"].parameters()),
    }
    runtime["registered_cpi_count"] = {
        key: int(manifest["splits"][key]["count"])
        for key in ("h0_calibration", "h0_verification", "h1_development")
    }
    runtime["sample_cuda_free_bytes_at_u5_start"] = int(device_info["cuda_free_memory_bytes"])
    runtime["torch_inference_settings"] = {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "autocast": False,
    }
    _write_json(U5_DIR / "runtime.json", runtime)

    if args.stage in {"all", "calibrate"}:
        _calibrate(manifest, source_config, config, models, device, checkpoint_hashes, runtime)
    if args.stage in {"all", "verify"}:
        threshold_data = _load_json(U5_DIR / "thresholds.json")
        if threshold_data.get("status") != "FROZEN_FROM_H0_CAL_ONLY":
            raise RuntimeError("H0-CAL threshold artifact is not frozen")
        _verify_h0(manifest, source_config, config, models, device, threshold_data, runtime)
    if args.stage in {"all", "develop"}:
        threshold_data = _load_json(U5_DIR / "thresholds.json")
        if threshold_data.get("status") != "FROZEN_FROM_H0_CAL_ONLY":
            raise RuntimeError("H0-CAL threshold artifact is not frozen")
        _evaluate_h1(manifest, source_config, config, models, device, threshold_data, runtime)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def _validate_h1_truth(generated: Any, planned: dict[str, Any]) -> list[dict[str, Any]]:
    records = planned.get("h1_truth_records")
    if not isinstance(records, list) or len(records) != int(planned["count"]):
        raise RuntimeError("H1-DEV batch lacks the registered truth records")
    arrays = {
        "target_range_cell": np.asarray(generated.truth_target_range_cell, dtype=np.float64),
        "target_doppler_hz": np.asarray(generated.truth_target_doppler_hz, dtype=np.float64),
        "target_radial_velocity_mps": np.asarray(generated.truth_target_radial_velocity_mps, dtype=np.float64),
    }
    for field, actual in arrays.items():
        expected = np.asarray([float(row[field]) for row in records], dtype=np.float64)
        if not np.array_equal(actual, expected):
            raise RuntimeError(f"H1-DEV replay truth differs from U1 manifest field {field}")
    return records


def _empty_h1_arrays() -> dict[str, list[Any]]:
    return {
        "detected": [], "correct": [], "near": [], "joint": [], "candidate_count": [],
        "range_error": [], "doppler_error": [], "truth_range": [], "truth_doppler": [],
        "pred_range": [], "pred_doppler": [], "wrong_range": [], "wrong_doppler_gate": [],
        "wrong_doppler_cell": [],
    }


def _h1_pairwise_bootstrap(records: dict[str, Any]) -> dict[str, Any]:
    metrics = ("correct", "near", "joint", "range_error", "doppler_error")
    output: dict[str, Any] = {}
    snr_index = {snr: index for index, snr in enumerate(SNR_KEYS)}
    for mode_index, workpoint in enumerate(WORKPOINTS):
        output[workpoint] = {}
        for snr in SNR_KEYS:
            output[workpoint][snr] = {}
            for pair_index, (left, right) in enumerate(PAIRS):
                pair_key = f"{left} minus {right}"
                result: dict[str, Any] = {}
                for metric_index, metric in enumerate(metrics):
                    seed = (
                        H1_BOOTSTRAP_SEED
                        + 100000 * mode_index
                        + 1000 * snr_index[snr]
                        + 10 * pair_index
                        + metric_index
                    )
                    bootstrap_metric = "rmse_ratio" if metric in {"range_error", "doppler_error"} else "difference"
                    result[metric] = paired_bootstrap_interval(
                        np.asarray(records[left][workpoint][snr][metric]),
                        np.asarray(records[right][workpoint][snr][metric]),
                        metric=bootstrap_metric,
                        seed=seed,
                        replicates=BOOTSTRAP_REPLICATES,
                        confidence=CONFIDENCE,
                    )
                output[workpoint][snr][pair_key] = result
    return output


def _evaluate_h1(
    manifest: dict[str, Any], source_config: dict[str, Any], config: dict[str, Any],
    models: dict[str, torch.nn.Module], device: torch.device,
    threshold_data: dict[str, Any], runtime: dict[str, Any],
) -> None:
    metrics_path = U5_DIR / "h1_development_metrics.json"
    csv_path = U5_DIR / "h1_scene_results.csv"
    if metrics_path.exists():
        raise FileExistsError("U5 H1-DEV result already exists; development output is immutable")
    if not (U5_DIR / "h0_verification.json").exists():
        raise RuntimeError("H1-DEV is sequenced after the one-time H0-VER evaluation")
    masks = method_valid_masks(source_config)
    valid_flat = {method: np.flatnonzero(masks[method].reshape(-1)) for method in METHODS}
    data = {
        method: {workpoint: {snr: _empty_h1_arrays() for snr in SNR_KEYS} for workpoint in WORKPOINTS}
        for method in METHODS
    }
    split = manifest["splits"]["h1_development"]
    offsets = {snr: 0 for snr in SNR_KEYS}
    score_seconds = {method: 0.0 for method in METHODS}
    post_seconds = {method: 0.0 for method in METHODS}
    representative_maps: dict[str, dict[str, np.ndarray]] = {}
    representative_meta: dict[str, dict[str, Any]] = {}
    started = time.perf_counter()
    temporary_csv = csv_path.with_name(csv_path.name + ".tmp")
    fields = [
        "scene_id", "batch_seed", "snr_db", "method_id", "workpoint", "threshold",
        "candidate_count", "detected", "selected_doppler_index", "selected_range_index",
        "selected_score", "native_range_error_cells", "native_wrapped_doppler_error_hz",
        "target_near_candidate", "top_candidate_correct", "wrong_range_gate",
        "wrong_doppler_gate", "wrong_doppler_native_cell", "target_native_doppler_index",
        "top_score_doppler_index", "top_score_range_index", "top_score_estimated_range_cell",
        "top_score_estimated_doppler_hz", "top_score_range_error_cells",
        "top_score_wrapped_doppler_error_hz", "joint_success",
        "truth_range_cell", "truth_doppler_hz",
    ]
    grid = physical_grid(source_config)
    prf = float(source_config["radar"]["prf_hz"])
    range_axis = grid.range_axis_cell
    doppler_axis = grid.doppler_axis_hz
    with temporary_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for batch_index, planned in enumerate(_iter_split_batches(split), 1):
            generated, _, h1 = _generate_batch(planned, source_config, config)
            truth_rows = _validate_h1_truth(generated, planned)
            snr_values = np.asarray(planned["snr_db"], dtype=np.float64)
            if not np.all(snr_values == snr_values[0]):
                raise RuntimeError("H1-DEV registered batches must be single-SNR chunks")
            snr = _snr_key(float(snr_values[0]))
            base = offsets[snr]
            scores, timings = score_all_methods(h1, source_config, models, device)
            for method, seconds in timings.items():
                score_seconds[method] += float(seconds)
            count = len(h1)
            if offsets[snr] == 0:
                representative_maps[snr] = {
                    method: scores[method][0].astype(np.float32, copy=True) for method in METHODS
                }
                representative_meta[snr] = {
                    "scene_id": str(planned["scene_ids"][0]),
                    "batch_seed": int(planned["batch_seed"]),
                    "snr_db": float(snr_values[0]),
                    "truth_range_cell": float(truth_rows[0]["target_range_cell"]),
                    "truth_doppler_hz": float(truth_rows[0]["target_doppler_hz"]),
                }
            for method in METHODS:
                method_start = time.perf_counter()
                mask = masks[method]
                flats = valid_flat[method]
                score_maps = scores[method]
                peaks = batched_local_peak_mask(score_maps, mask)
                result_by_scene = [make_result(method, score_maps[index], source_config) for index in range(count)]
                for index in range(count):
                    scene_id = str(planned["scene_ids"][index])
                    batch_seed = int(planned["batch_seed"])
                    truth_range = float(truth_rows[index]["target_range_cell"])
                    truth_doppler = float(truth_rows[index]["target_doppler_hz"])
                    target_doppler_index = int(
                        np.argmin(np.abs(wrap_doppler_error(doppler_axis, truth_doppler, prf)))
                    )
                    flat_score = score_maps[index].reshape(-1)
                    top_flat = int(flats[np.argmax(flat_score[flats])])
                    top_doppler, top_range = divmod(top_flat, score_maps[index].shape[1])
                    estimate = estimate_top_parameters(h1[index], result_by_scene[index], source_config)
                    estimated_range = float(estimate["range_cell"])
                    estimated_doppler = float(estimate["doppler_hz"])
                    estimate_range_error = estimated_range - truth_range
                    estimate_doppler_error = float(wrap_doppler_error(estimated_doppler, truth_doppler, prf))
                    truth_values = (truth_range, truth_doppler, estimated_range, estimated_doppler,
                                    estimate_range_error, estimate_doppler_error)
                    if not np.isfinite(truth_values).all():
                        raise FloatingPointError("H1 truth or shared parameter estimate is non-finite")
                    for workpoint in WORKPOINTS:
                        threshold = _thresholds_by_workpoint(threshold_data, method, workpoint)
                        candidate_map = peaks[index] & (score_maps[index] > threshold)
                        candidate_flat = np.flatnonzero(candidate_map.reshape(-1))
                        candidate_count = int(candidate_flat.size)
                        detected = candidate_count > 0
                        selected_flat: int | None = None
                        native_range_error: float | None = None
                        native_doppler_error: float | None = None
                        correct = False
                        near_candidate = False
                        wrong_range: bool | None = None
                        wrong_doppler_gate: bool | None = None
                        wrong_doppler_cell: bool | None = None
                        if detected:
                            candidate_scores = flat_score[candidate_flat]
                            selected_flat = int(candidate_flat[np.argmax(candidate_scores)])
                            if selected_flat != top_flat:
                                raise RuntimeError("highest thresholded local peak differs from global score top")
                            selected_doppler, selected_range = divmod(selected_flat, score_maps[index].shape[1])
                            native_range_error = float(range_axis[selected_range] - truth_range)
                            native_doppler_error = float(
                                wrap_doppler_error(doppler_axis[selected_doppler], truth_doppler, prf)
                            )
                            correct = abs(native_range_error) <= 1.0 and abs(native_doppler_error) <= 20.0
                            wrong_range = abs(native_range_error) > 1.0
                            wrong_doppler_gate = abs(native_doppler_error) > 20.0
                            wrong_doppler_cell = selected_doppler != target_doppler_index
                            all_candidate_d = candidate_flat // score_maps[index].shape[1]
                            all_candidate_r = candidate_flat % score_maps[index].shape[1]
                            all_range_error = range_axis[all_candidate_r] - truth_range
                            all_doppler_error = wrap_doppler_error(doppler_axis[all_candidate_d], truth_doppler, prf)
                            near_candidate = bool(np.any(
                                (np.abs(all_range_error) <= 1.0) & (np.abs(all_doppler_error) <= 20.0)
                            ))
                        else:
                            selected_doppler = None
                            selected_range = None
                        joint = detected and abs(estimate_range_error) <= 1.0 and abs(estimate_doppler_error) <= 20.0
                        arrays = data[method][workpoint][snr]
                        arrays["detected"].append(bool(detected))
                        arrays["correct"].append(bool(correct))
                        arrays["near"].append(bool(near_candidate))
                        arrays["joint"].append(bool(joint))
                        arrays["candidate_count"].append(candidate_count)
                        arrays["range_error"].append(estimate_range_error)
                        arrays["doppler_error"].append(estimate_doppler_error)
                        arrays["truth_range"].append(truth_range)
                        arrays["truth_doppler"].append(truth_doppler)
                        arrays["pred_range"].append(estimated_range)
                        arrays["pred_doppler"].append(estimated_doppler)
                        arrays["wrong_range"].append(bool(wrong_range) if wrong_range is not None else False)
                        arrays["wrong_doppler_gate"].append(bool(wrong_doppler_gate) if wrong_doppler_gate is not None else False)
                        arrays["wrong_doppler_cell"].append(bool(wrong_doppler_cell) if wrong_doppler_cell is not None else False)
                        writer.writerow({
                            "scene_id": scene_id,
                            "batch_seed": batch_seed,
                            "snr_db": float(snr_values[index]),
                            "method_id": method,
                            "workpoint": workpoint,
                            "threshold": threshold,
                            "candidate_count": candidate_count,
                            "detected": int(detected),
                            "selected_doppler_index": selected_doppler,
                            "selected_range_index": selected_range,
                            "selected_score": None if selected_flat is None else float(flat_score[selected_flat]),
                            "native_range_error_cells": native_range_error,
                            "native_wrapped_doppler_error_hz": native_doppler_error,
                            "target_near_candidate": int(near_candidate),
                            "top_candidate_correct": int(correct),
                            "wrong_range_gate": wrong_range,
                            "wrong_doppler_gate": wrong_doppler_gate,
                            "wrong_doppler_native_cell": wrong_doppler_cell,
                            "target_native_doppler_index": target_doppler_index,
                            "top_score_doppler_index": top_doppler,
                            "top_score_range_index": top_range,
                            "top_score_estimated_range_cell": estimated_range,
                            "top_score_estimated_doppler_hz": estimated_doppler,
                            "top_score_range_error_cells": estimate_range_error,
                            "top_score_wrapped_doppler_error_hz": estimate_doppler_error,
                            "joint_success": int(joint),
                            "truth_range_cell": truth_range,
                            "truth_doppler_hz": truth_doppler,
                        })
                post_seconds[method] += time.perf_counter() - method_start
            offsets[snr] += count
            if batch_index % 16 == 0 or batch_index == len(split["batches"]):
                print(f"U5 H1-DEV {sum(offsets.values())}/{split['count']} CPI; elapsed {time.perf_counter()-started:.1f}s", flush=True)
            del generated, h1, scores
    if any(offsets[snr] != N_H1_PER_SNR for snr in SNR_KEYS):
        temporary_csv.unlink(missing_ok=True)
        raise RuntimeError(f"H1-DEV replay counts differ from frozen strata: {offsets}")
    os.replace(temporary_csv, csv_path)

    summaries: dict[str, Any] = {method: {} for method in METHODS}
    for method in METHODS:
        for workpoint in WORKPOINTS:
            summaries[method][workpoint] = {}
            for snr in SNR_KEYS:
                row = data[method][workpoint][snr]
                if len(row["detected"]) != N_H1_PER_SNR:
                    raise RuntimeError(f"H1-DEV {method}/{workpoint}/{snr} count mismatch")
                detected = np.asarray(row["detected"], dtype=bool)
                correct = np.asarray(row["correct"], dtype=bool)
                near = np.asarray(row["near"], dtype=bool)
                joint = np.asarray(row["joint"], dtype=bool)
                n = int(len(detected))
                correct_n = int(correct.sum())
                detected_n = int(detected.sum())
                near_n = int(near.sum())
                joint_n = int(joint.sum())
                parameter_errors = summarize_h1_errors(
                    np.asarray(row["truth_range"]),
                    np.asarray(row["pred_range"]),
                    np.asarray(row["truth_doppler"]),
                    np.asarray(row["pred_doppler"]),
                    detected,
                    prf,
                )
                if int(parameter_errors["joint_success_count"]) != joint_n:
                    raise RuntimeError("H1 Joint summary disagrees with per-scene gate aggregation")
                summaries[method][workpoint][snr] = {
                    "n_h1": n,
                    "threshold": _thresholds_by_workpoint(threshold_data, method, workpoint),
                    "detected_cpi_count": detected_n,
                    "pd_any_candidate": detected_n / n,
                    "pd_any_candidate_exact_ci95": clopper_pearson_interval(detected_n, n, CONFIDENCE),
                    "correct_associated_detection_count": correct_n,
                    "correct_associated_pd": correct_n / n,
                    "correct_associated_pd_exact_ci95": clopper_pearson_interval(correct_n, n, CONFIDENCE),
                    "top_candidate_correct_count": correct_n,
                    "top_candidate_accuracy_all_h1": correct_n / n,
                    "target_near_candidate_count": near_n,
                    "target_near_candidate_recall": near_n / n,
                    "target_near_candidate_recall_exact_ci95": clopper_pearson_interval(near_n, n, CONFIDENCE),
                    "null_output_count": n - detected_n,
                    "candidate_count_mean": float(np.mean(row["candidate_count"])),
                    "wrong_range_gate_count_among_selected": int(np.asarray(row["wrong_range"]).sum()),
                    "wrong_range_gate_rate_among_selected": (
                        float(np.asarray(row["wrong_range"]).sum() / detected_n) if detected_n else None
                    ),
                    "wrong_doppler_gate_count_among_selected": int(np.asarray(row["wrong_doppler_gate"]).sum()),
                    "wrong_doppler_gate_rate_among_selected": (
                        float(np.asarray(row["wrong_doppler_gate"]).sum() / detected_n) if detected_n else None
                    ),
                    "wrong_doppler_native_cell_count_among_selected": int(np.asarray(row["wrong_doppler_cell"]).sum()),
                    "wrong_doppler_native_cell_rate_among_selected": (
                        float(np.asarray(row["wrong_doppler_cell"]).sum() / detected_n) if detected_n else None
                    ),
                    "parameter_errors": parameter_errors,
                }
    comparisons = _h1_pairwise_bootstrap(data)
    representative_path = U5_DIR / "h1_representative_scores.npz"
    representative_payload: dict[str, np.ndarray] = {}
    for snr, maps in representative_maps.items():
        for method, score_map in maps.items():
            representative_payload[f"score__{method}__{snr}"] = score_map
    np.savez_compressed(representative_path.with_name("h1_representative_scores.tmp.npz"), **representative_payload)
    os.replace(representative_path.with_name("h1_representative_scores.tmp.npz"), representative_path)
    result = {
        "protocol_version": "1.6",
        "u5_code_git_sha": _git_sha(),
        "u1_manifest_sha256": _sha256(MANIFEST_PATH),
        "thresholds_file_sha256": _sha256(U5_DIR / "thresholds.json"),
        "h0_verification_sha256": _sha256(U5_DIR / "h0_verification.json"),
        "methods": summaries,
        "paired_bootstrap_comparisons": comparisons,
        "paired_scene_bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES,
            "confidence": CONFIDENCE,
            "seed_base": H1_BOOTSTRAP_SEED,
            "sampling_unit": "H1 CPI/scene; paired by common scene identity within each SNR",
            "comparison_pairs": [f"{left} minus {right}" for left, right in PAIRS],
        },
        "parameter_estimator": "R7-T estimate_dense_peak_parameters; common native FFT range and 4x Doppler refinement",
        "all_h1_parameter_error_source": "unthresholded top-score diagnostic, including scenes whose final thresholded output is null",
        "association_gate": {"range_error_abs_cells_max": 1.0, "wrapped_doppler_error_abs_hz_max": 20.0},
        "wrong_doppler_cell_definition": "selected native Doppler index differs from closest native frequency cell to truth",
        "representative_score_maps": {
            "file": str(representative_path.relative_to(ROOT)),
            "selection": "first registered H1-DEV manifest scene in each SNR, fixed by manifest order before U5 scoring",
            "scenes": representative_meta,
            "map_keys": [f"score__{method}__<snr_key>" for method in METHODS],
        },
        "iq_persisted": False,
    }
    _write_json(metrics_path, result)
    runtime["score_seconds"]["H1-DEV"] = score_seconds
    runtime["postprocessing_seconds"]["H1-DEV"] = post_seconds
    runtime["stage_wall_seconds"]["H1-DEV"] = float(time.perf_counter() - started)
    runtime["total_cpi_scored_by_method"] = int(
        manifest["splits"]["h0_calibration"]["count"]
        + manifest["splits"]["h0_verification"]["count"]
        + manifest["splits"]["h1_development"]["count"]
    )
    runtime["evaluation_device_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(device))
    runtime["timing_boundary"] = (
        "score time includes IQ host-to-device transfer for students and each native score frontend; "
        "postprocessing includes thresholding/candidate selection and H1 parameter refinement; "
        "shared simulator generation and disk I/O excluded"
    )
    _write_json(U5_DIR / "runtime.json", runtime)
    _status_update(
        "develop", "complete",
        {"cpi": int(split["count"]), "scene_table": str(csv_path.relative_to(ROOT))},
    )
    current = _load_json(U5_DIR / "status.json")
    current["status"] = "U5_COMPLETE"
    _write_json(U5_DIR / "status.json", current)
    print("U5 H1-DEV metrics, paired bootstrap, and per-scene records written.", flush=True)


def _runtime_template(environment: dict[str, Any]) -> dict[str, Any]:
    return {
        "device": environment,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_model": next(
            (line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
             if line.lower().startswith("model name")),
            platform.processor() or "NOT_RECORDED",
        ),
        "logical_cpu_count": os.cpu_count(),
        "process_peak_rss_bytes_at_start": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
        "method_parameter_counts": {"B0": 0, "B1": 0},
        "score_seconds": {},
        "postprocessing_seconds": {},
        "stage_wall_seconds": {},
        "timing_boundary": "methods are evaluated on the same host; simulator generation is shared and timed separately",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "calibrate", "verify", "develop"), default="all")
    args = parser.parse_args(argv)
    U5_DIR.mkdir(parents=True, exist_ok=True)
    config = _load_yaml(CONFIG_PATH)
    if str(config["experiment"]["protocol_version"]) != "1.6":
        raise RuntimeError("U5 runner requires frozen master protocol v1.6")
    if str(config["experiment"].get("status", "")) not in {"u4_complete", "u5_in_progress"}:
        raise RuntimeError("master config does not authorize U5 after completed U4")
    manifest = _load_json(MANIFEST_PATH)
    audit = _load_json(EXPERIMENT / "U1/split_audit.json")
    u5_cfg = config.get("u5", {})
    if not bool(audit.get("passed")) or int(manifest.get("generation_batch_size", -1)) != BATCH_SIZE:
        raise RuntimeError("U1 split audit or generation batch size does not match the frozen U5 contract")
    if int(config["u1"]["generation_batch_size"]) != BATCH_SIZE:
        raise RuntimeError("master config generation batch size differs from the frozen U5 runner")
    expected_u5 = {
        "cell_pfa_targets": [0.01, 0.001],
        "cpi_pfa_target": 0.01,
        "threshold_quantile": "higher",
        "deterministic_algorithms": True,
        "cudnn_benchmark": False,
        "allow_tf32": False,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "confidence": CONFIDENCE,
        "random_cut_seed": RANDOM_CUT_SEED,
        "h0_bootstrap_seed": H0_BOOTSTRAP_SEED,
        "h1_bootstrap_seed": H1_BOOTSTRAP_SEED,
        "h0_cpi_bootstrap_seed": H0_BOOTSTRAP_SEED + 4,
    }
    if any(u5_cfg.get(key) != value for key, value in expected_u5.items()):
        raise RuntimeError("master config U5 thresholds/statistics differ from the frozen operational supplement")
    device_name = "NVIDIA GeForce RTX 3050 Laptop GPU"
    device_info = _check_device(device_name)
    device = torch.device("cuda:0")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats(device)
    source_config = _prepare_configs(config)
    fidelity = _fidelity_gate(manifest, source_config, config, U5_DIR / "implementation_fidelity.json")
    if fidelity.get("status") != "PASS":
        raise RuntimeError("R7-T batched B0/B1 implementation fidelity gate did not pass")
    models, checkpoint_hashes = _load_models(device)
    runtime = _load_json(U5_DIR / "runtime.json") if (U5_DIR / "runtime.json").exists() else _runtime_template(device_info)
    runtime["u5_code_git_sha"] = _git_sha()
    runtime["u1_manifest_sha256"] = _sha256(MANIFEST_PATH)
    runtime["best_checkpoint_sha256"] = checkpoint_hashes
    runtime["method_parameter_counts"] = {
        "B0": 0, "B1": 0,
        "U-RawDense": sum(int(parameter.numel()) for parameter in models["U-RawDense"].parameters()),
        "U-FFTDense": sum(int(parameter.numel()) for parameter in models["U-FFTDense"].parameters()),
    }
    runtime["registered_cpi_count"] = {
        key: int(manifest["splits"][key]["count"])
        for key in ("h0_calibration", "h0_verification", "h1_development")
    }
    runtime["sample_cuda_free_bytes_at_u5_start"] = int(device_info["cuda_free_memory_bytes"])
    runtime["torch_inference_settings"] = {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "autocast": False,
    }
    _write_json(U5_DIR / "runtime.json", runtime)

    if args.stage in {"all", "calibrate"}:
        _calibrate(manifest, source_config, config, models, device, checkpoint_hashes, runtime)
    if args.stage in {"all", "verify"}:
        threshold_data = _load_json(U5_DIR / "thresholds.json")
        if threshold_data.get("status") != "FROZEN_FROM_H0_CAL_ONLY":
            raise RuntimeError("H0-CAL threshold artifact is not frozen")
        _verify_h0(manifest, source_config, config, models, device, threshold_data, runtime)
    if args.stage in {"all", "develop"}:
        threshold_data = _load_json(U5_DIR / "thresholds.json")
        if threshold_data.get("status") != "FROZEN_FROM_H0_CAL_ONLY":
            raise RuntimeError("H0-CAL threshold artifact is not frozen")
        _evaluate_h1(manifest, source_config, config, models, device, threshold_data, runtime)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
