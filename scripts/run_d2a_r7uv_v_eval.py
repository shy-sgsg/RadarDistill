#!/usr/bin/env python3
"""Run the frozen V2 pilot or independent V3 L2/L3 evaluation."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from radardistill.d2a_baselines import run_b3
from radardistill.d2a_dense_detection import physical_grid, run_ca_cfar_dense, run_fft_dense
from radardistill.evaluation.d2a_r7d import make_no_clutter_pair
from radardistill.evaluation.d2a_r7t import summarize_h0_event_counts, wrap_doppler_error
from radardistill.evaluation.d2a_r7uv_u1 import target_cut_indices
from radardistill.evaluation.d2a_r7uv_u5 import (
    batched_local_peak_mask,
    clopper_pearson_interval,
    count_equal_stream,
    estimate_top_parameters,
    higher_quantile_inplace,
    score_classical_batch,
)
from radardistill.evaluation.d2a_r7uv_v import (
    METHODS_VA,
    dpca_power_map,
    fft_power_map,
    method_valid_masks_v,
    result_for_method,
    score_v_a_batch,
)
from radardistill.simulation.d2a import generate_d2a_paired_batch
from radardistill.students.d2a_r7uv import UFFTDense
from radardistill.students.d2a_r7uv_v import VFeatureDense
from radardistill.training.d2a_r7uv_u4 import require_aisar_cuda0


EXPERIMENT = ROOT / "experiments/D2-A-R7-UV"
V1_DIR = EXPERIMENT / "V1"
V2_DIR = EXPERIMENT / "V2"
V3_DIR = EXPERIMENT / "V3"
CONFIG_PATH = V1_DIR / "config.yaml"
IDENTITY_PATH = V1_DIR / "identity_manifest.json"
IMPLEMENTATION_PATH = V1_DIR / "implementation_manifest.json"
U5_THRESHOLDS_PATH = EXPERIMENT / "U5/thresholds.json"
U5_CHECKPOINT_MANIFEST_PATH = EXPERIMENT / "U4/checkpoint_manifest.json"
V2_TRAINING_PATH = V2_DIR / "training_run.json"
DEVICE = torch.device("cuda:0")
WORKPOINTS = {
    "cell_pfa_1e-2": 0.01,
    "cell_pfa_1e-3": 0.001,
    "cpi_pfa_0.01": 0.01,
}
SCORE_DTYPES = {
    "B0": np.dtype("float64"),
    "B1": np.dtype("float64"),
    "B3": np.dtype("float64"),
    "U-FFTDense": np.dtype("float32"),
    "V-FFT-Dense": np.dtype("float32"),
    "V-DPCA-Dense": np.dtype("float32"),
}
PAIRS = (
    ("U-FFTDense", "B1"),
    ("V-DPCA-Dense", "B3"),
    ("V-DPCA-Dense", "V-FFT-Dense"),
)
CONFIDENCE = 0.95
BOOTSTRAP_REPLICATES = 2000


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


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False, default=_json_default)
        stream.write("\n")
    temporary.replace(path)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_config() -> dict[str, Any]:
    value = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("V1 config must be a YAML mapping")
    return value


def _v1_identity(config: dict[str, Any]) -> dict[str, Any]:
    if config["experiment"].get("status") != "frozen":
        raise RuntimeError("V2/V3 evaluation requires the V1 protocol and implementation to be frozen")
    manifest = _read_json(IDENTITY_PATH)
    if not manifest.get("audit", {}).get("passed"):
        raise RuntimeError("V2/V3 evaluation requires a passing V1 identity audit")
    implementation = _read_json(IMPLEMENTATION_PATH)
    if implementation.get("status") != "frozen":
        raise RuntimeError("V2/V3 evaluation requires the frozen V1 implementation manifest")
    for relative, expected in implementation.get("files_sha256", {}).items():
        path = ROOT / relative
        if not path.is_file():
            raise RuntimeError(f"frozen V1 implementation file is missing: {relative}")
        actual = _sha256(path)
        if actual == expected:
            continue
        amendment_path = V3_DIR / "implementation_amendment_01.json"
        amendment = _read_json(amendment_path) if amendment_path.is_file() else {}
        change = amendment.get("implementation_change", {})
        amendment_matches = (
            relative == "scripts/run_d2a_r7uv_v_eval.py"
            and amendment.get("amendment_id") == "D2-A-R7-UV-V3-IMPL-01"
            and change.get("file") == relative
            and change.get("frozen_v1_source_sha256") == expected
            and change.get("amended_source_sha256") == actual
            and change.get("frozen_v1_implementation_manifest_sha256") == _sha256(IMPLEMENTATION_PATH)
        )
        if not amendment_matches:
            raise RuntimeError(f"frozen V1 implementation file changed without a matching V3 amendment: {relative}")
    return manifest


def _source_config(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    source_path = ROOT / config["experiment"]["source_config"]
    if _sha256(source_path) != config["experiment"]["source_config_sha256"]:
        raise RuntimeError("source D2-A configuration differs from the frozen V1 fingerprint")
    source = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    if not isinstance(source, dict):
        raise ValueError("source D2-A configuration must be a mapping")
    physics = config["physics"]
    radar = source["radar"]
    checks = (
        (int(physics["channels"]), int(radar["channel_count"]), "channel count"),
        (int(physics["pulses"]), int(radar["pulse_count"]), "pulse count"),
        (int(physics["range_cells"]), int(radar["range_bin_count"]), "range-cell count"),
        (float(physics["prf_hz"]), float(radar["prf_hz"]), "PRF"),
        (float(physics["cnr_db"]), float(source["clutter"]["desired_cnr_db"][-1]), "CNR endpoint"),
        (
            int(physics["clutter_scatterer_count"]),
            int(source["clutter"]["scatterer_count"]),
            "clutter scatterer count",
        ),
    )
    for planned, actual, label in checks:
        if planned != actual:
            raise RuntimeError(f"V1 {label} does not match the hashed source D2-A configuration")
    source_velocities = source["target"]["scenario_radial_velocity_mps"]
    for scenario, velocity in physics["scenario_target_radial_velocity_mps"].items():
        if float(source_velocities[scenario]) != float(velocity):
            raise RuntimeError(f"V1 {scenario} target velocity differs from the hashed source D2-A configuration")
    no_clutter = copy.deepcopy(source)
    no_clutter["clutter"]["scatterer_count"] = 1
    return source, no_clutter


def _cuda_preflight() -> dict[str, Any]:
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("start this process with CUBLAS_WORKSPACE_CONFIG=:4096:8")
    if platform.python_version() != "3.13.7":
        raise RuntimeError(f"V2/V3 require AISAR Python 3.13.7, got {platform.python_version()}")
    if not str(torch.__version__).startswith("2.8.0+cu128"):
        raise RuntimeError(f"V2/V3 require PyTorch 2.8.0+cu128, got {torch.__version__}")
    cuda = require_aisar_cuda0(expected_name_fragment="RTX 3050")
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits", "--id=0"],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    fields = [value.strip() for value in query.stdout.strip().split(",")]
    if len(fields) != 5 or "RTX 3050" not in fields[0]:
        raise RuntimeError(f"nvidia-smi does not report the required RTX 3050 on cuda:0: {query.stdout!r}")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(0)
    return {**cuda, "nvidia_smi": query.stdout.strip(), "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}


def _load_models(stage: str, device_info: dict[str, Any]) -> tuple[dict[str, torch.nn.Module], dict[str, str]]:
    training_run = _read_json(V2_TRAINING_PATH)
    if (
        training_run.get("status") != "complete"
        or training_run.get("identity_manifest_sha256") != _sha256(IDENTITY_PATH)
        or training_run.get("cache_removed_after_checkpoint_verification") is not True
    ):
        raise RuntimeError("V-A checkpoints are not bound to a completed, verified V2 training run")
    u4 = _read_json(U5_CHECKPOINT_MANIFEST_PATH)
    u4_model = u4["models"]["U-FFTDense"]
    u4_best = u4_model["checkpoints"]["best"]
    u4_path = EXPERIMENT / "U4" / u4_best["path"]
    if _sha256(u4_path) != u4_best["sha256"]:
        raise RuntimeError("frozen U-FFTDense U4 checkpoint SHA mismatch")
    u4_payload = torch.load(u4_path, map_location="cpu", weights_only=False)
    if u4_payload.get("model_id") != "U-FFTDense" or int(u4_payload.get("update", -1)) != 9600:
        raise RuntimeError("frozen U-FFTDense checkpoint is not the U4 update-9600 selection")
    u_model = UFFTDense()
    u_model.load_state_dict(u4_payload["model_state"], strict=True)
    u_model.eval()
    models: dict[str, torch.nn.Module] = {"U-FFTDense": u_model}
    hashes = {"U-FFTDense": u4_best["sha256"]}

    for method in ("V-FFT-Dense", "V-DPCA-Dense"):
        model_dir = V2_DIR / method.lower().replace("-", "_")
        checkpoint_manifest = _read_json(model_dir / "checkpoint_manifest.json")
        training_record = training_run.get("models", {}).get(method, {})
        if (
            checkpoint_manifest.get("status") != "complete"
            or checkpoint_manifest.get("model_id") != method
            or training_record.get("best_checkpoint") != checkpoint_manifest.get("best_checkpoint")
        ):
            raise RuntimeError(f"{method} checkpoint manifest is not bound to the completed V2 training run")
        best = checkpoint_manifest["best_checkpoint"]
        checkpoint_path = model_dir / best["path"]
        digest = _sha256(checkpoint_path)
        if digest != best["sha256"]:
            raise RuntimeError(f"{method} checkpoint SHA differs from the V2 manifest")
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if payload.get("model_id") != method or int(payload.get("update", -1)) != int(best["update"]):
            raise RuntimeError(f"{method} checkpoint identity/update mismatch")
        model = VFeatureDense(method)
        model.load_state_dict(payload["model_state"], strict=True)
        model.eval()
        models[method] = model
        hashes[method] = digest
    if set(hashes) != {"U-FFTDense", "V-FFT-Dense", "V-DPCA-Dense"}:
        raise RuntimeError("V-A learned checkpoint set is incomplete")
    _ = device_info, stage
    return models, hashes


def _plan_batches(stage: str, identity: dict[str, Any], split_name: str, *, h0: bool) -> list[tuple[str, dict[str, Any]]]:
    splits = identity["splits"][stage.upper()]
    if stage == "v2":
        if h0 and split_name == "calibration":
            names = ("l1_h0_calibration", "l2_l3_h0_calibration")
        elif h0 and split_name == "verification":
            names = ("l1_h0_verification", "l2_l3_h0_verification")
        elif not h0 and split_name == "development":
            names = ("l3_h1_development",)
        else:
            raise ValueError(f"unsupported V2 split request: {split_name}")
    else:
        if h0 and split_name == "calibration":
            names = ("l2_l3_h0_calibration",)
        elif h0 and split_name == "verification":
            names = ("l2_l3_h0_verification",)
        elif not h0 and split_name == "development":
            names = ("l3_h1_development",)
        else:
            raise ValueError(f"unsupported V3 split request: {split_name}")
    return [(name, batch) for name in names for batch in splits[name]["batches"]]


def _generate_batch(
    planned: dict[str, Any], source_config: dict[str, Any], no_clutter_config: dict[str, Any], *, h0: bool
) -> tuple[Any, np.ndarray]:
    count = int(planned["count"])
    snr = np.asarray(planned["snr_db"], dtype=np.float64)
    if snr.shape != (count,) or not np.isfinite(snr).all():
        raise RuntimeError("V2/V3 manifest has invalid SNR labels")
    level = str(planned["level"])
    scenario = str(planned["scenario_id"] or "separated")
    if level == "L1":
        generated = generate_d2a_paired_batch(
            count,
            int(planned["batch_seed"]),
            snr,
            0.0,
            no_clutter_config,
            scenario_id="separated",
        )
        iq_h0, iq_h1 = make_no_clutter_pair(generated)
    else:
        generated = generate_d2a_paired_batch(
            count,
            int(planned["batch_seed"]),
            snr,
            float(source_config["clutter"]["desired_cnr_db"][-1]),
            source_config,
            scenario_id=scenario,
        )
        iq_h0 = np.asarray(generated.iq_h0)
        iq_h1 = np.asarray(generated.iq_h1)
    if [str(value) for value in generated.base_scene_id] != [str(value) for value in planned["scene_ids"]]:
        raise RuntimeError(f"V2/V3 replay seed {planned['batch_seed']} changed scene IDs")
    if not np.array_equal(np.asarray(generated.snr_db, dtype=np.float64), snr):
        raise RuntimeError(f"V2/V3 replay seed {planned['batch_seed']} changed SNR values")
    if not np.isfinite(iq_h0.real).all() or not np.isfinite(iq_h0.imag).all():
        raise RuntimeError("V2/V3 H0 generator output is non-finite")
    if level == "L1" and not np.array_equal(iq_h0, np.asarray(generated.noise_iq, dtype=np.complex64)):
        raise RuntimeError("V2/V3 L1 H0 is not the registered no-clutter noise realization")
    if level != "L1" and not np.array_equal(iq_h0, np.asarray(generated.clutter_iq + generated.noise_iq, dtype=np.complex64)):
        raise RuntimeError("V2/V3 clutter H0 is not the shared clutter plus noise realization")
    if not h0:
        if not np.array_equal(iq_h0, np.asarray(generated.clutter_iq + generated.noise_iq, dtype=np.complex64)):
            raise RuntimeError("V2/V3 paired H0 does not equal the shared clutter/noise realization")
        if not np.array_equal(iq_h1, np.asarray(iq_h0 + generated.target_signal_iq, dtype=np.complex64)):
            raise RuntimeError("V2/V3 paired H1 does not equal shared clutter/noise plus target")
    return generated, iq_h0 if h0 else iq_h1


def _parity_gate(iq: np.ndarray, source_config: dict[str, Any]) -> dict[str, Any]:
    b0, b1, _ = score_classical_batch(iq[:1], source_config)
    fft_map = fft_power_map(iq[:1])
    if not np.array_equal(b0, fft_map):
        raise RuntimeError("V2/V3 FFT feature map differs from the R7-T B0 power map")
    reference_fft = run_fft_dense(iq[0], source_config).score_map
    reference_cfar = run_ca_cfar_dense(iq[0], source_config).score_map
    if not np.allclose(b0[0], reference_fft, rtol=1e-12, atol=1e-12):
        raise RuntimeError("V2/V3 batched B0 parity against R7-T single-CPI scoring failed")
    if not np.allclose(b1[0], reference_cfar, rtol=1e-12, atol=1e-12):
        raise RuntimeError("V2/V3 batched B1 parity against R7-T single-CPI scoring failed")
    b3 = run_b3(iq[:1], float(source_config["radar"]["prf_hz"]), source_config).rd_power
    dpca = dpca_power_map(iq[:1], source_config)
    if not np.array_equal(b3, dpca):
        raise RuntimeError("V2/V3 DPCA feature map differs from the audited R7-B B3 power map")
    grid = physical_grid(source_config)
    return {
        "status": "PASS",
        "scene_count_checked": 1,
        "B0_feature_map_exact_parity": True,
        "B3_feature_map_exact_parity": True,
        "R7T_B0_B1_maps_generated": True,
        "fft_valid_cuts": int(np.count_nonzero(grid.fft_valid_cut_mask)),
        "cfar_valid_cuts": int(np.count_nonzero(grid.ca_cfar_valid_cut_mask)),
    }


def _stratum_layout(stage: str, identity: dict[str, Any], calibration: bool) -> tuple[list[dict[str, Any]], dict[str, tuple[int, int]]]:
    splits = identity["splits"][stage.upper()]
    if stage == "v2":
        split_names = ("l1_h0_calibration", "l2_l3_h0_calibration") if calibration else ("l1_h0_verification", "l2_l3_h0_verification")
    else:
        split_names = ("l2_l3_h0_calibration",) if calibration else ("l2_l3_h0_verification",)
    entries: list[dict[str, Any]] = []
    level_ranges: dict[str, tuple[int, int]] = {}
    cursor = 0
    for split_name in split_names:
        split = splits[split_name]
        for stratum in split["strata"]:
            count = int(split["count_per_stratum"])
            start, stop = cursor, cursor + count
            entries.append({**stratum, "split_name": split_name, "count": count, "row_start": start, "row_stop": stop})
            level = str(stratum["level"])
            if level in level_ranges:
                previous = level_ranges[level]
                if previous[1] != start:
                    raise RuntimeError(f"{stage} calibration rows for {level} are not contiguous")
                level_ranges[level] = (previous[0], stop)
            else:
                level_ranges[level] = (start, stop)
            cursor = stop
    return entries, level_ranges


def _threshold_object(
    score_values: np.ndarray,
    cpi_maxima: np.ndarray,
    workpoint: str,
    valid_cut_count: int,
) -> dict[str, Any]:
    if workpoint == "cpi_pfa_0.01":
        order_index = int(np.ceil((cpi_maxima.size - 1) * 0.99))
        threshold = float(np.quantile(cpi_maxima, 0.99, method="higher"))
        tie_count = int(np.count_nonzero(cpi_maxima == threshold))
        statistic = "one maximum valid CUT score per H0-CAL CPI, equal-weight strata pooled"
        target_key = "target_pfa_cpi"
    else:
        target = WORKPOINTS[workpoint]
        threshold, order_index = higher_quantile_inplace(score_values, target)
        tie_count = count_equal_stream(score_values, threshold)
        statistic = "all valid CUT scores equally pooled over registered equal-size strata"
        target_key = "target_pfa_cell"
    return {
        "threshold": float(threshold),
        target_key: float(WORKPOINTS[workpoint]),
        "calibration_statistic": statistic,
        "calibration_statistic_count": int(cpi_maxima.size if workpoint == "cpi_pfa_0.01" else score_values.size),
        "higher_quantile_order_index_zero_based": int(order_index),
        "calibration_threshold_tie_count": int(tie_count),
        "valid_cuts_per_cpi": int(valid_cut_count),
    }


def _fit_calibration_thresholds(
    stage: str,
    config: dict[str, Any],
    identity: dict[str, Any],
    source_config: dict[str, Any],
    no_clutter_config: dict[str, Any],
    models: dict[str, torch.nn.Module],
    output_dir: Path,
    score_scratch_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    entries, level_ranges = _stratum_layout(stage, identity, calibration=True)
    total_scenes = sum(int(entry["count"]) for entry in entries)
    masks = method_valid_masks_v(source_config)
    n_valid = {method: int(np.count_nonzero(masks[method])) for method in METHODS_VA}
    required_bytes = sum(total_scenes * n_valid[method] * SCORE_DTYPES[method].itemsize for method in METHODS_VA)
    score_scratch_root = score_scratch_root.expanduser().resolve()
    score_scratch_root.mkdir(parents=True, exist_ok=True)
    scratch = score_scratch_root / f"d2a_r7uv_{stage}_h0_calibration_scores"
    if scratch.exists():
        raise FileExistsError(f"calibration scratch already exists; preserving it: {scratch}")
    free_bytes = shutil.disk_usage(score_scratch_root).free
    if free_bytes < required_bytes + (256 << 20):
        raise OSError(
            f"insufficient score scratch space on {score_scratch_root}: "
            f"need {required_bytes:,}, have {free_bytes:,}"
        )
    scratch.mkdir()
    owner = {
        "owner": f"D2-A-R7-UV {stage.upper()} exact H0-CAL score scratch",
        "identity_manifest_sha256": _sha256(IDENTITY_PATH),
        "state": "in_progress",
        "iq_persisted": False,
    }
    _write_json(scratch / "owner.json", owner)
    score_files: dict[str, np.memmap] = {}
    maxima = {method: np.empty(total_scenes, dtype=np.float64) for method in METHODS_VA}
    for method in METHODS_VA:
        path = scratch / f"{method.lower().replace('-', '_')}.npy"
        score_files[method] = np.lib.format.open_memmap(
            path,
            mode="w+",
            dtype=SCORE_DTYPES[method],
            shape=(total_scenes, n_valid[method]),
        )
    starts = {(entry["split_name"], entry["stratum_id"]): int(entry["row_start"]) for entry in entries}
    offsets = {(entry["split_name"], entry["stratum_id"]): 0 for entry in entries}
    split_names = list(dict.fromkeys(entry["split_name"] for entry in entries))
    split_maps = identity["splits"][stage.upper()]
    planned_batches = [
        (split_name, planned)
        for split_name in split_names
        for planned in split_maps[split_name]["batches"]
    ]
    source, no_clutter = source_config, no_clutter_config
    total_generator_seconds = 0.0
    score_seconds = {name: 0.0 for name in METHODS_VA}
    parity: dict[str, Any] | None = None
    started = time.perf_counter()
    for batch_index, (split_name, planned) in enumerate(planned_batches, 1):
        generated_start = time.perf_counter()
        generated, h0 = _generate_batch(planned, source, no_clutter, h0=True)
        total_generator_seconds += time.perf_counter() - generated_start
        if parity is None:
            parity = _parity_gate(h0, source)
        scores, timings = score_v_a_batch(h0, source, models, DEVICE)
        for method in METHODS_VA:
            score_seconds[method] += float(timings[method])
        key = (split_name, str(planned["stratum_id"]))
        row_start = starts[key] + offsets[key]
        count = int(planned["count"])
        for method in METHODS_VA:
            valid = scores[method][:, masks[method]]
            if valid.shape != (count, n_valid[method]):
                raise RuntimeError(f"{method} valid-CUT count changed during {stage} H0-CAL")
            score_files[method][row_start : row_start + count] = valid.astype(SCORE_DTYPES[method], copy=False)
            maxima[method][row_start : row_start + count] = np.max(valid, axis=1)
        offsets[key] += count
        if batch_index % 100 == 0 or batch_index == len(planned_batches):
            print(
                f"{stage.upper()} H0-CAL {batch_index}/{len(planned_batches)} batches, "
                f"{sum(offsets.values()):,}/{total_scenes:,} CPIs; elapsed={time.perf_counter()-started:.1f}s",
                flush=True,
            )
        del generated, h0, scores
    for entry in entries:
        key = (entry["split_name"], entry["stratum_id"])
        if offsets[key] != int(entry["count"]):
            raise RuntimeError(f"{stage} H0-CAL count mismatch for {entry['stratum_id']}")

    fitted: dict[str, Any] = {level: {} for level in level_ranges}
    for level, (start_row, stop_row) in level_ranges.items():
        for method in METHODS_VA:
            score_file = score_files[method]
            valid_scores = score_file[start_row:stop_row].reshape(-1)
            cpi_scores = maxima[method][start_row:stop_row]
            fitted[level][method] = {
                workpoint: _threshold_object(valid_scores, cpi_scores, workpoint, n_valid[method])
                for workpoint in WORKPOINTS
            }
    for file in score_files.values():
        file.flush()
        file._mmap.close()
    score_files.clear()
    owner["state"] = "verified_for_cleanup"
    _write_json(scratch / "owner.json", owner)
    if owner.get("owner") != f"D2-A-R7-UV {stage.upper()} exact H0-CAL score scratch":
        raise RuntimeError("refusing to remove calibration scratch with an unexpected owner")
    shutil.rmtree(scratch)
    calibration = {
        "stage": stage.upper(),
        "fitted_on_split": "H0-CAL only",
        "method_valid_cut_counts": n_valid,
        "sample_count_by_level": {level: stop - start for level, (start, stop) in level_ranges.items()},
        "sample_count_by_stratum": {entry["stratum_id"]: int(entry["count"]) for entry in entries},
        "thresholds_by_level": fitted,
        "score_scratch_bytes": required_bytes,
        "score_scratch_removed": True,
        "iq_persisted": False,
        "generator_seconds": total_generator_seconds,
        "score_seconds": score_seconds,
        "wall_seconds": time.perf_counter() - started,
        "frontend_parity_gate": parity,
    }
    return fitted, calibration


def _threshold_modes(
    stage: str,
    fitted: dict[str, Any],
    *,
    u5_thresholds: dict[str, Any],
    v2_thresholds: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    def method_map(level_values: dict[str, Any]) -> dict[str, dict[str, float]]:
        return {
            method: {
                workpoint: float(level_values[method][workpoint]["threshold"])
                for workpoint in WORKPOINTS
            }
            for method in METHODS_VA
        }

    if stage == "v2":
        l1_new = fitted["L1"]
    else:
        if v2_thresholds is None:
            raise RuntimeError("V3 needs frozen V2 L1 threshold sources for new methods")
        l1_new = v2_thresholds["thresholds_by_source"]["L1"]
    l1_transfer: dict[str, dict[str, float]] = {}
    u5_methods = {"B0", "B1", "U-FFTDense"}
    for method in METHODS_VA:
        if method in u5_methods:
            l1_transfer[method] = {
                workpoint: float(u5_thresholds["workpoints"][method][workpoint]["threshold"])
                for workpoint in WORKPOINTS
            }
        else:
            l1_transfer[method] = {
                workpoint: float(l1_new[method][workpoint]["threshold"])
                for workpoint in WORKPOINTS
            }
    return {
        "L1_TRANSFER": {
            "source_level": "L1",
            "methods": l1_transfer,
            "source_by_method": {
                method: ("U5 frozen thresholds.json" if method in u5_methods else ("V2 H0-CAL L1"))
                for method in METHODS_VA
            },
        },
        "L2_RECALIBRATED": {
            "source_level": f"{stage.upper()}_L2_H0-CAL",
            "methods": method_map(fitted["L2"]),
            "source_by_method": {method: f"{stage.upper()} pooled L2 H0-CAL" for method in METHODS_VA},
        },
        "L3_RECALIBRATED": {
            "source_level": f"{stage.upper()}_L3_H0-CAL",
            "methods": method_map(fitted["L3"]),
            "source_by_method": {method: f"{stage.upper()} pooled L3 H0-CAL" for method in METHODS_VA},
        },
    }


def _calibrate_stage(
    stage: str,
    config: dict[str, Any],
    identity: dict[str, Any],
    source_config: dict[str, Any],
    no_clutter_config: dict[str, Any],
    models: dict[str, torch.nn.Module],
    checkpoint_hashes: dict[str, str],
    score_scratch_root: Path,
) -> dict[str, Any]:
    output_dir = V2_DIR if stage == "v2" else V3_DIR
    threshold_path = output_dir / "thresholds.json"
    if threshold_path.exists():
        raise FileExistsError(f"{threshold_path} exists; calibration is immutable")
    fitted, calibration = _fit_calibration_thresholds(
        stage,
        config,
        identity,
        source_config,
        no_clutter_config,
        models,
        output_dir,
        score_scratch_root,
    )
    u5_thresholds = _read_json(U5_THRESHOLDS_PATH)
    v2_thresholds = _read_json(V2_DIR / "thresholds.json") if stage == "v3" else None
    modes = _threshold_modes(stage, fitted, u5_thresholds=u5_thresholds, v2_thresholds=v2_thresholds)
    threshold_payload = {
        "experiment_id": "D2-A-R7-UV",
        "stage": stage.upper(),
        "status": "FROZEN_FROM_H0_CAL_ONLY",
        "protocol_version": str(config["experiment"]["protocol_version"]),
        "identity_manifest_sha256": _sha256(IDENTITY_PATH),
        "implementation_manifest_sha256": _sha256(IMPLEMENTATION_PATH),
        "v2_training_run_sha256": _sha256(V2_TRAINING_PATH),
        "checkpoint_sha256": checkpoint_hashes,
        "u5_thresholds_sha256": _sha256(U5_THRESHOLDS_PATH),
        "v2_thresholds_sha256": _sha256(V2_DIR / "thresholds.json") if stage == "v3" else None,
        "threshold_quantile": "higher",
        "threshold_comparison": "strictly greater than",
        "thresholds_by_source": fitted,
        "threshold_modes": modes,
        "calibration": calibration,
        "score_definition": "native valid CUT scores; CPI workpoint is one maximum valid CUT per H0 CPI",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(threshold_path, threshold_payload)
    return threshold_payload


def _h0_modes_for_level(level: str) -> tuple[str, ...]:
    if level == "L1":
        return ("L1_TRANSFER",)
    if level == "L2":
        return ("L1_TRANSFER", "L2_RECALIBRATED")
    if level == "L3":
        return ("L1_TRANSFER", "L3_RECALIBRATED")
    raise ValueError(f"unknown H0 level {level}")


def _cluster_bootstrap_equal_weight(
    arrays: list[np.ndarray], rng: np.random.Generator, *, replicates: int = BOOTSTRAP_REPLICATES
) -> list[float]:
    if not arrays or any(np.asarray(value).ndim != 1 or np.asarray(value).size == 0 for value in arrays):
        raise ValueError("cluster bootstrap requires nonempty one-dimensional stratum arrays")
    estimates = np.empty(replicates, dtype=np.float64)
    for start in range(0, replicates, 64):
        size = min(64, replicates - start)
        per_stratum = []
        for values in arrays:
            data = np.asarray(values, dtype=np.float64)
            indices = rng.integers(0, data.size, size=(size, data.size))
            per_stratum.append(np.mean(data[indices], axis=1))
        estimates[start : start + size] = np.mean(np.stack(per_stratum, axis=0), axis=0)
    alpha = 1.0 - CONFIDENCE
    return [float(np.quantile(estimates, alpha / 2)), float(np.quantile(estimates, 1.0 - alpha / 2))]


def _summarize_h0_group(
    *,
    method: str,
    mode: str,
    workpoint: str,
    level: str,
    strata: list[dict[str, Any]],
    accumulator: dict[tuple[str, str, str, str], dict[str, Any]],
    bootstrap_rng: np.random.Generator,
    thresholds: dict[str, Any],
    valid_cut_count: int,
) -> dict[str, Any]:
    cut_map: dict[float, np.ndarray] = {}
    candidate_map: dict[float, np.ndarray] = {}
    fixed_map: dict[float, np.ndarray] = {}
    random_map: dict[float, np.ndarray] = {}
    state_by_stratum: list[dict[str, Any]] = []
    tie_total = 0
    for index, stratum in enumerate(strata):
        key = str(stratum["stratum_id"])
        state = accumulator[(method, mode, workpoint, key)]
        n = int(stratum["count"])
        if int(state["offset"]) != n:
            raise RuntimeError(f"H0-VER {method}/{mode}/{workpoint}/{key} count mismatch")
        numeric = float(index)
        cut_map[numeric] = state["false_cut_counts"]
        candidate_map[numeric] = state["candidate_counts"]
        fixed_map[numeric] = state["fixed_counts"]
        random_map[numeric] = state["random_counts"]
        state_by_stratum.append(state)
        tie_total += int(state["ties"])
    raw = summarize_h0_event_counts(
        cut_map,
        candidate_map,
        fixed_map,
        random_map,
        valid_cuts_per_cpi=valid_cut_count,
        nominal_cells_per_cpi=4160,
        bootstrap_seed=int(bootstrap_rng.integers(1, 2**31 - 1)),
        bootstrap_replicates=BOOTSTRAP_REPLICATES,
        confidence=CONFIDENCE,
    )
    per_stratum: dict[str, Any] = {}
    cpi_events: list[np.ndarray] = []
    exact_intervals: list[list[float | None]] = []
    for index, stratum in enumerate(strata):
        numeric_key = f"{float(index):.1f}"
        row = dict(raw["per_snr"][numeric_key])
        row.pop("false_cut_exceedances_per_cpi", None)
        row.pop("false_candidate_counts_per_cpi", None)
        row.pop("random_cut_false_per_cpi", None)
        row.get("candidate", {}).pop("false_candidate_counts_per_cpi", None)
        cpi = (state_by_stratum[index]["false_cut_counts"] > 0).astype(np.float64)
        cpi_events.append(cpi)
        cpi_count = int(cpi.sum())
        cpi_interval = clopper_pearson_interval(cpi_count, cpi.size, CONFIDENCE)
        exact_intervals.append(cpi_interval)
        row.update(
            {
                "stratum_id": str(stratum["stratum_id"]),
                "level": stratum["level"],
                "scenario_id": stratum.get("scenario_id"),
                "snr_db": float(stratum["snr_db"]),
                "pfa_cpi_exact_interval95": cpi_interval,
                "threshold_tie_count": int(state_by_stratum[index]["ties"]),
            }
        )
        per_stratum[str(stratum["stratum_id"])] = row
    component_confidence = 1.0 - (1.0 - CONFIDENCE) / len(strata)
    component_intervals = [
        clopper_pearson_interval(
            int(state_by_stratum[index]["false_cut_counts"].astype(np.int64).astype(bool).sum()),
            int(strata[index]["count"]),
            component_confidence,
        )
        for index in range(len(strata))
    ]
    pooled_events = float(np.mean([float(values.mean()) for values in cpi_events]))
    pooled_exact = [
        float(np.mean([float(interval[bound]) for interval in component_intervals]))
        for bound in (0, 1)
    ]
    pooled_bootstrap = _cluster_bootstrap_equal_weight(cpi_events, bootstrap_rng)
    random_arrays = [np.asarray(state["random_counts"], dtype=np.float64) for state in state_by_stratum]
    random_bootstrap = _cluster_bootstrap_equal_weight(random_arrays, bootstrap_rng)
    raw["pooled"].update(
        {
            "pfa_cpi_exact_equal_weight_mixture_interval95": pooled_exact,
            "pfa_cpi_exact_equal_weight_mixture_interval_method": (
                f"mean of {len(strata)} two-sided Clopper-Pearson intervals with Bonferroni component confidence"
            ),
            "pfa_cpi_scene_cluster_bootstrap_ci": pooled_bootstrap,
            "pfa_cpi": pooled_events,
            "threshold": float(thresholds["threshold_modes"][mode]["methods"][method][workpoint]),
            "threshold_tie_count_in_verification_statistic": tie_total,
            "random_cut_equal_weight_scene_cluster_ci": random_bootstrap,
            "n_strata": len(strata),
            "stratum_ids": [str(item["stratum_id"]) for item in strata],
        }
    )
    return {
        "method": method,
        "threshold_mode": mode,
        "workpoint": workpoint,
        "level": level,
        "threshold_source_level": thresholds["threshold_modes"][mode]["source_level"],
        "pooled": raw["pooled"],
        "per_stratum": per_stratum,
    }


def _verify_h0(
    stage: str,
    config: dict[str, Any],
    identity: dict[str, Any],
    source_config: dict[str, Any],
    no_clutter_config: dict[str, Any],
    models: dict[str, torch.nn.Module],
    thresholds: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    result_path = output_dir / "h0_verification.json"
    counts_path = output_dir / "h0_verification_counts.npz"
    if result_path.exists() or counts_path.exists():
        raise FileExistsError("H0-VER output already exists; preserving immutable verification results")
    if stage == "v2":
        split_names = ("l1_h0_verification", "l2_l3_h0_verification")
    else:
        split_names = ("l2_l3_h0_verification",)
    split_map = identity["splits"][stage.upper()]
    strata: list[dict[str, Any]] = []
    for split_name in split_names:
        split = split_map[split_name]
        strata.extend(
            {**item, "split_name": split_name, "count": int(split["count_per_stratum"])}
            for item in split["strata"]
        )
    masks = method_valid_masks_v(source_config)
    valid_flat = {method: np.flatnonzero(masks[method].reshape(-1)) for method in METHODS_VA}
    accumulator: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    random_seed = int(config[stage]["statistics"]["random_cut_seed"])
    random_rng = np.random.default_rng(random_seed)
    for method in METHODS_VA:
        for stratum in strata:
            stratum_id = str(stratum["stratum_id"])
            for mode in _h0_modes_for_level(str(stratum["level"])):
                for workpoint in WORKPOINTS:
                    key = (method, mode, workpoint, stratum_id)
                    count = int(stratum["count"])
                    accumulator[key] = {
                        "false_cut_counts": np.empty(count, dtype=np.int32),
                        "candidate_counts": np.empty(count, dtype=np.int32),
                        "fixed_counts": np.zeros(len(valid_flat[method]), dtype=np.int64),
                        "random_counts": np.empty(count, dtype=np.int8),
                        "random_local_indices": random_rng.integers(0, len(valid_flat[method]), size=count, dtype=np.int32),
                        "ties": 0,
                        "offset": 0,
                    }
    calibration_batches = _plan_batches(stage, identity, "verification", h0=True)
    score_seconds = {method: 0.0 for method in METHODS_VA}
    score_frontend_seconds: dict[str, float] = {}
    generation_seconds = 0.0
    post_seconds = {method: 0.0 for method in METHODS_VA}
    parity: dict[str, Any] | None = None
    started = time.perf_counter()
    for batch_index, (_, planned) in enumerate(calibration_batches, 1):
        generation_start = time.perf_counter()
        generated, iq = _generate_batch(planned, source_config, no_clutter_config, h0=True)
        generation_seconds += time.perf_counter() - generation_start
        if parity is None:
            parity = _parity_gate(iq, source_config)
        score_maps, timings = score_v_a_batch(iq, source_config, models, DEVICE)
        for method in METHODS_VA:
            score_seconds[method] += float(timings[method])
            for suffix in ("_frontend", "_readout"):
                key = f"{method}{suffix}"
                if key in timings:
                    score_frontend_seconds[key] = score_frontend_seconds.get(key, 0.0) + float(timings[key])
        count = int(planned["count"])
        stratum_id = str(planned["stratum_id"])
        level = str(planned["level"])
        for method in METHODS_VA:
            begin_post = time.perf_counter()
            mask = masks[method]
            flat_indices = valid_flat[method]
            maps = score_maps[method]
            peaks = batched_local_peak_mask(maps, mask)
            valid_scores = maps.reshape(count, -1)[:, flat_indices]
            for mode in _h0_modes_for_level(level):
                for workpoint in WORKPOINTS:
                    threshold = float(thresholds["threshold_modes"][mode]["methods"][method][workpoint])
                    events = valid_scores > threshold
                    candidate_map = peaks & (maps > threshold)
                    false_counts = events.sum(axis=1).astype(np.int32)
                    candidate_counts = candidate_map.reshape(count, -1).sum(axis=1).astype(np.int32)
                    if not np.array_equal(false_counts > 0, candidate_counts > 0):
                        raise RuntimeError(f"H0 CPI-any and local-peak-any disagree for {method}/{mode}/{workpoint}")
                    state = accumulator[(method, mode, workpoint, stratum_id)]
                    offset = int(state["offset"])
                    stop = offset + count
                    if stop > len(state["false_cut_counts"]):
                        raise RuntimeError(f"H0-VER exceeds registered stratum count for {stratum_id}")
                    state["false_cut_counts"][offset:stop] = false_counts
                    state["candidate_counts"][offset:stop] = candidate_counts
                    state["fixed_counts"] += events.sum(axis=0, dtype=np.int64)
                    local_indices = state["random_local_indices"][offset:stop]
                    state["random_counts"][offset:stop] = events[np.arange(count), local_indices].astype(np.int8)
                    if workpoint.startswith("cell_"):
                        state["ties"] += int(np.count_nonzero(valid_scores == threshold))
                    else:
                        state["ties"] += int(np.count_nonzero(np.max(valid_scores, axis=1) == threshold))
                    state["offset"] = stop
            post_seconds[method] += time.perf_counter() - begin_post
        if batch_index % 100 == 0 or batch_index == len(calibration_batches):
            print(
                f"{stage.upper()} H0-VER {batch_index}/{len(calibration_batches)} batches; "
                f"elapsed={time.perf_counter()-started:.1f}s",
                flush=True,
            )
        del generated, iq, score_maps

    bootstrap_rng = np.random.default_rng(int(config[stage]["statistics"]["h0_cluster_bootstrap_seed"]))
    summaries: dict[str, Any] = {}
    npz_payload: dict[str, np.ndarray] = {}
    for level in ("L1", "L2", "L3"):
        level_strata = [item for item in strata if str(item["level"]) == level]
        if not level_strata:
            continue
        summaries[level] = {}
        for method in METHODS_VA:
            summaries[level][method] = {}
            for mode in dict.fromkeys(_h0_modes_for_level(level)):
                summaries[level][method][mode] = {}
                for workpoint in WORKPOINTS:
                    summary = _summarize_h0_group(
                        method=method,
                        mode=mode,
                        workpoint=workpoint,
                        level=level,
                        strata=level_strata,
                        accumulator=accumulator,
                        bootstrap_rng=bootstrap_rng,
                        thresholds=thresholds,
                        valid_cut_count=len(valid_flat[method]),
                    )
                    summaries[level][method][mode][workpoint] = summary
                    for stratum in level_strata:
                        state = accumulator[(method, mode, workpoint, str(stratum["stratum_id"]))]
                        prefix = "__".join((method, mode, workpoint, str(stratum["stratum_id"]))).replace("/", "_")
                        for array_name in ("false_cut_counts", "candidate_counts", "fixed_counts", "random_counts"):
                            npz_payload[f"{array_name}__{prefix}"] = state[array_name]
    result = {
        "experiment_id": "D2-A-R7-UV",
        "stage": stage.upper(),
        "identity_manifest_sha256": _sha256(IDENTITY_PATH),
        "thresholds_sha256": _sha256(output_dir / "thresholds.json"),
        "methods": summaries,
        "random_cut": {
            "seed": random_seed,
            "sampling_unit": "one deterministic random valid CUT per independent CPI and method-specific valid mask",
        },
        "statistical_notes": {
            "pfa_cell_denominator": "all method-valid CUTs per H0 CPI",
            "pfa_cpi_event": "at least one strict-threshold exceedance; equivalently any retained local peak",
            "pooled_strata": "equal-weight stratum mixture; each registered stratum has the same CPI count",
            "exact_pfa_cpi_interval": "Bonferroni component Clopper-Pearson intervals averaged across strata",
            "cpi_cluster_bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "fixed_cut_family": "Bonferroni over stratum by method-valid native CUT",
        },
        "runtime": {
            "generator_seconds": generation_seconds,
            "score_seconds": score_seconds,
            "frontend_and_readout_seconds": score_frontend_seconds,
            "postprocessing_seconds": post_seconds,
            "wall_seconds": time.perf_counter() - started,
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(DEVICE)),
            "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(DEVICE)),
            "parity_gate": parity,
        },
        "iq_persisted": False,
    }
    npz_tmp = counts_path.with_name(counts_path.name + ".tmp.npz")
    np.savez_compressed(npz_tmp, **npz_payload)
    npz_tmp.replace(counts_path)
    _write_json(result_path, result)
    return result


def _h1_strata(stage: str, identity: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    split = identity["splits"][stage.upper()]["l3_h1_development"]
    count = int(split["count_per_stratum"])
    return tuple({**item, "count": count} for item in split["strata"])


def _empty_h1_state(count: int) -> dict[str, Any]:
    return {
        "detected": np.zeros(count, dtype=bool),
        "correct": np.zeros(count, dtype=bool),
        "near": np.zeros(count, dtype=bool),
        "joint": np.zeros(count, dtype=bool),
        "candidate_count": np.zeros(count, dtype=np.int16),
        "offset": 0,
    }


def _error_summary(range_error: np.ndarray, doppler_error: np.ndarray) -> dict[str, Any]:
    ranges = np.asarray(range_error, dtype=np.float64)
    dopplers = np.asarray(doppler_error, dtype=np.float64)
    if ranges.ndim != 1 or dopplers.shape != ranges.shape or not np.isfinite(ranges).all() or not np.isfinite(dopplers).all():
        raise ValueError("parameter error arrays must be finite and matching")
    if ranges.size == 0:
        return {"n": 0, "range_error_cells": None, "doppler_error_hz": None}

    def summarize(values: np.ndarray) -> dict[str, float]:
        absolute = np.abs(values)
        return {
            "bias": float(np.mean(values)),
            "mae": float(np.mean(absolute)),
            "rmse": float(np.sqrt(np.mean(np.square(values)))),
            "p95_abs_error": float(np.quantile(absolute, 0.95)),
        }

    return {
        "n": int(ranges.size),
        "range_error_cells": summarize(ranges),
        "doppler_error_hz": summarize(dopplers),
        "range_rmse_cells": float(np.sqrt(np.mean(ranges**2))),
        "doppler_rmse_hz": float(np.sqrt(np.mean(dopplers**2))),
    }


def _binary_summary(values: np.ndarray) -> dict[str, Any]:
    data = np.asarray(values, dtype=bool)
    success = int(data.sum())
    n = int(data.size)
    return {
        "count": success,
        "n": n,
        "rate": success / n if n else None,
        "exact_interval95": clopper_pearson_interval(success, n, CONFIDENCE) if n else [None, None],
    }


def _paired_macro_bootstrap(
    left_by_stratum: dict[str, np.ndarray],
    right_by_stratum: dict[str, np.ndarray],
    strata: list[dict[str, Any]],
    rng: np.random.Generator,
    *,
    metric: str,
) -> dict[str, Any]:
    samples = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
    scenario_names = list(dict.fromkeys(str(item["scenario_id"]) for item in strata))
    point_by_scenario: dict[str, float] = {}
    diff_arrays: dict[str, np.ndarray] = {}
    for scenario in scenario_names:
        ids = [str(item["stratum_id"]) for item in strata if str(item["scenario_id"]) == scenario]
        left = np.concatenate([np.asarray(left_by_stratum[key], dtype=np.float64) for key in ids])
        right = np.concatenate([np.asarray(right_by_stratum[key], dtype=np.float64) for key in ids])
        if left.shape != right.shape or left.size == 0:
            raise ValueError("paired H1 bootstrap requires matching nonempty scene arrays")
        diff_arrays[scenario] = left - right
        point_by_scenario[scenario] = float(np.mean(left - right))
    point = float(np.mean(list(point_by_scenario.values())))
    for replicate in range(BOOTSTRAP_REPLICATES):
        scenario_estimates = []
        for scenario in scenario_names:
            differences = diff_arrays[scenario]
            indices = rng.integers(0, differences.size, size=differences.size)
            scenario_estimates.append(float(np.mean(differences[indices])))
        samples[replicate] = float(np.mean(scenario_estimates))
    alpha = 1.0 - CONFIDENCE
    return {
        "metric": metric,
        "left_minus_right_point": point,
        "ci95": [float(np.quantile(samples, alpha / 2)), float(np.quantile(samples, 1.0 - alpha / 2))],
        "replicates": BOOTSTRAP_REPLICATES,
        "sampling_unit": "paired H1 CPI within scenario; equal macro weight for scenarios",
        "scenario_point_differences": point_by_scenario,
    }


def _paired_rmse_ratio_bootstrap(
    left_errors: dict[str, dict[str, np.ndarray]],
    right_errors: dict[str, dict[str, np.ndarray]],
    strata: list[dict[str, Any]],
    rng: np.random.Generator,
    *,
    error_name: str,
) -> dict[str, Any]:
    keys = [str(item["stratum_id"]) for item in strata]
    left_values = [np.asarray(left_errors[key][error_name], dtype=np.float64) for key in keys]
    right_values = [np.asarray(right_errors[key][error_name], dtype=np.float64) for key in keys]
    if any(a.shape != b.shape or a.size == 0 for a, b in zip(left_values, right_values, strict=True)):
        raise ValueError("paired RMSE-ratio inputs must be matched within each stratum")
    left_point = np.concatenate(left_values)
    right_point = np.concatenate(right_values)
    point = float(np.sqrt(np.mean(left_point**2)) / np.sqrt(np.mean(right_point**2)))
    estimates = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
    for replicate in range(BOOTSTRAP_REPLICATES):
        left_sq = 0.0
        right_sq = 0.0
        n_total = 0
        for left, right in zip(left_values, right_values, strict=True):
            indices = rng.integers(0, left.size, size=left.size)
            left_sample = left[indices]
            right_sample = right[indices]
            left_sq += float(np.sum(left_sample**2))
            right_sq += float(np.sum(right_sample**2))
            n_total += int(left.size)
        estimates[replicate] = np.sqrt(left_sq / n_total) / np.sqrt(right_sq / n_total)
    alpha = 1.0 - CONFIDENCE
    return {
        "metric": "paired_rmse_ratio",
        "error": error_name,
        "left_over_right_point": point,
        "ci95": [float(np.quantile(estimates, alpha / 2)), float(np.quantile(estimates, 1.0 - alpha / 2))],
        "replicates": BOOTSTRAP_REPLICATES,
        "sampling_unit": "paired scenes resampled within each scenario-by-SNR stratum",
    }


def _h1_summary_and_bootstrap(
    stage: str,
    config: dict[str, Any],
    strata: list[dict[str, Any]],
    states: dict[tuple[str, str, str, str], dict[str, np.ndarray]],
    errors: dict[str, dict[str, dict[str, np.ndarray]]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    mode_names = ("L1_TRANSFER", "L2_RECALIBRATED", "L3_RECALIBRATED")
    summary: dict[str, Any] = {"methods": {}, "macro_by_snr": {}}
    for method in METHODS_VA:
        summary["methods"][method] = {}
        for mode in mode_names:
            summary["methods"][method][mode] = {}
            for workpoint in WORKPOINTS:
                summary["methods"][method][mode][workpoint] = {}
                for stratum in strata:
                    stratum_id = str(stratum["stratum_id"])
                    state = states[(method, mode, workpoint, stratum_id)]
                    n = int(stratum["count"])
                    if int(state["offset"]) != n:
                        raise RuntimeError(f"H1-DEV {method}/{mode}/{workpoint}/{stratum_id} count mismatch")
                    group_error = errors[method][stratum_id]
                    detected = state["detected"]
                    summary["methods"][method][mode][workpoint][stratum_id] = {
                        "level": stratum["level"],
                        "scenario_id": stratum["scenario_id"],
                        "snr_db": float(stratum["snr_db"]),
                        "n_h1": n,
                        "pd_any_candidate": _binary_summary(detected),
                        "correct_associated_pd": _binary_summary(state["correct"]),
                        "target_near_candidate_recall": _binary_summary(state["near"]),
                        "joint_success": _binary_summary(state["joint"]),
                        "null_output_count": int(n - detected.sum()),
                        "candidate_count_mean": float(np.mean(state["candidate_count"])),
                        "all_h1_unthresholded_top_score_parameters": _error_summary(
                            group_error["range_error"], group_error["doppler_error"]
                        ),
                        "threshold_detected_h1_parameters": _error_summary(
                            group_error["range_error"][detected], group_error["doppler_error"][detected]
                        ),
                    }
    snrs = sorted({float(item["snr_db"]) for item in strata})
    for mode in mode_names:
        summary["macro_by_snr"][mode] = {}
        for workpoint in WORKPOINTS:
            summary["macro_by_snr"][mode][workpoint] = {}
            for snr in snrs:
                scenario_rows = [item for item in strata if float(item["snr_db"]) == snr]
                summary["macro_by_snr"][mode][workpoint][f"{snr:g}"] = {}
                for method in METHODS_VA:
                    metrics = {}
                    for name, field in (
                        ("pd_any_candidate", "detected"),
                        ("correct_associated_pd", "correct"),
                        ("target_near_candidate_recall", "near"),
                        ("joint_success", "joint"),
                    ):
                        values = [
                            float(states[(method, mode, workpoint, str(item["stratum_id"]))][field].mean())
                            for item in scenario_rows
                        ]
                        metrics[name] = float(np.mean(values))
                    summary["macro_by_snr"][mode][workpoint][f"{snr:g}"][method] = metrics

    bootstrap_mode = "L3_RECALIBRATED"
    bootstrap_workpoint = "cpi_pfa_0.01"
    rng = np.random.default_rng(int(config[stage]["statistics"]["h1_paired_bootstrap_seed"]))
    comparisons: dict[str, Any] = {
        "mode": bootstrap_mode,
        "workpoint": bootstrap_workpoint,
        "pairs": {},
    }
    for left, right in PAIRS:
        comparisons["pairs"][f"{left} minus {right}"] = {}
        for snr in snrs:
            snr_strata = [item for item in strata if float(item["snr_db"]) == snr]
            comparisons["pairs"][f"{left} minus {right}"][f"{snr:g}"] = {}
            for metric, field in (
                ("pd_any_candidate", "detected"),
                ("correct_associated_pd", "correct"),
                ("target_near_candidate_recall", "near"),
                ("joint_success", "joint"),
            ):
                left_by = {
                    str(item["stratum_id"]): states[(left, bootstrap_mode, bootstrap_workpoint, str(item["stratum_id"]))][field]
                    for item in snr_strata
                }
                right_by = {
                    str(item["stratum_id"]): states[(right, bootstrap_mode, bootstrap_workpoint, str(item["stratum_id"]))][field]
                    for item in snr_strata
                }
                comparisons["pairs"][f"{left} minus {right}"][f"{snr:g}"][metric] = _paired_macro_bootstrap(
                    left_by, right_by, snr_strata, rng, metric=metric
                )
    range_ratio = _paired_rmse_ratio_bootstrap(
        errors["U-FFTDense"], errors["B1"], strata, rng, error_name="range_error"
    )
    doppler_ratio = _paired_rmse_ratio_bootstrap(
        errors["U-FFTDense"], errors["B1"], strata, rng, error_name="doppler_error"
    )
    comparisons["all_h1_parameter_rmse_ratios"] = {
        "U-FFTDense over B1": {"range": range_ratio, "doppler": doppler_ratio},
        "scope": "all L3 H1-DEV scenes pooled over equal-size scenario-by-SNR strata; top-score parameters before thresholding",
    }
    comparisons["bootstrap"] = {
        "seed": int(config[stage]["statistics"]["h1_paired_bootstrap_seed"]),
        "replicates": BOOTSTRAP_REPLICATES,
        "confidence": CONFIDENCE,
        "rng": "NumPy default_rng; one deterministic stream in registered comparison order",
    }
    return summary, comparisons


def _evaluate_h1(
    stage: str,
    config: dict[str, Any],
    identity: dict[str, Any],
    source_config: dict[str, Any],
    no_clutter_config: dict[str, Any],
    models: dict[str, torch.nn.Module],
    thresholds: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    metrics_path = output_dir / "h1_development_metrics.json"
    csv_path = output_dir / "h1_scene_results.csv"
    representative_path = output_dir / "h1_representative_scores.npz"
    if any(path.exists() for path in (metrics_path, csv_path, representative_path)):
        raise FileExistsError("H1-DEV results already exist; preserving immutable development output")
    strata = list(_h1_strata(stage, identity))
    if len(strata) != 9:
        raise RuntimeError("V2/V3 H1-DEV must contain exactly nine scenario-by-SNR strata")
    mode_names = ("L1_TRANSFER", "L2_RECALIBRATED", "L3_RECALIBRATED")
    masks = method_valid_masks_v(source_config)
    valid_flat = {method: np.flatnonzero(masks[method].reshape(-1)) for method in METHODS_VA}
    states: dict[tuple[str, str, str, str], dict[str, np.ndarray]] = {}
    errors: dict[str, dict[str, dict[str, np.ndarray]]] = {method: {} for method in METHODS_VA}
    for method in METHODS_VA:
        for stratum in strata:
            stratum_id = str(stratum["stratum_id"])
            count = int(stratum["count"])
            errors[method][stratum_id] = {
                "range_error": np.empty(count, dtype=np.float64),
                "doppler_error": np.empty(count, dtype=np.float64),
            }
            for mode in mode_names:
                for workpoint in WORKPOINTS:
                    states[(method, mode, workpoint, stratum_id)] = _empty_h1_state(count)
    offsets = {str(item["stratum_id"]): 0 for item in strata}
    split = identity["splits"][stage.upper()]["l3_h1_development"]
    planned_batches = [("l3_h1_development", batch) for batch in split["batches"]]
    score_seconds = {method: 0.0 for method in METHODS_VA}
    extra_score_seconds: dict[str, float] = {}
    generation_seconds = 0.0
    post_seconds = {method: 0.0 for method in METHODS_VA}
    parity: dict[str, Any] | None = None
    representative_payload: dict[str, np.ndarray] = {}
    representative_meta: dict[str, Any] = {}
    grid = physical_grid(source_config)
    doppler_axis = grid.doppler_axis_hz
    prf = float(source_config["radar"]["prf_hz"])
    fields = [
        "scene_id", "batch_seed", "level", "scenario_id", "snr_db", "method_id",
        "truth_range_cell", "truth_doppler_hz", "top_score_doppler_index", "top_score_range_index",
        "top_score", "top_score_estimated_range_cell", "top_score_estimated_doppler_hz",
        "top_score_range_error_cells", "top_score_wrapped_doppler_error_hz",
    ]
    for mode in mode_names:
        for workpoint in WORKPOINTS:
            prefix = f"{mode}__{workpoint}"
            fields.extend(
                [
                    f"{prefix}__threshold", f"{prefix}__candidate_count", f"{prefix}__detected",
                    f"{prefix}__correct_associated", f"{prefix}__target_near_candidate",
                    f"{prefix}__joint_success", f"{prefix}__selected_range_error_cells",
                    f"{prefix}__selected_wrapped_doppler_error_hz",
                ]
            )
    temporary_csv = csv_path.with_name(csv_path.name + ".tmp")
    started = time.perf_counter()
    with temporary_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for batch_index, (_, planned) in enumerate(planned_batches, 1):
            generate_start = time.perf_counter()
            generated, iq_h1 = _generate_batch(planned, source_config, no_clutter_config, h0=False)
            generation_seconds += time.perf_counter() - generate_start
            if parity is None:
                parity = _parity_gate(iq_h1, source_config)
            score_maps, timings = score_v_a_batch(iq_h1, source_config, models, DEVICE)
            for method in METHODS_VA:
                score_seconds[method] += float(timings[method])
                for key, value in timings.items():
                    if key.startswith(method + "_"):
                        extra_score_seconds[key] = extra_score_seconds.get(key, 0.0) + float(value)
            count = int(planned["count"])
            stratum_id = str(planned["stratum_id"])
            truth_range = np.asarray(generated.truth_target_range_cell, dtype=np.float64)
            truth_doppler = np.asarray(generated.truth_target_doppler_hz, dtype=np.float64)
            scene_ids = [str(value) for value in planned["scene_ids"]]
            base = offsets[stratum_id]
            stop = base + count
            if stop > int(next(item["count"] for item in strata if item["stratum_id"] == stratum_id)):
                raise RuntimeError(f"V2/V3 H1-DEV exceeds the registered count for {stratum_id}")
            for method in METHODS_VA:
                maps = score_maps[method]
                peaks = batched_local_peak_mask(maps, masks[method])
                valid_indices = valid_flat[method]
                for index in range(count):
                    scene_post_start = time.perf_counter()
                    score_map = maps[index]
                    flat_scores = score_map.reshape(-1)
                    top_flat = int(valid_indices[np.argmax(flat_scores[valid_indices])])
                    top_doppler, top_range = divmod(top_flat, score_map.shape[1])
                    result = result_for_method(method, score_map, source_config)
                    estimate = estimate_top_parameters(iq_h1[index], result, source_config)
                    range_error = float(estimate["range_cell"] - truth_range[index])
                    doppler_error = float(wrap_doppler_error(estimate["doppler_hz"], truth_doppler[index], prf))
                    if not np.isfinite((range_error, doppler_error, float(estimate["range_cell"]), float(estimate["doppler_hz"]))).all():
                        raise FloatingPointError("V2/V3 H1 top-score parameter estimate is non-finite")
                    errors[method][stratum_id]["range_error"][base + index] = range_error
                    errors[method][stratum_id]["doppler_error"][base + index] = doppler_error
                    row: dict[str, Any] = {
                        "scene_id": scene_ids[index],
                        "batch_seed": int(planned["batch_seed"]),
                        "level": "L3",
                        "scenario_id": str(planned["scenario_id"]),
                        "snr_db": float(planned["snr_db"][index]),
                        "method_id": method,
                        "truth_range_cell": float(truth_range[index]),
                        "truth_doppler_hz": float(truth_doppler[index]),
                        "top_score_doppler_index": top_doppler,
                        "top_score_range_index": top_range,
                        "top_score": float(flat_scores[top_flat]),
                        "top_score_estimated_range_cell": float(estimate["range_cell"]),
                        "top_score_estimated_doppler_hz": float(estimate["doppler_hz"]),
                        "top_score_range_error_cells": range_error,
                        "top_score_wrapped_doppler_error_hz": doppler_error,
                    }
                    target_doppler_index = int(
                        np.argmin(np.abs(wrap_doppler_error(doppler_axis, truth_doppler[index], prf)))
                    )
                    for mode in mode_names:
                        for workpoint in WORKPOINTS:
                            prefix = f"{mode}__{workpoint}"
                            threshold = float(thresholds["threshold_modes"][mode]["methods"][method][workpoint])
                            candidate_flat = np.flatnonzero(peaks[index].reshape(-1) & (flat_scores > threshold))
                            candidate_count = int(candidate_flat.size)
                            detected = candidate_count > 0
                            selected_range_error: float | None = None
                            selected_doppler_error: float | None = None
                            correct = False
                            near = False
                            if detected:
                                selected = int(candidate_flat[np.argmax(flat_scores[candidate_flat])])
                                if selected != top_flat:
                                    raise RuntimeError("highest thresholded local peak differs from global score top")
                                selected_doppler, selected_range = divmod(selected, score_map.shape[1])
                                selected_range_error = float(grid.range_axis_cell[selected_range] - truth_range[index])
                                selected_doppler_error = float(
                                    wrap_doppler_error(doppler_axis[selected_doppler], truth_doppler[index], prf)
                                )
                                correct = abs(selected_range_error) <= 1.0 and abs(selected_doppler_error) <= 20.0
                                candidates_d = candidate_flat // score_map.shape[1]
                                candidates_r = candidate_flat % score_map.shape[1]
                                candidates_range_error = grid.range_axis_cell[candidates_r] - truth_range[index]
                                candidates_doppler_error = wrap_doppler_error(doppler_axis[candidates_d], truth_doppler[index], prf)
                                near = bool(
                                    np.any((np.abs(candidates_range_error) <= 1.0) & (np.abs(candidates_doppler_error) <= 20.0))
                                )
                            joint = detected and abs(range_error) <= 1.0 and abs(doppler_error) <= 20.0
                            state = states[(method, mode, workpoint, stratum_id)]
                            state["detected"][base + index] = detected
                            state["correct"][base + index] = correct
                            state["near"][base + index] = near
                            state["joint"][base + index] = joint
                            state["candidate_count"][base + index] = candidate_count
                            state["offset"] = stop
                            row.update(
                                {
                                    f"{prefix}__threshold": threshold,
                                    f"{prefix}__candidate_count": candidate_count,
                                    f"{prefix}__detected": int(detected),
                                    f"{prefix}__correct_associated": int(correct),
                                    f"{prefix}__target_near_candidate": int(near),
                                    f"{prefix}__joint_success": int(joint),
                                    f"{prefix}__selected_range_error_cells": selected_range_error,
                                    f"{prefix}__selected_wrapped_doppler_error_hz": selected_doppler_error,
                                }
                            )
                    writer.writerow(row)
                    post_seconds[method] += time.perf_counter() - scene_post_start
                if base == 0:
                    representative_payload[f"score__{method}__{stratum_id}"] = maps[:count].astype(np.float32, copy=True)
                    representative_meta[stratum_id] = {
                        "scene_ids": scene_ids,
                        "scene_count": count,
                        "selection": "first registered H1-DEV batch in each scenario-by-SNR stratum, fixed by identity manifest order",
                    }
            offsets[stratum_id] = stop
            if batch_index % 16 == 0 or batch_index == len(planned_batches):
                print(
                    f"{stage.upper()} H1-DEV {batch_index}/{len(planned_batches)} batches, "
                    f"{sum(offsets.values()):,}/{split['count']:,} CPIs; elapsed={time.perf_counter()-started:.1f}s",
                    flush=True,
                )
            del generated, iq_h1, score_maps
    for stratum in strata:
        if offsets[str(stratum["stratum_id"])] != int(stratum["count"]):
            temporary_csv.unlink(missing_ok=True)
            raise RuntimeError(f"{stage} H1-DEV count mismatch for {stratum['stratum_id']}")
    temporary_csv.replace(csv_path)
    representative_tmp = representative_path.with_name(representative_path.name + ".tmp.npz")
    np.savez_compressed(representative_tmp, **representative_payload)
    representative_tmp.replace(representative_path)

    result_summary, comparisons = _h1_summary_and_bootstrap(stage, config, strata, states, errors)
    # Attach thresholds and operating point labels without duplicating every score map.
    for method in METHODS_VA:
        for mode in mode_names:
            for workpoint in WORKPOINTS:
                for stratum in strata:
                    row = result_summary["methods"][method][mode][workpoint][str(stratum["stratum_id"])]
                    row["threshold"] = float(thresholds["threshold_modes"][mode]["methods"][method][workpoint])
                    row["threshold_source_level"] = thresholds["threshold_modes"][mode]["source_level"]
    result = {
        "experiment_id": "D2-A-R7-UV",
        "stage": stage.upper(),
        "identity_manifest_sha256": _sha256(IDENTITY_PATH),
        "thresholds_sha256": _sha256(output_dir / "thresholds.json"),
        "h0_verification_sha256": _sha256(output_dir / "h0_verification.json"),
        "methods": result_summary["methods"],
        "macro_by_snr": result_summary["macro_by_snr"],
        "paired_bootstrap_comparisons": comparisons,
        "parameter_estimator": "R7-T estimate_dense_peak_parameters; native range and 4x wrapped-Doppler refinement on the same IQ",
        "association_gate": {"range_error_abs_cells_max": 1.0, "wrapped_doppler_error_abs_hz_max": 20.0},
        "parameter_denominators": {
            "all_h1": "unthresholded top-score CUT, including scenes with no thresholded output",
            "threshold_detected_h1": "subset with at least one thresholded local peak; errors use that selected top candidate",
            "joint": "thresholded output exists and all-H1 top-score parameter errors pass both frozen gates",
        },
        "representative_score_maps": {
            "file": str(representative_path.relative_to(ROOT)),
            "map_keys": list(representative_payload),
            "strata": representative_meta,
        },
        "scene_table": str(csv_path.relative_to(ROOT)),
        "runtime": {
            "generator_seconds": generation_seconds,
            "score_seconds": score_seconds,
            "frontend_and_readout_seconds": extra_score_seconds,
            "postprocessing_seconds": post_seconds,
            "wall_seconds": time.perf_counter() - started,
            "total_h1_cpi": int(split["count"]),
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(DEVICE)),
            "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(DEVICE)),
            "parity_gate": parity,
        },
        "iq_persisted": False,
    }
    if stage == "v3":
        result["migration_gate"] = _migration_gate(result, _read_json(output_dir / "h0_verification.json"), config)
    _write_json(metrics_path, result)
    return result


def _migration_gate(h1: dict[str, Any], h0: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Apply the pre-registered V3 UFFT migration and protection gates."""
    mode = "L3_RECALIBRATED"
    workpoint = "cpi_pfa_0.01"
    snr_key = "-10"
    joint_snrs = ("0", "10")
    primary = h1["macro_by_snr"][mode][workpoint][snr_key]
    primary_diff = float(primary["U-FFTDense"]["correct_associated_pd"] - primary["B1"]["correct_associated_pd"])
    primary_interval = h1["paired_bootstrap_comparisons"]["pairs"]["U-FFTDense minus B1"][snr_key]["correct_associated_pd"]
    primary_pass = (
        primary_diff >= 0.02
        and float(primary_interval["ci95"][0]) > 0.0
    )

    h0_intervals: dict[str, list[float]] = {}
    h0_pass_by_method: dict[str, bool] = {}
    for method in ("U-FFTDense", "B1"):
        interval = h0["methods"]["L3"][method][mode][workpoint]["pooled"][
            "pfa_cpi_exact_equal_weight_mixture_interval95"
        ]
        interval = [float(interval[0]), float(interval[1])]
        h0_intervals[method] = interval
        h0_pass_by_method[method] = interval[0] <= 0.01 <= interval[1]

    rmse = h1["paired_bootstrap_comparisons"]["all_h1_parameter_rmse_ratios"]["U-FFTDense over B1"]
    rmse_guards = {
        "range": {
            "point_ratio": float(rmse["range"]["left_over_right_point"]),
            "ci95": [float(value) for value in rmse["range"]["ci95"]],
            "upper_limit": 1.10,
        },
        "doppler": {
            "point_ratio": float(rmse["doppler"]["left_over_right_point"]),
            "ci95": [float(value) for value in rmse["doppler"]["ci95"]],
            "upper_limit": 1.10,
        },
    }
    rmse_pass = all(row["ci95"][1] <= row["upper_limit"] for row in rmse_guards.values())

    joint_guards: dict[str, Any] = {}
    for snr in joint_snrs:
        row = h1["paired_bootstrap_comparisons"]["pairs"]["U-FFTDense minus B1"][snr]["joint_success"]
        joint_guards[snr] = {
            "point_difference": float(row["left_minus_right_point"]),
            "ci95": [float(value) for value in row["ci95"]],
            "lower_limit": -0.02,
            "passed": float(row["ci95"][0]) >= -0.02,
        }

    gates = {
        "primary_correct_associated_pd_minus_b1_at_minus10": {
            "mode": mode,
            "workpoint": workpoint,
            "point_difference": primary_diff,
            "ci95": [float(value) for value in primary_interval["ci95"]],
            "minimum_point_difference": 0.02,
            "passed": primary_pass,
        },
        "pooled_l3_h0_cpi_pfa_exact_interval_contains_0.01": {
            "intervals": h0_intervals,
            "passed_by_method": h0_pass_by_method,
            "passed": all(h0_pass_by_method.values()),
        },
        "all_h1_parameter_rmse_ratio": {
            "ratios": rmse_guards,
            "passed": rmse_pass,
        },
        "joint_protection": {
            "by_snr_db": joint_guards,
            "passed": all(row["passed"] for row in joint_guards.values()),
        },
    }
    result = {
        "status": "PASS" if all(row["passed"] for row in gates.values()) else "FAIL",
        "passed": all(row["passed"] for row in gates.values()),
        "gates": gates,
        "interpretation": (
            "V3 passed the frozen UFFT-to-L3 migration gate."
            if all(row["passed"] for row in gates.values())
            else "V3 did not pass the frozen UFFT-to-L3 migration gate; preserve the registered result and stop this route."
        ),
        "protocol_version": str(config["experiment"]["protocol_version"]),
        "no_threshold_or_checkpoint_adjustment": True,
    }
    return result


def _run_stage(stage: str, score_scratch_root: Path = Path("/tmp")) -> dict[str, Any]:
    score_scratch_root = score_scratch_root.expanduser().resolve()
    config = _load_config()
    identity = _v1_identity(config)
    source_config, no_clutter_config = _source_config(config)
    training_manifest = _read_json(V2_TRAINING_PATH)
    if training_manifest.get("status") != "complete":
        raise RuntimeError("V2/V3 evaluation requires both matched V2 checkpoints and completed training logs")
    if stage == "v3":
        v2_evaluation_path = V2_DIR / "evaluation_run.json"
        if not v2_evaluation_path.is_file() or _read_json(v2_evaluation_path).get("status") != "complete":
            raise RuntimeError("V3 requires a completed V2 evaluation run")
        if not (V2_DIR / "thresholds.json").is_file() or not (V2_DIR / "h0_verification.json").is_file() or not (V2_DIR / "h1_development_metrics.json").is_file():
            raise RuntimeError("V3 requires the completed V2 pilot, including its frozen L1 threshold source")

    output_dir = V2_DIR if stage == "v2" else V3_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    run_manifest_path = output_dir / "evaluation_run.json"
    if run_manifest_path.exists():
        raise FileExistsError(f"{run_manifest_path} exists; preserving this evaluation attempt")
    if any((output_dir / name).exists() for name in ("thresholds.json", "h0_verification.json", "h1_development_metrics.json")):
        raise FileExistsError(f"{stage.upper()} evaluation output already exists; preserving it")

    device_info = _cuda_preflight()
    torch.cuda.reset_peak_memory_stats(DEVICE)
    models, checkpoint_hashes = _load_models(stage, device_info)
    run_payload: dict[str, Any] = {
        "experiment_id": "D2-A-R7-UV",
        "stage": f"{stage.upper()}_EVALUATION",
        "status": "running",
        "protocol_version": str(config["experiment"]["protocol_version"]),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "identity_manifest_sha256": _sha256(IDENTITY_PATH),
        "implementation_manifest_sha256": _sha256(IMPLEMENTATION_PATH),
        "v2_training_run_sha256": _sha256(V2_TRAINING_PATH),
        "checkpoint_sha256": checkpoint_hashes,
        "device": device_info,
        "iq_persisted": False,
        "score_scratch_root": str(score_scratch_root),
        "completed_stages": [],
        "started_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if stage == "v3":
        amendment_path = V3_DIR / "implementation_amendment_01.json"
        if not amendment_path.is_file():
            raise FileNotFoundError(f"V3 requires its implementation amendment record: {amendment_path}")
        run_payload["implementation_amendment"] = {
            "path": str(amendment_path.relative_to(ROOT)),
            "sha256": _sha256(amendment_path),
        }
    _write_json(run_manifest_path, run_payload)

    started = time.perf_counter()
    try:
        thresholds = _calibrate_stage(
            stage, config, identity, source_config, no_clutter_config, models, checkpoint_hashes, score_scratch_root
        )
        run_payload["completed_stages"].append("H0-CAL threshold fit")
        run_payload["thresholds_sha256"] = _sha256(output_dir / "thresholds.json")
        _write_json(run_manifest_path, run_payload)

        h0_result = _verify_h0(
            stage, config, identity, source_config, no_clutter_config, models, thresholds, output_dir
        )
        run_payload["completed_stages"].append("H0-VER verification")
        run_payload["h0_verification_sha256"] = _sha256(output_dir / "h0_verification.json")
        _write_json(run_manifest_path, run_payload)

        h1_result = _evaluate_h1(
            stage, config, identity, source_config, no_clutter_config, models, thresholds, output_dir
        )
        run_payload["completed_stages"].append("H1-DEV evaluation")
        run_payload["h1_development_metrics_sha256"] = _sha256(output_dir / "h1_development_metrics.json")
        if stage == "v3":
            run_payload["migration_gate"] = h1_result["migration_gate"]
        run_payload.update(
            {
                "status": "complete",
                "wall_seconds": time.perf_counter() - started,
                "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(DEVICE)),
                "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(DEVICE)),
                "finished_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
        )
        _write_json(run_manifest_path, run_payload)
    except Exception as error:
        run_payload.update(
            {
                "status": "failed",
                "wall_seconds_before_failure": time.perf_counter() - started,
                "failure": {
                    "type": type(error).__name__,
                    "message": str(error),
                    "traceback": traceback.format_exc(),
                },
            }
        )
        _write_json(run_manifest_path, run_payload)
        raise
    for model in models.values():
        model.cpu()
    torch.cuda.synchronize(DEVICE)
    torch.cuda.empty_cache()
    return run_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("v2", "v3"), required=True)
    parser.add_argument(
        "--score-scratch-root",
        type=Path,
        default=Path("/tmp"),
        help="parent directory for exact H0-CAL score memmaps (default: /tmp)",
    )
    args = parser.parse_args(argv)
    result = _run_stage(args.stage, args.score_scratch_root)
    print(
        f"{args.stage.upper()} evaluation {result['status']}; stages={', '.join(result['completed_stages'])}; "
        f"elapsed={result['wall_seconds']:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
