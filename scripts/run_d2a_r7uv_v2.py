#!/usr/bin/env python3
"""Build the V2 feature cache and run the registered paired CUDA pilot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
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
from radardistill.d2a_dense_detection import run_ca_cfar_dense, run_fft_dense
from radardistill.evaluation.d2a_r7d import make_no_clutter_pair
from radardistill.evaluation.d2a_r7uv_u1 import target_cut_indices
from radardistill.evaluation.d2a_r7uv_u5 import score_classical_batch
from radardistill.evaluation.d2a_r7uv_v import dpca_power_map, fft_power_map, v_feature_maps
from radardistill.simulation.d2a import generate_d2a_paired_batch
from radardistill.students.d2a_r7uv import UFFTDense, trainable_parameter_count as u_parameter_count
from radardistill.students.d2a_r7uv_v import VFeatureDense, trainable_parameter_count
from radardistill.training.d2a_r7uv import truth_only_dense_loss
from radardistill.training.d2a_r7uv_u4 import (
    build_update_batch_order,
    cosine_learning_rate,
    require_aisar_cuda0,
)


EXPERIMENT = ROOT / "experiments/D2-A-R7-UV"
V1_DIR = EXPERIMENT / "V1"
V2_DIR = EXPERIMENT / "V2"
CONFIG_PATH = V1_DIR / "config.yaml"
IDENTITY_PATH = V1_DIR / "identity_manifest.json"
IMPLEMENTATION_PATH = V1_DIR / "implementation_manifest.json"
CACHE_DIR = Path("/tmp/r7uv_v2_training_cache")
DEVICE = torch.device("cuda:0")
METHODS = ("V-FFT-Dense", "V-DPCA-Dense")
BATCH_SIZE = 32
HISTORY_FIELDS = (
    "model_id", "update", "train_total_loss", "train_h0_background_loss",
    "train_h1_target_positive_loss", "train_h1_background_loss",
    "validation_total_loss", "validation_h0_background_loss",
    "validation_h1_target_positive_loss", "validation_h1_background_loss",
    "learning_rate", "paired_scene_exposures", "fixed_data_traversals",
    "cuda_allocated_bytes", "cuda_reserved_bytes", "cuda_peak_allocated_bytes",
    "elapsed_seconds", "validation_seconds",
)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object in {path}")
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _config() -> dict[str, Any]:
    value = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("V1 config must be a YAML mapping")
    return value


def _require_v1_frozen(config: dict[str, Any]) -> dict[str, Any]:
    if config["experiment"].get("status") != "frozen":
        raise RuntimeError("V2 data and training require the V1 protocol and implementation to be frozen")
    identity = _read_json(IDENTITY_PATH)
    if not identity.get("audit", {}).get("passed"):
        raise RuntimeError("V2 requires a passing V1 seed/scene identity audit")
    implementation = _read_json(IMPLEMENTATION_PATH)
    if implementation.get("status") != "frozen" or implementation.get("stage") != "V1":
        raise RuntimeError("V2 requires the frozen V1 implementation manifest")
    for relative, expected in implementation.get("files_sha256", {}).items():
        path = ROOT / relative
        if not path.is_file() or _sha256(path) != expected:
            raise RuntimeError(f"frozen V1 implementation file changed: {relative}")
    return identity


def _source_config(config: dict[str, Any]) -> dict[str, Any]:
    path = ROOT / config["experiment"]["source_config"]
    expected = config["experiment"]["source_config_sha256"]
    if not expected or expected == "pending" or _sha256(path) != expected:
        raise RuntimeError("source D2-A E001 config does not match the frozen V1 fingerprint")
    source = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(source, dict):
        raise ValueError("source radar config must be a mapping")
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
    for scenario, velocity in config["physics"]["scenario_target_radial_velocity_mps"].items():
        if float(source_velocities[scenario]) != float(velocity):
            raise RuntimeError(f"V1 {scenario} target velocity differs from the hashed source D2-A configuration")
    return source


def _device_preflight(*, check_cublas_env: bool = True) -> dict[str, Any]:
    if check_cublas_env and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("start this process with CUBLAS_WORKSPACE_CONFIG=:4096:8")
    if platform.python_version() != "3.13.7":
        raise RuntimeError(f"V2 requires AISAR Python 3.13.7, got {platform.python_version()}")
    if not str(torch.__version__).startswith("2.8.0+cu128"):
        raise RuntimeError(f"V2 requires PyTorch 2.8.0+cu128, got {torch.__version__}")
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
        raise RuntimeError(f"nvidia-smi does not report the required RTX 3050 Laptop on cuda:0: {query.stdout!r}")
    return {**cuda, "nvidia_smi": query.stdout.strip(), "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


def _set_determinism(seed: int) -> None:
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))


def _save_npy_memmap(path: Path, shape: tuple[int, ...], dtype: Any = np.float32) -> np.memmap:
    path.parent.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def _verify_pair_and_frontends(
    generated: Any,
    source_config: dict[str, Any],
    planned: dict[str, Any],
) -> None:
    _verify_pair_and_identity(generated, planned, source_config)
    h0 = np.asarray(generated.iq_h0)
    h1 = np.asarray(generated.iq_h1)

    # The new feature maps must be exactly the already audited R7-T/B3 physical maps.
    b0, _, _ = score_classical_batch(h0[:1], source_config)
    fft_map = fft_power_map(h0[:1])
    if not np.array_equal(b0, fft_map):
        raise RuntimeError("V2 FFT feature map differs from the R7-T B0 native FFT map")
    b3 = run_b3(h0[:1], float(source_config["radar"]["prf_hz"]), source_config).rd_power
    dpca_map = dpca_power_map(h0[:1], source_config)
    if not np.array_equal(b3, dpca_map):
        raise RuntimeError("V2 DPCA feature map differs from the audited R7-B B3 map")
    for index in (0,):
        ref_fft = run_fft_dense(h0[index], source_config).score_map
        ref_cfar = run_ca_cfar_dense(h0[index], source_config).score_map
        if not np.allclose(b0[index], ref_fft, rtol=1e-12, atol=1e-12):
            raise RuntimeError("V2 batched B0 parity against R7-T single-CPI implementation failed")
        _, b1, _ = score_classical_batch(h0[index : index + 1], source_config)
        if not np.allclose(b1[0], ref_cfar, rtol=1e-12, atol=1e-12):
            raise RuntimeError("V2 batched B1 parity against R7-T single-CPI implementation failed")


def _verify_pair_and_identity(
    generated: Any, planned: dict[str, Any], source_config: dict[str, Any]
) -> None:
    h0 = np.asarray(generated.iq_h0)
    h1 = np.asarray(generated.iq_h1)
    if not np.array_equal(h0, np.asarray(generated.clutter_iq + generated.noise_iq, dtype=np.complex64)):
        raise RuntimeError(f"V2 pair check failed for seed {planned['batch_seed']}: H0 != clutter + noise")
    if not np.array_equal(h1, np.asarray(h0 + generated.target_signal_iq, dtype=np.complex64)):
        raise RuntimeError(f"V2 pair check failed for seed {planned['batch_seed']}: H1 != H0 + target")
    if [str(value) for value in generated.base_scene_id] != [str(value) for value in planned["scene_ids"]]:
        raise RuntimeError(f"V2 replay seed {planned['batch_seed']} changed its frozen scene IDs")
    if not np.array_equal(
        np.asarray(generated.snr_db, dtype=np.float64), np.asarray(planned["snr_db"], dtype=np.float64)
    ):
        raise RuntimeError(f"V2 replay seed {planned['batch_seed']} changed its frozen SNR labels")
    scenario = str(planned.get("scenario_id"))
    velocities = source_config["target"]["scenario_radial_velocity_mps"]
    if scenario not in velocities:
        raise RuntimeError(f"V2 replay seed {planned['batch_seed']} has an unknown scenario assignment")
    expected_velocity = float(velocities[scenario])
    if not np.array_equal(
        np.asarray(generated.truth_target_radial_velocity_mps, dtype=np.float64),
        np.full(int(planned["count"]), expected_velocity, dtype=np.float64),
    ):
        raise RuntimeError(f"V2 replay seed {planned['batch_seed']} changed its target scenario assignment")


def _prepare_cache(config: dict[str, Any], identity: dict[str, Any]) -> None:
    if CACHE_DIR.exists():
        raise FileExistsError(f"V2 cache path already exists; preserving it for inspection: {CACHE_DIR}")
    source_config = _source_config(config)
    v2 = identity["splits"]["V2"]
    train_count = int(v2["train"]["count"])
    validation_count = int(v2["validation"]["count"])
    expected_bytes = (train_count + validation_count) * 4 * 130 * 32 * np.dtype(np.float32).itemsize
    free_bytes = shutil.disk_usage(CACHE_DIR.parent).free
    reserve_bytes = 1 << 30
    if free_bytes < expected_bytes + reserve_bytes:
        raise OSError(
            f"insufficient temporary space for frozen feature cache: need {expected_bytes + reserve_bytes:,}, "
            f"have {free_bytes:,}"
        )
    CACHE_DIR.mkdir(parents=True)
    owner = {
        "owner": "D2-A-R7-UV V2 paired feature cache",
        "experiment_id": "D2-A-R7-UV",
        "identity_manifest_sha256": _sha256(IDENTITY_PATH),
        "state": "in_progress",
        "iq_persisted": False,
    }
    _write_json(CACHE_DIR / "owner.json", owner)
    cache_started = time.perf_counter()
    generator_seconds = 0.0
    frontend_seconds = 0.0
    target_label_seconds = 0.0
    cache_files: dict[str, dict[str, Path]] = {}
    stores: dict[tuple[str, str, str], np.memmap] = {}
    target_stores: dict[tuple[str, str], np.memmap] = {}
    for split_name, count in (("train", train_count), ("validation", validation_count)):
        cache_files[split_name] = {}
        for method in METHODS:
            method_key = method.lower().replace("-", "_")
            for hypothesis in ("h0", "h1"):
                path = CACHE_DIR / f"{split_name}_{method_key}_{hypothesis}.npy"
                cache_files[split_name][f"{method_key}_{hypothesis}"] = path
                stores[(split_name, method, hypothesis)] = _save_npy_memmap(path, (count, 130, 32))
        target_stores[(split_name, "doppler")] = _save_npy_memmap(
            CACHE_DIR / f"{split_name}_target_doppler_index.npy", (count,), dtype=np.int16
        )
        target_stores[(split_name, "range")] = _save_npy_memmap(
            CACHE_DIR / f"{split_name}_target_range_index.npy", (count,), dtype=np.int16
        )

    snr_root = int(config["training"]["snr_assignment_seed"])
    seed_roles = config["training"]
    summary: dict[str, Any] = {
        "experiment_id": "D2-A-R7-UV",
        "stage": "V2_FEATURE_CACHE",
        "identity_manifest_sha256": _sha256(IDENTITY_PATH),
        "source_config_sha256": config["experiment"]["source_config_sha256"],
        "cache_path": str(CACHE_DIR),
        "cache_expected_bytes": expected_bytes,
        "cache_free_bytes_before_generation": free_bytes,
        "feature_dtype": "float32",
        "iq_persisted": False,
        "target_cut_labels": "nearest native Doppler/range CUT; Doppler PRF-wrapped",
        "snr_assignment_seed": int(seed_roles["snr_assignment_seed"]),
        "sample_order_seed": int(seed_roles["batch_order_seed"]),
        "pair_integrity_checks": 0,
        "frontend_parity_checks": 0,
        "splits": {},
    }
    doppler_axis = np.fft.fftshift(
        np.fft.fftfreq(int(config["physics"]["pulses"]), d=1.0 / float(config["physics"]["prf_hz"]))
    )
    ranges = np.arange(int(config["physics"]["range_cells"]), dtype=np.float64)
    for split_name in ("train", "validation"):
        split = v2[split_name]
        offset = 0
        split_started = time.perf_counter()
        split_generator_seconds = 0.0
        split_frontend_seconds = 0.0
        split_target_label_seconds = 0.0
        for batch_index, planned in enumerate(split["batches"], 1):
            count = int(planned["count"])
            scenario = str(planned["scenario_id"])
            generator_started = time.perf_counter()
            generated = generate_d2a_paired_batch(
                count,
                int(planned["batch_seed"]),
                np.asarray(planned["snr_db"], dtype=np.float64),
                float(config["physics"]["cnr_db"]),
                source_config,
                scenario_id=scenario,
            )
            _verify_pair_and_identity(generated, planned, source_config)
            elapsed = time.perf_counter() - generator_started
            generator_seconds += elapsed
            split_generator_seconds += elapsed
            if batch_index == 1:
                _verify_pair_and_frontends(generated, source_config, planned)
                summary["frontend_parity_checks"] += 1
            frontend_started = time.perf_counter()
            features_h0 = v_feature_maps(generated.iq_h0, source_config)
            features_h1 = v_feature_maps(generated.iq_h1, source_config)
            elapsed = time.perf_counter() - frontend_started
            frontend_seconds += elapsed
            split_frontend_seconds += elapsed
            for method in METHODS:
                stores[(split_name, method, "h0")][offset : offset + count] = features_h0[method]
                stores[(split_name, method, "h1")][offset : offset + count] = features_h1[method]
            target_started = time.perf_counter()
            target_range, target_doppler = target_cut_indices(
                generated.truth_target_range_cell,
                generated.truth_target_doppler_hz,
                ranges,
                doppler_axis,
                prf_hz=float(config["physics"]["prf_hz"]),
            )
            elapsed = time.perf_counter() - target_started
            target_label_seconds += elapsed
            split_target_label_seconds += elapsed
            target_stores[(split_name, "doppler")][offset : offset + count] = target_doppler.astype(np.int16)
            target_stores[(split_name, "range")][offset : offset + count] = target_range.astype(np.int16)
            summary["pair_integrity_checks"] += count
            offset += count
            if batch_index % 100 == 0 or batch_index == len(split["batches"]):
                print(
                    f"V2 {split_name} cache {offset:,}/{split['count']:,} paired scenes; "
                    f"elapsed {time.perf_counter()-split_started:.1f}s",
                    flush=True,
                )
            del generated, features_h0, features_h1, target_doppler, target_range
        if offset != int(split["count"]):
            raise RuntimeError(f"V2 {split_name} cache scene count differs from the frozen identity manifest")
        summary["splits"][split_name] = {
            "scene_count": offset,
            "batch_count": len(split["batches"]),
            "scenario_counts": split["scenario_counts"],
            "scenario_snr_counts": split["scenario_snr_counts"],
            "cache_split_elapsed_seconds": time.perf_counter() - split_started,
            "generator_seconds": split_generator_seconds,
            "frontend_seconds": split_frontend_seconds,
            "target_label_seconds": split_target_label_seconds,
        }
    for array in stores.values():
        array.flush()
    for array in target_stores.values():
        array.flush()
    stores.clear()
    target_stores.clear()
    summary["cache_files"] = {
        str(path.relative_to(CACHE_DIR)): int(path.stat().st_size)
        for path in sorted(CACHE_DIR.glob("*.npy"))
    }
    summary["cache_bytes"] = sum(summary["cache_files"].values())
    summary["cache_generation_seconds"] = time.perf_counter() - cache_started
    summary["generator_seconds"] = generator_seconds
    summary["frontend_seconds"] = frontend_seconds
    summary["target_label_seconds"] = target_label_seconds
    summary["state"] = "complete"
    owner.update({"state": "complete", "cache_bytes": summary["cache_bytes"]})
    _write_json(CACHE_DIR / "owner.json", owner)
    _write_json(CACHE_DIR / "cache_manifest.json", summary)
    print(f"V2 training cache complete: {summary['cache_bytes']:,} bytes; IQ was not persisted.", flush=True)


def _cpu_state(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_state(item) for item in value)
    return value


def _write_history(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
    temporary.replace(path)


def _load_cache_array(split: str, method: str, hypothesis: str) -> np.ndarray:
    key = method.lower().replace("-", "_")
    return np.load(CACHE_DIR / f"{split}_{key}_{hypothesis}.npy", mmap_mode="r")


def _evaluate_validation(
    model: torch.nn.Module,
    method: str,
    split: dict[str, Any],
    valid_mask: torch.Tensor,
    target_doppler: np.ndarray,
    target_range: np.ndarray,
) -> dict[str, float]:
    h0_array = _load_cache_array("validation", method, "h0")
    h1_array = _load_cache_array("validation", method, "h1")
    offset = 0
    sums = {key: 0.0 for key in ("total", "h0_background", "h1_target_positive", "h1_background")}
    model.eval()
    with torch.inference_mode():
        for planned in split["batches"]:
            count = int(planned["count"])
            x0 = torch.from_numpy(np.array(h0_array[offset : offset + count], copy=True)[:, None]).to(DEVICE)
            x1 = torch.from_numpy(np.array(h1_array[offset : offset + count], copy=True)[:, None]).to(DEVICE)
            z0 = model(x0)
            z1 = model(x1)
            terms = truth_only_dense_loss(
                z0,
                z1,
                target_doppler[offset : offset + count],
                target_range[offset : offset + count],
                valid_cut_mask=valid_mask,
            )
            for key, value in terms.items():
                sums[key] += float(value.item()) * count
            offset += count
            del x0, x1, z0, z1, terms
    if offset != int(split["count"]):
        raise RuntimeError("V2 validation replay count differs from the frozen manifest")
    return {key: value / offset for key, value in sums.items()}


def _train_model(
    method: str,
    config: dict[str, Any],
    identity: dict[str, Any],
    device_report: dict[str, Any],
    init_state_digest: str | None,
) -> tuple[dict[str, Any], str]:
    training = config["training"]
    v2 = identity["splits"]["V2"]
    output = V2_DIR / method.lower().replace("-", "_")
    checkpoints_dir = output / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=False)
    train_split = v2["train"]
    validation_split = v2["validation"]
    train_count = int(train_split["count"])
    batch_count = len(train_split["batches"])
    update_count = int(training["updates"])
    order = build_update_batch_order(
        batch_count=batch_count,
        update_count=update_count,
        seed=int(training["batch_order_seed"]),
    )
    if update_count % batch_count != 0:
        raise RuntimeError("V2 update budget must contain full fixed-data traversals")
    traversals = update_count // batch_count
    _set_determinism(int(training["training_seed"]))
    model = VFeatureDense(method).to(device=DEVICE, dtype=torch.float32)
    parameters = trainable_parameter_count(model)
    if parameters != int(config["methods"]["v_dense_readout"]["trainable_parameter_count"]):
        raise RuntimeError(f"{method} parameter count differs from the frozen V1 architecture")
    state_digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        state_digest.update(name.encode("utf-8"))
        state_digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    current_init_digest = state_digest.hexdigest()
    if init_state_digest is not None and current_init_digest != init_state_digest:
        raise RuntimeError("V2 matched learners did not reset to the same initial state")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"][0]),
        weight_decay=float(training["weight_decay"]),
    )
    h0_train = _load_cache_array("train", method, "h0")
    h1_train = _load_cache_array("train", method, "h1")
    target_doppler = np.load(CACHE_DIR / "train_target_doppler_index.npy", mmap_mode="r")
    target_range = np.load(CACHE_DIR / "train_target_range_index.npy", mmap_mode="r")
    validation_doppler = np.load(CACHE_DIR / "validation_target_doppler_index.npy", mmap_mode="r")
    validation_range = np.load(CACHE_DIR / "validation_target_range_index.npy", mmap_mode="r")
    valid_mask = torch.ones((130, 32), dtype=torch.bool, device=DEVICE)
    rows: list[dict[str, Any]] = []
    validation_by_update: dict[str, float] = {}
    checkpoints: list[dict[str, Any]] = []
    best_loss = math.inf
    best_update: int | None = None
    best_path = checkpoints_dir / "best.pt"
    start = time.perf_counter()
    accumulated_train = {key: 0.0 for key in ("total", "h0_background", "h1_target_positive", "h1_background")}
    accumulated_updates = 0
    torch.cuda.reset_peak_memory_stats(DEVICE)
    model.train()

    for update, batch_index in enumerate(order, 1):
        lr = cosine_learning_rate(
            update,
            start_lr=float(training["learning_rate"][0]),
            end_lr=float(training["learning_rate"][1]),
            horizon_updates=update_count,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        batch_start = batch_index * BATCH_SIZE
        batch_stop = batch_start + BATCH_SIZE
        x0 = torch.from_numpy(np.array(h0_train[batch_start:batch_stop], copy=True)[:, None]).to(DEVICE)
        x1 = torch.from_numpy(np.array(h1_train[batch_start:batch_stop], copy=True)[:, None]).to(DEVICE)
        zd = np.asarray(target_doppler[batch_start:batch_stop], dtype=np.int64)
        zr = np.asarray(target_range[batch_start:batch_stop], dtype=np.int64)
        optimizer.zero_grad(set_to_none=True)
        z0 = model(x0)
        z1 = model(x1)
        terms = truth_only_dense_loss(z0, z1, zd, zr, valid_cut_mask=valid_mask)
        terms["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["gradient_clip_norm"]))
        optimizer.step()
        if not all(torch.isfinite(value).all() for value in terms.values()):
            raise FloatingPointError(f"{method} produced a non-finite loss at update {update}")
        for key, value in terms.items():
            accumulated_train[key] += float(value.detach().item())
        accumulated_updates += 1
        del x0, x1, zd, zr, z0, z1, terms

        if update % int(training["validation_interval"]) == 0:
            validation_start = time.perf_counter()
            validation = _evaluate_validation(
                model,
                method,
                validation_split,
                valid_mask,
                validation_doppler,
                validation_range,
            )
            validation_seconds = time.perf_counter() - validation_start
            model.train()
            validation_by_update[str(update)] = validation["total"]
            checkpoint_candidate = update % int(training["checkpoint_interval"]) == 0
            checkpoint_path: Path | None = None
            if checkpoint_candidate:
                checkpoint_path = checkpoints_dir / f"update_{update:05d}.pt"
                payload = {
                    "protocol_version": "V1.0",
                    "model_id": method,
                    "update": update,
                    "model_state": _cpu_state(model.state_dict()),
                    "optimizer_state": _cpu_state(optimizer.state_dict()),
                    "training_seed": int(training["training_seed"]),
                    "batch_order_seed": int(training["batch_order_seed"]),
                    "initial_state_sha256": current_init_digest,
                    "parameter_count": parameters,
                    "validation_loss": validation["total"],
                    "learning_rate": lr,
                    "data_identity_manifest_sha256": _sha256(IDENTITY_PATH),
                }
                temporary = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
                torch.save(payload, temporary)
                temporary.replace(checkpoint_path)
                checkpoint_hash = _sha256(checkpoint_path)
                checkpoints.append({
                    "update": update,
                    "path": str(checkpoint_path.relative_to(output)),
                    "sha256": checkpoint_hash,
                    "validation_loss": validation["total"],
                })
                if validation["total"] < best_loss:
                    shutil.copyfile(checkpoint_path, best_path.with_name("best.pt.tmp"))
                    best_path.with_name("best.pt.tmp").replace(best_path)
                    best_loss = validation["total"]
                    best_update = update

            rows.append({
                "model_id": method,
                "update": update,
                "train_total_loss": accumulated_train["total"] / accumulated_updates,
                "train_h0_background_loss": accumulated_train["h0_background"] / accumulated_updates,
                "train_h1_target_positive_loss": accumulated_train["h1_target_positive"] / accumulated_updates,
                "train_h1_background_loss": accumulated_train["h1_background"] / accumulated_updates,
                "validation_total_loss": validation["total"],
                "validation_h0_background_loss": validation["h0_background"],
                "validation_h1_target_positive_loss": validation["h1_target_positive"],
                "validation_h1_background_loss": validation["h1_background"],
                "learning_rate": lr,
                "paired_scene_exposures": update * BATCH_SIZE,
                "fixed_data_traversals": update / batch_count,
                "cuda_allocated_bytes": int(torch.cuda.memory_allocated(DEVICE)),
                "cuda_reserved_bytes": int(torch.cuda.memory_reserved(DEVICE)),
                "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(DEVICE)),
                "elapsed_seconds": time.perf_counter() - start,
                "validation_seconds": validation_seconds,
            })
            _write_history(output / "training_history.csv", rows)
            accumulated_train = {key: 0.0 for key in accumulated_train}
            accumulated_updates = 0
            if update % 800 == 0 or update == update_count:
                print(
                    f"{method} update {update}/{update_count}; train={rows[-1]['train_total_loss']:.6f}; "
                    f"validation={validation['total']:.6f}; best={best_loss:.6f}@{best_update}; "
                    f"elapsed={time.perf_counter()-start:.1f}s",
                    flush=True,
                )

    if best_update is None or len(checkpoints) != update_count // int(training["checkpoint_interval"]):
        raise RuntimeError(f"{method} did not produce the registered checkpoint count")
    best_payload = torch.load(best_path, map_location="cpu", weights_only=False)
    if int(best_payload["update"]) != best_update or best_payload["model_id"] != method:
        raise RuntimeError(f"{method} best checkpoint identity verification failed")
    checkpoint_manifest = {
        "stage": "V2",
        "model_id": method,
        "status": "complete",
        "parameter_count": parameters,
        "initial_state_sha256": current_init_digest,
        "best_checkpoint": {
            "path": str(best_path.relative_to(output)),
            "sha256": _sha256(best_path),
            "update": best_update,
            "validation_loss": best_loss,
        },
        "checkpoints": checkpoints,
        "validation_interval": int(training["validation_interval"]),
        "checkpoint_interval": int(training["checkpoint_interval"]),
        "best_selection": "lowest truth-only validation loss among 800-update checkpoints; ties keep the earlier checkpoint",
        "validation_loss_by_update": validation_by_update,
        "optimizer_updates": update_count,
        "paired_scene_exposures": update_count * BATCH_SIZE,
        "fixed_data_traversals": traversals,
        "device": device_report,
        "training_seconds": time.perf_counter() - start,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(DEVICE)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(DEVICE)),
    }
    _write_json(output / "checkpoint_manifest.json", checkpoint_manifest)
    del model, optimizer, h0_train, h1_train, target_doppler, target_range
    del validation_doppler, validation_range, valid_mask
    torch.cuda.synchronize(DEVICE)
    torch.cuda.empty_cache()
    return checkpoint_manifest, current_init_digest


def _validate_cached_target_indices(
    config: dict[str, Any], identity: dict[str, Any]
) -> dict[str, dict[str, int]]:
    """Reject mislabeled target-index arrays before the first optimizer update."""
    range_count = int(config["physics"]["range_cells"])
    doppler_count = int(config["physics"]["pulses"])
    summary: dict[str, dict[str, int]] = {}
    for split in ("train", "validation"):
        expected_count = int(identity["splits"]["V2"][split]["count"])
        doppler = np.load(CACHE_DIR / f"{split}_target_doppler_index.npy", mmap_mode="r")
        target_range = np.load(CACHE_DIR / f"{split}_target_range_index.npy", mmap_mode="r")
        if doppler.shape != (expected_count,) or target_range.shape != (expected_count,):
            raise RuntimeError(f"V2 {split} target-index lengths do not match the frozen identity manifest")
        if not np.issubdtype(doppler.dtype, np.integer) or not np.issubdtype(target_range.dtype, np.integer):
            raise RuntimeError(f"V2 {split} target indices must use integer arrays")
        doppler_min, doppler_max = int(doppler.min()), int(doppler.max())
        range_min, range_max = int(target_range.min()), int(target_range.max())
        if doppler_min < 0 or doppler_max >= doppler_count:
            raise ValueError(f"V2 {split} target Doppler index is outside the dense map")
        if range_min < 0 or range_max >= range_count:
            raise ValueError(f"V2 {split} target range index is outside the dense map")
        summary[split] = {
            "scene_count": expected_count,
            "target_doppler_min": doppler_min,
            "target_doppler_max": doppler_max,
            "target_range_min": range_min,
            "target_range_max": range_max,
        }
    return summary


def _train(config: dict[str, Any], identity: dict[str, Any]) -> None:
    if not CACHE_DIR.is_dir() or not (CACHE_DIR / "cache_manifest.json").is_file():
        raise FileNotFoundError("V2 feature cache is missing; run --stage prepare first")
    if (CACHE_DIR / "failure.json").is_file():
        raise RuntimeError("V2 feature cache has a recorded preparation failure; preserving it and refusing training")
    owner = _read_json(CACHE_DIR / "owner.json")
    cache_manifest = _read_json(CACHE_DIR / "cache_manifest.json")
    expected_identity_sha = _sha256(IDENTITY_PATH)
    if (
        owner.get("owner") != "D2-A-R7-UV V2 paired feature cache"
        or owner.get("identity_manifest_sha256") != expected_identity_sha
        or owner.get("state") != "complete"
    ):
        raise RuntimeError("V2 cache ownership or identity fingerprint does not match this task")
    if cache_manifest.get("state") != "complete" or cache_manifest.get("iq_persisted") is not False:
        raise RuntimeError("V2 feature cache is incomplete or violates the no-IQ rule")
    target_index_audit = _validate_cached_target_indices(config, identity)
    device_report = _device_preflight()
    _set_determinism(int(config["training"]["training_seed"]))
    V2_DIR.mkdir(parents=True, exist_ok=True)
    failed_attempt = V2_DIR / "failed_attempt_01"
    existing = {path.name for path in V2_DIR.iterdir()}
    if existing - {"failed_attempt_01"}:
        raise FileExistsError("V2 training output exists; preserving it rather than overwriting checkpoints")
    prior_failure = None
    if failed_attempt.exists():
        if not failed_attempt.is_dir():
            raise FileExistsError("V2 failed-attempt evidence path is not a directory")
        prior_run_path = failed_attempt / "training_run.json"
        prior_failure_path = failed_attempt / "training_failure.json"
        if not prior_run_path.is_file() or not prior_failure_path.is_file():
            raise FileExistsError("V2 retry evidence is incomplete; preserving existing output")
        prior_run = _read_json(prior_run_path)
        prior_failure = _read_json(prior_failure_path)
        if (
            prior_run.get("stage") != "V2_TRAINING"
            or prior_run.get("status") != "failed"
            or prior_run.get("identity_manifest_sha256") != expected_identity_sha
            or prior_failure.get("status") != "failed"
            or prior_failure.get("identity_manifest_sha256") != expected_identity_sha
            or prior_failure.get("type") != "ValueError"
            or prior_failure.get("message") != "target range index is outside the dense map"
            or prior_run.get("models") != {}
            or prior_run.get("matched_initial_state_sha256") is not None
        ):
            raise FileExistsError("V2 retry evidence does not match this failed technical attempt")

    manifest: dict[str, Any] = {
        "experiment_id": "D2-A-R7-UV",
        "stage": "V2_TRAINING",
        "status": "running",
        "protocol_version": str(config["experiment"]["protocol_version"]),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "identity_manifest_sha256": expected_identity_sha,
        "cache_manifest_sha256": _sha256(CACHE_DIR / "cache_manifest.json"),
        "cache_path": str(CACHE_DIR),
        "cache_bytes": int(cache_manifest["cache_bytes"]),
        "cache_removed_after_checkpoint_verification": False,
        "attempt": 2 if prior_failure is not None else 1,
        "recovered_from_technical_failure": (
            "failed_attempt_01/training_failure.json" if prior_failure is not None else None
        ),
        "recovered_failure_message": prior_failure.get("message") if prior_failure is not None else None,
        "optimizer_updates_completed_before_retry": 0 if prior_failure is not None else None,
        "target_index_validation": target_index_audit,
        "cache_label_order_correction": cache_manifest.get("label_order_correction"),
        "device": device_report,
        "models": {},
        "matched_initial_state_sha256": None,
    }
    _write_json(V2_DIR / "training_run.json", manifest)
    init_digest: str | None = None
    for method in METHODS:
        checkpoint_manifest, digest = _train_model(method, config, identity, device_report, init_digest)
        if init_digest is None:
            init_digest = digest
            manifest["matched_initial_state_sha256"] = digest
        manifest["models"][method] = checkpoint_manifest
        _write_json(V2_DIR / "training_run.json", manifest)

    # The cache is deleted only after both best checkpoints, checkpoint manifests,
    # and validation logs have passed the registered identity/count checks.
    for method in METHODS:
        model_dir = V2_DIR / method.lower().replace("-", "_")
        checkpoint_manifest = _read_json(model_dir / "checkpoint_manifest.json")
        history_path = model_dir / "training_history.csv"
        if checkpoint_manifest.get("status") != "complete" or not history_path.is_file():
            raise RuntimeError(f"{method} checkpoint/log verification failed; retaining the cache")
        with history_path.open(encoding="utf-8", newline="") as handle:
            history_count = len(list(csv.DictReader(handle)))
        if history_count != int(config["training"]["updates"]) // int(config["training"]["validation_interval"]):
            raise RuntimeError(f"{method} training history count differs; retaining the cache")
        best = checkpoint_manifest["best_checkpoint"]
        if _sha256(model_dir / best["path"]) != best["sha256"]:
            raise RuntimeError(f"{method} best checkpoint SHA mismatch; retaining the cache")
    owner["state"] = "verified_for_cleanup"
    _write_json(CACHE_DIR / "owner.json", owner)
    if owner.get("owner") != "D2-A-R7-UV V2 paired feature cache":
        raise RuntimeError("refusing to remove a cache without the exact task ownership marker")
    shutil.rmtree(CACHE_DIR)
    manifest["status"] = "complete"
    manifest["cache_removed_after_checkpoint_verification"] = True
    manifest["cache_cleanup"] = "removed task-owned float32 frontend/target cache after both checkpoints and logs verified"
    _write_json(V2_DIR / "training_run.json", manifest)
    print("V2 matched training complete; verified feature cache removed.", flush=True)


def _preflight(config: dict[str, Any], identity: dict[str, Any]) -> None:
    report = _device_preflight()
    training = config["training"]
    if (
        int(training["paired_scenes_per_update"]) != BATCH_SIZE
        or int(training["effective_batch_cpi"]) != 2 * BATCH_SIZE
        or int(training["microbatch_pairs"]) != BATCH_SIZE
        or bool(training["mixed_precision"])
    ):
        raise RuntimeError("V1 V2 batch size or precision differs from the frozen runner implementation")
    _set_determinism(int(training["training_seed"]))
    fft_model = UFFTDense()
    _set_determinism(int(training["training_seed"]))
    v_model = VFeatureDense("V-FFT-Dense")
    parameter_count = trainable_parameter_count(v_model)
    if u_parameter_count(fft_model) != parameter_count:
        raise RuntimeError("V readout parameter count does not match the frozen U-FFTDense architecture")
    if not all(torch.equal(left, right) for left, right in zip(fft_model.state_dict().values(), v_model.state_dict().values(), strict=True)):
        raise RuntimeError("matched V-FFT-Dense initialization differs from U-FFTDense")
    torch.cuda.reset_peak_memory_stats(DEVICE)
    fft_model.to(device=DEVICE, dtype=torch.float32)
    zero_iq = torch.zeros((2, 3, 130, 32), dtype=torch.complex64, device=DEVICE)
    with torch.inference_mode():
        fft_values = fft_model(zero_iq).detach().cpu()
    torch.cuda.synchronize(DEVICE)
    fft_model.cpu()
    del fft_model, zero_iq
    torch.cuda.empty_cache()

    v_model.to(device=DEVICE, dtype=torch.float32)
    example = torch.zeros((2, 1, 130, 32), dtype=torch.float32, device=DEVICE)
    with torch.inference_mode():
        values = v_model(example).detach().cpu()
    torch.cuda.synchronize(DEVICE)
    if values.shape != (2, 130, 32) or not torch.isfinite(values).all() or not torch.equal(values, fft_values):
        raise RuntimeError("V-FFT-Dense CUDA readout shape/finite/parity preflight failed")
    v_model.cpu()
    del v_model, example
    peak_allocated = int(torch.cuda.max_memory_allocated(DEVICE))
    peak_reserved = int(torch.cuda.max_memory_reserved(DEVICE))
    torch.cuda.empty_cache()
    payload = {
        "status": "PASS",
        "device": report,
        "parameter_count": parameter_count,
        "output_shape": list(values.shape),
        "matched_initialization_to_U_FFTDense": True,
        "zero_input_cuda_forward_parity_with_U_FFTDense": True,
        "model_forward_device": str(DEVICE),
        "cuda_peak_allocated_bytes": peak_allocated,
        "cuda_peak_reserved_bytes": peak_reserved,
        "generator_invoked": False,
        "iq_generated": False,
    }
    V1_DIR.mkdir(parents=True, exist_ok=True)
    _write_json(V1_DIR / "cuda_preflight.json", payload)
    print("V2 CUDA/model preflight passed; no V data were generated.", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("preflight", "prepare", "train"), required=True)
    args = parser.parse_args(argv)
    try:
        config = _config()
        identity = _require_v1_frozen(config)
        if args.stage == "preflight":
            _preflight(config, identity)
        elif args.stage == "prepare":
            _prepare_cache(config, identity)
        else:
            _train(config, identity)
    except Exception as error:
        failure = {
            "experiment_id": "D2-A-R7-UV",
            "stage": f"V2_{args.stage.upper()}",
            "status": "failed",
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
            "identity_manifest_sha256": _sha256(IDENTITY_PATH) if IDENTITY_PATH.is_file() else None,
        }
        if args.stage == "prepare" and CACHE_DIR.is_dir():
            try:
                owner = _read_json(CACHE_DIR / "owner.json")
            except Exception:
                owner = {}
            if (
                owner.get("owner") == "D2-A-R7-UV V2 paired feature cache"
                and owner.get("identity_manifest_sha256") == failure["identity_manifest_sha256"]
            ):
                failure_path = CACHE_DIR / "failure.json"
            else:
                failure_path = V2_DIR / "preparation_failure.json"
        elif args.stage == "train":
            failure_path = V2_DIR / "training_failure.json"
            run_path = V2_DIR / "training_run.json"
            if run_path.is_file():
                try:
                    run = _read_json(run_path)
                except Exception:
                    run = {}
                if (
                    run.get("stage") == "V2_TRAINING"
                    and run.get("identity_manifest_sha256") == failure["identity_manifest_sha256"]
                    and run.get("status") == "running"
                ):
                    run["status"] = "failed"
                    run["failure"] = failure
                    _write_json(run_path, run)
        elif args.stage == "preflight":
            failure_path = V1_DIR / "cuda_preflight_failure.json"
        else:
            failure_path = V1_DIR / f"{args.stage}_failure.json"
        failure_path.parent.mkdir(parents=True, exist_ok=True)
        if failure_path.exists():
            failure_path = failure_path.with_name(
                f"{failure_path.stem}_{time.strftime('%Y%m%dT%H%M%S')}{failure_path.suffix}"
            )
        _write_json(failure_path, failure)
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
