"""Run the frozen U4 CUDA pilot for both R7-UV truth-only Dense students."""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from radardistill.evaluation.d2a_r7uv_u1 import target_cut_indices
from radardistill.students.d2a_r7uv import UFFTDense, URawDense, raw_iq_to_features
from radardistill.training.d2a_r7uv import generate_u1_pair_batch, truth_only_dense_loss
from radardistill.training.d2a_r7uv_u4 import (
    build_update_batch_order,
    cosine_learning_rate,
    decide_synchronized_extension,
    require_aisar_cuda0,
    verify_replayed_truth,
)

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments" / "D2-A-R7-UV"
OUTPUT = EXPERIMENT / "U4"
DEVICE = torch.device("cuda:0")
EXPECTED_GPU_NAME = "RTX 3050"
HISTORY_COLUMNS = (
    "update",
    "train_total_loss",
    "train_h0_background_loss",
    "train_h1_target_positive_loss",
    "train_h1_background_loss",
    "validation_total_loss",
    "validation_h0_background_loss",
    "validation_h1_target_positive_loss",
    "validation_h1_background_loss",
    "learning_rate",
    "paired_scene_exposures",
    "fixed_train_traversals",
    "cuda_allocated_bytes",
    "cuda_reserved_bytes",
    "cuda_peak_allocated_bytes",
    "elapsed_seconds",
)
LOSS_KEYS = ("total", "h0_background", "h1_target_positive", "h1_background")
MODEL_TYPES = (URawDense, UFFTDense)


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a YAML mapping in {path}")
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _csv_float(value: Any) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("nonfinite training or validation metric")
    return result


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_history(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
    temporary.replace(path)


def _append_history(path: Path, row: dict[str, Any]) -> None:
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()


def _cpu_tree(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return value


def _save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(_cpu_tree(payload), temporary)
    temporary.replace(path)


def _capture_smi() -> dict[str, Any]:
    command = [
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
        "--id=0",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "error": str(exc)}
    report: dict[str, Any] = {
        "available": result.returncode == 0,
        "return_code": int(result.returncode),
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
    }
    if result.returncode == 0:
        rows = list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
        if rows and len(rows[0]) >= 5:
            report["gpu_name"] = rows[0][0].strip()
            report["driver_version"] = rows[0][1].strip()
            report["memory_total_mib"] = rows[0][2].strip()
            report["memory_used_mib"] = rows[0][3].strip()
            report["gpu_utilization_percent"] = rows[0][4].strip()
    return report


def _collect_preflight() -> dict[str, Any]:
    report: dict[str, Any] = {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "formal_training_started": False,
        "expected_device": "AISAR RTX 3050 Laptop cuda:0",
        "preflight_protocol_version": "1.6",
    }
    errors: list[str] = []
    try:
        report["cuda"] = require_aisar_cuda0(expected_name_fragment=EXPECTED_GPU_NAME)
    except Exception as exc:  # preflight must save the blocked evidence, then fail closed
        errors.append(f"torch_cuda_preflight: {type(exc).__name__}: {exc}")
    report["nvidia_smi"] = _capture_smi()
    smi = report["nvidia_smi"]
    if not smi.get("available"):
        errors.append("nvidia_smi unavailable or unable to query cuda:0")
    elif EXPECTED_GPU_NAME.casefold() not in str(smi.get("gpu_name", "")).casefold():
        errors.append(f"nvidia-smi cuda:0 GPU mismatch: {smi.get('gpu_name')!r}")
    if errors:
        report["status"] = "BLOCKED"
        report["errors"] = errors
    else:
        report["status"] = "PASS"
    return report


def _replay_batch(source_config: dict[str, Any], config: dict[str, Any], plan: dict[str, Any]):
    batch = generate_u1_pair_batch(
        source_config,
        plan,
        velocity_interval_mps=tuple(float(value) for value in config["physics"]["target_velocity_mps"]),
        velocity_child_index=int(config["u1"]["target_velocity_seedsequence_child"]),
        discarded_clutter_scatterer_count=int(config["u1"]["discarded_clutter_scatterer_count"]),
    )
    verify_replayed_truth(batch, plan)
    return batch


def _target_indices(batch: Any, config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    pulse_count = int(config["physics"]["pulses"])
    range_count = int(config["physics"]["range_cells"])
    prf_hz = float(config["physics"]["prf_hz"])
    doppler_axis = np.fft.fftshift(np.fft.fftfreq(pulse_count, d=1.0 / prf_hz))
    target_range, target_doppler = target_cut_indices(
        batch.target_range_cell,
        batch.target_doppler_hz,
        np.arange(range_count, dtype=np.float64),
        doppler_axis,
        prf_hz=prf_hz,
    )
    return np.asarray(target_doppler, dtype=np.int64), np.asarray(target_range, dtype=np.int64)


def _combined_input(model_id: str, iq_h0: np.ndarray, iq_h1: np.ndarray, start: int, stop: int) -> torch.Tensor:
    combined = np.concatenate((iq_h0[start:stop], iq_h1[start:stop]), axis=0)
    tensor = torch.from_numpy(combined)
    if model_id == "U-RawDense":
        return raw_iq_to_features(tensor)
    if model_id == "U-FFTDense":
        return tensor
    raise ValueError(f"unknown frozen model ID: {model_id}")


def _is_cuda_oom(exc: RuntimeError) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return "cuda out of memory" in str(exc).casefold()


def _append_oom_event(path: Path, *, model_id: str, update: int, from_pairs: int, to_pairs: int, exc: RuntimeError) -> None:
    event = {
        "model_id": model_id,
        "update": update,
        "microbatch_pairs_before": from_pairs,
        "microbatch_pairs_after": to_pairs,
        "exception": str(exc).splitlines()[0][:500],
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")
        handle.flush()


def _train_update(
    model: torch.nn.Module,
    model_id: str,
    optimizer: torch.optim.Optimizer,
    batch: Any,
    target_doppler: np.ndarray,
    target_range: np.ndarray,
    *,
    update: int,
    microbatch_pairs: int,
    oom_order: tuple[int, ...],
    gradient_clip_norm: float,
    oom_log: Path,
) -> tuple[dict[str, float], int]:
    batch_size = len(batch.scene_ids)
    if batch_size != 32:
        raise RuntimeError("formal U4 training must use every registered 32-pair batch")
    next_microbatch = list(oom_order)
    optimizer.zero_grad(set_to_none=True)
    while True:
        accumulated = {key: 0.0 for key in LOSS_KEYS}
        input_cpu = model_input = logits = logits_h0 = logits_h1 = losses = None
        try:
            for start in range(0, batch_size, microbatch_pairs):
                stop = min(start + microbatch_pairs, batch_size)
                count = stop - start
                input_cpu = _combined_input(model_id, batch.iq_h0, batch.iq_h1, start, stop)
                model_input = input_cpu.to(DEVICE, non_blocking=False)
                logits = model(model_input)
                logits_h0, logits_h1 = logits[:count], logits[count:]
                target_doppler_t = torch.as_tensor(target_doppler[start:stop], dtype=torch.long, device=DEVICE)
                target_range_t = torch.as_tensor(target_range[start:stop], dtype=torch.long, device=DEVICE)
                losses = truth_only_dense_loss(logits_h0, logits_h1, target_doppler_t, target_range_t)
                if not torch.isfinite(losses["total"]).item():
                    raise RuntimeError(f"{model_id} produced a nonfinite U4 loss at update {update}")
                weight = count / batch_size
                (losses["total"] * weight).backward()
                for key in LOSS_KEYS:
                    accumulated[key] += float(losses[key].detach()) * weight
                del input_cpu, model_input, logits, logits_h0, logits_h1, losses
        except RuntimeError as exc:
            if not _is_cuda_oom(exc):
                optimizer.zero_grad(set_to_none=True)
                raise
            optimizer.zero_grad(set_to_none=True)
            del input_cpu, model_input, logits, logits_h0, logits_h1, losses
            torch.cuda.empty_cache()
            larger = microbatch_pairs
            smaller_values = [size for size in next_microbatch if size < larger]
            if not smaller_values:
                raise RuntimeError(
                    f"{model_id} CUDA OOM persisted at the minimum registered microbatch {microbatch_pairs}"
                ) from exc
            smaller = max(smaller_values)
            _append_oom_event(
                oom_log,
                model_id=model_id,
                update=update,
                from_pairs=microbatch_pairs,
                to_pairs=smaller,
                exc=exc,
            )
            microbatch_pairs = smaller
            continue
        break

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    gradients = [parameter.grad for parameter in parameters]
    if not gradients or any(gradient is None for gradient in gradients):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError(f"{model_id} has a missing gradient at U4 update {update}")
    if any(not torch.isfinite(gradient).all().item() for gradient in gradients):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError(f"{model_id} has a nonfinite gradient at U4 update {update}")
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, gradient_clip_norm, error_if_nonfinite=True)
    if not torch.isfinite(grad_norm).item() or float(grad_norm) <= 0:
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError(f"{model_id} has a zero or nonfinite gradient norm at U4 update {update}")
    optimizer.step()
    return accumulated, microbatch_pairs


def _evaluate_batch(
    model: torch.nn.Module,
    model_id: str,
    batch: Any,
    target_doppler: np.ndarray,
    target_range: np.ndarray,
    *,
    oom_order: tuple[int, ...],
) -> dict[str, float]:
    batch_size = len(batch.scene_ids)
    microbatch_pairs = min(16, batch_size)
    fallbacks = tuple(size for size in oom_order if size < microbatch_pairs)
    while True:
        accumulated = {key: 0.0 for key in LOSS_KEYS}
        input_cpu = model_input = logits = logits_h0 = logits_h1 = losses = None
        try:
            for start in range(0, batch_size, microbatch_pairs):
                stop = min(start + microbatch_pairs, batch_size)
                count = stop - start
                input_cpu = _combined_input(model_id, batch.iq_h0, batch.iq_h1, start, stop)
                model_input = input_cpu.to(DEVICE, non_blocking=False)
                logits = model(model_input)
                logits_h0, logits_h1 = logits[:count], logits[count:]
                target_doppler_t = torch.as_tensor(target_doppler[start:stop], dtype=torch.long, device=DEVICE)
                target_range_t = torch.as_tensor(target_range[start:stop], dtype=torch.long, device=DEVICE)
                losses = truth_only_dense_loss(logits_h0, logits_h1, target_doppler_t, target_range_t)
                for key in LOSS_KEYS:
                    accumulated[key] += float(losses[key]) * (count / batch_size)
                del input_cpu, model_input, logits, logits_h0, logits_h1, losses
        except RuntimeError as exc:
            if not _is_cuda_oom(exc):
                raise
            del input_cpu, model_input, logits, logits_h0, logits_h1, losses
            torch.cuda.empty_cache()
            smaller_values = [size for size in fallbacks if size < microbatch_pairs]
            if not smaller_values:
                raise RuntimeError(f"{model_id} validation CUDA OOM at minimum 4-pair microbatch") from exc
            microbatch_pairs = max(smaller_values)
            fallbacks = tuple(size for size in fallbacks if size < microbatch_pairs)
            continue
        return accumulated


def _evaluate_split(
    model: torch.nn.Module,
    model_id: str,
    plans: list[dict[str, Any]],
    source_config: dict[str, Any],
    config: dict[str, Any],
    *,
    oom_order: tuple[int, ...],
) -> dict[str, float]:
    totals = {key: 0.0 for key in LOSS_KEYS}
    scene_count = 0
    model.eval()
    with torch.inference_mode():
        for plan in plans:
            batch = _replay_batch(source_config, config, plan)
            target_doppler, target_range = _target_indices(batch, config)
            loss = _evaluate_batch(
                model,
                model_id,
                batch,
                target_doppler,
                target_range,
                oom_order=oom_order,
            )
            count = len(batch.scene_ids)
            for key in LOSS_KEYS:
                totals[key] += loss[key] * count
            scene_count += count
    model.train()
    if scene_count <= 0:
        raise RuntimeError("validation split is empty")
    return {key: value / scene_count for key, value in totals.items()}


def _history_rows(path: Path, maximum_update: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in _read_csv_rows(path):
        update = int(raw["update"])
        if update > maximum_update:
            continue
        row: dict[str, Any] = {"update": update}
        for key in HISTORY_COLUMNS:
            if key == "update":
                continue
            row[key] = _csv_float(raw[key])
        rows.append(row)
    return rows


def _checkpoint_payload(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    model_id: str,
    update: int,
    learning_rate: float,
    microbatch_pairs: int,
    best_validation_loss: float,
    elapsed_seconds: float,
    validation_metrics: dict[str, float] | None,
) -> dict[str, Any]:
    return {
        "model_id": model_id,
        "update": update,
        "learning_rate": learning_rate,
        "microbatch_pairs": microbatch_pairs,
        "best_validation_loss": best_validation_loss,
        "elapsed_seconds": elapsed_seconds,
        "validation_metrics": validation_metrics,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "torch_cpu_rng_state": torch.get_rng_state(),
        "cuda_rng_states": torch.cuda.get_rng_state_all(),
        "protocol_version": "1.6",
    }


def _restore_rng(payload: dict[str, Any]) -> None:
    if "torch_cpu_rng_state" in payload:
        torch.set_rng_state(payload["torch_cpu_rng_state"].cpu())
    if "cuda_rng_states" in payload:
        torch.cuda.set_rng_state_all([state.cpu() for state in payload["cuda_rng_states"]])


def _run_model(
    model_type: type[torch.nn.Module],
    *,
    target_updates: int,
    manifest: dict[str, Any],
    source_config: dict[str, Any],
    config: dict[str, Any],
    resume: bool,
) -> dict[str, Any]:
    model_id = str(model_type.model_id)
    model_dir = OUTPUT / model_id
    model_dir.mkdir(parents=True, exist_ok=True)
    initial_path = model_dir / "initial.pt"
    last_path = model_dir / "last.pt"
    best_path = model_dir / "best.pt"
    history_path = model_dir / "validation_history.csv"
    oom_log = model_dir / "oom_events.jsonl"
    if not resume and any(model_dir.iterdir()):
        raise FileExistsError(f"{model_dir} is nonempty; use --resume to continue its recoverable checkpoint")

    seed = int(config["training"]["torch_seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = model_type().to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"][0]),
        weight_decay=float(config["training"]["weight_decay"]),
        foreach=False,
    )
    start_update = 0
    microbatch_pairs = int(config["training"]["initial_microbatch_pairs"])
    elapsed_before = 0.0
    resumed_learning_rate = float(config["training"]["learning_rate"][0])
    previous_best_loss = float("inf")
    previous_best_metrics = None
    if resume:
        restore_path = last_path if last_path.exists() else initial_path
        if restore_path.exists():
            payload = torch.load(restore_path, map_location="cpu", weights_only=False)
            if payload.get("model_id") != model_id or payload.get("protocol_version") != "1.6":
                raise RuntimeError(f"checkpoint {restore_path} does not match model/protocol")
            model.load_state_dict(payload["model_state"])
            optimizer.load_state_dict(payload["optimizer_state"])
            _restore_rng(payload)
            start_update = int(payload["update"])
            microbatch_pairs = int(payload["microbatch_pairs"])
            resumed_learning_rate = float(payload.get("learning_rate", config["training"]["learning_rate"][0]))
            elapsed_before = float(payload.get("elapsed_seconds", 0.0))
            previous_best_loss = float(payload.get("best_validation_loss", float("inf")))
            previous_best_metrics = payload.get("validation_metrics")
        elif model_dir.exists() and any(model_dir.iterdir()):
            raise RuntimeError(f"{model_dir} has artifacts but no initial/last recoverable checkpoint")
        else:
            initial_payload = _checkpoint_payload(
                model,
                optimizer,
                model_id=model_id,
                update=0,
                learning_rate=float(config["training"]["learning_rate"][0]),
                microbatch_pairs=microbatch_pairs,
                best_validation_loss=previous_best_loss,
                elapsed_seconds=0.0,
                validation_metrics=None,
            )
            _save_checkpoint(initial_path, initial_payload)
            _save_checkpoint(last_path, initial_payload)
    else:
        initial_payload = _checkpoint_payload(
            model,
            optimizer,
            model_id=model_id,
            update=0,
            learning_rate=float(config["training"]["learning_rate"][0]),
            microbatch_pairs=microbatch_pairs,
            best_validation_loss=previous_best_loss,
            elapsed_seconds=0.0,
            validation_metrics=None,
        )
        _save_checkpoint(initial_path, initial_payload)
        _save_checkpoint(last_path, initial_payload)

    if best_path.exists():
        best_payload = torch.load(best_path, map_location="cpu", weights_only=False)
        previous_best_loss = min(previous_best_loss, float(best_payload["validation_metrics"]["total"]))
        previous_best_metrics = best_payload["validation_metrics"]

    if start_update >= target_updates:
        best_update = None
        if best_path.exists():
            best_payload = torch.load(best_path, map_location="cpu", weights_only=False)
            best_update = int(best_payload["update"])
        summary = {
            "model_id": model_id,
            "status": "budget_complete",
            "updates": start_update,
            "paired_scene_exposures": start_update * 32,
            "fixed_train_traversals": start_update / 1600.0,
            "learning_rate_at_stop": resumed_learning_rate,
            "best_validation_loss": previous_best_loss if math.isfinite(previous_best_loss) else None,
            "best_checkpoint_update": best_update,
            "microbatch_pairs_final": microbatch_pairs,
            "elapsed_seconds": elapsed_before,
            "formal_training": start_update > 0,
        }
        _write_json(model_dir / "summary.json", summary)
        del model, optimizer
        torch.cuda.empty_cache()
        return summary

    old_rows = _history_rows(history_path, start_update)
    _write_history(history_path, old_rows)
    train_plans = manifest["splits"]["train"]["batches"]
    validation_plans = manifest["splits"]["validation"]["batches"]
    if len(train_plans) != 1600 or any(int(plan["count"]) != 32 for plan in train_plans):
        raise RuntimeError("U4 requires the registered 1,600 full 32-pair training batches")
    update_order = build_update_batch_order(
        batch_count=len(train_plans),
        update_count=int(config["training"]["schedule_horizon_updates"]),
        seed=int(config["training"]["order_seed"]),
    )
    horizon = int(config["training"]["schedule_horizon_updates"])
    start_lr, end_lr = (float(value) for value in config["training"]["learning_rate"])
    checkpoint_interval = int(config["training"]["checkpoint_interval"])
    validation_interval = int(config["training"]["validation_interval"])
    fallback_order = tuple(int(value) for value in config["training"]["oom_microbatch_order"])
    clip_norm = float(config["training"]["gradient_clip_norm"])
    model.train()
    epoch_loss_sum = {key: 0.0 for key in LOSS_KEYS}
    epoch_loss_count = 0
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats(0)

    for update in range(start_update + 1, target_updates + 1):
        learning_rate = cosine_learning_rate(
            update,
            start_lr=start_lr,
            end_lr=end_lr,
            horizon_updates=horizon,
        )
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = learning_rate
        plan = train_plans[update_order[update - 1]]
        batch = _replay_batch(source_config, config, plan)
        target_doppler, target_range = _target_indices(batch, config)
        train_losses, microbatch_pairs = _train_update(
            model,
            model_id,
            optimizer,
            batch,
            target_doppler,
            target_range,
            update=update,
            microbatch_pairs=microbatch_pairs,
            oom_order=fallback_order,
            gradient_clip_norm=clip_norm,
            oom_log=oom_log,
        )
        for key in LOSS_KEYS:
            epoch_loss_sum[key] += train_losses[key]
        epoch_loss_count += 1

        if update % validation_interval == 0:
            validation = _evaluate_split(
                model,
                model_id,
                validation_plans,
                source_config,
                config,
                oom_order=fallback_order,
            )
            elapsed = elapsed_before + time.monotonic() - started
            allocated = int(torch.cuda.memory_allocated(0))
            reserved = int(torch.cuda.memory_reserved(0))
            peak_allocated = int(torch.cuda.max_memory_allocated(0))
            train_mean = {key: epoch_loss_sum[key] / epoch_loss_count for key in LOSS_KEYS}
            row: dict[str, Any] = {
                "update": update,
                "train_total_loss": _csv_float(train_mean["total"]),
                "train_h0_background_loss": _csv_float(train_mean["h0_background"]),
                "train_h1_target_positive_loss": _csv_float(train_mean["h1_target_positive"]),
                "train_h1_background_loss": _csv_float(train_mean["h1_background"]),
                "validation_total_loss": _csv_float(validation["total"]),
                "validation_h0_background_loss": _csv_float(validation["h0_background"]),
                "validation_h1_target_positive_loss": _csv_float(validation["h1_target_positive"]),
                "validation_h1_background_loss": _csv_float(validation["h1_background"]),
                "learning_rate": learning_rate,
                "paired_scene_exposures": update * 32,
                "fixed_train_traversals": update / 1600.0,
                "cuda_allocated_bytes": allocated,
                "cuda_reserved_bytes": reserved,
                "cuda_peak_allocated_bytes": peak_allocated,
                "elapsed_seconds": elapsed,
            }
            _append_history(history_path, row)
            if validation["total"] < previous_best_loss:
                previous_best_loss = validation["total"]
                previous_best_metrics = validation
                best_payload = _checkpoint_payload(
                    model,
                    optimizer,
                    model_id=model_id,
                    update=update,
                    learning_rate=learning_rate,
                    microbatch_pairs=microbatch_pairs,
                    best_validation_loss=previous_best_loss,
                    elapsed_seconds=elapsed,
                    validation_metrics=validation,
                )
                _save_checkpoint(best_path, best_payload)
            if epoch_loss_count != validation_interval:
                raise RuntimeError("U4 training-loss logging interval lost update alignment")
            print(
                f"{model_id} update={update}/{target_updates} train={train_mean['total']:.6f} "
                f"val={validation['total']:.6f} lr={learning_rate:.7g} "
                f"micro={microbatch_pairs} peak_cuda={peak_allocated / (1024**3):.2f}GiB "
                f"elapsed={elapsed / 3600:.2f}h",
                flush=True,
            )
            epoch_loss_sum = {key: 0.0 for key in LOSS_KEYS}
            epoch_loss_count = 0
            torch.cuda.reset_peak_memory_stats(0)

        if update % checkpoint_interval == 0 or update == target_updates:
            elapsed = elapsed_before + time.monotonic() - started
            last_payload = _checkpoint_payload(
                model,
                optimizer,
                model_id=model_id,
                update=update,
                learning_rate=learning_rate,
                microbatch_pairs=microbatch_pairs,
                best_validation_loss=previous_best_loss,
                elapsed_seconds=elapsed,
                validation_metrics=previous_best_metrics,
            )
            _save_checkpoint(last_path, last_payload)

    final_rows = _history_rows(history_path, target_updates)
    _write_history(history_path, final_rows)
    best_update = None
    if best_path.exists():
        best_update = int(torch.load(best_path, map_location="cpu", weights_only=False)["update"])
    elapsed_total = elapsed_before + time.monotonic() - started
    summary = {
        "model_id": model_id,
        "status": "budget_complete",
        "updates": target_updates,
        "paired_scene_exposures": target_updates * 32,
        "fixed_train_traversals": target_updates / 1600.0,
        "learning_rate_at_stop": cosine_learning_rate(
            target_updates,
            start_lr=start_lr,
            end_lr=end_lr,
            horizon_updates=horizon,
        ),
        "best_validation_loss": previous_best_loss if math.isfinite(previous_best_loss) else None,
        "best_checkpoint_update": best_update,
        "microbatch_pairs_final": microbatch_pairs,
        "elapsed_seconds": elapsed_total,
        "formal_training": True,
    }
    _write_json(model_dir / "summary.json", summary)
    del model, optimizer
    torch.cuda.empty_cache()
    return summary


def _validation_map(model_id: str, output_updates: int) -> dict[int, float]:
    path = OUTPUT / model_id / "validation_history.csv"
    rows = _history_rows(path, output_updates)
    return {int(row["update"]): float(row["validation_total_loss"]) for row in rows}


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--preflight-only", action="store_true", help="record GPU/driver/occupancy and stop")
    action.add_argument("--run", action="store_true", help="run both frozen U4 candidates on CUDA:0")
    parser.add_argument("--resume", action="store_true", help="resume each model from its last recoverable checkpoint")
    args = parser.parse_args()
    if args.resume and not args.run:
        parser.error("--resume requires --run")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    preflight = _collect_preflight()
    preflight_path = OUTPUT / "preflight.json"
    _write_json(preflight_path, preflight)
    if preflight["status"] != "PASS":
        print(json.dumps(preflight, indent=2, sort_keys=True), flush=True)
        return 2
    if args.preflight_only:
        print(json.dumps(preflight, indent=2, sort_keys=True), flush=True)
        return 0

    config = _load_yaml(EXPERIMENT / "master_config.yaml")
    if str(config["experiment"]["protocol_version"]) != "1.6":
        raise RuntimeError("U4 requires master protocol v1.5")
    training = config["training"]
    if int(training["schedule_horizon_updates"]) != int(training["updates_maximum"]):
        raise RuntimeError("U4 cosine horizon must equal the frozen maximum update budget")
    if int(training["torch_seed"]) != 2026112801 or int(training["order_seed"]) != 2026112802:
        raise RuntimeError("U4 frozen initialization/order seed pair changed")
    if training.get("batch_order_mode") != "per_traversal_permutation":
        raise RuntimeError("U4 requires the frozen per-traversal batch permutation mode")
    manifest = json.loads((EXPERIMENT / "U1" / "scene_manifest.json").read_text(encoding="utf-8"))
    source_config = _load_yaml(ROOT / config["physics"]["source_config"])
    environment = {
        **preflight,
        "formal_training_started": True,
        "protocol_version": "1.6",
        "precision": "FP32",
        "optimizer": "AdamW",
        "weight_decay": float(training["weight_decay"]),
        "gradient_clip_norm": float(training["gradient_clip_norm"]),
        "effective_batch_cpi": int(training["effective_batch"]),
        "paired_scenes_per_update": int(training["paired_scenes_per_update"]),
        "updates_initial": int(training["updates_initial"]),
        "updates_maximum": int(training["updates_maximum"]),
        "schedule_horizon_updates": int(training["schedule_horizon_updates"]),
        "validation_interval": int(training["validation_interval"]),
        "checkpoint_interval": int(training["checkpoint_interval"]),
        "iq_persisted": False,
    }
    _write_json(OUTPUT / "environment.json", environment)
    initial_updates = int(training["updates_initial"])
    maximum_updates = int(training["updates_maximum"])
    for model_type in MODEL_TYPES:
        _run_model(
            model_type,
            target_updates=initial_updates,
            manifest=manifest,
            source_config=source_config,
            config=config,
            resume=args.resume,
        )

    decision_path = OUTPUT / "extension_decision.json"
    if decision_path.exists():
        if not args.resume:
            raise FileExistsError(f"{decision_path} exists; use --resume to continue the registered route")
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
        if decision.get("protocol_version") != "1.6":
            raise RuntimeError("extension decision does not match frozen protocol v1.5")
    else:
        validation_by_model = {
            model_type.model_id: _validation_map(model_type.model_id, initial_updates)
            for model_type in MODEL_TYPES
        }
        rule = decide_synchronized_extension(
            validation_by_model,
            previous_updates=training["extension_previous_updates"],
            recent_updates=training["extension_recent_updates"],
            relative_improvement_threshold=float(training["extension_relative_median_improvement"]),
        )
        decision = {
            "protocol_version": "1.6",
            "decision_source": "truth_only_validation_only",
            "previous_updates": training["extension_previous_updates"],
            "recent_updates": training["extension_recent_updates"],
            "relative_improvement_threshold": float(training["extension_relative_median_improvement"]),
            **rule,
            "selected_update_budget": maximum_updates if rule["extend_both"] else initial_updates,
        }
        _write_json(decision_path, decision)
    if bool(decision["extend_both"]):
        for model_type in MODEL_TYPES:
            _run_model(
                model_type,
                target_updates=maximum_updates,
                manifest=manifest,
                source_config=source_config,
                config=config,
                resume=True,
            )
    final = {
        "protocol_version": "1.6",
        "status": "U4_TRAINING_COMPLETE",
        "extension_decision": decision,
        "models": {
            model_type.model_id: json.loads((OUTPUT / model_type.model_id / "summary.json").read_text(encoding="utf-8"))
            for model_type in MODEL_TYPES
        },
        "formal_training": True,
        "iq_persisted": False,
    }
    _write_json(OUTPUT / "training_summary.json", final)
    print(json.dumps(final, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
