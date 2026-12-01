"""CUDA-only large-patch detector and convergence training for D2-A-R9."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from radardistill.evaluation.d2a_r8 import all_cut_patches


def build_patch_deep_mlp() -> nn.Sequential:
    """Build the frozen 36→256→128→64→1 three-hidden-layer classifier."""
    return nn.Sequential(
        nn.Linear(36, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 1),
    )


def parameter_count(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters()))


def make_initial_state(seed: int) -> dict[str, torch.Tensor]:
    """Return one deterministic CPU initialization shared across learned arms."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        model = build_patch_deep_mlp()
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def require_cuda_device(device: str = "cuda:0") -> torch.device:
    """Require the registered CUDA device; never select a CPU fallback."""
    if str(device) != "cuda:0":
        raise ValueError("D2-A-R9 training and learned inference require cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("D2-A-R9 requires cuda:0, but PyTorch cannot initialize CUDA")
    try:
        torch.cuda.set_device(0)
        torch.empty(1, device="cuda:0")
        torch.cuda.synchronize(0)
    except Exception as exc:
        raise RuntimeError("D2-A-R9 requires an initialized cuda:0 device") from exc
    return torch.device("cuda:0")


def _validate_samples(samples: np.ndarray, labels: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(samples)
    target = np.asarray(labels).reshape(-1)
    if values.ndim != 2 or values.shape[1] != 36 or values.shape[0] != target.size or target.size == 0:
        raise ValueError(f"{name} samples must have shape (n,36) and match nonempty labels")
    if set(np.unique(target).tolist()) != {0, 1}:
        raise ValueError(f"{name} labels must contain both binary classes")
    if not np.issubdtype(values.dtype, np.floating):
        raise ValueError(f"{name} samples must have a floating-point dtype")
    for start in range(0, len(values), 65536):
        if np.any(~np.isfinite(values[start : start + 65536])):
            raise ValueError(f"{name} samples must be finite")
    if np.any(~np.isfinite(target)):
        raise ValueError(f"{name} labels must be finite")
    if np.any((target != 0) & (target != 1)):
        raise ValueError(f"{name} labels must be binary")
    if not values.flags.c_contiguous or not values.flags.writeable or values.dtype != np.float32:
        values = np.array(values, dtype=np.float32, order="C", copy=True)
    target = target.astype(np.float32, copy=False).reshape(-1, 1)
    return values, target


def _training_mean_scale(samples: np.ndarray, chunk_rows: int = 65536) -> tuple[np.ndarray, np.ndarray]:
    """Compute train-only mean/std with bounded temporary memory."""
    count = 0
    mean = np.zeros(samples.shape[1], dtype=np.float64)
    m2 = np.zeros(samples.shape[1], dtype=np.float64)
    for start in range(0, samples.shape[0], chunk_rows):
        chunk = samples[start : start + chunk_rows].astype(np.float64, copy=False)
        chunk_count = len(chunk)
        chunk_mean = chunk.mean(axis=0)
        centered = chunk - chunk_mean
        chunk_m2 = np.einsum("ij,ij->j", centered, centered, dtype=np.float64)
        if count == 0:
            mean = chunk_mean
            m2 = chunk_m2
            count = chunk_count
            continue
        delta = chunk_mean - mean
        total = count + chunk_count
        mean = mean + delta * (chunk_count / total)
        m2 = m2 + chunk_m2 + delta * delta * (count * chunk_count / total)
        count = total
    if count == 0:
        raise ValueError("training samples cannot be empty")
    scale = np.sqrt(np.maximum(m2 / count, 0.0))
    scale[scale < 1e-8] = 1.0
    return mean.astype(np.float32), scale.astype(np.float32)


def _standardize_in_place(samples: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> None:
    for start in range(0, samples.shape[0], 65536):
        block = samples[start : start + 65536]
        block -= mean
        block /= scale


def _cpu_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _validation_loss(
    model: nn.Module,
    samples: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    batch_size: int = 8192,
) -> float:
    model.eval()
    total = torch.zeros((), dtype=torch.float64, device=device)
    with torch.inference_mode():
        for start in range(0, len(samples), batch_size):
            stop = min(start + batch_size, len(samples))
            x = samples[start:stop].to(device, non_blocking=True)
            y = labels[start:stop].to(device, non_blocking=True)
            logits = model(x)
            total += F.binary_cross_entropy_with_logits(logits, y, reduction="sum").to(torch.float64)
    torch.cuda.synchronize(device)
    return float(total.item() / len(samples))


@dataclass
class FittedR9PatchMLP:
    """Train-only feature standardizer and CUDA detector with dense-map scoring."""

    model: nn.Module
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    history: dict[str, Any]

    @property
    def parameter_count(self) -> int:
        return parameter_count(self.model)

    def score_patches(self, patches: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        require_cuda_device("cuda:0")
        values = np.asarray(patches, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != 36 or values.shape[0] == 0:
            raise ValueError("patches must have shape (n,36) and be nonempty")
        if np.any(~np.isfinite(values)):
            raise ValueError("patches must be finite")
        standardized = (values - self.feature_mean) / self.feature_scale
        tensor = torch.from_numpy(np.ascontiguousarray(standardized))
        self.model.eval()
        outputs: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(tensor), int(batch_size)):
                logits = self.model(tensor[start : start + int(batch_size)].to("cuda:0"))
                outputs.append(torch.sigmoid(logits).squeeze(1).cpu().numpy())
        return np.concatenate(outputs).astype(np.float64, copy=False)

    def score_map(self, feature_maps: np.ndarray) -> np.ndarray:
        patches = all_cut_patches(feature_maps)
        scores = self.score_patches(patches)
        return scores.reshape(np.asarray(feature_maps).shape[1:])


def fit_patch_model(
    train_samples: np.ndarray,
    train_labels: np.ndarray,
    validation_samples: np.ndarray,
    validation_labels: np.ndarray,
    *,
    initial_state: dict[str, torch.Tensor] | None,
    seed: int,
    config: dict[str, Any],
    checkpoint_dir: str | Path,
) -> FittedR9PatchMLP:
    """Fit one learned arm on cuda:0 until the frozen validation plateau.

    The input feature matrices are normalized in place to keep the sixfold
    training dataset within the measured host-memory budget.
    """
    device = require_cuda_device(str(config.get("device", "cuda:0")))
    train_x, train_y = _validate_samples(train_samples, train_labels, "training")
    validation_x, validation_y = _validate_samples(
        validation_samples, validation_labels, "validation"
    )
    mean, scale = _training_mean_scale(train_x)
    _standardize_in_place(train_x, mean, scale)
    _standardize_in_place(validation_x, mean, scale)

    model = build_patch_deep_mlp().to(device)
    if parameter_count(model) != 50689:
        raise RuntimeError("R9 deep MLP parameter count differs from the frozen 50,689")
    if initial_state is None:
        initial_state = make_initial_state(seed)
    model.load_state_dict(initial_state)
    model.train()

    batch_size = int(config.get("batch_size", 1024))
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    learning_rate = float(config.get("learning_rate", 1e-3))
    weight_decay = float(config.get("weight_decay", 1e-4))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    convergence = config["convergence"]
    minimum_epochs = int(convergence["minimum_epochs"])
    maximum_epochs = int(convergence["maximum_epochs"])
    min_delta = float(convergence["validation_min_delta"])
    reduce_patience = int(convergence["lr_reduce_patience_epochs"])
    reduce_factor = float(convergence["lr_reduce_factor"])
    minimum_lr = float(convergence["minimum_learning_rate"])
    plateau_patience = int(convergence["plateau_patience_after_minimum_lr_epochs"])
    if (
        minimum_epochs <= 0
        or maximum_epochs < minimum_epochs
        or min_delta < 0
        or reduce_patience <= 0
        or not 0.0 < reduce_factor < 1.0
        or minimum_lr <= 0.0
        or plateau_patience <= 0
    ):
        raise ValueError("invalid R9 convergence configuration")

    train_x_tensor = torch.from_numpy(train_x)
    train_y_tensor = torch.from_numpy(train_y)
    validation_x_tensor = torch.from_numpy(validation_x)
    validation_y_tensor = torch.from_numpy(validation_y)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    checkpoint_root = Path(checkpoint_dir)
    latest_path = checkpoint_root / "latest.pt"
    best_path = checkpoint_root / "best.pt"

    history: dict[str, Any] = {
        "seed": int(seed),
        "device": str(device),
        "parameters": parameter_count(model),
        "training_examples_per_epoch": int(len(train_x)),
        "optimizer_updates_per_epoch": int(np.ceil(len(train_x) / batch_size)),
        "epochs": [],
    }
    start_epoch = 0
    best_validation_loss = float("inf")
    best_significant_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    lr_reductions = 0
    if latest_path.exists():
        saved = torch.load(latest_path, map_location="cpu", weights_only=False)
        if int(saved["seed"]) != int(seed) or int(saved["parameters"]) != parameter_count(model):
            raise ValueError("R9 checkpoint seed or architecture does not match this training run")
        if not np.allclose(saved["feature_mean"], mean, rtol=0.0, atol=1e-6) or not np.allclose(
            saved["feature_scale"], scale, rtol=0.0, atol=1e-6
        ):
            raise ValueError("R9 checkpoint scaler differs from the current training split")
        history = saved["history"]
        best_validation_loss = float(saved["best_validation_loss"])
        best_significant_loss = float(saved["best_significant_loss"])
        best_epoch = int(saved["best_epoch"])
        best_state = saved["best_state"]
        stale_epochs = int(saved["stale_epochs"])
        lr_reductions = int(saved["lr_reductions"])
        start_epoch = int(saved["epoch"])
        model.load_state_dict(saved["model_state"])
        if saved.get("status") == "complete":
            model.load_state_dict(best_state)
            model.eval()
            return FittedR9PatchMLP(model, mean, scale, history)
        optimizer.load_state_dict(saved["optimizer_state"])
        generator.set_state(saved["generator_state"])

    fit_seconds_before_resume = float(history.get("fit_seconds", 0.0))
    fit_started = time.perf_counter()
    converged = False
    stop_reason = "maximum_epochs_reached"
    for epoch in range(start_epoch + 1, maximum_epochs + 1):
        model.train()
        order = torch.randperm(len(train_x_tensor), generator=generator)
        loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            x = train_x_tensor.index_select(0, indices).to(device, non_blocking=True)
            y = train_y_tensor.index_select(0, indices).to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach().to(torch.float64) * len(indices)
        torch.cuda.synchronize(device)
        train_loss = float(loss_sum.item() / len(train_x_tensor))
        validation_loss = _validation_loss(
            model,
            validation_x_tensor,
            validation_y_tensor,
            device,
        )
        epoch_updates = int(np.ceil(len(train_x_tensor) / batch_size))
        cumulative_updates = int(
            history.get("optimizer_updates", 0) + epoch_updates
        )
        history["optimizer_updates"] = cumulative_updates
        history["epochs"].append(
            {
                "epoch": epoch,
                "training_loss": train_loss,
                "validation_loss": validation_loss,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "optimizer_updates_cumulative": cumulative_updates,
                "training_example_exposures": int(len(train_x_tensor) * epoch),
            }
        )
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_state = _cpu_state(model)
            _atomic_torch_save(
                {
                    "checkpoint_version": 1,
                    "status": "best",
                    "seed": int(seed),
                    "parameters": parameter_count(model),
                    "model_state": best_state,
                    "feature_mean": mean,
                    "feature_scale": scale,
                    "best_validation_loss": best_validation_loss,
                    "best_epoch": best_epoch,
                },
                best_path,
            )
        if validation_loss < best_significant_loss - min_delta:
            best_significant_loss = validation_loss
            stale_epochs = 0
        else:
            stale_epochs += 1

        current_lr = float(optimizer.param_groups[0]["lr"])
        if stale_epochs >= reduce_patience and current_lr > minimum_lr:
            new_lr = max(minimum_lr, current_lr * reduce_factor)
            for group in optimizer.param_groups:
                group["lr"] = new_lr
            lr_reductions += 1
            stale_epochs = 0
            current_lr = new_lr

        if (
            epoch >= minimum_epochs
            and current_lr <= minimum_lr
            and stale_epochs >= plateau_patience
        ):
            converged = True
            stop_reason = "validation_plateau"

        history["epochs_completed"] = epoch
        history["training_example_exposures"] = int(len(train_x_tensor) * epoch)
        history["best_validation_loss"] = float(best_validation_loss)
        history["best_epoch"] = int(best_epoch)
        history["learning_rate_reductions"] = int(lr_reductions)
        history["converged"] = bool(converged)
        history["stop_reason"] = stop_reason if converged or epoch == maximum_epochs else "training"
        history["fit_seconds"] = fit_seconds_before_resume + float(
            time.perf_counter() - fit_started
        )
        payload = {
            "checkpoint_version": 1,
            "status": "complete" if converged else ("limit_reached" if epoch == maximum_epochs else "running"),
            "seed": int(seed),
            "parameters": parameter_count(model),
            "epoch": epoch,
            "model_state": _cpu_state(model),
            "optimizer_state": optimizer.state_dict(),
            "generator_state": generator.get_state(),
            "history": history,
            "best_state": best_state,
            "best_validation_loss": float(best_validation_loss),
            "best_significant_loss": float(best_significant_loss),
            "best_epoch": int(best_epoch),
            "stale_epochs": int(stale_epochs),
            "lr_reductions": int(lr_reductions),
            "feature_mean": mean,
            "feature_scale": scale,
        }
        _atomic_torch_save(payload, latest_path)
        print(
            f"epoch {epoch}: train_bce={train_loss:.6f} val_bce={validation_loss:.6f} "
            f"lr={current_lr:.7g} updates={cumulative_updates}",
            flush=True,
        )
        if converged or epoch == maximum_epochs:
            break

    if best_state is None:
        raise RuntimeError("R9 training completed without a validation checkpoint")
    last_state = _cpu_state(model)
    model.load_state_dict(best_state)
    model.eval()
    history["converged"] = bool(converged)
    history["stop_reason"] = stop_reason
    history["best_validation_loss"] = float(best_validation_loss)
    history["best_epoch"] = int(best_epoch)
    history["epochs_completed"] = int(history["epochs"][-1]["epoch"])
    history["optimizer_updates"] = int(history.get("optimizer_updates", 0))
    history["training_example_exposures"] = int(
        len(train_x_tensor) * history["epochs_completed"]
    )
    history["learning_rate_reductions"] = int(lr_reductions)
    history["fit_seconds"] = float(history.get("fit_seconds", 0.0))
    final_payload = {
        "checkpoint_version": 1,
        "status": "complete" if converged else "limit_reached",
        "seed": int(seed),
        "parameters": parameter_count(model),
        "epoch": int(history["epochs_completed"]),
        "model_state": last_state,
        "optimizer_state": optimizer.state_dict(),
        "generator_state": generator.get_state(),
        "history": history,
        "best_state": best_state,
        "best_validation_loss": float(best_validation_loss),
        "best_significant_loss": float(best_significant_loss),
        "best_epoch": int(best_epoch),
        "stale_epochs": int(stale_epochs),
        "lr_reductions": int(lr_reductions),
        "feature_mean": mean,
        "feature_scale": scale,
    }
    _atomic_torch_save(final_payload, latest_path)
    _atomic_torch_save(final_payload, checkpoint_root / "last.pt")
    return FittedR9PatchMLP(model, mean, scale, history)
