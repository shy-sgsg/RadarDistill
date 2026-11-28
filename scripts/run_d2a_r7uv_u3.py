from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from radardistill.evaluation.d2a_r7uv_u1 import target_cut_indices
from radardistill.students.d2a_r7uv import (
    UFFTDense,
    URawDense,
    fft_power_features,
    raw_iq_to_features,
)
from radardistill.training.d2a_r7uv import generate_u1_pair_batch, truth_only_dense_loss

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments" / "D2-A-R7-UV"
OUTPUT = EXPERIMENT / "U3"


def _load_yaml(path: Path) -> dict[str, Any]:
    result = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"expected a YAML mapping in {path}")
    return result


def _evaluate(
    model: torch.nn.Module,
    x_h0: torch.Tensor,
    x_h1: torch.Tensor,
    target_doppler: torch.Tensor,
    target_range: torch.Tensor,
) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        logits_h0 = model(x_h0)
        logits_h1 = model(x_h1)
        losses = truth_only_dense_loss(logits_h0, logits_h1, target_doppler, target_range)
        rows = torch.arange(logits_h1.shape[0])
        target_h0 = logits_h0[rows, target_doppler, target_range]
        target_h1 = logits_h1[rows, target_doppler, target_range]
        background = logits_h1.clone()
        background[rows, target_doppler, target_range] = 0.0
        keep = torch.ones_like(background, dtype=torch.bool)
        keep[rows, target_doppler, target_range] = False
        h1_background_by_cpi = background[keep].reshape(logits_h1.shape[0], -1).mean(dim=1)
        finite = all(torch.isfinite(value).all().item() for value in (logits_h0, logits_h1, *losses.values()))
    return {
        "total_loss": float(losses["total"]),
        "h0_background_loss": float(losses["h0_background"]),
        "h1_positive_loss": float(losses["h1_target_positive"]),
        "h1_background_loss": float(losses["h1_background"]),
        "paired_h1_minus_h0_target_logit": float((target_h1 - target_h0).mean()),
        "h1_target_vs_background_margin": float((target_h1 - h1_background_by_cpi).mean()),
        "outputs_and_losses_finite": bool(finite),
    }


def _model_inputs(model_id: str, iq_h0: torch.Tensor, iq_h1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if model_id == "U-RawDense":
        return raw_iq_to_features(iq_h0), raw_iq_to_features(iq_h1)
    return iq_h0, iq_h1


def _overfit_one_model(
    model: torch.nn.Module,
    iq_h0: torch.Tensor,
    iq_h1: torch.Tensor,
    target_doppler: torch.Tensor,
    target_range: torch.Tensor,
    *,
    maximum_updates: int,
    microbatch_pairs: int,
    learning_rate: float,
    minimum_relative_loss_reduction: float,
) -> dict[str, Any]:
    x_h0, x_h1 = _model_inputs(model.model_id, iq_h0, iq_h1)
    initial = _evaluate(model, x_h0, x_h1, target_doppler, target_range)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0)
    batch_size = x_h0.shape[0]
    if batch_size != 16 or microbatch_pairs != 4:
        raise ValueError("U3 overfit sanity is frozen to 16 scenes and 4-pair micro-updates")
    history = [{"update": 0, **initial}]
    started = time.monotonic()
    model.train()
    for update in range(1, maximum_updates + 1):
        start = ((update - 1) * microbatch_pairs) % batch_size
        indices = (torch.arange(microbatch_pairs) + start) % batch_size
        optimizer.zero_grad(set_to_none=True)
        logits_h0 = model(x_h0[indices])
        logits_h1 = model(x_h1[indices])
        losses = truth_only_dense_loss(
            logits_h0,
            logits_h1,
            target_doppler[indices],
            target_range[indices],
        )
        if not torch.isfinite(losses["total"]).item():
            raise RuntimeError(f"{model.model_id} produced nonfinite loss at update {update}")
        losses["total"].backward()
        gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
        if not gradients or any(gradient is None for gradient in gradients):
            raise RuntimeError(f"{model.model_id} has a missing parameter gradient at update {update}")
        if any(not torch.isfinite(gradient).all().item() for gradient in gradients):
            raise RuntimeError(f"{model.model_id} produced a nonfinite gradient at update {update}")
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if float(gradient_norm) == 0.0:
            raise RuntimeError(f"{model.model_id} produced zero total gradient at update {update}")
        optimizer.step()
        if update % 50 == 0 or update == maximum_updates:
            snapshot = _evaluate(model, x_h0, x_h1, target_doppler, target_range)
            history.append({"update": update, **snapshot})
            print(f"  {model.model_id}: update {update}/{maximum_updates}, loss={snapshot['total_loss']:.6f}", flush=True)
    elapsed = time.monotonic() - started
    final = history[-1]
    reduction = 1.0 - final["total_loss"] / max(initial["total_loss"], 1e-12)
    passed = (
        reduction >= minimum_relative_loss_reduction
        and final["paired_h1_minus_h0_target_logit"] > 0.0
        and final["h1_target_vs_background_margin"] > initial["h1_target_vs_background_margin"]
        and initial["outputs_and_losses_finite"]
        and final["outputs_and_losses_finite"]
    )
    return {
        "model_id": model.model_id,
        "trainable_parameter_count": sum(int(parameter.numel()) for parameter in model.parameters() if parameter.requires_grad),
        "updates": maximum_updates,
        "microbatch_pairs": microbatch_pairs,
        "unique_base_scenes": batch_size,
        "paired_scene_exposures": maximum_updates * microbatch_pairs,
        "fixed_scene_traversals": maximum_updates * microbatch_pairs // batch_size,
        "elapsed_seconds": elapsed,
        "initial": initial,
        "final": final,
        "relative_loss_reduction": reduction,
        "passed": bool(passed),
        "history": history,
    }


def _raw_diagnostics(model: URawDense, iq: torch.Tensor) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        base = model(raw_iq_to_features(iq))
        phase = 0.73
        rotated = iq * torch.exp(torch.tensor(1j * phase, dtype=iq.dtype))
        phase_scores = model(raw_iq_to_features(rotated))
        pulse = torch.arange(iq.shape[2], dtype=torch.float32)
        shifted_iq = iq * torch.exp((2j * torch.pi * pulse / iq.shape[2])).to(iq.dtype).view(1, 1, -1, 1)
        shifted = model(raw_iq_to_features(shifted_iq))
        phase_delta = (phase_scores - base).abs()
        shift_error = (shifted - torch.roll(base, shifts=1, dims=1)).abs()
    return {
        "common_phase_mean_absolute_logit_change": float(phase_delta.mean()),
        "common_phase_max_absolute_logit_change": float(phase_delta.max()),
        "one_bin_frequency_shift_mean_absolute_error_vs_roll": float(shift_error.mean()),
        "one_bin_frequency_shift_max_absolute_error_vs_roll": float(shift_error.max()),
    }


def main() -> None:
    start = time.monotonic()
    config = _load_yaml(EXPERIMENT / "master_config.yaml")
    if str(config["experiment"]["protocol_version"]) != "1.4":
        raise RuntimeError("U3 execution requires master protocol v1.4")
    torch.set_num_threads(1)
    manifest = json.loads((EXPERIMENT / "U1" / "scene_manifest.json").read_text(encoding="utf-8"))
    first_batch = manifest["splits"]["train"]["batches"][0]
    count = int(config["u3"]["overfit_base_scenes"])
    registered_batch_count = int(first_batch["count"])
    if registered_batch_count != int(config["u3"]["registered_generation_batch_size"]):
        raise RuntimeError("U3 must replay the complete registered Train batch")
    selected_start, selected_stop = (int(value) for value in config["u3"]["selected_scene_indices"])
    if selected_start != 0 or selected_stop != count or count > registered_batch_count:
        raise RuntimeError("U3 selected scene indices differ from the frozen 16-scene subset")
    plan = {
        "batch_seed": int(first_batch["batch_seed"]),
        "count": registered_batch_count,
        "scene_ids": first_batch["scene_ids"],
        "snr_db": first_batch["snr_db"],
    }
    source_config = _load_yaml(ROOT / config["physics"]["source_config"])
    registered_batch = generate_u1_pair_batch(
        source_config,
        plan,
        velocity_interval_mps=tuple(float(value) for value in config["physics"]["target_velocity_mps"]),
        velocity_child_index=int(config["u1"]["target_velocity_seedsequence_child"]),
        discarded_clutter_scatterer_count=int(config["u1"]["discarded_clutter_scatterer_count"]),
    )
    stored_truth = first_batch["h1_truth_records"]
    for field, observed in (
        ("target_range_cell", registered_batch.target_range_cell),
        ("target_doppler_hz", registered_batch.target_doppler_hz),
        ("target_radial_velocity_mps", registered_batch.target_radial_velocity_mps),
    ):
        expected = np.asarray([record[field] for record in stored_truth], dtype=np.float64)
        if not np.allclose(observed, expected, rtol=0.0, atol=1e-12):
            raise RuntimeError(f"U3 replayed {field} differs from the committed U1 truth metadata")

    selected = slice(selected_start, selected_stop)
    iq_h0 = torch.from_numpy(registered_batch.iq_h0[selected].copy())
    iq_h1 = torch.from_numpy(registered_batch.iq_h1[selected].copy())
    pulse_count = int(config["physics"]["pulses"])
    range_count = int(config["physics"]["range_cells"])
    prf_hz = float(config["physics"]["prf_hz"])
    doppler_axis = np.fft.fftshift(np.fft.fftfreq(pulse_count, d=1.0 / prf_hz))
    target_range, target_doppler = target_cut_indices(
        registered_batch.target_range_cell[selected],
        registered_batch.target_doppler_hz[selected],
        np.arange(range_count, dtype=np.float64),
        doppler_axis,
        prf_hz=prf_hz,
    )
    target_range_t = torch.from_numpy(target_range)
    target_doppler_t = torch.from_numpy(target_doppler)

    environment = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": "cpu",
        "cuda_available_on_host": bool(torch.cuda.is_available()),
        "torch_cpu_threads": torch.get_num_threads(),
        "formal_training": False,
        "iq_persisted": False,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "environment.json").write_text(json.dumps(environment, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    models = (URawDense, UFFTDense)
    results = []
    raw_model = None
    for model_type in models:
        torch.manual_seed(int(config["u3"]["initialization_seed"]))
        model = model_type().cpu()
        result = _overfit_one_model(
            model,
            iq_h0,
            iq_h1,
            target_doppler_t,
            target_range_t,
            maximum_updates=int(config["u3"]["maximum_updates"]),
            microbatch_pairs=int(config["u3"]["microbatch_paired_scenes"]),
            learning_rate=float(config["u3"]["learning_rate"]),
            minimum_relative_loss_reduction=float(config["u3"]["minimum_relative_loss_reduction"]),
        )
        results.append(result)
        if model.model_id == "U-RawDense":
            raw_model = model
    if raw_model is None:
        raise RuntimeError("U3 RawDense diagnostics require the RawDense model")
    raw_diagnostics = _raw_diagnostics(raw_model, iq_h1[:4])
    passed = all(result["passed"] for result in results)
    report = {
        "experiment_id": "D2-A-R7-UV",
        "protocol_version": "1.4",
        "stage": "U3_engineering_gate",
        "status": "PASS" if passed else "FAIL",
        "fixed_scene_identity_replay_matches_u1_truth": True,
        "fixed_base_scene_count": count,
        "iq_persisted": False,
        "models": results,
        "raw_iq_diagnostics": raw_diagnostics,
        "limits": [
            "CPU micro-overfit is an engineering test only, not formal U4 training or performance evidence.",
            "Raw-IQ phase and frequency responses are diagnostic and have no pass threshold.",
            "No U4 training, H0 threshold calibration, H0 verification, H1 performance evaluation, or blind test was run.",
        ],
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    elapsed = time.monotonic() - start
    lines = [
        "# U3 Engineering Gate Results",
        "",
        f"**Protocol:** v1.4; **status:** {report['status']}.",
        f"**Run:** {count} fixed Train scenes; 200 AdamW updates per model; CPU microbatch {config['u3']['microbatch_paired_scenes']} pairs; IQ not persisted.",
        f"**Runtime:** {elapsed:.2f} seconds for manifest replay, both model checks, and reports.",
        "",
        "| Model | Parameters | Initial loss | Final loss | Loss reduction | H1−H0 target logit | Target-vs-background margin change | Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for result in results:
        lines.append(
            f"| {result['model_id']} | {result['trainable_parameter_count']:,} | "
            f"{result['initial']['total_loss']:.6f} | {result['final']['total_loss']:.6f} | "
            f"{result['relative_loss_reduction']:.1%} | "
            f"{result['final']['paired_h1_minus_h0_target_logit']:.6f} | "
            f"{result['final']['h1_target_vs_background_margin'] - result['initial']['h1_target_vs_background_margin']:.6f} | "
            f"{'PASS' if result['passed'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "The registered 32-scene train batch was regenerated in full and verified before selecting its first 16 scenes. The engineering gate requires at least a 25% full-16 loss reduction, a positive H1-minus-matched-H0 target logit, and an increase in the H1 target-vs-background margin. Physical-frequency mapping, phase behavior of the fixed FFT frontend, model gradients, and checkpoint round trips are checked by `tests/test_d2a_r7uv_u3.py` and the U1/U2 targeted suite.",
            "",
            "Raw-IQ common-phase and one-bin frequency-shift output changes are recorded in `metrics.json`; they have no pass threshold. This fixed-scene CPU run only establishes that the code can learn these 16 training scenes. It is not U4 training, held-out evaluation, evidence of generalization, or a research performance result.",
            "",
        ]
    )
    (OUTPUT / "analysis.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"U3 status: {report['status']}; outputs written in {elapsed:.2f}s", flush=True)
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
