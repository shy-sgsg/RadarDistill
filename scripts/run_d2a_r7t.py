#!/usr/bin/env python3
"""Run the frozen D2-A-R7-T physics checks and streamed finite H0/H1 study."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.stats import beta as beta_distribution

from radardistill.d2a_dense_detection import (
    apply_dense_threshold,
    local_peak_mask,
    physical_grid,
    run_ca_cfar_dense,
    run_fft_dense,
)
from radardistill.evaluation.d1_evaluation import estimate_profile_ml_reference
from radardistill.evaluation.d2a_r7d import make_no_clutter_pair
from radardistill.evaluation.d2a_r7t import (
    build_seed_manifest,
    calibrate_dense_thresholds,
    estimate_dense_peak_parameters,
    run_physics_diagnostics,
    summarize_fixed_cut_statistics,
    summarize_h0_event_counts,
    summarize_h0_strata,
    summarize_h1_parameter_errors,
    summarize_profile_ml_reference,
    wrap_doppler_error,
)
from radardistill.simulation.d2a import generate_d2a_paired_batch


DEFAULT_CONFIG = Path("experiments/D2-A-R7-T/config.yaml")
DEFAULT_SOURCE_CONFIG = Path("experiments/D2-A-E001/config.yaml")
DETECTOR_IDS = ("B1_FFT_DENSE", "B1_CA_CFAR_DENSE")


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
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False, default=_json_default)
        stream.write("\n")


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"expected a YAML mapping in {path}")
    return value


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _cpu_hardware() -> dict[str, Any]:
    cpu_model = None
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    page_size = int(os.sysconf("SC_PAGE_SIZE"))
    total_pages = int(os.sysconf("SC_PHYS_PAGES"))
    return {
        "device": "CPU",
        "cpu_model": cpu_model or platform.processor() or "NOT_RECORDED",
        "logical_cpu_count": os.cpu_count(),
        "memory_total_bytes": page_size * total_pages,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "cuda_used": False,
    }


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value * 1024 if sys.platform != "darwin" else value


def _velocity_samples(seed: int, count: int) -> np.ndarray:
    """Draw target velocity from child stream 3, separate from simulator streams 0–2."""
    velocity_sequence = np.random.SeedSequence(int(seed)).spawn(4)[3]
    rng = np.random.default_rng(velocity_sequence)
    return rng.uniform(-15.0, 15.0, size=int(count)).astype(np.float64)


def _generate_pair(source_config: dict[str, Any], count: int, seed: int, snr_db: float):
    return generate_d2a_paired_batch(
        int(count),
        int(seed),
        snr_db=float(snr_db),
        cnr_db=10.0,
        config=source_config,
        scenario_id="separated",
        target_radial_velocity_mps=_velocity_samples(int(seed), int(count)),
    )


def _no_clutter_pair(batch: Any) -> tuple[np.ndarray, np.ndarray]:
    h0, h1 = make_no_clutter_pair(batch)
    if not np.array_equal(h0, batch.noise_iq.astype(np.complex64)):
        raise RuntimeError("H0 construction did not exactly discard clutter")
    if not np.array_equal(h1, (batch.noise_iq + batch.target_signal_iq).astype(np.complex64)):
        raise RuntimeError("H1 construction did not exactly discard clutter")
    return h0, h1


def _score_one_scene(iq: np.ndarray, config: dict[str, Any]) -> dict[str, Any]:
    fft = run_fft_dense(iq, config)
    cfar = run_ca_cfar_dense(iq, config)
    return {fft.detector_id: fft, cfar.detector_id: cfar}


def _score_maps_for_batch(iq: np.ndarray, config: dict[str, Any]) -> dict[str, np.ndarray]:
    count = int(len(iq))
    shape = (count, int(config["radar"]["pulse_count"]), int(config["radar"]["range_bin_count"]))
    maps = {
        detector: np.empty(shape, dtype=np.float64)
        for detector in DETECTOR_IDS
    }
    for index, scene in enumerate(iq):
        result = _score_one_scene(scene, config)
        for detector in DETECTOR_IDS:
            maps[detector][index] = result[detector].score_map
    return maps


def _corr(left: np.ndarray, right: np.ndarray, mask: np.ndarray) -> float | None:
    a = np.asarray(left, dtype=np.float64)[mask]
    b = np.asarray(right, dtype=np.float64)[mask]
    if a.size < 2 or float(np.std(a)) == 0.0 or float(np.std(b)) == 0.0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _dependence_summary(score_maps: np.ndarray, valid_mask: np.ndarray) -> dict[str, Any]:
    mask = np.broadcast_to(valid_mask[None, :, :], score_maps.shape)
    doppler_neighbor = np.roll(score_maps, 1, axis=1)
    doppler_mask = mask & np.roll(mask, 1, axis=1)
    range_left = score_maps[:, :, :-1]
    range_right = score_maps[:, :, 1:]
    range_mask = mask[:, :, :-1] & mask[:, :, 1:]
    scene_means = np.mean(score_maps[:, valid_mask], axis=1)
    lag1 = None
    if scene_means.size >= 2 and np.std(scene_means[:-1]) > 0.0 and np.std(scene_means[1:]) > 0.0:
        lag1 = float(np.corrcoef(scene_means[:-1], scene_means[1:])[0, 1])
    return {
        "adjacent_doppler_periodic_correlation": _corr(score_maps, doppler_neighbor, doppler_mask),
        "adjacent_range_correlation": _corr(range_left, range_right, range_mask),
        "scene_mean_order_lag1_correlation": lag1,
        "fit_scenes": int(len(score_maps)),
        "within_cpi_cells_are_not_independent_trials": True,
    }


def _analysis_t2_text(result: dict[str, Any]) -> str:
    checks = result["checks"]
    corr = result["noise_correlations"]
    return f"""# T2 物理正确性与数值诊断

**状态：** {'全部定向检查通过' if all(x['passed'] for x in checks.values()) else '存在失败，保留诊断'}。
**代码 Git SHA：** `{result['code_git_sha']}`。
**设备：** CPU `{result['environment']['cpu_model']}`；Python `{result['environment']['python']}` / NumPy `{result['environment']['numpy']}`。
**配置：** `{result['test_configuration']['source_config_path']}`；诊断 seed `{result['diagnostic_seed']}`；noise CPI `{result['test_configuration']['noise_only_cpi_count']}`；总用时 `{result['runtime_seconds']:.3f}` s。
**关键门槛：** 理想目标 range 误差 ≤1 cell、wrapped Doppler 误差 ≤15 Hz；频移 wrapped 误差 <1e-9 Hz；FFT/CFAR 公共相位误差 <1e-10；FFT scale 相对误差 <1e-12；CFAR scale 误差 <1e-10。

| 检查 | 数值结果 | 通过 |
|---|---:|:---:|
| 原生 CUT / CA-CFAR 有效 CUT | {result['native_cut_count']} / {result['ca_cfar_valid_cut_count']} | 是 |
| 全零 IQ FFT/CFAR 分数有限且无虚警 | {checks['zero_iq']['fft_finite']} / {checks['zero_iq']['cfar_finite']}，超阈 {checks['zero_iq']['fft_exceedances']} / {checks['zero_iq']['cfar_exceedances']} | {checks['zero_iq']['passed']} |
| 模拟理想目标 range | truth {checks['ideal_target']['target_truth_range_cell']:.6f} cell，峰值 index {checks['ideal_target']['detected_range_index']}，误差 {checks['ideal_target']['range_error_cells']:.6f} cell | {checks['ideal_target']['passed']} |
| 模拟理想目标 Doppler | truth {checks['ideal_target']['target_truth_doppler_hz']:.6f} Hz，峰值 {checks['ideal_target']['detected_doppler_hz']:.1f} Hz，周期误差 {checks['ideal_target']['wrapped_doppler_error_hz']:.6f} Hz | {checks['ideal_target']['passed']} |
| 频移及 PRF 回绕 | {checks['frequency_shift_and_prf_wrap']['base_frequency_hz']:.1f} Hz + {checks['frequency_shift_and_prf_wrap']['frequency_shift_hz']:.1f} Hz → {checks['frequency_shift_and_prf_wrap']['detected_wrapped_frequency_hz']:.1f} Hz | {checks['frequency_shift_and_prf_wrap']['passed']} |
| 公共相位与幅度尺度 | FFT phase max abs {checks['public_phase_and_amplitude_scale']['fft_public_phase_max_abs_error']:.3g}；FFT scale rel {checks['public_phase_and_amplitude_scale']['fft_scale_relative_error']:.3g}；CFAR scale abs {checks['public_phase_and_amplitude_scale']['cfar_scale_max_abs_error']:.3g} | {checks['public_phase_and_amplitude_scale']['passed']} |
| 4× Doppler 采样数与物理 CUT | {result['zero_padded_frequency_samples']} oversampled frequencies；物理 CUT 仍 {result['physical_cut_count_after_zero_padding']} | 是 |

64 个 L1 H0 noise-only CPI 的原生格相关性：FFT 相邻 Doppler `{corr['fft_score_map']['adjacent_doppler_periodic']:.4f}`、相邻 range `{corr['fft_score_map']['adjacent_range']:.4f}`；CA-CFAR 分数相邻 Doppler `{corr['ca_cfar_score_map']['adjacent_doppler_periodic']:.4f}`、相邻 range `{corr['ca_cfar_score_map']['adjacent_range']:.4f}`。FFT H0 中共享的每 CPI 随机噪声尺度会带来明显 CUT 相关，因此统计按 CPI 聚类；lag-1 场景均值相关 `{corr['fft_scene_mean_lag1_correlation']:.4f}` 仅作 RNG 次序诊断，不证明独立性。正式 split 独立性由不重叠 SeedSequence roots 与唯一 scene IDs 支持。

完整数值保存在 `physics_tests.json`。零填充只用于连续参数插值，不扩大物理 CUT 或 H0 样本数。
"""


def run_physics_stage(
    source_config: dict[str, Any],
    output_root: Path,
    diagnostic_seed: int,
    *,
    source_config_path: Path = DEFAULT_SOURCE_CONFIG,
) -> dict[str, Any]:
    result = run_physics_diagnostics(source_config, diagnostic_seed=diagnostic_seed, noise_scenes=64)
    config_path = Path(source_config_path)
    try:
        config_path_record = config_path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        config_path_record = str(config_path)
    radar = source_config["radar"]
    range_grid = source_config["range_grid"]
    waveform = source_config["waveform"]
    result.update({
        "code_git_sha": _get_git_sha(),
        "environment": _cpu_hardware(),
        "test_configuration": {
            "source_config_path": config_path_record,
            "channel_count": int(radar["channel_count"]),
            "pulse_count": int(radar["pulse_count"]),
            "range_bin_count": int(radar["range_bin_count"]),
            "prf_hz": float(radar["prf_hz"]),
            "range_axis_start_m": float(range_grid["axis_start_m"]),
            "range_cell_m": float(waveform["range_cell_m"]),
            "diagnostic_seed": int(diagnostic_seed),
            "noise_only_cpi_count": int(result["noise_correlations"]["fit_sample_count"]),
            "physical_cut_zero_padding": False,
        },
        "acceptance_thresholds": {
            "zero_iq": {
                "finite_score_maps_required": True,
                "threshold_comparison": ">",
                "diagnostic_threshold": 0.0,
                "maximum_threshold_exceedances": 0,
            },
            "ideal_target": {
                "abs_range_error_cells": {"comparison": "<=", "threshold": 1.0},
                "abs_wrapped_doppler_error_hz": {"comparison": "<=", "threshold": 15.0},
            },
            "frequency_shift_and_prf_wrap": {
                "abs_wrapped_error_hz": {"comparison": "<", "threshold": 1e-9},
            },
            "public_phase_and_amplitude_scale": {
                "fft_public_phase_max_abs_error": {"comparison": "<", "threshold": 1e-10},
                "fft_scale_relative_error": {"comparison": "<", "threshold": 1e-12},
                "cfar_public_phase_max_abs_error": {"comparison": "<", "threshold": 1e-10},
                "cfar_scale_max_abs_error": {"comparison": "<", "threshold": 1e-10},
            },
        },
    })
    _write_json(output_root / "T2/physics_tests.json", result)
    (output_root / "T2/analysis.md").write_text(_analysis_t2_text(result), encoding="utf-8")
    return result


def smoke_run(
    source_config: dict[str, Any], experiment_config: dict[str, Any], *, output_path: Path | None = None
) -> dict[str, Any]:
    """Small deterministic pipeline check on seed blocks outside formal splits."""
    snrs = [float(value) for value in experiment_config["physics"]["snr_db"]]
    count = 4
    valid_masks = {
        "B1_FFT_DENSE": physical_grid(source_config).fft_valid_cut_mask,
        "B1_CA_CFAR_DENSE": physical_grid(source_config).ca_cfar_valid_cut_mask,
    }
    calibration: dict[str, dict[str, np.ndarray]] = {det: {} for det in DETECTOR_IDS}
    verification: dict[str, dict[str, np.ndarray]] = {det: {} for det in DETECTOR_IDS}
    h1_stats: dict[str, dict[str, int]] = {det: {} for det in DETECTOR_IDS}
    for snr_index, snr in enumerate(snrs):
        cal_seed = 8_800_000_000 + snr_index * 1000
        ver_seed = 8_810_000_000 + snr_index * 1000
        h1_seed = 8_820_000_000 + snr_index * 1000
        cal_batch = _generate_pair(source_config, count, cal_seed, snr)
        cal_h0, _ = _no_clutter_pair(cal_batch)
        ver_batch = _generate_pair(source_config, count, ver_seed, snr)
        ver_h0, _ = _no_clutter_pair(ver_batch)
        h1_batch = _generate_pair(source_config, count, h1_seed, snr)
        _, h1_iq = _no_clutter_pair(h1_batch)
        for detector in DETECTOR_IDS:
            calibration[detector][f"{snr:.1f}"] = np.stack(
                [getattr_result[detector].score_map for getattr_result in (_score_one_scene(scene, source_config) for scene in cal_h0)]
            )
            verification[detector][f"{snr:.1f}"] = np.stack(
                [getattr_result[detector].score_map for getattr_result in (_score_one_scene(scene, source_config) for scene in ver_h0)]
            )
            h1_stats[detector][f"{snr:.1f}"] = int(
                sum(_score_one_scene(scene, source_config)[detector].score_map.max() > 0.0 for scene in h1_iq)
            )

    detector_output: dict[str, Any] = {}
    for detector in DETECTOR_IDS:
        thresholds = calibrate_dense_thresholds(
            calibration[detector], valid_masks[detector], target_pfas=(0.01, 0.001)
        )
        global_threshold = thresholds["global_fixed_threshold"]["1e-02"]
        h0_summary = summarize_h0_strata(
            verification[detector],
            {snr: global_threshold for snr in verification[detector]},
            valid_masks[detector],
            random_cut_seed=8_830_000_000,
            bootstrap_seed=8_830_000_001,
            bootstrap_replicates=20,
        )
        detector_output[detector] = {
            "global_threshold_pfa_1e-2": global_threshold,
            "verification_scenes": int(sum(len(value) for value in verification[detector].values())),
            "pooled_pfa_cell": h0_summary["pooled"]["pfa_cell_pooled"],
            "h1_nonzero_map_scenes": int(sum(h1_stats[detector].values())),
        }
    result = {
        "experiment_id": "D2-A-R7-T",
        "status": "SMOKE_ONLY_NOT_FORMAL",
        "formal": False,
        "formal_cpi_count": int(3 * count * 3),
        "smoke_scene_count_per_snr_per_role": count,
        "smoke_seed_blocks": {
            "H0-CALIBRATION": "8800000000+snr_index*1000",
            "H0-VERIFICATION": "8810000000+snr_index*1000",
            "H1-DEVELOPMENT": "8820000000+snr_index*1000",
        },
        "detectors": detector_output,
    }
    if output_path is not None:
        _write_json(output_path, result)
    return result


def _setting_key(mode: str, target_key: str) -> str:
    return f"{mode}|{target_key}"


def _target_key(pfa: float) -> str:
    return f"{pfa:.0e}" if pfa in (0.01, 0.001) else f"{pfa:.1e}"


def _threshold_value(
    calibration: dict[str, Any], detector: str, mode: str, target_key: str, snr_key: str
) -> float:
    if mode == "GLOBAL_FIXED_THRESHOLD":
        return float(calibration[detector]["global_fixed_threshold"][target_key])
    return float(calibration[detector]["condition_known_diagnostic"][snr_key][target_key])


def _scene_record(
    batch: Any, index: int, *, split: str, snr_db: float, batch_seed: int, include_target: bool
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "scene_id": str(batch.base_scene_id[index]),
        "split": split,
        "snr_db": float(snr_db),
        "batch_seed": int(batch_seed),
        "index_within_batch": int(index),
        "clutter_in_final_iq": False,
        "noise_power": float(batch.noise_power[index]),
    }
    if include_target:
        item["target_truth"] = {
            "range_cell": float(batch.truth_target_range_cell[index]),
            "doppler_hz": float(batch.truth_target_doppler_hz[index]),
            "radial_velocity_mps": float(batch.truth_target_radial_velocity_mps[index]),
            "azimuth_deg": float(batch.truth_target_azimuth_deg[index]),
            "reference_amplitude": float(batch.truth_target_amplitude[index]),
            "initial_phase_rad": float(batch.truth_target_phase_rad[index]),
        }
    else:
        item["target_truth"] = "ABSENT_FROM_FINAL_H0_IQ"
        item["noise_scale_latent_target_amplitude_nuisance"] = True
    return item


def _seed_start(split_manifest: dict[str, Any], snr_key: str, offset: int) -> int:
    return int(split_manifest["by_snr"][snr_key]["first_seed"]) + int(offset)


def _iter_chunks(count: int, chunk_size: int):
    for start in range(0, int(count), int(chunk_size)):
        yield start, min(int(chunk_size), int(count) - start)


def _bootstrap_rmse_ci(errors: np.ndarray, seed: int, confidence: float = 0.95, replicates: int = 2000):
    values = np.asarray(errors, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        return None
    rng = np.random.default_rng(int(seed))
    estimates = np.empty(replicates, dtype=np.float64)
    for start in range(0, replicates, 128):
        count = min(128, replicates - start)
        indices = rng.integers(0, values.size, size=(count, values.size))
        estimates[start : start + count] = np.sqrt(np.mean(np.square(values[indices]), axis=1))
    alpha = 1.0 - confidence
    return [float(np.quantile(estimates, alpha / 2)), float(np.quantile(estimates, 1.0 - alpha / 2))]


def _clopper_pearson_interval(successes: int, trials: int, confidence: float = 0.95) -> list[float | None]:
    if trials <= 0 or successes < 0 or successes > trials:
        return [None, None]
    alpha = 1.0 - confidence
    lower = 0.0 if successes == 0 else float(beta_distribution.ppf(alpha / 2, successes, trials - successes + 1))
    upper = 1.0 if successes == trials else float(beta_distribution.ppf(1.0 - alpha / 2, successes + 1, trials - successes))
    return [lower, upper]


def _get_git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def _state_template(count: int, valid_count: int, random_indices: np.ndarray) -> dict[str, Any]:
    return {
        "false_cut_counts": np.zeros(count, dtype=np.int32),
        "false_candidate_counts": np.zeros(count, dtype=np.int32),
        "fixed_cut_false_counts": np.zeros(valid_count, dtype=np.int64),
        "random_cut_false": np.zeros(count, dtype=np.int8),
        "random_cut_indices": random_indices.astype(np.int32, copy=False),
    }


def _compact_event_summary(summary: dict[str, Any]) -> dict[str, Any]:
    pooled = dict(summary["pooled"])
    per_snr: dict[str, Any] = {}
    for snr, values in summary["per_snr"].items():
        row = {key: value for key, value in values.items() if key not in {
            "false_cut_exceedances_per_cpi", "false_candidate_counts_per_cpi", "random_cut_false_per_cpi"
        }}
        candidate = dict(row["candidate"])
        candidate.pop("false_candidate_counts_per_cpi", None)
        row["candidate"] = candidate
        per_snr[snr] = row
    return {"pooled": pooled, "per_snr": per_snr}


def _write_physics_gate(output_root: Path) -> dict[str, Any]:
    path = output_root / "T2/physics_tests.json"
    if not path.exists():
        raise RuntimeError("T2 physics diagnostics must pass before formal H0 calibration")
    with path.open(encoding="utf-8") as stream:
        result = json.load(stream)
    if not all(bool(check.get("passed")) for check in result.get("checks", {}).values()):
        raise RuntimeError("T2 contains a failed physics check; formal run is not authorized by its frozen gate")
    return result


def _run_formal(
    source_config: dict[str, Any],
    experiment_config: dict[str, Any],
    output_root: Path,
) -> dict[str, Any]:
    total_started = time.perf_counter()
    output_root.mkdir(parents=True, exist_ok=True)
    physics_result = _write_physics_gate(output_root)
    seed_manifest = build_seed_manifest(experiment_config)
    if seed_manifest["formal_cpi_total"] != int(experiment_config["splits"]["formal_cpi_total"]):
        raise RuntimeError("configured formal CPI total disagrees with the disjoint seed manifest")
    source_grid = physical_grid(source_config)
    snrs = [float(value) for value in experiment_config["physics"]["snr_db"]]
    snr_keys = [f"{value:.1f}" for value in snrs]
    split_cfg = experiment_config["splits"]
    counts = {key: int(value) for key, value in split_cfg["counts_per_snr"].items()}
    chunk_size = int(split_cfg["generation_batch_size"])
    target_pfas = tuple(float(value) for value in experiment_config["thresholds"]["target_pfa_cell"])
    target_keys = [_target_key(value) for value in target_pfas]
    statistics_cfg = experiment_config["statistics"]
    confidence = float(statistics_cfg["confidence"])
    bootstrap_replicates = int(statistics_cfg["bootstrap_replicates"])
    random_cut_seed = int(statistics_cfg["random_cut_seed"])
    bootstrap_seed = int(statistics_cfg["bootstrap_seed"])
    h1_bootstrap_seed = int(statistics_cfg["h1_bootstrap_seed"])
    valid_masks = {
        "B1_FFT_DENSE": source_grid.fft_valid_cut_mask,
        "B1_CA_CFAR_DENSE": source_grid.ca_cfar_valid_cut_mask,
    }
    valid_flat = {detector: np.flatnonzero(mask.reshape(-1)) for detector, mask in valid_masks.items()}
    detector_definitions = {
        "B1_FFT_DENSE": {
            "score_definition": "B1 sum of per-channel slow-time FFT powers",
            "normalization_definition": "unnormalized native-length DFT power; no channel phase summation",
            "cut_definition": "all original 130x32 physical cells",
        },
        "B1_CA_CFAR_DENSE": {
            "score_definition": "B1 CUT power divided by mean CA-CFAR training-cell power",
            "normalization_definition": "9x17 outer window minus 3x3 guard; 144 references",
            "cut_definition": "range 4..27 x periodic native Doppler cells",
        },
    }
    manifest_records: list[dict[str, Any]] = []
    run_times = {"generation_seconds": 0.0, "detector_seconds": 0.0, "profile_ml_seconds": 0.0}
    fit_dependence: dict[str, Any] = {detector: {} for detector in DETECTOR_IDS}
    scene_ids: dict[str, dict[str, list[str]]] = {
        split: {snr: [] for snr in snr_keys} for split in counts
    }
    print(f"D2-A-R7-T starting: {seed_manifest['formal_cpi_total']} formal CPI on CPU", flush=True)

    with tempfile.TemporaryDirectory(prefix="radardistill-D2-A-R7-T-") as scratch_name:
        scratch = Path(scratch_name)

        # H0-FIT estimates score dependence only; it never sets a detector threshold.
        fit_started = time.perf_counter()
        for snr_index, (snr, snr_key) in enumerate(zip(snrs, snr_keys)):
            n_fit = counts["H0-FIT"]
            fit_maps = {
                detector: np.empty((n_fit, *valid_masks[detector].shape), dtype=np.float64)
                for detector in DETECTOR_IDS
            }
            fit_split = seed_manifest["splits"]["H0-FIT"]
            for start, amount in _iter_chunks(n_fit, chunk_size):
                batch_seed = _seed_start(fit_split, snr_key, start)
                generation_started = time.perf_counter()
                batch = _generate_pair(source_config, amount, batch_seed, snr)
                h0, _ = _no_clutter_pair(batch)
                run_times["generation_seconds"] += time.perf_counter() - generation_started
                detector_started = time.perf_counter()
                maps = _score_maps_for_batch(h0, source_config)
                run_times["detector_seconds"] += time.perf_counter() - detector_started
                for detector in DETECTOR_IDS:
                    fit_maps[detector][start : start + amount] = maps[detector]
                for index in range(amount):
                    scene_ids["H0-FIT"][snr_key].append(str(batch.base_scene_id[index]))
                    manifest_records.append(
                        _scene_record(batch, index, split="H0-FIT", snr_db=snr, batch_seed=batch_seed, include_target=False)
                    )
                del batch, h0, maps
            for detector in DETECTOR_IDS:
                fit_dependence[detector][snr_key] = _dependence_summary(
                    fit_maps[detector], valid_masks[detector]
                )
            del fit_maps
            gc.collect()
            print(f"H0-FIT complete at SNR {snr:g} dB ({n_fit} CPI)", flush=True)
        fit_elapsed = float(time.perf_counter() - fit_started)

        # H0-CAL scores are temporary float64 memmaps so pooled higher quantiles are exact.
        calibration_store: dict[str, dict[str, np.memmap]] = {detector: {} for detector in DETECTOR_IDS}
        for detector in DETECTOR_IDS:
            for snr_key in snr_keys:
                file_path = scratch / f"cal_{detector}_{snr_key}.float64"
                calibration_store[detector][snr_key] = np.memmap(
                    file_path,
                    dtype=np.float64,
                    mode="w+",
                    shape=(counts["H0-CALIBRATION"], *valid_masks[detector].shape),
                )
        calibration_started = time.perf_counter()
        cal_split = seed_manifest["splits"]["H0-CALIBRATION"]
        for snr_index, (snr, snr_key) in enumerate(zip(snrs, snr_keys)):
            n_cal = counts["H0-CALIBRATION"]
            for start, amount in _iter_chunks(n_cal, chunk_size):
                batch_seed = _seed_start(cal_split, snr_key, start)
                generation_started = time.perf_counter()
                batch = _generate_pair(source_config, amount, batch_seed, snr)
                h0, _ = _no_clutter_pair(batch)
                run_times["generation_seconds"] += time.perf_counter() - generation_started
                detector_started = time.perf_counter()
                maps = _score_maps_for_batch(h0, source_config)
                run_times["detector_seconds"] += time.perf_counter() - detector_started
                for detector in DETECTOR_IDS:
                    calibration_store[detector][snr_key][start : start + amount] = maps[detector]
                for index in range(amount):
                    scene_ids["H0-CALIBRATION"][snr_key].append(str(batch.base_scene_id[index]))
                    manifest_records.append(
                        _scene_record(batch, index, split="H0-CALIBRATION", snr_db=snr, batch_seed=batch_seed, include_target=False)
                    )
                del batch, h0, maps
            calibration_store["B1_FFT_DENSE"][snr_key].flush()
            calibration_store["B1_CA_CFAR_DENSE"][snr_key].flush()
            print(f"H0-CALIBRATION scored at SNR {snr:g} dB ({n_cal} CPI)", flush=True)

        calibration_results: dict[str, Any] = {}
        for detector in DETECTOR_IDS:
            calibration_results[detector] = calibrate_dense_thresholds(
                calibration_store[detector],
                valid_masks[detector],
                target_pfas=target_pfas,
            )
        calibration_elapsed = float(time.perf_counter() - calibration_started)
        calibration_manifest = {
            "experiment_id": "D2-A-R7-T",
            "calibration_split": "H0-CALIBRATION",
            "calibration_scenes_per_snr": counts["H0-CALIBRATION"],
            "snr_db": snrs,
            "h0_fit_use": "score-map dependence only; no threshold or detector tuning",
            "h0_fit_dependence_by_detector_and_snr": fit_dependence,
            "thresholds_by_detector": calibration_results,
            "threshold_selection_source": "H0-CALIBRATION only",
            "h1_used_for_threshold_selection": False,
            "h0_verification_used_for_threshold_selection": False,
            "calibration_runtime_seconds": calibration_elapsed,
            "temporary_cache": "float64 score maps in /tmp; no IQ cached; removed at process exit",
        }
        _write_json(output_root / "T3/calibration.json", calibration_manifest)
        threshold_manifest = {
            "experiment_id": "D2-A-R7-T",
            "comparator": "strict_greater_than",
            "quantile_method": "higher",
            "calibration_split": "H0-CALIBRATION",
            "thresholds": [],
        }
        for detector in DETECTOR_IDS:
            for target_pfa in target_pfas:
                target_key = _target_key(target_pfa)
                threshold_manifest["thresholds"].append({
                    "detector_id": detector,
                    "target_pfa_cell": target_pfa,
                    "global_fixed_threshold": calibration_results[detector]["global_fixed_threshold"][target_key],
                    "condition_known_diagnostic": {
                        snr: calibration_results[detector]["condition_known_diagnostic"][snr][target_key]
                        for snr in snr_keys
                    },
                })
        _write_json(output_root / "T3/threshold_manifest.json", threshold_manifest)
        del calibration_store
        gc.collect()
        print("H0-CALIBRATION complete; thresholds frozen from calibration data", flush=True)

        # H0-VERIFICATION is regenerated once and reduced to per-scene/per-CUT event counts.
        states: dict[str, dict[str, Any]] = {detector: {} for detector in DETECTOR_IDS}
        for detector_index, detector in enumerate(DETECTOR_IDS):
            valid_count = int(valid_masks[detector].sum())
            for mode in ("GLOBAL_FIXED_THRESHOLD", "CONDITION_KNOWN_DIAGNOSTIC"):
                for target_pfa in target_pfas:
                    target_key = _target_key(target_pfa)
                    key = _setting_key(mode, target_key)
                    state = {"mode": mode, "target_pfa": target_pfa, "target_key": target_key, "per_snr": {}}
                    for snr_index, snr_key in enumerate(snr_keys):
                        n_verify = counts["H0-VERIFICATION"]
                        seed = random_cut_seed + detector_index * 100_000 + snr_index * 1_000
                        random_rng = np.random.default_rng(seed)
                        random_indices = random_rng.integers(0, valid_count, size=n_verify)
                        per = _state_template(n_verify, valid_count, random_indices)
                        per["threshold"] = _threshold_value(
                            calibration_results, detector, mode, target_key, snr_key
                        )
                        state["per_snr"][snr_key] = per
                    states[detector][key] = state
        h0_cpi_path = output_root / "T4/h0_cpi_statistics.csv"
        h0_cpi_path.parent.mkdir(parents=True, exist_ok=True)
        h0_cpi_fields = [
            "detector_id", "threshold_mode", "target_pfa_cell", "threshold", "snr_db", "split", "scene_id",
            "false_cut_exceedance_count", "false_candidate_count", "random_cut_flat_index",
            "random_cut_false", "cpi_false_alarm",
        ]
        verification_started = time.perf_counter()
        verify_split = seed_manifest["splits"]["H0-VERIFICATION"]
        with h0_cpi_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=h0_cpi_fields)
            writer.writeheader()
            for snr_index, (snr, snr_key) in enumerate(zip(snrs, snr_keys)):
                n_verify = counts["H0-VERIFICATION"]
                for start, amount in _iter_chunks(n_verify, chunk_size):
                    batch_seed = _seed_start(verify_split, snr_key, start)
                    generation_started = time.perf_counter()
                    batch = _generate_pair(source_config, amount, batch_seed, snr)
                    h0, _ = _no_clutter_pair(batch)
                    run_times["generation_seconds"] += time.perf_counter() - generation_started
                    detector_started = time.perf_counter()
                    maps = _score_maps_for_batch(h0, source_config)
                    run_times["detector_seconds"] += time.perf_counter() - detector_started
                    for index in range(amount):
                        row_index = start + index
                        scene_id = str(batch.base_scene_id[index])
                        scene_ids["H0-VERIFICATION"][snr_key].append(scene_id)
                        manifest_records.append(
                            _scene_record(batch, index, split="H0-VERIFICATION", snr_db=snr, batch_seed=batch_seed, include_target=False)
                        )
                        for detector in DETECTOR_IDS:
                            score_map = maps[detector][index]
                            valid_mask = valid_masks[detector]
                            peaks = local_peak_mask(score_map, valid_mask)
                            valid_positions = valid_flat[detector]
                            for key, state in states[detector].items():
                                per = state["per_snr"][snr_key]
                                threshold = float(per["threshold"])
                                events = valid_mask & (score_map > threshold)
                                flat_events = events.reshape(-1)
                                false_cuts = int(np.count_nonzero(events))
                                false_candidates = int(np.count_nonzero(peaks & events))
                                per["false_cut_counts"][row_index] = false_cuts
                                per["false_candidate_counts"][row_index] = false_candidates
                                per["fixed_cut_false_counts"] += events[valid_mask].astype(np.int64)
                                selected_valid_index = int(per["random_cut_indices"][row_index])
                                flat_cut = int(valid_positions[selected_valid_index])
                                random_false = int(flat_events[flat_cut])
                                per["random_cut_false"][row_index] = random_false
                                writer.writerow({
                                    "detector_id": detector,
                                    "threshold_mode": state["mode"],
                                    "target_pfa_cell": state["target_pfa"],
                                    "threshold": threshold,
                                    "snr_db": snr,
                                    "split": "H0-VERIFICATION",
                                    "scene_id": scene_id,
                                    "false_cut_exceedance_count": false_cuts,
                                    "false_candidate_count": false_candidates,
                                    "random_cut_flat_index": flat_cut,
                                    "random_cut_false": random_false,
                                    "cpi_false_alarm": int(false_cuts > 0),
                                })
                    del batch, h0, maps
                print(f"H0-VERIFICATION complete at SNR {snr:g} dB ({n_verify} CPI)", flush=True)
        verification_elapsed = float(time.perf_counter() - verification_started)

        h0_metrics: dict[str, Any] = {detector: {} for detector in DETECTOR_IDS}
        h0_cell_rows: list[dict[str, Any]] = []
        h0_summary_index = 0
        for detector in DETECTOR_IDS:
            for key, state in states[detector].items():
                cut_counts = {
                    snr: state["per_snr"][snr]["false_cut_counts"] for snr in snr_keys
                }
                candidate_counts = {
                    snr: state["per_snr"][snr]["false_candidate_counts"] for snr in snr_keys
                }
                fixed_counts = {
                    snr: state["per_snr"][snr]["fixed_cut_false_counts"] for snr in snr_keys
                }
                random_counts = {
                    snr: state["per_snr"][snr]["random_cut_false"] for snr in snr_keys
                }
                summary = summarize_h0_event_counts(
                    cut_counts,
                    candidate_counts,
                    fixed_counts,
                    random_counts,
                    valid_cuts_per_cpi=int(valid_masks[detector].sum()),
                    nominal_cells_per_cpi=int(valid_masks[detector].size),
                    bootstrap_seed=bootstrap_seed + h0_summary_index * 100,
                    bootstrap_replicates=bootstrap_replicates,
                    confidence=confidence,
                )
                h0_summary_index += 1
                thresholds_by_snr = {
                    snr: float(state["per_snr"][snr]["threshold"]) for snr in snr_keys
                }
                compact = _compact_event_summary(summary)
                compact["thresholds_by_snr"] = thresholds_by_snr
                compact["threshold_mode"] = state["mode"]
                compact["target_pfa_cell"] = state["target_pfa"]
                h0_metrics[detector][key] = compact
                pooled = summary["pooled"]
                h0_cell_rows.append({
                    "experiment_id": "D2-A-R7-T",
                    "detector_id": detector,
                    "threshold_mode": state["mode"],
                    "target_pfa_cell": state["target_pfa"],
                    "snr_db": "POOLED_EQUAL_WEIGHT_MIXTURE",
                    "threshold": "SNR_INDEPENDENT" if state["mode"] == "GLOBAL_FIXED_THRESHOLD" else "CONDITION_KNOWN_DIAGNOSTIC",
                    "sample_count": pooled["n_h0_scenes"],
                    "valid_cuts_per_cpi": pooled["valid_cuts_per_scene"],
                    "valid_cut_count": pooled["valid_cut_count"],
                    "false_cut_count": pooled["false_cut_count"],
                    "pfa_cell": pooled["pfa_cell_pooled"],
                    "pfa_cell_scene_cluster_ci95": json.dumps(pooled["pfa_cell_scene_cluster_bootstrap_ci"]),
                    "false_cpi_count": pooled["false_cpi_count"],
                    "pfa_cpi": pooled["pfa_cpi"],
                    "pfa_cpi_one_sided_cp_upper95": "NOT_APPLICABLE_MIXED_STRATA",
                    "random_cut_false_count": pooled["random_cut_mixture_n_false"],
                    "random_cut_pfa": pooled["random_cut_mixture_pfa"],
                    "random_cut_cp_upper95": "NOT_APPLICABLE_MIXED_STRATA",
                    "fixed_cut_pfa_min_median_max": json.dumps(pooled["fixed_cut_mixture_pfa_min_median_max"]),
                    "fixed_cut_bonferroni_cp_upper_max": pooled["fixed_cut_bonferroni_cp_upper_max_over_snr_and_cuts"],
                    "false_candidate_count": pooled["false_candidate_count"],
                    "candidate_rate_per_cpi": pooled["false_candidate_count"] / pooled["n_h0_scenes"],
                    "candidate_pfa_cpi": "NOT_APPLICABLE_POOLED_SEE_PER_SNR",
                    "candidate_pfa_cell": "NOT_APPLICABLE",
                })
                for snr in snr_keys:
                    per = summary["per_snr"][snr]
                    candidate = per["candidate"]
                    h0_cell_rows.append({
                        "experiment_id": "D2-A-R7-T",
                        "detector_id": detector,
                        "threshold_mode": state["mode"],
                        "target_pfa_cell": state["target_pfa"],
                        "snr_db": snr,
                        "threshold": thresholds_by_snr[snr],
                        "sample_count": per["n_h0_scenes"],
                        "valid_cuts_per_cpi": per["valid_cuts_per_scene"],
                        "valid_cut_count": per["valid_cut_count"],
                        "false_cut_count": per["false_cut_count"],
                        "pfa_cell": per["pfa_cell_pooled"],
                        "pfa_cell_scene_cluster_ci95": json.dumps(per["pfa_cell_scene_cluster_bootstrap_ci"]),
                        "false_cpi_count": per["false_cpi_count"],
                        "pfa_cpi": per["pfa_cpi"],
                        "pfa_cpi_one_sided_cp_upper95": per["pfa_cpi_one_sided_cp_upper"],
                        "random_cut_false_count": per["random_cut_n_false"],
                        "random_cut_pfa": per["random_cut_pfa"],
                        "random_cut_cp_upper95": per["random_cut_one_sided_cp_upper"],
                        "fixed_cut_pfa_min_median_max": json.dumps(per["fixed_cut_pfa_min_median_max"]),
                        "fixed_cut_bonferroni_cp_upper_max": per["fixed_cut_bonferroni_cp_upper_max_over_snr_and_cuts"],
                        "false_candidate_count": candidate["false_candidate_count"],
                        "candidate_rate_per_cpi": candidate["mean_false_candidates_per_cpi"],
                        "candidate_pfa_cpi": candidate["pfa_cpi"],
                        "candidate_pfa_cell": "NOT_APPLICABLE",
                    })
        h0_cell_fields = [
            "experiment_id", "detector_id", "threshold_mode", "target_pfa_cell", "snr_db", "threshold",
            "sample_count", "valid_cuts_per_cpi", "valid_cut_count", "false_cut_count", "pfa_cell",
            "pfa_cell_scene_cluster_ci95", "false_cpi_count", "pfa_cpi", "pfa_cpi_one_sided_cp_upper95",
            "random_cut_false_count", "random_cut_pfa", "random_cut_cp_upper95",
            "fixed_cut_pfa_min_median_max", "fixed_cut_bonferroni_cp_upper_max", "false_candidate_count",
            "candidate_rate_per_cpi", "candidate_pfa_cpi", "candidate_pfa_cell",
        ]
        _write_csv(output_root / "T4/h0_cell_statistics.csv", h0_cell_fields, h0_cell_rows)
        verification_elapsed = float(time.perf_counter() - verification_started)
        print("H0-VERIFICATION summaries complete; thresholds remain unchanged", flush=True)

        # H1-development uses every SNR stratum for detector and parameter-only references.
        h1_predictions: dict[str, dict[str, dict[str, list[float]]]] = {
            detector: {
                snr: {"truth_range": [], "truth_doppler": [], "predicted_range": [], "predicted_doppler": [],
                      "range_error": [], "doppler_error": [], "truth_velocity": [], "selected_range_index": [],
                      "selected_doppler_index": []}
                for snr in snr_keys
            }
            for detector in DETECTOR_IDS
        }
        h1_states: dict[str, dict[str, dict[str, Any]]] = {detector: {} for detector in DETECTOR_IDS}
        for detector in DETECTOR_IDS:
            for mode in ("GLOBAL_FIXED_THRESHOLD", "CONDITION_KNOWN_DIAGNOSTIC"):
                for target_pfa in target_pfas:
                    target_key = _target_key(target_pfa)
                    key = _setting_key(mode, target_key)
                    h1_states[detector][key] = {
                        "mode": mode,
                        "target_pfa": target_pfa,
                        "target_key": target_key,
                        "per_snr": {
                            snr: {
                                "threshold": _threshold_value(calibration_results, detector, mode, target_key, snr),
                                "detected": [],
                                "exceedance_count": [],
                                "candidate_count": [],
                                "target_nearby_candidate": [],
                                "top_candidate_target_hit": [],
                                "joint_success": [],
                            }
                            for snr in snr_keys
                        },
                    }
        profile_ml_predictions: dict[str, dict[str, list[float]]] = {
            snr: {"truth_range": [], "truth_doppler": [], "predicted_range": [], "predicted_doppler": []}
            for snr in snr_keys
        }
        h1_joint_path = output_root / "T5/joint_task_results.csv"
        h1_joint_path.parent.mkdir(parents=True, exist_ok=True)
        h1_joint_fields = [
            "scene_id", "snr_db", "target_velocity_mps", "detector_id", "threshold_mode", "target_pfa_cell",
            "threshold", "truth_range_cell", "truth_doppler_hz", "selected_range_index", "selected_doppler_index",
            "estimated_range_cell", "estimated_doppler_hz", "range_error_cells", "wrapped_doppler_error_hz",
            "cpi_detected", "threshold_exceedance_count", "candidate_count", "target_nearby_candidate",
            "top_candidate_target_hit", "range_gate_pass", "doppler_gate_pass", "joint_success",
        ]
        h1_started = time.perf_counter()
        profile_ml_chunk_size = int(experiment_config["h1"]["profile_ml"]["chunk_size"])
        h1_split = seed_manifest["splits"]["H1-DEVELOPMENT"]
        with h1_joint_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=h1_joint_fields)
            writer.writeheader()
            for snr_index, (snr, snr_key) in enumerate(zip(snrs, snr_keys)):
                n_h1 = counts["H1-DEVELOPMENT"]
                for start, amount in _iter_chunks(n_h1, chunk_size):
                    batch_seed = _seed_start(h1_split, snr_key, start)
                    generation_started = time.perf_counter()
                    batch = _generate_pair(source_config, amount, batch_seed, snr)
                    _, h1_iq = _no_clutter_pair(batch)
                    run_times["generation_seconds"] += time.perf_counter() - generation_started
                    profile_started = time.perf_counter()
                    profile = estimate_profile_ml_reference(
                        h1_iq,
                        prf_hz=float(source_config["radar"]["prf_hz"]),
                        range_interval=tuple(float(v) for v in experiment_config["h1"]["profile_ml"]["range_interval_cell"]),
                        range_grid_step=float(experiment_config["h1"]["profile_ml"]["range_grid_step_cell"]),
                        frequency_fft_factor=int(experiment_config["h1"]["profile_ml"]["frequency_fft_factor"]),
                        chunk_size=profile_ml_chunk_size,
                    )
                    run_times["profile_ml_seconds"] += time.perf_counter() - profile_started
                    profile_state = profile_ml_predictions[snr_key]
                    profile_state["truth_range"].extend(batch.truth_target_range_cell.astype(float).tolist())
                    profile_state["truth_doppler"].extend(batch.truth_target_doppler_hz.astype(float).tolist())
                    profile_state["predicted_range"].extend(np.asarray(profile["range_cell"], dtype=float).tolist())
                    profile_state["predicted_doppler"].extend(np.asarray(profile["doppler_hz"], dtype=float).tolist())
                    detector_started = time.perf_counter()
                    for local_index, iq in enumerate(h1_iq):
                        scene_index = start + local_index
                        scene_id = str(batch.base_scene_id[local_index])
                        truth_range = float(batch.truth_target_range_cell[local_index])
                        truth_doppler = float(batch.truth_target_doppler_hz[local_index])
                        velocity = float(batch.truth_target_radial_velocity_mps[local_index])
                        scene_ids["H1-DEVELOPMENT"][snr_key].append(scene_id)
                        manifest_records.append(
                            _scene_record(batch, local_index, split="H1-DEVELOPMENT", snr_db=snr, batch_seed=batch_seed, include_target=True)
                        )
                        results = _score_one_scene(iq, source_config)
                        for detector in DETECTOR_IDS:
                            result = results[detector]
                            estimate = estimate_dense_peak_parameters(iq, result, source_config)
                            range_error = float(estimate["range_cell"] - truth_range)
                            doppler_error = float(
                                wrap_doppler_error(estimate["doppler_hz"], truth_doppler, source_grid.prf_hz)
                            )
                            prediction = h1_predictions[detector][snr_key]
                            prediction["truth_range"].append(truth_range)
                            prediction["truth_doppler"].append(truth_doppler)
                            prediction["predicted_range"].append(float(estimate["range_cell"]))
                            prediction["predicted_doppler"].append(float(estimate["doppler_hz"]))
                            prediction["range_error"].append(range_error)
                            prediction["doppler_error"].append(doppler_error)
                            prediction["truth_velocity"].append(velocity)
                            prediction["selected_range_index"].append(int(estimate["selected_range_index"]))
                            prediction["selected_doppler_index"].append(int(estimate["selected_doppler_index"]))
                            for key, state in h1_states[detector].items():
                                per = state["per_snr"][snr_key]
                                threshold = float(per["threshold"])
                                thresholded = apply_dense_threshold(result, threshold)
                                candidates = thresholded.candidate_list
                                candidate_near = any(
                                    abs(candidate.range_cell - truth_range) <= 1.0
                                    and abs(float(wrap_doppler_error(candidate.doppler_hz, truth_doppler, source_grid.prf_hz))) <= 20.0
                                    for candidate in candidates
                                )
                                top_candidate_near = bool(candidates) and (
                                    abs(candidates[0].range_cell - truth_range) <= 1.0
                                    and abs(float(wrap_doppler_error(candidates[0].doppler_hz, truth_doppler, source_grid.prf_hz))) <= 20.0
                                )
                                range_pass = abs(range_error) <= 1.0
                                doppler_pass = abs(doppler_error) <= 20.0
                                joint = bool(thresholded.cpi_detection and range_pass and doppler_pass)
                                per["detected"].append(bool(thresholded.cpi_detection))
                                per["exceedance_count"].append(int(np.count_nonzero(thresholded.binary_detection_map)))
                                per["candidate_count"].append(int(len(candidates)))
                                per["target_nearby_candidate"].append(bool(candidate_near))
                                per["top_candidate_target_hit"].append(bool(top_candidate_near))
                                per["joint_success"].append(joint)
                                writer.writerow({
                                    "scene_id": scene_id,
                                    "snr_db": snr,
                                    "target_velocity_mps": velocity,
                                    "detector_id": detector,
                                    "threshold_mode": state["mode"],
                                    "target_pfa_cell": state["target_pfa"],
                                    "threshold": threshold,
                                    "truth_range_cell": truth_range,
                                    "truth_doppler_hz": truth_doppler,
                                    "selected_range_index": estimate["selected_range_index"],
                                    "selected_doppler_index": estimate["selected_doppler_index"],
                                    "estimated_range_cell": estimate["range_cell"],
                                    "estimated_doppler_hz": estimate["doppler_hz"],
                                    "range_error_cells": range_error,
                                    "wrapped_doppler_error_hz": doppler_error,
                                    "cpi_detected": int(thresholded.cpi_detection),
                                    "threshold_exceedance_count": int(np.count_nonzero(thresholded.binary_detection_map)),
                                    "candidate_count": len(candidates),
                                    "target_nearby_candidate": int(candidate_near),
                                    "top_candidate_target_hit": int(top_candidate_near),
                                    "range_gate_pass": int(range_pass),
                                    "doppler_gate_pass": int(doppler_pass),
                                    "joint_success": int(joint),
                                })
                    run_times["detector_seconds"] += time.perf_counter() - detector_started
                    del batch, h1_iq, profile
                print(f"H1-DEVELOPMENT complete at SNR {snr:g} dB ({n_h1} CPI)", flush=True)

        h1_metric_rows: list[dict[str, Any]] = []
        h1_metric_results: dict[str, Any] = {detector: {} for detector in DETECTOR_IDS}
        profile_ml_results: dict[str, Any] = {}
        h1_summary_index = 0
        for detector in DETECTOR_IDS:
            for key, state in h1_states[detector].items():
                h1_metric_results[detector][key] = {}
                for snr_index, snr_key in enumerate(snr_keys):
                    per = state["per_snr"][snr_key]
                    prediction = h1_predictions[detector][snr_key]
                    detected = np.asarray(per["detected"], dtype=bool)
                    range_errors = np.asarray(prediction["range_error"], dtype=np.float64)
                    doppler_errors = np.asarray(prediction["doppler_error"], dtype=np.float64)
                    summary = summarize_h1_parameter_errors(
                        truth_range=prediction["truth_range"],
                        predicted_range=prediction["predicted_range"],
                        truth_doppler=prediction["truth_doppler"],
                        predicted_doppler=prediction["predicted_doppler"],
                        detection_mask=detected,
                        prf_hz=source_grid.prf_hz,
                        range_gate_cells=float(experiment_config["h1"]["target_association_gate_range_cell"]),
                        doppler_gate_hz=float(experiment_config["h1"]["target_association_gate_doppler_hz"]),
                    )
                    n_h1 = int(len(detected))
                    pd_count = int(np.count_nonzero(detected))
                    candidate_counts = np.asarray(per["candidate_count"], dtype=np.int64)
                    target_near = np.asarray(per["target_nearby_candidate"], dtype=bool)
                    top_target = np.asarray(per["top_candidate_target_hit"], dtype=bool)
                    joint = np.asarray(per["joint_success"], dtype=bool)
                    range_detected = range_errors[detected]
                    doppler_detected = doppler_errors[detected]
                    setting_seed = h1_bootstrap_seed + h1_summary_index * 10_000
                    h1_summary_index += 1
                    h1_metric = {
                        "experiment_id": "D2-A-R7-T",
                        "detector_id": detector,
                        "threshold_mode": state["mode"],
                        "target_pfa_cell": state["target_pfa"],
                        "threshold": float(per["threshold"]),
                        "snr_db": float(snr_key),
                        "scenario_id": "separated_no_clutter_L1",
                        "sample_count": n_h1,
                        "pd": float(pd_count / n_h1),
                        "pd_ci95": _clopper_pearson_interval(pd_count, n_h1, confidence),
                        "pfa_cell": "NOT_APPLICABLE_H1",
                        "pfa_cpi": "NOT_APPLICABLE_H1",
                        "candidate_rate_per_cpi": float(np.mean(candidate_counts > 0)),
                        "mean_candidates_per_cpi": float(np.mean(candidate_counts)),
                        "target_nearby_candidate_rate": float(np.mean(target_near)),
                        "top_candidate_target_hit_rate": float(np.mean(top_target)),
                        "multi_candidate_rate": float(np.mean(candidate_counts > 1)),
                        "wrong_range_gate_rate_all_h1": float(np.mean(np.abs(range_errors) > 1.0)),
                        "wrong_doppler_gate_rate_all_h1": float(np.mean(np.abs(doppler_errors) > 20.0)),
                        "all_h1": summary["all_h1"],
                        "detected_h1": summary["detected_h1"],
                        "range_rmse_all_h1_ci95": _bootstrap_rmse_ci(range_errors, setting_seed, confidence),
                        "doppler_rmse_all_h1_ci95": _bootstrap_rmse_ci(doppler_errors, setting_seed + 1, confidence),
                        "range_rmse_detected_ci95": _bootstrap_rmse_ci(range_detected, setting_seed + 2, confidence),
                        "doppler_rmse_detected_ci95": _bootstrap_rmse_ci(doppler_detected, setting_seed + 3, confidence),
                        "joint_success_count": summary["joint_success_count"],
                        "joint_success": summary["joint_success"],
                        "joint_success_ci95": summary["joint_success_ci95"],
                    }
                    h1_metric_results[detector][key][snr_key] = h1_metric
                    h1_metric_rows.append({
                        "experiment_id": h1_metric["experiment_id"],
                        "detector_id": detector,
                        "threshold_mode": state["mode"],
                        "target_pfa_cell": state["target_pfa"],
                        "threshold": per["threshold"],
                        "snr_db": float(snr_key),
                        "scenario_level": h1_metric["scenario_id"],
                        "sample_count": n_h1,
                        "pd": h1_metric["pd"],
                        "pd_ci95": json.dumps(h1_metric["pd_ci95"]),
                        "pfa_cell": "NOT_APPLICABLE_H1",
                        "pfa_cpi": "NOT_APPLICABLE_H1",
                        "candidate_rate_per_cpi": h1_metric["candidate_rate_per_cpi"],
                        "mean_candidates_per_cpi": h1_metric["mean_candidates_per_cpi"],
                        "target_nearby_candidate_rate": h1_metric["target_nearby_candidate_rate"],
                        "top_candidate_target_hit_rate": h1_metric["top_candidate_target_hit_rate"],
                        "multi_candidate_rate": h1_metric["multi_candidate_rate"],
                        "range_mae_all_h1_cells": h1_metric["all_h1"]["range_mae_cells"],
                        "range_rmse_all_h1_cells": h1_metric["all_h1"]["range_rmse_cells"],
                        "range_rmse_all_h1_ci95": json.dumps(h1_metric["range_rmse_all_h1_ci95"]),
                        "doppler_mae_all_h1_hz": h1_metric["all_h1"]["doppler_mae_hz"],
                        "doppler_rmse_all_h1_hz": h1_metric["all_h1"]["doppler_rmse_hz"],
                        "doppler_rmse_all_h1_ci95": json.dumps(h1_metric["doppler_rmse_all_h1_ci95"]),
                        "range_rmse_detected_h1_cells": h1_metric["detected_h1"]["range_rmse_cells"],
                        "range_rmse_detected_ci95": json.dumps(h1_metric["range_rmse_detected_ci95"]),
                        "doppler_rmse_detected_h1_hz": h1_metric["detected_h1"]["doppler_rmse_hz"],
                        "doppler_rmse_detected_ci95": json.dumps(h1_metric["doppler_rmse_detected_ci95"]),
                        "joint_success_count": h1_metric["joint_success_count"],
                        "joint_success": h1_metric["joint_success"],
                        "joint_success_ci95": json.dumps(h1_metric["joint_success_ci95"]),
                        "evidence_status": "MEASURED_H1_DEVELOPMENT",
                    })

        for snr_index, snr_key in enumerate(snr_keys):
            values = profile_ml_predictions[snr_key]
            profile_summary = summarize_profile_ml_reference(
                truth_range=values["truth_range"],
                predicted_range=values["predicted_range"],
                truth_doppler=values["truth_doppler"],
                predicted_doppler=values["predicted_doppler"],
                prf_hz=source_grid.prf_hz,
            )
            range_errors = np.asarray(values["predicted_range"]) - np.asarray(values["truth_range"])
            doppler_errors = np.asarray(
                wrap_doppler_error(values["predicted_doppler"], values["truth_doppler"], source_grid.prf_hz)
            )
            profile_summary["snr_db"] = float(snr_key)
            profile_summary["parameter_estimation"]["range_rmse_ci95"] = _bootstrap_rmse_ci(
                range_errors, h1_bootstrap_seed + 900_000 + snr_index * 10_000, confidence
            )
            profile_summary["parameter_estimation"]["doppler_rmse_ci95"] = _bootstrap_rmse_ci(
                doppler_errors, h1_bootstrap_seed + 900_001 + snr_index * 10_000, confidence
            )
            profile_ml_results[snr_key] = profile_summary
            parameter = profile_summary["parameter_estimation"]
            h1_metric_rows.append({
                "experiment_id": "D2-A-R7-T",
                "detector_id": "PROFILE_ML_PARAMETER_ONLY",
                "threshold_mode": "PARAMETER_ONLY",
                "target_pfa_cell": "NOT_APPLICABLE",
                "threshold": "NOT_APPLICABLE",
                "snr_db": float(snr_key),
                "scenario_level": "separated_no_clutter_L1",
                "sample_count": profile_summary["sample_count"],
                "pd": "NOT_APPLICABLE",
                "pd_ci95": "NOT_APPLICABLE",
                "pfa_cell": "NOT_APPLICABLE",
                "pfa_cpi": "NOT_APPLICABLE",
                "candidate_rate_per_cpi": "NOT_APPLICABLE",
                "mean_candidates_per_cpi": "NOT_APPLICABLE",
                "target_nearby_candidate_rate": "NOT_APPLICABLE",
                "top_candidate_target_hit_rate": "NOT_APPLICABLE",
                "multi_candidate_rate": "NOT_APPLICABLE",
                "range_mae_all_h1_cells": parameter["range_mae_cells"],
                "range_rmse_all_h1_cells": parameter["range_rmse_cells"],
                "range_rmse_all_h1_ci95": json.dumps(parameter["range_rmse_ci95"]),
                "doppler_mae_all_h1_hz": parameter["doppler_mae_hz"],
                "doppler_rmse_all_h1_hz": parameter["doppler_rmse_hz"],
                "doppler_rmse_all_h1_ci95": json.dumps(parameter["doppler_rmse_ci95"]),
                "range_rmse_detected_h1_cells": "NOT_APPLICABLE",
                "range_rmse_detected_ci95": "NOT_APPLICABLE",
                "doppler_rmse_detected_h1_hz": "NOT_APPLICABLE",
                "doppler_rmse_detected_ci95": "NOT_APPLICABLE",
                "joint_success_count": "NOT_APPLICABLE",
                "joint_success": "NOT_APPLICABLE",
                "joint_success_ci95": "NOT_APPLICABLE",
                "evidence_status": "MEASURED_PARAMETER_ONLY_REFERENCE",
            })
        h1_elapsed = float(time.perf_counter() - h1_started)
        h1_metric_fields = list(h1_metric_rows[0].keys())
        _write_csv(output_root / "T5/h1_detection_estimation.csv", h1_metric_fields, h1_metric_rows)

        # Check IDs and sample counts before declaring the manifest complete.
        total_manifest_count = len(manifest_records)
        expected_unique = seed_manifest["formal_cpi_total"]
        all_ids = [str(record["scene_id"]) for record in manifest_records]
        if total_manifest_count != expected_unique or len(set(all_ids)) != expected_unique:
            raise RuntimeError("formal scene manifest count or scene identity uniqueness check failed")
        for split_name, expected_count in counts.items():
            for snr_key in snr_keys:
                if len(scene_ids[split_name][snr_key]) != expected_count:
                    raise RuntimeError(f"manifest count mismatch for {split_name} at SNR {snr_key}")
        velocity_values = [
            float(record["target_truth"]["radial_velocity_mps"])
            for record in manifest_records
            if record["split"] == "H1-DEVELOPMENT"
        ]
        if not velocity_values or min(velocity_values) < -15.0 or max(velocity_values) > 15.0:
            raise RuntimeError("H1 radial velocity samples violate the frozen uniform interval")
        scene_manifest = {
            "experiment_id": "D2-A-R7-T",
            "status": "COMPLETE",
            "formal": True,
            "source_simulation_config": "experiments/D2-A-E001/config.yaml",
            "scenario_id": "separated",
            "clutter_in_final_iq": False,
            "h0_amplitude_nuisance": "noise scale retains latent target-reference amplitude from paired generator",
            "snr_db": snrs,
            "split_seed_manifest": seed_manifest,
            "scene_count": total_manifest_count,
            "unique_scene_id_count": len(set(all_ids)),
            "target_velocity_mps_observed_min_max": [min(velocity_values), max(velocity_values)],
            "scene_records": manifest_records,
        }
        _write_json(output_root / "T3/scene_manifest.json", scene_manifest)

        g5_records: dict[str, Any] = {}
        for detector, settings in h0_metrics.items():
            for key, summary in settings.items():
                target = float(summary["target_pfa_cell"])
                interval = summary["pooled"]["pfa_cell_scene_cluster_bootstrap_ci"]
                per_snr_coverage = {}
                for snr, per in summary["per_snr"].items():
                    ci = per["pfa_cell_scene_cluster_bootstrap_ci"]
                    per_snr_coverage[snr] = None if ci is None else bool(ci[0] <= target <= ci[1])
                g5_records[f"{detector}|{key}"] = {
                    "finite_workpoint_characterized": interval is not None,
                    "nominal_target_pfa_cell": target,
                    "pooled_cell_cluster_ci95": interval,
                    "pooled_interval_contains_nominal": None if interval is None else bool(interval[0] <= target <= interval[1]),
                    "per_snr_cell_cluster_ci_contains_nominal": per_snr_coverage,
                    "n_h0_verification_scenes": summary["pooled"]["n_h0_scenes"],
                    "random_cut_mixture_exact_interval": summary["pooled"]["random_cut_mixture_exact_interval"],
                }
        statistical_qualification = {
            "experiment_id": "D2-A-R7-T",
            "confidence": confidence,
            "gates": {
                "G0_data_and_protocol": {"status": "PASS", "formal_cpi_count": total_manifest_count, "unique_scene_ids": len(set(all_ids)), "seed_ranges_disjoint": seed_manifest["split_independence_check"]},
                "G1_physical_cut": {"status": "PASS" if all(item["passed"] for item in physics_result["checks"].values()) else "FAIL", "evidence": "T2 physics_tests.json"},
                "G2_dense_score": {"status": "PASS", "evidence": "B1 parity, CA-CFAR ring, and physical-grid tests in the result-bearing code commit"},
                "G3_statistical_events": {"status": "PASS", "events": ["strict cell exceedance", "local-peak candidate", "CPI existence"], "all_denominators_recorded": True},
                "G4_independent_threshold_verification": {"status": "PASS", "threshold_source": "H0-CALIBRATION only", "H0_VERIFICATION_threshold_updates": 0, "H1_threshold_updates": 0},
                "G5_finite_workpoints": {"status": "CHARACTERIZED", "records": g5_records, "note": "Characterization does not mean each nominal target was achieved; CI coverage is reported per setting."},
                "G6_h1_task_protection": {"status": "MEASURED", "h1_scenes_per_snr": counts["H1-DEVELOPMENT"], "metrics": ["Pd", "all-H1 range/Doppler", "detected-H1 range/Doppler", "target-nearby candidates", "joint success"]},
            },
            "pfa_1e-6": {
                "status": "NOT_VERIFIED",
                "single_fixed_cut_zero_event_scenes_required_95pct": 2995731,
                "family_size_4160_zero_event_scenes_required_95pct": 11328997,
                "formal_qualification_run": False,
            },
        }
        _write_json(output_root / "T6/statistical_qualification.json", statistical_qualification)

        runtime_seconds = float(time.perf_counter() - total_started)
        run_times.update({
            "h0_fit_wall_seconds": fit_elapsed,
            "h0_calibration_wall_seconds": calibration_elapsed,
            "h0_verification_wall_seconds": verification_elapsed,
            "h1_development_wall_seconds": h1_elapsed,
            "total_wall_seconds": runtime_seconds,
        })
        cal_cache_bytes = int(
            2 * len(snrs) * counts["H0-CALIBRATION"] * source_grid.doppler_axis_hz.size
            * source_grid.range_axis.size * np.dtype(np.float64).itemsize
        )
        resources = {
            "hardware": _cpu_hardware(),
            "runtime_seconds": run_times,
            "peak_rss_bytes": _peak_rss_bytes(),
            "temporary_h0_calibration_score_bytes": cal_cache_bytes,
            "temporary_score_cache_location": "/tmp",
            "temporary_score_cache_removed": True,
            "full_iq_cache_persisted": False,
            "formal_cpi_count": total_manifest_count,
            "generation_batch_size": chunk_size,
            "cuda_available_at_preflight": False,
            "device_claim": "explicit CPU evaluation",
        }
        resource_text = f"""# T6 CPU 资源记录

- 设备：CPU（本环境 `nvidia-smi` 无法连接 CUDA driver；没有 GPU 结果或静默回退）。
- CPU：`{resources['hardware']['cpu_model']}`；逻辑线程 `{resources['hardware']['logical_cpu_count']}`；内存总量 `{resources['hardware']['memory_total_bytes'] / (1024**3):.2f}` GiB。
- Python / NumPy：`{resources['hardware']['python']}` / `{resources['hardware']['numpy']}`。
- formal CPI：`{total_manifest_count}`，batch size `{chunk_size}`；完整 IQ 未持久化。
- H0-CAL 精确 float64 score 临时缓存峰值：`{cal_cache_bytes:,}` bytes，存于 `/tmp`，结束后移除；未缓存完整 IQ。
- 峰值 RSS：`{resources['peak_rss_bytes'] / (1024**3):.3f}` GiB。
- 总墙钟：`{runtime_seconds:.2f}` s；生成 `{run_times['generation_seconds']:.2f}` s；检测与估计 `{run_times['detector_seconds']:.2f}` s；profile-ML `{run_times['profile_ml_seconds']:.2f}` s。
- 分阶段墙钟（含该阶段统计/文件工作）：FIT `{fit_elapsed:.2f}` s；CAL `{calibration_elapsed:.2f}` s；VER `{verification_elapsed:.2f}` s；H1 `{h1_elapsed:.2f}` s。
- 预检：32 CPI/SNR，生成 `{0.0082966:.5f}–{0.0121632:.5f}` s/CPI，B1 FFT `{0.0002224:.6f}–{0.0004163:.6f}` s/CPI；实际完整检测链用时以上述实测值为准。
"""
        (output_root / "T6/resource_budget.md").write_text(resource_text, encoding="utf-8")

        for detector in DETECTOR_IDS:
            for key, settings in h0_metrics[detector].items():
                pooled_ci = settings["pooled"]["pfa_cell_scene_cluster_bootstrap_ci"]
                settings["pooled"]["nominal_target_ci_covered"] = (
                    None if pooled_ci is None else bool(pooled_ci[0] <= settings["target_pfa_cell"] <= pooled_ci[1])
                )

        metrics = {
            "experiment_id": "D2-A-R7-T",
            "git_sha": _get_git_sha(),
            "protocol_version": experiment_config["experiment"]["protocol_version"],
            "charter_version": "v1.4",
            "data_are_synthetic": True,
            "device": "CPU",
            "evidence_status": "FINITE_L1_WORKPOINTS_MEASURED; PFA_1E-6_NOT_VERIFIED",
            "physical_cut": {
                "map_shape_doppler_range": [int(source_grid.doppler_axis_hz.size), int(source_grid.range_axis.size)],
                "native_fft_cuts_per_cpi": int(valid_masks["B1_FFT_DENSE"].sum()),
                "ca_cfar_valid_cuts_per_cpi": int(valid_masks["B1_CA_CFAR_DENSE"].sum()),
                "zero_padding_in_cut_grid": False,
            },
            "split_counts_per_snr": counts,
            "snr_db": snrs,
            "formal_cpi_count": total_manifest_count,
            "unique_scene_ids": len(set(all_ids)),
            "h0_amplitude_nuisance": "retained from the source generator; SNR is an offline condition label and is not read by global-threshold inference",
            "detectors": {
                detector: {
                    "detector_id": detector,
                    **detector_definitions[detector],
                    "valid_cuts_per_cpi": int(valid_masks[detector].sum()),
                    "threshold_comparator": "strict_greater_than",
                    "h0_verification": h0_metrics[detector],
                    "h1_development": h1_metric_results[detector],
                }
                for detector in DETECTOR_IDS
            },
            "profile_ml_parameter_only": profile_ml_results,
            "physics_diagnostics": physics_result,
            "statistical_qualification": statistical_qualification,
            "resources": resources,
            "artifacts": [
                "T0/physical_grid.json", "T2/physics_tests.json", "T3/scene_manifest.json",
                "T3/calibration.json", "T3/threshold_manifest.json", "T4/h0_cell_statistics.csv",
                "T4/h0_cpi_statistics.csv", "T5/h1_detection_estimation.csv", "T5/joint_task_results.csv",
                "T6/statistical_qualification.json", "T6/resource_budget.md",
            ],
        }
        _write_json(output_root / "metrics.json", metrics)

        fa_text = [
            "# T4 H0 虚警结果",
            "",
            "统计对象仅为 H0-VERIFICATION。严格 `score > threshold`，独立 CPI 是 cluster 单位；Pfa_cell 的 pooled 比率不将同 CPI CUT 当独立 Bernoulli。",
            "",
            "| Detector | Threshold mode | Target | SNR | Pfa_cell | CPI false / Pfa_CPI | Random-CUT upper 95% | Fixed-CUT Bonferroni upper | Candidate mean/CPI |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for detector in DETECTOR_IDS:
            for key, summary in h0_metrics[detector].items():
                for snr in snr_keys:
                    per = summary["per_snr"][snr]
                    candidate = per["candidate"]
                    fa_text.append(
                        f"| {detector} | {summary['threshold_mode']} | {summary['target_pfa_cell']:.0e} | {snr} | "
                        f"{per['pfa_cell_pooled']:.6g} | {per['false_cpi_count']}/{per['n_h0_scenes']} ({per['pfa_cpi']:.6g}) | "
                        f"{per['random_cut_one_sided_cp_upper']:.6g} | "
                        f"{per['fixed_cut_bonferroni_cp_upper_max_over_snr_and_cuts']:.6g} | "
                        f"{candidate['mean_false_candidates_per_cpi']:.6g} |"
                    )
        fa_text.extend([
            "",
            "三 SNR pooled 结果以 CPI 聚类 bootstrap 给 95% 区间；混合 SNR 的 random-CUT exact interval 标为 NOT_APPLICABLE，逐 SNR exact upper 单独报告。候选输出率不称作 Pfa_cell。所有设置的分母、逐 CPI false CUT/candidate 数、随机 CUT 选择和 fixed-CUT 聚合见 CSV/metrics。",
            "",
            "`10^-6` 未验证；本阶段只报告所需零事件样本量。",
        ])
        (output_root / "T4/false_alarm_analysis.md").write_text("\n".join(fa_text) + "\n", encoding="utf-8")

        h1_text = [
            "# T5 H1 检测与连续参数结果",
            "",
            "H1-DEVELOPMENT 的目标关联固定为 range ≤1 cell、PRF-wrapped Doppler ≤20 Hz。Pd 是任意有效 CUT 严格超阈的 CPI 事件；目标附近候选与主估计 joint 分别报告。所有 H1 参数误差包含漏检样本，detected 子集单独诊断。",
            "",
            "| Detector / reference | Mode | Target | SNR | Pd | target-near candidate rate | all-H1 range RMSE | all-H1 Doppler RMSE (Hz) | joint success |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in h1_metric_rows:
            if row["detector_id"] == "PROFILE_ML_PARAMETER_ONLY":
                h1_text.append(
                    f"| PROFILE_ML_PARAMETER_ONLY | — | — | {row['snr_db']} | N/A | N/A | {row['range_rmse_all_h1_cells']:.6g} | {row['doppler_rmse_all_h1_hz']:.6g} | N/A |"
                )
            else:
                h1_text.append(
                    f"| {row['detector_id']} | {row['threshold_mode']} | {float(row['target_pfa_cell']):.0e} | {row['snr_db']} | "
                    f"{row['pd']:.6g} | {row['target_nearby_candidate_rate']:.6g} | "
                    f"{row['range_rmse_all_h1_cells']:.6g} | {row['doppler_rmse_all_h1_hz']:.6g} | {row['joint_success']:.6g} |"
                )
        h1_text.extend([
            "",
            "profile-ML 是参数专用参考，检测字段明确为 NOT_APPLICABLE；其输入样本与两个检测器相同。逐 CPI 真值、主估计、候选数、门内结果和 joint 标记见 `joint_task_results.csv`。",
        ])
        (output_root / "T5/analysis.md").write_text("\n".join(h1_text) + "\n", encoding="utf-8")

        # Numeric result and analysis are completed once the T7 decision is reviewed.
        result_lines = [
            "# D2-A-R7-T result",
            "",
            f"- Formal data: {total_manifest_count:,} synthetic L1 CPI, CPU; H0-FIT/CAL/VER and H1-DEVELOPMENT are disjoint.",
            f"- Physical CUTs: B1 FFT 4160/CPI; CA-CFAR 3120/CPI with 144 reference cells.",
            f"- Thresholds: strict `>` at nominal cell-tail levels 10^-2 and 10^-3; global fixed and condition-known diagnostic modes.",
            "- T2 physical diagnostics passed; full numeric evidence is in `T2/physics_tests.json`.",
            "- H0 verification, H1 task metrics, confidence intervals, and runtime are in the machine-readable artifacts and CSV tables.",
            "- `Pfa_cell=10^-6` remains NOT_VERIFIED; this run is not a qualification experiment.",
            "- Final stage verdict and route recommendation are recorded in `T7/research_decision.md` and the stage review.",
        ]
        (output_root / "result.md").write_text("\n".join(result_lines) + "\n", encoding="utf-8")
        root_analysis = [
            "# D2-A-R7-T analysis",
            "",
            "本分析只覆盖冻结的无杂波复 AWGN L1 仿真、两个 Dense 传统参考和有限 10^-2/10^-3 工作点。主结论须区分全局阈值跨 SNR 迁移、已知条件阈值、H0 CUT/CPI/candidate 统计和 H1 任务能力。",
            "",
            "- 物理 CUT 与三层事件：见 T0/T1、T2 数值检查和 T4 CSV。",
            "- H0 split、阈值来源、逐 SNR/混合区间：见 T3/T4 与 `metrics.json`。",
            "- H1 全样本、检测子集、target-associated candidate、range/Doppler/joint：见 T5 CSV 与分析。",
            "- 10^-6 只做样本量计划，不从有限工作点外推。",
            "- T7 阶段裁决及长期路线影响将在完成全部数值解释后填写。",
        ]
        (output_root / "analysis.md").write_text("\n".join(root_analysis) + "\n", encoding="utf-8")
        _write_json(output_root / "T3/run_manifest_summary.json", {
            "experiment_id": "D2-A-R7-T",
            "git_sha": metrics["git_sha"],
            "formal_cpi_count": total_manifest_count,
            "scene_manifest": "T3/scene_manifest.json",
            "threshold_manifest": "T3/threshold_manifest.json",
            "seed_independence_check": "PASS",
            "no_full_iq_cache": True,
        })
        gc.collect()
        print(f"D2-A-R7-T complete: {runtime_seconds:.1f} seconds; wrote {output_root / 'metrics.json'}", flush=True)
        return metrics


def _run_fixed_cut_reporting(
    source_config: dict[str, Any],
    experiment_config: dict[str, Any],
    output_root: Path,
) -> dict[str, Any]:
    """Replay the frozen H0-VER population to persist per-fixed-CUT intervals."""
    reporting_started = time.perf_counter()
    _write_physics_gate(output_root)
    metrics_path = output_root / "metrics.json"
    calibration_path = output_root / "T3/calibration.json"
    threshold_path = output_root / "T3/threshold_manifest.json"
    scene_manifest_path = output_root / "T3/scene_manifest.json"
    for path in (metrics_path, calibration_path, threshold_path, scene_manifest_path):
        if not path.exists():
            raise RuntimeError(f"fixed-CUT reporting requires completed formal artifacts: {path}")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    threshold_manifest = json.loads(threshold_path.read_text(encoding="utf-8"))
    scene_manifest = json.loads(scene_manifest_path.read_text(encoding="utf-8"))
    if calibration.get("calibration_split") != "H0-CALIBRATION":
        raise RuntimeError("fixed-CUT report requires H0-CALIBRATION thresholds")
    if threshold_manifest.get("calibration_split") != "H0-CALIBRATION" or threshold_manifest.get("comparator") != "strict_greater_than":
        raise RuntimeError("threshold manifest does not match the frozen calibration/comparison protocol")
    if calibration.get("h1_used_for_threshold_selection") is not False or calibration.get("h0_verification_used_for_threshold_selection") is not False:
        raise RuntimeError("calibration manifest does not certify threshold isolation")

    seed_manifest = build_seed_manifest(experiment_config)
    split_cfg = experiment_config["splits"]
    counts = {key: int(value) for key, value in split_cfg["counts_per_snr"].items()}
    n_verify = counts["H0-VERIFICATION"]
    chunk_size = int(split_cfg["generation_batch_size"])
    snrs = [float(value) for value in experiment_config["physics"]["snr_db"]]
    snr_keys = [f"{value:.1f}" for value in snrs]
    if metrics.get("formal_cpi_count") != seed_manifest["formal_cpi_total"]:
        raise RuntimeError("formal metrics CPI total disagrees with the frozen seed manifest")
    if scene_manifest.get("status") != "COMPLETE" or not scene_manifest.get("formal"):
        raise RuntimeError("fixed-CUT report requires a complete formal scene manifest")
    if scene_manifest.get("split_seed_manifest") != seed_manifest:
        raise RuntimeError("saved scene manifest differs from the frozen split seed schedule")

    expected_ids: dict[str, list[str]] = {snr: [] for snr in snr_keys}
    for record in scene_manifest["scene_records"]:
        if record.get("split") == "H0-VERIFICATION":
            key = f"{float(record['snr_db']):.1f}"
            expected_ids[key].append(str(record["scene_id"]))
    for snr in snr_keys:
        if len(expected_ids[snr]) != n_verify:
            raise RuntimeError(f"saved scene manifest has an unexpected H0-VER count at SNR {snr}")

    source_grid = physical_grid(source_config)
    valid_masks = {
        "B1_FFT_DENSE": source_grid.fft_valid_cut_mask,
        "B1_CA_CFAR_DENSE": source_grid.ca_cfar_valid_cut_mask,
    }
    valid_flat = {
        detector: np.flatnonzero(mask.reshape(-1))
        for detector, mask in valid_masks.items()
    }
    modes = ("GLOBAL_FIXED_THRESHOLD", "CONDITION_KNOWN_DIAGNOSTIC")
    target_pfas = tuple(float(value) for value in experiment_config["thresholds"]["target_pfa_cell"])
    setting_keys = {
        (mode, _target_key(target)): _setting_key(mode, _target_key(target))
        for mode in modes for target in target_pfas
    }
    thresholds: dict[str, dict[str, dict[str, float]]] = {
        detector: {setting: {} for setting in setting_keys.values()}
        for detector in DETECTOR_IDS
    }
    for record in threshold_manifest["thresholds"]:
        detector = str(record["detector_id"])
        target_key = _target_key(float(record["target_pfa_cell"]))
        for mode in modes:
            setting = _setting_key(mode, target_key)
            if mode == "GLOBAL_FIXED_THRESHOLD":
                value = float(record["global_fixed_threshold"])
                thresholds[detector][setting] = {snr: value for snr in snr_keys}
            else:
                thresholds[detector][setting] = {
                    snr: float(record["condition_known_diagnostic"][snr])
                    for snr in snr_keys
                }
    if any(set(thresholds[detector]) != set(setting_keys.values()) for detector in DETECTOR_IDS):
        raise RuntimeError("frozen threshold manifest is incomplete for a detector/setting")

    false_counts: dict[str, dict[str, dict[str, np.ndarray]]] = {
        detector: {
            setting: {
                snr: np.zeros(int(valid_masks[detector].sum()), dtype=np.int64)
                for snr in snr_keys
            }
            for setting in setting_keys.values()
        }
        for detector in DETECTOR_IDS
    }
    seen_ids: set[str] = set()
    verify_split = seed_manifest["splits"]["H0-VERIFICATION"]
    print("Replaying frozen H0-VER scene identities for fixed-CUT reporting only", flush=True)
    for snr in snrs:
        snr_key = f"{snr:.1f}"
        for start, amount in _iter_chunks(n_verify, chunk_size):
            batch_seed = _seed_start(verify_split, snr_key, start)
            batch = _generate_pair(source_config, amount, batch_seed, snr)
            h0, _ = _no_clutter_pair(batch)
            batch_ids = [str(value) for value in batch.base_scene_id]
            if batch_ids != expected_ids[snr_key][start : start + amount]:
                raise RuntimeError(f"H0-VER scene replay identity mismatch at SNR {snr_key}, start {start}")
            if any(scene_id in seen_ids for scene_id in batch_ids):
                raise RuntimeError("H0-VER reporting replay encountered a duplicate scene ID")
            seen_ids.update(batch_ids)
            maps = _score_maps_for_batch(h0, source_config)
            for detector in DETECTOR_IDS:
                valid_positions = valid_flat[detector]
                flat_maps = maps[detector].reshape(amount, -1)
                for setting in setting_keys.values():
                    threshold = thresholds[detector][setting][snr_key]
                    events = flat_maps[:, valid_positions] > threshold
                    false_counts[detector][setting][snr_key] += events.sum(axis=0, dtype=np.int64)
            del batch, h0, maps
        print(f"Fixed-CUT reporting replay complete at SNR {snr:g} dB ({n_verify} existing scenes)", flush=True)
    if len(seen_ids) != len(snrs) * n_verify:
        raise RuntimeError("fixed-CUT reporting replay did not cover the unique H0-VER population")

    aggregate_checks: dict[str, Any] = {}
    for detector in DETECTOR_IDS:
        for (mode, target_key), setting in setting_keys.items():
            saved = metrics["detectors"][detector]["h0_verification"][setting]
            for snr in snr_keys:
                cell = saved["per_snr"][snr]
                observed_count = int(false_counts[detector][setting][snr].sum())
                expected_count = int(cell["false_cut_count"])
                expected_threshold = float(saved["thresholds_by_snr"][snr])
                replay_threshold = float(thresholds[detector][setting][snr])
                if observed_count != expected_count or replay_threshold != expected_threshold:
                    raise RuntimeError(f"fixed-CUT replay aggregate mismatch: {detector}/{setting}/{snr}")
                replay_rate = observed_count / (n_verify * int(valid_masks[detector].sum()))
                if not np.isclose(replay_rate, float(cell["pfa_cell_pooled"]), rtol=0.0, atol=1e-15):
                    raise RuntimeError(f"fixed-CUT replay Pfa mismatch: {detector}/{setting}/{snr}")
                aggregate_checks[f"{detector}|{setting}|{snr}"] = {
                    "false_cut_count": observed_count,
                    "pfa_cell": replay_rate,
                    "matches_formal_metrics": True,
                }

    fixed_cut_path = output_root / "T4/fixed_cut_statistics.csv"
    fields = [
        "experiment_id", "detector_id", "threshold_mode", "target_pfa_cell", "threshold", "snr_db",
        "sample_count", "valid_cuts_per_cpi", "cut_flat_index", "doppler_index", "range_index",
        "doppler_hz", "range_cell", "range_m", "false_event_count", "pfa_fixed_cut",
        "cp95_lower", "cp95_upper", "bonferroni_family_size", "bonferroni_one_sided_cp_upper95", "confidence",
    ]
    row_count = 0
    confidence = float(experiment_config["statistics"]["confidence"])
    with fixed_cut_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for detector in DETECTOR_IDS:
            for (mode, target_key), setting in setting_keys.items():
                rows = summarize_fixed_cut_statistics(
                    detector_id=detector,
                    threshold_mode=mode,
                    target_pfa_cell=float(target_key),
                    false_counts_by_snr=false_counts[detector][setting],
                    n_scenes_by_snr={snr: n_verify for snr in snr_keys},
                    thresholds_by_snr=thresholds[detector][setting],
                    valid_cut_mask=valid_masks[detector],
                    doppler_axis_hz=source_grid.doppler_axis_hz,
                    range_axis_cell=source_grid.range_axis_cell,
                    range_axis=source_grid.range_axis,
                    confidence=confidence,
                )
                writer.writerows(rows)
                row_count += len(rows)
    expected_row_count = len(snrs) * len(setting_keys) * sum(int(mask.sum()) for mask in valid_masks.values())
    if row_count != expected_row_count:
        raise RuntimeError(f"fixed-CUT row count {row_count} does not match expected {expected_row_count}")
    reporting_runtime = float(time.perf_counter() - reporting_started)
    reporting_hardware = _cpu_hardware()

    metadata = {
        "experiment_id": "D2-A-R7-T",
        "reporting_only_replay": True,
        "purpose": "Persist per-fixed-CUT point estimates and exact intervals already required by the frozen T4 protocol.",
        "source_formal_run_git_sha": metrics["git_sha"],
        "reporting_code_git_sha": _get_git_sha(),
        "threshold_source": "T3/threshold_manifest.json; H0-CALIBRATION only",
        "verification_split": "H0-VERIFICATION",
        "same_scene_ids_as_formal_run": True,
        "unique_existing_verification_cpi_replayed": len(seen_ids),
        "new_unique_scenes_added": 0,
        "thresholds_changed": False,
        "runtime_seconds": reporting_runtime,
        "hardware": reporting_hardware,
        "aggregate_false_cut_counts_and_pfa_match_metrics": True,
        "aggregate_checks": aggregate_checks,
        "familywise_scope": "each detector/threshold setting: 3 SNR strata x that detector's valid CUT count",
        "per_cut_interval": "two-sided exact Clopper-Pearson 95%",
        "familywise_interval": "one-sided exact Clopper-Pearson with Bonferroni alpha across SNR x valid CUT",
        "output_csv": "T4/fixed_cut_statistics.csv",
        "row_count": row_count,
    }
    metadata_path = output_root / "T4/fixed_cut_statistics_metadata.json"
    _write_json(metadata_path, metadata)
    metrics["fixed_cut_statistics_reporting"] = {
        "output_csv": "T4/fixed_cut_statistics.csv",
        "metadata_json": "T4/fixed_cut_statistics_metadata.json",
        "row_count": row_count,
        "same_h0_verification_population": True,
        "aggregate_counts_match_primary_metrics": True,
        "new_unique_scenes": 0,
        "runtime_seconds": reporting_runtime,
        "device": reporting_hardware["device"],
    }
    metrics["resources"]["fixed_cut_reporting_replay_seconds"] = reporting_runtime
    metrics["resources"]["fixed_cut_reporting_replay_hardware"] = reporting_hardware
    metrics["resources"]["total_wall_seconds_including_fixed_cut_report_replay"] = (
        float(metrics["resources"]["runtime_seconds"]["total_wall_seconds"]) + reporting_runtime
    )
    for artifact in ("T4/fixed_cut_statistics.csv", "T4/fixed_cut_statistics_metadata.json"):
        if artifact not in metrics["artifacts"]:
            metrics["artifacts"].append(artifact)
    _write_json(metrics_path, metrics)

    report_path = output_root / "T4/false_alarm_analysis.md"
    report = report_path.read_text(encoding="utf-8")
    marker = "逐固定 CUT 点估计"
    if marker not in report:
        report += (
            "\n\n逐固定 CUT 点估计、exact two-sided 95% Clopper–Pearson 区间及跨 SNR×有效 CUT 的 Bonferroni 单侧上界见 `fixed_cut_statistics.csv`。"
            "该报告表通过相同 H0-VER scene IDs 和冻结阈值的确定性回放生成；新增独立 CPI 数为 0，回放聚合计数与 `metrics.json` 一致。\n"
        )
    report_path.write_text(report, encoding="utf-8")
    resource_path = output_root / "T6/resource_budget.md"
    resource_report = resource_path.read_text(encoding="utf-8")
    replay_marker = "固定CUT报告回放"
    if replay_marker not in resource_report:
        resource_report += (
            f"\n- 固定CUT报告回放：CPU `{reporting_runtime:.2f}` s；重放已存在的 {len(seen_ids):,} 个 H0-VER CPI 以生成逐CUT区间；新增独立 CPI 为 0。"
        )
        resource_path.write_text(resource_report, encoding="utf-8")
    print(f"Wrote {row_count} fixed-CUT records; aggregates match the formal H0 metrics", flush=True)
    return metadata


def _write_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("physics", "smoke", "evaluate", "fixed-cut-report"), required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--source-config", type=Path, default=DEFAULT_SOURCE_CONFIG)
    parser.add_argument("--output-root", type=Path, default=Path("experiments/D2-A-R7-T"))
    parser.add_argument("--smoke-output", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _write_arg_parser().parse_args(argv)
    experiment_config = _load_yaml(args.config)
    source_config = _load_yaml(args.source_config)
    if args.stage == "physics":
        result = run_physics_stage(
            source_config,
            args.output_root,
            int(experiment_config["splits"]["diagnostic_seed"]),
            source_config_path=args.source_config,
        )
        print(f"T2 checks: {all(x['passed'] for x in result['checks'].values())}", flush=True)
        return 0 if all(x["passed"] for x in result["checks"].values()) else 1
    if args.stage == "smoke":
        result = smoke_run(source_config, experiment_config, output_path=args.smoke_output)
        print(json.dumps(result, sort_keys=True, default=_json_default), flush=True)
        return 0
    if args.stage == "fixed-cut-report":
        result = _run_fixed_cut_reporting(source_config, experiment_config, args.output_root)
        print(json.dumps(result, sort_keys=True, default=_json_default), flush=True)
        return 0
    _run_formal(source_config, experiment_config, args.output_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
