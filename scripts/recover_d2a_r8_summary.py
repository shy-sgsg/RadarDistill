#!/usr/bin/env python3
"""Rebuild R8 aggregate tables from completed scene-level output files."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_d2a_r8 as r8  # noqa: E402


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _recover(root: Path = ROOT) -> dict[str, object]:
    started = time.perf_counter()
    out = root / "experiments/D2-A-R8"
    config, _ = r8.load_configs(root)
    h0 = _read_rows(out / "h0_verification_scenes.csv")
    h1 = _read_rows(out / "h1_development_scenes.csv")
    train = _read_rows(out / "training_scene_manifest.csv")
    thresholds_record = json.loads((out / "thresholds.json").read_text(encoding="utf-8"))
    thresholds = thresholds_record["thresholds"]
    if (len(train), len(h0), len(h1)) != (13824, 27648, 27648):
        raise RuntimeError("saved R8 split counts do not match frozen protocol v1.1")
    if len({row["base_scene_id"] for row in train + h0 + h1}) != len(train) + len(h0) + len(h1):
        raise RuntimeError("saved R8 scene IDs overlap across train/H0/H1 splits")
    for row in h1:
        row["scnr_db"] = float(row["scnr_db"])
        row["realized_scnr_db"] = float(row["realized_scnr_db"])

    shape_h0 = (len(h0), len(r8.METHODS), len(r8.PFA_POINTS))
    false = np.zeros(shape_h0, dtype=np.int32)
    random_false = np.zeros(shape_h0, dtype=np.bool_)
    cpi_false = np.zeros(shape_h0, dtype=np.bool_)
    for scene, row in enumerate(h0):
        for method_index, method in enumerate(r8.METHODS):
            for pfa_index, pfa in enumerate(r8.PFA_POINTS):
                tag = r8.PFA_TAGS[pfa]
                false[scene, method_index, pfa_index] = int(row[f"{method}__{tag}__false_cuts"])
                random_false[scene, method_index, pfa_index] = bool(
                    int(row[f"{method}__{tag}__random_cut_false"])
                )
                cpi_false[scene, method_index, pfa_index] = bool(
                    int(row[f"{method}__{tag}__false_cpi"])
                )

    shape_h1 = (len(h1), len(r8.METHODS), len(r8.PFA_POINTS))
    region = np.zeros(shape_h1, dtype=np.bool_)
    truth = np.zeros(shape_h1, dtype=np.bool_)
    for scene, row in enumerate(h1):
        for method_index, method in enumerate(r8.METHODS):
            for pfa_index, pfa in enumerate(r8.PFA_POINTS):
                tag = r8.PFA_TAGS[pfa]
                region[scene, method_index, pfa_index] = bool(
                    int(row[f"{method}__{tag}__target_region_hit"])
                )
                truth[scene, method_index, pfa_index] = bool(
                    int(row[f"{method}__{tag}__truth_cut_hit"])
                )

    result_rows = r8._group_rows_h0(h0, false, random_false, cpi_false, thresholds, config)
    result_rows += r8._group_rows_h1(h1, region, truth, thresholds, config)
    r8._write_csv(out / "result.csv", result_rows)
    summary_seconds = time.perf_counter() - started

    history = json.loads((out / "training_history.json").read_text(encoding="utf-8"))
    environment = json.loads((out / "environment.json").read_text(encoding="utf-8"))
    stage = json.loads((out / "run_stage_timing.json").read_text(encoding="utf-8"))
    split_sizes = r8._check_split_ranges(config)
    tolerance = float(config["target"]["normalization_tolerance_db"])
    train_deviation = np.asarray(
        [abs(float(row["realized_scnr_db"]) - float(row["scnr_db"])) for row in train]
    )
    h1_deviation = np.asarray(
        [abs(float(row["realized_scnr_db"]) - float(row["scnr_db"])) for row in h1]
    )
    core_seconds = sum(
        float(stage[key])
        for key in (
            "training_generation_and_fit_seconds",
            "calibration_seconds",
            "h0_verification_seconds",
            "h1_development_seconds",
        )
    )
    runtime = {
        "training_generation_and_fit_seconds": float(stage["training_generation_and_fit_seconds"]),
        "calibration_seconds": float(stage["calibration_seconds"]),
        "h0_verification_seconds": float(stage["h0_verification_seconds"]),
        "h1_development_seconds": float(stage["h1_development_seconds"]),
        "measured_core_stage_seconds_sum": float(core_seconds),
        "summary_recovery_seconds": float(summary_seconds),
        "timing_precision": stage["timing_source"],
    }
    metrics = {
        "experiment": config["experiment"],
        "status": "completed_exploratory_development",
        "summary_recovered_from_saved_scene_outputs": True,
        "methods": list(r8.METHODS),
        "learned_methods": {
            method: {
                key: history[method][key]
                for key in (
                    "parameters",
                    "epochs_completed",
                    "optimizer_updates",
                    "training_examples_per_epoch",
                    "training_example_exposures",
                    "final_loss",
                )
            }
            | {"converged": False}
            for method in r8.FEATURE_METHODS
        },
        "factors": {
            "full_h1_factor_cells": len(r8.full_factor_grid(config)),
            "h0_nuisance_cells": len(r8.h0_factor_grid(config)),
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
            "tolerance_db": tolerance,
            "train_fraction_outside_tolerance": float(np.mean(train_deviation > tolerance)),
            "train_max_abs_deviation_db": float(np.max(train_deviation)),
            "h1_development_fraction_outside_tolerance": float(np.mean(h1_deviation > tolerance)),
            "h1_development_max_abs_deviation_db": float(np.max(h1_deviation)),
        },
        "runtime": runtime,
        "resource_measurement": {
            "training_process_peak_rss_bytes": None,
            "note": "Not persisted because the original run stopped during result CSV serialization before its final resource summary.",
        },
        "result_table_rows": len(result_rows),
        "scene_summary_files": ["h0_verification_scenes.csv", "h1_development_scenes.csv"],
        "no_final_blind": True,
        "pfa_1e_minus_6_qualification": "NOT_VERIFIED",
    }
    r8._write_json(out / "metrics.json", metrics)
    recovery_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()
    recovery = {
        "status": "completed_from_saved_evaluation_outputs",
        "data_generation_and_model_fit_git_sha": environment["git_sha"],
        "summary_recovery_git_sha": recovery_sha,
        "failure": "Simulation, fitting, calibration, H0 verification, and H1 development completed; result serialization then rejected differing H0/H1 metric columns.",
        "recovery": "Rebuilt result.csv and metrics.json from persisted scene-level outputs, training history, thresholds, and environment. No scenes, fits, calibration thresholds, or predictions were regenerated.",
        "scene_counts_verified": {
            "train_pairs": len(train),
            "h0_calibration": thresholds_record["calibration_scene_count"],
            "h0_verification": len(h0),
            "h1_development": len(h1),
        },
        "result_table_rows": len(result_rows),
        "summary_recovery_seconds": float(summary_seconds),
        "stage_timing_record": "run_stage_timing.json",
    }
    r8._write_json(out / "run_recovery.json", recovery)
    r8._write_json(
        out / "run_completion.json",
        {
            "data_run_git_sha": environment["git_sha"],
            "summary_recovery_git_sha": recovery_sha,
            "status": "completed_exploratory_development_after_summary_recovery",
            "runtime": runtime,
            "resource_measurement": metrics["resource_measurement"],
            "recovered_from_saved_outputs": True,
        },
    )
    return {
        "result_table_rows": len(result_rows),
        "train_pairs": len(train),
        "h0_calibration": thresholds_record["calibration_scene_count"],
        "h0_verification": len(h0),
        "h1_development": len(h1),
        "scnr_outside_tolerance_train": metrics["scnr_realization"]["train_fraction_outside_tolerance"],
        "scnr_outside_tolerance_h1": metrics["scnr_realization"]["h1_development_fraction_outside_tolerance"],
        "summary_seconds": summary_seconds,
    }


if __name__ == "__main__":
    print(json.dumps(_recover(), indent=2))
