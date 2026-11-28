#!/usr/bin/env python3
"""Build auditable V3 H0/H1 summary tables from the frozen evaluator outputs."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "experiments/D2-A-R7-UV/V3"
METHODS = ("B0", "B1", "B3", "U-FFTDense", "V-DPCA-Dense", "V-FFT-Dense")
MODES = ("L1_TRANSFER", "L2_RECALIBRATED", "L3_RECALIBRATED")
WORKPOINTS = ("cell_pfa_1e-2", "cell_pfa_1e-3", "cpi_pfa_0.01")
TARGET_PFA = {"cell_pfa_1e-2": 0.01, "cell_pfa_1e-3": 0.001, "cpi_pfa_0.01": 0.01}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def cell(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return value


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"refusing to write an empty report table: {path}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows({key: cell(value) for key, value in row.items()} for row in rows)


def as_float(value: str | None) -> float:
    if value is None or value == "":
        raise ValueError("required numeric scene-table value is empty")
    return float(value)


def add_subset(acc: dict[str, Any], prefix: str, range_error: float, doppler_error: float) -> None:
    acc[f"{prefix}_n"] += 1
    acc[f"{prefix}_range_sq"] += range_error * range_error
    acc[f"{prefix}_doppler_sq"] += doppler_error * doppler_error


def subset_rmse(acc: dict[str, Any], prefix: str) -> tuple[int, float | None, float | None]:
    n = int(acc[f"{prefix}_n"])
    if n == 0:
        return 0, None, None
    return (
        n,
        math.sqrt(acc[f"{prefix}_range_sq"] / n),
        math.sqrt(acc[f"{prefix}_doppler_sq"] / n),
    )


def main() -> None:
    run_path = V3 / "evaluation_run.json"
    thresholds_path = V3 / "thresholds.json"
    h0_path = V3 / "h0_verification.json"
    h1_path = V3 / "h1_development_metrics.json"
    scene_path = V3 / "h1_scene_results.csv"
    run, thresholds, h0, h1 = map(read_json, (run_path, thresholds_path, h0_path, h1_path))
    if run.get("status") != "complete" or run.get("completed_stages") != [
        "H0-CAL threshold fit", "H0-VER verification", "H1-DEV evaluation"
    ]:
        raise RuntimeError("V3 evaluation is not complete")
    if h1.get("migration_gate", {}).get("status") != "FAIL":
        raise RuntimeError("expected the frozen V3 gate result; refusing to relabel or infer it")

    h0_rows: list[dict[str, Any]] = []
    for level, methods in h0["methods"].items():
        for method in METHODS:
            if method not in methods:
                continue
            for mode, workpoints in methods[method].items():
                for workpoint, item in workpoints.items():
                    pooled = item["pooled"]
                    pooled_candidate_count = int(pooled.get("false_candidate_count", 0))
                    n_pooled = int(pooled["n_h0_scenes"])
                    h0_rows.append({
                        "record_type": "pooled",
                        "level": level,
                        "threshold_mode": mode,
                        "workpoint": workpoint,
                        "pfa_unit": "cell" if workpoint.startswith("cell") else "CPI",
                        "target_pfa": TARGET_PFA[workpoint],
                        "method_id": method,
                        "stratum_id": "POOLED_EQUAL_WEIGHT",
                        "scenario_id": "ALL",
                        "snr_db": "ALL",
                        "n_h0_scenes": n_pooled,
                        "valid_cut_count": pooled.get("valid_cut_count"),
                        "false_cut_count": pooled.get("false_cut_count"),
                        "false_cpi_count": pooled.get("false_cpi_count"),
                        "threshold": pooled.get("threshold"),
                        "threshold_tie_count": pooled.get("threshold_tie_count_in_verification_statistic"),
                        "pfa_cell": pooled.get("pfa_cell_pooled"),
                        "pfa_cell_ci95_scene_cluster": pooled.get("pfa_cell_scene_cluster_bootstrap_ci"),
                        "pfa_cpi": pooled.get("pfa_cpi"),
                        "pfa_cpi_exact_ci95_equal_mixture": pooled.get("pfa_cpi_exact_equal_weight_mixture_interval95"),
                        "pfa_cpi_ci95_scene_cluster": pooled.get("pfa_cpi_scene_cluster_bootstrap_ci"),
                        "random_cut_pfa": pooled.get("random_cut_mixture_pfa"),
                        "random_cut_exact_ci95_equal_mixture": pooled.get("random_cut_mixture_exact_interval"),
                        "random_cut_ci95_scene_cluster": pooled.get("random_cut_mixture_scene_cluster_ci"),
                        "random_cut_false_count": pooled.get("random_cut_mixture_n_false"),
                        "fixed_cut_family_size": pooled.get("fixed_cut_family_size"),
                        "fixed_cut_pfa_min_median_max": pooled.get("fixed_cut_mixture_pfa_min_median_max"),
                        "fixed_cut_bonferroni_cp_upper_max": pooled.get("fixed_cut_bonferroni_cp_upper_max_over_snr_and_cuts"),
                        "false_candidate_count": pooled_candidate_count,
                        "mean_false_candidates_per_cpi": pooled_candidate_count / n_pooled,
                        "candidate_count_cluster_ci": pooled.get("candidate_scene_cluster_ci_mean_count"),
                        "valid_cuts_per_scene": pooled.get("valid_cuts_per_scene"),
                    })
                    for stratum_id, row in item["per_stratum"].items():
                        candidate = row.get("candidate", {})
                        h0_rows.append({
                            "record_type": "per_stratum",
                            "level": level,
                            "threshold_mode": mode,
                            "workpoint": workpoint,
                            "pfa_unit": "cell" if workpoint.startswith("cell") else "CPI",
                            "target_pfa": TARGET_PFA[workpoint],
                            "method_id": method,
                            "stratum_id": stratum_id,
                            "scenario_id": row.get("scenario_id", "L2" if level == "L2" else ""),
                            "snr_db": row.get("snr_db"),
                            "n_h0_scenes": row.get("n_h0_scenes"),
                            "valid_cut_count": row.get("valid_cut_count"),
                            "false_cut_count": row.get("false_cut_count"),
                            "false_cpi_count": row.get("false_cpi_count"),
                            "threshold": row.get("threshold"),
                            "threshold_tie_count": row.get("threshold_tie_count"),
                            "pfa_cell": row.get("pfa_cell_pooled"),
                            "pfa_cell_ci95_scene_cluster": row.get("pfa_cell_scene_cluster_bootstrap_ci"),
                            "pfa_cpi": row.get("pfa_cpi"),
                            "pfa_cpi_exact_ci95_equal_mixture": row.get("pfa_cpi_exact_interval95"),
                            "pfa_cpi_ci95_scene_cluster": row.get("pfa_cpi_scene_cluster_bootstrap_ci"),
                            "random_cut_pfa": row.get("random_cut_pfa"),
                            "random_cut_one_sided_cp_upper": row.get("random_cut_one_sided_cp_upper"),
                            "random_cut_false_count": row.get("random_cut_n_false"),
                            "fixed_cut_cp_upper_max": row.get("fixed_cut_cp_upper_max"),
                            "fixed_cut_bonferroni_cp_upper_max": row.get("fixed_cut_bonferroni_cp_upper_max_over_snr_and_cuts"),
                            "fixed_cut_pfa_min_median_max": row.get("fixed_cut_pfa_min_median_max"),
                            "false_candidate_count": candidate.get("false_candidate_count"),
                            "mean_false_candidates_per_cpi": candidate.get("mean_false_candidates_per_cpi"),
                            "candidate_pfa_cpi": candidate.get("pfa_cpi"),
                            "sparse_output_rate_per_nominal_cell": candidate.get("sparse_output_rate_per_nominal_cell"),
                            "valid_cuts_per_scene": row.get("valid_cuts_per_scene"),
                        })
    h0_table = V3 / "h0_verification_table.csv"
    write_csv(h0_table, h0_rows)

    h1_lookup: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    h1_rows: list[dict[str, Any]] = []
    for method in METHODS:
        for mode in MODES:
            for workpoint in WORKPOINTS:
                for stratum_id, row in h1["methods"][method][mode][workpoint].items():
                    key = (method, mode, workpoint, stratum_id)
                    h1_lookup[key] = row
                    h0_mode = h0["methods"]["L3"][method].get(mode, {})
                    h0_workpoint = h0_mode.get(workpoint, {})
                    h0_row = h0_workpoint.get("per_stratum", {}).get(stratum_id, {})
                    h1_rows.append({
                        "experiment_id": "D2-A-R7-UV",
                        "stage": "V3",
                        "level": "L3",
                        "threshold_mode": mode,
                        "workpoint": workpoint,
                        "pfa_unit": "cell" if workpoint.startswith("cell") else "CPI",
                        "target_pfa": TARGET_PFA[workpoint],
                        "threshold_source_level": row.get("threshold_source_level"),
                        "method_id": method,
                        "scenario_id": row.get("scenario_id"),
                        "snr_db": row.get("snr_db"),
                        "n_h1": row.get("n_h1"),
                        "threshold": row.get("threshold"),
                        "h0_verification_pfa_cell_same_stratum": h0_row.get("pfa_cell_pooled"),
                        "h0_verification_pfa_cpi_same_stratum": h0_row.get("pfa_cpi"),
                        "h0_verification_pfa_cpi_exact_ci95": h0_row.get("pfa_cpi_exact_interval95"),
                        "h0_verification_candidate_pfa_cpi": h0_row.get("candidate", {}).get("pfa_cpi"),
                        "candidate_count_mean_per_cpi": row.get("candidate_count_mean"),
                        "pd_any_candidate": row.get("pd_any_candidate", {}).get("rate"),
                        "pd_any_candidate_exact_ci95": row.get("pd_any_candidate", {}).get("exact_interval95"),
                        "target_near_candidate_recall": row.get("target_near_candidate_recall", {}).get("rate"),
                        "target_near_recall_exact_ci95": row.get("target_near_candidate_recall", {}).get("exact_interval95"),
                        "correct_associated_pd": row.get("correct_associated_pd", {}).get("rate"),
                        "correct_associated_pd_exact_ci95": row.get("correct_associated_pd", {}).get("exact_interval95"),
                        "joint_success": row.get("joint_success", {}).get("rate"),
                        "joint_exact_ci95": row.get("joint_success", {}).get("exact_interval95"),
                        "null_output_count": row.get("null_output_count"),
                    })
    h1_detection_table = V3 / "h1_detection_table.csv"
    write_csv(h1_detection_table, h1_rows)

    # Aggregate scene-level top-score, detected-output, association and Joint parameter errors.
    accum: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    scene_rows = 0
    with scene_path.open(newline="", encoding="utf-8") as stream:
        for scene in csv.DictReader(stream):
            scene_rows += 1
            method = scene["method_id"]
            scenario = scene["scenario_id"]
            snr = scene["snr_db"]
            top_range = as_float(scene["top_score_range_error_cells"])
            top_doppler = as_float(scene["top_score_wrapped_doppler_error_hz"])
            for mode in MODES:
                for workpoint in WORKPOINTS:
                    group = (method, mode, workpoint, scenario, snr)
                    if group not in accum:
                        accum[group] = {
                            "n_h1": 0, "all_range_sq": 0.0, "all_doppler_sq": 0.0,
                            "detected_n": 0, "detected_range_sq": 0.0, "detected_doppler_sq": 0.0,
                            "near_n": 0, "near_range_sq": 0.0, "near_doppler_sq": 0.0,
                            "associated_n": 0, "associated_range_sq": 0.0, "associated_doppler_sq": 0.0,
                            "joint_n": 0, "joint_range_sq": 0.0, "joint_doppler_sq": 0.0,
                            "candidate_count_sum": 0,
                        }
                    item = accum[group]
                    item["n_h1"] += 1
                    item["all_range_sq"] += top_range * top_range
                    item["all_doppler_sq"] += top_doppler * top_doppler
                    base = f"{mode}__{workpoint}__"
                    item["candidate_count_sum"] += int(scene[base + "candidate_count"])
                    detected = scene[base + "detected"] == "1"
                    near = scene[base + "target_near_candidate"] == "1"
                    associated = scene[base + "correct_associated"] == "1"
                    joint = scene[base + "joint_success"] == "1"
                    if detected or near or associated or joint:
                        range_col = base + "selected_range_error_cells"
                        doppler_col = base + "selected_wrapped_doppler_error_hz"
                        if scene[range_col] == "" or scene[doppler_col] == "":
                            raise RuntimeError(f"selected parameter error missing for flagged scene: {group}")
                        # Subset membership comes from the frozen thresholded
                        # candidate events. Parameter RMSE uses the common
                        # R7-T continuous estimator recorded by the evaluator
                        # as the top-score errors; the selected_* CSV fields
                        # are the native CUT-grid errors used for association.
                        if detected:
                            add_subset(item, "detected", top_range, top_doppler)
                        if near:
                            add_subset(item, "near", top_range, top_doppler)
                        if associated:
                            add_subset(item, "associated", top_range, top_doppler)
                        if joint:
                            add_subset(item, "joint", top_range, top_doppler)

    parameter_rows: list[dict[str, Any]] = []
    for key, item in sorted(accum.items()):
        method, mode, workpoint, scenario, snr = key
        stratum_id = f"L3|{scenario}|snr={int(float(snr))}"
        summary = h1_lookup[(method, mode, workpoint, stratum_id)]
        if item["n_h1"] != int(summary["n_h1"]):
            raise RuntimeError(f"per-scene count mismatch for {key}")
        observed_counts = {
            "detected_n": int(summary["pd_any_candidate"]["count"]),
            "near_n": int(summary["target_near_candidate_recall"]["count"]),
            "associated_n": int(summary["correct_associated_pd"]["count"]),
            "joint_n": int(summary["joint_success"]["count"]),
        }
        for name, value in observed_counts.items():
            if item[name] != value:
                raise RuntimeError(f"per-scene {name} mismatch for {key}: {item[name]} != {value}")
        all_range = math.sqrt(item["all_range_sq"] / item["n_h1"])
        all_doppler = math.sqrt(item["all_doppler_sq"] / item["n_h1"])
        json_all = summary["all_h1_unthresholded_top_score_parameters"]
        if not (math.isclose(all_range, json_all["range_rmse_cells"], rel_tol=1e-10, abs_tol=1e-10)
                and math.isclose(all_doppler, json_all["doppler_rmse_hz"], rel_tol=1e-10, abs_tol=1e-10)):
            raise RuntimeError(f"all-H1 top-score RMSE mismatch for {key}")
        det_n, det_range, det_doppler = subset_rmse(item, "detected")
        json_detected = summary.get("threshold_detected_h1_parameters")
        if det_n and json_detected is not None:
            if det_n != int(json_detected["n"]) or not (
                math.isclose(det_range, json_detected["range_rmse_cells"], rel_tol=1e-10, abs_tol=1e-10)
                and math.isclose(det_doppler, json_detected["doppler_rmse_hz"], rel_tol=1e-10, abs_tol=1e-10)
            ):
                raise RuntimeError(f"detected-H1 parameter RMSE mismatch for {key}")
        det_summary = {
            "all_h1_top_score_continuous_range_rmse_cells": all_range,
            "all_h1_top_score_continuous_wrapped_doppler_rmse_hz": all_doppler,
            "detected_h1_n": det_n,
            "detected_h1_continuous_range_rmse_cells": det_range,
            "detected_h1_continuous_wrapped_doppler_rmse_hz": det_doppler,
        }
        for prefix, label in (("near", "target_near"), ("associated", "correct_associated"), ("joint", "joint_success")):
            n, range_rmse, doppler_rmse = subset_rmse(item, prefix)
            det_summary[f"{label}_n"] = n
            det_summary[f"{label}_continuous_range_rmse_cells"] = range_rmse
            det_summary[f"{label}_continuous_wrapped_doppler_rmse_hz"] = doppler_rmse
        parameter_rows.append({
            "experiment_id": "D2-A-R7-UV",
            "stage": "V3",
            "level": "L3",
            "threshold_mode": mode,
            "workpoint": workpoint,
            "method_id": method,
            "scenario_id": scenario,
            "snr_db": float(snr),
            "stratum_id": stratum_id,
            "n_h1": item["n_h1"],
            "mean_thresholded_candidate_count": item["candidate_count_sum"] / item["n_h1"],
            **det_summary,
        })
    parameter_table = V3 / "h1_parameter_table.csv"
    write_csv(parameter_table, parameter_rows)

    paired_rows: list[dict[str, Any]] = []
    comparisons = h1["paired_bootstrap_comparisons"]
    for pair, snr_rows in comparisons["pairs"].items():
        for snr, metric_rows in snr_rows.items():
            for metric, result in metric_rows.items():
                if not isinstance(result, dict) or "ci95" not in result:
                    continue
                paired_rows.append({
                    "comparison": pair,
                    "snr_db": snr,
                    "metric": metric,
                    "metric_kind": result.get("metric"),
                    "point_difference": result.get("left_minus_right_point"),
                    "ratio": result.get("left_over_right_point"),
                    "ci95": result.get("ci95"),
                    "scenario_point_differences": result.get("scenario_point_differences"),
                    "replicates": result.get("replicates"),
                    "sampling_unit": result.get("sampling_unit"),
                })
    for pair, metric_rows in comparisons.get("all_h1_parameter_rmse_ratios", {}).items():
        if pair == "scope":
            continue
        for metric, result in metric_rows.items():
            if isinstance(result, dict) and "ci95" in result:
                paired_rows.append({
                    "comparison": pair,
                    "snr_db": "ALL_H1",
                    "metric": metric,
                    "metric_kind": result.get("metric"),
                    "point_difference": None,
                    "ratio": result.get("left_over_right_point"),
                    "ci95": result.get("ci95"),
                    "scenario_point_differences": None,
                    "replicates": result.get("replicates"),
                    "sampling_unit": result.get("sampling_unit"),
                })
    paired_table = V3 / "paired_comparisons_table.csv"
    write_csv(paired_table, paired_rows)

    cal = thresholds["calibration"]
    ver_runtime = h0["runtime"]
    h1_runtime = h1["runtime"]
    # Each method processes the same frozen H0-CAL, H0-VER and H1 counts.
    total_method_cpis = 2 * 49152 + int(h1_runtime["total_h1_cpi"])
    runtime_rows = []
    for method in METHODS:
        score_cal = float(cal["score_seconds"][method])
        score_ver = float(ver_runtime["score_seconds"][method])
        score_h1 = float(h1_runtime["score_seconds"][method])
        post_ver = float(ver_runtime["postprocessing_seconds"][method])
        post_h1 = float(h1_runtime["postprocessing_seconds"][method])
        runtime_rows.append({
            "experiment_id": "D2-A-R7-UV",
            "stage": "V3",
            "method_id": method,
            "scored_cpi_count": total_method_cpis,
            "score_h0_cal_seconds": score_cal,
            "score_h0_ver_seconds": score_ver,
            "score_h1_dev_seconds": score_h1,
            "score_total_seconds": score_cal + score_ver + score_h1,
            "post_h0_ver_seconds": post_ver,
            "post_h1_dev_seconds": post_h1,
            "post_total_seconds": post_ver + post_h1,
            "score_ms_per_cpi": 1000.0 * (score_cal + score_ver + score_h1) / total_method_cpis,
            "score_plus_post_ms_per_cpi": 1000.0 * (score_cal + score_ver + score_h1 + post_ver + post_h1) / total_method_cpis,
            "shared_generator_seconds": float(cal["generator_seconds"]) + float(ver_runtime["generator_seconds"]) + float(h1_runtime["generator_seconds"]),
            "full_run_wall_seconds": float(run["wall_seconds"]),
            "cuda_peak_allocated_bytes": int(run["cuda_peak_allocated_bytes"]),
            "cuda_peak_reserved_bytes": int(run["cuda_peak_reserved_bytes"]),
            "timing_boundary": "Method score time includes the registered frontend/readout and input transfer; post includes threshold/candidate processing and H1 parameter estimation; excludes shared generation, disk I/O and full-system latency.",
        })
    runtime_table = V3 / "runtime_cost_table.csv"
    write_csv(runtime_table, runtime_rows)

    expected_h1_rows = int(h1_runtime["total_h1_cpi"]) * len(METHODS)
    if scene_rows != expected_h1_rows:
        raise RuntimeError(f"H1 scene-table row count {scene_rows} != expected {expected_h1_rows}")
    if len(h1_rows) != len(METHODS) * len(MODES) * len(WORKPOINTS) * 9:
        raise RuntimeError(f"unexpected H1 summary rows: {len(h1_rows)}")
    if len(parameter_rows) != len(h1_rows):
        raise RuntimeError("parameter/detection table row counts differ")

    sources = (run_path, thresholds_path, h0_path, h1_path, scene_path)
    outputs = (h0_table, h1_detection_table, parameter_table, paired_table, runtime_table)
    validation = {
        "status": "passed",
        "stage": "V3",
        "protocol_version": run["protocol_version"],
        "run_git_commit": run["git_commit"],
        "identity_manifest_sha256": run["identity_manifest_sha256"],
        "implementation_manifest_sha256": run["implementation_manifest_sha256"],
        "implementation_amendment": run.get("implementation_amendment"),
        "completed_stages": run["completed_stages"],
        "h0_calibration_counts_by_level": cal["sample_count_by_level"],
        "h1_development_cpi_count": int(h1_runtime["total_h1_cpi"]),
        "h1_per_scene_table_rows": scene_rows,
        "h0_parity": ver_runtime["parity_gate"],
        "h1_parity": h1_runtime["parity_gate"],
        "h0_calibration_parity": cal["frontend_parity_gate"],
        "h1_counts_and_top_score_parameter_rmse_crosschecked_against_summary": True,
        "h1_detection_summary_rows": len(h1_rows),
        "h1_parameter_summary_rows": len(parameter_rows),
        "h0_summary_rows": len(h0_rows),
        "paired_comparison_rows": len(paired_rows),
        "migration_gate": h1["migration_gate"],
        "iq_persisted": False,
        "calibration_score_scratch_bytes": int(cal["score_scratch_bytes"]),
        "calibration_score_scratch_removed": bool(cal["score_scratch_removed"]),
        "source_sha256": {p.name: sha256(p) for p in sources},
        "table_sha256": {p.name: sha256(p) for p in outputs},
        "table_rows": {
            h0_table.name: len(h0_rows),
            h1_detection_table.name: len(h1_rows),
            parameter_table.name: len(parameter_rows),
            paired_table.name: len(paired_rows),
            runtime_table.name: len(runtime_rows),
        },
    }
    (V3 / "summary_validation.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": validation["status"], "rows": validation["table_rows"], "scene_rows": scene_rows}, sort_keys=True))


if __name__ == "__main__":
    main()
