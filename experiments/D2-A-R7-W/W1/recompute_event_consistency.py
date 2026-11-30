#!/usr/bin/env python3
"""Recompute U5/V3 event quadrants from frozen per-scene output rows."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "experiments/D2-A-R7-W/W1/event_consistency_summary.csv"
U5 = ROOT / "experiments/D2-A-R7-UV/U5/h1_scene_results.csv"
V3 = ROOT / "experiments/D2-A-R7-UV/V3/h1_scene_results.csv"
U5_METRICS = ROOT / "experiments/D2-A-R7-UV/U5/h1_development_metrics.json"
V3_METRICS = ROOT / "experiments/D2-A-R7-UV/V3/h1_development_metrics.json"
MODES = ("L1_TRANSFER", "L2_RECALIBRATED", "L3_RECALIBRATED")
WORKPOINTS = ("cell_pfa_1e-2", "cell_pfa_1e-3", "cpi_pfa_0.01")


def bit(row: dict[str, str], name: str) -> int:
    value = row[name]
    if value not in {"0", "1"}:
        raise ValueError(f"{name} must be binary, got {value!r}")
    return int(value)


def add(group, *, scene_id, detected, near, associated, joint):
    if scene_id in group["scene_ids"]:
        raise ValueError(f"duplicate scene in event group: {scene_id}")
    group["scene_ids"].add(scene_id)
    group["n"] += 1
    group["detected"] += detected
    group["near"] += near
    group["associated"] += associated
    group["joint"] += joint
    group["both"] += associated and joint
    group["association_only"] += associated and not joint
    group["joint_only"] += joint and not associated
    group["neither"] += not associated and not joint
    group["assoc_implies_near_fail"] += associated and not near
    group["joint_without_detection"] += joint and not detected


def empty_group():
    return {k: 0 for k in ("n", "detected", "near", "associated", "joint", "both", "association_only", "joint_only", "neither", "assoc_implies_near_fail", "joint_without_detection")} | {"scene_ids": set()}


def check_u5(group, metrics, method, workpoint, snr):
    s = metrics["methods"][method][workpoint][snr]
    expected = {
        "n": int(s["n_h1"]),
        "detected": int(s["detected_cpi_count"]),
        "near": int(s["target_near_candidate_count"]),
        "associated": int(s["correct_associated_detection_count"]),
        "joint": int(s["parameter_errors"]["joint_success_count"]),
        "neither": int(s["n_h1"] - s["correct_associated_detection_count"] - (s["parameter_errors"]["joint_success_count"] - group["both"] - group["association_only"])),
    }
    for key in ("n", "detected", "near", "associated", "joint"):
        if group[key] != expected[key]:
            raise ValueError(f"U5 archived summary mismatch {method}/{workpoint}/{snr}/{key}: {group[key]} != {expected[key]}")


def check_v3(group, metrics, method, mode, workpoint, level, scenario, snr):
    stratum = f"{level}|{scenario}|snr={int(float(snr))}"
    s = metrics["methods"][method][mode][workpoint][stratum]
    expected = {
        "n": int(s["n_h1"]),
        "detected": int(s["pd_any_candidate"]["count"]),
        "near": int(s["target_near_candidate_recall"]["count"]),
        "associated": int(s["correct_associated_pd"]["count"]),
        "joint": int(s["joint_success"]["count"]),
    }
    for key, value in expected.items():
        if group[key] != value:
            raise ValueError(f"V3 archived summary mismatch {method}/{mode}/{workpoint}/{stratum}/{key}: {group[key]} != {value}")


def main():
    u_metrics = json.loads(U5_METRICS.read_text(encoding="utf-8"))
    v_metrics = json.loads(V3_METRICS.read_text(encoding="utf-8"))
    groups = defaultdict(empty_group)
    u_rows = 0
    with U5.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            u_rows += 1
            detected = bit(row, "detected")
            near = bit(row, "target_near_candidate")
            associated = bit(row, "top_candidate_correct")
            joint = bit(row, "joint_success")
            if (int(row["candidate_count"]) > 0) != bool(detected):
                raise ValueError("U5 candidate_count/detected mismatch")
            if (associated or near or joint) and not detected:
                raise ValueError("U5 event without threshold-selected candidate")
            if detected and (not row["selected_range_index"] or not row["selected_doppler_index"]):
                raise ValueError("U5 detected row lacks selected native indices")
            if not detected and (row["native_range_error_cells"] or row["native_wrapped_doppler_error_hz"]):
                raise ValueError("U5 null output has selected native errors")
            key = ("U5", "L1", "L1_AWGN", row["method_id"], "L1_CALIBRATED", row["workpoint"], row["snr_db"])
            add(groups[key], scene_id=row["scene_id"], detected=detected, near=near, associated=associated, joint=joint)
    if u_rows != 73728:
        raise ValueError(f"unexpected U5 row count {u_rows}")
    for key, g in groups.items():
        _, _, _, method, _, wp, snr = key
        check_u5(g, u_metrics, method, wp, snr)

    v_rows = 0
    with V3.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            v_rows += 1
            for mode in MODES:
                for wp in WORKPOINTS:
                    prefix = f"{mode}__{wp}__"
                    det = bit(row, prefix + "detected")
                    near = bit(row, prefix + "target_near_candidate")
                    associated = bit(row, prefix + "correct_associated")
                    joint = bit(row, prefix + "joint_success")
                    candidate_count = int(row[prefix + "candidate_count"])
                    if (candidate_count > 0) != bool(det):
                        raise ValueError("V3 candidate_count/detected mismatch")
                    if (associated or near or joint) and not det:
                        raise ValueError("V3 event without threshold-selected candidate")
                    if det and (not row[prefix + "selected_range_error_cells"] or not row[prefix + "selected_wrapped_doppler_error_hz"]):
                        raise ValueError("V3 detected row lacks selected native errors")
                    if not det and (row[prefix + "selected_range_error_cells"] or row[prefix + "selected_wrapped_doppler_error_hz"]):
                        raise ValueError("V3 null output has selected native errors")
                    key = ("V3", row["level"], row["scenario_id"], row["method_id"], mode, wp, row["snr_db"])
                    add(groups[key], scene_id=row["scene_id"], detected=det, near=near, associated=associated, joint=joint)
    if v_rows != 110592:
        raise ValueError(f"unexpected V3 row count {v_rows}")
    for key, g in groups.items():
        if key[0] == "V3":
            _, level, scenario, method, mode, wp, snr = key
            check_v3(g, v_metrics, method, mode, wp, level, scenario, snr)

    fields = ["stage", "level", "scenario", "method", "threshold_mode", "workpoint", "snr_db", "n_h1", "any_candidate_count", "target_near_candidate_count", "correct_associated_count", "joint_success_count", "both_count", "association_only_count", "joint_only_count", "neither_count", "association_only_rate", "joint_only_rate", "quadrant_sum", "quadrant_sum_matches_n", "association_implies_near", "joint_implies_detection", "event_relation"]
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for key, g in sorted(groups.items()):
            stage, level, scenario, method, mode, wp, snr = key
            n = g["n"]
            qsum = g["both"] + g["association_only"] + g["joint_only"] + g["neither"]
            writer.writerow({
                "stage": stage, "level": level, "scenario": scenario, "method": method,
                "threshold_mode": mode, "workpoint": wp, "snr_db": snr, "n_h1": n,
                "any_candidate_count": g["detected"], "target_near_candidate_count": g["near"],
                "correct_associated_count": g["associated"], "joint_success_count": g["joint"],
                "both_count": g["both"], "association_only_count": g["association_only"],
                "joint_only_count": g["joint_only"], "neither_count": g["neither"],
                "association_only_rate": f"{g['association_only']/n:.10f}",
                "joint_only_rate": f"{g['joint_only']/n:.10f}",
                "quadrant_sum": qsum, "quadrant_sum_matches_n": str(qsum == n).lower(),
                "association_implies_near": str(g["assoc_implies_near_fail"] == 0).lower(),
                "joint_implies_detection": str(g["joint_without_detection"] == 0).lower(),
                "event_relation": "non_nested_observed" if g["association_only"] and g["joint_only"] else ("joint_only_observed" if g["joint_only"] else ("association_only_observed" if g["association_only"] else "equal_on_this_stratum")),
            })
    print(f"U5 rows={u_rows}; V3 rows={v_rows}; groups={len(groups)}; JSON summary counts matched; wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
