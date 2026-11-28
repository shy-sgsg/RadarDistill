#!/usr/bin/env python3
"""Build the frozen R7-UV U6 tables and scientific figures from U4/U5 records."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from radardistill.d2a_dense_detection import physical_grid  # noqa: E402

EXPERIMENT = ROOT / "experiments/D2-A-R7-UV"
U4 = EXPERIMENT / "U4"
U5 = EXPERIMENT / "U5"
OUT = EXPERIMENT / "U6"
METHODS = ("B0", "B1", "U-RawDense", "U-FFTDense")
WORKPOINTS = ("cell_pfa_1e-2", "cell_pfa_1e-3", "cpi_pfa_0.01")
SNRS = ("-10.0", "0.0", "10.0")
PAIRS = (
    "U-FFTDense minus B1",
    "U-RawDense minus B0",
    "U-FFTDense minus U-RawDense",
    "U-RawDense minus B1",
    "U-FFTDense minus B0",
    "B1 minus B0",
)
COLORS = {"B0": "#4c78a8", "B1": "#f58518", "U-RawDense": "#54a24b", "U-FFTDense": "#e45756"}
MARKERS = {"cell_pfa_1e-2": "o", "cell_pfa_1e-3": "s", "cpi_pfa_0.01": "^"}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"refusing to write an empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def as_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def safe_float(value: Any) -> float | str:
    if value is None:
        return ""
    return float(value)


def build_training_table(checkpoints: dict[str, Any]) -> list[dict[str, Any]]:
    static = {
        "B0": ("traditional detector", "single-channel FFT peak", "raw three-channel complex IQ", "channel-0 native FFT and power"),
        "B1": ("traditional detector", "three-channel FFT plus CA-CFAR", "raw three-channel complex IQ", "native FFT, noncoherent channel power sum, CA-CFAR"),
        "U-RawDense": ("learned detector", "width-32 Raw-IQ Dense TCN", "six real/imaginary planes", "none; learned raw-IQ mapping"),
        "U-FFTDense": ("learned detector", "width-32 FFT-feature Dense CNN", "complex IQ to fixed log1p power RD map", "native FFT and noncoherent channel power sum"),
    }
    rows: list[dict[str, Any]] = []
    for method in METHODS:
        role, architecture, input_rep, physics = static[method]
        if method in checkpoints["models"]:
            record = checkpoints["models"][method]
            rows.append({
                "model_id": method, "model_role": role, "architecture": architecture,
                "input_representation": input_rep, "fixed_physics_operator": physics,
                "parameter_count": record["parameter_count"], "training_seed": record["training_seed"],
                "batch_order_seed": record["order_seed"], "optimizer_updates": record["optimizer_updates"],
                "training_scene_count": record["unique_training_paired_scenes"],
                "training_exposure": record["paired_scene_exposures"],
                "effective_batch_cpi": record["effective_batch_cpi"],
                "learning_rate_schedule": record["learning_rate_schedule"],
                "best_update": record["best_update"],
                "gpu_peak_memory_bytes": record["gpu_peak_allocated_bytes_observed_at_validation"],
                "training_wall_seconds": record["training_wall_seconds"],
                "checkpoint_sha256": record["checkpoints"]["best"]["sha256"],
            })
        else:
            rows.append({
                "model_id": method, "model_role": role, "architecture": architecture,
                "input_representation": input_rep, "fixed_physics_operator": physics,
                "parameter_count": 0, "training_seed": "NOT_APPLICABLE",
                "batch_order_seed": "NOT_APPLICABLE", "optimizer_updates": 0,
                "training_scene_count": 0, "training_exposure": 0,
                "effective_batch_cpi": "NOT_APPLICABLE", "learning_rate_schedule": "NOT_APPLICABLE",
                "best_update": "NOT_APPLICABLE", "gpu_peak_memory_bytes": "NOT_APPLICABLE",
                "training_wall_seconds": 0.0, "checkpoint_sha256": "NOT_APPLICABLE",
            })
    return rows


def build_h0_table(h0: dict[str, Any], thresholds: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for method in METHODS:
        for wp in WORKPOINTS:
            summary = h0["methods"][method][wp]
            pooled = summary["pooled"]
            threshold_record = thresholds["workpoints"][method][wp]
            for snr in SNRS:
                per = summary["per_snr"][snr]
                candidate = per["candidate"]
                rows.append({
                    "method_id": method, "workpoint": wp, "snr_db": float(snr),
                    "threshold": threshold_record["threshold"],
                    "threshold_tie_count_cal": threshold_record["calibration_threshold_tie_count"],
                    "n_h0_snr": per["n_h0_scenes"],
                    "valid_cut_count_snr": per["valid_cut_count"],
                    "pfa_cell_snr": per.get("pfa_cell_pooled", ""),
                    "pfa_cell_snr_scene_bootstrap_ci95": as_json(per.get("pfa_cell_scene_cluster_bootstrap_ci")),
                    "pfa_cpi_snr": per["pfa_cpi"],
                    "pfa_cpi_snr_exact_ci95": as_json(per.get("pfa_cpi_exact_interval95")),
                    "false_cpi_count_snr": per["false_cpi_count"],
                    "pfa_cell_pooled": pooled.get("pfa_cell_pooled", ""),
                    "pfa_cell_pooled_scene_bootstrap_ci95": as_json(pooled.get("pfa_cell_scene_cluster_bootstrap_ci")),
                    "pfa_cpi_pooled": pooled["pfa_cpi"],
                    "pfa_cpi_pooled_exact_mixture_ci95": as_json(pooled.get("pfa_cpi_exact_equal_weight_mixture_interval95")),
                    "pfa_cpi_pooled_scene_bootstrap_ci95": as_json(pooled.get("pfa_cpi_scene_cluster_bootstrap_ci")),
                    "n_h0_pooled": pooled["n_h0_scenes"],
                    "false_cpi_count_pooled": pooled["false_cpi_count"],
                    "mean_false_candidates_per_cpi_snr": candidate["mean_false_candidates_per_cpi"],
                    "false_candidate_count_snr": candidate["false_candidate_count"],
                    "random_cut_pfa_snr": per.get("random_cut_pfa", ""),
                    "random_cut_exact_ci95_snr": as_json(per.get("random_cut_exact_interval95")),
                    "fixed_cut_pfa_min_median_max_snr": as_json(per.get("fixed_cut_pfa_min_median_max")),
                    "fixed_cut_familywise_cp_upper_snr": per.get("fixed_cut_bonferroni_cp_upper_max_over_snr_and_cuts", ""),
                    "threshold_comparison": pooled["threshold_comparison"],
                })
    return rows


def build_detection_table(h1: dict[str, Any], h0: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    target_by_wp = {"cell_pfa_1e-2": ("cell", 0.01), "cell_pfa_1e-3": ("cell", 0.001), "cpi_pfa_0.01": ("CPI", 0.01)}
    for method in METHODS:
        for wp in WORKPOINTS:
            unit, target = target_by_wp[wp]
            for snr in SNRS:
                x = h1["methods"][method][wp][snr]
                h0s = h0["methods"][method][wp]["per_snr"][snr]
                rows.append({
                    "method_id": method, "workpoint": wp, "threshold_unit": unit,
                    "target_pfa": target, "snr_db": float(snr), "threshold": x["threshold"],
                    "n_h0": h0s["n_h0_scenes"], "pfa_cpi_h0": h0s["pfa_cpi"],
                    "pfa_cpi_h0_exact_ci95": as_json(h0s.get("pfa_cpi_exact_interval95")),
                    "pfa_cell_h0": h0s.get("pfa_cell_pooled", ""),
                    "pfa_cell_h0_cluster_ci95": as_json(h0s.get("pfa_cell_scene_cluster_bootstrap_ci")),
                    "false_cpi_h0": h0s["false_cpi_count"],
                    "mean_false_candidates_per_cpi_h0": h0s["candidate"]["mean_false_candidates_per_cpi"],
                    "n_h1": x["n_h1"], "detected_h1_count": x["detected_cpi_count"],
                    "pd_any_candidate": x["pd_any_candidate"],
                    "target_near_recall": x["target_near_candidate_recall"],
                    "target_near_recall_ci95": as_json(x["target_near_candidate_recall_exact_ci95"]),
                    "correct_associated_pd": x["correct_associated_pd"],
                    "correct_associated_pd_ci95": as_json(x["correct_associated_pd_exact_ci95"]),
                    "joint_success": x["parameter_errors"]["joint_success"],
                    "joint_success_ci95": as_json(x["parameter_errors"]["joint_success_ci95"]),
                    "mean_local_peak_candidates": x["candidate_count_mean"],
                    "null_output_count": x["null_output_count"],
                })
    return rows


def build_parameter_table(h1: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for method in METHODS:
        for wp in WORKPOINTS:
            for snr in SNRS:
                x = h1["methods"][method][wp][snr]
                err = x["parameter_errors"]
                all_h1, detected = err["all_h1"], err["detected_h1"]
                rows.append({
                    "method_id": method, "workpoint": wp, "snr_db": float(snr),
                    "n_h1_all": all_h1["n"], "n_h1_detected": detected["n"],
                    "range_rmse_all_h1_cells": all_h1["range_rmse_cells"],
                    "range_mae_all_h1_cells": all_h1["range_mae_cells"],
                    "range_bias_all_h1_cells": all_h1["range_error_cells"]["bias"],
                    "range_p95_abs_all_h1_cells": all_h1["range_error_cells"]["p95_abs_error"],
                    "range_rmse_detected_cells": detected["range_rmse_cells"],
                    "range_mae_detected_cells": detected["range_mae_cells"],
                    "doppler_rmse_all_h1_hz": all_h1["doppler_rmse_hz"],
                    "doppler_mae_all_h1_hz": all_h1["doppler_mae_hz"],
                    "doppler_bias_all_h1_hz": all_h1["doppler_error_hz"]["bias"],
                    "doppler_p95_abs_all_h1_hz": all_h1["doppler_error_hz"]["p95_abs_error"],
                    "doppler_rmse_detected_hz": detected["doppler_rmse_hz"],
                    "doppler_mae_detected_hz": detected["doppler_mae_hz"],
                    "joint_success": err["joint_success"], "joint_success_ci95": as_json(err["joint_success_ci95"]),
                    "wrong_range_gate_rate_among_selected": x["wrong_range_gate_rate_among_selected"],
                    "wrong_doppler_gate_rate_among_selected": x["wrong_doppler_gate_rate_among_selected"],
                    "wrong_doppler_native_cell_rate_among_selected": x["wrong_doppler_native_cell_rate_among_selected"],
                })
    return rows


def build_pairwise_table(h1: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for wp in WORKPOINTS:
        for snr in SNRS:
            contrasts = h1["paired_bootstrap_comparisons"][wp][snr]
            for pair in PAIRS:
                for metric, value in contrasts[pair].items():
                    interval = value["ci95"]
                    rows.append({
                        "workpoint": wp, "snr_db": float(snr), "comparison": pair,
                        "metric": metric, "metric_kind": value["metric"],
                        "left_minus_right_point": value.get("left_minus_right_point"),
                        "left_over_right_point": value.get("left_over_right_point"),
                        "ci95_lower": interval[0], "ci95_upper": interval[1],
                        "replicates": value["replicates"], "seed": value["seed"],
                        "percentile_method": value["percentile_method"],
                    })
    return rows


def build_cost_table(runtime: dict[str, Any]) -> list[dict[str, Any]]:
    cpi_count = int(runtime["total_cpi_scored_by_method"])
    score, post = runtime["score_seconds"], runtime["postprocessing_seconds"]
    rows: list[dict[str, Any]] = []
    for method in METHODS:
        score_by_stage = {stage: float(values.get(method, 0.0)) for stage, values in score.items()}
        post_by_stage = {stage: float(values.get(method, 0.0)) for stage, values in post.items()}
        score_total = sum(score_by_stage.values())
        post_total = sum(post_by_stage.values())
        rows.append({
            "method_id": method, "scored_cpi_count": cpi_count,
            "score_h0_cal_seconds": score_by_stage.get("H0-CAL", 0.0),
            "score_h0_ver_seconds": score_by_stage.get("H0-VER", 0.0),
            "score_h1_dev_seconds": score_by_stage.get("H1-DEV", 0.0),
            "score_total_seconds": score_total,
            "post_h0_ver_seconds": post_by_stage.get("H0-VER", 0.0),
            "post_h1_dev_seconds": post_by_stage.get("H1-DEV", 0.0),
            "post_total_seconds": post_total,
            "score_ms_per_cpi": 1000.0 * score_total / cpi_count,
            "score_plus_post_ms_per_cpi": 1000.0 * (score_total + post_total) / cpi_count,
            "stage_wall_h0_cal_seconds": runtime["stage_wall_seconds"].get("H0-CAL", 0.0),
            "stage_wall_h0_ver_seconds": runtime["stage_wall_seconds"].get("H0-VER", 0.0),
            "stage_wall_h1_dev_seconds": runtime["stage_wall_seconds"].get("H1-DEV", 0.0),
            "timing_boundary": runtime["timing_boundary"],
        })
    return rows


def figure_pd(h1: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), sharey=True)
    for ax, wp in zip(axes, WORKPOINTS):
        for method in METHODS:
            vals, low, high = [], [], []
            for snr in SNRS:
                x = h1["methods"][method][wp][snr]
                value = x["correct_associated_pd"]
                ci = x["correct_associated_pd_exact_ci95"]
                vals.append(value); low.append(value - ci[0]); high.append(ci[1] - value)
            ax.errorbar([-10, 0, 10], vals, yerr=np.array([low, high]), color=COLORS[method], marker="o", capsize=3, label=method)
        ax.set_title(wp); ax.set_xlabel("SNR (dB)"); ax.set_xticks([-10, 0, 10]); ax.grid(alpha=.25)
    axes[0].set_ylabel("Correctly associated detection probability")
    axes[-1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("U5 target-associated Pd by SNR (exact 95% binomial intervals)")
    fig.tight_layout()
    fig.savefig(OUT / "figure_01_pd_by_snr.png", dpi=180)
    plt.close(fig)


def figure_pfa(h0: dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    for wp in WORKPOINTS:
        for method in METHODS:
            x = h0["methods"][method][wp]["pooled"]
            xp = float(x["pfa_cell_pooled"])
            yp = float(x["pfa_cpi"])
            xci = x.get("pfa_cell_scene_cluster_bootstrap_ci", [xp, xp])
            yci = x.get("pfa_cpi_exact_equal_weight_mixture_interval95", [yp, yp])
            ax.errorbar(xp, yp, xerr=[[xp - xci[0]], [xci[1] - xp]], yerr=[[yp - yci[0]], [yci[1] - yp]],
                        marker=MARKERS[wp], color=COLORS[method], capsize=2, linestyle="none")
    ax.axvline(0.01, color="black", linestyle="--", linewidth=1, label="cell target 0.01")
    ax.axvline(0.001, color="gray", linestyle=":", linewidth=1, label="cell target 0.001")
    ax.axhline(0.01, color="black", linestyle="-.", linewidth=1, label="CPI target 0.01")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Pooled H0 cell Pfa (scene-cluster 95% CI)")
    ax.set_ylabel("Pooled H0 CPI Pfa (exact-mixture 95% CI)")
    ax.set_title("Cell and CPI false-alarm rates across frozen workpoints")
    method_handles = [plt.Line2D([0],[0],marker="o",color=COLORS[m],linestyle="none",label=m) for m in METHODS]
    work_handles = [plt.Line2D([0],[0],marker=MARKERS[w],color="black",linestyle="none",label=w) for w in WORKPOINTS]
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(method_handles + work_handles + handles[-3:], [h.get_label() for h in method_handles + work_handles + handles[-3:]], fontsize=7, frameon=False, loc="best")
    ax.grid(which="both", alpha=.2)
    fig.tight_layout(); fig.savefig(OUT / "figure_02_cell_vs_cpi_pfa.png", dpi=180); plt.close(fig)


def figure_snr_pfa(h0: dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    positions = np.arange(3, dtype=float)
    offsets = np.linspace(-.24, .24, len(METHODS))
    for method, offset in zip(METHODS, offsets):
        values, low, high = [], [], []
        for snr in SNRS:
            x = h0["methods"][method]["cpi_pfa_0.01"]["per_snr"][snr]
            value = x["pfa_cpi"]; ci = x["pfa_cpi_exact_interval95"]
            values.append(value); low.append(value - ci[0]); high.append(ci[1] - value)
        ax.errorbar(positions + offset, values, yerr=np.array([low, high]), color=COLORS[method], marker="o", capsize=3, label=method)
    ax.axhline(.01, color="black", linestyle="--", label="pooled nominal CPI Pfa=0.01")
    ax.set_xticks(positions, ["−10", "0", "+10"]); ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("H0 CPI Pfa at one pooled global threshold")
    ax.set_title("Per-SNR false-alarm rates under the pooled CPI threshold")
    ax.set_ylim(bottom=0); ax.grid(alpha=.25); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "figure_03_fixed_threshold_snr_pfa.png", dpi=180); plt.close(fig)


def figure_parameter(h1: dict[str, Any], field_all: str, field_detected: str, ylabel: str, filename: str, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.7), sharex=True)
    for method in METHODS:
        for ax, field, linestyle, label in ((axes[0], field_all, "-", "all H1"), (axes[1], field_detected, "--", "detected subset")):
            values = [h1["methods"][method]["cpi_pfa_0.01"][s]["parameter_errors"]["all_h1" if field == field_all else "detected_h1"][field] for s in SNRS]
            ax.plot([-10, 0, 10], values, color=COLORS[method], linestyle=linestyle, marker="o", label=f"{method}: {label}")
            ax.set_xticks([-10, 0, 10]); ax.set_xlabel("SNR (dB)"); ax.grid(alpha=.25)
    axes[0].set_ylabel(ylabel); axes[0].set_title("All H1 denominator")
    axes[1].set_title("Detected H1 subset")
    axes[1].legend(frameon=False, fontsize=7)
    fig.suptitle(title + " (CPI-Pfa 0.01 threshold)")
    fig.tight_layout(); fig.savefig(OUT / filename, dpi=180); plt.close(fig)


def figure_joint(h1: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), sharey=True)
    for ax, wp in zip(axes, WORKPOINTS):
        for method in METHODS:
            values, low, high = [], [], []
            for snr in SNRS:
                e = h1["methods"][method][wp][snr]["parameter_errors"]
                value=e["joint_success"]; ci=e["joint_success_ci95"]
                values.append(value); low.append(value-ci[0]); high.append(ci[1]-value)
            ax.errorbar([-10,0,10],values,yerr=np.array([low,high]),color=COLORS[method],marker="o",capsize=3,label=method)
        ax.set_title(wp); ax.set_xticks([-10,0,10]); ax.set_xlabel("SNR (dB)"); ax.grid(alpha=.25)
    axes[0].set_ylabel("Joint success (null output is failure)")
    axes[-1].legend(frameon=False,fontsize=8)
    fig.suptitle("Joint detection and continuous-estimation success (95% exact intervals)")
    fig.tight_layout(); fig.savefig(OUT / "figure_06_joint_by_snr.png",dpi=180); plt.close(fig)


def figure_paired(h1: dict[str, Any]) -> None:
    pairs=PAIRS
    values=[]; lower=[]; upper=[]
    for pair in pairs:
        item=h1["paired_bootstrap_comparisons"]["cpi_pfa_0.01"]["-10.0"][pair]["correct"]
        point=item["left_minus_right_point"]; ci=item["ci95"]
        values.append(point); lower.append(point-ci[0]); upper.append(ci[1]-point)
    fig,ax=plt.subplots(figsize=(10,5.3))
    y=np.arange(len(pairs))
    colors=[COLORS[p.split(" minus ")[0]] for p in pairs]
    ax.errorbar(values,y,xerr=np.array([lower,upper]),fmt="none",ecolor="black",capsize=4)
    ax.scatter(values,y,c=colors,s=48,zorder=3)
    ax.axvline(0,color="black",linestyle="--",linewidth=1)
    ax.axvline(.02,color="gray",linestyle=":",linewidth=1,label="frozen +0.02 exploration gate")
    ax.set_yticks(y,pairs); ax.invert_yaxis(); ax.set_xlabel("Paired difference in correct-associated Pd (95% scene-bootstrap CI)")
    ax.set_title("All six paired comparisons at −10 dB, pooled CPI-Pfa 0.01 workpoint")
    ax.grid(axis="x",alpha=.25); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "figure_07_paired_gain_ci.png",dpi=180); plt.close(fig)


def figure_score_maps(h1: dict[str, Any], source_config: dict[str, Any]) -> None:
    arrays=np.load(U5/"h1_representative_scores.npz",allow_pickle=False)
    grid=physical_grid(source_config)
    norms={}
    for method in METHODS:
        samples=np.concatenate([arrays[f"score__{method}__{snr}"].ravel() for snr in SNRS])
        lo,hi=np.percentile(samples,[1,99.5])
        norms[method]=(float(lo),float(hi if hi>lo else lo+1.0))
    fig,axes=plt.subplots(3,4,figsize=(15,9))
    df=float(grid.doppler_axis_hz[1]-grid.doppler_axis_hz[0])
    extent=[float(grid.range_axis_cell[0]-.5),float(grid.range_axis_cell[-1]+.5),float(grid.doppler_axis_hz[0]-df/2),float(grid.doppler_axis_hz[-1]+df/2)]
    for row,snr in enumerate(SNRS):
        meta=h1["representative_score_maps"]["scenes"][snr]
        for col,method in enumerate(METHODS):
            ax=axes[row,col]
            lo,hi=norms[method]
            raw=arrays[f"score__{method}__{snr}"]
            display=np.clip((raw-lo)/(hi-lo),0.0,1.0)
            ax.imshow(display,origin="lower",aspect="auto",extent=extent,cmap="magma",vmin=0.0,vmax=1.0)
            ax.scatter(meta["truth_range_cell"],meta["truth_doppler_hz"],marker="*",s=56,c="cyan",edgecolors="black",linewidths=.5)
            ax.set_title(f"{method} | {snr} dB",fontsize=9)
            if col==0: ax.set_ylabel("Doppler (Hz)")
            if row==2: ax.set_xlabel("Range cell")
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    fig.subplots_adjust(left=.065,right=.90,bottom=.08,top=.91,wspace=.20,hspace=.28)
    cax=fig.add_axes([.925,.16,.018,.68])
    sm=ScalarMappable(norm=Normalize(0.0,1.0),cmap="magma")
    fig.colorbar(sm,cax=cax,label="within-method 1–99.5 percentile score scale")
    fig.suptitle("Registered H1-DEV representative score maps; cyan star is continuous truth")
    fig.savefig(OUT/"figure_08_representative_score_maps.png",dpi=180)
    plt.close(fig)
    arrays.close()

def figure_h0_distribution() -> None:
    counts=np.load(U5/"h0_verification_counts.npz",allow_pickle=False)
    fig,axes=plt.subplots(1,3,figsize=(14,4.7),sharey=True)
    categories=("0 candidates","1 candidate","2+ candidates")
    colors=("#9ecae9","#4292c6","#084594")
    for ax,snr in zip(axes,SNRS):
        bottoms=np.zeros(len(METHODS))
        for index,(label,color) in enumerate(zip(categories,colors)):
            vals=[]
            for method in METHODS:
                a=counts[f"candidate__{method}__cpi_pfa_0.01__{snr}"]
                if index==0: vals.append(float(np.mean(a==0)))
                elif index==1: vals.append(float(np.mean(a==1)))
                else: vals.append(float(np.mean(a>=2)))
            ax.bar(np.arange(len(METHODS)),vals,bottom=bottoms,color=color,label=label)
            bottoms+=np.asarray(vals)
        ax.set_title(f"{snr} dB"); ax.set_xticks(np.arange(len(METHODS)),METHODS,rotation=25,ha="right"); ax.grid(axis="y",alpha=.2)
        ax.set_ylim(0,1)
    axes[0].set_ylabel("Fraction of H0 CPIs")
    axes[-1].legend(frameon=False,fontsize=8)
    fig.suptitle("H0 pure-noise false local-peak count at pooled CPI-Pfa 0.01 thresholds")
    fig.tight_layout(); fig.savefig(OUT/"figure_09_h0_false_candidate_distribution.png",dpi=180); plt.close(fig)
    counts.close()


def figure_cost(h1: dict[str, Any], runtime: dict[str, Any], training: dict[str, Any]) -> None:
    cost={r["method_id"]:r for r in build_cost_table(runtime)}
    fig,ax=plt.subplots(figsize=(8.2,6.0))
    for method in METHODS:
        x=cost[method]["score_plus_post_ms_per_cpi"]
        y=h1["methods"][method]["cpi_pfa_0.01"]["-10.0"]["correct_associated_pd"]
        ci=h1["methods"][method]["cpi_pfa_0.01"]["-10.0"]["correct_associated_pd_exact_ci95"]
        params=training[method]["parameter_count"]
        size=70 if params==0 else 70+20*np.log10(params)
        ax.errorbar(x,y,yerr=[[y-ci[0]],[ci[1]-y]],fmt="none",ecolor=COLORS[method],capsize=3)
        ax.scatter(x,y,s=size,color=COLORS[method],label=f"{method} ({params:,} params)")
        ax.annotate(method,(x,y),xytext=(5,5),textcoords="offset points",fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel("Score + postprocessing time (ms/CPI; simulator excluded)")
    ax.set_ylabel("−10 dB correct-associated Pd")
    ax.set_title("Primary task result and measured inference workload cost")
    ax.grid(which="both",alpha=.25); ax.legend(frameon=False,fontsize=8)
    fig.tight_layout(); fig.savefig(OUT/"figure_10_cost_vs_primary_pd.png",dpi=180); plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True,exist_ok=True)
    h0=load_json(U5/"h0_verification.json")
    h1=load_json(U5/"h1_development_metrics.json")
    thresholds=load_json(U5/"thresholds.json")
    runtime=load_json(U5/"runtime.json")
    checkpoint_manifest=load_json(U4/"checkpoint_manifest.json")
    status=load_json(U5/"status.json")
    if status.get("status")!="U5_COMPLETE": raise RuntimeError("U5 status is not complete")
    if h0["thresholds_file_sha256"]!=h1["thresholds_file_sha256"]: raise RuntimeError("H0/H1 threshold lineage differs")
    for method in ("U-RawDense","U-FFTDense"):
        if checkpoint_manifest["models"][method]["best_update"]!=9600: raise RuntimeError(f"unexpected frozen best update for {method}")
    config=yaml.safe_load((ROOT/"experiments/D2-A-E001/config.yaml").read_text(encoding="utf-8"))
    training_table=build_training_table(checkpoint_manifest)
    training_by_method={r["model_id"]:r for r in training_table}
    h0_table=build_h0_table(h0,thresholds)
    detection_table=build_detection_table(h1,h0)
    parameter_table=build_parameter_table(h1)
    pairwise_table=build_pairwise_table(h1)
    cost_table=build_cost_table(runtime)
    write_csv(OUT/"model_training_information.csv",training_table)
    write_csv(OUT/"h0_false_alarm_capability.csv",h0_table)
    write_csv(OUT/"detection_capability.csv",detection_table)
    write_csv(OUT/"continuous_parameter_capability.csv",parameter_table)
    write_csv(OUT/"paired_method_differences.csv",pairwise_table)
    write_csv(OUT/"inference_cost.csv",cost_table)
    figure_pd(h1)
    figure_pfa(h0)
    figure_snr_pfa(h0)
    figure_parameter(h1,"range_rmse_cells","range_rmse_cells","Range RMSE (cells)","figure_04_range_rmse_by_snr.png","Continuous range error")
    figure_parameter(h1,"doppler_rmse_hz","doppler_rmse_hz","Doppler RMSE (Hz)","figure_05_doppler_rmse_by_snr.png","Continuous wrapped Doppler error")
    figure_joint(h1)
    figure_paired(h1)
    figure_score_maps(h1,config)
    figure_h0_distribution()
    figure_cost(h1,runtime,training_by_method)
    print(json.dumps({
        "training_rows":len(training_table), "h0_rows":len(h0_table),
        "detection_rows":len(detection_table), "parameter_rows":len(parameter_table),
        "paired_rows":len(pairwise_table), "cost_rows":len(cost_table),
        "figures":10, "output":str(OUT.relative_to(ROOT)),
    },ensure_ascii=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
