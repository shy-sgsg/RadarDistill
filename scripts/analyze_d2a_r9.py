#!/usr/bin/env python3
"""Create reproducible paired-scene uncertainty summaries for D2-A-R9."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/D2-A-R9"
METHODS = (
    "dpca_ca_cfar_analytic",
    "dpca_ca_cfar_calibrated",
    "learn_dpca_power",
    "learn_dpca_phase",
    "learn_mag_phase",
    "learn_raw_complex",
)
PFA_TAGS = ((0.05, "0p05"), (0.01, "0p01"), (0.001, "0p001"))
METRICS = ("target_region", "truth_cut")
ANALYSIS_CONFIG = yaml.safe_load((OUT / "config.yaml").read_text(encoding="utf-8"))["analysis"]
BOOTSTRAP_REPLICATES = int(ANALYSIS_CONFIG["bootstrap_replicates"])
BOOTSTRAP_SEED = int(ANALYSIS_CONFIG["bootstrap_seed"])


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty analysis output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _cell_key(row: dict[str, str]) -> tuple[float, str, float, str]:
    return (
        float(row["requested_rd_cut_scnr_db"]),
        row["clutter_id"],
        float(row["motion_error_rms"]),
        row["system_id"],
    )


def _feature_rows() -> tuple[list[tuple[str, float, str]], dict[tuple[str, float, str], int]]:
    features: list[tuple[str, float, str]] = []
    for method in METHODS:
        for pfa, _tag in PFA_TAGS:
            for metric in METRICS:
                features.append((method, pfa, metric))
    return features, {feature: index for index, feature in enumerate(features)}


def _outcome_column(method: str, pfa: float, metric: str) -> str:
    tag = dict(PFA_TAGS)[pfa]
    suffix = "target_region_hit" if metric == "target_region" else "truth_cut_hit"
    return f"{method}__{tag}__{suffix}"


def _group_specs(cell_keys: list[tuple[float, str, float, str]]) -> list[tuple[str, str, np.ndarray]]:
    specs: list[tuple[str, str, np.ndarray]] = [
        ("pooled", "all", np.ones(len(cell_keys), dtype=bool))
    ]
    dimensions = (
        ("scnr_db", 0),
        ("clutter_id", 1),
        ("motion_error_rms", 2),
        ("system_id", 3),
    )
    for name, index in dimensions:
        for value in sorted({key[index] for key in cell_keys}):
            mask = np.asarray([key[index] == value for key in cell_keys], dtype=bool)
            level = f"{value:g}" if isinstance(value, float) else str(value)
            specs.append((name, level, mask))
    for cell_index, (scnr, clutter, motion, system) in enumerate(cell_keys):
        mask = np.zeros(len(cell_keys), dtype=bool)
        mask[cell_index] = True
        level = f"scnr={scnr:g};clutter={clutter};motion={motion:g};system={system}"
        specs.append(("full_factor", level, mask))
    return specs


def bootstrap_pd(h1_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[float, str, float, str], list[dict[str, str]]] = defaultdict(list)
    for row in h1_rows:
        grouped[_cell_key(row)].append(row)
    cell_keys = sorted(grouped)
    if len(cell_keys) != 162:
        raise ValueError(f"expected 162 H1 factor cells, found {len(cell_keys)}")
    cell_sizes = {len(grouped[key]) for key in cell_keys}
    if len(cell_sizes) != 1:
        raise ValueError(f"H1 factor cells are not balanced: {sorted(cell_sizes)}")
    scenes_per_cell = next(iter(cell_sizes))
    features, feature_index = _feature_rows()
    outcomes = np.empty((len(cell_keys), scenes_per_cell, len(features)), dtype=np.uint8)
    for cell_index, key in enumerate(cell_keys):
        rows = grouped[key]
        for feature_index_value, (method, pfa, metric) in enumerate(features):
            column = _outcome_column(method, pfa, metric)
            outcomes[cell_index, :, feature_index_value] = np.asarray(
                [int(row[column]) for row in rows], dtype=np.uint8
            )

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap_cell_counts = np.empty(
        (BOOTSTRAP_REPLICATES, len(cell_keys), len(features)), dtype=np.uint16
    )
    cell_ids = np.arange(len(cell_keys))[:, None]
    for replicate in range(BOOTSTRAP_REPLICATES):
        selected_indices = rng.integers(0, scenes_per_cell, size=(len(cell_keys), scenes_per_cell))
        bootstrap_cell_counts[replicate] = outcomes[cell_ids, selected_indices].sum(axis=1)

    observed_cell_counts = outcomes.sum(axis=1, dtype=np.uint64)
    group_specs = _group_specs(cell_keys)
    analytic_index = {
        (pfa, metric): feature_index[(METHODS[0], pfa, metric)]
        for pfa, _tag in PFA_TAGS
        for metric in METRICS
    }
    calibrated_index = {
        (pfa, metric): feature_index[(METHODS[1], pfa, metric)]
        for pfa, _tag in PFA_TAGS
        for metric in METRICS
    }
    output: list[dict[str, Any]] = []
    for group_factor, group_level, cell_mask in group_specs:
        cell_indices = np.flatnonzero(cell_mask)
        denominator = int(scenes_per_cell * len(cell_indices))
        observed_counts = observed_cell_counts[cell_indices].sum(axis=0)
        replicate_counts = bootstrap_cell_counts[:, cell_indices].sum(axis=1)
        observed_rates = observed_counts / denominator
        replicate_rates = replicate_counts / denominator
        for method in METHODS:
            for pfa, _tag in PFA_TAGS:
                for metric in METRICS:
                    index = feature_index[(method, pfa, metric)]
                    values = replicate_rates[:, index]
                    low, high = np.quantile(values, [0.025, 0.975])
                    ref_index = analytic_index[(pfa, metric)]
                    delta_values = values - replicate_rates[:, ref_index]
                    delta_low, delta_high = np.quantile(delta_values, [0.025, 0.975])
                    calibrated_ref = calibrated_index[(pfa, metric)]
                    calibrated_delta_values = values - replicate_rates[:, calibrated_ref]
                    calibrated_delta_low, calibrated_delta_high = np.quantile(
                        calibrated_delta_values, [0.025, 0.975]
                    )
                    output.append(
                        {
                            "group_factor": group_factor,
                            "group_level": group_level,
                            "method": method,
                            "pfa_target": pfa,
                            "endpoint": metric,
                            "scene_count": denominator,
                            "estimate": float(observed_rates[index]),
                            "ci95_low": float(low),
                            "ci95_high": float(high),
                            "delta_vs_analytic": float(observed_rates[index] - observed_rates[ref_index]),
                            "delta_ci95_low": float(delta_low),
                            "delta_ci95_high": float(delta_high),
                            "delta_vs_empirical_ca": float(
                                observed_rates[index] - observed_rates[calibrated_ref]
                            ),
                            "delta_empirical_ca_ci95_low": float(calibrated_delta_low),
                            "delta_empirical_ca_ci95_high": float(calibrated_delta_high),
                            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                            "bootstrap_seed": BOOTSTRAP_SEED,
                            "resampling": "paired scene bootstrap stratified within 162 full-factor cells",
                        }
                    )
    return output


def summarize_scnr() -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    sources = {
        "train": (OUT / "training_scene_manifest.csv", "requested_rd_cut_scnr_db"),
        "validation": (OUT / "validation_scene_manifest.csv", "requested_rd_cut_scnr_db"),
        "development": (OUT / "h1_development_scenes.csv", "requested_rd_cut_scnr_db"),
    }
    for split, (path, requested_field) in sources.items():
        rows = read_csv(path)
        split_summary: dict[str, Any] = {"scene_count": len(rows), "distributions": {}}
        for field in ("realized_rd_cut_scnr_db", "realized_full_cpi_scnr_db"):
            values = np.asarray([float(row[field]) for row in rows], dtype=np.float64)
            quantiles = np.quantile(values, [0.0, 0.025, 0.25, 0.5, 0.75, 0.975, 1.0])
            split_summary["distributions"][field] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
                "min": float(quantiles[0]),
                "p2_5": float(quantiles[1]),
                "p25": float(quantiles[2]),
                "median": float(quantiles[3]),
                "p75": float(quantiles[4]),
                "p97_5": float(quantiles[5]),
                "max": float(quantiles[6]),
            }
        by_level: dict[str, Any] = {}
        for level in sorted({float(row[requested_field]) for row in rows}):
            selected = [row for row in rows if float(row[requested_field]) == level]
            values = np.asarray([float(row["realized_rd_cut_scnr_db"]) for row in selected])
            by_level[f"{level:g}"] = {
                "scene_count": len(selected),
                "mean_realized_rd_cut_scnr_db": float(values.mean()),
                "max_absolute_error_db": float(
                    np.max(np.abs(values - level))
                ),
            }
        split_summary["by_requested_cut_scnr_db"] = by_level
        summaries[split] = split_summary
    return summaries


def _make_figures(bootstrap_rows: list[dict[str, str]]) -> None:
    figure_dir = OUT / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    colors = {
        "dpca_ca_cfar_analytic": "#333333",
        "dpca_ca_cfar_calibrated": "#777777",
        "learn_dpca_power": "#3a86ff",
        "learn_dpca_phase": "#ff006e",
        "learn_mag_phase": "#8338ec",
        "learn_raw_complex": "#2a9d8f",
    }
    labels = {
        "dpca_ca_cfar_analytic": "Analytic CA-CFAR",
        "dpca_ca_cfar_calibrated": "Empirical CA-CFAR",
        "learn_dpca_power": "DPCA power",
        "learn_dpca_phase": "DPCA power + phase",
        "learn_mag_phase": "Magnitude + phase",
        "learn_raw_complex": "Raw complex IQ",
    }
    for endpoint, title in (("target_region", "3×3 target-neighborhood Pd"), ("truth_cut", "Truth-CUT Pd")):
        fig, ax = plt.subplots(figsize=(9, 5.4), constrained_layout=True)
        selected = [
            row for row in bootstrap_rows
            if row["group_factor"] == "scnr_db"
            and float(row["pfa_target"]) == 0.01
            and row["endpoint"] == endpoint
        ]
        for method in METHODS:
            method_rows = sorted(
                [row for row in selected if row["method"] == method],
                key=lambda row: float(row["group_level"]),
            )
            x = np.asarray([float(row["group_level"]) for row in method_rows])
            y = np.asarray([float(row["estimate"]) for row in method_rows])
            lower = y - np.asarray([float(row["ci95_low"]) for row in method_rows])
            upper = np.asarray([float(row["ci95_high"]) for row in method_rows]) - y
            ax.errorbar(
                x,
                y,
                yerr=np.vstack([lower, upper]),
                marker="o",
                linewidth=1.8,
                capsize=3,
                color=colors[method],
                label=labels[method],
            )
        ax.set_title(f"{title} by requested RD-CUT SCNR (Pfa target 0.01)")
        ax.set_xlabel("Requested two-channel RD-CUT SCNR (dB)")
        ax.set_ylabel("Probability of detection")
        ax.set_xticks([10, 11, 12, 13, 14, 15])
        ax.set_ylim(0.65, 1.01)
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, ncol=2, fontsize=9)
        fig.savefig(figure_dir / f"pd_vs_scnr_{endpoint}_pfa01.png", dpi=180)
        plt.close(fig)

    history = json.loads((OUT / "training_history.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
    for ax, method in zip(axes.flat, METHODS[2:]):
        epochs = history[method]["epochs"]
        x = [int(row["epoch"]) for row in epochs]
        train = [float(row["training_loss"]) for row in epochs]
        validation = [float(row["validation_loss"]) for row in epochs]
        ax.plot(x, train, label="Train BCE", linewidth=1.8)
        ax.plot(x, validation, label="Validation BCE", linewidth=1.8)
        ax.axvline(int(history[method]["best_epoch"]), color="#555555", linestyle="--", alpha=0.7)
        ax.set_yscale("log")
        ax.set_title(method.replace("learn_", "").replace("_", " "))
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Binary cross entropy (log scale)")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)
    fig.suptitle("R9 training to the frozen validation plateau; dashed line marks selected epoch")
    fig.savefig(figure_dir / "training_curves.png", dpi=180)
    plt.close(fig)


def main() -> None:
    h1_rows = read_csv(OUT / "h1_development_scenes.csv")
    result_rows = read_csv(OUT / "result.csv")
    bootstrap_rows = bootstrap_pd(h1_rows)
    write_csv(OUT / "pd_bootstrap_ci.csv", bootstrap_rows)
    write_csv(
        OUT / "h0_pfa_summary.csv",
        [row for row in result_rows if row["split"] == "h0_verification"],
    )
    write_json(OUT / "scnr_distributions.json", summarize_scnr())
    _make_figures(bootstrap_rows)
    print(
        json.dumps(
            {
                "h1_scene_count": len(h1_rows),
                "pd_bootstrap_rows": len(bootstrap_rows),
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "h0_summary_rows": sum(row["split"] == "h0_verification" for row in result_rows),
                "figures": sorted(path.name for path in (OUT / "figures").glob("*.png")),
                "status": "analysis_artifacts_generated",
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
