#!/usr/bin/env python3
"""Open the sealed test archive once, score frozen checkpoints, and plot results."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import resource
import sklearn
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from radardistill.research_pivot.benchmark import (  # noqa: E402
    LABEL_NAMES,
    classification_metrics,
    engineer_features,
)

METRIC_NAMES = ("accuracy", "macro_f1", "nll", "multiclass_brier", "top_label_ece_10")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _flatten_row(record: dict, fit: dict, ci: dict) -> dict:
    row = {
        "run_id": fit["run_id"],
        "method": fit["method"],
        "architecture": "x".join(map(str, fit["architecture"])) or "multinomial_logistic",
        "train_size_fraction": fit["train_size_fraction"],
        "seed": fit["seed"],
        "training_samples": fit["training_samples"],
        "training_run_groups": fit["training_run_groups"],
        "parameters_including_bias": fit["parameters_including_bias"],
        "best_epoch": fit["best_epoch"],
        "completed_epochs": fit["completed_epochs"],
        "optimizer_updates": fit["optimizer_updates"],
        "solver_iterations": fit.get("solver_iterations"),
        "examples_seen": fit["examples_seen"],
        "runtime_seconds": fit["runtime_seconds"],
        "process_peak_rss_bytes": fit["process_peak_rss_bytes"],
    }
    for name in METRIC_NAMES:
        row[f"test_{name}"] = record[name]
        row[f"test_{name}_ci_low"] = ci[name][0]
        row[f"test_{name}_ci_high"] = ci[name][1]
    for label, recall in record["class_recall"].items():
        row[f"test_recall_{label}"] = recall
    return row


def _bootstrap_ci(y: np.ndarray, probabilities: np.ndarray, groups: np.ndarray,
                  reps: int, seed: int) -> dict:
    unique_groups = np.unique(groups)
    rng = np.random.default_rng(seed)
    values = {name: [] for name in METRIC_NAMES}
    recalls = {name: [] for name in LABEL_NAMES.values()}
    index_by_group = {g: np.flatnonzero(groups == g) for g in unique_groups}
    for _ in range(reps):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([index_by_group[g] for g in sampled])
        metric = classification_metrics(y[indices], probabilities[indices])
        for name in METRIC_NAMES:
            values[name].append(metric[name])
        for name, value in metric["class_recall"].items():
            recalls[name].append(value)
    intervals = {
        name: [float(np.quantile(np.asarray(draws), 0.025)), float(np.quantile(np.asarray(draws), 0.975))]
        for name, draws in values.items()
    }
    intervals["class_recall"] = {
        name: [float(np.quantile(np.asarray(draws), 0.025)), float(np.quantile(np.asarray(draws), 0.975))]
        for name, draws in recalls.items()
    }
    return intervals


def _plot_training_curves(curves_path: Path, output: Path) -> None:
    rows = list(csv.DictReader(curves_path.open(newline="", encoding="utf-8")))
    full = [r for r in rows if float(r["train_size_fraction"]) == 1.0]
    archs = ("small_mlp", "medium_mlp")
    metrics = (
        ("validation_macro_f1", "Validation macro-F1", "higher"),
        ("validation_nll", "Validation NLL", "lower"),
        ("train_nll", "Training NLL", "lower"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    colors = {"small_mlp": "#2376b7", "medium_mlp": "#d26a28"}
    for ax, (field, title, _) in zip(axes, metrics):
        for arch in archs:
            runs = defaultdict(dict)
            for row in full:
                if row["architecture"] == arch:
                    runs[row["run_id"]][int(row["epoch"])] = float(row[field])
            epochs = sorted({e for values in runs.values() for e in values})
            mean, std = [], []
            for epoch in epochs:
                vals = [values[epoch] for values in runs.values() if epoch in values]
                mean.append(float(np.mean(vals)))
                std.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            ax.plot(epochs, mean, label=arch.replace("_", " "), color=colors[arch])
            ax.fill_between(epochs, np.asarray(mean)-np.asarray(std), np.asarray(mean)+np.asarray(std),
                            color=colors[arch], alpha=0.16)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Metric (seed mean ± SD)")
    axes[0].legend(frameon=False)
    fig.suptitle("Training and validation curves — full training set", y=1.02)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_sample_capacity(results: list[dict], output: Path) -> None:
    fractions = (0.25, 0.5, 1.0)
    f1_means, f1_sds = [], []
    for fraction in fractions:
        selected = [r for r in results if r["method"] == "medium_mlp" and float(r["train_size_fraction"]) == fraction]
        f1 = [float(r["best_validation_macro_f1"]) for r in selected]
        f1_means.append(float(np.mean(f1)))
        f1_sds.append(float(np.std(f1, ddof=1)))
    primary = [r for r in results if float(r["train_size_fraction"]) == 1.0]
    grouped = defaultdict(list)
    for row in primary:
        grouped[row["method"]].append(row)
    order = ["logistic", "small_mlp", "medium_mlp"]
    params = [int(np.mean([r["parameters_including_bias"] for r in grouped[m]])) for m in order]
    val_f1 = [float(np.mean([r["best_validation_macro_f1"] for r in grouped[m]])) for m in order]
    val_sd = [float(np.std([r["best_validation_macro_f1"] for r in grouped[m]], ddof=1)) if len(grouped[m])>1 else 0.0 for m in order]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].errorbar(params, [1-v for v in val_f1], yerr=val_sd, fmt="o-", capsize=4, color="#4d6475")
    for x, y, label in zip(params, [1-v for v in val_f1], order):
        axes[0].annotate(label.replace("_", " "), (x, y), xytext=(5, 5), textcoords="offset points", fontsize=8)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Trainable parameters (log scale)")
    axes[0].set_ylabel("Validation macro-F1 error (1 − F1)")
    axes[0].set_title("Capacity and held-out validation error")
    axes[0].grid(alpha=0.25)
    axes[1].errorbar(np.asarray(fractions)*100, f1_means, yerr=f1_sds, marker="o", capsize=4, color="#2376b7", label="Validation macro-F1")
    axes[1].set_xlabel("Training run groups used (%)")
    axes[1].set_ylabel("Validation macro-F1")
    axes[1].set_title("Medium MLP sample-size curve")
    axes[1].grid(alpha=0.25)
    fig.suptitle("Validation-only capacity and sample-size diagnostics", y=1.02)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_test(results: list[dict], output: Path) -> None:
    methods = [r for r in results if float(r["train_size_fraction"]) == 1.0]
    x = np.arange(len(methods))
    means = [float(r["macro_f1"]) for r in methods]
    lows = [float(r["bootstrap_ci"]["macro_f1"][0]) for r in methods]
    highs = [float(r["bootstrap_ci"]["macro_f1"][1]) for r in methods]
    lower = np.asarray(means) - np.asarray(lows)
    upper = np.asarray(highs) - np.asarray(means)
    fig, ax = plt.subplots(figsize=(9.0, 4.3))
    ax.errorbar(x, means, yerr=np.vstack([lower, upper]), fmt="o", capsize=5, color="#247a5a")
    labels = []
    for row in methods:
        if row["method"] == "logistic":
            labels.append("Logistic")
        else:
            short = "Small" if row["method"] == "small_mlp" else "Medium"
            labels.append(f"{short}, seed {row['seed']}")
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Test macro-F1")
    ax.set_title("Per-fit test macro-F1; run-group bootstrap 95% intervals")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "experiments/RESEARCH-PIVOT-PHASE-AB-E001/config.json")
    parser.add_argument("--experiment-dir", type=Path, default=ROOT / "experiments/RESEARCH-PIVOT-PHASE-AB-E001")
    parser.add_argument("--runtime-dir", type=Path, default=Path("/tmp/RadarDistill-phase-b/E001/runtime"))
    args = parser.parse_args()
    config = _read_json(args.config)
    marker = args.runtime_dir / "test_evaluation_manifest.json"
    if marker.exists():
        raise RuntimeError("final test evaluation already started; refusing a second test access")
    fit_manifest = _read_json(args.runtime_dir / "training_fit_records.json")
    fits = fit_manifest["fits"]
    seed_count = len(config["models"]["small_mlp"]["train_seeds"])
    size_count = len(config["training"]["sample_size_curve"]["fractions_of_training_run_groups"])
    expected_runs = 1 + seed_count + seed_count * size_count
    if len(fits) != expected_runs or fit_manifest["environment"]["test_archive_opened"]:
        raise RuntimeError("fit manifest is incomplete or training accessed the test archive")
    for fit in fits:
        checkpoint = Path(fit["checkpoint_path"])
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        fit["loaded_checkpoint"] = joblib.load(checkpoint)

    # Score only train/validation data with the selected checkpoints. This
    # diagnosis does not refit, choose a model, or read the sealed test file.
    with np.load(args.runtime_dir / "train_validation.npz", allow_pickle=False) as z:
        pretest_signals = z["signals"]
        pretest_labels = z["labels"].astype(int)
        pretest_groups = z["groups"]
        pretest_split = z["split"].astype(str)
    pretest_features, _ = engineer_features(pretest_signals)
    train_mask = pretest_split == "train"
    val_mask = pretest_split == "validation"
    for fit in fits:
        if fit["method"] == "logistic":
            fit_mask = train_mask
        else:
            all_train_groups = np.unique(pretest_groups[train_mask])
            order = np.random.default_rng(81000 + int(fit["seed"])).permutation(all_train_groups)
            fraction = float(fit["train_size_fraction"])
            count = len(all_train_groups) if fraction == 1.0 else int(np.ceil(len(all_train_groups) * fraction))
            selected_groups = order[:count]
            fit_mask = train_mask & np.isin(pretest_groups, selected_groups)
            if int(fit_mask.sum()) != int(fit["training_samples"]):
                raise RuntimeError(f"training subset mismatch for {fit['run_id']}")
        bundle = fit["loaded_checkpoint"]
        with threadpool_limits(limits=1):
            train_prob = bundle["classifier"].predict_proba(bundle["scaler"].transform(pretest_features[fit_mask]))
            val_prob = bundle["classifier"].predict_proba(bundle["scaler"].transform(pretest_features[val_mask]))
        fit["selected_training_metrics"] = classification_metrics(pretest_labels[fit_mask], train_prob)
        fit["selected_validation_metrics"] = classification_metrics(pretest_labels[val_mask], val_prob)

    # Mark the only test access before opening held-out data. A failed analysis
    # remains visibly incomplete and cannot be silently rerun as a second look.
    marker.write_text(json.dumps({
        "status": "IN_PROGRESS",
        "test_evaluation_count": 1,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_script": str(Path(__file__).relative_to(ROOT)),
    }, indent=2) + "\n", encoding="utf-8")
    started = time.monotonic()
    sealed_path = args.runtime_dir / "sealed_test.npz"
    with np.load(sealed_path, allow_pickle=False) as z:
        test_signals = z["signals"]
        y_test = z["labels"].astype(int)
        test_groups = z["groups"]
        test_ids = z["sample_ids"]
    x_test, feature_names = engineer_features(test_signals)
    if not np.isfinite(x_test).all() or not np.isfinite(y_test).all():
        raise ValueError("non-finite sealed test data")
    if len(np.unique(test_groups)) != int(config["split"]["run_group_counts"]["test"]):
        raise ValueError("unexpected number of held-out groups")
    if len(y_test) != int(config["split"]["sample_counts"]["test"]):
        raise ValueError("unexpected held-out sample count")

    rng_seed = 9701
    n_bootstrap = 1000
    per_fit = []
    for fit in fits:
        bundle = fit.pop("loaded_checkpoint")
        with threadpool_limits(limits=1):
            probabilities = bundle["classifier"].predict_proba(bundle["scaler"].transform(x_test))
        metric = classification_metrics(y_test, probabilities)
        interval = _bootstrap_ci(y_test, probabilities, test_groups, n_bootstrap, rng_seed)
        per_fit.append({
            "run_id": fit["run_id"], "method": fit["method"],
            "train_size_fraction": fit["train_size_fraction"], "seed": fit["seed"],
            **metric, "bootstrap_ci": interval,
        })

    seed_summary = {}
    groups = defaultdict(list)
    for record in per_fit:
        key = f"{record['method']}:n={record['train_size_fraction']}"
        groups[key].append(record)
    for key, records in groups.items():
        seed_summary[key] = {}
        for metric_name in METRIC_NAMES:
            values = [r[metric_name] for r in records]
            seed_summary[key][metric_name] = {
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                "n_seeds": len(values),
            }

    results = []
    test_by_id = {r["run_id"]: r for r in per_fit}
    for fit in fits:
        results.append(_flatten_row(test_by_id[fit["run_id"]], fit, test_by_id[fit["run_id"]]["bootstrap_ci"]))
    expdir = args.experiment_dir
    with (expdir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)

    metrics = {
        "experiment_id": config["experiment_id"],
        "data_source": "synthetic_non_radar_sensor_fallback",
        "public_hydraulic_result": "NOT_RUN",
        "test_evaluation_count": 1,
        "test_evaluation_started_at_utc": json.loads(marker.read_text())["started_at_utc"],
        "test_samples": int(len(y_test)),
        "test_run_groups": int(len(np.unique(test_groups))),
        "test_sample_ids_min_max": [int(test_ids.min()), int(test_ids.max())],
        "test_label_counts": {LABEL_NAMES[k]: int(np.sum(y_test == k)) for k in sorted(LABEL_NAMES)},
        "bootstrap": {"unit": "held-out run group", "replicates": n_bootstrap, "seed": rng_seed, "interval": "percentile 95%"},
        "environment": {**fit_manifest["environment"], "matplotlib": mpl.__version__},
        "test_analysis_preplot_peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1024 if sys.platform != "darwin" else 1)),
        "feature_names": feature_names,
        "training_fits": fits,
        "test_results": per_fit,
        "seed_summary": seed_summary,
        "test_scoring_bootstrap_runtime_seconds": time.monotonic() - started,
    }
    (expdir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    figures = expdir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    _plot_training_curves(expdir / "learning_curves.csv", figures / "training_validation_curves.png")
    _plot_sample_capacity(fits, figures / "capacity_and_sample_size.png")
    _plot_test(per_fit, figures / "test_macro_f1.png")

    analysis = [
        "# E001 analysis — synthetic fallback",
        "",
        "## Evaluation boundary",
        "",
        "The public UCI hydraulic dataset remains **NOT_RUN**. This is a controlled synthetic four-sensor task. Test predictions were evaluated once after all validation checkpoint selection; no conclusion transfers to measured industrial or radar data.",
        "",
        "## Test metrics",
        "",
        "See `metrics.json` and `results.csv` for all per-seed metrics, class recalls, and group-bootstrap intervals. The primary endpoint is macro-F1; calibration and probability scores are secondary.",
        "",
        "## Learning and capacity diagnostics",
        "",
        "Training and validation curves are in `figures/training_validation_curves.png`; the validation-only capacity and sample-size diagnostics are in `figures/capacity_and_sample_size.png`. MLP runs use a fixed epoch budget with validation checkpointing and patience. Logistic solver iterations are not compute-equivalent to MLP optimizer updates.",
        "",
        "## Limits",
        "",
        "Labels are generated from a two-stress threshold rule, and the sensor channels are generated from those stresses with nuisance load, run-level offsets, waveforms, and noise. The benchmark can show whether these fixed methods recover this synthetic rule under the frozen split; it cannot establish performance on the UCI dataset, real machinery, GMTI, or a general superiority of neural networks.",
        "",
    ]
    (expdir / "analysis.md").write_text("\n".join(analysis), encoding="utf-8")
    marker.write_text(json.dumps({
        "status": "COMPLETED",
        "test_evaluation_count": 1,
        "started_at_utc": json.loads(marker.read_text())["started_at_utc"],
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_predictions": len(per_fit),
        "test_samples": int(len(y_test)),
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "test_evaluation_count": 1,
        "test_samples": len(y_test),
        "test_groups": len(np.unique(test_groups)),
        "run_count": len(per_fit),
        "result_file": str(expdir / "results.csv"),
        "metrics_file": str(expdir / "metrics.json"),
        "figures": sorted(p.name for p in figures.iterdir()),
    }, indent=2))


if __name__ == "__main__":
    main()
