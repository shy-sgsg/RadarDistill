#!/usr/bin/env python3
"""Fit frozen Phase B models using only training and validation archives."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from radardistill.research_pivot.benchmark import (  # noqa: E402
    classification_metrics,
    engineer_features,
)


CLASS_IDS = np.arange(3)


def _parameter_count(model) -> int:
    return int(sum(w.size for w in model.coefs_) + sum(b.size for b in model.intercepts_))


def _rss_bytes() -> int:
    import resource

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value * (1024 if sys.platform != "darwin" else 1))


def _load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_training_validation(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def _split_ids(assignments_path: Path) -> dict[int, tuple[int, str]]:
    mapping: dict[int, tuple[int, str]] = {}
    with assignments_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mapping[int(row["sample_id"])] = (int(row["run_group"]), row["split"])
    return mapping


def _record_curve(curves: list[dict], run_id: str, arch: str, fraction: float,
                  epoch: int, train_loss: float, train_metrics: dict,
                  val_metrics: dict, is_best: bool) -> None:
    curves.append({
        "run_id": run_id,
        "architecture": arch,
        "train_size_fraction": fraction,
        "epoch": epoch,
        "train_objective_loss": train_loss,
        "train_nll": train_metrics["nll"],
        "train_macro_f1": train_metrics["macro_f1"],
        "train_accuracy": train_metrics["accuracy"],
        "validation_nll": val_metrics["nll"],
        "validation_macro_f1": val_metrics["macro_f1"],
        "validation_accuracy": val_metrics["accuracy"],
        "validation_ece_10": val_metrics["top_label_ece_10"],
        "new_best_validation_score": int(is_best),
        "selected_checkpoint": 0,
    })


def _fit_mlp(*, run_id: str, arch: str, hidden: tuple[int, ...], seed: int,
             fraction: float, train_groups: np.ndarray, train_features: np.ndarray,
             train_labels: np.ndarray, train_run_groups: np.ndarray,
             val_features: np.ndarray, val_labels: np.ndarray,
             max_epochs: int, patience: int, batch_size: int,
             learning_rate: float, alpha: float, checkpoint_dir: Path,
             curves: list[dict], total_started: float, max_wall: int) -> dict:
    group_order = np.random.default_rng(81000 + seed).permutation(train_groups)
    take = len(train_groups) if fraction == 1.0 else int(np.ceil(len(train_groups) * fraction))
    selected_groups = group_order[:take]
    fit_mask = np.isin(train_run_groups, selected_groups)
    x_train = train_features[fit_mask]
    y_train = train_labels[fit_mask]
    scaler = StandardScaler().fit(x_train)
    x_train_z = scaler.transform(x_train)
    x_val_z = scaler.transform(val_features)

    clf = MLPClassifier(
        hidden_layer_sizes=hidden,
        activation="relu",
        solver="adam",
        alpha=alpha,
        batch_size=batch_size,
        learning_rate_init=learning_rate,
        max_iter=1,
        shuffle=True,
        early_stopping=False,
        random_state=seed,
    )
    checkpoint_path = checkpoint_dir / f"{run_id}.joblib"
    best_epoch = 0
    best_macro_f1 = -1.0
    best_nll = float("inf")
    stale_epochs = 0
    started = time.monotonic()
    updates_per_epoch = int(np.ceil(len(y_train) / batch_size))

    for epoch in range(1, max_epochs + 1):
        if time.monotonic() - total_started > max_wall:
            raise TimeoutError(f"frozen total wall-time budget {max_wall}s exceeded")
        if epoch == 1:
            clf.partial_fit(x_train_z, y_train, classes=CLASS_IDS)
        else:
            clf.partial_fit(x_train_z, y_train)
        train_prob = clf.predict_proba(x_train_z)
        val_prob = clf.predict_proba(x_val_z)
        train_metrics = classification_metrics(y_train, train_prob)
        val_metrics = classification_metrics(val_labels, val_prob)
        macro_f1 = val_metrics["macro_f1"]
        nll = val_metrics["nll"]
        improved = (macro_f1 > best_macro_f1 + 1e-12 or
                    (abs(macro_f1 - best_macro_f1) <= 1e-12 and nll < best_nll - 1e-9))
        if improved:
            best_macro_f1 = macro_f1
            best_nll = nll
            best_epoch = epoch
            stale_epochs = 0
            joblib.dump({"scaler": scaler, "classifier": clf}, checkpoint_path)
        else:
            stale_epochs += 1
        _record_curve(curves, run_id, arch, fraction, epoch, float(clf.loss_),
                      train_metrics, val_metrics, improved)
        if stale_epochs >= patience:
            break

    elapsed = time.monotonic() - started
    best_pair = joblib.load(checkpoint_path)
    record = {
        "run_id": run_id,
        "method": arch,
        "architecture": list(hidden),
        "train_size_fraction": fraction,
        "seed": seed,
        "training_samples": int(len(y_train)),
        "training_run_groups": int(len(selected_groups)),
        "validation_samples": int(len(val_labels)),
        "parameters_including_bias": _parameter_count(best_pair["classifier"]),
        "best_epoch": best_epoch,
        "completed_epochs": epoch,
        "updates_per_epoch": updates_per_epoch,
        "optimizer_updates": int(updates_per_epoch * epoch),
        "examples_seen": int(len(y_train) * epoch),
        "best_validation_macro_f1": float(best_macro_f1),
        "best_validation_nll": float(best_nll),
        "runtime_seconds": elapsed,
        "process_peak_rss_bytes": _rss_bytes(),
        "checkpoint_path": str(checkpoint_path),
    }
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "experiments/RESEARCH-PIVOT-PHASE-AB-E001/config.json")
    parser.add_argument("--experiment-dir", type=Path, default=ROOT / "experiments/RESEARCH-PIVOT-PHASE-AB-E001")
    parser.add_argument("--train-validation", type=Path, default=Path("/tmp/RadarDistill-phase-b/E001/runtime/train_validation.npz"))
    parser.add_argument("--assignments", type=Path, default=ROOT / "experiments/RESEARCH-PIVOT-PHASE-AB-E001/split_assignments.csv")
    parser.add_argument("--runtime-dir", type=Path, default=Path("/tmp/RadarDistill-phase-b/E001/runtime"))
    args = parser.parse_args()
    config = _load_config(args.config)
    if config["protocol_version"] != "1.0-frozen-before-fit":
        raise ValueError("unexpected protocol version")
    args.runtime_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.runtime_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    eval_marker = args.runtime_dir / "test_evaluation_manifest.json"
    if eval_marker.exists():
        raise RuntimeError("final test evaluation already started; refusing new training run")

    data = _load_training_validation(args.train_validation)
    signals, labels = data["signals"], data["labels"].astype(int)
    groups, sample_ids, splits = data["groups"], data["sample_ids"], data["split"].astype(str)
    assignment = _split_ids(args.assignments)
    for sample_id, group, split in zip(sample_ids, groups, splits):
        expected = assignment[int(sample_id)]
        if expected != (int(group), split):
            raise ValueError(f"split assignment mismatch for sample {sample_id}")
    if set(np.unique(splits)) != {"train", "validation"}:
        raise ValueError("training archive must contain exactly train and validation splits")
    if len(set(groups[splits == "train"]) & set(groups[splits == "validation"])):
        raise ValueError("run group leakage between train and validation")

    features, feature_names = engineer_features(signals)
    if not np.isfinite(features).all() or not np.isfinite(labels).all():
        raise ValueError("non-finite input before fit")
    tr = splits == "train"
    va = splits == "validation"
    x_train, y_train, group_train = features[tr], labels[tr], groups[tr]
    x_val, y_val = features[va], labels[va]
    train_groups = np.unique(group_train)
    if set(np.unique(y_train)) != set(CLASS_IDS) or set(np.unique(y_val)) != set(CLASS_IDS):
        raise ValueError("missing class in train or validation split")

    curves: list[dict] = []
    fit_records: list[dict] = []
    all_started = time.monotonic()
    max_wall = int(config["resources"]["max_wall_time_seconds"])
    with threadpool_limits(limits=1):
        scaler = StandardScaler().fit(x_train)
        x_train_z, x_val_z = scaler.transform(x_train), scaler.transform(x_val)
        logistic = LogisticRegression(
            C=float(config["models"]["statistical_reference"]["C"]),
            solver="lbfgs",
            max_iter=int(config["models"]["statistical_reference"]["max_iter"]),
            tol=float(config["models"]["statistical_reference"]["tol"]),
            class_weight=None,
        )
        started = time.monotonic()
        logistic.fit(x_train_z, y_train)
        elapsed = time.monotonic() - started
        if _rss_bytes() > int(config["resources"]["max_peak_ram_bytes"]):
            raise MemoryError("frozen peak-RAM budget exceeded after logistic fit")
        val_prob = logistic.predict_proba(x_val_z)
        val_metrics = classification_metrics(y_val, val_prob)
        logistic_path = checkpoint_dir / "logistic_full.joblib"
        joblib.dump({"scaler": scaler, "classifier": logistic}, logistic_path)
        fit_records.append({
            "run_id": "logistic_full", "method": "logistic", "architecture": [],
            "train_size_fraction": 1.0, "seed": None,
            "training_samples": int(len(y_train)), "training_run_groups": int(len(train_groups)),
            "validation_samples": int(len(y_val)), "parameters_including_bias": 51,
            "solver": "lbfgs", "solver_iterations": int(np.max(logistic.n_iter_)),
            "optimizer_updates": None, "examples_seen": None,
            "best_epoch": None, "completed_epochs": None,
            "best_validation_macro_f1": val_metrics["macro_f1"],
            "best_validation_nll": val_metrics["nll"], "runtime_seconds": elapsed,
            "process_peak_rss_bytes": _rss_bytes(), "checkpoint_path": str(logistic_path),
        })

        mlp_cfg = config["models"]
        train_cfg = config["training"]
        for arch_key, arch_name, hidden in (
            ("small_mlp", "small_mlp", tuple(mlp_cfg["small_mlp"]["hidden_layer_sizes"])),
            ("medium_mlp", "medium_mlp", tuple(mlp_cfg["medium_mlp"]["hidden_layer_sizes"])),
        ):
            fractions = ((1.0,) if arch_name == "small_mlp" else
                         tuple(float(x) for x in train_cfg["sample_size_curve"]["fractions_of_training_run_groups"]))
            for seed in mlp_cfg[arch_key]["train_seeds"]:
                for fraction in fractions:
                    run_id = f"{arch_name}_n{int(fraction * 100):03d}_seed{seed}"
                    record = _fit_mlp(
                        run_id=run_id, arch=arch_name, hidden=hidden, seed=seed,
                        fraction=fraction, train_groups=train_groups,
                        train_features=x_train, train_labels=y_train,
                        train_run_groups=group_train, val_features=x_val,
                        val_labels=y_val,
                        max_epochs=int(train_cfg["maximum_epochs"]),
                        patience=int(train_cfg["patience_epochs"]),
                        batch_size=int(mlp_cfg[arch_key]["batch_size"]),
                        learning_rate=float(mlp_cfg[arch_key]["learning_rate_init"]),
                        alpha=float(mlp_cfg[arch_key]["alpha"]),
                        checkpoint_dir=checkpoint_dir, curves=curves,
                        total_started=all_started, max_wall=max_wall,
                    )
                    fit_records.append(record)
                    if _rss_bytes() > int(config["resources"]["max_peak_ram_bytes"]):
                        raise MemoryError("frozen peak-RAM budget exceeded during MLP fits")

    env = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "model_fit_script": str(Path(__file__).relative_to(ROOT)),
        "device": "CPU",
        "blas_threads": 1,
        "total_runtime_seconds": time.monotonic() - all_started,
        "process_peak_rss_bytes": _rss_bytes(),
        "feature_names": feature_names,
        "test_archive_opened": False,
        "test_evaluation_count": 0,
    }
    (args.runtime_dir / "training_fit_records.json").write_text(
        json.dumps({"environment": env, "fits": fit_records}, indent=2) + "\n", encoding="utf-8"
    )
    best_epochs = {r["run_id"]: r["best_epoch"] for r in fit_records if r["method"] != "logistic"}
    for row in curves:
        row["selected_checkpoint"] = int(int(row["epoch"]) == best_epochs[row["run_id"]])
    with (args.experiment_dir / "learning_curves.csv").open("w", newline="", encoding="utf-8") as f:
        fields = list(curves[0])
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(curves)
    print(json.dumps({"environment": env, "fit_count": len(fit_records), "learning_curve_rows": len(curves)}, indent=2))


if __name__ == "__main__":
    main()
