#!/usr/bin/env python3
"""Inspect source metadata and freeze group IDs before model fitting.

For this run the public UCI archive was not accessible. The script therefore
inspects the explicitly synthetic fallback and writes only label support counts
and split IDs; it does not fit or select a model.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from radardistill.research_pivot.benchmark import (  # noqa: E402
    DATA_SEED,
    LABEL_NAMES,
    SENSOR_NAMES,
    SENSOR_RATES_HZ,
    engineer_features,
    make_group_splits,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("/tmp/RadarDistill-phase-b/E001/raw/synthetic_sensor_cycles.npz"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiments/RESEARCH-PIVOT-PHASE-AB-E001",
    )
    parser.add_argument(
        "--runtime-dir",
        type=Path,
        default=Path("/tmp/RadarDistill-phase-b/E001/runtime"),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.runtime_dir.mkdir(parents=True, exist_ok=True)
    with np.load(args.data, allow_pickle=False) as z:
        signals = z["signals"]
        labels = z["labels"]
        groups = z["groups"]
        sample_ids = z["sample_ids"]

    if signals.ndim != 3 or signals.shape[1] != len(SENSOR_NAMES):
        raise ValueError(f"unexpected raw sensor shape: {signals.shape}")
    features, feature_names = engineer_features(signals)
    assignment = make_group_splits(groups)
    sample_split = np.asarray([assignment[int(group)] for group in groups])
    split_counts: dict[str, dict[str, int]] = {}
    for split in ("train", "validation", "test"):
        mask = sample_split == split
        split_counts[split] = {LABEL_NAMES[k]: int(v) for k, v in sorted(Counter(labels[mask]).items())}
        if set(np.unique(labels[mask])) != set(LABEL_NAMES):
            raise ValueError(f"class support check failed in {split}: {split_counts[split]}")

    with (args.output_dir / "split_assignments.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("sample_id", "run_group", "split"))
        writer.writerows((int(i), int(g), assignment[int(g)]) for i, g in zip(sample_ids, groups))

    # Keep the test archive separate from the training/selection archive. The
    # training script has no path to test samples or labels.
    test_mask = sample_split == "test"
    train_val_mask = ~test_mask
    np.savez_compressed(
        args.runtime_dir / "train_validation.npz",
        signals=signals[train_val_mask], labels=labels[train_val_mask],
        groups=groups[train_val_mask], sample_ids=sample_ids[train_val_mask],
        split=sample_split[train_val_mask],
    )
    np.savez_compressed(
        args.runtime_dir / "sealed_test.npz",
        signals=signals[test_mask], labels=labels[test_mask],
        groups=groups[test_mask], sample_ids=sample_ids[test_mask],
    )

    inspection = {
        "source_type": "synthetic_sensor_fallback",
        "raw_data_path": str(args.data),
        "training_validation_archive": str(args.runtime_dir / "train_validation.npz"),
        "sealed_test_archive": str(args.runtime_dir / "sealed_test.npz"),
        "public_uci_status": "NOT_RUN",
        "inspection_stage": "pre_fit_label_support_and_schema_only",
        "data_seed": DATA_SEED,
        "raw_shape": list(signals.shape),
        "raw_dtype": str(signals.dtype),
        "sample_count": int(len(labels)),
        "run_group_count": int(len(np.unique(groups))),
        "cycles_per_run": int(np.bincount(groups).min()),
        "sensor_names": list(SENSOR_NAMES),
        "sampling_rate_hz": SENSOR_RATES_HZ,
        "missing_raw_values": int(np.isnan(signals).sum()),
        "missing_engineered_values": int(np.isnan(features).sum()),
        "engineered_feature_names": feature_names,
        "engineered_feature_shape": list(features.shape),
        "label_order": {str(k): v for k, v in LABEL_NAMES.items()},
        "stability_semantics": "No steady-state flag is generated. Label 0 means neither synthetic component stress exceeds its threshold; this is not an observed machine stabilization label.",
        "label_counts": {LABEL_NAMES[k]: int(v) for k, v in sorted(Counter(labels).items())},
        "split_group_counts": {s: int(np.unique(groups[sample_split == s]).size) for s in ("train", "validation", "test")},
        "split_label_support_counts": split_counts,
        "split_unit": "whole independent run groups; no group crosses splits",
        "model_fits_performed": 0,
    }
    (args.output_dir / "data_inspection.json").write_text(
        json.dumps(inspection, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(inspection, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
