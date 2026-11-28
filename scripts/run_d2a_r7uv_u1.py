from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from radardistill.evaluation.d2a_r7d import make_no_clutter_pair
from radardistill.evaluation.d2a_r7uv_u1 import (
    audit_u1_manifest,
    build_u1_manifest,
    scan_historical_identities,
)
from radardistill.simulation.d2a import generate_d2a_paired_batch

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments" / "D2-A-R7-UV"
OUTPUT = EXPERIMENT / "U1"
TEXT_EXTENSIONS = {".json", ".jsonl", ".yaml", ".yml", ".csv", ".tsv", ".toml", ".ini", ".cfg", ".txt", ".md"}
GENERATED_SPLITS = ("train", "validation", "h1_development")
LINEAR_METRICS = {
    "target_range_cell": "range cell",
    "target_radial_velocity_mps": "m/s",
    "target_azimuth_deg": "degree",
    "target_amplitude": "linear amplitude",
    "noise_power": "complex noise power",
}
CIRCULAR_METRICS = {
    "target_doppler_hz": 1300.0,
    "target_phase_rad": 2.0 * np.pi,
}


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a YAML mapping in {path}")
    return value


def _tracked_text_sources() -> list[Path]:
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    return sorted(
        (
            ROOT / relative
            for relative in tracked
            if relative.startswith("experiments/")
            and not relative.startswith("experiments/D2-A-R7-UV/")
            and Path(relative).suffix.casefold() in TEXT_EXTENSIONS
        ),
        key=lambda path: path.as_posix(),
    )


def _velocity_for_batch(seed: int, count: int, velocity_interval: list[float]) -> np.ndarray:
    child_index = 3
    child = np.random.SeedSequence(int(seed)).spawn(4)[child_index]
    return np.random.default_rng(child).uniform(float(velocity_interval[0]), float(velocity_interval[1]), size=count)


def _record_generated_truth(
    split_name: str,
    split: dict[str, Any],
    generator_config: dict[str, Any],
    config: dict[str, Any],
    counts: Counter[str],
) -> None:
    velocity_interval = config["physics"]["target_velocity_mps"]
    prf_hz = float(config["physics"]["prf_hz"])
    full_development_truth = split_name == "h1_development"
    for batch_index, planned in enumerate(split["batches"]):
        seed = int(planned["batch_seed"])
        count = int(planned["count"])
        snr_db = np.asarray(planned["snr_db"], dtype=np.float64)
        velocity = _velocity_for_batch(seed, count, velocity_interval)
        generated = generate_d2a_paired_batch(
            count,
            seed,
            snr_db,
            0.0,
            generator_config,
            scenario_id="separated",
            target_radial_velocity_mps=velocity,
        )
        h0, h1 = make_no_clutter_pair(generated)
        expected_h1 = np.asarray(generated.noise_iq + generated.target_signal_iq, dtype=np.complex64)
        if not np.array_equal(h0, generated.noise_iq) or not np.array_equal(h1, expected_h1):
            raise RuntimeError(f"{split_name} seed {seed} violates the registered common-noise pair")
        planned_ids = [str(value) for value in planned["scene_ids"]]
        actual_ids = [str(value) for value in generated.base_scene_id]
        if actual_ids != planned_ids:
            raise RuntimeError(f"{split_name} seed {seed} produced scene IDs outside its manifest")
        if not np.array_equal(np.asarray(generated.snr_db, dtype=np.float64), snr_db):
            raise RuntimeError(f"{split_name} seed {seed} changed its registered SNR labels")

        records = []
        for index, scene_id in enumerate(planned_ids):
            record = {
                "scene_id": scene_id,
                "batch_seed": seed,
                "index_within_batch": index,
                "snr_db": float(generated.snr_db[index]),
                "hypothesis_pair": ["H0", "H1"] if split_name != "h1_development" else None,
                "hypothesis": "H1" if full_development_truth else "H1_truth_for_paired_training_scene",
                "target_range_cell": float(generated.truth_target_range_cell[index]),
                "target_doppler_hz": float(generated.truth_target_doppler_hz[index]),
                "target_radial_velocity_mps": float(generated.truth_target_radial_velocity_mps[index]),
            }
            if full_development_truth:
                record.update(
                    {
                        "target_azimuth_deg": float(generated.truth_target_azimuth_deg[index]),
                        "target_phase_rad": float(generated.truth_target_phase_rad[index]),
                        "target_amplitude": float(generated.truth_target_amplitude[index]),
                        "noise_power": float(generated.noise_power[index]),
                    }
                )
            records.append(record)
            counts[str(float(generated.snr_db[index]))] += 1
        planned["h1_truth_records"] = records
        planned["pair_integrity"] = "PASS: H0 equals noise; H1 equals the same noise plus target"
        del generated, h0, h1, expected_h1
        if (batch_index + 1) % 200 == 0 or batch_index + 1 == len(split["batches"]):
            completed = sum(int(item.get("count", 0)) for item in split["batches"][: batch_index + 1])
            print(f"  {split_name}: {completed}/{split['count']} paired scenes", flush=True)


def _summarize(values: list[float], circular_period: float | None = None) -> dict[str, float | None]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("distribution values must be finite and nonempty")
    if circular_period is None:
        return {
            "mean": float(np.mean(array)),
            "std": float(np.std(array)),
            "min": float(np.min(array)),
            "p50": float(np.quantile(array, 0.5)),
            "max": float(np.max(array)),
        }
    angles = 2.0 * np.pi * array / circular_period
    resultant = np.mean(np.exp(1j * angles))
    resultant_length = min(1.0, max(0.0, float(abs(resultant))))
    mean_angle = float(np.angle(resultant) % (2.0 * np.pi))
    circular_std = circular_period / (2.0 * np.pi) * np.sqrt(-2.0 * np.log(max(resultant_length, 1e-15)))
    return {
        "mean": mean_angle * circular_period / (2.0 * np.pi),
        "std": float(circular_std),
        "min": float(np.min(array)),
        "p50": None,
        "max": float(np.max(array)),
    }


def _write_distribution(manifest: dict[str, Any], destination: Path, prf_hz: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split_name, split in manifest["splits"].items():
        per_snr: dict[str, list[dict[str, Any]]] = {str(float(value)): [] for value in manifest["snr_db"]}
        for batch in split["batches"]:
            for record in batch.get("h1_truth_records", []):
                per_snr[str(float(record["snr_db"]))].append(record)
        for snr_key, planned_count in split["per_snr"].items():
            records = per_snr.get(str(float(snr_key)), [])
            expected_count = int(planned_count)
            rows.append(
                {
                    "split": split_name,
                    "snr_db": float(snr_key),
                    "scene_count": expected_count,
                    "metric": "",
                    "n": 0,
                    "mean": "",
                    "std": "",
                    "min": "",
                    "p50": "",
                    "max": "",
                    "unit": "",
                    "statistic_method": "planned identity count; H0 CAL/VER target truth withheld",
                }
            )
            if not records:
                continue
            if len(records) != expected_count:
                raise RuntimeError(f"{split_name} SNR {snr_key} truth count differs from its plan")
            metric_names = [name for name in LINEAR_METRICS if name in records[0]]
            metric_names.extend(name for name in CIRCULAR_METRICS if name in records[0])
            for metric in metric_names:
                stats = _summarize(
                    [float(record[metric]) for record in records],
                    CIRCULAR_METRICS.get(metric),
                )
                rows.append(
                    {
                        "split": split_name,
                        "snr_db": float(snr_key),
                        "scene_count": expected_count,
                        "metric": metric,
                        "n": len(records),
                        **stats,
                        "unit": LINEAR_METRICS.get(metric, "Hz" if metric == "target_doppler_hz" else "radian"),
                        "statistic_method": "circular mean/std; p50 omitted" if metric in CIRCULAR_METRICS else "arithmetic",
                    }
                )
    fields = ("split", "snr_db", "scene_count", "metric", "n", "mean", "std", "min", "p50", "max", "unit", "statistic_method")
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def _write_analysis(
    manifest: dict[str, Any], audit: dict[str, Any], scan: dict[str, Any], distribution: list[dict[str, Any]],
    destination: Path,
) -> None:
    generated_rows = [row for row in distribution if row["metric"]]
    lines = [
        "# U1 Data Generation and Split Audit",
        "",
        "**Experiment:** D2-A-R7-UV, protocol v1.1  ",
        "**Status:** U1 manifest and truth metadata generated; full IQ was not persisted  ",
        "",
        "## Identity audit",
        "",
        f"- Historical tracked text files scanned under `experiments/`: {scan['files_scanned']} ({scan['bytes_scanned']:,} bytes).",
        f"- Unique historical seed values scanned: {scan.get('unique_seed_values_scanned', len(scan.get('seed_values', []))):,}.",
        f"- Unique historical D2-A scene IDs scanned: {scan.get('unique_scene_ids_scanned', len(scan.get('scene_ids', []))):,}.",
        f"- New unique scene IDs: {audit['unique_scene_id_count']:,}; duplicate IDs and seed reuse across splits: 0.",
        "- Historical seed and exact scene-ID collisions: 0.",
        "- Scan sources are listed in `scene_manifest.json`; the source artifacts remain unchanged.",
        "",
        "## Split counts",
        "",
        "| Split | CPI/base scenes | SNR counts (-10/0/10 dB) | Role |",
        "|---|---:|---:|---|",
    ]
    roles = {
        "train": "paired H0/H1 truth-only training",
        "validation": "paired H0/H1 truth-only selection",
        "h0_calibration": "H0 threshold calibration only",
        "h0_verification": "independent H0 verification only",
        "h1_development": "H1 method comparison and nuisance characterization",
    }
    for split_name, split in manifest["splits"].items():
        counts = [int(split["per_snr"][f"{float(value):g}"]) for value in manifest["snr_db"]]
        lines.append(f"| {split_name} | {split['count']:,} | {counts[0]:,} / {counts[1]:,} / {counts[2]:,} | {roles[split_name]} |")
    lines.extend(
        [
            "",
            "## Generation and truth handling",
            "",
            "Train, validation, and H1 Development were replayed with the registered D2-A generator, the fixed `SeedSequence(batch_seed).spawn(4)[3]` velocity stream, and the in-memory one-scatterer setting for discarded clutter. Each batch passed exact common-noise reconstruction and scene-ID/SNR checks. Their IQ arrays were discarded after extracting metadata. H0 Calibration and Verification identities are frozen in the manifest; their IQ is generated on demand for U5 and no target truth is present in those records.",
            "",
            "Train/validation store continuous H1 range, wrapped Doppler, and radial velocity for paired truth labels. H1 Development additionally stores azimuth, amplitude, initial phase, and noise power. Circular mean/std are used for wrapped Doppler and phase; a linear median is omitted for those circular variables.",
            "",
            "## Scope and interpretation",
            "",
            "The three SNR allocations are exact and independent by split. Development nuisance and truth distributions are empirical over the generated H1 Development scenes; train/validation truth summaries describe the registered training draws. H0 CAL/VER rows report registered counts only because their latent target amplitude is not exposed in those manifests. This artifact is a data/identity audit, not a model-performance result.",
            "",
            f"Distribution rows with generated truth metadata: {len(generated_rows)}.",
            "",
            "`iq_persisted` is false. No model was trained and no threshold or blind evaluation was performed in U1.",
            "",
        ]
    )
    destination.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    start = time.monotonic()
    config = _load_yaml(EXPERIMENT / "master_config.yaml")
    if str(config["experiment"]["protocol_version"]) != "1.1":
        raise RuntimeError("U1 data generation requires frozen master protocol v1.1")
    historical_paths = _tracked_text_sources()
    historical = scan_historical_identities(historical_paths, relative_to=ROOT)
    manifest = build_u1_manifest(config, order_seed=int(config["u1"]["order_seed"]))
    audit = audit_u1_manifest(
        manifest,
        historical_seed_values=historical["seed_values"],
        historical_scene_ids=historical["scene_ids"],
    )
    manifest["historical_identity_scan"] = {
        "scope": "all Git-tracked text files under experiments/ at the base commit, excluding this new experiment",
        "files_scanned": historical["files_scanned"],
        "bytes_scanned": historical["bytes_scanned"],
        "unique_seed_values_scanned": len(historical["seed_values"]),
        "unique_scene_ids_scanned": len(historical["scene_ids"]),
        "historical_seed_collision_count": audit["historical_seed_collision_count"],
        "historical_scene_id_collision_count": audit["historical_scene_id_collision_count"],
        "source_files": historical["source_files"],
    }
    manifest["generator"] = {
        "source_config": "experiments/D2-A-E001/config.yaml",
        "scenario_id": "separated",
        "cnr_db": 0.0,
        "discarded_clutter_scatterer_count": int(config["u1"]["discarded_clutter_scatterer_count"]),
        "target_velocity_seedsequence_child": int(config["u1"]["target_velocity_seedsequence_child"]),
        "target_velocity_interval_mps": list(config["physics"]["target_velocity_mps"]),
        "no_clutter_pair": "H0=noise; H1=the same noise plus target signal",
        "iq_persisted": False,
    }

    source_config = _load_yaml(ROOT / config["physics"]["source_config"])
    generator_config = source_config
    generator_config["clutter"]["scatterer_count"] = int(config["u1"]["discarded_clutter_scatterer_count"])
    if int(generator_config["radar"]["channel_count"]) != int(config["physics"]["channels"]):
        raise RuntimeError("source channel count differs from the frozen U1 config")
    if int(generator_config["radar"]["pulse_count"]) != int(config["physics"]["pulses"]):
        raise RuntimeError("source pulse count differs from the frozen U1 config")
    if int(generator_config["radar"]["range_bin_count"]) != int(config["physics"]["range_cells"]):
        raise RuntimeError("source range count differs from the frozen U1 config")
    if float(generator_config["radar"]["prf_hz"]) != float(config["physics"]["prf_hz"]):
        raise RuntimeError("source PRF differs from the frozen U1 config")

    for split_name in GENERATED_SPLITS:
        print(f"Generating replayable truth metadata for {split_name}...", flush=True)
        _record_generated_truth(split_name, manifest["splits"][split_name], generator_config, config, Counter())

    output_counts = {
        name: int(split["count"]) for name, split in manifest["splits"].items()
    }
    if output_counts != audit["split_counts"]:
        raise RuntimeError("generated split totals differ from their audited identity manifest")
    (OUTPUT / "scene_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (OUTPUT / "split_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    distribution_path = OUTPUT / "data_distribution.csv"
    distribution = _write_distribution(manifest, distribution_path, float(config["physics"]["prf_hz"]))
    elapsed = time.monotonic() - start
    _write_analysis(manifest, audit, historical, distribution, OUTPUT / "analysis.md")
    print(f"U1 outputs written under {OUTPUT.relative_to(ROOT)} in {elapsed:.2f}s", flush=True)
    print(json.dumps({"split_counts": audit["split_counts"], "unique_scene_id_count": audit["unique_scene_id_count"], "historical_seeds": len(historical["seed_values"]), "historical_scene_ids": len(historical["scene_ids"]), "files_scanned": historical["files_scanned"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
