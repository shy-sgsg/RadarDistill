#!/usr/bin/env python3
"""Expand and audit the frozen D2-A-R7-UV V1 identity allocation.

This script creates seed/scene identity records only. It does not call the
radar generator, create IQ, or score a detector.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import yaml

from radardistill.evaluation.d2a_r7uv_u1 import scan_historical_identities


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments" / "D2-A-R7-UV"
V1 = EXPERIMENT / "V1"
CONFIG_PATH = V1 / "config.yaml"
TEXT_EXTENSIONS = {
    ".json", ".jsonl", ".yaml", ".yml", ".csv", ".tsv", ".toml",
    ".ini", ".cfg", ".txt", ".md",
}


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a YAML mapping in {path}")
    return value


def _scenario_snr_counts(value: Any) -> dict[str, dict[float, int]]:
    if not isinstance(value, dict):
        raise ValueError("scenario SNR allocation must be a mapping")
    result: dict[str, dict[float, int]] = {}
    for scenario, raw_counts in value.items():
        items = raw_counts if isinstance(raw_counts, list) else [raw_counts]
        counts: dict[float, int] = {}
        for item in items:
            if not isinstance(item, dict):
                raise ValueError(f"invalid SNR allocation for scenario {scenario}")
            for snr, count in item.items():
                snr_value = float(snr)
                if snr_value in counts:
                    raise ValueError(f"duplicate SNR allocation for {scenario} at {snr_value:g} dB")
                counts[snr_value] = int(count)
        result[str(scenario)] = counts
    return result


def _declared_count(value: Any, name: str) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    match = re.search(r"\d[\d,]*", str(value))
    if match is None:
        raise ValueError(f"{name} does not contain a declared count")
    return int(match.group(0).replace(",", ""))


def _scene_batch(
    seed: int,
    snr_values: list[float],
    *,
    split: str,
    chunk_index: int,
    scenario_id: str | None = None,
    level: str | None = None,
    stratum_id: str | None = None,
    paired_h0_h1: bool,
    scene_template: str,
) -> dict[str, Any]:
    scene_ids = [
        scene_template.format(batch_seed=int(seed), index_within_batch=index)
        for index in range(len(snr_values))
    ]
    if len(set(scene_ids)) != len(scene_ids):
        raise ValueError(f"scene ID template repeats identities for seed {seed}")
    return {
        "batch_seed": int(seed),
        "chunk_index": int(chunk_index),
        "count": len(scene_ids),
        "scene_ids": scene_ids,
        "snr_db": [float(value) for value in snr_values],
        "scenario_id": scenario_id,
        "level": level,
        "stratum_id": stratum_id,
        "paired_h0_h1": bool(paired_h0_h1),
        "scene_role": split,
    }


def _stream(config: dict[str, Any], name: str) -> tuple[int, int]:
    record = config[name]
    base = int(record["base"])
    chunks = int(record["chunks"])
    if base <= 0 or chunks <= 0:
        raise ValueError(f"invalid seed stream {name}")
    return base, chunks


def _add_mixed_split(
    *,
    split_name: str,
    split_counts: dict[str, dict[float, int]],
    stream_config: dict[str, Any],
    batch_size: int,
    seed_step: int,
    rng: np.random.Generator,
    scene_template: str,
) -> dict[str, Any]:
    base_seed, expected_chunks = _stream(stream_config, split_name)
    scenario_order = list(split_counts)
    batches: list[dict[str, Any]] = []
    scenario_totals: dict[str, int] = {}
    per_scenario_snr: dict[str, dict[str, int]] = {}
    offset = 0
    for scenario in scenario_order:
        allocation = split_counts[scenario]
        if not allocation or any(count <= 0 for count in allocation.values()):
            raise ValueError(f"{split_name}/{scenario} has an empty SNR allocation")
        labels = np.concatenate(
            [np.full(count, snr, dtype=np.float64) for snr, count in allocation.items()]
        )
        rng.shuffle(labels)
        scenario_totals[scenario] = int(labels.size)
        per_scenario_snr[scenario] = {f"{snr:g}": int(count) for snr, count in allocation.items()}
        n_chunks = math.ceil(int(labels.size) / batch_size)
        for local_index in range(n_chunks):
            start = local_index * batch_size
            batch_labels = labels[start : start + batch_size]
            seed = base_seed + offset * seed_step
            batches.append(
                _scene_batch(
                    seed,
                    batch_labels.tolist(),
                    split=split_name,
                    chunk_index=offset,
                    scenario_id=scenario,
                    level="L3",
                    stratum_id=f"L3|{scenario}",
                    paired_h0_h1=True,
                    scene_template=scene_template,
                )
            )
            offset += 1
    if offset != expected_chunks:
        raise ValueError(
            f"{split_name} expands to {offset} chunks, config registers {expected_chunks}"
        )
    return {
        "count": sum(scenario_totals.values()),
        "paired_h0_h1": True,
        "scenario_counts": scenario_totals,
        "scenario_snr_counts": per_scenario_snr,
        "batches": batches,
    }


def _strata(config: dict[str, Any], *, include_l2: bool, include_l3: bool) -> list[dict[str, Any]]:
    physics = config["physics"]
    snrs = [float(value) for value in physics["snr_db"]]
    scenarios = [str(value) for value in physics["l3_scenarios"]]
    result: list[dict[str, Any]] = []
    if include_l2:
        for snr in snrs:
            scenario = str(physics["l2_h0_generator_scenario_id"])
            result.append(
                {
                    "level": "L2",
                    "scenario_id": scenario,
                    "snr_db": snr,
                    "stratum_id": f"L2|snr={snr:g}",
                }
            )
    if include_l3:
        for scenario in scenarios:
            for snr in snrs:
                result.append(
                    {
                        "level": "L3",
                        "scenario_id": scenario,
                        "snr_db": snr,
                        "stratum_id": f"L3|{scenario}|snr={snr:g}",
                    }
                )
    return result


def _add_stratified_split(
    *,
    split_name: str,
    strata: list[dict[str, Any]],
    count_per_stratum: int,
    stream_config: dict[str, Any],
    batch_size: int,
    seed_step: int,
    scene_template: str,
    paired_h0_h1: bool,
    scene_role: str,
) -> dict[str, Any]:
    base_seed, expected_chunks = _stream(stream_config, split_name)
    if count_per_stratum % batch_size != 0:
        raise ValueError(f"{split_name} stratum count must be divisible by batch size")
    chunks_per_stratum = count_per_stratum // batch_size
    batches: list[dict[str, Any]] = []
    offset = 0
    for stratum in strata:
        snr_values = [float(stratum["snr_db"])] * count_per_stratum
        for local_index in range(chunks_per_stratum):
            start = local_index * batch_size
            seed = base_seed + offset * seed_step
            batches.append(
                _scene_batch(
                    seed,
                    snr_values[start : start + batch_size],
                    split=scene_role,
                    chunk_index=offset,
                    scenario_id=stratum["scenario_id"],
                    level=stratum["level"],
                    stratum_id=stratum["stratum_id"],
                    paired_h0_h1=paired_h0_h1,
                    scene_template=scene_template,
                )
            )
            offset += 1
    if offset != expected_chunks:
        raise ValueError(
            f"{split_name} expands to {offset} chunks, config registers {expected_chunks}"
        )
    return {
        "count": len(strata) * count_per_stratum,
        "count_per_stratum": count_per_stratum,
        "strata": [dict(item) for item in strata],
        "paired_h0_h1": paired_h0_h1,
        "batches": batches,
    }


def _tracked_text_snapshot(base_commit: str, destination: Path) -> list[Path]:
    """Extract only committed experiment text files for the inherited scanner."""
    process = subprocess.Popen(
        ["git", "archive", "--format=tar", base_commit, "experiments"],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if process.stdout is None:
        raise RuntimeError("git archive did not provide a stream")
    paths: list[Path] = []
    with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
        for member in archive:
            if not member.isfile() or PurePosixPath(member.name).suffix.casefold() not in TEXT_EXTENSIONS:
                continue
            source = archive.extractfile(member)
            if source is None:
                raise RuntimeError(f"could not read base-commit artifact {member.name}")
            target = destination / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("wb") as handle:
                shutil.copyfileobj(source, handle)
            paths.append(target)
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"git archive failed for {base_commit} with exit code {return_code}")
    return sorted(paths, key=lambda path: path.as_posix())


def _identity_scan(base_commit: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="d2a-r7uv-v1-seed-scan-") as tmp:
        snapshot = Path(tmp)
        paths = _tracked_text_snapshot(base_commit, snapshot)
        scan = scan_historical_identities(paths, relative_to=snapshot)
        return scan


def _fixed_seed_roles(config: dict[str, Any]) -> dict[str, int]:
    training = config["training"]
    roles = {
        "v2_training_initialization": int(training["training_seed"]),
        "v2_batch_order": int(training["batch_order_seed"]),
        "v2_snr_assignment_root": int(training["snr_assignment_seed"]),
    }
    for stage in ("v2", "v3"):
        for name, value in config[stage]["statistics"].items():
            roles[f"{stage}_{name}"] = int(value)
    if len(set(roles.values())) != len(roles):
        raise ValueError("fixed V2/V3 seed roles reuse a seed value")
    return roles


def _validate_identities(
    splits: dict[str, Any],
    fixed_seed_roles: dict[str, int],
    historical: dict[str, Any],
    reserved_ranges: dict[str, list[int]],
) -> dict[str, Any]:
    all_ids: set[str] = set()
    all_batch_seeds: set[int] = set()
    stage_batch_seeds: dict[str, set[int]] = {"V2": set(), "V3": set()}
    split_counts: dict[str, int] = {}
    per_split_seed_counts: dict[str, int] = {}
    for stage_name, stage_splits in splits.items():
        for split_name, split in stage_splits.items():
            key = f"{stage_name}.{split_name}"
            ids_here: set[str] = set()
            seeds_here: set[int] = set()
            observed_count = 0
            for batch in split["batches"]:
                seed = int(batch["batch_seed"])
                ids = [str(value) for value in batch["scene_ids"]]
                if seed in seeds_here:
                    raise ValueError(f"{key} repeats batch seed {seed}")
                if ids_here.intersection(ids):
                    raise ValueError(f"{key} repeats a scene ID")
                if len(ids) != int(batch["count"]) or len(set(ids)) != len(ids):
                    raise ValueError(f"{key} has malformed scene identities")
                if len(batch["snr_db"]) != len(ids):
                    raise ValueError(f"{key} has inconsistent per-scene SNR labels")
                ids_here.update(ids)
                seeds_here.add(seed)
                observed_count += len(ids)
            if observed_count != int(split["count"]):
                raise ValueError(f"{key} scene count does not match its plan")
            if all_ids.intersection(ids_here):
                raise ValueError(f"scene IDs overlap across V splits at {key}")
            if all_batch_seeds.intersection(seeds_here):
                raise ValueError(f"batch seeds overlap across V splits at {key}")
            all_ids.update(ids_here)
            all_batch_seeds.update(seeds_here)
            stage_batch_seeds[stage_name].update(seeds_here)
            split_counts[key] = observed_count
            per_split_seed_counts[key] = len(seeds_here)

    planned_seeds = all_batch_seeds | {int(value) for value in fixed_seed_roles.values()}
    if len(planned_seeds) != len(all_batch_seeds) + len(fixed_seed_roles):
        raise ValueError("a fixed seed role collides with a planned generator batch seed")
    historical_seeds = {int(value) for value in historical["seed_values"]}
    historical_ids = {str(value) for value in historical["scene_ids"]}
    seed_collisions = sorted(planned_seeds.intersection(historical_seeds))
    scene_collisions = sorted(all_ids.intersection(historical_ids))
    if seed_collisions:
        raise ValueError(f"planned V seed collides with the base-commit scan: {seed_collisions[0]}")
    if scene_collisions:
        raise ValueError(f"planned V scene ID collides with the base-commit scan: {scene_collisions[0]}")

    range_audit: dict[str, dict[str, int]] = {}
    for stage, bounds in reserved_ranges.items():
        lower, upper = (int(bounds[0]), int(bounds[1]))
        stage_seeds = set(stage_batch_seeds[stage])
        stage_seeds.update(
            int(seed)
            for role, seed in fixed_seed_roles.items()
            if role.startswith(f"{stage.casefold()}_")
        )
        if not stage_seeds:
            raise ValueError(f"no {stage} planned seeds fall within the registered reserved range")
        outside = sorted(seed for seed in stage_seeds if seed < lower or seed > upper)
        if outside:
            raise ValueError(f"{stage} seed outside its reserved range: {outside[0]}")
        range_audit[stage] = {
            "lower": lower,
            "upper": upper,
            "planned_seed_count": len(stage_seeds),
            "historical_seed_count_in_range": sum(lower <= seed <= upper for seed in historical_seeds),
        }
        if range_audit[stage]["historical_seed_count_in_range"]:
            raise ValueError(f"historical seed value found in reserved {stage} range")

    return {
        "passed": True,
        "split_scene_counts": split_counts,
        "split_batch_seed_counts": per_split_seed_counts,
        "unique_scene_id_count": len(all_ids),
        "cross_split_scene_id_overlap_count": 0,
        "unique_batch_seed_count": len(all_batch_seeds),
        "cross_split_batch_seed_overlap_count": 0,
        "fixed_seed_role_count": len(fixed_seed_roles),
        "historical_seed_values_scanned": len(historical_seeds),
        "historical_scene_ids_scanned": len(historical_ids),
        "historical_seed_collision_count": 0,
        "historical_scene_id_collision_count": 0,
        "reserved_ranges": range_audit,
    }


def _identity_digest(values: list[Any]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(str(value).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def build_manifest(config: dict[str, Any], *, source_config_sha256: str) -> tuple[dict[str, Any], dict[str, Any]]:
    experiment = config["experiment"]
    identity = config["identity"]
    training = config["training"]
    physics = config["physics"]
    batch_size = int(identity["generation_batch_size"])
    seed_step = int(identity["seed_step"])
    scene_template = str(identity["scene_id_template"])
    snrs = [float(value) for value in physics["snr_db"]]
    scenarios = [str(value) for value in physics["l3_scenarios"]]
    if batch_size != 32 or seed_step != 1009:
        raise ValueError("V1 identity plan changed its frozen batch size or seed step")

    v2_config = config["v2"]
    v3_config = config["v3"]
    v2_streams: dict[str, Any] = v2_config["seed_streams"]
    v3_streams: dict[str, Any] = v3_config["seed_streams"]
    v2_splits: dict[str, Any] = {}
    v3_splits: dict[str, Any] = {}

    train_counts = _scenario_snr_counts(training["training_snr_per_scenario"])
    validation_counts = _scenario_snr_counts(training["validation_snr_per_scenario"])
    if list(train_counts) != scenarios or list(validation_counts) != scenarios:
        raise ValueError("train/validation scenario order differs from physics.l3_scenarios")
    snr_root = int(training["snr_assignment_seed"])
    train_rng, validation_rng = [np.random.default_rng(child) for child in np.random.SeedSequence(snr_root).spawn(2)]
    v2_splits["train"] = _add_mixed_split(
        split_name="training",
        split_counts=train_counts,
        stream_config=v2_streams,
        batch_size=batch_size,
        seed_step=seed_step,
        rng=train_rng,
        scene_template=scene_template,
    )
    v2_splits["validation"] = _add_mixed_split(
        split_name="validation",
        split_counts=validation_counts,
        stream_config=v2_streams,
        batch_size=batch_size,
        seed_step=seed_step,
        rng=validation_rng,
        scene_template=scene_template,
    )
    if v2_splits["train"]["count"] != _declared_count(training["training_scenes"], "training_scenes"):
        raise ValueError("training per-scenario allocation does not match total scene count")
    if v2_splits["validation"]["count"] != _declared_count(training["validation_scenes"], "validation_scenes"):
        raise ValueError("validation per-scenario allocation does not match total scene count")

    l1_strata = [
        {"level": "L1", "scenario_id": None, "snr_db": snr, "stratum_id": f"L1|snr={snr:g}"}
        for snr in snrs
    ]
    l2_l3_strata = _strata(config, include_l2=True, include_l3=True)
    l3_strata = _strata(config, include_l2=False, include_l3=True)
    v2_splits["l1_h0_calibration"] = _add_stratified_split(
        split_name="l1_h0_calibration",
        strata=l1_strata,
        count_per_stratum=int(v2_config["l1_h0_calibration_per_snr"]),
        stream_config=v2_streams,
        batch_size=batch_size,
        seed_step=seed_step,
        scene_template=scene_template,
        paired_h0_h1=False,
        scene_role="H0-CAL",
    )
    v2_splits["l1_h0_verification"] = _add_stratified_split(
        split_name="l1_h0_verification",
        strata=l1_strata,
        count_per_stratum=int(v2_config["l1_h0_verification_per_snr"]),
        stream_config=v2_streams,
        batch_size=batch_size,
        seed_step=seed_step,
        scene_template=scene_template,
        paired_h0_h1=False,
        scene_role="H0-VER",
    )
    for split_name, scene_role in (
        ("l2_l3_h0_calibration", "H0-CAL"),
        ("l2_l3_h0_verification", "H0-VER"),
    ):
        count_key = "l2_l3_h0_calibration_per_stratum" if scene_role == "H0-CAL" else "l2_l3_h0_verification_per_stratum"
        v2_splits[split_name] = _add_stratified_split(
            split_name=split_name,
            strata=l2_l3_strata,
            count_per_stratum=int(v2_config[count_key]),
            stream_config=v2_streams,
            batch_size=batch_size,
            seed_step=seed_step,
            scene_template=scene_template,
            paired_h0_h1=False,
            scene_role=scene_role,
        )
    v2_splits["l3_h1_development"] = _add_stratified_split(
        split_name="l3_h1_development",
        strata=l3_strata,
        count_per_stratum=int(v2_config["l3_h1_development_per_scenario_snr"]),
        stream_config=v2_streams,
        batch_size=batch_size,
        seed_step=seed_step,
        scene_template=scene_template,
        paired_h0_h1=True,
        scene_role="H1-DEV",
    )

    for split_name, scene_role in (
        ("l2_l3_h0_calibration", "H0-CAL"),
        ("l2_l3_h0_verification", "H0-VER"),
    ):
        count_key = "l2_l3_h0_calibration_per_stratum" if scene_role == "H0-CAL" else "l2_l3_h0_verification_per_stratum"
        v3_splits[split_name] = _add_stratified_split(
            split_name=split_name,
            strata=l2_l3_strata,
            count_per_stratum=int(v3_config[count_key]),
            stream_config=v3_streams,
            batch_size=batch_size,
            seed_step=seed_step,
            scene_template=scene_template,
            paired_h0_h1=False,
            scene_role=scene_role,
        )
    v3_splits["l3_h1_development"] = _add_stratified_split(
        split_name="l3_h1_development",
        strata=l3_strata,
        count_per_stratum=int(v3_config["l3_h1_development_per_scenario_snr"]),
        stream_config=v3_streams,
        batch_size=batch_size,
        seed_step=seed_step,
        scene_template=scene_template,
        paired_h0_h1=True,
        scene_role="H1-DEV",
    )

    return {
        "experiment_id": str(experiment["id"]),
        "protocol_version": str(experiment["protocol_version"]),
        "stage": "V1",
        "selected_branch": str(experiment["selected_branch"]),
        "identity": {
            "scene_id_template": scene_template,
            "generation_batch_size": batch_size,
            "seed_step": seed_step,
            "base_commit": str(identity["scan_base_commit"]),
            "source_config": str(experiment["source_config"]),
            "source_config_sha256": source_config_sha256,
            "iq_generated": False,
            "scores_generated": False,
        },
        "seed_roles": _fixed_seed_roles(config),
        "seed_streams": {
            "v2": {name: {"base": int(value["base"]), "chunks": int(value["chunks"])} for name, value in v2_streams.items()},
            "v3": {name: {"base": int(value["base"]), "chunks": int(value["chunks"])} for name, value in v3_streams.items()},
        },
        "seed_derivations": {
            "train_snr_assignment": {"root_seed": snr_root, "numpy_seedsequence_spawn_index": 0},
            "validation_snr_assignment": {"root_seed": snr_root, "numpy_seedsequence_spawn_index": 1},
            "generator_batch_seed": "base + global_chunk_index * seed_step",
            "scene_id": "scene_id_template(batch_seed, index_within_batch)",
        },
        "splits": {"V2": v2_splits, "V3": v3_splits},
    }, {
        "reserved_seed_ranges": {
            "V2": [int(value) for value in identity["v2_reserved_seed_range"]],
            "V3": [int(value) for value in identity["v3_reserved_seed_range"]],
        }
    }


def main() -> None:
    config = _load_yaml(CONFIG_PATH)
    base_commit = str(config["identity"]["scan_base_commit"])
    resolved_base = subprocess.check_output(
        ["git", "rev-parse", f"{base_commit}^{{commit}}"], cwd=ROOT, text=True
    ).strip()
    if resolved_base != subprocess.check_output(
        ["git", "rev-parse", base_commit], cwd=ROOT, text=True
    ).strip():
        raise RuntimeError("configured V1 scan base does not resolve to a commit")

    historical = _identity_scan(resolved_base)
    source_config = ROOT / str(config["experiment"]["source_config"])
    source_config_sha256 = hashlib.sha256(source_config.read_bytes()).hexdigest()
    manifest, audit_config = build_manifest(config, source_config_sha256=source_config_sha256)
    seed_roles = manifest["seed_roles"]
    audit = _validate_identities(
        manifest["splits"],
        seed_roles,
        historical,
        audit_config["reserved_seed_ranges"],
    )
    manifest["audit"] = audit
    manifest["identity_scan"] = {
        "base_commit": resolved_base,
        "scope": "all Git-tracked text artifacts under experiments/ at the configured base commit",
        "files_scanned": historical["files_scanned"],
        "bytes_scanned": historical["bytes_scanned"],
        "unique_seed_values_scanned": len(historical["seed_values"]),
        "unique_scene_ids_scanned": len(historical["scene_ids"]),
        "source_files_manifest": "seed_scan.json",
    }
    manifest["builder"] = {
        "path": "scripts/build_d2a_r7uv_v1_manifest.py",
        "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "generator_invoked": False,
    }
    seed_scan = {
        "base_commit": resolved_base,
        "scope": "all Git-tracked text artifacts under experiments/ at the configured base commit",
        "files_scanned": historical["files_scanned"],
        "bytes_scanned": historical["bytes_scanned"],
        "unique_seed_values_scanned": len(historical["seed_values"]),
        "unique_scene_ids_scanned": len(historical["scene_ids"]),
        "reserved_range_historical_seed_counts": {
            stage: details["historical_seed_count_in_range"]
            for stage, details in audit["reserved_ranges"].items()
        },
        "planned_seed_collision_count": audit["historical_seed_collision_count"],
        "planned_scene_id_collision_count": audit["historical_scene_id_collision_count"],
        "seed_values_sha256": _identity_digest(historical["seed_values"]),
        "scene_ids_sha256": _identity_digest(historical["scene_ids"]),
        "source_files": historical["source_files"],
    }
    V1.mkdir(parents=True, exist_ok=True)
    (V1 / "identity_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (V1 / "seed_scan.json").write_text(
        json.dumps(seed_scan, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        "V1 identity audit passed: "
        f"{audit['unique_scene_id_count']:,} planned scene IDs, "
        f"{audit['unique_batch_seed_count']:,} generator seeds, "
        f"{historical['files_scanned']} historical text files, "
        f"{len(historical['scene_ids']):,} historical scene IDs."
    )
    print("No radar IQ or detector scores were generated.")


if __name__ == "__main__":
    main()
