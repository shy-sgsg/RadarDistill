"""Seeded, paired scene plans for D2-A-R7-U/V."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


def balanced_snr_labels(
    count: int,
    snr_values: list[float] | tuple[float, ...],
    per_snr_counts: list[int] | tuple[int, ...],
    *,
    seed: int,
) -> np.ndarray:
    """Create a reproducible, shuffled SNR assignment with exact registered counts."""
    count = _positive_integer(count, "count")
    values = np.asarray(snr_values, dtype=np.float64)
    counts = np.asarray(per_snr_counts, dtype=np.int64)
    if values.ndim != 1 or counts.ndim != 1 or values.size == 0 or values.size != counts.size:
        raise ValueError("SNR values and counts must be nonempty vectors of equal length")
    if not np.isfinite(values).all() or np.unique(values).size != values.size:
        raise ValueError("SNR values must be distinct and finite")
    if np.any(counts < 0) or int(counts.sum()) != count:
        raise ValueError("per-SNR counts must be nonnegative and sum to count")
    labels = np.repeat(values, counts)
    np.random.default_rng(int(seed)).shuffle(labels)
    return labels


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _snr_key(value: float) -> str:
    return f"{float(value):g}"


def _make_batch(seed: int, snr_values: np.ndarray, template: str, paired: bool) -> dict[str, Any]:
    count = int(snr_values.size)
    ids = [template.format(batch_seed=int(seed), index_within_batch=index) for index in range(count)]
    if len(set(ids)) != count:
        raise ValueError("scene ID template does not produce unique identities within a batch")
    return {
        "batch_seed": int(seed),
        "count": count,
        "scene_ids": ids,
        "snr_db": [float(value) for value in snr_values],
        "paired_h0_h1": bool(paired),
    }


def _single_mixture_split(
    name: str,
    cfg: dict[str, Any],
    snr_values: list[float],
    batch_size: int,
    seed_step: int,
    template: str,
    order_seed: int,
) -> dict[str, Any]:
    total = _positive_integer(cfg.get("paired_scenes"), f"{name}.paired_scenes")
    per_snr = [int(value) for value in cfg["per_snr"]]
    if len(per_snr) != len(snr_values) or sum(per_snr) != total:
        raise ValueError(f"{name} SNR allocation does not match its paired scene total")
    chunk_count = _positive_integer(cfg.get("chunks"), f"{name}.chunks")
    expected_chunks = (total + batch_size - 1) // batch_size
    if chunk_count != expected_chunks:
        raise ValueError(f"{name} chunk count does not match generation batch size")
    base_seed = int(cfg["base_seed"])
    labels = balanced_snr_labels(total, snr_values, per_snr, seed=order_seed)
    batches = []
    offset = 0
    for chunk_index in range(chunk_count):
        size = min(batch_size, total - offset)
        seed = base_seed + chunk_index * seed_step
        batch = _make_batch(seed, labels[offset : offset + size], template, paired=True)
        batch["chunk_index"] = chunk_index
        batches.append(batch)
        offset += size
    expected_last = base_seed + (chunk_count - 1) * seed_step
    if int(cfg.get("last_seed", expected_last)) != expected_last:
        raise ValueError(f"{name} registered last seed is inconsistent")
    return {
        "count": total,
        "per_snr": {_snr_key(snr): count for snr, count in zip(snr_values, per_snr, strict=True)},
        "paired_h0_h1": True,
        "batches": batches,
    }


def _condition_split(
    name: str,
    cfg: dict[str, Any],
    snr_values: list[float],
    batch_size: int,
    seed_step: int,
    template: str,
    *,
    paired: bool,
) -> dict[str, Any]:
    count_per_snr = _positive_integer(cfg.get("per_snr"), f"{name}.per_snr")
    total = _positive_integer(cfg.get("cpi"), f"{name}.cpi")
    if total != count_per_snr * len(snr_values):
        raise ValueError(f"{name} total does not match its per-SNR count")
    expected_chunks = (count_per_snr + batch_size - 1) // batch_size
    chunks_per_snr = _positive_integer(cfg.get("chunks_per_snr", expected_chunks), f"{name}.chunks_per_snr")
    if chunks_per_snr != expected_chunks:
        raise ValueError(f"{name} chunks_per_snr does not match batch size")
    base_seed = int(cfg["base_seed"])
    condition_stride = _positive_integer(cfg["snr_seed_stride"], f"{name}.snr_seed_stride")
    batches = []
    intervals = []
    for snr_index, snr in enumerate(snr_values):
        condition_base = base_seed + snr_index * condition_stride
        remaining = count_per_snr
        for chunk_index in range(chunks_per_snr):
            size = min(batch_size, remaining)
            seed = condition_base + chunk_index * seed_step
            batch = _make_batch(seed, np.full(size, float(snr)), template, paired=paired)
            batch["chunk_index"] = chunk_index
            batch["snr_index"] = snr_index
            batches.append(batch)
            remaining -= size
        intervals.append(
            {
                "snr_db": float(snr),
                "first_seed": condition_base,
                "last_seed": condition_base + (chunks_per_snr - 1) * seed_step,
            }
        )
    expected_last = max(entry["last_seed"] for entry in intervals)
    if int(cfg.get("last_seed", expected_last)) != expected_last:
        raise ValueError(f"{name} registered last seed is inconsistent")
    return {
        "count": total,
        "per_snr": {_snr_key(snr): count_per_snr for snr in snr_values},
        "paired_h0_h1": bool(paired),
        "seed_intervals": intervals,
        "batches": batches,
    }


def build_u1_manifest(config: dict[str, Any], *, order_seed: int) -> dict[str, Any]:
    """Expand the frozen U1 split plan into deterministic scene IDs and batch seeds."""
    try:
        physics = config["physics"]
        u1 = config["u1"]
        snr_values = [float(value) for value in physics["snr_db"]]
        batch_size = _positive_integer(u1["generation_batch_size"], "generation_batch_size")
        seed_step = _positive_integer(u1["seed_step_by_chunk"], "seed_step_by_chunk")
        template = str(u1["scene_id_template"])
        splits_cfg = u1["splits"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("configuration is missing the frozen U1 data plan") from exc
    if not snr_values or len(set(snr_values)) != len(snr_values):
        raise ValueError("physics.snr_db must contain distinct conditions")
    required = {"train", "validation", "h0_calibration", "h0_verification", "h1_development"}
    if set(splits_cfg) != required:
        raise ValueError("U1 split plan must define exactly the five registered splits")
    output: dict[str, Any] = {
        "experiment_id": str(config.get("experiment", {}).get("id", "D2-A-R7-UV")),
        "protocol_version": str(
            config.get("u1", {}).get("protocol_version", config.get("experiment", {}).get("protocol_version", "1.0"))
        ),
        "snr_db": snr_values,
        "generation_batch_size": batch_size,
        "seed_step_by_chunk": seed_step,
        "scene_id_template": template,
        "iq_persisted": False,
        "splits": {},
    }
    for index, name in enumerate(("train", "validation")):
        output["splits"][name] = _single_mixture_split(
            name,
            splits_cfg[name],
            snr_values,
            batch_size,
            seed_step,
            template,
            order_seed + index,
        )
    for name, paired in (
        ("h0_calibration", False),
        ("h0_verification", False),
        ("h1_development", False),
    ):
        output["splits"][name] = _condition_split(
            name,
            splits_cfg[name],
            snr_values,
            batch_size,
            seed_step,
            template,
            paired=paired,
        )
    audit_u1_manifest(output)
    return output


_SCENE_ID_PATTERN = re.compile(r"d2a-scene-\d+-\d+")
_SEED_FIELD_PATTERN = re.compile(
    r"(?i)(?:[\w.-]*seed[\w.-]*|seed)\s*[\"']?\s*[:=]\s*(?:\[[^\]]*\]|[\"']?-?\d+(?:\.\d+)?)"
)
_INTEGER_PATTERN = re.compile(r"-?\d+")


def _collect_seed_values(value: Any, seeds: set[int], key: str = "") -> None:
    if isinstance(value, dict):
        for name, item in value.items():
            _collect_seed_values(item, seeds, str(name))
    elif isinstance(value, list):
        for item in value:
            _collect_seed_values(item, seeds, key)
    elif "seed" in key.casefold():
        if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
            seeds.add(int(value))
        elif isinstance(value, str):
            stripped = value.strip()
            if re.fullmatch(r"-?\d+", stripped):
                seeds.add(int(stripped))
            elif stripped.startswith("[") and stripped.endswith("]"):
                seeds.update(int(token) for token in _INTEGER_PATTERN.findall(stripped))


def scan_historical_identities(
    paths: list[str | Path] | tuple[str | Path, ...], *, relative_to: str | Path | None = None
) -> dict[str, Any]:
    """Scan historical text artifacts for exact D2-A scene IDs and registered seed values."""
    seeds: set[int] = set()
    scene_ids: set[str] = set()
    scanned_files: set[str] = set()
    bytes_scanned = 0
    base_path = Path(relative_to).resolve() if relative_to is not None else None
    for candidate in sorted({Path(path) for path in paths}, key=lambda item: item.as_posix()):
        if not candidate.is_file():
            raise FileNotFoundError(f"historical identity source is missing: {candidate}")
        source = candidate.read_text(encoding="utf-8", errors="replace")
        if base_path is None:
            display_path = candidate.as_posix()
        else:
            try:
                display_path = candidate.resolve().relative_to(base_path).as_posix()
            except ValueError:
                display_path = candidate.as_posix()
        scanned_files.add(display_path)
        bytes_scanned += candidate.stat().st_size
        scene_ids.update(_SCENE_ID_PATTERN.findall(source))
        suffix = candidate.suffix.casefold()
        if suffix == ".csv":
            for row in csv.DictReader(source.splitlines()):
                for key, value in row.items():
                    if key and "seed" in key.casefold() and value:
                        _collect_seed_values(value, seeds, key)
        elif suffix in {".json", ".jsonl"}:
            try:
                if suffix == ".json":
                    _collect_seed_values(json.loads(source), seeds)
                else:
                    for line in source.splitlines():
                        if line.strip():
                            _collect_seed_values(json.loads(line), seeds)
            except json.JSONDecodeError:
                for match in _SEED_FIELD_PATTERN.finditer(source):
                    seeds.update(int(token) for token in _INTEGER_PATTERN.findall(match.group(0)))
        else:
            for match in _SEED_FIELD_PATTERN.finditer(source):
                seeds.update(int(token) for token in _INTEGER_PATTERN.findall(match.group(0)))
    return {
        "seed_values": sorted(seeds),
        "scene_ids": sorted(scene_ids),
        "files_scanned": len(scanned_files),
        "bytes_scanned": bytes_scanned,
        "source_files": sorted(scanned_files),
    }


def audit_u1_manifest(
    manifest: dict[str, Any],
    *,
    historical_seed_values: list[int] | tuple[int, ...] = (),
    historical_scene_ids: list[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    """Check exact counts, SNR allocations, unique IDs, and cross-split seed identity."""
    if not isinstance(manifest, dict) or not isinstance(manifest.get("splits"), dict):
        raise ValueError("manifest must contain split records")
    all_ids: set[str] = set()
    all_seeds: set[int] = set()
    split_ids: dict[str, set[str]] = {}
    split_counts: dict[str, int] = {}
    per_snr_counts: dict[str, dict[str, int]] = {}
    expected_values = {float(value) for value in manifest.get("snr_db", [])}
    for split_name, split in manifest["splits"].items():
        batches = split.get("batches")
        if not isinstance(batches, list) or not batches:
            raise ValueError(f"{split_name} must contain generated batch identities")
        ids_here: set[str] = set()
        seeds_here: set[int] = set()
        observed_snr: Counter[str] = Counter()
        observed_count = 0
        for batch in batches:
            seed = int(batch["batch_seed"])
            ids = [str(value) for value in batch["scene_ids"]]
            snrs = [float(value) for value in batch["snr_db"]]
            if len(ids) != int(batch["count"]) or len(snrs) != len(ids):
                raise ValueError(f"{split_name} batch count, IDs, and SNR labels differ")
            if seed in seeds_here:
                raise ValueError(f"{split_name} repeats a batch seed")
            if len(set(ids)) != len(ids):
                raise ValueError(f"{split_name} repeats a scene ID")
            if any(value not in expected_values for value in snrs):
                raise ValueError(f"{split_name} contains an unregistered SNR")
            if ids_here.intersection(ids):
                raise ValueError(f"{split_name} repeats a scene ID across batches")
            seeds_here.add(seed)
            ids_here.update(ids)
            observed_count += len(ids)
            observed_snr.update(_snr_key(value) for value in snrs)
        if observed_count != int(split["count"]):
            raise ValueError(f"{split_name} scene count does not match its plan")
        if dict(observed_snr) != {str(k): int(v) for k, v in split["per_snr"].items()}:
            raise ValueError(f"{split_name} per-SNR allocation does not match its plan")
        overlap = all_ids.intersection(ids_here)
        if overlap:
            raise ValueError(f"cross-split scene ID overlap: {next(iter(overlap))}")
        seed_overlap = all_seeds.intersection(seeds_here)
        if seed_overlap:
            raise ValueError(f"cross-split seed overlap: {min(seed_overlap)}")
        all_ids.update(ids_here)
        all_seeds.update(seeds_here)
        split_ids[split_name] = ids_here
        split_counts[split_name] = observed_count
        per_snr_counts[split_name] = dict(sorted(observed_snr.items(), key=lambda item: float(item[0])))
    historical = {int(value) for value in historical_seed_values}
    collision = historical.intersection(all_seeds)
    if collision:
        raise ValueError(f"historical seed collision: {min(collision)}")
    historical_ids = {str(value) for value in historical_scene_ids}
    id_collision = historical_ids.intersection(all_ids)
    if id_collision:
        raise ValueError(f"historical scene ID collision: {min(id_collision)}")
    return {
        "passed": True,
        "split_counts": split_counts,
        "per_snr_counts": per_snr_counts,
        "unique_scene_id_count": len(all_ids),
        "cross_split_scene_id_overlap_count": 0,
        "unique_batch_seed_count": len(all_seeds),
        "cross_split_seed_overlap_count": 0,
        "historical_seed_collision_count": 0,
        "historical_seeds_scanned": len(historical),
        "historical_scene_id_collision_count": 0,
        "historical_scene_ids_scanned": len(historical_ids),
    }


def target_cut_indices(
    target_range_cells: Any,
    target_doppler_hz: Any,
    range_axis_cells: Any,
    doppler_axis_hz: Any,
    *,
    prf_hz: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Map continuous H1 truth to nearest range and PRF-periodic Doppler CUT."""
    ranges = np.asarray(target_range_cells, dtype=np.float64)
    frequencies = np.asarray(target_doppler_hz, dtype=np.float64)
    range_axis = np.asarray(range_axis_cells, dtype=np.float64)
    doppler_axis = np.asarray(doppler_axis_hz, dtype=np.float64)
    if ranges.ndim != 1 or frequencies.shape != ranges.shape or ranges.size == 0:
        raise ValueError("target range and Doppler truth must be matching nonempty vectors")
    if range_axis.ndim != 1 or doppler_axis.ndim != 1 or range_axis.size == 0 or doppler_axis.size == 0:
        raise ValueError("physical axes must be nonempty one-dimensional arrays")
    if not np.isfinite(prf_hz) or prf_hz <= 0 or not all(
        np.isfinite(array).all() for array in (ranges, frequencies, range_axis, doppler_axis)
    ):
        raise ValueError("truth, axes, and PRF must be finite")
    range_indices = np.argmin(np.abs(ranges[:, None] - range_axis[None, :]), axis=1)
    errors = (doppler_axis[None, :] - frequencies[:, None] + prf_hz / 2.0) % prf_hz - prf_hz / 2.0
    doppler_indices = np.argmin(np.abs(errors), axis=1)
    return range_indices.astype(np.int64), doppler_indices.astype(np.int64)
