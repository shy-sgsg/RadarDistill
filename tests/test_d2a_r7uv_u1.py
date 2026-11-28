from __future__ import annotations

import numpy as np
import pytest

from radardistill.evaluation.d2a_r7uv_u1 import (
    audit_u1_manifest,
    build_u1_manifest,
    balanced_snr_labels,
    target_cut_indices,
    scan_historical_identities,
)


def minimal_config():
    return {
        "physics": {"snr_db": [-10, 0, 10], "pulses": 130, "range_cells": 32, "prf_hz": 1300},
        "u1": {
            "generation_batch_size": 4,
            "seed_step_by_chunk": 1009,
            "scene_id_template": "d2a-scene-{batch_seed}-{index_within_batch}",
            "splits": {
                "train": {"paired_scenes": 7, "per_snr": [3, 2, 2], "base_seed": 1000000, "chunks": 2, "last_seed": 1001009},
                "validation": {"paired_scenes": 3, "per_snr": [1, 1, 1], "base_seed": 2000000, "chunks": 1, "last_seed": 2000000},
                "h0_calibration": {"cpi": 6, "per_snr": 2, "base_seed": 3000000, "snr_seed_stride": 10000, "chunks_per_snr": 1},
                "h0_verification": {"cpi": 6, "per_snr": 2, "base_seed": 4000000, "snr_seed_stride": 10000, "chunks_per_snr": 1},
                "h1_development": {"cpi": 6, "per_snr": 2, "base_seed": 5000000, "snr_seed_stride": 10000, "chunks_per_snr": 1},
            },
        },
    }


def test_balanced_snr_labels_are_deterministic_and_exact():
    first = balanced_snr_labels(7, [-10, 0, 10], [3, 2, 2], seed=42)
    second = balanced_snr_labels(7, [-10, 0, 10], [3, 2, 2], seed=42)
    assert np.array_equal(first, second)
    assert [int(np.count_nonzero(first == value)) for value in (-10, 0, 10)] == [3, 2, 2]


def test_manifest_expands_expected_counts_and_disjoint_ids():
    manifest = build_u1_manifest(minimal_config(), order_seed=17)
    audit = audit_u1_manifest(manifest)
    assert audit["passed"] is True
    assert audit["split_counts"] == {
        "train": 7,
        "validation": 3,
        "h0_calibration": 6,
        "h0_verification": 6,
        "h1_development": 6,
    }
    assert audit["unique_scene_id_count"] == 28
    assert audit["cross_split_scene_id_overlap_count"] == 0
    assert audit["cross_split_seed_overlap_count"] == 0


def test_manifest_audit_rejects_scene_id_overlap_and_seed_collision():
    manifest = build_u1_manifest(minimal_config(), order_seed=17)
    manifest["splits"]["validation"]["batches"][0]["scene_ids"][0] = (
        manifest["splits"]["train"]["batches"][0]["scene_ids"][0]
    )
    with pytest.raises(ValueError, match="scene ID"):
        audit_u1_manifest(manifest)


def test_manifest_audit_checks_historical_seed_values():
    manifest = build_u1_manifest(minimal_config(), order_seed=17)
    with pytest.raises(ValueError, match="historical seed"):
        audit_u1_manifest(manifest, historical_seed_values=[1000000])


def test_target_cut_indices_use_nearest_range_and_wrapped_doppler():
    range_axis_cell = np.arange(32, dtype=np.float64)
    doppler_axis_hz = np.fft.fftshift(np.fft.fftfreq(130, d=1 / 1300))
    ranges, dopplers = target_cut_indices(
        np.asarray([10.49, 10.51, 10.49, 10.51]),
        np.asarray([649.0, -649.0, 639.0, -639.0]),
        range_axis_cell,
        doppler_axis_hz,
        prf_hz=1300.0,
    )
    assert ranges.tolist() == [10, 11, 10, 11]
    assert dopplers.tolist() == [0, 0, 129, 1]



def test_manifest_audit_rejects_historical_scene_id_collision():
    manifest = build_u1_manifest(minimal_config(), order_seed=17)
    existing_id = manifest["splits"]["train"]["batches"][0]["scene_ids"][0]
    with pytest.raises(ValueError, match="historical scene ID"):
        audit_u1_manifest(manifest, historical_scene_ids=[existing_id])


def test_historical_identity_scan_reads_json_and_csv(tmp_path):
    json_path = tmp_path / "old_manifest.json"
    json_path.write_text(
        '{"scene_records":[{"batch_seed":12345,"scene_id":"d2a-scene-12345-0"}]}',
        encoding="utf-8",
    )
    csv_path = tmp_path / "old_manifest.csv"
    csv_path.write_text(
        "scene_id,generation_seed\nd2a-scene-67890-1,67890\n",
        encoding="utf-8",
    )

    result = scan_historical_identities([json_path, csv_path], relative_to=tmp_path)

    assert result["seed_values"] == [12345, 67890]
    assert result["scene_ids"] == ["d2a-scene-12345-0", "d2a-scene-67890-1"]
    assert result["files_scanned"] == 2
    assert result["source_files"] == ["old_manifest.csv", "old_manifest.json"]


def test_u1_manifest_retains_its_generation_protocol_version():
    config = minimal_config()
    config["experiment"] = {"protocol_version": "1.2"}
    config["u1"]["protocol_version"] = "1.1"

    manifest = build_u1_manifest(config, order_seed=17)

    assert manifest["protocol_version"] == "1.1"
