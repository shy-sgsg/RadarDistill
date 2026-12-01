import itertools
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_d2a_r9 as runner


def test_r9_factor_and_split_counts():
    config, _ = runner.load_configs()

    assert len(runner.full_factor_grid(config)) == 162
    assert len(runner.h0_factor_grid(config)) == 27
    assert runner.split_sizes(config) == {
        "train_pairs": 82944,
        "validation_pairs": 20736,
        "calibration_scenes": 55296,
        "verification_scenes": 55296,
        "development_scenes": 82944,
        "training_rows_per_arm": 2654208,
        "validation_rows_per_arm": 41472,
    }


def test_r9_split_ids_are_disjoint():
    config, _ = runner.load_configs()
    ranges = runner.split_seed_ranges(config)
    seeds = {
        split: set(range(bounds[0], bounds[1] + 1))
        for split, bounds in ranges.items()
    }

    for left, right in itertools.combinations(seeds, 2):
        assert seeds[left].isdisjoint(seeds[right])


def test_r9_preflight_refuses_missing_cuda(tmp_path, monkeypatch):
    config, source = runner.load_configs()

    def unavailable(_device):
        raise RuntimeError("cuda:0 unavailable in test")

    monkeypatch.setattr(runner, "require_cuda_device", unavailable)
    with pytest.raises(RuntimeError, match="cuda:0 unavailable"):
        runner.run_preflight(tmp_path, config, source, sample_scenes=1)

    assert not (tmp_path / "experiments/D2-A-R9/preflight.json").exists()


def test_saved_h1_metadata_restores_requested_scnr_factor():
    row = {
        "requested_rd_cut_scnr_db": "12.0",
        "clutter_id": "homogeneous",
    }

    restored = runner._normalize_h1_metadata(row)

    assert restored["scnr_db"] == 12.0
