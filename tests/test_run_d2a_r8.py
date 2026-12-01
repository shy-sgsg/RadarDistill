from pathlib import Path
import csv
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_d2a_r8 as runner

from run_d2a_r8 import (
    CAL_METHODS,
    METHODS,
    PFA_POINTS,
    _write_csv,
    _group_rows_h0,
    _group_rows_h1,
    full_factor_grid,
    h0_factor_grid,
    random_cut,
    sample_negative_cuts,
    scene_seed,
    training_row_count,
)


def _config():
    return yaml.safe_load((ROOT / "experiments/D2-A-R8/config.yaml").read_text())


def test_r8_factor_grids_cover_all_registered_cells_exactly_once():
    config = _config()
    full = full_factor_grid(config)
    h0 = h0_factor_grid(config)

    assert len(full) == 108
    assert len(h0) == 27
    assert len({(item["scnr_db"], item["clutter_id"], item["motion_error_rms"], item["system_id"]) for item in full}) == 108
    assert len({(item["clutter_id"], item["motion_error_rms"], item["system_id"]) for item in h0}) == 27


def test_r8_split_seed_ranges_are_stable_and_disjoint():
    train = {scene_seed("train", condition, scene, 128) for condition in range(108) for scene in range(128)}
    calibration = {scene_seed("calibration", condition, scene, 1024) for condition in range(27) for scene in range(1024)}
    verification = {scene_seed("verification", condition, scene, 1024) for condition in range(27) for scene in range(1024)}
    development = {scene_seed("development", condition, scene, 256) for condition in range(108) for scene in range(256)}

    assert len(train) == 13824
    assert len(calibration) == len(verification) == 27648
    assert len(development) == 27648
    assert all(not left.intersection(right) for left, right in ((train, calibration), (train, verification), (train, development), (calibration, verification), (calibration, development), (verification, development)))


def test_r8_random_cut_and_negative_patch_sampler_are_reproducible_and_target_safe():
    assert random_cut(123) == random_cut(123)
    doppler, ranges = sample_negative_cuts(np.random.default_rng(45), 129, 0, count=8)
    assert doppler.shape == ranges.shape == (8,)
    circular_distance = np.minimum((doppler - 129) % 130, (129 - doppler) % 130)
    assert np.all((circular_distance > 1) | (np.abs(ranges - 0) > 1))


def test_r8_balanced_training_row_count_matches_frozen_update_budget():
    assert training_row_count(_config()) == 442368


def test_r8_calibration_cut_uses_ca_score_and_reference_count_interface(monkeypatch):
    class FixedScorer:
        def score_patches(self, patches):
            assert patches.shape == (1, 36)
            return np.asarray([0.25])

    features = {method: np.zeros((4, 130, 32), dtype=np.float32) for method in runner.FEATURE_METHODS}
    monkeypatch.setattr(runner, "build_r8_feature_maps", lambda iq, signal_config: features)
    models = {method: FixedScorer() for method in runner.FEATURE_METHODS}

    scores = runner._score_calibration_cut(
        np.zeros((2, 130, 32), dtype=np.complex128), {}, models, (10, 12)
    )

    assert np.isclose(scores[runner.CALIBRATED_METHOD], 1.0)
    assert all(scores[method] == 0.25 for method in runner.FEATURE_METHODS)


def test_r8_csv_writer_preserves_fields_from_h0_and_h1_rows(tmp_path):
    path = tmp_path / "mixed_results.csv"

    _write_csv(path, [{"split": "h0", "pfa_cell": 0.01}, {"split": "h1", "pd": 0.8}])

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows == [
        {"split": "h0", "pfa_cell": "0.01", "pd": ""},
        {"split": "h1", "pfa_cell": "", "pd": "0.8"},
    ]


def test_r8_result_rows_include_calibration_count_and_keep_h0_h1_metrics_separate():
    config = _config()
    config["analysis"]["bootstrap_replicates"] = 8
    thresholds = {method: {str(pfa): 0.5 for pfa in PFA_POINTS} for method in CAL_METHODS}
    h0_metadata = [
        {"base_scene_id": f"h0-{i}", "clutter_id": "homogeneous", "motion_error_rms": 0.0, "system_id": "ideal"}
        for i in range(2)
    ]
    h0_shape = (len(h0_metadata), len(METHODS), len(PFA_POINTS))
    h0_rows = _group_rows_h0(
        h0_metadata,
        np.zeros(h0_shape, dtype=np.int32),
        np.zeros(h0_shape, dtype=np.bool_),
        np.zeros(h0_shape, dtype=np.bool_),
        thresholds,
        config,
    )
    h1_metadata = [
        {
            "base_scene_id": f"h1-{i}",
            "clutter_id": "homogeneous",
            "motion_error_rms": 0.0,
            "system_id": "ideal",
            "scnr_db": -10.0,
            "realized_scnr_db": -10.0,
            "target_range_half": "low",
        }
        for i in range(2)
    ]
    h1_shape = (len(h1_metadata), len(METHODS), len(PFA_POINTS))
    h1_rows = _group_rows_h1(
        h1_metadata,
        np.zeros(h1_shape, dtype=np.bool_),
        np.zeros(h1_shape, dtype=np.bool_),
        thresholds,
        config,
    )

    h0_calibrated = next(row for row in h0_rows if row["group_type"] == "pooled" and row["method"] == "dpca_ca_cfar_calibrated")
    h1_calibrated = next(row for row in h1_rows if row["group_type"] == "pooled" and row["method"] == "dpca_ca_cfar_calibrated")
    assert h0_calibrated["n_calibration_scenes"] == 27648
    assert h1_calibrated["n_calibration_scenes"] == 27648
    assert h0_rows[0]["pfa_cell_dense"] is not None
    assert h0_rows[0]["pd_target_region"] is None
    assert h1_rows[0]["pd_target_region"] == 0.0
    assert h1_rows[0]["pfa_cell_dense"] is None
