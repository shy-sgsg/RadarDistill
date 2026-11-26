from pathlib import Path

import numpy as np
import pytest
import yaml

from radardistill.evaluation.d2a_r7t import (
    build_seed_manifest,
    calibrate_dense_thresholds,
    run_physics_diagnostics,
    summarize_h0_strata,
    summarize_fixed_cut_statistics,
    summarize_h1_parameter_errors,
    summarize_profile_ml_reference,
    wrap_doppler_error,
)


def _split_config():
    return {
        "experiment": {"id": "D2-A-R7-T"},
        "data": {"snr_db": [-10.0, 0.0, 10.0]},
        "splits": {
            "counts_per_snr": {
                "H0-FIT": 2048,
                "H0-CALIBRATION": 8192,
                "H0-VERIFICATION": 16384,
                "H1-DEVELOPMENT": 2048,
            },
            "seed_base_by_split": {
                "H0-FIT": 202611260000000,
                "H0-CALIBRATION": 202611261000000,
                "H0-VERIFICATION": 202611262000000,
                "H1-DEVELOPMENT": 202611263000000,
            },
            "snr_seed_stride": 25000,
            "split_seed_stride": 1000000,
        },
    }


def test_seed_manifest_has_disjoint_scene_ranges_and_expected_total():
    manifest = build_seed_manifest(_split_config())

    assert manifest["experiment_id"] == "D2-A-R7-T"
    assert manifest["formal_cpi_total"] == 86016
    intervals = []
    for split in manifest["splits"].values():
        for item in split["by_snr"].values():
            intervals.append((item["first_seed"], item["last_seed"]))
            assert item["count"] == split["count_per_snr"]
    intervals.sort()
    assert all(left[1] < right[0] for left, right in zip(intervals, intervals[1:]))
    assert manifest["split_independence_check"] == "PASS"


def test_calibration_uses_only_h0_calibration_scores_and_higher_quantile():
    valid = np.ones((1, 10), dtype=bool)
    calibration = {
        "-10.0": np.arange(10, dtype=np.float64).reshape(1, 1, 10),
        "0.0": np.arange(10, 20, dtype=np.float64).reshape(1, 1, 10),
    }

    result = calibrate_dense_thresholds(calibration, valid, target_pfas=(0.25,))

    assert result["global_fixed_threshold"]["2.5e-01"] == 15.0
    assert result["condition_known_diagnostic"]["-10.0"]["2.5e-01"] == 7.0
    assert result["condition_known_diagnostic"]["0.0"]["2.5e-01"] == 17.0
    assert result["calibration_source"] == "H0-CALIBRATION only"
    assert result["quantile_method"] == "higher"
    assert result["comparator"] == "strict_greater_than"


def test_doppler_error_wraps_across_prf_boundary():
    assert wrap_doppler_error(-640.0, 640.0, 1300.0) == pytest.approx(20.0)
    assert wrap_doppler_error(640.0, -640.0, 1300.0) == pytest.approx(-20.0)
    assert wrap_doppler_error(-650.0, 650.0, 1300.0) == pytest.approx(0.0)


def test_mixed_h0_summary_preserves_snr_strata_and_strict_events():
    valid = np.ones((2, 2), dtype=bool)
    scores = {
        "-10.0": np.asarray([[[1.0, 0.0], [0.0, 0.0]], [[2.0, 0.0], [0.0, 0.0]]]),
        "0.0": np.asarray([[[0.0, 2.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]]),
        "10.0": np.asarray([[[0.0, 0.0], [0.0, 3.0]], [[1.0, 0.0], [0.0, 0.0]]]),
    }
    thresholds = {snr: 1.0 for snr in scores}

    result = summarize_h0_strata(
        scores,
        thresholds,
        valid,
        random_cut_seed=17,
        bootstrap_seed=19,
        bootstrap_replicates=100,
    )

    assert result["pooled"]["n_h0_scenes"] == 6
    assert result["pooled"]["valid_cut_count"] == 24
    assert result["pooled"]["false_cut_count"] == 3
    assert result["pooled"]["pfa_cell_pooled"] == pytest.approx(3 / 24)
    assert result["pooled"]["pfa_cpi"] == pytest.approx(3 / 6)
    assert set(result["per_snr"]) == set(scores)
    assert result["per_snr"]["-10.0"]["independent_random_cut"]["n_scenes"] == 2
    assert result["pooled"]["random_cut_mixture_exact_interval"] == "NOT_APPLICABLE_MIXED_STRATA"
    assert len(result["pooled"]["pfa_cell_scene_cluster_bootstrap_ci"]) == 2


def test_h1_metrics_report_all_h1_and_detection_hit_subset():
    result = summarize_h1_parameter_errors(
        truth_range=np.asarray([4.0, 8.0, 12.0]),
        predicted_range=np.asarray([4.5, 11.0, 14.0]),
        truth_doppler=np.asarray([640.0, -640.0, 10.0]),
        predicted_doppler=np.asarray([-640.0, 640.0, 15.0]),
        detection_mask=np.asarray([True, False, True]),
        prf_hz=1300.0,
    )

    assert result["all_h1"]["n"] == 3
    assert result["detected_h1"]["n"] == 2
    assert result["all_h1"]["doppler_error_hz"]["mae"] == pytest.approx(15.0)
    assert result["joint_success_count"] == 1


def test_profile_ml_reference_marks_detection_fields_not_applicable():
    result = summarize_profile_ml_reference(
        truth_range=np.asarray([4.0, 8.0]),
        predicted_range=np.asarray([4.1, 7.9]),
        truth_doppler=np.asarray([640.0, -640.0]),
        predicted_doppler=np.asarray([-640.0, 640.0]),
        prf_hz=1300.0,
    )

    assert result["sample_count"] == 2
    assert result["detection"]["pd"] == "NOT_APPLICABLE"
    assert result["detection"]["pfa_cell"] == "NOT_APPLICABLE"
    assert result["detection"]["pfa_cpi"] == "NOT_APPLICABLE"
    assert result["parameter_estimation"]["range_rmse_cells"] == pytest.approx(0.1)
    assert result["parameter_estimation"]["doppler_rmse_hz"] == pytest.approx(20.0)


def test_physics_diagnostics_record_numeric_passes_on_the_frozen_source_config():
    path = Path(__file__).parents[1] / "experiments/D2-A-E001/config.yaml"
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    result = run_physics_diagnostics(config)

    assert result["native_cut_count"] == 4160
    assert result["ca_cfar_valid_cut_count"] == 3120
    assert result["checks"]["zero_iq"]["passed"] is True
    assert result["checks"]["ideal_target"]["passed"] is True
    assert result["checks"]["frequency_shift_and_prf_wrap"]["passed"] is True
    assert result["checks"]["public_phase_and_amplitude_scale"]["passed"] is True
    assert result["zero_padded_frequency_samples"] == 520
    assert result["physical_cut_count_after_zero_padding"] == 4160
    assert result["noise_correlations"]["fit_sample_count"] == 64


def test_fixed_cut_statistics_include_pointwise_and_familywise_binomial_bounds():
    valid = np.asarray([[True, False], [True, True]])
    counts = {
        "-10.0": np.asarray([0, 1, 2]),
        "0.0": np.asarray([1, 3, 0]),
        "10.0": np.asarray([10, 0, 1]),
    }
    thresholds = {snr: 4.0 for snr in counts}
    rows = summarize_fixed_cut_statistics(
        detector_id="B1_FFT_DENSE",
        threshold_mode="GLOBAL_FIXED_THRESHOLD",
        target_pfa_cell=0.01,
        false_counts_by_snr=counts,
        n_scenes_by_snr={snr: 10 for snr in counts},
        thresholds_by_snr=thresholds,
        valid_cut_mask=valid,
        doppler_axis_hz=np.asarray([-5.0, 5.0]),
        range_axis_cell=np.asarray([0.0, 1.0]),
        range_axis=np.asarray([100.0, 110.0]),
        confidence=0.95,
    )

    assert len(rows) == 9
    zero = next(row for row in rows if row["snr_db"] == "-10.0" and row["cut_flat_index"] == 0)
    assert zero["false_event_count"] == 0
    assert zero["pfa_fixed_cut"] == 0.0
    assert zero["cp95_lower"] == 0.0
    assert zero["cp95_upper"] > 0.0
    assert zero["bonferroni_family_size"] == 9
    assert zero["bonferroni_one_sided_cp_upper95"] > zero["cp95_upper"]
    full = next(row for row in rows if row["snr_db"] == "10.0" and row["cut_flat_index"] == 0)
    assert full["false_event_count"] == 10
    assert full["cp95_upper"] == 1.0
    assert full["bonferroni_one_sided_cp_upper95"] == 1.0
