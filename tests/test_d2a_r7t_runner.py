from pathlib import Path

import numpy as np
import pytest
import yaml

from radardistill.d2a_dense_detection import local_peak_mask, run_fft_dense
from radardistill.evaluation.d2a_r7t import (
    estimate_dense_peak_parameters,
    summarize_h0_event_counts,
    summarize_h0_strata,
)
from scripts.run_d2a_r7t import run_physics_stage, smoke_run


def _configs():
    root = Path(__file__).parents[1]
    with (root / "experiments/D2-A-E001/config.yaml").open(encoding="utf-8") as stream:
        source = yaml.safe_load(stream)
    with (root / "experiments/D2-A-R7-T/config.yaml").open(encoding="utf-8") as stream:
        experiment = yaml.safe_load(stream)
    return source, experiment


def test_local_peak_mask_wraps_doppler_and_breaks_plateau_ties_deterministically():
    scores = np.zeros((130, 32), dtype=np.float64)
    scores[0, 4] = 5.0
    scores[129, 4] = 5.0
    scores[10, 10] = 8.0
    scores[10, 11] = 7.0
    valid = np.zeros_like(scores, dtype=bool)
    valid[0, 4] = True
    valid[129, 4] = True
    valid[10, 10:12] = True

    peaks = local_peak_mask(scores, valid)

    assert peaks[0, 4]
    assert not peaks[129, 4]
    assert peaks[10, 10]
    assert not peaks[10, 11]
    assert int(peaks.sum()) == 2


def test_fourfold_fft_refinement_recovers_sub_native_bin_tone():
    source, _ = _configs()
    prf_hz = 1300.0
    frequency_hz = 122.5
    pulse = np.arange(130, dtype=np.float64)
    iq = np.zeros((3, 130, 32), dtype=np.complex128)
    gains = np.asarray([1.0, 0.5j, -0.25 + 0.1j])
    iq[:, :, 9] = gains[:, None] * np.exp(
        2j * np.pi * frequency_hz * pulse / prf_hz
    )[None, :]
    result = run_fft_dense(iq, source)

    estimate = estimate_dense_peak_parameters(iq, result, source)

    assert estimate["selected_range_index"] == 9
    assert estimate["range_cell"] == pytest.approx(9.0, abs=1e-10)
    assert estimate["doppler_hz"] == pytest.approx(frequency_hz, abs=0.05)
    assert estimate["doppler_fft_size"] == 520


def test_streamed_event_counts_match_dense_h0_summaries_without_dense_score_retention():
    valid = np.ones((2, 2), dtype=bool)
    scores = {
        "-10.0": np.asarray([[[1.0, 0.0], [0.0, 0.0]], [[2.0, 0.0], [0.0, 0.0]]]),
        "0.0": np.asarray([[[0.0, 2.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]]),
        "10.0": np.asarray([[[0.0, 0.0], [0.0, 3.0]], [[1.0, 0.0], [0.0, 0.0]]]),
    }
    thresholds = {snr: 1.0 for snr in scores}
    cut_counts = {}
    candidate_counts = {}
    fixed_counts = {}
    random_false = {}
    for snr, values in scores.items():
        events = (values > thresholds[snr]) & valid[None, ...]
        peaks = np.stack([local_peak_mask(row, valid) for row in values])
        cut_counts[snr] = events.sum(axis=(1, 2))
        candidate_counts[snr] = (events & peaks).sum(axis=(1, 2))
        fixed_counts[snr] = events.reshape(len(events), -1).sum(axis=0)
        random_false[snr] = events.reshape(len(events), -1)[:, 0]

    streamed = summarize_h0_event_counts(
        cut_counts,
        candidate_counts,
        fixed_counts,
        random_false,
        valid_cuts_per_cpi=4,
        nominal_cells_per_cpi=4,
        bootstrap_seed=17,
        bootstrap_replicates=100,
    )
    dense = summarize_h0_strata(
        scores,
        thresholds,
        valid,
        random_cut_seed=31,
        bootstrap_seed=17,
        bootstrap_replicates=100,
    )

    assert streamed["pooled"]["false_cut_count"] == dense["pooled"]["false_cut_count"] == 3
    assert streamed["pooled"]["pfa_cell_pooled"] == pytest.approx(dense["pooled"]["pfa_cell_pooled"])
    assert streamed["pooled"]["pfa_cpi"] == pytest.approx(dense["pooled"]["pfa_cpi"])
    assert streamed["pooled"]["false_candidate_count"] == 3
    assert streamed["per_snr"]["-10.0"]["candidate"]["false_candidate_count"] == 1
    assert streamed["per_snr"]["-10.0"]["candidate"]["pfa_cell"] == "NOT_APPLICABLE"
    assert streamed["pooled"]["random_cut_mixture_exact_interval"] == "NOT_APPLICABLE_MIXED_STRATA"


def test_smoke_run_writes_only_a_labeled_nonformal_summary(tmp_path):
    source, experiment = _configs()
    output_path = tmp_path / "smoke.json"

    result = smoke_run(source, experiment, output_path=output_path)

    saved = output_path.read_text(encoding="utf-8")
    assert '"status": "SMOKE_ONLY_NOT_FORMAL"' in saved
    assert result["status"] == "SMOKE_ONLY_NOT_FORMAL"
    assert result["formal_cpi_count"] < experiment["splits"]["formal_cpi_total"]
    assert set(result["detectors"]) == {"B1_FFT_DENSE", "B1_CA_CFAR_DENSE"}


def test_physics_stage_artifact_records_test_contract_and_provenance(tmp_path):
    source, _ = _configs()
    root = Path(__file__).parents[1]
    result = run_physics_stage(
        source,
        tmp_path,
        diagnostic_seed=8_700_000_000,
        source_config_path=root / "experiments/D2-A-E001/config.yaml",
    )
    saved = yaml.safe_load((tmp_path / "T2/physics_tests.json").read_text(encoding="utf-8"))

    assert result["code_git_sha"] == saved["code_git_sha"]
    assert len(result["code_git_sha"]) == 40
    assert result["environment"]["device"] == "CPU"
    assert result["environment"]["python"]
    assert result["test_configuration"]["source_config_path"] == "experiments/D2-A-E001/config.yaml"
    assert result["test_configuration"]["channel_count"] == 3
    assert result["test_configuration"]["pulse_count"] == 130
    assert result["test_configuration"]["range_bin_count"] == 32
    assert result["acceptance_thresholds"]["ideal_target"]["abs_range_error_cells"]["threshold"] == 1.0
    assert result["acceptance_thresholds"]["frequency_shift_and_prf_wrap"]["abs_wrapped_error_hz"]["comparison"] == "<"
    assert result["acceptance_thresholds"]["frequency_shift_and_prf_wrap"]["abs_wrapped_error_hz"]["threshold"] == 1e-9
    assert result["checks"]["ideal_target"]["passed"] is True
