from __future__ import annotations

import pytest
import torch
import numpy as np
from types import SimpleNamespace

from radardistill.training.d2a_r7uv_u4 import (
    build_update_batch_order,
    cosine_learning_rate,
    decide_synchronized_extension,
    require_aisar_cuda0,
    verify_replayed_truth,
)


def test_cosine_learning_rate_uses_maximum_budget_horizon() -> None:
    assert cosine_learning_rate(1, start_lr=1e-3, end_lr=1e-5, horizon_updates=25_600) == pytest.approx(1e-3)
    assert cosine_learning_rate(12_800, start_lr=1e-3, end_lr=1e-5, horizon_updates=25_600) == pytest.approx(5.05e-4, abs=4e-8)
    assert cosine_learning_rate(25_600, start_lr=1e-3, end_lr=1e-5, horizon_updates=25_600) == pytest.approx(1e-5)


def test_update_batch_order_repeats_complete_seeded_traversals() -> None:
    order = build_update_batch_order(batch_count=5, update_count=15, seed=2026112802)
    assert len(order) == 15
    assert sorted(order[:5]) == list(range(5))
    assert sorted(order[5:10]) == list(range(5))
    assert sorted(order[10:15]) == list(range(5))
    assert order == build_update_batch_order(batch_count=5, update_count=15, seed=2026112802)
    assert order != build_update_batch_order(batch_count=5, update_count=15, seed=2026112803)


def test_extension_uses_only_frozen_validation_windows_and_synchronizes_models() -> None:
    previous = (9_200, 9_600, 10_000, 10_400, 10_800)
    recent = (11_200, 11_600, 12_000, 12_400, 12_800)
    raw = {update: 1.0 for update in (*previous, *recent)}
    fft = {update: 2.0 for update in (*previous, *recent)}
    raw.update({update: 0.98 for update in recent})
    fft.update({update: 1.995 for update in recent})
    decision = decide_synchronized_extension(
        {"U-RawDense": raw, "U-FFTDense": fft},
        previous_updates=previous,
        recent_updates=recent,
        relative_improvement_threshold=0.01,
    )
    assert decision["extend_both"] is True
    assert decision["models"]["U-RawDense"]["relative_improvement"] == pytest.approx(0.02)
    assert decision["models"]["U-FFTDense"]["relative_improvement"] == pytest.approx(0.0025)


def test_cuda_preflight_refuses_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="cuda:0 is unavailable"):
        require_aisar_cuda0(expected_name_fragment="RTX 3050")


def test_cuda_preflight_refuses_wrong_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_device", lambda index: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "Mock GPU")
    with pytest.raises(RuntimeError, match="expected 'RTX 3050'"):
        require_aisar_cuda0(expected_name_fragment="RTX 3050")


def test_extension_does_not_trigger_at_exact_one_percent_boundary() -> None:
    previous = (9_200, 9_600, 10_000, 10_400, 10_800)
    recent = (11_200, 11_600, 12_000, 12_400, 12_800)
    values = {update: 1.0 for update in (*previous, *recent)}
    values.update({update: 0.99 for update in recent})
    decision = decide_synchronized_extension(
        {"U-RawDense": values, "U-FFTDense": values},
        previous_updates=previous,
        recent_updates=recent,
        relative_improvement_threshold=0.01,
    )
    assert decision["extend_both"] is False


def test_replayed_training_truth_must_match_u1_manifest() -> None:
    batch = SimpleNamespace(
        scene_ids=["scene-0", "scene-1"],
        target_range_cell=np.asarray([1.25, 2.5]),
        target_doppler_hz=np.asarray([-10.0, 20.0]),
        target_radial_velocity_mps=np.asarray([-1.0, 2.0]),
    )
    plan = {
        "h1_truth_records": [
            {"target_range_cell": 1.25, "target_doppler_hz": -10.0, "target_radial_velocity_mps": -1.0},
            {"target_range_cell": 2.5, "target_doppler_hz": 20.0, "target_radial_velocity_mps": 2.0},
        ]
    }
    verify_replayed_truth(batch, plan)
    batch.target_range_cell[1] = 2.51
    with pytest.raises(RuntimeError, match="target_range_cell"):
        verify_replayed_truth(batch, plan)
