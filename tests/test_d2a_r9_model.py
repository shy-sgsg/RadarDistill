import copy

import numpy as np
import pytest
import torch

from radardistill.evaluation.d2a_r9 import (
    FittedR9PatchMLP,
    build_patch_deep_mlp,
    fit_patch_model,
    make_initial_state,
    require_cuda_device,
)


def test_deep_mlp_parameter_count_is_50689():
    model = build_patch_deep_mlp()
    assert sum(parameter.numel() for parameter in model.parameters()) == 50689


def test_score_map_returns_physical_rd_shape():
    require_cuda_device("cuda:0")
    model = build_patch_deep_mlp().to("cuda:0")
    fitted = FittedR9PatchMLP(
        model=model,
        feature_mean=np.zeros(36, dtype=np.float32),
        feature_scale=np.ones(36, dtype=np.float32),
        history={},
    )

    scores = fitted.score_map(np.zeros((4, 130, 32), dtype=np.float32))

    assert scores.shape == (130, 32)
    assert np.all(np.isfinite(scores))


def test_training_requires_cuda0():
    with pytest.raises(ValueError, match="cuda:0"):
        require_cuda_device("cpu")


def test_fit_patch_model_reaches_validation_plateau_and_resumes_saved_checkpoint(tmp_path):
    require_cuda_device("cuda:0")
    rng = np.random.default_rng(91)
    train_samples = rng.normal(size=(16, 36)).astype(np.float32)
    train_labels = np.asarray([0, 1] * 8, dtype=np.int64)
    validation_samples = rng.normal(size=(8, 36)).astype(np.float32)
    validation_labels = np.asarray([0, 1] * 4, dtype=np.int64)
    config = {
        "device": "cuda:0",
        "batch_size": 4,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "convergence": {
            "minimum_epochs": 1,
            "maximum_epochs": 1,
            "validation_min_delta": 1000.0,
            "lr_reduce_patience_epochs": 1,
            "lr_reduce_factor": 0.5,
            "minimum_learning_rate": 0.0000625,
            "plateau_patience_after_minimum_lr_epochs": 1,
        },
    }
    initial_state = make_initial_state(8809)

    first = fit_patch_model(
        train_samples.copy(),
        train_labels,
        validation_samples.copy(),
        validation_labels,
        initial_state=initial_state,
        seed=8809,
        config=config,
        checkpoint_dir=tmp_path,
    )
    assert first.history["converged"] is False
    resume_config = copy.deepcopy(config)
    resume_config["convergence"]["maximum_epochs"] = 12
    resumed = fit_patch_model(
        train_samples.copy(),
        train_labels,
        validation_samples.copy(),
        validation_labels,
        initial_state=initial_state,
        seed=8809,
        config=resume_config,
        checkpoint_dir=tmp_path,
    )
    completed = fit_patch_model(
        train_samples.copy(),
        train_labels,
        validation_samples.copy(),
        validation_labels,
        initial_state=initial_state,
        seed=8809,
        config=resume_config,
        checkpoint_dir=tmp_path,
    )

    assert resumed.history["converged"] is True
    assert resumed.history["stop_reason"] == "validation_plateau"
    assert first.parameter_count == 50689
    assert resumed.history["epochs_completed"] > first.history["epochs_completed"]
    assert resumed.history["fit_seconds"] > first.history["fit_seconds"]
    assert completed.history["epochs_completed"] == resumed.history["epochs_completed"]
    assert (tmp_path / "best.pt").is_file()
    assert (tmp_path / "latest.pt").is_file()
    assert (tmp_path / "last.pt").is_file()
    best_checkpoint = torch.load(tmp_path / "best.pt", map_location="cpu", weights_only=False)
    last_checkpoint = torch.load(tmp_path / "last.pt", map_location="cpu", weights_only=False)
    latest_checkpoint = torch.load(tmp_path / "latest.pt", map_location="cpu", weights_only=False)
    assert last_checkpoint["epoch"] == resumed.history["epochs_completed"]
    states_differ = any(
        not torch.equal(best_checkpoint["model_state"][key], last_checkpoint["model_state"][key])
        for key in best_checkpoint["model_state"]
    )
    if best_checkpoint["best_epoch"] < last_checkpoint["epoch"]:
        assert states_differ
    else:
        assert not states_differ
    assert all(
        torch.equal(last_checkpoint["model_state"][key], latest_checkpoint["model_state"][key])
        for key in best_checkpoint["model_state"]
    )
