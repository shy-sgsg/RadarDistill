# D2-A-R9 CUT-SCNR Convergence Experiment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Run and document a matched multi-channel GMTI detector comparison at 10–15 dB true RD CUT SCNR using six times the R8 training scenes and a larger converged GPU model.

**Architecture:** Keep the D2-A-R8 physical scene and representation code immutable. Add an R9 scene wrapper that sets two-channel raw RD truth-CUT SCNR after signal generation, a GPU-only deep MLP trainer with external scene-level validation, and an R9 runner that reuses the R8 CA-CFAR definitions and statistical conventions.

**Tech Stack:** Python 3.13.7 in AISAR, NumPy 2.3.4, scikit-learn 1.8.0, PyTorch 2.8.0+cu128, CUDA 12.8 runtime on RTX 3050 Laptop GPU.

**Spec:** docs/superpowers/specs/2026-12-01-d2-a-r9-cut-scnr-convergence-design.md and experiments/D2-A-R9/protocol.md

## Global Constraints

- Keep docs/RESEARCH_CHARTER.md v1.4 unchanged.
- The RD CUT SCNR grid is 10, 11, 12, 13, 14, 15 dB, defined on the summed two-channel target-only and H0-background powers before DPCA at the nearest truth RD cell.
- Use 82,944 paired training scenes and four identical 50,689-parameter 36→256→128→64→1 models.
- Train and run learned inference only on cuda:0; fail on CUDA initialization errors and never fall back to CPU.
- Keep train, validation, H0 calibration, H0 verification and H1 development IDs disjoint.
- Keep CA-CFAR, representation formulas, Pfa points, false-alarm units, and historical R8 artifacts unchanged.
- Freeze the protocol and resource preflight before formal model fitting.
- Do not modify the production GMTI chain or generate a final blind.

## Review Focus

- CUT SCNR must use target-only versus H0-only RD power, summed across both channels; a deterministic test checks every generated scene against the requested level.
- Feature patch ordering must preserve the center CUT and wrap Doppler while clipping range at physical edges; test this in the GPU model adapter.
- Validation scenes must not share IDs with training, and H0/H1 paired variants must remain in one split; runner tests assert the split contract.
- CUDA initialization must fail before training if cuda:0 is unavailable; test explicit device enforcement.
- Convergence must be based only on independent validation loss; development and verification data cannot choose epochs or thresholds; test runner state transitions and audit saved provenance.

## File Map

- Create docs/superpowers/specs/2026-12-01-d2-a-r9-cut-scnr-convergence-design.md: research design and alternatives.
- Create docs/task_alignments/D2-A-R9_alignment.md: charter and route alignment.
- Create experiments/D2-A-R9/protocol.md and config.yaml: frozen factors, data, network, statistics, and gates.
- Create src/radardistill/simulation/d2a_r9.py: R9 scene and CUT-SCNR normalization.
- Create src/radardistill/evaluation/d2a_r9.py: deep GPU model, train/validation loop, scorer, and checkpoints.
- Create scripts/run_d2a_r9.py: preflight, scene splits, fitting, calibration, evaluation, and summaries.
- Create tests/test_d2a_r9_simulation.py, tests/test_d2a_r9_model.py, and tests/test_run_d2a_r9.py.
- Create experiments/D2-A-R9 result manifests, histories, checkpoints, thresholds, result table, metrics and analysis.
- Update docs/CURRENT_STATUS.md, docs/RESEARCH_ROADMAP.md, docs/decisions.md, docs/progress.md, docs/research/ASSUMPTION_REGISTER.md, then add docs/stage_reviews/D2-A-R9_review.md.

## Tasks

### Task 1: Freeze the R9 design and route alignment

**Files:**
- Create: design spec, task alignment, protocol, and config listed above.
- Test: review config parsing and verify R8 design/protocol files remain unchanged.

- [x] Review every factor, split count, Pfa, local SCNR formula, convergence rule, GPU requirement, and stopping gate against the design spec.
- [x] Record initial R8 evidence, alternatives, decision impact, success/failure meanings, and stop conditions.
- [x] Parse config and check 162 H1 cells, 27 H0 cells, six SCNR levels, 82,944 train pairs, 50,689 parameters, and 12-hour preflight ceiling.
- [x] Commit the plan, design spec, alignment, protocol draft, and config before implementation.

### Task 2: Add local RD CUT SCNR simulation with tests first

**Files:**
- Create: src/radardistill/simulation/d2a_r9.py
- Test: tests/test_d2a_r9_simulation.py

**Interface:**
- Produces generate_r9_scene(seed, scnr_db, clutter_id, motion_error_rms, system_id, source_config, experiment_config) -> R9Scene.
- R9Scene exposes the R8 physical scene fields plus requested_scnr_db, realized_rd_cut_scnr_db, realized_full_cpi_scnr_db, rd_cut_target_power, and rd_cut_background_power.
- Task 4 consumes this scene to build features, labels, manifests, and SCNR audits.

- [x] Write test_generate_r9_scene_realizes_two_channel_rd_cut_scnr, test_rd_cut_scnr_uses_truth_indices_and_both_channels, and test_r9_h0_h1_share_background_and_target_component.
- [x] Run conda run -n AISAR python -m pytest tests/test_d2a_r9_simulation.py -q; expect failure because the R9 scene generator and fields do not exist yet.
- [x] Implement generate_r9_scene by reusing R8 scene geometry and rescaling only the target component after the two-channel truth-CUT powers are measured.
- [x] Verify the R8 generator and all R8 artifacts are unchanged.
- [x] Run the same focused pytest command; expect all simulation tests to pass.
- [x] Commit the tested simulator and its focused tests.

### Task 3: Add the matched deep GPU MLP with validation plateau

**Files:**
- Create: src/radardistill/evaluation/d2a_r9.py
- Test: tests/test_d2a_r9_model.py

**Interface:**
- Produces fit_patch_model(train_samples, train_labels, validation_samples, validation_labels, *, initial_state, seed, config, checkpoint_dir) -> FittedR9PatchMLP.
- FittedR9PatchMLP exposes parameter_count, score_patches(patches), and score_map(feature_maps) with all learned inference on cuda:0.
- Task 4 consumes the fitted wrapper and its per-epoch convergence history.

- [x] Write test_deep_mlp_parameter_count_is_50689, test_score_map_returns_physical_rd_shape, test_training_requires_cuda0, and test_training_checkpoint_tracks_validation_plateau.
- [x] Run the focused pytest command; expect failure because the R9 model API does not exist yet.
- [x] Implement the 36→256→128→64→1 ReLU network, shared seeded initialization, train-only scaling, FP32 AdamW training, and cuda:0-only scoring.
- [x] Implement per-epoch independent validation BCE, best-checkpoint save/restore, learning-rate reductions, training history, optimizer updates, and exposure accounting.
- [x] Verify save/resume of model and optimizer state on the current AISAR PyTorch build.
- [x] Run focused pytest; expect the shape/count and CPU error-path tests to pass.
- [x] Run a visible escalated CUDA smoke test; expect the trainer to report cuda:0, finite loss, and the frozen parameter count.
- [x] Commit the model module and focused tests.

### Task 4: Implement R9 splits, audit runner, and resource preflight

**Files:**
- Create: scripts/run_d2a_r9.py
- Test: tests/test_run_d2a_r9.py

**Consumes:**
- Task 2 R9Scene and generate_r9_scene.
- Task 3 FittedR9PatchMLP, fit_patch_model, and CUDA device enforcement.
- Existing R8 feature maps, CA-CFAR scores, threshold helpers, and scene-bootstrap calculations.

- [x] Write test_r9_factor_and_split_counts, test_r9_split_ids_are_disjoint, and test_r9_preflight_refuses_missing_cuda.
- [x] Run focused pytest; expect failure because R9 grid and runner APIs do not exist.
- [x] Implement exact 162-cell H1/27-cell H0 grids, seed namespaces, sample counts, manifests, and SCNR audit.
- [x] Implement paired training patches and independent validation H0/H1 CUT samples with 8 H0 negatives, 8 H1 negatives, and 16 positive repeats per paired training scene.
- [x] Implement independent calibration, verification and H1 development flows with frozen CA-CFAR thresholds and Pfa units.
- [x] Implement a preflight using 128 deterministic scenes and measured GPU train/inference throughput to project all stages; do not fit formal models.
- [x] Run focused pytest; expect all runner grid, split, and preflight tests to pass.
- [x] Run the deterministic 128-scene SCNR audit; expect every requested CUT SCNR to be within ±0.05 dB.
- [x] Run conda run -n AISAR python scripts/run_d2a_r9.py --preflight; require status preflight_passed, cuda:0, and projected total runtime ≤12 hours.
- [x] Save preflight evidence, set protocol/config status to frozen, and commit the freeze before any formal model fitting.

### Task 5: Run the frozen experiment and verify the measurements

**Files:**
- Create/update: experiments/D2-A-R9 outputs only.

- [ ] Generate the frozen train, validation, H0 calibration, H0 verification and H1 development splits; save manifests and SCNR audits.
- [ ] Verify all IDs are disjoint and every train/validation/development scene is within ±0.05 dB of requested two-channel RD CUT SCNR.
- [ ] Fit each learned representation sequentially on cuda:0 until the frozen validation plateau; save best and last checkpoints and epoch histories.
- [ ] Calibrate thresholds only from H0 calibration scenes; evaluate dense H0 verification and H1 development after all checkpoint choices are fixed.
- [ ] Save scene-level outcomes, aggregate result.csv, thresholds, metrics, runtime, environment, model state and completion manifest.
- [ ] Independently recompute the principal Pd, Pfa and SCNR summaries from saved scene outputs and verify no post-development tuning occurred.
- [ ] Run conda run -n AISAR python scripts/run_d2a_r9.py --verify-artifacts; expect disjoint IDs, all SCNR gates passing, all four models converged, and stored summaries matching scene files.
- [ ] Commit only reviewed R9 protocol outputs and code provenance; omit generated training caches and external source bundles.

### Task 6: Analyze results and update the dynamic route

**Files:**
- Create: experiments/D2-A-R9/analysis.md and docs/stage_reviews/D2-A-R9_review.md.
- Modify: docs/CURRENT_STATUS.md, docs/RESEARCH_ROADMAP.md, docs/decisions.md, docs/progress.md, docs/research/ASSUMPTION_REGISTER.md.

- [ ] Report Pd by SCNR, clutter, motion error, system error and Pfa with paired intervals; report target-neighborhood and truth-CUT Pd separately.
- [ ] Report pooled and conditional dense Pfa_cell, random-cut Pfa, Pfa_CPI and false CUT counts separately.
- [ ] Report actual CUT SCNR and full-CPI SCNR distributions, train exposures, updates, epochs, parameters, seed, learning rate, validation curve, checkpoint and GPU/runtime.
- [ ] State whether each method converged by the frozen validation criterion; do not call a max-epoch model converged.
- [ ] Update recent research focus only from observed results; preserve R8 and the research charter.
- [ ] Run focused R9 tests, audit the final diff and artifact sizes, then commit documentation and results.
