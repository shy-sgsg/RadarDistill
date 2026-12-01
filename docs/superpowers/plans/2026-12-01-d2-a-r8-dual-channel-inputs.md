# D2-A-R8 Dual-Channel Input Comparison Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Run a reproducible CPU-only preliminary comparison of four matched dual-channel RD input representations and DPCA→CA-CFAR across SCNR, clutter, motion/system mismatch, and Pfa.

**Architecture:** A new R8-only geometry-driven simulator extends the existing exact path-phase synthesizer with controlled clutter textures and receive-channel errors. One shared RD feature extractor feeds equal-size patch MLPs; the classical DPCA/CA-CFAR reference uses the same scenes and independent dense-CUT H0 calibration/verification semantics.

**Tech Stack:** Python, NumPy, SciPy, scikit-learn, PyYAML; no new package dependency and no CUDA/PyTorch training.

**Spec:** `docs/superpowers/specs/2026-12-01-d2-a-r8-dual-channel-detection-design.md`

## Global Constraints

- `docs/RESEARCH_CHARTER.md` v1.4 is authoritative and must remain unchanged.
- Historical R7 metrics/protocols and user data remain untouched.
- Only independent H0 scenes set thresholds; H0 verification and H1 development are never used to fit models or thresholds.
- Dense `Pfa_cell`, `Pfa_CPI`, and mean false CUTs/CPI stay separate; no 1e−6 qualification claim.
- Training is CPU-only in the available environment; report the actual runtime and exposure.
- A detected representation gain remains limited to this seed, simulator, and protocol.

## Review Focus

- Static clutter cancellation with ideal geometry: `test_r8_dpca_cancels_static_clutter_at_declared_geometry`.
- Compound texture and range-edge clutter power definition: `test_r8_clutter_models_preserve_requested_mean_power_and_edge_step`.
- Channel phase wrapping and representation dimensions: `test_r8_interferometric_phase_uses_sine_cosine_and_equal_input_width`.
- CA-CFAR edge reference counts and analytic alpha: `test_r8_ca_cfar_uses_available_reference_count_at_range_edges`.
- Split isolation, independent calibration, and SCNR correctness: `test_r8_seed_splits_and_scene_power_match_frozen_protocol`.

---

### Task 1: Freeze the research design and protocol

**Files:**
- Create: `docs/superpowers/specs/2026-12-01-d2-a-r8-dual-channel-detection-design.md`
- Create: `docs/task_alignments/D2-A-R8_alignment.md`
- Create: `experiments/D2-A-R8/protocol.md`
- Create: `experiments/D2-A-R8/config.yaml`

- [x] Record the request, R7 evidence, prior-art boundary, factor grid, splits, Pfa levels, metrics, resource limits, and stop conditions.
- [x] Validate YAML syntax and cross-check every sample count against the design.
- [x] Commit the frozen protocol before fitting any model.

### Task 2: Implement the controlled two-channel simulator

**Files:**
- Create: `src/radardistill/simulation/d2a_r8.py`
- Test: `tests/test_d2a_r8_simulation.py`

**Interfaces:**
- Produces `generate_r8_scene(seed, scnr_db, clutter_id, motion_error_rms, system_id, source_config, experiment_config) -> R8Scene` with paired H0/H1 IQ, clutter/noise/target components, target truth, realized SCNR, and stable scene ID.

- [x] Write the targeted physics tests from Review Focus and run them to observe the intended failure.
- [x] Implement exact two-channel path phase through `synthesize_scatterer_echoes`; keep errors and clutter models isolated to R8.
- [x] Verify static-clutter DPCA residual, realization matching, SCNR tolerance, range-edge behavior, and split-seed uniqueness.
- [x] Commit simulator and targeted checks.

### Task 3: Implement matched feature and detector paths

**Files:**
- Create: `src/radardistill/evaluation/d2a_r8.py`
- Test: `tests/test_d2a_r8_detection.py`

**Interfaces:**
- Produces four `[Doppler, range, feature]` RD representations, 3×3 patch sampling, same-width MLP fitting/scoring, and analytic/calibrated 2D CA-CFAR score maps.

- [x] Add failing checks for feature shape, wrapped phase encoding, CA-CFAR reference counts, and calibration threshold direction.
- [x] Implement one feature extraction/scoring path for every representation; fix hidden width, seed, epoch budget, sample selection, and parameter count.
- [x] Verify common CUTs and patches are used across methods and that thresholds consume calibration H0 only.
- [x] Commit the matched evaluation implementation.

### Task 4: Add the experiment runner and bounded preflight

**Files:**
- Create: `scripts/run_d2a_r8.py`
- Create: `tests/test_run_d2a_r8.py`

- [x] Write a failing small-runner check for stable splits, complete factor coverage, and result schema.
- [x] Implement stream-based fit/calibration/verification/development runs without storing full IQ/CUT-score cubes.
- [x] Save config/environment/training history, metrics, per-condition results, thresholds, and paired scene summaries under `experiments/D2-A-R8/`.
- [x] Run only the protocol-declared targeted checks and a small throughput/memory preflight before the full run. If the frozen estimate exceeds 2 h, stop before fitting and issue a protocol revision before affected fitting.
- [x] Commit runner and targeted checks before full fit/evaluation.

### Task 5: Run the frozen experiment and report the route decision

**Files:**
- Create: `experiments/D2-A-R8/environment.json`
- Create: `experiments/D2-A-R8/metrics.json`
- Create: `experiments/D2-A-R8/analysis.md`
- Create: `experiments/D2-A-R8/result.csv`
- Create: `docs/stage_reviews/D2-A-R8_review.md`
- Modify: `docs/CURRENT_STATUS.md`, `docs/RESEARCH_ROADMAP.md`, `docs/research/ASSUMPTION_REGISTER.md`, `docs/decisions.md`, `docs/progress.md`

- [x] Run the exact frozen v1.1 sample plan (20 matched epochs/arm); record any protocol deviation before interpreting outcomes.
- [x] Calculate pooled and conditional Pd/Pfa metrics with scene-level uncertainty; retain the complete condition matrix and negative findings.
- [x] State whether each representation merits a separately powered follow-up, while preserving R7 results and the charter.
- [x] Review the final branch diff against the plan and spec; run fresh targeted verification.
- [x] Commit the report and dynamic-route updates, then push `codex/d2-a-r8-dual-channel-inputs` as requested.
