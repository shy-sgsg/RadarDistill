# RadarDistill Phase A–B Research Pivot Design

**Date:** 2026-11-30
**Evidence head:** `codex/d2-a-r7-w`, `58501d0b926e3ee18308703e91a14d667b19f9ea`
**Scope:** Historical evidence reconstruction, a separate v1.5 charter proposal, and one public civilian sensor benchmark. This design does not amend the formal v1.4 charter.

## Intent

Reconstruct RadarDistill’s evidence from P0/P1 through D2-A R7-U/V and the later R7-W review, then assess whether the original focus on radar-specific teacher/student experiments should be reframed around broader statistical signal inference. Build a separate, inspectable v1.5 draft and test one civilian industrial-sensor task as a limited external benchmark. The aim is to identify what the evidence supports, what it does not support, and which mechanisms are worth testing next.

The latest repository evidence is R7-W at `58501d0`; its parent U/V result package is `0b0510ce72f8e0b970d65e2cf60a1d6ff76c325c`. The named U/V snapshot remains a required source, while W is the newer evidence update and must be related explicitly. The formal charter in the evidence head is v1.4.

## Approaches considered

1. Continue only the W recommendation to organize the GMTI capability-boundary evidence. This is aligned with the current charter but would omit the Phase B benchmark the user explicitly authorized.
2. Replace `docs/RESEARCH_CHARTER.md` immediately with the proposed v1.5 scope. This would change the formal research mission without the approval required by the repository rules.
3. Rebuild the evidence base, keep v1.4 untouched, prepare v1.5 as a separate proposal, and run one bounded civilian benchmark under its own frozen protocol. This is the selected approach because it completes the requested Phase A–B work while preserving the current charter and all historical results.

## Goals

- Record the repository state, evidence commits, user changes, and source files used.
- Reuse R7-W’s audited U/V evidence and trace earlier P0/P1, D0/D1, D2-A R1–R7, and knowledge-transfer findings to their protocols, metrics, and reviews.
- Classify learning failures using F1–F10 with confidence levels; distinguish confirmed causes from supported, contradicted, and unresolved explanations.
- Reassess teacher task ability, knowledge correctness/reliability, transfer, and student benefit separately.
- Review original and follow-up work on deep unfolding/physical bias, amortized and simulation-based inference, distillation optimization/capacity, uncertainty transfer/calibration, and progressive teacher-assistant learning.
- Draft the requested v1.5 charter, v1.4-to-v1.5 comparison, new question register with Q1–Q10 crosswalk, and Phase C–G research plan.
- Establish and execute a small, reproducible, public civilian-sensor baseline with a traditional statistical model, a simple truth-supervised MLP, held-out evaluation, learning curves, and probability-quality metrics.
- Produce one comprehensive report, internal phase records, and one final review request only after all work is complete.

## Non-goals

- Do not edit or replace the formal `docs/RESEARCH_CHARTER.md` v1.4.
- Do not change or reinterpret frozen P0–R7 protocols, historical results, or blind-test labels.
- Do not run new training, detector development, or system work on operational GMTI/MMTI, real airborne echoes, target tracks, or production software.
- Do not start Phase C–G training; this round only designs those stages.
- Do not conduct broad model search, add dependencies, or claim general AI superiority.
- Do not commit raw datasets, caches, or model checkpoints.

## Phase B benchmark design

Candidate source: UCI Machine Learning Repository, *Condition monitoring of hydraulic systems*, dataset DOI `10.24432/C5CW21`, licensed CC BY 4.0. The official record describes 2,205 measured 60-second cycles from an experimentally operated hydraulic test rig, raw pressure/flow/temperature/vibration/process channels at several sample rates, and cycle-wise labels for cooler, valve, pump leakage, accumulator pressure, and stability. It explicitly lists real-valued multivariate time-series data and no missing values.

The initial task is three-class pump internal-leakage severity classification (0/1/2), using raw physical sensors only. Exclude virtual channels CE, CP, and SE, all profile labels other than the target, stable-flag metadata as a feature, cycle index, and any derived field that could encode the target. Filter unstable cycles only if the data protocol confirms the published stability flag definition and the sample count remains adequate. Use fixed per-cycle summaries from the raw sensor series, shared by both models; the exact summary set and split are frozen only after source files and label coverage are inspected.

The bounded comparison is regularized multinomial logistic regression versus two small MLP capacity points (Small and Medium); no architecture search. The MLPs use identical input features, preprocessing, split, batch size, optimizer family, update/epoch budget, and checkpoint rule. Three training seeds quantify initialization variability. A medium-model training-size curve uses predeclared 25%, 50%, and 100% subsets of the training partition. Report accuracy, macro-F1, class-wise errors, NLL, Brier score, calibration error, update count, data exposure, parameter count, CPU time, and training/validation curves. The public held-out split is an independent evaluation partition, not a blind test.

Split units must prevent adjacent-cycle leakage. Prefer contiguous cycle blocks as groups, with train, validation, and test assigned before any model fitting. The source data’s cycle labels may be inspected before freezing the protocol to verify class support; no model predictions or test metrics may be inspected for model selection. If the official files cannot be obtained, use a non-radar synthetic sensor task only as a fallback and label the real-data experiment `NOT_RUN`.

## Constraints and evidence handling

- Work from a clean branch based on the latest evidence head; preserve the dirty `main` checkout and all user data.
- Keep physical truth, dataset labels, model predictions, and any teacher targets distinct.
- Do not use the public benchmark to make claims about GMTI, radar observability, low-false-alarm performance, or real-world deployment.
- Report source, license, sample definition, split logic, class counts, seeds, training budget, selection rule, uncertainty, and resource use.
- Label unrun work `NOT_RUN` and unsupported statements `NOT_VERIFIED`.
- Record the route proposal without representing it as an adopted change to the formal charter.

The F1–F10 meanings and confidence labels are defined by the governing goal objective (§A2): F1 data and observation model; F2 physical identifiability; F3 network representation; F4 optimization and training sufficiency; F5 loss or learning objective; F6 teacher knowledge error; F7 teacher transfer failure; F8 distribution shift and generalization; F9 evaluation/statistical semantics; F10 computation and engineering constraints. Confidence labels are `CONFIRMED`, `SUPPORTED`, `INCONCLUSIVE`, and `CONTRADICTED`. Each attribution will cite direct evidence and separate supported, unsupported, and unresolved explanations.

## Deliverables

- A0 repository/evidence alignment and machine-readable manifests.
- A1 historical phase and hypothesis evidence matrices.
- A2 F1–F10 failure-attribution matrix.
- A3 knowledge-transfer audit.
- A4 literature matrix with primary-source links and applicability boundaries.
- A5 separate v1.5 draft, comparison, question register, and Phase C–G plan.
- B0 source/label/task inspection, B1 frozen protocol/config, B2 actual baseline results and figures, B3 training-sufficiency and generalization diagnosis, and B4 evidence-based CONTINUE/REFINE/PIVOT/STOP decision.
- One integrated academic report, engineering/science/research-direction stage reports, and a final review request bound to the final result commit.

## Remaining builder decisions

The builder may settle the exact block split, stable-cycle inclusion, summary-feature definitions, and early-stopping values after inspecting the downloaded source metadata and label-only counts. Those choices must be frozen before model fitting and must not depend on validation/test performance beyond the stated model-selection rules.
