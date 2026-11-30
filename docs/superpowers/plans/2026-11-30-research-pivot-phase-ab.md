# RadarDistill Phase A–B Research Pivot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete the authorized historical evidence review and one frozen, public civilian-sensor benchmark, then deliver an evidence-bound v1.5 proposal and final review package while preserving charter v1.4 and all prior results.

**Architecture:** Keep all Phase A analysis and route proposals in a clearly named research-pivot package, separate from the authoritative v1.4 charter. Put reproducible experiment code under `src/radardistill/` and `scripts/`, keep raw downloads outside Git, and store protocol, configuration, metrics, results, figures, and analysis under one Phase B experiment directory.

**Tech Stack:** Python, existing NumPy/pandas/scikit-learn/matplotlib environment, Markdown/CSV/JSON research artifacts, and primary research papers and official dataset documentation.

**Spec:** `docs/superpowers/specs/2026-11-30-research-pivot-phase-ab-design.md`

## Global Constraints

- Do not modify `docs/RESEARCH_CHARTER.md` v1.4; the v1.5 text remains a separate proposal.
- Preserve the `0b0510ce72f8e0b970d65e2cf60a1d6ff76c325c` U/V snapshot and incorporate the newer W evidence at `58501d0b926e3ee18308703e91a14d667b19f9ea` without rewriting historical results.
- Treat `correct-associated` and continuous-estimate Joint as distinct, non-nested metrics.
- Do not claim KD, final-blind, real-echo, `Pfa_cell=1e-6`, deployment, or GMTI evidence that is absent.
- Use the F1–F10 names and `CONFIRMED`/`SUPPORTED`/`INCONCLUSIVE`/`CONTRADICTED` levels exactly as defined in the goal objective §A2.
- The Phase B task is public, civilian and independent of operational radar; do not commit raw data, caches, or checkpoints.
- Freeze splits, model choices, budgets, metrics, and stopping rules before fitting; do not use the final evaluation split for selection.
- Keep the work on the isolated `codex/research-pivot-phase-ab` worktree and do not push.
- Do not add or run a generic software test suite; use source/protocol audits and the requested experiment’s own outputs as evidence.

## Review Focus

- U/V-to-W traceability: verify that every reused finding points to the audited source and retains its scope and qualifiers.
- Failure attribution: check direct evidence versus explanation and ensure confidence labels do not overstate causality.
- KD audit: separate teacher task performance, knowledge correctness/reliability, transfer, and student benefit.
- Dataset leakage: ensure the held-out design respects contiguous-cycle dependence and no post-fit decisions use test results.
- Research pivot boundary: ensure the civilian sensor result is not generalized to GMTI or presented as an adopted charter change.

---

### Task 1: A0 evidence baseline and A1 historical synthesis

**Files:**
- Create: `docs/task_alignments/2026-11-30_research-pivot-phase-ab_alignment.md`
- Create: `docs/research/pivot_phase_ab/repository_state.json`
- Create: `docs/research/pivot_phase_ab/evidence_manifest.json`
- Create: `docs/research/pivot_phase_ab/historical_evidence_synthesis.md`
- Create: `docs/research/pivot_phase_ab/historical_route_matrix.csv`
- Create: `docs/research/pivot_phase_ab/hypothesis_evidence_matrix.csv`
- Create: `docs/research/pivot_phase_ab/historical_model_budget_matrix.csv`
- Include: `docs/superpowers/specs/2026-11-30-research-pivot-phase-ab-design.md`
- Include: `docs/superpowers/plans/2026-11-30-research-pivot-phase-ab.md`

**Interfaces:** Consumes the governing goal objective, v1.4 charter and current dynamic research docs, W0 inventory, W1–W5 evidence/reviews, U/V snapshot, and historical P0/P1/D0/D1/D2-A source reports. Produces source paths/commit identifiers and bounded evidence statements for Tasks 2–4.

- [x] Record this worktree’s branch/HEAD/status, the protected dirty main checkout, the U/V SHA, W SHA, and W0’s missing R7-C analysis with the documented substitute; make no claims about unread files.
- [x] Create source manifests that distinguish read, linked-only, missing, and owner-reported evidence.
- [x] Summarize each historical phase from P0 through R7-W: question, protocol, method, supervision, split/metric semantics, result, protections, decision, and unresolved causes.
- [x] Build route and hypothesis matrices with explicit source links, evidence class, and old Q1–Q10 mapping where available.
- [x] Summarize architecture families, teacher types, sample exposure, optimizer updates, seeds, budgets, and limitations by phase without filling gaps from inference.
- [x] Check: parse the JSON manifests with `python -m json.tool`; manually trace every quantitative claim in the synthesis to its source artifact.
- [x] Commit the reviewed A0–A1 package and this plan/spec with message `docs: record phase AB evidence baseline`.

### Task 2: A2 failure attribution and A3 knowledge-transfer audit

**Files:**
- Create: `docs/research/pivot_phase_ab/failure_attribution_matrix.csv`
- Create: `docs/research/pivot_phase_ab/failure_attribution_analysis.md`
- Create: `docs/research/pivot_phase_ab/knowledge_transfer_audit.md`
- Create: `docs/research/pivot_phase_ab/teacher_evidence_matrix.csv`
- Modify: `docs/research/pivot_phase_ab/evidence_manifest.json` (add the directly reviewed D2-A-E001/E002/E003 source reports)
- Modify: Task 1 `historical_route_matrix.csv`, `historical_model_budget_matrix.csv`, and `historical_evidence_synthesis.md` to distinguish D2-A-E001/R3/R4/E002/E003 evidence and planned-versus-executed budgets

**Interfaces:** Consumes Task 1 matrices. Uses goal objective §A2’s ten category definitions and four evidence levels verbatim; uses source-level evidence from W3 and historical KD protocols/results.

- [x] For every important historical experiment from P0 through R7-W, cover the relevant F1–F10 categories and record direct evidence, supported explanations, explanations not supported, unresolved alternatives, evidence strength, and continue/stop implication; use `NOT_EVALUATED` where a category was not studied.
- [x] Assign `CONFIRMED`, `SUPPORTED`, `INCONCLUSIVE`, or `CONTRADICTED` only to a bounded claim; mark absent/untested chains as `NOT_EVALUATED` or `NOT_VERIFIED` instead of calling them negative results.
- [x] Separate teacher task ability, knowledge correctness/reliability, student transfer, and final student benefit; audit true-label, teacher-label, joint/auxiliary, and Oracle comparisons independently.
- [x] Preserve W’s event-semantics correction and all U/V protected metrics and failure gates.
- [x] Check: reconcile each matrix row against its cited protocol/result/review, then check the full row set covers F1–F10 and the six objective KD questions.
- [x] Commit the reviewed A2–A3 package with message `docs: audit failure mechanisms and knowledge transfer`.

### Task 3: A4 primary-source literature review

**Files:**
- Create: `docs/research/pivot_phase_ab/literature_review.md`
- Create: `docs/research/pivot_phase_ab/literature_matrix.csv`
- Create: `docs/research/pivot_phase_ab/references.md`

**Interfaces:** Consumes Tasks 1–2 evidence gaps and the six required named works in goal objective §A4. Produces claim-to-paper and applicability boundaries for Task 4.

- [x] Review five directions: algorithm unrolling/physics bias; amortized and simulation-based inference; KD optimization/capacity; uncertainty transfer/calibration; progressive learning/teacher assistants.
- [x] Include Hinton, Stanton, Mirzadeh, Monga, Shlezinger, and Wehenkel 2025 plus directly relevant original follow-up work, using primary papers, formal proceedings, or author-hosted originals.
- [x] Record publication details, scientific question, method, task, actual evidence, boundary, relationship to this project’s hypotheses, and the gap between established and proposed contributions.
- [x] Check: open each cited source and verify the paper identity, venue/year, and every literature-derived claim against the primary text; label inaccessible or unverified details.
- [x] Commit the reviewed A4 package with message `docs: review primary literature for research pivot`.

### Task 4: A5 separate v1.5 proposal and Phase C–G route

**Files:**
- Create: `docs/research/pivot_phase_ab/RESEARCH_CHARTER_v1.5_DRAFT.md`
- Create: `docs/research/pivot_phase_ab/v1.4_to_v1.5_comparison.md`
- Create: `docs/research/pivot_phase_ab/new_scientific_questions.csv`
- Create: `docs/research/pivot_phase_ab/phase_C-G_research_plan.md`
- Create: `docs/research/pivot_phase_ab/route_decision.md`

**Interfaces:** Consumes Tasks 1–3; carries forward old Q1–Q10 status and evidence while defining NQ1–NQ10, falsifiable hypotheses, independent validation, metrics, gates, and stopping rules.

- [x] Draft the v1.5 text using the objective’s proposed title, six goals, ten new questions, priority order, seven-phase route, and explicit stop conditions.
- [x] Compare v1.4 and v1.5 section by section; distinguish retained evidence, proposed scope changes, and unresolved review questions.
- [x] Map each NQ1–NQ10 to the old Q1–Q10, historical evidence, falsifiable hypothesis, validation, metrics, and decision consequence.
- [x] Define Phase C–G dependencies and promotion gates without authorizing their experiments in this task.
- [x] State whether the evidence supports CONTINUE/REFINE/PIVOT/STOP for this independent research proposal and why; do not present it as a formal v1.4 decision.
- [x] Check: compare the draft against the formal charter and verify the authoritative charter has no diff; review each new question for a falsifiable hypothesis and explicit stop condition.
- [x] Commit the reviewed A5 proposal with message `docs: draft research charter v1.5 proposal`.

### Task 5: B0 dataset inspection and B1 frozen protocol

**Files:**
- Create: `src/radardistill/research_pivot/benchmark.py`
- Create if source obtained: `src/radardistill/research_pivot/uci_hydraulic.py`
- Create: `scripts/research_pivot_phase_ab/inspect_public_sensor_data.py`
- Create if needed: `scripts/research_pivot_phase_ab/generate_synthetic_sensor_data.py`
- Create: `experiments/RESEARCH-PIVOT-PHASE-AB-E001/source_manifest.json`
- Create: `experiments/RESEARCH-PIVOT-PHASE-AB-E001/protocol.md`
- Create: `experiments/RESEARCH-PIVOT-PHASE-AB-E001/config.json`

**Interfaces:** Consumes the official UCI hydraulic archive/metadata. Produces a versioned raw-file manifest, label-only counts, engineered per-cycle feature schema, deterministic split IDs/groups, and a frozen config for Task 6. Raw files are stored outside Git.

- [ ] Fetch the official public dataset or record `NOT_RUN` with the exact blocker; record source URL, DOI, license, retrieval time, file names, and sizes. If it cannot be obtained, use a separately specified, non-radar synthetic sensor task and keep the public-data result `NOT_RUN`. Do not add hashes because they are not needed for this task.
- [ ] Inspect cycle and profile metadata, raw sensor shapes/rates, label counts/order, missingness, and stability semantics before any model fit.
- [ ] Define a physical-sensor-only feature set shared by both methods; exclude virtual fields, profile labels other than the pump-leakage target, cycle index, and stability metadata as predictors.
- [ ] Freeze task, cycle/block split with adjacency protection, seeds, logistic reference, Small/Medium MLPs, max epochs, checkpoint rule, training-size subsets, metrics, resource budget, and stopping rules after label-only inspection and before any fit.
- [ ] Store split assignments and protocol/config; ensure test labels are only used for support/coverage checks pre-fit and test predictions/metrics are not opened before the analysis script’s final evaluation step.
- [ ] Check: review the frozen protocol against goal objective §B1 and ensure the experiment directory contains protocol/config before any model fitting begins.
- [ ] Commit only source code and protocol/config/metadata; never add raw sensor data or cache files. Message: `exp: freeze public hydraulic benchmark protocol`.

### Task 6: B2 baseline fits and B3 learning/generalization diagnosis

**Files:**
- Create: `scripts/research_pivot_phase_ab/run_phase_b_baseline.py`
- Create: `scripts/research_pivot_phase_ab/analyze_phase_b_baseline.py`
- Create: `experiments/RESEARCH-PIVOT-PHASE-AB-E001/metrics.json`
- Create: `experiments/RESEARCH-PIVOT-PHASE-AB-E001/results.csv`
- Create: `experiments/RESEARCH-PIVOT-PHASE-AB-E001/learning_curves.csv`
- Create: `experiments/RESEARCH-PIVOT-PHASE-AB-E001/figures/`
- Create: `experiments/RESEARCH-PIVOT-PHASE-AB-E001/analysis.md`

**Interfaces:** Consumes the frozen Task 5 config and split. Produces test-once metrics and per-seed learning curves for the regularized multinomial logistic reference, truth-supervised Small/Medium MLPs, and Medium sample-size conditions.

- [ ] Implement the source parser, fixed summaries, train-only preprocessing, deterministic split reader, and declared metrics without changing the frozen config.
- [ ] Fit the logistic reference and MLPs for the declared three seeds and training-size curve; record parameters, optimizer updates, examples seen, epochs/schedule, validation checkpoints, runtime, and resource use.
- [ ] Save train/validation task and probability-loss curves; record best-validation checkpoints under the frozen rule.
- [ ] Run final test evaluation once after all model/epoch selection is complete; report macro-F1, accuracy, class-wise errors, NLL, multiclass Brier, 10-bin ECE, seed variability, and block-aware uncertainty where the split permits it.
- [ ] Diagnose under/overfit, optimization stability, size effects, capacity evidence, and domain limits; if the synthetic fallback is used, keep all findings bounded to its declared data-generating model.
- [ ] Check: inspect the saved command log, frozen config, split IDs, and environment versions; confirm the final test evaluation ran exactly once after all selection decisions.
- [ ] Commit code and results only after confirming all metrics originate from the frozen data/split and the test was evaluated once; message `exp: run public hydraulic statistical baseline`.

### Task 7: B4 decision, integrated report, and stage records

**Files:**
- Create: `docs/research/pivot_phase_ab/REPORT.md`
- Create: `docs/stage_reviews/RESEARCH_PIVOT_PHASE_AB_engineering_report.md`
- Create: `docs/stage_reviews/RESEARCH_PIVOT_PHASE_AB_science_report.md`
- Create: `docs/stage_reviews/RESEARCH_PIVOT_PHASE_AB_direction_report.md`
- Modify: `docs/progress.md`
- Modify: `docs/decisions.md`
- Modify: `docs/CURRENT_STATUS.md`
- Modify: `docs/RESEARCH_ROADMAP.md`
- Modify: `docs/research/ASSUMPTION_REGISTER.md`

**Interfaces:** Consumes all Tasks 1–6 artifacts. Produces a single evidence-bound phase decision and complete report/figures. Any central dynamic-file update must state that the v1.5 route is a proposal, is not adopted under charter v1.4, and does not authorize Phase C–G.

- [ ] Integrate history, failure attribution, KD audit, primary literature, proposal comparison, protocol, actual experiment, diagnostics, limitations, and Phase C–G gates.
- [ ] Include the required route, question/evidence, failure-attribution, learning-mechanism, teacher/student, and future-route diagrams; mark conceptual figures as conceptual and data figures as empirical.
- [ ] Include actual training/validation curves, capacity/data-size comparison, method metrics, and decision tree for the executed public or synthetic baseline; label any unavailable public-data figure/experiment `NOT_RUN` and use no illustrative values as results.
- [ ] Select exactly one B4 decision category and ground it in multiple metrics and scientific limits, not a single score.
- [ ] Update project history/status only with additive, non-adopted proposal notes; retain all earlier decisions and conclusions.
- [ ] Check: walk the G0–G8 acceptance checklist and trace all report numbers/figures back to immutable result artifacts; inspect `git diff -- docs/RESEARCH_CHARTER.md` and `git diff --check`.
- [ ] Commit the report and internal stage records with message `docs: report phase AB research findings`.

### Task 8: Final fixed-SHA ChatGPT review request

**Files:**
- Create: `docs/stage_reviews/CHATGPT_REVIEW_REQUEST_RESEARCH_PIVOT_PHASE_AB.md`

**Interfaces:** Consumes the committed Tasks 1–7 package. Binds the review request to the fixed result commit SHA and names the exact charter, proposal, report, protocols, result artifacts, figures, and stage records.

- [ ] Confirm every Phase A–B work item is complete or explicitly marked `NOT_RUN`/`NOT_VERIFIED` with evidence and blocker.
- [ ] Write the final review request once, beginning with a request to read the specified v1.4 charter and separate v1.5 proposal; include the ten required review questions from the goal objective.
- [ ] Include the fixed result commit SHA, paths, and evidence boundaries; do not ask the reviewer to infer results from branch history.
- [ ] Check: verify every referenced path exists at the bound SHA and the request is the only Phase A–B review request created in this work package.
- [ ] Commit the request with message `docs: add final phase AB review request`.

## Completion mapping

- G0: Task 1
- G1: Task 1
- G2: Task 2
- G3: Task 2
- G4: Task 3
- G5: Task 4
- G6: Task 5
- G7: Task 6
- G8: Tasks 4 and 7
- G9: Tasks 7 and 8
