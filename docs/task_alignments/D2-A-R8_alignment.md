# D2-A-R8 Task Alignment

**Task:** Preliminary dual-channel GMTI input representation comparison  
**Base:** `7ed6187b39df23ebf5a72f3c3932a4aa52971b93`  
**Charter:** `docs/RESEARCH_CHARTER.md` v1.4; unchanged  
**Requested by:** User, 2026-12-01  
**Mode:** New, bounded scientific experiment; no production GMTI integration

## Goal and research question

Compare DPCA-only scoring, DPCA residual plus original channel interferometric phase, two-channel RD amplitude plus phase, and raw dual-channel complex RD input against the current DPCA→CA-CFAR baseline. Quantify performance and robustness across SCNR, clutter distribution, DPCA motion mismatch, system error, and multiple cell-level false-alarm operating points.

## Evidence and priority

- R7-S found no historical numerical `Pfa_cell` qualification and no prior dense CUT output for its learned models. R7-A requires physical CUT and independent H0 calibration/verification, and forbids inferring `Pfa_cell` from `Pfa_CPI`.
- R7-B supports the declared synthetic two-channel geometry-derived DPCA component only; its result does not evaluate heterogeneous clutter, mismatched motion, system calibration, or detection probability.
- The project charter v1.4 explicitly covers coherent multichannel input, complex phase, clutter/system error, per-cell false alarms, and mixed physical/learned processing. The request is within that scope and is a new experiment; it does not resume R7-F training or alter any R7 protocol.
- Published dual-channel and airborne multichannel GMTI methods already combine coherent-difference/DPCA information and ATI phase. Therefore input fusion alone is not a novelty claim; the contribution under test is a matched robustness comparison with independent dense-CUT operating points.

## Hypotheses

- **H-R8-1:** Adding original dual-channel interferometric phase to a DPCA residual representation improves target-neighborhood Pd over a matched DPCA-power-only detector at the same calibrated `Pfa_cell` in at least part of the SCNR/clutter/mismatch grid.
- **H-R8-2:** Two-channel magnitude+phase or raw dual-channel complex input retains more target evidence than the fixed DPCA difference as channel/motion mismatch increases, without unacceptable conditional Pfa growth.
- **H-R8-3:** Any observed gain persists across independent test scenes in the declared synthetic factor grid and is not an artifact of inconsistent model capacity or Pfa unit.

## Planned evidence

The frozen experiment design and protocol specify a four-level SCNR grid, three clutter distributions, three motion-error levels, three system-error levels, paired train scenes, independent H0 calibration/verification, independent H1 development, three Pfa points, a scene-clustered analysis, and one shared 609-parameter detector architecture for all learned arms. The classical arm is geometry-aligned DPCA followed by 2D CA-CFAR; the analytic threshold and H0-calibrated ratio threshold are both reported.

## Decision impact

Results may rank a candidate representation for a larger follow-up and update the near-term dynamic roadmap. They do not grant low-tail qualification, authorize distillation, establish real-data performance, or alter the formal research charter.

## Alternatives

- Continue only the R7 L1 dense-CUT interface work: this would not test the explicitly requested two-channel representation hypotheses.
- Compare only hand-designed CA-CFAR statistics: this would not isolate the value of learned representation inputs.
- Train separate architectures for each input: rejected because representation and model capacity/inductive bias would be confounded.
- Claim phase fusion as novel: rejected because relevant prior art already exists.

## Success, failure, and stopping

- Success means a complete matched factor-grid comparison with reproducible H0/H1 statistics and reported uncertainty, regardless of which method wins.
- A representation hypothesis is supported only for specific factor strata and thresholds where scene-paired evidence favors it and the corresponding conditional false-alarm behavior is reported.
- Stop if ideal-geometry DPCA correctness fails, measured SCNR misses the frozen tolerance, split/label isolation fails, or the working environment cannot complete the declared CPU run within the preflight budget.
- Preserve all negative and inconclusive results; do not tune after reading H0 verification/H1 development outputs.

## Initial status

`PROPOSED → TESTING` only after the protocol/config commit. Before any model fitting, the v1.0.3 preflight projected 2.5803 hours including margin against the preregistered 2-hour stop gate. The run stopped before fitting; its preflight record is retained as `preflight_v1.0.3.json`. Protocol v1.1 reduces all four matched learned arms from 40 to 20 epochs (17,280 to 8,640 updates each) and retains all factors, splits, sample counts, and Pfa points. The tradeoff is lower training exposure and an explicitly preliminary short-budget comparison; no model convergence claim is permitted. This revision was committed before any full-fit or evaluation output.

## Results and route decision

The v1.1 run completed 13,824 paired train scenes, 27,648 H0 calibration and verification scenes each, and 27,648 H1 development scenes across 108 cells. All requested SCNR values met the ±0.25 dB gate. At Pfa=0.001, calibrated CA, DPCA-power MLP, and DPCA-power+phase MLP all achieved pooled target-neighborhood Pd=1.0; the phase arm showed no Pd gain. Magnitude+phase and raw-complex Pd were 0.751 and 0.812, while their conditional dense Pfa_cell was more stable across the system-error levels than DPCA-derived scores. In severe system error, DPCA-power and DPCA+phase Pfa_cell rose to 0.003554 and 0.003454; magnitude+phase and raw complex were 0.000962 and 0.001106. These findings are limited by short, non-converged single-seed training and saturated H1 operating points.

Stage decision: `REFINE`. The recent focus is multi-channel GMTI detection under system mismatch, especially conditional false-alarm control and Pd–Pfa tradeoffs. A next experiment should first audit full-CPI versus post-RD CUT-level SCNR, then freeze more discriminative SCNR/Pfa levels and independent H0 sample counts. No follow-up run, multi-seed confirmation, distillation, or final blind has started. The full result and execution recovery are recorded in `experiments/D2-A-R8/`.
