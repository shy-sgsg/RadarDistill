# D2-A-R8: Dual-Channel Input Representation and Robustness Comparison

**Protocol:** v1.1
**Status:** frozen before model fitting  
**Date:** 2026-12-01  
**Charter:** `docs/RESEARCH_CHARTER.md` v1.4 (unchanged)  
**Alignment:** `docs/task_alignments/D2-A-R8_alignment.md`  
**Design:** `docs/superpowers/specs/2026-12-01-d2-a-r8-dual-channel-detection-design.md`

## 1. Purpose and boundaries

Test whether preserving original dual-channel phase or complex RD values improves dense-CUT GMTI detection over DPCA-only information under controlled SCNR, clutter, motion-compensation error, channel system error, and cell-level false-alarm operating points. This is an exploratory simulation experiment, not an independent CFAR project, production integration, student distillation, final blind, real-data test, or 1e-6 qualification.

The idea of combining DPCA/coherent-difference response with ATI phase has prior art. This experiment evaluates a matched learned representation comparison and its operating-point robustness; it does not claim phase fusion itself as novel.

## 2. Signal and scene generation

Start from D2-A-E001 source parameters and first two receive centers. Generate `[2,130,32]` range-compressed complex IQ at PRF=1300 Hz using the existing exact per-pulse two-way path-phase synthesizer. Retain range sinc response and Gaussian azimuth mainlobe. Static clutter uses 32 point scatterers. Noise is independent circular-complex Gaussian. Before channel errors, scene-average CNR is fixed to 10 dB. H0/H1 share exactly the same clutter/noise realization; H1 adds a target at the same range/azimuth distribution with 4 m/s radial motion and randomized complex phase.

After channel errors, normalize H1 target component power to achieve the requested full-CPI `SCNR = mean(|target|²) / (mean(|clutter|²)+mean(|noise|²))`. Save requested and realized SCNR. Clutter models are homogeneous CN scatterers, compound-Gaussian scatterers with unit-mean Gamma texture of shape 0.5, and range-edge clutter with a 10 dB power step at cell 16. The heterogeneity is applied before scene-level CNR normalization; it therefore preserves the range contrast. Version 1.0.1 clarifies the fixed 10 dB pre-error CNR omitted in v1.0; this was corrected before any model fitting or operating-point evaluation.

Actual along-track platform speed differs from the nominal DPCA geometry by a zero-mean Gaussian fractional perturbation at 0%, 1%, or 5% RMS. Channel 1 receives zero, mild, or severe independent per-scene gain/phase/range-delay errors as defined in `config.yaml`. The DPCA compensator always uses nominal geometry. No test-time correction uses hidden truth or generated error values.

## 3. Methods

| ID | Input/operation | Role |
|---|---|---|
| `dpca_ca_cfar_analytic` | geometry-compensated DPCA power; 2D CA reference ring; analytic alpha from the available reference count | Classical DPCA→CA-CFAR baseline |
| `dpca_ca_cfar_calibrated` | same CA ratio score; one global per-Pfa threshold fit from independent H0 calibration | Matched classical comparator |
| `learn_dpca_power` | log DPCA residual RD power | Learned DPCA-only information control |
| `learn_dpca_phase` | log DPCA residual power + sine/cosine of original channel interferometric phase | Requested cancellation+phase fusion |
| `learn_mag_phase` | log power in each original channel + phase sine/cosine | Requested amplitude+phase input |
| `learn_raw_complex` | real/imaginary parts of each original channel complex RD map | Requested raw dual-channel complex input |

All learned methods use 3×3 neighborhoods, four feature planes, train-only standardization, the same 16-hidden-unit MLP and seed, and the same scene/patch examples. Each model has 609 trainable parameters. Per paired training scene, sample eight negative patches from H0, eight negative patches from H1, and one positive target patch from H1; repeat each positive patch 16 times to balance training labels. This produces 442,368 rows per arm. The MLP is trained for 20 epochs with batch size 1024, Adam, learning rate 1e-3, L2 alpha=1e-4, and fixed random seed 8808: 432 batches per epoch and 8,640 optimizer updates per arm (8,847,360 row exposures). Early stopping is disabled and no test-selected checkpoint is used. Use zero planes to pad the three-plane DPCA+phase representation. Versions 1.0.1 and 1.0.2 clarified pre-error CNR and the exact patch/update budget; version 1.0.3 pins L2 alpha before any model fitting. The v1.0.3 preflight estimated 2.5803 hours including margin, exceeding the frozen 2-hour stop gate; it stopped before fitting on experimental scenes. Version 1.1 halves the matched epoch/update budget for all learned arms while retaining the full factor grid, splits, calibration, evaluation, and three Pfa levels. This reduces training exposure and confines interpretation to a short-budget exploratory screen; no convergence or capacity-limit claim is allowed.

## 4. Factors, data splits, and counts

The full H1 factor grid is 4 SCNR × 3 clutter × 3 motion error × 3 system error = 108 cells. The H0 grid omits SCNR and has 27 nuisance cells.

| Split | Counts | Seed namespace |
|---|---:|---:|
| Train | 128 paired scenes per H1 factor cell = 13,824 pairs | 1,000,000–1,999,999 |
| H0 calibration | 1,024 scenes per nuisance cell = 27,648 | 3,000,000–3,999,999 |
| H0 verification | 1,024 scenes per nuisance cell = 27,648 | 4,000,000–4,999,999 |
| H1 development | 256 scenes per H1 cell = 27,648 | 5,000,000–5,999,999 |

Base-scene IDs are split by range and condition. H0/H1 paired training variants stay within train. H0 verification and H1 development are never used to fit model scalers, model weights, or thresholds. Calibration uses one fixed, uniform random physical CUT from every independent H0 scene, shared across methods. No final blind is generated.

## 5. CUTs, thresholding, and outcomes

The physical map is native 130×32 Doppler×range; no zero padding changes the denominator. The CA reference ring has Doppler half-width 5 and range half-width 3, with a 3×3 guard region including CUT removed. Doppler wraps periodically; range references are clipped at physical boundaries and the available reference count is tracked per CUT. The CA score is CUT power divided by local reference mean.

For Pfa 0.05, 0.01, and 0.001, calibrate each learned method and the calibrated CA ratio on independent H0 calibration scenes by the empirical `higher` quantile, using strict `score > threshold`. The analytic CA arm uses `alpha(N,Pfa)=N*(Pfa**(-1/N)-1)` for each CUT's available N; report its actual verification Pfa separately. No verification or development sample recalibrates thresholds.

Primary H1 detection is any threshold exceedance within a fixed ±1 Doppler × ±1 range physical CUT neighborhood centered at nearest truth range/Doppler cell. Also report the exact truth CUT crossing probability. For H0 report dense `Pfa_cell`, one-random-CUT per-scene average Pfa and 95% exact interval, `Pfa_CPI`, and average false CUT count/CPI. Do not substitute one statistic for another. Use scene-level bootstrap for dense-map means and paired H1 differences.

## 6. Analysis and stopping

Report pooled and conditional results for every method/Pfa; factor-conditioned Pd and false-alarm metrics; range-edge low/high half; thresholds; α; component powers and realized SCNR; paired confidence intervals versus calibrated CA; training examples, exposures, optimizer updates, parameters, loss curve, runtime, and environment. Pfa=0.001 results are preliminary at the planned independent scene count; condition-specific tail intervals must remain visible.

Stop before fitting if ideal-geometry DPCA does not reduce static-clutter RD residual power by at least 10 dB in its controlled single-scatterer check. Stop the full run if >1% H1 scenes miss requested SCNR by more than 0.25 dB, IDs overlap splits, or preflight walltime estimate exceeds 2 hours. Do not tune after viewing H0 verification/H1 development. Any protocol change requires a new protocol version before affected data/model fitting; retain prior outputs. Revision history: v1.0.3 was frozen before fitting but failed the preflight resource gate; v1.1 is frozen before fitting with 20 matched epochs/arm and 8,640 optimizer updates/arm, solely to satisfy that preregistered gate.

## 7. Interpretation and prior art

The result is limited to this deterministic MLP seed, assumed two-channel geometry, declared point-scatterer simulation, and the tested operating points. It does not establish training-seed robustness, measured APX15 behavior, universal superiority, 1e-6 qualification, or student-transfer benefit.

Prior art includes DPCA-amplitude × ATI-phase fusion for dual-channel circular SAR/GMTI (<https://www.mdpi.com/1424-8220/20/1/158>) and coherent-difference/phase processing for airborne multichannel GMTI (<https://www.mdpi.com/2072-4292/14/14/3325>). These are context, not a claim of exact algorithmic reproduction.
