# D2-A-R8 Dual-Channel Detection Design

**Status:** design for a bounded exploratory experiment; freeze before model fitting  
**Research charter:** `docs/RESEARCH_CHARTER.md` v1.4 (unchanged)  
**Base revision:** `7ed6187b39df23ebf5a72f3c3932a4aa52971b93`  
**Task alignment:** `docs/task_alignments/D2-A-R8_alignment.md`

## Question

Under matched two-channel range-Doppler scenes and a matched dense-cell false-alarm calibration, do channel-interferometric phase and/or raw complex channel values improve target detection over a DPCA-only representation, and how do the results change with SCNR, clutter distribution, DPCA motion mismatch, channel system error, and operating Pfa?

This is a preliminary representation comparison. It does not claim that DPCA/ATI phase fusion is new: prior work has combined DPCA or coherent-difference magnitude with ATI phase, including dual-channel circular-SAR/GMTI and airborne multichannel GMTI studies. The testable contribution here is the matched, two-channel, dense-CUT robustness comparison under the project's declared RD simulation and independent H0 operating points.

## Methods

All learned arms use the same 3×3 local range-Doppler patch, 4 feature planes, feature standardization fitted on training scenes only, and one MLP (`36 → 16 → 1`, 609 parameters, fixed seed and update budget). Unused planes are zero-filled, so representation changes do not change model size. Training uses eight negative patches from H0, eight negatives from H1, and one positive target patch per paired training scene; repeat each positive patch 16 times to balance the sampled training labels. This gives 442,368 training rows per arm, 432 batches per epoch, and 8,640 optimizer updates over 20 epochs (8,847,360 row exposures per arm). Use Adam with learning rate 1e-3 and L2 alpha=1e-4; disable early stopping and use a fixed 20-epoch budget. The prior 40-epoch protocol v1.0.3 was stopped by its prefit estimate (2.5803 hours including margin) before fitting; v1.1 halves the matched training budget for all learned arms while retaining the factor/split/Pfa grid. Results therefore screen short-budget behavior and cannot establish convergence or architecture limits.

1. **DPCA power learner:** log DPCA residual RD power.
2. **DPCA power + interferometric phase:** log DPCA residual RD power plus `sin(Δφ), cos(Δφ)`, where `Δφ = angle(X0 · conj(X1))` from the original two-channel RD maps.
3. **Two-channel magnitude + phase:** log RD power from each original channel plus `sin(Δφ), cos(Δφ)`.
4. **Raw dual-channel complex RD:** real and imaginary parts of each original channel RD map.
5. **Classical reference:** geometry-aligned DPCA followed by 2D CA-CFAR. Report both the analytic CA threshold and an empirical-H0-calibrated threshold on the same CA ratio score; the latter supports matched Pfa comparisons.

The target detection event is a threshold crossing in a fixed 3×3 physical CUT neighborhood centered on the truth-derived target range/Doppler CUT. Dense `Pfa_cell`, one-random-CUT-per-H0 average Pfa with exact interval, Pfa per CPI, and mean false cells per CPI remain separate metrics.

## Matched scene design

Use the first two receive phase centers from D2-A-E001, 130 pulses at PRF 1300 Hz, 32 native range cells, and the existing geometry-driven exact per-pulse path-phase synthesizer. Scene components are generated as matched H0/H1 counterfactuals. Before receive errors, set scene-average clutter-to-noise ratio to 10 dB. Target power is normalized after observation errors so measured component SCNR follows the frozen SCNR level; store the realized component SCNR for every H1 scene.

| Factor | Frozen levels |
|---|---|
| SCNR | −15, −10, −5, 0 dB |
| Clutter distribution | homogeneous complex-Gaussian scatterers; compound-Gaussian scatterers (Gamma texture shape 0.5); range-edge clutter (10 dB power step at range cell 16) |
| Motion mismatch | actual along-track platform-speed error relative to DPCA compensation: 0%, 1% RMS, 5% RMS |
| System mismatch | ideal; mild (0.5 dB gain / 5° phase / 0.05-cell delay RMS); severe (1.5 dB / 20° / 0.20-cell RMS), applied to channel 1 |

The target has 4 m/s radial motion, range uniformly drawn from [4, 28] cells and azimuth from [88.86°, 91.14°]. Training and evaluation use the same factor grid with disjoint base-scene seeds. This is a within-distribution robustness screen, not out-of-distribution generalization.

## Splits and operating points

- Training: 128 paired scenes per SCNR × nuisance combination (13,824 paired base scenes). Use one truth target patch and eight randomly sampled non-target patches from each H1 map, plus eight non-target patches from its paired H0 map. No scene or paired background crosses splits.
- H0 calibration: 1,024 independent scenes per clutter × motion × system combination (27,648 scenes); one preselected uniformly random physical CUT per scene determines each method's threshold.
- H0 verification: another 1,024 scenes per clutter × motion × system combination (27,648 scenes), never used for fitting or thresholds.
- H1 development: 256 independent scenes per full factor combination (27,648 scenes).
- Operating points: Pfa = 0.05, 0.01, 0.001. Thresholds for the learned arms and calibrated CA ratio are set from their own independent H0 calibration samples with strict `score > threshold`. The analytic CA arm uses `α = N( Pfa^(−1/N) − 1 )` per CUT, with N equal to the available reference-cell count.
- Seeds are deterministic and split-specific. No final blind set is generated.

At Pfa=0.001 the sample count supports only a preliminary pooled operating point; condition-specific tail claims remain limited. No result may claim qualification at 1e−6.

## Detection and robustness reporting

For each method and operating point report: H1 target-neighborhood Pd and truth-CUT Pd; verification `Pfa_cell` over all dense H0 cells; one-random-CUT Pfa and 95% exact interval; Pfa_CPI; mean false CUTs/CPI; per-condition Pfa/Pd; paired scene-bootstrap intervals for Pd differences versus calibrated CA-CFAR; realized SCNR; empirical calibration threshold and analytic α where applicable. Break H1 Pd out by SCNR, clutter type, motion mismatch, system mismatch, and low/high half of the range-edge clutter condition. Bootstrap scenes, never individual CUTs, for uncertainty of dense-map means.

Report train scene exposure, optimizer epochs/updates, example exposures, parameter count, training loss curve, wall time, CPU/runtime versions, and peak process memory where available. This is one deterministic MLP seed and CPU-only; it does not establish training-seed variance or CUDA performance.

## Stop and interpretation rules

- If geometry-derived DPCA fails its no-error static-clutter cancellation check, stop detection fitting and repair the implementation before continuing.
- If realized SCNR is outside ±0.25 dB of the requested level for more than 1% of H1 scenes, stop and fix normalization before evaluation.
- If score maps, scene IDs, or label isolation fail their targeted checks, do not report performance.
- Do not alter model, thresholds, factors, or sample counts after inspecting H0 verification/H1 development results. Record an implementation failure and preserve the affected outputs if a technical deviation is unavoidable.
- A positive result identifies a candidate representation for a separate, better-powered experiment; it does not establish general superiority, system calibration, real-data performance, Pfa=1e−6, student transfer, or paper-level novelty.

## Prior-art boundary

- Wang et al., “Moving Target Indication for Dual-Channel Circular SAR/GMTI Systems,” *Sensors* 20(1), 2020, reports a DPCA-amplitude × ATI-phase fusion detector and evaluates uniform/nonuniform clutter: <https://www.mdpi.com/1424-8220/20/1/158>.
- “Ground Moving Target Detection and Estimation for Airborne Multichannel Radar Based on Coherent Difference Processing,” *Remote Sensing* 14(14), 2022, reports multichannel DPCA/coherent-difference phase processing with amplitude-assisted false-alarm reduction: <https://www.mdpi.com/2072-4292/14/14/3325>.
- These establish relevant prior art, not direct replication or proof that the proposed learned input combinations are equivalent. Any novelty claim must be based on the controlled robustness evidence and a broader literature review.
