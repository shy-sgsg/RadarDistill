# U5 Operational Protocol Supplement (master protocol v1.6)

**Freeze timing:** After U4 completed and before replaying any H0-CAL, H0-VER, or H1-DEV U5 observations. No U5 score or threshold has been inspected.

## Frozen methods and checkpoints

Evaluate exactly four methods: B0 (R7-T native FFT Dense), B1 (R7-T native FFT plus CA-CFAR Dense), U-RawDense, and U-FFTDense. The two students use their U4 `best.pt` checkpoint at update 9,600, identified by `U4/checkpoint_manifest.json`. No new model selection or training occurs. B0/B1 retain their inherited R7-T score maps and valid CUT masks; students emit raw logits over all 4,160 native CUTs.

## Thresholds and operating points

For each method, fit two global cell thresholds from all valid H0-CAL CUT scores pooled over the equally sized −10/0/+10 dB strata, using NumPy's `higher` quantile at nominal cell Pfa 0.01 and 0.001. Fit one independent CPI threshold from the `higher` quantile of each H0-CAL CPI's maximum valid score at nominal CPI Pfa 0.01. All decisions use strict `score > threshold`. Condition-known thresholds are not part of the primary results. Record exact-threshold tie counts in CAL and VER.

The thresholded candidate map is the strict-threshold exceedance intersected with the inherited R7-T deterministic 3×3 local-peak mask: Doppler wraps, range does not, and equal-score neighbors retain the lower flattened physical index. CPI any-event is separately computed from all valid CUT exceedances. For H1, the algorithm output is the highest-scoring thresholded local peak, with the same deterministic tie order; no peak means null. The unthresholded global top-score location is retained only for the registered all-H1 parameter-error diagnostic.

## Replay and statistics

Replay the U1 manifest in registered 32-scene batches with its frozen generator settings, seed schedule, scene identities, and `SeedSequence(batch_seed).spawn(4)[3]` velocity child. Validate H1-DEV truth against its U1 rows. Do not save IQ. Calibration score scratch files are temporary and removed after thresholds are frozen; persist thresholds, evaluation summaries, and compact event records only.

H0-VER uses the inherited `summarize_h0_event_counts` R7-T definitions, with 2,000 CPI-cluster bootstrap replicates at 95% confidence. Use random-CUT seed `2026112805` and H0 bootstrap seed `2026112806`; per-SNR seed offsets follow the helper's `1009` rule. The CPI-any cluster bootstrap uses the same helper resampling rule with seed `2026112810`. Report pooled and per-SNR strict CUT Pfa, CPI Pfa, local-peak candidate counts, candidate means, denominators, per-SNR random-CUT two-sided exact intervals, fixed-CUT point range, and the SNR × valid-CUT Bonferroni familywise upper bound. For CPI Pfa, report per-SNR two-sided exact Clopper–Pearson intervals, pooled equal-weight CPI-cluster bootstrap intervals, and a conservative pooled-mixture exact interval formed by Bonferroni-adjusted per-SNR Clopper–Pearson intervals (three strata, family confidence 95%). Use the latter to assess whether the nominal 0.01 lies in the pooled CPI exact interval; this avoids treating a fixed-stratum heterogeneous sample as a single iid binomial. No CUT grid is treated as independent Bernoulli trials.

For the U6 representative RD-map figure, retain score maps for the first registered H1-DEV scene in manifest order at each SNR; this deterministic selection is fixed before U5 scoring and is not based on outcomes. Persist score maps only, not IQ.

H1 association is evaluated on the selected native CUT center: absolute range error ≤1 cell and PRF-wrapped Doppler error ≤20 Hz. “Wrong Doppler cell” means selected native Doppler index differs from the closest native frequency cell to truth. For the common continuous estimate, call the inherited `estimate_dense_peak_parameters` on the selected top score (or unthresholded top score for the null-output diagnostic) and use the same R7-T FFT refinement for every method. Use `summarize_h1_parameter_errors` for all-H1, detected-subset, and Joint definitions. All H1 metrics retain the full H1 denominator; a null output is a Joint failure.

Compute paired, SNR-stratified H1 bootstrap intervals from the common scene IDs with 2,000 replicates and seed base `2026112807`. Compare all six pairs in fixed order `U-FFTDense−B1`, `U-RawDense−B0`, `U-FFTDense−U-RawDense`, `U-RawDense−B1`, `U-FFTDense−B0`, `B1−B0`. For mode index `m` in listed workpoint order, SNR index `s` in ascending order, pair index `p` in the above order, and metric index `q` in `correct-associated Pd`, `target-near recall`, `Joint success`, `all-H1 Range RMSE ratio`, `all-H1 Doppler RMSE ratio`, use RNG seed `2026112807 + 100000*m + 1000*s + 10*p + q`. Report all pairs at each workpoint/SNR. The primary contrasts remain U-FFTDense−B1 and U-RawDense−B0 at −10 dB and CPI-Pfa 0.01. Bootstrap percentile limits use the NumPy linear quantile at 2.5% and 97.5%. Do not tune thresholds, models, or metrics after VER/H1 output.

## Implementation fidelity and runtime

Use Torch deterministic algorithms, disable cuDNN benchmark and TF32, and do not use autocast for student inference; record these settings. If the required deterministic CUDA implementation is unavailable, stop rather than silently changing precision. Before CAL, compare batched B0/B1 score maps and deterministic local-peak masks against the unchanged R7-T single-CPI functions on the registered first 32-scene Train batch; stop on any mismatch. Time score production and detector postprocessing separately, synchronizing CUDA around student timing. Exclude shared simulator generation from method timing. Report these as measured workload time on the recorded system, not as a universal speed or complete-system latency claim.
