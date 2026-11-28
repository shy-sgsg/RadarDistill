# D2-A-R7-U/V V1 Protocol — V-A

**Status:** frozen after implementation and identity-manifest audit. No V data have been generated.
**Protocol version:** V1.0; frozen master protocol remains version 1.6.
**Selected branch:** V-A, based on V0/DECISION.json.
**Research scope:** limited L2/L3 static-clutter study under D2-A’s configured synthetic geometry. The research charter and all U protocols remain unchanged.

## 1. Question and basis

U6 selected V-A because the frozen U-FFTDense checkpoint improved the registered L1 pooled-CPI-Pfa low-SNR endpoint and passed the pooled H0, all-H1 RMSE-ratio, and Joint guards. Its −10 dB conditional H0 CPI-Pfa was 0.02609, so the study must keep global pooled qualification and per-condition behavior separate.

The V-A questions are:

1. Does the frozen U-FFTDense gain over B1 persist in new L2/L3 clutter scenes under direct L1 threshold transfer and, separately, after independent L3 recalibration?
2. Does the R7-B audited DPCA physical front end gain from a learned dense readout?
3. With architecture, training data and budget matched, does the DPCA front end change the learned detector’s task behavior relative to the FFT-power front end?

The study uses six methods:

- B0 and B1: unchanged R7-T FFT and FFT/CA-CFAR dense references.
- B3: R7-B audited channel-0/1 fractional-shift DPCA difference and native FFT power map. Its H0 threshold and detection/Pd qualification are new V-stage results; R7-B qualifies the synthetic physical component and numeric parity only.
- U-FFTDense: frozen U4 best checkpoint at update 9,600, with its U5 L1 thresholds for direct-transfer analysis.
- V-FFT-Dense: one new width-32 dense readout on the fixed noncoherent three-channel FFT-power map.
- V-DPCA-Dense: one new width-32 dense readout on the exact B3 DPCA/FFT power map.

V-FFT-Dense and V-DPCA-Dense use identical readout architecture, initial state, paired scenes, batch sequence, loss and 12,800-update budget. Their only registered difference is the fixed physical feature map. B3 uses the same DPCA map as V-DPCA-Dense without the learned readout. U-FFTDense remains frozen and serves as the L1-to-clutter transfer learner. No third learned arm is permitted.

## 2. Frozen physical conditions

Use experiments/D2-A-E001/config.yaml without changing the source file:

- 3 receive channels, 130 pulses, 32 range cells, PRF 1,300 Hz.
- 32 stationary point-scatterer clutter returns per CPI with the registered flat-ground geometry.
- CNR is fixed at 20 dB, the upper endpoint of the source configuration’s −5 to 20 dB range. Conclusions do not extend to other CNR values.
- SNR strata are −10, 0 and +10 dB.
- L3 target geometries are separated (4.0 m/s), near_clutter_edge (1.2 m/s), and partial_overlap (0.4 m/s), using the source configuration’s existing definitions.
- L2 is stationary clutter plus noise and no target. L3 H0 is the same static-clutter/noise process with no target; L3 H1 adds one target to the paired clutter/noise realization.
- Exact-overlap is excluded because source attribution is non-identifiable under the registered generator; do not score it as a recoverable target task.
- The D2-A paired generator sets H0 to clutter plus noise and H1 to the same clutter/noise plus target. H0 records must not expose latent target amplitude, target location, or other H1 truth to a detector or threshold selector.

L1 no-clutter thresholds from U5 remain immutable for B0/B1/U-FFTDense. B3 and the two new V readouts have no U5 threshold; V2 obtains their L1 thresholds from separate V2 H0-CAL scenes and verifies those thresholds on V2 L1 H0-VER before they are transferred to the independent V3 clutter scenes.

## 3. V2 matched training and pilot

### 3.1 Training split and two arms

Generate 51,200 paired training scenes at CNR 20 dB across the three L3 scenarios and three SNRs. Scenario counts are 17,056 separated, 17,056 near_clutter_edge and 17,088 partial_overlap. The per-scenario SNR allocations in config.yaml sum to 17,067/17,067/17,066 for −10/0/+10 dB overall. Generate 5,000 independent paired validation scenes with the frozen allocation in config.yaml.

Train exactly two models:

- V-FFT-Dense control.
- V-DPCA-Dense candidate.

Each update uses 32 paired base scenes (32 H0 and 32 H1, effective batch 64 CPI). Both arms complete exactly 12,800 updates. Train in FP32 with AdamW, learning rate 0.001 to 0.00001 on a fixed 12,800-update cosine schedule, weight decay 0.0001 and gradient clipping at 1.0. Validate every 400 updates and checkpoint every 800. Select the lowest truth-only validation loss among the 800-update checkpoints, with an earlier-update tie break; validation observations at the other updates monitor the curve and cannot select a checkpoint. No extension or training-data-dependent model selection beyond this rule is allowed. Both arms reset the same model initialization seed and use the same deterministic epoch permutations and sample order. No SNR, scenario identifier, target truth or teacher response is input to either readout.

The V readout has 37,345 trainable parameters and the same width-32 2D CNN layer pattern as U-FFTDense. The FFT control input is log1p of the sum of the three channel native FFT powers. The DPCA candidate input is log1p of the native FFT power of the R7-B channel-0 minus geometry-shifted channel-1 signal. The latter fixed front end uses the audited 1/2 effective receive-baseline geometry factor and fractional slow-time circular shift. Both score maps use the same [Doppler, range] 130×32 native CUT grid. CUTs are not zero-padded.

V2 H0-CAL/H0-VER and H1-DEV are independent of training and validation. V2 is a pilot/development result only; its H1 results cannot be used to change either checkpoint, loss, threshold or architecture. V2 thresholds are independently obtained from V2 H0-CAL for pooled L2 and pooled L3 and then evaluated once on V2 H0-VER. Report L1 threshold transfer alongside those recalibrated pilot results.

### 3.2 V2 sample sizes

| Split | Condition | Count |
|---|---|---:|
| Train | Paired L3 scenes, equal scenario and SNR proportions within the frozen integer allocation | 51,200 base scenes |
| Validation | Paired L3 scenes, same fixed mixture | 5,000 base scenes |
| L1 H0-CAL | No clutter, 3 SNR strata | 4,096 per SNR |
| L1 H0-VER | No clutter, 3 SNR strata | 4,096 per SNR |
| L2 H0-CAL / H0-VER | 3 SNR strata | 2,048 per SNR for each split |
| L3 H0-CAL / H0-VER | 3 scenarios × 3 SNR strata | 2,048 per scenario/SNR for each split |
| L3 H1-DEV | 3 scenarios × 3 SNR strata | 512 per scenario/SNR |

V2 calibration thresholds pool equally across the three SNR strata for L2 and equally across the nine scenario/SNR strata for L3. Thresholds do not use H0-VER or H1-DEV.

## 4. V3 independent L2/L3 evaluation

Use the frozen U-FFTDense U4 checkpoint and frozen V2 best checkpoints. Generate new V3 scene identities, independent of all U, V2 train/validation, V2 H0 and V2 H1 identities.

| Split | Condition | Count |
|---|---|---:|
| H0-CAL | L2: 3 SNR strata; L3: 3 scenarios × 3 SNR strata | 4,096 per stratum |
| H0-VER | L2: 3 SNR strata; L3: 3 scenarios × 3 SNR strata | 4,096 per stratum |
| H1-DEV | L3: 3 scenarios × 3 SNR strata | 2,048 per scenario/SNR |

H0-CAL and H0-VER are separate scene sets. H1-DEV uses independent paired clutter/noise scenes; only the H1 IQ and registered truth enter H1 scoring. The model, checkpoint and calibration thresholds are frozen before V3 H0-VER/H1-DEV outputs are read.

For each method, report three distinct threshold modes:

1. **L1_TRANSFER:** U5 thresholds for B0/B1/U-FFTDense; V2 L1 H0-CAL thresholds for B3/V-FFT-Dense/V-DPCA-Dense. Apply these fixed values to V3 L2 and L3 data without retuning.
2. **L2_RECALIBRATED:** fit pooled L2 thresholds from V3 L2 H0-CAL only; apply to V3 L2 H0-VER and L3 H1-DEV only as an explicitly out-of-level diagnostic.
3. **L3_RECALIBRATED:** fit pooled L3 thresholds from V3 L3 H0-CAL only; apply to V3 L3 H0-VER/H1-DEV. This is the primary clutter operating point.

At every threshold source, calibrate pooled cell-Pfa 0.01 and 0.001 plus CPI-Pfa 0.01 using the existing R7-T/U higher-order-statistic convention. Decisions use strict score greater-than-threshold, the inherited valid CUT masks and deterministic 3×3 local peak/tie rule. Report pooled and each SNR/scenario false CUT rate, CPI false-event rate, local-peak candidate count, random-CUT interval, fixed-CUT family bound, threshold ties, denominators and cluster intervals. A cell-Pfa target and CPI-any-event rate are different event definitions.

## 5. Metrics and statistics

- Main V3 migration endpoint: equal-weight macro-average correct-associated Pd in the three L3 scenarios at −10 dB, U-FFTDense minus B1, under each method’s independent L3-recalibrated pooled CPI-Pfa 0.01 threshold.
- The UFFT migration gate passes only if the point difference is at least +0.02, paired 95% scene-bootstrap lower bound is above zero, each method’s conservative pooled L3 H0 CPI-Pfa exact interval contains 0.01, and all parameter/Joint guards below pass.
- Parameter guards: paired all-H1 Range RMSE ratio and PRF-wrapped Doppler RMSE ratio upper 95% limits ≤1.10. Report all-H1 unthresholded top-score errors and threshold-detected-H1 errors separately. Null threshold output is a Joint failure.
- Joint protection: for 0 and +10 dB, the equal-scenario macro-average UFFT-minus-B1 Joint 95% interval lower bound must be ≥−0.02.
- Per-scenario L3 results are mandatory. An overall macro pass cannot be described as uniform benefit if a scenario stratum moves in the opposite direction. Report target-near recall, any-candidate Pd, correct-associated Pd, Joint and range/Doppler error for every method, scenario and SNR.
- Secondary mechanism comparisons are V-DPCA-Dense versus B3 (same DPCA physical feature map, with/without learned readout) and V-DPCA-Dense versus V-FFT-Dense (matched training, representation contrast). Report paired scene-bootstrap intervals; these do not replace the UFFT migration primary endpoint or prove a universal causal architecture effect.
- H0 CPI-Pfa exact pooled intervals are conservative equal-mixture intervals: compute a two-sided Clopper-Pearson interval in each equally weighted stratum at Bonferroni component confidence over the three L2 strata or nine L3 strata, then average lower and upper bounds. Also report a CPI-cluster bootstrap across the same strata. Do not treat CUTs in a CPI as independent Bernoulli samples.
- H1 paired intervals use 2,000 scene bootstrap replicates, resampling matched method observations within each scenario/SNR stratum and macro-averaging scenarios with equal weights. Use paired RMSE-ratio bootstrap, not a ratio of separate RMSE confidence limits. All confidence intervals are 95%.
- Use the common R7-T continuous range and 4× wrapped-Doppler estimator for every method. Correct association remains |range error|≤1 cell and |wrapped Doppler error|≤20 Hz.

V-DPCA-Dense is a single V-A mechanism candidate. If it fails its secondary matched-readout or protection evidence, stop that candidate and retain the result; do not add another front end, architecture, normalization, loss or training seed.

## 6. Resource, reproducibility and stop rules

- Before formal training, require AISAR Python 3.13.7 / PyTorch 2.8.0+cu128 and the named RTX 3050 Laptop GPU at cuda:0; set CUBLAS_WORKSPACE_CONFIG=:4096:8 before process start, enable deterministic algorithms, disable TF32/benchmark/autocast, and abort if CUDA is unavailable. No silent CPU fallback and no other GPU process management.
- Models are resident sequentially; input data are processed in batches. V2 training may cache only the fixed frontend float32 feature maps and target CUT labels in a task-owned temporary directory; no complex IQ is written. Record the cache path/size and remove only that owned cache after both checkpoints and training logs are verified.
- V2 training and V2/V3 evaluation record the same hardware/software, peak allocated/reserved memory, per-stage wall time, score/front-end time, postprocessing time and number of CPIs. Shared simulation generation and disk I/O are outside method score timing. These timings are workload-specific, not full system latency.
- Stop formal scoring if generator replay, scene identity, common clutter/noise pairing, B0/B1 U5 parity, B3 input-map parity, checkpoint SHA, or sample count checks fail. Preserve technical failure logs; do not relabel them as scientific results.
- A V3 exact pooled H0 interval that misses 0.01 fails that method’s operating-point qualification. Do not tune on H0-VER or H1-DEV.
- If the UFFT migration gate fails, report that the R7-U L1 gain did not meet the frozen L3 transfer gate. If V-DPCA-Dense fails its registered candidate task/false-alarm/parameter/Joint checks, stop that candidate. No further route is authorized in this protocol.
- No final blind, distillation, real echo, L4–L6, 10⁻⁶ cell-Pfa qualification, or production GMTI changes.

## 7. Reproducible identity allocation

Exact V2/V3 seed banks, seed roles, scene-ID template, and expanded counts are frozen in config.yaml and identity_manifest.json. The identity scan is the read-only scan of all Git-tracked text artifacts under experiments/ at base commit 6f85e17, including U1/U5/U6/V0. It found 740 files (519,906,008 bytes), 95,049 distinct recorded seed values, and 1,821,568 exact D2-A scene IDs; neither reserved V seed interval contained a prior seed value. The V1 manifest builder must expand planned IDs and confirm zero seed or scene-ID collision with that scan and zero overlap across all V splits before the protocol is marked frozen.

No V IQ or score is generated by the identity manifest builder.

## 8. V1 implementation freeze and entry gate

The V1 identity manifest is `identity_manifest.json`; the read-only historical scan is `seed_scan.json`. The frozen `implementation_manifest.json` records SHA-256 for this protocol, V1 config, identity files, the identity builder, the V feature/readout implementation, and the V2/V3 runners plus their direct project-code dependencies. Runtime entry points reject changed hashes, a failed identity audit, a changed source D2-A config, or missing V2 checkpoint evidence. The exact source configuration fingerprint is recorded in `config.yaml`.

The manifest audit expanded 251,272 planned scene IDs across 7,853 generator batch seeds. It found zero collisions against 95,049 historical seeds and 1,821,568 historical scene IDs, and zero overlap among V2/V3 splits. The builder did not invoke the generator and created no IQ or scores. V1 identity and implementation files are committed before any V2/V3 data generation. The required AISAR/CUDA model preflight is run after this freeze and before V2 data preparation; it must pass without invoking the generator.

**Checkpoint selection clarification, frozen before data:** only updates divisible by 800 are eligible for best-checkpoint selection. Validation at updates divisible by 400 but not 800 is diagnostic only. This matches the implemented fixed checkpoint cadence and the no post hoc model-selection rule.
