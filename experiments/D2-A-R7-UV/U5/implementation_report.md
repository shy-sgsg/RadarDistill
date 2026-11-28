# U5 Evaluation Runner Implementation

**Status at freeze:** runner and operational supplement committed before U5 CAL/VER/H1 scoring. No U5 evaluation score or threshold was inspected during implementation.

## Frozen implementation

`scripts/run_d2a_r7uv_u5.py` replays the registered U1 scene manifest in batches of 32, checks scene IDs/SNR and H1-DEV continuous truth, and generates H0/H1 from the exact no-clutter common-noise pair. Full IQ is never written. The two students load only the U4 best checkpoints at update 9,600 and verify their committed SHA-256 digests. Torch deterministic algorithms are enabled, cuDNN benchmarking and TF32 are disabled, and autocast is off so CAL/VER/H1 replays use the same frozen inference math.

The runner scores B0/B1 with batch-vectorized R7-T arithmetic and the students with their native raw-score outputs. Before H0-CAL, it compares all B0/B1 maps and deterministic local-peak masks on the first registered U1 Train batch against the unchanged single-CPI R7-T functions; a mismatch stops execution. H0-CAL thresholds use exact `higher` order statistics. Calibration score scratch is about 8.4 GiB at peak and is removed after the threshold file is written; it contains scores, never IQ.

H0-VER streams per-CPI exceedance/candidate/random-cut counts and per-CUT totals into the inherited R7-T summary helper. It writes compact bootstrap-ready counts, including the valid physical CUT indices, rather than retaining score maps. H1-DEV writes per-scene selected-candidate and shared parameter-estimator records, summaries, paired-bootstrap comparisons for all six method pairs, and fixed deterministic representative score maps for the first manifest H1 scene at each SNR.

The command supports separate `calibrate`, `verify`, and `develop` stages. Thresholds and completed verification outputs are immutable; later stages require the already frozen H0-CAL thresholds. This allows continuation after a technical interruption without using H0-VER/H1-DEV to refit a threshold.

## Checks before formal data scoring

The runner imports and its CLI help/syntax and frozen master-config settings were checked using the existing AISAR Python 3.13.7 / Torch 2.8.0+cu128 environment. These checks did not generate or score any U5 CAL, VER, or H1-DEV data. The formal run begins with the CUDA-device guard and the registered-train R7-T parity gate.

## Timing boundary

Score timing includes baseline FFT/CFAR operations and student IQ transfer plus model frontend/forward work; postprocessing timing includes local-peak thresholding and H1 FFT parameter refinement. Shared simulation generation and disk I/O are excluded. These workload timings will be reported with the machine/device and will not be described as general speedups or complete-system latency.

## Pre-CAL startup correction

The first formal invocation stopped at the CUDA device-name guard. Source inspection found a duplicated earlier entrypoint in the assembled script, so Python called that partial copy before reaching the complete U5 implementation. The invocation exited before the R7-T parity gate and before any H0-CAL/VER or H1-DEV score generation. The duplicate block was removed; the runner now has one final entrypoint with the exact frozen `NVIDIA GeForce RTX 3050 Laptop GPU` guard. The CLI import/help check succeeds after this correction.

## Deterministic CUDA launch setting

The next invocation passed the device guard and the registered-train R7-T fidelity gate, then stopped on the first H0-CAL batch when the U-RawDense cuBLAS matrix multiply rejected deterministic-algorithm mode. PyTorch reported that CUDA 10.2+ requires `CUBLAS_WORKSPACE_CONFIG=:4096:8` (or `:16:8`) to be set before process start. The error occurred inside `score_all_methods` before any CAL batch scores were copied into the calibration memmaps; no H0-CAL thresholds, H0-VER results, or H1-DEV results were produced. The resumed CAL start recreated the scratch directory, so no partial scores were reused. The resume invocation set `CUBLAS_WORKSPACE_CONFIG=:4096:8` in the launch environment; the frozen protocol, thresholds, estimators, and data splits remained unchanged.


## Formal CUDA evaluation completion

The corrected U5 run completed all registered stages on AISAR CUDA:0: H0-CAL 98,304 CPI, H0-VER 98,304 CPI, and H1-DEV 6,144 CPI. The R7-T batched score/local-peak fidelity artifact passed with zero score differences and zero mask mismatches. CAL thresholds were frozen before VER; H1-DEV produced all six paired-bootstrap comparisons at each workpoint/SNR and the fixed representative score maps. The run used `CUBLAS_WORKSPACE_CONFIG=:4096:8`, recorded in `runtime.json`. Score and postprocessing timing are recorded separately; shared simulation generation is excluded.
