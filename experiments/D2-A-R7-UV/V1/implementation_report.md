# D2-A-R7-U/V V1 Freeze Report

**Date:** 2026-11-28
**Protocol:** V1.0, selected branch V-A
**Base:** `6f85e17b7f8a4e8472bfc0d84aac534d14f8c8b4`
**At V1 freeze:** No V2/V3 IQ, feature maps, scores, thresholds or checkpoints had been generated.

## Research alignment

V1 operationalizes the U6/V0 V-A question: whether the frozen U-FFTDense L1 detection gain transfers to independent stationary-clutter L2/L3 scenes, and whether a matched truth-only dense readout changes task behavior on the audited DPCA feature map. This supports the charter questions on physical representations, detection/parameter separation and retained physical processing. It does not change the research charter or any U-stage protocol.

The route uses one FFT feature-map control and one DPCA feature-map candidate. B0/B1 remain R7-T references; B3 is a newly calibrated and verified V-stage detector. V2 is a matched pilot; V3 uses independent identities and is the only registered migration decision. Alternative V branches were not opened because the frozen V0 decision selected V-A.

## Frozen protocol and identity evidence

- `config.yaml` and `protocol.md` are V1.0 and frozen before V data generation. The source E001 configuration SHA-256 is `b97f2b1125ed15ff8ee782d8fa1ee4228529411ed300beabadffff9fcb3aa9ce`.
- The identity manifest expands 251,272 planned scene IDs and 7,853 generator batch seeds. Its scan covers 740 tracked text artifacts (519,906,008 bytes), including 95,049 recorded seed values and 1,821,568 scene IDs at the frozen base commit.
- The audit found zero historical seed collisions, zero historical scene-ID collisions and zero overlap across V2/V3 splits. V2/V3 reserved seed intervals contained no historical seed. The builder did not call the generator.
- `implementation_manifest.json` records file hashes for the protocol, config, identity artifacts, identity builder, V feature/readout, V2/V3 runners and their direct project-code dependencies. Runtime entry points reject a failed identity audit or a changed frozen file.
- Checkpoint selection is explicit: only every-800-update checkpoints are eligible; intervening 400-update validation values are monitoring observations. Ties select the earlier checkpoint.

## Implementation and engineering evidence

- V-FFT-Dense and V-DPCA-Dense use the same width-32 two-block readout, 37,345 trainable parameters, matching state-dict layout and seed-reset initialization. The feature input is `[B,1,130,32]`; output is `[B,130,32]`.
- V-FFT uses the fixed `log1p(sum-channel native FFT power)` map. V-DPCA uses `log1p(native FFT power of the audited channel-0/1 DPCA difference)`. V2 preparation checks paired H0/H1 identity, scene IDs, SNR, scenario velocity and R7-T/B3 frontend parity before caching each feature batch.
- V2 training is fixed at 51,200 paired train scenes, 5,000 paired validation scenes, exactly two learners, 12,800 FP32 AdamW updates per learner and effective batch 64. Only four float32 feature maps per paired scene and nearest-CUT target labels may enter the task-owned `/tmp` cache; the cache is checked against its file inventory and removed only after both checkpoint/log bundles pass verification.
- V2/V3 evaluation uses independent H0-CAL/H0-VER/H1-DEV identities, six registered methods, CAL-only thresholds, strict exceedance, inherited valid CUT/local-peak rules and the common R7-T continuous parameter estimator. The evaluator records per-stratum H0 statistics and paired H1 bootstrap intervals. V3 contains the frozen UFFT migration and protection gates.
- Engineering checks completed before freeze: Python compilation; AISAR imports; source physics/fingerprint consistency; V readout parameter/shape/init parity; synthetic H0 event aggregation; paired H1 bootstrap summaries; and a synthetic pass through each V3 migration-gate branch. These are implementation checks, not V detector performance evidence.

## Entry gate, interpretation and stop conditions

The source/protocol/implementation and identity freeze is complete. The required no-data AISAR CUDA/model preflight passed on NVIDIA GeForce RTX 3050 Laptop GPU `cuda:0`, PyTorch `2.8.0+cu128`/CUDA 12.8, with `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Two zero-input forwards produced `[2,130,32]`; the V-FFT output matched U-FFTDense under their matched initialization. Peak allocated/reserved memory was 5,863,936/23,068,672 bytes. The generator was not invoked and no IQ was generated. Full evidence is in `cuda_preflight.json`.

The first preflight invocation exposed a bookkeeping error after the device forwards: it accessed the parameter count after deleting the model. Its full traceback is preserved in `cuda_preflight_failure.json`. No data or score had been generated. The runner was corrected, its implementation hash was refreshed before data generation, and the rerun passed.

V2 can characterize the matched pilot but cannot revise either model, threshold, loss or architecture. V3 tests migration once. Failure of identity replay, common pairing, R7-T/B3 parity, checkpoint identity, counts or CUDA requirements stops formal scoring and preserves failure evidence. Failure of the V3 migration/candidate evidence ends the authorized V-A route without threshold changes, extra models, seeds or training extensions.

V1 provides no learned-detection result and supports no claim about clutter performance, threshold qualification, parameter accuracy, KD or model superiority. The next decision depends on actual V2/V3 outputs.


## Post-freeze technical correction (2026-11-28)

The first V2 training attempt failed before backpropagation or an optimizer update. The cache writer had assigned the `(target_range_index, target_doppler_index)` return values in reverse order, which put Doppler indices in the 32-cell range dimension. The traceback and original attempt files are preserved in `V2/failed_attempt_01/`.

The V2 runner now unpacks the indices in the validated U3/U4 order and checks train/validation index bounds before training. The already generated paired feature cache was corrected by swapping only the two target-index arrays; original bytes were preserved in the task-owned cache backup during the retry and recorded with before/after hashes in `V2/failed_attempt_01/cache_label_order_correction.json`. After both checkpoint/history bundles passed verification, the full cache and its backup were removed under the registered cleanup rule. No generator was invoked for the correction, and the V1 protocol, config, identities, samples, features and registered budget are unchanged. The updated source hash and amendment record are in `implementation_manifest.json` and `implementation_amendment_01.json`.
