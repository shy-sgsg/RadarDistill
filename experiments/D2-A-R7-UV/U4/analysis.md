# U4 Analysis: Formal CUDA Training

**Status:** COMPLETE under master protocol v1.6. Both registered truth-only models finished the frozen initial budget on AISAR RTX 3050 Laptop `cuda:0`; no U5 calibration, verification, or H1 Development score was used to choose training length or checkpoint.

## Registered execution

The two models ran sequentially in FP32 with AdamW, effective batch 64 CPI (32 paired H0/H1 scenes per update), the shared v1.6 full-traversal order, and the 25,600-update cosine horizon. Each model completed 12,800 updates, eight full traversals of the 51,200 paired training scenes, and 409,600 paired-scene exposures. The realized learning rate at the frozen stop was `0.000505030374`. Microbatch remained 32 paired scenes for the full run; no OOM fallback was used. IQ was not persisted.

| Model | Parameters | Best update | Best validation loss | Final validation loss | Wall time | Observed peak allocated CUDA memory |
|---|---:|---:|---:|---:|---:|---:|
| U-RawDense | 36,165 | 9,600 | 0.1498530 | 0.1648566 | 2,470.36 s | 578,937,856 B |
| U-FFTDense | 37,345 | 9,600 | 0.0155515 | 0.0284327 | 3,031.11 s | 457,054,208 B |

The peak memory value is the largest `cuda_peak_allocated_bytes` observed at the registered 400-update validation/log points; it is not total device occupancy. Environment and initial resource readings are in [`environment.json`](environment.json); full per-update-group curves are retained in each model directory.

## Extension decision and interpretation

The frozen comparison uses validation-loss medians at updates 9,200–10,800 versus 11,200–12,800. RawDense relative median improvement was `−3.054%`; FFTDense was `−0.477%`. Neither exceeded the strict `>1%` extension trigger, so both stopped at 12,800. The best checkpoint for each was update 9,600; both final validation losses were higher. This is evidence about this fixed single-seed training run and its truth-only validation loss. It is not a generalization or detection result, and it does not establish a model-capacity limit or broad convergence claim.

The best checkpoints are frozen for U5. `checkpoint_manifest.json` records hashes for initial, best, and last-recoverable states; the `.pt` files include optimizer state in `last.pt` and are retained with the run. U5 must use each model's update-9,600 best checkpoint, with thresholds fitted only from H0-CAL.

## Gate and next stage

The U4 engineering gate is complete: required CUDA device passed the runner check, both models completed the authorized budget, scheduled checkpoints and validation history were written, truth-only extension logic returned `extend_both=false`, and no CPU fallback or device-process intervention occurred. U4 provides no evidence that either student beats B0/B1. Continue to the frozen independent U5 evaluation and do not revise the models from H0-VER or H1-DEV.
