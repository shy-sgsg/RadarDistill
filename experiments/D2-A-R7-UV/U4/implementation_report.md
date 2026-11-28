# U4 CUDA Runner and Formal Training Report

**Protocol:** v1.6. **Status:** formal training complete.

## Runner and engineering gate

`scripts/run_d2a_r7uv_u4.py` trains both registered models sequentially on CUDA:0 and fails closed unless PyTorch CUDA and `nvidia-smi` identify the required RTX 3050 Laptop GPU. The second in-process preflight passed; startup readings and driver/Torch identity are in [`preflight.json`](preflight.json) and [`environment.json`](environment.json). No other GPU process was stopped or modified.

The runner replays only full registered Train batches of 32 pairs, verifies continuous range/Doppler/velocity truth against U1, and gives both models the same per-traversal batch permutations. IQ remains in memory only. FP32 AdamW, frozen cosine horizon, validation/checkpoint cadence, initial/best/last recoverable states, and validation-only extension logic were used as registered. Focused runner contracts completed with 7 passed before formal training.

## Formal outcome

Both models completed 12,800 CUDA updates, 409,600 paired-scene exposures, and eight fixed training-set traversals. The required RTX 3050 Laptop `cuda:0` was used; microbatch stayed 32 and no OOM fallback occurred. Each best validation checkpoint was at update 9,600. The frozen extension rule returned `extend_both=false`; relative validation-median improvement from the previous to recent window was −3.054% for RawDense and −0.477% for FFTDense.

RawDense best/final validation loss was `0.1498530/0.1648566` in 2,470.36 s; FFTDense was `0.0155515/0.0284327` in 3,031.11 s. Both stopped with learning rate `0.000505030374`. The observed maximum CUDA allocated values at validation log points were 578,937,856 B and 457,054,208 B, respectively.

See [`analysis.md`](analysis.md), [`training_summary.json`](training_summary.json), [`extension_decision.json`](extension_decision.json), per-model histories, and [`checkpoint_manifest.json`](checkpoint_manifest.json) for the complete evidence. No H0-VER/H1-DEV information influenced training length or checkpoint selection.
