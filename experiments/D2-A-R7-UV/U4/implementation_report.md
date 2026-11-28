# U4 CUDA Runner Implementation

**Protocol:** v1.6. **Formal training status at report time:** not started.

## Frozen path

`scripts/run_d2a_r7uv_u4.py` trains both registered models sequentially on CUDA:0. It fails closed unless PyTorch CUDA and `nvidia-smi` identify an RTX 3050 Laptop GPU. The validated preflight is in [`preflight.json`](preflight.json); at that check, driver 580.178.04, Torch 2.8.0+cu128, 4,096 MiB device memory, Torch CUDA reported 2,290 MiB free, while `nvidia-smi` reported 1,482/4,096 MiB used and 15% utilization at the later preflight. Both raw readings are preserved in [`preflight.json`](preflight.json). No other GPU process was stopped.

The runner replays only full registered Train batches of 32 pairs, verifies each batch's continuous range/Doppler/velocity truth against U1, and uses the same per-traversal batch permutations for both models. It keeps IQ in memory only. The fixed 32-pair update is accumulated through microbatches 32, then 16/8/4 only if CUDA OOM occurs; gradient clipping is applied once after accumulation. FP32 AdamW, the frozen maximum-budget cosine schedule, 400-update validation, 800-update recoverable checkpoints, initial/best/last checkpoints, and the U1 validation-only extension decision are implemented. `--resume` restores the latest recoverable state; it does not inspect H0 Verification or H1 Development.

## Engineering checks

The focused runner contract suite completed with **7 passed**. It checks the 25,600-update cosine horizon, seeded full traversals, the strict >1% synchronized extension rule, rejection at the exact 1% boundary, CUDA-only/device-name guards, and rejection of replayed truth that differs from the U1 manifest. The preflight also passed on the required device.

No formal training update, U4 validation curve, U4 checkpoint, H0 threshold calibration, or H1 evaluation was produced when this report was written. Run `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python scripts/run_d2a_r7uv_u4.py --run` to start; use `--run --resume` only to continue a saved run.
