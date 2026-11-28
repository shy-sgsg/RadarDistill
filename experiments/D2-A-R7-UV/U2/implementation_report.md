# U2 Dense Student and Truth-Only Implementation

**Protocol:** D2-A-R7-UV v1.2
**Status:** Implementation complete; U3 engineering gates remain.

## Models

- **U-RawDense:** receives real channels followed by imaginary channels, shape `[B,6,130,32]`; processes each range cell independently through a temporal kernel-3 stem, six one-convolution residual blocks with dilations `[1,2,4,8,16,32]`, a shared bias-free 130×130 time projection, and a 1×1 score head. It returns raw logits `[B,130,32]` and does not average over slow time or convolve across range.
- **U-FFTDense:** receives complex `[B,3,130,32]` IQ. Its fixed front end uses native unnormalized slow-time FFT, `fftshift`, noncoherent sum of channel powers, and `log1p`. A width-32 two-block CNN uses periodic Doppler padding and zero range padding. It returns raw logits `[B,130,32]`.
- **Trainable parameters:** U-RawDense 36,165; U-FFTDense 37,345. Difference is 3.2% of the larger model. Full inference/throughput cost will be measured with the registered hardware during U4.

## Data and loss

`generate_u1_pair_batch` replays one registered seed/SNR batch with the frozen velocity child. It returns paired H0/H1 IQ and continuous H1 range, wrapped Doppler, and velocity; it verifies H0 equals shared noise and H1 equals that noise plus target. IQ stays in memory only. The model input functions receive IQ/features only; truth indices are passed separately to the loss.

`truth_only_dense_loss` computes per-CPI H0 background, H1 single-target positive, and H1 non-target background BCEWithLogits terms with weights 0.5/0.25/0.25. Target labels are supplied as nearest native CUT indices. No teacher outputs, SNR labels, or target metadata enter either model.

## Verification to date

The U1/U2 targeted test set passed: 14 tests, including output shapes at batch sizes 1 and 3, exact parameter counts, fixed FFT feature parity and common-phase invariance, truth-only loss values and gradient directions, deterministic paired batch replay, split audit, and protocol version pinning.

These are engineering checks only. No student was trained, no U3 overfit gate has run, and no detection or estimation performance result exists.
