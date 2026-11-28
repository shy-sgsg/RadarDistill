# U2 Protocol Amendment: v1.1 to v1.2

**Timing:** After U1 metadata generation and before any model training.

**Evidence:** The authorized objective fixed the two learner families but left the Raw-IQ channel order, temporal axis/conv count, and exact FFT CNN layer structure as implementation choices. Protocol v1.1 also stated 127-pulse receptive field without accounting for the kernel-3 input stem. R7-T's checked implementation uses native-length unnormalized FFT power, noncoherent channel power sum, and no amplitude normalization.

**Change:** Freeze Raw-IQ order as real channels then imaginary channels; apply the 1×3 stem on slow time independently per range; use six one-convolution residual blocks with the registered dilations and same zero padding; share one bias-free 130×130 time projection across channels/ranges; set the true receptive field to 129 pulses. Freeze FFT input/DFT/shift/power/log1p exactly to R7-T B1 and a two-block, two-convolution-per-block CNN with circular Doppler and zero range padding. This yields expected trainable parameter counts 36,165 and 37,345. Freeze nearest-cell truth mapping and per-CPI three-term BCE averaging over all 4,160 student CUTs.

**Impact:** Resolves code-level ambiguities and matches candidate parameter counts within 3.2%. It does not change the two authorized candidates, physical data, sample counts, optimizer schedule, threshold protocol, endpoints, or decision rules. No model training or U/H1 evaluation result was available to inform the amendment.

**Alternatives considered:** A standard two-convolution TCN block would substantially increase RawDense parameters after the learned time projection; feature-specific time projections would add hundreds of thousands of parameters and weaken the intended matched pilot. The shared projection and one temporal convolution per dilation keep the registered temporal map and parameter budget aligned with FFTDense.

**Stop conditions:** Before U4, both models must instantiate at the registered shapes with finite outputs/gradients, the fixed FFT must match R7-T's native score definition, and the paired data/loss path must pass U3. Do not change the frozen model or label definitions in response to U/H1 results.
