# U3 Engineering Gate Amendment: v1.3 to v1.4

**Timing:** Before any U3 overfit update; the first attempt stopped at replay consistency and performed no training.

**Evidence:** A fresh replay of the registered 32-scene Train batch exactly reproduced its stored range, wrapped Doppler, and velocity truth. Replaying only 16 scenes with the same seed changed range/Doppler truth even though the velocity substream matched. The D2-A generator draws several variable-length nuisance arrays from one target RNG, so its subsequent draws depend on requested batch count.

**Change:** U3 first replays the full registered 32-scene batch and verifies all 32 truth rows against U1; it then selects indices 0–15 for the fixed overfit sanity. U4 continues to use the registered generation batch size 32.

**Impact:** Preserves the original Train scene identities and their nuisance/truth. The selected 16 IDs, 200-update cap, 4-pair microbatch, 25% loss-reduction gate, target-margin criteria, models, U4 budget, and statistical decisions are unchanged. No model was trained or evaluation data inspected before the correction.

**Alternatives considered:** Replaying count=16 with the first batch seed (rejected because it silently changes random nuisance while keeping the same scene ID strings); replacing the U1 truth manifest (rejected because full-batch replay matches it exactly).

**Stop conditions:** Stop before U3 training if any of the 32 regenerated scene IDs, SNR labels, or continuous H1 truths differs from the committed U1 manifest. Do not change data seeds to bypass a mismatch.
