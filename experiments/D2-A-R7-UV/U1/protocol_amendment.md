# U1 Protocol Amendment: v1.0 to v1.1

**Timing:** Before any registered U1 scene was generated. The only earlier generator replay was a 32-scene implementation preflight on the first training seed; it produced no persisted IQ, labels, or model exposure.

**Evidence:** D2-A's paired generator uses independent `SeedSequence.spawn(3)` streams for background, noise, and target. The U1 protocol specified an independent velocity stream but omitted its child index, so an exact replay was not fully specified. It also did not state the tracked-file scan scope or per-split truth fields.

**Change:** Freeze target velocity as `default_rng(SeedSequence(batch_seed).spawn(4)[3])`; preserve the first three generator child streams. Scan every Git-tracked text file under `experiments/` at the base commit for prior seed values and exact D2-A scene IDs. Write continuous H1 truth for train/validation and full target nuisance metadata for H1 Development; do not disclose latent target truth in H0 CAL/VER manifests. Set the in-memory clutter scatterer count to one because the no-clutter pair discards that component and the generator's noise and target use separate child streams. Keep the E001 source config unchanged.

**Impact:** Makes the velocity draw and U1 identities exactly reproducible, and reduces work spent synthesizing a component absent from L1 outputs. It does not change samples, sample counts, splits, models, optimizer budget, thresholds, or scientific gates. No model or evaluation result was available to influence this amendment.

**Alternatives considered:** Keep the unspecified child index and infer it later (rejected because it prevents exact replay); synthesize full 32-scatterer clutter (rejected because every generated output drops it and the other RNG streams are independent).

**Stop conditions:** Abort before writing generated scene outputs if any historical seed or exact scene ID collides, a split allocation fails, or H0/H1 cannot be reconstructed exactly from common noise and target signal.
