# U4 Protocol Amendment: v1.4 to v1.5

**Timing:** Before any formal U4 training or inspection of U4 validation curves.

**Issue:** The frozen protocol specified cosine learning-rate endpoints, an initial 12,800-update budget, and a possible extension to 25,600, but did not state the scheduler horizon. A cosine ending at 12,800 and one ending at 25,600 produce different learning rates at the extension decision and cannot be selected after seeing the curve.

**Change:** Fix the cosine horizon at the maximum 25,600 updates from initialization. If the registered rule does not extend training, stop after update 12,800 and report its actual learning rate (approximately 5.05e-4 under the endpoint convention). If extension triggers, both models continue on the same schedule through update 25,600; do not reset or reparameterize the scheduler.

**Impact:** The initial/maximum update budgets, extension windows and >1% trigger, model order, data order, validation, checkpoint, loss, and evaluation rules are unchanged. This makes the schedule reproducible for both outcomes.

**Alternatives considered:** Cosine to 1e-5 by update 12,800 followed by a floor-rate extension; or restart a second cosine only after observing the extension decision. The first was rejected because it creates a flat-rate tail after update 12,800 instead of continuing the frozen cosine; the second chooses the schedule after seeing validation evidence.

**Stop conditions:** This amendment is frozen before U4. Any runner that changes the horizon, restarts the schedule, or uses H0-VER/H1-D to decide extension must stop before formal training.
