# U4 Protocol Amendment: v1.5 to v1.6

**Timing:** Before formal U4 training and before inspecting U4 validation curves.

**Issue:** The frozen config distinguishes `torch_seed: 2026112801` and `order_seed: 2026112802`, while the v1.5 protocol prose called these a single shared initialization/order seed. The user goal requires one matched fixed-seed pilot and identical training identities/order across both models.

**Change:** Preserve the already frozen config values. Reset Torch initialization to 2026112801 independently for each model. Generate training update order with NumPy `default_rng(2026112802)`, creating a new permutation of all 1,600 registered 32-pair manifest batches for each complete 1,600-update traversal and continuing the same RNG stream between traversals. Both models use the same resulting update-index sequence. Scene seeds, within-batch order, truth, and SNR assignments remain those in the U1 manifest.

**Impact:** No seed is reselected; the two existing fixed RNG roots remain unchanged. This clarifies that there is one matched training run with separate frozen initialization and order streams. Update budgets, schedule, data, loss, checkpoints, extension trigger, and evaluation remain unchanged.

**Alternatives considered:** Change the batch order seed to 2026112801 to match the initialization seed (rejected because it changes the frozen config). Repeat one fixed permutation every traversal (rejected because the existing runner/config contract uses the fixed order seed to create traversals; the seed itself does not specify a repeated permutation).

**Stop conditions:** Stop before training if the two models produce different update-index sequences, if any replayed batch differs from U1 scene/SNR/truth metadata, or if the code changes either frozen seed.
