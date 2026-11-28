# U1 Data Generation and Split Audit

**Experiment:** D2-A-R7-UV, protocol v1.1
**Status:** U1 manifest and truth metadata generated; full IQ was not persisted

## Identity audit

- Historical tracked text files scanned under `experiments/`: 692 (445,854,061 bytes).
- Unique historical seed values scanned: 86,679.
- Unique historical D2-A scene IDs scanned: 1,562,616.
- New unique scene IDs: 258,952; duplicate IDs and seed reuse across splits: 0.
- Historical seed and exact scene-ID collisions: 0.
- Scan sources are listed in `scene_manifest.json`; the source artifacts remain unchanged.

## Split counts

| Split | CPI/base scenes | SNR counts (-10/0/10 dB) | Role |
|---|---:|---:|---|
| h0_calibration | 98,304 | 32,768 / 32,768 / 32,768 | H0 threshold calibration only |
| h0_verification | 98,304 | 32,768 / 32,768 / 32,768 | independent H0 verification only |
| h1_development | 6,144 | 2,048 / 2,048 / 2,048 | H1 method comparison and nuisance characterization |
| train | 51,200 | 17,067 / 17,067 / 17,066 | paired H0/H1 truth-only training |
| validation | 5,000 | 1,667 / 1,667 / 1,666 | paired H0/H1 truth-only selection |

## Generation and truth handling

Train, validation, and H1 Development were replayed with the registered D2-A generator, the fixed `SeedSequence(batch_seed).spawn(4)[3]` velocity stream, and the in-memory one-scatterer setting for discarded clutter. Each batch passed exact common-noise reconstruction and scene-ID/SNR checks. Their IQ arrays were discarded after extracting metadata. H0 Calibration and Verification identities are frozen in the manifest; their IQ is generated on demand for U5 and no target truth is present in those records.

Train/validation store continuous H1 range, wrapped Doppler, and radial velocity for paired truth labels. H1 Development additionally stores azimuth, amplitude, initial phase, and noise power. Circular mean/std are used for wrapped Doppler and phase; a linear median is omitted for those circular variables.

## Scope and interpretation

The three SNR allocations are exact and independent by split. Development nuisance and truth distributions are empirical over the generated H1 Development scenes; train/validation truth summaries describe the registered training draws. H0 CAL/VER rows report registered counts only because their latent target amplitude is not exposed in those manifests. This artifact is a data/identity audit, not a model-performance result.

Distribution rows with generated truth metadata: 39.

`iq_persisted` is false. No model was trained and no threshold or blind evaluation was performed in U1.
