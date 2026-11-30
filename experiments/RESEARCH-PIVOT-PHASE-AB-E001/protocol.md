# E001 frozen Phase B protocol

**Status:** Frozen before any model fit. Public-data outcome: **NOT_RUN**. The executed fallback is synthetic and non-radar.

## Data and task

The preferred public candidate is UCI's *Condition monitoring of hydraulic systems* (DOI `10.24432/C5CW21`, CC BY 4.0). UCI's official page describes 2,205 60-second cycles and sensor matrices. The 73.1 MB archive could not be obtained in this environment: the browser retrieval endpoint rejects it above 4,194,305 bytes, and local `curl` cannot connect to the configured proxy at `127.0.0.1:7897`. No public-data model run was made. The source URL, page-displayed files, sizes, and blockers are recorded in `source_manifest.json`.

The fallback is a deterministic simulation of 2,400 cycles from 120 independent runs, each with 20 cycles and four physical sensor channels sampled at 1 Hz for 60 seconds: pressure, bearing temperature, flow, and vibration. Each run has a shared small calibration offset. Per-cycle latent component stresses `u` and `v` have standard-normal innovations plus that run offset. The target is generated before sensor noise: class 0 means neither `|u|` nor `|v|` exceeds 0.75; class 1 means exactly one exceeds it; class 2 means both exceed it. Channel readings combine the latent stresses, an independent operating-load nuisance, a fixed within-cycle waveform, and measurement noise. This is a controlled nonlinear benchmark, not observed machinery data. There is no separate steady-state flag; class 0 is not evidence of physical stabilization.

The only predictors are 16 fixed summaries from the four measured channels: per-channel mean, sample standard deviation, least-squares slope over the cycle, and peak-to-peak range. The latent stresses, run ID, cycle index, target-derived fields, and virtual sensors are excluded. The same features and train-fitted scaling are used for every model.

## Split and isolation

A single deterministic seed (`20261201`) permutes the 120 whole run groups into 84 training, 18 validation, and 18 test groups (1,680 / 360 / 360 cycles). No run group crosses a split. Label counts were inspected before fitting only to confirm all three classes are represented. Per-sample split IDs are in `split_assignments.csv`. Training/validation arrays and the sealed test archive are separate files under `/tmp/RadarDistill-phase-b/E001/runtime`; the training script will not open the test archive. The test set is opened once by the final analysis script after checkpoint selection is complete.

## Methods and budgets

- Statistical reference: multinomial `LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, tol=1e-5)`.
- Truth-supervised Small MLP: hidden widths `(16,)`.
- Truth-supervised Medium MLP: hidden widths `(64, 32)`.
- Both MLPs use ReLU, Adam, `alpha=1e-4`, learning rate `1e-3`, batch size 64, and seeds 11, 29, and 47. Each trains for at most 120 epochs, evaluates validation each epoch, and stops after 20 epochs without a new best checkpoint. Small and Medium use the same full training set, seed list, optimizer, batch size, and stopping rule.
- The Medium MLP also runs at nested 25%, 50%, and 100% training-run-group fractions for each seed. The 100% condition is the primary Medium run; each seed's subset order is fixed by `default_rng(81000 + seed)` over the training groups. Scaling is fit on that subset only.
- Checkpoint order: best validation macro-F1; ties use lower validation NLL; remaining ties use the earliest epoch. No architecture or hyperparameter search is performed.

The stated parameter counts include biases: Logistic 51, Small MLP 323, Medium MLP 3,267. Optimizer steps, examples seen, completed epochs, learning curves, wall time, and peak process memory are recorded per fit. Logistic and MLP optimizer iteration counts differ by method; the report will not describe them as equal compute.

## Outcomes and analysis

Primary endpoint: macro-F1. Secondary outcomes: accuracy, class recall and confusion matrix, NLL, multiclass Brier score, and top-label ECE using 10 equal-width confidence bins. Learning curves record train loss, train macro-F1, validation NLL, validation macro-F1, and validation accuracy each epoch. The Medium sample-size curve supports a bounded sample-efficiency diagnosis. Test uncertainty uses 1,000 percentile bootstrap draws over the 18 held-out run groups (seed 9701), keeping all cycles in a sampled group together.

## Stops and resource limits

Use CPU only, one process, one BLAS thread, no new dependencies, at most 1,800 seconds wall time and 1 GiB process RAM. Stop the benchmark if a split lacks a class, labels/features are non-finite, or an implementation failure prevents a frozen model from running. Do not alter data, features, split, models, budgets, checkpoint rule, or metrics after fitting starts. Do not use test predictions or metrics for selection. Any conclusion is limited to the stated synthetic generator; public hydraulic evidence remains NOT_RUN.
