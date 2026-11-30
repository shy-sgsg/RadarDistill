# E001 analysis — synthetic non-radar fallback

## Scope and protocol adherence

The preferred UCI hydraulic archive remains **NOT_RUN**. The UCI page describes the task and license, but the archive could not be downloaded in this environment; the exact attempts and blockers are in `source_manifest.json`. All fitted and held-out results below come from the fixed synthetic generator in `benchmark.py`. They do not establish performance on measured industrial data, GMTI, or an operational system.

The synthetic set contains 2,400 cycles from 120 independent run groups, four noisy physical sensor channels, and 16 fixed summaries. Whole run groups were split 84/18/18 (1,680/360/360 cycles). The training program used only the train/validation archive. Checkpoints were chosen by validation macro-F1, then validation NLL, before the final evaluation script opened the sealed test archive once. The final evaluation scored 13 fitted checkpoints on 360 test cycles in 18 groups and used 1,000 run-group bootstrap resamples. No test metric was used to select or change a model.

## Final test results

Primary MLP entries below are means ± standard deviation across three fixed random seeds, not confidence intervals. The logistic reference was fit once. Per-fit 95% group-bootstrap intervals and class-wise metrics are in `results.csv` and `metrics.json`.

| Method | Parameters | Macro-F1 | Accuracy | NLL | Multiclass Brier | Top-label ECE-10 |
|---|---:|---:|---:|---:|---:|---:|
| Multinomial logistic, C=1 | 51 | 0.2214 | 0.4972 | 1.0467 | 0.6277 | 0.0063 |
| Small MLP, full train set | 323 | 0.6495 ± 0.0205 | 0.6769 ± 0.0131 | 0.6746 ± 0.0256 | 0.4203 ± 0.0176 | 0.0358 ± 0.0186 |
| Medium MLP, full train set | 3,267 | 0.6767 ± 0.0138 | 0.6880 ± 0.0137 | 0.7326 ± 0.0329 | 0.4438 ± 0.0135 | 0.0972 ± 0.0365 |

The logistic test confusion matrix assigns every example to the single-component-fault class, yielding zero recall on the stable and compound classes. Its low ECE alone is not evidence of useful probabilities: NLL and Brier score are much worse than the MLP results, and two class recalls are zero. The fixed linear model is inadequate for this generator’s nonlinear class rule; this does not rule out other statistical references or feature maps.

The full-data MLP point estimates are higher than logistic across macro-F1, accuracy, NLL, and Brier. The Small MLP has better mean NLL, Brier, and ECE than the Medium MLP, while Medium has a modestly higher mean macro-F1. Seed-specific group-bootstrap intervals overlap, the evaluation has only 18 independent test groups, and no paired model-difference interval was preregistered. Therefore the result does not establish a statistically resolved Small-versus-Medium advantage.

## Sample-size and learning diagnostics

The Medium MLP’s mean test macro-F1 rose monotonically across the frozen training-group conditions: **0.5012 ± 0.0103** at 25%, **0.6036 ± 0.0221** at 50%, and **0.6767 ± 0.0138** at 100%. The same ordering occurred for each of the three seeds. NLL also fell from **1.1210 ± 0.3102** to **0.8425 ± 0.0534** and **0.7326 ± 0.0329**. This is evidence of a sample-size effect for this synthetic task, not an estimate for public industrial data.

At the selected full-data checkpoints, the Small MLP averaged 0.7263 training versus 0.6318 validation macro-F1; the Medium MLP averaged 0.8632 versus 0.6489. The corresponding mean NLL was 0.5998 versus 0.7262 for Small and 0.3653 versus 0.8381 for Medium. Thus Medium fits the training observations more closely but has a larger probability-loss gap; the training curves show its validation NLL bottoms early and then rises. The fixed checkpoint rule prioritizes macro-F1, so its selected checkpoints do not minimize NLL.

All three full-data Small runs reached the 120-epoch cap; selected epochs were 120, 119, and 110. Validation NLL continued to improve near the cap in all three, and macro-F1 reached its best at or near the cap. This prevents a claim that the Small model reached a capacity ceiling. Medium runs stopped after 60, 80, and 85 epochs under the 20-epoch patience rule; its macro-F1 plateau and rising validation NLL indicate overfitting in probability quality under this fixed schedule. At 25% of training groups, Medium shows a large train/validation gap and high seed variation in NLL and ECE. More data reduced that gap, although it did not remove it.

The parameter-count comparison (51, 323, 3,267) shows a large improvement from the fixed logistic reference to either MLP, then only a modest validation macro-F1 change from Small to Medium. Because architecture, nonlinear decision form, regularization, and optimizer differ, this is not a pure capacity intervention. The Small runs also hit the epoch cap. No general architecture or capacity limit is established.

## Interpretation relative to Phase A

This controlled task provides a narrow example where a fixed linear baseline underfits a known nonlinear target, a truth-supervised MLP improves with more training groups, and capacity/optimization and calibration outcomes do not move together. It supports further bounded diagnosis of representation, sample size, and training sufficiency (NQ1/NQ2) in a real or better-grounded task. It does not test physical-model structure, teacher quality, knowledge transfer, distribution shift, or GMTI performance. Residual MLP errors cannot be assigned uniquely to observation noise, representation, optimization, or target construction from this one generator.

## Resources and reproducibility

The 13 fits ran on CPU in 14.37 seconds with a process peak RSS of 201,564,160 bytes (192.2 MiB). Test scoring and bootstrap computation took 32.61 seconds and reached a 217.4 MiB process peak before figure rendering; the post-run end-to-end duration was 33.68 seconds. Figure-rendering memory was not separately measured. Environment versions and per-fit epochs, optimizer updates, examples seen, parameter counts, validation checkpoints, runtime, and memory are in `metrics.json`; per-epoch train/validation curves are in `learning_curves.csv`. Logistic L-BFGS iterations are not treated as compute-equivalent to MLP optimizer updates. Figures are empirical summaries of this run and are labeled as such in the captions below.

- `figures/training_validation_curves.png`: per-epoch train/validation loss and validation macro-F1, mean ± seed SD.
- `figures/capacity_and_sample_size.png`: validation-only parameter-count and training-group diagnostics.
- `figures/test_macro_f1.png`: per-fit single-test macro-F1 with run-group bootstrap intervals.

## Limitations

The target is generated directly from two latent stress thresholds and the sensor channels are generated from those stresses, operating-load nuisance, run offsets, waveforms, and noise. This verifies a controlled implementation and shows bounded learning behavior, but it is not an independent empirical validation dataset. The UCI public-data result remains `NOT_RUN`; measured sensor fidelity, external generalization, and cross-domain transfer are `NOT_VERIFIED`.
