# U6 综合能力分析与 V0 选择依据

**实验：** D2-A-R7-UV，协议 v1.6
**分析范围：** U5 冻结的 L1 无杂波复 AWGN 数据；本文件仅总结既有 U5 产物，不重新评分、不改阈值。
**证据提交：** U5 结果提交 ac82c3b；U6 由 scripts/build_d2a_r7uv_u6.py 从 U5 产物构建。
**数据规模：** H0-CAL 98,304 CPI，H0-VER 98,304 CPI，H1-DEV 6,144 CPI（每个 SNR 2,048 CPI）；SNR 为 −10、0、+10 dB。H0-CAL 与 H0-VER 各 SNR 32,768 CPI。
**方法：** B0、B1、U-RawDense、U-FFTDense。每种方法只使用自己的 H0-CAL 阈值；H0-VER 与 H1-DEV 不参与阈值拟合。各方法共享连续参数精估计器。U 模型均为单训练 seed 的 truth-only checkpoint，best validation checkpoint 为 update 9,600。

## 1. 实验与统计口径

U5 沿用 R7-T 的 130×32 原生物理 RD CUT 网格。B0 是多通道 FFT 功率检测；B1 是 FFT 加 CA-CFAR；U-RawDense 直接接收三通道复 IQ 的实虚分量；U-FFTDense 使用固定的慢时间 FFT、非相干通道功率和 log1p，再由小型二维 CNN 输出 Dense CUT 分数。U-FFTDense 和 B1 共用同类固定 FFT 功率物理信息，但学习读出与局部 CFAR 判决不同。模型 logits 是检测分数，不是校准概率。

U4 两模型各训练 12,800 updates、有效 batch 64、8 次固定训练集遍历，均未触发延长规则。可训练参数量为 U-RawDense 36,165、U-FFTDense 37,345。训练只用仿真物理真值，没有教师响应或蒸馏。

冻结主要比较是在 pooled CPI-Pfa 0.01 工作点、−10 dB 的正确关联检测概率。各方法阈值从各自的 H0-CAL 独立拟合；H0-VER 的 pooled CPI-Pfa 使用三分层保守 exact mixture interval，并同时报告 CPI cluster bootstrap。H1 配对区间以相同 scene ID 为单位 bootstrap 2,000 次。连续参数的 all-H1 误差是未阈值化全图最高分位置诊断，包含最终阈值输出为 null 的场景；detected-H1 误差只对阈值选中目标候选的子集计算。Joint 将 null 输出计为失败。

## 2. 主要结果与晋级门

### 2.1 pooled CPI-Pfa 0.01 工作点（−10 dB）

| 方法 | H0-VER pooled CPI-Pfa（exact 95% 区间） | 正确关联 Pd（exact 95% 区间） | Joint（exact 95% 区间） | Range RMSE all-H1 / detected（cells） | Doppler RMSE all-H1 / detected（Hz） |
|---|---:|---:|---:|---:|---:|
| B0 | 0.00934 [0.00863, 0.01019] | 0.16992 [0.15389, 0.18690] | 0.16992 [0.15389, 0.18690] | 4.702 / 2.484 | 149.910 / 83.045 |
| B1 | 0.00936 [0.00813, 0.01071] | 0.60156 [0.57998, 0.62285] | 0.60156 [0.57998, 0.62285] | 4.428 / 1.003 | 161.731 / 31.196 |
| U-RawDense | 0.01049 [0.00967, 0.01144] | 0.01709 [0.01193, 0.02369] | 0.11328 [0.09987, 0.12781] | 8.921 / 4.661 | 285.940 / 162.171 |
| U-FFTDense | 0.00955 [0.00866, 0.01058] | 0.71533 [0.69525, 0.73480] | 0.71387 [0.69375, 0.73337] | 3.502 / 1.144 | 135.026 / 41.386 |

The registered primary contrast U-FFTDense minus B1 is +0.11377 correct-associated Pd (paired 95% CI [+0.09862, +0.12891]), above the +0.02 point gate with a positive lower bound. The paired Joint difference is +0.11230 ([+0.09717, +0.12793]). The pooled U-FFTDense CPI-Pfa exact mixture interval is [0.008657, 0.010579], which contains nominal 0.01; its CPI-cluster bootstrap interval is [0.008972, 0.010162]. This passes the frozen pooled H0 qualification.

The same pooled threshold does not yield equal SNR-conditional false-alarm rates. U-FFTDense H0 CPI-Pfa is 0.02609 at −10 dB (exact 95% CI [0.02439, 0.02788]), 0.00256 at 0 dB ([0.00205, 0.00317]) and 0 observed at +10 dB (upper bound 0.000113). B1 is 0.00867, 0.00922 and 0.01019, respectively. Therefore, the primary gain is a gain at the registered pooled operating point; it is not evidence that U-FFTDense preserves conditional Pfa at each SNR. The elevated −10 dB U-FFTDense Pfa may contribute to the observed detection difference and remains a material robustness issue for V-A.

The all-H1 parameter RMSE ratio for U-FFTDense versus B1 is 0.79093 for range (paired 95% CI [0.71786, 0.86393]) and 0.83488 for wrapped Doppler ([0.77078, 0.90118]); both upper limits are below the registered 1.10 guard. These ratios use the frozen all-H1 unthresholded top-score diagnostic. The detected-H1 subset at −10 dB has higher U-FFTDense error than B1: range 1.144 versus 1.003 cells and Doppler 41.386 versus 31.196 Hz. These denominators answer different questions and must remain separate; the all-H1 guard does not establish better parameter accuracy conditional on detection.

At 0 and +10 dB, U-FFTDense minus B1 Joint differences are +0.01172 (95% CI [+0.00732, +0.01660]) and +0.00928 ([+0.00439, +0.01466]); both exceed the −0.02 non-degradation floor. Correct-associated Pd point differences are +0.00977 and +0.00146. The registered parameter and Joint protections therefore pass for U-FFTDense.

U-RawDense minus B0 fails the primary gain gate: correct-associated Pd difference is −0.15283 (paired 95% CI [−0.16993, −0.13671]) and Joint difference is −0.05664 ([−0.07471, −0.03955]). U-RawDense does not qualify as the U-stage learning candidate.

### 2.2 Cell-Pfa diagnostic workpoints

At the pooled cell-Pfa 0.01 threshold, U-FFTDense minus B1 at −10 dB has correct-associated Pd +0.05225 (95% CI [+0.03906, +0.06592]) and Joint +0.04980 ([+0.03514, +0.06299]). At pooled cell-Pfa 0.001, the corresponding differences are +0.05273 ([+0.03856, +0.06641]) and +0.05029 ([+0.03662, +0.06445]). Pooled cell-Pfa values are close to their targets, but per-SNR cell-Pfa still varies. These cell-threshold workpoints also produce a high probability of at least one H0 CPI event: at the 0.01 cell workpoint, pooled CPI-Pfa is 0.507 for U-FFTDense and 1.000 for B1; at the 0.001 cell workpoint it is 0.452 and 0.958. They support a limited low-SNR cell-level association finding, not an operational CPI false-alarm qualification.

The full stratified values, exact intervals, fixed-CUT summaries, candidate counts and all H1 strata remain in the generated tables; this analysis does not replace them with pooled-only summaries.

## 3. Training and inference cost

| Method | Trainable parameters | Updates | Paired-scene exposures | Effective batch | Best update | Peak allocated GPU bytes | Training wall time (s) | Score + postprocess (ms/CPI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 0 | 0 | 0 | N/A | N/A | N/A | 0 | 0.3381 |
| B1 | 0 | 0 | 0 | N/A | N/A | N/A | 0 | 1.0384 |
| U-RawDense | 36,165 | 12,800 | 409,600 | 64 | 9,600 | 578,937,856 | 2,470.4 | 0.6325 |
| U-FFTDense | 37,345 | 12,800 | 409,600 | 64 | 9,600 | 457,054,208 | 3,031.1 | 0.8394 |

Inference timings are measured on the recorded AISAR RTX 3050 Laptop CUDA:0 workload. Score timing includes method-native score production and student input transfer; postprocessing includes threshold/candidate handling and H1 parameter refinement. Shared simulation generation and disk I/O are excluded. These are not complete system latency or universal speed claims. U-FFTDense was faster than B1 in this measured score-plus-post workload, but slower than B0 and U-RawDense; training cost and deployment-level amortization were not tested.

## 4. Interpretation and evidence limits

- **Supported, within this L1 protocol:** U-FFTDense improves the registered low-SNR association task at the pooled CPI-Pfa 0.01 workpoint while passing the pooled exact H0, all-H1 RMSE-ratio and other-SNR Joint gates. Its fixed FFT power input matches the broad physical spectral representation used by B1; the learned dense readout is the principal system difference, but this comparison does not isolate the causal effect of representation from CNN architecture and training.
- **Not supported for this candidate:** U-RawDense does not improve B0 and fails the primary task gate. This does not establish that every raw-IQ architecture fails.
- **Limited diagnostic support:** U-FFTDense also improves −10 dB association and Joint over B1 at the pooled cell-Pfa diagnostic workpoints. Their very high CPI-any-event rates prevent interpreting these as CPI-level qualified operating points.
- **Material limitation:** the pooled CPI threshold hides a large U-FFTDense −10 dB conditional Pfa elevation. Report pooled qualification and conditional skew together.
- **Parameter interpretation:** all-H1 errors are the unthresholded top-score diagnostic, while detected-subset errors condition on threshold selection. U-FFTDense is better on the former RMSE ratio gate but worse than B1 on the latter at −10 dB.
- **Scope:** one training seed, one L1 synthetic generator configuration, three SNRs, one H1 development set, no final blind, no independent training-seed variance, no clutter, no real echo, no 10⁻⁶ qualification, and no general architecture conclusion.

## 5. Figure guide

All figures use U5 verification/development outputs and the script noted above. They describe registered synthetic L1 conditions. “Observed” describes plotted evidence; “limit” states what the plot cannot establish.

| Figure | Source and condition | Axes / encoding | Observation and interpretation | Limits |
|---|---|---|---|---|
| 01 Pd by SNR | U6 detection table; all H1-DEV SNR strata and three frozen workpoints | x: SNR dB; y: correct-associated Pd; method colors and exact 95% binomial intervals; panels: workpoint | At CPI-Pfa 0.01, U-FFTDense leads B1 at −10 dB and is near ceiling at 0/+10 dB; U-RawDense remains weak. | One training seed and one development set; pooled thresholds have conditional Pfa skew. |
| 02 Cell versus CPI Pfa | U6 H0 table; pooled H0-VER across the three SNR strata, all methods and workpoints | x: pooled cell-Pfa with scene-cluster interval; y: pooled CPI-Pfa with conservative exact-mixture interval; log scales; marker shape is workpoint | Cell-level and CPI-any-event rates are different event spaces. A nominal cell threshold can yield frequent CPI false events because a CPI contains many CUTs. | Does not imply either rate can be substituted for the other; no 10⁻⁶ inference. |
| 03 Fixed-threshold SNR Pfa | U6 H0 table; CPI-Pfa 0.01 threshold calibrated once on pooled L1 H0 | x: SNR dB; y: per-SNR H0 CPI-Pfa with exact intervals; one horizontal pooled nominal line | U-FFTDense is elevated at −10 dB and low at the other SNRs; B1 is more even across these three strata. | Conditional diagnostics; they do not redefine the predeclared pooled gate or authorize condition-known thresholds. |
| 04 Range RMSE | U6 continuous-parameter table; CPI-Pfa 0.01 threshold | x: SNR dB; y: range RMSE in cells; solid all-H1 unthresholded top-score, dashed detected-H1 subset | U-FFTDense has lower all-H1 RMSE than B1 at −10 dB, but higher detected-subset RMSE there; both become low at higher SNR. | Curves have no intervals; denominators differ and detection conditioning affects the subset. See paired table for ratio intervals. |
| 05 Doppler RMSE | U6 continuous-parameter table; CPI-Pfa 0.01 threshold | x: SNR dB; y: PRF-wrapped Doppler RMSE in Hz; solid all-H1 unthresholded top-score, dashed detected-H1 subset | U-FFTDense has lower all-H1 low-SNR RMSE than B1, while detected-subset Doppler RMSE is higher at −10 dB; high-SNR errors are small. | One development sample; intervals are in paired table, not plotted; error definitions and denominators must not be conflated. |
| 06 Joint success | U6 H1 table; all SNRs and three frozen workpoints | x: SNR dB; y: Joint success; exact 95% intervals; null output is failure; panels: workpoint | At CPI-Pfa 0.01 U-FFTDense exceeds B1 at −10 dB and has no registered Joint decline at 0/+10 dB. | Joint depends on the registered association and continuous-error gates; pooled Pfa does not imply conditional Pfa equality. |
| 07 Paired gain intervals | U6 paired table; −10 dB, CPI-Pfa 0.01; all six registered method pairs | x: paired difference in correct-associated Pd with 95% scene-bootstrap CI; y: six comparisons; zero and +0.02 reference lines | U-FFTDense−B1 is positive and exceeds the point gate; U-RawDense−B0 is negative; other pairwise contrasts are descriptive. | Six comparisons are not a familywise-adjusted model-selection claim; the U6 branch gate uses the two predeclared primary pairs and other guards. |
| 08 Representative score maps | U5 representative score maps; first registered H1-DEV scene per SNR, fixed before scoring | 3 SNR rows × 4 methods; x: range cell; y: Doppler Hz; cyan star: continuous truth; color: each method’s own pooled 1st–99.5th percentile display scale | The maps show how score structure changes with SNR and method around a fixed truth location. | One deterministic scene per SNR; each method is independently normalized, so colors do not compare absolute scores or thresholds. |
| 09 H0 candidate-count distribution | U5 compact H0-VER candidate counts; pooled CPI-Pfa 0.01 thresholds by SNR | x: method; y: fraction of H0 CPIs; stacked segments: 0, 1, or 2+ local-peak candidates; panels: SNR | It reveals whether false events are usually absent, isolated, or multiple, complementing binary CPI-Pfa. | Does not measure target association or replace cell-Pfa; based on finite H0-VER samples. |
| 10 Cost versus primary Pd | U6 cost/training and detection tables; −10 dB, CPI-Pfa 0.01 | x: measured score + postprocess ms/CPI, log scale; y: correct-associated Pd with exact 95% interval; bubble label includes parameters | U-FFTDense combines the highest tested −10 dB Pd with lower measured workload time than B1 in this setup. | Excludes shared simulation and disk I/O; not full system latency; does not amortize training or represent other hardware. |

## 6. U6 conclusion and next route

The predeclared V0 rule selects **V-A: difficult-scene physical–learning cooperation**. U-FFTDense passes the primary gain, pooled H0 qualification, all-H1 RMSE-ratio and Joint-protection gates. U-RawDense does not qualify. V-A is selected to test whether the limited L1 gain persists with static clutter and whether an audited DPCA/FFT front end gains anything from a learned dense readout. The measured UFFT conditional false-alarm skew is a required robustness diagnostic for that route, not a reason to silently change its frozen L1 threshold.

The DPCA implementation evidence from R7-B qualifies the audited synthetic geometry, shift and differencing operation and its numerical parity. It does **not** qualify B3 as a detector at a specified H0 false-alarm rate or prove detection/Pd performance. V-A must calibrate and independently verify every B3 threshold from V-stage H0 data before describing it as an operating reference.

V1 is the next entry point. It must freeze candidate identities, physical-front-end and matched-readout comparison, L2/L3 scenario and nuisance strata, H0 calibration/verification and H1 development sizes, fresh V2/V3 seeds and scene IDs, threshold-transfer diagnostics, statistics, runtime boundaries and stop conditions before generating any V data. No V data are included in U6.
