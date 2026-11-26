# T4 H0 虚警结果

统计对象仅为 H0-VERIFICATION。严格 `score > threshold`，独立 CPI 是 cluster 单位；Pfa_cell 的 pooled 比率不将同 CPI CUT 当独立 Bernoulli。

| Detector | Threshold mode | Target | SNR | Pfa_cell | CPI false / Pfa_CPI | Random-CUT upper 95% | Fixed-CUT Bonferroni upper | Candidate mean/CPI |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B1_FFT_DENSE | GLOBAL_FIXED_THRESHOLD | 1e-02 | -10.0 | 0.03060372 | 7484/16384 (0.456787) | 0.03427336 | 0.04140664 | 74.1406 |
| B1_FFT_DENSE | GLOBAL_FIXED_THRESHOLD | 1e-02 | 0.0 | 0 | 0/16384 (0) | 0.0001828283 | 0.0007582338 | 0 |
| B1_FFT_DENSE | GLOBAL_FIXED_THRESHOLD | 1e-02 | 10.0 | 0 | 0/16384 (0) | 0.0001828283 | 0.0007582338 | 0 |
| B1_FFT_DENSE | GLOBAL_FIXED_THRESHOLD | 1e-03 | -10.0 | 0.003088188 | 4476/16384 (0.273193) | 0.004403417 | 0.007780087 | 11.5898 |
| B1_FFT_DENSE | GLOBAL_FIXED_THRESHOLD | 1e-03 | 0.0 | 0 | 0/16384 (0) | 0.0001828283 | 0.0007582338 | 0 |
| B1_FFT_DENSE | GLOBAL_FIXED_THRESHOLD | 1e-03 | 10.0 | 0 | 0/16384 (0) | 0.0001828283 | 0.0007582338 | 0 |
| B1_FFT_DENSE | CONDITION_KNOWN_DIAGNOSTIC | 1e-02 | -10.0 | 0.01023953 | 5849/16384 (0.356995) | 0.01235812 | 0.01733063 | 32.9605 |
| B1_FFT_DENSE | CONDITION_KNOWN_DIAGNOSTIC | 1e-02 | 0.0 | 0.009837649 | 5948/16384 (0.363037) | 0.01203444 | 0.01754089 | 31.9774 |
| B1_FFT_DENSE | CONDITION_KNOWN_DIAGNOSTIC | 1e-02 | 10.0 | 0.01028174 | 5934/16384 (0.362183) | 0.01112663 | 0.01782093 | 32.904 |
| B1_FFT_DENSE | CONDITION_KNOWN_DIAGNOSTIC | 1e-03 | -10.0 | 0.001020813 | 3439/16384 (0.2099) | 0.001916857 | 0.004143355 | 4.07855 |
| B1_FFT_DENSE | CONDITION_KNOWN_DIAGNOSTIC | 1e-03 | 0.0 | 0.0009791448 | 3430/16384 (0.209351) | 0.001261214 | 0.003975158 | 3.91895 |
| B1_FFT_DENSE | CONDITION_KNOWN_DIAGNOSTIC | 1e-03 | 10.0 | 0.001029748 | 3371/16384 (0.20575) | 0.001773314 | 0.003975158 | 4.10834 |
| B1_CA_CFAR_DENSE | GLOBAL_FIXED_THRESHOLD | 1e-02 | -10.0 | 0.01001835 | 16384/16384 (1) | 0.01261687 | 0.01719459 | 29.974 |
| B1_CA_CFAR_DENSE | GLOBAL_FIXED_THRESHOLD | 1e-02 | 0.0 | 0.0100174 | 16384/16384 (1) | 0.01190489 | 0.01698444 | 29.9721 |
| B1_CA_CFAR_DENSE | GLOBAL_FIXED_THRESHOLD | 1e-02 | 10.0 | 0.009979522 | 16384/16384 (1) | 0.01119155 | 0.01663374 | 29.8376 |
| B1_CA_CFAR_DENSE | GLOBAL_FIXED_THRESHOLD | 1e-03 | -10.0 | 0.0009986095 | 15637/16384 (0.954407) | 0.001186411 | 0.003941529 | 3.10217 |
| B1_CA_CFAR_DENSE | GLOBAL_FIXED_THRESHOLD | 1e-03 | 0.0 | 0.0009939536 | 15686/16384 (0.957397) | 0.001773314 | 0.004025483 | 3.08698 |
| B1_CA_CFAR_DENSE | GLOBAL_FIXED_THRESHOLD | 1e-03 | 10.0 | 0.0009930537 | 15646/16384 (0.954956) | 0.001916857 | 0.004109103 | 3.08429 |
| B1_CA_CFAR_DENSE | CONDITION_KNOWN_DIAGNOSTIC | 1e-02 | -10.0 | 0.01001663 | 16384/16384 (1) | 0.01261687 | 0.01719459 | 29.969 |
| B1_CA_CFAR_DENSE | CONDITION_KNOWN_DIAGNOSTIC | 1e-02 | 0.0 | 0.01000079 | 16384/16384 (1) | 0.01190489 | 0.01691435 | 29.9246 |
| B1_CA_CFAR_DENSE | CONDITION_KNOWN_DIAGNOSTIC | 1e-02 | 10.0 | 0.009997206 | 16384/16384 (1) | 0.01125646 | 0.01663374 | 29.8881 |
| B1_CA_CFAR_DENSE | CONDITION_KNOWN_DIAGNOSTIC | 1e-03 | -10.0 | 0.0009958903 | 15627/16384 (0.953796) | 0.001186411 | 0.003941529 | 3.09381 |
| B1_CA_CFAR_DENSE | CONDITION_KNOWN_DIAGNOSTIC | 1e-03 | 0.0 | 0.0009882413 | 15673/16384 (0.956604) | 0.001773314 | 0.004025483 | 3.06921 |
| B1_CA_CFAR_DENSE | CONDITION_KNOWN_DIAGNOSTIC | 1e-03 | 10.0 | 0.001001622 | 15665/16384 (0.956116) | 0.001916857 | 0.004109103 | 3.1109 |

三 SNR pooled 结果以 CPI 聚类 bootstrap 给 95% 区间；混合 SNR 的 random-CUT exact interval 标为 NOT_APPLICABLE，逐 SNR exact upper 单独报告。候选输出率不称作 Pfa_cell。所有设置的分母、逐 CPI false CUT/candidate 数、随机 CUT 选择和 fixed-CUT 聚合见 CSV/metrics。

`10^-6` 未验证；本阶段只报告所需零事件样本量。

## 结果解释与适用范围

- **原始 FFT 的 pooled cell Pfa 隐藏了跨 SNR 失配。** 在 GLOBAL_FIXED_THRESHOLD 下，1e-2 的 pooled Pfa 为 0.010201（CPI-cluster 95% CI [0.009882, 0.010527]），但按 SNR 分层分别为 0.030604、0 和 0；1e-3 的 pooled Pfa 为 0.001029（[0.000987, 0.001075]），分层为 0.003088、0 和 0。低 SNR 的阈值过松，高 SNR 没有 H0 超阈事件。因而 pooled 区间覆盖 nominal 不能支持该 raw-score 全局阈值跨 nuisance 稳健迁移。
- **CA-CFAR 在本 L1 AWGN 生成器内稳定了尺度。** 单一全局门限下，1e-2 pooled Pfa 为 0.010005（[0.009990, 0.010020]），三个 SNR 的点值为 0.010018/0.010017/0.009980；1e-3 pooled 为 0.0009952（[0.0009901, 0.00099999]），分层点值为 0.0009986/0.0009940/0.0009931。这里的 1e-3 pooled 区间略低于目标，不应解释为区间覆盖 0.001。逐 CUT 同时上界仍分别达 0.01720 和 0.004109，不能据此宣称每个固定 CUT 均已获得对应 nominal 的家族保证。结论只支持当前合成 L1，不涵盖杂波或失配分布。
- **cell 与 CPI 虚警不是同一指标。** CA-CFAR 的 1e-2 工作点 `Pfa_CPI=1`，1e-3 工作点约 0.956；数千个有效 CUT 中至少一个超阈很常见，并不推翻 cell 级比率。`Pfa_cell` 的不确定性按独立 CPI 聚类；单个 CPI 内的 CUT 相关，不作为独立 Bernoulli 样本。
- **candidate 输出也有单独分母。** CA-CFAR 在 1e-2/1e-3 下平均约 29.9/3.1 个 false local-peak candidates/CPI。它们是局部峰候选数，不等于 cell exceedance 数，也不等于 CPI false probability。
- **阈值来源和区间：** H0-FIT 设定候选统计，H0-CALIBRATION 冻结门限，H0-VERIFICATION 只作一次独立测量。逐 SNR random-CUT exact bounds、全部固定 CUT 的 Clopper–Pearson 区间及 Bonferroni one-sided upper bounds 在 `fixed_cut_statistics.csv`；pooled CPI-cluster bootstrap 区间与 split/总数在 `metrics.json` 和 `h0_cell_statistics.csv`。确定性 replay 使用相同 49,152 个 H0-VER 场景、产生 87,360 个 CUT 统计行，新增场景数为 0，聚合计数与主指标一致。
- **更低尾部未测。** 单固定 CUT 在零事件下达到 95% 上界 1e-6 需 2,995,731 个独立 CPI；4,160 CUT 家族 Bonferroni 需要 11,328,997 个零事件 CPI。两项都只是规划量，本阶段未执行资格运行，`Pfa_cell=1e-6` 仍为 `NOT_VERIFIED`。

完整固定 CUT 点值与区间见 [逐 CUT 统计表](fixed_cut_statistics.csv)；工作点与资格口径以冻结的 [protocol](../protocol.md) 为准。
