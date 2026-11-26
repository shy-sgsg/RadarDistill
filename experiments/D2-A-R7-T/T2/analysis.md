# T2 物理正确性与数值诊断

**状态：** 全部定向检查通过。
**代码 Git SHA：** `ed5a162a9177f77efadc43967265dcbc4105b7a0`。
**设备：** CPU `AMD Ryzen 5 5600H with Radeon Graphics`；Python `3.13.5` / NumPy `2.1.3`。
**配置：** `experiments/D2-A-E001/config.yaml`；诊断 seed `8700000000`；noise CPI `64`；总用时 `0.701` s。
**关键门槛：** 理想目标 range 误差 ≤1 cell、wrapped Doppler 误差 ≤15 Hz；频移 wrapped 误差 <1e-9 Hz；FFT/CFAR 公共相位误差 <1e-10；FFT scale 相对误差 <1e-12；CFAR scale 误差 <1e-10。

| 检查 | 数值结果 | 通过 |
|---|---:|:---:|
| 原生 CUT / CA-CFAR 有效 CUT | 4160 / 3120 | 是 |
| 全零 IQ FFT/CFAR 分数有限且无虚警 | True / True，超阈 0 / 0 | True |
| 模拟理想目标 range | truth 9.441461 cell，峰值 index 10，误差 0.558539 cell | True |
| 模拟理想目标 Doppler | truth -415.353904 Hz，峰值 -420.0 Hz，周期误差 -4.646096 Hz | True |
| 频移及 PRF 回绕 | 630.0 Hz + 20.0 Hz → -650.0 Hz | True |
| 公共相位与幅度尺度 | FFT phase max abs 1.36e-12；FFT scale rel 5.49e-15；CFAR scale abs 5.77e-15 | True |
| 4× Doppler 采样数与物理 CUT | 520 oversampled frequencies；物理 CUT 仍 4160 | 是 |

64 个 L1 H0 noise-only CPI 的原生格相关性：FFT 相邻 Doppler `0.5282`、相邻 range `0.5289`；CA-CFAR 分数相邻 Doppler `0.0062`、相邻 range `0.0066`。FFT H0 中共享的每 CPI 随机噪声尺度会带来明显 CUT 相关，因此统计按 CPI 聚类；lag-1 场景均值相关 `-0.0498` 仅作 RNG 次序诊断，不证明独立性。正式 split 独立性由不重叠 SeedSequence roots 与唯一 scene IDs 支持。

完整数值保存在 `physics_tests.json`。零填充只用于连续参数插值，不扩大物理 CUT 或 H0 样本数。
