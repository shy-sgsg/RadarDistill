# D2-A-R7-T 结果

**主裁决：CONTINUE。** G0–G4 通过、G5 的两个有限 cell 工作点已完成统计刻画、G6 的 H1 检测/参数/联合任务均已测量。结果支持进入一项独立预注册的学习式 Dense CUT 候选检测/关联研究设计；本任务未训练学生，也未授权蒸馏或 final blind。

- 冻结 protocol v1.1，86,016 个唯一 synthetic L1 CPI；每个 SNR −10/0/+10 dB 分别包含 H0-FIT 2,048、H0-CAL 8,192、H0-VER 16,384、H1 2,048。CPU formal run 1,062.1 s；固定 CUT 报告同样本 replay 459.8 s；总计 1,521.9 s。
- 物理网格为 130 Doppler × 32 range；FFT detector 每 CPI 4,160 个 native CUT，CA-CFAR 有效 3,120 个 CUT（144 个 reference cells），不把零填充网格计作新 CUT。物理数值 gate 通过。
- H0 上 CA-CFAR 的全局 1e-2 cell Pfa 为 0.010005（CPI-cluster 95% CI [0.009990, 0.010020]），1e-3 为 0.0009952（[0.0009901, 0.00099999]）；逐 SNR 接近目标。固定 CUT 家族单侧上界为 0.01720 和 0.004109，因此没有逐 CUT nominal 家族保证。
- Raw FFT pooled global Pfa 看似接近 nominal，但跨 SNR 明显不稳：1e-2 在 −10/0/+10 dB 为 0.03060/0/0，1e-3 为 0.003088/0/0。条件已知阈值仅是诊断对照。
- CA-CFAR 在 1e-3 下 −10 dB Pd=0.9927，target-near candidate=0.8989，Joint=0.8208（95% CI [0.8035,0.8372]）；低 SNR 参数估计仍弱。FFT 在中高 SNR 的参数精度较强，但 raw global threshold 下 Pd 受尺度迁移影响。Profile-ML 仅提供参数估计参考。
- `Pfa_cell=1e-6` **NOT_VERIFIED**。零事件样本量规划约为单固定 CUT 2,995,731 CPI、4,160 个 native FFT CUT 家族 11,328,997 CPI；本阶段没有运行资格实验。

详细结果见 [分析](analysis.md)、[协议](protocol.md)、[机器指标](metrics.json)、[H0 分析](T4/false_alarm_analysis.md)、[H1 分析](T5/analysis.md)、[T7 研究决策](T7/research_decision.md) 和 [阶段报告](../../docs/stage_reviews/D2-A-R7-T_review.md)。
