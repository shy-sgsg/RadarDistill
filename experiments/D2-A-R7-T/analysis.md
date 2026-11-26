# D2-A-R7-T 全阶段分析

## 研究问题与范围

本阶段落实总纲 v1.4 所要求的物理 CUT 级检测和低虚警证据链：对复数 IQ 定义 native 物理检测单元，建立传统 Dense FFT 与 CA-CFAR score map，使用独立 H0 拟合、门限校准、验证和 H1 参数任务评价。目标是测量有限 L1 工作点并重新判断 G5；它不是 1e-6 资格实验。

冻结场景为三通道、130 个慢时间脉冲、32 个距离单元、PRF 1300 Hz 的无杂波复 AWGN。protocol v1.1 使用三个 SNR（−10/0/+10 dB），每个 SNR 的 split 为 H0-FIT/CAL/VER/H1 = 2,048/8,192/16,384/2,048，共 86,016 个互异场景。门限仅来自 H0-CAL；H0-VER 与 H1 未用于阈值更新。比较的 cell exceedance 采用严格 `score > threshold`。

## 物理定义和统计单元

原生 RD 图是 130×32，每 CPI 有 4,160 个 FFT CUT；CA-CFAR 按冻结的边界、guard/reference ring 和零 reference 规则保留 3,120 个有效 CUT，reference cells 数为 144。零填充只用于参数网格插值，不增加 CUT 或独立统计样本。CUT 超阈、局部峰 candidate 和 CPI 存在判决分别记录。

T2 的物理映射、符号/周期 Doppler、幅度缩放、相位变化、目标定位和 CA ring 检查通过。用 4×频率采样时显示 520 个插值频率位置，但 physical CUT 数仍为 4,160。合成 ideal tone 的距离误差 0.559 cell，wrapped Doppler 误差 −4.646 Hz；630 Hz 与 +20 Hz wrap 到 −650 Hz。

## H0 统计结论

独立 H0-VER 共 49,152 CPI。Pfa_cell 的区间以 CPI 为 cluster，避免把同一 CPI 内相关 CUT 当作独立 Bernoulli 样本；random-CUT exact bounds、逐 fixed-CUT Clopper–Pearson 区间和跨 SNR×CUT Bonferroni upper 均保留。

CA-CFAR 使用全局门限时，1e-2 pooled Pfa 为 0.010005（95% CI [0.009990,0.010020]），三个 SNR 点值为 0.010018/0.010017/0.009980；1e-3 pooled 为 0.0009952（[0.0009901,0.00099999]），分层为 0.0009986/0.0009940/0.0009931。后者区间略低于 nominal，不能说“覆盖 0.001”。跨固定 CUT 家族上界分别为 0.01720 和 0.004109，说明当前样本还没有为每个 CUT 同时保证 nominal 虚警。

raw FFT global threshold 的 pooled Pfa 为 0.010201 / 0.001029，然而 −10/0/+10 dB 的 Pfa 分别为 0.030604/0/0 和 0.003088/0/0。pooled mixture 不能掩盖低 SNR 过虚警及 0/+10 dB 零事件造成的检测保守。FFT condition-known 诊断门限表现接近 nominal，但用到了已知 SNR 分层，不能充当单一全局迁移结论。

CA-CFAR 的 `Pfa_CPI` 在 cell 工作点 1e-2 时为 1，在 1e-3 时约 0.956；这是数千 CUT 内 CPI-level any-exceedance 概率。CA-CFAR false local-peak candidate 平均数约为 29.9/3.1 个每 CPI。它们与 `Pfa_cell` 的事件和统计单位不同。

两个有限 cell 工作点均已被实际测量；这不等于 10^-6 资格。零事件下达到 95% 单固定 CUT 上界 1e-6 需 2,995,731 个独立 CPI；覆盖 4,160 CUT 的 Bonferroni 规划为 11,328,997 CPI。本实验标记 `NOT_VERIFIED`。

## H1 检测与参数任务

H1 每 SNR n=2,048，target-near gate 为距离 ≤1 cell 且 PRF-wrapped Doppler ≤20 Hz；Joint 要求主估计同时通过两门。任何 CUT 超阈得到 Pd，目标附近 candidate 和主峰参数误差另算。CA-CFAR global 1e-3 在 −10 dB Pd=0.9927（95% CI [0.9879,0.9959]），但 target-near candidate=0.8989、top-candidate hit=0.8198、Joint=0.8208（[0.8035,0.8372]）。全 H1 range/Doppler RMSE=4.325 cells/160.40 Hz，显示高 CPI 检出率不能替代目标关联和精估计。0 dB / +10 dB Pd=1/1、Joint=0.9844/0.9888，RMSE=1.469/43.42 与 0.231/0.318。

FFT global 1e-3 Pd 在 −10/0/+10 dB 为 0.4385/0.3755/0.3657，Joint 为 0.3921/0.3755/0.3657。其全 H1 range/Doppler RMSE 在 0 dB 为 0.196/0.272，在 +10 dB 为 0.185/0.088；低 SNR 为 4.550/150.65。这里的 Pd 差异必须和 H0 global threshold transfer 失败一起解读，不能据低 Pd 推断 FFT 参数估计本身差。

Profile-ML 是单独的参数-only 参考，检测与 Pfa 为 `NOT_APPLICABLE`。各 SNR 的 range/Doppler RMSE 为 1.668/53.51、0.147/0.231、0.142/0.074。它不提供 Pd/虚警或联合处理链结果。

逐场景 Joint 和误差、all-H1 与 detected-only 区间在 `T5/joint_task_results.csv`、`T5/h1_detection_estimation.csv` 和 `metrics.json`；所有主任务评价均含漏检样本，并额外保存 detected-only 诊断。

## 工程执行和统计限制

Formal run 在 CPU（AMD Ryzen 5 5600H、Python 3.13.5、NumPy 2.1.3）执行，完整 86,016 CPI 用时 1,062.094 s；同 H0-VER IDs 的 fixed-CUT replay 用时 459.817 s，总计 1,521.911 s，峰值 RSS 3.44 GB，未持久化 full IQ，CUDA preflight 不可用。输出与机器可读资源记录一致。

首轮 formal execution 在 H0-VER 评分结束后、H1 开始前因报告字段遗漏而中止。未查看 H0-VER 结果以调整门限或协议；之后先按测试复现并修复报告汇总，再用相同 protocol v1.1、seed、门限与样本量完整重跑。首轮为执行/报告错误，不作为科学结果，最终 evidence 绑定 metrics 所记的代码 SHA。

固定 CUT replay 复现同一批验证 scene IDs，0 个新场景；87,360 行的逐 CUT 统计聚合与正式 metrics 完全一致。正式结果没有运行学生训练、蒸馏、final blind、千万级资格实验或真实杂波/硬件试验。

## 决策

阶段主裁决为 **CONTINUE**：G0–G4 通过，G5 有限工作点按协议完成刻画，G6 的检测、参数和 Joint 指标完整测量；当前 cell 级物理测量链可用于受控的下一阶段比较。继续仅指建立一个独立预注册的 learning-based Dense CUT 候选检测/目标关联研究，不代表本阶段训练了学生、满足 1e-6、验证真实场景，或允许知识蒸馏。

建议新研究优先针对 CA-CFAR 高 Pd 下的低 SNR candidate-to-target association 和联合定位，同时保留 FFT/CA-CFAR 物理参考；若提出 learned dense score，须在匹配的 H0-CAL/H0-VER 下同一有效 CUT Pfa 比较，不用 CPI Pfa 代替。先做 truth-only 学生基线；教师软知识留待学生基础任务表现和教师知识质量审查通过之后。停止条件应在新协议冻结：若相同 cell-level false-alarm 预算下 target-near/Joint 不优于物理基线，或按 SNR/固定 CUT 的虚警转移不稳定，则停止该候选，不外推为所有学习架构失败。
