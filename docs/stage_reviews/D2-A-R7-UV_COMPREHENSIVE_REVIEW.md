# D2-A-R7-U/V 综合研究报告

**研究主题：** 物理模型与渐进式知识蒸馏驱动的高效雷达动目标检测及参数估计方法研究  
**范围：** D2-A-R7-U 与由 U6 冻结决策树选出的单一 V-A 路线（V0–V4）  
**完成日期：** 2026-11-29  
**研究总纲：** `docs/RESEARCH_CHARTER.md` v1.4（本任务未修改）  
**U 主实验协议：** `experiments/D2-A-R7-UV/master_protocol.md` v1.6  
**V 实验协议：** `experiments/D2-A-R7-UV/V1/protocol.md` v1.0；V3 实现存储位置 amendment 01 不更改科学设置  
**V3 评价代码基准：** `3cadd427a1b991efe8a2c8a57cd6d2275b8ca83b`  
**V1 实验身份：** SHA-256 `3080c324ac5153e0c2bc452a23a59172eac72bb912564b4cb0ea816e788a2725`  
**V4 汇总核验：** 15 图；表 A/B/C/D/E 分别 22/522/522/10/4 行；`summary_validation.json` status=`passed`。

## 摘要与本报告结论

本轮回答两个相连问题：truth-only Dense CUT 学生能否在物理距离–Doppler 单元和固定虚警工作点下改善检测与联合任务；以及 L1 的学习收益是否能迁移到静止杂波、连续参数精估计是否仍需保留传统估计链。

在 L1 无杂波复 AWGN 中，FFT 特征 Dense 学生 U-FFTDense 在 pooled CPI-Pfa 0.01、−10 dB 下相对 B1 的正确关联 Pd 高 `0.11377`（paired 95% CI `[0.09862,0.12891]`），通过冻结的 pooled H0、all-H1 参数 ratio 和其他 SNR Joint 保护；原始复 IQ 的 U-RawDense 未达到收益门。U-FFTDense 的 −10 dB 条件 H0 CPI-Pfa 为 `0.02609`，说明 pooled 工作点不能代表条件虚警稳定。

在独立 V3 L2/L3 数据上，冻结 U-FFTDense 相对 B1 的 L3 recalibrated −10 dB 正确关联 Pd 差仅 `+0.000326`（95% CI `[0,0.000814]`），低于预注册 `+0.02` 门；all-H1 Range RMSE ratio 的区间上界 `1.10866` 也超过 `1.10` 保护。冻结 UFFT-to-clutter 迁移 gate **FAIL**，不更改阈值或 checkpoint。匹配 V-DPCA-Dense 在 L3 对 B3 和 V-FFT-Dense 的正确关联 Pd 有明显次级提升，但 −10 dB Joint 仍约 `0.00016`，且收益集中于 separated，partial_overlap 的正确关联率为零；这不是已经具备连续参数或跨条件资格的完整检测器。

本轮没有做知识蒸馏，也没有证明教师响应的学生侧价值。内部研究建议为 **REFINE**：保留物理前端加 Dense 候选读出的受限研究价值，下一优先任务先审计候选教师输出是否能在 H0、检测关联和连续参数上形成可靠知识，再讨论新的匹配 truth-only、teacher-knowledge 与 truth-assisted 学生实验。此为内部建议；不代表独立 ChatGPT 审查裁决，也不授权新的训练或实验。

## 第一章：研究背景和目标

R7-S/R7-D 的共同数据复评显示，学生与传统参考的能力随 SNR 和任务指标而不同，传统 FFT/profile-ML 在连续频率估计上是强参考；历史 CPI 级检测分数无法证明逐 CUT 的低虚警资格。R7-T 建立了 130×32 native range–Doppler CUT 统计接口、独立 H0 calibration/verification、局部候选和参数评价，使同一物理单元上的 `Pfa_cell`、`Pfa_CPI`、候选、关联和 Joint 能够分别测量。

因此 R7-U 不预设 AI 优于 FFT，而是训练两种约 36–37K 参数的 truth-only Dense CUT 学生，检验慢时间 Raw-IQ 与固定 FFT 物理表示的差异。U6 按冻结树选择唯一 V-A：在新静止杂波场景检验 UFFT 迁移，并匹配同一 Dense readout，比对 FFT 与已审计 DPCA 固定特征。R7-V 同时保留传统物理检测和公共连续参数精估计，不把读出分数当概率，也不把教师输出当物理真值。研究问题对应总纲 v1.4 的 Q3/Q4/Q6/Q7/Q8/Q9/Q10；总纲正文保持不变。

## 第二章：研究方法

### 2.1 仿真、物理 CUT 与数据隔离

接收 3 通道、130 脉冲、32 个距离单元、PRF 1,300 Hz。模型分数映射到原生 `[Doppler, range] = [130,32]` 网格；FFT 有 4,160 个 native CUT，R7-T CA-CFAR 有 3,120 个有效 CUT。零填充不增加独立物理 CUT。H1 为单目标，H0 为无目标；配对生成要求 H0/H1 共用合法的背景和噪声实现。场景身份与分割互斥，H0 输入不包含潜在目标幅度、位置或 H1 真值。

U 的 L1 是无杂波复 AWGN 单目标数据。U1 固定 51,200 个训练配对场景、5,000 个独立验证配对场景；H0-CAL 与 H0-VER 各 98,304 CPI（−10/0/+10 dB 每层 32,768），H1-DEV 共 6,144 CPI（每 SNR 2,048）。

V-A 固定 CNR=20 dB、32 个静止点散射体。L2 用于无目标静止杂波 H0；L3 包含 separated、near_clutter_edge、partial_overlap 三种可辨识几何和 −10/0/+10 dB SNR；不可辨识 exact-overlap 不作为恢复目标任务。V3 H0-CAL/H0-VER 各含 L2 12,288 CPI 和 L3 36,864 CPI；L3 H1-DEV 为 18,432 CPI，每个 scenario×SNR 格 2,048。V2 pilot 使用另一套身份，V3 身份与 U、V2 train/validation/H0/H1 均独立。

### 2.2 方法与固定训练

| 方法 | 输入与作用 | 参数量 | 正式更新 / 场景暴露 | 最佳验证点 |
|---|---|---:|---:|---:|
| B0 | 多通道 FFT 功率峰值 | 0 | 不训练 | 不适用 |
| B1 | FFT + CA-CFAR 候选 | 0 | 不训练 | 不适用 |
| B3 | 通道 0/1 fractional-shift DPCA 差分 + 原生 FFT 峰值；V 中重新校准 | 0 | 不训练 | 不适用 |
| U-RawDense | 三通道复 IQ 的实/虚输入，Dense TCN 读出 | 36,165 | 12,800；409,600 paired-scene exposures；8 遍 | update 9,600 |
| U-FFTDense | 固定 native 慢时间 FFT、非相干通道功率及 log1p，Dense CNN 读出 | 37,345 | 12,800；409,600 paired-scene exposures；8 遍 | update 9,600 |
| V-FFT-Dense | 固定三通道非相干 FFT 功率，匹配 width-32 Dense CNN | 37,345 | 12,800；409,600 paired-scene exposures；8 遍 | update 11,200 |
| V-DPCA-Dense | 固定 R7-B 几何 DPCA/FFT 功率图，同一 readout | 37,345 | 12,800；409,600 paired-scene exposures；8 遍 | update 8,000 |

U 两臂使用 FP32 CUDA AdamW、有效 batch 64、同初始化和样本顺序；未触发注册的延长门。V2 两臂也以 FP32 AdamW、有效 batch 64、同初始化/配对顺序及 12,800 更新匹配训练。U-Raw/FFT 训练墙钟分别 2,470/3,031 秒；峰值 CUDA allocated 分别 578,937,856/457,054,208 bytes。V 两臂各约 2,759 秒；峰值 allocated/reserved 均为 392,755,200/448,790,528 bytes。训练曲线和 checkpoint SHA 在 U4、V2 training run 与 manifest 中可查。单 seed、固定 synthetic 分布、固定更新预算不足以声称达到容量或架构极限；相同最佳更新点也不足以排序“更容易训练”。

### 2.3 分数、阈值和统计

网络输出是 Dense 检测统计量，不是校准概率。各方法只用自身独立 H0-CAL 得到阈值；V3 分别报告 L1_TRANSFER、L2_RECALIBRATED、L3_RECALIBRATED，主复杂场景结果采用 L3 H0-CAL 重校准。判决沿用 strict `score > threshold`、R7-T 有效 CUT mask 与确定性 3×3 local-peak/tie 规则。

检测结果分别列出 any candidate、target-near recall、correct-associated Pd 和 Joint。correct association 按 range 误差 ≤1 cell 及 PRF-wrapped Doppler 误差 ≤20 Hz。连续估计用公共 4× FFT/频率细化器；H1 null 阈值输出计为 Joint 失败。参数 RMSE 分别给 all-H1 threshold-free top-score、threshold-detected H1、目标 near、正确关联、Joint 分母，不将不同子集误差互换。

H1 paired 差和 RMSE ratio 用 2,000 次按场景配对 bootstrap；V3 按 scenario×SNR 分层并对三个场景等权 macro。H0 pooled CPI 区间为对等权 strata 使用 Bonferroni component confidence 的 exact mixture，并另报 CPI-cluster bootstrap；CUTs 不作为彼此独立样本。cell-Pfa 与一个 CPI 至少一次 false event 的 CPI-Pfa 是不同事件空间。所有报告区间均为 95%。

## 第三章：R7-U 实验

U3 的微型工程门显示模型可拟合固定训练场景；它不作为泛化证据。U4 两模型均完成正式 12,800 FP32 CUDA updates，训练/验证互斥，按 update 9,600 best validation checkpoint 进入 U5。U5 H0-CAL/H0-VER/H1-DEV 规模见第二章；R7-T B0/B1 parity 通过，score map 最大差为 0，local-peak mask mismatch 为 0。模型只用物理真值生成的离散 CUT 标签训练，不含教师响应、SNR 或 Oracle 目标位置输入。

### 3.1 pooled CPI-Pfa 0.01、−10 dB

| 方法 | H0-VER pooled CPI-Pfa（exact 95% CI） | correct-associated Pd（exact 95% CI） | Joint（exact 95% CI） | all-H1 Range / Doppler RMSE |
|---|---:|---:|---:|---:|
| B0 | 0.00934 `[0.00863,0.01019]` | 0.16992 `[0.15389,0.18690]` | 0.16992 | 4.702 cells / 149.910 Hz |
| B1 | 0.00936 `[0.00813,0.01071]` | 0.60156 `[0.57998,0.62285]` | 0.60156 | 4.428 cells / 161.731 Hz |
| U-RawDense | 0.01049 `[0.00967,0.01144]` | 0.01709 `[0.01193,0.02369]` | 0.11328 | 8.921 cells / 285.940 Hz |
| U-FFTDense | 0.00955 `[0.00866,0.01058]` | 0.71533 `[0.69525,0.73480]` | 0.71387 | 3.502 cells / 135.026 Hz |

U-FFTDense−B1 正确关联 Pd 差 `+0.11377`（paired 95% CI `[+0.09862,+0.12891]`），Joint 差 `+0.11230`（`[+0.09717,+0.12793]`）。U-FFTDense pooled H0 exact mixture interval `[0.008657,0.010579]` 包含 0.01；all-H1 paired Range/Doppler RMSE ratios 为 `0.79093 [0.71786,0.86393]` 和 `0.83488 [0.77078,0.90118]`，上界均低于 1.10。0/+10 dB Joint 差为 `+0.01172/+0.00928`，满足冻结非劣保护。

固定 pooled 阈值的条件 Pfa 有偏：U-FFTDense −10 dB H0 CPI-Pfa=`0.02609`（95% CI `[0.02439,0.02788]`），B1 为 `0.00867`。此外，all-H1 top-score 参数护栏与 detected-H1 子集回答不同问题；−10 dB detected 子集 UFFT Range/Doppler RMSE 为 `1.144 cells/41.386 Hz`，高于 B1 的 `1.003 cells/31.196 Hz`。不能将 all-H1 通过描述成检测后估计精度更佳。

U-RawDense−B0 正确关联 Pd 差为 `−0.15283`（paired 95% CI `[−0.16993,−0.13671]`），Joint 差 `−0.05664`（`[−0.07471,−0.03955]`）；当前 RawDense 候选未达预注册主收益门。负结果仅适用于本候选和单 seed。

在 cell-Pfa pooled 0.01/0.001 的诊断工作点，U-FFTDense−B1 −10 dB correct-associated Pd 差分别 `+0.05225/+0.05273`，但相应 H0 CPI-any-event Pfa：U-FFTDense `0.507/0.452`、B1 `1.000/0.958`。这支持有限 cell-level 关联诊断，不是 CPI 操作资格。完整分层结果见 [U6 检测表](../../experiments/D2-A-R7-UV/U6/detection_capability.csv)、[H0 表](../../experiments/D2-A-R7-UV/U6/h0_false_alarm_capability.csv)、[连续参数表](../../experiments/D2-A-R7-UV/U6/continuous_parameter_capability.csv) 与 [U6 综合分析](../../experiments/D2-A-R7-UV/U6/RESEARCH_REVIEW.md)。

## 第四章：R7-U 机制分析

U-FFTDense 与 U-RawDense 的结果支持“固定物理 FFT 特征加 Dense readout 在当前 L1 任务上有用”，但不足以把收益单独归因于频率表征：两臂输入、网络轴向结构都不同。需要真正识别归纳偏置贡献，需相同 readout/训练/场景，仅变更物理表示的配对设计；V2 的 V-FFT/V-DPCA 比较是另一个物理前端对照，不能反推 UFFT 与 Raw 的因果差异。

UFFT 的 H0 pooled 门虽通过，−10 dB 条件 Pfa 偏高；这是主要稳健性限制。B1 分层 CPI-Pfa 相对更平，但低 SNR 关联 Pd 低于 UFFT。RawDense 只在现有规模、损失、数据和单训练种子下失败。U 两网络最佳验证 checkpoint 均为 update 9,600，训练预算 12,800；现有证据不支持将一个说成明显更易训练，也没有证明验证曲线已触及收敛/容量上限。

## 第五章：R7-V 改进方法

U6 的冻结决策树唯一选中 V-A，目标是检验 UFFT L1 优势在静止杂波下的迁移，并拆开 DPCA 固定物理图与匹配 Dense readout 的任务增量。V1 冻结六种方法、L2/L3 合成几何、两种 threshold transfer/recalibration 诊断和 L3 primary gate；identity builder 扫描 251,272 个规划 scene ID、7,853 个 generator batch seed，与历史及 V2/V3 split 均无碰撞。B3 的物理 DPCA 组件经 R7-B 数值/几何审计，但 B3 在 V 阶段仍须用独立 H0 获得检测阈值和虚警资格。

V2 先做一 seed pilot：V-FFT-Dense 与 V-DPCA-Dense 各 37,345 参数、12,800 updates、有效 batch64。其 L3 recalibrated CPI-Pfa 0.01 pilot 中，V-DPCA 相对 B3 的 −10/0/+10 dB correct-associated Pd 差约 `+0.071/+0.568/+0.934`，但 −10 dB Joint 差仅 `+0.0007`，all-H1 Doppler RMSE 约 266 Hz；UFFT−B1 的 −10 dB Pd 差仅 `+0.0013 [0,0.0033]`，Range ratio 上界 1.1215。V2 是 pilot，不能替代 V3 独立 gate，也没有用来改 V3 阈值或 checkpoint。

V3 第一次执行在 CAL memmap 阶段技术失败；失败记录保留，重放的唯一区别为显式 ext4 scratch 位置，不改变科学 contract。按 V1 amendment guard 接受的准确 runner hash和原身份从 batch 1 重跑，最终 H0-CAL/H0-VER/H1-DEV 全部完成。没有新训练或模型选择。V3 的 primary UFFT migration gate 结果为 **FAIL**；V-DPCA-Dense 的次级匹配机制比较具有检测关联增益，但失败/薄弱的低 SNR Joint 与 Doppler 参数表现阻止其成为完整任务候选。完整 V3 证据在 [V3 分析](../../experiments/D2-A-R7-UV/V3/analysis.md)、[运行记录](../../experiments/D2-A-R7-UV/V3/evaluation_run.json) 和 V4 表格。

## 第六章：复杂场景结果

L1 阈值迁移到 L3 时，分数尾部发生变化；V2 的 L3 pilot 已显示 pooled cell-Pfa 可从迁移时的约 `0.030–0.126` 偏移，经独立 L3 校准后 pooled cell-Pfa 回到约 0.01，但条件间仍有差异。V3 把三种工作点来源分开：L1_TRANSFER 仅作转移诊断；L2_RECALIBRATED 用 L2 CAL 拟合，应用于 L2 VER 并作为 L3 外推诊断；L3_RECALIBRATED 才是 L3 primary operating point。不得把重新校准后通过 pooled CPI 区间误读成 L1 可直接部署迁移。

V3 L3 recalibrated CPI-Pfa 0.01 下六种方法的 H0 pooled exact interval 均含 0.01；例如 B1 `[0.005161,0.013453]`、U-FFTDense `[0.006729,0.013585]`、V-DPCA `[0.006253,0.014907]`。条件 CPI-Pfa 仍分层：V-DPCA 九格范围 `0.00537–0.01880`，B1 为 `0.00659–0.01025`，U-FFTDense 为 `0–0.02563`；pooled pass 不意味着每场景/SNR 等 Pfa。cell-Pfa 工作点、候选数量与 CPI event 的完整数据见 [表 B](../../experiments/D2-A-R7-UV/V4/table_B_detection_by_method_workpoint_snr_scenario.csv) 和 V3 H0 表。

在 L3 −10 dB，V-DPCA-Dense 宏平均正确关联 Pd 为 `0.07145`，Joint 为 `0.00016`；0 dB 为 `0.57259/0.02620`，+10 dB 为 `0.93587/0.22770`。低 SNR gain 由 separated 场景驱动：其 Pd `0.20947`；near_clutter_edge `0.00488`；partial_overlap `0`。即使正确关联输出出现，连续频率误差也可能使 Joint 失败：−10 dB separated all-H1 top-score Range/Doppler RMSE 为 `7.27 cells/432.53 Hz`。此值是 threshold-free top-score 分母，检测子集和正确关联子集另列，不可互换。

V-DPCA 对 B3 与匹配 V-FFT 的成对关联差及区间显示其 dense readout/DPCA 机制有证据，但不是对所有场景的统一提升。V3 的 L3 图为预先保留的 outcome-selected 示例：一张 separated 下 DPCA hit/B3 miss、一张 separated 的 DPCA 典型 miss、一张 partial-overlap 的 DPCA miss；这些图用于展示错误形态，不作为频率或场景 prevalence 样本。

## 第七章：传统、学习与混合处理比较

本轮保留传统 B0、B1、B3 的自然任务边界。B1 是 CA-CFAR 检测参考；B3 是独立校准的 DPCA + native FFT 峰值物理参考；共同 4× FFT/频率细化承担连续参数估计。V-FFT-Dense 与 V-DPCA-Dense 共享 readout、初始化、样本和预算，因此是 fixed feature-map 对比。相对 B3 的区别包括 learned dense readout，而非只改变一个标量阈值。

检测层面，U-FFTDense 在 L1 的低 SNR pooled CPI 工作点胜过 B1；此差异未迁移到 V3。DPCA Dense 在 L3 recalibrated 工作点大幅提高 association，但 −10 dB Joint 近零、partial-overlap 无 association，显示检测增益没有解决连续 Doppler/目标–杂波重叠。U 和 V 的 low-SNR performance 不能脱离各自独立阈值来源比较。

U6 的 score+postprocess 计时（ms/CPI）：B0 `0.3381`，B1 `1.0384`，U-RawDense `0.6325`，U-FFTDense `0.8394`。V3 对应值：B0 `0.2823`，B1 `0.9848`，B3 `0.2896`，U-FFTDense `1.0186`，V-DPCA-Dense `1.1306`，V-FFT-Dense `1.1503`。这些是 AISAR RTX 3050 Laptop `cuda:0` 的阶段工作负载计时；包含学生输入搬运、方法 score/front end 和候选/阈值/参数处理，但不含共享仿真生成、磁盘 I/O 和完整系统时延。U6 与 V3 的 workload 分布不同，跨阶段数值不应做速度排名。当前证据不支持“学习式全链更快”，只能报告阶段内实测成本；完整系统 latency 为 NOT_MEASURED。

## 第八章：对知识蒸馏研究的意义

U 与 V 新学生均为 truth-only；此路线没有教师响应训练、KD 对照或教学收益试验。U6 显示 truth-only FFT Dense 在受限 L1 工作点确有实际任务收益，V3 则显示其跨静止杂波迁移未通过。DPCA Dense 在 V3 的 detection association 增益提供了可研究的候选表示，但不是教师质量通过：低 SNR Joint/连续 Doppler和 partial-overlap 表现差，且当前单 seed、单 CNR/几何。

B1/B3 可作为传统 task baseline 和潜在知识候选，不能因“物理方法”或分数图来源而自动视为好教师。应分别审查 hard candidate/label 的 false output、target-near/association 和连续参数误差，以及 soft score map 与物理真值/难负例的定位和排序关系；物理真值、教师硬标签、软响应、真值辅助窗口和可靠性权重必须分开保存。若教师在困难子组本身不可靠，任何学生收益都不能归因于可靠教学。

目前没有证据表明学习完整谱图优于局部候选知识，也没有证明知识蒸馏优于 matched truth-only。下一阶段若获批，应先对 B1、B3 及可能的 Dense score 候选做独立 teacher-output quality audit；只有存在通过预注册 H0、关联、连续参数和分层稳定性保护的教师知识，才进入一个最小匹配教学试验，含 truth-only、单一 teacher-knowledge、必要 truth-assisted control。不得直接开始 KD 或教师可靠性搜索网格。

## 第九章：主要研究结论

### 9.1 已证实、反证、部分支持与未验证

| 假设/主张 | 结论 | 证据与边界 |
|---|---|---|
| H-U1：当前 Raw-IQ Dense 实现能带来有任务价值的 L1 统计 | **未支持** | RawDense−B0 −10 dB correct-associated Pd=`−0.15283`，95% CI 完全小于 0。仅否定本实现/seed/protocol，不否定所有 Raw-IQ 架构。 |
| H-U2：固定 FFT 表示 Dense 学习器可产生有效统计 | **部分支持** | L1 UFFT 相对 B1 主端点与 pooled H0/参数/Joint gate 通过；V3 UFFT→L3 gate 失败。FFT 输入和结构不同，表示本身的因果贡献未识别。 |
| H-V1：学习检测 + 传统精估计可改善 Joint 且守住参数 | **部分支持** | L1 Joint 主增益和 all-H1 ratio 通过；检测后 subset 误差较差，V3 迁移 Pd 与 Range guard 未通过，DPCA Dense 的低 SNR Joint 近零。 |
| H-V2：学习可利用静止杂波改善低 SNR，且虚警可能失稳 | **部分支持** | V3 DPCA Dense 在 recalibrated L3 对比 B3/VFFT association 有配对增益，分层 H0 CPI-Pfa 有差，场景异质且参数/Joint未充分解决；不支持 UFFT迁移。 |
| 教师知识能在 truth-only 之外提高最终任务 | **尚未验证** | R7-U/V没有训练 KD student；历史 R5/R6 教学结果没有证明当前新知识来源有效。 |
| `Pfa_cell=10⁻⁶` 或完整系统实时性 | **尚未验证** | 样本量和全链计时不足；本轮没有正式 1e-6 qualification 或真实系统运行。 |

### 9.2 当前最强方法与主要瓶颈

按受测条件，L1 −10 dB、pooled CPI-Pfa 0.01 的最高 correct-associated Pd 是 U-FFTDense；此结论限于 L1 单 seed开发数据。V3 L3 recalibrated 下，V-DPCA-Dense 的关联检测强于受测对照，但其低 SNR Joint、连续 Doppler和 partial-overlap 问题显著；不存在一个通过全部 L1/L3/条件稳定/连续参数门的通用最强模型。主要瓶颈是 H0 条件尾部与 target/clutter spectral overlap，以及连续 Doppler 精度，而不是缺少单一更大的 CNN。

内部建议：**REFINE** 总体研究路线。继续总纲所规定的任务级检测/估计问题，但优先验证教师候选输出质量及知识是否可教，再立新 protocol。保留所有冻结失败，不进入当前 V-A 的额外训练/搜索。独立 ChatGPT 最终审查尚待本结果包提交后提出，本报告不替代其四层审查和裁决。

## 第十章：下一阶段计划

**唯一建议优先任务：** 对潜在教师输出做 pre-KD 任务正确性与知识价值审计。此建议基于 V3 的结果，不属于已冻结或已运行的实验。

建议新协议在任何生成数据前固定一个最小 audit：候选知识源限于 B1、B3 与 V-DPCA-Dense 当前冻结输出；在全新 scene IDs 的 H0/H1 上覆盖 L3 三个 SNR × 三个可辨识场景，并保留 L2 H0 作为跨层级压力项。评估 H0 cell/CPI false event、候选数、target-near、correct association、Range/Doppler 连续误差、Joint，以及 soft map 在真目标窗口和匹配 hard-negative 区域的分层排序/定位。物理真值、教师输出、学生目标不可混淆。校准、验证、开发集分离，阈值只用 CAL，H1 不调 teacher 或 selector；方法/统计门需在协议中先冻结。

最小可证伪解释：若没有任何候选知识源能同时维持注册 H0 保护、困难子组任务正确性、连续 Doppler/Range 保护和稳定的 truth-aligned 输出质量，则停止当前候选教师/KD路线，不训练学生。若候选通过，再单独授权一个 matched truth-only、teacher-knowledge、必要 truth-assisted control 的教学实验；相同学生、训练 ID/seed、optimizer updates、有效 batch、样本暴露、checkpoint 规则和 H0/H1 splits，以 Joint 为主端点并保护分层虚警和参数误差。教学收益门槛需在该新协议内预注册，不从本轮结果回填。不得在审计通过前启动 KD、多 seed 搜索或 final blind。

## V4 综合表格

- [表 A：方法、训练和关键指标](../../experiments/D2-A-R7-UV/V4/table_A_method_training_and_key_metrics.csv)
- [表 B：方法 × 工作点 × SNR × 场景检测与虚警](../../experiments/D2-A-R7-UV/V4/table_B_detection_by_method_workpoint_snr_scenario.csv)
- [表 C：分母分开的连续参数误差](../../experiments/D2-A-R7-UV/V4/table_C_continuous_parameter_errors_by_subset.csv)
- [表 D：训练、评分、后处理与成本边界](../../experiments/D2-A-R7-UV/V4/table_D_training_and_full_chain_costs.csv)
- [表 E：研究假设与证据矩阵](../../experiments/D2-A-R7-UV/V4/table_E_hypothesis_evidence_matrix.csv)
- [V4 汇总验证与来源摘要](../../experiments/D2-A-R7-UV/V4/summary_validation.json)
- [V4 图表清单](../../experiments/D2-A-R7-UV/V4/figure_manifest.csv)

V4 表 A/B/C/D/E 行数为 22/522/522/10/4。表 B 将 U6 L1 和 V3 L2/L3 三种阈值模式合并；表 C 明确区分 all-H1、detected-H1、target-near、correct-associated 与 Joint 五种 denominator。V3 H1 scene table 共 110,592 行，未用生成图代替分层数值。

## 论文级图表（15 幅）

### 图 1：整体算法流程

![整体算法流程](../../experiments/D2-A-R7-UV/V4/figures/figure_01_overall_pipeline.png)

### 图 2：Raw-IQ Dense 结构

![Raw-IQ Dense 模型结构](../../experiments/D2-A-R7-UV/V4/figures/figure_02_raw_iq_dense_architecture.png)

### 图 3：FFT Dense 结构

![FFT Dense 模型结构](../../experiments/D2-A-R7-UV/V4/figures/figure_03_fft_dense_architecture.png)

### 图 4：Dense CUT 与物理 RD 网格

![Dense CUT 网格](../../experiments/D2-A-R7-UV/V4/figures/figure_04_dense_cut_grid.png)

### 图 5：H0 校准与独立验证

![H0 CAL 与 VER](../../experiments/D2-A-R7-UV/V4/figures/figure_05_h0_cal_ver.png)

### 图 6：Pd–SNR

![Pd by SNR](../../experiments/D2-A-R7-UV/V4/figures/figure_06_pd_by_snr.png)

### 图 7：Range RMSE–SNR

![Range RMSE by SNR](../../experiments/D2-A-R7-UV/V4/figures/figure_07_range_rmse_by_snr.png)

### 图 8：Doppler RMSE–SNR

![Doppler RMSE by SNR](../../experiments/D2-A-R7-UV/V4/figures/figure_08_doppler_rmse_by_snr.png)

### 图 9：Joint Success–SNR

![Joint success by SNR](../../experiments/D2-A-R7-UV/V4/figures/figure_09_joint_success_by_snr.png)

### 图 10：H0 虚假候选分布

![H0 false candidate distribution](../../experiments/D2-A-R7-UV/V4/figures/figure_10_h0_false_candidate_distribution.png)

### 图 11：L1 距离–Doppler 检测示例

![L1 range-Doppler detection examples](../../experiments/D2-A-R7-UV/V4/figures/figure_11_l1_rd_detection_examples.png)

### 图 12：L3 杂波命中、一般错误与失败示例

![L3 clutter examples](../../experiments/D2-A-R7-UV/V4/figures/figure_12_l3_clutter_examples.png)

图中场景按结果选择，只展示错误形态；颜色为各方法 score 除以自身 H0-CAL 阈值，不是跨方法绝对分数比较。

### 图 13：V3 配对差异与置信区间

![V3 paired comparisons](../../experiments/D2-A-R7-UV/V4/figures/figure_13_v3_paired_comparisons.png)

### 图 14：实测工作负载成本与低 SNR 端点

![Cost versus detection](../../experiments/D2-A-R7-UV/V4/figures/figure_14_cost_vs_detection.png)

横轴按面板标明 stage-specific score+post 工作负载；不显示完整系统延迟，也不跨面板做硬件/分布不匹配的速度排名。

### 图 15：研究路线与证据闭环

![Evidence route](../../experiments/D2-A-R7-UV/V4/figures/figure_15_evidence_route.png)

## 可复核路径与范围

结果主目录为 `experiments/D2-A-R7-UV/`。协议与决策证据：`master_protocol.md`、`decision_rules.json`、`U0–U6/`、`V0/DECISION.json`、`V1/protocol.md`。模型源码：`src/radardistill/students/d2a_r7uv.py`；训练源码：`src/radardistill/training/d2a_r7uv.py`；训练和评估入口：`scripts/train_d2a_r7uv_u.py`、`scripts/run_d2a_r7uv_u_eval.py`、`scripts/train_d2a_r7uv_v.py`、`scripts/run_d2a_r7uv_v_eval.py`。汇总构建器：`scripts/build_d2a_r7uv_u6.py`、`scripts/build_d2a_r7uv_v3_tables.py`、`scripts/build_d2a_r7uv_v4_package.py`。执行命令和具体 manifest/checkpoint SHA 以 U4/U5、V1/V2/V3 `environment.json`、`*_run.json` 与 checkpoint manifests 为准。V3 summary 的 `run_git_commit` 指向执行代码基准；最终结果包 SHA 由独立 review request 固定。

适用范围仅为当前 synthetic D2-A 单目标、静止杂波、CNR=20 dB、规定三类 L3 几何、单训练 seed 的开发评价。未验证真实回波、时变/非均匀杂波、多目标、跨硬件完整成本、跨 seed 泛化、final blind 或 `Pfa_cell=10⁻⁶`；不得推广到全部 CNN、Raw-IQ 学生或 GMTI 工程链。
