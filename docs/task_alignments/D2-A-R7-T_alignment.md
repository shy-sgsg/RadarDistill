# D2-A-R7-T 任务对齐

## 研究目标与问题

本阶段服务于《研究总纲》v1.4 的 GMTI 目标检测与参数估计目标：在进入新一轮学生或知识迁移研究前，建立一个可从复数 IQ 映射到真实距离—Doppler 检测单元的 dense score 接口，并以独立 H0 数据测量单元级虚警、CPI 虚警和候选输出；同时用 H1 开发数据检查检测、距离、Doppler 与联合任务是否受损。

核心问题是：当前 RadarDistill 是否能够在明确物理 CUT、有效分母、独立 H0 划分和冻结阈值的条件下，公平测量 FFT 与一种局部归一化参考的有限工作点表现？这条评价链是否足以支持下一步研究学习式 dense 检测或物理—学习混合处理？

## 假设

- H1：B1 非相干三通道功率图与原生 32×130 物理网格一一对应；接口能分别表达 CUT 超阈、局部峰值候选和 CPI 存在性。
- H2：局部 CA-CFAR 分数能降低原始 FFT 功率对 H0 噪声幅度尺度的敏感性；这是一项待检验比较，不预设其成立，也不预设其 H1 能力更强。
- H3：在冻结的 H0 calibration/verification 和场景聚类统计下，10^-2 与 10^-3 两个有限工作点可以被实测并报告适用范围；这些结果不构成 10^-6 资格。
- H4：相同 L1 H1 场景上的 FFT 检测、四倍零填充 Doppler 细化及参数专用 profile-ML 能给出可比较的连续参数误差；profile-ML 不获得检测/Pd/Pfa 资格。

## 证据与优先理由

R7-S 审计确认历史结果没有数值型 Pfa_cell 资格，旧检测接口只提供 CPI 峰值而没有逐 CUT 分数图；R7-E 的局部 CFAR 尚未按物理 CUT 与独立 H0 统计协议运行。R7-D 的 no-clutter paired evaluation 已明确从 D2-A 生成批次中抽取 noise_iq 与 target_signal_iq，因此可复用现有仿真及已审查的 B1 FFT、H0 指标函数，而无需训练模型或引入新数据生成器。R7-S 已将 dense CUT/独立 H0 评价列为当前唯一优先建议。

## 本阶段决策影响

结果将决定 G5 对 10^-2/10^-3 有限工作点的证据等级，并判断是否支持继续建立学习式 dense CUT 检测器、转向物理前端加学习判决、改进教师，或先做其他路线。局部峰值输出、Pfa_cell、Pfa_CPI、候选率和 H1 任务指标将分别解释；不把任何一个统计单位替换成另一个。

## 冻结范围与实现选择

- 使用现有 D2-A E001 配置：3 通道、130 脉冲、32 距离 bin、PRF 1300 Hz；数据为无杂波复 AWGN H0 及匹配的 no-clutter target+noise H1。
- CUT 是未经 Doppler 零填充的每个距离 bin 与每个原生 Doppler FFT bin。距离轴同时记录 cell 索引和 `axis_start_m + index * range_cell_m`；Doppler 轴为 `fftshift(fftfreq(130, 1/1300))`，范围 [-650, 640] Hz，频率误差按 PRF 回绕。
- FFT 参考复用 B1：逐通道慢时间 FFT、功率后跨通道求和。全 4160 个 CUT 有效。
- 单一局部参考为 CA-CFAR：在 B1 功率图上使用 range half-width 4、Doppler half-width 8 的外矩形，排除 range/Doppler guard half-width 各 1；Doppler 周期回绕、range 不回绕；每个 interior CUT 有 144 个训练单元，range index 4–27 共 3120 个有效 CUT。分数为 CUT 功率除以参考均值。双方皆为零时分数为 0；参考功率为零而 CUT 为正时分数饱和为最大有限 float64，防止无噪声诊断产生非有限值。
- 超阈采用严格 `score > threshold`；候选是有效超阈单元中的 3×3 局部峰，range 边界不回绕、Doppler 边界周期回绕，平分峰按最低物理扁平索引保留一个。CPI 检测单独定义为至少一个有效 CUT 超阈；候选率单独按局部峰候选计数。
- 全局阈值由三种等量 H0-CAL 条件混合分布的 `higher` 分位数计算；条件已知诊断阈值逐 SNR 校准。两种模式都使用 H0-CAL，H0-VER 只验证，H1 不参与阈值选择。
- 每个 SNR（-10/0/10 dB）固定使用 H0-FIT 2,048、H0-CAL 8,192、H0-VER 16,384、H1-DEVELOPMENT 2,048 CPI。正式 seed 基址使用 20,261,126,000,000 起的四个相隔 1,000,000 的块，三 SNR 子块相隔 25,000；预检使用的 8.5e9 seed 与正式块不重叠。
- 通过 H0-FIT 测量原生 FFT 与 CA-CFAR 图的相邻 Doppler/range 分数相关；拟合数据不用于阈值或检测器选择。记录按 chunk 独立 seed 和唯一 scene ID 审计生成独立性假设。
- H1 目标关联固定为 range 误差不超过 1 cell 且 PRF-wrapped Doppler 误差不超过 20 Hz。报告任意单元超阈、任意候选、最高分阈值候选、目标附近候选及最高分候选的联合成功；全 H1 参数误差用无阈值的最高分地图位置作估计器，检测命中子集另行报告，避免只报幸存样本。
- profile-ML 在全部相同 H1 场景上作参数专用参考；没有检测输出时 Pd/Pfa 记 `NOT_APPLICABLE`。
- 本地预检已覆盖三个 SNR 各 32 个 CPI：生成器为 0.0083–0.0122 s/CPI，B1 FFT 为 0.00022–0.00042 s/CPI；profile-ML 8 CPI 用时 0.224 s。86,016 CPI 主预算可在 CPU 上完成。运行环境无可用 CUDA driver，实验明确记为 CPU。

## 成功、失败与停止条件

成功意味着物理轴/mask 与 score map 通过定向数值测试，H0 四类 split 和场景身份互斥且可复现，阈值冻结后独立 verification 产生分母明确的 pooled、逐 SNR、CPI、candidate、random-CUT 与 fixed-CUT 结果，并对 H1 报告全部样本与命中子集的估计误差及联合成功。有限工作点以预先指定区间和阈值迁移结果判定；不把探索性结果扩大到 10^-6、真实系统、复杂杂波或完整工程教师资格。

失败包括轴/事件映射错误、数据 split 重叠、阈值受 H1 或 verification 影响、score 数值不稳定、独立验证不能支撑预设有限工作点、或检测改善伴随 H1 任务退化。失败结果保留并据此判为 REFINE/REDIRECT/STOP，不修改冻结定义追溯通过。若局部方法出现实现问题，仍完成 FFT 与不受影响的统计工作；只在实现证明物理分数不可定义或资源确实不支持已预检预算时停止对应支线。禁止训练学生/KD、生成 final blind、开展千万级资格试验、读取私有软件包、改生产链或修改研究总纲。


## 实测结果与路线收尾（2026-11-26）

- 冻结 v1.1 下完成 86,016 个唯一 L1 CPI；G0–G4 通过，G5 有限工作点已刻画，G6 H1 任务已测量。结果文件在 `experiments/D2-A-R7-T/`，完整阶段报告在 `docs/stage_reviews/D2-A-R7-T_review.md`。
- CA-CFAR global 1e-2/1e-3 pooled cell Pfa 分别为 0.010005（95% CI [0.009990,0.010020]）和 0.0009952（[0.0009901,0.00099999]）；fixed-CUT 家族上界仍高于 nominal。Raw FFT 的 pooled 门限掩盖 −10 dB 过虚警和高 SNR 零事件。
- H1 在低 SNR 出现 Pd 高而 target association / Joint 低的缺口；支持提出一个新 protocol 来测学习式 Dense CUT 候选/关联，但本阶段不含学生训练或 KD 授权。
- 单一主裁决为 CONTINUE（限下一项有界实验设计）；`Pfa_cell=1e-6`、复杂杂波、真实数据和蒸馏收益仍未验证。研究总纲 v1.4 未修改。
