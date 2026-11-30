# D2-A-R7-W 指标语义核验

**日期：** 2026-11-30

**范围：** 仅复核冻结的 U5/U6、V3 逐场景输出与评价实现；未重新运行模型、阈值或参数估计。

本文件将检测、候选关联、连续参数估计和联合成功分开解释。逐项定义、分子/分母、空输出处理、包含关系及源字段见 [13项机器可读指标登记表](../../experiments/D2-A-R7-W/W1/metric_definition_registry.csv)；事件四象限计数见 [事件一致性汇总](../../experiments/D2-A-R7-W/W1/event_consistency_summary.csv)。

| 指标 | 事件或估计量 | 分母 | 与其他指标的关系 |
|---|---|---|---|
| Any-candidate Pd | 至少有一个过阈值局部峰 | 全部 H1 | target-near、correct-associated、Joint 均蕴含检测；反向不成立 |
| Target-near recall | 候选集中存在原生距离误差≤1格、PRF回绕 Doppler 误差≤20 Hz 的候选 | 全部 H1 | 蕴含 any-candidate；不保证该候选是最高分输出 |
| Correct-associated Pd | 最高分过阈值峰的原生格位置同时通过距离和 Doppler 门 | 全部 H1 | 使用离散峰坐标；与连续估计 Joint 互不包含 |
| 原生格误差 | 被选离散峰相对物理真值的距离、回绕 Doppler 偏差 | 有输出的 H1 | 不等于后续连续参数误差；空输出未定义 |
| 连续距离 / Doppler 误差 | R7-T top-score 连续细化；Doppler 按 PRF 回绕 | 明确标注的样本子集 | all-H1 top-score 是阈值无关诊断，不代表空输出情况下真的发出估计 |
| Joint success | 有检测且连续距离误差≤1格、回绕 Doppler 误差≤20 Hz | 全部 H1 | 必须由检测和连续估计同时通过；不蕴含原生 correct-associated |
| Null output | 无过阈值候选 | 全部 H1 | 与 any-candidate 互补；必然不是 Joint 成功 |
| 参数误差子集 | all-H1、detected、near-candidate、correct-associated、Joint 分别计算 | 各自筛选后的样本数 | 子集分母不同；Joint 子集被成功门截尾，不能单独作为误差质量证明 |

事件复核确认 U5 U-RawDense 在 CPI-Pfa 0.01、−10 dB 的 2,048 个 H1 中：两事件皆有 35，仅 correct-associated 有 0，仅 Joint 有 197，两者皆无 1,816。即正确关联率 1.71%，Joint 为 11.33%。这符合指标定义，不是程序必然错误：correct-associated 检查所选原生离散峰，Joint 检查 R7-T 连续细化结果；两种门可能因插值误差而方向不同。不得把它们画成严格递减的“检测—关联—估计”成功漏斗。

V3 DPCA 的 −10 dB 三个场景合计 N=6,144 时两事件交集为 1、仅 correct-associated 为 438、仅 Joint 为 0、两者皆无为 5,705；0 dB 有交集161、仅关联3,357；+10 dB 有交集1,399、仅关联4,351。该反例同样显示关联通过不代表连续 Joint 通过。

历史汇总中把正确关联率与 Joint 直接当作包含关系或共同分母的表述已列在 [报告修订记录](../../experiments/D2-A-R7-W/W1/report_corrections.md)。冻结 metrics 未修改。
