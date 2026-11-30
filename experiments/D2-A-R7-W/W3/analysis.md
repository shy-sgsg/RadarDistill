# W3：传统参考与候选教师资格审查

## 判定框架

本阶段把“参考可比较”“物理分量正确”“教师输出有任务相关软信息”和“学生最终任务得到增益”分开。任何一个局部通过都不能替代完整资格链。机器可读结果见 [`teacher_qualification_matrix.csv`](teacher_qualification_matrix.csv)、[`historical_kd_evidence.csv`](historical_kd_evidence.csv) 和 [`reference_applicability.csv`](reference_applicability.csv)。

## 传统参考适用性

R7-D 的 FFT/CA-CFAR、插值参考在同一 L0/L1 无杂波场景上按每个 SNR 独立阈值比较，适合描述该基准下的检测和参数差距；R7-D 没有 dense CUT 输出，`Pfa_cell` 不适用，亦不能推导未知 SNR 固定阈值或 `1e-6` 资格。profile-ML 是连续参数数值参考，只处理每 SNR 预先指定的 256 个 H1，没有检测阈值。R7-B 只支持声明的合成共址发射几何下的 DPCA 时移、差分和数值一致性；纯噪声差分功率增加 3.010 dB，不能称为噪声抑制，也不构成 B3 检测器或教师资格。

R3 T1/T2 归一化统计量在某些可辨识 H1 条件中任务能力较好，T1 是更有前景的后续候选，但两者均未通过冻结的固定阈值 G2。其物理尺度不变性与 H1 保护不能覆盖 G2 失败。R5-C 的 G4 通过是软图知识质量门，与阈值检测器资格不同。D2-A-T001 在软图审计前因 G1/G2 失败停下。R7-D/APX15 的历史文件不是当前静止杂波输入域的合格教师证明；外部 7kg 包没有在 W 中运行，输入契约和源资格仍不匹配。

## 逐候选资格结论

- **APX15DopplerTeacher（D1）** 是目前唯一具有冻结盲测学生转移正证据的历史教师来源：D1 的 C 联合软监督、D 渐进蒸馏在三训练 seed 的 final blind 主 J 规则下均通过。但教师只复用了 APX15 FFT 子链；D1 G3 未通过，低 SNR 检测与高 SNR Doppler 精度仍有差距，场景只有单目标复 AWGN。该证据支持一个 D1 范围内的研究假设，不等于当前 D2-A static-clutter teacher 或生产链资格。
- **R3 T1/T2** 有独立 H0 和可辨识 H1 的候选统计量证据，但固定阈值 G2 失败，不能称为已选教师。
- **R5-C K1/K3/K2-local** 的 response-quality G4 通过，K3 相对 K1 的定位有小幅提升；其最难 partial-overlap / 0 dB 定位仅 2.1–4.1%。K2-local 的归一化口径与 K1/K3 不同，峰位置继承 K3，且置信 AUC 未校准。接下来的匹配教学 pilot 中 T1/T2 未达到学生收益门，四臂 C3 虚警均超过 0.10。
- **D2-A-E002 K2** 的信息隔离、数值和尺度审计通过，因此 C 臂获准执行；这只说明试验前件可复核。困难格定位 4.71%、target-window lift 0.000673；匹配 C−B 的 student Joint gain 区间跨零，所有学生最差分层虚警门失败。
- **R6-G K3→CE-TCN** 结果没有支持当前知识内容带来最终任务收益；T1 没有超过 T0，更低于 truth-assisted T3。C3 六格虚警也失败，困难格 K3 定位为 4.88%。
- **D2-A-T001 ACE×AMF** 在教师质量评价前已因 G1/G2 失败，故其 soft response 仍是未评价，不可把“不运行”写成“软图无信息”。
- **V-DPCA-Dense** 为 truth-only 学生。它的局部 association 增益不是蒸馏或教师证据。

## 历史蒸馏证据及其含义

D1-E001 提供一条真实的窄范围正证据：C 和 D 的预注册 final blind 联合参数指标 J 的 paired CI 均完全低于 0，且三个 seed 方向一致；D 的平均改善约 7.6%，但效果量受到 seed 1 明显影响。该结果不显示更快达到真值验证目标，也没有通过 D1 传统竞争 G3。后续复杂含义是：某种有噪教师响应在一个单目标 AWGN 任务上能让 J 小幅变好；它没有证明不同教师、静止杂波、低虚警操作或所有学生都能获益。

随后更贴近当前 D2-A 语境的研究没有复制该收益：E002 的 K2-local 对课程真值臂无 G5 信号；R5-C teaching 的 K3/K2-local 主任务差都为负且未到收益门；R6-G 的完整 K3 教学没有改善最终 Joint，并低于 truth-assisted 对照。T001 在前置门失败后没有审查软图或运行学生。U/V 全部 truth-only。因此现有证据支持“蒸馏收益依赖教师质量、困难条件和知识形态，需再检验”这一可证伪问题；不支持把知识蒸馏作为当前无条件主线，也没有通过资格链的当前 D2-A static-clutter teacher。

## 已支持与未支持的解释

证据支持：教师知识错误会高度集中在部分重叠、低 SNR 子组；总体 response-quality 或总体 Pfa 不能代表困难格；固定阈值、连续 Doppler 和完整 Joint 约束能淘汰只在一个中间指标上有提升的候选；至少一个 D1 teacher/student 配置曾有最终任务 J 收益。

尚未证明：R3 静止杂波阈值失败的单一根因；更大模型或不同架构可解决它；K2-local 的置信分数经校准后能可靠定位学生负迁移；D1 的蒸馏收益可转移到 D2-A；R7-B 理想 DPCA 结果代表真实平台；局部 association 增益能在低 SNR 转化为参数估计/Joint。不得把上述未证解释写成已知瓶颈或未来方案结论。

## W3资格裁决

**当前 D2-A 静止杂波域：没有候选教师完成“独立 H0 运行资格 + 困难子组任务/连续参数保护 + 独立 matched student transfer 增益”的完整链。** APX15 的 D1 历史正结果单独保留为窄范围例外。当前 K3/K2-local 内容分支与 ACE×AMF 候选均停止；R3 T1 只作未通过 G2 的开发候选；R7-B 只作为物理 component evidence。W4 将据此判断研究总体是否继续、具体蒸馏主线是否收缩。
