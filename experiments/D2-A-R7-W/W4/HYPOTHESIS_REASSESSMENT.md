# D2-A-R7-W 假设再评估摘要

机器可读矩阵 [`hypothesis_evidence_matrix.csv`](hypothesis_evidence_matrix.csv) 保留 ASSUMPTION_REGISTER 中全部 57 个假设的原假设、理论依据、支持/反证、未验证因素、最小可证伪实验、状态和审查日期，并增加 W 证据与路线影响。H-R6I-001 原表中公式含裸 `|`，矩阵以原始整行字段保留，并按有空格的列分隔符恢复九列，没有改写原登记表。

## W 直接复核的关键状态

- **H-KD-001：** 保持 `SUPPORTED`，严格限 D1-E001 冻结 AWGN 任务和规则。D1 C/D 在 final blind 的 J 终点通过；R5-C/R6-G/E002 不支持当前静止杂波 K2/K3 的教学收益。这不是普遍 KD 主张。
- **H-KD-002：** `PROPOSED`；局部响应优于全图响应尚无匹配学生证据。
- **H-TEACH-002 / H-R7S-003 / H-TEACH-R6G-001：** 保持当前配置下 `NOT_SUPPORTED`；K3/K2-local map质量门不能替代 student final-task gain。
- **H-TEACH-D2-001：** T001 ACE×AMF 冻结候选 `NOT_SUPPORTED`；但其软图质量在门失败后未评估，因此 **H-KD-D2-002 仍为 `INCONCLUSIVE`**。
- **H-U1：** 当前 RawDense `NOT_SUPPORTED`；**H-U2：** L1 有范围限定支持、L3迁移门失败，`PARTIAL`。
- **H-V1/H-V2：** `PARTIAL`；U6 L1有有限Joint收益，V-DPCA在L3有局部关联提升，低SNR完整Joint和场景一致性不足。
- **H-R7B-001 / H-R7D-001 / H-R7S-001：** 保留各自合成物理组件或无杂波比较范围内的支持，不扩展到真实平台或cell级低虚警。
- **H-R7S-002 / H-R7A-001：** 单元级与CPI级事件定义边界有支持；`Pfa_cell≈1e-6`仍 `NOT_VERIFIED`。
- **H-CLUTTER-002：** 固定阈值稳定迁移当前合取门未支持； pooled interval coverage不能推出条件分层稳定。

除以上聚焦评估外，其余登记状态在 W 中没有新直接实验检验，继续保留原证据、状态、范围和停止条件；完整逐项映射见 CSV。

## 解释边界

矩阵不是对 57 项假设重新做一次实验；只有 W0–W3 的直接证据覆盖到的假设才给出 W 结果更新。没有新证据的假设保留原审查状态，避免把相关实验或阶段结论强行迁移到未测试问题。任何总纲修改需求都未形成，本阶段不改总纲。
