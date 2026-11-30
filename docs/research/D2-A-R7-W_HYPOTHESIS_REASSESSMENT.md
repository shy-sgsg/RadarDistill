# D2-A-R7-W 研究假设再评估

**日期：** 2026-11-30

**审查范围：** 逐项保留 ASSUMPTION_REGISTER 的57项既有编号、原假设与原记录；没有另造重复假设。完整原字段、W复核状态、证据范围、路线影响和来源见 [W4假设证据矩阵](../../experiments/D2-A-R7-W/W4/hypothesis_evidence_matrix.csv)。

## 重点假设状态

| 假设 | W复核状态 | W证据与范围 | 路线影响 |
|---|---|---|---|
| H-KD-001 | SUPPORTED（仅D1） | D1-E001 C/D 通过冻结 final-blind J；当前 D2-A K2/K3 未复现收益 | 保留历史假设，不能外推或授权当前KD |
| H-KD-002 | PROPOSED | 没有匹配学生对照证明局部知识优于全图响应；K2-local还改变归一化并继承K3峰位 | 保留未检验，不按response lift选型 |
| H-U1 | NOT_SUPPORTED（当前RawDense） | U6主关联收益差−0.15283，CI全低于0 | 停止当前候选，不外推所有Raw-IQ网络 |
| H-U2 | PARTIAL | U6 L1 UFFT主门通过，但条件虚警偏移；V3 L3迁移主门与range保护失败 | 保留L1有限结果；停止当前UFFT→L3路线 |
| H-V1 | PARTIAL | L1 Joint改善；DPCA低SNR关联收益未转为Joint | 不宣称跨条件完整任务成功 |
| H-V2 | PARTIAL | DPCA在L3某些场景/SNR提高关联；分层虚警与重叠困难格限制普遍迁移 | 保留机制观察，停止当前V-A扩展 |
| H-TEACH-002 / H-R7S-003 / H-TEACH-R6G-001 | NOT_SUPPORTED（限受测配置） | K3/K2-local质量门不等于最终学生收益；R5-C/R6-G教学门未通过 | 停止现有内容/权重/时机搜索 |
| H-TEACH-D2-001 | NOT_SUPPORTED（当前T001候选） | ACE×AMF前置G1/G2失败 | 停止该候选 |
| H-KD-D2-002 | INCONCLUSIVE | T001未评估soft-map质量或学生迁移 | 不把“未运行”解释为负知识结果 |
| H-R7B-001 | SUPPORTED（合成几何内） | DPCA物理/数值组件检查通过，不证明真实平台或完整任务 | 保持适用范围边界 |
| H-CLUTTER-002 | NOT_SUPPORTED（当前合取门） | pooled CPI区间覆盖不能推出条件分层稳定 | 现有阈值迁移主张不成立 |
| H-EFF-001 | INCONCLUSIVE | W无完整同硬件、同输入链路测时 | 不提出系统效率结论 |

其它假设在W中没有新的直接实验，状态及其历史支持、反证和停止条件均保留。W不是对57项假设重新做实验；全部原条目与逐项说明以矩阵为准。总纲v1.4不变。
