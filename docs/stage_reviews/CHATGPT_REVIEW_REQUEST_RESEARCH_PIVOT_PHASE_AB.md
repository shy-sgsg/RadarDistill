# RadarDistill Phase A–B 最终独立审查请求

请首先核对并读取固定结果提交 `42fc42039ff5c6b4e4ebc7f2b29b7bff47cfbb89` 中的 [`docs/RESEARCH_CHARTER.md`](../RESEARCH_CHARTER.md)，按该版本正式总纲 **v1.4**（本次修订日期2026-11-26）理解RadarDistill的研究使命、总体目标、核心科学问题、边界和长期路线。然后再读取独立拟稿 [`docs/research/pivot_phase_ab/RESEARCH_CHARTER_v1.5_DRAFT.md`](../research/pivot_phase_ab/RESEARCH_CHARTER_v1.5_DRAFT.md) 和逐项对照；**v1.5只是未批准提案，不是本项目正式总纲，也不授权Phase C–G。** 请按同一提交SHA读取本文列出的报告、协议、代码和结果文件，不依赖对话历史，也不要从分支名推断结果。

## 审查基准

**结果提交 SHA：** `42fc42039ff5c6b4e4ebc7f2b29b7bff47cfbb89`
**工作区：** 结果提交完成时 `git status --porcelain` 为空；本审查请求自身在该结果SHA之后单独提交，不属于本次审查基线。
**阶段 / 实验：** 用户授权的Phase A历史证据重建、Phase B独立基础统计学习验证及B4裁决；E001首选UCI公开数据未运行，实际训练为合成非雷达回退。
**总纲：** `docs/RESEARCH_CHARTER.md`，版本1.4，建立日期2026-10-24，最近修订2026-11-26。
**本阶段对应目标：** 原总纲的可靠物理真值、强传统参考、独立评价与适用范围；本任务新增目标中重点触及失败机制诊断和样本/训练充分性（NQ1/NQ2）。不将民用合成任务结果映射为GMTI性能证据。
**对应科学问题及假设：** 旧Q1–Q10历史状态保留；新NQ1–NQ10与旧问题的对应、可证伪假设、指标和停止条件见`docs/research/pivot_phase_ab/new_scientific_questions.csv`。E001只对已知阈值生成器内的非线性学习及训练组数量变化提供有限观察，不回答物理结构、教师知识、不确定性迁移、域外可靠性或连续物理参数概率质量。
**预注册假设与判据：** 冻结84/18/18个完整run group划分、Logistic参考、两种MLP、三个种子、训练预算、checkpoint规则、指标与资源上限；主要指标为macro-F1，另报accuracy、类别召回、NLL、多分类Brier、10-bin top-label ECE和组级bootstrap区间。协议没有另设一个能据单一test分数晋级的固定性能门；B4综合考虑数据可用性、多个指标、区间、训练曲线与任务外推边界。详细门槛以`experiments/RESEARCH-PIVOT-PHASE-AB-E001/protocol.md`和`config.json`为准。
**希望审查的具体决策：** 判断Phase A–B证据链和范围限定是否可靠；评估B4 **REFINE** 是否合理；指出唯一值得优先开展的下一项工作及会使方向改变的可证伪证据。不要将此请求本身解释为Phase C–G授权。

## 训练、知识来源与统计边界

**模型与预算：** Logistic参数51；Small MLP参数323，结构`(16,)`；Medium MLP参数3,267，结构`(64,32)`。两个MLP均为ReLU/Adam，`learning_rate_init=1e-3`、`alpha=1e-4`、batch size 64；训练种子11、29、47；最多120 epochs、每epoch验证、20 epoch无新最好checkpoint则停止。Medium附加25/50/100%训练组量曲线。13次拟合共记录1,045个逐epoch曲线点，实际更新、样本暴露、best epoch、参数量、耗时及内存按每次fit记录于`metrics.json`。

**训练充分性与容量边界：** checkpoint按validation macro-F1、再按NLL、再按最早epoch选择。Small三次全数据运行均接近或达到120 epoch上限，验证NLL临近末期仍有改善，不能据此声称其容量上限。Medium在训练macro-F1/NLL上拟合更好，验证NLL更差；模型大小比较同时改变非线性结构和参数量，不能当成纯容量因果实验。图表包括实际train/validation曲线、验证侧参数量/训练组量图和单次test对比图。

**知识来源：** E001仅使用生成标签进行真值监督；没有教师硬标签、软响应、蒸馏臂或truth-assisted控制，也没有新教师资格实验。历史教师和学生证据分层审计见`docs/research/pivot_phase_ab/knowledge_transfer_audit.md`和`teacher_evidence_matrix.csv`；未测soft-map质量保持`NOT_EVALUATED`。

**测试边界：** 测试集为360周期、18个run group；冻结test在模型选择完成后只评估一次，保存结果涵盖13个checkpoint和1,000次run-group bootstrap。`metrics.json`记录`test_evaluation_count=1`；运行时guard `/tmp/RadarDistill-phase-b/E001/runtime/test_evaluation_manifest.json`也记录`COMPLETED`、count=1、13个预测模型。该guard和密封测试数据位于Git之外；不需也不得重新打开测试归档来复核已保存结果。

## 关键实际结果与边界

- 优先数据为UCI *Condition monitoring of hydraulic systems*（DOI `10.24432/C5CW21`，CC BY 4.0）。包未能取得：检索端点拒绝大于4,194,305 bytes的下载，本地`curl`不能连接配置代理`127.0.0.1:7897`。公开数据结果明确为 **NOT_RUN**，来源与阻塞见`source_manifest.json`。
- 合成回退包含2,400个周期、120个run group、4个传感器通道和16个固定摘要特征；标签由两个潜变量阈值规则生成。它是受控已知规则，不是观测设备数据。
- 测试macro-F1：Logistic `0.2214`；Small `0.6495 ± 0.0205`；Medium `0.6767 ± 0.0138`（MLP均为3个训练seed的均值±样本SD）。Logistic把所有测试样本预测成single类，stable与compound召回为零；低ECE不能单独表示概率质量好。
- Medium在25/50/100%训练run groups时的macro-F1均值依次为`0.5012 ± 0.0103`、`0.6036 ± 0.0221`、`0.6767 ± 0.0138`；三个训练seed均同序上升。此结果只针对该生成器。
- Small的均值NLL/Brier/ECE优于Medium，Medium仅宏平均F1点值略高；只有18个测试组，Small/Medium区间重叠，未注册配对差区间。训练曲线、容量/样本量曲线和结果分析共同限制模型排名与因果解释。
- **B4唯一裁决：REFINE。** 先获得可访问的真实公开非雷达测量数据，或另行冻结可区分目标机制的独立基准，再考虑提出Phase C方案。该裁决不修改v1.4，不采纳v1.5，不批准Phase C–G，不替代D2-A-R7-W主线的独立结论。

## 未运行、未验证和明确边界

- **UCI真实数据实验：NOT_RUN。** 包下载被检索端点大小限制拒绝；本地请求无法连接配置代理。没有本地UCI原始矩阵、训练或UCI结果；证据见`source_manifest.json`和冻结协议。
- **实测工业设备外部验证、跨域泛化：NOT_VERIFIED。** E001是人工生成任务，没有独立真实设备域。
- **教师/知识迁移及教师软响应质量：本轮Phase B未执行；E001无教师臂。** 历史阶段中T001未通过教师前置门后未评估soft-map知识质量，保持`NOT_EVALUATED`，不是负结果；见知识迁移审计和教师证据矩阵。
- **物理结构干预、连续物理参数概率估计、渐进学习、模型失配校准：NOT_RUN / NOT_EVALUATED。** 它们只出现在提案和后续设计，不是本轮结果。
- **GMTI真实回波、现役系统或生产链、`Pfa_cell=1e-6`、部署和完整处理链成本：本轮未执行或未验证。** 合成民用基准不提供这些结论；历史`Pfa_cell`状态按原协议保留。
- **历史R7-C缺失分析：仍缺失。** 证据清单注明缺失文件和可读参考，未宣称审阅了该缺失文件。

所有阶段A/B工作范围、直接来源、owner-reported或缺失材料分类及未运行状态以固定SHA中的`docs/research/pivot_phase_ab/evidence_manifest.json`、`repository_state.json`、E001协议和source manifest为准。

## 本次审查材料（均在固定结果SHA中）

**主报告及内部阶段记录：**

- `docs/research/pivot_phase_ab/REPORT.md`
- `docs/stage_reviews/RESEARCH_PIVOT_PHASE_AB_engineering_report.md`
- `docs/stage_reviews/RESEARCH_PIVOT_PHASE_AB_science_report.md`
- `docs/stage_reviews/RESEARCH_PIVOT_PHASE_AB_direction_report.md`
- `docs/progress.md`、`docs/decisions.md`、`docs/CURRENT_STATUS.md`、`docs/RESEARCH_ROADMAP.md`、`docs/research/ASSUMPTION_REGISTER.md`
- `docs/governance/CHATGPT_REVIEW_PROTOCOL.md`

**总纲提案和Phase A证据：**

- `docs/research/pivot_phase_ab/RESEARCH_CHARTER_v1.5_DRAFT.md`
- `docs/research/pivot_phase_ab/v1.4_to_v1.5_comparison.md`
- `docs/research/pivot_phase_ab/new_scientific_questions.csv`
- `docs/research/pivot_phase_ab/phase_C-G_research_plan.md`
- `docs/research/pivot_phase_ab/route_decision.md`
- `docs/research/pivot_phase_ab/repository_state.json`、`evidence_manifest.json`
- `docs/research/pivot_phase_ab/historical_evidence_synthesis.md`
- `docs/research/pivot_phase_ab/historical_route_matrix.csv`、`hypothesis_evidence_matrix.csv`、`historical_model_budget_matrix.csv`
- `docs/research/pivot_phase_ab/failure_attribution_analysis.md`、`failure_attribution_matrix.csv`
- `docs/research/pivot_phase_ab/knowledge_transfer_audit.md`、`teacher_evidence_matrix.csv`
- `docs/research/pivot_phase_ab/literature_review.md`、`literature_matrix.csv`、`references.md`

**E001冻结协议、代码与结果：**

- 协议/config/source/split：`experiments/RESEARCH-PIVOT-PHASE-AB-E001/protocol.md`、`config.json`、`source_manifest.json`、`data_inspection.json`、`split_assignments.csv`
- 代码：`src/radardistill/research_pivot/benchmark.py`；`scripts/research_pivot_phase_ab/inspect_public_sensor_data.py`、`generate_synthetic_sensor_data.py`、`run_phase_b_baseline.py`、`analyze_phase_b_baseline.py`
- 运行与结果：`experiments/RESEARCH-PIVOT-PHASE-AB-E001/execution_log.md`、`metrics.json`、`results.csv`、`learning_curves.csv`、`analysis.md`
- 实测图：`experiments/RESEARCH-PIVOT-PHASE-AB-E001/figures/training_validation_curves.png`、`capacity_and_sample_size.png`、`test_macro_f1.png`
- 任务范围记录：`docs/task_alignments/2026-11-30_research-pivot-phase-ab_alignment.md`

## 请按四层流程审查

请遵守`docs/governance/CHATGPT_REVIEW_PROTOCOL.md`：先审工程正确性，再审实验科学性，再审对v1.4总体研究目标的贡献和研究主线，最后比较战略替代方案。逐条指出直接支持的证据、反证、未决项和你的推断；核对工作区差异和固定SHA；不要把通过工具链检查说成科学假设成立，不要把真实设备、GMTI、`Pfa_cell=1e-6`、教师质量或部署结论从合成任务中外推。

请明确回答以下十项：

1. 历史研究失败归因是否正确？
2. 是否存在将相关性误认为因果关系的问题？
3. 原来的知识蒸馏研究值得继续保留哪些内容？
4. 新研究总纲是否具有足够明确的科学问题？
5. 物理结构化学习、不确定性知识迁移和渐进学习之间的关系是否合理？
6. 文献调研是否足以支撑当前潜在创新点？
7. 民用研究基准及其评价是否科学可靠？
8. 哪些新假设值得优先开展进一步验证？
9. 哪些研究内容不再值得投入计算资源？
10. 下一阶段应该CONTINUE、REFINE、PIVOT还是STOP？

最终只给出一个主判断和一个下一项优先任务，并写明最小可证伪方案、会改变判断的证据及停止条件。`docs/governance/CHATGPT_REVIEW_PROTOCOL.md`使用`REDIRECT`作为路线转向标签；若选择该标签，请将它明确对应到本任务第10问中的`PIVOT`，保持同一个决定，不要给出两个主判断。若你认为正式总纲应调整，请只提出具体问题、证据、建议文本和影响，等待用户决定。
