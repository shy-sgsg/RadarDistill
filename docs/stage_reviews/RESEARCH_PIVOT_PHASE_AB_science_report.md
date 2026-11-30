# Phase A–B 科学阶段记录

## 本阶段研究判断

Phase A重新建立P0–R7-W证据链，审计F1–F10机制并分离教师任务能力、知识正确性/可靠性、知识迁移和学生最终收益；Phase B在首选UCI数据无法获取后，按预先授权运行一个独立的非雷达合成统计学习基准。该阶段产生有限的机制诊断结果，没有测试物理结构、知识迁移、域外泛化、真实工业设备或GMTI性能。B4裁决唯一为 **REFINE**。

独立v1.5仍是未批准提案，正式v1.4未修改；Phase C–G只记录预研依赖和停止门，不由本阶段授权执行。

## 历史证据与失败归因

[`historical_evidence_synthesis.md`](../research/pivot_phase_ab/historical_evidence_synthesis.md)、[`historical_route_matrix.csv`](../research/pivot_phase_ab/historical_route_matrix.csv)、[`hypothesis_evidence_matrix.csv`](../research/pivot_phase_ab/hypothesis_evidence_matrix.csv)和[`failure_attribution_matrix.csv`](../research/pivot_phase_ab/failure_attribution_matrix.csv)保留实验来源、范围和证据强度。综合结果不把性能失败等同于“训练没收敛”，也不将单一受测表示推广到所有架构。

重要边界包括：D0仅确认12项简化仿真实现检查；P1-A解析参考接近条件CRLB，因此反驳该理想设定下相对相位不可辨识的解释，但学生误差仍未在表示/优化间区分；D1-E001有窄范围final-Joint正例，但完整G3失败、无收敛加速证据；R5/R6/R7容量、结构及条件结果混杂不同预算和任务；R7-W确认correct-associated与continuous-estimate Joint非嵌套，且`Pfa_cell=1e-6`仍未验证。各F类别的逐实验状态和直接证据见归因矩阵；未研究的机制保留`NOT_EVALUATED`/`NOT_VERIFIED`。

## 知识迁移审计与文献

[`knowledge_transfer_audit.md`](../research/pivot_phase_ab/knowledge_transfer_audit.md)将教师自身任务能力、知识正确性、可靠性、可迁移性及学生最终任务收益分别审查。D1-E001保留为特定任务和对照下的窄正例，但不能支持一般蒸馏收益或加速；当前K3/K2-local在受测任务未达到学生收益门；T001在教师前置门失败后，soft-map质量和学生迁移属于`NOT_EVALUATED`，并非负结果。

A4综述覆盖物理展开/归纳偏置、摊销与simulation-based inference、蒸馏与优化/容量、不确定性迁移与校准、渐进学习/教师助手五个方向。论文的直接证据和适用边界见[`literature_review.md`](../research/pivot_phase_ab/literature_review.md)、[`literature_matrix.csv`](../research/pivot_phase_ab/literature_matrix.csv)和[`references.md`](../research/pivot_phase_ab/references.md)。文献给出方法学背景，不证明其在本项目GMTI问题有效，也不自动确立创新性。

## Phase B E001证据

UCI公开液压设备数据集结果为 **NOT_RUN**。合成回退规则直接由两个潜变量阈值组合生成stable/single/compound标签；120个独立run group按84/18/18组隔离。传统参考在冻结test上的macro-F1为0.2214，并将所有周期预测为single class；Small MLP均值为0.6495（3 seed SD 0.0205），Medium为0.6767（SD 0.0138）。Medium训练组比例从25%到50%到100%时test macro-F1分别为0.5012、0.6036、0.6767（每档均值，3 seed）。这些结果支持固定线性参考在该合成规则上不足以及该Medium条件下的样本量效应。

其他指标限制了单项排名解释：Medium macro-F1点值略高，但其NLL、Brier和ECE均差于Small；每个test仅18个独立组，Small/Medium seed-specific区间重叠，也未冻结配对模型差区间。Small的三个run接近/达到120 epoch上限，验证NLL在末期仍改善；不能称其达到容量上限。Medium选定checkpoint的训练/验证NLL差为0.3653/0.8381，显示该固定schedule下的概率损失差。实际曲线、容量/训练组对比和test比较见[`training_validation_curves.png`](../../experiments/RESEARCH-PIVOT-PHASE-AB-E001/figures/training_validation_curves.png)、[`capacity_and_sample_size.png`](../../experiments/RESEARCH-PIVOT-PHASE-AB-E001/figures/capacity_and_sample_size.png)及[`test_macro_f1.png`](../../experiments/RESEARCH-PIVOT-PHASE-AB-E001/figures/test_macro_f1.png)。

结果限于已知合成生成器。低ECE不代表Logistic概率良好，因为它同时具有高NLL/Brier且两个类别召回率为零；模型容量、训练状态、正则、特征和已知生成逻辑没有被完全正交操纵，不能由这些数值确定唯一因果解释。

## 新问题状态和未决证据

旧Q1–Q10状态及新NQ1–NQ10映射见[`v1.4_to_v1.5_comparison.md`](../research/pivot_phase_ab/v1.4_to_v1.5_comparison.md)与[`new_scientific_questions.csv`](../research/pivot_phase_ab/new_scientific_questions.csv)。E001仅有限触及NQ1/NQ2的基线诊断与样本量问题；未回答物理结构、不确定性知识迁移、教师增量、渐进学习、域外可靠性或连续物理参数概率表达。未获取的UCI数据、真实传感器域外验证、`Pfa_cell=1e-6`及实测GMTI继续维持原未验证状态。

文档证据清单、冻结协议、metrics及单次测试guard组成结果链。该阶段的有限科学结论是**已知规则的合成统计任务可用于检查拟合与评价工具链；它尚不足以支撑物理或教师机制研究**。因此仅保留B4 `REFINE`，并在方向记录中明确先解决基准代表性和独立数据证据。
