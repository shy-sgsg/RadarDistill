# Phase A–B 研究方向阶段记录

## 唯一阶段决定：REFINE

本阶段B4选择 **REFINE**。E001展示了该合成目标上的可测学习信号和Medium样本量效应，但公共UCI数据未运行，test只有18个独立run group和3个MLP种子，且标签由生成器内的已知阈值组合定义。指标间存在权衡：Medium宏F1点值略高于Small，而Small的NLL、Brier与ECE更好；Small仍接近训练epoch上限。现有结果适合验证有限统计学习诊断流程，不能作为进入物理结构、教师知识、域外或GMTI主张的证据。

## 未选类别的依据

- **CONTINUE未选：** 尚无真实测量公开数据结果，也没有足够的代表性或统计确定性把此基准提升为物理结构/泛化研究平台。
- **PIVOT未选：** 合成数据能复核已知非线性规则、学习曲线与样本量响应，说明它仍可作有边界的工具链诊断；尚无证据证明这类问题完全不适用。
- **STOP未选：** 当前结果不能证明整个方向没有增量价值；更关键的是基准代表性和统计证据不足，而不是已证明简单方法解决研究目标。

## 建议的下一项前置证据

在提出Phase C研究方案前，先取得可访问的真实公开非雷达传感器数据并按独立设备/运行组冻结划分，或另行建立能区分拟研究机制的独立基准。保留强传统参考、真值监督基线、独立组测试、训练与验证曲线、多个种子及多指标保护。若新的数据与机制仍无法辨识物理结构或学习限制，再收窄问题或停止对应分支。当前记录没有继续训练、外部采集、模型搜索、KD、生产代码变更或Phase C执行授权。

## 研究总纲与既有方向关系

独立v1.5拟稿提出Phase A–G路线，仍**未获采纳**。正式v1.4总纲保持权威且未修改；本阶段B4不能覆盖或重新解释它，也不授权Phase C–G。此处REFINE只对应本用户授权Phase A–B任务，不替代D2-A-R7-W在当前RadarDistill历史主线上记录的独立REFINE/方向D结论。两个决定的证据、范围和路线不同，均保留。

提案文件、路线依赖、假设和停止门见[`RESEARCH_CHARTER_v1.5_DRAFT.md`](../research/pivot_phase_ab/RESEARCH_CHARTER_v1.5_DRAFT.md)、[`phase_C-G_research_plan.md`](../research/pivot_phase_ab/phase_C-G_research_plan.md)和[`route_decision.md`](../research/pivot_phase_ab/route_decision.md)。这些是预研记录，不是正式批准计划。
