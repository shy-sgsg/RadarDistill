# RadarDistill Phase A–B 综合研究报告

**报告范围：** 用户授权的历史证据综合、独立 v1.5 提案，以及一次冻结协议下的基础统计学习对照。
**证据基线：** R7-W commit `58501d0b926e3ee18308703e91a14d667b19f9ea`；U/V 历史快照 `0b0510ce72f8e0b970d65e2cf60a1d6ff76c325c`。
**结果提交：** 本报告先于最终 ChatGPT 审查请求提交；最终请求将另绑定固定结果 SHA。
**总纲状态：** 正式 [`docs/RESEARCH_CHARTER.md`](../../RESEARCH_CHARTER.md) v1.4 未修改。v1.5 只是一份未批准、未生效的独立拟稿；本文和实验均不授权 Phase C–G。

## 摘要与阶段判断

本阶段完成了 P0–R7-W 历史材料的版本化综合、F1–F10 学习失败机制矩阵、教师知识迁移审计、五个重点方向的 primary-source 文献综述、v1.5 独立草案与 Phase C–G 前置门设计，并运行了一次简单统计参考和两种真值监督 MLP 的基础对照。

优先候选公开数据集 UCI *Condition monitoring of hydraulic systems* 无法在本运行环境取得：官方页面说明下载包约73.1 MB，浏览器检索接口在4,194,305字节以上拒绝响应；本地 `curl` 无法连接配置的 `127.0.0.1:7897` 代理。公开数据结果明确记为 **NOT_RUN**。按预先授权的回退路径，Phase B 使用了2,400周期、4通道、由已知非线性规则生成的非雷达合成传感器任务。结果仅描述该生成器。

在冻结测试集上，固定多项逻辑回归的宏平均F1为0.2214，三个 Small MLP 的均值为0.6495（seed SD 0.0205），三个 Medium MLP 为0.6767（SD 0.0138）。Medium 的数据量曲线从25%到50%再到100%训练run group单调上升；但Small在120 epoch上限仍改善，Medium有训练/验证概率损失差，Small/Medium性能差的独立区间重叠，概率校准排序也与宏平均F1不同。结果支持“该合成任务含可被非线性模型学习的规则”和“样本量会影响此任务表现”，不证明一般神经网络优势、架构上限或真实设备泛化。

**B4唯一裁决：REFINE。** 工具链和合成基准可用于有限的统计学习诊断，但公开实测数据未运行，测试仅18个独立run group，且该生成器把目标直接定义为两个潜在压力阈值的组合。应先改进或取得独立公开测量数据，再判断该路线是否足以支持Phase C。这个B4裁决不覆盖R7-W在D2-A主线的历史REFINE，不改变总纲v1.4，也不启动Phase C–G。

## 1. 研究基线与历史路线

研究目标仍受正式 v1.4 约束：以物理真值、强传统参考、匹配对照和可审计评价研究 GMTI 检测与连续参数估计；不预设AI胜出。Phase B民用任务只用于方法诊断，不是GMTI、雷达生产链或部署证据。

```mermaid
flowchart LR
    P0[P0 单音学习与KD门] --> P1[P1 相位参数学习与解析参考]
    P1 --> D0[D0 物理模型与传统教师子链]
    D0 --> D1[D1 学生能力及首轮KD]
    D1 --> D2[D2-A 静止杂波学生与教师路线]
    D2 --> R3R4[R3/R4 阈值、归一化与候选审计]
    R3R4 --> R5[R5 容量、训练与教学内容]
    R5 --> R6[R6 采样、架构、联合任务与校正]
    R6 --> R7[R7-S/T/U/V/W 能力、虚警与教师证据]
    R7 --> A[Phase A 历史重建与机制归因]
    A --> B[Phase B 独立基准：本轮合成回退]
    B -.需另立协议与授权.-> C[Phase C 物理结构表示]
```

**图1（概念路线图，非实验结果）。** 详细的历史方法、协议、指标、阶段结果和源路径见[`historical_evidence_synthesis.md`](historical_evidence_synthesis.md)及[`historical_route_matrix.csv`](historical_route_matrix.csv)。W0报告中缺失的`experiments/D2-A-R7/R7-C/analysis.md`继续标记为缺失；工程参考文件没有替代它。

| 历史阶段 | 方法与监督变化 | 可保留的结果 | 主要边界与路线影响 |
|---|---|---|---|
| P0 | 单音参数估计、解析/频谱参考与多种教师监督 | 固定M1通过窄任务门；KD策略未通过整体G3，M3训练下降而验证变差 | 学习失败根因未隔离；不把一次验证差距说成普遍容量结论 |
| P1-A | 归一化复相关前端、真值MLP、解析估计器对照 | 解析参考接近条件CRLB；学生有部分不变性 | 3/3 seed未过无噪声精度门；理想相对相位并非不可辨识，表示/读出/优化仍未分开 |
| D0 / D1 | 简化物理仿真与学生基础学习，再比较truth-only、联合和渐进教师监督 | D0 12/12简化模型检查通过；D1-E001有窄范围final-Joint正例 | D0不含学生训练；D1完整G3未过、无收敛加速；D1-E002低SNR检测保护失败 |
| D2-A E001–E003 / R3–R4 | 静止杂波物理链、教师阈值转移、truth-only学生和固定相干前端 | 物理/数值链部分门通过；部分学生可在受控条件学习 | 阈值迁移、C3保护和E003任务门失败；不能把物理子链正确等同于教师合格 |
| R5–R6 | 容量、训练预算、采样、CNN/注意力/SSM、联合任务、hard negative、教学与校正 | 部分C2/C3指标随模型、数据或预算有局部变化 | 多个低虚警、参数或联合保护门失败；跨阶段混杂、单seed与不同预算不足以证明统一容量上限 |
| R7-S/T/U/V/W | 统一能力矩阵、物理CUT/有限cell-Pfa、Dense truth-only、静止杂波迁移、教师预资格 | U-FFTDense有L1局部主终点收益；V-DPCA有条件关联增益；W区分事件语义和知识资格链 | U条件虚警偏移、V UFFT→L3冻结门失败；`Pfa_cell=1e-6`、实测回波与完整系统成本仍未验证；当前静止杂波域无完整合格教师链 |

旧Q1–Q10的历史状态和逐阶段证据保留在[`v1.4_to_v1.5_comparison.md`](v1.4_to_v1.5_comparison.md)及W4矩阵中。新研究问题并不重写历史Q编号。

| 新问题 | 当前证据对应 | Phase A–B结论边界 |
|---|---|---|
| NQ1 失败机制 | P0–R7的逐实验归因矩阵；E001只提供一个已知规则的独立例子 | 历史多因素结果大多不能唯一归因；E001不回溯解释GMTI失败 |
| NQ2 区分优化、表示与观测限制 | P1解析参考、R5/R6曲线和E001 train/validation及学习曲线 | E001 Small仍触及epoch上限；不能判定容量上限 |
| NQ3 物理结构是否降低学习难度 | E001不含物理结构干预；历史R7和文献只提供有限背景 | 未验证 |
| NQ4 点估计与概率表达 | E001报告分类NLL/Brier/ECE；不是连续物理参数分布估计 | 未回答连续参数概率估计问题 |
| NQ5 传统算法是否是好教师 | 历史教师资格链与W3审计 | E001没有教师；本轮未验证教学能力 |
| NQ6 哪类知识有真值监督增量 | 历史KD匹配对照；E001仅truth-only | 保留有限历史正例和当前负结果；不新增KD结论 |
| NQ7 教师错误/不确定性如何影响迁移 | 历史知识质量分层；E001无教师 | 未验证 |
| NQ8 渐进学习/助手是否改善吸收 | D1窄范围结果，无加速证据；E001无渐进臂 | 未验证 |
| NQ9 分布变化和失配下的可靠性 | R7-U/V迁移门与边界证据；E001没有域外分布 | E001不提供域外或真实工业证据 |
| NQ10 质量与计算成本关系 | 历史分阶段资源记录；E001记录本协议训练/评分资源 | 不作跨阶段或完整链效率结论 |

逐个NQ的证伪假设、独立验证、指标与停止条件见[`new_scientific_questions.csv`](new_scientific_questions.csv)。除明确限定的历史结论外，当前NQ状态仍为未回答或待验证；Phase B没有新增教师、物理结构、真实域迁移或连续参数概率证据。

## 2. 学习失败机制与因果边界

历史矩阵按目标文件中的十类机制和四种证据等级审计。四级为`CONFIRMED`、`SUPPORTED`、`INCONCLUSIVE`、`CONTRADICTED`；未测内容标记`NOT_EVALUATED`/`NOT_VERIFIED`，不得当成失败。

| 类别 | 机制 | 当前综合判断示例 |
|---|---|---|
| F1 | 数据与观测模型 | D0只确认简化模型实现；真实回波、完整机载观测仍未覆盖 |
| F2 | 物理可辨识性 | P1-A解析参考反驳理想单音中相对相位不可辨识这一解释；R7静止杂波困难条件仍有限 |
| F3 | 网络表示 | P0/R5/R6/R7中不同表示在限定任务有差异；没有证据否定所有架构 |
| F4 | 优化与训练充分性 | R5-A有预算效应；D1-E001蒸馏未证明加速；多条曲线没有支持通用容量上限 |
| F5 | 损失函数/学习目标 | 多项失败没有单因素loss控制，根因多数仍`INCONCLUSIVE` |
| F6 | 教师知识错误 | R5-C困难组知识质量弱；T001在前置门失败后soft-map质量未评估 |
| F7 | 教师知识迁移失败 | 当前K3/K2-local学生门未通过；不外推成所有KD无效 |
| F8 | 分布与泛化 | U/V条件迁移结果依输入/场景/指标；实测数据缺失 |
| F9 | 评价统计口径 | R7-W确认correct-associated与连续估计Joint非嵌套；CPI虚警不能换算cell虚警 |
| F10 | 计算成本与工程限制 | 有若干硬件限定的局部计时；无同输入边界完整生产处理链比较 |

```mermaid
flowchart TD
    O[F1 数据与观测模型] --> I[F2 物理可辨识性]
    I --> R[F3 网络表示]
    R --> T[F4 优化与训练充分性]
    T --> L[F5 损失/学习目标]
    L --> G[F8 分布与泛化]
    TE[F6 教师知识错误] --> TR[F7 知识迁移]
    TR --> G
    G --> E[F9 评价统计口径]
    E --> C[F10 计算与工程成本]
    I -.直接参考和控制干预.-> J[机制归因需可辨识的对照]
    R -.预算/数据曲线.-> J
    TE -.知识质量分层.-> J
```

**图2（概念机制图，非测量结果）。** 每个阶段的逐条直接证据、支持/反证解释和停止条件见[`failure_attribution_matrix.csv`](failure_attribution_matrix.csv)与[`failure_attribution_analysis.md`](failure_attribution_analysis.md)。本轮合成E001只能为其已知生成规则提供一个独立小例子，不能回溯解释旧GMTI实验失败。

## 3. 教师知识迁移证据

```mermaid
flowchart LR
    A[教师实现/数学正确] --> B[独立任务能力]
    B --> C[知识正确性与可靠性]
    C --> D[匹配学生迁移]
    D --> E[冻结最终任务收益]
    T[物理真值] --> D
    T --> E
    U[truth-only学生] --> E
    O[truth-assisted / Oracle诊断] -.仅用于分解来源.-> E
```

**图3（概念资格链，非实验结果）。** 教师子链实现正确不能替代任务能力；任务能力不能替代知识正确性；response-quality分数不能替代相对匹配truth-only的学生最终收益。D1-E001窄范围正例与当前K3/K2-local未通过的教学门都予以保留。R7-W的W3审计没有找到当前静止杂波域完整通过独立H0、困难任务/参数、知识质量和匹配学生增益资格链的教师。完整分层见[`knowledge_transfer_audit.md`](knowledge_transfer_audit.md)和[`teacher_evidence_matrix.csv`](teacher_evidence_matrix.csv)。

## 4. 文献与新研究提案

A4综述覆盖五个方向：物理展开/归纳偏置；摊销与simulation-based inference；蒸馏优化与容量；不确定性迁移与校准；渐进学习与教师助手。综述纳入Hinton、Stanton、Mirzadeh、Monga、Shlezinger和Wehenkel 2025等目标指定工作，并区分原始论文、正式会议/期刊信息和未确认出版状态。文献表述和适用边界见[`literature_review.md`](literature_review.md)、[`literature_matrix.csv`](literature_matrix.csv)、[`references.md`](references.md)。这些方向提供研究方法，不构成在GMTI上的有效性证据或本项目创新性证明。

本轮单独写出[`RESEARCH_CHARTER_v1.5_DRAFT.md`](RESEARCH_CHARTER_v1.5_DRAFT.md)，保持未批准状态。建议的研究主题是：

- **中文：** 物理模型与不确定性知识迁移驱动的学习式统计信号推断方法研究
- **英文：** Physics-Guided Learning and Uncertainty-Aware Knowledge Transfer for Statistical Signal Inference

拟议六目标聚焦：失败机制；物理结构表示；教师知识有效性；不确定性迁移；渐进学习；传统方法与学习方法的适用边界。优先级先做机制诊断，再做结构和统计推断，之后才审教师知识和渐进迁移。旧Q状态、对照和各NQ假设、指标、独立验证、停止条件对照见[`v1.4_to_v1.5_comparison.md`](v1.4_to_v1.5_comparison.md)与[`new_scientific_questions.csv`](new_scientific_questions.csv)。

```mermaid
flowchart LR
    E[历史证据与文献] --> N1[NQ1–NQ2 失败机制/可辨识]
    N1 --> N2[NQ3–NQ4 结构/概率推断]
    N2 --> N3[NQ5–NQ7 教师资格/知识可靠性]
    N3 --> N4[NQ8 渐进迁移]
    N2 --> N5[NQ9 分布失配]
    N3 --> N5
    N1 --> N6[NQ10 质量-成本边界]
    P[Phase B synthetic only] -.有限支持NQ1/NQ2方法诊断.-> N1
```

**图4（问题与证据关系图，概念示意；Phase B数值另见实测图）。** E001不回答知识迁移、物理先验和GMTI问题。旧问题状态如Q1的D1-E001窄范围`SUPPORTED`、Q5迁移`NOT_VERIFIED`、Q10一般容量`INCONCLUSIVE`保持不变。

## 5. Phase B 数据、冻结协议与实际结果

### 5.1 数据和任务

优先数据为UCI hydraulic condition-monitoring数据集（DOI `10.24432/C5CW21`，CC BY 4.0），正式来源及页面显示的传感器采样率、profile语义、下载文件/大小信息和实际阻塞见[`source_manifest.json`](../../../experiments/RESEARCH-PIVOT-PHASE-AB-E001/source_manifest.json)。数据未取得；不得将页面元数据描述成已检查的本地原始矩阵。

回退任务是非雷达合成四传感器周期分类，共2,400周期、120个独立run group、每组20周期、每周期4通道×60点。target由两个潜在component-stress阈值生成：无超阈为stable、一个超阈为single-component fault、两个超阈为compound fault。无真实steady-state flag；stable标签不等于实际机器已稳定。四个物理型生成通道为pressure、bearing temperature、flow和vibration；每通道提取mean、标准差、周期斜率、peak-to-peak range共16个固定特征。latent stresses、group ID、cycle index、稳定标志和虚拟信号不作预测输入。

按独立run group分成84/18/18组（1,680/360/360周期），不允许run跨split。test labels在模型拟合前只用于support计数；test archive与train/validation archive分开保存，checkpoint完全按验证集选择后，分析脚本对测试集只评估一次。配置、协议、检查报告和split IDs见[`E001目录`](../../../experiments/RESEARCH-PIVOT-PHASE-AB-E001/)。

### 5.2 训练模型与指标

统计参考为固定`C=1`的多项逻辑回归。Small/Medium MLP结构分别为16和64-32隐藏单元；均使用ReLU、Adam、`learning_rate_init=1e-3`、L2正则参数`alpha=1e-4`、batch size 64和3个训练种子。最大120 epoch、20 epoch验证耐心；checkpoint按validation macro-F1、再按NLL、再按更早epoch选择。Medium额外比较25/50/100%训练run groups。无架构搜索、未查看test作选择。主要指标macro-F1；辅以accuracy、class recall、NLL、多分类Brier、10-bin top-label ECE；测试不确定性用18个run group做1,000次cluster bootstrap。冻结值见[`config.json`](../../../experiments/RESEARCH-PIVOT-PHASE-AB-E001/config.json)和[`protocol.md`](../../../experiments/RESEARCH-PIVOT-PHASE-AB-E001/protocol.md)。

| 方法/训练量 | 参数量 | Test macro-F1 | Accuracy | NLL | Brier | ECE-10 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic | 51 | 0.2214 | 0.4972 | 1.0467 | 0.6277 | 0.0063 |
| Small MLP / 100% | 323 | 0.6495 ± 0.0205 | 0.6769 ± 0.0131 | 0.6746 ± 0.0256 | 0.4203 ± 0.0176 | 0.0358 ± 0.0186 |
| Medium MLP / 100% | 3,267 | 0.6767 ± 0.0138 | 0.6880 ± 0.0137 | 0.7326 ± 0.0329 | 0.4438 ± 0.0135 | 0.0972 ± 0.0365 |

MLP的“±”是3个训练seed的均值±样本标准差；每个固定seed的run-group bootstrap区间见[`results.csv`](../../../experiments/RESEARCH-PIVOT-PHASE-AB-E001/results.csv)。Small/Medium点值区间重叠；本protocol没有注册配对模型差区间，不宣称Medium显著优于Small。Logistic的test混淆矩阵只预测single-component class，其stable和compound召回均为0。其低ECE与高NLL/Brier并存，说明ECE不能单独代表概率质量。

Medium样本量曲线的test macro-F1均值从25% **0.5012 ± 0.0103**，到50% **0.6036 ± 0.0221**，再到100% **0.6767 ± 0.0138**；三个seed各自都按此顺序上升。它是该合成生成器的结果，不估计UCI或真实工业系统的样本需求。

在best-validation checkpoint上，Small平均train/validation macro-F1为0.7263/0.6318，NLL为0.5998/0.7262；Medium为0.8632/0.6489，NLL为0.3653/0.8381。Medium验证NLL早期下降后回升；Small所有训练run都达到120 epoch上限，validation NLL仍改善，最优macro-F1 epoch为120/119/110。因此不能判定Small容量极限，也不能用Medium较低训练误差证明增加容量解决了问题。该容量图同时改变网络形式和参数量，只是描述性对照。

### 5.3 实测图与学习机制诊断

以下为E001冻结合成数据上的**实测图**，不是公共数据或GMTI结果：

- ![E001 synthetic train and validation curves](../../../experiments/RESEARCH-PIVOT-PHASE-AB-E001/figures/training_validation_curves.png)
- ![E001 synthetic capacity and sample-size curves](../../../experiments/RESEARCH-PIVOT-PHASE-AB-E001/figures/capacity_and_sample_size.png)
- ![E001 synthetic final test comparison](../../../experiments/RESEARCH-PIVOT-PHASE-AB-E001/figures/test_macro_f1.png)

**图5–7（实测图，synthetic fallback）。** 分别显示逐epoch train/validation loss与macro-F1、validation-only参数/训练组量对照、一次final test per-fit macro-F1与run-group bootstrap区间。`UCI`对应图表为 **NOT_RUN**；没有用示意值填补。

```mermaid
flowchart LR
    D[固定生成规则与run-group数据] --> X[16个固定传感器摘要]
    X --> L[Logistic参考]
    X --> M[真值监督Small/Medium MLP]
    L --> T[冻结test一次评分]
    M --> T
    M --> C[训练与验证曲线]
    C --> Q{训练/验证是否同步改善?}
    Q -- 是 --> S[与数据量曲线一起检查样本效应]
    Q -- 否 --> O[记录泛化或概率损失差]
    S --> B[保留机制边界与未识别因素]
    O --> B
    T --> B
```

**图8（概念性学习机制诊断路径，非新的实验结果）。** 图中的诊断分支表示如何读取本协议已有曲线与一次性测试结果；E001实际观察到Small接近epoch上限、Medium train/validation概率损失差，以及Medium样本量曲线递增。由于架构、非线性形式、参数量和训练状态没有完全正交操纵，这些读数不识别单一因果机制。

本轮支持的解释限于：预注册的线性特征分类器难以表达生成器的两阈值交互；小型非线性MLP在3个seed均学到部分目标结构；更多独立run group提升此Medium条件的验证和测试macro-F1。仍未区分固定C/正则、特征充分性、噪声、优化和架构之间的贡献；没有做概率输出、物理结构候选或数据分布变化消融。合成结果不能归因或解释历史GMTI失败。

## 6. B4后续路线裁决

```mermaid
flowchart TD
    S[协议冻结且独立测试仅开一次] --> A{公开测量数据取得并运行?}
    A -- 否：UCI NOT_RUN --> B{合成任务是否有可复核的学习信号?}
    B -- 是：MLP高于固定Logistic，样本曲线上升 --> C{统计证据及域代表性是否充分?}
    C -- 否：18 test groups、3 seeds、known synthetic rule、无public run --> R[REFINE]
    C -- 是 --> CONT[CONTINUE]
    B -- 否 --> P[PIVOT]
    A -- 是 --> B
```

**图9（B4判断路径；图中只记录本轮一个实际裁决REFINE）。** 本轮未选CONTINUE：benchmark不能证明物理结构或generalization机制；未选PIVOT：合成任务仍能检验已知非线性映射下的实现和学习曲线；未选STOP：结果显示可量化的学习和数据量效应，尚未证明此类问题无增量价值。

REFINE的具体内容是：在任何Phase C主张前取得真实、公开、非雷达设备测量数据，或另行冻结一个比当前合成任务更能区分目标机制的独立基准；保持传统参考、真值监督基线、独立组划分与学习曲线要求。Phase C–G依赖与停止门见[`phase_C-G_research_plan.md`](phase_C-G_research_plan.md)。**本B4仅是本用户授权工作包的决定，不授权继续训练、数据采集、模型搜索、生产链变更或C–G执行。**

## 7. 拟议研究路线及未验证项

```mermaid
flowchart LR
    A[Phase A 历史/失败归因] --> B[Phase B 公共民用基准]
    B --> C[Phase C 物理结构表示]
    C --> D[Phase D 教师资格与知识增益]
    D --> E[Phase E 渐进迁移]
    C --> F[Phase F 分布失配与校准]
    D --> F
    E --> G[Phase G 独立复现与综合理论]
    F --> G
    B -.B4 REFINE：先完善数据证据.-> C
```

**图10（v1.5拟议路线，概念设计，非批准计划）。** 所有C–G阶段均要求新建适用protocol、独立评价、匹配对照、任务保护门和资源预算；Phase D须先通过教师知识资格，Phase E依赖D证明有增量价值，Phase F要求预定义失配与可靠标签。拟稿不成为正式研究总纲。

当前未验证或未执行：UCI dataset本地数据与结果、真实传感器域外验证、教师软知识不确定性迁移、学生KD收益、物理结构对学习难度的因果贡献、连续物理参数概率/区间质量、domain shift、GMTI实测回波、cell级`Pfa=1e-6`与完整系统成本。每项继续保持`NOT_RUN`、`NOT_VERIFIED`或`NOT_EVALUATED`对应的原状态。

## 8. 交付与审查

内部交付：

- 工程：[`RESEARCH_PIVOT_PHASE_AB_engineering_report.md`](../../stage_reviews/RESEARCH_PIVOT_PHASE_AB_engineering_report.md)
- 科学：[`RESEARCH_PIVOT_PHASE_AB_science_report.md`](../../stage_reviews/RESEARCH_PIVOT_PHASE_AB_science_report.md)
- 方向：[`RESEARCH_PIVOT_PHASE_AB_direction_report.md`](../../stage_reviews/RESEARCH_PIVOT_PHASE_AB_direction_report.md)
- 冻结实验：[`E001 protocol/config/results/analysis`](../../../experiments/RESEARCH-PIVOT-PHASE-AB-E001/)

全套历史归因和数据/文献/提案证据分别见本目录其余矩阵和报告。最终ChatGPT审查请求将在任务全部交付后单独提交，只创建一次，并绑定其前一提交SHA；没有推送授权。
