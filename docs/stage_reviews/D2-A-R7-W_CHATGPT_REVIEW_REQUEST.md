# D2-A-R7-W 最终独立 ChatGPT 综合审查请求

**审查第一步（必须）：** 请先检出并读取 Git 提交 `f1f18db6dbab08480235fc17d0d0c2da2021806c` 中的 `docs/RESEARCH_CHARTER.md`，确认其 blob SHA 为 `89f22ae95ee050269f1af21ce2ee44204c9207a2`、版本为 v1.4。先理解 RadarDistill 的整体研究主题、目标、Q1–Q10、总体思路和创新边界，再读阶段状态、协议、数据和本请求。不得用其他提交或当前工作树的总纲替代，也不得根据本请求中的指标摘要跳过总纲。

请按该提交及 `docs/governance/CHATGPT_REVIEW_PROTOCOL.md` 对 D2-A-R7-W 的完整 W0–W5 证据闭环作独立审查。不得假定你已知仓库或对话历史；先核对SHA、父提交、Charter blob和所列文件版本。内部 REFINE 只是执行者的暂定裁决，不替代你的判断。

- **结果包提交 SHA：** `f1f18db6dbab08480235fc17d0d0c2da2021806c`
- **结果提交父 SHA：** `0b0510ce72f8e0b970d65e2cf60a1d6ff76c325c`
- **结果提交时工作区：** 干净；该提交不修改研究总纲。
- **阶段 / 实验：** D2-A-R7-W，W0–W5；证据来自已冻结的 D2-A-R7-U/V 与历史教师/KD记录，没有新性能实验。
- **总纲路径与版本：** `docs/RESEARCH_CHARTER.md`，v1.4，blob `89f22ae95ee050269f1af21ce2ee44204c9207a2`。
- **本阶段总体研究目标：** 在物理模型和渐进式知识迁移的长期主题内，严谨评估GMTI检测、关联、连续距离/Doppler估计与完整链效率；本阶段目标是核清既有证据、教师资格和蒸馏依据，并据此裁决动态研究路线。
- **核心科学问题与假设：** 检测、原生格关联、连续参数估计及Joint是否具有同一事件语义；L1学习收益是否能迁移到L3静止杂波；DPCA局部关联增益能否转为完整任务收益；当前是否存在合格D2-A教师；历史KD收益是否具有域外可迁移性；项目应如何在总纲边界内调整。重点假设见 `H-U1/U2`、`H-V1/V2`、`H-KD-001/002`、`H-TEACH-*`、`H-CLUTTER-*`、`H-R7A/B/D/S-*` 与 `H-EFF-001`。完整57项原假设及W复核在 `experiments/D2-A-R7-W/W4/hypothesis_evidence_matrix.csv`。
- **预注册的历史门槛：** U6 UFFT低SNR正确关联Pd差至少+0.02且paired CI下界>0；pooled H0 CPI-Pfa exact区间覆盖0.01；all-H1 Range及wrapped-Doppler RMSE ratio的95%上界≤1.10；0/+10 dB Joint下界≥−0.02。V3 UFFT→L3在L3重新校准CPI-Pfa 0.01、−10dB的主差需≥+0.02且CI下界>0，并通过H0、Range/Doppler和Joint冻结保护。V2是pilot，不能改写V3门。`Pfa_cell=1e-6`不在本阶段获得资格。教师/蒸馏具体历史门槛见各自冻结protocol，不在此追溯重定义。
- **希望审查的决策：** 独立选择且只选择 CONTINUE / REFINE / REDIRECT / STOP；判断方向D（能力边界、评价语义和适用性）是否构成值得发表的科研贡献，方向B应否保留为有界机制问题，方向C是否应继续暂停，以及是否有证据要求重新考虑长期研究思路或总纲。若建议调整总纲，请只列具体问题、证据、拟议文本和影响，不视为已批准修改。
- **训练预算与模型选择：** U两学生各36,165/37,345参数，51,200训练场景、409,600次样本暴露、12,800 optimizer updates、effective batch64、8次固定遍历、训练seed `2026112801`；AdamW cosine `1e-3→1e-5`的冻结horizon为25,600，实际在12,800停止，最佳checkpoint在9,600。V-FFT/V-DPCA均37,345参数，匹配51,200场景、409,600暴露、12,800 updates、effective batch64、8遍，seed `202611309000001`，AdamW cosine `1e-3→1e-5`；每400步验证、每800步可选checkpoint，best分别在11,200和8,000。均为单训练seed；固定预算、验证曲线和最佳点不能证明容量/架构上限。基线B0/B1/B3无可训练参数。
- **训练曲线与充分性边界：** U4 `validation_history.csv`、V2两份 `training_history.csv`、checkpoint manifest、U6 `model_training_information.csv`和V1 protocol包含updates、暴露、遍历、LR、验证频率和选择规则。V末端验证loss略回升；没有多seed或预算外平台证据。请独立评估当前训练预算足以支持哪些结论，以及哪些仍只能是单seed候选结果。
- **知识来源与教师资格：** U/V学生均truth-only；没有新D2-A软/硬教师输出、teacher-assisted学生或真值辅助新对照。物理真值、历史教师输出和学生预测在协议中区分。W3审查11项候选；当前静止杂波域无方法完成独立H0运行资格、困难子组任务/连续参数保护、知识质量和匹配学生迁移收益的完整链。D1 APX15DopplerTeacher是窄范围正例，不等于D2-A教师。R5-C G4软图质量不等于学生收益。T001 G1/G2失败后未评软图、未训练S2。外部7kg工程包未运行。
- **知识迁移对照及证据：** D1-E001有真值臂A、teacher-KL C、progressive D等；D1 C/D final-blind J规则通过但仅限单目标AWGN，D的平均收益受seed1影响，C/D家族比较未校正多重比较且D1 G3失败。E002比较C−B的K2增量，CI跨零；R5-C/R6-G的K3/K2-local未通过学生收益门；truth-assisted T3不是教师KD；U/V无KD。请分别判断教师任务表现、知识质量及学生最终收益，避免将教师表现或真值辅助效果归因于蒸馏。

## 本阶段实际完成与关键发现

### W0：版本与证据冻结

- Charter v1.4和SHA已核实；U/V结果提交 `8e56d49cfe55bf1790b74d4ef2546b8a00e815a7`，前置审查请求提交 `0b0510ce72f8e0b970d65e2cf60a1d6ff76c325c`。
- W0证据库存185项，其中184项在证据提交中可用；缺少历史 `experiments/D2-A-R7/R7-C/analysis.md`，已记录可追溯替代参考文件，不把替代文件冒充原件。
- 任务背景提供上一轮外部REFINE结论，但仓库没有该审查回复正文；W裁决仅以冻结仓库证据为直接证据。
- 材料：`docs/task_alignments/D2-A-R7-W_alignment.md`、`experiments/D2-A-R7-W/W0/{evidence_manifest.json,evidence_inventory.csv,readiness_report.md}`。

### W1：指标语义与事件复算

13项指标的事件、分子分母、空输出处理、连续/离散估计关系和源字段已登记。correct-associated依据选中原生格位置，Joint依据阈值检测和R7-T连续估计，两者不构成严格包含关系。U-RawDense CPI-Pfa 0.01、−10dB、N=2,048的事件计数依次为：两者皆有35、仅关联0、仅Joint197、皆无1,816；所以1.71%关联与11.33% Joint符合当前定义，不自动表明代码错误。W1 CPU重算脚本：`python experiments/D2-A-R7-W/W1/recompute_event_consistency.py`（在仓库根目录运行）；逐场景四象限与汇总核对在 `W1/event_consistency_summary.csv`。冻结metrics未修改。

### W2：U/V结果与门槛复核

- U6 CPI-Pfa 0.01、−10dB，UFFT−B1 correct-associated Pd差 `+0.11377`，paired95%CI `[+0.09862,+0.12891]`，主门通过；pooled H0 exact区间两者覆盖0.01，all-H1参数与高SNR Joint保护通过。
- 但UFFT同一固定阈值下−10/0/+10dB条件CPI-Pfa为`0.02609/0.00256/0`，B1为`0.00867/0.00922/0.01019`。不能称等分层虚警下的优势。detected-H1 RMSE与all-H1 top-score诊断使用不同分母。
- U-RawDense−B0正确关联差`−0.15283`，95%CI `[−0.16993,−0.13671]`；负结论限本实现、seed和protocol。
- V3 L3重新校准CPI-Pfa 0.01、−10dB的UFFT−B1差`+0.000326`，95%CI `[0,+0.000814]`，低于+0.02主门且CI下界未大于0；Range RMSE ratio `1.09740`，CI `[1.08596,1.10866]`超1.10保护。pooled H0门、Doppler保护和0/+10dB Joint保护通过，但整体迁移门仍 **FAIL**。
- V-DPCA L3−B3 correct-associated Pd差在−10/0/+10dB约`+0.07096/+0.57259/+0.93587`；对应Joint差约`+0.00016/+0.02620/+0.22770`。低SNR改善集中在separated，partial-overlap关联Pd为0；次级对比没有独立promotion门。
- V阈值口径分开：L1_TRANSFER在L3时B1/FFT UFFTdense pooled CPI-Pfa均1.0；L2_RECALIBRATED的L2 H0区间覆盖目标，但没有对应L3 H0-VER；L3_RECALIBRATED才绑定独立L3 H0-VER并用于V3冻结主门。V2仅pilot。`Pfa_cell=1e-6`仍NOT_VERIFIED。V3 score+post计时0.282–1.150 ms/CPI排除了完整链共享前后处理和I/O。
- W2 CPU汇总脚本：`python experiments/D2-A-R7-W/W2/build_review_tables.py`（仓库根目录）；输出36行U、972行V、174行H0/虚警状态及主张/冻结门表。主结果表保留各方法、分层、门槛模式、CI、样本数和来源。

### W3：传统参考与教师资格

11项候选逐层核对来源、物理/实现正确性、任务能力、公平比较、软知识质量、教学收益和适用范围。当前D2-A静止杂波域没有教师走完全部资格链。profile-ML只在每SNR预定256个H1上作为连续参数参考，没有检测门；R7-B只支持声明合成几何中的DPCA组件，纯噪声差分功率增加约3.010dB。完整矩阵见 `W3/teacher_qualification_matrix.csv`、`historical_kd_evidence.csv`、`reference_applicability.csv`。

### W4：假设、总纲问题及方向裁决

- 对ASSUMPTION_REGISTER中的57项保留原编号和历史状态，并逐项增加W证据、适用范围、未决因素和路线影响；针对Charter Q1–Q10逐题作答。
- H-KD-001仅在D1-E001保持范围限定支持；H-KD-002仍PROPOSED；H-U1为当前候选NOT_SUPPORTED；H-U2/H-V1/H-V2为PARTIAL；受测K3/K2-local教学配置NOT_SUPPORTED；T001任务候选失败但未评软图，相关知识质量假设仍INCONCLUSIVE。`Pfa_cell≈1e-6`仍NOT_VERIFIED。
- A/B/C/D比较的内部建议为方向D作为当前证据叙事；方向B保留为条件机制问题，方向C暂停为实验主线，具体已失败候选停止。方向D的新颖性尚未由独立审查证实。总纲v1.4未修改。
- 机器材料：`W4/hypothesis_evidence_matrix.csv`、`direction_comparison.csv`、`decision.json`及方向记录。

### W5：交付

十章综合报告含表A–J；CURRENT_STATUS、RESEARCH_ROADMAP、ASSUMPTION_REGISTER、progress、decisions已据证据更新；配套研究摘要为指标语义、教师资格、假设复核和方向裁决四份文档。报告：`docs/stage_reviews/D2-A-R7-W_COMPREHENSIVE_REVIEW.md`。

## 必读材料与版本索引

请先读上述结果提交中的：

- `docs/RESEARCH_CHARTER.md`、`docs/CURRENT_STATUS.md`、`docs/RESEARCH_ROADMAP.md`、`docs/research/ASSUMPTION_REGISTER.md`、`docs/governance/CHATGPT_REVIEW_PROTOCOL.md`；
- `docs/progress.md`、`docs/decisions.md`及`docs/stage_reviews/D2-A-R7-W_COMPREHENSIVE_REVIEW.md`；
- `experiments/D2-A-R7-W/W0`至`W4`全部交付；
- `experiments/D2-A-R7-UV/master_protocol.md`、`U6`证据、`V1/protocol.md`、`V2/analysis.md`、`V3/analysis.md`、V3 H0/H1 metrics和runtime表；
- `experiments/D2-A-R7-UV/U4`训练历史与checkpoint manifest、`V2`训练历史和manifest；
- 评价实现入口 `scripts/run_d2a_r7uv_u5.py`、`scripts/run_d2a_r7uv_v_eval.py` 及R7-T连续估计实现；历史KD来源 `docs/stage_reviews/D1-E001_review.md`、E002/R5-C/R6-G/T001对应protocol、metrics和阶段报告；
- 提交 `0b0510ce72f8e0b970d65e2cf60a1d6ff76c325c` 与结果提交 `f1f18db6dbab08480235fc17d0d0c2da2021806c` 之间的差异，特别确认Charter未改。

没有运行项目测试套件；本阶段运行的只有冻结逐场景记录复算和CPU汇总脚本，没有模型推理或新实验。若复核发现缺失证据，请明确区分可追溯替代来源、未运行与负结果，不要补写不存在的结果。

## 请求审查的问题

A. correct-associated与Joint的指标语义是否已得到正确解决？事件复算是否足以排除实现错误，剩余解释边界是什么？

B. U/V结果和原冻结门是否被正确解释？U6局部收益、条件Pfa、V3迁移失败和DPCA次级机制之间是否存在冲突或选择偏差？

C. 现有局部学习优势是否足以构成可发表且可信的科研贡献？需要何种独立复现或更强传统参考？

D. 是否存在完成资格链的传统教师或D2-A候选教师？D1 APX15历史结果的范围是否划得合适？

E. 当前研究是否具备继续知识蒸馏的科学基础？教师正确性、软/硬知识质量、truth-only与truth-assisted控制是否充分区分？

F. 研究问题是否仍值得沿现路线继续？A/B/C/D中是否存在证据更强、信息价值更高的替代方向？

G. 研究总纲v1.4是否需要调整，或只需调整动态路线？如建议改总纲，请给具体文本和影响，但不得视为已经批准。

H. 哪些研究分支应停止、保留或重新审视？是否存在把一个候选的失败过度外推到整个方法族的风险？

I. 哪些结论已具备论文论证材料，哪些因单seed、低SNR、传统对照强度、数据适用性或多重比较仍不足？

J. 哪些核心结论还缺独立证据？对最优先的一项未来任务，请给最小可证伪方案、可能改变总判断的证据和停止条件。不得建议仅为延续阶段顺序而开展的工作。

## 最终回复格式

请按 `docs/governance/CHATGPT_REVIEW_PROTOCOL.md` 的四层流程分别完成工程正确性、实验科学性、研究主线和战略调整审查。最终严格按协议八部分格式交付：

1. 审查基准：SHA、工作区差异、Charter版本；
2. 工程正确性结论；
3. 实验科学性结论；
4. 总体目标贡献、科学问题价值、现路线和替代方向；
5. 创新性、论文价值及假设支持/证伪/未决；
6. 长期研究思路与唯一总裁决（CONTINUE / REFINE / REDIRECT / STOP）；
7. 唯一下一优先任务、最小可证伪方案、改变判断的证据和停止条件；
8. 证据缺口及结论适用范围。

请单独审查项目测试缺失、基线强度、训练充分性/单seed、盲测边界、教师/真值混淆、分层虚警、统计区间、选择/多重比较、计时范围和完整系统成本。区分已证实、反证、未决和推断。不要把本请求或内部REFINE当作独立批准，也不要把未运行实验写成结果。
