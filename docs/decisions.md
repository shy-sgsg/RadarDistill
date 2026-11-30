## 2026-11-30：独立Phase A–B工作包的B4裁决为REFINE

- **决定：** 对本用户授权的Phase A–B研究包，B4只选择**REFINE**。先取得可访问的真实公开非雷达设备数据，或冻结能辨识目标机制的独立基准，再判断是否形成Phase C方案。
- **依据：** UCI液压设备数据包未取得，公开实测结果为NOT_RUN；E001仅为已知阈值生成的2,400周期合成任务，测试仅18个独立run group/3个MLP种子。固定Logistic macro-F1为0.2214，Small/Medium分别为0.6495±0.0205和0.6767±0.0138；Medium样本量曲线按25/50/100%单调上升。另一方面Small接近120 epoch上限，Medium的NLL/Brier/ECE相对Small较差，Small/Medium区间重叠且未注册配对差区间。这些结果支持有限的生成器内学习与样本量现象，但不足以支持物理结构、教师知识或域外机制结论。
- **替代方案：** 不选CONTINUE，因为基准代表性与统计证据不足；不选PIVOT，因为合成任务仍可用于工具链和有限学习曲线诊断；不选STOP，因为现有证据未证明研究方向没有增量价值。裁决不等于承诺后续投入。
- **范围与影响：** 正式研究总纲v1.4未修改；独立v1.5仍是未采纳草案；Phase C–G仅在预研计划中定义，不获本决定授权。该REFINE独立于D2-A-R7-W主线的方向D/REFINE记录，不覆盖它。没有推送。
- **证据：** [Phase A–B综合报告](research/pivot_phase_ab/REPORT.md)、[E001分析](../experiments/RESEARCH-PIVOT-PHASE-AB-E001/analysis.md)、[方向阶段记录](stage_reviews/RESEARCH_PIVOT_PHASE_AB_direction_report.md)。

## 2026-11-30：D2-A-R7-W裁决 REFINE；动态路线优先方向D

- **证据：** W1明确correct-associated与连续估计Joint使用不同误差和事件，不存在严格包含关系；U6 UFFT的L1主端点通过但条件Pfa偏高；V3 UFFT→L3冻结主门与Range保护失败；V-DPCA关联改善依赖SNR/场景且低SNRJoint近零。W3没有找到当前静止杂波域完成运行资格、困难任务/连续参数保护、软知识质量及匹配学生收益链的教师。D1-E001的正蒸馏结果限于单目标AWGN；`Pfa_cell=1e-6`未验证。
- **决定：** 总纲v1.4保持不变；动态证据叙事优先转向方向D（能力边界、评价语义和适用性）。方向B保留为有界机制假设；方向C暂停为当前实验主线；U-RawDense、UFFT→L3、受测K3/K2-local教学及T001候选按已冻结证据停止。
- **边界：** 不据此开展新训练、KD、算法开发、盲测、真实回波或生产链更改；需独立审查方向D的科研新颖性。详细证据见[W4裁决](research/D2-A-R7-W_RESEARCH_DIRECTION_DECISION.md)和[综合报告](stage_reviews/D2-A-R7-W_COMPREHENSIVE_REVIEW.md)。

## 2026-11-29：完成 D2-A-R7-U/V V3 独立评价与 V4 综合归档

- **冻结门与结果：** V3 按 V1.0 的新身份、CAL/VER/H1 分割、checkpoint、阈值规则和统计门完成 L2/L3 评价。U-FFTDense−B1 在 L3 recalibrated CPI-Pfa 0.01、−10 dB correct-associated Pd 差 `+0.000326`（paired 95% CI `[0,+0.000814]`），未过 `+0.02` 主门；all-H1 Range RMSE ratio `1.09740`，CI上界`1.10866`超1.10保护。pooled H0 exact区间覆盖0.01不改变迁移失败结论。
- **次级机制证据：** V-DPCA-Dense−B3 association差在−10/0/+10 dB为`+0.07096/+0.57259/+0.93587`，但对应Joint差为`+0.00016/+0.02620/+0.22770`；−10 dB增益主要来自separated，partial-overlap正确关联Pd为0。次级比较无独立promotion cutoff，不当作未定义gate“通过”。停止当前UFFT→clutter迁移候选和本协议V-A路线；不追加训练/seed、蒸馏、blind或阈值调整。
- **技术失败保留：** 首轮V3 H0-CAL memmap SIGBUS、强烈但未直接量得的tmpfs quota/resource原因、V1 hash guard的无数据preflight拒绝、amendment 01及从batch1重放均保留。amendment只变更scratch位置，未改变科学合同。
- **最终证据与建议：** V4表A/B/C/D/E共22/522/522/10/4行，15幅图，汇总核验passed；V3 scene table 110,592行。综合报告见[`D2-A-R7-UV_COMPREHENSIVE_REVIEW.md`](stage_reviews/D2-A-R7-UV_COMPREHENSIVE_REVIEW.md)。总纲v1.4保持只读。内部建议REFINE；下一建议优先任务为pre-KD教师输出正确性/知识价值审计，属于待授权路线，不是本轮已执行实验。只在结果包提交后生成并单独提交唯一ChatGPT综合审查请求。

## 2026-11-28：完成 D2-A-R7-U/V V2 pilot，按冻结协议进入V3

- **证据：** V2匹配FFT/DPCA读出各完成12,800次CUDA更新；H0-CAL/H0-VER各36,864 CPI和H1-DEV 4,608 CPI完成。L3重校准CPI-Pfa 0.01工作点的全部H0 exact mixture 95%区间覆盖0.01。V-DPCA在L3正确关联Pd上相对B3及V-FFT有正的paired pilot差，但低SNR Joint近零，all-H1 Doppler RMSE仍约266Hz；U-FFTDense相对B1在−10dB V2差为+0.0013（95% CI `[0,+0.0033]`），range RMSE ratio上界1.1215。明细见[`V2/analysis.md`](../experiments/D2-A-R7-UV/V2/analysis.md)。
- **决定：** V2是冻结protocol中的pilot/development阶段；不凭V2 H1结果改模型、loss、阈值、预算或架构。进入独立身份V3，执行原定L2/L3 CAL/VER和H1迁移gate。V3仍是本授权路线唯一的独立迁移判断。
- **范围与停止：** 不增加模型/seed，不扩训练，不做KD、blind、1e-6或生产链更改。V3若不通过原定UFFT迁移或候选保护门，保留负结果并按protocol停止当前V-A。

## 2026-11-28：冻结 D2-A-R7-U/V V1.0，开放唯一 V-A 数据前置门

- **目标与证据：** 执行U6/V0唯一选择的V-A，用独立L2/L3数据检验U-FFTDense迁移和DPCA/FFT固定前端配对学习读出的机制差异。V1身份builder在基准提交`6f85e17b7f8a4e8472bfc0d84aac534d14f8c8b4`扫描740个tracked文本文件，共519,906,008 bytes、95,049个历史seed和1,821,568个scene ID；冻结V2/V3计划含251,272个scene ID与7,853个generator batch seed，历史seed/ID冲突和split间重叠均为0。
- **冻结内容：** V1 protocol/config、实现源码与直接依赖、身份和seed清单SHA均记录在`experiments/D2-A-R7-UV/V1/implementation_manifest.json`；训练只允许两种匹配读出，各12,800步。checkpoint仅在800步间隔候选中选择，400步其他validation只监控。具体实现和工程检查见`experiments/D2-A-R7-UV/V1/implementation_report.md`。
- **优先理由与影响：** 身份审计和实现检查通过，故保持V0选定分支；B3仅作为需独立校准/验证的V阶段物理基线。研究总纲、历史U协议、U5阈值、blind和1e-6范围不变。V2/V3数据尚未生成，V-A没有性能结论。
- **入口条件与停止：** no-data/model preflight已在AISAR RTX 3050 Laptop `cuda:0`通过，`CUBLAS_WORKSPACE_CONFIG=:4096:8`，实际GPU forward输出`[2,130,32]`并匹配U-FFTDense初始化；generator未调用。首次preflight bookkeeping failure保留在V1/cuda_preflight_failure.json，修复后的通过证据在V1/cuda_preflight.json。任何身份、common-pair、R7-T/B3 parity、checkpoint或样本计数错误都停止正式评分并保留技术失败；冻结V3门失败则停止当前V-A，不追加模型、seed或训练预算。

## 2026-11-28：完成 R7-U U6/V0，选择 V-A 静止杂波协同验证

- **证据：** U5在新L1 split完成98,304 H0-CAL、98,304 H0-VER和6,144 H1-DEV CPI；R7-T batch score/local-peak parity为零分数差、零mask不匹配。U6从同一提交 ac82c3b 的冻结输出生成六张能力/配对表和十张图，分析见 experiments/D2-A-R7-UV/U6/RESEARCH_REVIEW.md。
- **主门：** pooled CPI-Pfa 0.01、−10 dB下，U-FFTDense−B1正确关联Pd差+0.11377（配对95% CI [+0.09862,+0.12891]）；U-FFTDense pooled H0 CPI-Pfa=0.009552，保守exact mixture 95% CI [0.008657,0.010579]覆盖0.01；all-H1 Range/Doppler RMSE比0.79093/0.83488，区间上界0.86393/0.90118；0/+10 dB Joint差区间下界均高于−0.02。U-RawDense−B0主Pd差−0.15283（95% CI [−0.16993,−0.13671]），未通过。
- **关键限制：** U-FFTDense同一pooled threshold下−10 dB条件H0 CPI-Pfa=0.02609，0dB=0.00256、+10dB无事件；主门按冻结的pooled exact mixture规则通过，但不等于每个SNR都达到0.01。Detected-H1子集在−10dB的Range/Doppler RMSE也高于B1，须与all-H1未阈值top-score诊断分开报告。
- **V0裁决：** 按冻结决策树唯一选择 **V-A**。问题是U-FFTDense的L1低SNR收益能否迁移至静止杂波L2/L3，以及审计过的DPCA/FFT前端在配对学习读出后是否有增量。R7-B只证明声明合成几何的DPCA物理计算与数值一致性，不证明B3检测阈值、Pd或教师资格；V阶段需对B3用独立H0数据校准并验证。
- **替代路线：** 不选V-B，因为当前候选通过all-H1参数和Joint护栏；不选V-C，因为主任务及pooled H0门通过；不选V-D，因为scene/样本审计、阈值隔离与R7-T parity未发现实质实现/统计缺陷。
- **停止条件与边界：** V1必须在生成V数据前冻结方法、物理输入、匹配对照、种子/scene身份、L2/L3样本量、阈值迁移与重校准、统计、资源和停止门。失败保留为负结果，不添加第二机制。总纲v1.4、U5阈值、历史协议、final blind和1e-6边界保持不变。

## 2026-11-26：D2-A-R7-T 完成有限 cell-level 检测研究；CONTINUE 至新 protocol 设计

- **结果：** protocol v1.1 完成 86,016 个唯一 L1 synthetic CPI。G0–G4通过，G5有限工作点已刻画，G6 H1检测/参数/Joint完整测量。CA-CFAR global pooled Pfa 为1e-2: 0.010005（95% CPI-cluster CI [0.009990,0.010020]）、1e-3: 0.0009952（[0.000990,0.001000]）；fixed-CUT family upper仍高于nominal。Raw FFT pooled接近nominal但SNR分层严重失配。−10dB CA-CFAR Pd=0.9927、target-near=0.8989、Joint=0.8208。
- **判断：** 唯一主裁决 **CONTINUE**，仅支持提出并冻结一个truth-only学习式Dense CUT候选/关联实验，不授权在本阶段启动训练、KD、blind或1e-6资格。总纲v1.4不改。`Pfa_cell=1e-6`保持`NOT_VERIFIED`。
- **下一项与停止条件：** 新协议用同一cell-Pfa匹配CA-CFAR/FFT与学生，保留独立H0和SNR/fixed-CUT保护；若同Pfa下target-near/Joint无增益或虚警转移不稳，停止该候选。详见`experiments/D2-A-R7-T/T7/research_decision.md`及`docs/stage_reviews/D2-A-R7-T_review.md`。

## 2026-11-26：完成 R7-A–E；R7-F暂不启动

- **证据：** R7-D在AISAR RTX 3050 Laptop CUDA上完成47个历史checkpoint和7种传统方法的新L0/L1共同场景复评。R6-J4混合学生只在部分中低SNR获得最高受测学生检测/Joint点值；传统FFT/profile-ML的中高SNR连续Doppler误差更低。所有R7-D方法均为CPI级检测分数，没有dense CUT图。R7-A正式cell级校准/验证未完成，故`Pfa_cell≈1e-6`仍未验证。R7-B仅支持声明合成几何内的DPCA实现；7kg工程链未获输入/版本/许可/正确性比较资格。
- **决定：** R7-A至R7-E本轮范围完成，综合阶段结论为REFINE。G5未通过，不启动新的模型训练、蒸馏或final blind。保留历史60行R5/R6摘要和全部负结果；用`experiments/D2-A-R7/unified_performance_matrix.csv`作为全项目统一长格式性能主表，并在R7综合报告中列出同场景摘要及教师表。
- **下一步建议：** 先另行预注册L1 dense CUT评分接口、匹配FFT/局部CFAR参考、独立H0阈值校准/验证及样本预算，再根据实际cell级结果重审R7-F准入。此建议不表示新实验已启动。

## 2026-11-26：启动 D2-A-R7 基础性能重建与统一性能矩阵

- **触发证据：** R5/R6的60条方法记录来自多个开发split和阈值口径；C3条件虚警门未解决，传统B3的15.406 dB历史CCR定义需要复核；当前没有模型具备单元级`1e-6`验证证据。历史无杂波D0/D1结果与R5/R6模型也没有统一复评。
- **决定：** 按用户明确批准的R7路线先完成R7-A至R7-E：定义/测试单元级Pfa并审计历史口径；分量级核查DPCA和教师；只读检查7kg工程参考；统一评价可恢复学生和传统方法的L0/L1无杂波能力；再决定是否有新训练资格。未通过G5不启动R7-F训练、蒸馏或final blind。
- **报告要求：** 用户明确要求“各模型在不同数据集上的检测能力和参数估计能力，以及教师表现”完整记录为统一表，并作为最终报告的一部分。表按方法×数据集/split×SNR/条件组织，保留证据路径、虚警单位、样本量、训练/参数量、RMSE和不适用/缺失状态；旧60条汇总只作历史输入，不作为完整最终表。
- **总纲：** 用户授权的v1.4定向修订单独提交为`029d6c9`并推送到`main`。Q1–Q10、旧协议、历史负结果和研究主题保留。
- **边界：** `/home/shy/AIR/7kg`只读，不整体复制或提交私有内容；项目最终仍需小于20GiB。正式低虚警验证依赖实测独立样本和资源预检，不作尾部外推。

## 2026-11-26：停止当前 R6-J4 参数化并完成 R5-C/R6 综合归档

- **证据：** R6-J4在AISAR RTX 3050 Laptop `cuda:0`以seed909对matched J1-J完成25,600 updates和同场景独立开发评价。J4−J1-J可辨识C2+C3 joint差`+0.03255`（95% CI `[+0.02408,+0.04080]`），总体Pd与Range保护通过，但Doppler RMSE ratio CI为`[1.723,2.085]`，C3六格familywise Pfa门失败；最难格joint从J1-J 10.35%降至J4 2.15%。结果见`experiments/D2-A-R6/R6-J4/metrics.json`及`analysis.md`。
- **决定：** 按冻结门停止当前J4参数化；不启动J4多seed、蒸馏或final blind。R6-H/I/J4当前候选均未同时达到任务收益、估计保护和C3逐格虚警要求，P7正式确认不启动。该决定不外推否定所有物理驱动联合结构。
- **综合发现：** R5-C/R6表明，truth-only学生能在受测合成开发集上学习有用检测/参数信息，部分更大模型/联合结构提升某些端点；但低虚警与连续Doppler仍限制候选晋级。已测K3/K2-local没有显示独立蒸馏收益；物理教师知识质量不能代替学生最终任务收益。
- **交付与边界：** 60行模型/教师总表及阶段综合分析见`docs/research/D2-A_model_performance_matrix.md`。整条路线的内部阶段材料齐备后，仅编写一次ChatGPT综合审查请求。研究总纲v1.3、已冻结协议、历史负结果和用户未跟踪数据保持不变。

## 2026-11-24：停止 R6-I 单一尺度校正，推进独立的 R6-J4 工作包

- **证据：** R6-I校正的C3 pooled Pfa差为`−0.00905`（95% CI `[-0.01180,-0.00627]`），未达到至少下降0.01的门；overall Pd差`−0.01921`（`[-0.02230,-0.01611]`），非劣门失败；C3六格familywise门仍失败。虽然C3 pooled Pfa由0.09985降到0.09080，SNR10三个C3格升至0.1742–0.1836，说明总体值掩盖逐格失稳。复算13组指标与保存结果完全一致；见`experiments/D2-A-R6/R6-I/analysis.md`和`runtime_recovery.json`。
- **决定：** 按冻结协议停止这一个单斜率校正，不在相同开发数据上继续搜索变换、不启动P7多种子或final blind。R6-I是检测分数候选的负结果，不否定物理驱动联合候选J4；根据用户批准的R6路线和既有J4设计，下一步开展独立protocol、实现正确性和G0/G1前置检查。J4若不通过自己的前置门则不训练。
- **边界：** 保留R6-I所有预测、指标和失败门；不改研究总纲v1.3、R6-H/R6-I冻结协议或历史结论。整条R5-C/R6路线完成后才准备一次ChatGPT综合审查请求。

## 2026-11-23：冻结 D2-A-R6-I 单一可观测分数尺度校正

- **触发证据：** R6-H CNN-SSM−CE-TCN的C2+C3 joint差为`+0.03016`，但Range RMSE ratio为`1.070`、上界`1.165`，且三臂均未通过C3六格familywise Pfa门。R6-A困难C3 partial-overlap/SNR0格AUC约0.596，R6-B hard-negative没有证明最终joint收益；因此R6-I只检验是否存在额外的可观测分数尺度漂移，不预设单纯归一化足以解决弱可分性。
- **决定：** 对固定R6-H seed808 CE-TCN/CNN-SSM和B3执行一次新场景、无训练的匹配评估。只用H0 `h0_scale_fit`拟合一条CNN-SSM presence logit对每CPI稳健IQ功率的右尾斜率；另一H0 split独立设阈值，独立H0验证及H1开发数据评估。校正CNN-SSM与raw CNN-SSM做配对比较。
- **冻结边界：** 场景、阈值、Pfa、paired bootstrap、任务保护和P7准入门见`experiments/D2-A-R6/R6-I/protocol.md`及`config.yaml`。不训练、不引入教师/KD、不在同一开发集上调试其它变换、不生成final blind；研究总纲与R6-H历史结果不变。G0/G1或冻结准入门失败即停止相应实验/候选。
- **交付时机：** 先提交冻结协议、代码和测试，再按门运行；R5-C/R6整条路线完成前不编写中途ChatGPT审查请求。

## 2026-11-23：完成 R6-H 并停止当前架构候选组的 P7 晋级

- **证据：** R6-H seed808三臂均完成冻结25,600更新和独立开发评价。SSM−CE-TCN C2+C3 joint差`+0.01931`（97.5% CI `[+0.01085,+0.02778]`），未达到+0.02点门；CNN-SSM−CE-TCN为`+0.03016`（`[+0.02214,+0.03798]`），但Range RMSE ratio为1.070、区间上界1.165，未过1.05保护。所有三臂C3六格familywise Pfa均失败；最难C3格CNN-SSM Pfa点估计0.1048。完整分析见`experiments/D2-A-R6/R6-H/analysis.md`。
- **决定：** R6-H阶段为REFINE；不将当前SSM/混合候选晋级到P7多种子确认，不生成final blind。该决定限定于本轮冻结实现和仿真；不否定所有SSM/混合架构，也不改变教师知识结论。
- **路线调整：** P7候选确认暂停在候选选择门。下一优先任务是独立预注册一个仅使用可观测IQ/背景统计的C3检测分数稳健化比较，保留CE-TCN、CNN-SSM和B3匹配基线及独立H0校准/验证；若通过任务与虚警保护，再冻结P7多种子确认；若失败则停止当前分数搜索并复核可辨识性。
- **资源/边界：** 25,600步末端validation仍较22,400步改善约1.0%–1.9%，不能声称训练上限；不追溯延长单臂。训练/验证owner缓存已按R6-H清理规则删除，模型、history、scene manifest、metrics、分析和stage report保留。研究总纲v1.3、R6-H协议与历史负结果不变；本路线最终审查请求仍待整项范围收尾后一次提交。

## 2026-11-21：按用户通知恢复 R6-H 冻结训练

- **恢复证据：** 用户在明确暂停后再次通知继续训练。R6-H G0/G1均已通过；CE-TCN和复数SSM各有完成25,600步的训练记录。CNN-SSM暂停前history到2,800，best checkpoint为2,800，last resume checkpoint为2,400。
- **执行决定：** 重启原`train-all`入口。它续接C/S完成记录，并从CNN-SSM update2400的完整优化器/RNG checkpoint恢复；协议、seed、有效batch、microbatch、损失、更新预算和数据不变。final blind未授权。
- **当前边界：** 最近可见CNN-SSM history仍到update2400；进程持续运行、CUDA上下文存在，但GPU利用率偏低，精确瓶颈尚未定位。暂不改冻结实现或参数；这不是R6-H效果结论。完成训练后还须做一次独立评价、分析和内部阶段报告。
- **审查时机：** 不创建或更新ChatGPT审查提示词。R6 P0–P7所有目标及交付完成后一次性提交综合审查包；缺少中间审查不阻塞已授权路线。

## 2026-11-15：按用户授权冻结并推进 R6-H P4 架构补充筛选

- **触发与主线：** 用户明确表示GPU可用并要求开始训练。R6-H检验复数对角SSM及CNN-SSM能否在真值监督下学习慢时间频率与检测/参数任务，补足R6-E未覆盖的序列状态模型；R6-G的K3教学收益未通过，不意味着应停止独立的truth-only架构筛选，也不允许把本轮结果解释为教师教学证据。
- **场景独立性：** 使用AISAR重建R6-H计划并与现有manifests及R6-D/E/F/G注册计划比较。R6-H计划302,360个scene ID，split间重叠0；现有manifests含996,472个唯一ID；R6-D/E/G注册计划各302,360个，R6-F为246,160个；与历史ID重叠0。该冻结前只读复核不代替冻结提交上的正式G0。
- **决定：** 依用户授权将R6-H protocol/config冻结为v1.0、标记`preregistered`并允许进入G0/G1。G0须先通过完整scene-ID、实际CUDA、磁盘、参数量和提交检查；G1须确认三臂实现与小样本学习能力。任何门失败均不得开始正式训练。
- **边界：** 训练监督仍为E1物理真值，三臂CE-TCN/复数SSM/CNN-SSM顺序执行、每臂25,600 updates、effective batch64、FP32，既有科学预算与指标不变。final blind未授权；不修改研究总纲或R6-G等历史结果；不提前写ChatGPT阶段审查请求。

## 2026-11-15：完成 R6-G 教师教学 pilot，停止当前 K3 全图分支

- **证据：** R6-G v1.0.1 的 T0/T1/T3 在 RTX 3050 Laptop `cuda:0`、FP32 下均完成51,200 updates，并完成独立 H0 calibration/verification 与 H1 development。T1−T0 的 C2+C3 joint差为`−0.00130`（95% paired CI `[−0.00781,+0.00521]`），未达到`+0.02`收益门；Range/Doppler保护失败。T1−T3为`−0.01302`（`[−0.01953,−0.00673]`）。T3−T0为`+0.01172`（`[+0.00499,+0.01823]`），低于收益门且Range保护上界1.0576；T3是物理真值辅助控制，不是教师收益。所有臂C3六格familywise Pfa门均失败。困难C3部分重叠、0 dB场景的K3正确定位率为25/512（4.88%）。
- **决定：** R6-G P6单种子pilot结论为REFINE；停止当前K3完整RD响应在CE-TCN上的权重、温度、可靠性和时机搜索。不晋级本配置的formal seeds或final blind；保留T3小幅真值辅助结果和所有负结果。
- **路线影响：** 这项结果不否定所有教师或知识形式，也不改变研究总纲v1.3。R6-H仍为`execution_authorized: false`草案，需另行授权，并通过完整scene-ID审计、协议冻结及G0/G1后才可训练；GPU可用本身不替代这些前置门。P7须待R6-H完成或按预注册门停止后再冻结。
- **资源和材料：** 按R6-G owner清单删除训练IQ与K3/T3目标缓存，共14,641,188,309 bytes（13.636 GiB）；工作区现约1.3 GB（1.26 GiB）。保留scene manifests、模型checkpoint、history/records、逐场景预测、指标和分析；未触碰其他阶段或用户未跟踪文件。

## 2026-11-05：将R6-H列为R6 P4的有门控补充筛选

- **证据：** R6-E已经完成CE-TCN与当前RAX候选的有界筛选，但未覆盖复数对角SSM/CNN-SSM。R6-H协议和任务对齐仍为draft，且明确要求R6-G安全结束、GPU释放、全仓scene-ID审计及独立G0/G1后，才冻结和运行；目前没有R6-H正式数据或训练结果。
- **预备数据审计：** `b724a19`上只读扫描现存相关manifests得到996,472个唯一历史scene ID；R6-H暂定计划与历史ID和R6-G完整配置计划均无重叠，两个R6计划各有302,360个唯一ID。该结果不是G0，R6-G完成并生成评价manifests后仍须重跑全仓审计。
- **路线决策：** P4由“R6-E完成”细化为“R6-E完成，R6-H作为有前置门的SSM/混合架构补充”。不打断或争用R6-G；R6-H前置门不通过时保留原因并停止该补充候选，通过后才按草案开展匹配筛选。R6-H完成或停止后再冻结P7候选与确认计划。
- **范围与影响：** 不修改R6-G或其他冻结protocol、模型配置和结果，不改研究总纲v1.3，不把单个RAX结果外推到Transformer/SSM家族。R6-H目前仍未获执行授权，final blind仍未授权。
- **后续审查：** 不写中间ChatGPT审查请求；R6 P0–P7目标完成后按当前规则只提交一次综合审查材料。

## 2026-10-29：按用户要求将R6 ChatGPT审查收束到整项路线结束

- **决定：** R6-A/B及后续R6内部阶段继续保留各自结果、分析和阶段报告；不再为每个里程碑提前起草或提交ChatGPT审查请求。待用户批准的R6 P0–P7目标全部完成后，提交一份包含整体研究方向评价的综合审查请求。缺少中间审查不是已批准后续阶段的默认阻塞条件，冻结协议明确要求审查前置的事项除外。
- **对R6-B的影响：** R6-B冻结hard-negative结果不改、不追加训练，也不晋级多seed；改变的仅是外部审查请求时机。按既定路线进入R6-C，测试容量、训练充分性和数据规模。
- **训练预算：** 用户指出12,800 updates可能尚未逼近网络学习上限，并授权后续实验在公平条件下适当增加训练。R6-C预注册12,800起步，按验证趋势最多延长至51,200；所有比较臂共享effective batch、总updates、数据暴露计划、优化/学习率计划和checkpoint规则。训练集规模或batch作为单独因素比较，避免混杂。训练日志按预设间隔记录，不逐update写盘。
- **研究总纲：** 不修改 `docs/RESEARCH_CHARTER.md` v1.3；R6动态路线与历史冻结结果保持不变。

## 2026-10-29：R6-B未证明hard-negative收益，先独立审查

- **证据：** R6-B branch R在RTX 3050 Laptop CUDA上以seed303顺序训练truth-only与training-H0 hard-negative各12,800 updates、有效batch64。HardNegative−TruthOnly在全局Pfa 0.05下joint差为−0.00212（paired 95% CI `[-0.00651,+0.00195]`），C3和预选困难格joint差分别−0.00260和−0.00391，区间均跨零。全局0.05与0.01虚警上界未过门；0.001仅全局通过，C3/困难格未通过。更新12,000验证任务损失最低，12,800略回升。
- **决定：** R6-B为 **REFINE**，不对当前hard-negative策略做多seed确认，不开展KD或final blind。保留所有单seed结果，不把区间跨零解释为等价。
- **训练预算：** 本轮冻结的effective batch64与12,800 updates不改。用户允许后续全新实验公平增加更新数、并探索至多两倍batch。未来若认为训练预算是关键混淆因素，应另立匹配实验，让全部组共享有效batch、updates、数据暴露、优化计划和checkpoint规则；分离预算效应与hard-negative效应。R5-A的长程改善可支持研究该问题，但不能证明R6-B会因延长而获益。
- **下一项唯一优先任务：** 提交R6-B独立ChatGPT阶段审查。审查前不追加训练或启动新路线；审查后再决定是否注册独立预算诊断。Charter v1.3与所有冻结协议保持不变。

## 2026-10-29：R6-A困难格选择R6-B hard-negative分支

- **证据：** 在同一批新开发场景上，Medium全局0.05工作点joint success为0.8306、全局Pfa单侧exact95%上界0.04996；condition 10（C3 partial-overlap/SNR0/CNR20）AUC为0.5956、Pd为0.2207、joint为0.0391。仅用R6-A H0 calibration和H1 development计算的hard-cell AUC为0.60324（95% bootstrap CI `[0.57085,0.63295]`），上界低于R6-B冻结0.70门；没有读取H0 verification。
- **决定：** 按冻结选支规则只执行R6-B R分支：新训练数据上 matched truth-only Medium 对照 training-H0 hard-negative-resampled Medium。相同初始化、样本计划、12,800 updates、有效batch64和损失设置保持一致；hard mining只用train split。branch selection已由`58ba8bd`的脚本复现，并以`b3ad8a5`提交结果。
- **影响：** H-R6-DET-001按“困难格有充分条件可分性，主要问题是分数尺度/固定阈值迁移”的合取表述不获支持；分数尺度是否也有贡献仍未测。有限训练集hard-negative干预可检验学生是否能减少困难H0误报，不足以据此宣称已解决conditional Pfa。
- **批量与停止：** 当前R6-B有效batch64是冻结公平比较条件，不因空闲显存增大。未来独立训练实验可预注册至多2×batch的matched对照。若hard-negative只降低Pfa但损害Pd、参数估计或joint保护，则停止该分支，不做多seed或final blind。
- **边界：** R6-A是development，不是blind；Medium单checkpoint不估计seed方差。R5-C教师分支STOP及总纲v1.3保持不变。

## 2026-10-28：停止R5-C当前教师内容分支，优先推进R6-A

- **证据：** seed303的T1/T2相对T0，C2+C3 joint差分别为`−0.0104`和`−0.0138`，两者均未达到预注册`+0.02`门；T1/T2均未通过全部任务/C3虚警保护。T3 truth-assisted控制差`+0.0156`为描述性结果，不能计为教师收益。四臂C3 H0 Pfa为`0.182–0.203`，均高于0.10晋级门。
- **决定：** 停止K3/K2-local当前教学内容分支；不进行教师知识多seed确认、教学时机/可靠性权重搜索、完整R5-D机制实验或final blind。原R5-C教师审计G4 PASS及全部历史负结果保持不变。
- **研究方向：** 整体判断为 **REFINE**。教师软知识的学生收益假设H-TEACH-002在本pilot范围内记为NOT_SUPPORTED；T3结果保留为truth-assisted描述性对照。下一项唯一优先任务是已批准的R6-A同场景检测与参数估计基线，诊断条件内可分性、阈值迁移和实际候选估计误差。
- **清理/范围：** 按stage manifest删除四个stage-owned train/validation IQ memmap，总项目占用15,160,472,696 bytes；总纲v1.3未修改，未删除其他未跟踪用户文件。
- **材料：** `experiments/D2-A-R5/R5-C-teaching/`、`docs/stage_reviews/D2-A-R5C-teaching_pilot_review.md`、`docs/CURRENT_STATUS.md`、`docs/RESEARCH_ROADMAP.md`。

## 2026-10-28：R6分阶段路线纳入动态计划，研究总纲保持v1.3

- **依据：** R5独立审查认为下一项优先工作是受保护的T0–T3教师教学pilot；用户另外批准R6研究设计与分阶段执行，不要求等待R5-D机制研究。当前固定阈值跨条件问题、检测与候选参数误差的相对贡献尚未由新同场景数据确定。
- **决定：** P0先完成独立冻结的R5-C T0–T3；P1开展R6-A同scene基线和R6-B大样本低Pfa诊断；之后按证据依次评估容量/训练/数据规模、联合D/P/J、有限架构代表、混合处理链和教师协作。R6 GPU运行与当前R5-C学生训练串行，R6-D科学pilot依赖R6-A/B瓶颈证据。
- **总纲审查：** Charter v1.3已足以覆盖低虚警检测、容量/架构、联合任务、教师学生知识和混合链研究；R6的协议与阶段安排属于动态执行细节，本次不改 `docs/RESEARCH_CHARTER.md`。
- **停止/证伪：** R6-A条件ROC差时不以阈值校准替代表示改进；R6-B只运行一个由非verification证据选出的候选，任务保护失败即停止；R6-D实现/资源门失败则停止具体候选，不外推到模型家族。
- **材料：** `docs/superpowers/specs/2026-10-28-d2-a-r6-research-design.md`、`docs/superpowers/plans/2026-10-28-d2-a-r6-implementation-plan.md`、`docs/task_alignments/D2-A-R6_alignment.md`、`experiments/D2-A-R6/`。当前仅完成设计和协议准备，未产生R6实验结果。

# 技术决策记录

## 2026-11-04：整合R5-C与R6近期研究路线，R6-G训练不中断

- **当前状态审计：** R5-C T0–T3四臂已按v1.0冻结协议完成，T1/T2未达教师收益门且C3绝对Pfa保护失败；不重跑、不把R5-C数据当作R6。R6-A至R6-F各自冻结实验均已完成。当前RTX 3050 `cuda:0`训练任务属于独立D2-A-R6-G v1.0.1，T0/T1/T3依次训练；最后一次进程记录仍在T0，尚无R6-G训练/评价结论。不得中断或重启。
- **路线映射：** P0=R5-C完成；P1=R6-A/B完成；P2=R6-C完成；P3=R6-D完成；P4=R6-E完成当前有界架构筛选；P5=R6-F完成开发链比较；P6=R6-G进行中；P7尚未启动。P0–P5均为有边界的开发证据，不代替跨seed确认。
- **总纲审查：** `docs/RESEARCH_CHARTER.md` v1.3已覆盖低虚警、训练/容量、不同归纳偏置、检测/参数/联合任务、教师教学和完整处理成本；本次只是阶段优先级与执行状态更新，不修改总纲。R6-E只测试当前CE-TCN与RAX配置；SSM/Mamba、ConvNeXt式、多尺度或其他Transformer仍未评估，不得将RAX单例负结果外推至家族。
- **P6执行边界：** R6-G已冻结K3完整响应与CE-TCN，matched T0 truth-only、T3 truth-assisted，G0/G1通过。先完成全部51,200 updates/臂，再做独立H0/H1评价与错误分层；不开展额外权重、温度、教师可靠性或教学时机搜索。当前结果不能提前作蒸馏结论。
- **P7前置规划：** 等R6-G结果后再冻结候选。若教学收益门未通过，停止当前K3教学分支；不能因为CE-TCN相对任务表现较强就忽略C3 familywise Pfa失败。正式确认须用独立场景、至少三训练seed、按验证曲线/资源预算匹配的训练计划，并预先核算0.05/0.01/0.001工作点及条件样本量；1e-4只有资源与样本量门通过时才做探索。final blind未获授权，P7当前不生成。
- **治理与交付：** 不写中间ChatGPT审查请求，也不因缺少审查阻塞已批准阶段；P0–P7全部目标完成后只提交一次综合审查请求。保留所有历史负结果、未跟踪用户源码包及冻结协议；owner-scoped缓存只在对应运行完成后清理，最终项目占用再核验20 GiB限制。

## 2026-11-04：R6-F完成，进入有界R6-G教学pilot设计

- **证据：** R6-F v1.0.2六链开发评价中，B（CE-TCN原生链）相对A（B3+4×FFT）的C2+C3 joint差`+0.57813`（99% paired CI `[+0.56141,+0.59397]`），Pd、range、Doppler相对保护通过；但B及其余五链的C3六格familywise Pfa门均失败。C/F的profile-ML预测候选链Doppler RMSE约149.61 Hz；D继承B3检测率，未带来joint收益。结果只适用于当前seed与development场景。
- **决定：** R6-F为REFINE，结束本轮A–F链比较，不追加阈值/分数/估计器搜索或final blind。CE-TCN保留为任务能力较强的开发学生候选，不赋予低虚警资格。R6-F没有KD证据。
- **下一步：** 按R6 P6进入R6-G协议与前置实现，最多选择一种有任务依据的知识表示，与matched truth-only及必要truth-assisted控制对照；冻结相同学生、种子、场景、更新预算和模型选择，预设教师错误分层/C3保护。训练前不搜索教师可靠性网络、权重、温度或教学时机。若知识无法通过前置保护门则停止该候选。
- **治理：** 保持RESEARCH_CHARTER.md v1.3；不修改R5-C和R6-F冻结协议/结果。R6所有获批目标完成后再提交唯一综合ChatGPT审查请求。
- **材料：** `experiments/D2-A-R6/R6-F/{protocol.md,config.yaml,metrics.json,analysis.md,figures/}`、`docs/stage_reviews/D2-A-R6F_review.md`。

## 2026-11-03：R6-E筛选CE-TCN进入R6-F，停止当前RAX候选

- **依据：** D2-A-R6-E冻结单seed606架构比较完成。CE-TCN相对J1-J的可辨识C2+C3 joint差`+0.02713`（97.5% paired CI `[+0.01736,+0.03668]`），Pd、range和Doppler相对保护通过；公共相位旋转诊断与结构相符。RAX joint差`−0.39280`且Doppler RMSE比`2.8927`。三者均未通过C3六格familywise Pfa绝对门。
- **决定：** R6-F优先使用CE-TCN作为NN端到端候选，J1-J作为匹配学生参考并保留冻结传统处理链。CE-TCN尚不是合格低虚警检测器，不据单seed开发结果宣称正式胜出。当前RAX候选停止扩展，负结果不外推至整个Transformer家族。
- **物理/蒸馏边界：** CE-TCN公共相位任务输出稳定不等于频移等变；±130 Hz频移残差p95仍约378–503 Hz。R6-E没有教师或蒸馏，不能回答教师教学增益。R6-G须在R6-F结果后，最多挑一种知识形式，与truth-only及必要truth-assisted控制匹配比较。
- **后续：** 当前优先阶段是R6-F完整混合链对比。每条全链独立校准H0、匹配场景并核算端到端链路；最终多seed/blind须在P7按冻结条件处理。综合ChatGPT审查请求只在P0–P7已授权目标完成后提交。
- **材料：** `experiments/D2-A-R6/R6-E/{protocol.md,config.yaml,metrics.json,analysis.md,figures/}`、`docs/stage_reviews/D2-A-R6E_review.md`。

## 2026-11-01：R6-E冻结代表性架构筛选及共同训练预算

- **触发证据：** R6-D在25,600 updates下表现出臂间验证最佳点不同；J1-J较早达到validation best，J1-D/J2-J在12,800之后仍改善。用户明确允许未来实验公平增加训练更新，并要求不因一般日志需要而逐optimizer update落盘。
- **设计选择：** 按R6 P4预注册J1-J、CE-TCN和RAX-Transformer。CE-TCN使用无复偏置复卷积、径向操作和模长读出，结构上保证公共相位等变/任务不变；RAX保留完整时间—距离网格做两轴attention，但不保证相位或频移等变。固定物理频谱层、教师知识、SSM和混合模型不进入本轮。
- **公平性：** 三臂新seed606、同scene IDs与配对采样序列、E1 truth-only、有效batch64、FP32、AdamW/cosine schedule、验证/checkpoint规则及51,200 optimizer updates；51,200是统一筛选预算，不是收敛结论，也不对R6-D追溯追加。若之后需要更长训练，按全比较组匹配的独立协议注册；log每400步、checkpoint每800步。
- **统计与保护：** 两个候选分别对J1-J比较C2+C3 paired joint；因两项候选对比，使用Bonferroni控制的双侧97.5% bootstrap区间。Pd、range/Doppler RMSE保护同样匹配区间；C3六格familywise Pfa绝对门独立判读。single-seed收益只用于候选筛选，不自动晋级blind。
- **场景边界：** AISAR预演审计22个现有manifest/selected清单、884,072历史ID；候选302,360个ID与历史及split间重叠均为0。G0正式运行前复核scene ID、CUDA设备、协议SHA与磁盘；G1未通过不生成正式Train/Validation。
- **依据材料：** `docs/superpowers/specs/2026-11-01-d2-a-r6e-architecture-screen-design.md`、`docs/superpowers/plans/2026-11-01-d2-a-r6e-architecture-screen-implementation.md`、`experiments/D2-A-R6/R6-E/protocol.md`、`config.yaml`。当前只完成设计与预注册；未开始训练，暂无科学结果。

## 2026-11-01：R6-D联合检测/参数pilot为REFINE，进入R6-E有界架构比较

- **实验范围：** R6-D protocol/config v1.2；seed505、RTX 3050 Laptop `cuda:0`、FP32、有效batch64；J1-D/J1-P/J1-J/J2-J四臂各25,600 updates。训练/验证为51,200/5,000对，独立H0 calibration/verification各120,000、H1 development6,144。没有KD、final blind或多seed。
- **任务结果：** J2-J−J1-J C2+C3 joint差`+0.04470`（paired 95% CI `[+0.03602,+0.05360]`），overall Pd差`+0.00130`并通过非劣保护，range RMSE ratio=`0.8966`并通过保护；Doppler RMSE ratio=`1.3066`（95% CI `[1.2015,1.4148]`），明显失败。J2的joint/range收益与频率估计退化并存，不做单指标晋级。
- **虚警保护：** J2-J verification总体Pfa=`0.04892`（单侧exact95%上界`0.04995`），C3 pooled Pfa=`0.09578`（上界`0.09778`）；但C3六格Bonferroni familywise门失败。整体或pooled Pfa不可替代条件保护。
- **训练预算解释：** J1-D/J2-J validation目标仍从12,800步后改善，最佳点分别20,400/22,800；J1-P/J1-J最佳点14,400步，之后验证损失回升。由此支持不同架构的训练充分性不同，但不表示所有模型可由追加更新获益或已收敛。用户允许未来新实验公平增加updates；R6-D冻结预算保持不变。R6-E可在protocol中注册更长的共同预算，并匹配updates、有效batch、scene exposure、优化计划、验证/checkpoint规则；训练history仍按固定间隔记录。
- **决定与范围：** R6-D **REFINE**。J2-J不进入formal seeds/blind，J1-J保留为联合baseline。按R6 P4进入R6-E有界架构比较，复数/序列候选限少数有理论依据的结构，保留Doppler/C3 familywise保护。R6-D不评价教师/KD、FFT/传统方法公平对比、相位不变性或频移等变性；旧阶段结论和研究总纲v1.3均不变。

## 2026-10-31：R6-C按冻结续训门停止，R6-D预注册更充分训练预算

- **依据：** R6-C v1.2 seed404、RTX 3050 Laptop CUDA、有效batch64、12,800-update matched screening完成。Medium在11,200–12,800 updates内validation task loss仅下降0.047%，XLarge反而上升约1.17%，且gap增加0.01442；Medium与validation筛选的XLarge未共同满足续训门。故未运行25,600/51,200更新，也不能声称12,800已接近极限。
- **容量证据：** Large/XLarge的C2+C3 joint相对Medium提高`+0.04644/+0.05404`，区间下界均大于0，其他相对任务/RMSE保护通过；但C3 pooled Pfa单侧95%上界为`0.10207/0.10266`，六格familywise门失败，不进入formal seed或final blind。
- **数据规模证据：** 51,200/102,400训练对在12,800 updates、有效batch64、总样本暴露相同下，joint差`+0.00673`（95% CI `[-0.00066,+0.01455]`），主增益门失败；Doppler RMSE次级指标有所改善，但C3 Pfa上界更高，不作主要泛化收益解释。
- **训练预算决定：** 用户明确允许后续新实验在不影响公平性的条件下适当增加updates。R6-C冻结protocol不追溯改变；R6-D作为独立新实验应预注册更充分的共同budget，且D-only/P-only/J1/J2各臂在更新数、有效batch、训练scene曝光、优化计划、验证与checkpoint规则上匹配。更长预算不是默认无限续训；需记录学习曲线和过拟合边界。除有明确诊断需要外不逐optimizer update写训练日志。
- **路线：** 按R6已授权P0–P7继续R6-D实现与G1正确性门；不因R6-C capacity相对增益绕过C3保护或启动blind。综合ChatGPT审查仍待整条R6完成；研究总纲v1.3保持不变。

## 2026-10-28：依据R5-C独立审查冻结一次T0–T3 teaching pilot

- **依据：** 独立审查针对结果提交 `7563c822e70afe761897ddd5e91bb64207720f89`、研究总纲 `docs/RESEARCH_CHARTER.md` v1.3，结论为 **REFINE**。审查同意开展一次受保护的T0–T3教学内容pilot，并指出R5-C G4通过不代表困难子组教师可靠；C3 partial-overlap / SNR 0 dB / CNR 20 dB的K3/K2-local正确定位率约4.1%。
- **决定：** 冻结独立 protocol/config v1.0：T0 truth-only、T1 truth+K3、T2 truth+K2-local、T3匹配truth-assisted控制；相同Medium width=96学生、初始化、新训练/验证数据、优化预算、truth任务损失、有效batch64及12,800 updates。T3不是教师组；物理真值持续作为主监督，教师错误位置仅进入其预注册辅助目标并保留离线分层。保留C3绝对Pfa≤0.10晋级门和困难教师错误子组报告。
- **门控：** 当前工作包提交并推送后先运行G0；通过后生成全新数据；T0–T3全部通过G1后，才运行一次匹配单seed pilot。若teacher arms未达到预注册joint增益或触发任务/虚警保护，则停止本教学内容分支，不做时机、可靠性权重、多seed或final blind搜索。完整R5-D机制研究等待pilot结果与独立审查。
- **边界：** 不修改研究总纲v1.3、R5-C G4、旧协议或任何历史结果。当前协议/实现提交尚未包含pilot运行结果；实际数据与训练状态须在后续动态记录中更新。

## 2026-10-28：D2-A-R5-C 教师知识质量审计通过G4，限提教学内容pilot

- **依据：** 按 protocol/config v1.1 完成4,352个独立新配对base scenes、三种冻结B3软响应形式和13,056条逐场景记录。数值、数据隔离与CUDA执行门通过；可辨识C2+C3上K1/K3/K2-local目标窗口lift均为正。K3−K1 top-cell localization为`+0.03125`（95% CI `[+0.02474,+0.03776]`），达到预注册`+0.02`增益门；全图归一化软质量未改善。C3 partial-overlap / 0 dB定位率仅2.1%–4.1%，须作为困难保护子组保留。
- **边界：** K2-local lift按教师自选距离门局部归一化且峰位置继承K3，不能与K1/K3全图质量直接比较。置信AUC未经校准；没有固定阈值检测器资格、学生侧教学收益、蒸馏、多seed或final blind证据。Medium学生C3 H0 Pfa=`0.18896`仍未满足绝对0.10保护。R5-B TFAS冻结G3 STOP保持不变。
- **决定：** Codex阶段建议 **CONTINUE**，但只支持提出一轮T0 truth-only、T1 truth+K3、T2 truth+K2-local、T3 matched truth-assisted的matched teaching-content pilot；不自动进入时机/可靠性机制搜索或正式多seed。先提交R5-C独立ChatGPT阶段审查，再据审查意见冻结pilot协议；保持总纲v1.3不变。
- **下一项唯一优先任务：** 完成R5-C独立ChatGPT阶段审查；如方向获支持，冻结并运行上述单轮T0–T3 pilot，保留C3绝对Pfa与联合任务保护。若teacher arms没有相对matched truth-only带来预注册任务增益，或以保护指标明显退化换取单项改进，则停止进一步蒸馏机制扩展。
- **证据文件：** `experiments/D2-A-R5/R5-C/{protocol.md,config.yaml,metrics.json,analysis.md,teacher_scene_metrics.csv}`、`docs/stage_reviews/D2-A-R5C_review.md`；运行代码SHA `58e422de7a9de1290d38ebbb206862e23b49ab42`。该独立合成开发审计不称为blind。

## 2026-10-28：停止 D2-A-R5-B TFAS 候选并提交独立审查

- **结果：** 按冻结 protocol/config v1.0，TFAS seed101、E1 truth-only、12,800 updates在 RTX 3050 Laptop `cuda:0` 完成。G0/G1/G2通过；G3失败。TFAS相对Medium的C2/C3 joint-success差为`−0.60449`（paired 95% CI `[-0.62598,-0.58350]`），自身C3 H0 Pfa=`0.15186`，高于0.10绝对保护。
- **解释边界：** TFAS优于训练真值常值基线，说明基础任务映射可学习；但检测/参数联合性能和公共相位/频移响应不足。此单seed、复用development结果只否定当前TFAS候选，不否定所有非CNN/attention结构，也不证明CNN已通过绝对门。没有教师、KD、多seed或blind结果。
- **决定：** 按预注册停止当前TFAS扩展，不追加seed、KD、Large、架构搜索或final blind。R5-B阶段总体待独立审查，建议 **REFINE**；总纲v1.3不变。
- **下一步唯一优先任务：** 将R5-B证据提交ChatGPT独立审查；审查前不启动R5-C/D。审查后再讨论一个有界的下一阶段。

## 2026-10-28：冻结 D2-A-R5-B 单一原始 IQ 时频注意力候选

- **决定：** 从非 CNN/复数/SSM/展开候选中，仅预注册约79.6K参数的分解式时域/距离轴 TFAS；对物理模型驱动展开只作数学适配审查，本轮不训练第二结构。
- **依据：** R5-A capacity pilot 显示 Medium CNN 有 C2/C3 参数与 joint 任务增益，但 C3 H0 Pfa绝对门失败；现有证据足以检验一个 matched raw-IQ 非CNN候选，不支持扩大模型或进入KD。相关雷达文献体制覆盖脉冲检测、R-D clutter、FMCW DOA/分类和sub-Nyquist sensing，均不是当前任务的直接收益证据。
- **冻结约束：** E1 truth-only，seed101，同一 frozen train/validation/calibration/verification/development ID与 R5-A 12,800-update pair schedule；Medium参数量±20%；主端点 C2/C3 joint gain≥0.02、paired bootstrap CI下界>0，继承任务保护且 candidate C3 H0 Pfa≤0.10。训练失败或保护失败即停止此候选，不做调参网格、KD、Large或final blind。
- **影响：** H-ARCH-003 进入 TESTING（目前只冻结协议，没有实现/结果）；R5-C/D 仍待学生任务和教师质量前置门。研究总纲保持 v1.3 不变。

## 2026-10-27：R5-A训练充分性结果支持扩展容量对照，停止当前固定相干候选

- **证据：** R5-A protocol v1.1 seed101、E1 truth-only S0/S2 均完成12,800 updates；两臂在6,400 updates均满足冻结续训规则。相同长程schedule下任务验证指标继续改善，支持H-CAP-001在本seed/数据范围内，但仍未观察到平台，不能断言容量或架构上限。
- **结果：** 复用E003开发集的S0 joint=0.8389、S2=0.6055；S2−S0 joint差−0.2334（95% CI `[-0.2488,-0.2188]`），C2/C3差−0.3945（`[-0.4189,-0.3696]`）。C3 H0 Pfa分别0.2041/0.1838，均高于冻结0.10保护。S2公共相位不变性没有转化为任务收益。
- **决定：** 当前S2固定相干前端候选STOP；保留S0作容量比较基线，但不宣称其已具备稳定C3检测资格。R5-A总体 **REFINE**；H-CAP-001限定支持、H-CAP-002待width-only对照、H-ARCH-003仍未检验。
- **下一步唯一优先任务：** 依R5-A冻结协议比较Small width=32与Medium width=96，保持数据、seed、loss、优化器、pair plan、有效batch和总更新相同。无预注册任务收益或任务保护失败即停止Large。暂不进行KD、formal多seed或final blind。
- **范围：** train/validation及校准、verification、development使用E003已知scene IDs；物理干预是开发诊断。没有新blind。累计训练时间缺失已记录；下一阶段runner会保存完整时间分段。分析见`experiments/D2-A-R5/R5-A/analysis.md`。

## 2026-10-27：批准并预注册 D2-A-R5 有界研究路线

- **授权与总纲映射：** 用户明确批准总纲 v1.3 有界修订和 R5 分阶段实际执行。路线服务于任务级 GMTI 学生与知识蒸馏总目标，涉及 Q1/Q2/Q3/Q4/Q6/Q8/Q9/Q10；不是独立 CFAR 项目。
- **证据与缺口：** E003 的 51,200 配对训练场景在 1,600 updates 中只遍历一次；S0 验证末段仍改善，S2 最后验证点达到该轮最低损失。当前单 seed结果不能界定充分训练性能、容量上限或一般相干表示能力。R3/T001 教师固定阈值资格失败、E002课程/K2 pilot无增益等旧结论保持不变。
- **决策：** 顺序执行训练充分性→width-only Small/Medium→单一轻量时频/慢时间注意力pilot→教师知识质量→最小内容/时机/机制实验。R5-A 主预算6,400 updates，末段趋势触发才连续延长至12,800。每条路线有独立停止门；先不进行多架构网格或自动启动所有KD臂。
- **结果状态：** 本记录只批准路线/预注册，不报告任何R5训练或科学结果；实验完成前不得将计划写作已验证结论。
- **总纲变更：** `docs/RESEARCH_CHARTER.md` v1.3 的范围限于新增学生训练充分性、容量、架构适用性、知识吸收问题及 Q10，事实更新 D2 当前状态。Q1–Q9、主题和冻结结果均保留；未来总纲正文仍须用户明确批准。
- **交付：** R5 design/plan、alignment、容量/架构/教师/机制研究说明及 `experiments/D2-A-R5/R5-A/protocol.md`、`config.yaml`。

## 2026-10-27：D2-A-E003 停止当前 S2 相干表示候选，路线保持 REFINE

- **总纲映射：** E003 对应 `docs/RESEARCH_CHARTER.md` v1.2 的任务级 GMTI 学生目标，主要关联 Q1/Q4，并涉及 Q3/Q8。总纲、历史冻结结果和实验协议均未改。
- **执行：** R0/R1/R2 前置门通过。S0 raw-IQ 与 S2 固定 28 通道复相干前端加 `28→6` 投影，使用同 seed 101、样本次序、TaskStudent 初始化、有效 batch64 与 1,600 次更新；只用 E1 物理真值监督，RTX 3050 Laptop `cuda:0`、FP32、串行训练。未使用教师/KD，未生成 final blind。
- **主要证据：** 两臂基础学习 G3 通过；总体 H0 Pfa 为 S0/S2 `0.04834/0.04749`，专用 C3 H0 Pfa 为 `0.18140/0.15283`，均超过 0.10 门。S2−S0 overall Pd 差 `−0.04736`、joint 差 `−0.21021`；C2/C3 joint 差 `−0.25928`（95% CI `[-0.28223,-0.23682]`），C2/C3 Doppler RMSE 比 `1.835`（`[1.720,1.959]`）。S2 公共相位判决一致率为 1.0，但不变性没有转化为检测/估计收益；G4 与主 joint-gain 门失败。
- **决定与范围：** 当前 S2 表示候选 **STOP**，不做正式多 seed、E2/E3 蒸馏或 final blind；D2-A 学生路线 **REFINE**。此负结果只针对本轮 28 通道特征、场景归一化、`28→6` 投影和单 seed 训练组合，不否定全部物理相干表示或 RadarDistill 长期目标。教师任务表现未在 E003 全量对比，蒸馏收益未测试。
- **下一项唯一优先工作：** 独立审查 E003，判断是否值得预注册不训练的表示归因诊断，区分固定特征、归一化和投影对 C1–C3 退化的影响。审查前不启动新训练或教师搜索。
- **清理与资源：** 仅删除 `cache_manifest.json` 所列 90 个可重建文件，共 14,232,309,192 bytes；清理后项目为 801,766,373 bytes（0.747 GiB）。清单外文件、用户未跟踪 GMTI 文件和原有用户数据均未改动。
- **审计文件：** `experiments/D2-A-E003/analysis.md`、`metrics.json`、`physical_consistency.json`、`compute.json`、`docs/stage_reviews/D2-A-E003_review.md` 与 `experiments/D2-A-E003/review_request.md`。

## 2026-10-26：D2-A-R4 维持 REFINE，不扩展当前 S1/KD 路线

- **研究依据：** R4服务于总纲的任务级 GMTI 学生目标，检查教师可靠性、复数数值尺度和学生相位/频移一致性；本项不是独立 CFAR 项目。总纲 v1.2 正文保持不变。
- **数值判定：** R4 正确 complex128 复尺度构造通过新 `1e-5` 诊断门；legacy complex64 先乘误差达`2.44e-4`，CPU/CUDA ACE分数最大绝对差`3.09e-4`但相对误差`9.30e-7`且没有峰值/决策翻转。因此不将`1e-4`作为统一门槛。T001历史 G1=`4.58e-5 > 1e-6`和FAIL保持不变。
- **教师/学生判断：** 按潜在参考幅度分位切片，T1 的 Pfa 为`0.046–0.052`，但 C3 H0 Pfa 仍约`0.178–0.217`；分层统计不是对 B3 的单场景 `X,aX` 干预，故不作该因果解释。T1峰值参数估计与B3一致，仍不是合格固定阈值教师。S1单seed改善Doppler RMSE但paired Pd/joint success下降；balanced phase敏感性仍只有0.909 agreement。
- **分析修订：** 发现原phase/shift首256 H1全部来自C0。原结果保留，并将固定种子、每组64例的后验复核单独记录，不改预注册门、不覆盖旧指标。配对 pilot 区间使用同一2048个新H1场景，不重训。
- **决定：** D2-A-R4定为 **REFINE**。不继续当前公共相位增强，不做正式三seed、教师蒸馏或final blind。唯一优先项为独立ChatGPT阶段审查；若研究价值获支持，再另行写新协议并经批准。旧T001、R3、E002结果和研究总纲不变。
- **容量与提交：** R4 pilot训练缓存已删除，项目约746 MB，低于收尾后20 GiB限制。采样复核代码分别提交并推送于`c496057`、`66c9631`；分析、CSV、图和状态文档待本次归档提交。

## 2026-10-26：D2-A-T001 教师候选按预注册门 STOP

- **实验版本：** 协议 v1.2；数据与CUDA教师评分运行于提交 `91dfb81673e45cad3f3330d90adc707a0cdf859d`。未修改 `docs/RESEARCH_CHARTER.md`、候选公式、种子、门槛或历史结果。
- **证据：** 4096 H0 covariance、15,000 calibration H0、15,000 verification H0、12,000 paired development scenes 全部完成。候选CUDA covariance拟合47.95秒；候选推理相对CPU batch=1快7.40×、batch=16快15.63×，但整阶段因场景仿真/CPU旧基线/CPU bootstrap共用时3539.7秒。总体Pfa为0.05007、exact单侧95%上限0.05309，但C3、SNR0、CNR20三个大组上限为0.125–0.127。C3 partial-overlap/SNR0/CNR20中ACE×AMF joint success=0、B3=0.01、T1=0.004；A/B/C pooled Pd、joint相对T1差分别为−0.2267和−0.2441，区间均完全低于0，Range/Doppler RMSE差分别+3.353 cells、+93.822 Hz。G1公共尺度最大误差4.58e−5，高于1e−6冻结门；目标单独频移诊断的峰值未跟随四种注入频移。
- **决定：** G1/G2未通过，G3按协议未评估；T001候选分支 **STOP**，不运行S2、不做正式蒸馏、不生成final blind、不追加第二个post-Doppler候选，不降低门槛。该决定只针对T001候选，不自动否定整个RadarDistill或其他独立真值监督研究。
- **研究含义：** 当前失败支持“先证明教师任务可靠性，再研究软知识迁移”的执行顺序；它不说明ACE/AMF在其他统计设置均无效。T001软图质量未被测试，H-KD-D2-002保持INCONCLUSIVE。对学生/物理一致性研究的任何路线调整，先提交整体方向审查和新协议。
- **资源与保存：** RTX 3050 Laptop CUDA峰值allocated/reserved约1233/1582 MiB；阶段后项目9,379,091,889 bytes（8.735 GiB），低于最终20 GiB限制。保留小型covariance、环境、逐场景分数、metrics、诊断和图表；未保存原始IQ或大型模型文件。报告见 `docs/stage_reviews/D2-A-T001_review.md`。

## 2026-10-26：D2-A-T001 改用 CUDA 执行并按最终体积清理

- **触发：** 用户指出 T001 教师流程应使用已可用的 RTX 3050 CUDA，并澄清 20 GiB 约束仅适用于阶段收尾清理后的最终项目体积，不是运行中间态上限。
- **执行修订：** 协议 v1.2 将 H0 covariance 拟合和 ACE×AMF 批量评分改为强制 CUDA `cuda:0`，complex64 GPU计算，尺度/公共相位规范化在 double precision 完成；样本、公式、数据种子/分组、阈值和验收门不变，CPU fallback 禁止。B3/T1/K2 旧 NumPy 基线仍在 CPU 运行。
- **中止记录：** 首次 CPU 试跑只生成 4,096 个 covariance H0 场景并拟合临时 bank；用户要求 GPU 后立即中止，尚未评分 calibration、verification 或 development。该 bank 将由同一冻结种子生成的 CUDA 拟合覆盖；没有缓存原始 IQ，也没有利用该次试跑选择方法。
- **体积：** 当前运行前项目约 8.8 GiB。中间阶段可超过20 GiB；只在阶段结束清理不需要的大型可重建文件后，核验最终项目占用小于20 GiB。未授权 GMTI 用户文件保持原样。
- **实现核验：** 一个 seed 41,001,001 的非分析用 16 CPI smoke batch重复15次，候选CPU推理 3.839 s，CUDA推理 0.271 s（约14.1倍）；仅验证实现加速路径，不构成正式延迟或研究指标。

## 2026-10-26：冻结 D2-A-T001 的唯一先进教师与停止门

- **总纲映射：** 按 `docs/RESEARCH_CHARTER.md` v1.2 的 Q1/Q2/Q3/Q4/Q9，T001 研究复杂杂波下可信教师的任务表现和软知识迁移，服务于任务级 GMTI 学生，不扩展成独立 CFAR 研究。
- **决定：** 唯一先进候选为模型辅助三通道 post-Doppler ACE×AMF：保留 ACE 空间相干度，以 ACE 乘白化能量并按可观测 CPI 总功率归一作为检测/估计/软响应共用分数。实现前的数学审查发现纯归一化 ACE 会消除单目标 Doppler-bin 能量差；在任何 T001 数据生成前，协议 v1.1 修复该问题，未增加候选或调参。协方差只以独立 H0 IQ 拟合；几何 steering、分组、训练/校准/验证/开发场景、阈值、参数估计、软响应及 G1–G3 门冻结在 `experiments/D2-A-T001/protocol.md` 与 `config.yaml`。
- **比较与停止：** 仅比较冻结 B3、T1、K2 与这一候选；候选未同时通过 G1/G2/G3 即停止，不实现第二种先进教师、不运行 S2、不生成 final blind。全部通过时才运行一个 S2 seed，与冻结 E002 B/C checkpoint 在同一新数据上比较。
- **证据边界：** ACE/post-Doppler 有既有文献依据，但论文的阵列、协方差训练和干扰条件不同，不能直接迁移其性能或 CFAR 保证。该决定不修改研究总纲、历史冻结协议、E001/R3/E002 结论或用户 GMTI 文件。
- **资源：** 项目最终占用上限按用户最新指示设为 20 GiB。

## 2026-10-24：将任务级检测/估计设为当前主线

- **触发：** 用户批准调整研究目标，明确新主线为完整传统教师、物理真值、渐进式蒸馏和最终任务级学生，并要求实际执行 D0/D1。附件同时要求保留既有历史负结果。
- **决定：** 将研究路线从串行替代 P0/P1 单模块，调整为 D0 可信仿真/教师 → D1 直接检测与估计 → D2 三通道复杂场景 → D3 原始回波迁移 → D4 计算优化 → D5 系统验证。P0-E007 GO 和 P1-A-E001 STOP/REDIRECT 不变；新主线无需等待 P1-A 相位估计通过。
- **D0 教师边界：** 复用 APX15 慢时间 FFT 布局/居中约定，先做独立频谱/检测子链适配。所给包 CMake 面向 CoreX，当前机器没有 CoreX SDK；若只运行该子链，不把它报告成完整生产 GMTI 链。
- **训练决策：** D1 使用同一任务学生、同一训练数据和总更新预算比较 A 真值、B 教师预训练后真值微调、C 联合监督、D 渐进式蒸馏。只有 CUDA 可见时允许启动训练；CPU 不作为回退。
- **范围边界：** 本阶段仅 H0/H1 单目标、三通道距离压缩 IQ；D0/D1 通过审查之前不增加多目标、复杂杂波或原始回波任务。
- **代价：** 新主线不会解决 P1-A 相对相位 MLP 的既定失败；D1 首轮仅能证明其受测仿真任务的学习/蒸馏可行性，不能直接证明实测 GMTI、整链替代或速度优势。

## 2026-10-24：D0-E001 正式正确性检查通过，允许进入 D1

- **证据：** D0 预注册的 12 项检查全部通过：LFM—匹配滤波 PSF、H0/H1 共噪声、复 AWGN 功率、种子复现、三通道方向响应、APX15 原生 FFT 频轴、无噪声距离/Doppler 估计、Nyquist/距离边界，以及 -10 dB 教师 AUC。AUC 为 `0.98856`，bootstrap 95% CI 为 `[0.98414, 0.99261]`，达到冻结的点估计门槛 `0.98`。
- **决定：** D0 阶段 **GO → D1**；允许开始冻结 D1 预算、实现任务学生并开展 CUDA pilot。D0 没有训练学生，不据此判定 G1 学习可行性、G2 传统基线竞争力或 G3 蒸馏收益。
- **限制：** -20/-15 dB 教师 AUC 为 `0.48675/0.64430`，显示低 SNR 下教师检测不可靠；D1 必须保留教师错误并单独报告。当前只验证理想三通道简化仿真和 CPU FFTW 慢时间频谱子链，不覆盖完整距离压缩、杂波、CoreX 生产处理或系统级虚警。详细记录见 `docs/stage_reviews/D0_review.md`。

## 2026-10-24：冻结 D1-E001 A/B/C/D 数值协议

- **触发：** D0 正式仿真与 APX15 FFT 子链审查通过；D1 用户路线要求在学生代码及训练前固定预算、切分、指标和停止门。
- **决定：** 冻结 `experiments/D1-E001/config.yaml` 与 `protocol.md`。学生为时间感受野 255 的宽度 32 深度可分离 TCN。A/B/C/D 各 1600 updates、有效 batch 64，复用同一训练/验证数据与初始化；软频谱辅助权重及四阶段步数固定。先用独立 pilot seed，再顺序执行三个正式训练 seed；训练 fail-fast 要求 RTX 3050 CUDA，FP32，不回退 CPU。
- **统计与边界：** 训练每 seed 4096 H0+4096 H1；校准 50,000 H0；盲测每 SNR 4096 H0+1024 H1。固定 `Pfa=1e-2/1e-3`、传统频谱/相位差/profile-ML 对照、分层误差与配对区间；G1 由纯真值 A 判定，G2 单独判断蒸馏收益，G3 不要求首轮超过 ML。最终盲测在模型冻结后只作评价。
- **代价：** 均衡 H0/H1 和连续 SNR 只覆盖 D0 简化模型；本轮不检验杂波、多目标、实机阵列或 `Pfa=1e-6`。所有数值门和后续阶段决定按协议执行，不因 pilot/盲测结果事后更改。

## 2026-10-24：D1-E001 pilot 筛选进入正式三种子对照

- **证据：** 独立 pilot seed 的 A/B/C/D 均完成冻结的 1600 更新，使用 RTX 3050 Laptop GPU，未触发 OOM。A 组在 0–20 dB 验证 AUC 为 1.0，20 dB range RMSE `0.062 cell`、Doppler RMSE `32.12 Hz`；低于 -5 dB 明显退化。H1 高 SNR 的公共相位旋转和频率平移诊断较稳定。B/D 的一 seed 主指标略优于 A，C 略差。
- **决定：** 不增加架构或超参数筛选，进入冻结的正式 A/B/C/D 三种子对照。pilot 结果只作为可行性筛选；按原冻结协议继续比较蒸馏、传统基线并使用独立校准/盲测。G1/G2/G3 以及 D1 阶段 GO/CONDITIONAL GO/STOP 均待正式结果审查。
- **限制：** pilot 每个 SNR 验证 H0/H1 各 128 条，仅一个训练 seed；主指标差异无统计显著性结论。学生低 SNR 表现弱于 APX15 教师，高 SNR Doppler RMSE 也明显高于教师。结果仅来自 D0 简化 AWGN 仿真，不能外推到实测、杂波或系统级虚警。

## 2026-10-22：P0 采用 NumPy CPU 小型 Conv1D

- **背景：** 初检环境 Python 3.13.5、NumPy 2.1.3、SciPy 1.15.3、pytest 可用；PyTorch/TensorFlow/JAX 不存在，NVIDIA 驱动不可用。
- **决定：** 先用 NumPy 实现简单 Conv1D + ReLU + 全局均值池化 + sin/cos 圆周输出及 Adam 训练，以满足 P0 真实训练需求且不安装依赖。
- **理由：** P0 的研究问题是能否学习频率物理信息，而非框架性能；当前实现可复现且网络规模小。
- **边界：** 当前性能/时延不代表 PyTorch/GPU；后续只有在可用硬件或实验需求出现时再迁移，迁移需保持数据种子和实验对照。

## 2026-10-22：教师软标签用局部 profile likelihood

- **背景：** P0 需要把教师估计与物理真值分开，并让联合训练使用软知识。
- **决定：** 以连续 profile-ML 峰值为教师模式，在其 ±2 个 FFT bin 范围内计算 profile-likelihood 的圆周均值，作为 E2/E3 软目标；真值、教师频率和教师软目标独立存储。
- **理由：** 这是可重复的局部频率不确定性表示，且保持教师模式；不会把教师估计冒充物理真值。
- **边界：** 局部软分布不是全局后验，可能忽略多峰歧义；该限制在结果解释中明确，必要时后续改为全局频率似然。

## 2026-10-22：P0 未通过性能继续门，暂不启动 P1

- **证据：** P0-E001 的三种子 E1 在 -5 至 20 dB 均未超过 FFT 峰值；20 dB E1 RMSE 为 15.00 Hz，FFT 峰值为 2.96 Hz、插值为 1.23 Hz、相位差为 0.206 Hz、连续 ML 为 0.0332 Hz。P0-E002 延长训练后 E1 改善至 8.55 Hz，但为单种子且仍落后基线。P0-E003/004 的位置保留 Dense 头测试误差更大，训练/验证差距明显。
- **决定：** 保留 P0 负结果；P1 暂停在阶段门之前，不把单音估计结果外推为三通道 GMTI 能力。
- **下一实验：** 最多先做一个针对归纳偏置的预注册 P0 诊断：小容量位置敏感读出或显式相位增量输入。保留固定独立测试集和全部传统基线，并要求在部分正常 SNR 稳定优于 FFT 峰值。
- **停止规则：** 若该诊断未达到预定门槛，先分析误差/可辨识性并重新评估纯 CNN 路线，不扩大成无目标超参数搜索。

## 2026-10-23：分离 P0 学习、传统竞争与蒸馏阶段门

- **背景：** E001–E005 的测试集参与了多轮架构诊断；原单一继续门会在“学到频率”与“超过 FFT”之间混为一谈。E2 的旧验证选择也使用了物理真值，无法代表全程教师选择。
- **决定：** 将 E001–E005 测试集标为开发基准；E006 使用冻结的新最终 seed。P0 分 G1 学习可行性、G2 传统算法竞争力、G3 蒸馏价值独立验收。E2-A 使用教师验证，E2-B 使用真值验证并明示，E3 使用真值+教师目标。
- **验收约束：** G1 失败则 STOP/REDIRECT。G1 通过且实现正确时，即使 G2 未通过，也可 CONDITIONAL GO 进入最低复杂度 P1-A；这不构成传统算法替代能力的证据。G2/G3 阈值不得事后调整。E006 的具体标准以冻结协议为准。
- **硬件与复现：** 用户要求并授权在可见 GPU 上进行 E006 训练。AISAR 中已检测到 RTX 3050 Laptop 和 CUDA；E006 runner 在没有 CUDA 时中止，禁止 CPU 回退。GPU训练只作为执行环境记录，不作为边缘部署速度证据。

## 2026-10-23：P0 profile-ML 名称和低 SNR 参考

- **背景：** 原 estimator 使用 FFT 峰初始化的局部 profile-likelihood 搜索，错误峰会限制局部搜索。
- **决定：** 保留旧实现并明确命名为 local profile-ML；兼容 `estimate_mle` 别名。增加全局高分辨率网格参考和同四个复相关输入的非学习相干评分。
- **证据：** 测试 seed 61000 的第 5 个 -15 dB 样本中，真值约 335.966 Hz，FFT 峰和局部 ML 约 -360/-357.839 Hz，而 1024 网格全局参考约 335.571 Hz。该例说明局部搜索可能被错误 FFT 峰困住，不代表有限网格等于连续全局最优。

## 2026-10-23：E006 首轮评估作废并轮换最终测试种子

- **证据：** 首轮训练完整完成，但检查 `result.csv` 发现 3,278,901 行/474,335,833 字节。根因是传统估计器的一维整批预测被当作标量种子列表；基线误差矩阵、汇总指标、配对 bootstrap 和 baseline 预测存档均受影响。
- **决定：** 不采用 seed 909090 结果，也不根据它调整模型；保留训练数据、checkpoint 和错误运行记录，错误 CSV 无损归档。修复统一 prediction-replicate 规范化并增加自动回归测试。
- **盲测规则：** 由于 seed 909090 已生成并检查，修正版 final seed 改为 919191。训练配置、模型、预算、门槛及指标公式保持不变。修正版仍需全程用 CUDA 训练。

## 2026-10-23：P0-E006 阶段决策 STOP / REDIRECT

- **证据：** 修正版 E006 的 G1 无噪声门为 0/3 种子通过（S1 MAE 2.44–3.01 Hz，P95 5.75–6.40 Hz；S2 更差）；S1 仅在一个主 SNR 点显著胜过 FFT，且没有胜过匹配多延迟解析参考；E3/T2 的显著收益出现在不相邻 SNR，E3/T3 全部变差。
- **决定：** 按冻结门槛，G1 未通过，因此停止当前单音学生网络扩模，不启动 P1-A 训练，不将 P0 性能外推到三通道/检测。P0 阶段总结完成；只保留 P1-A 理论方案草案，待后续单独审议。
- **边界：** S1 优于旧 CNN、远优于零频预测，支持“学习到部分频率信息”的有限判断，但不支持可靠高精度学习、传统算法替代或蒸馏增益。

## 2026-10-24：P0-E007 更新当前阶段判断并停止无收益路线

- **背景：** E006 按其冻结盲测判定 STOP/REDIRECT，G1 未通过。用户随后批准了新的、单独预注册的三范式 P0 诊断 E007；E007 不重用 E006 最终测试，也不改写其历史结论。
- **证据：** E007 使用固定 16N FFT + 学习式循环频谱读出的 M1、4N FFT 子栅格混合模型 M2、直接 IQ 小型 Transformer M3。M1 三种子 E1 在 20 dB RMSE 为 0.03722、0.04369、0.03607 Hz；G1 全部三种子通过。M1 在五个主 SNR 点均显著优于 N 点 FFT 峰值及匹配 16N FFT 峰值，G2 通过。M1-power 消融略优但配对区间跨零，说明本实验没有显示相邻谱相干输入的频率精度收益。M2 未通过预注册验证下降门，且落后相同局部谱输入的抛物线估计和 profile-ML；M3 单种子训练/验证差距很大并接近常值预测，故都不扩展三种子正式训练。E3-S 蒸馏未产生稳定收益，G3 失败。
- **决定：** 按既定独立阶段门更新当前 P0 为 **GO**，允许启动 P1-A 方案登记与设计；P1-A 训练仍未开始。E006 的 STOP/REDIRECT 作为历史审查原样保留。
- **边界：** GO 不表示 M1 超越 ML、蒸馏有效、相干输入增益已证实或三通道能力成立。M1 在 20 dB 略差于连续 profile-ML 和高分辨局部插值；所有结论来自 AWGN 单音仿真。
- **后续约束：** 不再为 M2/M3 追加未经预注册的筛选预算，也不扩大 P0 架构搜索。P1-A 若启动，须建立三通道可辨识模型和强解析相位基线，冻结独立数据、统计门槛与频率/相位周期指标后再训练。

## 2026-10-24：冻结 P1-A-E001 理想三通道相对相位实验

- **触发条件：** 用户依据 P0-E007 的 GO 决策批准继续进入最小 P1-A 实验，并要求直接执行。
- **决定：** 冻结 `experiments/P1-A-E001/protocol.md` 与 `config.yaml`。研究模型为三通道共享单音加独立同方差复 AWGN；只估计相对相位 `Δφ21`、`Δφ31`。学习器先显式计算两组能量归一化复互相关，再用 `4→64→64→4` 小 MLP 回归 sin/cos。仅做 E1 物理真值监督，不开展教师蒸馏。
- **比较对象：** 零相位先验、相干互相关、逐样本圆均值和同方差秩一 profile-ML。报告条件 CRLB、周期误差、SNR/相位/初相/幅度分组和配对 bootstrap。
- **数据与执行：** 训练/验证分别使用三个独立种子；每个 SNR 1024 条的全新盲测集仅在训练模型冻结后生成。训练固定为 RTX 3050 `cuda:0`、FP32、batch 64、Adam、最多 160 epochs、patience 40，按种子顺序运行。训练数据留在 CPU 内存，按 batch 传至 GPU。
- **边界：** 不进入 P1-B，不加入通道误差、杂波、时延或多目标；E001 结果只支持理想三通道相位可学习性判断，不支持角度、速度或 GMTI 检测结论。

## 2026-10-24：P1-A-E001 G1 未通过，停止当前相位读出路线

- **证据：** 三个 RTX 3050 CUDA 训练种子均通过 20 dB 零相位基线改善与公共相位旋转/复尺度/频移不变性检查，但 0/3 同时满足 G1；无噪声两相位 MAE 为 0.0177–0.0206 rad，预注册门槛为 `<0.01 rad`。20 dB 学生 RMSE 为 0.0232–0.0260 rad，条件 CRLB 约 0.0099 rad；B1、B2、B3 均约 0.0097–0.0100 rad。学生−B1/B3 的三种子配对 95% bootstrap 区间在 20 dB 全为正。
- **训练诊断：** 三个种子的训练/验证向量 MSE 均在约 0.10 平台化，未见明显过拟合鸿沟；无噪声 RMSE 约 0.022–0.026 rad。该结果支持当前小 MLP 读出精度不足/欠拟合，但不能单独定位因果。
- **决定：** 按预注册门槛判为 **STOP / REDIRECT**。不进入 P1-B、不开展教师蒸馏，不在盲测之后追加训练或调整阈值。若以后要重启相位学习，应先提出单独的可证伪问题、冻结方案并另用独立盲测。
- **边界：** 学生确实使用了相对相位信息并显著优于零相位先验；本结果只否定当前读出模型在理想单音 AWGN 条件下达到既定精度门的能力，不否定所有学习架构，也不外推到真实回波或 GMTI 检测。P0-E006、P0-E007 的历史结论均保持不变。

## 2026-10-24：D1-E001 盲测审查通过，允许进入 D2

- **触发：** 完成冻结的三种子 formal 训练、独立 H0 阈值校准和新盲测；审查证据见 `docs/stage_reviews/D1-E001_review.md`。
- **决定：** 按预注册阶段门 **GO → D2**。G1 真值监督学习 PASS（3/3 seed）；G2 PASS（C 联合训练与 D 渐进蒸馏满足最终指标收益规则）；G3 传统竞争触发 FAIL。D1 阶段 GO 仅由 G1 与 G2 满足，不表示传统方法可被替代。
- **结果边界：** C/D 的盲测主指标改善 95% CI 完全低于零、各 3/3 seed 方向改善；B 无显著最终收益，且所有蒸馏策略都未达到收敛加速规则。学生低 SNR 检测较弱，高 SNR Doppler RMSE 仍远差于 APX15、四倍 FFT 插值和 profile-ML。盲测每方法 32,768 H0，不宣称达到 `Pfa=1e-6`；证据仅适用于 D0 简化仿真。
- **下一步边界：** D2 必须遵守 `docs/research_plan.md`，每次只增加一项可辨识的复杂度并预注册新盲测；不得同时叠加角度、多目标、杂波和通道失配。
- **审计：** 最终指标使用已保存的盲测预测重算，仅修正 G2 AUC margin 的配置路径读取问题；没有重生成样本、改变阈值或变更冻结门槛。审计标记在 `experiments/D1-E001/blind/metrics.json.analysis_replay`。

## 2026-10-24：D1 初步推理成本与下一阶段优先级

- **证据：** 已距离压缩 IQ 输入边界上，D 学生 CUDA batch 1/32/128 平均时延为 1.53/15.77/59.75 ms，P95 为 1.91/18.01/62.11 ms；batch 128 峰值分配显存约 359 MB。APX15 FFT 子链 CPU batch 1 平均 0.83 ms。两者测量设备不同，且未覆盖全原始回波处理链，不能用于速度优劣或部署结论。
- **决定：** 下一阶段优先研究 Doppler 估计精度，不先做计算优化。唯一建议是预注册直接 IQ 与 FFT 辅助连续修正学生的精度对照，并匹配非学习 FFT 插值、APX15 与 profile-ML 基线；保持单目标 AWGN，不把杂波、多目标和失配同时加入。
- **边界：** 该建议只记录方向，尚未冻结协议、训练或独立盲测。D1 当前阶段决定仍为 GO → D2，后续实验仍须遵循一次增加一个因素的阶段门。

## 2026-10-24：D1-R1 诊断后优先检验低成本 lag-one 相干特征

- **证据：** D1-R1 在共同开发验证集上对三个 A/D formal seed 做了预测距离门与 true-range oracle 对照。0–20 dB 的 A Doppler 误差几乎不因 oracle 改变；-10 dB oracle 有明显改善但仍有约 186 Hz 残差。池化后固定线性 probe 比池化前更好，但维度差异使 H-ARCH-001 不能判定。最终 checkpoint 任务梯度 cosine 均值近零，但不能代表训练全过程。APX15 teacher 在 -20/-15 dB 检测和 Doppler 都不可靠，且 -10 dB 检测强而 Doppler 仍差。
- **决定：** D1-E002 的单 seed 优先候选为 S2：在原 IQ TCN 的 per-range Doppler readout 旁加入归一化 lag-one 复相干特征；S1 四段时间读出只作单 seed falsification，S3 固定 FFT 辅助混合只作对照并与匹配非学习插值比较。维持 H0/H1、距离和 Doppler 任务，不加杂波、多目标或通道失配。
- **边界：** R1 证据来自 D1 开发/验证材料，未读取最终盲测。它不证明 S2 改善，不证明全图 KL 误导学生，也不改变 D1-E001 G1/G2/G3。E002 正式预算、保护门和新盲测须先冻结。

## 2026-10-24：冻结 D1-E002 受控 Doppler 读出协议

- **决定：** S2 作为唯一优先纯 IQ 候选；S1 四段读出只作一 seed 反证；S3 定义为固定 520 点 FFT 加受限局部残差 MLP，并与同 FFT 和局部谱的两种非学习估计对照。候选仅用 E1 仿真真值，不添加教师蒸馏损失。
- **统计门：** 高 SNR 平均 Doppler RMSE 是主终点，候选需达到至少 10% 点估计改善且配对 95% 区间完全低于零、至少 2/3 formal seed 同向；低 SNR `Pfa=1e-2` Pd 和高 SNR range RMSE 使用冻结非劣界。S3 不能满足纯 IQ 成功判断。
- **数据/边界：** 新 pilot/formal/calibration/blind seed 范围已与 D0/D1 登记种子分离；盲测尚未生成。pilot 未过门即停止该候选，所有 pilot 均未过门则不做 formal 和 blind。D1-E001 冻结阶段结论不变。

## 2026-10-24：首次训练前补明 D1-E002 评价分数与流式 seed

- **触发：** 对 E002 执行器的预训练审阅发现，协议虽要求各方法校准检测阈值，却未定义 FFT/lag-one 频率基线的检测分数，也未写出流式盲测分块的派生 seed。
- **决定：** 学生各用 presence logit，APX15 使用 D0 冻结检测分数；经典频率估计共用非相干峰值距离能量分数 `max_r sum_(c,n)|x[c,n,r]|²`，该检测结果不归因于频率估计器。profile-ML 维持固定 H1 参数子集，只报告估计。校准/盲测每 64 条用 `base + snr_index*1009 + chunk_index*1009*snr_count` 派生 seed。固定 Doppler/range 分组边界和 Nyquist 25 Hz 邻域。
- **边界：** 这项协议澄清发生在 E002 train/validation、calibration 和 blind 数据生成之前，不依赖候选结果，不改变模型、预算或成功门槛；原 D1-E001 结论保持不变。

## 2026-10-24：修正 D1-E002 pilot 的预算字段读取

- **发现：** Pilot 已按配置对 S1/S2/S3 各完成 1600 次更新，但 pilot 汇总把实际次数写在 `training.completed_updates`；选择器误从顶层 `completed_updates` 读取，令三者都被错误标为预算未完成。
- **处理：** 保留原始 pilot 的 `selection.json` 与 `metrics.json` 不变；修复选择器并新增只读原始 pilot metrics 的独立重选入口，另存 `selection_corrected.json`，并写入原因、来源提交和“未改门槛/未重生成数据”记录。没有重训模型或生成 blind 数据。formal 门会复算并核对更正选择；更正提交只允许冻结路径中的训练模块发生变化，学生与评价模块必须保持与 pilot 一致。
- **重算结果：** 从已提交 pilot metrics 重算并生成独立更正 artifact：S1、S2 通过原定 pilot screen；S3 仍因相对匹配三点 FFT 增益、20 dB 单点和高 SNR range guard 未通过。此结果只选择 formal 候选，不作为效应证据。

## 2026-10-25：D1-E002 盲测判定 STOP / REDIRECT

- **证据：** 新盲测含 32,768 H0 和 8,192 H1，使用冻结的 50,000-H0 校准阈值和 2,000 次层级配对 bootstrap。S1 高 SNR Doppler RMSE 相对 S0 恶化 8.02%；S2 改善 10.86%，配对 95% CI 为 `[-6.338, -0.173] Hz` 且 3/3 seed 同向。两个候选的 range 非劣门均通过；低 SNR Pd 差值 95% CI 下界 S1=`−0.0554`、S2=`−0.0939`，均未达到 `>−0.05` 门槛。
- **决定：** 按冻结合取条件作 **STOP / REDIRECT**，停止 D1-E002 本轮纯 IQ Doppler 读出结构搜索。S2 的主 Doppler 改善不抵消检测保护门失败；不得降低门槛、追加结构或用盲测进行调参。D1-E001 的 GO → D2、G1/G2/G3 结论保持不变。
- **方法差距：** S2 在 0/5/10/20 dB 等权 Doppler RMSE 为 23.35 Hz，仍高于原生 FFT peak 2.86 Hz、四倍 FFT 插值 0.104 Hz、lag-one 非学习估计 3.74 Hz、APX15 0.122 Hz 和 128-H1/SNR profile-ML 0.100 Hz。S2 高 SNR 条件 CRLB 均值约 0.098 Hz。故本结果不支持学生达到传统精估计器性能。
- **知识蒸馏边界：** E002 新候选只接受 E1 物理真值监督；没有训练 E2 或 E3，也没有新蒸馏消融。S0_D 是 D1-E001 的历史蒸馏 checkpoint，只作次要参考，不据此作 E002 蒸馏因果结论。
- **盲测错误更正：** 首次统计前评估器在 profile-ML 读取范围区间时误从 D1 查找 `waveform`，导致 `KeyError: 'waveform'`。保留初次失败清单及 partial metrics；在提交 `e7404f6` 中改从冻结 D0 波形配置读取区间，并以保存的 blind cache / sample IDs 补算 profile-ML 和汇总。没有重新生成盲测、重训模型、改变校准阈值或成功门槛。审计见 `experiments/D1-E002/blind/run_manifest.json` 与 `run_manifest_initial_failure.json`。
- **限制与后续：** 结论仅适用于本轮单目标三通道复 AWGN 条件；每个 SNR 盲测 H0=4096 不支撑 `Pfa=1e-6` 声明。新增 E2/E3 或架构实验须另立可证伪假设、预注册预算与独立盲测；当前不启动下一实验。

## 2026-10-25：E002 后停止 AWGN Doppler 搜索，转入 D2-A 协议准备

- **触发证据：** E002 S2 的高 SNR Doppler RMSE 较 S0 改善 10.86%，但低 SNR Pd 非劣门失败，仍约为四倍 FFT 抛物插值 RMSE 的 238 倍且未通过物理相位/频移一致性检查。E001 的原阶段门则以 G1/G2 PASS 允许进入 D2。
- **决定：** 保留 E001 GO → D2 和 E002 STOP / REDIRECT 两项原始结论；停止当前 AWGN Doppler 结构变体搜索。下一项唯一优先工作为设计 D2-A 静止杂波单因素协议，先验证三通道可辨识性与强传统杂波抑制/检测基线，再冻结独立盲测、预算和任务保护门。
- **影响与边界：** 该项是路线建议和协议准备，不表示 D2-A 已批准冻结或运行；未生成数据、未训练模型。避免同时增加多目标、通道误差、加速度等因素。若冻结基线/可辨识性检查显示没有可检验学习空间，停止该实验设计。

## 2026-10-25：D2-A 静止杂波基线完成，学生训练设阈值迁移前门

- **证据：** D2-A-E001 的 R0 T1–T12 全通过。B3 DPCA 在当前合成几何下的静止杂波抑制中位数为 15.406 dB；A/B 可分目标检测表现强，C 部分重叠时退化，D 同流形目标不可稳定归因。独立 H0 calibration 的经验 `Pfa_CPI` 为 0.0508，但主开发 A 条件 B3 的 `Pfa_CPI=0.0898`（95% CI `[0.0586,0.125]`）。
- **决定：** D2-A 评为 **CONDITIONAL GO**。保留已冻结 R2 student/KD protocol，但先不运行学生训练或生成 final blind。下一项唯一任务是使用新场景种子预注册和诊断阈值迁移/虚警稳健性；不得用已看过的开发 H0 回调阈值。
- **边界：** 结论只适用于当前合成平地静止点杂波、共址 Tx 参考假设和 3×130×32 观测。B2/B3 包含显式物理前端，不是纯学习证据；D 体现源归因不可辨识边界。R2 的 E2/E3 仅在 E1 truth-only pilot 证明基础学习后考虑。

## 2026-10-25：修正 D2-A RMSE 区间并匹配既有学生架构

- **证据：** 条件 Range/Doppler RMSE 点估计以 `sqrt(mean(squared_error))` 计算，但旧区间对 squared error 使用了均值 bootstrap，造成 MSE 单位与 RMSE 标签不一致。旧分析还未列出 Range RMSE 区间。当前代码、格式测试与完整开发重跑均已覆盖该错误。
- **决定：** 对 cluster-bootstrap 重采样逐次计算 RMSE 后取 percentile 区间；分析表同时列 Range 与 Doppler 的命中条件 RMSE/95% CI，joint success 单独计入漏检失败。R2 使用 D1-E001 已验证 `TaskStudent` 和其 K3 推理头，K1/K2 只保留训练期软图辅助头；训练预算匹配为每 seed/组 1,600 updates、有效 batch 64。
- **影响与边界：** 修正只改变区间计算/报告及尚未执行的 R2 协议；重跑点估计不变。没有启动学生、KD 或 final blind，阶段仍为 CONDITIONAL GO，阈值迁移诊断仍是唯一前置任务。

## 2026-10-25：D2-A-R3 未通过固定阈值门，下一步回到 truth-only 学生协议评估

- **证据：** 新的 16,384 个主 H0 上，E001 冻结 B3 阈值的 `Pfa_CPI=0.064636`（95% Wilson CI `[0.060972,0.068504]`）。T1/T2 通过幅度/整体尺度 G3 和可辨识 H1 保护 G4，但均未通过 G2。T1 在 C 条件表现优于 T2；T2 的 local median 背景被目标峰污染。候选 G3 控制量的精度修正已通过相关回归测试。
- **阶段决定：** D2-A-R3 定为 **REFINE**。现行 R2 的 E1 truth-only pilot 前置条件不满足，不启动 E1、E2/E3、正式多 seed 训练或 final blind。保留 E001/D2-A 冻结结果及其原结论。
- **路线建议：** 任务级学生是研究主线，且 R3 没有否定真值可辨识性或学生学习可行性。下一项唯一优先事项是准备独立 truth-only 学生 pilot 协议提案，为学生自己的分数预注册独立 H0 校准/验证、Pd/参数误差与物理一致性门，不依赖教师损失；须独立审查批准后才可运行。T1 仅作为未获准教师的候选。当前不继续扩展传统统计量或局部 CFAR 搜索。
- **边界：** 此路线是动态研究建议，不修改 `docs/RESEARCH_CHARTER.md`，也不豁免现行 R2/R3 门；不改变研究主题、D1 学生配置或 E001 结果。当前证据只适用于合成三通道静止杂波、PRF 1300 Hz、N=130 与圆对称复 AWGN。

## 2026-10-25：建立 D2-A-E002 独立 truth-only 学生 pilot 提案

- **问题：** D2-A-R3 的传统检测统计量固定阈值 G2 未通过，故 T1 未获准成为教师，现行 R2 学生 pilot 前置门不满足；但这些结果没有检验学生独立的物理真值监督能力。
- **决定：** 登记可证伪假设 H-LEARN-D2-001，另立 D2-A-E002 协议提案。使用既有 `TaskStudent`、A/B/C 静止杂波三通道 IQ、物理真值监督及学生自有全局 H0 calibration/verification；不用教师损失，不生成 final blind。
- **统计与预算：** 提案使用 15k calibration + 15k 独立 H0 verification；目标 Pfa 5%、容许上限6%、单侧 exact 95% CP 上限门；保留 1 个 seed、1,600 updates、有效 batch64、FP32、RTX 3050 CUDA。门槛和 IID mixture 实现待独立审查。
- **保护边界：** 这不是 R3 的结果修订、教师 G2 豁免或原 R2 A-only 规则的改写。当前只完成协议设计；训练、数据生成、E2/E3 和 final blind 均未批准。须先完成 ChatGPT 审查并取得用户明确执行批准。

## 2026-10-25：用户批准 E002 v2 有界课程 + K2 pilot

- **新证据背景：** R3 对固定阈值的 T0/T1/T2 G2 均未通过；该结果不检验任务级学生的物理真值学习，也不等价于 IQ-only 连续软响应不能辅助训练。D1-E002 已显示在 AWGN 下只做频率结构小改动未达到完整检测保护门；D2-A-E001/R3 又表明静止杂波条件下需要直接验证任务级学生及教师响应适用范围。
- **决定：** 用户明确授权 D2-A-E002 v2 的 A/B/C 单 seed pilot：A 全难度直接真值、B 同训练样本多重集与预算的由易到难课程真值、C 与 B 完全匹配并加入 K2 IQ-only 软 RD 响应。三个臂保留同一物理真值任务损失。R3 固定阈值结果不改写，T1 仍未获批为固定阈值教师；K2 的软响应需独立信息隔离/目标质量审计。
- **冻结限制：** 使用 D1-E001 TaskStudent、E001 三通道静止杂波物理模型、1600 updates、有效 batch64、单 seed、RTX 3050 CUDA 串行运行；全新训练/验证/审计/校准/验证/开发场景。K2 严重误导时停 C、保留 A/B。正式多 seed、final blind、真实数据与性能部署声明不在本轮范围。
- **执行保护：** `docs/RESEARCH_CHARTER.md` 不变；旧 v1 E002 proposal/review 仅标识为历史而保留。若门控失败，保留负结果并停止受影响阶段，不以调整损失、阈值或范围掩盖失败。

## 2026-10-25：D2-A-E002 v2.1 pilot 评为 REFINE，暂不进入正式训练

- **证据：** 三臂单 seed CUDA pilot 的 G1/K2 质量审计和 G4 通过；G3 C3/SNR0 子组精确 Pfa 上限为 0.195–0.204，G6 公共相位 agreement 为 0.943–0.950、频移等变 residual p95 最大 73.4 Hz。G5 B−A joint-success 差 `−0.1254`（95% CI `[−0.1386,−0.1122]`），C−B `+0.0036`（`[−0.0088,+0.0162]`），两项均无收敛提前信号。
- **决定：** 保持 **REFINE**；当前 TaskStudent 在本 pilot 可学习检测与参数，但不满足分组虚警和物理等变性门。课程和 K2 未显示预注册收益，不启动正式三 seed、进一步蒸馏或 final blind。
- **唯一优先工作：** 提出一个有界的新诊断协议，区分 C3 条件虚警失稳与公共相位/频移等变失败的表示来源；协议/门槛未冻结和审查前，不开始新训练。D2-A-R3 教师固定阈值门仍失败，T1 资格不变。
- **容量处理：** 仅删除完成分析且可重建的训练/校准/IQ 缓存；保留 24 份 manifests、实验记录和结果、D1-E002 blind cache、本地 GMTI 用户包。最终项目约 8.73 GiB，低于 20 GiB。研究总纲和历史实验结论均未修改。

## 2026-10-25：补齐 D2-A-E002 range 门与 Doppler 损失诊断

- **证据：** A/B/C 选定 validation checkpoint 的预测 range 门错配率为 10.30%/11.14%/10.96%；改在真值门读同一模型的 Doppler 后 RMSE 为 40.95/56.03/59.55 Hz，正常预测门为 46.66/58.55/60.03 Hz。Development 错门率为 10.04%/11.02%/11.30%。
- **判断：** 错门会额外增加一部分 Doppler 误差，A 臂差异最大；但 oracle 真值门下仍有约 41–60 Hz RMSE。H-OPT-D2-001 保持 INCONCLUSIVE，当前证据不足以把门错配判为主要瓶颈。E002 冻结损失和阶段门不变。
- **决定：** 保持 E002 **REFINE** 和原定唯一优先任务：预注册有界诊断，区分 C3 条件虚警失稳与相位/频移等变失败的表示来源。此补充审计未启动新训练、未生成新盲测，也未修改研究总纲。

## 2026-10-28：D2-A-R5-A容量门未通过，转向单一R5-B架构pilot

- **证据：** Small width32 与 Medium width96 在匹配的 seed101、冻结 E003 IDs、E1 truth-only、有效batch64、FP32及12,800 updates下对照。Medium−Small 可辨识C2/C3 joint-success差`+0.13086`（95% paired-scene bootstrap CI `[+0.11230,+0.15088]`），C2/C3 range/Doppler RMSE比`0.839/0.713`。但C3 H0 Pfa分别为`0.20410/0.18896`，均高于协议0.10限值。
- **决定：** 容量阶段 **REFINE**；有限支持 H-CAP-002 的任务增益，但 G3绝对虚警保护未通过。Medium不晋级，不运行Large、KD或final blind。保留Small/Medium结果作为R5-B CNN参照。
- **下一步：** 在既有批准路线内，R5-B只开展一个保留三通道原始复IQ的轻量时频注意力候选；先完成适用性调查、物理/实现审查和CUDA显存/G1门，再按冻结任务保护评估。C3 H0 Pfa继续作为显式门，不基于当前开发数据调阈值。
- **边界：** 本结果是单seed开发材料，不是盲测、跨seed泛化或正式非劣效结论。`docs/RESEARCH_CHARTER.md` 未修改；R3/E003/E002/R5-A历史阶段结果保持原样。实验和自审见 `experiments/D2-A-R5/R5-A/capacity/analysis.md` 与 `docs/stage_reviews/D2-A-R5A-capacity_review.md`。
## 2026-10-29：执行计划一致性修订R6-C续训门（协议v1.1）

- **发现：** 已推送的R6-C v1.0允许三个模型各自独立决定是否延长；R6执行计划Task 3要求对比臂同步延长，避免不同optimizer update预算下做容量对比。
- **裁定：** 在任何R6-C数据生成前改为v1.1：三候选先同预算screen；Medium与仅由validation task loss选出的一个大模型组成延长对，只有两臂都通过同一趋势/过拟合门才一起延长，未入选大模型停留在12,800步。v1.0留在Git历史。模型规模比较只在共同update点进行。
- **代价/边界：** 若某个模型单独满足延长条件而配对模型未通过，两臂都不延长，可能放弃该模型单独续训的研究信息；换取延长阶段公平的容量比较。无训练结果或盲测数据参与该修订。

## 2026-10-29：修复R6-C嵌套训练块seed区间（协议v1.2）

- **发现：** 将课程seed base、课程内条件偏移和条件内16对块偏移组合后，v1.1的条件步长1,000,000可能令C3扩展训练seed进入下一课程seed block，且实现还需保证Train core与Train extended使用完全相同的块场景。
- **裁定：** 数据生成前改为v1.2，条件步长850,000、块步长1,009、课程base间隔5,000,000；以课程内条件序号和条件内块序号形成seed。R6-C注册分配下最大总偏移4,518,394，小于课程间隔；core/extended复用相同每条件前缀块seed。v1.0/v1.1均留在提交历史。
- **边界：** 只修复seed碰撞风险和精确嵌套，不改变物理仿真、条件权重、样本总量、模型比较或指标；未生成数据，也未依据任何实验结果调整方案。


## 2026-11-26：D2-A-R7-S综合结论与唯一下一优先项

- **综合决定：REFINE。** 统一性能矩阵经独立来源审计无未解决finding；同场景L0/L1表已逐checkpoint、传统方法和估计任务整理。学生/教师结论继续按来源协议限定，不做跨阶段总排名。
- **保留的证据边界：** 当前所有历史检测证据均不能建立`Pfa_cell`资格。CPI分数不换算为cell虚警；R7-B DPCA只具当前合成几何物理组件资格；受测K3/K2-local没有truth-only之外学生收益。总纲v1.4及冻结实验结果保持不变。
- **路线裁定：** 不启动R7-F训练、KD或blind。唯一优先建议为新建L1 dense CUT评价协议，规定物理有效CUT集合、输出接口、独立H0拟合/校准/验证样本量及相关性/多格区间；与适用FFT和局部检测参考作有界比较。该建议须作为新任务另行授权/预注册，不代表本轮已执行。
- **证据链接：** [D2-A-R7-S阶段报告](stage_reviews/D2-A-R7-S_review.md)、[跨阶段统一性能主表](../experiments/D2-A-R7/unified_performance_matrix.csv)、[R7-D同场景模型能力总表](../experiments/D2-A-R7-S/S2/all_models_l0_l1_capability_matrix.csv)。

## 2026-11-28：用户授权 D2-A-R7-U/V，冻结 truth-only Dense CUT 路线

- **触发：** R7-T 的有限 L1 评价显示 CA-CFAR pooled cell-Pfa 可测，但低 SNR Pd 与目标关联/Joint 之间仍有差距；raw FFT 全局阈值按 SNR 失配。该证据支持提出学习式 Dense CUT 假设，但不支持预设学习器更优。
- **决定：** 用户授权完整 U0–U6 及由 U6 结果自动决定的唯一 V-A/B/C/D 路线。U 首轮固定 Raw-IQ Dense TCN 与 FFT-feature Dense CNN，两者 truth-only、同场景/顺序/更新预算；V2 最多一个候选加一个匹配控制。阈值仅来自新独立 H0-CAL。
- **统计与预算：** U1 训练/验证分别 51,200/5,000 配对基础场景；H0 CAL/VER 各 98,304；H1 DEV 6,144。正式初始预算每模型12,800 updates，符合冻结趋势条件时同步扩展至最多25,600。主端点为 CPI-Pfa 0.01 下 -10 dB 的正确关联 Pd 差，配对bootstrap下界>0且点差≥0.02，并通过虚警和参数保护。
- **种子与资源：** U split seed roots 在基线提交可读历史实验文本中无精确命中；U1正式生成前须再次扫描完整 manifests 并展开核对 scene IDs。CUDA 环境目前不可用，U4暂停于资源门，不静默回退 CPU；用户目标包含GPU训练授权，连接方式待用户答复。
- **边界：** 这是路线授权和协议冻结，不是新数据或性能结果。历史 R7-S/T 结论不变；不做 KD、final blind、1e-6资格或生产链更改；研究总纲 v1.4只读。总协议位于 experiments/D2-A-R7-UV/master_protocol.md。

## 2026-11-28：U1身份审计通过，维持完整 truth-only Dense 路线

- **数据证据：** v1.1 下固定生成258,952个split互斥scene ID；扫描692个历史实验文本源、86,679个seed值和1,562,616个旧D2-A scene ID，均无碰撞。Train/validation/H1 Development真值元数据已按相同noise/目标配对生成；H0 CAL/VER身份不含目标真值，完整IQ未落盘。
- **判断：** U1仅建立独立、可重放的数据身份和标签材料，未检验学生能力，不更新H-U1/H-U2可信度，也不改变R7-T历史结论。
- **下一步：** 按冻结Raw-IQ与FFT Dense模型定义实现truth-only loss及可重放batch入口，之后执行U3工程门。U4继续等待用户提供的AISAR RTX 3050 `cuda:0`访问方式；不回退CPU。

## 2026-11-28：冻结 U2 精确实现并完成模型/损失代码

- **触发证据：** U1数据生成完成后复核U2结构，发现v1.1没有完全固定Raw-IQ通道顺序、stem轴、TCN块内卷积数、FFT累加归一化和padding；此前感受野127漏计kernel-3 stem。
- **决定：** 无任何模型训练或H1评价结果时发布protocol v1.2，固定两个已授权候选的精确实现。参数量36,165/37,345，接近匹配。按nearest native CUT和固定的三项truth-only BCE实现数据入口与损失。
- **影响与下一步：** 仅增强实现可复现性并更正感受野公式；研究假设、样本/训练预算、阈值与成功门不变。U2针对测试通过但尚未证明模型学习能力，继续U3工程门。不得把实现通过解释为性能结论。

## 2026-11-28：U3工程学习门通过；U4保留CUDA资源门

- **证据：** 完整重放注册32对Train batch并逐项核对U1连续真值后，取前16场景分别完成两模型200次CPU更新。RawDense/FFTDense truth-only loss降低99.803%/99.780%，H1目标相对背景margin上升，目标CUT分数均高于配对H0。U1/U2/U3目标测试19项通过。结果与原始曲线见`experiments/D2-A-R7-UV/U3/`。
- **判断：** U3工程门PASS，但只证明固定训练场景可拟合；不更新H-U1/H-U2任务收益可信度，不作为泛化、虚警或参数性能证据。U3进程记录`cuda_available_on_host=true`却显式使用CPU；随后未提权probe因sandbox设备流权限受限而无法查询GPU。后续U4提权预检成功访问host CUDA，资源证据见`U4/preflight.json`。
- **下一步（当时）：** U3后未提权probe受设备流权限限制；后续已由U4提权预检通过并完成v1.5/v1.6训练前协议冻结。正式训练将由CUDA-only runner启动。

## 2026-11-28：U4 cosine scheduler 最大预算horizon冻结为v1.5

- **问题与证据：** 原协议有12,800初始预算及按validation规则同步扩展到25,600，但没有说明cosine的总horizon；未开始正式训练，也未查看U4/U5性能曲线。
- **决定：** v1.5将horizon固定为最大25,600 updates。无延长时12,800步停止并记录实际lr；延长时两臂沿原scheduler继续至25,600，不重启。
- **影响、替代和停止：** 不改变训练预算或延长触发门，避免根据扩展决定重设学习率。替代方案和停止条件见`experiments/D2-A-R7-UV/U4/protocol_amendment.md`。正式训练仍受AISAR `cuda:0`资源门阻塞。

## 2026-11-28：U4 RTX 3050 cuda:0 资源预检通过

- **证据：** 提权设备probe成功识别NVIDIA GeForce RTX 3050 Laptop GPU、driver 580.178.04、Torch 2.8.0+cu128；记录4,096 MiB总显存、预检时约2,290 MiB可用和19%利用率。未终止任何GPU进程；formal training尚未开始。
- **判断与下一步：** 先前未提权probe失败是device stream access限制，不能判作GPU不存在。CUDA-only runner/验证完成后按冻结协议启动两模型训练。

## 2026-11-28：U4 initialization/order seed 分开并冻结为v1.6

## 2026-11-28：启动 D2-A-R7-U/V U4正式CUDA训练

- **资源与状态：** 用户授权的两模型pilot已由CUDA-only runner在RTX 3050 Laptop `cuda:0`启动。runner内预检确认driver 580.178.04、Torch 2.8.0+cu128；GPU占用如`U4/environment.json`所示。仅U-RawDense的update-0 recovery files已创建，尚无validation curve或训练结论。
- **执行规则：** 两臂按v1.6顺序连续运行，保留其他进程；在每400-update验证和每800-update checkpoint处记录资源与loss，按冻结门同步延长。

- **问题与证据：** master config已固定Torch seed 2026112801和order seed 2026112802，但原protocol v1.5文字合并为一个seed。未开展训练或查看验证曲线。
- **决定：** 保留config数值；两模型重置相同Torch初始化seed，使用相同per-traversal batch permutation序列和固定order seed。
- **影响与停止：** 不改数据/预算/门；两个臂样本身份和顺序严格匹配。修订依据、备选和停止条件见`experiments/D2-A-R7-UV/U4/protocol_amendment_v1.6.md`。
