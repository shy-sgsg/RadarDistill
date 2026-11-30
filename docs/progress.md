# 研究进度

## 2026-11-30：完成独立Phase A–B研究包，B4裁决REFINE

- **Phase A：** 汇总P0–R7-W版本化历史证据，完成F1–F10失败归因、教师知识迁移审计、五方向primary-source综述，以及独立v1.5提案、Q1–Q10到NQ1–NQ10映射和Phase C–G预研门。正式v1.4总纲保持未修改，v1.5没有采纳。
- **Phase B：** UCI *Condition monitoring of hydraulic systems* 因下载端点大小限制和本地代理连接失败未取得，实验标记**NOT_RUN**。按预先冻结回退方案运行合成E001：2,400周期、120个run group、测试集18个独立组；固定Logistic macro-F1为0.2214，Small MLP为0.6495±0.0205，Medium为0.6767±0.0138；Medium在25/50/100%训练组下为0.5012/0.6036/0.6767。所有结论限于生成器，非实测工业设备或GMTI结果。
- **判断与边界：** medium样本量曲线支持该合成任务的样本量效应；Small仍接近训练epoch上限，Medium的概率指标与Small存在取舍、仅18个测试组且无注册配对模型差区间。唯一B4为**REFINE**：先解决公开测量数据/基准代表性与统计证据问题。没有新增KD、模型搜索、真实数据采集、生产链更改或Phase C–G执行授权。
- **产物：** [综合报告](research/pivot_phase_ab/REPORT.md)、[E001冻结协议](../experiments/RESEARCH-PIVOT-PHASE-AB-E001/protocol.md)、[分析](../experiments/RESEARCH-PIVOT-PHASE-AB-E001/analysis.md)、三份内部阶段记录及A/B证据包。完整结果提交后才创建一次绑定固定SHA的最终ChatGPT审查请求；本阶段不推送。

## 2026-11-29：完成 D2-A-R7-U/V 全路线与综合结果包

- **完整性：** U0–U6、V0–V4均完成。U4 Raw-IQ/FFT Dense两臂各完成12,800次truth-only FP32 CUDA更新；V2 matched V-FFT/V-DPCA两臂各完成12,800次；独立U5、V2和V3 H0/H1评价均留有实际运行结果。未进行KD、final blind、真实回波、L4+或`Pfa_cell=1e-6`资格实验。
- **V3 gate：** 第一轮H0-CAL exact memmap以SIGBUS停止，原始失败/资源诊断与无数据hash guard拒绝均归档。V3 amendment 01仅改用ext4 score scratch，保持冻结身份、checkpoint、protocol、门和样本，从batch1重放。H0-CAL/H0-VER各49,152 CPI、H1-DEV18,432 CPI全部完成，B0/B3 parity、split/sample validation通过。UFFT−B1在L3 recalibrated CPI-Pfa0.01、−10dB正确关联Pd差`+0.000326`（95%CI `[0,+0.000814]`），主门失败；all-H1 Range RMSE ratio`1.09740`、区间上界`1.10866`超1.10，故冻结migration gate **FAIL**。
- **DPCA结果：** V-DPCA Dense−B3 association差−10/0/+10dB为`+0.07096/+0.57259/+0.93587`，低SNR Joint差仅`+0.000163`；低SNR优势来自separated，partial-overlap无正确关联。保留次级机制证据，不宣称全任务通过，也不追加该V-A候选搜索。
- **综合产物：** 五表A/B/C/D/E为22/522/522/10/4行，15幅真实数据图；V4 summary validation passed。V3分析、十章正式综合报告、CURRENT_STATUS/ROADMAP/ASSUMPTION_REGISTER/decisions/task alignment/registry均已更新。内部建议REFINE，下一建议是待授权的pre-KD教师输出质量审计；总纲v1.4未改。结果提交后生成唯一最终ChatGPT review request，单独提交并按用户授权推送分支。

## 2026-11-28：启动 D2-A-R7-U/V 完整授权路线并完成 U0

- **授权与隔离：** 已读取授权目标文件（SHA-256 c50e80085d5b05fe5038ee496b7fb7367d57c2e7e615e7e8b71e49750e90ae65），在 R7-T final-review 提交 6942b3d5eefcd73cce496ca831f4bf19d1f90ac2 上创建隔离分支 codex/d2-a-r7-uv。原 main 的已跟踪修改及未跟踪用户数据未触碰。
- **继承核查：** R7-S/T commits、R7-T dense/evaluation/runner 源码、protocol v1.1、config、G0–G6 指标和资源记录均已核验。相关30项 R7 dense/statistics 测试重跑为 30 passed。总纲 v1.4 未修改。
- **U0 冻结：** 新建 experiments/D2-A-R7-UV/master_protocol.md、master_config.yaml、decision_rules.json、experiment_registry.csv 与 U0 alignment/lineage/readiness。固定 U1 split、Raw-IQ/FFT 学生、训练预算、统计口径、U6 主比较及唯一 V 分支规则。正式生成数据前复扫所有 seed/ID manifest。
- **环境与边界：** 当前 AISAR 环境 torch 2.8.0+cu128 但 CUDA 不可用，nvidia-smi 无 driver；无 SSH config 或 AISAR mount。没有启动训练，也未把 CPU 结果冒充 CUDA。已询问 AISAR GPU 连接方式，继续不依赖该资源的 U1–U3。没有生成 final blind、蒸馏或 1e-6 资格数据。




## 2026-11-28：完成 D2-A-R7-U/V U1 split 与真值元数据

- **协议修订：** 在正式U1数据生成前将总体协议从v1.0修订为v1.1，固定 velocity `SeedSequence` 子流、历史身份扫描范围和各split真值记录字段；不改样本、模型、训练、阈值或成功门。详见[`protocol_amendment.md`](../experiments/D2-A-R7-UV/U1/protocol_amendment.md)。
- **身份与分割：** 扫描基线提交下692个Git跟踪实验文本文件（445,854,061 bytes）、86,679个历史seed值与1,562,616个历史D2-A scene ID；新建258,952个唯一ID，split内/间及历史seed/ID碰撞均为0。训练/验证/CAL/VER/H1 Development分配和SNR计数逐项符合冻结协议。
- **实际生成：** 51,200 train、5,000 validation和6,144 H1 Development scene完成可重放H1真值元数据生成；每批验证H0=noise、H1=同noise+target及scene ID/SNR一致。H0 CAL/VER只保存H0身份，不在manifest暴露潜在目标真值。未保存完整IQ。
- **产物与结论：** [`U1/analysis.md`](../experiments/D2-A-R7-UV/U1/analysis.md)、scene manifest、split audit、distribution CSV；U1身份与数据字段门通过。此结果不含训练或性能证据，H-U1/H-U2保持PROPOSED，继续U2/U3；U4仍要求AISAR RTX 3050 `cuda:0`。


## 2026-11-28：完成 D2-A-R7-U/V U2 Dense 学生实现

- **协议：** U1后、模型训练前将U2实现细节冻结为总体protocol v1.2，固定Raw-IQ通道顺序、时间轴/卷积层数、padding、FFT定义、loss标签和参数预算；修正此前漏算stem的时间感受野127→129。U1数据仍按子协议v1.1生成，未改变任何样本或阶段门。
- **实现：** U-RawDense输入`[B,6,130,32]`、36,165参数；U-FFTDense固定R7-T native FFT功率前端、37,345参数。训练入口按seed回放 paired H0/H1并验证共同noise；truth-only BCE三项loss按冻结权重实现。
- **工程检查：** U1/U2定向测试14项通过，覆盖模型形状/参数、FFT数值与相位、loss值与梯度方向、配对回放及协议版本隔离。详细结构和限制见[`U2/implementation_report.md`](../experiments/D2-A-R7-UV/U2/implementation_report.md)。
- **边界与下一步：** 未训练模型、未运行U3过拟合门、无检测/参数性能结果。下一步执行U3的物理坐标、梯度、checkpoint和16场景工程学习检查；U4仍必须连接AISAR RTX 3050 `cuda:0`。



## 2026-11-28：完成 D2-A-R7-U/V U3工程学习门

- **执行与证据：** 先按注册的32对Train批次完整重放并逐项匹配U1真值清单，再选首16个固定场景；两模型分别CPU运行200 AdamW updates、microbatch4，IQ未落盘。RawDense loss `0.709811→0.001399`（99.803%），FFTDense `0.928260→0.002046`（99.780%）；末次配对H1−H0目标logit为`+12.870/+24.638`，H1目标背景margin均增加。详见[`U3/analysis.md`](../experiments/D2-A-R7-UV/U3/analysis.md)与原始[`metrics.json`](../experiments/D2-A-R7-UV/U3/metrics.json)。
- **工程门：** U1/U2/U3针对测试命令完成，19 passed；涵盖完整batch真值回放、CUT/FFT物理映射、loss梯度、checkpoint及过拟合条件。U3的`cuda_available_on_host=true`与CPU运行明确分开记录；事后未提权probe因沙箱权限无法查到设备，见[`environment.json`](../experiments/D2-A-R7-UV/U3/environment.json)。U4提权预检已通过并记录独立证据[`preflight.json`](../experiments/D2-A-R7-UV/U4/preflight.json)。
- **判断与下一步：** U3 PASS仅证明代码能拟合这16个训练场景，不证明泛化、低虚警或检测/参数收益；H-U1/H-U2仍为PROPOSED。U4必须真实使用AISAR RTX 3050 Laptop `cuda:0`；提权预检已通过，当前完成CUDA runner与正式启动准备，未回退CPU。

## 2026-11-28：U4训练前冻结cosine schedule horizon

- **协议澄清：** 正式训练前发现初始12,800与最大25,600预算下scheduler horizon未明。protocol v1.5预冻结cosine总horizon=25,600；不延长则在12,800按曲线提前停止并记录实际lr，触发则两臂继续原scheduler，不重启。
- **边界：** 未查看U4/U5结果、未启动训练；样本、模型、预算、extension trigger和评价门不变。理由、备选与停止条件见[`U4/protocol_amendment.md`](../experiments/D2-A-R7-UV/U4/protocol_amendment.md)。实际U4仍需AISAR RTX 3050 Laptop `cuda:0`。

## 2026-11-28：U4 RTX 3050 cuda:0 预检通过

- **资源证据：** 在允许GPU设备流的执行上下文中，preflight PASS：NVIDIA GeForce RTX 3050 Laptop GPU、driver `580.178.04`、Torch `2.8.0+cu128`/CUDA build `12.8`，4,096 MiB总显存、Torch CUDA reports about 2,290 MiB free; `nvidia-smi` reports 1,482/4,096 MiB used and 19% utilization。没有停止或管理其他进程。见[`U4/preflight.json`](../experiments/D2-A-R7-UV/U4/preflight.json)。
- **纠正说明：** U3后的未提权probe受sandbox设备流权限限制，不能作为host GPU不可用的结论；U3本身仍明确只运行CPU微型工程门。
- **协议与下一步：** v1.6在训练前分别冻结初始化seed 2026112801、batch顺序seed 2026112802及per-traversal排列，正式CUDA训练现在具备资源条件；启动前仅需完成runner检查与提交。

## 2026-11-28：启动 D2-A-R7-U/V U4正式CUDA训练

- **启动证据：** v1.6 CUDA-only runner的in-process预检PASS：RTX 3050 Laptop `cuda:0`、driver 580.178.04、Torch 2.8.0+cu128；启动时`nvidia-smi`报告1,432/4,096 MiB显存已用、GPU利用率45%，未终止或管理其他进程。U-RawDense `initial.pt`/`last.pt` update-0 recovery已写出，正式训练进程仍运行；首个400-update validation尚未出现。
- **范围：** 按冻结顺序先RawDense再FFTDense；相同manifest batch次序、FP32 AdamW、effective batch64、最大预算cosine和训练配置。正式指标等待检查点日志写出后再报告。
## 2026-11-28：U4训练种子与batch遍历顺序澄清为v1.6

- **依据与决定：** 冻结config分别给出Torch初始化seed `2026112801` 和order seed `2026112802`，与v1.5 protocol中将两者写为同一seed不一致。训练前保留config数值，明确两模型各自重置相同Torch seed，并用同一个order-seed RNG流按完整1,600-update遍历排列全部注册batch；两模型复用同一序列。
- **影响与停止条件：** 不改场景、更新预算、optimizer或评价门；每batch仍复核U1连续真值。未查看U4/U5曲线。详见[`protocol_amendment_v1.6.md`](../experiments/D2-A-R7-UV/U4/protocol_amendment_v1.6.md)。


## 2026-11-27：提交 D2-A-R7-T 唯一综合 ChatGPT 审查请求

- 请求固定结果基准提交 `a00ca0ba58bc0a2d2056873e9533fa10f3e65edf` 和该提交中的研究总纲 v1.4，要求审查者先读总纲，再按工程、实验科学性、研究主线和战略调整四层评估。
- 本请求在完整代码、正式数据、结果分析和阶段报告完成后一次提交；没有推送或等待审查回复作为本阶段完成条件。
- 请求文件：[`D2-A-R7-T_review_request.md`](stage_reviews/D2-A-R7-T_review_request.md)。


## 2026-11-26：完成 D2-A-R7-T 独立 cell-level H0/H1 评价与阶段决策

- **实现与协议：** protocol v1.1，native FFT 4,160 CUT/CPI、CA-CFAR 3,120有效CUT/CPI；三通道、130脉冲、32 range、PRF 1300Hz。zero padding没有增加统计CUT。H0-FIT/CAL/VER与H1按每SNR 2,048/8,192/16,384/2,048完全分离。
- **实际样本：** 86,016个唯一synthetic L1 CPI。CPU AMD Ryzen 5 5600H；formal 1,062.094秒，fixed-CUT同样本report replay 459.817秒，总计1,521.911秒；peak RSS 3.44GB，未保留full-IQ cache。首次运行在H0报告阶段出现汇总字段缺失并于H1前终止；未据此检查verification结果调参，修复后按相同v1.1种子、门限和样本量重跑。
- **H0：** CA-CFAR global pooled cell-Pfa：1e-2为0.010005（CPI-cluster 95% CI [0.009990,0.010020]），1e-3为0.0009952（[0.000990,0.00099999]）。fixed-CUT family upper为0.01720/0.004109。FFT global pooled指标掩盖−10/0/+10dB的0.030604/0/0与0.003088/0/0。
- **H1：** CA-CFAR在−10dB的Pd=0.9927、target-near=0.8989、top hit=0.8198、Joint=0.8208；range/Doppler RMSE=4.325cells/160.40Hz。检测事件与目标关联和估计准确度需分开报告。Profile-ML保留parameter-only地位。
- **逐CUT补充：** 确定性重放同一49,152个H0-VER scene IDs，生成87,360行固定CUT点值/Clopper–Pearson区间/Bonferroni上界，新增scene数0，aggregate counts和主metrics一致。
- **结论：** G0–G4 PASS、G5 CHARACTERIZED、G6 MEASURED；10^-6仍NOT_VERIFIED，单CUT和4,160 CUT家族零事件样本量规划分别为2,995,731和11,328,997 CPI。唯一主裁决CONTINUE至“设计”一个matched truth-only学习式Dense CUT/候选关联实验；本阶段没有训练、KD、final blind。总纲v1.4未修改。
- **资料：** [protocol](../experiments/D2-A-R7-T/protocol.md)、[config](../experiments/D2-A-R7-T/config.yaml)、[metrics](../experiments/D2-A-R7-T/metrics.json)、[H0](../experiments/D2-A-R7-T/T4/false_alarm_analysis.md)、[H1](../experiments/D2-A-R7-T/T5/analysis.md)、[T7决策](../experiments/D2-A-R7-T/T7/research_decision.md)、[阶段报告](stage_reviews/D2-A-R7-T_review.md)。


## 2026-11-26：完成 D2-A-R7 A–E 基础性能重建与统一性能矩阵

- **总纲：** 按用户在D2-A-R7任务中的明确授权，将`docs/RESEARCH_CHARTER.md`升级至v1.4；新增单元级低虚警长期目标、传统教师正确性门、L0–L6递进验证和成熟工程参考原则。Q1–Q10及历史冻结结论未改。总纲独立提交`029d6c9`并推送到`main`。
- **任务路线：** 按已批准的R7计划完成R7-A评价定义/历史Pfa口径审计、R7-B DPCA教师物理审计、R7-C 7kg只读核查、R7-D无杂波复评和R7-E传统参考适用性分析；根据证据决定R7-F未满足准入门而延后。
- **用户要求的表：** 最终报告的必要章节是一张覆盖历史D0/D1证据、R5/R6 60条汇总、R7实际L0/L1结果、传统方法和教师的统一性能矩阵。每行明确数据集/条件、检测口径和能力、距离/Doppler RMSE、训练量/参数量、教师角色、样本数、置信区间、证据链接及`NOT_RUN`/`NOT_APPLICABLE`/缺少checkpoint等状态；没有依据的数字不补写。
- **约束：** R7-A要区分dense CUT、稀疏学生候选、CPI级Pfa；零填充不增大物理独立格点；相关单元不得当独立样本。未到G5前不启动新学生训练。7kg目录只读，不整体复制；最终项目小于20GiB。

- **R7-A实际运行：** 新增`d2a_r7_metrics.py`及10项边界测试，完成32个H0场景的流式资源预检。CPU NumPy B3生成吞吐约129.8场景/秒、评分约4,285.8场景/秒，未写IQ/RD磁盘缓存。独立CUT平均Pfa在零事件下达到95%上界`1e-6`需2,995,731个场景；对4,160个固定CUT作95% Bonferroni保证需11,328,997个场景。当前shell无PyTorch；预检是CPU资源测量，不代表GPU训练或低虚警性能。历史Pfa口径分类见`experiments/D2-A-R7/R7-A/history_pfa_audit.csv`；详细边界和资源限制见R7-A分析。G1部分完成，不能宣称达到`1e-6`。
- **R7-B实际运行：** AISAR环境PyTorch 2.8.0+cu128、RTX 3050 Laptop `cuda:0`运行1,280个新场景的DPCA分量诊断。纯静止杂波补偿前后相干幅值中位数0.849→0.986，通道幅值比1.000012，残差功率比0.02833，对应抑制15.478 dB（scene-bootstrap 95% CI 15.420–15.540）；CPU/CUDA K2响应最大绝对差0，峰值GPU分配约9.59 MB。独立噪声差分功率比约2.0，不能称为噪声抑制；运动目标差分功率比约3.615，是相对输入通道的未缩放比值。该结果支持当前声明的合成DPCA公式和历史CCR定义，不证明真实硬件教师资格、低虚警检测或蒸馏收益。`tests/test_d2a_k2_cuda.py`与R7-B诊断测试在AISAR共12项通过。详见`experiments/D2-A-R7/R7-B/analysis.md`和`docs/research/D2-A-R7_TEACHER_CORRECTNESS.md`。
- **R7-C只读审计：** `/home/shy/AIR/7kg`约31 GiB，有多个带日期源码快照但无可用Git历史/标签，未发现源码再分发许可证；README自述状态为`NOT_CERTIFIED`，Doppler解析失败且有一项双支持融合测试失败。本轮未独立构建/复跑，目录声明结果不能当作独立验证。该软件使用原始/完整回波与XML控制边界，D2-A-R7则使用`[3,130,32]`距离压缩复数IQ，未找到已验证适配器。没有复制或修改该目录；当前标记为`NOT_RUN / NOT_QUALIFIED`，详见`docs/research/D2-A-R7_ENGINEERING_REFERENCE.md`。
- **R7-D实际复评：** 47/47个历史checkpoint和7种传统参考完成L0/L1共同场景评价，0个模型失败。AISAR / PyTorch 2.8.0+cu128 / CUDA 12.8 / RTX 3050 Laptop GPU上运行，峰值CUDA分配516.94 MiB。R7-D未训练、未蒸馏；L1每方法/SNR分别为2,048 H0校准、2,048独立H0验证、2,048 H1，并按目标`Pfa_CPI=0.01`分层设阈值。R6-J4混合学生在−10/−5 dB取得最高受测学生Pd/Joint点值；中高SNR传统FFT/profile-ML的连续Doppler误差更低。所有输出为CPI级分数，`Pfa_cell`不适用。
- **R7-E适用性：** B0/B1、FFT细化、lag-one和有限网格profile-ML均已实测；ATI、dense CFAR、Kelly/AMF/ACE、全秩/降秩STAP、知识辅助方法及7kg工程链明确标为未运行/不适用/未获资格，没有填造数值。详见`docs/research/D2-A-R7_CLASSICAL_REFERENCE_MATRIX.md`及`experiments/D2-A-R7/R7-E/analysis.md`。
- **统一表和阶段判断：** `experiments/D2-A-R7/unified_performance_matrix.csv`覆盖28,058条可追溯行，包括D0/D1、D2-A、R5/R6历史结果、R7-B教师诊断、R7-D实际评估和R7-E状态；其中R7-D 485行、47个学生checkpoint与7种传统方法。完整指标、来源路径、逐SNR检测/参数估计表和教师结果见`docs/research/D2-A-R7_UNIFIED_PERFORMANCE_MATRIX.md`及`docs/stage_reviews/D2-A-R7_review.md`。阶段结论`REFINE`：G1部分完成、G2限合成DPCA、G3在L0/L1范围完成、G4部分完成、G5未通过；不启动新训练、蒸馏或final blind。
- **缓存清理与空间：** 评价完成后只删除R7-D owner清单中的4个可重建IQ数组和紧凑真值数组，共5,112,088,079 bytes；保留owner清单、scene plan、checkpoint inventory、preflight、metrics和分析。清理后项目占用及审计见`experiments/D2-A-R7/R7-D/cleanup.json`，最终目录保持低于20 GiB。
- **下一步与审查：** 当前建议唯一优先项是另行预注册无杂波dense CUT评估接口及独立H0校准/验证预算，先建立可实测的cell级Pfa路径，再复议G5。该建议未执行；本轮一次性综合ChatGPT审查请求见`docs/stage_reviews/D2-A-R7_comprehensive_review_request.md`。


## 2026-11-26：完成 R5-C/R6 综合性能报告与 R6-J4 候选判断

- **综合交付：** 建立并收尾[`R5/R6模型与教师性能总表`](research/D2-A_model_performance_matrix.md)，共60条已运行的学生、教师软响应、传统检测/参数基线和完整处理链记录；每行注明数据集/样本量、参数量、Pfa/Pd/AUC、Range/Doppler RMSE、joint success及来源链接。所有180个本地证据链接均可解析；跨阶段 split 不混作同场景排名。
- **J4训练与评价：** 按冻结protocol v1.0，J1-J与J4在AISAR RTX 3050 Laptop `cuda:0`、FP32、seed909、有效batch64下各完成25,600 updates；训练数据51,200对、验证5,000对，H0独立校准/验证各120,000，H1 development 6,144。训练记录显示模型规模70,277/10,494参数；无CPU回退或OOM。指标和配对预测绑定结果基准提交`e6b17e1e8d01b66457d9889db6d9672efb02ae7f`。
- **冻结门：** J4−J1-J的C2+C3 joint差`+0.03255`（95% paired bootstrap CI `[+0.02408,+0.04080]`），总体Pd和Range保护通过；Doppler RMSE ratio CI `[1.723,2.085]`及C3六格familywise Pfa门失败。最难condition10 joint为J4 2.15%、J1-J 10.35%。因此停止当前J4参数化，不晋级多seed、KD或final blind；不外推否定其他物理前端架构。
- **磁盘与清理：** 完成训练/评价后，按[`owner_manifest.json`](../experiments/D2-A-R6/R6-J4/owner_manifest.json)仅删除其明确授权的12个可重建缓存数组，释放11,233,313,736 bytes；保留manifest、owner记录、训练历史/checkpoint、预测和全部指标。清理审计见[`cleanup.json`](../experiments/D2-A-R6/R6-J4/cleanup.json)。项目目录清理后约1.5 GiB，低于20 GiB。
- **路线结论：** R5-C/R6已评价证据显示模型规模/架构会影响任务折衷，但没有当前候选同时通过C3逐格低虚警、连续Doppler与联合任务保护。R5-C/R6-G均未证明已测K3/K2-local知识在truth-only之外带来教师独立收益。R6-C规模收益及R6-J4 joint收益均为开发筛选，不是跨seed或盲测确认。
- **资料：** 新增[`D2-A-R6J4阶段报告`](stage_reviews/D2-A-R6J4_review.md)，并更新当前状态、路线图、假设登记和决定记录；研究总纲v1.3与历史冻结结果不变。路线收尾后仅提交一次综合ChatGPT审查请求。
- **最终审查交付：** 整条授权路线的材料完成后，仅编写一次[`R5-C/R6 ChatGPT综合审查请求`](stage_reviews/D2-A-R5C-R6_comprehensive_review_request.md)，以综合报告提交`bf99c3bf268a1c136bd082b4be8f481918bf1d58`为研究结果基准；不等待外部回复来认定本轮已完成。

## 2026-11-24：完成 D2-A-R6-I 固定尺度校正并停止该候选

- **实际执行：** 固定 R6-H seed808 的 CE-TCN/CNN-SSM 检查点与 B3，在 AISAR / RTX 3050 Laptop `cuda:0`、FP32 上完成冻结推理。四个 split 分别为 H0拟合60,000、H0阈值校准60,000、H0验证120,000、H1开发6,144；没有训练或生成final blind。
- **结果：** P7准入 **FAIL**。校正后C3 pooled Pfa从raw的0.09985降至0.09080，但配对改善为−0.00905（95% CI `[-0.01180,-0.00627]`），未达到至少−0.01；overall Pd差−0.01921（`[-0.02230,-0.01611]`），未过下界−0.02门；C3六格familywise仍失败。校正后的C3 SNR10三格Pfa为0.1742–0.1836，揭示pooled改善不代表逐格稳定。Joint非劣及Range/Doppler参数门通过。
- **恢复和验证：** 首次指标汇总缺少拟合split场景字段，恢复时复用已生成预测，没有重跑split。修复了指标汇总接口与分析表字段路径；AISAR定向测试12项通过。从四个缓存复算的13个指标组与保存结果完全一致。`evaluation_wall_seconds`仅指缓存结果最终汇总和注册幅度干预，不代表完整预测运行时间。细节见`experiments/D2-A-R6/R6-I/runtime_recovery.json`。
- **结论与下一步：** 只停止R6-I的单斜率校正，不在其H0/H1数据上搜索其他公式。依据R6整体计划，转到已有设计的R6-J4独立协议和正确性前置门；不继承R6-I场景或指标作J4选择，不启动P7多种子或blind。ChatGPT综合审查请求仍按用户要求留到整条路线结束后一次编写。

## 2026-11-23：冻结并开始实现 D2-A-R6-I

- **任务对齐：** R6-H CNN-SSM有C2+C3 joint收益，但Range误差保护和C3六格familywise Pfa门失败；R6-A/B证据显示困难C3可能还存在可分性不足，因此只验证一个可观测尺度漂移假设，不预设归一化能解决所有困难。任务对齐见[`D2-A-R6-I_alignment.md`](task_alignments/D2-A-R6-I_alignment.md)。
- **冻结实验：** 新建R6-I v1.0 protocol/config。固定seed808 CE-TCN/CNN-SSM权重及B3；H0尺度拟合60,000、独立H0阈值校准60,000、H0验证120,000、H1开发6,144，共246,144个独立场景；三通道/PRF1300/N130/32距离单元/12格不变。仅CNN-SSM raw score与单斜率校正score做确认配对比较，不训练、不做KD、不生成blind。
- **门控与资源：** 场景ID须与历史manifest和R6-D/E/F/G/H注册计划零重叠；学生仅AISAR RTX 3050 `cuda:0` FP32推理、模型顺序驻留、IQ按CPU chunk生成且不缓存。完成协议、实现和定向测试的冻结提交后，运行G0/G1；仅通过后生成正式split。
- **历史状态记录：** 当时只有协议/配置和动态路线登记，无R6-I数据或结果；后续执行完成见2026-11-24记录。本条保留作时间线，不能解读为当前状态。

## 2026-11-23：完成 R6-H 复数 SSM / CNN-SSM 筛选与 P7 候选判断

- **冻结执行：** G0/G1通过；seed808三臂按CE-TCN→复数SSM→CNN-SSM顺序，在AISAR环境RTX 3050 Laptop `cuda:0`完成25,600 FP32 updates/effective batch64。每臂训练51,200对唯一场景，H0 calibration/verification各120,000，H1 development6,144。评价由同一冻结入口完成，未生成final blind。
- **主要结果：** SSM−CE-TCN的C2+C3 joint差`+0.01931`（97.5% CI `[+0.01085,+0.02778]`），低于+0.02点增益门；CNN-SSM−CE-TCN为`+0.03016`（`[+0.02214,+0.03798]`），主端点通过，但range RMSE ratio 1.070、区间上界1.165，超过1.05保护。三臂C3六格familywise Pfa门均失败；最难C3 partial-overlap/SNR0格Pfa为0.0986/0.1016/0.1048，CNN-SSM超过0.10。
- **学习曲线与物理：** 三臂最佳验证目标均落在25,600步末端，22,400→25,600步validation total净降约1.0%–1.9%，不能宣称平台。16个公共相位旋转下决策一致率至少0.99967；`±130 Hz`全场景频移未显示频率等变性，Range变化p95约20.5–21.0 cells。
- **研究判断：** 当前SSM/混合候选未同时通过joint收益、参数保护和C3虚警要求；不晋级当前候选组的P7多种子训练或final blind。结论限定于固定实现与seed808，不否定所有SSM。下一优先项为独立预注册、基于可观测背景统计的C3低虚警稳健化实验。总纲v1.3及R6-H冻结协议保持不变。
- **数据和资源：** 清理R6-H owner登记的可重建缓存11,233,318,401 bytes（约10.46 GiB）；工作区清理后实测1,359,208,153 bytes（1.27 GiB）。训练history、checkpoint、manifests、metrics、分析和中断/恢复审计保留，明细见`experiments/D2-A-R6/R6-H/cleanup.json`。`training_record`中CE-TCN/SSM显存字段与逐检查点history峰值不符；报告采用history峰值，原record未改。

## 2026-11-21：恢复 R6-H 顺序训练；CNN-SSM 尚未产出新验证记录

- **前置门与顺序臂：** 冻结的 R6-H G0/G1 均已通过，正式训练/验证缓存已生成。CE-TCN与复数SSM在seed808、FP32、effective batch64、microbatch4下各完成25,600 updates；最终记录的validation loss分别为0.18502和0.18379。这些是训练监控量，不是独立任务评价。
- **暂停与恢复：** 用户曾要求暂停训练，随后又明确通知继续。暂停前CNN-SSM history记录到update2800，best checkpoint为update2800，最近可恢复的模型/优化器/RNG检查点是update2400。原`train-all`入口已恢复，C、S完成臂被续接为complete，CNN-SSM从update2400恢复；history由checkpoint状态重建。
- **当前运行观察：** 2026-11-21采样时，CNN-SSM history仍停在update2400，`training_summary.json`为`in_progress`，训练进程已运行5小时57分且CPU时间累计5小时51分；单核CPU约98%，GPU利用率为0%，显存占用约1.56 GiB，未生成新检查点或训练记录。暂停前last checkpoint为update2400，best checkpoint为update2800，两个checkpoint文件的写入时间相差约10分47秒；恢复后同一段长时间没有新验证记录，说明本次恢复的吞吐显著异常。GPU时钟为1500 MHz、温度47°C。后续CPU诊断显示主线程采样在cpu5、频率约3.27 GHz（接近该核最高频率），调速器为powersave；单次看到约0.41 GHz的核心采样不能证明CPU降频导致慢点。训练脚本仍将模型和batch放在`cuda:0`，但低利用率样本不能证明此刻GPU正在执行算子；确切慢点尚未定位。未改协议、microbatch、损失或预算，没有CPU回退证据。
- **静态性能线索：** R6-H 每次有效batch64拆为16个microbatch4；共享`_training_update`在每个microbatch中将6个loss项分别调用`.item()`，并执行设备端有限值判断；`r6d_loss`还将`torch.any(h1)`用于Python分支。这些操作会产生频繁的GPU—CPU同步，可能导致低GPU占用和吞吐下降，但静态代码不能证明它解释了本次全部延迟，且当前运行没有可用的运行时profile。冻结训练中不修改实现；后续若要优化，需单独记录实现版本并重新通过对应前置检查。
- **科研边界：** 三臂尚未完成同阶段独立任务评价、物理诊断和统计比较；不得据validation loss比较三种架构优劣。P7、final blind和ChatGPT综合审查请求均未启动；只在R6 P0–P7全部目标完成后生成一次审查请求。

## 2026-11-15：按用户授权冻结 R6-H protocol/config v1.0

- **研究主线：** R6-H补足R6-E未实测的复数状态空间与CNN-SSM候选，使用E1物理真值监督，独立评价架构学习能力；不把R6-G未通过的K3教师分支带入本轮。
- **协议与数据：** 用户明确要求GPU可用后开始训练。protocol/config v1.0已冻结为`preregistered`，训练仍须先通过G0/G1；最终blind未授权。冻结前AISAR只读审计构建R6-H计划302,360个scene IDs，与现有manifests和R6-D/E/F/G注册计划重叠均为0。正式G0将在推送提交上复核。
- **执行状态：** 当前RTX 3050 Laptop `cuda:0`可见，空闲显存约3.1 GiB；磁盘可用约27.98 GB，满足约11.22 GB训练/验证缓存加4 GiB余量。尚未生成R6-H正式数据、运行G0/G1或启动训练。

## 2026-11-15：D2-A-R6-G训练和独立开发评价完成

- **协议与运行：** R6-G v1.0.1 T0/T1/T3均在RTX 3050 Laptop `cuda:0`、FP32、effective batch64、microbatch4下完成51,200 updates；无OOM/CPU回退。独立H0 calibration/verification各120,000、H1 development 6,144。协议和配置SHA与G0/G1记录一致；指标记录HEAD为`737245afe33a5a677bcfb42bee6b8e80a28adca6`，训练owner绑定G0 SHA `3a986699f52836293f159ec850033de7c5424f69`，训练核心源文件未改变。没有final blind。
- **主要结果：** T1−T0可辨识C2+C3 joint差`−0.00130`（95%配对CI `[−0.00781,+0.00521]`），未过+0.02收益门，Range/Doppler保护失败。T1−T3为`−0.01302`（`[−0.01953,−0.00673]`）。T3−T0为`+0.01172`（`[+0.00499,+0.01823]`），低于收益门且Range保护上界1.0576；不能作为教师增益。三个臂总体H0 Pfa约0.05，但C3六格familywise门均失败。最困难C3 partial-overlap/SNR0/CNR20子组K3仅25/512（4.88%）定位正确。
- **充分性与停止：** 三臂注册训练曲线从12,800到51,200步仍有任务改善，最佳validation checkpoint为43,200/43,200/46,400；因此51,200不是已证明的模型上限，但不据此对单臂追加训练。停止当前K3/CE-TCN权重、温度、可靠性和时机搜索；单seed结果不晋级多seed/blind。
- **清理与方向：** 按owner清理仅删除R6-G重建训练IQ和K3/T3目标缓存，共14,641,188,309 bytes（13.636 GiB）；保留scene manifests、预测、metrics、history/records、checkpoints、协议及阶段报告。清理审计记录完整owner和文件字节数；整个项目目录清理后约1.3 GB（1.26 GiB），低于20 GiB。未触碰其他实验和用户未跟踪文件。R6-H仍为未授权draft，需要完整scene-ID审计、协议冻结、G0/G1后才能训练；P7待R6-H完成或按门停止后再决定。研究总纲v1.3未改。
- **证据：** [R6-G protocol/config](../experiments/D2-A-R6/R6-G/)、[metrics](../experiments/D2-A-R6/R6-G/metrics.json)、[analysis](../experiments/D2-A-R6/R6-G/analysis.md)、[cleanup audit](../experiments/D2-A-R6/R6-G/cleanup.json)、[stage review](stage_reviews/D2-A-R6G_review.md)。

## 2026-11-15：R6-G训练完成后启动独立开发评价（过程记录）

- **状态时点：** 以下是独立评价运行中的过程记录；评价现已完成，最终指标和阶段判断见本文件最上方的 R6-G 完成条目。

- **训练完成：** R6-G v1.0.1 的 T0/T1/T3 均在 RTX 3050 Laptop `cuda:0` 完成冻结的 51,200 updates；AISAR、FP32、有效 batch64、microbatch4，无 OOM。三臂训练耗时分别119,289.6/132,337.4/116,624.4秒，最佳验证truth loss为0.17632/0.17736/0.17794，最佳checkpoint为update43,200/43,200/46,400。update51,200验证loss为0.17694/0.17923/0.17898；12,800至51,200的注册更新点均显示持续改善，但不据此宣称超过预算后的收敛极限。
- **评价进度：** 冻结独立开发评价已在`cuda:0`顺序运行。T0和T1的H0 calibration、H0 verification、H1 development预测文件均已生成；T3与注册验证点曲线待完成，`metrics.json`尚未生成。未读取中间H1预测内容、未改变模型选择或评价门。
- **资源与边界：** 训练缓存约14 GiB继续保留以供评价；系统盘可用空间约13 GiB。评价和必要结果归档完成后再按owner-scoped规则清理，不触碰用户未跟踪源码包。没有生成final blind。

## 2026-11-13：按用户通知恢复R6-G T3训练

- **恢复点与前置核对：** 用户通知GPU可用后，确认RTX 3050 Laptop `cuda:0`在AISAR/PyTorch环境可见；冻结protocol/config哈希及G0/G1记录匹配，T3 owner对应的可恢复checkpoint和最新history均为update 800。按原`train-all`入口恢复，T0/T1完整臂会被跳过；T3继续使用FP32、effective batch64、microbatch4及51,200步冻结预算。
- **执行与日志：** 先启动R6-G注册曲线checkpoint捕获器，再启动训练。进程检查确认学生训练进程实际使用CUDA；训练曲线保持按协议登记的400步history和800步resume checkpoint记录，不逐步轮询或写日志。协议、配置、seed、场景、优化器、目标和更新预算均未改。
- **磁盘：** 恢复时项目约15 GiB、系统盘可用约13 GiB；约14 GiB owner缓存继续服务训练及后续评价，未清理。阶段评价与必要结果归档后再按owner-scoped流程清理。

## 2026-11-09：按用户要求暂停R6-G训练

- **训练状态：** T0、T1已完成冻结的51,200 updates；T3在update 800的可恢复checkpoint处暂停，最新history同样为update 800。暂停事件记录于[`pause_events.json`](../experiments/D2-A-R6/R6-G/runs/seed_707_v1.0.1/T3/pause_events.json)。没有改动protocol、config、seed、数据、batch或预算；待用户通知GPU可用后再恢复。独立H0与H1评价尚未运行。
- **磁盘状态（2026-11-10复核）：** 项目约15 GiB，R6-G owner缓存约14 GiB，系统盘可用约11 GiB。该缓存仍供T3恢复及后续评价使用，当前保留；评价和必要结果归档后按现有owner-scoped流程清理。用户未跟踪源码包和其他用户数据保持不动。

## 2026-11-06：R6-G主机重启后恢复

- **执行状态：** T1重启前history记录到11,600 updates，但最近的完整恢复checkpoint为11,200。系统日志显示主机17:37正常执行reboot；可读内核日志未显示该次训练有OOM证据。约17:59原`train-all`流程从11,200 checkpoint恢复；18:04检查时进程仍活跃，RTX 3050利用率约99%、显存占用约1,911 MiB。T0已完成51,200 updates，最佳验证checkpoint为43,200；T3未开始，H1 development评价尚未运行。
- **冻结边界：** 恢复使用保存的模型、优化器和随机数状态；不重跑T0，不改变seed、batch、updates、学习率计划或评价门。训练曲线仍按预注册检查点记录，不追加逐update日志。
- **磁盘：** 项目约15 GiB，系统可用约17 GiB；约14 GiB R6-G owner缓存仍是活动训练及待运行评价的输入。完成评价并保存必要结果后再按owner清单清理；未跟踪用户文件保持不动。

## 2026-11-05：补强 R6-H 缓存清理保护

- **触发证据：** 对尚未冻结的 R6-H 清理函数做只读审查，发现它会跟随缓存 split 或 owner 文件符号链接；若目标目录带有效 owner，可能先删除符号链接目标中的文件再在 `rmdir` 时报错。它也会接受缺文件的缓存，并逐 split 边验证边删除，后一个 split 失败时可能留下部分清理状态。
- **修改与验证：** 在实现前新增五个清理行为测试；AISAR Python 下五项均按预期失败。随后加入路径祖先/元数据符号链接拒绝、精确完整文件集校验及先全部验证再删除。AISAR Python 下 `tests/test_d2a_r6h_cache_cleanup.py` 五项通过。
- **范围边界：** 没有运行清理、改动 R6-G 冻结实验或使用 GPU；R6-H 仍是未授权 draft。新保护将在 R6-G 完成后随 R6-H G0/G1 一并验证。

## 2026-11-05：R6-H暂定场景计划只读预审

- **审计范围：** 使用R6-H草案中的scene计划及`d2a_r6h._prior_scene_ids()`扫描当前实验目录下现有相关CSV manifests；共996,472个唯一历史scene ID。暂定train/validation/H0 calibration/H0 verification/H1 development/G1计划为51,200/5,000/120,000/120,000/6,144/16，历史重叠和计划内跨split重叠均为0。另从R6-G配置构造其302,360个登记scene ID，与R6-H暂定计划比较，交集为0。
- **边界：** 该预审只读且未使用GPU，没有生成R6-H数据，也不构成G0。R6-G安全结束后会产生新的评价manifests，正式冻结R6-H前必须纳入它们重新审计。明细见[R6-H preliminary audit](../experiments/D2-A-R6/R6-H/preliminary_scene_audit.json)及[draft protocol](../experiments/D2-A-R6/R6-H/protocol.md)。

## 2026-11-05：明确R6-H与P7的阶段顺序

- **路线对齐：** R6-E完成了本轮CE-TCN/RAX筛选，但没有覆盖复数对角SSM与CNN-SSM。将仍为draft且 `execution_authorized: false` 的R6-H列作P4补充筛选；R6-G安全完成、GPU释放、全仓scene-ID审计和G0/G1通过前不冻结或运行R6-H。
- **阶段门：** R6-H前置门失败则保留证据并停止该补充候选；通过才按匹配草案执行。R6-H完成或停止后再冻结P7候选和正式确认计划。R6-G、其他冻结协议和总纲v1.3不变；不提交中间ChatGPT审查请求。

## 2026-11-04：D2-A-R6-G教学pilot执行中

- **主线与状态：** R6-G是整体R6路线P6，检验K3完整RD软响应能否在CE-TCN物理真值监督之外提供任务收益，并用T3真值辅助监督隔离一般辅助监督效应。总纲v1.3已覆盖本阶段目标；未修改总纲、R5-C或R6-A至R6-F冻结结果。
- **冻结设置：** T0 truth-only、T1 truth+K3、T3 truth-assisted，seed707，RTX 3050 Laptop `cuda:0`、FP32、有效batch64、每臂51,200 updates，按顺序训练。G0/G1与独立评价实现已通过；不进行教师权重、温度、可靠性或教学时机搜索。
- **执行边界：** 最近一次里程碑观察为T0 update800；训练完成前不运行H1 development评价。后续仅按冻结检查点和臂完成事件更新状态，不逐update轮询或写日志。训练结束后执行注册的独立H0/H1评价、曲线与教师错误分层，再按owner清单清理可重建缓存。
- **阶段关系：** R5-C K3/K2-local教学分支负结果继续保留；R6-G是CE-TCN上的一次有界新pilot，不预先宣称蒸馏成功。结果完成后再冻结P7候选和资源门；final blind未获授权。

## 2026-11-04：D2-A-R6-F完整链比较完成

- **对齐与协议：** R6-F服务于总纲Q1/Q3/Q6/Q7/Q8/Q9/Q10，按protocol v1.0.2比较六条传统、神经及混合链；未改总纲、R5-C或历史冻结结果。G0/G1通过，RTX 3050 Laptop `cuda:0`神经链顺序执行。场景为独立H0 calibration/verification各120,000与H1 development 6,144，未生成final blind。
- **主要结果：** CE-TCN原生链B H1 Pd=0.94743、AUC=0.98715、C2+C3 joint=0.85807、Doppler RMSE=18.72 Hz；相对B3+4×FFT链A的joint差`+0.57813`（99%配对CI `[+0.56141,+0.59397]`）。所有链全局H0 Pfa上界均通过0.055，但C3六格familywise门全部失败。B是开发集任务候选，不是合格低虚警系统。
- **失败与停止：** C/F神经检测+预测候选profile-ML的Doppler RMSE约149.61 Hz、C2+C3 joint约0.722，任务保护失败；D传统检测+神经估计受B3检测率限制，joint未改善。停止本轮追加链、阈值或分数搜索，不做final blind。
- **成本与解释：** 384个条件平衡H1、batch16的完整链benchmark中，A CPU均值0.158 ms/CPI，B CUDA均值8.219 ms/CPI，E CUDA均值1.189 ms/CPI。硬件路径不同，不作实时性能结论。
- **研究影响：** R6-F未开展教师训练，不能回答蒸馏是否改善学习。R5-C T0–T3负结果保留。后续按R6-G范围设计一项有保护的教师知识pilot，匹配truth-only和truth-assisted，并在C3错误传播条件停止；不搜索多种教师和蒸馏权重。
- **材料：** [R6-F协议/配置](../experiments/D2-A-R6/R6-F/)、[分析](../experiments/D2-A-R6/R6-F/analysis.md)、[指标](../experiments/D2-A-R6/R6-F/metrics.json)、[全链图](../experiments/D2-A-R6/R6-F/figures/full_chain_comparison.png)、[内部阶段报告](stage_reviews/D2-A-R6F_review.md)。

## 2026-11-03：D2-A-R6-E架构筛选完成

- **对齐与协议：** R6-E服务总纲Q3/Q4/Q6/Q10；没有修改总纲、R5-C或R6-A至R6-D冻结结果。G0/G1通过，场景ID与历史/其他split互斥。按冻结protocol v1.0，J1-J、CE-TCN和RAX-Transformer在RTX 3050 Laptop `cuda:0`、FP32、seed606、有效batch64下各训练51,200 updates。每臂51,200唯一配对场景重复访问32次；training history每400步记录，不逐步写日志。
- **执行偏差：** CE-TCN正式训练在microbatch8、update16,800发生OOM，按协议恢复优化器和采样器状态并降至microbatch4；有效batch、更新预算、scene顺序和曝光保持匹配。无CPU回退。
- **主要结果：** CE-TCN−J1-J C2+C3 joint差`+0.02713`（97.5% paired CI `[+0.01736,+0.03668]`），Pd差`+0.01025`、range RMSE ratio`0.9201`、Doppler RMSE ratio`0.8408`且冻结保护通过。RAX−J1-J joint差`−0.39280`，Doppler RMSE ratio`2.8927`，保护失败并停止当前候选。三臂C3六格familywise Pfa门均失败；CE-TCN相位不变性与结构相符，但频移诊断不支持±130 Hz频移等变。
- **预算与证据边界：** 最佳validation更新分别为14,400/27,600/38,400；各臂末步validation loss均高于最佳值，J1-J后段训练/验证差距明显扩大。51,200只是筛选预算，不是任何模型学习上限。R6-E只有一个训练seed、development数据；没有teacher/KD、传统检测器对照、跨seed确认或final blind。
- **判断与下一步：** 阶段结论REFINE。CE-TCN是R6-F优先NN候选，J1-J保留作匹配参考；所有链须重新独立校准最终H0。R6-F完成后依据R5-C和R6-F/E证据，冻结至多一种教师知识形式开展R6-G matched教学实验。R6 P0–P7全路线结束后提交唯一综合审查请求。
- **材料与资源：** [R6-E分析](../experiments/D2-A-R6/R6-E/analysis.md)、[metrics](../experiments/D2-A-R6/R6-E/metrics.json)、[训练曲线](../experiments/D2-A-R6/R6-E/figures/training_curves.png)、[条件虚警图](../experiments/D2-A-R6/R6-E/figures/h0_pfa_by_condition.png)、[H1条件图](../experiments/D2-A-R6/R6-E/figures/h1_metrics_by_condition.png)、[物理诊断图](../experiments/D2-A-R6/R6-E/figures/physical_consistency_diagnostics.png)、[cleanup audit](../experiments/D2-A-R6/R6-E/cleanup.json)、[阶段审查](stage_reviews/D2-A-R6E_review.md)。按owner清单删除训练/验证IQ缓存共11,233,318,661 bytes；保留checkpoint、history、predictions、metrics和scene manifest，未触碰用户未跟踪文件。清理后项目占用1,294,176,256 bytes（1.2053 GiB），低于20 GiB上限。

## 2026-11-01：D2-A-R6-E架构筛选预注册

- **目标与路线：** R6-E作为R6 P4，比较任务级J1-J、复数公共相位等变CE-TCN和保留完整130×32慢时间—距离网格的轻量RAX-Transformer，服务总纲Q3/Q4/Q6/Q10。没有修改总纲、R5-C或R6-A至R6-D冻结协议和结果。
- **协议与训练预算：** 新protocol/config v1.0已冻结为单训练seed606、E1物理真值、相同场景与采样顺序、有效batch64、FP32 RTX3050 `cuda:0`、每臂51,200 updates。该预算是常见12,800的4倍和R6-D 25,600的2倍，不是收敛声明；训练history每400 updates记录，checkpoint每800保存，不逐update写日志。用户允许后续新实验在公平时进一步加长预算；任何追加必须是新的共同匹配实验，不单臂追训。
- **场景审计：** 在AISAR环境用R6验证过的paired plan预演全仓22个manifest/selected-ID清单、884,072个历史scene IDs。拟用train/validation/calibration/verification/development/G1共302,360个计划ID与历史及split之间重叠均为0；正式G0还需重跑。训练/验证临时IQ约11,222,016,000 bytes，生成前要求该值加4 GiB可用空间，评价IQ流式生成。
- **阶段状态：** 架构理论设计、候选差异、主端点/家族校正、保护门、停止条件和实施计划已经预注册。尚未实现模型、生成正式场景、运行G1或训练，故目前没有R6-E结果。后续先做模型行为测试及G0/G1，全部通过后再按J1-J→CE-TCN→RAX顺序执行CUDA训练。

## 2026-11-01：D2-A-R6-D 四臂联合学习 pilot 完成

- **研究主线：** 按总纲 v1.3 与冻结 R6-D v1.2，比较任务级检测、参数估计和共享联合学习，服务于真值监督学生的能力与结构问题（Q1/Q3/Q4/Q6/Q10）。只使用物理真值监督，没有教师或蒸馏；没有修改总纲及 R6-A/B/C 历史结果。
- **训练与公平性：** seed505 的 J1-D/J1-P/J1-J/J2-J 四臂均在 RTX 3050 Laptop `cuda:0`、FP32 顺序训练25,600 updates，有效batch64、microbatch16，共用51,200训练对、5,000验证对和相同数据曝光、优化计划及checkpoint规则。每类H0/H1场景重复访问约16次；history每400 updates记录，不逐更新写日志。H0 calibration/verification各120,000，H1 development6,144；未生成final blind。
- **关键结果：** J2-J−J1-J可辨识C2+C3 joint-success差`+0.04470`（95% paired CI `[+0.03602,+0.05360]`），range RMSE ratio`0.8966`；两项筛选/保护通过。Doppler RMSE ratio`1.3066`（`[1.2015,1.4148]`）失败。J2的C3 pooled Pfa上界0.09778，但六格familywise门失败。阶段结论REFINE：J1-J保留为下一轮联合baseline，J2-J不晋级正式多seed或blind。
- **训练预算结论：** J1-D/J2-J验证目标在12,800后继续改善，最佳checkpoint分别位于20,400/22,800；J1-P/J1-J在14,400达最佳并随后回升。因此25,600是本阶段冻结对比预算，不是通用学习上限。未来新比较可预注册更长共同预算；必须对所有匹配臂保持updates、effective batch、场景曝光、优化计划和checkpoint规则一致，不追溯追加本轮单臂训练。
- **数据与交付：** 删除owner manifest指定的Train/Validation可重建缓存`11,233,315,805` bytes；保留协议、配置、scene manifests、检查点/history、训练记录、预测、metrics、图和分析。清理后项目树分配空间约`1.26 GB`（包含`.git`和目录内本地文件），低于20 GiB。清理审计见`experiments/D2-A-R6/R6-D/cleanup.json`；内部阶段报告见`docs/stage_reviews/D2-A-R6D_review.md`。
- **验证与下一步：** 定向回归`tests/test_d2a_r6_joint.py`为19 passed（1.52 s）；阶段执行中72项项目测试通过。按已授权路线进入R6-E有界架构比较，R6-D结果属于单seed development；R6 P0–P7全部完成后再提交唯一综合ChatGPT审查请求。

# 2026-10-31：D2-A-R6-C 完成，进入 R6-D 实现

- **执行：** 按冻结R6-C v1.2，在RTX 3050 Laptop `cuda:0`、FP32、seed404下顺序训练Medium/Large/XLarge各12,800 updates；有效batch64，history每400 updates记录，不逐update写盘。另完成Medium 51,200 vs102,400唯一训练对的固定12,800-update对照。每模型评价使用H0 calibration/verification各120,000及H1 development6,144场景，未生成final blind。
- **容量结果：** global Pfa 0.05时C2+C3 joint为0.8164/0.8628/0.8704。Large−Medium=`+0.04644`（97.5% CI `[+0.03646,+0.05643]`），XLarge−Medium=`+0.05404`（`[+0.04449,+0.06402]`）；相对任务保护通过，但C3 pooled Pfa单侧95%上界0.10162/0.10207/0.10266、六格familywise门失败，未晋级formal seeds。
- **训练与数据规模：** Medium与validation选出的XLarge未共同通过预注册续训趋势/过拟合门，未延至25,600/51,200；不据此断言12,800为学习极限。数据扩展组相对core的joint差`+0.00673`（95% CI `[-0.00066,+0.01455]`），未通过主增益门；Doppler RMSE有小幅次级改善，C3上界为0.10412。
- **工程/审计：** 首次预测汇总因布尔数组直接相减失败；在两组布尔向量转换为float64后修复，复用12/12已有预测归档，无重复推理；定向回归用例通过，R6-C测试文件12项通过。按owner记录移除21,467,222,779 bytes重建缓存；清理后项目占用1,205,698,287 bytes。审计见`experiments/D2-A-R6/R6-C/attempts/evaluation_aggregation_fix.json`与`cache_cleanup.json`。
- **判断与路线：** R6-C为REFINE，limited support宽度扩展的相对joint收益，但绝对C3虚警保护失败；数据规模主假设未获支持；更长更新的效果仍未检验。用户允许未来新实验注册更充分更新，须匹配D/P/J各组updates、effective batch、样本暴露、schedule和checkpoint规则，且仍按检查点记录、不逐update日志。当前唯一优先工作转为R6-D J1/J2实现与CUDA正确性门；综合ChatGPT审查待R6 P0–P7全部完成。
- **证据：** `experiments/D2-A-R6/R6-C/{protocol.md,config.yaml,metrics.json,analysis.md,analysis_record.json,cache_cleanup.json}`；内部报告`docs/stage_reviews/D2-A-R6C_review.md`。运行/预测生成SHA=`a34feea10822ac4ef4dfbe9b64771826aa1e80df`。

# 2026-10-29：按用户要求将综合ChatGPT审查放在R6路线收尾，冻结R6-C协议

- **审查时机：** 用户要求完成整项R6研究目标后再形成一份ChatGPT审查请求；R6内部每个阶段仍保留协议、结果与阶段报告，但不分别提前提交审查提示词。未收到中间审查不阻塞已经授权且通过冻结前置门的阶段。
- **R6-B边界：** 已冻结hard-negative匹配结果、有效batch64及12,800 updates均保持不变；R6-B不追加训练或晋级多seed。调整的是外部审查请求时机，不是科学结论或历史协议。
- **R6-C协议：** v1.2已在数据生成前冻结，比较TaskStudent width96/200/376（0.07M/0.29M/1.01M活动参数）、seed404、effective batch64、E1真值监督及12,800初始updates；Medium与validation筛选的一个大模型共同通过延长门时，成对逐级延至25,600、最多51,200。条件块seed布局已明确，以保证51,200对严格嵌套于102,400对且不与validation重叠。另有Medium固定12,800-update的数据量对照。训练history每400步记录，恢复状态每800步保存，不逐update写盘。
- **前置状态：** 协议/配置与新假设已登记，未生成R6-C场景、未开始训练、无实验结果。下一步是实现、G0/G1测试及实际GPU显存门；模型规模、有效batch、训练暴露和训练长度按协议匹配或分开比较。
- **研究范围：** 服务总纲v1.3 Q3/Q4/Q6与GMTI任务级学生目标；不修改研究总纲，不将训练预算假设用于解释R6-B hard-negative负结果。协议/配置冻结后，完成前置实现检查，再开展有界CUDA筛选。

# 2026-10-29：D2-A-R6-B hard-negative matched pilot 完成

- **研究主线：** 本阶段检验训练期 H0 hard-negative 重采样是否能帮助任务级 GMTI 学生改善困难格检测与最终联合任务；不是独立 CFAR 扩展，也没有加入教师或蒸馏。研究总纲 v1.3、冻结 R6-B protocol/config 和 R6-A/R5 历史结果均未改。
- **运行版本：** R6-B branch R；训练执行代码 SHA `091e96b9d570bdaa16444c1e696a633145c6655d`，独立评价 SHA `293f1733b417d7fdc65fd9e294c8511cef43613c`。training/evaluation 修正和尝试记录保留于各自 commit/provenance 与 `experiments/D2-A-R6/R6-B/attempts/`；没有改实验预算或数据划分。
- **训练：** seed303 truth-only 与 hard-negative Medium width96（82,887训练参数）各12,800 optimizer updates；FP32、RTX 3050 Laptop `cuda:0`、microbatch32、有效batch64，顺序训练、无CPU fallback与OOM。两臂均选择update12,000验证checkpoint。耗时3176.7/3278.4秒，峰值allocated1.6455/1.6461 GB，reserved1.7134 GB。历史按400步检查点写入，不逐更新落盘。
- **验证趋势：** Truth-only/HardNegative validation task loss在update12,000为0.22854/0.23116，到12,800为0.22989/0.23230；因此不能说本pilot在预算终点仍持续改善，也不能由单seed与有限检查点确定训练上限。R5-A长预算结果说明训练预算值得继续单独研究。用户允许后续新实验公平延长更新并探索至多两倍batch；任何新比较须对所有匹配组统一有效batch、optimizer updates、数据暴露及checkpoint规则。本轮12,800/effective batch64保持冻结。
- **数据与评价：** 独立 H0 calibration、verification各120,000，H1 development 6,144；训练/验证51,200/5,000对。评价流式执行、未落盘IQ。全局Pfa=0.05时TruthOnly/HardNegative Pfa为0.05018/0.05003，单侧exact95%上界0.05123/0.05108；C3上界0.10192/0.10180，困难格上界0.10895/0.10722。故0.05及0.01全局工作点未过资格；0.001仅全局门通过，C3及困难格未通过。
- **任务结果：** H1全局Pd为0.93620/0.93473，joint为0.85042/0.84831。配对 HardNegative−TruthOnly global joint差−0.00212（95% CI `[-0.00651,+0.00195]`），C3差−0.00260（`[-0.01107,+0.00553]`），困难格差−0.00391（`[-0.01563,+0.00586]`）；区间跨0，不构成收益或等价证据。全H1 direct range/Doppler RMSE为2.707/23.448与2.678/23.323，变化很小。当前不将此分支升级为多seed、KD或blind。
- **决定：** 阶段 **REFINE**。R6-A表明预选困难格本身区分能力低；R6-B training-H0重采样未证实能提高H1最终任务，也未解决低Pfa条件保护。hard-negative按本协议停止扩展；先请求ChatGPT独立审查，再决定是否存在独立的训练预算诊断价值。唯一下一项优先任务是该阶段审查。
- **工程核验：** 最新应用相关完整测试记录为 `AISAR pytest -q` 467 passed（代码修正提交955cdf4）；`git diff --check` 在归档准备中执行。训练缓存清理仅涉及本阶段owner路径，共11,233,520,150 bytes；项目由26,524,167,231降至15,290,647,081 bytes（约14.24 GiB），低于20 GiB目标。保留检查点/history、metrics、预测、scene manifests、环境、审计与分析；未触碰未跟踪用户文件。未生成final blind。
- **审查材料：** `experiments/D2-A-R6/R6-B/review_request.md`，含本阶段执行SHA、结果、研究主线影响、阶段审查与下一步问题。

# 2026-10-29：R6-A 结果归档与 R6-B 分支选择完成

- **研究主线：** 完成了总纲v1.3 Q1/Q3/Q6/Q8/Q10所需的同IQ检测与估计基线，分开评估固定阈值、条件可分性、实际候选参数误差和离线oracle。未修改研究总纲、R5历史结果或冻结实验设置。
- **R6-A数据与执行：** 预测运行SHA `e3972ae94430abd3d79eae7e1ee9179f68062648`；12,000 H0 calibration、12,000 H0 verification、6,144 H1 development，共30,144场景和211,008方法行。AISAR/PyTorch 2.8.0+cu128、CUDA 12.8、RTX3050 Laptop `cuda:0`；冻结Medium仅推理、无训练，峰值allocated129,681,408 bytes。G0为`PASS_WITH_RECORDED_PROTOCOL_ORDER_DEVIATION`；详细偏差见任务对齐和R6-A分析。
- **主要结果：** 全局Pfa=0.05时Medium AUC/Pd/joint/Doppler RMSE为0.9830/0.9334/0.8306/24.68 Hz；但C3 partial-overlap/SNR0/CNR20的AUC/Pd/joint为0.5956/0.2207/0.0391，条件Pfa=0.097。全局Pfa单侧exact95%上界0.04996不能代表困难条件可靠性。R3 T1/T2 joint优于B3但总体仍低于Medium。
- **R6-B选支：** 仅读取R6-A H0 calibration与H1 development，未读取H0 verification。C3 pooled AUC=`0.93164`（95%CI `[0.92440,0.93871]`）；困难格AUC=`0.60324`（`[0.57085,0.63295]`），95%上界低于预注册0.70门；C3 calibration cell-Pfa range=`0.033`，低于S分支所需0.05。已冻结选中R分支：matched truth-only vs training-H0 hard-negative-resampled Medium。分支 JSON提交`b3ad8a5`。
- **审计修正：** 修复oracle距离门floor→nearest-bin映射；仅同场景重建offline oracle sidecar，非oracle指标不变。另修正分条件joint图读取错误，数值表无误。预更正指标/图仍保留于审计目录，未覆盖。整仓测试456项通过，选支CLI在AISAR成功运行，代码提交`58ba8bd`。
- **资源及公平性：** 项目当前约15GiB，分区可用磁盘约29GiB；R6-B预估11.22GB训练缓存可在本阶段临时使用，收尾后按本阶段生成清单清理。冻结R6-B有效batch64、12,800 updates、同初始化和训练样本计划保持不变；扩大batch会改变已注册对照。新实验可将更大batch作为 matched factor。
- **决定与下一步：** R6-A为开发基线，不是blind或部署资格；总体路线 **REFINE**。唯一优先任务是执行已预注册R6-B R分支，保持冻结batch64与其他训练条件，运行独立校准/验证/开发并应用任务保护门。不开展final blind或额外分支搜索。

# 2026-10-29：R6-A 运行过程与更正审计（历史记录）

- 已实现同 IQ 的 B0–B3、R3 T1/T2 与冻结 Medium 输出，实际候选和离线 oracle 距离门分开，加入频率估计、独立阈值统计、分层汇总、分块断点恢复和资源记录。AISAR定向测试19项通过；完整测试套件452项通过，runner `--help` 与Python编译通过。当前尚未生成R6-A汇总指标，不能报告科学结论。
- RTX 3050 上 B3/T1/T2 complex128 CUDA 实现与现有 CPU 参考在16个独立工程随机 CPI 上最大相对分数差小于 `1.8e-15`，候选一致；单次运行 CUDA/CPU 分别约 `0.031/0.138 s`，CUDA 峰值分配约126 MB，仅用于工程资源诊断。包含学生、所有检测器与候选估计的16场景工程批次生成/预测分别约 `0.242/1.109 s`，不构成系统时延结论。
- 保留R6-A/B冻结训练batch；R6-A `chunk_size=16` 是评估流式分块，不是训练batch。未来新训练实验可在公平的匹配设计中预注册至多两倍batch比较；若改变有效batch或训练暴露会破坏比较，则保持原值。R6-A bootstrap补充固定seed `2026102901`、2,000次，正式数据生成前完成。
- 前置接口测试曾使用两个预注册种子各生成一个场景并重复执行，只检查形状和 ID，未查看样本数值或方法结果；这偏离 G0 前不生成实验场景的协议顺序。记录与处置见 `docs/task_alignments/D2-A-R6_alignment.md`，测试现使用独立工程种子。
- 首次正式runner调用在生成器调用前因遗漏 `iter_scene_chunks` 导入而停止；核验检查点为0 chunks、0 rows，CSV只有表头，未生成或查看注册场景。故障与原preflight及空输出已归档至 `experiments/D2-A-R6/R6-A/attempts/pre_data_launch_3f7826f/`；修复增加runner导入回归测试，随后G0通过并开始实验。
- 按G0冻结的执行SHA `e3972ae94430abd3d79eae7e1ee9179f68062648` 已生成全部30,144个注册场景预测：H0 calibration 12,000、H0 verification 12,000、H1 development 6,144；共211,008方法行，未保存IQ，final blind未生成。三split CUDA峰值分配均为129,681,408 bytes。H0两split的完整处理时间约350.44/353.37秒；H1含候选/离线估计约216.71秒。所有分块状态完整。
- 首次汇总在全部预测写完后因runner遗漏 `_bootstrap_mean_interval` 导入而停止；尚未完成指标计算、查看或筛选科研结果。回归测试先失败后通过。当前为已冻结预测文件补齐汇总入口，指标将记录预测运行SHA `e3972ae…` 与独立的汇总代码SHA，并按原数据复算，不重新生成场景。
- **后续复核更正（2026-10-29）：** 汇总代码修复后生成并初步查看了预更正统计，发现离线 oracle 将连续距离 `floor` 到整数门；这与仿真器 `sinc(truth_range_cell - range_axis)` 的距离响应不符。预更正指标和图仅供审计，尚未据此选择方法；保留后先按最近可用距离中心规则重算 oracle-only 频率列及其汇总。实际 detector 输出、阈值、H1场景、实际候选估计不受影响。细节及数据边界见 R6-A protocol 第7节与下方任务记录。
- **图表复核更正（2026-10-29）：** 视觉检查发现分条件 joint 图曾重复全局 joint 值，且横轴不能区分相同C3场景的0/10 dB两格。指标表中的分条件数值无误；绘图现改为读取对应条件结果并标注条件编号/SNR，测试并重新生成，旧图保留在同一审计目录。

# 2026-10-28：R5-C T0–T3教学内容pilot完成并停止当前教师内容分支

- **对齐与协议：** R5-C独立审查以教师审计结果提交`7563c822e70afe761897ddd5e91bb64207720f89`为基准，裁决REFINE并支持一次有保护门的T0–T3单种子pilot。冻结协议v1.0和配置未改；本次未修改研究总纲v1.3或历史R5-C G4结论。
- **数据与门：** 代码运行SHA为`a97ad36877d04dff8d2c8499e4bf783e0435714c`。G0/G1通过；训练/验证新配对场景51,200/5,000，pair plan`[12,800,32]`并固定遍历8次；与检查的56,200个R5-A历史ID重叠为0。独立评价为H0校准8,192、总体H0验证8,192、C3 H0验证4,096、H1 development 4,352，场景分割不重叠。
- **训练：** RTX 3050 Laptop `cuda:0`、FP32、seed303、有效batch64、microbatch16，T0/T1/T2/T3各12,800 updates顺序运行，无OOM或CPU回退。四臂训练参数120,717、推理参数70,277；训练耗时分别6,745.77/4,446.82/4,295.96/3,781.71秒，峰值allocated约821 MB。T0为0.527秒/update，较R5-A Medium记录的0.307秒/update慢约1.72倍；已确认T0跳过520-bin头前向，但现有计时不足以确定减速的唯一原因。训练期间每步写日志开销未做独立对照；按用户要求后续新实验默认只在验证/检查点记录。
- **Batch设置：** 本pilot及已预注册R6-A/B保持原batch。用户允许后续全新训练实验在显存允许时评估至多两倍batch；前提是匹配对照不受影响，必要时把batch作为独立匹配因素。
- **主要结果：** T1−T0与T2−T0 C2+C3 joint差为−0.01042（95% CI`[−0.01849,−0.00208]`）与−0.01380（`[−0.02292,−0.00391]`），均未通过+0.02主增益门；T1/T2未通过综合任务保护。四臂C3 H0 Pfa为0.182–0.203，均超0.10绝对门。T3 truth-assisted对照差+0.01563，仅作描述性结果，不能归因于教师。新C3 partial-overlap/SNR0/CNR20子组K3定位正确24/512（4.69%）。完整分层与统计区间见`experiments/D2-A-R5/R5-C-teaching/metrics.json`、`analysis.md`及`docs/stage_reviews/D2-A-R5C-teaching_pilot_review.md`。
- **研究决定：** 按冻结协议停止当前K3/K2-local教学内容分支，不启动其多seed、教师时机/可靠性搜索、完整R5-D机制实验或final blind。H-TEACH-002在本pilot范围内记为NOT_SUPPORTED。总体方向REFINE；下一项唯一优先任务为R6-A同场景检测/参数估计基线。结果提交SHA为`896e7de4a20c8c0f96a8eb28760617423a2efc95`；ChatGPT审查请求见`experiments/D2-A-R5/R5-C-teaching/review_request.md`。
- **资源清理：** 只删除manifest列出的四个本阶段IQ memmap，共11,222,016,512 bytes；保留场景/seed清单、truth metadata、pair plan、预测、训练记录及其他未跟踪用户文件。清理后项目15,160,472,696 bytes（约14.12 GiB），低于20 GiB限制；记录在`cleanup.json`。

# 2026-10-28：批准并冻结D2-A-R6分阶段研究设计

- **主线：** R6服务总纲v1.3的Q1–Q10，重点用同场景证据拆分C3固定阈值迁移、条件内可分性、候选参数误差与学生/教师收益；不把传统检测统计量扩展成独立研究目标。
- **路线：** R5-C T0–T3仍为当前P0且设置不变；随后R6-A同场景基线、R6-B独立低Pfa诊断，再依据证据推进容量/训练/数据规模、联合D/P/J模型、代表性架构、混合处理链和有界教师协作。R6不等待R5-D机制研究，但GPU训练与推理避免和R5-C训练并发。
- **方案：** 新增R6总设计/执行计划、R6-A基线协议、R6-B低Pfa协议、R6-D联合模型与正确性设计，以及`docs/task_alignments/D2-A-R6_alignment.md`。R6-A/B使用独立scene/seed blocks；R6-D只含设计门，具体科学pilot待前置结果和独立配置冻结。
- **总纲与证据边界：** 审阅Charter v1.3后判断当前研究范围已覆盖这些问题，不修改总纲。以上是设计，不是R6运行结果；没有生成R6数据、训练模型或final blind。


# 2026-10-28：R5-C 数据生成与G1通过，四臂CUDA训练开始

- **数据核验：** G0预检记录绑定提交`a97ad36877d04dff8d2c8499e4bf783e0435714c`；新训练/验证对分别为51,200/5,000，ID唯一且互斥，与56,200个R5-A历史train/validation IDs重叠为0。固定pair plan为`[12,800,32]`、8遍同序访问。CPU仿真和缓存生成714.344秒，数据记录为11,253,944,449 bytes；评价场景仍通过独立seed block流式生成，没有生成blind。
- **G1：** RTX 3050 Laptop `cuda:0`，FP32/microbatch16，四臂16-pair/200-update overfit均通过。T0–T3 truth-task loss最终/初始比为0.005499/0.003440/0.006211/0.017269；presence与H1 range-cell accuracy均为1.0。T1–T3辅助头初始梯度范数49.50/49.98/50.05，T0为0；G1不计作科研性能结果。
- **当前运行：** 按冻结顺序开始T0–T3各12,800 updates；模型顺序驻留GPU。现有检查点/恢复状态在各arm目录写入，R6不占GPU。一次早先G1调用因我提前编辑被冻结的CURRENT_STATUS触发runner拒绝，在执行任何模型步骤前退出；恢复我所改的三个冻结动态文件后，正式G1通过。配置、main SHA和R5-C冻结protocol均未改动。

# 2026-10-28：R5-C teaching pilot 获 REFINE 审查并完成预注册实现

- **审查依据：** 独立审查以 R5-C 结果提交 `7563c822e70afe761897ddd5e91bb64207720f89` 和研究总纲 v1.3 为基准，裁决 **REFINE**，有条件放行一次 T0–T3 单种子教学内容pilot。审查保留原R5-C G4 PASS，同时明确 C3 partial-overlap / SNR 0 dB / CNR 20 dB 教师定位率约4.1%不足以支持全域可靠教学。
- **冻结方案：** 新 protocol/config v1.0 比较 T0 truth-only、T1 truth+K3完整响应、T2 truth+K2-local、T3匹配truth-assisted局部响应。四臂共用Medium width=96学生、初始化、全新训练/验证数据与顺序、truth主损失、有效batch64和12,800 updates；T1–T3共享`[520,32]`响应表示及固定辅助损失。T3是辅助监督控制，不是教师。保留教师错误分层与学生C3 H0 Pfa≤0.10晋级门。
- **执行边界：** 新种子和配对数据计划、CUDA-only在线教师路径、G0/G1前置门、训练/评价代码及定向测试已实现；本次冻结提交推送前复跑测试。实验数据尚未生成，G0、G1和训练尚未运行。G0通过才生成新数据，G1全部通过才运行四臂训练；不提前启动可靠性/时机搜索、多seed、final blind或完整R5-D机制实验。
- **主线影响：** 本pilot直接检验R5-C软知识是否在物理真值之外改善任务级学生，回应总纲Q1/Q2/Q10；不会单独证明知识吸收机制或改变研究总纲。R5-A/B/C历史结果与冻结门不变。

# 2026-10-28：D2-A-R5-D Doppler 与通道相干输入变换工具准备

- **缺口与依据：** 频移结果汇总已有预期 `fd→fd+Δf` 映射，但需要目标分量单独调制的输入；通道相干诊断还需跨 H0/H1 和目标/杂波/噪声分量一致的相位扰动与遮蔽。R5-D 要求区分可检验的 Doppler 响应、通道信息依赖与物理上不合法的反事实。
- **实现：** 在 `d2a_physical_interventions.py` 增加目标慢时间相位旋进、逐通道固定相位扰动/逆变换和通道遮蔽；相位扰动/遮蔽同步作用于所有 IQ 分量并重建 H0/H1，Doppler truth 按 PRF 回绕。遮蔽不可从零值数据反恢复，需从未遮蔽原件重新构造。
- **边界：** Doppler 变换不重建轨迹或更新径向速度；通道相位与遮蔽是受控输入干预，不是几何物理场景仿真。未选择正式变换幅度、未运行模型评价、机制实验、训练或蒸馏。R5-C 独立审查与 matched T0–T3 前门保持不变。
- **验证：** 新增频率调制/混叠、真值回绕、跨通道相干乘积、相位逆变换和通道遮蔽测试；R5-D 定向测试 **13 passed**，AISAR 整仓回归 **420 passed**。
- **任务对齐：** `docs/task_alignments/D2-A-R5D-diagnostic-tools.md`；定义和解释边界见 `docs/research/D2-A_knowledge_transfer_mechanisms.md`。

# 2026-10-28：D2-A-R5-D 目标/杂波强度输入干预工具准备

- **缺口与依据：** D2-A 仿真器已保留同一配对场景的目标、杂波和噪声 IQ 分量，但缺少保持 H0/H1 分量关系且可单独改变目标或杂波强度的诊断输入构造器。R5-D 明确要求分别干预目标与杂波并同时检查检测、参数和虚警，不得把功率捷径当作学习机制。
- **实现：** 新增 `scale_d2a_paired_components`，以 dB 表示组件功率变化、以 `10 ** (delta_db / 20)` 缩放 IQ 幅度。目标只改变 H1 目标分量并同步目标幅度真值；杂波在 H0/H1 同步变化；噪声与 scene realization 固定。输出记录每场景分量功率及 SNR/CNR/SCNR。
- **边界：** 这是已有随机实现上的组件级反事实，不重抽场景、不改冻结仿真器、不代表真实硬件幅度变化；没有计算检测器/学生预测、没有实验比较，也未选正式干预幅度。R5-C 独立审查和匹配 T0–T3 pilot 前置门保持不变。
- **验证：** `tests/test_d2a_physical_interventions.py` 7 项通过，覆盖零移位恒等、目标单独变化、杂波单独变化、功率/真值关系、输入恒等式与非法尺度；AISAR 环境下整仓回归 **414 passed**。普通默认 Python 因未安装 PyTorch 在收集阶段报依赖缺失，随后使用项目环境完整通过。
- **任务对齐：** `docs/task_alignments/D2-A-R5D-diagnostic-tools.md`；使用范围与物理解释边界见 `docs/research/D2-A_knowledge_transfer_mechanisms.md`。

# 2026-10-28：D2-A-R5-D 物理干预配对诊断接口准备

- **缺口：** 现有通用干预汇总器用同一真值评价基线和干预输出，不能正确计算 `fd→fd+Δf` 的预测等变残差；它也不应要求 H0 有参数真值。
- **实现：** 增加可选预期 Doppler 移位映射与频率响应残差；相位/幅度/通道/频率配对变化在提供场景ID时均按 `base_scene_id` 做区间估计。H0 参数字段允许 NaN，并仅参与检测统计。没有生成新 IQ、读取 R5 缓存/权重或运行物理干预。
- **状态与边界：** 这是后续 R5-D 使用的评价代码准备，不是实验协议或模型结果。R5-C 独立方向审查和匹配 T0–T3 pilot 门保持不变，正式机制比较仍未启动。
- **任务对齐：** `docs/task_alignments/D2-A-R5D-diagnostic-tools.md`；机制评估用法见 `docs/research/D2-A_knowledge_transfer_mechanisms.md`。

# 2026-10-28：D2-A-R5-D 配对错误诊断工具准备

- **主线与边界：** 服务总纲 v1.3 的 Q1/Q2/Q4/Q9/Q10 与 H-TEACH-002/H-TEACH-004/H-LEARN-002；仅建设后续机制研究的评估工具。R5-C独立方向审查仍待返回；没有运行preflight、训练、KD或新数据实验。
- **实现：** 扩展现有 `physical_consistency.py`，按H0/H1、condition和任务分别计算教师/学生四格正确性、学生纠错/退化比例及场景bootstrap区间。周期Doppler使用PRF回绕；range/Doppler正确性与detection分开，joint则包含三项门。配对H0/H1共享的`base_scene_id`作为bootstrap簇。
- **范围限制：** 当前没有同一批scene上的R5-C教师与T0–T3学生输出，故没有错误矩阵科研结果，也不从错误相关性推断因果知识吸收。若独立审查不支持pilot，不启动学生侧R5-D比较。
- **任务对齐：** `docs/task_alignments/D2-A-R5D-diagnostic-tools.md`；研究设计说明更新于 `docs/research/D2-A_knowledge_transfer_mechanisms.md`。这一准备不改变当前R5-C审查优先级或任何冻结假设状态。

# 2026-10-28：D2-A-R5-C 教师软知识质量审计完成

- **总纲对齐：** 按 `docs/RESEARCH_CHARTER.md` v1.3，检验B3教师响应中的目标定位/Doppler信息与可观测可靠性信号，服务任务级GMTI学生和后续有界知识迁移判断；未修改研究总纲、R5-B冻结门或既有负结果。
- **协议与数据：** 按 `experiments/D2-A-R5/R5-C/protocol.md` / `config.yaml` v1.1，在3通道、PRF=1300 Hz、N=130、32距离单元静止杂波条件下，对4,352个新配对base scenes比较K1原生全RD、K3 4×全RD和K2-local，共13,056条候选记录。H0/H1共享背景噪声；教师仅接收IQ与冻结物理配置；场景按16 CPI流式处理，未缓存IQ或全量教师图。
- **环境/执行：** AISAR Python 3.13.7、PyTorch 2.8.0+cu128、CUDA 12.8、RTX 3050 Laptop `cuda:0`；教师complex128/FP64，无CPU回退。CPU场景生成41.83秒，K1/K3 CUDA阶段1.38/1.58秒，峰值allocated/reserved 23.43/44.04 MB，进程峰值RSS 859 MB；这不是完整端到端/实时成本。项目占用14.054 GiB，低于20 GiB限制。
- **主要结果：** 可辨识C2+C3中K1/K3/K2-local localization分别0.7810/0.8122/0.8122；K3−K1为`+0.03125`（95% CI `[+0.02474,+0.03776]`），达到预注册定位增益门。K3相对K1的全图target-window lift差为`−0.000320`（`[−0.000421,−0.000219]`），细网格没有提高全图归一化软质量。K2-local lift为局部条件归一化，不能与K1/K3直接比较，且峰位置继承K3。
- **困难子组与解释：** C3 partial-overlap / 0 dB定位率K1/K3/K2-local为0.021/0.041/0.041；同组置信AUC为0.404/0.326/0.783，K2-local分数未经校准。按冻结联合严重子组规则，三者均通过G4；这不表示该困难子组可靠。未认证固定阈值检测器、未训练学生、未运行KD或final blind。
- **假设/决定：** R5-C支持教师软响应含有可定位目标信息及K3定位相对K1有冻结幅度的提升；不支持学生已吸收知识或蒸馏有效。H-TEACH-002/H-TEACH-004继续PROPOSED，H-LEARN-002继续INCONCLUSIVE；R5-B TFAS限定候选STOP不变。Codex阶段建议为 CONTINUE 但仅限一轮匹配T0–T3教学内容pilot，须保留Medium学生C3 H0 Pfa=`0.18896`的绝对保护。当前先提交独立ChatGPT阶段审查，再按审查意见确定后续。
- **交付：** `experiments/D2-A-R5/R5-C/` protocol/config、preflight/environment、scene IDs、逐场景指标、metrics、analysis和图；`docs/stage_reviews/D2-A-R5C_review.md`；研究状态/路线/假设/决策登记。运行代码SHA `58e422de7a9de1290d38ebbb206862e23b49ab42`；完整报告提交SHA与ChatGPT请求见 `experiments/D2-A-R5/R5-C/review_request.md`。
- **验证：** 定向测试覆盖R5-C审计、CUDA K2、E002 teacher与D2-A baselines；修复代码提交后为34 passed。报告包入库前重新运行定向测试、编译及差异检查。

# 2026-10-28：D2-A-R5-B 架构调查与 TFAS pilot 预注册

- **主线对齐：** 服务于研究总纲 v1.3 的 Q3/Q4/Q6/Q8/Q10，检验原始三通道复 IQ 的时序/距离注意力能否在任务级检测和连续参数估计中胜过预算匹配 CNN；不涉及教师和蒸馏。
- **证据审查：** R5-A Medium 对 C2/C3 joint 与参数误差有单 seed 开发收益，但 Small/Medium 的 C3 H0 Pfa 均超过0.10。雷达Transformer、复数网络、SSM、深度展开和物理前端文献已按体制/输入/任务匹配程度归纳；各自结果不外推为本GMTI收益。
- **冻结设计：** 只选一个约79,638参数的实值 I/Q temporal-frequency attention student：两层130脉冲注意力、每距离门时间池化、一层32距离注意力，使用完整六平面输入；physics unfolding 仅作数学适配审查。
- **预注册：** `experiments/D2-A-R5/R5-B/protocol.md`、`config.yaml` 与 `architecture_survey.md` v1.0；seed101、E1真值、复用冻结数据和R5-A pair plan、12,800 updates、FP32 RTX3050 `cuda:0`，匹配Small/Medium CNN，C3 Pfa绝对门≤0.10；失败即停止扩架构、KD与blind。
- **当前状态：** 仅完成调查/预注册；未实现、未运行 CUDA preflight/G1/训练、无 R5-B 指标或结果。研究总纲未修改。

# 2026-10-27：D2-A-R5-A 训练充分性 pilot 已完成

- **训练：** 按 protocol/config v1.1，在 RTX 3050 Laptop `cuda:0`、FP32 顺序训练 seed101 的 S0/S2。固定51,200对训练数据，microbatch16、有效batch64；每臂先6,400 updates，两臂均满足预注册延长规则后连续训练至12,800 updates。两臂G1小样本过拟合门通过；未用教师/蒸馏，不生成final blind。
- **预算证据：** 同一长程schedule内，S0验证task loss从update1600的0.519降到12800的0.321，range RMSE从2.844降到2.203 cell，Doppler RMSE从35.49降到24.16 Hz；S2也持续改善。支持H-CAP-001但仅限单seed、冻结数据与复用开发集。
- **任务结果：** 复用E003开发集上S0/S2 Pd为0.9619/0.9336、AUC为0.99374/0.98999、joint为0.8389/0.6055；S2−S0 joint差−0.2334（paired scene bootstrap 95% CI `[-0.2488,-0.2188]`），C2/C3差−0.3945（`[-0.4189,-0.3696]`）。C3 H0 Pfa为0.2041/0.1838，均超过0.10；S2未通过任务保护和主要收益门。
- **物理诊断：** S2公共相位旋转几乎不变，但其频率干预和C2/C3任务表现弱；S0任务表现较好但公共相位敏感。物理干预复用E003开发诊断ID，不作为独立blind证据。
- **代码/复现：** 评估器把继承自E003的`G3_task_learning`映射到R5-A的`G1_basic_learning`，并以`G3_architecture_value`单列架构收益；指标计算与冻结阈值不变。定向测试13 passed。修复后评估命令：`PYTHONPATH=src conda run --no-capture-output -n AISAR python scripts/run_d2a_r5.py --phase evaluate`。
- **运行记录限制：** 旧R5-A记录仅保留扩展调用时长，完整12,800-update累计时长未保存；后续代码已添加训练分段和累计墙钟计时。不得把S0 878秒、S2 1,005秒当作全程用时。
- **阶段判断：** R5-A **REFINE**。停止当前固定相干S2候选；不否定原始IQ非CNN路线。H-CAP-002尚未测试。阶段分析、metrics及图表归档后，唯一下一项是已冻结的Small width32/Medium width96单因素容量对照；无容量收益则不运行Large。无KD、正式多seed或final blind。

## 2026-10-27：D2-A-R5 Phase 1 执行器与预注册门实现

- **协议冻结：** R5-A 更新至 protocol/config v1.1，在任何 R5 数据生成或训练前量化续训保护门；除原有末段 validation loss 条件外，检查各任务损失与 RMSE 恶化不超过5%、AUC下降不超过0.01、range-cell mismatch增加不超过0.01。未查看 R5 结果。
- **执行器：** 增加 CUDA-only R5 runner，包含冻结数据重建/分割审计、16-pair G1 overfit、同一配对场景计划、S0/S2 顺序训练、完整优化器/调度/RNG/数据游标恢复、OOM microbatch回退及复用 E003 的独立评价。checkpoint 绑定配置、protocol版本和源 SHA。
- **输出正确性：** paired H0/H1 scene prediction CSV 分别记录两个假设，避免遗漏 paired H0 预测。
- **验证：** AISAR 环境下 `py_compile` 通过，R5-A 定向测试 **10 passed**，R5/E003配置加载有效。当前尚未运行 CUDA preflight、R5 数据生成、G1 overfit 或训练；不存在 R5 实验结果。

## 2026-10-27：批准 D2-A-R5，Phase 0 设计与 R5-A 预注册

- **研究总纲：** 根据用户明确授权将 `docs/RESEARCH_CHARTER.md` 由 v1.2 修订为 v1.3，限于学生训练充分性、模型容量、非 CNN 架构适用性、教师知识内容/时机/可靠性及吸收机制，并新增 Q10。Q1–Q9、主题、既有研究假设边界和冻结负结果保留。今后总纲继续受用户批准机制约束。
- **主线对齐：** D2-A-R5 直接服务任务级 GMTI 学生；E003 1,600 updates 对应固定训练集一遍，不是充分训练上限。先测固定数据训练预算，再测容量/架构，最后仅对经过质量门的知识开展最小KD对照。
- **设计交付：** 增加 R5 design/implementation plan、task alignment、容量研究、雷达架构调研、教师知识与机制说明。首个非 CNN 候选为保留原始三通道复IQ输入的慢时间/距离轴分解注意力；物理深度展开当前只做适用性审查。
- **R5-A 预注册：** seed101，S0/S2 从头训练，配对复用 E003 的51,200对 train / 5,000对 validation，FP32、RTX3050 `cuda:0`、有效batch64；主预算6,400 updates/4遍，每400 updates验证；只有末段loss趋势满足 protocol 条件时才将两臂同态连续延长至12,800。未运行实验。
- **边界：** R5-A不训练教师/蒸馏、不生成final blind；不覆盖E003/R3/E002/T001/R4历史结果。`docs/CURRENT_STATUS.md`/路线图仅描述计划和活动状态，未把未运行的实验写成结果。

## 2026-10-27：D2-A-E003 固定相干特征学生 pilot 完成

- **总纲对齐：** 依据研究总纲 v1.2，围绕 Q1/Q4 及 Q3/Q8，测试复相干物理表征能否改善任务级 GMTI 学生；本轮没有修改研究主题、路线边界或 `docs/RESEARCH_CHARTER.md`。
- **前置门：** R0 分层稳定 scene-ID 抽样与 split 审计通过；R1 固定 28 通道前端通过 complex64 误差、公共相位、Lag-1 频率映射、lag-4/16 alias、跨通道相位、距离 locality 和极值数值测试。相对最大误差 `9.5371e−8`（门限 `1e−4`），相位误差 `2.9072e−7`，lag-1 映射最大回绕误差 `1.14e−13 Hz`，距离泄漏为0。R2 在 A/B/C 可辨识几何的固定10 dB SNR/CNR控制下，特征 H1−H0 中位RMS为0.1686/0.1433/0.1562，均远高于数值地板的10倍；这不是学生可用信息的充分证明。
- **数据与训练：** 新建 train 51,200 pairs、validation 5,000 pairs、H0 calibration/verification各8,192、专用C3 H0 verification 4,096、H1 development 4,096 pairs、exact-overlap boundary 512 pairs。81,288 scene ID 跨 split 不重叠。S0 raw-IQ TaskStudent 与 S2（固定复相关/功率特征＋28→6投影＋同主干）各用 seed101、E1物理真值、FP32、RTX3050 `cuda:0`、microbatch16/有效batch64、1,600 updates；参数数13,383/13,557，未使用教师/KD/课程。训练约350/494秒，无OOM。
- **训练执行审计：** 首次训练工具会话只完成 S0 60 updates，在任何预设验证点前中断；该部分没有被当作结果。随后从相同初始权重、seed和pair plan完整重跑S0与S2。最终保存的是完整重跑的初始/最佳/末尾 checkpoint、逐更新history与配置。
- **独立评价：** 总体H0 Pfa S0/S2=`0.04834/0.04749`，但C3 H0 Pfa=`0.18140/0.15283`，均超0.10上限。Development AUC=`0.98416/0.97713`，Pd=`0.91089/0.86353`，joint=`0.68652/0.47632`，range RMSE=`3.108/4.130 cells`，circular Doppler RMSE=`46.42/85.70 Hz`。S2−S0总体Pd差`−0.04736`（95%CI `[-0.05713,-0.03759]`）、joint差`−0.21021`（`[-0.22559,-0.19507]`），C2/C3 joint差`−0.25928`（`[-0.28223,-0.23682]`）。G3两臂通过，G4失败，主要增益门失败。
- **物理与计算：** S2在32个公共相位旋转下H0/H1判决一致率为1.0，输出变化约`1e−5`；C1–C3任务质量仍更差。CUDA输入至输出batch1延迟S0/S2=`1.77/4.20 ms`，batch16=`8.21/10.94 ms`，不代表完整处理链实时性。重生成速度几何的频移残差仍大，整体IQ调制/目标分量反事实/几何重生成分开保存。
- **工程错误修复：** 首次完整评价在S2最终CUDA计时处遇到PyTorch inference tensor/autograd冲突；没有最终metrics写出。修复 `_cuda_timing` 的推理上下文并增加回归测试后，用相同检查点与split完整重评；AISAR全套 `303 passed`。保留原始训练前preflight，另记录训练后评价代码重验。
- **决定：** S2当前候选 **STOP**；D2-A任务级学生路线 **REFINE**。不进行正式多seed、E2/E3、final blind或继续S2架构搜索。H-ARCH-D2-002、H-FREQ-D2-001、H-DET-D2-002、H-IDENT-D2-001已登记更新；总纲未改。
- **清理与交付：** 评价完成后只按 `cache_manifest.json` 删除 90 个 E003 可重建缓存文件，共 14,232,309,192 bytes；没有清单外文件或用户未跟踪文件被触及。项目清理后测得 801,766,373 bytes（0.747 GiB），低于 20 GiB 限制。保留协议、配置、训练检查点/history、scene IDs、metrics/result/ROC、物理一致性/成本、4张图、分析、阶段自审、审查请求和 `cleanup.json`。当前下一项唯一优先任务是独立审查E003，再决定是否值得做不训练的表示归因诊断。

## 2026-10-26：D2-A-R4 数值、教师学生物理瓶颈与单 seed S1 pilot

- **总纲对齐：** 按 `docs/RESEARCH_CHARTER.md` v1.2 执行，服务于任务级 GMTI 学生与教师可靠性判断；研究总纲未改。D2-A-R4 保持探索性，T001 G1/G2 历史结论不变。
- **执行：** 在 RTX 3050 Laptop `cuda:0` 完成 B3/T1/ACE×AMF 和 E002 A/B/C 复核。新 H0 calibration/verification 各4096场景，H1为2048对。数值与 CUDA parity 审计记录在 `metrics.json` / `numeric_precision.json`。
- **数值结果：** complex128 中构造复尺度变换后，R4 的 `1e-5` 数学不变性门通过；complex64先乘legacy路径最大差`2.44e-4`，CPU/CUDA最大分数绝对差`3.09e-4`、相对差`9.30e-7`，无峰值/阈值判决翻转。T001冻结`1e-6` G1仍FAIL，历史`4.58e-5`未改。
- **H0与教师：** 同种子替换场景标签的H0 IQ逐元素相同。B3幅度四分位Pfa为`0–0.119`，T1为`0.046–0.052`，但T1在C3仍为`0.178–0.217`；T1与B3峰值估计相同，收益来自归一化分数，不是更佳参数图。T1不取得固定阈值教师资格。
- **取样复核：** 首轮phase/shift前256个H1全是C0，旧结果保留。独立提交`c496057`加入确定性分层敏感性入口；`66c9631`增加同一pilot H1的配对区间。分层敏感性 A/B/C phase agreement为`0.916/0.925/0.916`，S0/S1为`0.905/0.909`；S1的Doppler变化p95仍63.1 Hz。
- **Pilot：** 仅一个 seed101、1600 updates 的 E1 truth-only S1，CUDA用时约302.5秒、峰值分配显存约275MB。S1−S0 paired H1 Doppler RMSE差`−6.29 Hz`（95% CI `[-9.16,-2.84]`），但Pd差`−0.0117`、joint差`−0.0313`且区间均完全低于0；range RMSE差异未定。未运行KD、正式三种子或blind。
- **阶段建议：** **REFINE**。不继续单一公共相位增强或蒸馏，先做独立ChatGPT研究方向审查；若获得新的研究批准，再冻结最小表示比较协议。结果、表和图见 `experiments/D2-A-R4/`，Codex自审见 `docs/stage_reviews/D2-A-R4_review.md`。

## 2026-10-26：完成 D2-A-T001 CUDA 教师比较并按门 STOP

- **总纲映射与授权：** 根据 `RESEARCH_CHARTER.md` v1.2 的 Q1/Q2/Q3/Q4/Q9 与任务级学生目标，用户批准开展一项有界教师增强实验；不修改总纲、历史冻结结果或最终盲测。
- **设计冻结：** 唯一先进候选为模型辅助三通道 post-Doppler ACE×AMF；实现前的代数检查发现纯空间 ACE 会消掉单目标 Doppler-bin 能量，故在数据生成前发布 v1.1 勘误：保留 ACE 空间相干项，以白化能量乘回并除以可观测 CPI 总功率；其余候选数、分组、种子、预算与门槛不变。协方差仅用新的 H0 IQ 拟合。协议固定 4,096 covariance scenes、各 15,000 H0 校准/验证 scenes、12,000 配对开发场景、独立 seed blocks、B3/T1/K2 对照、配对 bootstrap 和教师 G1–G3 门。理论边界及文献审查见 `docs/research/D2-A_teacher_candidate_selection.md`、`D2-A_teacher_literature_review.md` 和 `D2-A_teacher_bottleneck_analysis.md`。
- **停止/分流：** 只有教师 G1/G2/G3 全通过才运行一个固定预算 S2 pilot；否则保留负结果并停止该教师分支，不再追加教师复杂度，也不生成 final blind。
- **v1.2 后端修订：** 按用户要求，covariance 拟合和 ACE×AMF 批量推理改为强制 CUDA `cuda:0`，complex64 GPU 运算前以 double precision 做可观测 CPI 尺度/公共相位规范化；科学公式、样本种子/分组、预算和门槛不变。项目20 GiB只按阶段结束清理后的最终体积核验，中间体积不设硬上限。
- **正式运行：** 代码提交 `91dfb81673e45cad3f3330d90adc707a0cdf859d` 已推送至 `main` 并通过 CUDA preflight；RTX 3050 Laptop，CUDA `cuda:0`，正式CUDA covariance拟合与ACE×AMF评分完成。4096 H0用于covariance、15,000 H0 calibration、15,000 H0 verification、12,000 paired development。运行用时3539.7 s；CUDA covariance拟合47.95 s、85.42 scenes/s；峰值allocated/reserved 1233/1582 MiB。候选复用16 CPI内核的CUDA相对CPU吞吐为batch1 7.40×、batch16 15.63×；此为内核计时，不是端到端实时性能。结果提交前整仓回归 `AISAR pytest -q` 为270 passed。
- **结果/停止：** G1因最大公共复尺度 score/map误差4.58e−5超过1e−6失败；split互斥、finite和covariance正定检查通过。总体H0验证Pfa=0.05007、exact单侧95%上限0.05309，但C3、SNR0、CNR20三大组上限0.125–0.127，G2分层门失败。困难C3 partial-overlap/SNR0/CNR20下ACE×AMF/B3/T1 joint分别为0/0.01/0.004。A/B/C pooled候选相对T1的Pd差−0.2267、joint差−0.2441，区间均完全低于0；Range/Doppler RMSE差+3.353 cells/+93.822 Hz。目标单独频移残差约等于注入频移的相反数；频移峰定位未跟随。G3因G2失败未评估，S2学生和final blind均未运行。T001教师候选按冻结规则 **STOP**。
- **数据与体积：** 保存`metrics.json`、`result.csv`、逐场景calibration/verification/development分数、covariance bank与诊断、物理诊断、环境、图表和分析；不保存完整IQ或模型权重。阶段后项目9,379,091,889 bytes（8.735 GiB），低于最终20 GiB上限；不清理或提交未跟踪的 GMTI 用户目录。阶段分析与审查见 `experiments/D2-A-T001/analysis.md`、`docs/stage_reviews/D2-A-T001_review.md`。
- **研究后续：** T001 negative result 不验证其软图是否可蒸馏，H-KD-D2-002维持INCONCLUSIVE。下一步只做独立研究方向审查；不继续T001教师搜索，不运行S2或蒸馏，除非另有明确科学论证与新协议。

## 2026-10-25：D2-A-E001 静止地杂波 R0/R1 开发验证与阶段审查

### 实施与验证

- 按已冻结的 D2-A 对齐与协议实现逐脉冲双程几何散射、复数相干三通道静止杂波、配对 H0/H1、组件功率指标和 B0–B3 传统基线；未改动生产 GMTI 处理链。
- T1–T12 全通过，包括 D0 零杂波回归、静止散射体双程相位/几何 Doppler、平台速度、波束指向、相位中心、配对残差、功率定义、随机流隔离、真值无泄漏、坐标/公共相位关系和距离徙动。
- 复核时发现早期评估把对平方误差做均值 bootstrap 的区间直接标作 RMSE CI（量纲错误）。统计量已改为每次 cluster bootstrap 样本上先算 `sqrt(mean(squared_error))`；新增回归测试，补充 T2 跨通道解析相位断言及 T7 生成数据的 CNR 标定验证，并完整重跑开发基线（173.3 s）。
- 开发实验包含 5 个 SNR/CNR calibration 条件（每条件 512 H0）和 12 个检测条件（每条件 256 个配对 base scenes）；使用 2000 次按 scene cluster bootstrap。没有提交 IQ 缓存、训练学生或生成 final blind。

### 结果与阶段判断

- B3 DPCA 的分离场景静止杂波抑制中位数为 15.406 dB（95% cluster CI 15.328–15.480 dB），目标差分功率比中位数 3.614。该比值相对未归一化单通道输入功率，DPCA 相干增强可使其大于 1。
- 在 A 主条件（输入 SNR/CNR=10/10 dB），B0–B2 的 ROC AUC 约 0.500；B3 的 Pd/AUC/joint success 为 1.000/1.000/1.000，Doppler RMSE 2.83 Hz，但开发 `Pfa_CPI=0.0898`（95% CI 0.0586–0.125），高于 calibration 经验值 0.0508。20/10 dB 的 A 条件通过冻结的 R1 可检测性门；这不证明主条件的虚警迁移稳定。
- B3 在 B near-edge 10/10 dB 下 Pd=1.000、AUC≈1；C partial-overlap 下 Pd=0.605、AUC=0.864；D exact-overlap 下 AUC=0.501，95% CI `[0.499,0.504]`，符合单 CPI 同流形源归因不可辨识预期。提高 CNR 至 20 dB 时 C 的 B3 Pd 降至 0.230，呈现杂波掩蔽影响。
- 现在 `analysis.md` 和阶段审查同时报告检测命中条件下的 Range/Doppler RMSE 及按 RMSE 统计量计算的 95% CI；漏检在 joint success 中计失败。条件均值方差区间不会再错误地把 MSE 单位标为 RMSE。
- R2 学生协议修正为 D1-E001 已验证 `TaskStudent`（时间残差卷积骨干、原 K3 推理头）；K1/K2 是导出时移除的 training-only soft-map 辅助头。A/B/C/D 预算匹配 D1 为 1,600 updates、有效 batch 64；当前仍无学生训练授权。
- 所有结果来自合成平地独立点散射体，采用 15.8 GHz、PRF 1300 Hz、N=130、3 通道、32 距离单元；Tx 相位中心与平台参考原点共址、二维 Gaussian 方位主瓣均为明确假设。配置保留 D0 16 GHz 零杂波回归适配。
- 阶段决定 **CONDITIONAL GO**：先对固定 H0 阈值的独立迁移和幅度 nuisance 做新的预注册诊断；不得以本开发 H0 回调门限。前门通过后才做 E1 truth-only student pilot；E1 不通过则不运行蒸馏 E2/E3。阶段报告为 `docs/stage_reviews/D2-A-E001_review.md`，完整指标和图在 `experiments/D2-A-E001/`。

## 2026-10-24：批准并启动任务级教师蒸馏新主线

### 审查依据

- 读取了本轮完整研究路线任务文件、当前 P0/P1 阶段材料及未提交的 APX15 算法包。旧 P0-E007 GO、P1-A-E001 STOP/REDIRECT 均保持历史状态；新路线 D0/D1 不再以前一阶段的相位回归为前置。
- 当前机器 `AISAR` 环境为 PyTorch 2.8.0+cu128，CUDA 可见，设备为 NVIDIA GeForce RTX 3050 Laptop GPU；本轮基线测试为 **67 passed**。
- `GMTI_APX15_CoreX_Int16_20261014` 本地约 4.3 GiB，包含六份约 753 MB 正式 BIN。包级 CMake 面向 CoreX，本机没有 CoreX SDK；代码适配先限于 D0 需要的慢时间频谱子链，不声称整条生产链已接入。

### 已完成

- 已记录新研究目标与 D0→D5 路线，保留历史 P0/P1 阶段结论。
- 已编写 `docs/research/task_level_progressive_distillation.md`、`docs/research/D0_D1_design.md` 和 `docs/superpowers/specs/2026-10-24-d0-d1-task-level-distillation-design.md`。
- 已冻结实现计划 `docs/superpowers/plans/2026-10-24-d0-d1-task-level-distillation.md`；D0 和 D1 数值协议均已在各自代码/训练前冻结。
- D0-E001 仿真、APX15 慢时间 FFT 教师及 12 项正式检查全部通过；阶段审查允许进入 D1。结果与范围限制见 `docs/stage_reviews/D0_review.md` 和 `experiments/D0-E001/analysis.md`。
- D1-E001 已冻结轻量 TCN、A/B/C/D 1600-update 匹配预算、三个正式 seed、50,000 条独立 H0 校准样本、40,960 条最终盲测样本及 G1/G2/G3 门槛；配置见 `experiments/D1-E001/`。

### 后续结果

- D1 学生/损失、CUDA pilot 与正式训练、独立 H0 校准、最终盲测和阶段审查均已完成。G1、G2 通过，G3 未通过；按预注册规则 D1 为 GO → D2。结果、指标和限制见本文件末尾的 D1-E001 盲测记录。

## 2026-10-24：D0-E001 数值协议预注册

- 冻结 `experiments/D0-E001/config.yaml` 和 `protocol.md`：PRF=1300 Hz、N=130、3 通道、固定 32 距离单元；复 AWGN、连续距离/Doppler、随机幅度/初相及 APX15 仿真三接收通道子集几何。
- 对齐 APX15 参数后，距离轴明确使用理论带宽分辨单元 `c/(2B)=2.99792458 m`；APX 配置的 5 m 分辨率字段与 DDC 间距 `c/(2Fs)=2.498270483 m` 单独记录，D0 不声称复现完整生产距离处理。
- 冻结 191 点离散 LFM—匹配滤波核对、原生 130-bin 软频谱、520-bin 补零硬估计、噪声/频轴/无噪参数门、各正确性样本量及独立 seeds。教师接口只接收 IQ；CoreX 正式链不在 D0 适配范围。
- 数值门限依据和一组小规模、非持久化设计 sanity check 已在协议中披露，明确排除在正式 D0 指标之外。正式检查见下方运行结果；预注册门槛未按结果更改。

## 2026-10-24：D0 仿真与 APX15 FFT 教师实现

- 实现 `src/radardistill/simulation/d0.py`：固定监视窗复 IQ、连续 range/Doppler、三通道 APX15 仿真相位中心子集、H0/H1 共先验复 AWGN，并分字段输出真值、信号项和噪声项。
- 实现 APX15 `ColFFTTranspose` 的 FFTW3 C++ 适配及 Python 教师：130-bin 软响应、520-bin 连续 Doppler 硬估计、峰值/中位数检测分数；`predict` 只接收 IQ，不读取真值或已知噪声功率。
- 加入流式 D0 正确性运行器 `scripts/run_d0_e001.py`，覆盖冻结样本、边界、频轴、AUC 和 bootstrap 汇总，不保存可再生完整数组。
- 新增 12 个定向测试；`conda run --no-capture-output -n AISAR pytest -q` 为 **79 passed**，`compileall` 与 `git diff --check` 通过。
- 正式 D0 使用配置中冻结的独立种子分批生成数据，记录 12/12 门通过；完整指标、CSV、环境与解释见 `experiments/D0-E001/`。全量测试 **79 passed**，`compileall` 与 `git diff --check` 通过。

## 2026-10-24：D0-E001 正式正确性检查与阶段审查

- 复现命令：`conda run --no-capture-output -n AISAR python scripts/run_d0_e001.py --config experiments/D0-E001/config.yaml`。运行约 39.1 s，CPU 峰值 RSS 约 585 MB；D0 FFTW 教师运行于 CPU，未进行训练。
- 12/12 冻结门通过。191 点 LFM 匹配滤波 PSF 最大幅度误差为 `1.2662e-4`；1,000,000 个复噪声样本功率相对误差 `0.1187%`；256 对 H0/H1 具有逐元素一致的背景噪声。
- 4096 个无噪 H1 的距离 RMSE 为 `7.17e-10` cell，Doppler RMSE 为 `0.02904 Hz`、最大误差 `0.04052 Hz`；130 个原生 FFT 栅格音调全部落在正确频轴。
- 每个 SNR 的 H0/H1 教师诊断样本数为 1024/1024；-10 dB 教师检测 AUC `0.98856`（bootstrap 95% CI `[0.98414, 0.99261]`），达到预注册 `AUC≥0.98` 可用性门。-20/-15 dB AUC 分别为 `0.48675/0.64430`，因此教师在这些低 SNR 区间没有可靠检测判别力，必须保留并在 D1 中报告教师错误。
- 阶段决定：**D0 GO → D1**，仅表示冻结仿真与教师子链通过正确性门，可开展 D1 学生可行性实验；不代表学生已学会任务、蒸馏有效、完整 APX15/CoreX 链已复现或系统虚警率已验证。详细审查见 `docs/stage_reviews/D0_review.md`。

## 2026-10-24：D1-E001 数值协议预注册

- 在实现和 pilot 之前冻结 `experiments/D1-E001/config.yaml` 与 `protocol.md`：TCN 感受野 255 覆盖 130 个脉冲；A/B/C/D 使用相同数据、初始化、更新次数和有效 batch；教师只提供全图软频谱辅助损失，真值单独监督最终任务。
- 固定训练 SNR `[-20,20] dB` 均匀抽样，每个训练 seed 4096 H0+4096 H1；三个正式训练 seed；每策略 1600 个 optimizer updates，batch 64，CUDA FP32 顺序执行。先以独立 pilot seed 检查四组训练及 GPU 资源。
- 固定 50,000 H0 阈值校准样本及每 SNR 4096 H0/1024 H1 的新盲测；工作点为 `Pfa=1e-2/1e-3`。已冻结参数指标、层级配对 bootstrap、传统 FFT/教师/相位差/profile-ML 基线以及 G1/G2/G3 和阶段决策门。
- 数据缓存仅忽略 `experiments/D1-E001/data/cache/*.npy` 和 `*.npz`；模型、汇总报告、配置和训练记录仍可单独审阅。协议冻结时未生成 pilot 或盲测数据。

## 2026-10-24：D1 学生、任务损失与 CUDA pilot 训练器实现

- 实现 `TaskStudent`：32 通道深度可分离 TCN、255 脉冲理论感受野、presence/range/周期 Doppler 头及训练期全图软频谱头；导出推理模型时移除辅助头。
- 实现 H0 屏蔽的距离/Doppler 真值损失、周期 Doppler 编码与解码、全图 teacher-response KL、CUDA fail-fast、A/B/C/D 固定更新计划、CPU memmap 批量搬运及 64/32/16 microbatch OOM 回退。梯度累积分别按有效 batch 样本数和 H1 数归一化，与整批损失一致；训练前保存 update 0 初始 checkpoint。教师硬输出与真值分字段存入本地训练缓存，学生输入仅为复 IQ 实/虚平面。
- 定向 D1 测试 **20 passed**；全仓库 `conda run --no-capture-output -n AISAR pytest -q` 为 **100 passed**；`compileall` 和 `git diff --check` 通过。验证缓存测试发现并修正了多 SNR 样本分配长度错误；学生逐 SNR 指标、教师验证基线和按 H1/SNR 分层的物理一致性汇总已接入。首次直接 CLI 启动暴露 CUDA 设备只检查未选择的问题；`require_cuda` 现显式选择 `cuda:0`，已验证其后显存统计 API 正常。正式 runner 现支持按配置顺序分三 seed 运行，但正式训练尚未开始。
- 训练前代码提交 SHA 为 `bc0d4d8939ddd8e6a1c3d3062ec33856c722b9e8`；实际使用 RTX 3050 Laptop `cuda:0`、PyTorch 2.8.0+cu128、CUDA 12.8、驱动 580.178.04、FP32。四组各 1600 更新，训练 133–140 秒/组，峰值分配显存 1046–1049 MiB，无 OOM。首次直接启动发现 runner 未显式选择 CUDA device；根因修复见提交 `651ece3`。

## 2026-10-24：D1-E001 CUDA pilot 筛选

- 复现命令为 `conda run --no-capture-output -n AISAR python scripts/run_d1_e001.py --phase pilot`；数据缓存留在 `experiments/D1-E001/data/cache/` 并被窄范围忽略。pilot 的初始/最佳/最后 checkpoint、训练历史、配置、环境、metrics 和诊断均保存在 `experiments/D1-E001/pilot/`。
- A 组验证任务损失从 5.238 降至 2.118；在 0/5/10/20 dB 的 AUC 均为 1.0，range RMSE 为 0.044–0.111 cell、Doppler RMSE 为 22.2–31.4 Hz。-10 dB 及以下性能明显下降。APX15 教师在高 SNR 频率估计仍强于学生。
- 一 seed 主指标 J：A=0.01203、B=0.01095、C=0.01358、D=0.01076；B/D 的高 SNR 改善仅是 pilot 线索，不能据此断言蒸馏收益。共同相位旋转/频移结果已按 H1 与 SNR 分层；20 dB H1 Doppler 等变残差 p95 为 2.87 Hz（0.625 Hz 输入频移）和 9.34 Hz（5 Hz 输入频移）。
- **筛选决策：进入正式三种子 A/B/C/D 对比。** A 在 20 dB 的 detection/range/Doppler 数值参考达到冻结 G1 数值，且高 SNR 物理一致性较好；低 SNR 失败、蒸馏效果和传统竞争力留待正式独立测试。此筛选不构成 D1 阶段 GO，也不判定 G1/G2/G3。
- 代码复核修正了 formal 启动门：不再信任旧版 `pilot_gate.passed`，而是按冻结配置从四组原始策略摘要重算筛选门；正式 seed 数量锁定为恰好三组。`conda run --no-capture-output -n AISAR pytest -q` 为 **101 passed**；其后 formal 训练按冻结预算完成，见下一节。

## 2026-10-24：D1-E001 三种子 CUDA formal 训练

- 复现命令：`conda run --no-capture-output -n AISAR python scripts/run_d1_e001.py --phase formal`。A/B/C/D × seed_1/seed_2/seed_3 共 12 组，每组严格 1600 optimizer updates；逐 seed 输出初始/最佳/最后 checkpoint、训练历史、验证指标、CUDA 峰值资源和环境。
- 三组四策略均成功完成，未发生 OOM，实际 microbatch 均为 64。RTX 3050 Laptop `cuda:0`、FP32、PyTorch 2.8.0+cu128/CUDA 12.8；单策略平均约 133 秒，峰值 allocated 最多约 1049 MiB、reserved 最多约 1150 MiB。训练环境记录代码 SHA `df25b79f8cb8d18c44b020ebb77d096c6b8ef265`。
- 20 dB 验证集上 A 的三 seed AUC 均为 1.0，range RMSE 为 0.067–0.076 cell，Doppler RMSE 为 25.4–32.1 Hz。此处仅是冻结验证集诊断，不是校准或盲测验收；传统基线差距、蒸馏配对收益和 G1/G2/G3 暂不判定。
- 正式训练汇总、逐 seed `metrics.json`/`analysis.md`、12 组模型权重和训练历史保存在 `experiments/D1-E001/formal/`；独立 H0 校准及新盲测尚未生成。

## 2026-10-22：P0 实施、复核与阶段判断

### 已完成

- 建立研究规范、方案、P0–P6 阶段计划、统一实验协议、文献综述/矩阵、研究空白和决策记录。文献范围区分汽车 FMCW、SAR-GMTI、机载多通道 GMTI 与 STAP。
- 实现 P0 复单音加复 AWGN 仿真、FFT 峰值/插值、相位差、连续 profile-ML、CRLB、圆周误差、局部教师似然软目标和 NumPy CPU Conv1D。
- 主实验 `P0-E001`：3 个训练种子；每个种子 6000 个训练样本和 1200 个验证样本；8 个独立测试 SNR，每点 1024 个样本。物理真值、教师频率、教师软目标和学生预测分别保存。
- `P0-E002` 在相同训练种子和测试集上把训练延长至 160 轮，用于检查优化不足。
- `P0-E003` 使用位置保留 flatten + Dense(32) 读出，`P0-E004` 使用更低容量 flatten + Dense(8)，用于检验均值池化损失时间位置与大读出头过拟合的可能性。两个诊断各只有一个训练种子，因此不用于种子间结论。
- 代码和行为测试覆盖信号/噪声、种子复现、基线、圆周边界、CRLB、教师标签、模型训练和实验产物；本轮完整测试运行结果为 **13 passed**。

### 主要结果

全部结果来自模拟单目标 AWGN，不是实测 GMTI 数据。

| 实验 | 学生/训练 | 20 dB E1 RMSE | 同一测试上的参考 RMSE |
|---|---|---:|---|
| P0-E001 | 6 通道均值池化，40 轮，3 种子 | 15.00 Hz | FFT 峰值 2.96；FFT 插值 1.23；相位差 0.206；连续 ML 0.0332 Hz |
| P0-E002 | 同一结构，160 轮，1 种子 | 8.55 Hz | 基线与测试输入相同；E1 仍高于 FFT 峰值、插值和相位差 |
| P0-E003 | flatten + Dense(32)，160 轮，1 种子 | 26.18 Hz | 训练损失较低，但验证圆周 MSE 0.241，呈训练/验证差距 |
| P0-E004 | flatten + Dense(8)，160 轮，1 种子 | 36.27 Hz | 容量下降未恢复测试精度 |

E001 的 E1 在 7/8 个测试 SNR 点比零频常数预测 RMSE 低至少 20%，支持“存在基本频率学习”这一有限结论。但在 -5 至 20 dB，E1 未超过 FFT 峰值；高 SNR 下与插值、相位差和连续 ML 仍有明显差距。E002 表明延长训练显著降低 5–20 dB 的 E1 误差，但一次种子仍无法满足基线门。E003 训练损失下降而泛化变差；E004 降低容量仍未解决。

E001 的 20 dB 分组 RMSE 进一步显示：频率五分组为 10.09–23.67 Hz；初相四扇区为 13.93–16.43 Hz；幅度四分位为 12.51–17.35 Hz；FFT 栅格偏移四分位为 14.23–16.01 Hz。E002 单种子对应范围分别为 6.88–11.01、7.56–10.02、7.84–9.10 和 8.19–9.19 Hz。组间误差不完全一致，中心频段在 E001 尤其较差；这些诊断没有消除主结论。

### 阶段门判断

1. **实现门：通过。** 13 项项目测试通过；独立数据划分及可审阅产物已生成。
2. **基本学习门：部分支持。** 与常数预测的差异和随 SNR 的变化表明学生确实利用了频率信息；但高误差、频率分组波动及架构诊断结果不支持稳健性能结论。
3. **继续价值门：未通过。** 学生在 -5 至 20 dB 未超过 FFT 峰值，蒸馏没有稳定的高 SNR 质量收益。E001 在部分 SNR 的 E3−E1 bootstrap 区间低于零，但 20 dB 区间跨零；E002–E004 为单种子诊断，不能估计训练种子不确定性。

因此 **P1 尚未开始**。当前证据不支持三通道或 GMTI 检测性能主张。

### 当时安排的下一步（现已执行）

保持 E001 的独立测试集不变，只安排一个预注册的 P0 诊断：使用小容量、位置敏感读出或显式相位增量特征，检查是否能同时避免全局均值池化的信息损失和 flatten-Dense 的过拟合。沿用传统基线及真值/教师三策略，预先指定训练种子、训练轮数和“至少部分正常 SNR 稳定优于 FFT 峰值”的通过条件。若仍不通过，先完成误差来源分析并重新评估纯 CNN 路线，再决定是否启动 P1；不进行无目标的超参数搜索。

### 环境和复现

- Python 3.13.5、NumPy 2.1.3、pytest；运行环境无 PyTorch/TensorFlow/JAX，也没有可用 NVIDIA 驱动，因此训练为 NumPy CPU，不代表 GPU 性能。
- 主实验配置和完整数据/权重/预测位于 `experiments/P0-E001/`；后续诊断位于 `P0-E002` 至 `P0-E004`。
- 复现入口：`python scripts/run_p0.py --config experiments/P0-E001/config.yaml`；代码检查：`pytest -q`。

### GitHub 同步状态

项目文件已在当前工作区整理完成，但尚未写入 `shy-sgsg/RadarDistill`。GitHub Contents API 和 Git Data blob API 均返回 HTTP 403 `Resource not accessible by integration`；远程仓库仍为空。需要为当前 GitHub 连接授予该仓库内容写权限，或配置一个可用的 git 写入连接，再记录远程提交 SHA。

> 状态更正：以上是 2026-10-22 当日的 GitHub 连接记录。用户之后已确认此前提交已推送；截至 2026-10-23，本轮 E006 与审计改动仍在本地工作区，尚未提交或推送。

## 2026-10-24：P0-E007 三范式实验与阶段验收

### 设计与执行

- 在保留 E006 STOP/REDIRECT 历史结论的基础上，按新批准的预注册协议运行 E007。信号模型仍为 PRF=1300 Hz、N=130 单目标复 AWGN；训练/验证和开发集用于筛选，最终盲测另用新 seed。
- M1 是固定、不可学习的 16N 复 FFT + 可学习循环 Conv1d 频谱读出，输入含 log-power 与相邻谱线复互谱相干；另训练仅 log-power 的 M1-power 消融。M2 是固定 4N FFT 粗峰 + 27→64→32→1 子栅格修正 MLP。M3 是直接处理 130 个 IQ token 的两层 d=32、4 头小型 Transformer。
- 三种架构均先以一个 CUDA seed 筛选；M1 通过后正式训练三个种子。M1-power 作为同架构 E1 消融也运行三个种子；只有具备基础学习能力的 M1 进入 E2-H、E2-S、E3-S 蒸馏对比。
- 所有训练使用 AISAR、PyTorch 2.8.0+cu128、CUDA 12.8、RTX 3050 Laptop GPU（4 GiB）、FP32、batch 64，顺序运行；没有将全部数据缓存到 GPU。最终盲测每 SNR 1024 例，共 8192 例，只生成/推理一次。模型、种子、checkpoint、训练历史、教师字段、预测和资源指标均保存在 `experiments/P0-E007/`。

### 筛选结果

| 模型 | 验证损失首轮→最佳 | 20 dB 开发 RMSE | 结论 |
|---|---:|---:|---|
| M1 | 1.688→1.273 | 0.03862 Hz | 通过，进入正式 E1 |
| M1-power | 1.671→1.275 | 0.03567 Hz | 仅作为三种子 E1 消融 |
| M2 | 0.03295→0.03158（下降 4.2%） | 0.09585 Hz | 未达到验证下降门；比同局部 4N 抛物线高 0.06179 Hz，比连续局部 ML 高 0.06270 Hz，停止扩展 |
| M3 | 6.997→6.997 | 371.30 Hz | 验证未改善且五个主 SNR 点均未胜 FFT 峰；训练 loss 下降而验证恶化，停止三种子训练 |

M2 在 20 dB 开发集比 N 点 FFT 插值低 1.1370 Hz，但匹配局部抛物线及连续 ML 明显更好；该混合模型没有达到进入正式训练的标准。M3 只有一个筛选 seed，结果支持该配置泛化失败，不足以否定全部 Transformer 结构。

### 最终盲测结果

- M1 E1 的 20 dB 三种子 RMSE 为 0.03722、0.04369、0.03607 Hz，均值 0.03899±0.00411 Hz。当地 CRLB 标准差为 0.03419 Hz（M1 约 1.14× CRLB）；连续 profile-ML 为 0.03487 Hz（约 1.02×）。
- 在 0、5、10、15、20 dB 五个主 SNR，M1 均以配对 95% bootstrap 区间显著优于 N 点 FFT 峰、N 点 FFT 插值、相位差估计和 16N FFT 峰。20 dB M1−16N FFT 峰为 -0.14751 Hz [-0.15336,-0.14179]。
- M1 未胜过 4N/16N 局部抛物线和连续 profile-ML。20 dB M1−local profile-ML 为 +0.00412 Hz [+0.00120,+0.00816]，不支持替代高精度传统估计器。
- 相干输入未显示收益：M1−M1-power 在 20 dB 为 +0.00222 Hz [-0.00057,+0.00660]，五个主 SNR 区间均未证实 M1 更好；M1-power 的点 RMSE略低。
- E2-H 与 E1 在 20 dB 无显著差异（-0.00205 Hz [-0.00599,+0.00096]）；E2-S 明显更差（+0.07889 Hz [+0.07084,+0.09075]）；E3-S 更差（+0.00884 Hz [+0.00151,+0.01515]）。
- M1 公共相位旋转预测变化最大 0.01221 Hz，复数全局尺度变化最大约 0.01782 Hz；0.625 Hz 频移等变误差均值约 0.00021 Hz、最大约 0.01245 Hz。无噪声全频和 Nyquist 边界集合的 G1 指标三个种子均通过；带噪盲测 Nyquist 邻域每 SNR 约 13 个样本，分组估计不确定性较高。
- 分组结果、SNR 指标和 CRLB 对照在 `result.csv`；种子配对 CI 在 `paired_comparisons.json`；曲线在 `rmse_snr.png`；全部屏幕/正式训练记录在 `training_history.csv`、各阶段 JSON 与 `models/`。

### 阶段门及下一步

- G1 学习可行性：**PASS**，M1 无噪声 MAE/P95、Nyquist 子集、20 dB 相对零频预测和数据隔离条件均为 3/3 种子通过。
- G2 传统竞争力：**PASS**，M1 在五个主 SNR 点均优于 N 点 FFT 峰值，并在五点均优于匹配的 16N FFT 峰值。
- G3 蒸馏价值：**FAIL**，E3-S 没有任何通过点，更无两个相邻且种子一致的收益。
- 按阶段门，P0-E007 决策为 **GO**，仅允许进入 P1-A 方案设计/预注册；三通道实验尚未开始。单通道结果不能证明三通道相位、角度或 GMTI 检测能力。

完整设计、协议、代码、可复现配置、训练和测试产物、图表及阶段分析见 `docs/superpowers/specs/2026-10-23-p0-e007-design.md`、`experiments/P0-E007/` 和 `docs/stage_reviews/P0-E007_review.md`。规范指标入口为 `experiments/P0-E007/metrics.json`。验证命令 `conda run --live-stream -n AISAR pytest -q` 结果为 **58 passed**；`python -m compileall -q src scripts tests` 与 `git diff --check` 通过。重建汇总命令：`conda run --no-capture-output -n AISAR python scripts/run_p0_e007.py --phase summarize`。

## 2026-10-22：P0-E005 执行与误差来源复核

### 实验结果

- 按预注册协议运行三种子、E002 的 160 轮上限。学生输入为 129 点单位相位增量；FFT、插值、相位差和连续 ML 基线继续使用原始 IQ。
- E005 保存的训练、验证和测试 NPZ 与 E001 对应文件逐数组完全相同，因此本次模型对比沿用同一独立数据划分。
- 主门未通过。0、5、10、15、20 dB 的 E1−FFT 峰值 RMSE 差及 95% 配对 bootstrap 区间分别为：

| SNR (dB) | E1 RMSE (Hz) | FFT 峰值 RMSE (Hz) | E1−FFT 差值及 95% 区间 (Hz) |
|---:|---:|---:|---:|
| 0 | 31.66 | 2.86 | 29.31 [22.97, 35.80] |
| 5 | 14.35 | 2.92 | 11.64 [8.14, 13.89] |
| 10 | 11.57 | 2.86 | 9.15 [4.51, 11.70] |
| 15 | 14.22 | 2.86 | 11.48 [9.12, 13.30] |
| 20 | 15.42 | 2.96 | 12.59 [10.25, 14.91] |

所有差值区间均高于零，E1 在五个主 SNR 点均未胜过 FFT 峰值。20 dB 下 E1/E2/E3 RMSE 分别为 15.42/15.77/14.92 Hz；E3−E1 的区间为 [-1.90, 0.37] Hz，蒸馏优势不稳定。相位差基线在 20 dB 为 0.206 Hz，连续 ML 为 0.0332 Hz。

### 误差来源复核

以 20 dB 的同一测试样本为例，E1 三种子的 RMSE 为 13.05、15.26、17.95 Hz，显示有训练种子差异。合并三种子预测后，预测频率与真值相关系数为 0.935，线性斜率为 0.930；预测和真值标准差分别为 373.76 与 376.01 Hz。这说明模型覆盖了频率范围，但精度仍有系统残差。

20 dB 分组 RMSE：初相扇区 15.33–16.16 Hz、幅度四分位 15.15–15.92 Hz、FFT 栅格偏移四分位 15.22–15.86 Hz；频率五分组为 10.77–18.02 Hz，组内平均有符号误差从 -5.65 到 +7.82 Hz。当前证据更指向跨频率区间的校准/逼近误差和训练种子波动；没有显示误差主要由初相、幅度或 FFT 栅格偏移驱动。E1 训练损失与验证真值 MSE 数值接近，也没有明显的训练/验证鸿沟证据。该复核是诊断线索，不能单独证明误差的因果来源。

### 阶段判断与后续

P0-E005 已执行，继续价值门仍未通过，**P1 不启动**。显式相位增量输入没有让小型 CNN 接近 FFT 峰值、插值、相位差或连续 ML 基线。先据此重新评估纯 CNN 路线的研究价值；若仍继续，需要先提出一个针对频率相关残差或种子波动的有界、可证伪方案，再决定是否开展另一项 P0 诊断。E005 代码、协议、指标和完整逐样本产物见 `experiments/P0-E005/`；误差复核见 `experiments/P0-E005/error_source_review.md`。

## 2026-10-23：R0 方法审计与 P0-E006 预注册

### 审计与修复

- E2 早停目标现在显式区分教师验证、真值验证及历史兼容模式；E006 的 E2-A/E2-B 分别走教师验证和真值验证。历史 E001–E005 结果保留为原协议结果，不追溯重算。
- `estimate_mle` 的底层方法准确标注为 FFT 初始化局部 profile-ML，并保留旧名称兼容；新增全局网格 profile-ML 和多延迟相干基线。固定低 SNR 例显示局部搜索会受 FFT 错峰影响。
- 分组逻辑已从固定 N=130 改为信号真实样本数。补充 PRF/N、Nyquist、空批次/错误形状、仿真物理变换和多参数有限差分梯度检查。
- NumPy CNN 将损失/梯度计算公开为可检查接口；卷积权重/偏置、隐藏层、输出层权重/偏置均与有限差分比较，梯度测试包括联合蒸馏损失。
- E006 的 G3 现在同时要求配对区间在两个相邻主 SNR 低于零，并要求每个点至少 2/3 个训练种子的 RMSE 差方向为负。
- E001–E005 共有 79 个实验文件、109,764,138 字节。逐字节 hash 审计发现 7 组重复（test、共享 train/validation 文件），理论可回收 76,867,174 字节；为保留历史实验完整性，本次没有删除文件。

### E006 预注册状态

- 方案与配置见 `experiments/P0-E006/protocol.md`、`config.yaml`。S0 冻结 E005 CNN，S1 为归一化多延迟复相关 MLP，S2 为 4N 频谱输入的物理引导混合 MLP；共 33 个 S1/S2 训练实例（11 个协议×3 个训练种子）。
- 原始预注册使用 E006 final seed 909090、每个固定 SNR 1024 个样本；该种子后来因评估器缺陷作废，已在下一条更正并归档。E001–E005 测试输入只作为开发基准。
- 用户明确要求 GPU 训练并允许当前工作区访问设备。AISAR 报告 PyTorch 2.8.0+cu128、CUDA 可用、RTX 3050 Laptop；runner 在无 CUDA 时停止，不使用 CPU 训练。
- 首轮按冻结训练协议完成 33 个 CUDA 训练实例。产物审计发现经典估计器的一维批量向量被误读为逐样本训练种子，造成指标/配对比较失真。首轮数据、权重、日志和无效评估已保留于 `experiments/P0-E006/attempts/attempt_1_invalid_evaluation/`；错误 CSV 无损压缩，seed 909090 不复用。
- 统一预测重复解析和结果序列化修复后新增回归测试；最终完整测试 **35 passed**，compileall 与 `git diff --check` 通过。修正版改用独立 seed 919191，模型、训练种子、预算和门槛不变。

### P0-E006 修正版结果与阶段门

- 在 919191 final test 上，每个 SNR 1024 例。20 dB 时 S0/E1、S1/E1、S2/E1 RMSE 分别 15.273、2.947、27.238 Hz；传统 FFT 峰 2.884、FFT 插值 1.210、相位差 0.207、局部/全局网格 ML 约 0.0327、多延迟相干基线 0.0625 Hz。
- S1 在 20 dB 显著优于零频预测，但其三个 noiseless 种子 MAE=2.44–3.01 Hz、P95=5.75–6.40 Hz，G1 未通过。S1−FFT 只在 15 dB 单点的配对 95% 区间完全低于零；它在全部主点均未胜过同相关特征非学习基线，G2 未通过。S1 E3/T2 在 0、20 dB 有孤立收益但不相邻，E3/T3 变差，G3 未通过。
- 阶段决策为 **STOP/REDIRECT**：停止当前单音学生网络扩模，不启动 P1-A 训练。正式总结见 `docs/stage_reviews/P0_final_review.md`；仅保留未注册的 P1-A 理论草案 `docs/stage_reviews/P1_A_plan.md`。
- 修正版 artifacts、seed、设备、代码提交/dirty 状态和 SHA-256 清单见 `experiments/P0-E006/metrics.json` 与 `data_manifest.json`；所有数据为仿真，不含真实 GMTI 或部署时延结论。

## 2026-10-24：P1-A-E001 理想三通道相对相位实验与阶段验收

### 设计与执行

- 在 P0-E007 GO 后，按 `experiments/P1-A-E001/protocol.md` 冻结理想共享单音、三通道独立同方差复 AWGN、相对相位标签、解析基线、CRLB、数据种子、训练预算和验收门。学生为归一化复互相关物理前端加 `4→64→64→4` MLP，仅使用 E1 真值监督；不含教师/蒸馏。
- 使用三个独立训练/验证数据种子、2048 条新无噪声诊断样本和全新盲测 seed `401999` 起按 SNR 每次偏移 1000；测试为 8 个 SNR、每点 1024 条，共 8192 条。盲测只在全部 checkpoint 冻结后生成。
- 在 AISAR、PyTorch 2.8.0+cu128、CUDA build 12.8、RTX 3050 Laptop GPU（4 GiB）顺序训练三个模型，FP32、batch 64、最多 160 epochs、patience 40。每种子训练 14.52–14.90 s，峰值已分配显存 17.6 MiB。

### 结果与阶段门

- 预注册 G1 为 **FAIL，0/3 种子通过**。三种子都通过 20 dB 零相位基线改善（RMSE 降约 98.6%）和公共相位旋转/复尺度/频移不变性（最大输出差 `4.77e-7 rad`）；但无噪声两相位 MAE 为 `0.0177–0.0206 rad`，未达 `<0.01 rad` 门槛，部分 P95 也超过 `0.05 rad`。
- 20 dB 学生 RMSE 为 `0.02315–0.02603 rad`（Δφ21）和 `0.02329–0.02584 rad`（Δφ31）。B1 互相关、B2 逐样本圆均值、B3 秩一 profile-ML 均约 `0.0097–0.0100 rad`，条件 CRLB RMS 标准差约 `0.00995 rad`。学生与 B1/B3 的配对区间在三种子和两相位均为正，显示学生明显更差。
- 训练与验证向量 MSE 均在约 0.10 平台化，未见明显过拟合鸿沟；结果更符合当前小型读出欠拟合/优化受限，但不能由本轮数据确定因果。
- 按冻结门槛，P1-A-E001 决定 **STOP / REDIRECT**：不进入 P1-B、不开展知识蒸馏，不根据盲测更换模型或降低门槛。结论仅适用于本轮模型及理想单音 AWGN 仿真，不否定所有学习架构，也不代表实测 GMTI 能力。

代码、协议、数据、checkpoint、epoch 记录、逐样本预测、分组指标、配对 bootstrap 和 RMSE-SNR 图见 `experiments/P1-A-E001/`；完整阶段审查见 `docs/stage_reviews/P1-A-E001_review.md`。本轮验证命令 `/home/shy/anaconda3/envs/AISAR/bin/python -m pytest -q` 结果为 **67 passed**。

## 2026-10-24：D1-E001 独立校准、正式盲测与阶段审查

- 按冻结协议完成独立 50,000 H0 校准和 40,960 条新盲测（每 SNR 4096 H0 + 1024 H1；8 个 SNR）。正式 A/B/C/D 三策略种子训练、校准和学生盲测推理使用 RTX 3050 Laptop GPU；盲测结果复算使用保存的预测数组。
- **G1 PASS，3/3 seed：** A 真值监督在 20 dB 三 seed 的 AUC/Pd（校准 `Pfa=1e-2`）均为 1.0；全 H1 range RMSE 0.0592–0.0682 cell，Doppler RMSE 25.95–35.13 Hz，均显著优于常值预测。
- **G2 PASS：** C 联合监督 ΔJ=-0.00013472，层级配对 bootstrap 95% CI `[-0.00025944,-0.00000810]`；D 渐进蒸馏 ΔJ=-0.00086207，CI `[-0.00214046,-0.00004611]`；二者均 3/3 seed 方向改善。B 未通过；B/C/D 均无预注册收敛加速证据。
- **G3 FAIL：** A/B/C/D 均未通过任一预注册相邻高 SNR 的传统竞争触发条件。20 dB profile 子集上，D range/Doppler RMSE 为 0.0689 cell/25.42 Hz，APX15 为 0.0415 cell/0.0360 Hz，profile-ML 为 0.01994 cell/0.01906 Hz。
- 盲测预测已先于指标汇总生成并保存。评估器发现 G2 AUC 非劣界限的配置路径错误后，修复读取位置，并仅从保存的预测重放指标；样本、阈值、模型、指标定义与门槛均未改变，审计见 `blind/metrics.json.analysis_replay`。首次盲测输出和分析器失败记录没有被覆盖。
- 阶段决策 **GO → D2**，但仅按阶段规范一次增加一个复杂度。低 SNR 检测与参数估计、传统竞争力均有限；`Pfa=1e-6`、真实 GMTI、多目标、杂波、失配和完整 CoreX 链均未验证。完整审查见 `docs/stage_reviews/D1-E001_review.md`。
- 补充了已距离压缩 IQ 输入边界的初步成本测量：D 学生 CUDA 单样本平均/P95 为 1.53/1.91 ms，batch 128 为 59.75/62.11 ms，CUDA 峰值分配显存约 359 MB；APX15 FFT 子链 CPU 单样本为 0.83 ms。设备不同、处理链边界有限，不据此宣称速度优势。数据和计时命令见 `experiments/D1-E001/benchmark/inference_cost.json`、`scripts/benchmark_d1_e001.py`。
- 完成 D0/D1 综合报告，回答了检测、参数估计、FFT、教师预训练、联合蒸馏、去教师化、传统算法差距及精度/计算优先级八项问题。下一项建议是精度优先的 Doppler 表示对照；它尚未预注册或启动。见 `docs/stage_reviews/D0-D1_overall_report.md`。

## 2026-10-24：D1-R1 Doppler 误差来源诊断

- **范围：** 使用 D1 的 pilot_validation、三个 seed 的 train/validation 缓存和 A/D formal inference checkpoints；不读取最终 blind 或 calibration。推理在 AISAR/PyTorch 2.8.0+cu128、RTX 3050 Laptop CUDA 上完成，batch 32，峰值分配显存约 548 MiB。复现入口为 scripts/diagnose_d1_r1.py。
- **发现：** A 的 0/5/10/20 dB 预测距离门与 true-range oracle Doppler RMSE 跨 seed 均几乎一致；-10 dB oracle 从约 311 Hz 降至 186 Hz，表明距离选择会额外影响低 SNR，但不是高 SNR 主要误差源。高 SNR Doppler 仍约 20–32 Hz。
- **表征/任务：** 固定 ridge 下池化后 probe 比池化前好，但池化前维度 4160 对比池化后 32、训练样本仅 1024，不能作池化因果结论。final checkpoint 上各任务梯度余弦均值接近 0，样本/阶段范围有限，不能排除训练中的瞬态冲突。仅有 inference checkpoint，KL 共享主干梯度无法重算。
- **教师：** teacher 在 -20/-15 dB 检测 AUC 约 0.51/0.67且 Doppler RMSE 约 370/332 Hz；-10 dB 检测 AUC约0.982但 Doppler RMSE约287 Hz。检测知识和精频率知识不能视为同等可靠。
- **决定：** H-ARCH-001 与 H-OPT-001 仍为 INCONCLUSIVE。D1-E002 优先 pilot 低成本 lag-one 复相干统计作为 S2；S1 只做单 seed 时间读出反证；S3 固定 FFT 混合结果单独归因。D1-E001 G1/G2/G3 保持原冻结结论。
- **产物：** experiments/D1-R1/protocol.md、config.yaml、metrics.json、result.csv、analysis.md；测试 tests/test_d1_r1_diagnostics.py。

## 2026-10-24：冻结 D1-E002 受控 Doppler 读出协议

- **问题与证据：** D1-R1 显示高 SNR 残差在真值距离门下仍存在；池化前 probe 没有支持单纯扩大时间特征的说法；任务梯度诊断不支持直接改损失权重。S2 归一化 lag-one 相干统计因此作为优先纯 IQ 候选，S1 仅一次单 seed 反证，S3 作为 FFT 混合方法单独归因。
- **冻结设计：** `experiments/D1-E002/protocol.md` 与 `config.yaml` 固定 S1/S2/S3 前向、参数量、E1 真值监督、1600 更新、有效 batch 64、train/validation/pilot/calibration/blind 种子、检测 `Pfa=1e-2` guardrail、高 SNR Doppler 主指标、range 非劣界、paired hierarchical bootstrap 与停止规则。protocol/config 测试展开 313 个数据流种子，确认无内部重复且不与登记 D0/D1 种子相撞。
- **状态：** protocol/config 与实现已提交到 `main`；CUDA pilot 已完成，训练/验证仿真数据只存本地可重建缓存，尚未生成 E002 calibration 或 blind。

## 2026-10-24：D1-E002 单 seed CUDA pilot 与筛选器更正

- **执行：** RTX 3050 Laptop GPU（4 GiB）上按 S1→S2→S3 顺序运行，FP32、有效 batch 64，每模型 1600 更新；三者均完整完成。训练耗时分别 160.0、147.0、155.0 秒，峰值已分配显存约 1.09、1.10、1.16 GiB。原始 metrics、训练曲线和初始/最佳检查点已提交；训练与验证缓存未提交。
- **原始 pilot 验证：** S0 高 SNR 平均 Doppler RMSE 为 27.129 Hz。S1 为 24.403 Hz（改善 10.05%），低 SNR 平均 AUC 0.658，range RMSE 0.0690 cell；S2 为 22.811 Hz（改善 15.92%），低 SNR 平均 AUC 0.652，range RMSE 0.0734 cell。二者通过原预注册 pilot screen。S3 为 68.110 Hz；匹配三点 FFT 为 67.963 Hz，未见混合学生增益；S3 另未通过 range guard 与 20 dB 回归门。
- **审计修正：** 初始 `selection.json` 因选择器从顶层读取更新次数，把实际存于 `training.completed_updates` 的 `1600` 次误判为未完成。原 `selection.json` 和 `metrics.json` 保留不改；独立入口只从已保存 pilot 验证指标重算，门槛、数据、模型和预算均不变，也不把 pilot 重标为 blind。测试已增加嵌套字段回归覆盖；`selection_corrected.json` 与原因记录已生成并单独保存。
- **当前门：** 对已保存验证指标重算后，S1、S2 满足原定三 seed formal 候选筛选门；S3 停止。formal 已完成；新 calibration 与 final blind 均未生成。pilot 只用于候选筛选，不作为正式效应证据。

## 2026-10-25：D1-E002 S1/S2 三 seed formal 训练

- **执行：** S1、S2 各按 seed_1/2/3 顺序完成 1600 次更新，共六个 CUDA 训练实例。AISAR、RTX 3050 Laptop GPU（4 GiB）、FP32、有效 batch 64；无 OOM、无预算缩减。S1 每 seed 约 148 秒、峰值已分配显存约 1080 MiB；S2 每 seed 约 138 秒、峰值约 1046 MiB。
- **formal validation 诊断：** 每个 checkpoint 仅按协议选自对应验证集。三 seed 的高 SNR 平均 Doppler RMSE：S0 为 29.09/22.98/25.60 Hz；S1 为 26.22/28.92/26.74 Hz（仅 1/3 seed 点估计改善）；S2 为 21.30/26.27/24.32 Hz（2/3 seed 点估计改善）。这些验证数据用于 checkpoint 和训练诊断，不能替代独立盲测或正式区间结论。
- **状态与下一步：** formal metrics 记为 `COMPLETED`，所有实例都满足更新预算；`formal/model_manifest.json` 已冻结 12 个 checkpoint（S0/S0_D/S1/S2 各 seed）及对应 Git blob，六个新训练实例的逐更新/验证记录保存在 `formal/training_history.csv`。新 calibration 已使用 50,000 个 H0；12 个模型 checkpoint、APX15 和共享能量分数共 14 个校准分数，经验 `Pfa` 均为 0.00998。该段记录为 blind 生成前的历史状态；最终盲测和阶段判断见下方更新。

## 2026-10-25：D1-E002 独立盲测与阶段审查

- **执行与审计：** 按冻结阈值运行一次新盲测：8 个 SNR，每点 4096 H0 + 1024 H1，共 32,768 H0、8,192 H1；未用于模型选择。首次评估已保存固定 blind cache 及除 profile-ML 外的全部预测，但因从 D1 而非 D0 读取 `waveform` 配置而中断。修复提交 `e7404f6` 仅更正评估器范围区间读取并增加重放入口；profile-ML 子集与所有指标均从原 blind IDs 计算，模型、校准阈值和门槛未变。原失败 run manifest 与 partial metrics 均保留，最终清单标记 `COMPLETED_AFTER_REPLAY`。
- **阶段门：** S1 高 SNR 主 RMSE 为 28.30 Hz，对比 S0 26.20 Hz，改善 −8.02%，配对 hierarchical bootstrap 95% CI 为 `[0.378, 4.622]` Hz；Doppler 门未通过。S2 为 23.35 Hz，改善 10.86%，95% CI `[-6.338, -0.173]` Hz，三个 seed 均优于配对 S0；主 Doppler 门通过。S1/S2 高 SNR range RMSE 增量分别为 `0.0104/0.0155` cell，95% CI 上界均低于 `+0.05`，距离门通过。低 SNR Pd 差值区间下界 S1=`−0.0554`、S2=`−0.0939`，均未高于冻结的 `−0.05` 非劣界，因此检测保护门均失败；S2 在 seed_2、−5 dB 的 Pd 为 0.471，另两 seed 为 0.837/0.864，显示跨 seed 波动。
- **传统基线：** 在 0/5/10/20 dB 等权平均的 Doppler RMSE（Hz）为：S0 26.20、S1 28.30、S2 23.35；原生 FFT peak 2.86、原生三点插值 1.49、四倍 FFT peak 0.738、四倍 FFT 三点插值 0.104、lag-one 非学习估计 3.74、APX15 0.122。profile-ML 在每个 SNR 预设的 128 个 H1 样本上为 0.100 Hz。高 SNR 条件 CRLB 平均约 0.098 Hz；S2 误差约为其 238 倍。S2 虽超过 S0 主指标门槛，但没有超过传统精估计器。
- **物理一致性与误差：** 三 seed S2 对统一公共相位旋转 `2.83 rad` 的平均 Doppler 输出变化为 `11.17–14.62 Hz`。对 `±0.625 Hz` 频移的等变残差均值为 `2.94–4.18 Hz`；对 `±5 Hz` 为 `9.79–14.73 Hz`。这些结果显示 lag-one 输入没有令网络自动获得相位不变性或频移等变性。20 dB S2 各 seed RMSE 为 `22.65–28.58 Hz`，而 10 dB 为 `16.67–22.75 Hz`，高 SNR 表现非单调。完整 Doppler/距离四分位、正负频率、Nyquist 邻域、初相、幅度与 SNR 分组见 `blind/metrics.json`。
- **决定：** 按冻结规则作 **STOP / REDIRECT**：S1 未通过主 Doppler 门；S2 虽通过 Doppler 和 range 门，但检测保护门失败，故没有纯 IQ 候选满足合取验收条件。不得据此声称 E002 纯 IQ 结构成功或推翻 D1-E001 结论。D1-E002 候选仅用 E1 仿真真值监督，没有执行新的 E2/E3 蒸馏对照；既有 S0_D 只是历史模型锚点，不能作为本实验新增蒸馏收益证据。
- **环境与产物：** Formal 训练沿用 RTX 3050 Laptop GPU、CUDA FP32、batch 64 和固定 1600 update 预算；重放记录 RTX 3050 Laptop GPU、PyTorch 2.8.0+cu128、CUDA 12.8、batch 64、峰值分配显存约 169 MiB。指标表、全部保存预测、ROC/RMSE-SNR 图、初次失败及重放 provenance 均在 `experiments/D1-E002/blind/`；缓存数据未纳入 Git。审查见 `docs/stage_reviews/D1-E002_review.md`。

## 2026-10-25：D0/D1 E002 后科研主线审查

- **D1-R1 审查补齐：** 新建 `docs/stage_reviews/D1_R1_doppler_diagnosis.md`，记录工程边界、预测门/oracle 误差、probe/梯度证据和 E002 后判断。R1 未证明池化、梯度冲突或教师 KL 是 Doppler 瓶颈的因果来源。
- **E001 统计复核：** 保留 D1-E001 原 G2 PASS。C 三个 seed 的联合指标方向稳定；D 的绝对改善量约 84.6% 来自 seed 1。B/C/D 多策略区间没有家族错误率调整；低 SNR Pd 不在原 G2 保护门内。因此主张范围限定为该协议结果，不称为普遍蒸馏优势。
- **路线决定：** E002 STOP / REDIRECT 只停止本轮 AWGN Doppler 结构搜索，不覆盖 E001 的 GO → D2。推荐的唯一下一项是准备 D2-A 静止杂波单因素协议和强传统基线/可辨识性验证；尚不训练、不生成新 blind。
- **同步文档：** 更新总纲、路线图、当前状态、假设登记、AGENTS/README、详细计划和历史审查索引；旧负结果、冻结门和既有 blind 产物保持原样。

## 2026-10-25：完成 D2-A-R3 阈值迁移与尺度 nuisance 诊断

- **范围与执行：** 按预注册协议先运行冻结 B0–B3 原始分数，再运行两个固定候选 T1/T2。使用新场景种子、20,480 个 H0 校准场景、32,768 个配对验证 H0/H1 场景和 128 个受控尺度场景；CPU 流式处理，未缓存 IQ。候选组完整复放了 T0 分数。R3 是合成开发诊断，不是 final blind。
- **主要证据：** E001 冻结 B3 阈值在 R3 新 16,384 个主 H0 上 `Pfa_CPI=0.064636`（95% Wilson CI `[0.060972,0.068504]`）。E001 的 `23/256=0.089844` 在新率下验证抽样精确尾概率为 0.07019；分层校准/验证 bootstrap 达到该点估计的比例为 0.0216。有限样本可能有贡献，但 H0 的噪声和杂波尺度明确随潜在目标参考幅度变化，故不能把原始偏差只归结为抽样。
- **候选比较：** T1/T2 均通过 G3 幅度与 `X,aX` 尺度检查及 G4 可辨识 H1 保护；两者均未通过 G2 固定阈值迁移。T1 在部分重叠 C 的 Pd/joint 达 0.982/0.982，T2 为 0.926/0.921，B3 为 0.530/0.530。T2 的局部背景易被目标污染，C 条件 Doppler RMSE 约 23 Hz。没有方法完成全部 G1–G4。
- **实现审计：** 发现原候选后处理的 G3 汇总漏掉预注册的受控尺度子门，且 complex64 乘复数因子会带来量化误差。`f81093e` 将相同场景提升到 complex128 进行尺度控制并纳入完整 G3 门；没有放宽容限或改变实验数据。修正后 T1/T2 受控 map 最大差分别为 `3.20×10⁻¹³` 和 `9.06×10⁻¹⁴`。修正后相关测试 45 项通过。
- **决定：** 阶段决定 **REFINE**。冻结 R2 E1 前置条件未通过，未运行学生训练、E2/E3 蒸馏或 final blind。建议下一步独立提交一份 truth-only 学生 pilot 协议提案，预注册学生自己的 H0 校准/验证、任务与物理一致性门；需独立审查批准后执行。总纲、D2-A-E001 冻结结果与协议未修改。
- **产物：** `experiments/D2-A-R3/` 下的协议、配置、metrics、逐场景 H0/H1 记录、指标表、图表和分析；阶段审查见 `docs/stage_reviews/D2-A-R3_review.md`。更新当前状态、动态路线图和假设登记表。

## 2026-10-25：提出 D2-A-E002 独立 truth-only TaskStudent pilot 协议

- **触发依据：** D2-A-R3 的 T0/T1/T2 均未通过固定阈值 G2，当前没有正式获准教师；但这不检验学生自己的真值监督分数。任务级学生仍是研究总纲的核心方向。
- **完成内容：** 新增 E002 任务对齐、H-LEARN-D2-001、协议与配置草案、协议阶段自审。方案沿用 E001 三通道静止杂波和 D1-E001 `TaskStudent`，设置 50k train pairs、5k validation pairs、15k 独立 H0 calibration、15k H0 verification、5k A/B/C development pairs及 1,024 个 D 边界诊断 pairs；预注册一 seed 101、1,600 updates、有效 batch 64、FP32、RTX 3050 CUDA。
- **虚警设计：** 以学生 presence logit 建立独立全局阈值，目标 Pfa=0.05、容许上限0.06；15,000 个独立验证 H0 使用单侧 exact 95% Clopper–Pearson 上限。样本分析说明不要求置信区间机械包含精确 0.05，也不加一个会使真实 5% 时通过率约减半的点估计硬门。
- **状态与边界：** E002 自审为 **CONDITIONAL GO（协议提案）**，不是实验 GO。未实现 runner、未生成数据、未训练、未蒸馏、未生成 final blind；没有 E002 指标或科学结论。R3 的 REFINE 和所有 E001/R3 历史结论保持不变。
- **下一步：** 将本提案送 ChatGPT 审查；用户明确批准后才实现 preflight 和运行一个 truth-only seed。不得自动启动三 seed、E2/E3 或 final blind。

## 2026-10-25：用户批准并冻结 D2-A-E002 v2 课程学习 + K2 A/B/C pilot

- **路线与授权：** 用户明确批准 v2 有界 A/B/C pilot，替代从未执行的 v1 truth-only 提案；研究总纲 v1.1、D1/D2-A/R3 冻结结果均未修改。R3 的 T1/T2 仍未通过固定阈值 G2；本实验将 K2 作为 IQ-only 非阈值软响应，不能据此授予固定阈值教师资格。
- **协议与设计：** 冻结 A 直接真值全难度混合、B 同样本多重集上的 C0→C4 课程真值、C 同课程加 H1-only K2 响应；三个臂共用初始化、模型、训练样本多重集、1600 updates 和有效 batch64。加入新的独立 split、K2 质量门、学生 Pfa 校准/验证、检测/参数/联合任务门、课程与教师筛选信号及物理一致性诊断。
- **执行状态：** 已完成 v2 protocol/config、总纲映射、架构/损失静态审查和路线/假设状态更新。**本记录时尚未实现 runner、生成 E002 数据、运行测试、K2 审计或训练；没有 pilot 结果。** 实验缓存路径已加入 `.gitignore`。
- **提交：** 本预注册与状态更新将作为独立小提交推送到 `main`；代码、测试和实测结果分开提交，外部 GMTI 用户文件与现有实验缓存不纳入。
- **下一步：** 按 TDD 实现 seed/split/配对数据、IQ-only K2、A/B/C matched sampler、CUDA trainer 和评估器；完成物理回归、边界/标签/梯度/小样本过拟合及 K2 audit，再按门控顺序运行。

## 2026-10-25：D2-A-E002 v2.1 单 seed CUDA pilot 完成与缓存归档

- **执行范围：** 按冻结 v2.1 协议运行 A（直接真值）、B（课程真值）、C（课程 + IQ-only K2），各 1600 updates、有效 batch64、seed 101；在 NVIDIA GeForce RTX 3050 Laptop GPU 上顺序训练，FP32，无 OOM。生成的独立 train/validation、teacher audit、H0 calibration/verification、development 和 exact-overlap boundary split IDs 不重叠。K2 审计通过，G1 micro-overfit loss 从 7.1634 降至 0.02834（100 updates），梯度检查通过。
- **任务证据：** development AUC A/B/C=`0.9846/0.9787/0.9815`，Pd=`0.9158/0.8996/0.9000`。三臂均通过 G4 并优于 E0/AUC=0.6103；A 的主 A/10/10 dB joint success=`0.8489`（单侧下限 `0.8201`）。T1 AUC=`0.9863`、Pd=`0.9206`、joint success=`0.9010`，仍不是获准的固定阈值教师。
- **虚警与方法比较：** 学生总体 H0 verification Pfa A/B/C=`0.04573/0.04953/0.04693`，精确单侧 95% 上限=`0.04864/0.05255/0.04987`；总体子门通过，但 C3/SNR0 分层上限达 `0.1953/0.2045/0.2022`，G3 失败。G5 B−A joint-success 差=`−0.1254`（paired 95% CI `[−0.1386,−0.1122]`）；C−B=`+0.0036`（`[−0.0088,+0.0162]`）；B/C 均未达到 A 的最佳 validation loss，无课程或 K2 pilot signal。
- **物理一致性：** 公共相位决策一致率 A/B/C=`0.950/0.947/0.943`；Doppler 变化 p95=`61.7/71.9/62.4 Hz`；目标频移等变残差 p95 最大=`59.6/73.2/73.4 Hz`，G6 失败。独立通道相位扰乱的 AUC 下降约 `0.176–0.208`，说明模型利用了通道相干，但输出的公共相位与频移变换不稳定。整体幅度 0.5/2.0 诊断未见尺度敏感。
- **决定：** 阶段结论 **REFINE**。保留所有冻结门；不做正式三 seed、知识蒸馏确认或 final blind。下一优先项为预注册一个有界诊断协议，定位 C3 虚警失稳与相位/频移等变失败；未经新协议审查不启动后续训练。
- **复现与审计：** 运行/模型代码 SHA=`1f822470b906c733706c1a10f031e7a627e140a8`；原始数据首次生成耗时 `1195.4 s`，完整缓存复用验证 `0.2 s`，评价 `973.3 s`。G5 数值从保留的 `development_per_scene.csv` 按冻结 base-scene bootstrap seed 和 2000 次重采样重算；没有重新训练或重新生成实验数据。完整指标、CSV、checkpoint、逐 update history 和图见 `experiments/D2-A-E002/`，阶段审查见 `docs/stage_reviews/D2-A-E002_review.md`。
- **缓存清理：** 评价完成后删除 D1-E001/D1-E002 可再生成训练/校准缓存及 D2-A-E002 IQ 缓存，共释放 `30,657,060,864` 字节分配空间；24 份缓存 manifest 已归档。D1-E002 独立 blind cache 和本地 GMTI 源码/验收包未变。项目清理前约 `40.03 GB`，清理后约 `8.73 GiB`；审计见 `docs/maintenance/CACHE_CLEANUP_2026-10-25.md`。
- **验证：** `conda run --no-capture-output -n AISAR python -m pytest -q`：**250 passed**。定向 E002 runner 测试：2 passed。
- **补充架构/损失审查：** validation 中预测/真实 range-cell 错配率 A/B/C=`10.30%/11.14%/10.96%`；用同模型真实 range cell 读取 Doppler 后 RMSE=`40.95/56.03/59.55 Hz`，预测门为 `46.66/58.55/60.03 Hz`。Development 错配率为 `10.04%/11.02%/11.30%`。错门会增加部分误差，但真值门下误差仍高，尚不支持其为主要 Doppler 瓶颈；H-OPT-D2-001 保持 INCONCLUSIVE，冻结损失不改。K2 audit 的 pooled C3 允许 C，但 partial-overlap/SNR0 子组 localization 仅 4.7%。详见 E002 架构/损失审查和阶段分析。

## 2026-10-28：D2-A-R5-A Small/Medium 容量 pilot 完成

- **执行：** R5-A capacity runner 与配置提交 `1678a468d5c150ff734d80ad40cf75407a49651f`。在 RTX 3050 Laptop `cuda:0`、AISAR / PyTorch 2.8.0+cu128 上，Small width32 复用 seed101 R5-A S0 checkpoint；Medium width96 独立初始化。两者共用冻结 E003 train/validation IDs、R5 pair plan、E1 truth-only、FP32、有效 batch64和12,800 updates。Medium microbatch16，无 OOM，训练用时3,951.3秒，CUDA peak allocated 820,737,024 bytes。
- **可学习性：** Medium 的16对 scene、200-update过拟合检查通过，task loss `4.1465→0.00238`，presence/range-cell准确率均1.0；该检查只验证工程学习路径。
- **任务收益：** Medium−Small overall joint-success差`+0.07178`（95% CI `[+0.06201,+0.08204]`），可辨识C2/C3 joint差`+0.13086`（`[+0.11230,+0.15088]`）。C2/C3 range/Doppler RMSE比`0.839/0.713`；primary-gain门通过。
- **保护与判定：** 普通H0 verification Pfa=`0.05017/0.04797`，但C3 H0 Pfa=`0.20410/0.18896`，两模型均高于0.10限制；相对C3 Pfa差值区间虽未显示Medium恶化，绝对保护门失败。容量阶段判 **REFINE**，H-CAP-002为有限支持；不运行Large、KD或final blind。数据是E003既用开发材料，非blind，单seed不估计seed方差。
- **交付：** `experiments/D2-A-R5/R5-A/capacity/` 含config、preflight、G1、training/metrics、per-scene输出、图和analysis；`docs/stage_reviews/D2-A-R5A-capacity_review.md` 提供Codex阶段自审。当前总纲未修改。下一优先阶段为R5-B一个轻量原始IQ时频注意力候选的架构调查和有界pilot设计。

## 2026-10-28：D2-A-R5-B TFAS 单seed CUDA pilot 完成

- **协议与运行：** 按 R5-B v1.0，seed101、E1物理真值监督、12,800 updates、有效batch64、FP32、固定训练集8遍，在 RTX 3050 Laptop `cuda:0` 完成；模型79,638参数，无 CPU 回退或OOM。代码/runner SHA=`55e7c7810e6cbb0277f79b1b6b4c401052b559dc`。模型和runner/训练测试共26项通过；compileall与配置检查通过。
- **训练与G2：** 16-pair G1 loss `5.57683→0.000867`，下降99.984%。development AUC=`0.96139`（95% CI `[0.95760,0.96512]`），range RMSE=`4.595 cells`、Doppler RMSE=`82.00 Hz`，优于训练真值常值基线，G2通过。共同验证最低task loss checkpoint为update12400，`1.71301`；末段已近平台但仅一个seed。
- **G3失败：** TFAS总体Pd/joint=`0.8020/0.5054`；C2/C3 joint相对Medium差`−0.60449`（95% paired-scene CI `[-0.62598,-0.58350]`）；range/Doppler RMSE比`2.385/4.599`。C3 H0 Pfa=`0.15186`（单侧exact95%上限`0.16138`），不满足0.10绝对门。虽然Pfa低于Small/Medium基线，但任务退化显著且三者均未过绝对门。
- **物理诊断及边界：** 公共相位32旋转与频移诊断复用已见development/verification IDs；phase下H1判决一致率中位数0.9258，Doppler变化p95最高122.18 Hz；frequency shift未呈现稳定等变。仅为描述性诊断。训练、校准、验证与开发数据来自已用E003/R5-A ID；单seed、非blind，不估计seed方差。
- **决定：** G0/G1/G2通过、G3失败。停止本TFAS候选，不进行额外seed、KD、Large、调参或final blind；不外推否定所有非CNN/attention，也不声称CNN或任何教师已通过全门。H-ARCH-003对当前TFAS为NOT_SUPPORTED；H-LEARN-002保持INCONCLUSIVE。阶段建议 **REFINE**，下一唯一任务为独立ChatGPT阶段审查；审查前不启动R5-C/D或新架构。
- **交付与复核：** R5-B protocol/config、训练history、模型checkpoint、逐场景输出、metrics、物理诊断、曲线和 `docs/stage_reviews/D2-A-R5B_review.md` 已归档。可重建IQ缓存（manifest 90 files，14,232,309,192 bytes）未纳入Git；项目目录当前约15 GiB，低于20 GiB最终上限。ChatGPT审查请求将在结果提交后记录准确结果SHA。


## 2026-11-26：完成 D2-A-R7-S 证据综合与模型能力总表

- **主表和可比子表：** 保留28,058行跨阶段统一性能矩阵，审计到76列；另生成R7-D 485行L0/L1同场景学生/传统能力表、47行训练/checkpoint身份表、9张指标CSV和8幅图。主矩阵包含教师诊断与历史数据集记录；R7-D子表用于严格共同条件比较。
- **来源审计：** 独立审计重复全行/身份组均0，27,661个JSON、328个CSV、69个Markdown来源指针均可解析，47/47 checkpoint哈希匹配，最终finding=0。构建时修正了统一矩阵路径映射与历史参数量字段，未修改原始metrics。
- **能力结论：** 无杂波L0/L1中受测学生随SNR和任务表现不同；J4在部分中低SNR受测学生检测/Joint点值较强但为固定DPCA/FFT混合模型，且Doppler和困难条件保护失败；传统FFT/profile-ML在中高SNR参数精估计明显更强。全H1与命中子集估计误差分别保留。
- **虚警/教师：** 全矩阵没有数值型Pfa_cell记录；不能把历史Pfa_CPI换算为cell级。R3显示幅度尺度nuisance对绝对分数有影响，T1/T2未通过固定阈值G2。B3只通过合成几何下物理组件诊断；K3/K2-local在困难重叠条件知识定位很弱，R5-C/R6-G均无教师相对truth-only的预设收益。7kg仍未资格。
- **路线与交付：** R7-S阶段结论REFINE；未训练、未蒸馏、未生成final blind；总纲v1.4保持不变。唯一下一项优先建议为单独预注册L1 dense CUT分数、物理CUT边界和独立H0校准/验证预算，再重审G5。完整报告[`D2-A-R7-S_review.md`](stage_reviews/D2-A-R7-S_review.md)直接链接了用户要求的跨阶段总表和共同条件能力表。


## 2026-11-28：完成 D2-A-R7-U/V U4 CUDA truth-only pilot

- **正式运行：** AISAR RTX 3050 Laptop `cuda:0`、FP32 AdamW、有效batch64、microbatch32，无OOM回退；RawDense/FFTDense顺序完成各12,800 updates、409,600 paired-scene exposures、8遍51,200对注册训练场景。实际停止lr均为`0.000505030374`。
- **冻结延长决定：** 更新9,200–10,800与11,200–12,800验证损失中位数的相对变化分别为−3.054%和−0.477%，均未达到严格>1%触发门；不延长，best validation checkpoint均为update9,600。训练末validation均高于best，结果限于该单seed truth-only validation，不作检测、泛化或容量结论。
- **资源与归档：** 训练时间2,470.36/3,031.11秒；validation记录到的peak CUDA allocated为578,937,856/457,054,208 bytes。initial/best/last-recoverable checkpoint、全validation history、summary、extension decision和SHA-256 manifest保留，IQ未落盘。详细见[`U4/analysis.md`](../experiments/D2-A-R7-UV/U4/analysis.md)。
- **影响与下一步：** U4门完成，H-U1/H-U2仍PROPOSED；U5必须仅用H0-CAL拟合阈值，再在独立H0-VER/H1-DEV测量，best checkpoint按已冻结validation规则使用，不回调。


## 2026-11-28：冻结 D2-A-R7-U/V U5 操作协议与评价runner

- **目标与决策影响：** 在同一独立L1数据上比较B0 FFT Dense、B1 FFT+CA-CFAR、U-RawDense和U-FFTDense；U5结果直接进入预注册U6能力表和V0唯一分支选择。
- **冻结细则：** U4完成且未读取U5分数时，冻结全局cell-Pfa 1e-2/1e-3及CPI-Pfa 0.01阈值、strict exceedance/local-peak/最高候选输出、R7-T连续估计器、统计种子、分层exact/cluster CI、全六组配对bootstrap和代表图scene选择。详见[`U5/protocol_amendment_v1.6.md`](../experiments/D2-A-R7-UV/U5/protocol_amendment_v1.6.md)。
- **实现状态：** streaming runner已提交前的CLI加载、语法和config解析检查通过，使用U4 best update9600 checkpoints并核hash；执行前将对注册Train批次校验向量化B0/B1与R7-T score/candidate parity。正式CAL/VER/H1-DEV尚未开始，H-U1/H-U2仍PROPOSED。

## 2026-11-28：修正 U5 正式运行前的入口问题

- **触发与范围：** 第一次U5命令在CUDA名称guard立即停止；定位到runner文件有重复拼接的早期main入口，实际执行了尚未包含H1阶段的部分副本。未运行R7-T parity gate，未生成或查看H0-CAL、H0-VER、H1-DEV分数或阈值。
- **修复：** 删除重复入口，保留完整的单一U5 runner入口，CUDA guard直接匹配冻结U4设备名。修复后AISAR Python CLI import/help与语法解析通过；正式CAL仍未开始。

## 2026-11-28：处理 U5 确定性 CUDA 启动设置

- **触发与定位：** U5 已通过 RTX 3050 Laptop 设备检查及注册 Train 批次 R7-T B0/B1 parity；首个 H0-CAL batch 在 U-RawDense 的 cuBLAS 矩阵乘法处因 PyTorch deterministic mode 缺少进程启动前的`CUBLAS_WORKSPACE_CONFIG`而停止。
- **数据边界：** 异常发生在`score_all_methods`返回前，尚未将任何CAL batch分数写入memmap；阈值和VER/H1结果均未生成。重启CAL会删除并重建临时scratch，不复用中断状态。
- **处理：** 下一次启动设置`CUBLAS_WORKSPACE_CONFIG=:4096:8`，满足CUDA确定性运行要求；冻结的protocol、阈值定义、模型、数据划分和指标不变。


## 2026-11-28：完成 D2-A-R7-U/V U5 独立评价

- **运行与数据：** 修复启动环境后，AISAR RTX 3050 Laptop `cuda:0`、FP32、确定性算法完成H0-CAL 98,304 CPI、H0-VER 98,304 CPI、H1-DEV 6,144 CPI。R7-T B0/B1批量实现与单CPI实现parity通过，score map差异为0、local-peak mask mismatch为0。
- **预注册主端点：** 在全局pooled CPI-Pfa 0.01工作点，U-FFTDense−B1在−10 dB正确关联Pd差`+0.11377`（paired 95% CI `[+0.09862,+0.12891]`）；U-RawDense−B0为`−0.15283`（`[−0.16993,−0.13671]`）。U-FFTDense相对B1的全H1 Range/Doppler RMSE比为`0.791/0.835`，95%区间上界`0.864/0.901`；0和10 dB的Joint差为`+0.01172/+0.00928`，均满足冻结的非劣门。
- **虚警限定：** U-FFTDense pooled H0 CPI-Pfa=`0.009552`，保守exact 95% CI `[0.008657,0.010579]`覆盖0.01；但固定全局阈值下−10 dB分层Pfa=`0.02609`（exact CI `[0.02439,0.02788]`），B1对应`0.008667`。报告区分pooled资格与低SNR条件虚警，不声称分层同Pfa；cell/CPI和候选统计已完整归档。
- **影响与下一步：** U-FFTDense满足冻结pooled H0资格及U6主收益、参数和Joint门；分层虚警偏移在U6/V-A中作为解释边界和复杂场景迁移问题继续测量。完整指标见[`U5/h0_verification.json`](../experiments/D2-A-R7-UV/U5/h0_verification.json)、[`U5/h1_development_metrics.json`](../experiments/D2-A-R7-UV/U5/h1_development_metrics.json)。


## 2026-11-28：D2-A-R7-U U6完成，V0选择V-A

R7-U能力分析由 scripts/build_d2a_r7uv_u6.py 从U5冻结输出生成六张表、十张图和 experiments/D2-A-R7-UV/U6/RESEARCH_REVIEW.md。pooled CPI-Pfa 0.01、−10dB下，U-FFTDense−B1正确关联Pd差+0.11377（paired 95% CI [+0.09862,+0.12891]），pooled exact H0区间[0.008657,0.010579]覆盖nominal；all-H1 Range/Doppler RMSE ratio上界为0.86393/0.90118，其他SNR Joint门通过。U-RawDense−B0没有收益。U-FFTDense的−10dB条件H0 CPI-Pfa=0.02609仍为主要稳健性限制，不能将pooled qualification表述为分层equal-Pfa。按冻结decision tree，V0唯一选择V-A，验证静止杂波迁移及DPCA/FFT前端学习读出增量；DPCA须在V中独立校准/验证检测门限。下一步冻结V1和全新V seed/scene身份后再生成数据。

## 2026-11-28：冻结 D2-A-R7-U/V V1.0 身份、实现与 V-A 协议

- **科研目标：** 按U6/V0已选唯一V-A路线，检验U-FFTDense在静止杂波L2/L3上的迁移，并以同架构、同初始化、同配对数据与训练预算比较FFT功率和DPCA功率特征读出。研究总纲和历史U协议保持不变。
- **身份证据：** frozen base commit `6f85e17b7f8a4e8472bfc0d84aac534d14f8c8b4`下扫描740个tracked文本文件（519,906,008 bytes）、95,049个seed和1,821,568个scene ID。V2/V3清单扩展为251,272个planned scene ID、7,853个batch seeds；历史与split间seed/ID冲突均为0。身份builder没有调用生成器，V阶段无IQ/score/checkpoint。
- **实现冻结：** V1 protocol/config与运行源码及直接依赖SHA记录在实现manifest。配对训练固定两种37,345参数readout、每模型12,800次FP32 AdamW更新、有效batch64；阈值/CAL/VER/H1数据身份和V3主门、参数/Joint护栏已固定。详细范围及工程证据见[`V1/implementation_report.md`](../experiments/D2-A-R7-UV/V1/implementation_report.md)。
- **工程核查与入口门：** Python compile、AISAR入口导入、source physics/hash一致性、readout参数/形状/初始化、synthetic H0 summary、paired H1 bootstrap及V3迁移门分支检查通过。AISAR RTX 3050 Laptop `cuda:0` no-data preflight实际GPU forward通过，输出`[2,130,32]`且matched initialization parity成立；CUBLAS确定性环境正确，generator未调用。首次bookkeeping failure及修复被分别保留。以上实现检查不是科研性能结果。下一步才允许V2特征cache与训练。
- **停止/解释：** V1只冻结方法和身份，不支持L2/L3检测/虚警/参数或KD结论。数据重放、配对、B0/B1和B3 parity、checkpoint SHA、样本量或CUDA任一失败则停止正式评分并保留故障记录；V3主门失败时按协议停止当前V-A，不放宽阈值或扩模型/预算。


## 2026-11-28：D2-A-R7-U/V V2训练cache准备与技术修正；CUDA重试进行中

- **数据与工程：** 按V1冻结身份生成51,200对训练场景和5,000对验证场景，缓存V-FFT/V-DPCA的H0/H1 float32特征，共3,740,898,336 bytes；未保存复数IQ。56,200对场景完整检查身份、SNR、目标速度和H0/H1配对，首批train/validation通过B0/B3前端parity。
- **失败与原因：** 首次正式V2训练在首个loss计算阶段失败，错误为`target range index is outside the dense map`；没有执行反向传播或optimizer update，也未生成checkpoint。根因是cache runner把`target_cut_indices`的`(range, Doppler)`返回值反向赋值。原始run和traceback保存在[`V2/failed_attempt_01/`](../experiments/D2-A-R7-UV/V2/failed_attempt_01/)。
- **修正与状态：** 按U3/U4已验证顺序修正runner，并在首个更新前验证两个split的索引维度。已有cache仅交换range/Doppler标签数组，原数组与前后SHA记录保留；没有重新调用生成器，cache大小、样本、特征、split和V1训练protocol不变。V1 implementation manifest及amendment已记录源码指纹修订并提交`1c29df5`。AISAR RTX 3050 Laptop `cuda:0`上的匹配训练重试已完成：V-FFT与V-DPCA各12,800次FP32 AdamW更新、有效batch64，各有32条验证记录；最佳验证checkpoint分别为update 11,200（loss 0.120551）和update 8,000（loss 0.181758）。单模型耗时约2,759秒，峰值allocated/reserved均为392,755,200/448,790,528 bytes；两份checkpoint和history核验通过后移除了3,740,898,336-byte task-owned cache。独立V2 H0-CAL/H0-VER各36,864 CPI、H1-DEV 4,608 CPI均完成，H0 parity gate通过、IQ未落盘。L3重校准CPI-Pfa 0.01工作点的所有H0 exact mixture 95%区间覆盖0.01。V-DPCA相对B3在−10/0/+10dB正确关联Pd差为+0.071/+0.568/+0.934（paired CI均高于0），但−10dB Joint差+0.0007、all-H1 Doppler RMSE为266.3Hz；相对V-FFT亦有pilot检测增益。U-FFTDense相对B1的−10dB Pd差仅+0.0013（95% CI [0,+0.0033]），range RMSE ratio上限1.1215。V2作为pilot不改变冻结规则；按原计划进入新身份V3独立gate。完整结果见[`V2/analysis.md`](../experiments/D2-A-R7-UV/V2/analysis.md)。


## 2026-11-29：V3 H0-CAL attempt 01 遇到 tmpfs memmap SIGBUS；按原门重放

- **冻结入口与失败阶段：** V3仍使用V1.0独立身份（H0-CAL/H0-VER各49,152 CPI，H1-DEV 18,432 CPI）。首轮在H0-CAL exact-score memmap写入期间退出135（SIGBUS）；最后记录1,300/1,536 batches、41,600/49,152 CPI。未生成thresholds.json，H0-VER和H1-DEV没有开始，未读取任何V3性能结果。
- **失败保全与诊断：** 原始run manifest、identity/checkpoint引用、六个partial NPY头与逻辑/allocated大小记录于[`V3/failed_attempt_01/`](../experiments/D2-A-R7-UV/V3/failed_attempt_01/)。`/tmp`是启用usrquota的8,034,988,032-byte tmpfs；故障后全局仍有1,607,000,064 bytes可用，紧随其后的sandbox创建`/tmp/.git`失败并报`Quota exceeded`。这与file-backed memmap在per-user tmpfs quota/resource exhaustion下收到SIGBUS一致；quota CLI和kernel fault record不可用，因此不声称具体hard limit已直接测得。仅在确认owner为本任务后，归档元数据并移除不可续用的partial score scratch；没有IQ落盘。
- **技术修订与重放：** [`V3/implementation_amendment_01.json`](../experiments/D2-A-R7-UV/V3/implementation_amendment_01.json)记录runner修订前后SHA。新增可选`--score-scratch-root`，默认仍为`/tmp`；V3改用ext4工作区内的`V3/runtime_scratch`，容量检查针对所选文件系统，run manifest绑定amendment SHA。Focused CLI检查在变更前因未知参数而失败，变更后显式路径与默认路径均通过。第一次重启调用随后在数据生成和CUDA预检前被V1 frozen-file hash guard拦截；该无数据preflight失败已单独记录，runner现仅在V3 amendment ID、V1基线源码/manifest SHA及amended源码SHA完全匹配时接受这一条runner差异，其他文件仍严格校验。重放从H0-CAL batch 1开始，使用同一identity、checkpoint、阈值算法、CAL/VER/H1分割和原迁移/保护门；不复用partial scores，不重训、不调阈值或改模型。V3仍未形成科研性能结果，完成后按原门判断。


## 2026-11-30：完成 D2-A-R7-W W0–W5 证据闭环

- **范围：** 只审查R7-U/V冻结结果与历史教师/KD材料，执行CPU逐场景事件重算和报告整理；没有新训练、IQ生成、模型推理、GPU、阈值修改或final blind。总纲v1.4保持不变。
- **评价语义：** correct-associated采用所选原生离散峰，Joint采用阈值检测和R7-T连续估计门，两者非嵌套。U-RawDense在−10dB N=2,048时事件四象限为皆有35、仅关联0、仅Joint197、皆无1,816，解释了1.71%对11.33%的表面反序。
- **实验结果：** U-FFTDense L1低SNR正确关联增益+0.11377（95%CI[+0.09862,+0.12891]）满足冻结主门，但条件CPI-Pfa=0.02609；V3 UFFT→L3主差+0.000326（[0,+0.000814]）未达+0.02，Range ratio上界1.10866失败。V-DPCA L3关联提高但−10dB Joint约0.00016，partial-overlap关联Pd为0。`Pfa_cell=1e-6`仍NOT_VERIFIED。
- **教师与KD：** D1-E001保留为窄范围final-blind正例；当前D2-A静止杂波没有候选完成H0、困难任务/参数、知识质量和匹配学生迁移的完整资格链。R5-C/R6-G当前K3/K2-local分支停止，T001前置门失败后软图未评估，U/V为truth-only。
- **动态判断：** 内部裁决REFINE，方向D作为当前证据叙事优先；B保留为条件机制问题，C暂停为实验主线，具体已失败候选按冻结结果停止。科研新颖性和后续方向待独立审查；本结论不授权训练或新算法。完整报告见[W综合研究报告](stage_reviews/D2-A-R7-W_COMPREHENSIVE_REVIEW.md)，机器证据见`experiments/D2-A-R7-W/`。
