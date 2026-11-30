# 当前研究状态

## 独立Phase A–B研究包（2026-11-30）

用户授权的独立研究包已完成Phase A证据综合和Phase B E001基础验证，工作位于分离的`codex/research-pivot-phase-ab` worktree；其B4唯一裁决为 **REFINE**。首选UCI液压设备数据未能获取，公开数据结果为**NOT_RUN**；当前数值全部来自已知规则的非雷达合成数据，不构成真实设备、GMTI或部署证据。v1.5仅为未批准提案，正式v1.4未修改，Phase C–G未获本包授权执行。综合报告见[Phase A–B报告](research/pivot_phase_ab/REPORT.md)，内部阶段记录见[工程](stage_reviews/RESEARCH_PIVOT_PHASE_AB_engineering_report.md)、[科学](stage_reviews/RESEARCH_PIVOT_PHASE_AB_science_report.md)和[方向](stage_reviews/RESEARCH_PIVOT_PHASE_AB_direction_report.md)。此记录不替代下方D2-A-R7-W主线状态。

**更新日期：** 2026-11-30
**工作分支：** codex/d2-a-r7-w
**当前执行任务：** 用户授权的 D2-A-R7-W（W0–W5）已完成，内部裁决 **REFINE**。W核实正确关联与连续估计Joint不互相包含；U-FFTDense的L1 pooled主门通过但条件虚警偏移，V3 UFFT→L3冻结迁移门失败，V-DPCA仅有场景依赖的关联收益；当前D2-A静止杂波域没有候选教师完成独立虚警、困难任务/连续参数、知识质量和匹配迁移的完整资格链。研究方向建议优先整理能力边界、评价语义与适用性；方向B保留为有边界机制假设，方向C暂停为实验主线，已失败具体候选停止。研究总纲v1.4保持不变。综合报告见[W阶段报告](stage_reviews/D2-A-R7-W_COMPREHENSIVE_REVIEW.md)，W0–W4证据见`experiments/D2-A-R7-W/`。唯一ChatGPT审查请求将在结果包本地提交后绑定该SHA单独提交；无推送授权。
**训练与资源边界：** U 两臂在 AISAR RTX 3050 Laptop `cuda:0` 各完成 12,800 updates；V 两臂各完成 12,800 匹配更新，V3 独立评价完成 H0-CAL/H0-VER/H1-DEV，峰值 CUDA allocated/reserved 为 75,174,912/100,663,296 bytes。U/V 详细训练、split 和 stage-specific runtime 见各自 `training_summary.json`、`runtime.json` 与 V4 表 D。没有新增训练、KD、final blind、真实回波或 `Pfa_cell=1e-6` 资格实验。

**R6-I阶段结果：** R6-I单斜率可观测尺度校正未通过P7准入：C3 pooled Pfa只下降`0.00905`（未达到0.01门），overall Pd差`−0.01921`（95% CI `[-0.02230,-0.01611]`，未通过非劣门），C3六格familywise虚警仍失败。校正使C3 pooled Pfa从`0.09985`降至`0.09080`，但SNR=10 dB三格Pfa升至`0.1742–0.1836`；因此总体改善掩盖逐格失稳。重算的13个指标组与保存值完全一致。详见[R6-I分析](../experiments/D2-A-R6/R6-I/analysis.md)与[阶段报告](stage_reviews/D2-A-R6I_review.md)。
**R6-H背景结果：** 三臂均在seed808下完成25,600次FP32 CUDA更新及独立开发评价。CNN-SSM相对CE-TCN的C2+C3 joint差为`+0.03016`（97.5%配对CI `[+0.02214,+0.03798]`），通过主端点，但Range RMSE比为`1.070`（区间上界`1.165`），未过1.05保护；三臂均未通过C3六格familywise Pfa门，CNN-SSM在最难C3 partial-overlap/SNR0格Pfa点值为`0.1048`。详见[R6-H分析](../experiments/D2-A-R6/R6-H/analysis.md)和[阶段报告](stage_reviews/D2-A-R6H_review.md)。
**阶段判断：** R6-H为 **REFINE**。复数SSM未过预注册joint点增益门；CNN-SSM主端点收益伴随range保护与C3虚警失败，未成为合格低虚警候选。当前候选组不进入P7多种子确认训练；该结论限于受测实现和seed808，不外推到全部SSM/混合架构。final blind未生成，研究总纲v1.3与历史冻结结果不变。
**恢复记录（2026-11-06）：** 主机于17:37正常重启，系统日志未显示训练OOM证据。R6-G T1 history曾到11,600，但最后可恢复checkpoint为11,200，包含模型、优化器及随机数状态；约17:59从该checkpoint恢复原`train-all`流程，已完成的T0会被跳过。该恢复过程没有改变训练配置。
**恢复记录（2026-11-09）：** T1完成后，原`train-all`在创建T3训练checkpoint前退出：并行的checkpoint捕获进程已按注册规则在T3目录写入update-0验证快照，训练入口将这个目录内容判定为没有可恢复checkpoint的残留文件。已核实该快照owner与T3一致，模型张量逐项等于共享初始权重。为保持冻结代码、协议与配置不变，临时将快照移出运行目录，按原入口续跑T3；T3写出初始checkpoint后重新启动捕获进程。训练预算、seed、数据、损失和优化设置均未改变。临时快照将在注册曲线采集完成后再与新快照核对并清理。
**R6-G训练与评价：** 三臂均在RTX 3050 Laptop `cuda:0`完成冻结的51,200 updates，FP32、有效batch64、microbatch4，无OOM。最佳验证checkpoint分别为43,200、43,200、46,400；训练曲线未证明51,200步之外的收敛极限。独立评价的H0 calibration/verification各120,000、H1 development 6,144，指标记录与配对预测已完成。owner-scoped清理移除14,641,188,309 bytes（13.636 GiB）的R6-G训练IQ与辅助响应缓存；整个项目目录现约1.3 GB（1.26 GiB），低于20 GiB。训练记录、checkpoint、scene manifest、预测、指标和分析保留；未触碰用户未跟踪源码包或其他阶段数据。
**R6-H训练与评价：** G0/G1均通过。三臂使用51,200对训练场景、5,000对验证场景、有效batch64、microbatch4，每臂25,600 updates；各presence暴露819,200次、训练集平均重访16次。训练在AISAR环境RTX 3050 Laptop `cuda:0`顺序完成；训练耗时15.93/9.25/17.46小时。独立H0校准/验证各120,000、H1开发6,144。owner清理删除可重建缓存11,233,318,401 bytes（约10.46 GiB）；工作区实测约1,359,208,153 bytes（1.27 GiB）。训练记录、曲线、checkpoint、scene manifest、指标与分析保留，清理明细见[`cleanup.json`](../experiments/D2-A-R6/R6-H/cleanup.json)。
**R6-I执行记录：** 固定seed808检查点和四个独立split按AISAR RTX 3050 Laptop `cuda:0` FP32推理；60,000 H0拟合、60,000 H0阈值校准、120,000 H0验证、6,144 H1开发，未训练、未生成final blind。预测文件完整，恢复指标时未重生成数据。汇总字段与分析字段问题已修复，12项定向测试通过；从缓存复算与保存的13组指标逐项完全一致。恢复细节见[`runtime_recovery.json`](../experiments/D2-A-R6/R6-I/runtime_recovery.json)。
**当前与下一步：** D2-A-R7-W的pre-KD教师资格审查已完成，当前D2-A静止杂波域无候选完成完整教师资格链。内部建议优先以方向D组织已有证据并提交一次独立审查；后续新实验、训练、KD、final blind、真实回波或系统测试均须另行明确授权与冻结协议。`Pfa_cell=1e-6`及完整系统成本仍未验证。

**R5-D 预备：** 已准备 teacher/student 分层错误矩阵与 Doppler 响应评价及组件干预输入构造器；这些仍是诊断工具，没有开展同场景匹配模型机制比较。R5-C教学结果不构成开展教师可靠性/时机搜索的依据。

## 当前结论

RadarDistill的长期目标仍是研究物理模型与渐进式知识迁移怎样支持可靠GMTI检测和参数估计，并在质量满足后评价完整链效率。D2-A-R7-W形成了事件语义、U/V实际表现、教师资格和KD证据闭环。内部裁决为 **REFINE**：保留总纲v1.4，收缩当前具体分支；方向D是当前证据叙事建议，但其科研新颖性仍需独立审查。D1-E001保留为窄范围历史蒸馏正例，不构成当前静止杂波教师资格；`Pfa_cell=1e-6`、真实回波和完整系统成本未验证。

### D2-A-R6-H 复数 SSM 与 CNN-SSM 架构筛选

seed808三臂均完成25,600步训练和独立开发评价。SSM−CE-TCN的C2+C3 joint差为`+0.01931`（97.5% CI `[+0.01085,+0.02778]`），未达到+0.02点增益；CNN-SSM−CE-TCN为`+0.03016`（`[+0.02214,+0.03798]`），主端点通过，但range RMSE保护失败。三臂C3六格familywise Pfa门均未通过；CNN-SSM最难C3格的H0 Pfa点值0.1048。16个公共相位旋转测试显示近似不变性，`±130 Hz`全场景频移未显示频率等变性。最佳验证值均出现在25,600步末端，尚未观察到明确平台。结论REFINE，不晋级当前候选组到P7多种子确认；未做蒸馏或final blind。详见[R6-H分析](../experiments/D2-A-R6/R6-H/analysis.md)和[阶段报告](stage_reviews/D2-A-R6H_review.md)。

### D2-A-R6-D 联合检测与参数估计 pilot

seed505 四臂均使用 25,600 updates、有效 batch64、FP32 `cuda:0` 和相同训练/验证场景；H0 calibration/verification 各120,000，H1 development6,144。J2-J−J1-J C2+C3 joint-success差为`+0.04470`（95% CI `[+0.03602,+0.05360]`），Pd与range保护通过，但 Doppler RMSE ratio为`1.3066`（`[1.2015,1.4148]`）；J2的 C3 pooled Pfa上界0.09778，但六格familywise门失败。J2因此保留为range/joint收益与Doppler退化并存的开发候选，不晋级正式多seed/blind。J1-J作为下一轮联合baseline。训练曲线表明J1-D/J2-J在12,800后还改善，J1-P/J1-J在14,400步达到最佳；未来预算须按模型相关趋势预注册并对照匹配。无KD、无物理相位干预、无final blind。

### D2-A-R6-A 同场景基线

全局0.05阈值下，Medium在development上的AUC/Pd/joint success/Doppler RMSE为0.9830/0.9334/0.8306/24.68 Hz；全局Pfa单侧exact95%上界0.04996，但C3条件Pfa为0.072–0.109。condition 10（C3 partial-overlap、SNR0、CNR20）Medium AUC=0.5956、Pd=0.2207、joint=0.0391。R6-B选支只读R6-A H0 calibration与H1 development，未读H0 verification；困难格AUC的bootstrap上界0.63295低于预注册0.70，故执行R分支hard-negative训练对照。R6-A共30,144个场景、211,008条方法记录，无训练或final blind。完整条件指标和离线oracle限制见 [R6-A分析](../experiments/D2-A-R6/R6-A/analysis.md)。

### D2-A-R6-B hard-negative 匹配训练

seed303两臂均训练12,800次，Medium训练参数82,887、FP32、有效batch64（microbatch32）、CUDA顺序执行。训练history按400步检查点记录，不逐更新写盘；每臂耗时3,176.7/3,278.4秒，峰值allocated约1.645 GB。两臂都选择update12,000验证checkpoint。Truth-only/HardNegative全局Pfa单侧exact95%上界为0.05123/0.05108，C3 pooled上界为0.10192/0.10180，困难格上界为0.10895/0.10722；0.05全局目标及C3保护均未通过。0.01目标全局也未通过；0.001只满足全局门，C3与困难格仍未满足。

在全局0.05工作点，HardNegative−TruthOnly的全局Pd差为−0.00146（paired 95% CI `[-0.00358,+0.00065]`），joint差−0.00212（`[-0.00651,+0.00195]`）；C3 joint差−0.00260（`[-0.01107,+0.00553]`），困难格joint差−0.00391（`[-0.01563,+0.00586]`）。区间跨零表示收益未证实，也不等价于两法相同。HardNegative全H1 range/Doppler RMSE为2.678 cells/23.323 Hz，Truth-only为2.707 cells/23.448 Hz；差异很小，未改变联合检测评价。此单seed pilot不支持hard-negative分支多seed晋级。

R6-B当前预算下的validation task loss在update12,000最低（0.22854/0.23116），12,800为0.22989/0.23230；不证明训练已收敛，但没有显示最后阶段仍持续下降。R5-A曾观察到1,600至12,800步的验证指标持续改善，提示训练预算是重要因素，但不能据此推断当前R6-B也必然从延长中获益。任何新的延长预算或batch128研究须在新协议中对全部matched组统一训练暴露、有效batch与checkpoint规则。本轮batch64、12,800步不追改。训练和评价缓存已清理；项目当前清理后大小约14.24 GiB，审计见 `cleanup.json`。无final blind。

### D2-A-R5-C 教师软知识质量审计

在三通道、PRF=1300 Hz、N=130、32距离单元静止杂波仿真中，使用独立新种子生成4,352个配对场景；K1原生全RD、K3固定4×全RD和K2-local均通过 G4。可辨识 C2+C3 上，K1/K3/K2-local 的 top-cell localization 为0.781/0.812/0.812；K3−K1为`+0.03125`（95% CI `[+0.02474,+0.03776]`），超过预注册的`+0.02`门。K2-local质量值采用教师选定距离门内的局部归一化，不可与全图归一化 K1/K3 直接比较，并继承K3全图峰位置。

C3 partial-overlap / 0 dB 是显著薄弱组：三种候选定位率仅0.021/0.041/0.041；K1/K3置信分数AUC为0.404/0.326，K2-local为0.783但未经校准。G4通过只允许提出有保护门的学生教学内容 pilot；不证明检测阈值有效、学生会吸收软响应或教师优于匹配真值辅助。审计环境和资源、完整分层指标及边界见 [R5-C阶段审查](stage_reviews/D2-A-R5C_review.md)。

### D2-A-R5-C Teaching Content Pilot

独立审查以结果提交 `7563c822e70afe761897ddd5e91bb64207720f89` 为基准返回 **REFINE**，有条件支持一次 T0–T3 pilot。按冻结 v1.0 协议，四臂使用 seed303、同一 Medium width96 学生、truth主损失、有效batch64和12,800 updates；数据为51,200训练对、5,000验证对及独立 H0/H1评价集。T1/T2的主对比均为负值；T3 truth-assisted控制 C2+C3 joint 差为+0.0156（描述性、低于+0.02门），不能归因于教师。K3在新的 C3 partial-overlap/SNR0/CNR20 组仅24/512正确定位。完整指标和边界见 [阶段审查](stage_reviews/D2-A-R5C-teaching_pilot_review.md)。

### D2-A-R5-A 阶段结果

在同一 R5 长程学习率计划内，seed101 的验证任务指标从 update1600 到 12,800 持续改善：S0 task loss `0.519→0.321`、range RMSE `2.844→2.203 cells`、Doppler RMSE `35.49→24.16 Hz`；S2 分别为 `1.023→0.694`、`3.750→2.907 cells`、`72.51→52.13 Hz`。两臂均触发预注册连续延长条件；S0/S2最佳checkpoint分别来自 update12,400/12,000。该证据支持训练预算影响，但不证明达到收敛或跨 seed 泛化。

复用 E003 development 的 Pd 为 S0/S2 `0.9619/0.9336`，AUC `0.99374/0.98999`，全 H1 range RMSE `2.239/2.824 cells`，Doppler RMSE `25.23/54.25 Hz`，joint success `0.8389/0.6055`。S2−S0 joint差为 `−0.2334`（95% paired scene bootstrap CI `[-0.2488,-0.2188]`），C2/C3 joint差 `−0.3945`（`[-0.4189,-0.3696]`）。S0/S2普通 H0 verification Pfa 为 `0.05017/0.04834`，但 C3 H0 Pfa 为 `0.20410/0.18384`，均超过0.10门。S2公共相位旋转下基本不变，但该性质没有转化为任务收益；频移干预也暴露估计不稳定。所有校准、verification、development 与物理诊断均为 E003 已使用材料，不是盲测。

固定相干 S2 候选按 R5-A任务保护与C2/C3收益筛选停止；不外推否定所有物理结构。H-CAP-001限定支持；H-CAP-002在width-only试验中显示有限的C2/C3容量收益，但因C3绝对Pfa保护失败而未通过G3。R5-A训练计时文件只保留了扩展段用时，未保存前6,400 updates墙钟时间；此限制已写入分析，后续训练记录器已修正累计计时。完整门控、统计区间和物理干预见 [R5-A分析](../experiments/D2-A-R5/R5-A/analysis.md)。

### D2-A-R5-A Small/Medium 容量结果

在 seed101、相同 E003 train/validation IDs、pair plan、E1 truth-only、有效 batch64、FP32和12,800 updates下，Medium width=96（82,887参数）相对复用的Small width=32（13,383参数）取得 C2/C3 joint-success `+0.13086`（95% paired-scene bootstrap CI `[+0.11230,+0.15088]`），C2/C3 range/Doppler RMSE比为 `0.839/0.713`。G1和primary gain筛选通过。常规H0 verification Pfa为`0.05017/0.04797`，但C3 H0 Pfa为`0.20410/0.18896`；两者的单侧 exact 95%上限均远高于冻结0.10限制。因此 G3 任务保护未通过，Medium不得晋级，Large不运行。结果限于一个训练seed与已使用开发材料，不是blind或跨seed确认。详细数据见 [capacity analysis](../experiments/D2-A-R5/R5-A/capacity/analysis.md)、[metrics](../experiments/D2-A-R5/R5-A/capacity/metrics.json) 和 [capacity review](stage_reviews/D2-A-R5A-capacity_review.md)。

### D2-A-R5-B TFAS 架构 pilot

按冻结protocol/config v1.0，seed101 TFAS以三通道原始I/Q实虚平面为输入，FP32在RTX 3050 Laptop `cuda:0`完成12,800次E1 truth-only更新（有效batch64、固定训练集遍历8次），79,638参数；无OOM。训练、校准、verification和development复用E003/R5-A冻结ID，因此不是盲测，也不估计训练seed方差。G0/G1/G2通过：16对场景200步过拟合task loss下降99.984%；development AUC=`0.96139`（95% CI `[0.95760,0.96512]`），range/Doppler RMSE优于训练真值常值基线。

G3失败：TFAS总体Pd=`0.8020`、joint=`0.5054`，C2/C3 joint相对Medium差`−0.60449`（paired 95% CI `[-0.62598,-0.58350]`）；自身C3 H0 verification `Pfa=0.15186`（单侧exact95%上限`0.16138`），超过0.10。其C3 Pfa低于Small/Medium，但三者都未通过绝对门；TFAS同时有更差的困难条件检测和参数误差。公共相位与频移诊断也呈现输出不稳定，且复用了已看development ID，只作描述性证据。按协议停止TFAS扩展，不追加seed、KD、Large或blind。此结果只否定本协议的TFAS候选，不外推至所有非CNN/注意力结构，也不证明CNN已满足任务门。详见 [analysis](../experiments/D2-A-R5/R5-B/analysis.md)、[metrics](../experiments/D2-A-R5/R5-B/metrics.json) 和 [stage review](stage_reviews/D2-A-R5B_review.md)。

### D2-A-E003 阶段结果

E003 固定相干前端 R1 正确性与 R2 可观测信息门通过。seed 101 的 S0/S2 均使用 RTX 3050 `cuda:0`、FP32、1,600 updates、有效 batch64；本轮无教师损失、蒸馏、多 seed 或 final blind。独立 H0 verification 总体 Pfa 为 S0/S2 `0.0483/0.0475`，但 C3 H0 Pfa 为 `0.1814/0.1528`，两者均超过冻结 0.10 限值。S2 相对 S0 的总体 Pd 差 `−0.0474`（95% CI `[−0.0571,−0.0376]`）、overall joint 差 `−0.2102`、C2/C3 joint 差 `−0.2593`（`[−0.2822,−0.2368]`）；C2/C3 Doppler RMSE 比为 `1.835`（`[1.720,1.959]`）。所以停止当前 S2 表示候选，不做正式三 seed 或 KD。

S2 公共相位 32 旋转下的 H0/H1 决策一致率为 1.0，分数变化约 `1e−5`，但 C1–C3 joint success 与参数估计恶化；该结果说明物理不变性不能替代任务质量。固定前端、归一化、28→6 投影的独立贡献尚未分离。训练后严格按 `cache_manifest.json` 删除了 90 个 E003 可重建缓存文件（14,232,309,192 bytes）；保留检查点、history、metrics、scene IDs、受控诊断、环境与审查材料。清理后项目总占用为 801,766,373 bytes（0.747 GiB），低于最终 20 GiB 限制；审计记录见 `experiments/D2-A-E003/cleanup.json`。清理未触及清单外文件或用户未跟踪文件。

D2-A-R3 使用新种子完成了三个独立 H0 主校准组、四个独立主验证场景组和预先规定的 CNR=0/20 dB 辅助组。H0 总体尺度随潜在目标参考幅度 `A` 变化，因为生成器用 `noise_power=A²×10^(-SNR/10)` 控制噪声，并按 CNR 设定杂波功率。该幅度变量不是 H0/H1 标签分支泄漏，但使绝对功率分数的跨尺度固定阈值不稳定。

冻结 E001 的 B3 阈值在 R3 新主条件的 16,384 个 H0 上得到 `Pfa_CPI=0.06464`（95% Wilson CI `[0.06097,0.06850]`）。E001 的 `23/256=0.08984` 可受有限样本影响，但联合校准/验证 bootstrap 产生该值的比例为 0.0216，不能据此把问题完全归结为抽样波动。

归一化候选 T1/T2 都通过幅度/整体尺度 G3 与可辨识 H1 性能保护 G4；T1 在部分重叠 C 的检测、参数精度和背景稳健性方面整体更有前景。两者都未通过 G2 固定阈值迁移门，故目前没有获准的 D2-A 传统教师统计量。E1 truth-only pilot 依据现行 R2/R3 规则未运行。T0、T1、T2 结果和限制见 [阶段分析](../experiments/D2-A-R3/analysis.md) 与 [阶段审查](stage_reviews/D2-A-R3_review.md)。

D1-E002 的 AWGN Doppler 结构搜索 **STOP / REDIRECT**；D1-E001 原决策 GO → D2 仅适用于其冻结实验范围，不覆盖 D2-A-R3 的失败门。D2-A-E001 冻结结果保持原样。

E002 v1 truth-only 提案从未执行，已由 v2.1 matched A/B/C 路线取代。A/B/C 分别为直接真值、课程真值、课程 + IQ-only K2；每臂 seed 101、1600 updates，RTX 3050 Laptop GPU 顺序训练。K2 质量审计和 G1 通过。G4 三臂均通过：A/B/C AUC 为 0.9846/0.9787/0.9815，Pd 为 0.9158/0.8996/0.9000；A 在主 A/10/10 条件 joint success 为 0.8489（单侧下限 0.8201）。学生整体 H0 Pfa 为 0.0457–0.0495，但最差分层精确上限为 0.195–0.204，故 G3 分层门失败。G5 的 B−A joint-success 差为 −0.1254（95% CI `[−0.1386,−0.1122]`），C−B 为 +0.0036（`[−0.0088,+0.0162]`），且无收敛加速信号。G6 公共相位决策一致率仅 0.943–0.950，频移等变残差 p95 最大 73.4 Hz，等变门失败。补充的 range 门诊断显示 validation 错门率为 10.30%/11.14%/10.96%，真值门下 Doppler RMSE 仍为 40.95/56.03/59.55 Hz；错门会增加部分误差，但不足以解释主要 Doppler 残差。阶段决定 **REFINE**：结果支持学生在当前可辨识仿真开发分布学习任务，但不支持课程/K2 增益、跨分组虚警稳定或相位/频率等变性；单 seed 开发证据不代表跨 seed 泛化。无正式三 seed 或 final blind。D2-A-R3 的阈值迁移失败与 T1 未获固定阈值教师资格保持不变。

### D2-A-T001 阶段结果

协议 v1.2 的 H0 covariance 拟合和 ACE×AMF 候选评分强制使用 RTX 3050 Laptop `cuda:0`；候选、种子、样本和门槛保持冻结。4096 covariance H0、15,000 calibration H0、15,000 verification H0 和12,000 paired development scenes 均已完成。运行代码提交为 `91dfb81673e45cad3f3330d90adc707a0cdf859d`；结果归档后的 `AISAR` 整仓测试270项通过。总体 ACE×AMF verification `Pfa_CPI=0.05007`，单侧 exact 95%上限0.05309，但 C3、SNR=0 dB、CNR=20 dB 三个大分组的上限为0.125–0.127，未过冻结分层门。主困难条件 joint success 为 ACE×AMF 0、B3 0.01、T1 0.004；可辨识 A/B/C 上候选相对 T1 的 Pd 差为−0.2267（95% CI `[−0.2345,−0.2188]`）、joint-success 差为−0.2441（`[−0.2522,−0.2361]`）。公共复尺度 G1 误差为4.58e−5，高于冻结1e−6；目标单独频移残差对四个预设频移均约等于其相反数，未跟随注入目标频率移动。G1/G2失败，按协议 G3 未评估且 S2 pilot 不符合前置条件；没有学生训练或 final blind。完整数据、图表和解释见 [T001 分析](../experiments/D2-A-T001/analysis.md) 与 [T001 阶段审查](stage_reviews/D2-A-T001_review.md)。

CUDA covariance 拟合用时47.95秒（85.42场景/秒）；候选内核复用16个CPI时 batch=1 CUDA约为CPU的7.40倍、batch=16约15.63倍。整个教师阶段用时3539.7秒（约59分钟），该时间包括CPU场景仿真、旧基线与CPU bootstrap，不代表端到端实时性能。阶段后项目占用9,379,091,889 bytes（8.735 GiB），低于最终20 GiB上限；未生成原始IQ或大型模型文件，GMTI用户目录未改动。

### D2-A-R4 阶段结果

R4 新复尺度不变性诊断在正确的 complex128 变换构造下通过 `1e-5` 门；T001 历史 `4.58e-5 > 1e-6` G1 失败不变。legacy complex64 先乘路径最大差为`2.44e-4`，CPU/CUDA ACE×AMF 最大绝对差`3.09e-4`，相对差`9.30e-7`，64例无峰值或阈值判决变化。`1e-4` 不是适用于所有指标的通用容差。

H0 场景标签独立性检查逐元素通过；噪声/杂波尺度按 A、SNR、CNR 变化。B3 的 H0 幅度四分位 Pfa 从0到0.119，T1 对应 Pfa 为0.046–0.052；但 C3 的 T1 Pfa 仍约0.178–0.217，冻结学生 A/B/C 约0.152–0.195。T1改善了 C2 检测和联合成功，但峰图/参数估计与 B3 相同，属于分数归一化收益；T1 仍未取得跨条件固定阈值教师资格。

首轮phase/频移诊断的256例全部是C0。原结果保留，另按每条件64例做后验分层复核：冻结 A/B/C phase agreement 为0.916/0.925/0.916；pilot S0/S1 为0.905/0.909，不能支持 phase-augmented S1 跨条件不变。相同2048个pilot H1的配对 bootstrap 中，S1−S0 Doppler RMSE为`−6.29 Hz`（95% CI `[-9.16,-2.84]`），Pd为`−0.0117`、joint success为`−0.0313`且区间低于0，range RMSE区间跨0。单seed的频率改善以检测/联合任务退化为代价，不启动新seed、KD或blind。阶段建议 **REFINE**，先进行独立 ChatGPT 方向审查。

## D2-A-R7-T阶段门历史归档

**D2-A-R7-T 已完成。** 86,016 个 L1 合成 CPI、G0–G4 通过、G5 有限工作点已刻画、G6 H1 任务已测量。CA-CFAR 在本 AWGN 生成器中的 pooled/分层 cell-Pfa 稳定；raw FFT 的 pooled Pfa 掩盖了低 SNR 过虚警和高 SNR 零事件。低 SNR CA-CFAR Pd 高而 target-near/Joint 较低，提供了候选关联方向的实测动机。`Pfa_cell=1e-6` 未验证。

**唯一下一步建议：** 单独冻结一个 truth-only 学习式 Dense CUT score/候选关联对照，匹配 CA-CFAR 与 FFT 的 cell-level 虚警、H0-FIT/CAL/VER、SNR 分层、参数和 Joint 门及训练预算；先不做蒸馏。若在同一 cell-Pfa 下 target-near/Joint 没有改善，或虚警跨 SNR/CUT 不稳，则停止该候选。新训练不属于已完成的 R7-T 授权，须另有 protocol 与授权。

结果材料：[protocol](../experiments/D2-A-R7-T/protocol.md)、[analysis](../experiments/D2-A-R7-T/analysis.md)、[metrics](../experiments/D2-A-R7-T/metrics.json)、[T7决策](../experiments/D2-A-R7-T/T7/research_decision.md)、[阶段报告](stage_reviews/D2-A-R7-T_review.md)。R7-S及此前阶段报告继续作为历史证据保留。

## 关键材料

- D2-A-R7-T：[阶段报告](stage_reviews/D2-A-R7-T_review.md)、[唯一 ChatGPT 审查请求](stage_reviews/D2-A-R7-T_review_request.md)、[结果指标](../experiments/D2-A-R7-T/metrics.json)；审查请求固定结果提交 `a00ca0ba58bc0a2d2056873e9533fa10f3e65edf`。

- 总纲/路线：[研究总纲](RESEARCH_CHARTER.md)、[动态路线图](RESEARCH_ROADMAP.md)、[假设登记](research/ASSUMPTION_REGISTER.md)
- 当前审查：[D2-A-R3](stage_reviews/D2-A-R3_review.md)、[D2-A-E001](stage_reviews/D2-A-E001_review.md)、[D1-E001](stage_reviews/D1-E001_review.md)、[D1-E002](stage_reviews/D1-E002_review.md)
- 最新学生阶段：[D2-A-E002 阶段审查](stage_reviews/D2-A-E002_review.md)、[结果分析](../experiments/D2-A-E002/analysis.md)、[指标 JSON](../experiments/D2-A-E002/metrics.json)；缓存清理记录：[容量审计](maintenance/CACHE_CLEANUP_2026-10-25.md)
- 模型与教师性能报告：[R7综合阶段报告](stage_reviews/D2-A-R7_review.md)、[统一性能矩阵说明](research/D2-A-R7_UNIFIED_PERFORMANCE_MATRIX.md)、[完整CSV](../experiments/D2-A-R7/unified_performance_matrix.csv)、[R7-D同场景分析](../experiments/D2-A-R7/R7-D/analysis.md)；历史[R6-J4阶段报告](stage_reviews/D2-A-R6J4_review.md)
- 当前提案：[D2-A-E002 v2 对齐](task_alignments/D2-A-E002_curriculum_k2_alignment.md)、[模型与损失审查](../experiments/D2-A-E002/architecture_and_loss_review.md)、[E002 v2 协议](../experiments/D2-A-E002/protocol.md)；[v1 对齐与审查](task_alignments/D2-A-E002_alignment.md)保留为历史记录
- R3 协议和结果：[`experiments/D2-A-R3/`](../experiments/D2-A-R3/)
- D2-A-T001 协议、[分析与指标](../experiments/D2-A-T001/analysis.md)、[阶段审查](stage_reviews/D2-A-T001_review.md)、[任务对齐](task_alignments/D2-A-T001_teacher_alignment.md)
- D2-A-R4 [实验协议](../experiments/D2-A-R4/protocol.md)、[分析](../experiments/D2-A-R4/analysis.md)、[Codex 自审](stage_reviews/D2-A-R4_review.md)、[指标表](../experiments/D2-A-R4/result.csv)、[分层复核](../experiments/D2-A-R4/sampling_sensitivity.json)
- D2-A-R6-B [冻结协议/配置](../experiments/D2-A-R6/R6-B/)、[分析和指标](../experiments/D2-A-R6/R6-B/analysis.md)、[阶段审查](../experiments/D2-A-R6/R6-B/stage_review.md)、[ChatGPT审查请求](../experiments/D2-A-R6/R6-B/review_request.md)；代码训练 SHA `091e96b…`，结果评价 SHA `293f173…`
- D2-A-R5-A [容量对照分析](../experiments/D2-A-R5/R5-A/capacity/analysis.md)、[指标](../experiments/D2-A-R5/R5-A/capacity/metrics.json)、[阶段自审](stage_reviews/D2-A-R5A-capacity_review.md)、[容量研究汇总](research/D2-A_student_capacity_study.md)
- D2-A-R5-A [ChatGPT容量阶段审查请求](../experiments/D2-A-R5/R5-A/capacity/review_request.md)，审查目标结果SHA `760cb30c7ce9dafdbcb5a328d9228b0f2eb9f585`
- D2-A-R5-B [实验协议](../experiments/D2-A-R5/R5-B/protocol.md)、[配置](../experiments/D2-A-R5/R5-B/config.yaml)、[分析](../experiments/D2-A-R5/R5-B/analysis.md)、[阶段自审](stage_reviews/D2-A-R5B_review.md)与ChatGPT审查请求 `experiments/D2-A-R5/R5-B/review_request.md`
- D2-A-R5-C [协议与配置](../experiments/D2-A-R5/R5-C/)、[分析](../experiments/D2-A-R5/R5-C/analysis.md)、[逐场景指标](../experiments/D2-A-R5/R5-C/teacher_scene_metrics.csv)、[汇总指标](../experiments/D2-A-R5/R5-C/metrics.json)、[阶段自审](stage_reviews/D2-A-R5C_review.md)与ChatGPT审查请求 `experiments/D2-A-R5/R5-C/review_request.md`
- D2-A-E003 [实验协议](../experiments/D2-A-E003/protocol.md)、[固定特征设计](../experiments/D2-A-E003/feature_design.md)、[训练与指标](../experiments/D2-A-E003/training.json)、[分析](../experiments/D2-A-E003/analysis.md)、[审查请求](../experiments/D2-A-E003/review_request.md)、[阶段自审](stage_reviews/D2-A-E003_review.md)
- D2-A 物理模型、可辨识性与传统基线审查：[物理模型](research/D2-A_physical_model.md)、[可辨识性](research/D2-A_identifiability.md)、[基线审查](research/D2-A_baseline_review.md)
- 环境：AISAR / PyTorch 2.8.0+cu128 / CUDA 12.8 / RTX 3050 Laptop GPU，4 GiB；R3 是 CPU 统计诊断，E002 学生 pilot 已在可见 `cuda:0` 上完成。
