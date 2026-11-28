# RadarDistill 动态研究路线图

**更新时间：** 2026-11-29
**权威关系：** 长期使命见 [`RESEARCH_CHARTER.md`](RESEARCH_CHARTER.md)；简要状态见 [`CURRENT_STATUS.md`](CURRENT_STATUS.md)；历史指标和冻结门以对应 protocol、metrics 与阶段审查为准。

## 当前阶段

**D2-A-R7-U/V（U0–U6、V0–V4）已完成。** U-FFTDense在L1 pooled CPI-Pfa 0.01、−10 dB较B1的正确关联Pd差为+0.11377（paired 95% CI [+0.09862,+0.12891]）；但−10 dB条件H0 CPI-Pfa为0.02609。V3独立L3 recalibrated migration主差仅+0.000326（95% CI [0,0.000814]），未达+0.02；Range RMSE ratio区间上界1.10866也超1.10保护，冻结UFFT clutter migration gate **FAIL**。V-DPCA-Dense在L3对B3和匹配V-FFT-Dense有配对 association 增益，但−10 dB Joint约0.00016，partial_overlap正确关联Pd为0，不能晋级为完整任务合格检测器。V3技术失败、amendment、阈值与保护门均保留原始记录；没有重训或改科学设置。完整综合证据见[`D2-A-R7-UV报告`](stage_reviews/D2-A-R7-UV_COMPREHENSIVE_REVIEW.md)及`experiments/D2-A-R7-UV/V4/`。研究总纲v1.4只读。

## D2-A-R7-U/V 证据与后续优先级

| 证据 | 结果 | 路线影响 |
|---|---|---|
| U-FFTDense L1 pooled CPI-Pfa 0.01 | −10 dB correct-associated Pd比B1高+0.11377；pooled H0区间覆盖目标；但条件−10 dB H0 CPI-Pfa=0.02609 | 支持当前L1任务；不等于分层Pfa稳定 |
| U-RawDense L1 | 相对B0正确关联Pd差−0.15283，CI完全低于0 | 停止当前RawDense候选，不外推所有Raw-IQ架构 |
| V3 UFFT clutter migration | Pd差+0.000326、低于+0.02门；Range ratio上界1.10866>1.10 | 冻结迁移gate FAIL；停止当前UFFT→L3路线 |
| V3 matched DPCA-Dense mechanism | L3 association比B3/V-FFT高，低SNR Joint≈0.00016；partial-overlap association=0 | 保留受限机制证据，不将检测增益当完整任务成功 |
| 工程/统计范围 | 独立H0-CAL/VER与H1-DEV、paired 2,000-scene bootstrap完成；CUDA资源和完整系统成本边界留档 | 无KD、final blind、真实回波或`10⁻⁶`资格结论 |

**当前唯一建议优先任务（待新授权）：** 对 B1、B3 及候选 Dense 输出开展独立的 pre-KD teacher correctness/knowledge-value audit，分层检查 H0 虚警、target-near/关联、Range/Doppler、Joint 和软图与物理真值的对齐；只有存在同时满足预注册任务/分层保护的知识来源，才提出 matched truth-only、teacher-knowledge 与必要 truth-assisted 学生对照。该建议不是已冻结实验；当前不执行新训练或蒸馏。

**研究总纲 v1.4保持只读。** U/V总协议见 experiments/D2-A-R7-UV/master_protocol.md；U6/V0证据见 experiments/D2-A-R7-UV/U6/RESEARCH_REVIEW.md 与 V0/DECISION.json。

R5-A容量与训练预算在单seed开发数据上有局部改善但未证明达到学习上限；受测TFAS候选停止。R5-C和R6-G都没有证明K3/K2-local教师知识在truth-only之外稳定改善学生。R6-C扩大模型规模提高部分joint指标但C3低虚警门失败；R6-F原生CE-TCN链在开发集任务指标较强，C3六格门仍失败；R6-H CNN-SSM主端点增益伴随range保护失败；R6-I和R6-J4均未通过完整晋级保护。细节以冻结protocol、metrics和阶段报告为准。

## 已完成的 R5-C/R6 整合路线（P0–P7历史归档）

在R5/R6路线执行时，研究总纲v1.3被判断为已涵盖低虚警、容量/训练预算、代表性架构、D/P/J任务、教师教学和混合处理；因此当时只调整了动态路线。现行总纲v1.4已按用户对R7的授权作定向扩充。已完成的R5-C T0–T3保持独立，不重跑、不将其重标为R6结果；R6-A至J4保留为各自冻结数据和协议的研究档案。

| 用户路线 | 当前阶段/证据 | 状态与下一步 |
|---|---|---|
| P0：R5-C T0–T3 | 四臂、seed303、12,800 updates均完成；T1/T2相对T0 joint差为−0.01042/−0.01380，C3 Pfa均约0.18–0.20 | 完成；停止当前K3/K2-local教师内容分支，不做其多seed/时机/可靠性搜索 |
| P1：同场景基线、低虚警诊断 | R6-A/B完成；困难C3格AUC约0.60，matched hard-negative未证明joint收益；0.05/0.01未获全条件资格，0.001仅全局通过 | 完成；1e-4未执行，不能声称其资格；低条件内可分性是主要证据之一 |
| P2：模型容量、训练和数据规模 | R6-C比较Medium/Large/XLarge和唯一训练场景量；Large/XLarge joint提升，但C3绝对Pfa保护失败 | 完成单seed筛选；不外推容量上限或过拟合结论 |
| P3：检测、参数、联合学习 | R6-D比较J1-D/J1-P/J1-J/J2-J；R6-J4后续比较固定DPCA+频谱候选学习读出与匹配raw-IQ J1-J。J4的C2+C3 joint提高3.26pp，但Doppler和C3六格保护失败 | 完成有界筛选；J2-J与当前J4参数化均不晋级多seed；不外推否定其他联合结构 |
| P4：代表性架构 | R6-E的J1-J、CE-TCN、RAX-Transformer筛选已完成；R6-H三臂完成25,600步与独立评价。CNN-SSM−CE-TCN C2+C3 joint差`+0.03016`，但range保护失败；SSM主增益未过+0.02，三臂C3六格familywise Pfa均失败 | 当前筛选完成，R6-H结论REFINE；不晋级现有架构候选到P7正式多种子。单seed结果不外推到所有Transformer/SSM家族，也不宣称收敛 |
| P5：完整混合处理链 | R6-F六链同场景独立校准完成；CE-TCN原生链任务指标领先，但六链C3六格familywise低虚警门均失败 | 完成开发比较；不宣称低虚警合格或速度优势 |
| P6：教师教学机制 | R6-G v1.0.1的T0 truth-only、T1 truth+K3、T3 truth-assisted控制均完成51,200 updates和独立H0/H1开发评价；T1−T0 C2+C3 joint差−0.00130（95% CI `[−0.00781,+0.00521]`），T3−T0为+0.01172（`[+0.00499,+0.01823]`） | 完成，结论REFINE；K3未通过教学收益和参数保护门；T3低于预设收益门且不是教师；所有臂C3六格familywise Pfa门失败。停止当前K3参数、时机和可靠性搜索 |
| P7：正式确认 | R6-H、R6-I和R6-J4当前候选均未同时通过任务增益、参数保护与C3六格familywise Pfa门 | 不进入多seed确认或final blind；各分支按协议停止当前候选，下一轮须有独立证据和新冻结协议 |

路线顺序不预设每项必须成功：R6-G训练IQ和K3/T3目标缓存按owner清理，R6-H训练/验证缓存也已清理；保留scene manifests、预测、metrics、history/records、checkpoints和审计报告。R6-I固定模型推理及13组指标复算均已完成；R6-J4在AISAR RTX 3050 `cuda:0` FP32下完成两臂匹配训练和新split独立评价。按J4 owner manifest清理了12个可重建训练/验证缓存数组，共11,233,313,736 bytes；完整结果与scene manifests保留，清理审计在`experiments/D2-A-R6/R6-J4/cleanup.json`。P7候选准入门已结束判断，没有候选同时通过joint收益、参数保护与C3逐格虚警要求，不启动多种子确认或final blind。当前路线转入综合报告、结果归档和一次ChatGPT审查请求，不新增架构搜索。

**D2-A-T001 v1.2 已完成，教师候选 STOP。** CUDA covariance 与 ACE×AMF 候选使用 RTX 3050 `cuda:0`；4096 H0 covariance、15k H0 calibration、15k H0 verification、12k paired development 全部完成。总体验证 Pfa 为0.05007（exact单侧95%上限0.05309），但 C3/SNR0/CNR20 三个大分组的上限为0.125–0.127；主困难条件 ACE×AMF joint success为0，低于B3的0.01。A/B/C pooled Pd与joint success分别较T1低0.2267和0.2441，95%区间均完全低于0。G1因公共尺度误差4.58e−5超过冻结1e−6失败；G2失败，G3按协议未评估，S2 pilot未运行。运行代码提交 `91dfb81673e45cad3f3330d90adc707a0cdf859d`，全阶段约59分钟。结果见 T001 分析、指标与阶段审查；该负结果不改变 R3、E002 或总纲。

## 已完成实验与证据

### D2-A-R7-T（有限 cell-level 检测与评价）

protocol v1.1 下完成 86,016 个唯一 synthetic L1 CPI；每个 −10/0/+10 dB SNR 有 H0-FIT 2,048、H0-CAL 8,192、H0-VER 16,384、H1 2,048。物理图为 130×32，FFT 4,160 native CUT，CA-CFAR 3,120 有效 CUT；zero padding 不增加统计样本。CA-CFAR global pooled Pfa 为 0.010005（1e-2；95% CPI-cluster CI [0.009990,0.010020]）和 0.0009952（1e-3；[0.000990,0.001000]）；fixed-CUT familywise 上界仍为 0.01720/0.004109。FFT global pooled Pfa 看似接近 nominal，但 SNR 分层 −10/0/+10 dB 为 0.03060/0/0 和 0.003088/0/0。CA-CFAR −10 dB Pd=0.9927，target-near=0.8989，Joint=0.8208；参数 RMSE 4.325 cells/160.40 Hz。Profile-ML 只作为 parameter-only 参考。10^-6 未验证；详见 [T4](../experiments/D2-A-R7-T/T4/false_alarm_analysis.md)、[T5](../experiments/D2-A-R7-T/T5/analysis.md)、[T7](../experiments/D2-A-R7-T/T7/research_decision.md) 和[阶段报告](stage_reviews/D2-A-R7-T_review.md)。


### D2-A-R6-A（同场景检测与参数估计基线）

- 完成12,000 H0 calibration、12,000 H0 verification、6,144 H1 development；12格每格1,000/1,000/512。所有方法共享IQ，未训练新模型、未生成final blind。G0为`PASS_WITH_RECORDED_PROTOCOL_ORDER_DEVIATION`：G0前生成的两个注册场景只检查shape与ID，没有查看样本值或预测，详见 `docs/task_alignments/D2-A-R6_alignment.md`。
- 全局Pfa=0.05开发结果中，Medium AUC/Pd/joint/Doppler RMSE为0.9830/0.9334/0.8306/24.68 Hz；global Pfa单侧exact95%上界0.04996，但C3条件Pfa为0.072–0.109。condition 10（C3 partial-overlap、SNR0、CNR20）AUC=0.5956、Pd=0.2207、joint=0.0391。
- Medium预测range gate上的传统FFT peak/interpolation/4x/profile-ML Doppler RMSE约143–150 Hz；Medium直接输出24.68 Hz。nearest-bin oracle离线profile-ML为68.27 Hz，仅用于诊断。R3 T1/T2总体优于B3，但在困难格仍弱。
- R6-B选支脚本只读取R6-A H0 calibration与H1 development，未读H0 verification。C3 pooled AUC `0.93164 [0.92440,0.93871]`，hard-cell AUC `0.60324 [0.57085,0.63295]`，后者上界低于预注册0.70，选中R6-B hard-negative-resampling分支。归档于 `experiments/D2-A-R6/R6-B/branch_selection.json`。
- 完整分析、逐场景预测、scene/seed manifests、环境记录和图保存在 `experiments/D2-A-R6/R6-A/`。结果仍为development证据，不说明学生已通过可靠检测器门。

### D2-A-R6-B（训练期 H0 hard-negative matched pilot）

- seed303 truth-only 与 hard-negative 两臂使用相同 Medium width96、82,887训练参数、初始化、H1计划、任务损失、FP32 CUDA、有效batch64和12,800 optimizer updates；只有训练H0采样不同。训练缓存按stage owner清理，场景ID和审计记录保留。
- 两臂都在update12,000取得最低验证task loss（0.22854/0.23116）；update12,800分别为0.22989/0.23230。由此不能断言本轮预算已逼近极限，也没有显示最后800步仍有验证损失下降。R5-A的长预算证据支持后续继续检验训练充分性，但不是hard-negative收益证据。
- 全局Pfa=0.05下HardNegative−TruthOnly joint差−0.00212（paired CI `[-0.00651,+0.00195]`），C3差−0.00260、困难格差−0.00391，未证明收益；C3/困难格虚警上界也未过0.10。当前分支不进入多seed、KD或blind。
- R6-B自身不再追加训练；R6-C是路线中独立冻结的下一工作包，不以缺少R6-B ChatGPT审查为阻塞。R6-C对比应匹配更新预算、有效batch、数据暴露、验证与checkpoint规则，区分模型规模、训练预算与独立训练数据规模效应；batch对比作为单独的匹配因素。

### D2-A-R6-C（模型规模、训练预算与数据规模；协议v1.2已完成）

- 同一原始复IQ TaskStudent width96/200/376、seed404、E1 truth-only、FP32、有效batch64与12,800 updates。RTX 3050 Laptop `cuda:0` 顺序训练；训练/验证/H0 calibration/H0 verification/H1 development互斥，评价分别每模型120,000/120,000/6,144场景。
- 在global Pfa 0.05下C2+C3 joint success：Medium/Large/XLarge=`0.8164/0.8628/0.8704`。Large−Medium=`+0.04644`（97.5% paired CI `[+0.03646,+0.05643]`），XLarge−Medium=`+0.05404`（`[+0.04449,+0.06402]`）；任务/RMSE相对保护通过，但C3 pooled Pfa单侧95%上界为`0.10162/0.10207/0.10266`，且六个C3格familywise门均失败，故两候选均不晋级正式seed或blind。
- Medium训练数据对照固定12,800 updates、有效batch64和总样本暴露：51,200对vs102,400唯一场景对。C2+C3 joint差`+0.00673`（95% CI `[-0.00066,+0.01455]`），未达到`+0.02`主门；Doppler RMSE比`0.953`（`[0.917,0.993]`）属次级信号，C3 pooled Pfa上界`0.10412`，保护失败。
- Medium与validation筛选出的XLarge均未过冻结的12,800→25,600验证延长门；本轮没有训练到更长预算，不能据此称12,800已达学习极限。用户允许后续新实验预注册更充分的共同预算，须保持比较臂更新数、有效batch、数据暴露、优化计划和checkpoint公平匹配；history仍仅在固定间隔记录。
- 结果/缓存清理记录见 `experiments/D2-A-R6/R6-C/`；只清理owner记录的21,467,222,779 bytes可重建缓存，清理后项目约1.21 GB。阶段内部报告见 `docs/stage_reviews/D2-A-R6C_review.md`。没有final blind。

### D2-A-R6-D（联合检测与参数估计；protocol v1.2 pilot 已完成）

- seed505 的 J1-D/J1-P/J1-J/J2-J 四臂均在 RTX 3050 Laptop `cuda:0`、FP32、effective batch64、25,600 updates 下顺序训练；训练/验证为51,200/5,000配对场景，H0 calibration/verification各120,000，H1 development6,144。全部使用新scene ID，无 final blind。
- J2-J−J1-J 的 C2+C3 joint-success差`+0.04470`（95% paired CI `[+0.03602,+0.05360]`）；overall Pd和range RMSE配对保护通过，但 Doppler RMSE ratio=`1.3066`（95% CI `[1.2015,1.4148]`）失败。J2-J C3 pooled Pfa上界为0.09778，但六格 familywise门仍失败。
- J2-J 在本协议下不晋级 formal seeds/blind；J1-J保留为下一轮联合 baseline。R6-D完整分层证据、训练曲线、限制和阶段判断见 `experiments/D2-A-R6/R6-D/analysis.md` 与 `docs/stage_reviews/D2-A-R6D_review.md`。
- 验证曲线显示 J1-D/J2-J 在12,800步后仍有改善，J1-P/J1-J则在14,400步取得验证最佳。新实验可预注册更长共同预算，但必须匹配所有 arm 的 updates、有效batch、scene exposure、schedule、验证和checkpoint规则；不追溯延长R6-D或对单臂追加训练。

#### R6-J4 物理驱动联合候选（已完成单seed筛选）

- R6-J4使用固定几何DPCA与520点零填充候选谱，加学习式null/候选及连续参数读出；在AISAR RTX 3050 `cuda:0`、FP32下以seed909、有效batch64、25,600 updates完成J1-J和J4配对训练。
- 相对J1-J，J4的C2+C3 joint差`+0.03255`（95% CI `[+0.02408,+0.04080]`），总体Pd与range保护通过；Doppler RMSE比区间`[1.723,2.085]`、C3六格familywise Pfa保护失败。最难格joint由10.35%降至2.15%。相对固定DPCA+520峰值，学习读出明显提高joint，但这不等于优于raw-IQ学生或取得低虚警资格。按冻结门停止当前参数化；不追加蒸馏、多seed或blind。详见[R6-J4分析](../experiments/D2-A-R6/R6-J4/analysis.md)与[阶段报告](stage_reviews/D2-A-R6J4_review.md)。

### D2-A-R5（R5-A/B学生pilot、R5-C教师审计与R5-C teaching pilot均已完成）

- 设计依据、路线和用户授权见 `docs/superpowers/specs/2026-10-27-d2-a-r5-design.md`、执行计划 `docs/superpowers/plans/2026-10-27-d2-a-r5-implementation-plan.md` 与 `docs/task_alignments/D2-A-R5_alignment.md`。
- R5-A 使用 E003 冻结 train/validation IDs，seed101、E1 truth-only、RTX 3050 `cuda:0` FP32。S0/S2各训练12,800 updates（8遍）；两臂均在6,400步满足预注册延长条件。复用的E003开发材料不作盲测。验证任务指标持续改善；H-CAP-001在该单seed范围内得到支持，但尚不能声称训练收敛或跨seed稳定。
- S0原始复IQ学生的开发任务结果优于S2固定相干前端；S2的C2/C3联合成功差为−0.3945（95% CI `[−0.4189,−0.3696]`），C3 H0 Pfa仍为0.1838，故停止当前S2候选。S0的C3 H0 Pfa为0.2041，也未达到0.10保护门。完整结果见 `experiments/D2-A-R5/R5-A/analysis.md` 和 `docs/stage_reviews/D2-A-R5A_review.md`。
- R5-A容量对照中，Medium−Small C2/C3 joint-success差为`+0.13086`（95% CI `[+0.11230,+0.15088]`），range/Doppler RMSE比分别`0.839/0.713`；但C3 H0 Pfa为`0.2041/0.1890`，G3 absolute protection失败，因此不运行Large。结果见容量分析和阶段审查。
- R5-B TFAS以79,638参数、seed101、E1 truth-only在RTX3050 `cuda:0`完成12,800 updates。G0/G1/G2通过，但C2/C3 joint相对Medium差`−0.60449`（95% CI `[-0.62598,-0.58350]`），自身C3 H0 Pfa=`0.15186`，绝对0.10门失败；按协议停止TFAS扩展，不做额外seed、KD、Large或blind。phase/frequency敏感性与错误集中于C2/C3，均来自复用开发ID的描述性诊断。完整结果见 `experiments/D2-A-R5/R5-B/analysis.md`、`metrics.json` 和 `docs/stage_reviews/D2-A-R5B_review.md`。
- R5-C按独立 protocol v1.1 对4,352个新配对base scenes进行B3软响应质量审计，RTX 3050 Laptop `cuda:0` complex128，无CPU教师回退，无IQ/map cache。K1/K3/K2-local的G4均通过；K3−K1可辨识C2+C3定位率差`+0.03125`（95% CI `[+0.02474,+0.03776]`），target-window全图归一化质量无改善；K2-local采用局部归一化且峰位置继承K3，不能按其较大lift宣称优于全图响应。C3 partial-overlap / 0 dB定位率仅0.021/0.041/0.041；K2-local置信AUC=0.783但未经校准。详细结果见 `experiments/D2-A-R5/R5-C/analysis.md`、`metrics.json` 和 `docs/stage_reviews/D2-A-R5C_review.md`。
- R5-C独立审查以教师审计结果为基准返回 **REFINE**，支持一次匹配的T0 truth-only、T1 truth+K3、T2 truth+K2-local、T3 matched truth-assisted四臂pilot。新protocol/config v1.0使用seed303、51,200训练对/5,000验证对、有效batch64与12,800 updates；G0/G1和CUDA训练/评价完成。T1/T2相对T0主joint差为−0.0104/−0.0138，未过+0.02门；四臂C3 H0 Pfa均为0.182–0.203，未过0.10保护。T3描述性joint差+0.0156是truth-assisted结果，不能归因于教师。当前停止T1/T2教师内容分支，不开展教师时机/可靠性搜索、多seed或final blind；R5-A/B与R5-C历史审计结果保持原样，该P0–P7路线已完成，详细数据仅作历史证据。阶段结果见 `experiments/D2-A-R5/R5-C-teaching/analysis.md` 和 `docs/stage_reviews/D2-A-R5C-teaching_pilot_review.md`。
- 当前总纲 v1.3 修订内容仅新增训练/容量/架构/知识吸收原则与 Q10、事实更新 D2 状态；Q1–Q9 和历史结果不变。

- **D0-E001：** 12/12 简化仿真与 APX15 慢时间 FFT 子链正确性检查通过；不覆盖完整生产链。
- **D1-E001：** 三种子 formal、独立校准和 blind 完成；G1/G2 PASS，G3 FAIL，原阶段决定 GO → D2。C/D 的联合指标满足冻结 G2 规则，但没有收敛加速证据；D 的平均改善量受 seed 1 影响明显。
- **D1-R1：** 仅使用开发材料。高 SNR 预测距离门与 oracle 的 Doppler RMSE 接近；池化后线性 probe 比池化前好，但维数/样本数差异使池化因果未决；最终 checkpoint 梯度均值没有持续强冲突证据；teacher-KL 梯度因训练期 spectrum-head checkpoint 不存在而不可用。
- **D1-E002：** S1/S2 各三 seed、1600 更新，独立校准和 40,960 条 blind 完成。S2 高 SNR 等权 RMSE 23.352 Hz、较 S0 改善 10.86%，3/3 seed 同向；但低 SNR Pd 非劣区间未达门槛。S1 未改善。S3 未通过 pilot screen。总决策 **STOP / REDIRECT**。
- **D2-A-E001：** 合成静止杂波、3 通道、N=130、32 距离单元；R0 T1–T12 全通过。B3 几何 DPCA 静止杂波抑制中位数 15.406 dB，目标差分功率比中位数 3.614；分离 A 和边缘 B 有强检测，部分重叠 C 退化，同流形 D 近随机。校准 H0 每条件 512 个，开发每条件 256 个配对场景；主条件 A 的开发 `Pfa_CPI=0.0898` 高于标定经验值 0.0508。条件 Range/Doppler RMSE 区间已修正为 RMSE 统计量并重新生成。未训练学生、未生成 final blind。决定 **CONDITIONAL GO**，先复核阈值迁移，再考虑 E1。
- **D2-A-R3：** 新种子、3 个 4096 场景主校准组、4 个 4096 场景主 H0/H1 配对验证组，并含 CNR=0/20 dB 有界检查。原始 E001 B3 阈值在 16,384 个新主 H0 上得到 `Pfa=0.06464`（95% Wilson CI `[0.06097,0.06850]`）；有限样本可能解释 E001 `23/256` 的一部分，但层级 bootstrap 达到该点估计的比例为 0.0216。潜在目标参考幅度通过噪声/杂波生成尺度影响 H0，导致 B3 固定阈值的幅度箱 Pfa 极差达 0.169–0.216。T1 scene-wide B3 峰值/中位背景统计量与 T2 local median CFAR-like 分数均通过 G3/G4，但 T1 三次主合并验证 Pfa 为 0.0444–0.0462，T2 一次主验证 CI 不覆盖 0.05；因此都未过 G2，无方法完成全部门。T1 是未来候选，未被选为教师。无 E1、KD 或 final blind。阶段决定 **REFINE**。
- **D2-A-E002：** v2.1 A/B/C 已按相同 1,600 updates、有效 batch64、单 seed 101 使用 RTX 3050 CUDA 顺序训练。K2 audit 通过，G4 三臂通过；development AUC 为 A/B/C `0.9846/0.9787/0.9815`，Pd `0.9158/0.8996/0.9000`。学生整体 Pfa 与精确上限门通过，但 C3/SNR0 最差分层上限达 `0.195–0.204`，G3 分层门失败。G5 B−A joint-success gain `−0.1254`（95% CI `[−0.1386,−0.1122]`），C−B `+0.0036`（`[−0.0088,+0.0162]`）；课程和 K2 均无预注册 pilot signal。G6 phase agreement `0.943–0.950`、频移 residual p95 最大 `73.4 Hz`，等变门失败。阶段为 **REFINE**，没有 formal three-seed 或 final blind。
- **D2-A-T001：** v1.2 CUDA 教师比较已完成。总体验证 Pfa 达标，但 C3/SNR0/CNR20 分层 Pfa、主要困难条件 joint-success、A/B/C 参数保护和 G1 公共尺度严格误差均未过门。频移诊断未见目标峰跟随注入频率移动。按预注册规则 **STOP** 本候选，不评估 G3、不运行 S2、不生成 blind；不追加第二个先进教师。CUDA加速是候选内核实测，不代表完整处理链实时性。完整结果见 [`experiments/D2-A-T001/analysis.md`](../experiments/D2-A-T001/analysis.md)、[`metrics.json`](../experiments/D2-A-T001/metrics.json) 和 [`D2-A-T001_review.md`](stage_reviews/D2-A-T001_review.md)。
- **D2-A-R4：** 在新场景上复核复尺度数值误差、H0幅度nuisance、B3/T1/ACE×AMF和冻结学生。正确complex128缩放后R4 `1e-5`诊断门通过；complex64量化对照最大差`2.44e-4`，CPU/CUDA最大绝对差`3.09e-4`但相对差`9.30e-7`、无峰值/判决翻转。T1总体 H0 幅度四分位Pfa稳定在0.046–0.052，但C3 Pfa仍0.178–0.217；学生A/B/C C3 Pfa约0.152–0.195。只运行一个 seed101、1600 update、CUDA S1 E1 truth-only pilot。后验分层敏感性复核发现首256样本全属C0；平衡子集 S1 phase agreement 0.909。S1−S0 paired H1 Doppler RMSE差`−6.29 Hz`（95% CI `[-9.16,-2.84]`），但Pd差`−0.0117`和joint差`−0.0313`区间均低于0，故不继续此增强方向、不开展KD或final blind。R4是探索性证据，门槛未追溯修改；详见 [`analysis.md`](../experiments/D2-A-R4/analysis.md)、[`metrics.json`](../experiments/D2-A-R4/metrics.json)、[`sampling_sensitivity.json`](../experiments/D2-A-R4/sampling_sensitivity.json) 和 [`D2-A-R4_review.md`](stage_reviews/D2-A-R4_review.md)。
- **D2-A-E003：** 单一 28 通道复相干特征前端、场景尺度归一化及 `28→6` 投影接既有 TaskStudent；R1 数值/物理检查与 R2 A/B/C 可观测增量均通过。seed101 的 S0/S2 matched E1 truth-only CUDA pilot 各1600 updates、有效batch64。S0/S2 均通过基础任务学习 G3，但 S2 overall Pd 差`−0.0474`、joint差`−0.2102`，C2/C3 joint差`−0.2593`（95% CI `[-0.2822,-0.2368]`）；C2/C3 Doppler RMSE比`1.835`（`[1.720,1.959]`），G4失败。总体 H0 Pfa 为0.0483/0.0475，C3 H0 Pfa 为0.1814/0.1528，均高于冻结0.10门。S2公共相位输出一致率为1.0，但估计与任务更差。故 **STOP 当前 S2 候选**，不进入多seed/KD/blind；D2-A学生路线整体 **REFINE**。结果见 [`E003分析`](../experiments/D2-A-E003/analysis.md)、[`metrics.json`](../experiments/D2-A-E003/metrics.json)、[`物理一致性`](../experiments/D2-A-E003/physical_consistency.json)、[`CUDA成本`](../experiments/D2-A-E003/compute.json) 和 [`阶段自审`](stage_reviews/D2-A-E003_review.md)。
- **P0/P1 历史先导：** 按各自冻结阶段审查保留；不将旧开发测试重新称为盲测，也不把其结论扩大到 D0/D1。

## 当前支持、否定与未决判断

| 判断 | 状态 | 证据范围 |
|---|---|---|
| D0 简化仿真和 FFT 子链适配正确 | SUPPORTED | D0-E001 冻结 12 项检查 |
| D1 TCN 能从距离压缩 IQ 学习受测任务 | SUPPORTED | D1-E001 简化单目标复 AWGN、三训练种子 |
| D1 蒸馏改善收敛速度 | NOT_SUPPORTED | D1-E001 B/C/D 均未过冻结收敛门 |
| D1 C/D 蒸馏改善最终联合指标 | 有范围支持 | 原 G2 PASS；多策略比较未作家族错误率调整，D 的效果量受 seed 1 影响 |
| D1-E002 lag-one 特征能改善频率估计并保护检测/距离 | NOT_SUPPORTED（完整门） | S2 Doppler、range 门通过，低 SNR Pd 门失败；只限该协议 |
| 时间均值池化是 Doppler 误差主因 | INCONCLUSIVE | R1 probe 不支持简单因果解释；S1 也未改善 |
| 多任务持续梯度冲突是主要瓶颈 | INCONCLUSIVE | 只有最终 checkpoint、小批量诊断 |
| 教师低 SNR 全图响应可靠 | NOT_SUPPORTED（受测区间） | R1 teacher 的低 SNR 检测和 Doppler 质量弱，且 E001 蒸馏未改善低 SNR Pd |
| 学生有完整链速度优势 | INCONCLUSIVE | 输入边界、硬件不一致且无完整链计时 |
| D2-A 固定 5% H0 阈值可稳定跨独立主场景迁移 | NOT_SUPPORTED（当前仿真协议） | R3 冻结 B3 阈值 Pfa=0.06464；三次校准及新验证仍未使 T0/T1/T2 全部通过 G2 |
| 归一化可消除 H0 整体幅度尺度敏感性 | SUPPORTED（当前仿真内） | T1/T2 通过 G3 幅度分层与受控 `X,aX` 尺度检查；G2 未通过，因此不等于可靠固定阈值 |
| 三通道 post-Doppler ACE×AMF 能改善当前困难条件教师表现并保护 A/B/C | NOT_SUPPORTED（T001协议） | G1/G2失败；ACE×AMF在 C3/SNR0/CNR20 joint success=0，且A/B/C pooled Pd、joint success、RMSE显著劣于T1 |
| T001 ACE×AMF 软图值得蒸馏 | INCONCLUSIVE（G2前置门失败，未评估） | 按协议停止软响应质量审查，未产生有效soft-map audit或S2学生训练 |
| T1 可作为后续稳定传统教师 | INCONCLUSIVE | G3/G4 通过且 H1 能力强，但 G2 失败；保留候选，不进入教师选择 |
| D2-A-E002 学生能在可辨识开发场景学习任务 | SUPPORTED（当前单 seed 仿真 pilot） | 三臂 G4 通过，A AUC=0.9846、Pd=0.9158；未验证跨 seed 或盲测 |
| 课程顺序提高 joint success | NOT_SUPPORTED（当前 pilot） | B−A 差 −0.1254，配对 CI `[−0.1386,−0.1122]`；未见收敛提前 |
| K2 软响应在课程之外带来增益 | NOT_SUPPORTED（当前 pilot） | C−B 差 +0.0036，配对 CI `[−0.0088,+0.0162]`；未见收敛提前 |
| 当前 TaskStudent 满足所需公共相位/频移等变性 | NOT_SUPPORTED（当前 pilot） | G6 phase agreement 0.943–0.950；最大 frequency-shift residual p95 73.4 Hz |
| 一次公共相位增强可恢复 TaskStudent 跨条件相位一致性 | NOT_SUPPORTED（单 seed 探索诊断） | 后验分层64例/组：冻结学生 agreement 0.916–0.925，S1 0.909；S1还降低Pd与joint success |
| T1可同时稳定整体幅度尺度与全部条件Pfa | NOT_SUPPORTED（R4 mixture） | H0幅度四分位Pfa 0.046–0.052；C3子组Pfa 0.178–0.217 |
| 固定公共相位不变的28通道相干特征可改善该 TaskStudent 的困难条件任务 | NOT_SUPPORTED（当前 E003 候选） | S2 phase agreement 1.0，但 C2/C3 joint-success 相对 S0 差−0.2593，区间完全低于0；C3 Pfa仍超门 |
| 延迟 `{1,4,16}` 相对 lag-1 可提供额外可学习 Doppler 任务收益 | INCONCLUSIVE | 数学响应与频率敏感性通过；没有 lag-1-only matched student 对照，S2 Doppler RMSE在 C2/C3 恶化 |
| E003 的 C2/C3 任务退化主要来自不可辨识性 | INCONCLUSIVE | R2 在有限固定条件下特征增量非退化，但不能代表完整 C3 mixture 或排除28→6投影/优化影响 |
| R7-T物理CUT、独立H0校准/验证及有限cell-Pfa测量链可用 | SUPPORTED（冻结L1 protocol v1.1） | G0–G4通过，86,016个唯一场景；G5有限工作点已测，fixed-CUT family upper仍高于nominal；1e-6未验证。 |
| Raw FFT global fixed threshold可跨当前SNR nuisance稳定迁移 | NOT_SUPPORTED（受测raw FFT L1） | −10/0/+10 dB cell Pfa为0.03060/0/0（1e-2）及0.003088/0/0（1e-3）；pooled mixture掩盖分层失配。 |
| CA-CFAR本地归一化可稳定当前L1 SNR nuisance下的cell Pfa | SUPPORTED（当前L1） | global 1e-2/1e-3分层点值接近nominal；异质杂波、fixed-CUT simultaneous nominal保证及1e-6仍未验证。 |
| 学习式Dense CUT/候选关联可在相同cell-Pfa下改善低SNR Joint | PROPOSED | CA-CFAR −10 dB Pd=0.9927但target-near=0.8989、Joint=0.8208；学习收益未测，建议新truth-only匹配protocol。 |

## 当前主要问题

1. D2-A-R3 的 T1/T2 与 D2-A-T001 的 ACE×AMF 均未通过独立 H0 分层固定阈值门；E003 的 S0/S2 学生 C3 Pfa 也明显超限。
2. E003 S2 证实公共相位不变性可做到接近数值精度，但未保护 C1–C3 估计和联合任务；固定前端、归一化、投影与优化的贡献仍未拆分。
3. 单 seed 学生开发结果不能替代跨训练 seed 或盲测；传统教师的完整任务比较与蒸馏收益也未由 E003 评价。
4. 真实 GMTI、系统级虚警率 `1e-6` 和完整链成本均未验证。

## D2-A-R6-F 完整处理链结果

R6-F v1.0.2已在新独立场景上完成六链开发评价。B（CE-TCN原生检测与估计）相对A（B3+4×FFT）的C2+C3 joint差为`+0.57813`（99%配对CI `[+0.56141,+0.59397]`），但所有链都未通过C3六格familywise Pfa≤0.10绝对门。E（J1-J）也有较强任务结果；C/F在预测候选上的profile-ML Doppler误差严重，D受B3漏检限制。R6-F只产生单seed development证据，不含蒸馏或final blind；范围和限制见[`analysis.md`](../experiments/D2-A-R6/R6-F/analysis.md)及[`metrics.json`](../experiments/D2-A-R6/R6-F/metrics.json)。

## 当前唯一优先任务

**D2-A-R7-U/V 完成后：** 先审计候选教师输出的任务正确性和知识价值，再决定是否值得进行新的知识迁移实验。R7-U/V 的现有证据不支持直接开展 KD：UFFT L3 migration gate失败，V-DPCA低SNR Joint接近零且partial-overlap association为0。新 audit 应在生成数据前冻结独立 H0 CAL/VER 与 H1、truth/teacher输出分离、分层门槛和停止规则；若没有教师同时满足虚警、困难组任务和连续参数保护，则停止当前候选教师分支。audit及后续学生训练均需单独授权；本轮 `Pfa_cell=1e-6` 未验证。

## 后续依赖和阶段决策

- **D2：** 以单因素协议逐步引入可辨识的杂波/弱目标条件；每次扩展另设 gate。
- **D3：** 依赖可靠下游任务，再比较距离压缩前端与原始三通道回波。
- **D4：** 只有任务质量可靠后才测量结构、算子和计算优化。
- **D5：** 同硬件、同输入边界、完整前后处理链；未满足样本量时不声称 `Pfa=1e-6`。

任何新盲测都在模型、数据生成器、阈值、统计门、预算和候选集冻结后生成。新路线不能覆盖旧结果；旧阶段门也不妨碍提出单独登记的新假设。
