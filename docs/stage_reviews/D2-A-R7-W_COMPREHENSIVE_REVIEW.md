# D2-A-R7-W 综合研究审查

- **报告日期：** 2026-11-30
- **工作分支：** `codex/d2-a-r7-w`
- **审查对象：** D2-A-R7-W，覆盖 W0–W5；证据基线为 R7-U/V 冻结结果及其原始归档。
- **内部裁决：REFINE。** 本报告只形成动态路线建议，不修改研究总纲，也不授权新的算法开发、训练、盲测或真实数据实验。

## 第一章：研究背景与核心科学问题

RadarDistill 的长期目标仍是研究物理模型与渐进式知识迁移如何支持可靠的 GMTI 检测、关联和连续参数估计，并在任务质量满足要求后评价完整链效率。总纲 v1.4 的核心研究范围包括检测与参数估计间的关系、教师知识可靠性、学生学习能力、低虚警评价及系统成本。

D2-A-R7-W 的目标是把已有结果的事件语义、U/V 性能边界、传统参考和候选教师资格、历史蒸馏证据放在同一证据链上审查。W 是一个证据闭环，不是新模型实验。没有运行新训练、生成 IQ、模型推理或 GPU、改阈值、重选 checkpoint、启动最终盲测或修改生产链。

最重要的科学问题是：检测、原生格关联和连续估计是否测量同一件事；无杂波下的局部学生收益是否能迁移到静止杂波；部分 DPCA 关联增益能否转成完整任务；历史知识迁移收益是否能支持当前 D2-A 静止杂波蒸馏路线。结果显示这些问题都不能用单一 Pd、Joint 或 pooled Pfa 数字代替。

## 第二章：证据版本、实验数据与审查范围

研究总纲 `docs/RESEARCH_CHARTER.md` v1.4 在本阶段保持不变，审查版本 blob SHA 为 `89f22ae95ee050269f1af21ce2ee44204c9207a2`。U/V 结果基线提交为 `8e56d49cfe55bf1790b74d4ef2546b8a00e815a7`；前置审查请求提交为 `0b0510ce72f8e0b970d65e2cf60a1d6ff76c325c`。固定证据与文件绑定见 [W0 证据清单](../../experiments/D2-A-R7-W/W0/evidence_manifest.json)、[文件库存](../../experiments/D2-A-R7-W/W0/evidence_inventory.csv)和[准备报告](../../experiments/D2-A-R7-W/W0/readiness_report.md)。清单包含185项，184项在提交基线可用；缺少历史 `experiments/D2-A-R7/R7-C/analysis.md`，已记录可追溯替代文件 `docs/research/D2-A-R7_ENGINEERING_REFERENCE.md`，不将缺失文件描述为已复核。

外部 7kg 软件包没有在本阶段构建或运行；R7-C 已有的来源、许可与输入契约问题继续适用。任务背景附件记载了上轮独立审查的 REFINE 结论，但 W0 在仓库内没有找到审查回复正文，因此该背景不作为 U/V 以外的新增实验事实。

W1 从 U5/V3 逐场景记录重算事件四象限和汇总数；W2 从 U6/V2/V3 原始指标、门槛、H0 和训练记录建成 review tables；W3 核对历次传统参考和知识迁移材料；W4 保留 ASSUMPTION_REGISTER 原有57项假设及编号并增加范围限定的 W 复核。所有脚本和紧凑表均在 [experiments/D2-A-R7-W](../../experiments/D2-A-R7-W/)；历史协议、指标、checkpoint、失败尝试和负结果未改写。

### 表A：U/V 主要模型训练与证据来源

| 模型 | 角色 / 参数 | 训练暴露与预算 | 学习率、checkpoint、种子 | 结果绑定与适用范围 |
|---|---|---|---|---|
| U-RawDense | truth-only Raw-IQ Dense TCN；36,165参数 | 51,200训练场景；409,600暴露；12,800更新；有效batch64；8次固定遍历 | 单seed `2026112801`；AdamW cosine计划 `1e-3→1e-5`，冻结horizon 25,600但在12,800停止；best update 9,600 | checkpoint SHA 与U6逐场景结果见 `U6/model_training_information.csv`、`U6/paired_method_differences.csv`；仅L1单seed开发评价 |
| U-FFTDense | truth-only固定FFT特征 Dense CNN；37,345参数 | 同U-RawDense | 同seed和预算；best update 9,600 | 同上；其U6正结果不是等分层Pfa证明 |
| V-FFT-Dense | truth-only匹配Dense读出；37,345参数 | 51,200训练场景；409,600暴露；12,800更新；有效batch64；8遍 | 单seed `202611309000001`；AdamW cosine `1e-3→1e-5`完整计划；best update 11,200 | `V2/v_fft_dense/checkpoint_manifest.json`；V2 pilot checkpoint用于V3独立L3评估 |
| V-DPCA-Dense | truth-only匹配Dense读出；37,345参数 | 与V-FFT-Dense配对，相同场景、暴露、updates和batch | 同seed、初始化、订单与学习率计划；best update 8,000 | `V2/v_dpca_dense/checkpoint_manifest.json`；V3仅支持冻结几何和静止杂波合成条件内结论 |

B0/B1/B3为零参数固定物理方法，不含训练样本、updates或checkpoint。U训练每400步验证一次，最佳模型在9,600步；其 cosine 预定horizon超过实际训练长度。V训练每400步验证、每800步可选择 checkpoint，最优分别在11,200和8,000步；V末端验证 loss 有小幅回升。曲线显示优化/验证状态随更新变化，但单seed固定预算既不能证明收敛充分，也不能证明模型容量或架构上限。学习率计划与训练曲线源见 [U4验证历史](../../experiments/D2-A-R7-UV/U4/U-FFTDense/validation_history.csv)、[V2训练历史](../../experiments/D2-A-R7-UV/V2/v_fft_dense/training_history.csv)及[冻结V1协议](../../experiments/D2-A-R7-UV/V1/protocol.md)。

## 第三章：评价指标定义与语义一致性

W1 登记13项主要指标，逐项列出分子、分母、估计器、漏检和空输出规则，详见[指标语义字典](../research/D2-A-R7-W_METRIC_SEMANTICS.md)及[机器可读注册表](../../experiments/D2-A-R7-W/W1/metric_definition_registry.csv)。任何均值/概率必须随阈值、数据层级和样本分母一起解释。

### 表B：核心指标与包含关系

| 指标 | 定义与分母 | 包含 / 条件关系 | 主要来源 |
|---|---|---|---|
| Any-candidate Pd | H1中存在至少一个过阈值局部峰；分母全部H1 | correct-associated、target-near、Joint均蕴含检测；反向不成立 | `W1/metric_definition_registry.csv`，U5/V3逐场景表 |
| Target-near candidate recall | 存在原生距离误差≤1格且PRF回绕Doppler误差≤20Hz的候选；分母全部H1 | 是候选集合存在性，不保证最高分候选选中 | 同上 |
| Correct-associated Pd | 最高分过阈值离散峰通过原生距离与Doppler门；分母全部H1 | 依赖离散峰位置；和Joint互不包含 | `U5 top_candidate_correct`、V3 `correct_associated` |
| Native cell error | 被选离散峰的距离格与PRF回绕Doppler误差；仅有输出样本 | 与连续估计误差不同；空输出无选中格 | U5/V3逐场景记录 |
| Continuous range / Doppler | R7-T连续细化；Doppler误差按PRF回绕；分母依所报子集 | all-H1 top-score诊断保留漏检的诊断值，不代表空输出时真的发出了参数 | `d2a_r7t.estimate_dense_peak_parameters` 与参数表 |
| Joint success | 有阈值检测，且连续距离误差≤1格、Doppler≤20Hz；分母全部H1 | 蕴含检测；不等价于原生格correct-associated | U5/V3 `joint_success` |
| Null output | 无阈值候选；分母全部H1 | any-candidate的补事件；Joint必失败 | U5/V3 `candidate_count` |
| 检测/near/关联/Joint条件参数误差 | 同一连续估计器，在各事件子集上计算 | 分母分别为对应子集大小；Joint子集受门限截尾 | U5 JSON、V3参数表 |

因此“检测→关联→Joint必然逐级下降”不是本项目实现的指标关系。U5 U-RawDense 在 CPI-Pfa 0.01、−10 dB、N=2,048时，两事件皆成立35，仅关联成立0，仅Joint成立197，两者均不成立1,816；correct-associated为1.71%，Joint为11.33%。这不是必然的程序错误：一个事件检查所选native离散格，另一个检查R7-T连续细化结果。V-DPCA在L3 −10 dB、N=6,144中也出现仅关联438、两者皆有1、仅Joint为0的反向样本构成。历史报告易混表述列在[修订记录](../../experiments/D2-A-R7-W/W1/report_corrections.md)，冻结指标未改。

## 第四章：无杂波 L1 的已有学习能力

U6 的固定CPI-Pfa主端点在合成 L1、−10 dB 下支持一个窄范围的 U-FFTDense 正结果。该结果存在值得保留的统计差异，但其总体阈值没有使各SNR条件虚警相等，不能写成严格相同分层虚警下的优势。

### 表C（面板1）：U6 L1 主端点，CPI-Pfa=0.01，−10 dB，N(H1)=2,048

| 方法 | Correct-associated Pd | Joint | 实际条件CPI-Pfa | All-H1 Range / wrapped-Doppler RMSE | Detected-H1 Range / Doppler RMSE |
|---|---:|---:|---:|---:|---:|
| B0 单通道FFT峰 | 0.16992 | 0.16992 | 0.02802 | 4.702格 / 149.91Hz | 2.484格 / 83.04Hz |
| B1 三通道FFT+CA-CFAR | 0.60156 | 0.60156 | 0.00867 | 4.428格 / 161.73Hz | 1.003格 / 31.20Hz |
| U-RawDense | 0.01709 | 0.11328 | 0.03107 | 8.921格 / 285.94Hz | 4.661格 / 162.17Hz |
| U-FFTDense | 0.71533 | 0.71387 | 0.02609 | 3.502格 / 135.03Hz | 1.144格 / 41.39Hz |

U-FFTDense−B1 的 correct-associated Pd 差为 `+0.11377`，配对95% CI `[+0.09862,+0.12891]`，超过预注册 `+0.02` 主门；Joint差 `+0.11230`，CI `[+0.09717,+0.12793]`。pooled H0 exact区间B1为`[0.00813,0.01071]`、UFFT为`[0.00866,0.01058]`，均覆盖0.01。all-H1 Range和wrapped-Doppler RMSE ratio分别0.79093、0.83488，95%区间上界0.86393、0.90118；0和+10 dB的Joint保护下界也通过冻结规则。

但固定 pooled CPI 阈值下，UFFT在−10/0/+10 dB的条件CPI-Pfa为0.02609/0.00256/0，B1为0.00867/0.00922/0.01019。UFFT pooled资格不代表条件虚警稳定。再者，UFFT的detected-H1参数RMSE在−10 dB高于B1；它的all-H1 top-score诊断更好与检测条件误差更差可以同时成立，因为二者分母不同。U-RawDense相对B0的correct-associated差−0.15283（95% CI `[−0.16993,−0.13671]`），未过任务增益门；负结论限于此实现、seed、预算与协议。

## 第五章：静止杂波 L3 的任务证据

V2是单seed探索pilot，V3才是冻结的独立L3迁移评价。V2 L3重校准CPI-Pfa 0.01下，V-DPCA−B3关联Pd差在−10/0/+10 dB约为+0.071/+0.568/+0.934，但−10 dB Joint差仅约+0.0007；UFFT−B1 −10 dB关联差约+0.0013（95% CI `[0,+0.0033]`），Range RMSE ratio区间上界1.1215。V2只按冻结规则作为pilot，不替代V3独立门。必须把阈值来源分开：V3 `L1_TRANSFER` 将L1阈值用于L3，V3 L3 H0 pooled CPI-Pfa在B1和U-FFTDense均为1.000，故只说明阈值无法直接迁移，不能把对应H1性能当作目标工作点收益。`L2_RECALIBRATED` 在L2 H0-CAL设阈值，L2 H0-VER各12,288 CPI的区间覆盖0.01；但归档没有相应L3 H0-VER来验证L3 H1的L2阈值表现，相关行将Pfa留空并标为`NOT_IN_ARCHIVE`。`L3_RECALIBRATED` 使用V3 L3 H0-CAL定阈值并有独立L3 H0-VER，因此以下表及冻结主门只使用该口径。V2仍是pilot，其L3结果不覆盖V3的冻结门。

以下表在V3 L3重新校准的CPI-Pfa 0.01工作点，将三种场景（separated、near-clutter-edge、partial-overlap）按各6,144个H1/每SNR汇总；Range/Doppler为−10 dB all-H1 top-score诊断。它是限定合成条件的描述性矩阵，不产生新的晋级门；逐场景CI和分母在[972行结果表](../../experiments/D2-A-R7-W/W2/v_results_review.csv)。

### 表C（面板2）：V3 L3 的正确关联、Joint和−10 dB连续参数诊断

| 方法 | Correct-associated Pd（−10 / 0 / +10 dB） | Joint（−10 / 0 / +10 dB） | −10 dB all-H1 Range / Doppler RMSE |
|---|---|---|---|
| B0 | 0 / 0 / 0 | 0 / 0 / 0 | 11.30格 / 269.42Hz |
| B1 | 0 / 0 / 0 | 0 / 0 / 0 | 9.85格 / 272.63Hz |
| B3 | 0.00049 / 0 / 0 | 0 / 0 / 0 | 11.21格 / 270.74Hz |
| U-FFTDense | 0.00033 / 0 / 0 | 0.00033 / 0 / 0 | 10.18格 / 268.47Hz |
| V-FFT-Dense | 0.00635 / 0.21533 / 0.05664 | 0 / 0.00163 / 0.00716 | 8.12格 / 274.47Hz |
| V-DPCA-Dense | 0.07145 / 0.57259 / 0.93587 | 0.00016 / 0.02620 / 0.22770 | 8.99格 / 273.48Hz |

V-DPCA-Dense相对B3在−10/0/+10 dB的correct-associated Pd差为`+0.07096/+0.57259/+0.93587`；相应Joint差为`+0.00016/+0.02620/+0.22770`。−10 dB的关联增益集中在separated（Pd 0.20947、Joint 0），near-clutter-edge关联约0.00488，partial-overlap为0。协议未为该次级机制对比设置单独的 promotion cutoff。因此可报告在当前合成DPCA特征上的局部关联机制证据，不能称其通过完整任务门、具备通用教师资格或解决连续Doppler。

UFFT向L3迁移的V3主门见表D：其低SNR增益接近零，主收益和Range保护未通过。不能用V-DPCA的次级局部增益覆盖UFFT冻结主门失败，也不能把V2 pilot与V3独立评价混成同一估计。

### 表D：冻结阶段门与实际结果

| 冻结门 | 规则 / 结果 | 状态 | 解释与来源 |
|---|---|---|---|
| U6 UFFT主收益 | −10 dB correct-associated差≥+0.02且paired CI下界>0；实测+0.11377 `[+0.09862,+0.12891]` | PASS | 限单seed L1 CPI-Pfa工作点；`U6/paired_method_differences.csv` |
| U6 pooled H0 | B1及UFFT exact区间覆盖0.01 | PASS | pooled不等于条件SNR稳定；`U6/h0_false_alarm_capability.csv` |
| U6参数保护 | all-H1 Range/Doppler ratio CI上界≤1.10；0.86393/0.90118 | PASS | detected-H1条件误差另有分母；`U6/paired_method_differences.csv` |
| U6高SNR Joint保护 | 0、+10 dB差值CI下界≥−0.02 | PASS | 差值+0.01172/+0.00928；`U6/paired_method_differences.csv` |
| U6 RawDense主门 | RawDense−B0正确关联差−0.15283，CI `[−0.16993,−0.13671]` | FAIL | 只停止该实现/seed/协议；不外推全部Raw-IQ方法 |
| V3 UFFT主收益 | L3重校准、−10 dB差≥+0.02且CI下界>0；实测+0.000326 `[0,+0.000814]` | FAIL | 主端点点值和区间要求均未达标；`V3/h1_development_metrics.json` |
| V3 pooled H0 | B1 `[0.005161,0.013453]`；UFFT `[0.006729,0.013585]`均覆盖0.01 | PASS | 不推出9个条件格稳定；`V3/h0_verification.json` |
| V3 Range保护 | all-H1 Range RMSE ratio CI上界≤1.10；实测1.10866 | FAIL | 点估计1.09740；`V3/h1_development_metrics.json` |
| V3 Doppler保护 | wrapped-Doppler ratio上界≤1.10；实测0.99752 | PASS | 不能抵消主收益/Range失败 |
| V3 Joint保护 | 0/+10 dB差值CI下界≥−0.02；两格[0,0] | PASS | 两个端点在地板附近；不代表有增益 |
| V3整体迁移门 | 所有冻结主门和保护门均需通过 | FAIL | 主收益与Range失败；保持整体FAIL，不调阈值或模型 |
| V3 DPCA机制比较 | 协议未设独立数值晋级门 | NOT A FROZEN GATE | 只报告条件关联机制；不得标记门通过 |

完整门控行、精确数值及源路径见[W2冻结门核对表](../../experiments/D2-A-R7-W/W2/frozen_gate_review.csv)。

## 第六章：低虚警评价与统计资格

CPI-any-event Pfa与单CUT cell-Pfa拥有不同的事件空间；pooled点位或区间覆盖也不证明分层稳定。W2保留U/V每个工作点、方法与验证层级的统计，含H0数量、有效CUT、条件/pooled结果、随机CUT及固定CUT摘要，见[虚警证据表](../../experiments/D2-A-R7-W/W2/false_alarm_evidence_status.csv)。

### 表E：虚警统计的适用边界

| 证据 | 实际结果 | 资格结论 |
|---|---|---|
| U6 CPI-Pfa=0.01 pooled H0 | B1 `0.009359`，exact95%CI `[0.008133,0.010711]`；UFFT `0.009552`，`[0.008657,0.010579]` | 两者覆盖pooled目标；不能推出条件SNR一致 |
| U6固定CPI阈值条件Pfa | UFFT −10/0/+10 dB=`0.02609/0.00256/0`；B1=`0.00867/0.00922/0.01019` | 明确存在条件差异 |
| U6 cell-Pfa工作点 | 98,304个H0、3,120 CUT/CPI时B1 pooled cell-Pfa约0.01，但CPI事件Pfa=1.000；UFFT pooled cell-Pfa 0.01003，CPI事件Pfa 0.507；目标cell-Pfa 0.001时事件Pfa分别约0.958/0.452 | 单cell目标不能替代CPI操作资格；单CPI有多CUT机会产生虚警 |
| V3 L3 CPI-Pfa=0.01 pooled H0 | B1 exact95%CI `[0.005161,0.013453]`；UFFT `[0.006729,0.013585]`；DPCA `[0.006253,0.014907]` | pooled区间覆盖0.01；并不证明9个条件格稳定 |
| V3 L3条件CPI-Pfa | UFFT范围0–0.02563；DPCA范围0.00537–0.01880 | 条件Pfa仍异质；V2 L2 H0不能替代缺失的L3验证 |
| CUT数量与层级 | V3 L3 H0-VER 36,864 CPI，3,120或4,160个有效CUT/CPI，pooled 115,015,680或153,354,240个CUT；U6对应pooled CUT数在306,708,480量级 | CUT相关性、固定CUT家族和随机CUT分布需单独说明；CUT数不等于独立CPI数 |
| `Pfa_cell=1e-6` | 没有匹配的正式独立资格验证 | **NOT_VERIFIED**；本轮不外推、不补作资格结论 |

V3方法 score+post 计时约0.282–1.150 ms/CPI，只覆盖评分、阈值/候选和H1参数后处理；排除共享数据生成、磁盘I/O及完整系统链。它不是部署时延或全链成本证据。来源为 [`V3/runtime_cost_table.csv`](../../experiments/D2-A-R7-UV/V3/runtime_cost_table.csv)。

## 第七章：传统参考、物理前端和教师资格

W3将“参考方法可比较”“物理组件正确”“输出携带可靠任务知识”和“学生因知识而获益”分开判断。逐候选结果见[教师资格矩阵](../../experiments/D2-A-R7-W/W3/teacher_qualification_matrix.csv)、[参考适用性表](../../experiments/D2-A-R7-W/W3/reference_applicability.csv)与[研究总结](../research/D2-A-R7-W_TEACHER_EVIDENCE_AND_QUALIFICATION.md)。

### 表F：传统参考与候选教师资格摘要

| 方法 / 来源 | 已验证部分 | 不可据此推断 | 当前资格 |
|---|---|---|---|
| FFT、CA-CFAR、B0/B1 | 在指定合成L0/L1及U/V协议中的匹配物理参考；R7-D可作无杂波比较 | 不覆盖所有复杂杂波、cell级低虚警或现代工程系统；profile不同则非同一工作点 | 传统参考，不是知识教师 |
| Profile-ML及插值估计 | R7-D作为连续参数参考；profile-ML每SNR预定256 H1 | 无检测门，不能单独排名完整Pd/Joint | 参数估计参考 |
| DPCA、B3 | R7-B在声明合成共址发射几何中支持公式/数值；V3 B3作冻结物理基线 | 噪声差分功率增加3.010dB；不等于任务检测或可靠教师 | 固定物理组件/传统基线 |
| U-FFTDense | L1通过窄范围主收益与部分参数/Joint保护 | 条件Pfa偏移且L3迁移失败；truth-only无软知识评价 | 学生，不是教师 |
| V-FFT-Dense / V-DPCA-Dense | 匹配truth-only学生；DPCA有场景依赖的关联收益 | 低SNR Joint近零；无独立知识可靠性和教学对照 | 学生，不是教师 |
| R3 T1/T2 | 可辨识H1中有任务信号 | 固定阈值G2失败 | 未合格候选 |
| R5-C K1/K3/K2-local、R6-G K3 | 部分软图质量证据、匹配教学对照 | 难例质量不足，学生收益门未过，C3虚警失败 | 停止当前内容/时机分支 |
| T001 ACE×AMF | 记录了固定候选和前置门 | G1/G2失败后G3、软图质量、学生迁移未运行 | 候选停止；知识质量NOT_EVALUATED |
| D1 APX15DopplerTeacher | D1单目标AWGN中C/D有final-blind J正证据 | 非完整APX15生产链；D1 G3失败；不能外推D2-A静止杂波 | 窄范围历史正例，不是当前域合格教师 |
| 外部7kg工程包 | 只有来源调查/历史工程参考 | W未构建运行；输入契约和许可/来源不匹配 | 不可比较、不具教师资格 |

截至W3，当前D2-A静止杂波域没有候选完成“独立H0运行资格 + 困难子组任务及连续参数保护 + 软知识质量 + 匹配学生迁移增益”的完整证据链。传统基线也不是强到能代表所有现实系统的方法；因此相对B1/B3的局部收益不能表述为超越强传统方法的一般结论。

## 第八章：历史知识蒸馏证据

### 表G：已运行KD或知识候选研究

| 证据 | 匹配对照与结果 | 解释范围 |
|---|---|---|
| D1-E001 | C（truth+teacher）ΔJ=`−0.00013472`，95%CI `[−0.00025944,−0.00000810]`；D progressive ΔJ=`−0.00086207`，CI `[−0.00214046,−0.00004611]`；两策略均3/3 seeds同向 | 唯一窄范围final-blind正例；D均值约7.6%，主要受seed1影响；未证明加速，D1 G3未通过；只为单目标AWGN子链 |
| D2-A-E002 K2 | 匹配C−B Joint `+0.0036`，95%CI `[−0.0088,+0.0162]`；难格定位4.71%；H0最差分层保护失败 | 单seed开发pilot，没有G5学生收益信号，不外推所有KD |
| R5-C teaching | T1−T0 Joint `−0.01042` `[−0.01849,−0.00208]`；T2−T0 `−0.01380` `[−0.02292,−0.00391]`；C3 Pfa 0.182–0.203 | 当前K3/K2-local教学分支停止；T3是真值辅助，不是KD |
| R6-G | T1−T0 Joint `−0.00130` `[−0.00781,+0.00521]`；T1低于truth-assisted T3；难格定位4.88%，C3六格门失败 | 当前K3/CE-TCN/seed707配置不支持额外教师收益；51,200 updates不证明收敛 |
| T001 | G1/G2未过后无软图评价、无S2 | 教师任务候选失败；知识质量本身未评估，KD假设仍未决 |
| R7-U/V | truth-only模型，无教师臂 | 未运行KD，不能作为蒸馏正证或反证 |

这些证据支持“教师质量与知识形态需要逐域验证”的研究假设，不支持把KD作为当前无条件主线。D1结果保留为受限例外；它不提供当前D2-A教师资格。完整源索引见[历史KD证据表](../../experiments/D2-A-R7-W/W3/historical_kd_evidence.csv)。

## 第九章：研究假设、创新性与博士课题方向

W4在[57项假设矩阵](../../experiments/D2-A-R7-W/W4/hypothesis_evidence_matrix.csv)中保留原始编号、证据和适用范围；重点状态见[假设再评估摘要](../research/D2-A-R7-W_HYPOTHESIS_REASSESSMENT.md)。

### 表H：与本阶段最相关的假设状态

| 假设 | W状态 | 支持 / 反证与适用范围 |
|---|---|---|
| H-KD-001 | SUPPORTED（限D1） | D1-E001冻结规则下C/D通过；当前D2-A无转移复制 |
| H-KD-002 | PROPOSED | 未有匹配学生证据证明局部响应优于全图 |
| H-U1 | NOT_SUPPORTED（当前实现） | RawDense L1主任务门失败，不外推所有raw-IQ架构 |
| H-U2 | PARTIAL | UFFT L1主门通过；条件虚警偏移且V3 L3迁移/Range保护失败 |
| H-V1 | PARTIAL | L1有Joint收益；L3低SNR关联增益没有转成Joint |
| H-V2 | PARTIAL | DPCA特定L3条件有关联改善，分层Pfa、重叠格及低SNR Joint限制普遍性 |
| H-R7B-001 | SUPPORTED（合成几何内） | DPCA物理组件证据成立，未证明真实几何或教师资格 |
| H-R7S-003 / H-TEACH-R6G-001 | NOT_SUPPORTED（受测配置） | K3/K2-local质量或教学收益未通过当前任务门 |
| H-TEACH-D2-001 / H-KD-D2-002 | 候选NOT_SUPPORTED / 知识假设INCONCLUSIVE | T001门失败，但未检验soft-map质量，不能把未运行当负结果 |
| H-CLUTTER-002 | NOT_SUPPORTED（当前合取门） | pooled区间覆盖不能证明分层阈值稳定 |
| H-EFF-001 | INCONCLUSIVE | 无同硬件、同输入边界的完整链成本数据 |

### 表I：A/B/C/D研究方向比较

| 方向 | 当前证据与贡献 | 主要风险 / 未决问题 | 路线判断 |
|---|---|---|---|
| A 继续当前端到端候选 | 有L1 UFFT局部正结果，也有RawDense和迁移负结果 | 不能泛化学生优于物理参考；扩架构有重复与遗漏条件Pfa风险 | 停止已失败候选；不因单模型失败否定所有学习方法 |
| B 物理前端与学习读出 | R7-B DPCA组件正确性与V-DPCA局部关联结果可形成受限机制证据 | 完整Joint、连续Doppler、重叠条件和端到端因果贡献不足 | 保留为可证伪机制假设；不延长当前V-A实验 |
| C 教师资格/KD主线 | D1窄正例；D2-A多项K2/K3没有稳定收益 | 当前域无合格教师；继续搜索权重、时机、可靠性容易重复 | 暂停为当前实验主线；历史假设保留 |
| D 能力边界、评价语义和适用性 | 多阶段原始结果可支持关于事件定义、门槛、迁移边界和教师资格的系统说明 | 综合论文的新颖性与影响力尚未证明，避免把回顾性归纳包装成新算法 | 作为当前证据叙事优先提交独立审查 |

对总纲Q1–Q10的逐题结论在[方向决策记录](../research/D2-A-R7-W_RESEARCH_DIRECTION_DECISION.md)中：Q1仅D1窄范围支持；Q2局部/全图知识优劣未决；Q3无内部机制证据；Q4物理正确与任务合格已区分但因果贡献未识别；Q5原始回波迁移未推进；Q6低SNR关联与连续参数的差距未解；Q7完整链成本未测；Q8真实系统保留/替代边界未定；Q9建立了困难知识质量到学生终点的审计链但当前正例不足；Q10缺少多seed与单因素预算/架构因果比较。

因此方向D当前最符合证据，但其科研新颖性须外部审查。可以严谨主张的贡献材料包括：评价事件并不构成线性漏斗；pooled Pfa与条件Pfa并非同一资格；L1有限收益未通过冻结L3迁移门；DPCA association和Joint出现分离；当前候选教师缺少完整资格链。不能据此主张真实平台可部署、达到`1e-6`、全面超过强传统方法、普遍KD有效或已识别架构上限。

## 第十章：裁决、路线更新与证据缺口

### 表J：尚待解决的问题、最小可证伪条件与停止规则

| 问题 / 缺口 | 当前证据状态 | 若另行授权，最小可证伪方案 | 停止或改变判断的证据 |
|---|---|---|---|
| 独立确认方向D是否构成新颖科研贡献 | 现有证据可追溯，但综合性贡献未获外部判定 | 先由独立审查者核对总纲、协议、指标、证据矩阵及论文定位；未获认可前不追加实验 | 若核心发现只是跨实验条件下的报告拼接，或指标/门无法复核，应收缩论文主张 |
| DPCA局部关联优势能否稳定成为低SNR完整任务收益 | 单seed V3的分场景关联结果；−10dB Joint近零 | 如未来被授权，冻结一个独立训练seed、匹配V-FFT/B3、独立H0 CAL/VER与难格H1；预先锁定Joint、连续参数和条件Pfa主门 | 只有关联增益复现且H0、Range/Doppler和困难格保护均通过才支持；主门或任一关键保护失败即停止该参数化 |
| 当前域是否存在合格教师 | W3完整证据链缺失 | 先取得独立H0运行资格、难格任务/连续参数保护和软图质量，再决定是否值得设置学生臂 | 任何教师层级失败即停止进入KD；不能用response-quality代替任务保护 |
| 低虚警与实际系统资格 | CPI/cell统计分开；`Pfa_cell=1e-6`未验证；无全链计时 | 只有单独授权并冻结样本量、CUT相关结构、全链边界及独立验证后再研究 | 样本量或验证层级不足时持续标记NOT_VERIFIED；不得外推或以分数前向时间替代系统成本 |
| raw echo迁移与真实几何 | 外部包未运行、输入不匹配；W没有真实数据 | 先解决来源、许可、输入定义和物理适用性，再另行设计最小可辨识问题 | 无可复核输入契约或不可合法复用时停止该外部包分支 |

本阶段内部裁决为 **REFINE**：保留研究总纲v1.4，当前证据叙事优先采用方向D；B作为受限机制假设保留；C暂停为实验主线；U-RawDense、当前UFFT→L3、R5-C K3/K2-local、R6-G K3和T001 ACE×AMF等已测候选按其冻结结果停止。保留D1-E001窄范围蒸馏正例、U-FFTDense L1局部正结果、V-DPCA局部关联结果和R7-B物理组件结果，不扩大其适用范围。

动态文件已按W证据更新：[当前状态](../CURRENT_STATUS.md)、[研究路线图](../RESEARCH_ROADMAP.md)、[假设登记](../research/ASSUMPTION_REGISTER.md)、[progress](../progress.md)、[decisions](../decisions.md)。研究总纲未改。后续独立审查请求将在本结果包提交后单独固定该提交SHA；独立审查不能被本内部裁决替代。
