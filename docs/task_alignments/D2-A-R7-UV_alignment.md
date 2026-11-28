# D2-A-R7-U/V 对齐索引

用户授权本分支执行完整的 R7-U 和结果驱动的单一 R7-V 路线。研究问题、证据、优先理由、决策影响、替代方案、成功/失败含义和停止条件已在实验目录的 U0/alignment.md 中逐项记录。冻结协议为 experiments/D2-A-R7-UV/master_protocol.md；研究总纲 v1.4 保持只读。

## U1 执行证据

- **目标与问题：** 在不查看模型性能的前提下，固定 L1 独立 split/scene 身份并为 truth-only 训练生成可重放标签。
- **证据：** [`U1/analysis.md`](../../experiments/D2-A-R7-UV/U1/analysis.md)、[`scene_manifest.json`](../../experiments/D2-A-R7-UV/U1/scene_manifest.json)、[`split_audit.json`](../../experiments/D2-A-R7-UV/U1/split_audit.json) 和 [`data_distribution.csv`](../../experiments/D2-A-R7-UV/U1/data_distribution.csv)；258,952 个唯一 ID，历史文本 692 文件/445,854,061 bytes，86,679 个种子值与1,562,616个历史 scene ID 均零碰撞。
- **协议修订：** v1.0 在任何正式样本生成前修订为 v1.1，固定独立速度子流索引、扫描范围、真值字段和丢弃杂波的内存配置；不改样本量、模型、预算、阈值或决策门。依据与停止条件见 [`U1/protocol_amendment.md`](../../experiments/D2-A-R7-UV/U1/protocol_amendment.md)。
- **当前影响：** 只确认数据身份、truth 元数据和共同噪声生成接口；没有模型/性能证据，因此 H-U1/H-U2 仍为 PROPOSED。下一步按冻结接口实现 Raw-IQ/FFT Dense 与 truth-only loss，再执行 U3。

## U2 执行证据

- **实现：** [`U2/implementation_report.md`](../../experiments/D2-A-R7-UV/U2/implementation_report.md)及`src/radardistill/students/d2a_r7uv.py`、`src/radardistill/training/d2a_r7uv.py`。RawDense/FFTDense分别36,165/37,345可训练参数，结构、输入通道顺序、FFT边界和损失已按v1.2固定。
- **真值隔离：** 模型只接收IQ或其固定FFT功率；连续range/Doppler真值只生成离散CUT标签并进入loss。没有教师、SNR或Oracle目标位置输入。
- **验证状态：** U1/U2针对测试14项通过；这是实现证据，不是模型学习结果。继续U3物理、梯度、checkpoint及16场景过拟合门；仍无研究性能结论。

## U3 执行证据

- **目标与问题：** 验证两种冻结truth-only Dense实现能在注册训练场景上学习，并确认生成器重放、梯度、物理坐标与checkpoint链可复核。
- **证据：** [`U3/analysis.md`](../../experiments/D2-A-R7-UV/U3/analysis.md)、[`metrics.json`](../../experiments/D2-A-R7-UV/U3/metrics.json)、[`environment.json`](../../experiments/D2-A-R7-UV/U3/environment.json)；先完整生成32场景匹配U1真值，再固定取前16场景，200 updates后RawDense/FFTDense loss降幅99.803%/99.780%，目标CUT分数均高于配对H0，目标背景margin上升；19项针对测试通过。
- **替代解释与边界：** 固定场景重复50遍只说明可拟合，不证明独立泛化、低虚警或实际检测收益。CPU用于U3工程小运行，不满足U4正式训练。
- **当前影响：** U3工程门PASS，H-U1/H-U2仍为PROPOSED。U3后的未提权probe受沙箱设备流权限限制。U4提权preflight已验证AISAR RTX 3050 Laptop `cuda:0`、driver与Torch；正式训练尚未开始，不能静默回退CPU。

## U4 训练前协议澄清

- **问题：** 初始12,800更新与可能延长至25,600之间未固定cosine scheduler总horizon。
- **证据/决定：** 正式训练和曲线查看前冻结总horizon为25,600；若初始预算后停止则报告12,800处实际lr，若extension触发则双方无重启继续原曲线。
- **替代与影响：** 不在extension时重启cosine，避免validation结果决定scheduler形状；不变更更新预算、extension门、模型或U5判据。详见[`U4/protocol_amendment.md`](../../experiments/D2-A-R7-UV/U4/protocol_amendment.md)及[`protocol_amendment_v1.6.md`](../../experiments/D2-A-R7-UV/U4/protocol_amendment_v1.6.md)。

## U4 正式训练完成

- **目标与协议：** 同场景、同顺序、FP32 truth-only训练两个Dense学生；按v1.6冻结的RTX 3050 Laptop `cuda:0`、初始化/遍历seed、cosine horizon、有效batch、更新及checkpoint规则执行。
- **执行证据：** 两模型顺序完成各12,800 updates、409,600 paired-scene exposures、8遍51,200对训练集；有效batch64、microbatch32，无OOM回退。best validation均为update9,600；相对median improvement −3.054%/−0.477%，未触发>1%延长门。完整曲线、summary与checkpoint SHA-256见[`U4/analysis.md`](../../experiments/D2-A-R7-UV/U4/analysis.md)和[`checkpoint_manifest.json`](../../experiments/D2-A-R7-UV/U4/checkpoint_manifest.json)。
- **影响与停止：** 这只是单seed truth-only训练/validation证据，不支持U5任务性能、架构上限或普遍收敛结论；H-U1/H-U2仍PROPOSED。U5固定使用best update9,600 checkpoint，阈值只在H0-CAL拟合，不回调H0-VER/H1-DEV。

## U5 独立评价协议冻结

- **目标与科学问题：** 用U1独立L1数据判断truth-only Dense学生能否在真实测得的固定cell/CPI虚警工作点改善目标关联检测，同时通过同一传统FFT局部精估计器衡量Range、Doppler与Joint结果。主要比较身份沿用U0冻结的U-FFTDense−B1、U-RawDense−B0。
- **当前证据/优先理由：** U4的best validation checkpoints和唯一延长决定已完成；U4本身不含检测性能证据。用户授权将U5作为整条路线核心实验，必须使用独立H0-CAL阈值再测H0-VER/H1-DEV。
- **冻结内容：** [`U5/protocol_amendment_v1.6.md`](../../experiments/D2-A-R7-UV/U5/protocol_amendment_v1.6.md)冻结四个方法、三种阈值模式、strict>与R7-T local peak tie处理、目标关联/参数估计、分层统计和全配对bootstrap；阈值只能来自CAL，VER/H1不回调。操作种子同步记入master config。
- **实现与替代：** [`U5/implementation_report.md`](../../experiments/D2-A-R7-UV/U5/implementation_report.md)和U5 runner采用batch向量化R7-T基线，以保留全部注册样本并做R7-T逐场景parity gate；仍保留相同IQ边界、原有效CUT mask和传统估计器。临时保存校准分数仅供higher-order-statistic计算，CAL阈值落盘后删除，不缓存IQ。
- **成功/失败含义：** 成功门和停止条件沿用master protocol及decision_rules；单seed结果只作本研究范围的探索性证据。若parity、身份/真值重放或统计一致性失败，停止U5正式评分并保留故障证据，不从VER/H1选替代阈值或模型。
- **当前状态：** operational protocol和runner已冻结；截至此记录尚未生成、检查或校准任何U5 CAL/VER/H1评分。正式评价按CAL→VER→H1顺序执行。


## U6 能力综合与 V0 唯一路线选择

- **研究问题/目标：** 判断R7-U Dense CUT候选能否在相同冻结统计口径下改善低SNR关联检测，是否保住连续参数与Joint，并据预注册树选择唯一V路线。
- **证据：** 六张U6表、十张图及正式综合分析位于 experiments/D2-A-R7-UV/U6/；所有表由 U5 H0-VER/H1-DEV及 U4训练、U5 runtime/threshold产物构建。工作点、配对分母、区间和图的限制见 U6/RESEARCH_REVIEW.md。
- **关键裁决证据：** U-FFTDense−B1在pooled CPI-Pfa 0.01、−10dB的正确关联Pd差+0.11377（配对95% CI [+0.09862,+0.12891]）；pooled exact H0区间[0.008657,0.010579]覆盖0.01；all-H1 Range/Doppler RMSE比区间上界分别0.86393/0.90118；其他SNR Joint门通过。RawDense−B0主差为负且区间完全小于0。
- **重要替代解释/限制：** U-FFTDense的−10dB条件H0 CPI-Pfa 0.02609，说明pooled qualification掩盖SNR条件偏移；all-H1 top-score参数误差不是thresholded detection subset误差。仅单训练seed和一个L1开发集，不构成blind、跨seed或普遍架构结论。
- **优先理由与V0：** 冻结决策树进入情况A，唯一选择V-A；在保留B0/B1的同时把R7-B审计过的DPCA+FFT作为需要新校准的物理参考，并测试相同DPCA输入下的学习dense读出。R7-B不提供detector threshold/Pd资格。
- **V1成功/失败含义及停止：** 用全新V2/V3 seed/scene身份与独立H0 CAL/VER/H1，覆盖L2静止杂波、L3 separated/near_clutter_edge/partial_overlap；分别报告U1 L1阈值迁移和L3重新校准。若收益、虚警或参数/Joint保护失败，则停止该候选并保留负结果；不改U5门、不扩第二机制。V数据生成前完成身份重扫及protocol冻结。

## V1 冻结记录

- **研究问题/假设：** V-A检验已支持的L1 U-FFTDense收益能否迁移至独立静止杂波L2/L3，并分辨DPCA物理算子与匹配学习读出的任务增量；H-V2仍是待验证假设。
- **依据与优先理由：** U6/V0冻结规则唯一选中V-A。identity builder扫描base commit下740个tracked文本文件，审计95,049个历史seed和1,821,568个历史scene ID；251,272个planned ID、7,853个generator batch seeds与历史及split之间均零冲突。
- **实现证据：** protocol/config、模型与runner及直接依赖均冻结哈希；训练候选、source physics parity、matched initialization、H0/H1独立split、CAL-only阈值与V3迁移/参数/Joint门已绑定。AISAR RTX 3050 Laptop `cuda:0` no-data preflight通过，实际GPU forward输出shape正确且matched initialization parity成立。首次runner bookkeeping failure在无数据时被发现、修复并保留；完整报告与preflight evidence见[`V1/implementation_report.md`](../../experiments/D2-A-R7-UV/V1/implementation_report.md)。
- **成功/失败含义：** V1只表示身份和协议工程门通过，不是性能结果。未来V3通过仅支持本冻结方法、数据和条件下的迁移；未通过则停止当前V-A，不否定所有物理学习架构，也不追加第二机制。
- **决策影响/替代方案/停止条件：** 保留B0/B1和独立校准的B3参考，执行V2两臂匹配pilot，再按V1执行V3一次；不重开V-B/C/D，不改变U5阈值或保护门。CUDA、pair、身份、parity、checkpoint SHA或count错误时停止正式评分，留存故障证据。

## V3 独立 L2/L3 gate 与停止决定

- **目标与预注册问题：** 用新scene IDs、独立 H0-CAL/H0-VER/H1-DEV 判断 L1 U-FFTDense 迁移至 L3 static clutter，并报告匹配 V-DPCA/V-FFT mechanism 对照。沿用 V1 protocol 的 L3 recalibrated CPI-Pfa 0.01 primary gate、paired H1 scene bootstrap、all-H1 参数 ratio 与 0/+10 dB Joint 保护；不改变门槛。
- **工程证据：** V3 attempt 01 在 `/tmp` exact-score memmap 写入时 SIGBUS 中断，原始 owner metadata 保存且未形成阈值/VER/H1结果；存储 amendment 01 改用 ext4 scratch 后按相同身份/checkpoint/protocol 从 CAL batch 1 重放。summary validation 记录 H0-CAL 49,152、H0-VER 49,152、H1-DEV 18,432；B0/B3 map parity、B0/B1基线和样本计数通过。IQ未持久化，scratch owner-scoped清理。
- **主要证据与门：** UFFT−B1在L3 recalibrated −10 dB correct-associated Pd差`+0.000326`（95% CI `[0,+0.000814]`），低于`+0.02`且CI下界未大于0；all-H1 Range RMSE ratio `1.09740`（95% CI上界`1.10866`）超过1.10。H0 exact pooled interval包含0.01、Doppler ratio保护通过、其他SNR Joint保护点差为0，但不补偿主端点与range guard失败。按冻结规则 V3 migration gate **FAIL**，停止当前UFFT→clutter路线。
- **次级机制证据/替代解释：** V-DPCA-Dense相对B3和同预算V-FFT Dense的正确关联Pd有正paired差；−10 dB宏平均 association为0.07145而Joint仅0.000163，partial-overlap association为0，separated场景贡献主要优势。该次级比较无独立promotion cutoff，报告为部分机制证据，不改写为通过未定义的总体gate。
- **决策影响与停止：** 保留 V-DPCA 的有限检测增益与低SNR参数/Joint失败；不追加 V-A 模型、seed、阈值、KD或blind，不改变总纲。完整层级数据和解读见[`V3/analysis.md`](../../experiments/D2-A-R7-UV/V3/analysis.md)。

## V4 综合报告与整条路线收尾

- **目标：** 合并 U/V 的实际训练、H0/H1、连续参数、配对区间和成本证据，形成可审查的五张表、15幅真实数据图和十章综合科研报告。
- **结果与可复核性：** [`V4/summary_validation.json`](../../experiments/D2-A-R7-UV/V4/summary_validation.json)状态passed，表A/B/C/D/E分别22/522/522/10/4行；V3 scene表110,592行。表C按all-H1/detected/near/associated/Joint区分分母，所有图都有明确阈值/工作负载/示例选择边界。正式报告见[`D2-A-R7-UV综合报告`](../../docs/stage_reviews/D2-A-R7-UV_COMPREHENSIVE_REVIEW.md)。
- **研究决策：** 内部建议REFINE总体路线；R7-U/V结果不证明蒸馏收益。下一建议工作为pre-KD teacher-output correctness/knowledge-value audit，须另行授权与冻结协议；报告明确不存在外部审查裁决、final blind、真实回波或`Pfa_cell=10⁻⁶`结论。
- **停止条件与范围：** 完成结果提交、再生成唯一最终ChatGPT请求并单独提交到用户授权分支。除该请求封装外，本路线不启动新的训练/实验；保持`docs/RESEARCH_CHARTER.md` v1.4不变，保留失败尝试与历史负结果。
