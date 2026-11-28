# D2-A-R7-U/V 总体实验协议

**实验 ID：** D2-A-R7-UV
**协议版本：** 1.6，U4训练种子与样本顺序预冻结
**冻结日期：** 2026-11-28
**研究总纲：** docs/RESEARCH_CHARTER.md v1.4，只读
**授权目标 SHA-256：** c50e80085d5b05fe5038ee496b7fb7367d57c2e7e615e7e8b71e49750e90ae65

## 1. 研究问题与假设

在 R7-T 建立的物理 CUT 与独立 H0 统计接口上，检验 truth-only 学习式 Dense CUT 分数能否在匹配虚警工作点下改善目标关联检测，并保留传统连续参数精估计基线。映射总纲 Q3/Q4/Q6/Q7/Q8/Q9/Q10。

- H-U1：L1 无杂波复 AWGN 中，保留慢时间信息的 Raw-IQ Dense TCN 可能学得有任务价值的 Dense CUT 检测统计。
- H-U2：固定物理 FFT 表示可能比直接复 IQ 更容易学习有效 Dense CUT 统计。
- H-V1：学习检测与传统连续参数精估计组合可能改善完整联合任务。
- H-V2：学习检测可能迁移或不能迁移到静止杂波 L2/L3；虚警失稳和可辨识边界须单独测量。

这些是假设，不预设 AI 胜过传统方法。无教师响应、KD、final blind、真实回波或 1e-6 正式资格实验。

## 2. R7-T 继承与方法

基线为 R7-T 结果提交 a00ca0ba58bc0a2d2056873e9533fa10f3e65edf，继承于 final-review 提交 6942b3d5eefcd73cce496ca831f4bf19d1f90ac2。CUT 为未零填充 130×32 原生 RD 网格，顺序 [Doppler, range]。B0 对应 R7-T B1_FFT_DENSE：通道内慢时间 FFT 功率非相干求和，4,160 有效 CUT。B1 对应 B1_CA_CFAR_DENSE：9×17 外窗减 3×3 guard，144 训练单元、3,120 有效 CUT。Doppler 周期回绕，range 不回绕，比较规则为严格 score > threshold。R7-T 实现和结果不可修改，U 使用新独立数据重新校准阈值。

U 方法固定为 U-RawDense、U-FFTDense。主要配对为 U-FFTDense−B1 与 U-RawDense−B0，另报两学生互比及所有交叉对照。

## 3. U1：L1 数据与身份

沿用 experiments/D2-A-E001/config.yaml 的三通道、130脉冲、32距离单元、PRF 1300 Hz、separated 单目标几何与 D2-A 配对生成器。L1 输出中精确丢弃模拟杂波；H0=纯噪声，H1=同噪声+目标。目标速度子流固定为 `default_rng(SeedSequence(batch_seed).spawn(4)[3])`，每批均匀抽样 [-15,15] m/s；训练/验证 SNR 顺序分别由 root `2026112802` / `2026112803` 随机打乱。其他 nuisance 沿用来源配置。生成器的 background/noise/target 子流独立；因杂波被丢弃，运行时仅将内存配置的 `clutter.scatterer_count` 设为1，E001源配置文件不变，noise与target结果保持相同。保留并报告潜在目标幅度对 H0 噪声尺度的影响，不输入模型/阈值。训练/验证与 H1 Development 逐基础场景记录 H1 连续距离、PRF回绕Doppler、径向速度；H1 Development 另记录方位、幅度、初相和noise_power。H0 CAL/VER 只记录H0身份、SNR和seed，不记录潜在目标真值。

SNR 固定 -10/0/10 dB：

| Split | 基础场景 | SNR 分配 | 用途 |
|---|---:|---:|---|
| Train | 51,200 对 | 17,067 / 17,067 / 17,066 | 真值监督训练 |
| Validation | 5,000 对 | 1,667 / 1,667 / 1,666 | 损失与 checkpoint |
| H0 Calibration | 98,304 CPI | 每条件 32,768 | 唯一阈值来源 |
| H0 Verification | 98,304 CPI | 每条件 32,768 | 一次性独立测量 |
| H1 Development | 6,144 CPI | 每条件 2,048 | 同场景方法比较 |

Train/Validation 每批 32 对基础场景，同一组同时提供32 H0和32 H1，optimizer effective batch=64。模型共享场景身份、顺序和随机扰动。没有完整 IQ 缓存，按 seed manifest 流式重放。训练/验证为三条件平衡混合；CAL/VER/H1 按 SNR 分块。scene ID 模板为 d2a-scene-{batch_seed}-{index_within_batch}。每记录包含 split、SNR、batch seed、scene ID 和hypothesis；训练/验证记录H1真值连续距离/Doppler，H0 CAL/VER不写目标真值。正式生成前扫描 base commit 中所有 Git 跟踪的 `experiments/` 文本文件（JSON/JSONL/YAML/CSV/TSV/TOML/INI/CFG/TXT/Markdown）中的seed键与 `d2a-scene-*` 身份，要求历史和新数据之间及新split之间seed与scene ID零重叠；V seed在V1前重新扫描。完整IQ不落盘。

## 4. U2：模型与真值损失

### U-RawDense

输入为 `[B,6,130,32]`，通道顺序固定为 `[Re(ch0),Re(ch1),Re(ch2),Im(ch0),Im(ch1),Im(ch2)]`。对每个 range cell 独立处理，先将轴视为 `[range, slow_time]` 并用一个 `1×3` 输入卷积作用于 slow-time；等价实现是将 range 展开到 batch 后使用 `Conv1d(6,32,kernel_size=3,padding=1)`。不得在 range 轴混合。其后为 width=32 的六个单卷积残差块，temporal dilation `[1,2,4,8,16,32]`；每块执行 `GELU(x + Conv1d(x,kernel=3,padding=dilation))`，不使用归一化或dropout，边界为对称零填充。输入卷积加六块的名义时间感受野为129个pulse（v1.1中的127未计入输入卷积，现更正）。

TCN 后沿 slow-time 应用一张共享、无偏置的可学习 `130×130` 线性矩阵，将样本位置映射到原生 Doppler index；该矩阵跨特征通道与range共享。不得时间均值池化。最后用 `1×1` feature head 输出 `[B,130,32]` raw logits。仅输入复IQ实虚分量，不输入SNR、目标位置、教师响应或参数头。公共相位/频移响应只作诊断，不作结构假设。

### U-FFTDense

输入为复数 `[B,3,130,32]` IQ。沿 slow-time 轴做长度130的未归一化DFT并 `fftshift`，通道功率非相干求和，严格对应R7-T B1的 `sum_c |FFT(X_c)|²`，再计算 `log1p(power)`。FFT不参与训练，前端不做幅度归一化。

width=32 CNN：输入 `Conv2d(1,32,3×3)`；两个残差块，每块两层 `Conv2d(32,32,3×3)`，使用GELU并以identity skip连接；末端 `1×1` head 输出 `[B,130,32]` raw logits。所有3×3卷积在Doppler轴周期填充、range轴常数零填充；两轴显式手工填充，不允许range回绕。logit是检测分数，不是校准概率。

按上述固定层数，预期可训练参数量为 U-RawDense 36,165、U-FFTDense 37,345；实现中仍须计算并记录实值参数量、前端和完整成本。比较的是完整系统，差异不能单独归因于架构。

连续 H1 真值映射到最近native CUT；Doppler按PRF周期距离映射，range按线性距离，argmin平手取低索引。学生全图4,160个native CUT均有效。每一损失分项先在各CPI的对应CUT内取均值，再跨CPI平均。BCEWithLogits损失固定为 `0.5×H0_background + 0.25×H1_target_positive + 0.25×H1_non_target_background`；H1每CPI恰有一个正CUT，其余为背景。不搜索权重，也不在查看H1评价后改标签邻域。

## 5. U3 工程门

两个模型分别通过：输入/输出形状与有限数值；三项损失和非零有限梯度；checkpoint 保存/恢复；已知单频正负号、FFT shift、PRF wrap、range index 和物理 CUT 映射；固定 FFT 的公共相位功率不变性；FFT频移后的输出平移。Raw-IQ相位/频移响应记录但不预设必然成立。另用 Train 首个完整注册批次（32对）重放，再取其中前16个固定基础场景做最多200个 micro updates 的过拟合 sanity；每次更新4对，循环覆盖这16个场景，分别训练两个模型。必须按原始32对批大小调用生成器后再切片，因为D2-A生成器的顺序随机流会受count大小影响，直接以16重放会改变场景nuisance与真值。以初始loss为参照，末次全16场景truth-only loss至少下降25%；H1目标CUT相对H1背景均值的margin须比初始提高，且H1目标CUT平均分须高于其配对H0同CUT分数。所有输出/损失/梯度有限并且梯度非零。此工程阈值只验证实现能学习，不是科研性能门或容量结论。U3 CPU微型运行与U4正式训练分开记录。训练代码须显式选CUDA并拒绝静默CPU回退。

## 6. U4 CUDA Pilot

两个学生必须都训练，FP32 AdamW，lr 0.001→0.00001 cosine；cosine horizon在训练前固定为最大预算25,600 updates。若不触发延长则在12,800停止并记录该步实际lr；若触发则无重启地继续同一cosine至25,600。weight_decay=0.0001，gradient clip=1.0，有效batch64（32对H0/H1），两个模型初始化均重置固定Torch seed `2026112801`；训练batch顺序使用固定order seed `2026112802`，每个1,600-update完整Train遍历按同一NumPy RNG流重新排列1,600个注册batch，两个模型使用完全相同的排列。初始12,800 updates；每400验证、每800 checkpoint；保留 initial/best/last 和可恢复状态。best按 truth-only validation总损失最低，同值选较早点。

唯一延长规则：比较 update 9,200/9,600/10,000/10,400/10,800 的验证损失中位数与 11,200/11,600/12,000/12,400/12,800 的中位数。任一模型改善>1%，两个模型同步增加12,800，最多25,600；否则均停12,800。不得用H0-VER/H1-D决定延长；末端仍改善则记 NOT_CONVERGED_WITHIN_BUDGET。

在 AISAR RTX 3050 Laptop cuda:0 运行；开始前记录实际GPU/driver/占用/显存/torch。模型顺序驻留，CPU按batch生成并传入GPU。OOM按microbatch 16→8→4梯度累积，保持effective batch与updates；不终止他人GPU进程。每400 updates写损失分项、validation、lr、曝光量、显存和时间。

## 7. U5 独立评价

所有阈值仅来自 H0-CAL；VER/H1不得回调模型/阈值。全局工作点为 pooled cell-Pfa 1e-2、1e-3 与 CPI-Pfa 0.01。cell阈值在三SNR等权 pooled valid CUT分数上按higher quantile确定；CPI阈值由每CPI最大valid score按higher quantile确定。按SNR单独校准只列 CONDITION_KNOWN_DIAGNOSTIC。

H0-VER分别报告严格CUT exceedance、local-peak候选、CPI any-event；pooled/per-SNR Pfa_cell与Pfa_CPI、候选均值、阈值、分母、ties、随机CUT exact区间、固定CUT点值与familywise上界、CPI cluster bootstrap 95%区间（2,000 replicates）。CUT不视为独立Bernoulli。固定CUT家族按SNR×valid CUT进行Bonferroni。

H1算法输出为过阈最高分local-peak候选，无候选则null；额外top-score估计仅作诊断。目标关联门为range误差≤1 cell、PRF-wrapped Doppler误差≤20 Hz。所有方法使用共同候选和同一传统FFT/局部谱细化流程。报告target-near recall、top候选正确率、错距离门/频率单元、候选数、全H1与检测命中子集Range/Doppler MAE/RMSE、Joint；漏检/null在全H1 Joint分母内计失败。配对H1 bootstrap 2,000次。

主要endpoint是独立校准 CPI-Pfa=0.01 下 -10 dB 正确关联检测概率差。探索晋级要求点差≥0.02、配对95%CI下界>0、验证Pfa_CPI的95% exact CI覆盖0.01；另要求参数RMSE ratio 95%CI上界≤1.10、其他主要SNR Joint差值CI下界≥-0.02、无不可接受Pd下降、cell/CPI虚警统计完整稳定。单seed不估训练seed方差，不证明普遍架构结论或1e-6资格。

## 8. U6→V0 分支

- V-A：至少一个合法学习器通过主收益、虚警、参数和Joint门；检验增益能否保留于静止杂波。
- V-B：检测增益存在但连续参数/Joint保护失败；检验学习检测加传统精估计能否恢复任务。
- V-C：无稳定增益、虚警严重失稳或分数近似传统谱峰；检验固定FFT/局部背景统计加小型学习判决，不扩普通CNN容量。
- V-D：实现、泄漏、校准或统计错误；先修复并以新实验版本重建证据。

只执行一个分支。V2最多一个新学习候选加一个匹配控制，各一个seed、12,800 updates、effective batch64；无训练必要时不训练。V2/V3用独立seed。V3限定 L2 静止杂波H0及L3 separated/near_clutter_edge/partial_overlap，至少覆盖易辨识、杂波边缘、部分重叠。分别报告L1阈值直接迁移与L3独立重校准。选中V路线后，在生成V数据前冻结详细分支protocol和样本规模。

## 9. 协议版本记录

v1.0 在任何U1样本生成前完成冻结。工程审阅发现目标速度虽已限定独立 `SeedSequence` 子流，但未固定子流编号，且历史身份扫描与真值清单范围未写成可复现规则。因此在不查看模型或检测结果、且未生成任何U1正式样本时，发布v1.1固定上述子流、扫描范围、真值字段与轻量丢弃杂波配置。研究问题、样本量、分割、模型、训练预算、阈值及成功门均未变化。若身份扫描有碰撞或noise/H1配对不一致，停止U1生成并记录，不自动重选seed。

v1.2 在U1完成、模型未训练时冻结U2实现细节。工程审阅发现Raw-IQ六通道顺序、输入卷积轴、TCN每块卷积数和padding、FFT前端归一化及残差块层数尚未完全写明，且v1.1的时间感受野漏计stem。本修订固定这些细节及对应参数预算，感受野更正为129；不改变假设、样本量、split、训练日程、统计阈值或门控。具体证据、选项和停止条件见 `U2/protocol_amendment.md`。

v1.3 在任何U3过拟合运行前将“明显下降”转为可复核的25%最低loss降低，并冻结16场景、4对microbatch循环顺序、H1目标相对背景margin及配对H0对比。该工程条件不作为U6性能判定；不查看U4/U5结果。

v1.4 在正式U3过拟合前依据一次无模型的seed replay核对，确认D2-A生成器对不同count的目标随机数组并非前缀一致。U3固定先重放注册的32对完整batch，再切前16；不改变scene ID、训练/H1真值、loss门或模型。这一修订阻止partial-batch调用改写已冻结场景的随机nuisance。
v1.5 在任何U4训练前，依据“初始12,800、可同步延长至25,600”与cosine终点之间未说明horizon的协议歧义，固定scheduler horizon为最大预算25,600 updates。若不延长，12,800处按该cosine提前停止并记录实际lr；若延长，两臂都在原cosine上继续至25,600，不重启scheduler。该澄清在未查看U4/U5指标、未开始正式训练时完成，不改更新数、延长触发规则或模型/评价门。具体依据和替代选项见 `U4/protocol_amendment.md`。
v1.6 在任何U4训练前核对用户目标、冻结config和runner时发现种子文字不一致：config已分别冻结Torch初始化seed 2026112801与batch order seed 2026112802。保留既有config值，不重选种子；明确两个模型各自重置相同Torch seed，并以同一NumPy RNG order seed按每个完整1,600-update遍历重排全部注册batch，两个模型严格复用同一更新顺序。此澄清不改场景/更新预算/optimizer/评价规则，未查看U4/U5曲线。依据、替代和停止条件见 `U4/protocol_amendment_v1.6.md`。

## 10. 综合交付与停止

U6交付训练信息、检测主表、连续估计表、配对差异、图和内部报告。V4汇总事实、配对比较和科研解释，分清SUPPORTED/PARTIAL/NOT_SUPPORTED/NOT_TESTED/NOT_APPLICABLE。保留训练/资源事实及研究路线意义。

不得改历史冻结结果；不得根据H0-VER/H1-D调参；不得添加未登记候选；不做KD、final blind、真实回波、1e-6资格或无限续训。失败和资源阻塞均保留证据。整个U/V完成后只提交一次最终ChatGPT审查请求，再按授权推送 codex/d2-a-r7-uv。
