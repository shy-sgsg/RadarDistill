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

## U4 正式训练执行状态

- **目标与协议：** 同场景、同顺序、FP32 matched truth-only训练两个Dense学生；使用v1.6冻结的CUDA预检、seed/order、cosine horizon、batch、更新与checkpoint规则。
- **执行证据：** RTX 3050 Laptop `cuda:0`与driver/Torch二次预检通过，启动资源见[`U4/environment.json`](../../experiments/D2-A-R7-UV/U4/environment.json)；U-RawDense update-0 initial/last recovery files已创建，进程运行中。
- **当前影响：** U4尚无第一个400步验证点，不能报告训练效果；需等待两模型都完成预算/extension decision，再使用冻结checkpoint进入U5。
