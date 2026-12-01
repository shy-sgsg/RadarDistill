# D2-A-R9 RD CUT SCNR 与充分训练实验设计

## 意图

D2-A-R8 用全 CPI 平均目标功率定义 SCNR，无法保证目标 RD 单元的局部 SCNR；上一阶段因此出现多个检测器 Pd 饱和。按用户新要求，D2-A-R9 将 SCNR 定义改为目标所在的原始双通道 RD truth CUT 上，目标信号分量功率和同一 CUT 背景分量功率之比，并在 10–15 dB 每 1 dB 一档下重新比较各类检测方法。实验同时将学习器扩大到 50,689 个参数、将训练配对场景提高到 R8 的 6 倍，并按独立验证损失平台确定训练终点。

## 目标与边界

- 以固定双通道原始数据、固定几何 DPCA 和 CA-CFAR 参考实现为基线。
- 对照 DPCA 功率、DPCA 功率加原始通道干涉相位、双通道幅度加相位、原始双通道复数四种学习输入。
- 保留 R8 的三类杂波、三档运动误差、三档系统误差和三个 cell Pfa 工作点，观察 SCNR 条件和误差条件下的 Pd。
- 使用独立训练、收敛验证、H0 校准、H0 验证和 H1 开发种子；不生成 final blind。
- 不修改研究总纲，不改生产 GMTI 链，不宣称实测性能或 1e-6 Pfa 资格，不预设任何方法优胜。

## 方法选择

1. 只扩大 R8 单隐藏层 MLP：实现最省，但不能充分回应网络结构更复杂的要求。
2. 对四种表示使用统一的深层 3x3 patch MLP：保持相同 36 维输入、参数量、训练样本和更新过程，便于把差异归因于输入表示；三个隐藏层参数量为 50,689，是 R8 的约 83 倍。
3. 使用全卷积残差网络：具有空间归纳偏置，但本任务的推理单位是每个 3x3 CUT patch；在实机预检中，约 4.8 万参数候选的训练批次耗时约 30 ms、每张 4,160 CUT 图耗时约 43 ms，而 50,689 参数 MLP 约为 1.5 ms 和 0.9 ms。该路线会显著挤占训练和全因子评估预算。

选择方法 2。GPU 实测显示深 MLP 可在 RTX 3050 上支持六倍训练数据和完整场景评价；正式训练与学习器推理固定在 cuda:0，设备不可用时直接报错，不回退到 CPU。

## RD CUT SCNR 定义

令 H0 双通道背景为杂波加噪声，目标分量单独保存。对未加窗、未零填充的 130 脉冲 Doppler FFT，在真值距离索引和最近真值 Doppler 索引处定义：

SCNR_RD_CUT = 10 log10(两个通道目标分量功率之和 / 两个通道 H0 背景功率之和)。

信号与背景均在原始双通道 RD 域、DPCA 和检测器之前测量。每个 H1 场景根据 H0 背景和目标单独响应的实际 truth CUT 功率缩放目标分量，再叠加生成 H1。该公共定义不依赖候选输入表示，系统误差已作用于通道 1 的信号和背景。每个 train、validation、H1 development 场景均保存请求值、实测值和两项 CUT 功率；所有场景须在请求值 ±0.05 dB 内。

另报告缩放后 full-CPI SCNR，作为与 R8 定义的描述性映射；不得使用该指标替代冻结的 RD CUT SCNR，也不得追溯修改 R8 结果。

## 因子、方法和数据

- H1 全因子网格：6 档 RD CUT SCNR × 3 类杂波 × 3 档 DPCA 运动补偿误差 × 3 档双通道系统误差，共 162 格。
- H0 nuisance 网格：3 类杂波 × 3 档运动误差 × 3 档系统误差，共 27 格。
- 传统方法：几何 DPCA 后 CA-CFAR 分析阈值；同一 CA ratio score 的独立 H0 经验校准阈值。
- 学习方法：DPCA residual power；DPCA power 加干涉相位 sin/cos；双通道 log 幅度加干涉相位 sin/cos；原始双通道复数 I/Q。
- 所有学习方法从同一配对场景、固定 3×3 patch 和相同训练样本生成特征。输入为四平面、36 个实数；不足四平面的表示使用零平面补齐。标准化仅从训练集拟合。
- train：每个 H1 全因子格 512 个配对场景，共 82,944 对，是 R8 的 6 倍；每个场景 8 个 H0 负 patch、8 个 H1 负 patch、一个正 patch 重复 16 次，共 2,654,208 个平衡 patch/epoch/学习臂。
- validation：每个 H1 全因子格 128 个独立配对场景，共 20,736 对；每对取一个 H0 随机负 CUT 和一个 H1 真值 CUT，只用于验证损失和 checkpoint 选择。
- H0 calibration：每 nuisance 格 2,048 个独立场景，共 55,296；每场景一个独立均匀随机物理 CUT 拟合 Pfa 阈值。
- H0 verification：每 nuisance 格 2,048 个独立场景，共 55,296；另计算 130×32 全物理 CUT 的 dense Pfa。
- H1 development：每 H1 全因子格 512 个独立场景，共 82,944。仅此集合报告正式开发 Pd，不参与训练、checkpoint、标准化或阈值选择。
- 保留 Pfa = 0.05、0.01、0.001；保留 truth CUT Pd 和真值中心 ±1 Doppler × ±1 range 邻域 Pd。

## 网络与收敛判据

所有四个学习臂使用相同的三隐藏层 MLP，维度 36 → 256 → 128 → 64 → 1，ReLU、BCE-with-logits、AdamW、batch 1024、初始学习率 1e-3、weight decay 1e-4，FP32。每臂 50,689 个可训练参数；训练初始权重和训练种子 8809 配对，模型顺序驻留 GPU。

每个 epoch 完成一次固定训练集遍历，并在独立 validation CUT 样本上计算 log loss。最优 validation loss checkpoint 用于最终评价。至少训练 20 epochs；当 validation loss 连续 8 epochs 未改善至少 1e-5 时将学习率减半，最低到 6.25e-5；达到最低学习率后若连续 32 epochs 无显著改善则判定 validation plateau 并停止；最多 500 epochs。达到上限仍在改善的模型标记为未收敛，不能据此声称网络容量上限。记录每 epoch 的训练/验证损失、学习率、updates、固定场景 exposure 和 checkpoint epoch。

## 统计与成功条件

- 所有 learned 方法及经验校准 CA 在独立 H0 calibration 的一个随机物理 CUT/scene 上分别校准三个 Pfa；分析 CA 使用冻结的解析 alpha。H0 verification 不重估阈值。
- 报告 pooled 和按 SCNR、杂波、运动误差、系统误差分层的 Pd；同时报告 dense Pfa_cell、random-cut Pfa、Pfa_CPI 和每 CPI 平均 false CUT 数。
- H1 配对场景 bootstrap 95% 区间用于方法间 Pd 差；H0 以 base-scene 聚类 bootstrap 报告 dense Pfa 区间。各统计单位分别报告。
- 任务成功表示 CUT SCNR 闸门、ID 隔离、GPU 固定设备、四个学习臂的 validation plateau、独立 H0 校准/验证和 H1 development 均完成且结果可复算。任何方法结果都可以相同或更差；不把饱和结果解释为方法等价。
- 若局部 SCNR 校验、数据隔离或 CUDA 初始化失败，停止正式拟合并保存失败证据。资源预检超过 12 小时则在拟合前重新估算或冻结新预算；不静默减小网络、数据量或训练终点。
- 训练使用一个固定 seed 8809，样本 bootstrap 不代表训练 seed 方差；结论限定于当前仿真和该训练 seed。

## 方法收益与创新边界

DPCA/ATI 相位融合已有相关先例。本实验只检验统一 CUT SCNR、较大匹配网络和更大训练集下各表示的受控检测表现，不把输入融合、深层 MLP 或参数量本身宣称为创新。有效 CUT Pfa 约 1e-3 是本轮工作点，不等于长期 1e-6 资格。
