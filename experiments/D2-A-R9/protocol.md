# D2-A-R9：RD CUT SCNR 与充分训练的双通道 GMTI 检测比较

- **协议版本：** 1.0
- **当前状态：** 已冻结，GPU 资源预检通过；正式拟合前版本为本次冻结提交
- **日期：** 2026-12-01
- **研究总纲：** docs/RESEARCH_CHARTER.md v1.4，不修改
- **任务对齐：** docs/task_alignments/D2-A-R9_alignment.md
- **设计：** docs/superpowers/specs/2026-12-01-d2-a-r9-cut-scnr-convergence-design.md

## 1. 研究目的

D2-A-R8 按全 CPI 平均目标分量/背景分量定义 SCNR，未直接控制目标 post-RD CUT SCNR；其多个学习臂只训练 20 epochs，末段 loss 仍下降。本实验按目标原始双通道 RD truth CUT 设置 10、11、12、13、14、15 dB，比较 DPCA→CA-CFAR 及四种输入表示。用户明确要求更大网络、更大数据集、充分训练并比较检测概率。

本实验是合成开发比较，不是实测验证、final blind、生产链集成或 1e-6 Pfa 资格。DPCA/ATI 相位组合有相关先例，不将输入融合或大模型本身称为创新。

## 2. 场景和 CUT SCNR

沿用 R8 的双通道、130 脉冲、32 距离单元信号生成器，以及均匀复高斯、shape=0.5 复合高斯、10 dB range-edge 三类杂波；DPCA 运动误差为 0%、1%、5%，通道 1 系统误差为 ideal、mild、severe。

目标单独信号和 H0 杂波+噪声分别做与检测一致的未加窗 130 点 Doppler FFT。在最近真值 Doppler bin 和最近真值 range cell，对两个通道功率求和后计算：

SCNR_RD_CUT(dB) = 10 log10(sum_c |RD(target_c)[CUT]|^2 / sum_c |RD(H0_c)[CUT]|^2)。

以目标独立响应在该 CUT 的功率按 H0 背景实际 CUT 功率缩放。该测量在 DPCA 前，系统误差已作用于 channel 1；不以 H1 与 H0 的复数相减功率估计 SCNR。所有训练、验证和 H1 development 场景实测值必须在请求值 ±0.05 dB 内。额外记录 full-CPI SCNR，但不据此定义目标工作点。

## 3. 比较方法

| 方法 | 操作 |
|---|---|
| 分析 DPCA→CA-CFAR | 几何补偿 DPCA 功率、固定 2D CA reference ring、解析 alpha |
| 经验校准 DPCA→CA-CFAR | 同一 CA ratio score、独立 H0 calibration 经验阈值 |
| 学习 DPCA power | 3×3 局部 log DPCA residual RD power |
| 学习 DPCA power+phase | DPCA power 加双通道干涉相位 sin/cos |
| 学习 magnitude+phase | 两通道 log magnitude 加干涉相位 sin/cos |
| 学习 raw complex | 两通道复数 RD 的实部/虚部 |

四个学习臂共用同一批场景和 patch、36 维输入、feature scaling、网络结构、初始权重、优化器与训练种子。标准化只拟合训练数据；validation 用于收敛判断和 checkpoint 选择；H0 calibration 只用于阈值；verification 和 H1 development 不参与任何训练或选择。

## 4. 网络、数据和训练

网络为 36→256→128→64→1 三隐藏层 ReLU MLP，BCE-with-logits、AdamW、FP32、batch 1024、初始 learning rate 1e-3、weight decay 1e-4。每臂 50,689 trainable parameters，约为 R8 的 83 倍。训练固定在 cuda:0；正式训练前必须通过 PyTorch CUDA 初始化检查，设备不可用则立即失败，不允许 CPU 回退。各臂顺序训练。

训练每个配对场景生成 8 个 H0 负 patch、8 个 H1 负 patch、16 个重复的 H1 真值正 patch，类别平衡。H1 训练全因子为 6×3×3×3=162 格，每格 512 对场景，共 82,944 对，训练样本为 2,654,208 patches/epoch/臂；这是 R8 训练场景量的 6 倍。固定场景被多 epoch 遍历，必须与新生成场景数分开报告。

| Split | 分配 | 总量 | 用途 |
|---|---:|---:|---|
| Train | 512 paired scenes / H1 cell | 82,944 pairs | 特征标准化和模型拟合 |
| Validation | 128 paired scenes / H1 cell | 20,736 pairs | 每 epoch BCE 和 checkpoint |
| H0 calibration | 2,048 / nuisance cell | 55,296 | 每场景一个均匀随机物理 CUT |
| H0 verification | 2,048 / nuisance cell | 55,296 | dense cell 和 CPI 虚警 |
| H1 development | 512 / H1 cell | 82,944 | Pd 和条件结果 |

H0 nuisance 有 27 格。所有 split 使用独立 seed namespace 和 base_scene_id，不得重叠。SCNR levels 是 10–15 dB 含端点、1 dB 间隔。

每个 epoch 结束时在独立 validation H0/H1 CUT patches 上计算 binary cross entropy。至少 20 epochs；validation loss 连续 8 epochs 未改善至少 1e-5 时将 learning rate 减半，最低 6.25e-5；达到最低学习率后，若连续 32 epochs 无显著改善则判定 plateau；最多 500 epochs。按最小 validation BCE 选择 checkpoint。达到上限仍在改善的模型不得称为收敛，亦不得宣称容量上限。完整保存 train/validation loss、学习率、epochs、optimizer updates、固定数据暴露量、best epoch 和停止原因。

## 5. 检测和统计

保留 0.05、0.01、0.001 三个 cell Pfa。阈值估计采用独立 H0 calibration，每场景一个均匀随机 physical CUT；analysis CA 按可用 reference count 使用冻结解析 alpha。阈值比较用严格大于。verification 不重估阈值。

H1 主统计为真值中心 ±1 Doppler × ±1 range 区域至少一个 CUT 越阈的概率，同时报告 exact truth CUT Pd。H0 分开报告 dense Pfa_cell、random-cut Pfa、Pfa_CPI 和平均 false CUT/CPI。报告 pooled、SCNR、clutter、motion、system-error 及 range-edge target-side strata；paired H1 scene bootstrap 和 H0 base-scene bootstrap 95% CI 各自说明重采样单位。

## 6. 资源、闸门和解释

提权可见的正式资源预检记录在 [`preflight.json`](preflight.json)：AISAR 使用 Python 3.13.7、PyTorch 2.8.0+cu128、CUDA 12.8 和 NVIDIA GeForce RTX 3050 Laptop GPU。128 个确定性场景的 CUT SCNR 全部通过 ±0.05 dB 门，最大绝对偏差为 1.20×10⁻⁶ dB。预检实测每 1,024 行训练更新 3.27 ms、完整 4,160 CUT 推理 3.85 ms、场景生成 16.04 ms、feature-map 0.669 ms、CA-CFAR map 0.709 ms；训练特征缓存需求约 1.56 GB。预检时 GPU 空闲显存约 2.35 GB，峰值已分配显存约 27 MB；/tmp 剩余空间约 4.66 GB。按每个学习臂上限 500 epochs 投影，含 25% 余量的全流程时间为 9.08 小时，低于 12 小时门槛。预检代码 SHA 与本冻结提交前的 runner 代码提交一致；预检数据不进入模型训练或选择。

在正式拟合前，CUT SCNR、split ID、配置和 GPU 检查全部通过；本 protocol/config 与 preflight evidence 在本次冻结提交中固定。任何阈值、网络、epoch、SCNR、样本量或 Pfa 改动都必须在读取 H0 verification/H1 development 结果前更新 protocol 并提交。高 SCNR 下 Pd 饱和是有效结果，但不支持方法等价或普遍上限结论。单个训练 seed 不估计训练随机性，结论仅适用于当前合成模型和固定 seed。
