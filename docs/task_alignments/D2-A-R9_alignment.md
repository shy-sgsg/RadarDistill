# D2-A-R9 任务对齐

**任务：** RD truth CUT SCNR、扩大模型与训练数据后的多通道 GMTI 检测概率比较
**基线提交：** D2-A-R8 分支提交 066a9c5f97383d668de69f8d6b69b7764cac4565
**研究总纲：** docs/RESEARCH_CHARTER.md v1.4；本任务不修改
**请求来源：** 用户，2026-12-01
**范围：** 新的合成开发实验；不集成到生产处理链

## 目标与科学问题

服务于研究总纲的多通道复数 GMTI 检测、系统失配评价、学生训练充分性和架构适配问题，主要对应 Q5、Q6、Q10。检验在目标 raw dual-channel post-RD truth CUT SCNR 10–15 dB、每 1 dB 一档时，DPCA→CA-CFAR、DPCA power、DPCA power+phase、双通道 magnitude+phase、双通道 raw complex 的检测概率是否存在可复现差异；学习臂用更大统一网络和六倍训练场景，并以独立验证损失平台决定 checkpoint。

## 证据与优先理由

- D2-A-R8 v1.1 的 SCNR 定义是误差后全 CPI 平均目标功率除以平均背景功率，不是目标 RD CUT 的局部 SCNR。
- R8 在 Pfa=0.001 下 DPCA/CA 臂 target-region Pd 全部饱和为 1.0；训练臂每个只有 609 参数、20 epochs，loss 仍下降，因此当时不能判断充分训练后的表示差异。
- R8 阶段报告明确建议先核查 full-CPI SCNR 与 post-RD CUT SCNR 映射，再冻结更有区分度的工作点和更充分训练预算。用户本轮明确要求按 CUT 级 SCNR、增加数据/模型并运行，属于该路线的直接后续。
- 当前使用环境可在可见提权下初始化 RTX 3050 Laptop GPU，AISAR PyTorch 2.8.0+cu128 可用。GPU预检中，50,689 参数深 MLP 的 1,024 样本训练批次约 1.5 ms、4,160 CUT 推理约 0.9 ms；相近规模局部残差 CNN 的对应值约 30 ms 和 43 ms。故选择较深 MLP 是在本轮完整训练和全因子评价预算内的可行方案。

## 假设

- **H-R9-1：** 用原始双通道 RD truth CUT 的目标分量与 H0 背景分量直接设定 SCNR，可以消除 R8 的全 CPI/局部 CUT 定义错配，并让每个请求工作点都通过 ±0.05 dB 校验。
- **H-R9-2：** 在相同 50,689 参数网络、场景、patch、训练预算和 H0 校准规则下，各输入表示的 Pd 与条件虚警差异可在 10–15 dB CUT SCNR 网格上定量比较。
- **H-R9-3：** 六倍训练场景后，四个学习臂可在独立场景 validation loss 上达到预注册平台；若没有达到，则不作“充分收敛”或架构上限判断。

## 替代方案

- 仅把 R8 全 CPI SCNR 提高到 10–15 dB：仍无法指定 RD CUT 工作点，未解决 R8 的评价定义问题。
- 只扩大 609 参数 MLP：未检验更复杂模型结构。
- 对不同输入表示使用不同架构：把表示与模型容量/归纳偏置混在一起，不能回答当前比较问题。
- 使用全卷积残差网络：GPU实测局部 patch 和完整 RD map 推理速度显著较慢，会削减独立场景评价预算；不选。

## 决策影响

无论哪种方法获得最高 Pd，结果都会更新近期的多通道 GMTI 路线。如果目标 Pd 仍饱和，则该 SCNR/Pfa 区域不足以排序，不把饱和解释为性能等价；重点转向分层虚警与可区分的邻近工作点。如果某表示在配对 H1 场景和校准 Pfa 下稳定领先，可作为新的独立候选，但单 seed 开发证据不能授予通用优越性或 final-blind 资格。

## 停止、成功和失败条件

- 完成条件：协议冻结在正式拟合前；所有 train/validation/calibration/verification/development ID 不重叠；train/validation/development 每个 CUT SCNR 在 ±0.05 dB 内；所有学习器明确在 cuda:0 训练和推理；四臂达到验证平台；生成各层 Pd/Pfa、置信区间、训练曲线和阶段报告。
- 拟合前停止：GPU 初始化失败、SCNR 定义复核失败、样本 ID 重叠、资源预估超过 12 小时且没有已冻结的可执行资源方案。
- 训练期间停止：CUDA OOM 时先按冻结规则降 microbatch 并保持 effective batch 与更新预算；若不能维持则保存 checkpoint 和失败证据，按协议修订后继续。
- 否定/不确定结果：方法 Pd 均相同、方法更差、validation 未平台、CUT Pfa 误差显著或条件样本不够，均如实保留；不事后改协议或使用 development 数据选模型。
