# D2-A-R7-T 阶段报告

- 日期：2026-11-26
- 实验：D2-A-R7-T protocol v1.1
- 唯一主裁决：**CONTINUE**
- 审查基准：formal evaluation code SHA `21742f5484835ff6a22a28d16c09e6daa825f2fd`；T2 physics record code SHA `ed5a162a9177f77efadc43967265dcbc4105b7a0`；fixed-CUT reporting implementation SHA `982f45539c60ebcbeea1800671398800c72db75c`。本报告对应最终结果文档与 metrics 提交，后续独立审查请求另固定该结果提交 SHA。
- 总纲：`docs/RESEARCH_CHARTER.md` v1.4，未修改。

## 1. 总纲目标对应

本工作直接推进 v1.4 的低虚警主目标和 Q1–Q10 中物理回波、检测输出、参数估计、传统参考和可审查统计要求：把物理 CUT、Dense score、阈值校准、H0 验证和 H1 联合任务连起来。阶段贡献是首次在当前项目产生有限 cell-level Pfa 的独立实测与 fixed-CUT 区间，不是证明长期 `Pfa_cell≤1e-6`，也没有评价教师教学或学生蒸馏。R7-S 提出的 cell-level 评价缺口因此在有限工作点获得了实际数据；长期低虚警与复杂 GMTI 目标仍未解决。

## 2. 工程实现和物理正确性

代码位于 `src/radardistill/d2a_dense_detection.py`、`src/radardistill/evaluation/d2a_r7t.py`，入口 `scripts/run_d2a_r7t.py`。接口保留 score map、有效 CUT mask、物理 range/Doppler 轴、threshold、binary map、candidate 和 CPI 事件。检测器是复数三通道 B1 FFT 非相干功率组合与带本地参考归一化的 CA-CFAR。

输入和栅格为三通道、130 慢时间脉冲、32 range cells、PRF 1300 Hz；原生物理图 130×32。FFT 每 CPI 4,160 native CUT；CA-CFAR range/reference 边界后有 3,120 有效 CUT 和 144 reference cells。Doppler 周期按 PRF wrap；零填充/频率插值不增加统计 CUT。`T2/physics_tests.json` 记录的数值 gate 均通过：理想目标距离误差 0.55854 cell，wrapped Doppler 误差 −4.646 Hz；630 Hz + 20 Hz wrap 到 −650 Hz；复数幅度、公共相位、零参考、边界 mask 和 B1 数值一致性检查通过。

首个 formal execution 在 H0-VER 处理结束、H1 开始前因报告汇总缺少 `false_candidate_count` 而终止。首轮 partial H0 输出保存在 `/tmp/d2a-r7t-attempt-01/`；当时没有查看 H0-VER 的统计结论来改协议/门限，也没有运行 H1。按测试复现并修复统计字段后，以完全相同 protocol v1.1、seed、阈值和样本数重跑；正式结论来自完成的 86,016 CPI run。报告代码的追加 fixed-CUT replay也未更改主结果或阈值。

## 3. 统计设计与样本

每 SNR −10/0/+10 dB 分别使用 H0-FIT 2,048、H0-CAL 8,192、H0-VER 16,384、H1-DEVELOPMENT 2,048 个唯一 CPI，总计 86,016。CAL 决定阈值，VER 和 H1 不更新阈值。严格 `score > threshold` 冻结；H0 CUT、candidate 和 CPI any-event 独立统计。

同一 CPI 内 CUT 不当独立 Bernoulli 样本。pooled cell Pfa 用 CPI-cluster bootstrap（2,000 replicates）给区间；random-CUT 使用 exact upper；fixed-CUT 报告 exact two-sided Clopper–Pearson CI 和 per-detector、per-threshold 的 Bonferroni one-sided upper（CA-CFAR family 为 9,360，FFT family 为 12,480 个 SNR×CUT）。T4 replay 使用相同 H0-VER scene IDs，新增独立场景数 0，输出 87,360 CUT 行；正式 aggregate counts 与 `metrics.json` 一致。

G0–G6：G0–G4 为 PASS；G5 为 CHARACTERIZED；G6 为 MEASURED。G5 的资格含义是有限工作点测量链按协议完成，不意味着每个固定 CUT 的 nominal 虚警获得 simultaneity 保证。完整机器门记录在 `T6/statistical_qualification.json`。

## 4. H0 虚警结果

CA-CFAR 一个全局门限下，1e-2 pooled Pfa 为 0.0100051（95% CPI-cluster CI [0.0099900,0.0100204]），分层 −10/0/+10 dB 为 0.0100184/0.0100174/0.0099795。1e-3 pooled 为 0.000995206（[0.000990113,0.000999987]），分层为 0.000998609/0.000993954/0.000993054。后一 pooled CI 整体略低于 nominal 0.001，不能写成区间覆盖目标。

同一 CA-CFAR 工作点的 fixed-CUT familywise one-sided upper max 为 0.01719（1e-2）和 0.004109（1e-3），高于相应 nominal。故结果支持当前 L1 分布内全局尺度稳定和有限 pooled cell-rate 估计，不支持对全部 CUT 同时给出 nominal 上界。CA `Pfa_CPI` 分别为 1.0 和 0.9556；candidate 平均约 29.9 和 3.1 个/CPI。数值不同是因为事件和分母不同。

FFT raw score 的 pooled global Pfa 为 0.010201（1e-2）和 0.001029（1e-3），但 SNR 分层在 −10/0/+10 dB 分别是 0.030604/0/0 与 0.003088/0/0。总体 pooled 区间不能代替分层检查；本实验明确发现 raw FFT 全局门限受仿真幅度/SNR nuisance 影响，发生低 SNR 过虚警、高 SNR 零事件。

1e-6 未执行正式资格验证，明确标记 `NOT_VERIFIED`。单固定 CUT 零事件规划数为 2,995,731 CPI；4,160 个 native FFT CUT 家族 Bonferroni 为 11,328,997 CPI。不能把该估算量写成实测性能。

## 5. H1 检测、参数与 Joint

每 SNR H1 n=2,048。目标附近候选门为 range ≤1 cell 且 PRF-wrapped Doppler ≤20 Hz。CA-CFAR global 1e-3 下：−10 dB Pd 0.992676（95% CI [0.987949,0.995895]），target-near 0.898926，top candidate hit 0.819824，Joint 0.820801（[0.803491,0.837187]）；all-H1 range/Doppler RMSE 为 4.32513 cells/160.403 Hz。0 dB Pd=1.0、Joint=0.984375、RMSE=1.46950/43.4153；+10 dB Pd=1.0、Joint=0.988770、RMSE=0.231160/0.317932。

结果区分了“至少某 CUT 超阈”与“正确目标候选及准确估计”：−10 dB Pd 接近 1，但 target-near、top candidate 和 Joint 明显较低。它是候选关联研究方向的依据，但不能将某个 detector 得分直接当成教师 soft knowledge 质量证据。

FFT global 1e-3 Pd 在 −10/0/+10 dB 是 0.438477/0.375488/0.365723，Joint 相同；中高 SNR 参数估计更准（all-H1 range/Doppler RMSE：0 dB 0.196016/0.271742，+10 dB 0.184619/0.087578），但 raw global 门限 H0 跨 SNR 失败。单独按已知 SNR 定阈值只作条件诊断，不能与全局可部署 threshold 混称。

Profile-ML 参数-only reference 每 SNR n=2,048，range/Doppler RMSE 在 −10/0/+10 dB 为 1.66807/53.5101、0.147253/0.230788、0.141681/0.074308 Hz。其 `Pd`/Pfa/Joint 均 `NOT_APPLICABLE`，故只作参数估计参考，不是完整检测器对照。全 H1 与 detected-only CI、所有估计和事件见 `T5` CSV 与 `metrics.json`。

## 6. 资源与复现

正式评价显式使用 CPU：AMD Ryzen 5 5600H、12 logical CPUs、16 GB RAM，Python 3.13.5、NumPy 2.1.3、CUDA 不可用。formal run 1,062.094 s；fixed-CUT report replay 459.817 s；完整总用时 1,521.911 s，peak RSS 3.437 GB。无完整 IQ 持久化，临时 CAL score cache 在 `/tmp` 并清理。结果不代表 RTX GPU 性能或实时处理链时延。实际资源字段见 `T6/resource_budget.md` 与 metrics `resources`。

## 7. 已支持、反证与未决

- **支持（限 L1）：** 物理 native CUT 定义、三层检测事件、独立 CAL/VER 统计链可运行；CA-CFAR 局部归一化在本复 AWGN SNR nuisance 下稳定 pooled 和分层 cell Pfa。
- **反证（限受测 raw FFT 与 nuisance）：** pooled Pfa alone 足以证明固定全局阈值迁移稳健；按 SNR 分层结果直接否定该说法。
- **反证/定位差距：** H1 任一 CUT Pd 可很高，同时 low-SNR target association/Joint 和误差仍不足；应分别优化检测和定位，不合并成单一 Pd 叙述。
- **仍未决：** 10^-6、复杂杂波/杂波边缘、传感器通道/相位失配、多目标、真实数据、模型训练、知识迁移收益、full-chain latency、全部 fixed-CUT 家族目标保证。
- **阶段失败事件：** 第一次 runner reporting bug，不构成科学负结果；代码修复没有使用首轮 verification 结果追调阈值或门。

## 8. 下一阶段唯一优先建议

支持**设计**一项学习式 Dense CUT score/candidate association 研究：用 CA-CFAR 和 FFT 作为匹配物理基线，先评估一个 truth-only 学生；按同一 cell Pfa 比较 target-near candidate、range/Doppler 与 Joint。首轮不引入蒸馏。必须新冻结 H0-FIT/CAL/VER、SNR nuisance、固定 CUT 家族边界、数据量、训练暴露、模型选择和资源预算；无此独立协议不启动训练。

建议停止条件是在匹配 cell Pfa 下 target-near/Joint 未超过 CA-CFAR，或按 SNR/固定 CUT 的虚警稳定性未过新协议冻结保护。该单一候选若失败，仅否定该方法/协议，不否定所有 CNN 或学习架构。研究总纲无需修改，v1.4 保持不变。
