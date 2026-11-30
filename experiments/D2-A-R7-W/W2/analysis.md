# W2：U/V实际结果与科学结论复核

## 范围与证据

本节复核 U6、V2、V3 已冻结的模型、阈值、逐场景指标、H0 统计和运行记录；没有重跑模型、生成 IQ、改阈值或重新选择 checkpoint。逐行结果索引见 [`u_results_review.csv`](u_results_review.csv)、[`v_results_review.csv`](v_results_review.csv) 和 [`false_alarm_evidence_status.csv`](false_alarm_evidence_status.csv)；门槛核对见 [`frozen_gate_review.csv`](frozen_gate_review.csv)，主张与证据边界见 [`claim_evidence_matrix.csv`](claim_evidence_matrix.csv)。

V 结果表的 972 行覆盖 V2/V3、六种方法、三种阈值模式、三个工作点和九个 L3 场景×SNR 分层。H0 表仅在冻结归档含对应验证模式时填写 L3 H0 统计。`L2_RECALIBRATED` 的 L3 H1 行没有相应 L3 H0-VER 模式记录；这些行明确标记 `NOT_IN_ARCHIVE`，Pfa 字段留空，未把 L2 H0 验证误当作 L3 验证。虚警表保留实际归档的 L1/L2/L3 验证层级与阈值模式。

## U6：L1无杂波学习结果

U6 在 51,200 个配对训练场景上训练，固定遍历 8 次、409,600 次样本暴露、12,800 次 optimizer update、有效 batch 64；两种学生各用一个训练种子，最佳验证 checkpoint 都在 update 9,600。U-FFTDense 有 37,345 个可训练参数，U-RawDense 有 36,165 个。它们均为 truth-only 学习，没有教师软响应或蒸馏。固定预算与单个最佳 checkpoint 不证明训练已收敛或模型已达容量上限。

在冻结主端点 CPI-Pfa 0.01、−10 dB，U-FFTDense 相对 FFT+CA-CFAR 参考 B1 的正确关联 Pd 差为 +0.11377，配对 95% CI [+0.09862,+0.12891]，超过 +0.02 门且下界为正。pooled H0 exact 区间 B1 为 [0.00813,0.01071]、UFFT 为 [0.00866,0.01058]，均覆盖 0.01；all-H1 top-score 参数 RMSE ratio 的区间上界 Range=0.86393、wrapped Doppler=0.90118，均低于 1.10。0/+10 dB Joint 差分别 +0.01172/+0.00928，95% CI 下界 +0.00732/+0.00439，满足 −0.02 保护。因此，L1 主门在注册条件内通过。

该通过不能解释成相同分条件虚警率下的优势。UFFT 的固定 pooled CPI 阈值在 −10/0/+10 dB 条件 CPI-Pfa 为 0.02609/0.00256/0；B1 为 0.00867/0.00922/0.01019。UFFT 在 −10 dB 的 detected-H1 子集 Range/Doppler RMSE 为 1.144 cells/41.386 Hz，高于 B1 的 1.003 cells/31.196 Hz。主门的 all-H1 诊断与条件于检测的误差使用不同分母，必须并列保留。

U-RawDense 相对 B0 的主正确关联差为 −0.15283（95% CI [−0.16993,−0.13671]），不符合任务收益门。该负结果只适用于已测架构、损失、数据、seed 和预算，不外推为所有 raw-IQ 学习器失败。

## V2/V3：静止杂波迁移与DPCA机制

V2 是单种子探索 pilot，不是 V3 的冻结迁移门。V2 L3 重校准 CPI-Pfa 0.01 下，V-DPCA-Dense 相对 B3 的 correct-association Pd 差在 −10/0/+10 dB 约为 +0.071/+0.568/+0.934，但 −10 dB Joint 增量仅约 +0.0007；UFFT−B1 的 −10 dB 差约 +0.0013，区间下界为 0，Range ratio 区间上界 1.1215。V2 结果不重写 V3 门槛或 checkpoint。

V3 的冻结 UFFT→L3 主迁移门失败。L3 recalibrated CPI-Pfa 0.01、−10 dB 的 UFFT−B1 正确关联 Pd 差为 +0.000326，95% CI [0,+0.000814]，未达到 +0.02 点门，且区间下界未大于 0。两方法 pooled H0 exact 区间均覆盖 0.01；Doppler RMSE ratio 上界 0.99752、0/+10 dB Joint 保护通过。但 Range RMSE ratio 为 1.09740，区间 [1.08596,1.10866]，上界高于 1.10。因此通过的保护项不能抵消主门和 Range 门失败，整体结果保持 **FAIL**，不调模型或阈值。

V-DPCA-Dense 在 L3 的关联检测呈强烈但局部的改善：L3 macro Pd 在 −10/0/+10 dB 为 0.07145/0.57259/0.93587，而 Joint 为 0.00016/0.02620/0.22770。−10 dB 关联收益主要来自 separated（Pd 0.20947、Joint 0）；near-clutter-edge Pd 0.00488，partial-overlap Pd 0。V1 没有为次级机制比较冻结独立晋级数值门。数据支持“当前 DPCA 表示上的 learned readout 在这些合成条件改善部分关联输出”，不支持其已成为完整任务检测器、通用教师或可靠连续 Doppler 估计器。

## 虚警、分母和资源证据

CPI-any-event Pfa 与单 CUT cell-Pfa 是不同事件。U6 在 pooled cell-Pfa 0.01 工作点，UFFT/B1 pooled CPI-event Pfa 为 0.507/1.000；在 cell-Pfa 0.001 时为 0.452/0.958。因此 cell 工作点不是 CPI 级低虚警资格。V3 的 pooled L3 CPI exact 区间虽覆盖 0.01，九个条件 strata 仍有差异：UFFT 的条件 CPI-Pfa 为 0–0.02563，V-DPCA 为 0.00537–0.01880。归档中没有 cell-Pfa=1e-6 独立资格样本，该状态仍是 `NOT_VERIFIED`。

V3 方法 score+post timing 见 [`../../D2-A-R7-UV/V3/runtime_cost_table.csv`](../../D2-A-R7-UV/V3/runtime_cost_table.csv)，约为 0.282–1.150 ms/CPI。计时含方法分数与阈值/候选/H1 参数处理，但排除共享生成、磁盘 I/O 和完整系统路径。不能据此宣称端到端时延或部署速度。

## W2结论

证据同时保留一个窄范围正结果（L1 U-FFTDense）、两个重要负/限制结果（U-RawDense 主门失败、UFFT→L3 迁移失败）以及一个场景依赖的 DPCA-Dense 关联优势。主要限制包括条件虚警异质、完整 Joint 与连续 Doppler 不足、无独立训练种子及无最终盲测。U/V 没有新知识蒸馏证据；是否已有合格教师必须回到历史教师资格和教学收益记录单独审查，见 W3。
