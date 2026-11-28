# D2-A-R7-U/V V3 独立 L2/L3 评价

**状态：** V3 评分、校准、独立验证和 H1 development 均完成。  
**冻结协议：** V1.0 / master protocol v1.6；主要工作点为 L3-recalibrated pooled CPI-Pfa 0.01。  
**评价代码提交：** `3cadd427a1b991efe8a2c8a57cd6d2275b8ca83b`；V1 identity SHA-256 `3080c324ac5153e0c2bc452a23a59172eac72bb912564b4cb0ea816e788a2725`。  
**结果复核：** `summary_validation.json` status=`passed`，V3 UFFT migration gate=`FAIL`。

## 问题、数据与方法

V3 使用独立于 U 阶段、V2 训练/验证及 V2 pilot 评价的新场景身份，检验 L1 U-FFTDense 增益向静止杂波 L2/L3 的迁移，并比较固定 DPCA 前端、匹配 Dense 读出和传统参考。H0-CAL 与 H0-VER 在 L2 各 12,288 CPI、L3 各 36,864 CPI；L3 H1-DEV 为 18,432 CPI（3 个场景 × 3 个 SNR，每格 2,048）。H0-CAL、H0-VER 和 H1-DEV 分离。IQ 未持久化。

六个方法为 B0、B1、B3、冻结 U-FFTDense、V-FFT-Dense 和 V-DPCA-Dense。B3 是已审计 DPCA 差分加原生 FFT 峰值检测；它的 V3 阈值、检测与虚警资格均重新测量。两种 V 学生共享 37,345 参数读出、初始化、训练样本顺序和训练预算，每臂 12,800 次 FP32 AdamW 更新、有效 batch 64。V-FFT 学生使用固定非相干 FFT 功率图；V-DPCA 学生使用相同 B3 DPCA/FFT 功率图。训练为 truth-only，无教师、软响应或蒸馏。

阈值模式包括 L1_TRANSFER、L2_RECALIBRATED、L3_RECALIBRATED；每个 CAL 阈值仅由对应独立 H0-CAL 拟合。主分析使用 L3_RECALIBRATED CPI-Pfa 0.01。每个 CPI 有 4,160 个 FFT native CUT；虚警统计分别报告 cell、CPI-any-event、候选及分层结果。H0 pooled CPI 区间为九个等权 strata 的 Bonferroni-conservative exact mixture，同时提供 scene-cluster 区间。H1 paired intervals 以同一场景为单位做 2,000 次 bootstrap。连续参数使用共同 R7-T 4× Doppler 细化估计器，Doppler 误差按 PRF 回绕；correct association 要求 range 误差 ≤1 cell、wrapped Doppler 误差 ≤20 Hz；null output 计入 Joint failure。

## 工程执行与资源

第一次 V3 CAL 在 `/tmp` exact-score memmap 写入期间 SIGBUS 退出（41,600/49,152 CPI），没有拟合阈值，也没有开始 VER/H1。`/tmp` 的 usrquota/资源耗尽是强烈怀疑的原因，但 hard limit 未直接测得。失败元数据和 partial scratch owner 记录被保留。amendment 01 仅为 score scratch 增加显式 ext4 路径，默认仍为 `/tmp`；协议、身份、checkpoint、样本、统计和 gate 均未变。第一次重启在数据生成前被 V1 hash guard 拒绝，另有单独记录。正式重放从 CAL batch 1 开始，不复用 partial score。

重放完成 H0-CAL threshold fit、H0-VER 与 H1-DEV，无评分故障。总计 116,736 个 CPI 被方法计分；含共享生成在内的全 run wall time 为 1,547.04 s，生成时间 860.43 s，峰值 CUDA allocated/reserved 为 75,174,912/100,663,296 bytes。score 加 postprocessing 的方法级时间见 [`runtime_cost_table.csv`](runtime_cost_table.csv)；其不含共享生成、磁盘 I/O 或完整系统时延。

## H0：L3 pooled CPI-Pfa 工作点

| 方法 | H0-VER pooled CPI-Pfa | 保守 exact 95% mixture 区间 | pooled cell-Pfa |
|---|---:|---:|---:|
| B0 | 0.009657 | [0.007405, 0.013294] | 2.43×10⁻⁶ |
| B1 | 0.008626 | [0.005161, 0.013453] | 2.81×10⁻⁶ |
| B3 | 0.010118 | [0.007812, 0.013809] | 2.00×10⁻⁵ |
| U-FFTDense | 0.009467 | [0.006729, 0.013585] | 2.31×10⁻⁶ |
| V-DPCA-Dense | 0.009901 | [0.006253, 0.014907] | 2.44×10⁻⁶ |
| V-FFT-Dense | 0.009223 | [0.006647, 0.013185] | 2.28×10⁻⁶ |

所有 pooled conservative exact intervals 均包含 0.01。此 pooled result 不代表每个情景/SNR 的条件虚警相同：L3 recalibrated CPI-Pfa 0.01 工作点下，九格 per-stratum CPI-Pfa 范围为 B1 `0.00659–0.01025`、U-FFTDense `0–0.02563`、B3 `0–0.03247`、V-DPCA-Dense `0.00537–0.01880`、V-FFT-Dense `0–0.02734`。按 cell-Pfa 0.01 工作点也可见不同的分层尾部。全部 504 条 H0 汇总记录、random-CUT 与 fixed-CUT 诊断见 [`h0_verification_table.csv`](h0_verification_table.csv)。

## H1：检测、联合任务与迁移门

下表为九个场景×SNR strata 在每个 SNR 内对三个 L3 场景等权 macro 的 correct-associated Pd / Joint，阈值为 L3 recalibrated CPI-Pfa 0.01。

| 方法 | −10 dB Pd / Joint | 0 dB Pd / Joint | +10 dB Pd / Joint |
|---|---:|---:|---:|
| B0 | 0.00000 / 0.00000 | 0.00000 / 0.00000 | 0.00000 / 0.00000 |
| B1 | 0.00000 / 0.00000 | 0.00000 / 0.00000 | 0.00000 / 0.00000 |
| B3 | 0.00049 / 0.00000 | 0.00000 / 0.00000 | 0.00000 / 0.00000 |
| U-FFTDense | 0.00033 / 0.00033 | 0.00000 / 0.00000 | 0.00000 / 0.00000 |
| V-DPCA-Dense | 0.07145 / 0.00016 | 0.57259 / 0.02620 | 0.93587 / 0.22770 |
| V-FFT-Dense | 0.00635 / 0.00000 | 0.21533 / 0.00163 | 0.05664 / 0.00716 |

冻结主比较 U-FFTDense−B1 在 −10 dB 的 correct-associated Pd 差为 `+0.000326`，paired 95% CI `[0, 0.000814]`；远低于点门 `+0.02`，且区间下界不大于 0，**迁移 gate 未通过**。两方法 H0 pooled exact 区间都覆盖 0.01，Joint 保护在 0/+10 dB 通过，但不能弥补主收益失败。all-H1 unthresholded top-score RMSE ratio：Range `1.09740 [1.08596, 1.10866]`，其上界超过 1.10；wrapped Doppler `0.99212 [0.98717, 0.99752]`，通过。故冻结 protocol 判定 V3 UFFT migration `FAIL`，停止当前 UFFT-to-clutter 路线，不重调模型或阈值。

DPCA-Dense 的次级 paired 机制比较显示，correct-associated Pd 相对 B3 在 −10/0/+10 dB 分别增加 `+0.07096 [0.06510,0.07699]`、`+0.57259 [0.56624,0.57894]`、`+0.93587 [0.93018,0.94108]`；相对匹配 V-FFT-Dense 分别增加 `+0.06510 [0.05924,0.07113]`、`+0.35726 [0.34619,0.36801]`、`+0.87923 [0.87093,0.88737]`。但是 −10 dB Joint 增量相对 B3 与 V-FFT-Dense 都仅为 `+0.000163 [0,0.000488]`；0/+10 dB Joint 对 B3 的差分别为 `+0.02620 [0.02246,0.03011]`、`+0.22770 [0.21631,0.23877]`。V1 未为这些次级比较冻结独立数值晋级门，故报告为机制证据而非“通过一个未定义的总体 gate”。

DPCA-Dense 的 −10 dB association 优势集中在 separated：正确关联 Pd `0.20947`；near_clutter_edge 为 `0.00488`，partial_overlap 为 `0`。对应 Joint 分别为 `0`、`0.00049`、`0`。这揭示其 L3 pooled macro gain 不是跨场景均匀改善。−10 dB all-H1 top-score Range/Doppler RMSE 在 separated、near_clutter_edge、partial_overlap 分别为 `7.27/432.53`、`9.74/159.97`、`9.72/108.17`。这类阈值前 top-score 诊断不等于阈值检测子集或正确关联子集误差；三种分母均在参数表分列。

## 阶段结论

1. U-FFTDense 在 L1 的低 SNR pooled CPI 工作点优势没有通过冻结 L3 clutter migration gate；主要失败是主端点增益不足，Range 参数 ratio 区间上界也略超保护。
2. DPCA 前端加 truth-only Dense readout 在当前 L3 合成条件的 correct association 上明显优于 B3 与匹配 V-FFT-Dense，但增益高度依赖 separated 场景，且低 SNR Joint 几乎为零。它不是已经完成跨种子、连续 Doppler 或实际雷达资格确认的检测器。
3. pooled CPI-Pfa 区间覆盖名义 0.01 并未消除 scenario/SNR 条件差异；cell-Pfa、CPI-any-event Pfa 和候选输出必须分开解释。
4. V3 不含知识蒸馏、final blind、真实回波、L4–L6 或 `10⁻⁶` 资格数据。协议不授权追加 V-A 机制、训练 seed 或调参；这些结果与所有历史负结果一并保留。

完整证据包括 [`evaluation_run.json`](evaluation_run.json)、[`thresholds.json`](thresholds.json)、[`h0_verification.json`](h0_verification.json)、[`h1_development_metrics.json`](h1_development_metrics.json)、逐场景结果和配对表。V4 汇总表、验证摘要和图见 [`../V4/`](../V4/)；综合研究结论见 [`docs/stage_reviews/D2-A-R7-UV_COMPREHENSIVE_REVIEW.md`](../../../docs/stage_reviews/D2-A-R7-UV_COMPREHENSIVE_REVIEW.md)。
