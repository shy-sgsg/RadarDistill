# D2-A-R7-T T7 研究决策

## 单一主裁决：CONTINUE

继续进入一项独立预注册的学习式 Dense CUT 检测/候选关联研究设计。本裁决针对下一阶段实验设计资格，不授权本阶段未包含的学生训练、蒸馏、最终盲测或 `Pfa_cell=1e-6` 资格实验。

## G0–G6 复核

| Gate | 结果 | 证据与边界 |
|---|---|---|
| G0 数据与协议 | PASS | protocol v1.1、split/seed manifest 一致；86,016 个唯一 CPI，CAL/VER/H1 分离。 |
| G1 物理 CUT | PASS | 原生 RD 130×32；FFT 4,160 CUT，CA-CFAR 3,120 有效 CUT；物理轴、wrap、mask、零填充与理想信号检查通过。 |
| G2 Dense score | PASS | B1 FFT 对齐已审查实现；CA-CFAR 144 reference cells 与数值边界测试通过。 |
| G3 事件和分母 | PASS | strict cell exceedance、local peak candidates 和 CPI any-detection 分开计数。 |
| G4 独立门限验证 | PASS | 门限只由 H0-CAL 冻结；H0-VER/H1 无门限更新。 |
| G5 有限工作点 | CHARACTERIZED | 1e-2/1e-3 均有独立验证、cluster CI、random-CUT 和 fixed-CUT 区间；这证明有限测量链可用，不代表每个固定 CUT 都达到 nominal。 |
| G6 H1 任务保护 | MEASURED | Pd、目标附近候选、range/Doppler、detected-only 和 Joint 已按 SNR 报告；该门要求完整报告，未设单一晋级数值门。 |

## 核心证据

CA-CFAR global 1e-2 pooled cell Pfa=0.010005（95% CPI-cluster CI [0.009990,0.010020]），1e-3=0.0009952（[0.0009901,0.00099999]）。1e-3 pooled 区间上界略低于 nominal；固定 CUT 跨 9,360 个 SNR×CUT 组合的 Bonferroni 上界仍为 0.004109，不能宣称逐格同时保证 1e-3。raw FFT 的 global pooled Pfa 看似符合目标，但 −10/0/+10 dB 分层为 0.030604/0/0（1e-2）和 0.003088/0/0（1e-3），表明该 detector raw score 的单一门限不稳健。

在 global 1e-3 下，CA-CFAR −10 dB Pd=0.9927（95% CI [0.9879,0.9959]），目标附近候选=0.8989，top-candidate hit=0.8198，Joint=0.8208（[0.8035,0.8372]）；range/Doppler RMSE=4.325 cells/160.40 Hz。检测到至少一个 CUT 与把候选正确关联目标、准确估计参数之间存在明显差距。中高 SNR FFT/profile-ML 参数误差较低，但 profile-ML 不提供检测评价。

## 路线建议与停止条件

新实验以同一物理 CUT、相同 cell-level H0预算比较 CA-CFAR、FFT 与一个 truth-only learned dense score/candidate association 学生；单独冻结训练、H0-FIT/CAL/VER、SNR nuisance、候选关联规则、range/Doppler/Joint 门和资源预算。该实验若要开始，须另行提出 protocol 并获独立授权。教师/KD 不是首个对照，避免当前无教学收益证据的软响应混淆基础学习能力。

新协议的建议停止条件：在控制有效 cell Pfa 后，学习候选的 target-near 或 Joint 成功没有超过物理基线；或固定 CUT / SNR 分层虚警稳定性不满足冻结保护。届时停止该候选并保留数据，不把结果外推为所有学习方法失败。

## 结论限制

结果仅针对合成 L1 无杂波复 AWGN、三通道 130×32 数据、−10/0/+10 dB 和有限 1e-2/1e-3 工作点。`Pfa_cell=1e-6` 为 `NOT_VERIFIED`；真实 clutter、硬件失配、复杂环境、学生收益、蒸馏收益和完整链时延均未测。研究总纲 v1.4 未修改。
