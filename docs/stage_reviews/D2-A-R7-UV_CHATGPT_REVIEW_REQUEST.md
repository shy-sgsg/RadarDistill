# D2-A-R7-U/V 最终 ChatGPT 综合研究路线审查请求

## 审查基准

**审查用结果提交 SHA：** 8e56d49cfe55bf1790b74d4ef2546b8a00e815a7  
**分支：** codex/d2-a-r7-uv  
**结果提交时工作区：** 干净；该提交包含完整结果包。此审查请求按项目规则作为紧随其后的独立第二提交，第二提交只新增本文件。请以结果 SHA 为所有协议、代码、训练记录、指标和报告的审查基线；不要用其他分支或更新工作树中的文件替代该版本。  
**阶段 / 实验：** 用户授权的完整 D2-A-R7-U/V 路线：U0–U6、V0–V4；U6 冻结决策树选择了唯一 V-A 路线。V3 已完成，UFFT clutter migration gate 按冻结规则失败。  
**研究总纲：** docs/RESEARCH_CHARTER.md，版本 1.4；建立日期 2026-10-24，修订日期 2026-11-26。结果提交未修改总纲。  
**本阶段对应总体研究目标：** 在可信物理 CUT 和独立 H0 统计体系上，评价 truth-only Dense CUT 学生在固定虚警工作点的检测、连续参数估计和成本；检验物理前端与学习读出的协同，并判断蒸馏是否具备可靠基础。  
**映射的总纲问题：** 重点对应 Q3、Q4、Q6、Q7、Q8、Q9、Q10；请同时对照总纲 Q1–Q10。  
**本阶段预注册假设：**
- H-U1：Raw-IQ Dense TCN 可能在 L1 无杂波复 AWGN 中学习有任务价值的 Dense CUT 统计；不预设优于 FFT。
- H-U2：固定物理 FFT 表示可能帮助 Dense 学习器学习有效检测统计；当前 U 两臂的输入和结构同时不同，因果归因受限。
- H-V1：学习判决加传统连续参数精估可能改善 Joint；参数和 Joint 必须受保护。
- H-V2：学习检测可能利用静止杂波，也可能出现分层虚警失稳；按可辨识场景单独评价。

**主要预注册门槛：** U5 的主比较是在 pooled CPI-Pfa 0.01、−10 dB 下 U-FFTDense−B1 的正确关联 Pd；要求点差至少 +0.02、配对 95% CI 下界大于 0、H0 exact 区间覆盖目标、all-H1 Range/Doppler RMSE ratio 上界不超过 1.10，且 0/+10 dB Joint 非劣下界不低于 −0.02。V3 的冻结迁移主门在独立 L3 recalibrated CPI-Pfa 0.01 下比较 U-FFTDense−B1，仍要求至少 +0.02、CI 下界大于 0、两方法 H0 exact 区间覆盖 0.01、参数 ratio 上界不超过 1.10，及 Joint 保护通过。cell-Pfa 与 CPI-any-event Pfa 是不同事件定义。

**希望审查的具体决策：** 独立判断这条整体研究路线的科学价值与方向，最终只选 CONTINUE / REFINE / REDIRECT / STOP 之一。请重点判断现有证据是否足以开展教师正确性/知识价值审计，以及教师—学生蒸馏实验是否已经具备基础；比较至少一个实际可做的最小替代方案。综合报告中的内部建议 REFINE 只是执行记录，不是独立审查结论。

## 训练、数据与知识来源

**U 模型：** U-RawDense 36,165 参数；U-FFTDense 37,345 参数。各完成 12,800 次 FP32 CUDA AdamW 更新，有效 batch 64 CPI（每次 32 对 H0/H1 基础场景），409,600 paired-scene exposures，固定训练集 8 遍。两臂 Torch seed 和样本顺序匹配；cosine 学习率计划 0.001→0.00001、冻结 horizon 25,600，按预注册延长规则在 12,800 停止。两臂最佳验证点均为 update 9,600。训练历史、环境、资源和 checkpoint SHA 见 U4/training_summary.json、U4/checkpoint_manifest.json、U4/U-RawDense/validation_history.csv、U4/U-FFTDense/validation_history.csv 及对应 summary.json。
**V 模型：** V-FFT-Dense 与 V-DPCA-Dense 均 37,345 参数，各完成 12,800 次 FP32 AdamW 更新，有效 batch 64，409,600 paired-scene exposures、8 遍、同初始化与配对顺序；验证每 400 步，800 步 checkpoint 才可选择。最佳点分别为 V-FFT update 11,200、V-DPCA update 8,000。训练记录和 checkpoint SHA 在 V2/training_run.json。固定场景单 seed 预算不构成架构或容量上限证据。
**数据隔离：** U 训练与验证各 51,200/5,000 对场景；U H0-CAL/VER 各 98,304 CPI，H1-DEV 6,144 CPI。V3 H0-CAL/VER 各 49,152 CPI（L2 12,288、L3 36,864），H1-DEV 18,432 CPI。V3 场景身份独立于 U、V2 训练/验证和 V2 pilot。V3 的首次 CAL memmap SIGBUS、资源/quota 诊断、hash guard 拒绝、implementation amendment 01 及从 batch 1 重放均保留；amendment 仅将 score scratch 指向 ext4，未改变科学设置。
**知识来源：** U/V 学生均是物理真值监督的 truth-only；未输入教师硬标签或软响应、oracle 参数或真值辅助窗口。教师任务能力与知识价值审计尚未执行。
**知识迁移对照：** 本路线未开展 KD，matched truth-only / teacher-knowledge / 必要 truth-assisted control 不适用且没有结果。请明确区分本轮结果与未来建议。

## 冻结结果摘要（请直接核对原始表和区间）

- U6：L1 pooled CPI-Pfa 0.01、−10 dB 下 U-FFTDense 相对 B1 的正确关联 Pd 差为 +0.11377（配对 95% CI [+0.09862,+0.12891]）；pooled H0 区间覆盖 0.01，all-H1 参数 ratio 与其他 SNR Joint 保护通过。U-FFTDense 的 −10 dB 条件 H0 CPI-Pfa 为 0.02609，不能把 pooled 工作点解释为条件虚警稳定。U-RawDense 相对 B0 的正确关联 Pd 差为 −0.15283（CI 完全低于零）。
- V3：L3 独立 recalibrated CPI-Pfa 0.01、−10 dB 下 U-FFTDense−B1 正确关联 Pd 差 +0.00032552（95% CI [0,0.00081380]），未达到 +0.02 点门且 CI 下界未大于零；Range RMSE ratio 为 1.09740，CI [1.08596,1.10866]，上界超过 1.10。H0 pooled exact 区间覆盖 0.01，0/+10 dB Joint 保护通过；冻结 UFFT-to-clutter migration gate 总体 FAIL。
- V-DPCA-Dense 在 L3 对 B3 和匹配 V-FFT-Dense 的 correct-associated Pd 有次级配对增益；但 −10 dB Joint 仅约 0.00016，优势集中于 separated，partial_overlap 的正确关联 Pd 为 0。V1 没为该次级比较冻结独立晋级门；请勿将其写成 gate pass 或完整任务成功。
- 所有训练和评测均为合成数据。没有 KD、final blind、真实回波、L4+、Pfa_cell=1e-6 资格实验，也没有完整系统时延测量。当前只能报告注册边界内的阶段 score/postprocess 计时。

## 必读资料与代码

### 先读总纲，再读路线与协议

1. **第一步必须**在结果提交 8e56d49cfe55bf1790b74d4ef2546b8a00e815a7 读取 docs/RESEARCH_CHARTER.md。可用 git show 8e56d49cfe55bf1790b74d4ef2546b8a00e815a7:docs/RESEARCH_CHARTER.md；请先理解研究主题、总体目标、Q1–Q10、边界和长期路线，再开始阶段判断。
2. docs/CURRENT_STATUS.md、docs/RESEARCH_ROADMAP.md、docs/research/ASSUMPTION_REGISTER.md、docs/decisions.md、docs/progress.md、docs/task_alignments/D2-A-R7-UV_alignment.md。
3. docs/governance/CHATGPT_REVIEW_PROTOCOL.md；实验总协议 experiments/D2-A-R7-UV/master_protocol.md 与 master_config.yaml；U6/RESEARCH_REVIEW.md、V0/DECISION.json。
4. U 阶段：U0/readiness_report.md、U1/analysis.md、U3/analysis.md、U4/analysis.md 与训练记录/验证曲线/checkpoint manifest、U5 的 implementation_fidelity.json / thresholds.json / H0/H1 指标 / runtime.json、U6 全部 CSV 与研究复核。
5. V 阶段：V1/protocol.md、config.yaml、identity_manifest.json、implementation_manifest.json、implementation_amendment_01.json；V2/analysis.md 与 training_run.json；V3/analysis.md、evaluation_run.json、h0_verification.json、h1_development_metrics.json、thresholds.json、504 行 H0 汇总、486 行 H1 检测与参数汇总、paired_comparisons_table.csv、110,592 行 h1_scene_results.csv、summary_validation.json，以及 preflight_rejection_01.json 和 implementation_amendment_01.json；V4 五张表、figure_manifest.csv、15 张图和 summary_validation.json。
6. 最终综合报告 docs/stage_reviews/D2-A-R7-UV_COMPREHENSIVE_REVIEW.md。该报告恰为十章，V4 核心表 A–E 为 22/522/522/10/4 行，15 图；其内部判断不是本次独立裁决。
7. 历史依据：docs/stage_reviews/D2-A-R7-S_review.md、docs/stage_reviews/D2-A-R7-T_review.md；核对 experiments/D2-A-R7-T/analysis.md、protocol.md、metrics.json、result.md 及 U0/lineage.json。请保持历史冻结结果的原口径。

### 代码与复现入口

主要模型、训练和评价实现：
- src/radardistill/students/d2a_r7uv.py、src/radardistill/students/d2a_r7uv_v.py；
- src/radardistill/training/d2a_r7uv.py、src/radardistill/training/d2a_r7uv_u4.py；
- src/radardistill/evaluation/d2a_r7uv_u1.py、src/radardistill/evaluation/d2a_r7uv_u5.py、src/radardistill/evaluation/d2a_r7uv_v.py；
- scripts/run_d2a_r7uv_u1.py、run_d2a_r7uv_u3.py、run_d2a_r7uv_u4.py、run_d2a_r7uv_u5.py、run_d2a_r7uv_v2.py、run_d2a_r7uv_v_eval.py、build_d2a_r7uv_v3_tables.py、build_d2a_r7uv_v4_package.py。

仓库根目录下的运行入口和命令形式（正式 CUDA 训练/评价要求 AISAR 环境及协议规定的设备）。这些命令用于核对代码入口与注册阶段，不要求审查时再次运行；如需独立复跑，先复制到新 worktree 和独立输出目录，并遵循单独授权与协议，不得覆盖本 SHA 的冻结结果：

~~~bash
/home/shy/anaconda3/envs/AISAR/bin/python scripts/run_d2a_r7uv_u4.py --run
/home/shy/anaconda3/envs/AISAR/bin/python scripts/run_d2a_r7uv_u5.py --stage all
/home/shy/anaconda3/envs/AISAR/bin/python scripts/run_d2a_r7uv_v2.py --stage preflight
/home/shy/anaconda3/envs/AISAR/bin/python scripts/run_d2a_r7uv_v2.py --stage prepare
/home/shy/anaconda3/envs/AISAR/bin/python scripts/run_d2a_r7uv_v2.py --stage train
/home/shy/anaconda3/envs/AISAR/bin/python scripts/run_d2a_r7uv_v_eval.py --stage v3 --score-scratch-root experiments/D2-A-R7-UV/V3/runtime_scratch
/home/shy/anaconda3/envs/AISAR/bin/python scripts/build_d2a_r7uv_v3_tables.py
/home/shy/anaconda3/envs/AISAR/bin/python scripts/build_d2a_r7uv_v4_package.py
~~~

U4 checkpoints 与 SHA 在 U4/checkpoint_manifest.json；V2/V3 使用的 V checkpoint SHA 在 V2/training_run.json、V3/evaluation_run.json。请检查模型身份、实际权重可用性与各评价绑定的 SHA，而不是只引用摘要文字。

## 请按四层协议审查

### 第一层：工程正确性

检查 Raw-IQ 输入排列和慢时间信息、FFT 频率轴及 shift、Dense CUT 与原生 RD 物理网格、Doppler 周期边界与 range 处理、H0/H1 配对标签、数据生成与 split 独立性、阈值冻结、训练/评价泄漏、CUDA 实际设备及静默 CPU 回退、checkpoint/代码/manifest SHA 绑定、单元级和 CPI 级虚警计算、local-peak 与候选规则、连续参数估计是否误用真值，以及完整可复现性。指出代码位置、证据文件和影响等级。

### 第二层：实验科学性

评价基线强度与公平性、有效训练预算、学习率与验证/选点规则、样本暴露和数据遍历、单 seed 对不确定性的限制、是否欠训练、H0-CAL/H0-VER/H1 分离、是否事后选模或挑选有利 SNR、pooled 与分层虚警、多指标与次级比较、多重比较、配对 bootstrap/exact mixture 区间、连续参数分母、保护指标、负结果、失败重放和成本边界。验证每个主张是否由 frozen protocol、训练曲线、原始 metrics 和代码支撑；不得从仍在改善的曲线推导容量/架构上限。

### 第三层：研究方向与创新价值

判断本阶段是否实质推动总纲目标；Dense CUT 是否带来真实任务收益；固定物理前端的价值是否被因果识别；Raw-IQ 候选是否值得继续；V-DPCA 的增益是可解释的协同机制还是限于特定场景的次级结果；是否只是重新实现 FFT/传统处理链的功能；低 SNR 检测收益是否伴随连续参数或 Joint 损害；传统 FFT 精估是否应保留；本轮有哪些可支持的论文贡献和创新边界。逐项区分已支持、反证、部分支持、未验证及推断。

### 第四层：长期研究战略

对照研究总纲 Q1–Q10，明确回答：
1. 当前路线是否实质推进总纲目标？
2. 是否找到值得继续的学习式检测机制？
3. 是否保留传统 FFT 连续参数精估？
4. 是否继续研究纯端到端学生？
5. 哪类传统方法最适合作为候选教师，哪些输出有可靠知识价值？
6. 是否具备开始蒸馏的证据基础；应先做教师正确性还是学生知识吸收？
7. 是否值得引入更先进检测/参数估计方法？请与最小替代方案比较信息价值、成本和依赖。
8. Pfa_cell=1e-6 缺什么样本量、分层和独立性证据；不要把当前数据称为资格结果。
9. 下一阶段哪一条路线信息价值和论文潜力最高，如何被证伪？

## 核心提问

在已经建立可信 Dense CUT 评价体系并完成 R7-U/V 学习式与传统检测对照后，RadarDistill 是否仍应把学习式联合检测与参数估计作为主要创新方向？如果应该，下一步如何构建具有可靠任务能力和实际教学收益的教师—学生研究？如果不应该，是否应将重点转向传统物理前端与学习式判决的混合处理？

## 最终答复要求

请只选择一个主判断：CONTINUE / REFINE / REDIRECT / STOP。依照 CHATGPT_REVIEW_PROTOCOL.md 的固定八部分格式给出审查基准、工程结论、实验结论、总纲贡献与路线价值、创新性和假设状态、长期方向判断、唯一下一任务及最小可证伪方案、证据缺口与适用范围。具体写明下一方案的输入/输出、需要的模型或教师、训练/评价预算、样本划分、主要与保护指标、统计门槛、依赖、停止条件，以及哪些新证据会改变你的判断。不要把未运行工作写成结果，不要修改研究总纲；对总纲的任何修订只提出问题、证据、建议文本和影响，留待用户讨论。
