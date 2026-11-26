# D2-A-R7-T 独立阶段审查请求

## 审查基准

**请将审查的第一步设为读取提交 `a00ca0ba58bc0a2d2056873e9533fa10f3e65edf` 对应版本的 `docs/RESEARCH_CHARTER.md`。** 先理解总纲 v1.4 的整体目标、核心科学问题、研究路线和边界，再阅读阶段材料；不能以当前工作树或任务清单替代该提交中的总纲。若无法读取该 SHA 的总纲，请明确报告缺失并暂停方向裁决。

- **结果基准提交 SHA：** `a00ca0ba58bc0a2d2056873e9533fa10f3e65edf`
- **该提交工作树：** 干净（结果包提交后、审查请求单独提交前）
- **阶段/实验：** D2-A-R7-T，protocol v1.1，L1 无杂波复 AWGN 的物理 CUT / Dense score / 独立 H0 虚警与 H1 任务评价
- **总纲：** `docs/RESEARCH_CHARTER.md` v1.4，未修改
- **对应总体目标：** 在物理模型、传统参考和可复核统计约束下推进可靠 GMTI 检测与连续参数估计，并在质量达标后评价完整链成本。
- **核心问题：** 怎样定义物理合理的距离–Doppler CUT 和分数输出，使传统检测器与未来学习方法可以在独立 H0 校准/验证下进行有效的 cell-level 虚警比较？有限 L1 证据是否足以支持下一项学习式 Dense CUT 研究？
- **预注册门槛：** strict `score > threshold`；cell exceedance、local-peak candidate、CPI any-detection 分别报告；H0-FIT/CAL/VER 与 H1 独立；有效 CUT 和 CPI cluster 分母明确；名义工作点 1e-2/1e-3；H1 target-near 门为 range ≤1 cell 且 PRF-wrapped Doppler ≤20 Hz；`Pfa_cell=1e-6` 不作本轮资格门或外推目标。
- **本阶段内部裁决：** CONTINUE，仅建议进入一项新学习式 truth-only Dense CUT/候选关联实验的 protocol 设计；请独立重新选择唯一主裁决。

## 训练与知识来源

- **模型参数、训练 updates、样本暴露、数据遍历、学习率计划、训练/验证曲线：** NOT_APPLICABLE。本阶段未训练学生或教师，也没有架构/容量结论。
- **知识来源：** H1 任务评估用仿真物理真值；传统 FFT/CA-CFAR 是被测物理参考。无教师硬标签、软响应、真值辅助窗口或教师可靠性权重。
- **教师质量审查与匹配 truth-only / truth-assisted 对照：** NOT_RUN / NOT_APPLICABLE；没有开展 KD。

## 本阶段科研材料

- **冻结 protocol/config：** `experiments/D2-A-R7-T/protocol.md`、`experiments/D2-A-R7-T/config.yaml`；CUT 与 detector 定义见 `T0/`、`T1/`。
- **代码入口：** `scripts/run_d2a_r7t.py`；Dense detector `src/radardistill/d2a_dense_detection.py`；评价 `src/radardistill/evaluation/d2a_r7t.py`。
- **形式实验代码 SHA：** `21742f5484835ff6a22a28d16c09e6daa825f2fd`。物理诊断记录代码 SHA：`ed5a162a9177f77efadc43967265dcbc4105b7a0`。固定 CUT 报告实现 SHA：`982f45539c60ebcbeea1800671398800c72db75c`。
- **实际数据：** 86,016 个唯一合成 CPI；每个 SNR −10/0/+10 dB 有 H0-FIT/CAL/VER/H1 = 2,048/8,192/16,384/2,048。独立场景 ID 和完整 split manifest 在 `experiments/D2-A-R7-T/T3/scene_manifest.json`。
- **逐 fixed-CUT 输出：** `experiments/D2-A-R7-T/T4/fixed_cut_statistics.csv`（87,360 行）及 `fixed_cut_statistics_metadata.json`；同样本 replay 新增场景数 0，聚合核对通过。
- **H0 关键结果：** CA-CFAR global 1e-2 pooled cell Pfa `0.0100051`（95% CPI-cluster CI `[0.0099900,0.0100204]`）；1e-3 `0.000995206`（`[0.000990113,0.000999987]`）。固定 CUT familywise upper 分别为 `0.017195` 和 `0.004109`，因此没有逐 CUT simultaneous nominal 保证。Raw FFT global 1e-2 在 −10/0/+10 dB 为 `0.030604/0/0`；1e-3 为 `0.003088/0/0`，尽管 pooled 值接近 nominal。
- **H1 关键结果：** CA-CFAR global 1e-3 下 −10 dB `Pd=0.992676`（95% CI `[0.987949,0.995895]`）、target-near candidate `0.898926`、top-candidate hit `0.819824`、Joint `0.820801`（`[0.803491,0.837187]`）；all-H1 range/Doppler RMSE `4.325 cells/160.403 Hz`。0/+10 dB Pd 为 1/1，Joint 为 0.984375/0.988770。FFT 中高 SNR 参数误差更低，但其 raw global H0 门限迁移失配。Profile-ML 仅是 parameter-only baseline，无 Pd/Pfa/Joint。
- **样本量边界：** `Pfa_cell=1e-6` 为 `NOT_VERIFIED`。零事件样本规划为单固定 CUT 2,995,731 CPI、4,160 个 native FFT CUT 家族 11,328,997 CPI；本轮未执行该规模实验。
- **物理正确性证据：** `experiments/D2-A-R7-T/T2/physics_tests.json` 和 `T2/analysis.md`；native grid 130 Doppler × 32 range，FFT 4,160 CUT/CPI、CA-CFAR 3,120有效CUT/CPI和144 reference cells；零填充不增加统计 CUT。G0–G4 PASS、G5 CHARACTERIZED、G6 MEASURED。CPU AMD Ryzen 5 5600H；formal run 1,062.094 s，固定 CUT 同样本 replay 459.817 s，合计 1,521.911 s；peak RSS 3.44 GB，未持久化完整 IQ。
- **阶段报告：** `docs/stage_reviews/D2-A-R7-T_review.md`；T7 决策与完整结果分别见 `experiments/D2-A-R7-T/T7/research_decision.md`、`result.md`、`analysis.md` 和 `metrics.json`。
- **历史关系：** R7-S 阶段报告 `docs/stage_reviews/D2-A-R7-S_review.md`；相关假设与目标映射见 `docs/task_alignments/D2-A-R7-T_alignment.md`、`docs/research/ASSUMPTION_REGISTER.md`、`docs/decisions.md`、`docs/progress.md`。
- **验证命令：** `PYTHONPATH=src python -m pytest -q tests/test_d2a_r7t_runner.py tests/test_d2a_r7t_dense.py tests/test_d2a_r7t_metrics.py tests/test_d2a_r7_metrics.py`（30 passed）。正式 artifacts 的 scene split、H0/H1 汇总、fixed-CUT bounds 和 replay 样本数与 `metrics.json` 的一致性检查通过。

## 希望独立审查的决策

请按 `docs/governance/CHATGPT_REVIEW_PROTOCOL.md` 的四层流程评估工程正确性、实验科学性、总纲一致性及路线价值。重点判断：

1. 物理 CUT、有效 mask、三类事件、相关 CUT 的 CPI-cluster 区间和 fixed-CUT 家族区间是否构成可信有限工作点评价？
2. CA-CFAR 的尺度稳定和 raw FFT 的 SNR 分层失配是否由独立 H0 数据与分层区间充分支持？pooled 点值是否被恰当地限制？
3. 高 Pd 与低 SNR target-near/Joint 差距是否支持把候选关联作为下一研究问题？FFT 与 parameter-only profile-ML 是否构成足够强且职责清楚的传统参考？
4. 当前证据是否足以支持进入一个有界的 learning-based Dense CUT truth-only 实验设计？应采用什么最小可证伪方案、匹配控制和停止条件？教师/KD 是否仍应留待学生基础表现和教师知识质量通过审查之后？
5. 结果是否对 `Pfa_cell=1e-6`、复杂杂波、真实硬件、训练能力或完整链时延保持了正确的未验证边界？研究总纲 v1.4 是否需要讨论调整；若需要，只提出具体问题、证据、建议文本和影响，不要把建议当成已批准修改。

最终请只选择一个主裁决：`CONTINUE`、`REFINE`、`REDIRECT` 或 `STOP`。给出唯一下一项优先任务、最小可证伪实验、改变裁决的证据与停止条件；区分已证实结果、反证、未决问题和你的推断。不因内部阶段门通过自动认可研究方向，也不把未运行项目表述为结果。
