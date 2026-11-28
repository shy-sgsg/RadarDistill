# U0 Readiness Report

**状态：** U0 完成；允许进入 U1/U2/U3。
**基准提交：** 6942b3d5eefcd73cce496ca831f4bf19d1f90ac2。
**总纲：** v1.4，未修改。

## 继承核查

R7-S 结果提交 415fa10020ad601866d72b34ca6c3f4ad859da3f、R7-T 结果提交 a00ca0ba58bc0a2d2056873e9533fa10f3e65edf、最终请求提交 6942b3d5eefcd73cce496ca831f4bf19d1f90ac2 均存在。R7-T 正式代码 SHA 21742f5、物理记录 SHA ed5a162、fixed-CUT 报告 SHA 982f455 均可解析。已读取冻结 protocol/config、T0/T1、T2、T3 manifests、T4 H0、T5 H1、T6统计与资源、T7决策、metrics及阶段报告。30个直接相关 R7 dense/statistics 测试在 AISAR Python 环境重跑通过。

R7-T实际边界：native FFT 4,160 CUT，CA-CFAR 3,120 valid CUT/144参考单元；G0–G4 PASS、G5 CHARACTERIZED、G6 MEASURED。CA-CFAR pooled cell Pfa 在1e-2/1e-3为0.0100051/0.000995206；fixed-CUT family upper高于nominal。-10 dB CA-CFAR Pd=0.992676、Joint=0.820801。Raw FFT分层阈值迁移失配；1e-6为NOT_VERIFIED。

## 隔离与新实验冻结

执行 worktree 为 /home/shy/.codex/worktrees/35b3/RadarDistill，分支 codex/d2-a-r7-uv，起点为 R7-T final-review 提交。原 main 提交为7ed6187；其跟踪修改和未跟踪用户文件保持原位。未覆盖历史实验、生产GMTI链或私有工程源码。

master_protocol.md、master_config.yaml、experiment_registry.csv、decision_rules.json 固定 U0–U6/V0–V4。U样本量、模型、训练预算、阈值、主要比较、晋级门和V分支树已登记。基线提交可读实验文本与仓库文本扫描未发现所选seed root精确值；完整split/scene ID审计仍是U1正式数据生成前置门，V seed在V1数据生成前重扫。

## 环境门

当前 AISAR conda Python 为3.13.5 / PyTorch 2.8.0+cu128，但 torch.cuda.is_available() 为 False，nvidia-smi 无法连接 NVIDIA driver；没有 SSH config、AISAR挂载或已发现的远端执行工具。未启动正式CUDA训练，未把CPU结果标为GPU。U0不要求GPU；U4仍需接通授权的AISAR RTX 3050 Laptop cuda:0。用户已收到连接方式问题，等待期间继续U1–U3。

| U0 门 | 状态 | 证据 |
|---|---|---|
| R7-S/T提交与报告继承 | PASS | lineage.json、冻结R7-T artifacts |
| main和用户数据保护 | PASS | managed worktree + 独立分支 |
| 实验身份/协议 | PASS | master_protocol.md、master_config.yaml |
| 基线和主比较固定 | PASS | experiment_registry.csv、decision_rules.json |
| seed root前置扫描 | PASS，正式生成前重扫 | lineage.json；完整ID审计留U1 |
| CUDA可用性 | NOT_AVAILABLE | U4前置资源门，不阻塞U0–U3 |
| 1e-6 / blind / KD限制 | PASS | master_protocol.md |

未生成U1正式数据、未训练模型、未有U5/U6结果；此报告不构成性能结论。
