# T5 H1 检测与连续参数结果

H1-DEVELOPMENT 的目标关联固定为 range ≤1 cell、PRF-wrapped Doppler ≤20 Hz。Pd 是任意有效 CUT 严格超阈的 CPI 事件；目标附近候选与主估计 joint 分别报告。所有 H1 参数误差包含漏检样本，detected 子集单独诊断。

| Detector / reference | Mode | Target | SNR | Pd | target-near candidate rate | all-H1 range RMSE | all-H1 Doppler RMSE (Hz) | joint success |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B1_FFT_DENSE | GLOBAL_FIXED_THRESHOLD | 1e-02 | -10.0 | 0.618652 | 0.604004 | 4.55044 | 150.655 | 0.542969 |
| B1_FFT_DENSE | GLOBAL_FIXED_THRESHOLD | 1e-02 | 0.0 | 0.560059 | 0.560059 | 0.196016 | 0.271742 | 0.560059 |
| B1_FFT_DENSE | GLOBAL_FIXED_THRESHOLD | 1e-02 | 10.0 | 0.547852 | 0.547852 | 0.184619 | 0.087578 | 0.547852 |
| B1_FFT_DENSE | GLOBAL_FIXED_THRESHOLD | 1e-03 | -10.0 | 0.438477 | 0.425781 | 4.55044 | 150.655 | 0.39209 |
| B1_FFT_DENSE | GLOBAL_FIXED_THRESHOLD | 1e-03 | 0.0 | 0.375488 | 0.375488 | 0.196016 | 0.271742 | 0.375488 |
| B1_FFT_DENSE | GLOBAL_FIXED_THRESHOLD | 1e-03 | 10.0 | 0.365723 | 0.365723 | 0.184619 | 0.087578 | 0.365723 |
| B1_FFT_DENSE | CONDITION_KNOWN_DIAGNOSTIC | 1e-02 | -10.0 | 0.510742 | 0.497559 | 4.55044 | 150.655 | 0.453613 |
| B1_FFT_DENSE | CONDITION_KNOWN_DIAGNOSTIC | 1e-02 | 0.0 | 0.996582 | 0.996582 | 0.196016 | 0.271742 | 0.996582 |
| B1_FFT_DENSE | CONDITION_KNOWN_DIAGNOSTIC | 1e-02 | 10.0 | 1 | 1 | 0.184619 | 0.087578 | 1 |
| B1_FFT_DENSE | CONDITION_KNOWN_DIAGNOSTIC | 1e-03 | -10.0 | 0.375 | 0.363281 | 4.55044 | 150.655 | 0.339355 |
| B1_FFT_DENSE | CONDITION_KNOWN_DIAGNOSTIC | 1e-03 | 0.0 | 0.983398 | 0.983398 | 0.196016 | 0.271742 | 0.983398 |
| B1_FFT_DENSE | CONDITION_KNOWN_DIAGNOSTIC | 1e-03 | 10.0 | 1 | 1 | 0.184619 | 0.087578 | 1 |
| B1_CA_CFAR_DENSE | GLOBAL_FIXED_THRESHOLD | 1e-02 | -10.0 | 1 | 0.962402 | 4.32513 | 160.403 | 0.821289 |
| B1_CA_CFAR_DENSE | GLOBAL_FIXED_THRESHOLD | 1e-02 | 0.0 | 1 | 0.992188 | 1.4695 | 43.4153 | 0.984375 |
| B1_CA_CFAR_DENSE | GLOBAL_FIXED_THRESHOLD | 1e-02 | 10.0 | 1 | 1 | 0.23116 | 0.317932 | 0.98877 |
| B1_CA_CFAR_DENSE | GLOBAL_FIXED_THRESHOLD | 1e-03 | -10.0 | 0.992676 | 0.898926 | 4.32513 | 160.403 | 0.820801 |
| B1_CA_CFAR_DENSE | GLOBAL_FIXED_THRESHOLD | 1e-03 | 0.0 | 1 | 0.989746 | 1.4695 | 43.4153 | 0.984375 |
| B1_CA_CFAR_DENSE | GLOBAL_FIXED_THRESHOLD | 1e-03 | 10.0 | 1 | 1 | 0.23116 | 0.317932 | 0.98877 |
| B1_CA_CFAR_DENSE | CONDITION_KNOWN_DIAGNOSTIC | 1e-02 | -10.0 | 1 | 0.962402 | 4.32513 | 160.403 | 0.821289 |
| B1_CA_CFAR_DENSE | CONDITION_KNOWN_DIAGNOSTIC | 1e-02 | 0.0 | 1 | 0.992188 | 1.4695 | 43.4153 | 0.984375 |
| B1_CA_CFAR_DENSE | CONDITION_KNOWN_DIAGNOSTIC | 1e-02 | 10.0 | 1 | 1 | 0.23116 | 0.317932 | 0.98877 |
| B1_CA_CFAR_DENSE | CONDITION_KNOWN_DIAGNOSTIC | 1e-03 | -10.0 | 0.992676 | 0.898926 | 4.32513 | 160.403 | 0.820801 |
| B1_CA_CFAR_DENSE | CONDITION_KNOWN_DIAGNOSTIC | 1e-03 | 0.0 | 1 | 0.989746 | 1.4695 | 43.4153 | 0.984375 |
| B1_CA_CFAR_DENSE | CONDITION_KNOWN_DIAGNOSTIC | 1e-03 | 10.0 | 1 | 1 | 0.23116 | 0.317932 | 0.98877 |
| PROFILE_ML_PARAMETER_ONLY | — | — | -10.0 | N/A | N/A | 1.66807 | 53.5101 | N/A |
| PROFILE_ML_PARAMETER_ONLY | — | — | 0.0 | N/A | N/A | 0.147253 | 0.230788 | N/A |
| PROFILE_ML_PARAMETER_ONLY | — | — | 10.0 | N/A | N/A | 0.141681 | 0.0743082 | N/A |

profile-ML 是参数专用参考，检测字段明确为 NOT_APPLICABLE；其输入样本与两个检测器相同。逐 CPI 真值、主估计、候选数、门内结果和 joint 标记见 `joint_task_results.csv`。


## H1 结果解释

所有 H1 结果来自每个 SNR 2,048 个独立 L1 无杂波目标场景。target-near candidate 固定为距离误差不超过 1 cell、PRF 周期 Doppler 误差不超过 20 Hz；`Pd` 是任意有效 CUT 超过冻结阈值的 CPI 事件，二者不是同一事件。表中的 range/Doppler RMSE 对全部 H1 样本计算，漏检仍计入；检测子集另存于机器可读输出。Joint 要求主估计同时满足上述两个误差门。

- **CA-CFAR 在 1e-3 global threshold 下的检测概率高，但低 SNR 的目标关联和定位仍有缺口。** −10 dB 的 Pd 为 0.9927（95% CI [0.9879, 0.9959]），target-near candidate 为 0.8989，top-candidate hit 为 0.8198，Joint 为 0.8208（[0.8035, 0.8372]）。0 dB / +10 dB 的 Pd 为 1.000 / 1.000，Joint 为 0.9844 / 0.9888；全 H1 range/Doppler RMSE 分别为 1.469 cells / 43.42 Hz 与 0.231 cells / 0.318 Hz。
- **检测和定位分离是主要低 SNR 误差。** CA-CFAR 的 −10 dB all-H1 RMSE 为 4.325 cells / 160.40 Hz。Pd 近 1 并不意味着检测结果指向目标或参数准确；target-near、top candidate 和 Joint 比率明确低于 Pd。对 candidate association 的新方法必须同一固定 cell Pfa 下和该物理基线比较。
- **FFT 的精估计在目标被检出时较强，但 raw global threshold 迁移代价很大。** 1e-3 global 门限下 FFT Pd 为 0.4385 / 0.3755 / 0.3657（−10/0/+10 dB），相应 Joint 为 0.3921 / 0.3755 / 0.3657。−10 dB all-H1 range/Doppler RMSE 为 4.550 cells / 150.65 Hz；0 dB 为 0.196 cells / 0.272 Hz；+10 dB 为 0.185 cells / 0.088 Hz。按条件已知 SNR 单独设门限仅作诊断，不是一个单一可部署门限。
- **Profile-ML 是参数专用参考。** 每个 SNR n=2,048，−10/0/+10 dB 的 range RMSE 为 1.668/0.147/0.142 cells、wrapped Doppler RMSE 为 53.51/0.231/0.074 Hz；它没有检测、Pfa 或 Joint 输出，字段为 `NOT_APPLICABLE`，不可据此和检测器作完整链排名。
- H1 Pd、Joint 和 RMSE 的 95% 区间、命中子集结果、每场景预测及错误门统计见 `metrics.json` 与 `joint_task_results.csv`。同一 H1 scenes 用于两个 detector；未训练模型，不涉及教师监督或学生蒸馏。

结果只适用于冻结的 L1 无杂波复 AWGN。它们不证明复杂杂波、真实传感器或系统时延表现，也不支持把 CA-CFAR 的检测率直接称为参数估计成功。
