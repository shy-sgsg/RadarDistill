# D2-A-R7-U/V 任务对齐

## 长期目标与科学问题

服务于研究总纲 v1.4 的可靠 GMTI 检测和连续参数估计，重点对应 Q3/Q4/Q6/Q7/Q8/Q9/Q10：学生能否从真实输入表示学习有任务价值的 Dense CUT 检测分数；固定 FFT 物理变换贡献多少；检测收益是否能与传统精估计互补；预算和前端如何影响结果。

假设为 H-U1、H-U2、H-V1、H-V2。基线为 R7-T FFT Dense、CA-CFAR、D2-A profile-ML 参数参考及同场景 U-RawDense/U-FFTDense。

## 证据与优先理由

R7-S 表明历史学生的 CPI 级虚警不能证明 cell-level 资格，传统 FFT/profile-ML 连续参数精估计强，受测 K3/K2-local 未证明 truth-only 之外的稳定教学收益。R7-T 建立了 4,160 native FFT CUT 和 3,120 CA-CFAR valid CUT 的独立 H0 测量链：CA-CFAR pooled cell-Pfa 1e-2/1e-3 约为 0.010005/0.000995；固定 CUT familywise 上界仍高于 nominal。CA-CFAR 在 -10 dB 的 Pd=0.9927、Joint=0.8208，暴露了目标关联/参数瓶颈；raw FFT 全局阈值存在 SNR 分层失配。10^-6 未验证。

因此优先进行 L1 truth-only Dense CUT 匹配比较。简单替代是继续使用 CA-CFAR；只训练 FFT 模型会失去 Raw-IQ 对照；KD 会混入尚未获益证据的教师因素。

## 决策影响和停止条件

若模型在预注册 CPI-Pfa=0.01、-10 dB 主端点提升至少0.02，配对95%区间下界>0，且通过独立H0、Range/Doppler和Joint护栏，才支持有限 L1 学习收益并转 V-A。检测收益存在但参数保护失败转 V-B；无稳定收益或虚警失稳转 V-C；实现/统计错误转 V-D。单seed不证明跨训练种子泛化、1e-6、真实场景或完整链实时性。

停止于冻结预算或门槛失败；数据独立性/可辨识性失效时保留负结果；实际 CUDA 不可用只暂停依赖训练的阶段，继续 U1-U3。研究总纲保持不变。
