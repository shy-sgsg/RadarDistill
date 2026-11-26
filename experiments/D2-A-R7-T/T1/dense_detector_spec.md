# T1 Dense Detector 定义

## B1 FFT Dense

对每个接收通道独立沿 130 个慢时间脉冲作原生 FFT 与 `fftshift`，计算各通道功率后求和。保留完整 `(Doppler, range)` 图，不作通道复数相干求和；分数为未归一化 DFT 功率。

## B1 CA-CFAR Dense

输入与 B1 FFT 完全相同。CUT 的参考统计量为 range half-width 4、Doppler half-width 8 外矩形去掉 range/Doppler guard half-width 1 的 144 单元均值。分数为 CUT 功率 / 参考均值。Doppler training index 周期回绕；range 边界不回绕。无完整参考窗的 CUT 标 invalid。

零参考时 `0/0 -> 0`、`positive/0 -> max_float64`，输出保持有限。该处理只定义无噪声诊断边界，连续 AWGN 参考均值严格为正的概率为 1。

## 三层事件

`binary_detection_map` 表示所有有效 `score > threshold` 单元；`candidate_list` 是超阈图经 3×3 周期 Doppler / 非周期 range 局部峰和稳定 plateau tie-break 后的候选；`cpi_detection` 只表示任一有效 CUT 超阈。候选排序以 score 降序、扁平物理索引升序为准。

接口数据结构为 `DenseDetectionResult`，每个候选保存二维索引、分数、米制距离、距离 cell、Hz 频率与局部峰标志。
