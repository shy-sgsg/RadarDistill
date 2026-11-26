# T0 CUT 定义

物理 CUT 为 `CUT[doppler_index, range_index]`，索引空间是未经 Doppler 零填充的三通道 B1 功率图 `(130,32)`。range index 0–31 对应来源物理距离轴；Doppler index 0–129 对应 `fftshift(fftfreq(130, 1/1300))`，`k=65` 为 0 Hz，Doppler 误差以 1300 Hz 周期回绕。

B1 FFT detector 的有效 mask 包含 4160 个 CUT。CA-CFAR 使用 9×17 外窗减 3×3 guard，144 个训练单元；Doppler 方向环绕、range 方向不环绕，range 4–27 的 3120 个 CUT 有效。无效边界保持 score=0、mask=false，不能进任何统计分母。零填充只供 Doppler 连续参数细化使用，永不增加 CUT 数或 H0 样本量。

具体坐标、mask 数量和频率索引由 `physical_grid.json` 给出；实现入口为 `src/radardistill/d2a_dense_detection.py`。
