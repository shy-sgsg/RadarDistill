# T6 CPU 资源记录

- 设备：CPU（本环境 `nvidia-smi` 无法连接 CUDA driver；没有 GPU 结果或静默回退）。
- CPU：`AMD Ryzen 5 5600H with Radeon Graphics`；逻辑线程 `12`；内存总量 `14.97` GiB。
- Python / NumPy：`3.13.5` / `2.1.3`。
- formal CPI：`86016`，batch size `32`；完整 IQ 未持久化。
- H0-CAL 精确 float64 score 临时缓存峰值：`1,635,778,560` bytes，存于 `/tmp`，结束后移除；未缓存完整 IQ。
- 峰值 RSS：`3.201` GiB。
- 总墙钟：`1062.09` s；生成 `665.44` s；检测与估计 `247.05` s；profile-ML `57.53` s。
- 分阶段墙钟（含该阶段统计/文件工作）：FIT `74.52` s；CAL `324.52` s；VER `516.07` s；H1 `146.21` s。
- 预检：32 CPI/SNR，生成 `0.00830–0.01216` s/CPI，B1 FFT `0.000222–0.000416` s/CPI；实际完整检测链用时以上述实测值为准。

- 固定CUT报告回放：CPU `459.82` s；重放已存在的 49,152 个 H0-VER CPI 以生成逐CUT区间；新增独立 CPI 为 0。