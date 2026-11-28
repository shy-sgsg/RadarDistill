# V2 阶段报告：匹配训练与静止杂波 pilot

**协议：** V1.0 / V-A；**状态：** V2 训练、H0-CAL、H0-VER、H1-DEV 均完成；V3 尚未开始。

## 研究问题与阶段边界

V2 检验同一匹配训练预算下，sum-channel FFT 功率读出（V-FFT-Dense）与几何对齐 DPCA 功率读出（V-DPCA-Dense）在 L2/L3 静止杂波中的 pilot 表现。它同时检查冻结 U-FFTDense 对 B1 的 L1 增益是否能通过 L1 阈值迁移到 clutter。按协议，V2 是 pilot/development 数据；H1 结果不改模型、loss、阈值或架构。V3 使用新身份，是唯一的独立迁移 gate。

## 工程与运行证据

首次正式训练因 runner 反向解包 `target_cut_indices` 的 `(range, Doppler)` 返回值，在 loss 的索引校验处失败。该进程没有执行 backward 或 optimizer step，也没有生成 checkpoint。失败的 traceback、run manifest、目标索引修正前后哈希，以及 root cause 证据保存在 [`failed_attempt_01/`](failed_attempt_01/)。V1 实现指纹修订见 [`implementation_amendment_01.json`](../V1/implementation_amendment_01.json)。修正只改索引对应关系，未改变 V1 protocol/config、数据身份、样本、特征或预算；没有为修正重跑生成器。

| 模型 | 参数量 | optimizer updates | validation rows | 最佳 checkpoint / validation loss | 单模型训练秒数 | 峰值 allocated / reserved |
|---|---:|---:|---:|---:|---:|---:|
| V-FFT-Dense | 37,345 | 12,800 | 32 | 11,200 / 0.120551 | 2,759.68 | 392,755,200 / 448,790,528 bytes |
| V-DPCA-Dense | 37,345 | 12,800 | 32 | 8,000 / 0.181758 | 2,759.32 | 392,755,200 / 448,790,528 bytes |

两臂均为 FP32 AdamW、有效 batch 64、每 400 updates 验证、每 800 updates 有资格选择 checkpoint；共同初始化 SHA-256 为 `cdf298505b93ee0f07ef29ca2a40c533de64796a6d6539eac8250a6f4e927773`。两个模型各完成全预算，无 OOM；best-checkpoint SHA、history 条数与 update 数核验通过。训练 run manifest 在两组 checkpoint 与日志核验后按 protocol 删除了3,740,898,336-byte task-owned feature cache。训练运行在 [`training_run.json`](training_run.json)，模型文件在 [`v_fft_dense/`](v_fft_dense/) 和 [`v_dpca_dense/`](v_dpca_dense/)。

独立 V2 H0-CAL/H0-VER 各36,864 CPI（L1 12,288、L2 6,144、L3 18,432）；H1-DEV为4,608 CPI（九个 scenario×SNR strata各512）。共用的R7-T输入/parity gate通过，IQ未落盘。evaluation耗时824.89秒，峰值CUDA allocated/reserved为75,174,912/100,663,296 bytes；H0-CAL精确score scratch 5,214,044,160 bytes，验证后已删除。分阶段生成、score、frontend和postprocess耗时保存在[`evaluation_run.json`](evaluation_run.json)、[`thresholds.json`](thresholds.json)、[`h0_verification.json`](h0_verification.json)及[`h1_development_metrics.json`](h1_development_metrics.json)。这些component计时不代表完整系统latency。

## H0：阈值迁移与两种虚警事件

L3 H0-VER共有18,432 CPI、九个等权 strata。直接使用L1阈值迁移时，L3 pooled cell-Pfa明显偏离0.01；分别用L3 H0-CAL拟合后，pooled cell-Pfa回到目标附近，但九个 scenario/SNR stratum仍有差异。

| 方法 | L1阈值直接迁移到L3：pooled cell-Pfa | L3重校准：pooled cell-Pfa | 重校准后各stratum cell-Pfa范围 | 重校准后 CPI-any-event Pfa（cell-Pfa 0.01工作点） |
|---|---:|---:|---:|---:|
| B0 | 0.125792 | 0.009968 | 0.000331–0.024505 | 0.804633 |
| B1 | 0.034648 | 0.010013 | 0.009943–0.010083 | 1.000000 |
| B3 | 0.042495 | 0.009756 | 0–0.031028 | 0.243435 |
| U-FFTDense | 0.067473 | 0.010018 | 0.005282–0.015282 | 1.000000 |
| V-DPCA-Dense | 0.030335 | 0.009971 | 0.001596–0.020256 | 0.960015 |
| V-FFT-Dense | 0.103022 | 0.009996 | 0.006555–0.014684 | 1.000000 |

pooled cell-Pfa符合calibration target不等于每个SNR的cell-Pfa相同。单个CUT的0.01虚警事件也不等于每CPI至少一次虚警：在4,160个有效CUT上，cell-Pfa 0.01工作点对应的CPI-any-event Pfa可接近1。两种口径在此分开报告。

在单独的L3 CPI-Pfa 0.01工作点，所有方法的H0-VER保守等权mixture exact 95% interval均包含0.01：

| 方法 | H0-VER pooled CPI-Pfa | 保守exact 95% interval | 同一阈值下 pooled cell-Pfa |
|---|---:|---:|---:|
| B0 | 0.010796 | [0.007524, 0.016837] | 2.71e-6 |
| B1 | 0.009223 | [0.004450, 0.016749] | 2.99e-6 |
| B3 | 0.009169 | [0.006172, 0.014945] | 1.74e-5 |
| U-FFTDense | 0.009928 | [0.006356, 0.016321] | 2.43e-6 |
| V-DPCA-Dense | 0.008247 | [0.003847, 0.015414] | 1.98e-6 |
| V-FFT-Dense | 0.010200 | [0.006634, 0.016558] | 2.50e-6 |

## H1：L3重校准 CPI-Pfa 0.01 工作点

下表为九个scenario×SNR strata按场景等权macro后的correct-associated Pd / Joint success。参数判定沿用`|range error|≤1 cell`且PRF-wrapped Doppler误差`≤20 Hz`。完整分层数据及4,608行逐场景结果见[`h1_development_metrics.json`](h1_development_metrics.json)和[`h1_scene_results.csv`](h1_scene_results.csv)。

| 方法 | −10 dB Pd / Joint | 0 dB Pd / Joint | +10 dB Pd / Joint |
|---|---:|---:|---:|
| B0 | 0.0007 / 0.0007 | 0 / 0 | 0 / 0 |
| B1 | 0 / 0 | 0 / 0 | 0 / 0 |
| B3 | 0.0007 / 0 | 0 / 0 | 0 / 0 |
| U-FFTDense | 0.0013 / 0.0007 | 0 / 0 | 0 / 0 |
| V-DPCA-Dense | 0.0716 / 0.0007 | 0.5677 / 0.0234 | 0.9342 / 0.2012 |
| V-FFT-Dense | 0.0091 / 0 | 0.2214 / 0.0007 | 0.0495 / 0.0091 |

按冻结的2,000次paired scene bootstrap：V-DPCA−B3的correct-associated Pd差在−10/0/+10 dB分别为`+0.0710`（95% CI `[+0.0592,+0.0833]`）、`+0.5677`（`[+0.5540,+0.5807]`）和`+0.9342`（`[+0.9232,+0.9453]`）。相对V-FFT，差为`+0.0625`（`[+0.0514,+0.0736]`）、`+0.3464`（`[+0.3222,+0.3685]`）和`+0.8848`（`[+0.8678,+0.9004]`）。V-DPCA在低SNR的Joint差仅`+0.0007`（相对B3的95% CI `[0,+0.0026]`），检测收益未转化为低SNR联合参数成功；0 dB和+10 dB的Joint点差分别为`+0.0234`和`+0.2012`。

V2对U-FFTDense迁移的pilot证据较弱：相对B1在−10 dB的correct-associated Pd差为`+0.0013`（95% CI `[0,+0.0033]`），0和+10 dB点差为0。全H1、未阈值化top-score参数的UFFT/B1 paired RMSE比为range `1.0985`（95% CI `[1.0758,1.1215]`）、wrapped Doppler `0.9785`（`[0.9692,0.9891]`）；range区间上限高于1.10。该pilot没有证明冻结V3迁移gate，但也不能替代独立V3结论。

全H1未阈值化top-score与CPI-Pfa 0.01工作点中有阈值输出H1子集的参数RMSE如下。

| 方法 | All-H1 range / Doppler RMSE | threshold-detected H1数 | detected range / Doppler RMSE |
|---|---:|---:|---:|
| B0 | 11.160 cells / 270.893 Hz | 41 | 12.782 cells / 248.195 Hz |
| B1 | 9.582 cells / 274.798 Hz | 35 | 10.774 cells / 267.058 Hz |
| B3 | 8.141 cells / 266.943 Hz | 52 | 11.812 cells / 304.610 Hz |
| U-FFTDense | 10.526 cells / 268.892 Hz | 37 | 10.245 cells / 235.898 Hz |
| V-DPCA-Dense | 6.183 cells / 266.285 Hz | 2,452 | 1.247 cells / 302.510 Hz |
| V-FFT-Dense | 6.998 cells / 268.621 Hz | 467 | 2.363 cells / 363.841 Hz |

V-DPCA提高了候选检测数量和低/中/高SNR的correct association pilot，但其all-H1 Doppler误差仍大；阈值检测子集的Doppler RMSE更高。这与低SNR Joint接近零一致，说明单看检测或range不能代表连续参数和联合任务已解决。

## 阶段结论与下一步

1. **工程门通过：** 匹配训练、checkpoint/history、输入parity、split计数、threshold fitting、H0 verification与H1评分均完成；错误标签顺序被定位并按证据修正，负结果与技术失败记录保留。
2. **阈值迁移受限：** L1阈值直接迁移到L3时，多数方法的pooled cell-Pfa远离0.01；L3独立重校准可恢复pooled目标，但学习候选的分层Pfa仍随SNR显著变化。
3. **候选机制pilot：** V-DPCA在当前一seed pilot的L3 CPI-Pfa工作点优于B3及匹配V-FFT的correct-associated Pd，尤其0/+10 dB；低SNR Joint和全H1 Doppler精度仍是清楚限制。
4. **UFFT迁移pilot未达决定性证据：** −10 dB Pd差低于预注册V3的+0.02点门，bootstrap下限为0；range RMSE ratio上限为1.1215。V3仍按已冻结的独立身份和gate执行，不重训、不改门槛、不复用V2 H1选型。

**停止条件与范围：** V2只支持此生成器、一个seed、指定模型和工作点的pilot结论；不外推为所有FFT/DPCA学生失败或成功。V3完成后才判断U-FFTDense迁移gate及V-DPCA候选保护。仍不运行KD、final blind、1e-6资格、真实回波或生产GMTI修改。
