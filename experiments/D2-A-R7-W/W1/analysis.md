# W1 评价指标语义与逐场景一致性复核

## 来源与复核方式

本复核只读取冻结结果提交`8e56d49cfe55bf1790b74d4ef2546b8a00e815a7`的U5/V3结果。代码定义核对了`run_d2a_r7uv_u5.py`、`run_d2a_r7uv_v_eval.py`、`src/radardistill/evaluation/d2a_r7t.py`；没有重新生成IQ、推理模型、重拟阈值或改写原始metrics。可复现脚本为[`recompute_event_consistency.py`](recompute_event_consistency.py)。

U5逐场景表含73,728行：4种方法×3工作点×6,144个H1 CPI；每个method/workpoint/SNR格2,048 CPI。V3逐场景表含110,592行：6种方法×18,432个H1 CPI；每条记录内保留3种阈值来源×3工作点，计为486个method×mode×workpoint×level×scenario×SNR格，每格2,048 CPI。交叉汇总文件共522格。全部522格的四象限计数之和等于各自H1分母；检测、near、association、Joint计数与原始JSON汇总一致，candidate_count与detected逐行相符；正确关联事件均落在target-near事件内，Joint事件均要求有检测输出。

## 事件定义

Correct-associated Pd不是“有一个目标邻域候选”而是阈值后最高分的候选在**原生离散坐标**内同时满足Range误差≤1 cell及PRF回绕Doppler误差≤20 Hz，按全部H1作分母。Target-near recall仅要求候选集合中存在至少一个满足原生邻域门的candidate。Joint则要求有阈值检测输出，并由共同R7-T估计器得到的**连续参数**同时满足|range error|≤1 cell、|wrapped Doppler error|≤20 Hz，再按全部H1计率。

共享连续参数估计器从有效CUT全图最高分位置取原生距离门，用三通道非相干FFT局部对数抛物线细化距离；在该原生距离门取4×慢时间FFT及抛物线细化Doppler，按PRF周期回绕。它与“离散候选原生索引误差”不是同一量。All-H1参数误差在阈值之前计算，包含最终输出为null的H1；这种行仍有top-score诊断估计，但系统没有发出目标参数输出。因而All-H1参数诊断不能被写成missed CPI的估计性能。检测、target-near、association、Joint子集误差采用各自分母，数值不具直接可比性；Joint成功子集误差更按成功门截去门外误差。

## correct-associated 与 Joint 的实际关系

原始U5记录复现了被审查的案例：U-RawDense、CPI-Pfa 0.01、−10 dB，N=2,048。两事件都成立35；仅正确关联0；仅Joint 197；两者都不成立1,816。于是correct-associated Pd=35/2,048=1.709%，Joint=232/2,048=11.328%。这与源summary中的1.71%/11.33%精确一致，没有出现分母或逐场景汇总不匹配。

不是所有方法都呈现相同方向。U-RawDense在该工作点所有三个SNR合并后是both=399、association-only=2、Joint-only=2,673、neither=3,070（N=6,144；正确关联401，Joint 3,072）。V-DPCA-Dense在V3 L3_RECALIBRATED CPI-Pfa 0.01主工作点则相反：−10 dB跨三场景N=6,144时both=1、association-only=438、Joint-only=0；0 dB为161/3,357/0；+10 dB为1,399/4,351/0。前者说明连续细化可以使Joint过门而native离散association未过门，后者显示Native关联成功仍可能被连续误差挡在Joint门外。因此两者**非严格包含关系**；在所列数据上两个方向都观测到。

## 语义裁决

逐场景分母与事件标签支持冻结实现定义；RawDense的Joint高于association不是单凭汇总比例推导出的不可能值，也没有证据表明是统计代码错误。该指标组合回答两个相关但不同的问题：阈值选中分数峰是否落在原生目标邻域，以及连续细化后的参数是否通过联合门。论文和报告应将两项并列解释，而不是串成递减漏斗。

完整13项指标定义、分子/分母、miss/null处理、包含关系和代码/字段锚点见[`metric_definition_registry.csv`](metric_definition_registry.csv)。历史表述修正清单见[`report_corrections.md`](report_corrections.md)。历史U5/V2/V3 metrics保持未改。
