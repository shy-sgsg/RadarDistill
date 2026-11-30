# W1 历史报告语义核对与建议措辞

| 来源及当前表述 | 复核判断 | 建议措辞 |
|---|---|---|
| `experiments/D2-A-R7-UV/V3/analysis.md` 第14、52行分别说明正确关联使用离散门、连续Doppler误差会使Joint失败。该句作为单向失败机制是成立的，但没有展示另一方向，容易被读成association必定包含Joint。 | 四象限核查显示两种方向都可能出现。U-RawDense在CPI-Pfa 0.01/−10 dB的Joint-only为197/2,048；V-DPCA在V3 L3主工作点association-only为438、3,357、4,351（−10/0/+10 dB，每格N=6,144），Joint-only为0。 | “Correct-associated Pd以最高分阈值候选的原生离散坐标为判据；Joint以同一top-score位置的R7-T连续精估计并要求目标已被检测。由于分辨率/细化结果不同，两事件非严格包含：既可有正确关联而Joint失败，也可有Joint成功但离散关联失败。报告两事件时并列给出四象限。” |
| `experiments/D2-A-R7-UV/U6/RESEARCH_REVIEW.md` 第15、32行及V3分析将all-H1参数写为“unthresholded top-score diagnostic”，并与detected-H1分列。 | 已基本区分，但null输出的H1仍然有top-score diagnostic，容易被读成系统对漏检也输出了参数。 | “All-H1 top-score RMSE是阈值前的离线诊断；对输出为null的CPI，它不代表实际系统参数输出。另报detected-H1参数误差和null计数。” |
| V4表C列出all-H1、detected、target-near、correct-associated、Joint五种误差分母。 | 表意正确；需保留不同集合的操作定义。target-near按“任一邻域候选”筛选，但误差来自最高分候选的连续估计；correct-associated按离散原生门筛选，Joint按连续门筛选。 | 在表注/方法段明确：subset membership规则与用于汇总的连续误差估计量分开说明，Joint子集误差因按门选样而受截断。 |
| `U-RawDense Joint=11.33%`高于正确关联Pd=1.71%可能被当作实现错误。 | 四象限和冻结代码/JSON逐组对上；Joint-only事件真实存在，不是分母错置。Joint含检测门，但正确关联使用原生离散cell门，二者不是同一端点。 | “不要按比例大小推断含错；先查原生/连续事件定义及逐场景四象限。只有二者均用同一估计器、同一输出和同一门时，才能讨论集合包含。” |
| U6综合报告中U-FFTDense在pooled CPI-Pfa 0.01的主收益与条件SNR虚警率分别报告。 | 既有文字已经区分pooled资格和条件偏移；未发现把pooled工作点写成分层等Pfa的错误。维持该限制说明。 | 保留U6原解释：+0.11377的correct-associated差属于注册pooled operating point；−10 dB CPI-Pfa 0.02609 vs B1 0.00867，不能声称严格分SNR等虚警优势。 |

本轮只记录更精确的建议措辞，不修改冻结历史报告或metrics；正式阶段综合报告应采用这些定义。
