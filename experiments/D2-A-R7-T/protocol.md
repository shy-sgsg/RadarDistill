# D2-A-R7-T: 物理 CUT Dense 检测与独立低虚警评价

**状态：** 已冻结，正式 H0/H1 数据运行前版本 1.1。
**日期：** 2026-11-26。  
**研究总纲：** `docs/RESEARCH_CHARTER.md` v1.4，保持只读。  
**依据：** 用户授权目标文件、R7-S 结论、R7-D no-clutter 生成/评价实现及 R7 统计工具。
**版本记录：** v1.1 在任何正式 H0-CAL/VER 运行前补齐随机 CUT/bootstrap 固定 seed 与 replicates；v1.0 仍保留在先前 Git commit `e9867a8` 中。该修订未查看任何正式 H0-VER 或 H1 结果。

## 研究问题与边界

历史模型和传统 CPI 检测器没有统一的逐物理 CUT 分数图，因而现有结果不能支持 `Pfa_cell`。本阶段建立一个可审查的物理 CUT 接口，并在无杂波复 AWGN L1 条件下比较 B1 Dense FFT 与单一 CA-CFAR 参考。目标是验证有限工作点的独立统计测量链并检验 H1 任务代价，为 G5 与下一阶段路线提供证据。

本阶段不训练学生、不蒸馏、不生成 final blind，不做千万级/百万级正式低虚警资格运行，不修改生产 GMTI 链或总纲，不访问私有工程软件。结论不外推至复杂杂波、实测数据、真实系统或完整教师资格。

## 数据与真值

复用 `experiments/D2-A-E001/config.yaml` 的三通道复数 IQ、N=130、R=32、PRF=1300 Hz、距离压缩波形和 D2-A 配对生成器。每批调用 `make_no_clutter_pair`，精确保留纯 noise H0 及 target+noise H1，完全丢弃模拟杂波。场景使用 `scenario_id=separated` 的目标几何，目标速度显式按 U[-15,15] m/s 抽样，与 R7-D 相同范围；目标距离、方位、参考幅度、初相使用来源配置。仿真 SNR 条件为 -10、0、10 dB。

SNR 是生成条件标签，不是 H0 可观测真值。来源生成器即使最终移除目标，仍以潜在目标参考幅度确定噪声功率；该 nuisance 被保留并报告。实际全局阈值检测时不得读取 H0 的目标参数或 SNR 标签。

## 物理 CUT 与边界

CUT 定义为未零填充的 B1 `fftshift(FFT(x, axis=slow_time))` 原生 RD 网格。map 次序固定 `[doppler_index, range_index]`。距离索引 0–31，米制坐标为来源 `axis_start_m + range_index * range_cell_m`。Doppler 轴由 `fftshift(fftfreq(130, d=1/1300))` 计算，为 -650 至 +640 Hz、步进 10 Hz，零频位于索引 65，PRF 周期回绕。

B1 Dense FFT 在 32×130 网格全部 4160 CUT 有效。B1 合并方式固定为各通道的慢时间 FFT 功率求和，不跨通道直接相干求和。局部 CA-CFAR 在该功率图上运行：range/Doppler guard 半宽分别为 1/1；training 外窗半宽分别为 range 4、Doppler 8；矩形外窗减 3×3 guard，训练单元数为 144。Doppler 训练窗周期回绕，range 不回绕；无法获得完整 9×17 窗的 range index 0–3 与 28–31 均无效。有效 CUT 为 range 4–27 的 24×130=3120 个单元。CUT 和 guard 不进入背景均值。

对零参考：CUT 与参考均为零时 CA 分数取 0；CUT 正而参考为零时取最大有限 float64。该数值规则只避免确定性零噪声诊断中的非有限分数；连续 AWGN 下此情形概率为零。

## 事件与候选

所有工作点使用严格 `score > threshold`。Threshold exceedance 是一个有效 CUT 超阈；CPI 检测是至少一个有效 CUT 超阈。Candidate 是超阈并经过 3×3 局部峰筛选的 CUT。Doppler 邻居周期回绕、range 不回绕；相邻相等平台按 Doppler-major 扁平索引只保留最低索引。报告原始分数图、有效 mask、超阈图、局部峰候选数、CPI 事件，禁止互相代替。

## H0/H1 划分、种子与执行

每个 SNR 独立生成：H0-FIT 2,048；H0-CALIBRATION 8,192；H0-VERIFICATION 16,384；H1-DEVELOPMENT 2,048，共 86,016 CPI。正式 split 基址及每 SNR 25,000 seed stride 见同目录 `config.yaml`。每一批的场景身份采用 `d2a-scene-{batch_seed}-{index}`；各 split、SNR 区间须无重叠，manifest 记录每 CPI 身份、split、SNR、base seed 与 H1 真值。每个 batch 的独立子 RNG 生成 U[-15,15] m/s 目标速度；其余目标 nuisance 和 AWGN 使用来源模拟器流。

H0-FIT 仅度量分数图相邻 Doppler/range 相关与场景顺序独立性诊断，不选择阈值或方法。H0-CALIBRATION 只用于确定两种阈值模式。H0-VERIFICATION 仅使用冻结阈值作一次性测量，不回调模型/阈值。H1 不能参与阈值确定。数据流式生成；不持久保存完整 IQ。统一方法使用同一 CPI 输入与目标真值。

CPU 预检每个 SNR 32 CPI：生成时间 0.00830–0.01216 s/CPI；B1 FFT 时间 0.000222–0.000416 s/CPI；分数有限。profile-ML 8 CPI 用时 0.2241 s。当前环境 `nvidia-smi` 无法连接 CUDA driver；正式试验明确运行 CPU，所有结果不标注为 GPU。

## 阈值

对目标单元超阈比例 10^-2 与 10^-3 分别校准。

1. **GLOBAL_FIXED_THRESHOLD：** 将三种 SNR 各 8,192 个 H0-CAL 条件等权合并，按 `higher` 经验分位数取单一阈值；verification 检测不使用 SNR 标签。
2. **CONDITION_KNOWN_DIAGNOSTIC：** 每种 SNR 独立以 `higher` 分位数校准阈值；明确仅为已知条件诊断，不能解释为未知 SNR 下能力。

两种模式均采用严格 `>`。bootstrap replicates 固定为 2,000；random-CUT seed=`2026112617`、H0 cluster bootstrap seed=`2026112619`、H1 parameter bootstrap seed=`2026112623`。H0-VER 与所有 H1 真值均不能影响阈值。若校准分数有并列值，严格 `>` 可能使实际超阈比例低于标称值，照实报告。

## 统计单位与区间

- Pfa_cell pooled 是有效物理 CUT 总超阈数 / 有效 CUT 总数的描述性比率。95% 区间以 CPI 为聚类单位，在每个 SNR 内重采样，再按该 SNR 预注册样本权重合并。
- Pfa_CPI 是每个 H0 CPI 是否至少一个 CUT 超阈；按每个 SNR 独立 CPI 给点估计和精确单侧 95% Clopper–Pearson 上界。
- 单位随机 CUT 在每 CPI 从该 detector 的有效原生 CUT 中均匀抽取，每 SNR 单独给精确二项区间。混合 SNR 的随机 CUT 只给分层加权点估计及聚类区间，不把异质概率误称 pooled exact binomial。
- 固定 CUT 按每个 SNR 跨独立 CPI 统计，给单元点估计；多重比较上界 Bonferroni 覆盖三个 SNR × 每方法有效 CUT 数。该上界保守，不代表所有 CUT 等分布。
- 候选输出率按 local-peak 候选数 / CPI 报告，同时报告 Pfa_CPI 和每 CPI 候选均值；不把稀疏候选率标成 dense Pfa_cell。
- 对 10^-6 只报告零事件样本量规划：单 CUT 2,995,731 个独立 CPI；4160 CUT familywise 规划 11,328,997 CPI。该实验不执行资格运行。

G5 的“有限工作点可评价”是测量链资格：协议/分母正确、H0 独立 verification、两工作点各有 pooled CPI-cluster interval、每 SNR random-CUT exact upper、固定 CUT familywise upper 和事件计数。另逐项报告区间是否覆盖标称工作点；覆盖情况是检测器结果，不以它追改协议。

## H1 评价

Pd 的 CPI 事件为至少一个有效 CUT 严格超阈。候选列表另报告是否有任一局部峰位于真实目标 range ±1 cell 且 PRF-wrapped Doppler ±20 Hz。检测器的主参数估计器在所有 H1 CPI（不论是否越过阈值）取最高分有效 CUT；同分使用最低扁平索引。Range 使用原生 B1 功率图在选中 Doppler 上作对数抛物线插值；Doppler 在选中 range 对三通道非相干 B1 谱作 4×零填充及对数抛物线细化。全 H1 的误差为系统级主要口径；CPI 检测命中子集另报告条件误差。联合成功定义为 CPI 阈值事件且主估计 range 误差 ≤1 cell、PRF-wrapped Doppler 误差 ≤20 Hz。另报告候选个数、候选目标关联、错误距离门、错谱峰。

现有 `estimate_profile_ml_reference` 在全部相同 H1-DEVELOPMENT CPI 上运行，固定 range 搜索区间 [4,28)、0.25 cell step、16×频率 FFT、chunk size 8。它仅是参数参考，Pd/Pfa/candidate 均标为 `NOT_APPLICABLE`。

## 阶段门

- G0 数据/协议：通过唯一 seed/scene manifest、配对真值及无杂波断言审查。
- G1 物理 CUT：通过轴、周期回绕、索引、mask、零填充统计数值和合成/模拟目标物理测试。
- G2 Dense Score：FFT 与既有 B1 数值相等；CA ring/reference mask 和零值规则由独立手算测试核对。
- G3 统计事件：超阈、candidate、CPI 和有效分母均有独立字段/测试。
- G4 独立验证：阈值只来自 CAL；VER seed 与 CAL 不重叠且不回调。
- G5 有限工作点：按上文定义对 10^-2/10^-3 形成独立统计结果与适用范围。不得声称 10^-6 已资格。
- G6 H1 保护：完整报告 Pd、距离/Doppler、命中子集和 joint；不因 Pfa 变化单独宣称方法更优。

若失败，保留数值与结论，不修改冻结门/阈值/样本量追溯通过。是否进入学习式 dense CUT 阶段，根据 G0–G6、传统参考、H1 保护与总纲目标作一次阶段决策；不因完成接口本身自动继续。
