# Phase A–B 工程阶段记录

**范围：** 研究证据综合、独立 v1.5 提案、E001冻结合成基准实现与一次最终测试评价，以及本阶段文档整合。
**结果包分支：** `codex/research-pivot-phase-ab`，工作位于独立 worktree `/tmp/RadarDistill-research-pivot-phase-ab`。
**工程结论：** 已按冻结协议完成一条可复核的CPU统计学习基线。UCI公开数据包未能获取，公开数据实验保持 **NOT_RUN**。正式 v1.4 总纲未改；不推送。

## 输入和隔离

Phase A evidence manifest记录各阶段来源为直接读取、仅链接、缺失或owner-reported；历史R7-C缺失分析继续标记缺失，没有用替代材料伪造该文件。研究路线、失败归因、教师资格、文献和提案分别有独立证据矩阵及来源路径。工作只在已从R7-W固定提交 `58501d0b926e3ee18308703e91a14d667b19f9ea` 衍生的任务 worktree中进行，原主工作区脏状态与用户数据未触碰。

提交顺序为：`41c2476`证据基线、`2394fdd`失败与知识迁移审计、`074f819`文献综述、`0282300`独立v1.5提案、`3e1a3e5`冻结E001协议、`432feea`实际拟合及一次测试评价。报告和内部阶段记录随后单独提交。训练缓存、测试归档、checkpoint及原始运行文件位于worktree外的 `/tmp/RadarDistill-phase-b/`，没有进入Git。

## E001数据、协议和实现

首选UCI *Condition monitoring of hydraulic systems*（DOI `10.24432/C5CW21`，CC BY 4.0）包为页面所示73.1 MB。检索接口在4,194,305 bytes以上拒绝下载；本地 `curl` 不能连接配置代理 `127.0.0.1:7897`。准确来源、页面文件信息、尝试与阻塞记于[`source_manifest.json`](../../experiments/RESEARCH-PIVOT-PHASE-AB-E001/source_manifest.json)。未取得本地原始数据，无UCI训练或实测结果。

冻结回退由[`benchmark.py`](../../src/radardistill/research_pivot/benchmark.py)生成2,400个合成周期、120个run group、4个噪声传感器通道和16个预定义统计特征。标签由两个已知潜变量的阈值组合构造，属于非雷达合成任务。84/18/18个完整run group划分到train/validation/test；训练程序不能打开密封测试归档。配置、split、环境与实现见[`protocol.md`](../../experiments/RESEARCH-PIVOT-PHASE-AB-E001/protocol.md)、[`config.json`](../../experiments/RESEARCH-PIVOT-PHASE-AB-E001/config.json)和[`split_assignments.csv`](../../experiments/RESEARCH-PIVOT-PHASE-AB-E001/split_assignments.csv)。

冻结比较包括一个 `C=1` 多项逻辑回归参考和Small `(16,)`、Medium `(64,32)` 两个真值监督MLP。模型在CPU、单BLAS线程运行；每个MLP架构使用3个固定种子，最多120 epochs、每epoch验证、耐心20；按验证macro-F1及冻结tie-break选择checkpoint。Medium另有25/50/100%训练组量曲线。没有架构搜索或test驱动选择。

## 执行和资源

- 共13次拟合：1个Logistic、3个全量Small、9个Medium训练组量/种子配置。
- 拟合CPU运行时间14.37秒，进程峰值RSS 201,564,160 bytes；环境为Python 3.13.5、NumPy 2.1.3、scikit-learn 1.6.1、Matplotlib 3.10.0。
- 最终分析脚本在所有checkpoint选定后打开测试归档一次，评估13个checkpoint；测试有360周期、18个run group，使用1,000次组级bootstrap。密封归档保存在worktree外，运行guard记录`COMPLETED`且count=1。
- 测试复核使用已保存的metrics/results/curves和图，不重跑分析，不再次打开测试数据。
- 结果文件、逐epoch曲线、一次性评价和执行说明见[`metrics.json`](../../experiments/RESEARCH-PIVOT-PHASE-AB-E001/metrics.json)、[`results.csv`](../../experiments/RESEARCH-PIVOT-PHASE-AB-E001/results.csv)、[`learning_curves.csv`](../../experiments/RESEARCH-PIVOT-PHASE-AB-E001/learning_curves.csv)、[`analysis.md`](../../experiments/RESEARCH-PIVOT-PHASE-AB-E001/analysis.md)和[`execution_log.md`](../../experiments/RESEARCH-PIVOT-PHASE-AB-E001/execution_log.md)。

图表均由本次保存的曲线和metrics生成：训练/验证曲线、参数量与样本量对比、一次性测试macro-F1区间。曾发现learning-curve导出字段把验证过程中新高误标为最终selected checkpoint；保留这些记录为`new_best_validation_score`并按冻结best-epoch映射重建`selected_checkpoint`，没有重新拟合或访问测试归档。

## 工程审查和边界

协议审查确认数据分组隔离、训练集预处理、模型/指标/预算冻结和一次测试评分边界一致；报告中数值回溯至冻结metrics与results，图链接指向实际运行图。`docs/RESEARCH_CHARTER.md`保持无修改。无新增依赖、无生产GMTI代码更改、无原始数据或checkpoint入库，也未运行通用软件测试套件；本研究按授权采用源文件、协议、split、执行记录和结果产物审计。

本交付能复核生成器和CPU基线，但不能替代公开测量数据，18个测试run group限制统计确定性，且Small训练到epoch上限附近。训练/验证差距不能单独确定容量、正则、标签噪声或生成器结构的因果贡献。所有Phase C–G仍只在未采纳v1.5提案中规划，不由本阶段授权执行。
