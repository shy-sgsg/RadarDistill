# D2-A-R7-W W0 证据冻结与准备报告

## 固定版本

- 研究结果快照：`8e56d49cfe55bf1790b74d4ef2546b8a00e815a7`。
- 独立审查请求：`0b0510ce72f8e0b970d65e2cf60a1d6ff76c325c`，其直接父提交为结果快照；该两次提交为本阶段来源边界。
- `docs/RESEARCH_CHARTER.md`：v1.4，blob SHA-256 `89f22ae95ee050269f1af21ce2ee44204c9207a2`，保持只读。
- 当前W分支：`codex/d2-a-r7-w`，基于上述审查请求提交。结果包和请求将按本阶段单独分两次本地提交；当前无推送授权。

## 证据与完整性

W0 inventory 包含 185 条记录，其中 184 条可读取并计算 SHA-256，1 条缺失。范围涵盖U4/U5/U6，V0–V4协议、身份与checkpoint manifests、训练历史、阈值/H0/H1结果、逐场景输出、失败记录、冻结分析/综合报告/请求、必要评价实现和R5-C/R6-G等蒸馏历史证据。请以CSV记录中的`source_commit`、`data_type`、`evidence_status`和`intended_use`确定各文件来源与用法；没有复制任何历史数据或checkpoint。

结果提交是可信的固定输入；逐场景U5/V2/V3 CSV可供重新汇总；U4/V2模型权重通过原有checkpoint manifest绑定。V3包含正式SIGBUS失败元数据、preflight拒绝记录及amendment，已纳入索引；这些保留失败不作为性能结果。U5及V3的训练、阈值和计分结果各自绑定protocol/config/identity/code记录，具体来源SHA位于manifest及run记录。

## 工作区保护

W工作位于隔离worktree，工作树在开工时干净。共享主工作区位于`/home/shy/AIR/SAR+AI/project/RadarDistill`，HEAD `7ed6187b39df23ebf5a72f3c3932a4aa52971b93`；存在已修改的测试和大量未跟踪用户数据、checkpoint及专有`GMTI_APX15_CoreX_Int16_20261014/`。它们均未从主目录复制/暂存，也未被写入；该APX15包只读取README、SOURCE_MANIFEST和说明文件，并在inventory中作为非结果快照外部输入标示。

## 范围判断

证据准备达到W1–W4所需范围。局部限制：独立ChatGPT审查正文没有作为本仓库的回传裁决归档；用户目标文件给出的“REFINE”是本轮上下文提供的信息，repo中的最终请求只记录待审问题和内部建议。W3中APX15文件自述不能替代独立复跑；7kg旧审计中版本/许可证/接口缺口仍然有效。缺失或不可复核之处须在对应矩阵标记，不阻塞其他W任务。
