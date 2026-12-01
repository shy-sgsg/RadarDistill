# D2-A-R9 内部阶段报告：CUT-SCNR与收敛训练比较

**阶段结论：REFINE**

**协议：** D2-A-R9 v1.0

**日期：** 2026-12-02

**研究总纲：** `docs/RESEARCH_CHARTER.md` v1.4，未修改

**结果：** [`analysis.md`](../../experiments/D2-A-R9/analysis.md)、[`metrics.json`](../../experiments/D2-A-R9/metrics.json)、[`result.csv`](../../experiments/D2-A-R9/result.csv)

## 1. 目标与总纲映射

本阶段按用户指定的10–15 dB、1 dB间隔CUT级SCNR，增加训练场景和模型容量，并把四种学习表示训练到冻结的validation plateau；随后比较analytic/经验CA-CFAR、DPCA功率、DPCA功率+相位、幅相和raw complex IQ的H1 Pd及H0虚警。目标是在多通道GMTI检测范围内区分有效RD-CUT SCNR、输入信息表示、条件虚警和检测概率的关系。

任务位于研究总纲v1.4关于物理仿真真值、可辨识性、双通道相干信息与条件检测性能的范围内。它不是教师蒸馏、实测验证、完整生产链速度评估或final blind；没有修改总纲、冻结的R8结果或历史负结果。

## 2. 冻结协议与执行

协议覆盖162个H1全因子格（SCNR×杂波×运动误差×系统误差），每格512个开发场景；train为82,944对、validation为20,736对；H0 calibration和verification各55,296场景。H0验证包含230,031,360个物理CUT；每个CPI有4,160个CUT。SCNR定义为DPCA前最近真值RD CUT处两通道目标分量功率/H0背景功率，容差±0.05 dB。

四种学习臂使用同一50,689参数36→256→128→64→1 MLP、seed 8809、FP32、batch1024、AdamW、cuda:0。单臂每epoch 2,592 updates；最大500 epochs，冻结plateau规则触发后停止。四臂均训练65 epochs，完成168,480 updates、172,523,520训练样本暴露，并达到`validation_plateau`。最佳checkpoint均为epoch 1。

正式run在AISAR/PyTorch 2.8.0+cu128/CUDA12.8、RTX 3050 Laptop GPU上完成。模型拟合按CUDA `cuda:0`顺序进行，未CPU回退。协议冻结和资源预检先于正式拟合。实际CUT SCNR train/validation/development最大误差为1.88e−6/1.41e−6/1.65e−6 dB，全部通过±0.05 dB门。

H1 Pd区间为冻结analysis config指定的1,000次、seed 2026120109、按162个完整因子格分层的paired-scene bootstrap。区间反映当前固定训练seed、固定校准阈值下的场景变异；不反映训练seed方差或阈值拟合不确定性，且未对大量方法/条件对比作familywise调整。

首次汇总阶段因H1汇总元数据遗漏`scnr_db`而中断。已从保存的scene outcomes恢复`result.csv`和`metrics.json`，没有重跑拟合、校准或检测。后续审计发现原检查点收尾将best状态也保存到latest，缺少真正的last状态。`8f33cb5`修复checkpoint保存逻辑；按同一场景seed和训练seed重建输入并复训后，四个best state均与原来用于评估的权重逐位一致，随后只补写last/latest。检测分数、阈值和评估数据均保留；`checkpoint_repair.json`记录了权重比对与运行时间。

正式实验已知阶段运行9,664.7 s（约2.68 h），其中四臂拟合2,279.2 s。checkpoint修复复训另耗时3,207.6 s（约0.89 h，含输入重建）。汇总中断前未持久化正式run GPU峰值资源；报告不以preflight或修复run取代该数据。预检最大500 epochs含25%余量投影9.08 h，低于冻结12 h门。

## 3. 结果

### 3.1 Pd与CUT SCNR

Pfa目标0.01时，各方法pooled目标邻域Pd从SCNR 10 dB的0.844–0.906增至15 dB的0.973–0.990；truth-CUT Pd从0.801–0.886增至0.955–0.986。analytic CA-CFAR为0.955/0.942，DPCA phase为0.958/0.945，raw complex IQ为0.957/0.947（邻域/truth-CUT）。幅相输入为0.927/0.900，DPCA功率为0.933/0.919。

Pfa目标0.001时，经验校准CA、DPCA power、DPCA phase、magnitude+phase、raw complex IQ的实际dense Pfa_cell分别为0.001006/0.001134/0.001081/0.000758/0.001054；pooled目标邻域Pd分别为0.628/0.649/0.857/0.661/0.869。phase/raw complex相对经验CA的paired差为+0.229/+0.240（目标邻域）和+0.213/+0.236（truth-CUT），场景bootstrap区间不跨0。analytic CA的Pd更高，但实际Pfa_cell为0.003594，故不属于匹配0.001 Pfa的比较点。

Pfa目标0.05时全部方法Pd高于0.966，结果接近饱和。加入相位和raw complex在较低SCNR及严格Pfa工作点表现出局部Pd增益；幅相与DPCA功率较弱。SCNR升高后方法差异减小。这里是当前仿真、固定seed下的受测结论，不外推到所有表示或实测通道。

### 3.2 条件表现

Pfa目标0.01时，按杂波类型或运动误差单因素边际汇总，方法间Pd变化通常小于0.0032。严重系统误差造成更明显下降：目标邻域Pd从ideal到severe下降0.006–0.029，truth-CUT下降0.008–0.031；DPCA power、phase和magnitude+phase下降较明显。全162格及各条件paired区间保存在`pd_bootstrap_ci.csv`。

### 3.3 H0虚警

pooled dense Pfa_cell在目标0.05/0.01/0.001下分别为：

| 方法 | Pfa=.05 | Pfa=.01 | Pfa=.001 |
|---|---:|---:|---:|
| Analytic CA-CFAR | .05181 | .01341 | .00359 |
| Empirical CA-CFAR | .04843 | .00969 | .00101 |
| DPCA power | .04895 | .01036 | .00113 |
| DPCA power + phase | .04917 | .01013 | .00108 |
| Magnitude + phase | .05161 | .01045 | .00076 |
| Raw complex IQ | .04952 | .01027 | .00105 |

27个完整H0 nuisance格在Pfa目标0.01时的dense Pfa_cell范围为analytic .0105–.0173、经验CA .0068–.0137、DPCA power .0061–.0168、DPCA phase .0085–.0133、幅相 .0085–.0120、raw complex .0084–.0120。总体接近目标不表示每个完整格都达标；Pfa目标0.001时各方法的条件范围更宽，详见`h0_pfa_summary.csv`。

Pfa_CPI定义为每个4,160-CUT图至少出现一个误警。目标0.05和0.01时pooled及所有27个nuisance格均为1.0；这是与dense Pfa_cell不同的事件单位。目标0.001时pooled Pfa_CPI为analytic .997、经验CA .613、DPCA power .671、phase .882、幅相 .934、raw complex .961。R9没有检验1e−6，极低虚警资格仍NOT VERIFIED。

### 3.4 训练与实际SCNR

四臂最佳validation BCE分别为DPCA power .08900、DPCA phase .09345、magnitude+phase .09408、raw complex .08668，均出现在epoch 1。epoch65训练BCE已降至.0355、.000011、.00220、.000065；对应validation BCE却升至.478、1.616、2.356、1.814。四臂达到冻结平台但显示明显训练/验证分离。继续训练到平台没有改善selected checkpoint的验证损失；不能把epochs、exposures增加解释为容量上限。

RD-CUT SCNR在三个split上的均值均为12.5 dB、SD约1.708 dB，符合10–15 dB平衡网格。full-CPI SCNR均值约−32.5 dB、SD约4.22 dB，分布明显不同，二者不可混称。

## 4. 阶段结论与建议

**科研判断：REFINE。** R9完成CUT级SCNR审计并回答了本次指定区间内的Pd–Pfa比较。10–15 dB下Pd较高，部分方法差异趋于饱和；phase/raw complex在严格Pfa条件下相对经验CA表现较好，但方法实际Pfa并不完全相同。学习器通过冻结验证plateau规则，却均在epoch 1取得最佳checkpoint，并在训练后期出现严重泛化损失。证据不支持继续增大同一MLP或只延长训练；也不足以否定其他模型、采样方式或正则化方案。

**下一步建议：** 若继续本主线，应另立协议，在低于10 dB的CUT SCNR范围提高方法可分性，并保留独立H0校准/验证、全因子分层和实际Pfa。学习器先做一个小型匹配诊断，单独检查重复正样本、场景数和正则/损失对泛化差距的影响；保持CA、DPCA power、phase和raw complex对照。该建议未启动新实验，也未改变R9冻结数据。

本阶段没有final blind、实测或生产链集成。工程与分析检查11项通过；原始train/validation cache与外部源码包未纳入提交，实验表、场景manifest、best/last/latest checkpoint、历史和恢复说明已归档。
