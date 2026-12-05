# 有限混合位姿观测下的多源误差分解研究

**研究问题。** 给一台安装的少量首轮 TCP 实测，能否把可迁移的几何与柔顺响应、同一场的局部起伏、跨轮仍保留的统计依赖分别恢复？这个问题比报告校准后平均定位误差多出两项证据要求，即分量真值上的恢复能力，以及任意查询子集上的一致联合预测。现有项目提供前者所需的虚拟监督，并冻结了后者的事件定义。[正式实验](../experiments/EXPERIMENTAL_DESIGN.md) · [代码和结果核查](../design/DEEP_LEARNING_ARCHITECTURE_SELECTION.md)

## 1. 检索与纳入

截至 2026-12-05，采用问题导向的定向综述。以[既有论文索引](../KEY_PAPERS.md)的 D24、D25 和带载模型 D02 为起点，按下表路径扩展。检查出版社、会议论文集、研究机构、作者稿或预印本。重点回查 D25 的模型冗余讨论和验证表。只从摘要可核验的工作限于摘要所述实验，保留预印本标注。近五年侧重形态迁移、集合逼近限制、条件过程与校准，较早工作用于界定数学原型。未做穷尽数据库计数或跨任务效应量合并。

|问题与代表检索词|筛选依据|入库记录|
|---|---|---|
|工业机器人 几何标定、关节刚度、带载误差补偿，industrial robot calibration / kinetostatic / partial pose / Bayesian uncertainty|明确误差来源、实测量或补偿实验；核对同机拟合与跨机迁移|D24、D25、R01–R05、R12|
|robot morphology / graph physics / differentiable Newton-Euler / hybrid residual|可迁移的物理表示、响应或归纳偏置|R06–R11|
|Deep Sets / universal approximation / Set Transformer / attentive neural processes / joint prediction|有变长条件集、查询相关读取或联合分布机制|S01–S10|
|multi-task Gaussian process / inducing variables / deep kernel learning / regression calibration / conformal|能区分边际、空间依赖、可计算密度和覆盖假设|S11–S18、T06|
|multi-task uncertainty weighting / gradient surgery / heteroscedastic NLL / AdamW / hyperparameter search|能导出损失、诊断或训练预算决策|T01–T05|

[文献数据库 CSV](DEEP_LEARNING_LITERATURE_DATABASE.csv) 共 38 条，其中直接相关 8 条，跨领域方法 30 条。每行给出稳定编号、相关性、主题、题名、作者、年份、来源、原始链接、方法、问题、主要结果、局限及迁移判断。按题名和论文身份合并版本，D02 对应 R01。综述中 R、S、T 加数字均为文献编号。两份证据表分别提供[机器人原文对照](ROBOT_EVIDENCE.md)与[集合学习、条件过程和随机场](SET_AND_FIELD_EVIDENCE.md)。

## 2. 从总误差补偿到来源辨识

D24 说明同一运动链可容纳多个误差子模型。D25 把更多效应放进可微链，验证表显示综合定位改善，同时指出子模型可能产生相同方向的关节位移。R01 的带载静力学加 GPR 与本项目组合最接近，但若直接把物理拟合后的全部残差当作 R，残差也会包含遗漏的几何项、柔顺项及测量误差。国内的关节刚度辨识、并联与串联混合补偿工作提供了参数学习、输出残差和两阶段补偿三个可对照位置。机器人形式和误差指标不同，数值不可拼成排行榜。[D24](https://doi.org/10.1109/TASE.2023.3328835) · [D25](https://arxiv.org/abs/2601.16638) · [R01](https://ieeexplore.ieee.org/document/10462209/) · [中文论文核查](ROBOT_EVIDENCE.md)

零偏的贝叶斯标定可以同时给出参数区间和工作空间精度估计。R12 在运动捕捉与激光跟踪条件下得到相近标定结果。这支持对参数不确定性做传播分析；同轮与跨轮的随机实现仍需重复观测证据。当前 $\rho=0.3$ 是虚拟生成假设，不能直接外推到实机。[R12 · NIST](https://www.nist.gov/publications/efficiently-improving-and-quantifying-robot-accuracy-situ)

若 $(\hat G,\hat E)$ 加上 $(a,-a)$，总量完全不变。有限支持对某些参数方向的响应还可能近似为零。因此优先保留分量监督、按安装收缩的物理中心和高抵消诊断。形态控制研究为共享关节模块和局部坐标提供动机，但六轴串联臂具有相同拓扑，单靠邻接无法区分形态，需要边变换、轴和实际长度。静力矩与观测映射可直接计算，本任务没有额外 PDE 边界条件。[图物理](https://proceedings.mlr.press/v80/sanchez-gonzalez18a.html) · [可微机器人](https://proceedings.mlr.press/v120/sutanto20a.html) · [MetaMorph](https://arxiv.org/abs/2203.11931)

## 3. 哪类网络值得比较

- **B 的充分训练优先。** 同一均值可来自密集重复或广泛覆盖。均值加条数能识别样本规模，但一般有限维池化有表达边界。集合逼近下界不能推出本任务必须有 512 个隐单元。对比二阶矩和距离加权摘要，比直接扩大网络更能定位问题。[S01](https://papers.neurips.cc/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html) · [S02](https://jmlr.org/papers/v23/21-0730.html)
- **E 检验两个机制。** 诱导点先处理支持间冗余，查询再按自身构型读取观测。两个模块分别移除，比较大预算与不同覆盖下的效应。若仅同轮均值改善而跨轮和来源恶化，优先检查模型是否把局部随机波动学进 G/E。[S03](https://proceedings.mlr.press/v97/lee19d.html)
- **F 有条件推进。** CNP 的逐点条件预测、NP 的全局潜变量和 ANP 的查询注意力对应不同假设。ANP 与 E 有确定路径重叠，保留同一个主干，单独加入全局仿射潜变量以分析安装歧义。GNP 及自回归条件过程提供联合预测备选，不过需要额外证明重排、边际化与任意块读取一致，当前 GP 已有此能力。[S04](https://proceedings.mlr.press/v80/garnelo18a.html) · [S06](https://openreview.net/forum?id=SkE6PjC9KX) · [S07](https://arxiv.org/abs/2101.03606) · [S09](https://arxiv.org/abs/2303.14468)
- **G 检验结构迁移。** 给定 C 的物理中心，用小幅残差对照向量和链图。只有移动到未见结构的测试阶段才能检验泛化；Validation 的尺寸组与结构簇只能显示已见范围内的脆弱性。以后若需要传播系统不确定性，再测试由名义图生成 D 的先验。[架构决策表](../design/DEEP_LEARNING_ARCHITECTURE_SELECTION.md)

## 4. 什么不确定性应当进入 R

|量|观测或模型来源|应报告什么|
|---|---|---|
|系统响应 G/E|同安装、构型及负载上的固定分量|来源均值与直接监督误差，条件欠辨识另报|
|有限支持的安装歧义|多个系统函数与同一支持相容|D 的有效参数后验或 F 的条件潜变量矩，标明模型假设|
|模型认知不确定性|有限 Train、函数族及拟合敏感性|三种子离散只是训练敏感性代理，不能涵盖全部模型偏差|
|随机场 R|安装内共享场与轮次专属场|条件均值、边际和联合协方差、联合密度与整块样本。联合推断时可含给定支持后对系统参数积分的影响|

在相同观测映射和核下，跨轮相对于同轮的均值更新乘 $\eta$，协方差缩减乘 $\eta^2$。若只输出逐点方差，任意两个边际完全相同的预测都可能给出不同的差分方差 $C_{ii}+C_{jj}-C_{ij}-C_{ji}$。因此固定多输出 GP，同一构型各负载广播同一个随机变量。深核必须先通过共同 GP 的残差诊断，再与更简单的各向异性核对照。[多任务 GP](https://proceedings.neurips.cc/paper_files/paper/2007/hash/66368270ffd51418ec58bd793f2d9b1b-Abstract.html) · [深核](https://proceedings.mlr.press/v51/wilson16.html) · [局限](https://proceedings.mlr.press/v161/ober21a.html)

保形分位数回归在合适交换性和独立校准条件下可给有限样本边际保证。这里同安装的行相关，未见型号还存在分布偏移，逐行交换假设无依据；协议也禁止另划 Validation 校准。直接评价原始分布的覆盖偏差与宽度，按安装重采样，联合块检查依赖性。任何候选的正确覆盖均待实证。[T06](https://arxiv.org/abs/1905.03222) · [S17](https://proceedings.mlr.press/v202/dheur23a.html)

## 5. 从优化文献到实验决策

任务同方差加权可处理不同量纲，梯度投影可缓解部分共享层冲突；异方差高斯回归也可能形成稳定劣解。本项目已有 Train 固定尺度，先用等权标准化来源损失，按诊断逐项引入新权重。优化器保留 AdamW，有限候选与局部细化替代全排列。文献给出优化依据，60 轮上限来自本项目更新步数与成本规划，仍需收敛曲线确认。[T01](https://arxiv.org/abs/1705.07115) · [T02](https://arxiv.org/abs/2001.06782) · [T03](https://arxiv.org/abs/2203.09168) · [T04](https://www.jmlr.org/papers/v13/bergstra12a.html) · [T05](https://arxiv.org/abs/1711.05101)

后续按[模型定义](../design/DEEP_LEARNING_MODEL_DESIGN.md)、[损失函数](../design/DEEP_LEARNING_LOSS_DESIGN.md)、[消融矩阵](../design/DEEP_LEARNING_ABLATION_DESIGN.md)、[训练方案](../experiments/DEEP_LEARNING_HYPERPARAMETER_PROTOCOL.md)和[八阶段路线](../experiments/DEEP_LEARNING_DEVELOPMENT_ROADMAP.md)执行。首轮 D 仍是需要超越的 Validation 参照。
