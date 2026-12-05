# 支持集合、神经过程与随机场的证据边界

在主视图的历史 Validation 中，单轮模型 B 比 A 的 G、E 标准化误差分别低 0.07809、0.26050，两个配对区间均在零以上。B 仍落后于物理模型，缺失物理或负载信息时又能改善物理模型的回退分支。这个组合提示应分别检验训练轮数、支持聚合与先验可用性。下文只据原作推演可检验的机制，历史结果沿用旧六轴口径。[历史比较](../model_competition/VALIDATION_COMPARISON.md) · [可见性消融](../model_competition/ABLATION_RESULTS.md) · [架构取舍](../design/DEEP_LEARNING_ARCHITECTURE_SELECTION.md)

## 1. 聚合丢失了什么

Deep Sets 以共享行函数配合求和实现排列不变。模型 B 的行表示还携带可测通道掩码，聚合使用均值与对数计数。固定预算下，若两组支持映射到相同摘要，则给定同一查询，任何确定性读出都给出相同结果。连续集合函数的最坏情形构造表明，通用逼近需要充分的潜在维数。把这一结果直接解释成“512 条支持至少需要 512 个隐藏单元”缺少依据，六轴机器人上需要逼近的是特定的条件响应。[现有编码器](../../src/models/ger_set/model.py) · [S01 Deep Sets](https://papers.neurips.cc/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html) · [S02 Universal Approximation of Functions on Sets](https://jmlr.org/papers/v23/21-0730.html)

模型 E 可分别检验两种信息。支持自注意力让同构型的不同负载行在聚合之前交互，查询交叉注意力允许远近查询读取不同支持邻域。Set Transformer 的诱导点减少支持间全连接开销；ANP 的经验结果直接涉及全局摘要在靠近已知点时出现的欠拟合。设支持和查询行数为 $n,m$，诱导点数为 $u$，固定通道宽度时支持自注意力的配对项从 $n^2$ 变为约 $2nu$，直接查询到支持的读取仍有 $mn$ 项。大规模时空模型还可用扫描注意力降低显存，但其平移不变性依赖于所选坐标。机械臂改变关节角可同时改变重力矩与雅可比，该先验需另行论证。[S03 Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks](https://proceedings.mlr.press/v97/lee19d.html) · [S06 Attentive Neural Processes](https://openreview.net/forum?id=SkE6PjC9KX) · [S10 Scalable Spatiotemporal Inference with Biased Scan Attention Transformer Neural Processes](https://arxiv.org/abs/2506.09163)

**可证伪的检验。** 先让 B 与 E 获得相同的多轮训练和选择机会，再分别移除支持间交互、查询特异读出，加入参数量匹配的逐行网络。沿用 V2 四格和锚点，固定预算与负载直方图，报告查询至最近支持距离和 G/E 的配对差。若只改善任务 A 的 Y，来源质量和任务 B 的概率表现没有同步改善，应核查模型是否把局部随机波动吸收到系统中心。近邻距离只能由评测端按冻结规则计算；模型看不到被遮蔽的关节行程。[正式选样](../experiments/EXPERIMENTAL_DESIGN.md#6-v2支持预算与观测信息充分性实验)

## 2. 条件均值与函数级分布

CNP 可以高效地从变长上下文预测各查询的分布，但逐点因子化后，固定支持下各查询间条件协方差为零。NP 令所有查询共享随机潜变量，可通过共同抽样产生相关函数。ANP 进一步让查询读取局部支持。TNP 说明可将条件推断写成带可见性约束的序列预测；自回归 CNP 用链式分解生成相关输出。序列方案要额外说明任意查询调序与删点对边缘分布的影响。这里选择保留共享 GP 作为主试验的 R 分布接口，以便直接检查这些性质。[S04 Conditional Neural Processes](https://proceedings.mlr.press/v80/garnelo18a.html) · [S05 Neural Processes](https://arxiv.org/abs/1807.01622) · [S08 Transformer Neural Processes: Uncertainty-Aware Meta Learning Via Sequence Modeling](https://proceedings.mlr.press/v162/nguyen22b.html) · [S09 Autoregressive Conditional Neural Processes](https://arxiv.org/abs/2303.14468)

对模型 F，令 $z\sim p(z\mid S)$，$a_i(z)=\hat G_i(z)+\hat E_i(z)$。给定支持，同一安装的所有查询共享同一个 $z$ 样本。系统分量间可估计

$$
\operatorname{Cov}_{z\mid S}(a_i,a_j)
= \mathbb E[a_i a_j^\top]-\mathbb E[a_i]\mathbb E[a_j]^\top.
$$

逐查询独立重抽会丢失该交叉项。训练识别网络若读取 Train 查询监督，Validation 和推理必须只走支持侧分布。检查 KL 轨迹、跨样本解码方差、固定潜变量的预测损失变化，并与同容量的确定性 E 配对。主试验若只用预测中心条件化场，则上述系统协方差只供内部诊断。进一步传播有赖于一致的联合观测模型，需同时处理系统与场的后验交叉项。[训练协议](../experiments/DEEP_LEARNING_HYPERPARAMETER_PROTOCOL.md) · [联合推断对照](../model_competition/PHYSICS.md)

## 3. R 联合预测的最小约束

GNP 展示了如何把条件高斯过程作为神经模型的输出。多任务 GP 提供输入核与任务协方差的分解，并指出某些无噪声块设计会出现任务间信息转移抵消。是否能从首轮预测第二轮取决于支持观测方程和核的联合结构。模型含有共享特征本身不足以证明跨轮借力。[S07 The Gaussian Neural Process](https://arxiv.org/abs/2101.03606) · [S11 Multi-task Gaussian Process Prediction](https://proceedings.neurips.cc/paper_files/paper/2007/hash/66368270ffd51418ec58bd793f2d9b1b-Abstract.html)

对固定支持和任意有序子集 $I$，令 $P_I$ 为选择构型及其全部六轴的矩阵。要求 $\mu_I=P_I\mu$、$C_I=P_I C P_I^\top$。若后续研究改变核，可从共享映射和半正定因子开始，例如

$$
K((q,k),(q',k'))=k_0(f_\theta(q),f_\theta(q'))\,B\,T_{kk'},\quad
B=LL^\top,\qquad T=(1-\eta)I+\eta\mathbf1\mathbf1^\top,\quad 0\le\eta<1.
$$

标量核 $k_0$ 必须正半定。特征映射在同一安装与视图下固定，并按相同构型去重；改变查询块、负载或行排列不应改变同一场位置的特征。该式是后续研究的约束示例。历史核拟合使用两个组尺度的对角输出，模型 B 使用固定核。深核论文说明可通过学习输入变换获得更灵活的相似性；后续反例显示过参数化表征即使用边际似然训练也可能过拟合。应在固定系统中心、观测错差和评分面板下比较原核与深核，尤其检查远距离错误相关和近距离过度收缩。[S13 Deep Kernel Learning](https://proceedings.mlr.press/v51/wilson16.html) · [S14 The promises and pitfalls of deep kernel learning](https://proceedings.mlr.press/v161/ober21a.html)

在当前支持规模下，先按唯一构型压缩重复负载。在完整观测、同轴独立行错差方差为 $v$ 的条件下，$l$ 条同构型行平均后仅这一项降为 $v/l$，共享错差和随机场仍各保留一次。若实际耗时仍由求解主导，再研究诱导变量下界近似。用精确解报告各距离分箱的协方差差异、联合 NLL、时间和峰值内存，防止仅靠点预测误差接受近似。[现有精确路径](../../src/models/ger_v0/fast.py) · [S12 Variational Learning of Inducing Variables in Sparse Gaussian Processes](https://proceedings.mlr.press/v5/titsias09a.html)

## 4. 覆盖率能支持什么结论

总体分位数覆盖可掩盖组内偏差。例如两个等规模组的 80% 区间实测覆盖为 65% 与 95%，合并覆盖正好 80%。按预测分布条件化的校准定义能发现部分此类偏差。大规模回归研究还显示校准改善和分布尖锐度可能存在取舍。冻结协议下同时展示 50%、80%、95% 覆盖与宽度，分任务、预算和视图观察。所有区间直接来自模型预测，Validation 两物理角色合并评分。[S15 Accurate Uncertainties for Deep Learning Using Calibrated Regression](https://proceedings.mlr.press/v80/kuleshov18a.html) · [S16 Distribution calibration for regression](https://proceedings.mlr.press/v97/song19a.html) · [S17 A Large-Scale Study of Probabilistic Calibration in Neural Network Regression](https://proceedings.mlr.press/v202/dheur23a.html)

即使各轴边缘完全正确，相关系数为零和非零的两个高斯预测仍可产生不同联合风险。2026 年的多元预秩研究表明，投影选择影响对依赖错配的检测能力。本项目可直接对照既定联合块 NLL、ES、VS、跨构型协方差误差以及同构型六轴同时覆盖。六轴同时覆盖与八构型整块覆盖须用各自事件定义。预秩方法仍属后续假设，保持原选型列和等权规则。[S18 Calibrated Multivariate Distributional Regression with Pre-Rank Regularization](https://arxiv.org/abs/2601.22895) · [评分定义](../model_competition/EVALUATION.md)

历史 C 与 D 的点预测完全一致，积分使同轮联合 NLL 降低 0.014121，跨轮仅降低 0.000158，且跨轮 ES 与覆盖绝对偏差的配对区间均包含零。这一结果支持把均值变化、跨点依赖和校准分开判读。下一轮若只改变集合中心，可将 D 作为联合推断参照，并把潜变量传播或核替换列为独立对照。[配对区间及消融](../model_competition/ABLATION_RESULTS.md)
