# 来源监督、系统潜变量与条件场的训练目标

[模型定义](DEEP_LEARNING_MODEL_DESIGN.md) · [超参数协议](../experiments/DEEP_LEARNING_HYPERPARAMETER_PROTOCOL.md) · [文献数据库 T01–T06](../research/DEEP_LEARNING_LITERATURE_DATABASE.csv)

## 1. 先固定所估计的量

给定白名单输入 $\mathcal I=(x_Q,x_S,o_S,m)$，最小二乘的目标为 $\mathbb E[G_Q\mid\mathcal I]$ 与 $\mathbb E[E_Q\mid\mathcal I]$。任意函数 $a(\mathcal I)$ 将输出改成 $(G+a,E-a)$，支持和查询的系统和都不变。只监督 Y 时，连支持创新和条件场都不能区分这种变化。不同负载的 R 在同一构型同轮严格相同，因此负载差能消去 R，但四态分摊允许 G 也随负载变化，强制 $\Delta G=0$ 会引入偏差。

取 Train 两折查询并集，按安装等权、安装内有效工况等权，计算 $D_X=\mathrm{diag}(\sqrt{\mathbb E_{\rm Train} X_k^2})$，$X=G,E,Y,R$。R 按唯一构型和轮次，Y 按完整行和轮次。保留原单位、有效分母和哈希，零尺度视为数据问题，暂停对应项查因。诊断子集独立拟合。训练尺度沿用原 B 的逐轴约定，另算评价分支的型号等权三维块尺度。Validation 只选择模型、配置和权重。

记 $\langle\cdot\rangle$ 为先每任务内平均，后按 13 预算、两折、安装等权。对每个任务定义

$$
L_X=\frac{1}{6u}\sum_{j\in Q}\|D_X^{-1}(\hat X_j-X_j)\|^2,\qquad
L_{\rm GE}=\tfrac12 L_G+\tfrac12 L_E .
$$

每来源各半，内部平移与旋转各三轴等权。任务 A/B 共享这项监督，避免重复计数。固定正尺度保留条件均值解，也避免仅因 mm 和 rad 的数字量级不同而改变优化重点。梯度只经过 Train 查询预测与合法支持编码。

## 2. 推荐目标与更新顺序

1. 用 Train 拟合并锁定公共输入尺度、A 的重复场似然和错差，准备 C 先验和分配矩阵。正式运行可复用训练范围和依赖哈希完全一致的既有组件。G 的缺失路径依赖已选定的同种子 B，登记依赖链。
2. 令 $w^*_j=D_{GE}^{-1}[G_j;E_j]$，$L(w)=\sum_j\|w_j-w^*_j\|^2/(12u)$。公共目标为

$$
\mathcal J_\theta=\left\langle
\mathbb E_{\nu}[L(w_\theta(z))]
+\mathbf1_F\beta_t\,\mathrm{KL}(q\Vert p)
+\mathbf1_G\lambda_{\Delta}\frac{1}{12u}\sum_j\|\Delta_j\|^2
\right\rangle .
$$

B、E、G 的 $\nu$ 为确定性点质量，F 用识别分布 $q$。G 的 $\Delta$ 在标准化空间，初值 $\lambda_\Delta=0.01$，建议在 0、0.001、0.01、0.1 比较，防止小残差掩盖基准已有精度。只在物理分支计算惩罚，回退样本记录冻结损失，梯度为零。若整个微批无有效梯度，合并到下一有效更新，记录有效分母，避免仅权重衰减产生更新。

### 2.1 首轮优化边界

先由 Train 独立拟合 §3 的群体参数，再训练以下网络。每次推理在当次支持上计算条件状态。只有神经网络训练阶段使用下表的反向传播路径。

|模型|优化目标|由梯度更新|冻结和仅推理路径|
|---|---|---|---|
|B|$L_{\rm GE}$|共享行编码及 $\phi,\rho,\psi$ 的权重与偏置|冻结输入与目标尺度。支持行解码为创新中心、条件场和总量仅用于推理与评分|
|E|$L_{\rm GE}$|行投影、ISAB 及诱导点、PMA 及种子、查询交叉注意力与解码头|同 B，注意力可从来源梯度学习|
|F|$\mathbb E_q L+\beta_t\mathrm{KL}(q\Vert p)$|确定路径、支持先验网、训练识别网、均值与载荷头|识别网只在 Train 训练，推理使用支持先验均值，不读取查询标签|
|G|$L_{\rm GE}+\lambda_\Delta L_\Delta$|图节点和边编码、消息与更新、行和支持编码、残差头|名义物理计算、C 的先验与 MAP 路径、同种子 B 回退全部冻结。训练与推理都要按实际支持计算中心|

现有 B 的 `fold_loss` 只对查询 12 维预测计算平方损失，优化器只接收网络参数。`centers` 和 `condition` 走推理模式。E/F/G 为下一阶段设计。首轮所有模型的 R Joint NLL、ES、VS 和覆盖指标只供评估与选择，**R Joint NLL 不向神经网络反传**。GP 的独立 Train 拟合与神经网络的 AdamW 更新各自完成。每轮 424 个安装监控，完整 2,120 个安装的 V1 才决定正式检查点和早停，执行频率见[超参数协议](../experiments/DEEP_LEARNING_HYPERPARAMETER_PROTOCOL.md)。[B 训练](../../src/models/ger_set/train.py#L31) · [B 推理](../../src/models/ger_set/model.py#L97)

### 2.2 F 的变分项

对角高斯令 $v$ 为方差，逐任务计算一次

$$
\mathrm{KL}(q\Vert p)=\frac12\sum_{k=1}^{d_z}
\left[\log\frac{v_{p,k}}{v_{q,k}}+
\frac{v_{q,k}+(\mu_{q,k}-\mu_{p,k})^2}{v_{p,k}}-1\right].
$$

$\beta_t=0.01\min(1,t/5)$，$t$ 从第 1 轮起。KL 对潜维求和，对查询不复制。初值考虑 16 维和已平均的重建项，随潜维同时记录每维 KL 和加权项比例。它是带权变分重建目标，只有按实际似然归一化同步调整 KL 系数时才可等同标准负 ELBO。仿射解码允许无采样精确平均

$$
\mathbb E_q L=L(w(\mu_q))+\frac1{12u}\sum_j\mathrm{tr}(L_j V_q L_j^\top).
$$

实现首选解析式，用共享重参数采样作单测。只在 Train 识别路径读取 $w^*$，支持先验路径以 KL 学习。每轮比较识别重建与支持先验均值预测，报告逐维 KL、载荷范数、跨查询系统协方差和系统区间覆盖与宽度。若 $q\simeq p$ 且 $L_j$ 消失，则退化为确定头；若识别曲线好而先验误差持续大，说明依赖训练标签。两者均不支持继续增加潜维。

## 3. A 的独立 Train 拟合与冻结对象

### 3.1 三轮真场拟合空间核

以下按研究基准 `4265e03064fb6fe82f741285e5402ec82475d5e9` 的实际调用链核查。`Production.train_labels` 从 Train 的 `truth.npz` 直接返回拼接的 G/E 和单独的 R。`fit` 将 `r[ids]` 传入 `fit_kernel`，核拟合使用真实 R 标签。网络预测、实测总位姿减预测系统中心的残差均未参与核估计。支持请求始终隔离隐藏分量。[标签入口](../../src/models/ger_v0/data.py#L159) · [Train 数据流](../../src/models/ger_v0/train.py#L66) · [核拟合](../../src/models/ger_v0/probability.py#L34)

原始 `Settings` 的 128 个安装是默认值。竞赛 [A 配置](../../configs/model_competition/A.json) 指定 7,419 个，[基线入口](../../src/model_competition/baseline.py) 强制核对安装数等于完整 Train。种子 731 控制面板和抽取顺序，每安装无放回抽 64 个不同构型，每构型取三轮六轴各一次，同构型多负载共用一个场值。行程可见时关节向量除以各轴限位差，隐藏时除以全 Train 关节逐轴标准差，两种坐标分别拟合。诊断阶段的 848 安装前置拟合需独立配置和标识，不能直接复用全量参数。

按实现的**构型、轮次、轴**顺序展平，设 $n_i$ 为安装 $i$ 的抽样构型数，$d$ 为归一化关节距离。零均值可分离模型为

$$
K_i=K_{s,i}(\ell)\otimes C(\eta)\otimes\Sigma,\qquad
k_s(d)=(1+\sqrt3 d/\ell)\exp(-\sqrt3 d/\ell),
$$

$$
C(\eta)=(1-\eta)I_3+\eta\mathbf1\mathbf1^\top,\qquad
\Sigma=\operatorname{diag}(\sigma_t^2 I_3,\sigma_r^2 I_3).
$$

每个可见性分支共用一个空间长度、一个重复相关系数和两组幅值。先验轴间非对角项固定为零，三平移轴共享一个方差，三旋转轴共享另一个。轴向相关可在部分观测条件化时由观测映射引入。生成器设定 0.3，模型从 Train 估计 $\eta$。

**剖面似然。** 对每个候选长度计算 $L_iL_i^\top=K_{s,i}+10^{-9}I$，按空间维白化 $z_i=L_i^{-1}R_i$，$R_i$ 排成 $n_i\times18$。此稳定项仅限此处的拟合计算。记 $\bar z_{ija}$ 为第 $j$ 个构型第 $a$ 轴的三轮均值，$N$ 为安装数。对每个轴组 $b$ 解析消去方差

$$
\widehat{\sigma_b^2}=\frac{1}{9N}\sum_{i=1}^N\frac{1}{n_i}
\sum_{j=1}^{n_i}\sum_{a\in b}
\left[\frac{3\bar z_{ija}^{\,2}}{1+2\eta}
+\frac{\sum_{k=1}^3(z_{ijka}-\bar z_{ija})^2}{1-\eta}\right].
$$

两个分母对应重复均值方向和两个正交差分方向的特征值。分母 $9N$ 来自每组三轴、三轮及安装等权。将方差代回每安装除以构型数后取均值的高斯负对数似然，保留空间和重复矩阵的对数行列式。L-BFGS-B 从 $(\log 0.5,0.15)$ 出发优化 $(\log\ell,\eta)$，$\ell\in[0.005,50]$，$\eta\in[0,0.995]$，上限 60 次迭代。模型保存各轴标准差。下表是已归档 A 的拟合值，供复核。[历史训练汇总](../../reports/model_competition/ger_20261204_48dafda/training_summary.json#L59)

|限位分支|长度 $\ell$|重复相关 $\eta$|平移标准差 mm|旋转标准差 rad|迭代|
|---|---:|---:|---:|---:|---:|
|可见|0.418197|0.299868|0.705905|0.0000998975|4|
|隐藏|1.210734|0.299689|0.705950|0.0000987952|5|

### 3.2 系统中心错差的独立估计

A 在 **Train 安装之间** 随机分三折。对每折，用其余两折的充分统计量以岭系数 0.01 拟合 G/E 系数，输入尺度共用全 Train 统计。对留出安装分别在 full、no_physical、no_load、native 四种特征视图计算系统预测误差 $e_{ql}=(\hat G_{ql}-G_{ql})+(\hat E_{ql}-E_{ql})$。仅遮挡实测旋转不改变 A 的名义行特征。该误差由系统标签构造，R 未混入。对每个安装、视图、轴，记 $L$ 为负载数、$\bar e_q$ 为负载均值，则

$$
v_e=\frac{L}{L-1}\operatorname{mean}_{q,l}(e_{ql}-\bar e_q)^2,\qquad
v_s=\operatorname{mean}_q\bar e_q^2-v_e/L.
$$

先对安装和四视图等权平均，再逐轴计算 `shared_error` $=\max(\overline{v_s},0)$ 和 `row_error` $=\max(\overline{v_e},(10^{-3}D_{R,aa})^2)$。两者均为方差。同一构型有 $c$ 条完整支持时，平均创新的错差方差为 `shared_error + row_error/c`。共享项和 R 各保留一次。部分观测按实际雅可比投影。这些量近似 A 的系统中心失配，可能包含偏差，不能当作已标定的传感器噪声或各神经模型完整的系统后验。[三折估计](../../src/models/ger_v0/train.py#L116) · [完整观测压缩](../../src/models/ger_v0/fast.py#L36) · [部分观测压缩](../../src/models/ger_v0/probability.py#L156)

**冻结清单。** 首轮 B/E/F/G 使用相同的 Train 输入统计、关节尺度、G/E/Y/R 逐轴尺度、两套核、共享与行级错差及固定评分面板。神经网络各自提供系统中心。G 的 C 基准内部使用 C 自己的先验、分配矩阵和错差求 MAP，最终条件场统一使用 A 的错差。D 保留历史联合推断。每次登记拟合范围、参数与依赖哈希。上述三折只估计群体错差，下一节 X6b 在每次请求内部排除直接自拟合，两者均需保留。

## 4. 固定参数下的条件预测和概率评价

1. 用全部合法支持预测查询 G/E。对正式 B/E/G 和晋级的 F，固定权重分别执行必做 X6a（同集支持中心）与 X6b（按唯一构型交叉预测支持中心）。X6b 起始 $K=\min(5,\text{唯一支持构型数})$，不足两个构型记不可评价。每折将留出构型全部负载的实测一起隔离，重新计算上下文、F 支持先验、G 的 C MAP 或 B 回退。只用留出的名义工况解码，待中心确定后才使用对应观测。每行恰好得到一次折外中心。查询中心始终来自全支持，G/E 查询输出应一致。[分组与推理规格](DEEP_LEARNING_MODEL_DESIGN.md) · [配对实验](DEEP_LEARNING_ABLATION_DESIGN.md)
2. 令 $s_i=\hat G_i+\hat E_i$。完整实测用 $d_i=\operatorname{chartLog}(T_{obs,i}T_{00,i}^{-1})-s_i$，部分观测用 $d_i=o_i-h_i(s_i)$ 与 $H_i=\partial h_i/\partial s_i$。仅位置时用世界系 TCP 位置映射的毫米差。创新同时包含场与系统中心误差。合并原顺序全部创新后，仅对统一 GP 条件化一次。固定支持协方差 $W$ 和查询至观测的交叉块 $B_a$ 时，$\mu_a=B_a W^{-1}d_S$，$C_a=K_{PP}-B_a W^{-1}B_a^\top$，任务 B 的交叉块为任务 A 的 $\eta$ 倍。完整姿态两模式的预测协方差和区间宽度应相同，但均值、经验覆盖、二阶矩误差和 NLL 可变化。仅位置时线性化点变化还会改变 $H_i$ 和协方差。各折条件集相互重叠，交叉预测仅减少直接自拟合。
3. 按唯一构型向各负载广播 $\mu_a$，$\hat Y=\hat G+\hat E+\mu_a$。由 $\operatorname{chartExp}(\hat Y)T_{00}$ 还原 TCP，离线计算位置 RMSE 与旋转测地 RMSE。R 直接按对应轮次的唯一构型真值评分。四类神经模型给出固定系统中心下的 plug-in 条件场。$C_a$ 描述 R，未自动传播 G/E 的认知不确定性。F 另报 $L_iV_pL_j^\top$ 还原后的系统潜变量协方差、跨种子敏感性以及 R 条件分布，三者分别解释。D 在其线性高斯假设下对有效参数与场做联合更新，保留后验交叉项，作为完整概率推断对照。[D 的交叉协方差](../../src/models/ger_joint/model.py)

评价时构型块 $I$ 令 $D=I_{|I|}\otimes D_R$，$e=D^{-1}(r_I-\mu_I)$，$C=D^{-1}C_{II}D^{-1}=LL^\top$，$k=6|I|$。

$$
\ell_I=\frac{\|L^{-1}e\|^2+2\sum_a\log L_{aa}+k\log(2\pi)}{2k}.
$$

边际用单点，联合用 8 构型，4 个近邻块加 4 个均匀块，任务分别报告。最大化各点密度乘积无法估计非对角块。样本 ES/VS、经验二阶矩、50/80/95% 边际覆盖、同时带和宽度均按[正式 §9.3](../experiments/EXPERIMENTAL_DESIGN.md)，无效分解显式报失败。覆盖率受离散指示和组间抵消影响，直接优化可通过扩大区间获得虚假收益。验证后不拟合缩放器。

## 5. 交叉预测诊断完成后的独立扩展

**可选的 R 梯度实验。** 必须先完成 X6a/X6b，分预算报告直接自拟合的证据或差异很小的结果。独立登记本实验的支持创新模式和折分，三组固定同一模式，优先使用可行的 X6b。在 G/E 直接监督基础上，只改变条件 Joint NLL 的梯度权重

$$
\mathcal J_{\rm ext}=\mathcal J_\theta+\lambda_R L_R,\qquad
L_R=\left\langle\frac12\sum_{a\in\{A,B\}}
\frac1{8}\sum_{I\in\mathcal B}\ell_{a,I}\right\rangle,
\qquad\lambda_R\in\{0,0.01,0.1\}.
$$

$\mathcal B$ 为 Train 查询按相同规则生成的八个固定块，$\ell$ 用 §4 完整条件协方差及正确轮次的 Train 查询 R 标签。$\lambda_R=0$ 为无概率梯度对照，B/E 的基础项即 $L_{\rm GE}$，F/G 分别保留 KL 与残差正则。各块和任务求平均表示条件风险，重叠块不作独立样本，同一支持观测不再附加一次独立似然。F 在这一项只走支持先验均值。固定核、错差及物理前置模块，保留从联合块均值经支持创新到系统中心的梯度。完整姿态该路径即核固定时的均值梯度，部分观测前向重算 $H$，反向固定 $H$ 并标为近似梯度。实施时需另建可微求解路径，先与冻结推理逐块对齐，再核查有限差分，现有 NumPy 推理路径不能直接用于反传。

按相同种子、预算与检查点规则，配对评价 G/E 两组来源误差、高抵消恢复、A/B 的 R 均值、联合 NLL、ES/VS、覆盖和协方差误差，以及 Y 的位置和测地误差。若仅同轮受益或来源明显变差，记录取舍。此项不进入首轮架构主比较。

**Y 梯度另案。** 另试 $\lambda_Y\in\{0.01,0.1\}$ 乘两任务平均的 $L_Y$，$Y$ 用各自真实轮次、预测中保留 GP 均值梯度。固定 $\lambda_R=0$，独立检验总量监督是否改变来源归属。

**深核另案。** 只有距离分箱呈稳定二阶矩残差时，固定系统预测，替换空间核为

$$
k_\alpha(q,q')=(1-\alpha)k_0(q,q')+\alpha k_{3/2}(f_\omega(q,r),f_\omega(q',r)),\quad 0\le\alpha\le1 .
$$

$r$ 仅含可见名义结构及掩码，$f_\omega$ 为两层 32 宽、输出 8 维的共享映射，逐构型计算，禁用负载、支持观测、查询集合统计和 ID。固定核的拉回及非负和保持半正定，同构型同轮跨负载共享。先用 Train 重复场似然，比较 $\alpha=0,0.25,1$ 与仅改轴向长度尺度的 ARD，监测特征塌缩、条件数、跨点误差和时间。只有联合分数和依赖诊断同时支持，才值得承担新核成本。[S13](https://proceedings.mlr.press/v51/wilson16.html) · [S14](https://proceedings.mlr.press/v161/ober21a.html)

## 6. 何时改变优化目标

|诊断|单独试验|判读|
|---|---|---|
|少量极端项主导梯度|标准化残差 $r$ 用 $r^2$ 当 $\lvert r\rvert\le\delta$，否则 $2\delta\lvert r\rvert-\delta^2$，$\delta=1,2$|Huber 改变统计目标，需同时报告尾部和均值风险，保留全部样本|
|来源尺度归一后训练速度仍悬殊|以 $\frac12\sum_X(e^{-s_X}L_X+s_X)$ 学习全局对数方差，初始 0|监测难任务是否被降权。这里的 $s_X$ 只平衡任务。[T01](https://arxiv.org/abs/1705.07115)|
|共享层反复出现负夹角且一项退化|记录 $g_G^\top g_E/(\lVert g_G\rVert\lVert g_E\rVert)$，零范数单列；负内积时以 $g_i-(g_i^\top g_j)g_j/\lVert g_j\rVert^2$ 对原梯度双向投影，独立头保持原梯度|额外反传开销与改善并报。[T02](https://arxiv.org/abs/2001.06782)|
|同构型负载差分偏差|用 Train 查询配对真差，惩罚 $D_E^{-1}[(\hat E_l-\hat E_k)-(E_l-E_k)]$ 的均方，按构型平均，初试 0.01|需核实有效质量与质心配对。约束来自静力响应和实有监督，避免人为 PDE 或单调性假设|
|逐点方差头吞掉均值误差|仅在独立高斯对照记录均值梯度随方差变化及误差分箱|方差增大可压低均值梯度，训练重加权不能替代原联合 NLL 评分。[T03](https://arxiv.org/abs/2203.09168)|
