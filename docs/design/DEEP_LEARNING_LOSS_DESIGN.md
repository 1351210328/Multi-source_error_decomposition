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
3. 每轮推理用支持预测中心构造 R 创新，按冻结评分器比较来源、总量、联合密度和覆盖。主比较对 GP 停止梯度。若将一个已截断梯度的 NLL 加入日志，它不会训练网络。R 通过独立的 Train 场拟合和 Validation 选型参与，Y 由闭合方程获得。

### F 的变分项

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

## 3. R 的独立似然与可选联合试验

对每安装取与 A 同一规则的不同构型和三轮 R，给定坐标构造 $K_\gamma=K_{\rm repeat}\otimes K_{\rm space}\otimes\Sigma$，先固定排布为轮、构型、轴。训练用各安装的高斯负对数似然均值，三轮相关矩阵在共享方向和两个差分方向的特征值为 $1+2\eta,1-\eta,1-\eta$。长度与幅度为正，$0\le\eta<1$。沿用[现有拟合](../../src/models/ger_v0/probability.py)的原单位约定。观测错差独立从 Train 交叉拟合获得。

评价时构型块 $I$ 令 $D=I_{|I|}\otimes D_R$，$e=D^{-1}(r_I-\mu_I)$，$C=D^{-1}C_{II}D^{-1}=LL^\top$，$k=6|I|$。

$$
\ell_I=\frac{\|L^{-1}e\|^2+2\sum_a\log L_{aa}+k\log(2\pi)}{2k}.
$$

边际用单点，联合用 8 构型，4 个近邻块加 4 个均匀块，任务分别报告。最大化各点密度乘积无法估计非对角块。样本 ES/VS、经验二阶矩、50/80/95% 边际覆盖、同时带和宽度均按[正式 §9.3](../experiments/EXPERIMENTAL_DESIGN.md)，无效分解显式报失败。覆盖率受离散指示和组间抵消影响，直接优化可通过扩大区间获得虚假收益。验证后不拟合缩放器。

**可选，一次只放开一项。** 若分量误差下降而 R 残差仍系统偏移，先固定核试 $\mathcal J+\lambda_R\langle(\bar\ell_A+\bar\ell_B)/2\rangle$，$\bar\ell$ 为 Train 查询联合块平均，$\lambda_R\in\{0.01,0.1\}$。仅通过支持中心的创新传播，局部线性化 H 固定。另试 $\lambda_Y\in\{0.01,0.1\}$ 乘两任务平均的 $L_Y$，$Y$ 用各自真实轮次、预测中保留 GP 均值梯度。比较高抵消 G/E、跨轮 R 和总量，防止靠挪动来源取胜。此处是判别式条件风险，同一支持已经用于中心，禁止再乘一次独立支持似然。

**深核另案。** 只有距离分箱呈稳定二阶矩残差时，固定系统预测，替换空间核为

$$
k_\alpha(q,q')=(1-\alpha)k_0(q,q')+\alpha k_{3/2}(f_\omega(q,r),f_\omega(q',r)),\quad 0\le\alpha\le1 .
$$

$r$ 仅含可见名义结构及掩码，$f_\omega$ 为两层 32 宽、输出 8 维的共享映射，逐构型计算，禁用负载、支持观测、查询集合统计和 ID。固定核的拉回及非负和保持半正定，同构型同轮跨负载共享。先用 Train 重复场似然，比较 $\alpha=0,0.25,1$ 与仅改轴向长度尺度的 ARD，监测特征塌缩、条件数、跨点误差和时间。只有联合分数和依赖诊断同时支持，才值得承担新核成本。[S13](https://proceedings.mlr.press/v51/wilson16.html) · [S14](https://proceedings.mlr.press/v161/ober21a.html)

## 4. 何时改变优化目标

|诊断|单独试验|判读|
|---|---|---|
|少量极端项主导梯度|标准化残差 $r$ 用 $r^2$ 当 $\lvert r\rvert\le\delta$，否则 $2\delta\lvert r\rvert-\delta^2$，$\delta=1,2$|Huber 改变统计目标，需同时报告尾部和均值风险，保留全部样本|
|来源尺度归一后训练速度仍悬殊|以 $\frac12\sum_X(e^{-s_X}L_X+s_X)$ 学习全局对数方差，初始 0|监测难任务是否被降权。这里的 $s_X$ 只平衡任务。[T01](https://arxiv.org/abs/1705.07115)|
|共享层反复出现负夹角且一项退化|记录 $g_G^\top g_E/(\lVert g_G\rVert\lVert g_E\rVert)$，零范数单列；负内积时以 $g_i-(g_i^\top g_j)g_j/\lVert g_j\rVert^2$ 对原梯度双向投影，独立头保持原梯度|额外反传开销与改善并报。[T02](https://arxiv.org/abs/2001.06782)|
|同构型负载差分偏差|用 Train 查询配对真差，惩罚 $D_E^{-1}[(\hat E_l-\hat E_k)-(E_l-E_k)]$ 的均方，按构型平均，初试 0.01|需核实有效质量与质心配对。约束来自静力响应和实有监督，避免人为 PDE 或单调性假设|
|逐点方差头吞掉均值误差|仅在独立高斯对照记录均值梯度随方差变化及误差分箱|方差增大可压低均值梯度，训练重加权不能替代原联合 NLL 评分。[T03](https://arxiv.org/abs/2203.09168)|
