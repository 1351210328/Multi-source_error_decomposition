# AO-LGP 数学理论导论与严格证明：摊销算子正交李代数高斯过程
## (*Amortized Operator-Orthogonal Lie-Algebraic Gaussian Processes for Multi-Source Measure Decomposition on $SE(3)$*)

---

## 1. 问题抽象：李群流形上的多算子半参数随机测度分解逆问题

设异构串联机构族为 $\mathfrak{M}$，任一机构实例 $\mathcal{M} \sim \mathfrak{P}(\mathfrak{M})$ 由其规范运动学树拓扑与几何动力学描述图 $\mathcal{G}_{\mathcal{M}} = (\mathcal{V}, \mathcal{E})$ 表征。设构型流形为紧致盒集 $\mathcal{Q}_{\mathcal{M}} = \prod_{j=1}^6 [\underline{q}_j, \overline{q}_j] \subset \mathbb{T}^6$，外加载荷（广义干预变量）空间为 $\mathcal{W} \subset \mathbb{R}^4$（质量 $m \ge 0$ 与质心偏置 $c \in \mathbb{R}^3$）。

在任意状态 $(q, w) \in \mathcal{Q}_{\mathcal{M}} \times \mathcal{W}$ 下，名义正运动学给出基准位姿 $T_0(q; \mathcal{M}) \in SE(3)$，物理系统的真实重复到达则诱导出 $SE(3)$ 上的一个条件随机测度 $\mathbb{P}(\cdot \mid q, w)$。通过右不变局部坐标图映射 $\operatorname{Log}_{\text{chart}}: SE(3) \to \mathfrak{se}(3) \cong \mathbb{R}^6$：

$$
\xi(q, w) := \operatorname{Log}_{\text{chart}}\!\big(T(q, w)\,T_0(q; \mathcal{M})^{-1}\big) \in \mathfrak{se}(3)
$$

**核心逆问题定义**：给定稀疏、可能带有**通道截断或潜变量缺失**的上下文观测集 $\mathcal{D}_S = \{(q_i, \tilde{w}_i, y_i)\}_{i=1}^b$（$b \ll \dim$），其中 $y_i = \Pi_i(\xi(q_i, w_i)) \in \mathbb{R}^{k_i}$（$k_i \in \{3, 6\}$），恢复 $\xi(q, w)$ 在以下四个物理与泛函空间上的**唯一、可辨识随机测度分解**：

$$
\xi(q, w) = \underbrace{\mathcal{L}_G^{(\mathcal{M})}(q)\,\theta_G}_{\mathbf{G}(q) \in \mathcal{H}_G} + \underbrace{\mathcal{L}_E^{(\mathcal{M})}(q, w)\,\theta_E}_{\mathbf{E}(q, w) \in \mathcal{H}_E^+} + \underbrace{f_R(q)}_{\mathbf{R}_{\text{mean}}(q) \in \mathcal{H}_{\mathcal{K}_\perp}} + \underbrace{\varepsilon(q)}_{\varepsilon(q) \sim \mathcal{N}(0,\, \Sigma_{\text{rep}}^{(\mathcal{M})}(q))}
$$

其中：
1. **载荷不变几何切算子子空间** $\mathcal{H}_G = \{\mathcal{L}_G^{(\mathcal{M})}(q)\theta_G : \theta_G \in \mathbb{R}^{d_G}\}$（$d_G = 42$），满足严格载荷不变守恒律 $\partial_w \mathbf{G}(q) \equiv 0$；
2. **正锥约束力矩等变柔顺子空间** $\mathcal{H}_E^+ = \{\mathcal{L}_E^{(\mathcal{M})}(q, w)\theta_E : \theta_E \in \mathbb{R}_+^{d_E}\}$（$d_E = 6$），其中柔顺度系数必须落入严格物理正锥 $\mathcal{C}_+ = \mathbb{R}_+^{d_E}$；
3. **算子正交补再生核希尔伯特空间（RKHS）残差场** $f_R \sim \mathcal{GP}(0, \mathcal{K}_{\perp}^{(\mathcal{M})})$，表征未建模高阶光滑空间残差；
4. **伴随推前内禀异方差偶然扩散张量场** $\Sigma_{\text{rep}}^{(\mathcal{M})}: \mathcal{Q}_{\mathcal{M}} \to \mathcal{S}_{++}^6$：由关节微观游隙 $\epsilon_q \sim \mathcal{N}(0, \operatorname{diag}(\sigma_{q,\mathcal{M}}^2))$ 与测量底噪 $\epsilon_{\text{sens}} \sim \mathcal{N}(0, \Sigma_{\text{sens},\mathcal{M}})$ 经体雅可比 $J_{\text{tcp}}(q)$ 与图伴随映射 $M_{\text{chart}}(q)$ 推前导出：

$$
\Sigma_{\text{rep}}^{(\mathcal{M})}(q) = M_{\text{chart}}(q)\Big(J_{\text{tcp}}(q)\operatorname{diag}(\sigma_{q,\mathcal{M}}^2)J_{\text{tcp}}(q)^\top + \Sigma_{\text{sens},\mathcal{M}}\Big)M_{\text{chart}}(q)^\top \in \mathcal{S}_{++}^6
$$

---

## 2. 传统 `物理 + GP/神经网络` 方法的根本数学缺陷

在统计学与反问题理论中（*Kennedy & O'Hagan, 2001, JRSS-B*; *Tuo & Wu, 2016, Annals of Statistics*; *Plumlee, 2017, JASA*），直接将物理参数模型与常规平稳核高斯过程 $f_R \sim \mathcal{GP}(0, \mathcal{K}_0)$ 相加存在两大结构性缺陷：

1. **半参数混杂（Semiparametric Confounding）**：对于 Matérn 或平方指数核 $\mathcal{K}_0$，其再生核希尔伯特空间 $\mathcal{H}_{\mathcal{K}_0}$ 在 $C^1(\mathcal{Q}_{\mathcal{M}})$ 中稠密，故光滑物理敏感度空间 $F_{\text{phys}}(q) = [\mathcal{L}_G(q),\, \mathcal{L}_E(q, 0)]$ 与 $\mathcal{H}_{\mathcal{K}_0}$ 存在非平凡交集。对任意扰动 $\delta\theta$，残差场可取 $\tilde{f}_R(q) = f_R(q) - F_{\text{phys}}(q)\delta\theta$ 保持总预测完全不变，导致参数后验发散失真、残差场窃取物理趋势。
2. **双物理算子正锥投影失真（Inter-Operator Collinear Cone Distortion）**：当外加载荷变化受限（$\Delta w \approx 0$）时，$\mathcal{L}_G(q)$ 与自重弹性 $\mathcal{L}_E(q, 0)$ 在重力主轴方向强负相关（后验协方差 $\Sigma_{GE} \neq 0$）。若对无约束高斯估计 $\hat{\theta}_E^{\text{unc}}$ 仅做欧氏截断 $\hat{\theta}_E^+ = \mathcal{P}_{\mathcal{C}_+}(\hat{\theta}_E^{\text{unc}})$ 而不联动修正 $\theta_G$，将在共线方向上引入与 $\Sigma_{GE}$ 成正比的系统性拟合偏差。

---

## 3. AO-LGP 的三大核心定理与严格数学证明

### 定理 1（算子正交投影李代数核的正定性与零窃取可辨识性定理）

**构造**：设 $\nu_{\mathcal{M}} = \frac{1}{M_\nu}\sum_{m=1}^{M_\nu} \delta_{u_m}$ 为 $\mathcal{Q}_{\mathcal{M}}$ 上的确定性低差异（Halton）求积测度，$Q_\nu = [u_1, \dots, u_{M_\nu}]^\top$。记第 $a \in \{1,\dots,6\}$ 李代数分量在无外载基准下的先验度量加权物理敏感度矩阵为 $A_a = F_{\text{phys}, a}(Q_\nu) L_z \in \mathbb{R}^{M_\nu \times d_p}$（其中 $\Sigma_z = L_z L_z^\top$），基础各向异性平稳核为 $K_{0,a}(q, q')$。定义**算子正交投影核**：

$$
\mathcal{K}_{\perp, a}^{(\mathcal{M})}(q, q') := K_{0,a}(q, q') - K_{0,a}(q, Q_\nu)\,A_a \Big(A_a^\top K_{0,a}(Q_\nu, Q_\nu) A_a + \tilde{\lambda}_{\perp, a} I_{d_p}\Big)^{-1} A_a^\top K_{0,a}(Q_\nu, q')
$$

其中 $\tilde{\lambda}_{\perp, a} > 0$ 为谱正交阈值。进一步引入方差守恒能量归一化因子（*Gu & Wang, 2018, Annals of Statistics*）$\bar{v}_a = \frac{1}{M_\nu}\sum_{m=1}^{M_\nu} \mathcal{K}_{\perp, a}^{(\mathcal{M})}(u_m, u_m) \in (0, 1]$，令 $\widetilde{\mathcal{K}}_{\perp, a}^{(\mathcal{M})} = \bar{v}_a^{-1}\mathcal{K}_{\perp, a}^{(\mathcal{M})}$，使投影核在保持严格正交零空间不变的同时严格恢复单位工作空间平均边际方差 $\mathbb{E}_{\nu_{\mathcal{M}}}[\widetilde{\mathcal{K}}_{\perp, a}^{(\mathcal{M})}(q, q)] \equiv 1$。则以下三条性质严格成立：

1. **（全局严格半正定性）** 对任意 $\tilde{\lambda}_{\perp, a} > 0$ 及任意有限构型点集 $X = \{q_1, \dots, q_N\} \subset \mathcal{Q}_{\mathcal{M}}$，格拉姆矩阵 $\mathcal{K}_{\perp, a}^{(\mathcal{M})}(X, X)$ 恒为对称半正定矩阵（若 $K_{0,a}(X, X) \succ 0$，则 $\mathcal{K}_{\perp, a}^{(\mathcal{M})}(X, X) \succ 0$）。
2. **（渐近泛函正交与零趋势窃取律）** 对随机场 $f_{R,a} \sim \mathcal{GP}(0, s_a^2 \mathcal{K}_{\perp, a}^{(\mathcal{M})})$，其在物理敏感度子空间上的投影协方差满足：

$$
\lim_{\tilde{\lambda}_{\perp, a} \to 0^+} \operatorname{Cov}\!\Big(A_a^\top f_{R,a}(Q_\nu)\Big) = \mathbf{0}_{d_p \times d_p}
$$

即在极限 $\tilde{\lambda}_{\perp, a} \to 0^+$ 下，先验与**任意观测集条件化后的后验随机场**均几乎处处满足 $\langle F_{\text{phys}, a},\, f_{R,a} \rangle_{L^2(\nu_{\mathcal{M}})} = 0$。
3. **（双算子联合唯一可辨识性）** 在无噪极限 $\Sigma_{\text{rep}} \to 0$ 且 $\tilde{\lambda}_{\perp, a} \to 0^+$ 下，若数据生成真值满足 $\xi^*(q, w) = \mathcal{L}_G(q)\theta_G^* + \mathcal{L}_E(q, w)\theta_E^* + f_R^*(q)$ 且 $\langle F_{\text{phys}, a}, f_{R,a}^* \rangle_{L^2(\nu_{\mathcal{M}})} = 0$，只要支持集上的变载差分算子 $\Delta\mathcal{L}_E(q_i, w_i - w_0)$ 满列秩（$\operatorname{rank} = d_E$）且构型点张成满秩几何敏感度（$\operatorname{rank}(\mathcal{L}_G(Q_S)) = d_G$），则真实三元组 $(\theta_G^*, \theta_E^*, f_R^*(Q_S))$ 唯一可辨识。

#### 【严格证明】

**(1) 正定性证明**：考察基础高斯过程 $g_a \sim \mathcal{GP}(0, K_{0,a})$ 与独立高斯辅助变量 $\eta_a \sim \mathcal{N}(0, \tilde{\lambda}_{\perp, a} I_{d_p})$。构造联合高斯向量：

$$
\begin{bmatrix} g_a(X) \\ A_a^\top g_a(Q_\nu) + \eta_a \end{bmatrix} \sim \mathcal{N}\!\left( \begin{bmatrix} 0 \\ 0 \end{bmatrix},\; \begin{bmatrix} K_{0,a}(X, X) & K_{0,a}(X, Q_\nu) A_a \\ A_a^\top K_{0,a}(Q_\nu, X) & A_a^\top K_{0,a}(Q_\nu, Q_\nu) A_a + \tilde{\lambda}_{\perp, a} I_{d_p} \end{bmatrix} \right)
$$

由于联合协方差矩阵是对称半正定的，且右下块 $H_a + \tilde{\lambda}_{\perp, a} I_{d_p} \succ 0$（因 $H_a = A_a^\top K_{0,a}(Q_\nu, Q_\nu) A_a \succeq 0$ 且 $\tilde{\lambda}_{\perp, a} > 0$），根据高斯条件分布的 Schur 补定理，给定线性泛函观测 $A_a^\top g_a(Q_\nu) + \eta_a = 0$ 后，$g_a(X)$ 的条件协方差矩阵恰为 $\mathcal{K}_{\perp, a}^{(\mathcal{M})}(X, X)$。对称半正定矩阵关于正定主子块的 Schur 补必半正定（当 $K_{0,a}(X, X) \succ 0$ 时，因联合矩阵严格正定，其 Schur 补亦严格正定）。

**(2) 渐近正交与零窃取证明**：记 $H_a = A_a^\top K_{0,a}(Q_\nu, Q_\nu) A_a \succeq 0$，取谱分解 $H_a = U \operatorname{diag}(\mu_1, \dots, \mu_{d_p}) U^\top$（$\mu_k \ge 0$）。直接计算投影向量 $Z_a = A_a^\top f_{R,a}(Q_\nu)$ 的先验协方差：

$$
\frac{1}{s_a^2}\operatorname{Cov}(Z_a) = A_a^\top \mathcal{K}_{\perp, a}^{(\mathcal{M})}(Q_\nu, Q_\nu) A_a = H_a - H_a (H_a + \tilde{\lambda}_{\perp, a} I)^{-1} H_a = U \operatorname{diag}\!\left(\frac{\tilde{\lambda}_{\perp, a}\mu_k}{\mu_k + \tilde{\lambda}_{\perp, a}}\right) U^\top
$$

对每个 $\mu_k = 0$，对应对角元恒为 $0$；对每个 $\mu_k > 0$，当 $\tilde{\lambda}_{\perp, a} \to 0^+$ 时，$\frac{\tilde{\lambda}_{\perp, a}\mu_k}{\mu_k + \tilde{\lambda}_{\perp, a}} \to 0$。故 $\operatorname{Cov}(Z_a) \to \mathbf{0}$。进一步，由于高斯条件化保持先验零方差线性约束不变（对任意观测向量 $Y$，$\operatorname{Var}(Z_a \mid Y) \preceq \operatorname{Var}(Z_a) = \mathbf{0}$ 且 $\mathbb{E}[Z_a \mid Y] = \operatorname{Cov}(Z_a, Y)\Sigma_Y^{-1}Y = \mathbf{0}$），后验分布下同样几乎处处有 $A_a^\top f_{R,a}(Q_\nu) = 0$。由于 $L_z$ 非奇异，等价于 $F_{\text{phys}, a}(Q_\nu)^\top f_{R,a}(Q_\nu) = 0$。

**(3) 联合唯一可辨识性证明**：设两组解 $(\theta_G, \theta_E, f_R)$ 与 $(\theta_G^*, \theta_E^*, f_R^*)$ 产生相同的观测场 $\xi(q, w) \equiv \xi^*(q, w)$。对同一构型 $q$ 取外载差分 $(w - w_0)$：因 $\mathcal{L}_G(q)$ 与 $f_R(q)$ 均与 $w$ 无关，相减立得 $\Delta\mathcal{L}_E(q, w - w_0)(\theta_E - \theta_E^*) = 0$。由变载激励满列秩假设知 $\theta_E = \theta_E^*$。代回 $w = 0$ 得 $\mathcal{L}_G(q)(\theta_G - \theta_G^*) + (f_R(q) - f_R^*(q)) = 0$。在 $Q_\nu$（或包含 $Q_S$ 的支撑测度）上左乘 $\mathcal{L}_G(Q_\nu)^\top$，由性质 (2) 的正交性 $\mathcal{L}_G(Q_\nu)^\top (f_R(Q_\nu) - f_R^*(Q_\nu)) = 0$，得 $\mathcal{L}_G(Q_\nu)^\top \mathcal{L}_G(Q_\nu)(\theta_G - \theta_G^*) = 0$。由几何敏感度满列秩知 $\theta_G = \theta_G^*$，进而 $f_R(Q_S) = f_R^*(Q_S)$。证毕。 $\blacksquare$

---

### 定理 2（共线物理算子的正锥马氏—Schur 最优投影定理）

设给定观测集 $\mathcal{D}_S$ 后，无锥约束联合高斯后验在物理参数 $z = (\theta_G, \theta_E) \in \mathbb{R}^{d_G + d_E}$ 上的均值与协方差分块为：

$$
\hat{z}^{\text{unc}} = \begin{bmatrix} \hat{\theta}_G^{\text{unc}} \\ \hat{\theta}_E^{\text{unc}} \end{bmatrix}, \qquad \Sigma_{z \mid \mathcal{D}_S} = \begin{bmatrix} \Sigma_{GG} & \Sigma_{GE} \\ \Sigma_{EG} & \Sigma_{EE} \end{bmatrix} \succ 0, \qquad \Lambda_{z \mid \mathcal{D}_S} = \Sigma_{z \mid \mathcal{D}_S}^{-1} = \begin{bmatrix} \Lambda_{GG} & \Lambda_{GE} \\ \Lambda_{EG} & \Lambda_{EE} \end{bmatrix}
$$

对于任意落入物理柔顺度正锥的估计 $\hat{\theta}_E^+ \in \mathcal{C}_+ = \mathbb{R}_+^{d_E}$，在全体满足该弹性约束的几何参数 $\theta_G \in \mathbb{R}^{d_G}$ 中，**唯一极小化后验马氏能量（即最大化条件后验密度 $p(\theta_G, \hat{\theta}_E^+ \mid \mathcal{D}_S)$）**的最优几何估计为：

$$
\hat{\theta}_G^*\!\big(\hat{\theta}_E^+\big) = \arg\min_{\theta_G \in \mathbb{R}^{d_G}} \begin{bmatrix} \theta_G - \hat{\theta}_G^{\text{unc}} \\ \hat{\theta}_E^+ - \hat{\theta}_E^{\text{unc}} \end{bmatrix}^\top \Lambda_{z \mid \mathcal{D}_S} \begin{bmatrix} \theta_G - \hat{\theta}_G^{\text{unc}} \\ \hat{\theta}_E^+ - \hat{\theta}_E^{\text{unc}} \end{bmatrix} = \hat{\theta}_G^{\text{unc}} + \Sigma_{GE}\,\Sigma_{EE}^{-1}\big(\hat{\theta}_E^+ - \hat{\theta}_E^{\text{unc}}\big)
$$

且该更新相比朴素欧氏截断（令 $\theta_G = \hat{\theta}_G^{\text{unc}}$）严格降低后验负对数似然达 $\Delta \mathcal{E} = \Delta\theta_E^\top \Sigma_{EE}^{-1}\Sigma_{EG}\Lambda_{GG}\Sigma_{GE}\Sigma_{EE}^{-1}\Delta\theta_E \ge 0$（当且仅当 $\Sigma_{GE}\Sigma_{EE}^{-1}\Delta\theta_E = 0$ 时取等）。

#### 【严格证明】

记 $\Delta\theta_G = \theta_G - \hat{\theta}_G^{\text{unc}}$，$\Delta\theta_E = \hat{\theta}_E^+ - \hat{\theta}_E^{\text{unc}}$。展开二次马氏能量泛函：

$$
\mathcal{J}(\Delta\theta_G) = \Delta\theta_G^\top \Lambda_{GG}\Delta\theta_G + 2\Delta\theta_G^\top \Lambda_{GE}\Delta\theta_E + \Delta\theta_E^\top \Lambda_{EE}\Delta\theta_E
$$

因 $\Lambda_{GG} \succ 0$，对 $\Delta\theta_G$ 求一阶驻点条件得唯一全局极小点 $\Delta\theta_G^* = -\Lambda_{GG}^{-1}\Lambda_{GE}\Delta\theta_E$。利用分块逆矩阵恒等式 $\Lambda_{z \mid \mathcal{D}_S}\Sigma_{z \mid \mathcal{D}_S} = I$ 的右上块：

$$
\Lambda_{GG}\Sigma_{GE} + \Lambda_{GE}\Sigma_{EE} = \mathbf{0} \implies -\Lambda_{GG}^{-1}\Lambda_{GE} = \Sigma_{GE}\Sigma_{EE}^{-1}
$$

代入即得 $\hat{\theta}_G^* = \hat{\theta}_G^{\text{unc}} + \Sigma_{GE}\Sigma_{EE}^{-1}\Delta\theta_E$，且能量差为 $\mathcal{J}(0) - \mathcal{J}(\Delta\theta_G^*) = (\Delta\theta_G^*)^\top \Lambda_{GG}\Delta\theta_G^* \ge 0$。证毕。 $\blacksquare$

---

### 定理 3（截断流形、潜载荷积分与边界群不变正交潜算子的统一边缘化律）

在单一生成测度 $\xi_i = \mathcal{L}^{(\mathcal{M})}(q_i, w_i)z + f_R(q_i) + \varepsilon_i$（$\varepsilon_i \sim \mathcal{N}(0, \Sigma_{\text{rep}}^{(\mathcal{M})}(q_i))$）下，工业现场五种观测工况均为同一条件似然 $p(y_i \mid z, f_R)$ 的边缘化特例：

1. **完整 6D 观测（`full`）**：$\Pi_i = I_6$，行协方差为满秩伴随推前张量 $\Sigma_{\text{row}, i} = \Sigma_{\text{rep}}^{(\mathcal{M})}(q_i) + \Sigma_{\text{disc}}$。
2. **潜载荷高斯边缘化（`no_load`）**：当外载 $w_i$ 未观测且服从形态条件高斯分布 $\tilde{m}_i \sim \mathcal{N}(\bar{m}_{\mathcal{M}}, \sigma_{m,\mathcal{M}}^2)$ 时，双线性算子满足 $\mathcal{L}_E(q_i, w_i)\theta_E = \mathcal{L}_{E,\text{self}}(q_i)\theta_E + \tilde{m}_i \mathcal{L}_{E,\text{unit}}(q_i)\theta_E$。对潜变量 $\tilde{m}_i$ 解析积分边缘化后，均值退化为自重项加期望法兰载荷项，而诱发行协方差精确增加秩-6 各向异性柔顺张量：

$$
\Sigma_{\text{row}, i}^{\text{no\_load}} = \Sigma_{\text{rep}}^{(\mathcal{M})}(q_i) + \mathcal{L}_{E,\text{unit}}(q_i)\,\Omega_{w,\mathcal{M}}\,\mathcal{L}_{E,\text{unit}}(q_i)^\top + \Sigma_{\text{disc}}
$$

3. **$SE(3)$ 非线性流形截断（`no_orientation`）**：位置传感器观测非线性投影 $\Pi_{\text{pos}}(\xi; p_0) = (R(\phi)-I)p_0 + J_l(\phi)\rho$。在切空间迭代驻点 $\bar{\xi}_i^{(t)}$ 处做一阶流形 Laplace 展开，雅可比 $H_i^{(t)} = \mathrm{D}\Pi_{\text{pos}}(\bar{\xi}_i^{(t)}) \in \mathbb{R}^{3\times 6}$ 将 $6\times 6$ 伴随异方差张量推前为精确的 $3\times 3$ 非对角位置协方差 $\Sigma_{\text{row}, i}^{(3\times 3)} = H_i^{(t)}(\Sigma_{\text{rep}}^{(\mathcal{M})}(q_i) + \Sigma_{\text{disc}})(H_i^{(t)})^\top$。
4. **未知内部链的边界正交潜算子分解（`no_physical / native`）**：当内部运动学图 $\mathcal{G}_{\mathcal{M}}$ 不可见、仅名义末端位姿 $T_0(q) = (R_0(q), p_0(q)) \in SE(3)$ 可见时，基座与末端法兰刚体微扰张成精确的 12 维李群伴随不变量子空间 $B_{\partial\mathcal{M}}(T_0)$。通过仅在支持集 $Q_S$ 上构造加权投影算子 $\Pi_\partial(Q_S) = (B_{\partial, S}^\top W B_{\partial, S} + \tau_\partial I_{12})^{-1} B_{\partial, S}^\top W \Phi_{\text{int}}(Q_S)$，定义边界正交潜算子：

$$
\Phi_{\text{int}}^{\perp}(q) := \Phi_{\text{int}}(q) - B_{\partial\mathcal{M}}(T_0(q))\,\Pi_\partial(Q_S)
$$

该构造在极限 $\tau_\partial \to 0^+$ 下满足支持集严格正交 $\langle B_{\partial, S}, \Phi_{\text{int}, S}^\perp \rangle_W = 0$，且对任意查询点 $q^*$ 严格保持**归纳独立性（零传导查询泄露，$\partial_{q_{j\neq *}} \Phi_{\text{int}}^\perp(q^*) \equiv 0$）**。
