# G/E/R 深度模型实现报告

本报告对应研究分支 `research/deep-learning-architecture-roadmap-20261205` 的网络与轮转基准 [02f6a7b](https://github.com/1351210328/Multi-source_error_decomposition/tree/02f6a7bb5da6a815d5a618aa756dd7b733fba252)，设计基准 [215a220](https://github.com/1351210328/Multi-source_error_decomposition/tree/215a2207640f4ee18c26ccd6722dc08c94e4924d)。当前筛选按协议修订号 `deadline_20261206_1500_CST` 执行，旧批次单列。实现范围覆盖模型、逐轮训练、概率估计、筛选、检查点与正式 V1 驱动。实测证据及尚需核验的差异见[实现审计](../../reports/deep_learning_pretraining_readiness/implementation_audit.md)。所有参数规模均按仓库初始配置计算，正式配置以筛选后签署的清单为准。

GP 公共接口现按一次请求的公开命令、名义 TCP 和可见行程构造六维 ARD 核及平移/旋转标准差。更新后的方案 C 统计使用逐请求标准化单位，同构型跨负载共享。参见 [GP 修订](GP_ARD_AND_SIZE_CONDITIONED_AMPLITUDE_REPORT.md)。

## 数据流与信任边界

[协议](../../configs/deep_learning_competition/protocol.json)固定有效 Train 7,419、合并 Validation 2,120，Phase 3 采用每型 4 个 Train 安装共 212 个、监控 424 个 Validation 安装。逐构型留一（LOO）在这两个面板各取每型 1 个，即 Train 与 Validation 各 53 个。正式阶段保留 848 个 Train 安装作诊断探针。53 个型号分层，面板种子 731。型号和安装标识只供调度、配对、审计使用。13 档支持预算从 8 到 512，同一安装两折，A/B 共用首轮支持。视图包括 `full`、`no_physical`、`no_load`、`no_orientation`、`native`。Test 不进入本阶段的数据入口。

1. [面板与拟合范围](../../src/model_competition/panels.py)给主模型和三个安装外影子模型各自的 FitScope。每个影子只用其互补 Train 拟合归一化、核及相关前置统计。外层按安装留出，任务两折分开支持和查询，X6b 在单个支持前缀内再按构型留出，三个层次各有独立用途。
2. [输入适配](../../src/models/ger_neural/inputs.py)从公开请求或受控面板构建名义行和支持观测。每行 290 维公开特征经相应 Train 尺度变换。支持另含 6 维观测及 2 个可见性位。全姿态使用左扰动 $\operatorname{chartLog}(T_{\rm obs}T_{00}^{-1})$。仅位置观测保留位置差和掩码，条件化时调用局部观测映射。平移与旋转分别使用 mm、rad。
3. [中心模型](../../src/models/ger_neural/model.py)的 `loss_fold` 只在监督端接收查询目标。`centers(request)` 在评估模式返回两个数组，形状分别为支持行数和查询行数乘 12，每行先 G 后 E，各 6 轴。F 的识别分布只出现在训练路径。
4. [预测接口](../../src/model_competition/interface.py)的 `predict(model, public, view)` 解析白名单请求，选择同轮 A 或跨轮 B。返回 `g_mean`、`e_mean`、`r_mean`、`r_cov_marginal`、可按查询索引取块的 `r_cov_joint`、`r_distribution`、`y_mean` 和任务、视图、预算。F 另有 `system_factor`。$\hat Y=\hat G+\hat E+\mu_R$。独立评分端持有真值。

## 四个中心网络

| 架构 | 初始可训练参数 | 计算路径和优化边界 |
|---|---:|---|
| B | 95,820 | 复用 Deep Sets 的行编码、$\phi,\rho,\psi$。将支持嵌入和观测的均值与 $\log n/\log512$ 拼接，经 $\rho$ 和查询解码器输出来源中心。 |
| E | 532,428 | 96 维行编码，2 层 ISAB，32 个诱导点、4 头。PMA 读取全局信息，查询交叉注意力按 64 行分块读取支持。 |
| F | 595,564 | 继承 E 的确定性路径，加 16 维全局高斯潜变量和线性载荷。先验只见支持，训练识别分布额外见查询来源标签。 |
| G | 206,188 | 公开运动链图与行编码融合，3 轮消息传递，经集合上下文预测 C 的 12 维标准化残差。计数排除外部 B、固定响应模型和统计缓冲区。 |

[损失实现](../../src/models/ger_neural/model.py)以 Train 固定 G/E 分轴尺度归一化，计算查询行和 12 个来源坐标的均方，13 个预算等权。B/E 只优化该项。G 加默认 0.01 倍标准化残差均方。F 对仿射解码器 $m+Lz$ 使用解析期望，逐坐标平方项为 $(m+L\mu_q-y)^2+(L^{\circ2}\sigma_q^2)$，再加 $0.01\min(t/5,1)\operatorname{KL}(q\Vert p)$。推理使用支持先验均值，低秩因子 $L\operatorname{diag}(\sigma_p)$ 表达系统预测变化。它与 R 的随机场分布分别评分。主训练中 GP、创新统计以及 Joint NLL 均不参与梯度更新。[注意力与潜变量](../../src/models/ger_neural/attention.py)

[多预算实现](../../src/models/ger_neural/batched.py)在同一安装同一折共享逐行编码。B 以双精度掩码归约，E/F 默认按 5、5、3 个预算分组填充，每项独立屏蔽无效键并计算上下文、先验和识别分布。F 的载荷 RMS 先逐预算计算再平均。可减少 `prefix_group_size` 或开启 `prefix_checkpoint` 重算激活。`packed=false` 提供串行对照。改变分组属于需登记的执行配置，尤其在启用 dropout 时要沿用恢复时的随机数轨迹。

### G 的物理约束

[运动链](../../src/models/ger_neural/graph.py)从可见的 Robot 特征解包。节点 0 是基座，1 至 6 为转动关节和子连杆，7 为法兰与当前负载。资产已并入末连杆的工具质量只计一次。节点原始量 58 维，缺失值有掩码。7 对双向边各 52 维，包含 pre、post、零位和当前相对变换，反向边交换并求逆，另有方向和长度。

生产 `chain_frames` 给出基座系关节原点 $o$ 和正轴 $a$。左扰动列为 $[1000(o\times a),a]$，TCP 位置导数为 $a\times(p-o)$（m/rad）。重力为 $(0,0,-9.81)$ m/s²，连杆质心在本体系，载荷质心在法兰系。`gravity_torques` 与 C 的 `basis` 复用生产约定。零初始化末层使可用图的初值回到 C 中心。

[物理前置量](../../src/model_competition/graph_inputs.py)按 FitScope 估计响应先验和图标准化量。支持变化时重算 C 的 MAP。主分支缺运动链、质量、质心或载荷时路由至折和种子匹配的冻结 B。B 随 G 迁移设备，通过独立检查点加载，排除在 G 优化器外。`no_orientation` 在物理输入齐备时仍可走图分支。G11 另行控制部分字段可用的诊断。

## 创新协方差与 R 条件化

[前置拟合](../../src/model_competition/prepare_neural.py)利用 Train 真实 R 的重复信息估计 Matérn 3/2 核，区分限位可见和隐藏路径。新预测器条件化时固定跨轮系数 0.3。历史 A/C/D 保留各自检查点。以下统计方案 A/B/C 与架构名称及重复任务名称分别记录。

- **X6a 主路径**用当前全部支持计算支持和查询中心。**X6b 必做对照**按精确唯一构型分为 $\min(5,U)$ 折，同一构型所有负载一起留出。每次让留出行以公开查询身份进入模型，重算 F 先验、G 的 C-MAP 及回退路径。按原顺序合并支持预测，再统一条件化一次。原查询中心继续用全部支持。$U<2$ 时显式拒绝。[构型分组](../../src/models/ger_probability/crossfit.py)
- [安装外估计](../../src/model_competition/crossfit.py)要求三个独立的 CPU 评估态影子模型。先预测，再用对折的 Train 标签还原支持真值。按架构、配置、种子、轮次、模式、视图、组成和预算绑定统计。保存逐安装摘要、分折分半矩、参数与哈希，原始监督明细按归档开关留在服务器。
- [统计方案 C](../../src/models/ger_probability/estimation.py)将 $\delta=S-\hat S$ 写成 $b+Ar+u$。$r$ 是唯一支持构型上的首轮场，$J$ 将构型展开到负载行，$A=J(\alpha I+\beta P)$。$P$ 按核邻域构造，X6b 排除整折且固定 $\alpha=0$。分平移、旋转两组，反馈项岭惩罚 $10^{-3}$。$\Psi=\operatorname{Cov}(u)$ 由安装共享、空间平滑、构型共享、独立行四项非负矩拟合，标准化行方差下限 $10^{-6}$。缺配对或矩阵秩不足时记录合并预算方差及可辨识列。方案 B 关闭反馈后重估，方案 A 复用岭基线错差。
- [条件化](../../src/models/ger_probability/conditional.py)令 $d=o-h(\hat S)$，$H$ 为该中心的局部观测导数，全姿态左图使用恒等映射。实现将剩余行错差计入 $\Psi$。令 $M=H(J+A)$，$c_A=1,c_B=0.3$。则

$$
W=M K_{SS}M^\top+H\Psi H^\top,\qquad C=c K_{QS}M^\top,
$$

$$
\mu_R=CW^{-1}(d-Hb),\qquad \Sigma_R=K_{QQ}-CW^{-1}C^\top.
$$

完整观测按构型求均值，独立行方差除以行数。部分观测先白化再按构型压缩至至多 6 个方向。Cholesky 解复用到两种重复任务，查询只按需提取联合块。交叉项来自反馈结构，残差与场仍有未解释依赖的可能。覆盖率、联合 NLL 与分半闭合检验承担实证核验，输出属于结构化近似条件预测。

## 筛选、恢复与执行边界

视图和支持组成按稳定安装序号、轮次和任务折轮转。洗牌只改变访问顺序。G 的冻结回退任务计入损失与覆盖，整批无有效梯度时跳过权重衰减和调度步并记录批次数。整轮没有有效更新时训练器报错。

[训练器](../../src/model_competition/training.py)采用 AdamW，初值学习率 $3\times10^{-4}$、权重衰减 $10^{-4}$、有效批量 4、裁剪 2、dropout 0。每轮保存可恢复状态。单轮已闭合的配置、文件哈希和状态是恢复依据。未完成目录保留现场。[筛选器](../../src/model_competition/pilot.py)按种子 17 比较 4 个 3 轮配置，入围两个父配置分别产生两个从头训练的 6 轮精筛配置。相同端点以完整 2,120 安装 X6a V1 比较。424 面板跟踪动态，端点 X6b 提供配对诊断。

[F 门槛](../../src/model_competition/anp_gate.py)在第 6 轮端点匹配 E，保留同一输入、学习率、批量、隐层和 dropout，移除 F 专属潜变量配置。第 4 至 6 轮每维 KL 与载荷 RMS 均低于 0.001 时触发 F7 复核，保持 0、5、10 轮预热设置与 6 轮共同端点。10 轮预热组终点评估时仅到目标 KL 权重的 60%，只能解释为部分预热。仅替代预热组通过时转负责人复核。晋级要求 G/E 主坐标或系统 ES 获益、主坐标和保护格无显著受损且潜变量活跃。未决取舍保留审核记录。

[选择器](../../src/model_competition/selection.py)将十类指标展开为 G/E 各平移和旋转 4 坐标，A/B 各含位置、测地角、R 平移、R 旋转和联合 NLL 共 10 坐标。13 档产生 182 个保护格。平方量先汇总再开根，NLL 保留符号。按型号分层做 2,000 次安装配对 Bootstrap，计算逐项区间和每对候选的 95% 同时带。另列经验 Pareto 前沿。显著主坐标获益且无反向受损时建立有向边，合并强连通分量并保留无入边分量。无可区分证据时轮次优先早、配置优先参数少再看耗时。真实取舍留给负责人。

[正式 V1 入口](../../src/model_competition/full_training.py)按共同轮次管理 17、29、43 三种子，默认上限 60 轮。每轮监控 424，每 5 轮完整 V1。相对最近定期监控基准，同一坐标连续两轮均值改善且每轮至少两种子改善，每窗口最多额外触发一次。待评分事件阻塞后续决策。新点进入保留集且相对原保留集每点均有显著主坐标改善时清零计数，只有定期检查无改进时递增。最少观察 15 轮，连续 3 次后停止，首个基准在第 5 轮时最早第 20 轮停止。复核末轮和保留轮次已训练的相邻轮。V1 完成后仍有 V2/V4、必要消融、最终签署和独立 Test 边界。

[消融注册表](../../configs/deep_learning_competition/ablations.json)由[配置驱动器](../../src/model_competition/neural_ablation.py)区分重训、固定权重重放、分层、独立头或核拟合及匹配对照。B/E/F/G/X 分别 8/7/8/11/8 项。X1 使用可微总量控制，X3 单独拟合逐点头，X6a 与 X6b 绑定各自统计。不同执行方式必须分别解释。代码快照的实证范围见[审计记录](../../reports/deep_learning_pretraining_readiness/implementation_audit.md)。
