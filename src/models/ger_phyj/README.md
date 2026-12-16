# 模型 H：PhyJ-DGP（物理感知神经超先验与可微联合高斯过程求解器）

## 概述

`src/models/ger_phyj/` 实现了**模型 H（PhyJ-DGP）**——一种面向多源机器人位姿误差分解（$Y = G + E + R$）的统一、构型条件化且端到端可微的物理-概率融合架构。

### 四大核心架构模块
1. **构型条件化运动学图超先验（`robot_graph.py` — `KGHyperPrior`）**：
   - 在每台机器人静态的 8 节点、14 边公开运动学链图上单次运行 3 步双向消息传递（每台机器人耗时 0.3 ms；约 22.7 万个可训练参数）。
   - 动态预测特定机器人的结构化几何与弹性先验 $(\mu_z(\mathcal{G}), \Sigma_z(\mathcal{G}))$（包含跨关节柔度相关性）、高斯过程（GP）随机场核参数 $(\sigma_R(\mathcal{G}), \ell_R(\mathcal{G}))$，以及可学习的模型失配方差下界。
2. **统一混合物理基函数（`basis.py`）**：
   - `full` 与 `no_orientation`：精确的 48 维左平凡化几何误差基 + 重力弹性响应基。
   - `no_load`：完整保留 42 维几何误差基，并引入精确的连杆自重弹性基与单位法兰负载灵敏度基（用于构建位形相关的各向异性未知负载行协方差）。
   - 向量化可微 $\mathrm{SE}(3)$ 位置映射及精确的 $3\times 6$ 雅可比算子 `chart_exp_position_and_jacobian`。
3. **可微展开式联合高斯-牛顿 GP 求解器（`solver.py` — `JointGPSolver`）**：
   - 在双精度（float64）下计算 $(z, R)$ 的精确联合高斯后验，并将参数 $z$ 的认知不确定性解析边缘化至 $R$ 的预测协方差中。
   - 向量化批处理站点级特征分解（`_partial_step`，零 Python 循环）+ 面向非线性仅位置观测（`no_orientation`）的 $T$ 步展开式阻尼高斯-牛顿迭代 + 关节柔度上的平滑物理非负性约束。
4. **在线支撑集条件化经验贝叶斯（`solver.py`）**：
   - 利用精确白化支撑集残差与有效自由度 $\nu_g = 3U - \mathrm{tr}(P^{-1}\Lambda_{\mathrm{mean}, g})$ 进行闭式逆伽马（Inverse-Gamma）共轭幅值校准 $\hat{\gamma}_R(S)$，随后执行一次快速精化重求解。

## 版本与存储隔离规范

- **Git 分支**：`research/phyj-dgp-model-h-20261209`（与 `main` 及 `research/deep-learning-architecture-roadmap-20261205` 分支严格隔离）。
- **服务器代码发布目录**：不可变快照路径 `/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/code/releases/<COMMIT_SHA>/`（原 `/home/ubuntu/robot_research/Multi-source_error_decomposition/` 已整体迁移并仅保留兼容软链接）。
- **服务器实验产物目录**（绝不与 `deep_learning_formal/` 混放）：
  - `/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/experiments/model_h_phyj_dgp/step1_baselines_v4/`
  - `/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/experiments/model_h_phyj_dgp/v0_1_proto/`
  - 后续迭代均使用独立的 `<version_id>` 文件夹（例如 `v0_2_full_train/`、`v0_3_allviews/`）。
- **本地与 GitHub 轻量级报告**：`reports/model_h_phyj_dgp/`。
- **数据划分边界**：严格仅使用 `Train`（7,419 组）进行参数拟合，使用 `Validation`（2,120 组）进行模型选择；`Test-ID`（1,060 组）与 `Test-OOD`（2,399 组）在最终冻结并获主人授权前保持严格封存。
