# `src/models/phynet_v9`：精简三模块物理融合神经网络（`PhyNet-GER v9`）与评测套件

本目录实现本项目最终定稿的精简物理融合神经网络 **`PhyNet-GER v9`**、四类严格公平对照基线、训练脚本及真机/仿真全套评测程序。

## 核心设计原则与模块构成

遵循“物理融合神经网络底色”与“实验证伪即删除”原则，经 9 台真机减法消融门控永久移除两个对合成分布过拟合的冗余组件后，最终定稿网络仅保留三个在真机少样本标定与空间泛化中均具显著正收益的核心神经物理模块：

1. **`MorphologyGraphPriorNet`（形态图先验网络）**：在机械臂 8 节点、14 有向边运动学与惯性图上执行消息传递，预测跨机型自适应的刚体几何与线性胡克关节柔度结构化高斯先验 $(\mu_z(\mathcal{G}), \Sigma_z(\mathcal{G}))$。
2. **`HarmonicKinematicDeepKernelNet`（谐波运动学深度核网络）**：通过形态特征 FiLM 调制傅里叶谐波深度核网络，构造满足单位对角与 Bochner 半正定性质的 ARD Matérn-3/2 + 神经运动学流形核 + 关节减速器谐波余弦核凸组合，精准捕获非参数空间残差 $R(q)$。
3. **`AdjointMetrologicalHetNet`（伴随计量异方差网络）+ 单次闭式物理概率求解器**：基于 $\mathrm{SE}(3)$ 伴随雅可比前推预测关节传动抖动与激光跟踪仪各向异性测量噪声，严格分离内禀到位重复性协方差 $\Sigma_{\text{rep}}(q)$ 与认知预测不确定性，并通过单次可微闭式分块 Cholesky 求解完成 $G / E / R$ 联合推断与 Cochran 方差校准。

## 目录文件清单

- [physics_features_v9.py](physics_features_v9.py)：旋量几何雅可比、自重与外部负载静力扭矩柔度基函数、运动学伴随矩阵及谐波运动学特征构造。
- [model_v9.py](model_v9.py)：精简三模块 `PhyNetGERv9` 网络主体、单次闭式联合求解器及统一推理封装器 `PhyNetPredictorV9`。
- [baselines_v9.py](baselines_v9.py)：四类零退化公平对照基线——`PhysCalibLS_v9`（含自重基与真实链路缩放的物理最小二乘）、`PureGP_v9`（各向异性 ARD Matérn-3/2 GP）、`TwoStagePhysGP_v9`（两阶段物理回归 + 联合 GP）、`DeepMLPV9 / DeepMLPPredictorV9`（同训练集端到端训练的纯神经网络基线）。
- [train_v9.py](train_v9.py)：基于 `Train (7,420)` 的多随机种子与单因素消融端到端训练引擎。
- [eval_real_v9.py](eval_real_v9.py)：9 台真机 12 序列零微调评测套件（含少样本预算曲线、1,960 对同姿态多负载弹性增量 $\Delta E_{\text{real}}$、真实工业混合重载标定 `K=4..32`、$20^\circ$ 空间留出泛化及经验重复性检验）。
- [eval_sim_v9.py](eval_sim_v9.py)：`GER-v9-Realistic` 因果仿真评测套件（`Validation 2,120`、`Test-ID 1,060`、`Test-OOD 2,400`、混合重载标定、空间泛化及 2,000 次机型分层配对 Bootstrap 显著性检验）。

## 统一运行与测试入口

- 全流程命令行入口：[run_v9_pipeline.py](../../../scripts/run_v9_pipeline.py)
- 单元测试套件：[test_phynet_v9.py](../../../tests/test_phynet_v9.py)
- 完整实验报告：[PHYNET_V9_REALISTIC_FINAL_REPORT.md](../../../reports/phynet_v9/PHYNET_V9_REALISTIC_FINAL_REPORT.md)
