# `src/models` 模型源码导航

本目录集中存放机械臂多源位姿误差分解项目的核心物理融合神经网络模型、公平对照基线与历史迭代实现。所有活跃文档与未冻结源码注释均遵循全中文规范。

## 一、当前论文定稿旗舰模型（`PhyNet-GER v9`）

- **[phynet_v9/](phynet_v9/README.md)**：**精简三模块物理融合神经网络（`PhyNet-GER v9`）与四类公平对照基线**
  - [model_v9.py](phynet_v9/model_v9.py)：`MorphologyGraphPriorNet` + `HarmonicKinematicDeepKernelNet` + `AdjointMetrologicalHetNet` 与单次闭式物理概率求解器。
  - [physics_features_v9.py](phynet_v9/physics_features_v9.py)：48 维/54 维旋量几何、自重与外部负载静力柔度基函数以及伴随噪声算子。
  - [baselines_v9.py](phynet_v9/baselines_v9.py)：`PhysCalibLS_v9`、`PureGP_v9`、`TwoStagePhysGP_v9` 与端到端训练纯神经基线 `DeepMLP_v9`。
  - 配套因果数据模块见 [../ger_v9/](../ger_v9/README.md)，生成协议见 [generation_parameter_protocol.v9.json](../../configs/generation_parameter_protocol.v9.json)，完整结果见 [论文总索引](../../reports/FINAL_PAPER_INDEX.md) 与 [v9 实验报告](../../reports/phynet_v9/PHYNET_V9_REALISTIC_FINAL_REPORT.md)。

## 二、历史迭代与冻结基线模型（只读保留，供对比溯源）

- `molgp_v8/` 与 `ger_aolgp_v7/`：前代 `MO-LGP (v8)` 与 `AO-LGP (v7)` 算子高斯过程探索版本。
- [ger_phyj/](ger_phyj/README.md) 与 `ger_phyj_v6/`：早期 `Model H (PhyJ-DGP)` 原型与 `v6` 实现。
- [ger_neural/model.py](ger_neural/model.py)、[ger_probability/conditional.py](ger_probability/conditional.py)、[ger_v0/README.md](ger_v0/README.md)：早期阶段一 `B/E/G` 神经网络与 `V0` 统计基线（部分文件受历史 [阶段一验证报告](../../docs/implementation/PHASE1_MODEL_COMPETITION_REPORT.md) 与 [v5.3.2 冻结协议](../../configs/generation_parameter_protocol.json) SHA-256 清单字节保护，保持原字节不变）。
