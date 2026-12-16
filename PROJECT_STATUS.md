# 项目状态（2026-12-16 最新更新）

## 一、当前定稿主线状态：`PhyNet-GER v9 (GER-v9-Realistic)`（100% 完成并三端同步）

研究目标：围绕真实工业机械臂标定与补偿场景，构建无循环投影的纯物理因果合成数据集 `GER-v9-Realistic`，设计并验证零冗余的物理融合神经网络 `PhyNet-GER v9`，实现少样本高精度总位姿补偿、多源误差（$G / E / R$）可解释分离及符合工业实际的混合重载快速标定。

### 1.1 `GER-v9-Realistic` 数据集与模型训练完成度
- **全量因果数据集（`13,000 / 13,000` 分片，`fail = 0`）**：基于 [generation_parameter_protocol.v9.json](configs/generation_parameter_protocol.v9.json) 与 [protocol_and_generator.py](src/ger_v9/protocol_and_generator.py)，已在服务器端完整生成并审计（`Train 7,420` / `Validation 2,120` / `Test-ID 1,060` / `Test-OOD 2,400`，共 `124.8M` 位姿观测；审计摘要见 [phynet_v9_dataset_audit_summary.json](reports/phynet_v9/phynet_v9_dataset_audit_summary.json)）。
- **两阶段真机消融裁剪与多随机种子训练**：
  - 阶段一对 5 模块候选网络在 9 台真机上执行减法消融门控（[phynet_v9_unpruned_gate_real_robots_summary.json](reports/phynet_v9/phynet_v9_unpruned_gate_real_robots_summary.json)），识别并永久删除 `SupportSetContextEncoder` 与 `NeuralComplianceOperator` 两个对合成分布过拟合的冗余模块（净减 295 行代码）。
  - 阶段二完成最终精简三模块 **`PhyNet-GER v9`**（`MorphologyGraphPriorNet` + `HarmonicKinematicDeepKernelNet` + `AdjointMetrologicalHetNet`）3 个随机种子（`17, 29, 43`）、3 项单因素消融变体以及端到端纯神经网络基线 `DeepMLP_v9` 的完整训练。

### 1.2 真机与因果仿真核心指标达成情况
- **9 台真机 12 序列零微调验证**（[phynet_v9_real_robots_summary.json](reports/phynet_v9/phynet_v9_real_robots_summary.json)）：
  - 12 序列宏平均三维位置 RMSE：**`b=16` 达 `0.5892 mm`**（`12/12` 序列全部第一，较公平 `TwoStagePhysGP_v9` 的 `1.0107 mm` 降低 **`41.7%`**），**`b=256` 达 `0.2945 mm`**，**`b_max` 达 `0.3083 mm`**（`11/12` 序列第一，较 `TwoStagePhysGP_v9` 的 `0.3789 mm` 降低 **`18.6%`**）。
  - 多负载实测弹性增量 $\Delta E_{\text{real}}$：`UNIMORE KR210 (105-39 kg)` 达 **`0.5107 mm`（垂向 $R^2_z = 0.897$，$\cos = 0.9841$）**；`KR300 SW1/SW2` 达 **`0.0770 / 0.1044 mm`**，几何项保持严格 `0.0000 mm` 负载不变性。
  - 真实工业混合重载标定：轻载快速扫掠底座配合仅 **`K = 4` 个目标重载实测点**，在 `KR300 SW1 (120 kg)` 即达 **`0.1131 mm`**（节省 8 倍重载采集成本），在 `KR300 SW2 (120 kg)` 达 **`0.1386 mm`**，在 `UNIMORE KR210 (105 kg)` 达 **`0.6584 mm`**。
  - $20^\circ$ 空间隔离泛化：六自由度三序列平均 **`0.6378 mm / 0.0641°`**，三维九序列平均 **`0.8642 mm`**，位列全部方法与消融第一。
- **因果仿真潜真值分解验证**（[phynet_v9_simulation_metrics_summary.json](reports/phynet_v9/phynet_v9_simulation_metrics_summary.json)）：
  - `Test-ID (1,060)` `full@512`：总误差 **`0.2809 mm / 0.0241°`**，$G$ 分量 `0.2105 mm`（$R^2 = 0.984$），$E$ 分量 `0.1286 mm`（$R^2 = 0.986$），`no_load` 视角 `0.3297 mm`（较 `TwoStagePhysGP_v9` 降低 `29.5%`）。
  - `Test-OOD (2,400)` `full@512`：未见机型零微调总误差 **`0.2879 mm / 0.0253°`**，$G$ 分量 `0.1956 mm`（$R^2 = 0.987$），$E$ 分量 `0.1156 mm`（$R^2 = 0.991$）；`2,000` 次配对 Bootstrap 对比全部 4 类基线胜率均为 $p = 1.0000$。
- **唯一论文总入口与活跃分支**：详见 [FINAL_PAPER_INDEX.md](reports/FINAL_PAPER_INDEX.md) 与 [PHYNET_V9_REALISTIC_FINAL_REPORT.md](reports/phynet_v9/PHYNET_V9_REALISTIC_FINAL_REPORT.md)；当前开发与归档分支为 `research/phynet-ger-v9-realistic-20261215`，同时严格执行全中文文档与代码注释规范（见 [AGENTS.md](AGENTS.md)）。

---

## 二、历史阶段冻结归档记录（2026-12-02 `v5.3.2` 数据集生产与同步记录 · 只读保留）

以下完整保留 2026-12-02 阶段 `v5.3.2` 数据集生产与哈希冻结记录，供历史溯源与回归测试核对：

- **早期冻结范围（v5.3.2）**：
  - 65 种代表机型、57 个独立结构簇、53/12 ID/OOD；17 个别名仅审计，已排除的 14 种代表不回归。
  - $\alpha = 0.00061875$；$\beta = 0.000225\text{ rad}$；$d_{\text{ref}} = 0.002065\text{ rad}$。
  - 使用生产前验收版本的 65 种固定 $R$ 协方差；设计上限 22.5%，$A_0 = 2.4719578464234337\text{ mm}^2$，共享旋转标准差 `0.0001 rad`。
  - Matérn 3/2 核，长相关长度 `(0.30, 0.36, 0.42, 0.48, 0.54, 0.60)`；三张完整重复场，六负载共享；每型号 200 安装，每安装 400 构型、6 负载、3 重复。
  - 历史统一 [参数配置](configs/generation_parameter_protocol.json) SHA-256：`2bd29d7819d5980347333048cbaaa47141ead2d21bd867a5ef61c0443533b787`；[资产清单](configs/split_manifest_v531.json) SHA-256：`34d27db6336a5aaa612f6f8b46da77450816279c8a7e13ea1509b5d2e6cf08ff`。
- **历史 v5.3.2 验收与归档入口**：
  - 详见 [正式生产记录](docs/protocol/FORMAL_PRODUCTION_20261202.md)、[原始验收报告](docs/geu_v5_3_2/production_preflight_report.md)、[三端同步报告](THREE_WAY_SYNC_REPORT.md)、[新版流程](DEVELOPMENT_WORKFLOW.md)、[正式生产结束报告](reports/ger_v5_3_2_formal_20261202_ce928a52/FINAL_PRODUCTION_REPORT.md)、[13,000 键清单入口](reports/ger_v5_3_2_formal_20261202_ce928a52/final_audit_parallel/production_audit_summary.json)、[回归记录](docs/protocol/PRODUCTION_REGRESSION_REPORT_20261202.md) 及 [历史授权副本](configs/generation_parameter_protocol.production_20261202.json)。
