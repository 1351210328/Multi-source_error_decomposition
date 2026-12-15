# 多源机械臂误差分解论文最终版实验结果唯一导航索引 (`FINAL_PAPER_INDEX`)

> **当前论文最终采用主方法版本**：**`PhyNet-GER v9 (GER-v9-Realistic)` — 精简三模块物理融合神经网络 (`Pruned 3-Module Physics-Fused Neural Network`)**（`2026-12-16` 定稿版 · 彻底消除冗余模块与循环生成假象 · 9 台真机 12 序列与 `4,900` 点 6D 姿态验证 + 符合真实工业场景的混合重载标定实验 + `13,000` 台因果仿真潜真值验证）
> **仿真数据划分统一口径**（`GER-v9-Realistic` · 13,000 分片零循环基函数、地球重力调零耦合、宽配准扰动）：
> - **`Train`**：`7,420` 台安装实例（53 款 ID 机型 × 140 台，70%，唯一参与梯度更新与超先验拟合）
> - **`Validation`**：`2,120` 台安装实例（53 款 ID 机型 × 40 台，20%，统一采用带真实链路三视角 `full / no_load / no_G` 监控与选模）
> - **`Test-ID`**：`1,060` 台安装实例（53 款 ID 机型 × 20 台，10%，冻结只读）
> - **`Test-OOD`**：`2,400` 台安装实例（12 款全新未见机型 × 200 台，冻结只读）

---

## 一、论文最终采用的旗舰主方法目录（`PhyNet-GER v9 / GER-v9-Realistic` 唯一数据入口）

| 目录 | 定位 | 核心交付文件 |
|---|---|---|
| **[`phynet_v9/`](./phynet_v9/)** | **`PhyNet-GER v9` 精简三模块物理融合神经网络（形态图先验网络 `MorphologyGraphPriorNet` + 谐波运动学深度核网络 `HarmonicKinematicDeepKernelNet` + 伴随计量异方差网络 `AdjointMetrologicalHetNet`）全套真机与因果仿真实验结果**<br>*(含阶段一消融门控剔除 2 个合成过拟合冗余模块记录、最终精简 3 模块 3 随机种子与单因素消融验证、真机 9 台机械臂 12 序列 `b=16..b_max` 主表、真机多负载配对弹性增量 $\Delta E_{\text{real}}$ 与混合重载少量实测标定 `K=4..32` 协议、6D 姿态与 $20^\circ$ 空间留出泛化、以及 `GER-v9-Realistic` `Test-ID (1,060)` / `Test-OOD (2,400)` 潜真值分解与 2,000 次配对 Bootstrap 检验)* | - [PHYNET_V9_REALISTIC_FINAL_REPORT.md](./phynet_v9/PHYNET_V9_REALISTIC_FINAL_REPORT.md)<br>- [phynet_v9_real_robots_summary.json](./phynet_v9/phynet_v9_real_robots_summary.json)<br>- [phynet_v9_simulation_metrics_summary.json](./phynet_v9/phynet_v9_simulation_metrics_summary.json)<br>- [phynet_v9_unpruned_gate_real_robots_summary.json](./phynet_v9/phynet_v9_unpruned_gate_real_robots_summary.json)<br>- [phynet_v9_dataset_audit_summary.json](./phynet_v9/phynet_v9_dataset_audit_summary.json) |

---

## 二、前代基线参照与历史版本严格隔离归档（只读保留，请勿混用）

| 目录 | 状态说明 |
|---|---|
| [`molgp_v8/`](./molgp_v8/) & [`aolgp_v7/`](./aolgp_v7/) | **前代 `MO-LGP (v8)` 与 `AO-LGP (GER-v7)` 历史版本归档**：包含 v7/v8 阶段实验与理论文档，原始产物只读保留，不作为当前 v9 精简物理融合神经网络定稿主表混用。 |
| [`simulation_ep8/`](./simulation_ep8/) & [`real_world_zeroshot/`](./real_world_zeroshot/) | **早期 `Model H_v6 (PhyJ-DGP)` 8 轮保留归档**：原始评估报告与 JSON 严格只读隔离保留。 |
| `ger_v6_formal/` | 保留原位供历史 `src/ger_v6/data_v6.py` 读取的 v6 数据集指纹清单（`generation_fingerprint_manifest.json`）。 |
| `archive_legacy/` & `ger_v5_3_2_*` / `model_competition/` | 已统一归档的早期 4 轮 / v5 迭代历史目录，不参与最终论文。 |
