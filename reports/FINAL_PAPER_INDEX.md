# 多源机械臂误差分解论文最终版实验结果唯一导航索引 (`FINAL_PAPER_INDEX`)

> **当前论文最终采用主方法版本**：**`AO-LGP (GER-v7)` — 摊销算子正交李代数高斯过程 (`Amortized Operator-Orthogonal Lie-Algebraic Gaussian Process`)**（`2026-12-14` 定稿版 · 三大数学定理 + 8 轮全套仿真 + 9 台真机 12 序列与 `4,900` 点 6D 姿态零微调验证）  
> **仿真数据划分统一口径**（严格清理历史 `Selection / Calibration` 冗余拆称）：
> - **`Train`**：`7,420` 台安装实例（53 款 ID 机型 × 140 台，70%，唯一参与梯度更新）
> - **`Validation`**：`2,120` 台安装实例（53 款 ID 机型 × 40 台，20%，统一用于训练收敛监控与选模）
> - **`Test-ID`**：`1,060` 台安装实例（53 款 ID 机型 × 20 台，10%，冻结只读）
> - **`Test-OOD`**：`2,400` 台安装实例（12 款全新未见机型 × 200 台，冻结只读）

---

## 一、论文最终采用的旗舰主方法目录（`AO-LGP / GER-v7` 唯一数据入口）

| 目录 | 定位 | 核心交付文件 |
|---|---|---|
| **[`aolgp_v7/`](./aolgp_v7/)** | **`AO-LGP (GER-v7)` 数学理论、8 轮仿真主次套件与 9 台真机零微调套件**<br>*(含定理 1 算子正交投影核、伴随异方差 $6\times 6$ 李群求解 + 马氏锥条件舒尔更新、定理 2/3 边界正交潜空间与闭式 PAC-Bayes 超先验证明；仿真 `Sim-Main 1–4` + `Sim-A1–A5`；真机 9 机 12 序列 + `4,900` 点 6D 姿态 `Real-Main 1–2` + `Real-A1–A5`)* | - [AO_LGP_MATHEMATICAL_THEORY_AND_PROOFS.md](./aolgp_v7/AO_LGP_MATHEMATICAL_THEORY_AND_PROOFS.md)<br>- [AOLGP_SIM_FINAL_REPORT.md](./aolgp_v7/AOLGP_SIM_FINAL_REPORT.md)<br>- [AOLGP_REAL_WORLD_FINAL_REPORT.md](./aolgp_v7/AOLGP_REAL_WORLD_FINAL_REPORT.md)<br>- [aolgp_v7_training_and_val2120_summary.json](./aolgp_v7/aolgp_v7_training_and_val2120_summary.json)<br>- [aolgp_v7_sim_summary.json](./aolgp_v7/aolgp_v7_sim_summary.json)<br>- [aolgp_v7_real_robots_summary.json](./aolgp_v7/aolgp_v7_real_robots_summary.json) |

---

## 二、前代基线参照与历史版本严格隔离归档（只读保留，请勿混用）

| 目录 | 状态说明 |
|---|---|
| [`simulation_ep8/`](./simulation_ep8/) & [`real_world_zeroshot/`](./real_world_zeroshot/) | **前代 `Model H_v6 (PhyJ-DGP)` 8 轮完整保留归档**：已在 `aolgp_v7/` 仿真与真机对比表中作为最强前代参照基线完整纳入，原始权重与 JSON 严格隔离保留。 |
| `ger_v6_formal/` | 保留原位供 `src/ger_v6/data_v6.py` 读取的 v6 数据集指纹清单（`generation_fingerprint_manifest.json`）。 |
| `archive_legacy/` & `ger_v5_3_2_*` / `model_competition/` | 已统一归档的早期 4 轮 / v5 迭代历史目录，不参与最终论文。 |
