# GER-v6 论文最终版实验结果唯一导航索引 (`FINAL_PAPER_INDEX`)

> **版本状态**：论文定稿级重构版（`2026-12-13` · 9 真机横向铺满 + 6D 姿态分解全补齐）  
> **仿真数据划分统一口径**：严格移除历史残留的 `Selection / Calibration` 冗余拆称，统一表述为：
> - **`Train`**：`7,420` 台安装实例（53 款 ID 机型 × 140 台，70%）
> - **`Validation`**：`2,120` 台安装实例（53 款 ID 机型 × 40 台，20%，统一用于训练收敛监控与选模）
> - **`Test-ID`**：`1,060` 台安装实例（53 款 ID 机型 × 20 台，10%，冻结只读）
> - **`Test-OOD`**：`2,400` 台安装实例（12 款全新未见机型 × 200 台，冻结只读）

---

## 一、论文最终采用的核心目录（唯一数据入口）

| 目录 | 定位 | 核心交付文件 |
|---|---|---|
| **[`simulation_ep8/`](./simulation_ep8/)** | **8 轮仿真完美论文套件**<br>*(主次重构：Sim-Main 1–4 含 Test-OOD/ID 双表 + 深入分析 Sim-A1–A5，内嵌全部 2,000 次配对 Bootstrap 显著性)* | - [SIM_FINAL_REPORT.md](./simulation_ep8/SIM_FINAL_REPORT.md)<br>- [validation_and_training_ep8_summary.json](./simulation_ep8/validation_and_training_ep8_summary.json)<br>- [ger_v6_perfect_summary.json](./simulation_ep8/ger_v6_perfect_summary.json)<br>- [ger_v6_all5views_bootstrap_summary.json](./simulation_ep8/ger_v6_all5views_bootstrap_summary.json) |
| **[`real_world_zeroshot/`](./real_world_zeroshot/)** | **9 台真机（12 序列）零微调 Sim-to-Real 套件**<br>*(5 顶级开源 + 4 实验室自采，含 2 台多负载重载臂 1,960 对实测 `ΔE` + 3 序列 4,900 点 6D 位置/姿态分解；严格按优胜劣汰与横向铺满原则分流 Real-Main 1–2 与 Real-A1–A5)* | - [REAL_WORLD_FINAL_REPORT.md](./real_world_zeroshot/REAL_WORLD_FINAL_REPORT.md)<br>- [ger_v6_real_robots_summary.json](./real_world_zeroshot/ger_v6_real_robots_summary.json)<br>- [ger_v6_real_robots_extended_summary.json](./real_world_zeroshot/ger_v6_real_robots_extended_summary.json)<br>- [ger_v6_real_robots_comprehensive_summary.json](./real_world_zeroshot/ger_v6_real_robots_comprehensive_summary.json) |

---

## 二、历史与代码兼容只读目录（非论文最终数据，请勿混用）

| 目录 | 状态说明 |
|---|---|
| `archive_legacy/` | 已统一归档的早期迭代报告（含旧版 4 轮 `ger_v6_benchmark`、旧版 `model_h_phyj_dgp`、`phase1_model_competition`、`repeat_shared_paired`、`legacy_run_summaries`） |
| `ger_v6_formal/` | 保留原位供 `src/ger_v6/data_v6.py` 读取的 v6 数据集指纹清单（`generation_fingerprint_manifest.json`） |
| `ger_v5_3_2_*` / `model_competition/` | 早期 v5 兼容代码引用的只读历史目录，不参与最终论文 |
