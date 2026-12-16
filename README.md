# Multi-source_error_decomposition（机械臂多源位姿误差分解）

本项目研究面向真实工业应用的机械臂多源位姿误差分解（几何运动学误差 $G$、重力与负载静力弹性变形误差 $E$、非参数残差与计量重复性误差 $R$）物理因果数据集生成与精简物理融合神经网络建模。

- **当前论文定稿主版本（2026-12-16）**：**`PhyNet-GER v9 (GER-v9-Realistic)`**
  - **数据集（`GER-v9-Realistic`）**：彻底消除循环基函数投影，融合地球重力场调零耦合与宽外参配准扰动，在服务器端完成 `13,000 / 13,000` 个因果安装实例全量核验生成（65 款机械臂，零失败分片）。
  - **方法（精简三模块物理融合神经网络 `PhyNet-GER v9`）**：以 9 台真机消融实验为裁判永久剔除 2 个合成过拟合冗余模块，保留 **`MorphologyGraphPriorNet`（形态图先验网络）+ `HarmonicKinematicDeepKernelNet`（谐波运动学深度核网络）+ `AdjointMetrologicalHetNet`（伴随计量异方差网络）** 与单次闭式物理概率求解器。
  - **真机与仿真验证**：在 9 台真机 12 个序列上零微调实现 `b=16` 宏平均 `0.5892 mm`（`12/12` 全胜，较最强公平基线 `TwoStagePhysGP_v9` 降低 `41.7%`）、`b_max` `0.3083 mm`（`b=256` 达 `0.2945 mm`），并在符合工业现场实际的混合重载标定实验（`K=4` 个重载点在 `KR300 SW1 120 kg` 上即达 `0.1131 mm`）与仿真 `Test-ID (1,060)` / `Test-OOD (2,400)` 潜真值分解测试中全面胜出。

## 核心入口导航

- **最新论文结果总入口**：[论文最终实验导航索引](reports/FINAL_PAPER_INDEX.md) · [PhyNet-GER v9 完整实验报告](reports/phynet_v9/PHYNET_V9_REALISTIC_FINAL_REPORT.md)
- **v9 核心源码与协议**：[v9 生成协议](configs/generation_parameter_protocol.v9.json) · [v9 数据与评测模块说明](src/ger_v9/README.md) · [PhyNet-GER v9 模型说明](src/models/phynet_v9/README.md) · [v9 全流程流水线](scripts/run_v9_pipeline.py)
- **项目管理与规范**：[工作约定（含全中文文档与注释规范）](AGENTS.md) · [项目状态](PROJECT_STATUS.md) · [三端同步报告](THREE_WAY_SYNC_REPORT.md) · [开发工作流](DEVELOPMENT_WORKFLOW.md)
- **历史冻结基线与协议归档**：
  - [早期 v5.3.2 冻结参数](configs/generation_parameter_protocol.json) 及 [65 种资产清单](configs/split_manifest_v531.json)
  - [v5.3.2 正式生产记录](docs/protocol/FORMAL_PRODUCTION_20261202.md) · [生产前独立验收](docs/geu_v5_3_2/production_preflight_report.md) · [数据格式和命令](docs/geu_v5_3_2/production_data_contract.md)
  - [v5.3.2 技术记录](docs/geu_v5_3_2/README.md) · [阶段一 B/E/G Validation 结果](docs/implementation/PHASE1_MODEL_COMPETITION_REPORT.md) · [服务器历史产物导航](docs/protocol/SERVER_ARTIFACTS.md)

## 目录与语言约定

- **全中文规范**：本项目内所有文档（`.md`）与所有代码注释（模块/类/函数 `docstring` 及 `#` 行内注释）统一使用中文撰写，除非负责人明确要求使用英文；历史通过 SHA-256 清单锁定的冻结归档文件保持原字节不变。
- **本地工作区**：项目根下的 `项目代码/` 保存完整源码、配置、文档和轻量统计报告。`src/` 提供各版本实现导航；`docs/geu_v5*/` 保留历史冻结实验依赖路径。
- **服务器归档**：项目唯一统一根目录为 `/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/`（包含不可变代码发布 `code/releases/<Commit SHA>/`、运行管理记录、报告、大规模数据集与全部实验权重；严禁占用 `/home/ubuntu/` 主存储磁盘，原 `/home/ubuntu/robot_research/Multi-source_error_decomposition/` 已整体迁移并仅保留兼容软链接）。
- **GitHub 仓库**：分支仅保存源码、规范、测试、配置、关键统计报告和版本清单；原始大体积数据与模型权重保留在服务器。

## 三端同步标准命令

```text
python scripts/sync_local_to_github.py --path src/example.py --message "具体变更说明" --dry-run
python scripts/deploy_github_to_server.py --branch <branch> --commit <SHA> --apply
python scripts/sync_server_reports_to_local.py --path reports/<run>/quality_summary.json --destination . --apply
python scripts/verify_three_way_sync.py --branch <branch> --commit <SHA>
```

Windows 本地环境可使用 `../.research_venv/Scripts/python.exe` 替代 `python`。详细流程与门禁规则见 [开发工作流](DEVELOPMENT_WORKFLOW.md)。
