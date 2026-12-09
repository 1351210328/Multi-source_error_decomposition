# Multi-source_error_decomposition

研究具有真实误差量级依据的 G/E/R 合成数据集与多源误差分解。v5.3.2正式主批已结束：生成器提交12,998个安装、93,585,600条观测，另有2个局部构型配额不足的安装保留待审查。负责人要求保持原代码，不补生成；本批尚未达到13,000安装的完整规模。详情见[正式生产记录](docs/protocol/FORMAL_PRODUCTION_20261202.md)。

## 项目入口

- [项目状态](PROJECT_STATUS.md) · [三端同步报告](THREE_WAY_SYNC_REPORT.md) · [开发工作流](DEVELOPMENT_WORKFLOW.md)
- [冻结参数](configs/generation_parameter_protocol.json)及[65种资产清单](configs/split_manifest_v531.json)
- [生产前独立验收](docs/geu_v5_3_2/production_preflight_report.md)及[数据格式和命令](docs/geu_v5_3_2/production_data_contract.md)
- [v5.3.2 技术记录](docs/geu_v5_3_2/README.md) · [阶段一 B/E/G Validation 结果](docs/implementation/PHASE1_MODEL_COMPETITION_REPORT.md)
- [服务器历史产物导航](docs/protocol/SERVER_ARTIFACTS.md)

## 目录约定

本地 Git 根即项目根下的 `项目代码/`，保存完整源码、配置、文档和轻量统计。`src/` 提供功能导航及已有本地代码，`docs/geu_v5*/` 保留实际执行依赖的原路径，不为目录整齐拆改数学实现。当前生产入口为 `docs/geu_v5_3_2/production_generator.py`，`--source-root` 指向本 Git 根。

服务器统一入口为 `/home/ubuntu/robot_research/Multi-source_error_decomposition/`。原始项目与资产保持原位，通过明确链接接入。代码部署在 `code/releases/<Commit SHA>/`，数据和运行结果放在源码目录之外。

GitHub 新分支只保存源码、规范、测试、配置、关键统计和版本清单；数据已归档服务器。未合并的 main 和既有 Git 历史不会重写。

## 同步入口

```text
python scripts/sync_local_to_github.py --path src/example.py --message "describe change" --dry-run
python scripts/deploy_github_to_server.py --branch <branch> --commit <SHA> --apply
python scripts/sync_server_reports_to_local.py --path reports/<run>/quality_summary.json --destination docs/progress/server_reports/<run> --apply
python scripts/verify_three_way_sync.py --branch <branch> --commit <SHA>
```

Windows 可用 `../.research_venv/Scripts/python.exe` 替代 `python`。完整操作与边界见[工作流](DEVELOPMENT_WORKFLOW.md)。
