# Multi-source_error_decomposition 工作约定

- 在本地项目根的 `项目代码/` 完整 Git 工作区开发。执行“本地开发 → GitHub版本管理 → 服务器运行 → 轻量报告回传 → GitHub归档”。
- 使用本机 OpenSSH 配置中的 `Ubuntu_4k` 和配置的 IdentityFile，先用 BatchMode 试连；密钥解锁只通过 SSH 交互提示，绝不把口令写入文件、命令行、日志或 Git。
- 不改变冻结的 G/E/R 参数、65资产清单与实验协议，不在未获负责人批准时启动正式全量生成。
- 用 `scripts/` 下白名单同步工具，部署按已发布 Commit SHA 生成独立 release。禁止全目录双向同步、覆盖未知冲突、`git clean -fdx` 和任何服务器数据清理。
- **服务器唯一项目根目录（强制）**：服务器端本项目的全部内容（含代码发布 `code/releases/<SHA>/`、运行管理记录 `logs/`、统计报告 `reports/`、清单 `manifests/`、备份 `backups/`、原始/合成数据集 `datasets/` 与全部实验产物 `experiments/`）必须统一存放在 `/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/` 下，严禁向 `/home/ubuntu/` 等服务器主存储磁盘写入或部署项目文件（原 `/home/ubuntu/robot_research/Multi-source_error_decomposition/` 已完整迁移并仅保留兼容软链接）。
- 原始数据、NPZ、权重及完整运行产物留服务器；仅同步必要统计、质量和进度报告。提交前安装 `.githooks/pre-commit` 并核对配置哈希。
- **文档与代码注释语言规范（强制）**：本项目内的所有文档（各类 `.md` 报告、设计说明、README、状态记录与导航索引）及所有代码注释（含模块/类/函数 `docstring` 与行内 `#` 注释）必须统一使用中文撰写，除非负责人明确指定使用英文（已被历史配置或验收回执通过 SHA-256 字节锁定的冻结归档文件保持原字节不变）。
