# Multi-source_error_decomposition 工作约定

- 在本地项目根的 `项目代码/` 完整 Git 工作区开发。执行“本地开发 → GitHub版本管理 → 服务器运行 → 轻量报告回传 → GitHub归档”。
- 使用本机 OpenSSH 配置中的 `Ubuntu_4k` 和配置的 IdentityFile，先用 BatchMode 试连；密钥解锁只通过 SSH 交互提示，绝不把口令写入文件、命令行、日志或 Git。
- 不改变冻结的 G/E/R 参数、65资产清单与实验协议，不在未获负责人批准时启动正式全量生成。
- 用 `scripts/` 下白名单同步工具，部署按已发布 Commit SHA 生成独立 release。禁止全目录双向同步、覆盖未知冲突、`git clean -fdx` 和任何服务器数据清理。
- 原始数据、NPZ、权重及完整运行产物留服务器；仅同步必要统计、质量和进度报告。提交前安装 `.githooks/pre-commit` 并核对配置哈希。
