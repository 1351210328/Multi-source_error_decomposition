# 本地同步前只读审计

- 盘点根目录：`E:/1/MyPaper/第二项工作`。
- 文件 1,353 个，合计 1,598,941,984 字节。未发生读取错误。
- 逐文件路径、大小、UTC 修改时间、SHA-256、后缀、版本及类别见 `local_before.jsonl`；排除的 Git 数据库、Python 环境/缓存及审计输出目录见 summary。
- 本轮仅创建审计产物，未移动、覆盖或删除任何现有文件。

## 完整源码缺口与同名差异

当前 `项目代码/src/ger_v5_3_2` 只有 7 个 Python 文件，最新 Git 的 `docs/geu_v5_3_2` 有 23 个 Python 文件（另有历史版本依赖）。7 个现存文件中 4 个字节一致、3 个仅 CRLF/LF 换行差异，无实质代码冲突。16 个不在本地 src 镜像中。不能把该 src 子目录称为完整源码。

`production_generator.py` 的 Runtime 直接读取 `--source-root/docs/geu_v5*`，保持这些源码路径才能保留现有入口。推荐在 `项目代码/repository` 建完整 Git 检出，原始 `docs/geu_v5*`、V8/V9、sources 等均保留；src 中已有生产入口可明确作为历史开发副本，或在哈希核对后用包装脚本引用完整检出。不要凭目录名把历史代码拆成 geometry/elasticity 等模块。

## 本地轻量化候选

- `项目代码/server_runs`：231 文件 / 696,963,814 字节，包含早期逐观测 JSONL 和 NPZ 分片，适合服务器归档；不能上传 GitHub。
- `项目代码/results`：20 文件 / 39,761,375 字节，其中详细 diagnostic_receipts 多 MB，应由服务器保存完整版本，本地留下必要统计摘要。
- `项目代码/server_uploads`：9 文件 / 665,242 字节；部署 zip 可重建。
- 项目根还存在历史下载 ZIP、USD wheel、旧样例数组和研究资料；列入清单但不自动删除。
- 所有拟服务器专存项目见 `local_server_only_candidates.json`。迁移必须先检查服务器同名内容、独立新路径归档、核对 SHA-256；此审计没有执行删除。

## 建议整理映射

| 当前内容 | 建议位置 | 操作原则 |
|---|---|---|
| 最新 Git 全部源码、V8/V9、G/E/R 历史 | `项目代码/repository/` 完整检出 | 新建目录，不覆盖现有副本 |
| 当前冻结协议与 65 代表清单 | `项目代码/configs/` | 保持字节不变并记录和 Git 的映射 |
| 当前报告、数据契约 | `项目代码/docs/experiments/`、`docs/protocol/` | 原 reports 入口可保留，避免断链 |
| 开发记录与本轮同步报告 | `项目代码/docs/progress/` | 轻量摘要可入 Git |
| 审计清单 | `项目代码/manifests/20261202_sync/` | 完整路径哈希保留，本轮清单固定快照 |
| server_runs 原始分片 | 服务器 `experiments/local_archive_20261202/` | 只在验证后决定本地保留策略 |
| 详细运行 receipts 和完整日志 | 服务器 `experiments/`/`logs/` | 本地只取关键统计 |

## 研究设计边界

本次不改变冻结参数、65 资产、57 簇、53/12 ID/OOD、支持查询预算或 93,600,000 计划观测；不生成新数据。
