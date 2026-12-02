# 三端同步报告（2026-12-02）

本轮只整理和校验文件，不执行数据生成、训练或参数调整。配置 SHA-256 `2bd29d7819d5980347333048cbaaa47141ead2d21bd867a5ef61c0443533b787`、65资产清单 SHA-256 `34d27db6336a5aaa612f6f8b46da77450816279c8a7e13ea1509b5d2e6cf08ff` 均保持不变。

## 三端路径与版本

| 位置 | 路径/分支 |
|---|---|
| 本地完整源码 | `E:\1\MyPaper\第二项工作\项目代码` |
| 服务器统一项目 | `/home/ubuntu/robot_research/Multi-source_error_decomposition` |
| 服务器历史项目 | `/mnt/sda/ubuntu/isaac-sim-development/Multi-source_error_decomposition` |
| 服务器仿真资产 | `/mnt/sda/ubuntu/isaac-sim-development/isaac-sim-assets` |
| GitHub | `1351210328/Multi-source_error_decomposition` |
| 新独立分支 | `review/three-way-sync-20261202` |
| v5.3.2基准 | `f2c830ca6b564647d61bcfa539b00f1f8ccd0a29` |
| main（未修改） | `11fface27240be132f2e3775e0cab1f80e58bf16` |

实际部署及三端一致性回执将记录本轮已发布 Commit SHA；本文件初始修订阶段尚未进行服务器代码部署。最终归档版本以回执为准。

## 盘点与迁移

- 本地初始盘点1,353文件、1,598,941,984字节，排除Git对象数据库和环境依赖缓存，读取错误0。
- GitHub最新树9,967文件、368,093,699字节；main为149,191文件、7,943,230,630字节。Git不保存文件mtime，清单使用提交时间并明确注明。
- 服务器原始目录完整哈希盘点114,353文件、122,886,465,845字节，覆盖历史项目、Isaac资产与两轮验收目录，读取错误0。
- 最新Git树9,967个文件已逐项归档核验到 `backups/github_f2c830ca6b564647d61bcfa539b00f1f8ccd0a29/`。其中9,146个原始数据/权重/逐样本完整产物从新分支当前树移出，Git历史和main不改写。
- 经用户明确授权，本地308个数据和中间文件、1,243,802,450字节，已归档 `backups/local_20261202/`，服务器核验每文件哈希后，本地再次核验源哈希再移除副本。6份轻量run_summary保留于 `reports/legacy_run_summaries/`。
- 完整源码缺口已补齐；V8/V9代码、重要报告和全部G/E/R历史策略保留。新目录提供导航，实际依赖路径不搬动。

详细清单、分类和逐路径决策位于 [manifests/20261202_sync](manifests/20261202_sync/)，差异说明见[盘点差异](docs/progress/INVENTORY_DIFFERENCES.md)。压缩文件仅含路径、大小、时间和哈希元数据，不含数据集。

## 冲突与数据安全

本地README与Git旧README不同，双方保留后新增统一入口，不自动覆盖未知文件。原本地文档位于 `docs/progress/local_before_sync/`；旧Git全文在服务器备份。旧src镜像3个文件仅换行不同，保留原状并记录映射。

首次Git archive因Windows换行转换未通过哈希，已保留失败副本并重新按Git原始字节导出。正确归档全部9,967成员通过，未以换行等价冒充字节一致。

历史目录原位保留，通过服务器统一目录内的显式链接访问。没有服务器删除、覆盖或 `git clean` 操作。原有数据的完整同步后哈希复核仍在进行；完成后补充回执。本轮既不恢复旧神经网络架构，也不改冻结模型。

部分历史README原链接目标在本轮开始前就已缺失。已将链接改为状态明确的[服务器导航](docs/protocol/SERVER_ARTIFACTS.md)，不宣称已找回这些文件；这类历史引用缺口与同步文件冲突分别记录。

## 管理工具验收

四个白名单脚本、按SHA不可覆盖部署、Git提交前检查和运行溯源包装器已实现。14项标准库单元测试及15项策略检查通过，包含强制添加NPZ拒绝、凭据内容拒绝、路径越界、symlink/junction、防覆盖、已发布历史SHA及失败记录。服务器实际部署、报告回传、再次部署和三端校验待本修订提交后执行，未将待运行项标记为PASS。

后续操作见[开发工作流](DEVELOPMENT_WORKFLOW.md)。正式全量生成授权仍为false。
