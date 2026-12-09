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

首个实际部署并验收的 Commit SHA 为 `c15da0647523bda3eb8ffd2ebf8d59220392cd0f`：935个文件，排除0，三端逐字节差异0。[部署回执](manifests/20261202_sync/deployment_initial.json)、[三端校验](manifests/20261202_sync/verification_initial.json)和[同SHA重复部署](manifests/20261202_sync/deployment_repeat.json)均为PASS。独立 [Draft PR #8](https://github.com/1351210328/Multi-source_error_decomposition/pull/8) 以v5.3.2分支为基准，未合并main。

报告归档会产生新的提交；最终发布SHA及该提交的复核记录见PR说明，以及本地/服务器的 `verification_final.json`。回执引用被验证的提交，不把含回执的后续文档提交误称为同一个SHA。

## 盘点与迁移

- 本地初始盘点1,353文件、1,598,941,984字节，排除Git对象数据库和环境依赖缓存，读取错误0。
- GitHub最新树9,967文件、368,093,699字节；main为149,191文件、7,943,230,630字节。Git不保存文件mtime，清单使用提交时间并明确注明。
- 服务器原始目录完整哈希盘点114,353文件、122,886,465,845字节，覆盖历史项目、Isaac资产与两轮验收目录，读取错误0。
- 最新Git树9,967个文件已逐项归档核验到 `backups/github_f2c830ca6b564647d61bcfa539b00f1f8ccd0a29/`。其中9,146个原始数据/权重/逐样本完整产物从新分支当前树移出，Git历史和main不改写。
- 经用户明确授权，本地308个数据和中间文件、1,243,802,450字节，已归档 `backups/local_20261202/`，服务器核验每文件哈希后，本地再次核验源哈希再移除副本。6份轻量run_summary保留于 `reports/legacy_run_summaries/`。
- 完整源码缺口已补齐；V8/V9代码、重要报告和全部G/E/R历史策略保留。新目录提供导航，实际依赖路径不搬动。

整理后再次盘点本地项目工作目录：1,986文件、454,304,550字节（含论文文献及历史说明）。原始观测CSV、NPZ、数据/权重分片及归档数据包检测均为0；基准244个带源文件扩展名的文件缺失0。Git对象库和已安装环境缓存明确排除，历史对象不重写。详见 [文件边界检查](manifests/20261202_sync/file_boundary_validation.json)。

详细清单、分类和逐路径决策位于 [manifests/20261202_sync](manifests/20261202_sync/)，差异说明见[盘点差异](docs/progress/INVENTORY_DIFFERENCES.md)。main清单4个压缩分片、服务器清单6个压缩分片均保留完整逐文件记录；不是抽样清单，也不含数据集。4个大型清单工作副本另外归档服务器 `backups/audit_working_20261202/`，本地只留必要的压缩版本。

## 冲突与数据安全

本地README与Git旧README不同，双方保留后新增统一入口，不自动覆盖未知文件。原本地文档位于 `docs/progress/local_before_sync/`；旧Git全文在服务器备份。旧src镜像3个文件仅换行不同，保留原状并记录映射。

首次Git archive因Windows换行转换未通过哈希，已保留失败副本并重新按Git原始字节导出。正确归档全部9,967成员通过，未以换行等价冒充字节一致。

历史目录原位保留，通过服务器统一目录内的显式链接访问。没有服务器删除、覆盖或 `git clean` 操作。对原有114,353个文件重新读取并计算SHA-256：**114,353一致、缺失0、变化0、错误0**，详见[服务器保留证明](docs/progress/server_reports/sync_20261202/reports/sync_20261202/preservation_summary.json)。本轮既不恢复旧神经网络架构，也不改冻结模型。

历史同路径差异共19项（旧项目18项、最终验收目录中的旧协议路径1项），双方均保留，未自动覆盖。实际最终运行配置的明确路径和哈希已核实。当前发布源码没有待裁决的合并冲突。

部分历史README原链接目标在本轮开始前就已缺失。已将链接改为状态明确的[服务器导航](docs/protocol/SERVER_ARTIFACTS.md)，不宣称已找回这些文件；这类历史引用缺口与同步文件冲突分别记录。

## 管理工具验收

四个白名单脚本、按SHA不可覆盖部署、Git提交前检查和运行溯源包装器均已实际执行验证。Windows和Ubuntu各14项单元测试通过；当前策略15项检查通过。旧策略检查记录保留，当前策略以 [final记录](manifests/20261202_sync/sync_policy_safety_review_final.json) 为准。

| 检查 | 结果与证据 |
|---|---|
| 首次部署/三端字节一致 | PASS，935文件、0差异 |
| 同SHA重新部署 | PASS，已有release哈希复用，未覆盖原文件 |
| 服务器测试与运行溯源 | PASS，[14项测试摘要](docs/progress/server_reports/sync_20261202/reports/sync_20261202/quality_summary.json)，包含Commit、配置哈希和起止时间 |
| 轻量报告回传 | PASS，[回传回执](manifests/20261202_sync/report_transfer_initial.json)，未下载数据目录 |
| 同名不同内容报告 | PASS，实际拒绝覆盖，原本地测试文件保持原字节 |
| 版本差异识别 | PASS，临时修改一个管理README后检查器返回FAIL；恢复原字节。该负例的FAIL是预期结果 |
| 数据误提交/路径越界 | PASS，强制添加NPZ仍被门禁拒绝；数据回传请求在SSH前被拒绝 |
| README链接 | PASS，38个README、314个本地链接，坏链0；历史缺失引用明确跳转到状态导航 |
| 冻结设计/资产/规模 | PASS，配置和清单哈希未变；所有docs/geu_v5*相对基准无修改 |
| 原服务器完整文件 | PASS，全114,353文件逐项重算哈希一致 |

Git历史和未合并main依然包含原有数据，未用重写历史掩盖迁移。新PR当前树不含数据集分片、权重和大型仿真输出；一份12MB论文文档作为明确技术文档例外保留。文件扩展名白名单不是JSON内容的语义证明，新增统计仍须人工审查。

后续操作见[开发工作流](DEVELOPMENT_WORKFLOW.md)。正式全量生成授权仍为false。
