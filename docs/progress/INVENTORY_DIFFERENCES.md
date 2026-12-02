# 三端盘点与差异处置记录

记录日期：2026-12-02。当前状态：**四个服务器根目录的清单与来源差异审查已完成，最终 release 三端验证另行记录**。本页只陈述已由清单和回执支持的结果，不将历史目录比较等同于新 release 的验收。

## 盘点基准

| 来源 | 快照 | 文件数 | 字节数 |
|---|---|---:|---:|
| 本地项目根 | 整理前清单 | 1,353 | 1,598,941,984 |
| GitHub 最新 v5.3.2 | `f2c830ca6b564647d61bcfa539b00f1f8ccd0a29` | 9,967 | 368,093,699 |
| GitHub main | `11fface27240be132f2e3775e0cab1f80e58bf16` | 149,191 | 7,943,230,630 |
| 服务器既有项目与资产 | 四个已声明根目录，哈希盘点完成 | 114,353 | 122,886,465,845 |

本地盘点排除 Git 对象库、Python 环境与缓存，并逐项记录排除路径；读取错误为零。Git 清单记录的是 commit 时间，文件系统修改时间为 null，因为 Git 不保存原文件 mtime。完整路径、大小、SHA-256、类型、版本及分类见 [清单目录](../../manifests/20261202_sync/)。

main 与最新分支有 9,749 个共同路径，其中 9,749 个 SHA-256 相同、0 个不同；main 独有 139,442 个路径，最新分支独有 218 个路径。这些是任务开始时已有版本差异，不能写成本轮删除量。main 和既有 Git 历史均不改写。

## 源码补齐与冲突处理

按最新 Git blob 和明确排除清单，补齐 820 个缺失文件；821 个应保留基准文件均已在本地项目代码根目录存在。`docs/geu_v5*` 保持原相对路径和导入关系，V8/V9 源码保留。`src/ger_v5_3_2` 补齐16个工具源码副本，既有7个中4个与 Git 字节相同、3个仅 CRLF/LF 差异，未擅自改写原副本。

唯一同名内容冲突为根 README。原本地版保存在 [README.local.md](local_before_sync/README.local.md)，SHA-256 与初始清单相同；原 Git 完整版保存在服务器 `backups/github_f2c830ca6b564647d61bcfa539b00f1f8ccd0a29/README.md`。新根 README 是本次同步规范的明确更新，两份旧内容均保留。原 `.gitignore` 和开发流程也保存在 `docs/progress/local_before_sync/`。不存在尚待选择的源码内容冲突。

## 本地轻量化与服务器保留

本地按明确迁移清单，将 **308 个文件 / 1,243,802,450 字节**保存到服务器：

`/home/ubuntu/robot_research/Multi-source_error_decomposition/backups/local_20261202`

服务器逐成员 SHA-256 校验通过之后，执行本地轻量化迁移；本地移除前哈希也已核对。操作仅针对本地已明确列出的文件，服务器删除数为零，不能将该授权扩展为服务器清理。6份必要的 run_summary 已整理到 [轻量历史运行摘要](../../reports/legacy_run_summaries/)。早期完成回执中的 summary 路径是首次副本位置，当前规范化位置以 `difference_report.json` 所列为准。

新版 Git index 已排除 **9,146 个文件 / 296,212,270 字节**服务器专存数据及完整逐项输出，实际暂存移除列表与 `removal_paths.json` 完全一致。移除之前，最新 Git 的完整 9,967 文件 / 368,093,699 字节整树已独立保存至：

`/home/ubuntu/robot_research/Multi-source_error_decomposition/backups/github_f2c830ca6b564647d61bcfa539b00f1f8ccd0a29`

全部成员 SHA-256 验证通过，服务器覆盖数和删除数均为零。此处仅从新分支工作树与后续提交中排除，历史提交仍可追溯；不是从服务器删除数据。

## 服务器目录与实际来源差异

统一根为 `/home/ubuntu/robot_research/Multi-source_error_decomposition`。原项目 `/mnt/sda/ubuntu/isaac-sim-development/Multi-source_error_decomposition`、Isaac Sim 资产及两轮 G/E/R 验收目录保留原位，通过有记录的链接提供 datasets、assets、experiments 等入口。布局回执记录 `data_moved=false`、`data_deleted=false`、`existing_directories_preserved=true`。

服务器清单覆盖 legacy_project（34,566文件 / 16,696,653,101字节）、isaac_assets（75,682 / 104,818,515,209）、preflight_initial（1,592 / 520,513,422）和 preflight_final（2,513 / 850,784,113），共114,353文件 / 122,886,465,845字节，读取错误为零。依赖缓存等明确排除目录见 summary；这不是对整台服务器所有目录的无边界盘点。

按 Git 最新快照与服务器**相同相对路径**比较：legacy_project 有9,514个共同路径，其中9,496个哈希相同、18个不同；preflight_final 有66个共同路径，其中65个相同、1个不同。18项 legacy 差异为旧 README、V8/V9历史脚本或报告，完整记录并保持原位；不把历史版本差异自动标成待合并冲突，也不覆盖以消除差异。唯一 preflight 差异是旧 `docs/geu_v5_3_2/generation_parameter_protocol.json`。

实际最终运行使用的 `preflight_final/generation_parameter_protocol_preflight.json` 与本地及 Git 冻结配置完全一致，SHA-256为 `2bd29d7819d5980347333048cbaaa47141ead2d21bd867a5ef61c0443533b787`；65资产清单和4个生产/验收工具也逐一三方匹配通过。采用明确运行路径映射，没有按文件名模糊选取“看起来相同”的版本。

完整逐路径记录见 [server_source_differences.json](../../manifests/20261202_sync/server_source_differences.json)。该文件还列出821个保留路径与整理前本地的明确路径/镜像对应关系。下一次运行应使用单独部署并验证的新 Commit release，保留历史目录及其结果来源。

当前源码有效入口没有尚待选择的合并冲突；19个历史同路径差异已完整保留。新 release 的实际 Commit 三端校验及服务器原有文件前后保留检查由最终运行回执证明，不以本次静态比较替代。

## 链接与安全边界

14 个历史 README 中86处旧链接已改为 [服务器产物导航](../protocol/SERVER_ARTIFACTS.md)。其中77个目标在最新 Git 基准中已不存在，且在本次四个服务器根目录按精确相对路径仍无匹配；导航明确说明查找范围，不假定文件在任何地方都不存在，也不作无证据的别名映射。本轮没有恢复已清理的旧版神经网络架构。此前34 README / 298本地链接检查通过，根 README 需在最终三端报告写入后再检查。

同步策略实际纯函数检查通过：阻止 NPZ、检查点、越界路径、凭证式文件名、超过5MiB的报告以及逐观测数据名称；只接受显式白名单源码与明确报告路径。部署仅写新 release，已存在但不同的内容拒绝覆盖；报告取回先校验哈希，不自动全目录同步。检查记录见 [sync_policy_safety_review.json](../../manifests/20261202_sync/sync_policy_safety_review.json)。这些检查不代表远程部署已完成。

冻结 G/E/R 参数、65资产、57结构簇、53/12划分及计划规模未改动；没有运行物理生成、训练或新的参数搜索。
