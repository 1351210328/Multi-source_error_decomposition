# 三端开发与文件管理

执行顺序：**本地开发 → GitHub版本管理 → 服务器运行 → 轻量报告回传 → GitHub归档**。

本地项目根下的 `项目代码/` 同时是完整源码目录与 Git 工作区。保留 `docs/geu_v5*`、V8/V9 的入口和依赖路径，不恢复旧神经网络架构。旧 `geu-repo*` 仅作历史工作副本，不再开发。

## 保存边界

| 位置 | 保存内容 |
|---|---|
| 本地 | 全部源码、配置、说明、进度、必要的轻量统计和版本清单 |
| 服务器（统一根目录 `/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition`） | 按SHA固定的代码（`code/releases/<SHA>/`）、运行管理日志、完整原始/生成数据、全部运行结果、中间文件、备份（严禁占用 `/home/ubuntu/` 主存储磁盘） |
| GitHub | 源码、重要配置、技术规范、测试、关键统计、报告、复现说明 |

日常脚本没有数据删除功能。本次历史副本迁移单独获得授权：服务器归档并逐文件核对 SHA-256，再确认本地文件未变化，最后才移除本地副本。

## 本地开发与提交

在 `项目代码/` 执行；Windows 使用 `../.research_venv/Scripts/python.exe`，Linux 使用 `python3`。

```text
git config core.hooksPath .githooks
python -m unittest discover -s tests -p test_three_way_sync.py -v
python scripts/sync_local_to_github.py --path scripts/example.py --message "具体变更" --dry-run
```

检查预览后将 `--dry-run` 换成 `--apply`。`--path` 必须逐文件指定，禁止传目录；脚本不使用 `git add -A`，不操作 main，已有暂存内容时中止。日常脚本不自动提交删除。

`.gitignore` 拦截数据路径与扩展名；`.githooks/pre-commit` 检查实际暂存 blob，即使强制添加也要通过 `configs/sync_policy.json` 的类型和大小门禁。默认单文件上限 5 MiB；数据、权重、密钥、完整模拟输出禁止提交。名义资产元数据和压缩文件清单只能用明确白名单放行。

## 按 GitHub Commit SHA 部署

先读取本机 `~/.ssh/config`，使用 `Ubuntu_4k` 的 IdentityFile。脚本先尝试 BatchMode，锁定密钥由 SSH 交互提示解锁。口令不写入文件、命令行、环境变量或 Git。

```text
python scripts/deploy_github_to_server.py --branch <branch> --commit <SHA> --dry-run
python scripts/deploy_github_to_server.py --branch <branch> --commit <SHA> --apply --receipt manifests/deploy_<SHA>.json
python scripts/verify_three_way_sync.py --branch <branch> --commit <SHA> --receipt manifests/verify_<SHA>.json
```

先检出要部署的 SHA。程序验证该提交已在 GitHub 指定分支历史中，检查本地源码字节，然后从 Git blob 打包白名单文件。服务器只写新的 `code/incoming/<uuid>/` 和 `code/releases/<SHA>/`。已有 release 只在哈希完全一致时复用，差异直接失败；没有覆盖式 rsync、`git clean` 或历史实验清理。

release 内 `DEPLOYMENT_MANIFEST.json` 记录 Commit、每个文件 SHA-256、配置哈希及排除项。数据和运行结果写在 release 之外。

## 运行记录与报告回传

```text
python3 <release>/scripts/run_recorded.py --release <release> --config configs/generation_parameter_protocol.json --config configs/split_manifest_v531.json --record-directory <server-root>/logs/runs -- <运行命令>
python scripts/sync_server_reports_to_local.py --path reports/<run>/quality_summary.json --destination docs/progress/server_reports/<run> --apply --receipt manifests/report_transfer_<run>.json
```

包装器核验代码与配置，保留开始/结束UTC时间、命令、退出码、日志、Commit SHA 和配置 SHA-256；失败也留下记录。它不是执行沙箱；实际命令必须显式引用该 release 内的程序及同一配置，不能仅凭记录中的SHA就声称任意外部程序使用了该版本。它不能替代正式生成审批。

当前生产验收入口用 `--raw-ur5 <server-root>/datasets/raw/legacy/internal/UR5_all.csv` 指定真实数据，`--source-root <release>` 指定代码。无需把数据复制进源码。历史入口使用保留的历史环境。

回传仅允许逐个指定 `reports/` 下的轻量统计、质量和进度报告。下载前后核对哈希；同名不同内容直接中止，双方用不同版本目录保留后审查。服务器数据不自动回传。

## 验证记录

`verify_three_way_sync` 比较 GitHub 已发布 Commit、本地和服务器白名单文件的字节；`--local-only` 明确标为 LOCAL_ONLY，不能当作三端通过。Git不保存文件修改时间，清单记录提交时间并标明mtime缺失；本地与服务器记录真实mtime。

部署回执对应被检验的提交。归档报告后产生新SHA，需要再次部署和核验；最终回执可保存在本地/服务器并附PR，避免将包含自己提交SHA的文件反复提交。任何同步禁止删除服务器数据、覆盖未知文件和自动清理历史实验。

服务器数据与历史路径见[归档导航](docs/protocol/SERVER_ARTIFACTS.md)。旧包装/试跑脚本仅保留复现，不作为新的同步入口。
