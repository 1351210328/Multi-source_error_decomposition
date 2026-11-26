# 已采纳的 V7 独立服务器快照

本快照保存 2026-11-21 重构前已发布 V7。根目录的 `COMPLETE.json` 记录封存完成时间、资产清单和独立回放校验值。历史版本保留其原始误差定义。

| 内容 | 快照内位置 |
|---|---|
| 正式模型、权重、发布指纹和推理代码 | `project/experiments/marginal_hits_v7/` |
| 权重 SHA-256 | `38cfe73562e02be7008d8c91383afe374fbe0578c88dd2826eab0f31fc36d65b` |
| 43 型号、4300 个标准安装的完整原始记录 | `project/experiments/world_sources_v4/data/physical/standard/data/` |
| 每个安装的参数、名义几何、快速读取缓存和收据 | 上述 standard 目录下的 scenes、models、nominal_native、fast_cache、receipts |
| 安装角色、原始观测和来源缓存哈希 | `project/experiments/world_sources_v4/data/world_manifest.jsonl` |
| 生成计划和原生 Isaac/PhysX 生成程序 | `project/production/strict_v1/` 和 `project/production/v*_*/` |
| 训练、开发、校准、测试代码及历史依赖 | `project/experiments/`、`project/runs/`、`project/evaluation/`、`project/versions/` |
| 原始实机、第三方数据和 V7 同区评估 | `project/sources/`、`project/experiments/source_refinement_v3/external/raw/`、`project/experiments/marginal_hits_v7/real_validation/` |
| 43 个 USD 机器人及全部已解析的 USD 引用、辅助纹理和包内文件 | `isaac-sim-assets/`，引用图与资源哈希见 `provenance/asset_graph.json`、`assets_sha256.json` |
| Kit 材质库 | `runtime/isaac-sim/kit/mdl/` |
| 当前项目实际收入的每个文件大小和 SHA-256 | `provenance/artifacts.sha256.jsonl` |
| 模拟器版本、Python 包环境和 GPU 清单 | `provenance/isaac_version.txt`、`genshin_pip_freeze.txt`、`gpu.txt` |
| 当时的工程树选择与排除规则 | `provenance/copy.sh`、`experiment_roots.txt`、`project_filters.txt` |

标准安装分为训练 3013 个、开发 433 个、留出校准 427 个、测试 427 个，原始记录共 8,599,705 条。已有的配对干预、对照和旧安装数据按原集合保存，分析标准总体时只计这 4300 个安装。

快照中的项目数据、机器人资产和运行时材质均从原文件独立复制。封存内部两处具有相同预登记指纹的重复原始数据可共享快照内的 inode。初次封存逐份比较原文件与快照的字节指纹及 inode。运行时可重建的 Kit 驱动和临时缓存、每个 GPU 工作者的个人配置和暂存目录不在数据归档范围。模拟器二进制、Linux 驱动和已安装的 genshin 解释器作为服务器环境依赖，版本单独记录。原生 USD 解析器将共享的 OmniPBR.mdl 作为由 Kit 定位的材质；封存同时复制其所在 Kit MDL 库，并验证 43/43 套模型可在隔离资产路径中打开和读出六轴关节。

## 使用和自检

在服务器上，从快照目录运行以下命令。公开入口输出 JSON 到标准输出。传入的现场文件需要包含固定世界系下的名义与支持观测字段。

```bash
./replay-readonly.sh scripts/network_python experiments/marginal_hits_v7/predict_world.py --input /absolute/path/to/public-input.json
./project/scripts/network_python provenance/verify.py
```

原有训练和历史接口中部分清单包含绝对路径；只读回放脚本在私有挂载命名空间中把它们指向快照的 project、isaac-sim-assets 和 Kit 材质库。它调用实验室现有 genshin 环境，临时缓存写入私有内存盘。需要复现训练并产生新结果时，应使用独立可写实验目录，不要向快照写入新训练文件。发布时的真实数据回放使用同区支持与同区留出姿态。归档内包含过去版本的历史文件，正式 V7 结论以 `project/experiments/marginal_hits_v7/RESULTS.md` 和 `real_validation/RESULTS.md` 为准。
