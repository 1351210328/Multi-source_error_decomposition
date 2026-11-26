# V8 的原生虚拟数据

每个安装是一个固定世界坐标系内的六轴机械臂工位。43款 Isaac Sim 机械臂每款100个新安装，共4,300个。每个安装单独抽取200个六轴关节指令姿态，覆盖有限关节范围并通过碰撞筛选。每个姿态配5个载荷质量，执行1至3次独立到位。一个安装内同一姿态的五个质量使用相同到位次数。末端姿态、位置和分解真值均以世界坐标表示。安装来源只保留平移，第一轴的等效轴向偏差归在关节来源。

| 分区 | 安装数 | 用途 |
|---|---:|---|
| train | 2,590 | 37款建模机器人各70个安装 |
| development | 370 | 同37款各10个新安装 |
| calibration | 370 | 同37款各10个新安装 |
| test | 370 | 同37款各10个新安装 |
| heldout_model | 600 | 6款从未用于本轮拟合的机器人各100个安装 |

`plan.jsonl` 保存全部安装、型号、角色、种子。生成主种子命名空间为 `world-V8-native-independent-20261121-r1`，各安装的物理场、到位噪声、重复次数、误差量级目标使用不同子种子。与旧4,300个安装的ID和种子交集在 `../protocol/generation_independence.json` 登记。旧数据仅提供清单及已保存的哈希，供独立性审计。

## 生成与读取

- `native/` 是与数据同行保存的 Isaac Sim / PhysX 生成源码。Isaac Sim 6.0.1 的引擎使用自带 Python；分区检查、调度及数据代码使用 genshin。43款机器人的名义USD及物理依赖、碰撞资产和FCL库已按原目录打包于 `nominal_assets/`。OpenUSD组合及支撑文件指纹见 `../protocol/generation_assets.json`。
- 从服务器项目根运行 `bash V8/generation/run.sh` 可恢复缺失的服务。长作业监护入口为 `bash V8/generation/watch.sh`。调度根据可用显存、CPU、RAM及I/O逐个启动带独立运行目录的工作进程，记录于 `logs/resource_events.jsonl`。
- 对签收的安装，`arrays/<scene_id>.npz` 存放紧凑数值，`scenes/<scene_id>.json` 存放安装条件及筛选记录，`models/<model>.json` 存放名义几何，`data/<scene_id>.csv` 是逐行数据表。数组记录的 `row_pose`、`row_mass`、`row_repeat` 与姿态、负载和重复到位相对应。
- `receipts/<scene_id>.json` 由原生生成器原子发布，包含文件校验和、1,000条终态原生回放及独立碰撞/反事实检查。`checks/<scene_id>.json` 由独立数据审计产生，逐个验证抽样索引、CSV记录身份、理论关节角、观测位置、数值闭合及实际种子。
- `<role>_VERIFIED.json` 标记整个分区具备训练或评分条件，`accepted_<role>.jsonl` 列出可读安装，`rows` 为实有观测总数。验证程序按训练分区优先处理。支持记录和查询记录如何使用见 V8 训练程序。
- `physical_retry.py` 的例外机制只处理复现的物理不可行抽样。使用以初始物理种子和尝试号为输入的固定散列，保留角色、型号、安装身份和其他随机种子。个案记录落在 `physical_retry/<scene_id>/`，实际生效的种子另汇总于 `effective_plan.jsonl`。程序异常留给源代码核查。
- `COMPLETE.json`、`audit.json`、`native_validation_summary.json`、`accepted.jsonl` 和 `../protocol/generation_independence_final.json` 记录全量签收后的真实样本数、全体文件指纹、四项闭合、原生回放数量及与历史数组零重复核对结果。

