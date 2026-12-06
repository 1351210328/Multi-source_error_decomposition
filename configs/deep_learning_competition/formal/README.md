# B/E/G 正式配置

训练程序要求显式传入 [launch_manifest.json](launch_manifest.json)。B、E、G 和 protocol 的原始文件摘要固定于该清单。运行 ID 为 `ger_frozen_20261206_v4_a2_geometry`，训练输出使用独立的 `ger_frozen_20261206_v4_a2_geometry_formal_01`。负责人批准覆盖整个同一版本队列。G 解析已完成 B 的同种子、同折冻结权重。

`launch_prepare_v4.json` 只记录前置拟合。v1、v2、v3 清单、plan 文件、上层 screening 配置和 historical 目录均为 **historical / superseded / not_for_launch**。历史执行版保留原始入口。发布和签发步骤见[执行手册](../../../docs/implementation/FORMAL_TRAINING_EXECUTION_GUIDE.md)。
