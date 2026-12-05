# 深度学习诊断训练快照

运行 `dl_20261205_02f6a7b` · 2026-12-05T14:46:44.052843+00:00

## 已有证据

- prerequisites complete · 9da68dc6692998688ddf422c2def660c90b02025
- prep1 complete · a566921b0b7c09f8938b46f676342722b7cd38b3
- Train 诊断面板 848/848，Validation 监控面板 424/424，完整 V1 要求 2120 个安装。
- unit_test PASS · 61/61
- physics_test PASS · 8/8
- probability_test PASS · 9/9
- data_isolation PASS · 12/12

## 候选筛选

|架构|测量完成/尝试|初筛完成/计划|精搜完成/已登记|闭合轮次|完整 V1 次数|
|---|---:|---:|---:|---:|---:|
|B|1/1|1/4|待登记|10|1|
|E|1/1|0/4|待登记|3|0|
|F|1/1|0/4|待登记|2|0|
|G|1/1|0/4|待登记|0|0|

测量使用独立的短程资源探针。CSV 按尝试列出实际安装数、设备、时间和内存，CPU 峰值仅统计父进程。初筛与精搜只计入完成权重、监控及终点评分哈希核验的轮次。未闭合权重单列。完整 V1 与 X6b 监控按各自分母报告。F 晋级以独立门槛回执为准。

配置进度与指标见 [筛选表](hyperparameter_selection_report.csv)，资源见 [测量表](resource_benchmark_report.csv)，运行版本、分轮摘要与哈希见 [清单](checkpoint_manifest.json)。

## 已记录的异常

现有运行回执未记录错误。缺失及未闭合任务见表。
