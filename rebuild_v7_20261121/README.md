# 固定世界坐标系下的 V7 重构

本目录是新生成数据与重新训练权重的独立工作区。服务器同级目录 snapshots/V7_adopted_20261121 保存了采用旧标签定义的原始 V7，原项目的主版本指针仍记录该封存版本。正式权重、生成种子、数据分区和实验日志均在服务器保留。

| 想看什么 | 入口 |
|---|---|
| 全部正式结果和两项优先级实验 | [总报告](RESULTS.md) |
| 原 V7 是否真正保存和复现 | [独立封存说明](../snapshots/V7_adopted_20261121/README.md)、[完成凭据](../snapshots/V7_adopted_20261121/COMPLETE.json) |
| 模型要求、必填输入、可选输入和坐标系 | [重构要求](protocol/REQUIREMENTS.md) |
| 模型架构、两阶段数学原理和训练过程 | [数学模型与训练协议](training/数学模型与训练协议.md)、[实现说明](training/TRAINING.md) |
| 原生数据、角色、安装参数和反事实标签 | [生成说明](generation/README.md)、[安装清单](generation/accepted.jsonl)、[物理校验](generation/native_validation_summary.json) |
| 每一条记录和归并后的第一关节审计 | [全量数据审计](audit/complete_validation.json)、[全部名义机械臂的轴线归并核查](audit/gauge.json)、[训练型号上物理算子对照](training/diagnostics/native_mechanics.json) |
| 训练日志、逐轮覆盖、权重和锁定结果 | [训练日志](training/pipeline.log)、[逐轮账本](training/ledger/)、[权重及代码摘要](training/release.json)、[冻结权重](training/best.pt) |
| 常规与整型号留出全部指标、按支持数量及来源拆分 | [训练与测试报告](training/RESULTS.md)、[评分目录](training/evaluation/) |
| 一次只改变单个来源，或只改变未知误差场的生成函数 | [配对试验](studies/RESULTS.md)、[响应矩阵](studies/source_response.csv)、[含区间的归因统计](studies/attribution_checks.csv)、[各型号独立结果](studies/models.csv) |
| 负载完全未知时，在理论上还能分清多少 | [可区分性界限](studies/MISSING_LOAD.md) |
| 历史43款清单外的六轴商品型号 | [独立预登记](external_m800/DESIGN.json)、[补充实验报告](external_m800/RESULTS.md) |
| 四台实机与 KR300 同区回放 | [240 项实测前向验证](training/real/results.json)、[四台历史门限](audit/MEASURED_GATES.md)、[实机输入逐字段对照](audit/real_input_equivalence.json)、[历史负载编号的事后诊断](audit/real_group_ablation.json) |
| 全部完成凭据 | [正式交付](COMPLETE.json) |

## 如何判读

在既有信息条件合并时，四个位置来源在熟悉型号与未见型号上都超过70%单轴命中。熟悉型号在完全未知负载、未知机械参数、没有支持实测姿态时只达到43.35%。四种来源要逐项看，尤其要检查响应是否被放到正确来源。对于同一姿态的不同负载，缺少质量及其分组信息会使查询输入完全相同。

在74个熟悉型号新安装的成对试验中，只有最低限度现场信息时，关闭安装平移、关节零偏、负载、未知场，对应输出变化的三维残差依次为 0.887、0.340、1.006、2.608 mm。给出质量、质心、负载组和支持实测姿态，但仍隐藏安装平移、关节偏置及柔顺参数，四项响应残差变为 0.353、0.074、0.053、2.269 mm。这个联合条件检验这些输入一起提供的作用，各字段的单独因果效应还需独立比较。

实际工位以同一固定测量参考评价，给定64条支持时，项目四台均满足同预算重建 GTPN 的配对门限，满足首篇历史绝对门限的有两台。UR5 的轴向 MAE 为 0.31011 mm，封存 V7 为 0.18245 mm。逐字段复查了四台机器全部80个输入组合。给新模型恢复历史的每行唯一负载代号后，UR5 对照值为 0.41443 mm，说明重新使用这种代号并未恢复封存版本的水平。现有实机记录提供总位置误差及特定换载响应的检验；各个物理来源的独立真值来自受控仿真。

