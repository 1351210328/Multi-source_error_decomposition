# 模型任务样例 v1

导出日期：2026-11-17。以现有v4完整场景为来源，经[任务适配工具](../任务数据适配/README.md)导出。物理场景参数及原始CSV继续沿用v4。

## 样例配置

- 10个固定场景，8种机械臂，源数据19,960行。
- 每场景抽取8条支持记录、4条查询记录，各使用不同的姿态近邻组。
- 每场景生成6种信息可用版本，共60个任务。不同版本共用支持与查询记录，仅改变可选输入的可用性。
- 场景划分7／1／1／1，分别产生42／6／6／6个任务；本例用于接口核查，正式数据按独立场景扩量。
- 任务种子与划分种子均为20261117，mixed的各层遮挡决策概率为0.5。

## 查看文件

| 文件 | 内容 |
|---|---|
| [example_position_only.json](../../../docs/protocol/SERVER_ARTIFACTS.md#artifact-02115d534fa1) | 一个完整的现场典型缺失任务，排版展开，便于查看空位、输入与标签 |
| [schema.json](schema.json) | 字段布局、单位和语义 |
| [manifest.json](manifest.json) | 配置、场景划分、源指纹、产物指纹和导出校验 |
| [train.jsonl](../../../docs/protocol/SERVER_ARTIFACTS.md#artifact-761f4ee66a94) | 训练侧42个任务 |
| [development.jsonl](../../../docs/protocol/SERVER_ARTIFACTS.md#artifact-49b643efdd1d) | 开发侧6个任务 |
| [calibration.jsonl](../../../docs/protocol/SERVER_ARTIFACTS.md#artifact-c00a3113b344) | 校准侧6个任务 |
| [test.jsonl](../../../docs/protocol/SERVER_ARTIFACTS.md#artifact-e12fabc8c21b) | 测试侧6个任务 |
| [adapter_validation.json](adapter_validation.json) | 独立适配校验结果 |

每行任务的inputs供模型读取，targets供监督／评价，metadata供复现与审计。来源参数的补全真值保存在targets中，模型推断结果另按当前输出接口返回。

## 本次验证

导出器检查了全部19,960行源数据；独立核查了60任务中的480条支持输入和240条查询标签。通过空位与掩码、来源贡献均值、输入分区、近邻组分离、跨模式记录一致及复现检查。

另外在临时目录验证了8条支持记录／4个支持姿态的多负载采样，以及更改任务种子时保持场景划分。27个原v4的CSV、JSON和Python源文件，以及11个原始实测资产的指纹保持一致。此次检查针对数据适配，模型训练和实机性能由后续实验评价。
