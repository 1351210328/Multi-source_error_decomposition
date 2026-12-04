# 本次正式生产三端归档说明

本地完整Git工作区：`E:\1\MyPaper\第二项工作\项目代码`。服务器完整数据：`/home/ubuntu/robot_research/Multi-source_error_decomposition/datasets/generated/ger_v5_3_2_formal_20261202_ce928a52`。GitHub分支：`production/ger-v5.3.2-20261202`，Draft PR #9。

生产固定提交 `494b812b004a4e17d77857bf544b916c7cc5687a`；完整并行审计提交 `77f2bbd8b4ef62100d8aa76c681049adae909f83`。两者均有完整不可变服务器release、本地Git历史及GitHub发布记录。归档提交以本报告所在Commit和PR #9 head为准；最终部署后逐文件三端校验回执保留在本地 `manifests/20261202_production/`，最终SHA和核验结果同步写入PR正文，避免提交自引用SHA。

本轮最终白名单同步31个轻量文件、10,856,125字节，全部逐文件SHA-256一致；前面的启动和诊断摘要已另行同步。完整分片38,994个、17,229,455,365字节以及原始数据、历史仿真、模型检查点均未回传。

31份最终回传物包括13段安装清单（完整13,000计划键，12,998 VERIFIED、2 MISSING）、65型号统计、划分统计、参数映射、异常记录与审计报告。本地清单复算确认65模型、57结构、53 ID/12 OOD覆盖；没有把缺失安装计为零误差或从计划清单删除。

[传输核验回执](../../manifests/20261202_production/final_reports_sync.json)；[本地链接/文件校验](../../manifests/20261202_production/local_closeout_validation.json)；[存储安全记录](data_storage_safety_summary.json)。本次操作没有写入或清理V8/V9、原始数据及历史资产目录。最终检查只确认这些历史目录存在及执行范围，不冒称又完成了一次历史数据全量哈希扫描。

数学实现、原始冻结协议和65型清单相对基准 `b1a8c5c254b0ec9bcf86fad6982e0ed9e5d99630` 无Git差异。批准配置仅追加本次授权记录和授权布尔；实际参数及协方差逐字段一致。生产与后续工具版本分别记录，不把归档文档提交误写成数据生成版本。

正式数据的整体状态为 **INCOMPLETE**，2个采样失败槽按负责人决定保留待审查，未重试。GitHub归档与三端代码校验通过不能替代这个数据完整性结论。
