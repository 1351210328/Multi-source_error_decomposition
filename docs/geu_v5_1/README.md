# G/E/U v5.1 定向修订

基准是 [v5 审查提交 3ad9551](https://github.com/1351210328/Multi-source_error_decomposition/commit/3ad9551c14c3412af4dea58e868103967c72750d)。本目录记录增量审查。实现延用 ../geu_v5 中的资产读取、静力及 SE(3) 模块；[v5 原始报告](../geu_v5/REPORT.md) 与原有验证证据保持原样。

**结论 B。** 可以冻结修订后的数学规则、配置层级和测试契约。逐型号物理真实性、生产部署及负责人授权仍需完成。本轮没有启动全量生成。

| 审查入口 | 证据 |
| --- | --- |
| [综合结论和完成矩阵](final_review.md) | [设计变更](design_delta.md) |
| [重力矩、真实刚体与静力对照](gravity_validation.md) | [753 条刚体记录](gravity_mass_audit.csv) · [数值与 PhysX 对比](gravity_validation.json) |
| 同 FK 多物理配置 | [96 项配置映射](physical_profile_mapping.csv) |
| [400 构型及小批结果](bounded_validation_report.md) | [逐安装配额](configuration_sampling_audit.csv) · [79 个代表预检](sampling_precheck_79.csv) |
| [可辨识性与零空间](identifiability_analysis.md) | [响应矩阵摘要](identifiability_metrics.csv) · [79 个代表低成本秩扫描](rank_precheck_79.csv) |
| [重复观测支持](repeat_support_protocol.md) | [13 档实际预算记录](repeat_support_fixture.csv) |
| [物理证据与缺口](unresolved_evidence.md) | [证据分级台账](parameter_evidence.csv) |
| [准入结论和规则](production_readiness.md) | [状态清单](production_readiness.json) |
| [回归测试](regression_test_report.md) | [复现命令与校验](reproduction.md) |

