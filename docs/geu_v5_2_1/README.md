# G/E/R v5.2.1 参数设计审查

**审查结论 B。** 中档候选已经在三个型号的受限数值实验中完成技术验证，可以提交负责人选择。79 个代表的资产尺寸已盘点，面向全部代表的实际工具、载荷、碰撞及关键物理属性仍有缺口。全量生产保持 **BLOCKED**。本目录保留方案、源码、逐型号数字、失败诊断和指标。

|审查问题|入口|
|---|---|
|负责人应批准什么、仍缺什么|[中文总结](final_review.md) · [待补事项](unresolved_parameters.md)|
|每台机器的尺度、每个参数的含义|[79 台逐型号清单](asset_measurement_summary.csv) · [30 维 G 映射](g_parameter_scale_mapping.csv) · [尺度验证](geometry_scale_report.md)|
|服务器原始测量依据|[79 台输入交叉核验](original_usd_crosscheck.csv) · [网格及驱动原始测量](usd_geometry_drive.jsonl.gz) · [刚体质量、质心及惯量](usd_physical_attributes.jsonl.gz)|
|可审查的候选数值与适用域|[参数设计](parameter_distribution_design.md) · [参数总表](parameter_inventory.csv) · [候选范围](parameter_distribution_candidates.csv) · [证据注册表](parameter_evidence_registry.csv) · [79 台六轴刚度候选范围](elastic_candidate_ranges.csv) · [额定载荷补查](payload_supplement.md) · [单位](parameter_unit_audit.md)|
|三种来源在什么条件下可见|[预设试验](parameter_sensitivity_plan.md) · [七种来源组合及分位数](parameter_sensitivity_results.csv) · [静力和误差平衡](source_balance_analysis.md)|
|同场协议与数学验证|[实验 A](same_field_support_query_protocol.md) · [936 组实测](same_field_support_query_fixture.csv) · [同场验证](same_field_validation_report.md) · [六轴 ARD](ard_axis_validation.md) · [核矩阵稳定性](kernel_conditioning_report.md)|
|审查状态和复跑|[机器协议](generation_parameter_protocol.json) · [回归结果](regression_test_report.md) · [复现方法](reproduction.md) · [文件 SHA-256](artifact_sha256.txt)|

历史版本的程序、报告和资产别名映射在相邻版本目录。新数值入口只为候选验证服务。[v5.2](../geu_v5_2/README.md)

