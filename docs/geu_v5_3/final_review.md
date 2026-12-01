# v5.3 最终执行报告

## 执行摘要

v5.3 完成了真实机器人 CSV 的实际读取和统计、V9 派生评估记录审计、真实到虚拟型号映射、G/E/R 参数搜索、R 长相关和弱尺寸缩放、12 安装扩大验证及正式生产门禁更新。真实数据支持位置误差量级参考，不能单独识别三个误差来源。结果为 B。

## 任务矩阵

|任务|结果|证据|状态|
|---|---|---|---|
|真实数据审查|10 个原始 CSV，1 个 V9 派生评估记录|real_dataset_inventory.csv、real_error_statistics.csv|PASS|
|型号匹配|UR5 可对应 UR5 USD；KUKA 多数为后缀不完全匹配|real_to_virtual_robot_mapping.csv|PASS，部分匹配|
|G 定标|α=0.000275，β=0.0001 rad，79 台统一局部尺度|parameter_calibration_results.csv、cross_robot_parameter_mapping.csv|TECHNICALLY_VALIDATED|
|E 定标|dref=0.00118 rad，65 台可条件计算，14 台阻断|elastic_candidate_ranges.csv、expanded_validation_results.csv|PARTIAL|
|R 定标|长相关、σp=0.22 mm、γ=0.15、旋转 0.0001 rad|r_v53.py、v53_bounded_validation.csv|TECHNICALLY_VALIDATED SYNTHETIC|
|来源比例|12 安装 R=19.86%，等权预测 R=22.36%|source_ratio_analysis.csv|PASS，允许自然波动|
|扩大验证|12 安装、86,400 条观测、全量 79 台低成本预检|v53_bounded_validation.csv|PASS，范围受限|
|正式生产|不具备独立实测、物理资格或负责人授权|production_readiness.json|BLOCKED|

## 真实量级与定标冲突

UR5 RMS 2.469 mm 与本轮 UR5e 代理小批约 0.62–0.74 mm 不同。KR210 R2700-2 的 7.555 mm 与 KR210 R3100 的 0.819–0.897 mm 也不能由同一个后缀无关的尺度规律解释。缺少统一负载、工具、姿态和重复身份后，继续把所有数据压到一个虚拟 RMS 会制造虚假精度。v5.3 采用真实数据约束候选范围和风险，而不是声称已经完成硬件分解标定。

## 来源比例

R 的实际 TCP 位置能量在 12 个新安装上的平均值为 19.86%。这是由统一参数分布自然产生，单安装比例没有被强制为 20%。候选参数的等权来源目标为 G 33.13%、E 44.51%、R 22.36%。姿态比例只作为诊断，真实数据没有实测姿态，所以不作为定标条件。

## 科学边界

增加真实 XYZ 行数不能恢复真实姿态 R、负载变化 E 或 G/E/R 唯一分解。需要独立采集批次、同一构型的多次到位、实测姿态、工具和负载注册，才能估计六维重复场和区分测量噪声。V9 评估结果不能替代这类采集。

## 最终准入结论

G/E/R 数学结构、长核 R、弱尺寸映射、参数采样规则和小批验证可以提交负责人审批。正式参数冻结和全量生产仍需负责人签收、补充实测证据、14 台资产阻断处理、独立验证批次和单独的全量生产授权。没有启动正式生产。
