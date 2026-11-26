# 统一虚拟开发面板的补全比较

表内按隐藏参数的真值槽位汇总，旋转四元数计为一个姿态，误差单位为度。每行覆盖率以同类型全部缺失真值为分母，RMSE以实际返回 imputed 的槽位为分母。不同方法可能补全不同的子集，需将覆盖与误差成对解释。直接总误差网络没有补全头。真实开发只评分实测总位置。

| 方法 | 隐藏字段 | 覆盖率 | 补全子集RMSE | 单位 |
|---|---|---:|---:|---|
| strict_standard_set_parts_s17 | installation_translation_mm | 100.0% | 1.8902 | mm |
| strict_standard_set_parts_s17 | installation_rotation_wxyz | 100.0% | 0.087498 | deg |
| strict_standard_set_parts_s17 | joint_offset_deg | 100.0% | 0.041381 | deg |
| strict_standard_set_parts_s17 | joint_compliance_rad_per_nm | 100.0% | 1.5351e-05 | rad/(N*m) |
| strict_standard_set_parts_s17 | mass_kg | 99.2% | 17.593 | kg |
| strict_standard_set_parts_s17 | com_flange_mm | 99.3% | 0.51823 | mm |
| strict_standard_v009_s17 | installation_translation_mm | 50.0% | 0.65344 | mm |
| strict_standard_v009_s17 | installation_rotation_wxyz | 2.3% | 0.014338 | deg |
| strict_standard_v009_s17 | joint_offset_deg | 80.4% | 0.017405 | deg |
| strict_standard_v009_s17 | joint_compliance_rad_per_nm | 29.4% | 1.1798e-05 | rad/(N*m) |
| strict_standard_v009_s17 | mass_kg | 41.8% | 14.547 | kg |
| strict_standard_v009_s17 | com_flange_mm | 93.6% | 3.2586 | mm |
| strict_standard_v012_s17 | installation_translation_mm | 50.0% | 0.64788 | mm |
| strict_standard_v012_s17 | installation_rotation_wxyz | 2.3% | 0.01397 | deg |
| strict_standard_v012_s17 | joint_offset_deg | 80.4% | 0.017292 | deg |
| strict_standard_v012_s17 | joint_compliance_rad_per_nm | 29.0% | 1.1811e-05 | rad/(N*m) |
| strict_standard_v012_s17 | mass_kg | 43.0% | 12.166 | kg |
| strict_standard_v012_s17 | com_flange_mm | 88.1% | 1.5922 | mm |
