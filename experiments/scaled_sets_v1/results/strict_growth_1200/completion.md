# 统一虚拟开发面板的补全比较

表内按隐藏参数的真值槽位汇总，旋转四元数计为一个姿态，误差单位为度。每行覆盖率以同类型全部缺失真值为分母，RMSE以实际返回 imputed 的槽位为分母。不同方法可能补全不同的子集，需将覆盖与误差成对解释。直接总误差网络没有补全头。真实开发只评分实测总位置。

| 方法 | 隐藏字段 | 覆盖率 | 补全子集RMSE | 单位 |
|---|---|---:|---:|---|
| strict_growth_1200_set_parts_s17 | installation_translation_mm | 100.0% | 1.9831 | mm |
| strict_growth_1200_set_parts_s17 | installation_rotation_wxyz | 100.0% | 0.094597 | deg |
| strict_growth_1200_set_parts_s17 | joint_offset_deg | 100.0% | 0.04168 | deg |
| strict_growth_1200_set_parts_s17 | joint_compliance_rad_per_nm | 100.0% | 1.6271e-05 | rad/(N*m) |
| strict_growth_1200_set_parts_s17 | mass_kg | 99.2% | 18.651 | kg |
| strict_growth_1200_set_parts_s17 | com_flange_mm | 99.3% | 0.981 | mm |
| strict_growth_1200_v009_s17 | installation_translation_mm | 50.0% | 0.69605 | mm |
| strict_growth_1200_v009_s17 | installation_rotation_wxyz | 2.3% | 0.014487 | deg |
| strict_growth_1200_v009_s17 | joint_offset_deg | 80.4% | 0.018977 | deg |
| strict_growth_1200_v009_s17 | joint_compliance_rad_per_nm | 29.2% | 1.3436e-05 | rad/(N*m) |
| strict_growth_1200_v009_s17 | mass_kg | 38.7% | 22.088 | kg |
| strict_growth_1200_v009_s17 | com_flange_mm | 93.9% | 1.384 | mm |
| strict_growth_1200_v012_s17 | installation_translation_mm | 50.0% | 0.66096 | mm |
| strict_growth_1200_v012_s17 | installation_rotation_wxyz | 2.3% | 0.013454 | deg |
| strict_growth_1200_v012_s17 | joint_offset_deg | 80.4% | 0.018361 | deg |
| strict_growth_1200_v012_s17 | joint_compliance_rad_per_nm | 29.6% | 1.5142e-05 | rad/(N*m) |
| strict_growth_1200_v012_s17 | mass_kg | 44.0% | 14.597 | kg |
| strict_growth_1200_v012_s17 | com_flange_mm | 86.6% | 5.2814 | mm |
