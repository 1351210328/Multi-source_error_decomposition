# 统一虚拟开发面板的补全比较

表内按隐藏参数的真值槽位汇总，旋转四元数计为一个姿态，误差单位为度。每行覆盖率以同类型全部缺失真值为分母，RMSE以实际返回 imputed 的槽位为分母。不同方法可能补全不同的子集，需将覆盖与误差成对解释。直接总误差网络没有补全头。真实开发只评分实测总位置。

| 方法 | 隐藏字段 | 覆盖率 | 补全子集RMSE | 单位 |
|---|---|---:|---:|---|
| strict_growth_2500_set_parts_s17 | installation_translation_mm | 100.0% | 2.0408 | mm |
| strict_growth_2500_set_parts_s17 | installation_rotation_wxyz | 100.0% | 0.092535 | deg |
| strict_growth_2500_set_parts_s17 | joint_offset_deg | 100.0% | 0.043228 | deg |
| strict_growth_2500_set_parts_s17 | joint_compliance_rad_per_nm | 100.0% | 1.7402e-05 | rad/(N*m) |
| strict_growth_2500_set_parts_s17 | mass_kg | 99.2% | 17.557 | kg |
| strict_growth_2500_set_parts_s17 | com_flange_mm | 99.3% | 0.59747 | mm |
| strict_growth_2500_v009_s17 | installation_translation_mm | 50.0% | 0.70043 | mm |
| strict_growth_2500_v009_s17 | installation_rotation_wxyz | 2.3% | 0.014111 | deg |
| strict_growth_2500_v009_s17 | joint_offset_deg | 80.4% | 0.018679 | deg |
| strict_growth_2500_v009_s17 | joint_compliance_rad_per_nm | 29.1% | 1.2338e-05 | rad/(N*m) |
| strict_growth_2500_v009_s17 | mass_kg | 42.8% | 15.128 | kg |
| strict_growth_2500_v009_s17 | com_flange_mm | 92.1% | 3.5719 | mm |
| strict_growth_2500_v012_s17 | installation_translation_mm | 50.0% | 0.68512 | mm |
| strict_growth_2500_v012_s17 | installation_rotation_wxyz | 2.3% | 0.014287 | deg |
| strict_growth_2500_v012_s17 | joint_offset_deg | 80.4% | 0.01874 | deg |
| strict_growth_2500_v012_s17 | joint_compliance_rad_per_nm | 29.6% | 1.2687e-05 | rad/(N*m) |
| strict_growth_2500_v012_s17 | mass_kg | 43.3% | 14.268 | kg |
| strict_growth_2500_v012_s17 | com_flange_mm | 87.7% | 4.3054 | mm |
