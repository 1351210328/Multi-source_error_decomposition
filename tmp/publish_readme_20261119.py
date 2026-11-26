from pathlib import Path
import json
root=Path.cwd()
p=root/"README.md";s=p.read_text()
tag="## 当前交付入口"
publication=root/"reports/final_release/receipt.json"
result=json.loads(publication.read_bytes())
if result["historical_markers_met"]!=4 or result["paired_ensemble_markers_met"]!=4:raise ValueError("Unexpected final comparisons")
summary="""## 冻结验证与部署

最终模型为 `strict_growth_1200_v012_s41`。它在43个型号、839个训练安装上完成4,200步优化，实际读取239,696条不同支持或查询记录，其中128,923条用于查询监督。项目全部标准物理数据包含4,300个安装和8,599,705条观测，覆盖8个品牌。独立仿真评估了427个安装、105,680项任务，其中175个此前未出现的安装用于主要结论。

四台实机各提供64条支持记录。UR5、KR210-R2700-2、KR210-R3100、KR240-R3330的冻结测试三轴宏平均绝对误差分别为0.18767、0.05958、0.13377和0.13849 mm，四项均处于第一篇历史点参考加10%的预设工作范围内。较强的几何基线分别为0.18749、0.05958、0.13480和0.13810 mm。一次部署向所有机器人应用同一份权重。

在175个新安装、工作站系、64条仅位置支持下，安装、关节零偏、负载、未知场的位置贡献RMSE依次为1.0909、0.4729、0.4132和1.2483 mm。总位置为0.8475 mm，姿态测地误差为0.0633°。仿真的未知项按生成规范只向位置加误差。历史实机的逐来源和末端姿态仍缺独立真值。

- [冻结验证及主图](reports/final_release/结果.md)
- [不同支持预算的真实表现](reports/real_support_budgets/README.md)
- [完整信息、稀疏观测及同安装来源基线](reports/final_component_review/README.md)
- [同初始化的训练规模对照](reports/scale_development/README.md)
- [数学推导与结构](versions/v012/DESIGN.md)
- [部署使用说明和实际输入示例](deployment/strict_growth_1200_v012_s41/使用说明.md)
- [全部80个实机任务的部署输出逐位复验](experiments/public_metadata_v1/real_release/verified/finished.json)

"""
if s.count(tag)!=1:raise ValueError("README heading changed")
s=s.replace(tag,summary+tag)
s=s.replace("正式验证完成后，reports/final_release/结果.md 给出冻结成绩，deployment/selected.json 指向包含模型、公开字段推理程序及可运行示例的独立部署包。","正式成绩保存在 reports/final_release/结果.md，deployment/selected.json 指向包含模型、公开字段推理程序及可运行示例的独立部署包。")
s=s.replace("正式选模与打包完成后，上述命令运行已选部署包的公开示例。","上述命令运行已选部署包的公开示例。")
s=s.replace("在全部候选完成后发布。","已发布。")
s=s.replace("[运行索引](audit/training_registry_progress.csv)","[最终运行索引](audit/training_registry_final.csv)")
p.write_text(s)

