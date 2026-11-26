from pathlib import Path
root=Path.cwd()
p=root/"README.md"
s=p.read_text()
old="scripts/network_python inference/predict.py --checkpoint runs/v005_joint_genshin_seed71/best.pt --input inference/checks/public_position_only.json"
new='model_dir=$(scripts/network_python -c \'import json; print(json.load(open("deployment/selected.json"))["directory"])\')\nscripts/network_python "$model_dir/predict.py" --checkpoint "$model_dir/best.pt" --input "$model_dir/example.json"'
if s.count(old)!=1:raise ValueError("README context changed")
s=s.replace(old,new).replace("上述命令演示公开接口。将 checkpoint 换成已经冻结的分解模型即可使用其他版本。","正式选模与打包完成后，上述命令运行已选部署包的公开示例。把最后一个路径换为同结构现场输入即可预测。")
tag="## 数据入口"
s=s.replace(tag,"[现场采集与缺失输入验证](experiments/public_metadata_v1/README.md)涵盖有值零、类别与缺失占位、独立重复、输入检查及真实开发数据的逐值身份核查。正式结果与[相同初始化的规模对照](reports/scale_development/README.md)在全部候选完成后发布。\n\n"+tag)
p.write_text(s)
p=root/"reports/audited_progress.md"
with p.open("a") as f:f.write("\n[现场采集字段的独立复验](../experiments/public_metadata_v1/README.md)记录了三个候选结构在288个虚拟开发任务和60个真实开发任务的逐项身份、96个跨类别受控模拟任务及59个入口案例。现场采集与质量标签可以原样提供、标记缺失、或在有独立重复证据时影响支持观测的权重。\n")

