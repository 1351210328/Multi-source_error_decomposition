# 多机械臂固定场景的位姿误差分解

## V8、V9 与本地研究资料

- [V9 候选方法、测评与复现](V9/README.md)
- [V8 实现、权重与实验](V8/README.md)
- [本地解释性资料](docs/本地研究资料/README.md)
- [本次快照的内容与数据获取说明](docs/发布范围.md)

在大量固定安装实例上训练同一组参数。部署时用同场景少量支持观测预测新工况的位置和姿态总误差、安装及关节固定偏差和负载响应与未知项的贡献，返回指定缺失参数的补全状态。网络只读任务的 `inputs`。当前各候选和训练权重保存在下列目录。正式结论以独立验收的数据、冻结模型和锁定评估工件为准。

## 当前世界坐标系四来源单轴预测模型

正式门限为在 ±0.158004 mm 内命中四来源所有位置单轴预测的 70%。完整测试结果、保留的总误差精度及跨生成规律检验见 [V7 验收报告](experiments/marginal_hits_v7/RESULTS.md)。当前模型入口见 [active_world_model.json](manifests/active_world_model.json)。

V7 已在四套项目实机记录和第三方 KR300 两个工作区复测，见[实机总位置与换载响应回放](experiments/marginal_hits_v7/real_validation/RESULTS.md)。

## V6 世界坐标误差来源识别实验

固定阈值和逐条冻结总预测的研究版本见[来源识别与独立测试](experiments/source_identification_v6/RESULTS.md)。当前模型的公开入口在 [active_world_model.json](manifests/active_world_model.json)。

## 前一阶段的固定容差误差分解实验

固定位置和姿态容差由优化前模型的开发集总残差向量长度均值乘 20% 得到。结果、适用条件和可复现权重见[固定容差测试报告](experiments/fixed_tolerance_v5/RESULTS.md)，正式研究入口见 [active_world_model.json](manifests/active_world_model.json)。

## 前一阶段的世界坐标基准实验

新实验统一从固定工位世界坐标数据入口取数。标准集合为 43 个型号、4,300 个安装、8,599,705 条不同观测。公开预测、6 档支持预算、分量校准训练、427 个测试安装的结果及可复算协议见[世界坐标模型与实验](experiments/world_sources_v4/README.md)。数据入口见 [active_world_dataset.json](manifests/active_world_dataset.json)，现用研究权重见 [release.json](experiments/world_sources_v4/release.json)。服务器模型计算使用 genshin 环境。

## 历史冻结验证与部署（839 个训练安装）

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

## 当前交付入口

[已完成的开发结果](reports/audited_progress.md)汇总了逐来源与实机误差。[最终验证登记](experiments/final_protocol_v1/PROTOCOL.md)记录选模、完整测试、独立新安装以及正式实机指标的不同用途。数据冻结详见[物理交付核对](production/strict_v1/freeze_audit_v1/物理交付与最终实验登记核对.md)。

训练与评分使用 [genshin 环境记录](manifests/genshin_network_environment.json)。每次训练的代码快照、事件日志、选定步骤与权重保存在相应的 runs 目录，[最终运行索引](audit/training_registry_final.csv)可查到具体路径。正式成绩保存在 reports/final_release/结果.md，deployment/selected.json 指向包含模型、公开字段推理程序及可运行示例的独立部署包。

## 在实验室服务器运行

工作目录为 `/mnt/sda/ubuntu/isaac-sim-development/Multi-source_error_decomposition`。网络统一使用 `scripts/network_python`，指向 `/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python`。训练、评分、推断都可以用这个入口。原生 Isaac/PhysX 执行器另有启动依赖。早期开发运行的解释器保存在各自的来源记录中。

```bash
cd /mnt/sda/ubuntu/isaac-sim-development/Multi-source_error_decomposition
model_dir=$(scripts/network_python -c 'import json; print(json.load(open("deployment/selected.json"))["directory"])')
scripts/network_python "$model_dir/predict.py" --checkpoint "$model_dir/best.pt" --input "$model_dir/example.json"
```

上述命令运行已选部署包的公开示例。把最后一个路径换为同结构现场输入即可预测。默认从相邻 `code/` 加载与权重配套的类及依赖。推断输出保留查询顺序、坐标系、负载组和每项的物理单位，补全字段附原观测掩码以及已提供、估计或未解决状态。原始现场文件需先统一机器人关节定义、工具、单位和输出坐标。一次部署调用可处理任意数量的查询点，新支持点只改变当前场景的条件推断。

[现场采集与缺失输入验证](experiments/public_metadata_v1/README.md)涵盖有值零、类别与缺失占位、独立重复、输入检查及真实开发数据的逐值身份核查。[可选关节反馈](experiments/public_feedback_v1/README.md)给出反馈为已知零差、部分轴可见、存在独立重复或信息不足时的实际行为。正式结果与[相同初始化的规模对照](reports/scale_development/README.md)已发布。

## 数据入口

| 目录 | 用途 |
|---|---|
| `sources/` | 项目的研究设计、任务适配、v4样例、实测CSV和第一篇论文。清单见 `manifests/source_sha256.txt`。 |
| `production/strict_v1/` | 有独立碰撞复核的物理场景。正式读取 `dataset_index.jsonl` 中 `final_eligible` 和 `verified_collision` 均为真的记录。 |
| `production/strict_v1/base_views_v2/` | 每个实际基座系视图的16状态重算、逐项均值和单次观测。相同固定安装父ID保持相同划分。 |
| `production/nominal_native/` | 由原生探测验证的公开零位轴、轴上一点及零位TCP。这里的参数只描述名义机器人。 |
| `production/receipts/` | 早期开发生成记录。原生反事实和回放与后续独立几何复核是不同的验收项目。 |
| `evaluation/` | 真实四机型索引、参考方法、实机开发与冻结评估协议。详见 `evaluation/README.md`。 |

仿真条件均值与单次带噪观测分别保存；生成种子、来源标签、被遮挡真值和物理身份只用于监督、分组或审计。场景系中的已知三来源用八种开关组合平均分摊交互，未知场在末端附加。实际基座系对十六种状态分别换算，处理了安装倾斜与重力及未知场向量的交互。

## 数学与代码版本

| 位置 | 实现和证据 |
|---|---|
| `versions/v001/` | 可变支持集、局部物理灵敏度、已知参数保持与带掩码的高斯条件推断。 |
| `versions/v002/` | 局部空间螺旋重演、负载静力迭代、三已知来源平均边际归因与连接扰动。 |
| `versions/v003/` | 基于观测证据混合不同残差先验的独立试验。 |
| `versions/v004/` | 由原生零位螺旋轴构造跨机器人运动学，连接扰动与重力切空间。 |
| `versions/v005/` | 稳健条件残差、实际基座归因与联合局部秩分析。数学与数值检查见 DESIGN.md 和 frame_tests.json。 |
| `versions/v006/` | 利用同场景支持点的构型分组交叉验证，融合直接几何与机理残差预测。推导包含固定权重部署成本和分量歧义。 |
| `versions/v007/` | 公开运动学位置与指令位置之差的消融。受控改变指令参考时可检验该专家，原生目标一致时自动关闭。 |
| `versions/v008/` | 位置、旋转、负载组和可学习表示的正半定混合核，用于未知条件均值；推导见 KERNEL_DERIVATION.md。 |
| `versions/b001_set/` | 直接集合条件总量网络及可选分量预测基线。 |

各运行在 `runs/<运行名>/` 保存实际代码快照、物理划分、参数配置、逐步训练与开发日志、优选权重和最终权重。正式比较引用快照及哈希。向历史版本增加统计工具不改变已有运行记录。模型开发会参考真实开发集来选择结构和评估迁移；神经网络权重的主训练使用虚拟数据。现场微调与从头拟合另作对照。

## 当前严格实验

训练划分审计、受影响的旧结果与干净重训名单见 [审计记录](audit/README.md)。完整参数场景的等变剩余估计见 [v010](versions/v010/DESIGN.md)，同姿态负载对比见 [v011](versions/v011)，两者结合及质量可区分条件推导见 [v012](versions/v012/DESIGN.md)。v012 对不同支持排列使用规范顺序进行浮点运算，并且仅对有效数据能够约束的质量公开给出补全值。

## 实验复现

```bash
scripts/network_python experiments/v001/cohort.py --strict --require-base --protocol scene --output manifests/my_scene_cohort.json
scripts/network_python experiments/v001/train_protocol.py --source versions/v008 --cohort manifests/my_scene_cohort.json --run my_scene_run --steps 2000 --seed 41 --fixed-direct
scripts/network_python experiments/v001/virtual_eval.py --cohort manifests/my_scene_cohort.json --checkpoint runs/my_scene_run/best.pt --output experiments/results/my_scene_dev --frames scene actual_base
```

已有输出目录受保护，可以选择新运行名。实验数据池按独立物理身份划分。同机型新安装、未见型号与相同运动学签名组、未见家族、整品牌留出、柔顺范围留出各有独立清单；涉及新结构的实验从相应训练分区独立初始化。`--region` 评价从同场景较低工作空间区域向上四分位区域的外推。`--periodic-std` 可以引入开发训练未用的周期关节未知场进行机制检验。

实验得分分别列出总位置向量RMSE和分轴指标、姿态测地角、各来源贡献误差及其真实量级、错误抵消、补全覆盖与已估字段的误差。模型比较共用支持／查询和种子，先按安装场景、再按机型汇总。实机原始CSV主要支持位置总量评分。第一篇的绝对误差水平和相同支持预算下的重建GTPN并列报告。真实已知负载的针对性实验需要实物复测，配对比较两种负载下的总量预测差。

`experiments/v001/identifiability.py` 构造绕第一关节轴的安装偏移与第一关节固定偏差两种解析状态。在相关参数被遮挡时二者的整个公开输入字节相同，各来源标签不同。该实验同时量化总量误差和分量恢复的不可消除下界；恢复已知安装或关节参数后再次分别测量。
