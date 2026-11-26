# 固定工作站世界坐标数据

活动数据位于 `physical/<collection>`。每个物理场景都有原始 CSV、场景配置、生成凭据、数值缓存与缓存凭据，并关联本集合的机器人模型和名义运动学。清单 `world_manifest.jsonl` 逐场景登记数据角色、来源、原始行数和 SHA-256。首次建立清单时按单个文件投影，核验程序逐个复制并原子替换；通过核验后，所有活动数据文件均为物理独立副本。历史目录保留原件及旧实验记录。

## 坐标定义

世界原点及三轴由工位固定。场景文件中 `scene_frame.datum=workstation`；既有生成器和任务对象的 `output_frame=scene` 表示这个世界系。箱体、支架与机械臂初始布置可能让名义基座具有非零世界位姿，原始场景配置记录这项几何。名义 TCP 由名义安装位姿与指令关节角确定；实际 TCP 由含安装偏移的机构给出。位置误差等于世界系实际位置减去名义位置；姿态误差以度为单位，取世界系旋转向量 Log(R_actual R_nominalᵀ)。安装偏移保留对 TCP 的影响。指令关节角及法兰系下的负载质心分别按其物理定义保存。

源分量顺序为安装、关节偏置、负载响应、未知项。原始 CSV 中各观测分量相加对应该次观测的总量。模型默认位置分量监督使用未知项的条件均值，其和对应总误差的条件均值。核验程序另用单次未知项检验原始观测闭合。分量相加的一致性只验证坐标与标签计算。

## 数据入口

- `world_data.scene_ids(split)` 仅列标准 4,300 场景。按已冻结的场景划分训练 3,013、开发 433、校准 427、测试 427。
- `world_data.open_scene(physical_id, expected_split)` 打开标准场景。传入预期分区可发现跨分区取数。新预算代码可用 `world_data.episode_class(physical_id)` 构建支持、查询集合。
- `world_data.open_supplement(physical_id, collection, role)` 仅接受明确指定的附加集合及记录角色。`paired` 有 169 个训练、114 个开发、130 个盲测干预场景；`fresh` 的 24 个场景是新盲测干预的父场景。历史干预集合 `historical_e2` 有 9 个开发、24 个测试和 1 个未进入冻结评估清单的存档场景。`legacy` 的 633 个与 `strict_pilot` 的 5 个只计存档。统计标准总体时沿用 4,300 个物理场景的分母。
- 项目内四台旧实机及公开 KR300 的资料由 `real_admission.json` 逐项记录。它们目前用于历史基座坐标研究对照。新世界实验如要使用这些记录，需要实测与理论 TCP 的世界配准依据。

## 复核

在服务器项目根目录运行 `scripts/network_python experiments/world_sources_v4/data/make_inventory.py` 生成清单，再运行 `scripts/network_python experiments/world_sources_v4/data/verify_world.py`。脚本使用 genshin 环境。通过后 `world_validation.json` 汇总逐集合记录数、分区、几何文件指纹、每项最大误差和世界配准情况。原始 CSV 与模型缓存逐文件比对 SHA-256，缓存中每一行检查位置差、姿态差、四个已实现观测分量及四元数模长。

服务器项目根目录的 `manifests/active_world_dataset.json` 登记活动数据入口。正式推理使用 `experiments/world_sources_v4/predict_world.py`，其校验权重的指纹与 `release.json` 一致。运行 `scripts/network_python experiments/world_sources_v4/data/check_entry.py`，可复核训练采样器取得同一个活动数据集、正式接口在 8 和 256 条支持记录下预测总量与各分量、以及显式基座输入的拒绝处理。可复核的记录保存在 `entry_verification.json`。
