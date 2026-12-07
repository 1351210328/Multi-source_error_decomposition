# 第一阶段 B/E/G 正式竞争计划

| 项目 | 执行口径 |
|---|---|
| 任务 | B Deep Sets、E Set Transformer、G Physics-guided GNN 各一次，种子 17 |
| 输入 | 每个安装固定 512 条首轮 prefix 支持、full 视图、两折，A/B 分别评分 |
| 数据 | Train 7,419；合并 Validation 2,120；监控从后者固定取 424 |
| 概率 | 封存的 GP v4 K1+A2，重复共享系数 0.3。每个 Epoch 生成对应权重的 Train-only X6a 方案 C 统计 |
| 更新 | 主模型用全 Train，三个补集影子各用 4,946。沿用来源监督、冻结配置、AdamW、batch 4、梯度裁剪 2 和 60 轮上限 |
| 配置 | B 宽 128、LR 0.001；E 宽 96、LR 0.001、两层 ISAB；G 宽 96、LR 0.0001、三层消息传递。各自配置文件与 v4 签封的 SHA 保持一致 |
| 排程 | B/E 资源就绪即并行；B 完整 V1 冻结之后 G 才可竞争一张空闲卡 |
| 权限 | TRAINING_AUTHORIZATION=PENDING_OWNER_APPROVAL，TEST_AUTHORIZATION=FALSE |

每轮记录损失、梯度、学习率、资源、用时、四个权重摘要、折外统计以及 424 安装监控。每五轮对 2,120 个安装完整评分；中间轮沿用监控触发规则。15 轮最短观察，连续三次常规完整 V1 无有效改进后早停。对保留 Epoch 的可用邻轮和末轮执行完整复核。监控面板仅触发候选。[训练入口](../../src/model_competition/phase1.py) · [选择规则](../../src/model_competition/selection.py)

以同安装、同预算、同视图的最终完整 V1 比较。14 个坐标包括 G/E 各自平移和旋转 NRMSE，以及 A/B 各五项位置、旋转、R 平移、R 旋转和联合 NLL。报告同时保存区间宽度、覆盖率。按型号分层的 2,000 次安装级配对 Bootstrap 给出 95% 区间与同时保护带；同时报告经验前沿和统计保留集。只有两者都指向同一唯一候选才自动冻结权重、GP、X6a 统计与推理配置；其余情况提交负责人裁决。历史 13 档和三种子的平均排名不参与本轮决策。

队列随比较报告结束。历史多种子、多预算、完整 X6b、消融、V2/V3/V4 以及真实机器人实验均未排入此队列。中断的手动运行及其 B 主折检查点保留在 `ger_phase1_seed17_512_v4_20261207_01`；新计划使用独立运行 ID 和批准回执。[调度手册](AUTO_TRAINING_ORCHESTRATOR.md) · [时间估算](../../reports/phase1_model_competition/RESOURCE_TIME_ESTIMATE.md)
