# 第一阶段 B/E/G 完整 Validation 结果

三个模型各训练 5 轮，种子 17，支持预算 512，使用 full 信息视图、GP v4 和 X6a。每轮监控相同的 424 个安装，第 5 轮及其相邻的第 4 轮均完成全部 2,120 个 Validation 安装的 V1 评分。六份完整面板包含相同的安装，每份覆盖 53 个机器人型号，每型号 40 个安装。三个模型均保留第 5 轮权重。Test 保持封存。

**G（Physics-guided GNN）是本轮唯一保留的候选。** 在 14 个核心比较坐标上，G 的点估计均最低。按机器人型号分层的 2,000 次安装级配对 Bootstrap 和冻结选择规则也保留 G。该结果适用于本次单种子、固定预算和信息视图。

## 最佳检查点的概率评分

任务 A 评估同一重复场，任务 B 评估跨重复共享场。六轴联合覆盖率为名义 95% 同时区间的实测覆盖率。

| 模型 | 随机场任务 | Joint NLL | Marginal NLL | Energy Score | Variogram Score | 六轴联合覆盖率 |
|---|---|---:|---:|---:|---:|---:|
| B | A | 0.785431 | 1.307105 | 4.575906 | 0.143552 | 93.60% |
| B | B | 0.822058 | 1.358730 | 4.766667 | 0.149847 | 93.90% |
| E | A | 0.759708 | 1.272679 | 4.425283 | 0.139143 | 94.32% |
| E | B | 0.820242 | 1.356149 | 4.753640 | 0.149437 | 93.95% |
| G | A | 0.562669 | 1.031545 | 3.440439 | 0.109703 | 92.60% |
| G | B | 0.807819 | 1.340996 | 4.678341 | 0.147226 | 93.88% |

## 完整结果与复核文件

| 文件 | 内容 |
|---|---|
| [正式比较报告](../../reports/phase1_model_competition/PHASE1_MODEL_COMPETITION_REPORT.md) | 各模型 14 项核心指标、训练资源及三组模型间的配对差与同时 95% 区间 |
| [最佳权重指标 CSV](../../reports/phase1_model_competition/VALIDATION_COMPARISON.csv) | 第 5 轮核心指标及 A/B 各轴覆盖率、区间宽度、六轴联合覆盖率与联合区间宽度 |
| [逐轮指标 CSV](../../reports/phase1_model_competition/VALIDATION_BY_EPOCH.csv) | 15 份轻量监控、6 份完整评分，分别标记 monitor 和 full |
| [完整概率明细](../../reports/phase1_model_competition/VALIDATION_PROBABILITY_DETAILS.json) | 每份面板的边际与联合 NLL、ES、VS、距离分组、六轴协方差误差矩阵、系统误差 ES、50%/80%/95% 覆盖率及区间宽度 |
| [面板核验记录](../../reports/phase1_model_competition/VALIDATION_PANEL_AUDIT.json) | 模型、轮次、有效安装数、安装集合摘要及服务器评分文件和回执 SHA-256 |
| [训练记录](../../reports/phase1_model_competition/TRAINING_RESULTS.csv) | 各模型、轮次及训练折的损失、学习率、更新次数、耗时及峰值显存 |
| [冻结选择](../../reports/phase1_model_competition/FINAL_MODEL_SELECTION.json) · [检查点清单](../../reports/phase1_model_competition/CHECKPOINT_MANIFEST.json) · [比较回执](../../reports/phase1_model_competition/receipt.json) | Pareto 结果、Bootstrap 证据、训练配置、GP 与检查点签名 |

统计按机器人型号等权、型号内按安装等权。核心表的位移 RMSE 单位为 mm，旋转测地 RMSE 为度，G/E/R 的平移与旋转分别以 Train 尺度标准化。概率明细按任务 A、B 排列，再按文件头的置信水平、距离组和轴序排列；其中 cov 为标准化后的有符号协方差差矩阵，按对应距离组可用权重归一化。区间宽度沿用评分器的各轴单位。完整安装级统计和模型权重保存在服务器。

训练代码提交 `539769db162cc69682b000c58f756e60b726c876`。运行 ID 为 `ger_phase1_auto17_512_v4_ep5_wide512_gpu34_batch_20261207_01`。
