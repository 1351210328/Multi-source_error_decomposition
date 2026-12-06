# 深度学习全量训练准入记录

当前正式 GP 采用 K1+A2。训练准入使用 [v3 启动验收](../../reports/deep_learning_pretraining_readiness/final/gp_v3/FINAL_TRAINING_READINESS.json)及[结构簇留出实测](../../reports/deep_learning_pretraining_readiness/final/GP_CROSS_VALIDATION_REPORT.md)。v2 历史记录见[准备回执](../../reports/deep_learning_pretraining_readiness/final/TRAIN_ONLY_PREPARE_REPORT.md)。上一版静态启动状态以[正式封版预检](../../reports/deep_learning_pretraining_readiness/final/FINAL_PREFLIGHT_REPORT.md)为准。下文为 Phase 3 当时的技术准入记录。

**DESIGN_FROZEN、READY_FOR_PHASE2、READY_FOR_PHASE3、READY_FOR_FULL_TRAINING 均为 PASS。** 本次验收覆盖开发、数值测试、短程筛选、全量 V1 端点评分和正式作业预检。正式训练授权与 Test 授权均为 false。负责人验收后按[执行手册](FORMAL_TRAINING_EXECUTION_GUIDE.md)签发训练清单。

## 证据与版本

- 设计封版 `215a2207640f4ee18c26ccd6722dc08c94e4924d`。短程执行版 `90c0c126864346339fdcdd3fa15f28f8d058edd5`。含准入工具的 Linux 测试版 `0fdef9fbf736788cee61a136322463a6fd79b957`。正式执行版 `975ee380211ef0c659dfb323075153fcec591b1e`，与测试版的差异限选择记录、计划路径及轻量报告。研究分支 `research/deep-learning-architecture-roadmap-20261205`。[实现报告](MODEL_IMPLEMENTATION_REPORT.md) · [实现审计](../../reports/deep_learning_pretraining_readiness/implementation_audit.md)
- 运行目录 `/mnt/sda/ubuntu/isaac-sim-development/Multi-source_error_decomposition/deep_learning_pretraining_readiness/phase3_short_20261205_2320`。服务器保留 NPZ、权重、各折日志、运行命令和安装级评分。[最终检查点与运行回执摘要](../../reports/deep_learning_pretraining_readiness/phase3_short_final/checkpoint_manifest.json) · [训练快照](../../reports/deep_learning_pretraining_readiness/phase3_short_final/pilot_training_report.md)
- 按 12 月 5 日 23:17 的时限要求调整未开始的诊断。原 848 面板按每型前 4 个取 212，三折影子补集 141/141/142。每族四组初筛各 3 轮，选两个父配置，各自重训原配置和一个变体 6 轮。全部 32 组、144 轮、种子 17，双折 13 档，任务 A/B。每轮监控 424，全部配置端点采用合并 Validation 的 2,120 安装做 X6a，X6b 对照用同一 424 面板。外折标签仅用于事后估计，评分参考用全 Train。[完整端点与选择表](../../reports/deep_learning_pretraining_readiness/phase3_short_final/hyperparameter_selection_report.csv) · [逐轮训练、冻结配置与留一回执](../../reports/deep_learning_pretraining_readiness/short_decisions_final/pilot_choice_summary.json)
- B 的初筛与精搜自动闭合。按负责人确认，E 初筛保留 0.001/4、0.0003/2，G 保留 0.0001/4、0.001/4，F 选择 7e618f9c。后续由负责人授权取舍，优先兼顾两任务位置与柔顺，公开几何及概率代价。全部决策保留原始完整 V1 前沿，自动状态与裁决后状态分列。[决策与哈希](../../configs/deep_learning_competition/decisions/)
- E 选 0c20aeda。与 6886425f 相比，柔顺平移、旋转、两任务测地角、A 的 R 平移及联合 NLL 都有改善证据。接受几何平移/旋转 NRMSE 从 0.95150/0.92764 增至 0.96253/0.94023。两任务位置点估计较低，配对区间不足以支持相对该配置的位置优势。
- G 选 ac8b2bcc（0.0001/4，三层消息传递）。相对 0.001 的两组，A/B 位置、姿态、几何两项、柔顺旋转和 A Joint NLL 有优势，接受柔顺平移 NRMSE 从约 0.06100 增至 0.06136。相对同学习率六层，两任务位置无显著差异，三层的几何旋转、柔顺旋转、任务 A 的 R 旋转和 Joint NLL 较好，柔顺平移和任务 A 测地角略差。保留计算更轻的三层。
- 后两组 G 使用同一执行版、训练入口、原索引和独立日志 advanceG2/3 提前并行。仅暂停原派发父进程，前两组连续运行。恢复后按已闭合指针校验并复用已有轮次。北京时间 12 月 6 日 15:12:27 完成全部配对选择计算，15:19:49 通过准入预检。共享主机 CPU 竞争和完整端点评分使验收超过 15:00 目标约 20 分钟。
- 旧长程目录 `dl_20261205_02f6a7b` 与更早的轮转偏差批次分别归档。先前 848 安装方案、中途快照与根目录旧阻断清单只作历史记录。此次准入依据为 [最终任务清单](../../reports/deep_learning_pretraining_readiness/phase3_short_final/full_training_launch_manifest.json) 和 [核查计划](../../configs/deep_learning_competition/launch_review.json)。

## 超参数冻结与多轮诊断

|架构|诊断 SHA 前缀|学习率|批量|宽度|dropout|专属参数|参数量|
|---|---|---|---|---|---|---|---|
|B|73acc7dad0|0.001|4|128|0|集合编码|156428|
|E|0c20aeda46|0.001|4|96|0|ISAB 2，诱导点 32，头 4|532428|
|G|ac8b2bcc97|0.0001|4|96|0|消息传递 3 层，边宽 32，正则 0.01|206188|
|F|7e618f9c6a|0.001|4|96|0|潜维 16，KL 0.01，预热 5|595564|

B/E/G 正式使用 AdamW、权重衰减 0.0001、梯度裁剪 2、上限 60 轮，种子 17、29、43。F 仅列诊断参数。正式配置 SHA-256 如下。

- B `700b7bc40eb80071803cc381f896b6c9dcead798ae156ae754f857de4f9bccd6`
- E `f8bba1b467565aa9296006695c52b92416a19520b838c35f014bf9f313e72115`
- G `558d1ee3f16e51fb46cbae9d6afde4d10e8f52f82b44f0f536641f26bd30c8c9`

下表为主模型训练损失、固定 Train 探针首末值和第 6 轮的梯度及参数变化。各族损失项不同，仅作族内诊断。第 6 轮为短程比较与留档轮次。前五轮仅监控，无法从这些轨迹估计正式最佳轮。正式每轮监控 424，每 5 轮完整 V1，最短观察 15 轮，连续 3 次定期全评无有效改善停止，复核共同候选及邻轮。

|架构|第 1 轮|2|3|4|5|6|探针|梯度范数|参数变化|
|---|---|---|---|---|---|---|---|---|---|
|B|0.92737|0.76572|0.70160|0.67174|0.66291|0.65560|0.80056 → 0.63619|0.28906|0.18592|
|E|0.95803|0.77456|0.70795|0.67340|0.65917|0.64746|0.82231 → 0.62971|0.42244|0.28328|
|G|0.18129|0.17695|0.18798|0.19617|0.19240|0.18825|0.03315 → 0.03306|0.03215|0.03038|
|F|0.97643|0.80341|0.70634|0.67847|0.66046|0.64624|0.81255 → 0.62639|0.58427|0.28625|

G 的混合视图训练总损失波动，末值高于首值。固定 Train 探针六轮连续小幅下降，每轮 53 次更新。保留该候选，同时记录收敛证据有限。G 在完整 V1 的来源与总量点估计较好，优势中包含冻结 C 的物理中心及 B 回退，图残差的独立贡献须以正式消融判定。

## 精搜端点与交叉拟合

|架构|G 平移 NRMSE|G 旋转 NRMSE|E 平移 NRMSE|E 旋转 NRMSE|
|---|---|---|---|---|
|B|0.961120|0.943734|0.548411|0.424673|
|E|0.962531|0.940230|0.549489|0.385807|
|G|0.323369|0.131706|0.061361|0.037766|
|F|0.960658|0.939182|0.541059|0.389526|

前五列数值为完整 2,120 安装 X6a。末两列限同权重 424 配对面板，列出 X6b 减 X6a 和两臂六维同点联合覆盖。各预算等权。架构链接提供逐档 ES、VS、区间宽度、分量偏差与近中远协方差误差。

|模型及任务|位置 mm|测地角 °|R 平移 NRMSE|R 旋转 NRMSE|Joint NLL|监控 ΔNLL|监控 95% 覆盖|
|---|---|---|---|---|---|---|---|
|[B](../../reports/deep_learning_pretraining_readiness/paired/innovation_report_73acc7dad0b3.json) A|2.116205|0.067560|0.933916|0.997382|0.866255|-0.0000040|91.62% → 91.64%|
|[B](../../reports/deep_learning_pretraining_readiness/paired/innovation_report_73acc7dad0b3.json) B|2.219237|0.067769|0.993857|0.998513|0.887072|-0.0000063|91.71% → 91.71%|
|[E](../../reports/deep_learning_pretraining_readiness/paired/innovation_report_0c20aeda46a8.json) A|2.088453|0.064046|0.933593|0.997236|0.866049|-0.0000062|91.65% → 91.68%|
|[E](../../reports/deep_learning_pretraining_readiness/paired/innovation_report_0c20aeda46a8.json) B|2.198106|0.064268|0.993875|0.998519|0.887070|-0.0000059|91.70% → 91.70%|
|[G](../../reports/deep_learning_pretraining_readiness/paired/innovation_report_ac8b2bcc9733.json) A|1.053651|0.010470|0.836621|0.863567|0.753924|+0.0093529|91.12% → 91.19%|
|[G](../../reports/deep_learning_pretraining_readiness/paired/innovation_report_ac8b2bcc9733.json) B|1.314373|0.012225|0.985853|0.986992|0.879276|+0.0004471|91.68% → 91.69%|
|[F](../../reports/deep_learning_pretraining_readiness/paired/innovation_report_7e618f9c6a08.json) A|2.011098|0.064478|0.934119|0.997357|0.866148|-0.0000242|91.62% → 91.65%|
|[F](../../reports/deep_learning_pretraining_readiness/paired/innovation_report_7e618f9c6a08.json) B|2.120895|0.064682|0.993889|0.998540|0.887077|-0.0000090|91.70% → 91.70%|

G 的任务 A 在 X6b 下 Joint NLL 增加约 0.00935，覆盖仅增加约 0.07 个百分点。四族 95% 同点联合覆盖均低于标称水平，当前概率结果属于近似条件预测。

各臂独立拟合 212 安装的三折外统计。以下比较固定 X6b 统计的逐构型留一与五折，Train 和 Validation 每型各取 1 个安装。耗时包括双面板与双方法，其余列取 Validation。差值为留一减五折。X6a 用于主选择，X6b 作为构型分组对照。覆盖偏差仍需在正式阶段报告。

|模型|耗时 s|留一/五折中心核秒比|A ΔNLL|B ΔNLL|
|---|---|---|---|---|
|B|50.6|25.0|-0.0000111|-0.0000024|
|E|165.6|24.8|-0.0000116|-0.0000019|
|G|176.4|34.1|-0.0020285|-0.0001750|

## 资源预算

|架构|拟合 s/轮|折外 s/轮|监控 s/轮|完整 V1 s|Torch 峰值 MiB|GPU·时|CPU 核时|墙时 h|
|---|---|---|---|---|---|---|---|---|
|B|46.61|5.02|23.61|107.71|126.45|27.18|123.84|38.9|
|E|309.51|11.2|46.94|213.97|210.08|180.52|391.76|206.49|
|G|568.66|21.2|65.89|408.98|327.91|331.68|725.29|380.58|
|F|272.2|8.99|38.44|195.46|253.48|158.76|331.14|179.73|

时间实测来自 6 轮主模型和三个影子。完整 V1 含当轮监控。后 3 列为 60 轮单种子推算，训练与折外按 7,419/212 放大。60 次监控和 16 次补齐按 24 核预留，串行 848 探针以折外秒数 × 848/212 × 24 估计。训练和串行探针各计一核。GPU 仅计训练，独占调度按墙时预留。共享负载、训练后期无效批次、额外触发、写盘与恢复会影响估计。

- 正式三族约 1,618 GPU·时、3,723 CPU 核时、累计 1,878 作业小时。
- 额外重训情景约 10,244 GPU·时、23,708 CPU 核时、累计 11,907 作业小时。
- 同一族三个种子顺序执行，B 后接 G，与 E 并行。主训练关键路径约 52.4 天，80% 有效利用率约 65.5 天。上述重训按 B/E/G 各 7/5/7 个变体估算。另计前置、额外消融、基线重评、V2/V4 和完整 X6b 重放。

服务器 4 张 RTX A6000，每卡 49,140 MiB，144 逻辑 CPU，503 GiB RAM。15:20 时四卡可用 13,144/14,696/25,016/31,046 MiB，利用率 0/100/100/100%，可用 RAM 432 GiB，运行盘约余 336 GiB。前置哈希读取约 487 MiB/s（含缓存）。资源表中的父进程 RSS 不含全部子进程，Torch 分配峰值也不包括其他用户进程。按首轮目录加每轮约 22 MiB 的折外增量、每次完整补齐约 73 MiB 估算，三族主训练约 37 GiB。另计事件副本和前置。共享机器能执行分批主训练，不能据此保证全周期消融存储与独占卡时。每次启动前复查空闲资源，保留原有产物。

## F 晋级检验

负责人选择 7e618f9c，匹配 E 为 0c20aeda。两者均使用种子 17、6 轮、学习率 0.001、batch 4、dropout 0、宽 96、4 头、32 个诱导点和两层 ISAB。F 额外使用潜维 16、KL 权重 0.01、预热 5 轮。末三轮每维 KL 为 0.01505、0.01291、0.01127，载荷 RMS 为 0.07321、0.07504、0.07442，未触发 F7。

下表为 F 减匹配 E。以 2,120 安装按型号分层做 2,000 次配对重采样。95% 同时带覆盖 14 主坐标、182 个逐预算保护格和系统 ES。负数表示 F 的该项损失更低。

|指标|差值|同时带|
|---|---:|---:|
|G 平移 NRMSE|−0.001873|[−0.003136, −0.000611]|
|E 平移 NRMSE|−0.008430|[−0.009344, −0.007517]|
|E 旋转 NRMSE|+0.003720|[+0.001588, +0.005851]|
|任务 A 位置 mm|−0.07736|[−0.09372, −0.06099]|
|任务 B 位置 mm|−0.07721|[−0.09437, −0.06005]|
|任务 A 测地角 °|+0.000432|[+0.000225, +0.000639]|
|任务 B 测地角 °|+0.000414|[+0.000206, +0.000623]|
|任务 A 的 R 平移 NRMSE|+0.000526|[+0.000082, +0.000970]|
|系统 ES|−0.69570|[−0.71224, −0.67916]|

**F 退出本次正式候选。** 源项和系统 ES 存在收益，同时 4 个主坐标与 42 个保护格有退化证据。A/B Joint NLL 的同时带均跨零。保留 F 的代码、精搜检查点和诊断记录。该决定仅针对短程预登记门槛。服务器 `gateF/result.json` 保存完整配对矩阵。

## 验收表

|项目|判定|证据|
|---|---|---|
|B / E / G|PASS|各 8 次完整端点，保存主模型及三折影子，五视图、前向反向与恢复通过。G 使用同折 B 回退与 C 物理中心|
|F|PASS，退出|完成 8 个配置及匹配 E 检验，按门槛退出|
|GP / 统计方案 C|PASS|四个拟合范围、各两种可见性，真实 R 三重复核均收敛，跨重复固定 0.3。中心反馈、跨构型与联合块数值检验通过|
|X6a / X6b|PASS|各架构有真实折外双臂诊断，晋级的三族均完成逐构型留一敏感性|
|损失和隔离|PASS|直接来源监督、KL、物理正则，GP 概率只评分。查询标签与留出构型隔离检查通过|
|Validation / 指标|PASS|14 主坐标、182 保护格和 2,000 次配对重采样已使用。三种子共同轮、早停和恢复通过测试|
|消融|PASS|42 项配置框架，B2/E2/F3/G5 探针，正式模块贡献留待 Phase 5|
|资源|PASS，单卡与短程并行|512 预算、batch 4、恢复及多进程评分通过。后续按工作区实余容量分批执行|
|配置和执行|PASS，待签发|准入工具重放选择并校验 579 个文件。B 和 E 审批摘要已生成。G 在正式 B 完成后绑定三个种子的共同轮主权重和影子|
|Test|封存|本次仅 Train / Validation。A/C/D 使用已有检查点，正式新版重评待后续执行|

[Linux 123 项测试](../../reports/deep_learning_pretraining_readiness/phase3_short_final/unit_test_report.json) · [物理 8 项](../../reports/deep_learning_pretraining_readiness/phase3_short_final/physics_test_report.json) · [概率 10 项](../../reports/deep_learning_pretraining_readiness/phase3_short_final/probability_test_report.json) · [隔离 12 项](../../reports/deep_learning_pretraining_readiness/phase3_short_final/data_isolation_report.json) · [资源探针](../../reports/deep_learning_pretraining_readiness/phase3_short_final/resource_benchmark_report.csv)
