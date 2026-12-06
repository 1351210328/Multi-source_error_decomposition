# 全量训练准入记录

**截至 2026-12-06 14:27，B 和 E 已闭合，F 已退出，G 精搜进行中。READY_FOR_FULL_TRAINING = BLOCKED。**

负责人于 12:17 确认 E/G 初筛和 F 精搜推荐，授权后续同阶段取舍。选择记录已通过结果摘要复验。E 选 0c20aeda，学习率 0.001、batch 4、dropout 0、宽 96、两层 ISAB、4 头、32 个诱导点。相对 6886425f，两项柔顺、A/B 测地角和 A 的 R 平移与联合 NLL 有显著收益，几何平移/旋转 NRMSE 从 0.95150/0.92764 增至 0.96253/0.94023。E 训练损失 0.95803 → 0.64746，53+53 留一敏感性耗时 165.56 秒。服务器新增准入预检与回执测试后 Linux 123/123 通过。[选择与曲线](../../reports/deep_learning_pretraining_readiness/short_decisions_1427/pilot_choice_summary.json) · [E 配对结果](../../reports/deep_learning_pretraining_readiness/paired/innovation_report_0c20aeda46a8.json) · [F 配对结果](../../reports/deep_learning_pretraining_readiness/paired/innovation_report_7e618f9c6a08.json)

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

## 05:05 审阅前快照

负责人于 23:17 要求缩短尚未开始的试验，以 12 月 6 日 15:00 为完成目标。执行版 [90c0c12](https://github.com/1351210328/Multi-source_error_decomposition/commit/90c0c126864346339fdcdd3fa15f28f8d058edd5)，运行目录 `/mnt/sda/ubuntu/isaac-sim-development/Multi-source_error_decomposition/deep_learning_pretraining_readiness/phase3_short_20261205_2320`。Linux 全套 118 项通过。原调度器已停止派发，旧运行中 B 第二组及 E/F 首组各自按原计划收尾，调度层退出码 241 单独登记。旧试验不参与新短程选择。

|项目|短程协议|
|---|---|
|样本|原 848 个 Train 按既有顺序每型取前 4，共 212。三折影子分别拟合 141/141/142 个，留出 71/71/70 个。八个真场核均收敛，物理前置按新范围重建|
|训练|同一族用种子 17 跑四个初始配置各 3 轮，同阶段选两个父配置，分别从头拟合原配置及一个变体各 6 轮。四族合计 144 轮，匹配 E 和触发式 F7 另计|
|选择|424 安装仅监控，各配置终点 X6a 使用完整 2,120 安装、双折、13 档、任务 A/B。保留 14 主坐标、182 保护格、配对统计和人工取舍|
|诊断|212 个折外安装双臂，424 个监控安装配对。五折与逐构型留一敏感性各侧每型取 1 个，共 53+53|
|限制|短程对学习率、KL 预热和慢收敛架构更敏感。第 6 轮仅为共同比较端点。原 15 轮平台规则缺少观测长度，正式上限取默认 60，正式数据量、正式探针、种子及停止规则沿用原设计|

## 四族初筛与待审取舍

[初筛快照](../../reports/deep_learning_pretraining_readiness/all_screens_0248/pilot_training_report.md) · [完整端点表](../../reports/deep_learning_pretraining_readiness/all_screens_0248/hyperparameter_selection_report.csv) · [选择回执与配置摘要](../../reports/deep_learning_pretraining_readiness/all_screens_0248_choices/pilot_choice_summary.json) · [资源探针](../../reports/deep_learning_pretraining_readiness/all_screens_0248/resource_benchmark_report.csv) · [检查点摘要](../../reports/deep_learning_pretraining_readiness/all_screens_0248/checkpoint_manifest.json)

按[选择协议 §5.2](../experiments/DEEP_LEARNING_HYPERPARAMETER_PROTOCOL.md)对 14 主坐标、182 保护格做配对判断。以下摘录便于审阅，完整数值与配置哈希见端点表。每行仅比较同族同阶段，学习率后为 batch。精搜名额每族两个父配置。表中待审项均需负责人指定，不能由 424 面板或历史排名裁决。

|架构|学习率 / batch|G 平移|E 平移|位置 A / B，mm|Joint NLL A / B|初筛|
|---|---|---:|---:|---:|---:|---|
|B|0.0003/4|0.98270|0.85648|2.92059 / 2.96711|0.87349 / 0.88766|未入选|
|B|0.0001/4|0.98218|0.97551|3.32078 / 3.34219|0.87584 / 0.88785|未入选|
|B|0.001/4|0.97816|0.61238|2.42433 / 2.51312|0.86804 / 0.88722|已选|
|B|0.0003/2|0.98353|0.68042|2.67049 / 2.74856|0.87002 / 0.88738|已选|
|E|0.0003/4|0.95756|0.90457|3.05142 / 3.09226|0.87513 / 0.88777|待审|
|E|0.0001/4|0.95988|0.97125|3.42684 / 3.45702|0.87632 / 0.88787|未入选|
|E|0.001/4|0.97509|0.60066|2.36217 / 2.45314|0.86751 / 0.88717|待审|
|E|0.0003/2|0.96040|0.68665|2.47968 / 2.56817|0.87038 / 0.88736|待审|
|F|0.0003/4|0.96098|0.72964|2.61726 / 2.69185|0.87215 / 0.88750|未入选|
|F|0.0001/4|0.97446|0.97457|3.39016 / 3.41593|0.87585 / 0.88784|未入选|
|F|0.001/4|0.97749|0.58675|2.35182 / 2.44426|0.86712 / 0.88715|已选|
|F|0.0003/2|0.95649|0.63975|2.53447 / 2.62858|0.86907 / 0.88728|已选|
|G|0.0003/4|0.32344|0.06114|1.05381 / 1.31445|0.75385 / 0.87927|待审|
|G|0.0001/4|0.32342|0.06175|1.05354 / 1.31433|0.75379 / 0.87927|待审|
|G|0.001/4|0.32339|0.06098|1.05405 / 1.31452|0.75406 / 0.87928|待审|
|G|0.0003/2|0.32341|0.06103|1.05384 / 1.31443|0.75382 / 0.87927|待审|

- E 选 0.001/4 可保留较强的柔顺与总量表现，0.0003/2 在几何恢复和总量之间折中。0.0003/4 的 G 平移最小，但位置误差较大。
- G 的 0.0001/4 与 0.001/4 分别保留任务 A 位置与柔顺平移的优势。绝对差距很小，需区分统计方向与实际用途。
- F 进入精搜的两组为 0.001/4、0.0003/2。晋级还需与匹配 E 对照并检查末三轮 KL 与载荷。

## F 精搜与准入状态

截至 05:05，短程主计划完成 96/144 轮、24/32 个配置，已完成配置均有 2,120 个安装的 X6a 完整 V1 和 424 个安装的 X6b 诊断。四个 F 精搜配置依次用时 2,342、2,240、1,838、1,738 秒。队列均在审阅点结束。下一步需确定 E、G 各两个父配置及 F 一个精搜配置。三项取舍依次绑定选择结果摘要 f501f317、0e0c0128、ebea9863，完整 SHA 见选择回执。另计必要的匹配对照和留一诊断。[最新快照](../../reports/deep_learning_pretraining_readiness/short_review_0505/pilot_training_report.md) · [端点表](../../reports/deep_learning_pretraining_readiness/short_review_0505/hyperparameter_selection_report.csv) · [选择回执](../../reports/deep_learning_pretraining_readiness/short_decisions_0505/pilot_choice_summary.json)

|配置摘要|学习率 / batch|潜维 / dropout|G 平移|E 平移|位置 A / B，mm|Joint NLL A / B|
|---|---|---|---:|---:|---:|---:|
|7e618f9c|0.001/4|16/0|0.96066|0.54106|2.01110 / 2.12090|0.86615 / 0.88708|
|d454f52d|0.001/4|16/0.1|0.95989|0.54994|2.05082 / 2.15883|0.86627 / 0.88708|
|d8904974|0.0003/2|16/0|0.94985|0.56865|2.07748 / 2.18878|0.86699 / 0.88713|
|5da0a2b1|0.0003/2|32/0|0.95124|0.57139|2.09871 / 2.20881|0.86692 / 0.88713|

四项均有统计取舍。推荐 7e618f9c 进入匹配 E 检验。相对 d8904974，任务 A/B 位置、柔顺平移与旋转均较好，几何平移和旋转均较差，配对同步带支持双向差异。最终晋级须单独执行预登记门槛。

## B 精搜及概率诊断

四组精搜同在第 6 轮做完整 V1。选定 Deep Sets 隐宽 128、学习率 0.001、batch 4、weight decay 0.0001、dropout 0、梯度裁剪 2，参数量 156,428。正式 60 轮配置 SHA-256 为 `700b7bc40eb80071803cc381f896b6c9dcead798ae156ae754f857de4f9bccd6`。训练损失从 0.92737 降至 0.65560，Train 探针从 0.80056 降至 0.63619。短程固定终点只用于超参数筛选，正式最佳共同轮仍需三种子完整 V1 确定。[配置、曲线与留一回执](../../reports/deep_learning_pretraining_readiness/b_short_evidence/pilot_choice_summary.json)

G 平移/旋转 NRMSE 为 0.96112/0.94373，E 为 0.54841/0.42467。完整 2,120 安装 X6a 结果如下。

|任务|位置 RMSE mm|测地角 RMSE °|R 平移 NRMSE|R 旋转 NRMSE|Joint NLL|
|---|---:|---:|---:|---:|---:|
|A|2.11621|0.067560|0.93392|0.99738|0.866255|
|B|2.21924|0.067769|0.99386|0.99851|0.887072|

同权重双臂均在 212 个外折安装、两折和 13 档上估计独立创新统计。424 监控面板上 X6b 相对 X6a 的 A/B Joint NLL 差约 −0.0000040/−0.0000063，ES 略降、VS 略升。六维同点 95% 联合覆盖由 91.62%/91.71% 变为 91.64%/91.71%，仍低于目标。逐构型留一相对五折在 53 个 Validation 安装上耗费约 25 倍中心计算核秒，A/B Joint NLL 差约 −0.000011/−0.000006。保留五折做敏感性分析，主选择采用 X6a。[逐档概率与协方差结果](../../reports/deep_learning_pretraining_readiness/paired/innovation_report_73acc7dad0b3.json)

## 验收表

|项目|当前判定|依据或尚缺证据|
|---|---|---|
|DESIGN_FROZEN / READY_FOR_PHASE2 / READY_FOR_PHASE3|PASS|封版 215a2207，执行版 Linux 全套 118 项通过，专项分组可交叠|
|B|通过|多轮训练、恢复、精搜与留一完成|
|E|初筛完成|Set Transformer 路径通过，3 个候选待选 2 个|
|G|初筛完成|八项物理测试通过，已绑定 B 短程回退，4 个候选待选 2 个|
|F|精搜完成，待审|四选一后执行匹配 E 的晋级判定|
|GP / 统计方案 C|数值通过|八个核收敛，折外创新、中心误差与场交叉项可执行，仍有覆盖偏差|
|X6a/X6b|部分通过|各完整端点有双臂诊断，B 已做留一，其余待入选后补齐|
|损失与隔离|通过|来源监督、KL、物理正则及数据隔离，R 联合 NLL 仅评分|
|Validation / 指标|流程通过|24 个完整评分端点，配对选择、三种子共同轮与停止逻辑已测试|
|消融|框架通过|42 个登记项，已做 B2/E2/F3/G5 小型开关，正式消融留到 Phase 5|
|资源|单卡通过|四族均完成预算 512、batch 4 及精确恢复，正式并发需复核磁盘、内存与排期|
|配置、启动与 GitHub|部分完成|B 配置、三种子 17/29/43、启动模板与运行证据已归档，待其余决策及清单校验|
|Test|封存|仅 Train / Validation|
|READY_FOR_FULL_TRAINING|BLOCKED|E/G 精搜、F 门槛、其余留一诊断及准入清单尚未闭合|

[单元测试](../../reports/deep_learning_pretraining_readiness/all_screens_0248/unit_test_report.json) · [物理 8/8](../../reports/deep_learning_pretraining_readiness/all_screens_0248/physics_test_report.json) · [概率 10/10](../../reports/deep_learning_pretraining_readiness/all_screens_0248/probability_test_report.json) · [隔离 12/12](../../reports/deep_learning_pretraining_readiness/all_screens_0248/data_isolation_report.json) · [实现报告](MODEL_IMPLEMENTATION_REPORT.md) · [实现审计](../../reports/deep_learning_pretraining_readiness/implementation_audit.md)

## 资源复核与后续排期

服务器有 4 张共享 RTX A6000（每卡 49,140 MiB）、144 逻辑 CPU、503 GiB RAM。北京时间 12 月 6 日 02:39，四卡均在使用，可用显存约 20–32 GiB，运行盘约余 416 GiB。以下使用本批训练日志中 B 精搜获选项和 E/F/G 初筛默认项。E/F/G 待精搜后用相应获选配置更新。时间为本机共享负载下实测，含主模型与三折影子。峰值取训练日志的最大 Torch 分配值，未含其他进程。

|架构与试验 SHA 前缀|每轮训练 s|每轮 X6a 折外 s|424 监控 s|完整 V1 含监控 s|训练峰值 MiB|首轮目录 MiB|
|---|---:|---:|---:|---:|---:|---:|
|B 73acc7dad|46.61|5.02|22.66|107.71|126.45|22.38|
|E 80367700b|258.59|7.95|23.40|116.63|210.08|39.96|
|F a5a646325|302.57|10.28|31.50|162.47|253.48|42.90|
|G 9b25d58df|360.23|17.05|63.92|271.89|327.91|24.84|

核算来源为各试验 completed 指针所指向的 main 和 shadow0–2 日志 elapsed_s 之和的轮均值、X6a/ledger.json 的 seconds 轮均值，以及终点 report.json 的 monitor_seconds 和 full_seconds。512 支持、五视图探针及恢复校验见资源表。主进程 RSS 不含子进程，需在实际并发时采样整机 RAM。

|60 轮单种子推算|训练 GPU·时|并行折外与 V1 墙时 h|串行探针预留 h|总 CPU 核时|合计墙时 h|
|---|---:|---:|---:|---:|---:|
|B|27.19|3.68|8.03|123.62|38.90|
|E|150.82|5.44|12.72|294.13|168.99|
|F|176.48|7.10|16.45|363.39|200.03|
|G|210.11|11.93|27.28|523.81|249.32|

按上表训练和折外各乘 7,419/212，60 次监控加 12 次定期和 4 次触发或邻轮的补齐评分。并行按 24 核，串行 848 探针暂按每轮折外秒数 × 848/212 × 24 预留。训练进程和串行探针各按一核。折外含拟合开销、实际并行度不同，估计随配置、吞吐和早停变化。GPU·时仅计训练，独占卡调度须按墙时预留。

- 三种子 B/E/G 约 1,164 GPU·时、2,825 CPU 核时。若 F 晋级则约 1,694 GPU·时、3,915 CPU 核时。按三卡各自串行训练三个种子，B 后接 G，与 E 和晋级 F 并行，关键路径约 36 天。有效利用率 80% 时约 45 天。
- 另按 B/E/F/G 各 7/5/2/7 个重训情景，四族增加约 8,304 GPU·时、20,188 核时。含主试验合计约 9,998 GPU·时、24,103 核时，累计作业墙时约 11,759 小时，三卡均摊且有效利用率 80% 约 204 天。未计额外 X1、条件触发、正式前置、历史基线重评、V2/V4、X6b 重放及失败恢复。
- 按每轮首轮目录加约 22 MiB 折外增长、每次完整补齐 73 MiB 估算，四族主训练约 52 GiB，计入上述重训约 313 GiB。另需事件副本、前置、各类预测明细、在途任务及恢复余量。实测支持单卡运行，尚不能承诺共享盘足够容纳全周期产物。正式开跑前按实余空间分批核算，保留历史文件。

正式命令、恢复、负责人取舍和签核见[执行手册](FORMAL_TRAINING_EXECUTION_GUIDE.md)。正式上限 60，完整 V1 决定共同轮，424 仅监控及触发。正式 G 依赖正式 B 的选定共同轮和相应影子权重。

## 旧 848 安装批次归档

以下记录对应 2026-12-05 22:51 的长程快照。[初始清单](../../reports/deep_learning_pretraining_readiness/full_training_launch_manifest.json)由准入工具实际生成，首个未满足条件为 B 初筛选择回执。此处采用严格的顺序检查，解决首项后仍须通过其余检查。

|状态|判定|依据|
|---|---|---|
|DESIGN_FROZEN|PASS|封版 215a2207|
|READY_FOR_PHASE2|PASS|四种架构与数值边界已落地|
|READY_FOR_PHASE3|PASS|修正后的执行版 Linux 110/110，加入清单校验后 Linux 114/114|
|READY_FOR_FULL_TRAINING|BLOCKED|筛选、完整 V1、LOO、F 门槛及最终配置均需闭合|

## 证据范围

- [实现报告](MODEL_IMPLEMENTATION_REPORT.md)和[实现审计](../../reports/deep_learning_pretraining_readiness/implementation_audit.md)给出接口、数值容差、消融和依赖。服务器运行目录为 `/mnt/sda/ubuntu/isaac-sim-development/Multi-source_error_decomposition/deep_learning_pretraining_readiness/dl_20261205_02f6a7b`。前置为 9da68dc、a566921，逐文件验证后复用。诊断训练为 02f6a7b，增加准入工具的复测为 a5134dc。两版训练器一致。首批 6c42b77 因轮转偏差停用并在原目录保留。权重与安装级明细留在服务器。
- [测试记录](../../reports/deep_learning_pretraining_readiness/initial_a5134dc/unit_test_report.json)中 attempts 记录全套 114 项，cases 对应 61 项本轮专项。物理、概率和隔离分组可交叠。[物理 8/8](../../reports/deep_learning_pretraining_readiness/initial_a5134dc/physics_test_report.json) · [概率 9/9](../../reports/deep_learning_pretraining_readiness/initial_a5134dc/probability_test_report.json) · [隔离 12/12](../../reports/deep_learning_pretraining_readiness/initial_a5134dc/data_isolation_report.json)
- 诊断前置对 848 个 Train 安装和 565/565/566 个互补安装分别拟合两种可见性核，真实 R 三重复，主范围可见核估计共享系数 0.29936，推理固定 0.3。评价参考使用 7,419 Train，监控 424。同版本历史检查点只读核验。GP 和统计 C 的代数测试通过，概率校准需实证。A/C/D 新版评分留待正式阶段。Test 持续封存。
- [资源探针](../../reports/deep_learning_pretraining_readiness/initial_a5134dc/resource_benchmark_report.csv)为每族 4 安装训练两轮、额外 4 安装统计和 24 安装评估。四族重放精确一致，覆盖 512 支持和五视图，已执行 B2/E2/F3/G5 小型开关。探针权重只用于验证路径。详细 SHA 见[清单](../../reports/deep_learning_pretraining_readiness/initial_a5134dc/checkpoint_manifest.json)。
- [初始快照](../../reports/deep_learning_pretraining_readiness/initial_a5134dc/pilot_training_report.md)时间为 22:07:35。随后 B 首轮 848 安装全部完成，每档 1,696 折任务，848 原生前缀与其余 8 类各 106，三折共 22,048 条 X6a 请求。424 监控耗时 15.03 s（36 进程）。B 主训练头两轮损失 0.91038 和 0.71047。E、F 首轮主训练分别用时 239.5、318.8 s。该记录只检查运行动态。

### 旧协议首个 10 轮端点

[端点快照](../../reports/deep_learning_pretraining_readiness/first_endpoint_02f6a7b/pilot_training_report.md)中 B 初始配置完成 10 轮，E 和 F 分别闭合 3 和 2 轮。B 含影子、监控、折外统计与终点诊断共 2,335 秒。36 进程完整 V1 的监控与补齐合计 70.17 秒。训练损失由 0.91038 降至 0.6174，主模型 10 轮合计 617.93 秒。该阶段固定第 10 轮做同阶段配置比较，仍无正式最佳轮。

|完整 X6a V1，2,120 安装|位置 RMSE mm|测地角 RMSE °|R 平移 NRMSE|R 旋转 NRMSE|Joint NLL|
|---|---:|---:|---:|---:|---:|
|任务 A|1.88053|0.060309|0.92993|0.99599|0.864136|
|任务 B|2.00439|0.060575|0.99362|0.99838|0.886922|

G 平移/旋转为 0.94736/0.92777，E 平移/旋转为 0.45987/0.33622。原始十类指标见[配置表](../../reports/deep_learning_pretraining_readiness/first_endpoint_02f6a7b/hyperparameter_selection_report.csv)。这些是单种子诊断成绩。

同一 424 面板上，X6b 相对 X6a 的任务 A/B Joint NLL 变化约 −0.0000067/−0.0000060。任务 A 在预算 8 略升、512 略降。两臂的同点六轴 95% 同时覆盖率约 91.6%–91.7%，低于目标。任务 A 的 ES 从 4.66147 变为 4.66148，近距协方差误差从 0.05614 变为 0.05611。方向混合，不能由此断言交叉拟合改善校准。双臂核验了 848 个折外安装、两折和 13 档的支持行键、同构型分组及创新恒等式。逐档表内 monitor_core 和 full_x6a 借用统一选择器顺序，前 14 项为预算汇总，后 182 项按预算展开。轴向宽度和偏差保留 mm/rad，协方差误差为标准化矩阵跨安装平均后的 Frobenius 范数。[配对统计](../../reports/deep_learning_pretraining_readiness/paired/innovation_report_b7315a8350c7.json)
