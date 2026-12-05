# 全量训练准入记录

**Phase 3 运行中，READY_FOR_FULL_TRAINING = BLOCKED。** 2026-12-05 22:51（北京时间）。[初始清单](../../reports/deep_learning_pretraining_readiness/full_training_launch_manifest.json)由准入工具实际生成，首个未满足条件为 B 初筛选择回执。此处采用严格的顺序检查，解决首项后仍须通过其余检查。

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

## 首个 10 轮端点

[端点快照](../../reports/deep_learning_pretraining_readiness/first_endpoint_02f6a7b/pilot_training_report.md)中 B 初始配置完成 10 轮，E 和 F 分别闭合 3 和 2 轮。B 含影子、监控、折外统计与终点诊断共 2,335 秒。36 进程完整 V1 的监控与补齐合计 70.17 秒。训练损失由 0.91038 降至 0.6174，主模型 10 轮合计 617.93 秒。该阶段固定第 10 轮做同阶段配置比较，仍无正式最佳轮。

|完整 X6a V1，2,120 安装|位置 RMSE mm|测地角 RMSE °|R 平移 NRMSE|R 旋转 NRMSE|Joint NLL|
|---|---:|---:|---:|---:|---:|
|任务 A|1.88053|0.060309|0.92993|0.99599|0.864136|
|任务 B|2.00439|0.060575|0.99362|0.99838|0.886922|

G 平移/旋转为 0.94736/0.92777，E 平移/旋转为 0.45987/0.33622。原始十类指标见[配置表](../../reports/deep_learning_pretraining_readiness/first_endpoint_02f6a7b/hyperparameter_selection_report.csv)。这些是单种子诊断成绩。

同一 424 面板上，X6b 相对 X6a 的任务 A/B Joint NLL 变化约 −0.0000067/−0.0000060。任务 A 在预算 8 略升、512 略降。两臂的同点六轴 95% 同时覆盖率约 91.6%–91.7%，低于目标。任务 A 的 ES 从 4.66147 变为 4.66148，近距协方差误差从 0.05614 变为 0.05611。方向混合，不能由此断言交叉拟合改善校准。双臂核验了 848 个折外安装、两折和 13 档的支持行键、同构型分组及创新恒等式。逐档表内 monitor_core 和 full_x6a 借用统一选择器顺序，前 14 项为预算汇总，后 182 项按预算展开。轴向宽度和偏差保留 mm/rad，协方差误差为标准化矩阵跨安装平均后的 Frobenius 范数。[配对统计](../../reports/deep_learning_pretraining_readiness/paired/innovation_report_b7315a8350c7.json)

## 验收表

|项目|状态|已验证与缺口|
|---|---|---|
|B|进行中|Deep Sets、恢复和多轮更新通过，四配置筛选进行中|
|E|进行中|ISAB、PMA、分块、掩码通过，筛选进行中|
|G|等待 B|冻结中心、回退、图与物理测试通过，筛选依赖 B 精搜共同端点|
|F|待门槛|先验与识别隔离通过，等待匹配 E 和必要 F7|
|GP / 统计 C|基础通过|真场核和折外估计可执行，须逐配置检查收敛、回退及跨点误差|
|X6a/b|部分通过|构型隔离和 512 探针通过，待终点配对和每型 4 个安装逐构型留一|
|损失、数据隔离|通过|来源监督、KL、物理正则和哨兵测试，R 联合 NLL 仅评分|
|Validation / 指标|部分通过|14 主坐标、182 保护格、2,000 次配对、共同轮与早停测试通过，完整端点待实测|
|消融|框架通过|42 个登记项，正式消融留到 Phase 5|
|资源|部分通过|单卡压力与多进程探针通过，需复算实测端点、磁盘和机时|
|诊断及冻结|待完成|种子 17 初筛四组各 10 轮，精搜四组各 30 轮，尚无获选参数或最佳轮|
|GitHub / 启动|部分通过|已有代码、命令及阻断清单，等待最终证据包和正式配置|
|Test|封存|本次仅限 Train/Validation|

## 资源情景

服务器 4 张 RTX A6000（各 49,140 MiB），144 逻辑 CPU，503 GiB RAM。22:05 时可用 RAM 429 GiB、运行盘 479 GiB。GPU 0–3 空闲显存约 5,743/23,068/11,960/14,278 MiB，对应利用率 100/23/100/29%。本轮分配 B、F、E 至 1、2、3，G 接 B。仅以可用切片为准。前置读取与哈希 1,122,394,470 字节耗时 2.198 s，约 487 MiB/s，包含缓存影响。

|架构|批量 4 峰值 MiB|512 单次推理 ms|X6a/b 中心 ms|12 进程安装/s|单份 V1 分钟估计|单种子训练 GPU·时估计|单种子评分批处理小时估计|
|---|---:|---:|---:|---:|---:|---:|---:|
|B|101.8|24.3|17.9 / 54.5|10.57|3.34|27.24|6.55|
|E|210.1|29.5|43.5 / 130.4|7.90|4.47|97.75|8.77|
|F|253.5|38.7|45.1 / 136.2|7.03|5.03|146.28|9.85|
|G|327.7|184.7|397.3 / 1249.0|5.78|6.11|215.96|11.98|

前四列为实测，显存为 Torch 分配峰值，进程 RSS 只统计父进程，不能据此推断整机并发峰值。后三列为容量情景。以重放第二轮秒数乘 $7419/4$、主模型及三补集合计 3 倍、60 轮。评价按每份 $2120/吞吐$ 秒，24 份等效 V1，加每轮折外 7,419 与探针 848 各按每安装评分成本的 0.4 倍。实际正式探针的串行部分、拥塞、写盘、模型宽度与触发次数会改变结果。

- 三种子 17/29/43 固定。B/E/G 合计约 1,023 GPU·时、983 评分核时。F 晋级后四族约 1,462 GPU·时、1,338 评分核时，另按每训练进程占一核计约 1,462 核时。三卡三队按当前入口种子顺序执行，B 后接 G 的关键路径约 $3(27.24+6.55+215.96+11.98)/24=32.7$ 天。按有效利用率 80% 约 41 天。
- 按封版 B/E/F/G 各 7/5/2/7 个重训变体计，另需约 7,451 GPU·时和 6,959 评分核时。全体主试验加这些重训约 8,913 GPU·时、17,210 核时（含训练进程）。三卡理想均摊约 135 天，80% 约 169 天。仍需另计 V2/V4、X6b、历史基线评分、额外前沿及故障恢复。上述推算用于容量预警，G 和各精搜变体必须以实际多轮和完整端点复估。
- 单次运行的显存已验证。共享资源持续可用性和全周期磁盘容量尚无保证。启动前按实际每轮、端点存储增长率及保留轮数校验容量，禁止通过清除历史产物腾挪空间。

正式命令、恢复、负责人取舍和签核见[执行手册](FORMAL_TRAINING_EXECUTION_GUIDE.md)。候选配置按同阶段完整 V1 选择，424 监控不裁决。正式上限由晋级配置的 Train 探针轨迹及机时按统一规则选择 30/60/100，正式最佳共同轮在后续三种子训练中确定。
