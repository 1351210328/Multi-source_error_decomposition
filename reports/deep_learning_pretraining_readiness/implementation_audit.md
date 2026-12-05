# 实现与证据审计

本表追踪[封版基准](https://github.com/1351210328/Multi-source_error_decomposition/tree/215a2207640f4ee18c26ccd6722dc08c94e4924d)至[模型实现](../../docs/implementation/MODEL_IMPLEMENTATION_REPORT.md)的覆盖情况。初始服务器批次 [6c42b77](https://github.com/1351210328/Multi-source_error_decomposition/commit/6c42b77925d51611a448eeb78af9521685ec6aa9)通过 107 项测试，并完成 B/E/F/G 两轮恢复与 512 预算探针。随后发现支持任务轮转受乱序影响，旧批次保留为故障追溯，**取消选择资格**。修正版在独立目录从头开始。下表区分代码核查、旧批次实际覆盖和新批次验收条件。最新通过数、资源值、筛选赢家和训练许可须引用对应运行 SHA 的回执。

## 逐项证据

修订代码基准为 [02f6a7b](https://github.com/1351210328/Multi-source_error_decomposition/commit/02f6a7bb5da6a815d5a618aa756dd7b733fba252)。G 的整批冻结回退计入覆盖和损失，跳过优化与调度步，测试 `test_frozen_fallback_batch` 单独约束该行为。

[修订后旧协议快照](first_endpoint_02f6a7b/pilot_training_report.md)记录 848 个 Train 安装下 B 的 10 轮初始配置完整端点，E/F 分别闭合 3/2 轮。[专项证据](initial_a5134dc/unit_test_report.json)与[资源探针](initial_a5134dc/resource_benchmark_report.csv)用于追溯对应代码和规模。当前[限时协议](../../configs/deep_learning_competition/protocol.json)将 Phase 3 改为每型 4 个 Train 安装、3 轮初筛和 6 轮精筛。旧批次的筛选资格、统计表与权重不能转入本轮。当前端点判断只在相同训练范围、版本、种子和评分依赖之间进行。

| 项目 | 可复查的实现和测试 | 验收解释 |
|---|---|---|
| 公开输入、任务与标签边界 | [面板](../../tests/test_dl_panels.py)、[公开接口](../../tests/test_dl_training.py)、[评分隔离](../../tests/test_dl_selection.py) | Phase 3 诊断 212/424 来自原 Train 与合并 Validation，正式 Train 诊断探针保留 848。检查互补安装、公开字段、查询顺序、隐藏负载、五视图和遮蔽后派生。训练样本只把首轮支持 TCP 交给中心网络。 |
| B 与 E | [网络测试](../../tests/test_neural.py)、[前缀打包](../../tests/test_neural_batched.py) | B 对照旧网络。E 检查排列、padding、分块与分批。串行与打包比较不等长前缀预测、反向梯度、后缀隔离以及开启 dropout 时重算的随机状态。 |
| F | [中心与识别路径](../../tests/test_neural.py)、[匹配门槛](../../tests/test_neural_gate.py) | 检查标签仅影响识别分布、解析期望、载荷和跨点系统因子。匹配 E 的门槛、塌缩触发和错配拒绝用合成证据验证。晋级须另有实际第 6 轮匹配 E 的配对结果。F7 比较 0、5、10 轮预热，10 轮方案在第 6 轮仍处部分预热。 |
| G | [物理测试](../../tests/test_neural_physics.py)、[依赖拟合](../../src/model_competition/graph_inputs.py) | 八项测试详见下表。响应先验和图统计只按当前 Train 范围生成，载入时核验特征、核、配置和两个产物哈希。外部 B 需单独保存与绑定。 |
| 核与概率 | [真实场输入](../../src/model_competition/prepare_neural.py)、[概率测试](../../tests/test_innovation_probability.py) | 每个拟合安装固定抽取 64 构型，保留三轮真实 R。检查完整与混合通道对直接稠密高斯解、反馈符号、完整预算和联合评分。验证数值实现后，实际覆盖率和条件分布质量仍由独立评分确定。 |
| X6a/X6b | [影子与归档](../../tests/test_innovation_crossfit.py)、[逐构型留一](../../tests/test_innovation_loo.py) | 构型下所有负载一起留出，篡改留出实测量不得改变对应的中心预测。验证进程间复现、支持乱序、Train 边界和归档排他性。逐构型留一从 Train 与 Validation 各抽每型 1 个，共 53+53 个安装，属于敏感性分析，执行记录与五折结果分开。 |
| 优化器与恢复 | [训练测试](../../tests/test_dl_training.py)、[基准程序](../../src/model_competition/benchmark.py) | 旧批次四网络均在 4 个 Train 安装、有效批量 4 上连续两轮，并从第 1 轮恢复重跑第 2 轮。模型所有张量零容差对比，损失、学习率、调度步、参数变化和梯度范数逐项相等。 |
| Validation | [选择器测试](../../tests/test_dl_selection.py)、[正式驱动测试](../../tests/test_dl_selection_formal.py) | 检查单位、开根顺序、成对安装、14 个主坐标与 182 个预算保护格、触发、早停、恢复和缺许可拒绝。模拟事件验证控制流。实际完整端点需有 2,120 个唯一同序安装及所有预算。 |
| 消融 | [注册表](../../configs/deep_learning_competition/ablations.json)、[控制测试](../../tests/test_dl_selection_ablation.py) | 42 项，32 必做、3 条件必做、7 选做。新模型重训、匹配复用、固定权重重放、独立头或核拟合、分层分析分别登记。旧探针只运行 B2/E2/F3/G5 的单次机制检查，不能据此断言模块收益。 |
| 资源 | [探针范围](../../src/model_competition/benchmark.py) | 旧批次每个模型均覆盖 512 行前向及反向。另用 4 个 Train 安装构造探针统计，对一个 Validation 安装首折逐视图跑两种 X6 和三种统计方案，检查 A/B 与查询中心一致性。吞吐样本为 2 至 32 个安装，实际数量取回执。 |
| 基线与正式入口 | [正式入口约束](../../src/model_competition/formal.py)、[正式训练驱动](../../src/model_competition/full_training.py) | 历史 A/C/D 检查点只读。正式入口核对资格、负责人确认、版本、配置、三种子、依赖哈希和 F 晋级标志。端到端正式训练及 Test 均在本阶段范围外。 |

## 八项物理检查

对照[图实现](../../src/models/ger_neural/graph.py)与生产 FK、静力响应及 C 的公开基。容差按测试中的比较对象列出。

| 项目 | 判据 |
|---|---|
| 单关节解析 | 力臂绝对误差至多 $10^{-10}$ m，正方向力矩 9.81 N·m，绝对误差至多 $10^{-9}$ N·m。 |
| 六轴 FK | 逐轴原点、方向、当前相对边累乘及法兰位姿与生产值绝对误差至多 $10^{-10}$，长度单位 m。 |
| 左图与笛卡尔 Jacobian | 中心差分步长 $10^{-6}$ rad。位置导数 $10^{-7}$ m/rad，左图平移 $10^{-4}$ mm/rad，旋转 $10^{-7}$ rad/rad。 |
| 力矩和 C 响应 | 力矩绝对容差 $10^{-9}$ N·m、相对容差 $10^{-10}$，响应基绝对与相对容差均 $10^{-10}$。 |
| 质量、质心与工具 | 力矩序列 $0,9.81,19.62,-9.81,0$ N·m，绝对容差 $10^{-9}$ N·m。显式分拆和已合并工具比较，防重复计重。 |
| 边互逆 | 正反变换乘积与单位阵、两向共享长度绝对误差至多 $10^{-11}$。 |
| 零头 | 零初始化下逐元素等于 C 的 G/E MAP 中心。 |
| 掩码和留组 | 缺字段路由至匹配 B，留出实测量不能经 MAP 或集合编码泄漏。 |

## 差异、处置及复核条件

1. **训练轮转修复。** 初始实现把洗牌后次序带入轮转，不能保证每个安装按预定周期轮换任务。修订后的 [task_slot](../../src/model_competition/training.py)按稳定安装序号、轮次与折求槽位，洗牌只改变读取顺序。检查 `test_task_cycle` 和 `test_rating_hidden`，后者覆盖手工构造 `no_load` 请求夹带额定负载的拒绝路径。新版须重跑测试、探针和筛选，禁止拼接早期轮次或挪用旧权重。
2. **核及中心误差。** Train 核拟合保留估计的共享系数供诊断，实际神经路径按任务固定 0.3。统计 C 的实现逐折按互补核尺度标准化 $\delta,r$，合并矩，再按部署核尺度还原偏差和方差。此路径与先还原每折物理单位再统一缩放在折间尺度不同时存在差异。复核时比较折间尺度、两种汇总下的偏差与方差、反馈和条件覆盖，归档单位约定。不能从矩阵可分解推断校准通过。
3. **误差估计与诊断。** 检查每个完整 OOF 表恰有 $2\times13\times N$ 个请求、影子互补范围各自匹配、无重复留出安装。查 `stats.json` 的可辨识列、秩、条件数、配对计数、父方差回退和行方差下限。`moments.npz` 的分半矩支持后续独立闭合复核。X6a 与 X6b 分开估计表，比较反馈、支持偏差、A/B Joint NLL、覆盖与跨构型相关，并保留原查询中心相等检查。
4. **筛选和资源。** 修订批次核对 `resource_benchmark_report.csv` 与 `hyperparameter_selection_report.csv` 所属 SHA、运行目录及回执。区分 4 安装恢复试验、212 安装筛选、424 监控和完整 2,120 端点。正式训练默认上限 60 轮，使用完整 7,419 个 Train 安装并保留 848 个 Train 诊断探针。容量估算计入主模型、三个影子、统计估计、两种 X6、评分、写盘和恢复。进程峰值、GPU 已分配峰值与整机并发上限分别记录。G 核对冻结 B 的同种子同折来源，F 核对匹配 E 和必要的 F7 结果。
5. **授权边界。** 本审计记录实现和测试范围。完整训练许可依赖新版筛选闭环、资源记录、配置与依赖 SHA、运行清单以及负责人验收。维护者应按同一运行版本核对测试、筛选和启动清单，跨版本结果只用于定位问题。任何必需证据缺失均阻止签发 `READY_FOR_FULL_TRAINING=PASS`。
