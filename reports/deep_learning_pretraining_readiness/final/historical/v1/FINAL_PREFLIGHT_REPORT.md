# B/E/G 正式启动审查 · 2026-12-06

执行发布版 `7476c37b7943ff20af6f97f3c6044ed489cd52b2`。从 796ca579 的筛选归档逐项复核，部署 1,351 个文件。Git SHA 由发布目录和 DEPLOYMENT_MANIFEST.json 解析，[原始回执](FINAL_PREFLIGHT_REPORT.json)把实际 SHA 与启动清单字节摘要绑定。后续报告归档提交只更新文档和报告。开发目录保留历史未跟踪同步回执，服务器采用独立完整发布树，逐文件比对，拒绝多余文件。请在此执行版运行 [启动手册](../../../docs/implementation/FORMAL_TRAINING_EXECUTION_GUIDE.md)。

|状态|结果|
|---|---|
|DESIGN_FROZEN / IMPLEMENTATION_COMPLETE|PASS|
|TESTS_PASS / PILOT_COMPLETE|PASS|
|CONFIG_FROZEN / DATA_FROZEN|PASS|
|RESOURCE_READY|PASS，按单卡分批|
|PREFLIGHT_PASS|PASS，静态启动及现场核验|
|READY_FOR_FULL_TRAINING|PENDING，按要求的全部实值哈希口径|
|TRAINING_AUTHORIZATION|PENDING_OWNER_APPROVAL|
|TEST_AUTHORIZATION|FALSE|

负责人可以授权从 prepare 开始。当前自动 PASS 覆盖发布、配置、数据、资源和筛选证据。正式 Train 的 GP/物理中心尚无拟合产物，正式方案 C 统计量更依赖逐轮网络，无法在训练前提供全部数值摘要。若要求在首次训练前就具备这些摘要，验收条件与计算顺序冲突。不能用 212 安装的先导统计代填。

## 唯一输入及依赖

[正式清单](../../../configs/deep_learning_competition/formal/launch_manifest.json) · [文件哈希](CONFIG_HASH_MANIFEST.json) · [数据指纹](DATA_FINGERPRINT_MANIFEST.json)

|模型|学习率|宽度|专属参数|文件 SHA-256|
|---|---:|---:|---|---|
|B|0.001|128|Deep Sets|76c7379de3bf7c358d9cbe491554ceeb96228b64891e7c6b76a6fcf9faee3dcb|
|E|0.001|96|ISAB 2、诱导点 32、4 头、PMA、带掩码查询交叉注意力、分块 64|bd3ebc708fa9473abfa9840a9378a9c3241e63872db2f0164fb722df8314cee2|
|G|0.0001|96|消息传递 3、边宽 32、残差权重 0.01|be63aa22263c779bbf766956019215727ee8934f877d37de9e790fb2eb679279|

统一 AdamW、batch 4、衰减 0.0001、梯度裁剪 2、dropout 0、上限 60。文件哈希覆盖原始字节，training_sha256 覆盖规范化 JSON。重新检查 579 份证据，重放 screen/refine、人工选择、F 门槛、LOO 和检查点索引。F 退出，A/C/D 保留历史基线。新队列从空目录独立初始化，无短程权重续接。沿用历史精确恢复测试和实机恢复回执，发布版另跑 7 项启动、8 项评分选择和 1 项 G 依赖测试，16/16 通过，无训练。

每族按轮串行 17、29、43，目录 seed{seed}_epoch{epoch}_{uuid}，保留主权重及三折影子。恢复通过事件、权重、优化器和 RNG 身份核验。B 的 V1_COMPLETE 后从共同保留集合取最早轮供 G 回退，签发绑定 B/v1.json、对应种子和折的全部权重及旁车摘要。启动再查内部 epoch、seed、fold、commit、B 配置。G 身份含物理中心 graph_receipt 和 fallback 摘要。B/G 配置摘要随 cohort 固定。各族签署独立摘要，G 必须等待 B 闭合。

## 数据与概率边界

Train 7,419（53,416,800 观测），合并 Validation 2,120（15,264,000 观测），安装交叉 0。按冻结索引重新校验 28,617 个分片共 12,625,278,869 字节。型号、结构簇、生成器、采样器见数据指纹。Train 用于拟合，Validation 只评分。Test-ID 1,060、Test-OOD 2,399 仅登记审计清单身份。缺失 M-710iC/45M Train 槽 30、R-1000iA/80F Test-OOD 槽 13。读取器拒绝非白名单角色及替换路径，错误记录在 stderr。此为应用层保护。

1. 授权后 B 执行一次 prepare，以全 Train 及三个 4,946 安装补集的真实 R 拟合 Matérn 3/2。核收敛、C 中心和图统计通过后，逐折 hashes.json 和 complete.json 固定输入。E 复用，G 再查中心版本。任何失败阻断 run。
2. 每轮按三折 Train 外推估计方案 C 中心误差与 R 交叉项，X6a 分预算 stats.json 随 monitor 回执锁定，Validation 只读。相同构型跨负载共享，任务 A 同轮，B 跨轮共享 0.3。X6b 保留按构型整组五折排除的独立统计与配对诊断，Phase 5 用相同权重重放，分别报条件均值、联合 NLL、覆盖和跨点协方差。正式 V1 循环只自动运行 X6a。X6b 全量配对执行与归档仍需在后续阶段安排。
3. 主网络逐轮覆盖 7,419，双折、13 预算、五视图按协议轮转。监控 424，每 5 轮完整 2,120，另按监控器触发。完整 V1 用 14 主坐标、182 保护格、配对 2,000 次安装 Bootstrap 和 Pareto。有效改进重置，定期完整检查连续 3 次无改进且至少 15 轮停止。复核末轮和保留轮邻居，三种子共同选轮，分别保存，最终报告均值、标准差及配对差。入围另做 V2/V4。历史 17 列只回顾。

## 资源与启动

北京时间 16:25:57，4×RTX A6000 空闲 12,876 / 8,023 / 31,225 / 30,498 MiB，144 逻辑 CPU，一分钟负载 105.2，503 GiB RAM 可用 434.1，数据盘余 180.1 GiB，输出盘余 330.0 GiB。八线程散列吞吐 622.8 MiB/s，含缓存。后续利用率快照 0/100/100/100%。先等待可用卡再派发。单任务至少 8 GiB 空闲显存、24 CPU、64 GiB 可用内存，输出盘保留 96 GiB（主产物估计 37 GiB，另留前置、日志和事件副本）。日志与权重共用输出盘。每次 prepare/run 重新检查，显存门槛不代表独占算力。

[历史短测](../phase3_short_final/resource_benchmark_report.csv) B/E/G 训练 Torch 峰值约 102/210/328 MiB，父进程 RSS 约 1.14/1.22/1.27 GiB，不含全部子进程。先 B 前置，B 后接 G，第二张有余量时并行 E。主流程推算 1,618 GPU 小时、3,723 CPU 核时，双卡关键路径 52.4 天，80% 利用率 65.5 天，单卡串行按 1,878 作业小时约 78.3 天。前置、V2/V4、X6b 和消融另计。

```bash
python -B -m src.model_competition.full_training preflight --config configs/deep_learning_competition/formal/launch_manifest.json
```

授权后按手册设置 RELEASE、KIND、GPU、独立签核及日志目录，执行签发、验证、记录式 prepare 和 run。初次 preflight 适用于空运行根，已有作业使用原始签核恢复。禁止直接将静态清单传入 run。
