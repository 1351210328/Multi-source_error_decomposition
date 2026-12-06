# B/E/G 正式训练发布验收

北京时间 2026 年 12 月 6 日 21:31，服务器在同一不可变执行版上完成两次只读预检和一次 dry-run。9 项逻辑任务、输入签封和执行签名逐次一致。训练输出目录在检查前后均未创建，验收时正式训练进程为 0。[两次预检及 dry-run 原始回执](formal_release_v3_01/)

|核验项|实测结果|
|---|---|
|正式执行提交|4c9aec088574c99358dcad89e660f02f5ab3ba89，部署 1,397 个 Git 文件|
|GP 生产提交|76607dddcbff8dc741384989661f35582e10f7dd；Main 和三个 Shadow 共 32 个文件逐个 SHA-256 复算，并实际反序列化 GP 和 C 图|
|唯一训练清单|[formal/launch_manifest.json](../../../configs/deep_learning_competition/formal/launch_manifest.json)，SHA-256 为 `85b4b512d256ccb5b3dcb38c6128b6ae7a47e7a0fb2e85abd862b53686655a21`|
|概率模块|可见及隐藏分支均为 K1 六维 ARD + A2 公开尺寸幅值；重复共享系数 0.3；方案 C 使用请求六轴标准差；X6a 逐轮，X6b 在保留权重上独立诊断|
|数据|Train 7,419、Validation 2,120，安装交叉 0；28,617 个分片、12,625,278,869 字节逐文件复算。Test-ID 1,060、Test-OOD 2,399 只核验审计清单与 ID 摘要|
|训练队列|B/E/G × 17/29/43。F 退出，A/C/D 为历史基线。全部 9 个任务均待授权，3 个 G 任务还须等待各自 B 权重冻结|
|G 依赖|绑定 B 的 V1_COMPLETE、三种子最早共同保留 Epoch、同种子、同折和权重 SHA。重新加载时再次核对发布、配置、GP 与图签封|
|评分与保存|每轮 424 个监控安装，每 5 轮 2,120 个完整 V1，最短 15 轮、连续三次无有效改进早停；检查邻近轮次，入围 V2/V4；14 坐标、182 保护格、2,000 次配对 Bootstrap|
|资源快照|144 个可调度 CPU，空闲内存 444.0 GiB，训练盘可用 299.1 GiB；4 张 RTX A6000 均满足 8,192 MiB 门槛。派发时再次检查|
|发布测试|本次服务器 17 项通过；更早的 127 项回归保留为独立历史证据。[当次测试输出](formal_release_v3_01/integration_report.txt)|
|授权|训练等待负责人批准；Test 授权关闭|

## 正式配置与输出

共同配置为 AdamW、批量 4、权重衰减 0.0001、梯度裁剪 2、dropout 0、最多 60 轮。本次发布保留原筛选配置文件字节。

|模型|学习率|宽度与专属参数|配置文件 SHA-256|
|---|---:|---|---|
|B|0.001|128|76c7379de3bf7c358d9cbe491554ceeb96228b64891e7c6b76a6fcf9faee3dcb|
|E|0.001|96，ISAB 2、诱导点 32、头数 4、查询块 64|bd3ebc708fa9473abfa9840a9378a9c3241e63872db2f0164fb722df8314cee2|
|G|0.0001|96，消息传递 3 层、边宽 32、残差权重 0.01|be63aa22263c779bbf766956019215727ee8934f877d37de9e790fb2eb679279|

运行 ID 为 `ger_frozen_20261206_v3_ard`。只读前置目录为 `/mnt/sda/ubuntu/isaac-sim-development/Multi-source_error_decomposition/deep_learning_formal/ger_frozen_20261206_v3_ard/prerequisites`。训练输出预留于独立的 `/mnt/sda/ubuntu/isaac-sim-development/Multi-source_error_decomposition/deep_learning_formal/ger_frozen_20261206_v3_ard_formal_01`，三个架构分别写入 B/E/G，内部按种子和 Epoch 存储。未来授权回执绑定的队列摘要为 `4168c4a1e8acc72902b82b73c2d96559a04a9675e57f93e2604fcdfdfec82ea2`。B/E 可在负责人批准后分批调度。同一次队列批准覆盖 G，待 B 条件满足后签发对应任务。模型特定统计和正式权重在相应轮次生成。

[执行手册](../../../docs/implementation/FORMAL_TRAINING_EXECUTION_GUIDE.md) · [完整发布清单](FINAL_RELEASE_MANIFEST.json) · [配置及前置文件摘要](FINAL_CONFIG_HASH_MANIFEST.json) · [机器可读状态](FINAL_TRAINING_READINESS.json)
