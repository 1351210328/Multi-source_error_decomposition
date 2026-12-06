# B/E/G 正式训练准入 · 规范 A2

服务器两次完整 preflight 与一次 dry-run 均通过。9 项队列绑定同一个发布签名；正式训练进程为 0，训练输出目录尚未创建。负责人可按执行手册签发本轮训练授权。Test 单独封存。

|项目|已核验值|
|---|---|
|运行 ID|ger_frozen_20261206_v4_a2_geometry|
|正式执行提交|83618a5102c6da4b0c52e7ba1cea8c462922c988|
|Train-only 前置生成提交|913b440a44f9ab95e5330049724e17061c1f8606|
|训练清单 SHA-256|02f9a147312d50e5d572e04c04a188605c25b6e718518e21bcb30d31e8e65609|
|32 文件签封 SHA-256|d3e09a50671b93f1d58dda2975a2e8f929339c7bd56f04e8be1fe6fbcfdf1720|
|完成回执 SHA-256|2e84f5d87bb2ebee0c1d6358f1d46302d8c82459880e73551c24df719028d175|
|队列签名|a4525795a771443fff5ff042219ac8aec64a490acb1b96475299b8f99e130993|
|发布测试|20 项通过；另在真实 Train 结构簇回放 2,990 项幅值检查、396 项短程权重查询子块对照|
|训练数据|7,419 个 Train；2,120 个 Validation，仅用于评分与选权重；安装交叉 0|
|数据审计|28,617 个 Train/Validation 分片，共 12,625,278,869 字节；只读取两类 Test 的清单指纹|
|概率|K1 六维 ARD、规范 A2 或群体先验、共享系数 0.3；X6a 主推理，X6b 独立诊断|

B、E、G 分别使用原封存学习率 0.001、0.001、0.0001；宽度 128、96、96。三者均采用 AdamW、批量 4、权重衰减 0.0001、裁剪 2、dropout 0、最多 60 轮。三个正式种子为 17、29、43。G 仅接受同种子、同折的 B 最早共同保留 V1 权重及对应摘要。F 退出。

每轮 424 个安装监控、每五轮 2,120 个安装完整 V1，最短 15 轮，连续三次完整 V1 无有效改进后停止。正式权重、逐轮 X6a 和保留检查点 X6b 属于未来动态产物。当前的冻结短程权重仅供专项验证。

- A2_FEATURE_CONSISTENCY = PASS
- GP_PREREQUISITES_FROZEN = PASS
- READY_FOR_FULL_TRAINING = PASS
- TRAINING_AUTHORIZATION = PENDING_OWNER_APPROVAL
- TEST_AUTHORIZATION = FALSE

[正式清单](../../../configs/deep_learning_competition/formal/launch_manifest.json) · [发布指纹](FINAL_RELEASE_MANIFEST.json) · [完整测试记录](A2_FEATURE_CONSISTENCY_TESTS.json) · [技术报告](../../../docs/implementation/A2_GEOMETRY_FEATURE_CONSISTENCY_REPORT.md) · [负责人启动手册](../../../docs/implementation/FORMAL_TRAINING_EXECUTION_GUIDE.md)
