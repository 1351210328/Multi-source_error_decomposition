# 实验记录

**深度学习 Phase 1 已封版，全量训练验收未通过。** [训练协议 §§4–6](DEEP_LEARNING_HYPERPARAMETER_PROTOCOL.md)规定每轮 424 监控，每 5 轮及触发时全评 2,120。神经候选用 X6a 和统计方案 C，按完整 V1 十项核心指标、Pareto 和配对区间选权。至少观察 15 轮，连续三次定期无有效改善且期间无额外改善才停。入围复核 V2/V4 和[必做 X6 对照](../design/DEEP_LEARNING_ABLATION_DESIGN.md)。历史名次仅供复现。Test 须在冻结与独立授权后执行。

- [正式实验设计](EXPERIMENTAL_DESIGN.md) · [已归档的首轮比较](../model_competition/README.md)
- [深度学习研究与模型设计](../design/README.md) · [后续训练和权重选择方案](DEEP_LEARNING_HYPERPARAMETER_PROTOCOL.md) · [八阶段路线图](DEEP_LEARNING_DEVELOPMENT_ROADMAP.md)

[生产前独立验收](../geu_v5_3_2/production_preflight_report.md)与[服务器历史产物导航](../protocol/SERVER_ARTIFACTS.md)。完整观测和中间文件保存在服务器。
