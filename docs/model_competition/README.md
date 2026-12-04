# 多架构 Train / Validation 研究

主视图由 Validation 选出 D。完整运行覆盖 7,419 个 Train 和 2,120 个 Validation 安装。

- [比较与预算曲线](VALIDATION_COMPARISON.md) · [模块消融](ABLATION_RESULTS.md) · [最终候选意见](FINAL_MODEL_RECOMMENDATION.md)
- [主实验统计](../../reports/model_competition/ger_20261204_48dafda/) · [补充实验统计](../../reports/model_competition/ger_20261204_48dafda_ablation/)

归档目录保留服务器报告前缀。除 run_manifest.json、training_summary.json、model_comparison.json、validation_metrics.csv、jobs_receipt.json 外，评测说明中的汇总表和细表文件名在归档时加上 validation_ 前缀。按型号和结构细分的非主视图大表保留在服务器报告目录。

- [四种架构及对照](MODEL_ARCHITECTURES.md) · [Deep Sets](SETS.md) · [物理模型](PHYSICS.md)
- [统一评分与统计](EVALUATION.md) · [协议](../../configs/model_competition/protocol.json)
- [基线拟合](../../src/model_competition/baseline.py) · [三种子与物理拟合、评估](../../src/model_competition/run.py) · [运行编排](../../src/model_competition/pipeline.py)

基线训练使用发布提交 48dafdabd6910e220381e5c9896697a4d92a4b00。后续入口核对冻结指纹、基线 SHA、配置与权重哈希。所有入口由 scripts/run_recorded.py 在独立 release 中启动，设置 OPENBLAS_NUM_THREADS、OMP_NUM_THREADS、MKL_NUM_THREADS 为 1。先将 baseline 的输出定为运行目录下的 A，再运行 pipeline，参数为 --run、--dataset、--workers、--devices（三个设备序号）。各任务独立保存日志和检查点，C/D 共用一次训练记录。单项恢复使用 run 的 physics、B_17、B_29、B_43 或 validation 入口。只有相同身份的 Validation 目录可以复用已完成安装。服务器保留权重和安装级统计。

本研究的终点是合并 Validation 的候选选择。
