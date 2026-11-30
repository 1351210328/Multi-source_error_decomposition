# 复现指南

基准提交 3ad9551c14c3412af4dea58e868103967c72750d。公开 USD 依赖由旧审计快照中每型号根层和层摘要固定。v5.1 的复合刚体采集使用 Linux Isaac Sim 6.0 的 OpenUSD，原生对照使用 Windows Isaac Sim 6.0.1 同版本资产与 PhysX CUDA。诊断 Python 3.12.14、NumPy 2.5.4、SciPy 1.18.1。数值复现建议固定 OPENBLAS_NUM_THREADS=2；更换 BLAS 时比对数值公差与 q/位姿有效性，底位舍入可能使字节摘要变化。

重跑旧 v5 报告中的原始命令时使用固定的 v5 基准提交。v5.1 入口显式拒绝将旧 evidence/bounded_validation.json 作为输出。

在仓库根目录使用下列命令。ROOT_ASSETS 指向 Isaac/Robots 目录，OUT 指向独立空目录。公开 USD 由用户的资产安装提供，GitHub 只保存摘要和独立对照的少量数据。以下步骤不会启动全量生成。

~~~bash
python docs/geu_v5_1/extract_usd_mass.py ROOT_ASSETS docs/geu_v5/evidence/usd_snapshot.json.gz OUT/stage_mass.jsonl
python docs/geu_v5/bounded_validation.py docs/geu_v5/evidence/usd_snapshot.json.gz OUT/bounded_metrics.json --stage OUT/stage_mass.jsonl
python docs/geu_v5_1/audit_assets.py docs/geu_v5/evidence/usd_snapshot.json.gz OUT/stage_mass.jsonl docs/geu_v5/split_manifest.json OUT
python docs/geu_v5_1/identifiability.py docs/geu_v5/evidence/usd_snapshot.json.gz OUT/stage_mass.jsonl OUT
python docs/geu_v5_1/rank_precheck.py docs/geu_v5/evidence/usd_snapshot.json.gz OUT/stage_mass.jsonl docs/geu_v5/split_manifest.json OUT/rank_precheck_79.csv
<Isaac Sim python> docs/geu_v5_1/native_gravity_probe.py ROOT_ASSETS docs/geu_v5/evidence/usd_snapshot.json.gz OUT/native_gravity_samples.json
python docs/geu_v5_1/gravity_crosscheck.py docs/geu_v5/evidence/usd_snapshot.json.gz OUT/stage_mass.jsonl OUT/native_gravity_samples.json OUT/gravity_validation.json
~~~

用于静态求解的复合 USD 元数据也可直接使用当前目录的 stage_mass.jsonl。各证据的 .json.gz 用标准 gzip 解压。32 个 PhysX 小探针、数值汇总与几何反例是可公开的最小证据；86,400 条原始浮点数据只在数值计算内存中出现。每个安装的 q 和观察数组有独立的 float64 小端摘要，依靠种子可重算。没有把历史真实位置数据写进审查分支。

回归在 docs/geu_v5 下运行 **python -m unittest discover -s tests -v**。正式预检演练使用 **python -m geu_v5.production ../geu_v5_1 ../geu_v5_1/production_readiness.json missing-owner-receipt.json**，应退出 2。此演练无生产写端。详见 [校验文件](artifact_sha256.txt)。

