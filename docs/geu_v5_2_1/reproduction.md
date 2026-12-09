# 复现实验

读取远端 main 得到 **11fface27240be132f2e3775e0cab1f80e58bf16**。以该提交的已验证 87 个历史审查文件为基准。新增实现与标量或小型压缩证据位于 docs/geu_v5_2_1。以下命令从仓库根目录运行；shell 示例为 Bash。使用新建的 OUT 暂存计算，原始资产目录保持只读。

## 资产原始测量

服务器 Linux 上的 Isaac Sim 6.0 和 OpenUSD 0.25.11。此次采用原始 Assets/Isaac/6.0/Isaac/Robots 的所有 79 个冻结代表，逐个比对根文件及冻结复合层 SHA-256，并通过 Usd.Stage.Open 在默认时间取值。阶段只读取 USD，无需仿真步进。当前仓库包含两次扫描的压缩结果。已有这两个结果时，可以从下面的 CPU 步骤复算。

~~~bash
D=docs/geu_v5_2_1
V5=docs/geu_v5
OUT=$(mktemp -d)
ASSETS=/mnt/sda/ubuntu/isaac-sim-development/isaac-sim-assets/Assets/Isaac/6.0/Isaac/Robots
KIT=/mnt/sda/ubuntu/isaac-sim-development/isaac-sim
USD=$(echo "$KIT"/extscache/omni.usd.libs-*)
export PYTHONPATH="$USD:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$USD/bin:$KIT/kit:${LD_LIBRARY_PATH:-}"
export PXR_WORK_THREAD_LIMIT=4 OPENBLAS_NUM_THREADS=1
"$KIT/python.sh" "$D/extract_geometry_drives.py" "$ASSETS" "$V5/evidence/usd_snapshot.json.gz" "$V5/split_manifest.json" "$OUT/measured.jsonl"
"$KIT/python.sh" "$D/extract_physical_attributes.py" "$ASSETS" "$V5/split_manifest.json" "$V5/evidence/usd_snapshot.json.gz" "$OUT/physical.jsonl"
gzip -nc "$OUT/measured.jsonl" > "$OUT/usd_geometry_drive.jsonl.gz"
gzip -nc "$OUT/physical.jsonl" > "$OUT/usd_physical_attributes.jsonl.gz"
~~~

## 有界 CPU 复算

使用新的 shell，避免带入 Kit 的动态库搜索路径。验证机为 Windows x64、Python 3.12.14、NumPy 2.5.4、SciPy 1.18.1。旧采样重放可能对 BLAS 和软件版本敏感，构型哈希不一致时应排查版本和排序。G 的共同对照种子、Sobol 序列与限位在 geometry_audit.py 中。独立候选安装种子根为 10521、R 场为 10522，统计探针种子为 521710，另在 field_acceptance.json 中规定阈值。生成过程均为离线数值检查。

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=docs/geu_v5_2_1
OUT=$(mktemp -d)
python "$D/check_server_measurements.py" "$OUT/original_usd_crosscheck.csv"
python "$D/geometry_audit.py" "$OUT" --measured "$D/usd_geometry_drive.jsonl.gz"
for m in 0 1 2; do python "$D/field_cases.py" "$OUT/grids" "$m"; done
python "$D/parameter_sensitivity.py" "$OUT/grids" "$OUT/sensitivity" --candidate-cache "$OUT/candidates"
python "$D/endpoint_audit.py" "$OUT/grids" "$OUT/endpoint"
python "$D/payload_supplement.py" "$OUT/payload_reference_supplement.csv"
python "$D/elastic_ranges.py" "$OUT/elastic_candidate_ranges.csv"
python "$D/field_audit.py" "$OUT/grids" "$OUT/field"
(cd docs/geu_v5 && python -m unittest discover -s tests -v)
python -m unittest discover -s docs/geu_v5_2 -p test_v52.py -v
python -m unittest discover -s "$D" -v
python "$D/parameter_review.py" "$D/generation_parameter_protocol.json"
python "$D/parameter_review.py" "$D/generation_parameter_protocol.json" --full-production
~~~

最后两条分别返回受限范围的 TECHNICALLY_VALIDATED 和预期退出码 2。参数签收须用单独作用域的可信负责人签名，需绑定确切协议及证据摘要。测试没有提供可信私钥或生产调度器。项目原始实测数据、访问凭据和大型二进制观测不随 PR 发布。用 candidate_observation_hashes.csv 可检查每个安装重建结果。本机另设为两个 BLAS 线程时，数值验收通过，但部分浮点末位及数组摘要改变。恢复上述单线程设置，21 张结果表逐字节重现。比较平台变化时应保留这两种判据。[观测校验表](candidate_observation_hashes.csv)

