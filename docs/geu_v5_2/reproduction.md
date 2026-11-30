# 复现

本轮基准为 9de9c961d0b966a84a74b856ccea6f70f00e0178。数值环境 Python 3.12.14、NumPy 2.5.4、SciPy 1.18.1、OPENBLAS_NUM_THREADS=2。运行目录是仓库根，新建单独输出目录。公开 USD 大文件由基准快照的摘要和物理复合阶段清单锁定。

~~~bash
python docs/geu_v5_2/validate.py out-v52
python docs/geu_v5_2/statistics_audit.py out-v52/random_field_metrics.json out-v52/bounded_metrics.json.gz
python -m unittest discover -s docs/geu_v5_2 -v
cd docs/geu_v5
python -m unittest discover -s tests -v
~~~

独立报告保存逐安装 q、G、E、R、总误差摘要，R 使用小端 float64。未上传原始 86,400 行数据，也未改写历史验证结果。记录见 [逐安装摘要](bounded_metrics.json.gz) 和 [输出文件校验](artifact_sha256.txt)。

