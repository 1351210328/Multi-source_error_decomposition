# v5.3 复现方法

工作目录为仓库根目录，使用 Python 3.12、NumPy 2.5、SciPy 1.18。服务器 USD 仍使用 v5.2.1 的 OpenUSD 复扫结果，不重新下载资产。设置 `OPENBLAS_NUM_THREADS=1` 和 `OMP_NUM_THREADS=1` 可保持历史数值摘要稳定。

~~~powershell
$py = 'E:/1/MyPaper/第二项工作/.research_venv/Scripts/python.exe'
& $py docs/geu_v5_3/real_audit.py
& $py docs/geu_v5_3/v9_audit.py
& $py docs/geu_v5_3/parameter_calibration.py
& $py docs/geu_v5_3/v53_bounded_validation.py
& $py -m unittest discover -s docs/geu_v5_3 -v
~~~

这些命令只写入审查目录。它们不会调用正式生产入口，也不会创建全量观测。完整生产仍受 `production_readiness.json` 阻断。
