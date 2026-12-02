# v5.3 回归报告

- v5.2.1 历史测试保留，未覆盖原文件。
- v5.3 新增测试 4 项，全部 PASS。
- 12 个新参数验证安装全部 PASS，86,400 条观测，R 使用长相关长度。
- 真实数据统计行、V9 派生评估和型号映射均由脚本重建。
- R 仅在完整 400 构型场上抽样，负载共享规则保持不变。
- 生产门禁读取 `production_readiness.json`，`production_authorized=false` 且 `full_generation_started=false`。
- 本轮未启动 113,760,000 条全量生成，未训练神经网络，未修改历史 V8/V9 数据。

运行：

~~~powershell
$py = 'E:/1/MyPaper/第二项工作/.research_venv/Scripts/python.exe'
& $py docs/geu_v5_3/real_audit.py
& $py docs/geu_v5_3/v9_audit.py
& $py docs/geu_v5_3/parameter_calibration.py
& $py docs/geu_v5_3/v53_bounded_validation.py
& $py -m unittest discover -s docs/geu_v5_3 -v
~~~
