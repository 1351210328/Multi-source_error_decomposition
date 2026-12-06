# v3 服务器预检

执行版 `4c9aec088574c99358dcad89e660f02f5ab3ba89` 的两次 preflight 与 dry-run 均通过。三次均读取唯一训练清单。重复检查后 32 个签封文件的摘要保持一致、输出目录尚未创建。

- 首次 preflight，UTC 2026-12-06T13:31:16.385676+00:00。[服务器原始 JSON](formal_release_v3_01/preflight_report.json)
- 重复 preflight，UTC 2026-12-06T13:31:36.091782+00:00。[服务器原始 JSON](formal_release_v3_01/preflight_repeat_report.json)
- dry-run，UTC 2026-12-06T13:31:56.329720+00:00。[服务器原始 JSON](formal_release_v3_01/dry_run_report.json)

[逐项验收、完整配置及资源](FINAL_TRAINING_READINESS.md) · [17 项实测输出](formal_release_v3_01/integration_report.txt)
