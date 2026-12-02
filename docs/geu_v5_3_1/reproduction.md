# v5.3.1 复现方法

1. 使用 Python 3.12 环境。
2. 从 `generation_parameter_protocol.json` 加载配置，不允许调用历史 `ge_case(case,q)` 默认入口。
3. 运行 `asset_freeze_audit.py` 重算 14 个排除资产、65 个活跃代表和安装槽核算。
4. 运行 `expanded_validation.py`，对 65 型各取 4 个独立安装、400 构型、6 负载、3 次重复，并写入流式统计。
5. 运行 `regression_tests.py`。若任一来源比例超过 0.275，生产门禁必须保持 BLOCKED。

本提交未启动 13,000 安装正式生产，也未启动神经网络训练。
