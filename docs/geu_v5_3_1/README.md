# v5.3.1 审查入口

本目录实现 v5.3.1 的显式参数接口、资产冻结审计、真实数据目标定义、65 型扩大验证和回归测试。历史 v5/v5.1/v5.2/v5.2.1/v5.3 目录保持不变。

当前实际结论为 C。资产冻结和 65 型物理求解完成，但 R 单型号比例门禁失败，UR5 精确型号真实联合定标仍为 BLOCKED_PARTIAL，参数不能冻结，正式全量生成未授权。

运行 `asset_freeze_audit.py`、`expanded_validation.py`、`regression_tests.py` 可复核状态。
