"""V11 机理-数据耦合深度神经网络模型包（精简纯粹版：仅保留主力架构 EC-NREML）。

包含：
- `quotient_base`：统一零参数 Pitman 位置-尺度商空间等变底座、24 维广义弹性列均衡、可微有效集 KKT QP 与混合拓扑几何原语；
- `ec_nreml`：深度核误差对照神经 REML 混合效应网络（`EC-NREML`，完整保留结构；A3/A4 消融设计标记为【存疑】待新数据集复审）；
- `registry`：统一模型注册表、检查点存取与标准黑盒 `UnifiedRequestV11 -> PredictionV11` 适配器。
"""
from __future__ import annotations

__all__ = [
    "ec_nreml",
    "quotient_base",
    "registry",
]
