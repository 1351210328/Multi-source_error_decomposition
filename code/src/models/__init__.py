"""V10 五条平行机理-数据耦合深度神经网络模型包。

包含：
- `quotient_base`：统一零参数 Pitman 位置-尺度商空间等变底座、24 维广义弹性列均衡、可微有效集 KKT QP 与混合拓扑几何原语；
- `ec_nreml`：路线 1 — 深度核误差对照神经 REML 混合效应网络（`EC-NREML`）；
- `se_pddeq`：路线 2 — 商空间局部收缩深层图注意原始-对偶均衡网络（`SE-PDDEQ`）；
- `po_icnp`：路线 3 — 物理算子引导的多通道等变上下文 Transformer（`PO-ICNP`）；
- `pfg_vnp`：路线 4 — 诱导地标物理因子图 GNN + 腔分布标准阻尼 EP 网络（`PFG-VNP`）；
- `js_pno`：路线 5 — 混合拓扑关节空间伴随耦合谱-交互神经算子（`JS-PNO`）；
- `registry`：统一模型注册表、检查点存取与标准黑盒 `UnifiedRequestV10 -> PredictionV10` 适配器。
"""
from __future__ import annotations

__all__ = [
    "ec_nreml",
    "js_pno",
    "pfg_vnp",
    "po_icnp",
    "quotient_base",
    "registry",
    "se_pddeq",
]
