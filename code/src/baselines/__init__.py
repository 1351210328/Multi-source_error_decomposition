"""V12 外部全球顶刊 8 大 SOTA 对照基线导出包（S1–S4 单机在线 + S5–S8 跨机型批维 GPU 元学习）。"""
from src.baselines.classical_sota import (
    POEVJMKronKrigPredictorV12,
    POEVJMLSPredictorV12,
    PhysResMLPPredictorV12,
    UniversalREMLGPPredictorV12,
)
from src.baselines.meta_sota import (
    ANPMultiHeadModelV12,
    PhysDKTModelV12,
    PhysDeepONetModelV12,
    PhysTNPDModelV12,
)

__all__ = [
    "ANPMultiHeadModelV12",
    "POEVJMKronKrigPredictorV12",
    "POEVJMLSPredictorV12",
    "PhysDKTModelV12",
    "PhysDeepONetModelV12",
    "PhysResMLPPredictorV12",
    "PhysTNPDModelV12",
    "UniversalREMLGPPredictorV12",
]
