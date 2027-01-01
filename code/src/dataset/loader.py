"""GER-v12 角色隔离数据读取器与双真机视图规范入口。"""
from __future__ import annotations

from pathlib import Path
import sys

CODE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.core.dataset_io import ProductionDatasetBaseV12, ReadOnlyTestDatasetBaseV12  # noqa: E402
from src.core.types import (  # noqa: E402
    BUDGETS_V12,
    POS3D_VIEW_V12,
    POSE6D_VIEW_V12,
    VALID_VIEWS_V12,
    EpisodeV12,
    GridV12,
    RecordV12,
    UnifiedRequestV12,
    normalize_view_v12,
)

SIM_BUDGETS_V12: tuple[int, ...] = BUDGETS_V12
VAL_SELECTION_BUDGET_V12: int = 512
SIM_TEST_PRIMARY_BUDGET_V12: int = 512

ProductionV12 = ProductionDatasetBaseV12
ReadOnlyTestDatasetV12 = ReadOnlyTestDatasetBaseV12

__all__ = [
    "EpisodeV12",
    "GridV12",
    "POS3D_VIEW_V12",
    "POSE6D_VIEW_V12",
    "ProductionV12",
    "ReadOnlyTestDatasetV12",
    "RecordV12",
    "SIM_BUDGETS_V12",
    "SIM_TEST_PRIMARY_BUDGET_V12",
    "UnifiedRequestV12",
    "VALID_VIEWS_V12",
    "VAL_SELECTION_BUDGET_V12",
    "normalize_view_v12",
]
