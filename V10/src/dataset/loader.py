"""GER-v10 角色隔离数据读取器（严格同分布随机划分，零跨空间外推）。

支持读取 V10 产出的全部安装分片（`observations.npz`、`truth.npz`、`episodes.npz`），
并直接复用冻结资产链构建标准 `UnifiedRequestV6` 请求，供 V10 模型与所有黑盒基线调用。
"""
from __future__ import annotations

from pathlib import Path
import sys

V10_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = V10_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ger_v6.data_v6 import EpisodeV6, GridV6, RecordV6, UnifiedRequestV6  # noqa: E402
from src.ger_v8.data_v8 import ProductionV8, ReadOnlyTestDatasetV8  # noqa: E402

# V10 虚拟评测唯一合法的 7 档支持集预算梯度
SIM_BUDGETS_V10: tuple[int, ...] = (8, 16, 32, 64, 128, 256, 512)

# V10 验证选模与实测信息缺失对照测试唯一固定的支持集预算
VAL_SELECTION_BUDGET_V10: int = 512
SIM_MISSING_TEST_BUDGET_V10: int = 512

# V10 唯一合法的两大输入档位（共三项细分视图；负载与机器人名义物理信息一律不允许缺失）：
#   1. "full"：全量输入（完整名义物理 + 完整负载 + 实测 3D 位置 + 实测 3D 末端姿态 + 实测关节角）
#   2. "missing_obs_q"：实测信息缺失 A — 仅缺失实测关节角（保留实测 3D 末端姿态，对标 6D 真机）
#   3. "missing_obs_q_rot"：实测信息缺失 B — 实测关节角与实测 3D 姿态双缺失（对标 3D 单靶球真机，兼容别名 "no_orientation" / "missing_obs"）
FULL_VIEW_V10: str = "full"
MISSING_OBS_Q_VIEW_V10: str = "missing_obs_q"
MISSING_OBS_Q_ROT_VIEW_V10: str = "missing_obs_q_rot"
MISSING_OBS_VIEW_V10: str = MISSING_OBS_Q_ROT_VIEW_V10
VALID_VIEWS_V10: tuple[str, ...] = (
    FULL_VIEW_V10,
    MISSING_OBS_Q_VIEW_V10,
    MISSING_OBS_Q_ROT_VIEW_V10,
)


def normalize_view_v10(view: str) -> str:
    """将 V10 视图名称规范化至三项合法标识（兼容 'no_orientation' / 'missing_obs' -> 'missing_obs_q_rot'）。"""
    v = str(view)
    if v in ("no_orientation", "missing_obs"):
        v = MISSING_OBS_Q_ROT_VIEW_V10
    if v not in VALID_VIEWS_V10:
        raise ValueError(
            f"非法 V10 观测视图 {view!r}，仅允许 'full'、'missing_obs_q' 或 'missing_obs_q_rot'（兼容 'no_orientation'）"
        )
    return v


def to_legacy_episode_view_v10(view: str) -> str:
    """将 V10 规范视图映射为底层 EpisodeV6.public_requests 支持的视图键（full 或 no_orientation）。"""
    nv = normalize_view_v10(view)
    return "no_orientation" if nv == MISSING_OBS_Q_ROT_VIEW_V10 else "full"


ProductionV10 = ProductionV8
ReadOnlyTestDatasetV10 = ReadOnlyTestDatasetV8

__all__ = [
    "EpisodeV6",
    "FULL_VIEW_V10",
    "GridV6",
    "MISSING_OBS_Q_ROT_VIEW_V10",
    "MISSING_OBS_Q_VIEW_V10",
    "MISSING_OBS_VIEW_V10",
    "ProductionV10",
    "ReadOnlyTestDatasetV10",
    "RecordV6",
    "SIM_BUDGETS_V10",
    "SIM_MISSING_TEST_BUDGET_V10",
    "UnifiedRequestV6",
    "VALID_VIEWS_V10",
    "VAL_SELECTION_BUDGET_V10",
    "normalize_view_v10",
    "to_legacy_episode_view_v10",
]
