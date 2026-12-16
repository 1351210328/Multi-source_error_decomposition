"""GER-v8 严格角色隔离数据读取器与跨工况外推任务构建器。

提供以下核心功能：
1. ProductionV8（仅暴露 Train 与 Validation）与 ReadOnlyTestDatasetV8（仅暴露 Test-ID 与 Test-OOD）。
2. 标准双折交叉、5 种观测视图 x 13 档支撑预算的统一评估请求。
3. 直接检验多源误差分解核心科学命题的专用外推评估协议：
   - 跨负载外推（Payload Extrapolation）：仅在轻载（<= 30% 额定负载）下标定 -> 在未见位形下预测
     重载/偏心负载（65%、70% 偏心、80% 额定负载）位姿误差。
   - 带缓冲带跨空间外推（Buffered Spatial Extrapolation）：在源半工作空间（q_1 <= 中位数 - 10 deg）标定 ->
     跨越局部高斯过程核函数已衰减的 20 deg 关节缓冲带（q_1 >= 中位数 + 10 deg）进行跨区域预测。
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ger_v6.data_v6 import (  # noqa: E402
    EpisodeV6,
    GridV6,
    RecordV6,
    TRAIN_VAL_ROLE_MAP,
    UnifiedRequestV6,
    _load_verified_catalog,
    _sha256,
)
from src.models.ger_v0.data import VIEWS  # noqa: E402
from src.models.ger_v0.public import BUDGETS, Observation, Robot, Row  # noqa: E402

TEST_ROLE_MAP = {
    "Test-ID": "Test-ID",
    "Test-OOD": "Test-OOD",
}

LIGHT_LOAD_INDICES = (0, 1, 2)        # 0%、15%、30% 同轴轻载工况索引
HEAVY_LOAD_INDICES = (4, 5, 7)        # 65%、80% 同轴重载 + 70% YZ 偏心重载工况索引


class ProductionV8:
    """经哈希审计的生产读取器，严格仅暴露 GER-v8 的 Train 与 Validation 划分集。"""

    def __init__(
        self,
        dataset_root: Path,
        *,
        manifest_path: Path = ROOT / "configs/split_manifest_v6.json",
        report_dir: Path,
    ):
        self.root = Path(dataset_root).resolve()
        self.assets, self._catalog = _load_verified_catalog(
            self.root, Path(manifest_path), Path(report_dir), TRAIN_VAL_ROLE_MAP
        )

    def records(self, role: str) -> list[RecordV6]:
        if role not in ("Train", "Validation"):
            raise PermissionError(f"ProductionV8 forbids access to split {role!r}")
        return list(self._catalog[role])

    def grid(self, rec: RecordV6, *, observations: bool = True) -> GridV6:
        d = self.root / rec.directory
        if _sha256(d / "observations.npz") != rec.shards["observations.npz"]:
            raise ValueError(f"Checksum mismatch: {d / 'observations.npz'}")
        with np.load(d / "observations.npz", allow_pickle=False) as pub:
            return GridV6(
                q=pub["q_rad"].astype(np.float64),
                nominal=pub["nominal_m"].astype(np.float64),
                loads=pub["payload_kg"].astype(np.float64),
                com=pub["payload_com_m"].astype(np.float64),
                robot=self.assets[rec.signature],
                actual=pub["pose_m"].astype(np.float64) if observations else None,
            )

    def episodes(self, rec: RecordV6, grid: GridV6, *, repeats: int = 1) -> tuple[EpisodeV6, EpisodeV6]:
        d = self.root / rec.directory
        if _sha256(d / "episodes.npz") != rec.shards["episodes.npz"]:
            raise ValueError(f"Checksum mismatch: {d / 'episodes.npz'}")
        with np.load(d / "episodes.npz", allow_pickle=False) as tables:
            t_dict = {k: tables[k] for k in tables.files}
        return (EpisodeV6(grid, t_dict, 0, repeats=repeats), EpisodeV6(grid, t_dict, 1, repeats=repeats))

    def _load_truth(self, rec: RecordV6) -> dict[str, np.ndarray]:
        d = self.root / rec.directory
        if _sha256(d / "truth.npz") != rec.shards["truth.npz"]:
            raise ValueError(f"Checksum mismatch: {d / 'truth.npz'}")
        with np.load(d / "truth.npz", allow_pickle=False) as tr:
            return {k: tr[k].astype(np.float64) for k in tr.files}

    def train_labels(self, rec: RecordV6) -> dict[str, np.ndarray]:
        if rec.role != "Train":
            raise PermissionError("train_labels only allowed on Train split")
        return self._load_truth(rec)

    def validation_labels(self, rec: RecordV6) -> dict[str, np.ndarray]:
        if rec.role != "Validation":
            raise PermissionError("validation_labels only allowed on Validation split")
        return self._load_truth(rec)


class ReadOnlyTestDatasetV8:
    """严格隔离的只读测试读取器，仅暴露 GER-v8 的 Test-ID 与 Test-OOD 划分集。"""

    def __init__(
        self,
        dataset_root: Path,
        *,
        manifest_path: Path = ROOT / "configs/split_manifest_v6.json",
        report_dir: Path,
    ):
        self.root = Path(dataset_root).resolve()
        self.assets, self._catalog = _load_verified_catalog(
            self.root, Path(manifest_path), Path(report_dir), TEST_ROLE_MAP
        )

    def records(self, role: str) -> list[RecordV6]:
        if role not in ("Test-ID", "Test-OOD"):
            raise PermissionError(f"ReadOnlyTestDatasetV8 only exposes Test-ID/Test-OOD, got {role!r}")
        return list(self._catalog[role])

    def grid(self, rec: RecordV6) -> GridV6:
        d = self.root / rec.directory
        if _sha256(d / "observations.npz") != rec.shards["observations.npz"]:
            raise ValueError(f"Checksum mismatch: {d / 'observations.npz'}")
        with np.load(d / "observations.npz", allow_pickle=False) as pub:
            return GridV6(
                q=pub["q_rad"].astype(np.float64),
                nominal=pub["nominal_m"].astype(np.float64),
                loads=pub["payload_kg"].astype(np.float64),
                com=pub["payload_com_m"].astype(np.float64),
                robot=self.assets[rec.signature],
                actual=pub["pose_m"].astype(np.float64),
            )

    def episodes(self, rec: RecordV6, grid: GridV6, *, repeats: int = 1) -> tuple[EpisodeV6, EpisodeV6]:
        d = self.root / rec.directory
        if _sha256(d / "episodes.npz") != rec.shards["episodes.npz"]:
            raise ValueError(f"Checksum mismatch: {d / 'episodes.npz'}")
        with np.load(d / "episodes.npz", allow_pickle=False) as tables:
            t_dict = {k: tables[k] for k in tables.files}
        return (EpisodeV6(grid, t_dict, 0, repeats=repeats), EpisodeV6(grid, t_dict, 1, repeats=repeats))

    def test_labels(self, rec: RecordV6) -> dict[str, np.ndarray]:
        if rec.role not in ("Test-ID", "Test-OOD"):
            raise PermissionError("Invalid test record role")
        d = self.root / rec.directory
        if _sha256(d / "truth.npz") != rec.shards["truth.npz"]:
            raise ValueError(f"Checksum mismatch: {d / 'truth.npz'}")
        with np.load(d / "truth.npz", allow_pickle=False) as tr:
            return {k: tr[k].astype(np.float64) for k in tr.files}


def build_payload_extrapolation_episode(
    grid: GridV6,
    ep: EpisodeV6,
    view: str = "full",
    budget: int = 128,
) -> tuple[UnifiedRequestV6, np.ndarray, np.ndarray]:
    """构建“轻载（0/15/30%）支撑集 -> 未见重载/偏心负载（65/70偏心/80%）查询集”跨负载外推任务。"""
    if grid.actual is None:
        raise ValueError("Grid actual observations must be loaded")
    hidden_load = view in ("native", "no_load")
    robot = Robot.from_public(grid.robot_view(view))
    show_flange = view not in ("native", "no_physical") and grid.robot.get("nominal_chain", {}).get("mask")

    def make_row(q_i: int, l_i: int) -> Row:
        nom = grid.nominal[q_i, l_i].copy()
        return Row(
            grid.q[q_i].copy(),
            nom,
            nom if show_flange else None,
            None if hidden_load else np.asarray(grid.loads[l_i]).copy(),
            None if hidden_load else grid.com[l_i].copy(),
        )

    # 从当前折所有可用支撑位形中筛选仅属于 LIGHT_LOAD_INDICES 的支撑三元组
    sup_q_unique = []
    seen_q = set()
    for q_i, _, _ in ep.support:
        qi = int(q_i)
        if qi not in seen_q:
            seen_q.add(qi)
            sup_q_unique.append(qi)

    light_triples = [(qi, li, 0) for qi in sup_q_unique for li in LIGHT_LOAD_INDICES]
    sel_sup = light_triples[:min(budget, len(light_triples))]

    sup_rows = tuple(make_row(q_i, l_i) for q_i, l_i, _ in sel_sup)
    sup_obs = tuple(
        Observation(
            grid.actual[q_i, l_i, k_i, :3, 3].copy(),
            None if view == "no_orientation" else grid.actual[q_i, l_i, k_i, :3, :3].copy(),
        )
        for q_i, l_i, k_i in sel_sup
    )

    # 严格在与支撑集不相交的查询位形及 HEAVY_LOAD_INDICES 重载工况上构建查询集
    qry_conds = np.array([(int(qi), int(li)) for qi in ep.configs for li in HEAVY_LOAD_INDICES], dtype=int)
    qry_rows = tuple(make_row(int(qi), int(li)) for qi, li in qry_conds)
    lut = {int(c): idx for idx, c in enumerate(ep.configs)}
    indices = np.array([lut[int(qi)] for qi, _ in qry_conds], dtype=int)

    req = UnifiedRequestV6(
        support_budget=len(sup_rows),
        view=view,
        robot=robot,
        support=sup_rows,
        observations=sup_obs,
        query=qry_rows,
        indices=indices,
        query_q=grid.q[ep.configs].copy(),
    )
    return req, qry_conds, ep.configs.copy()


def build_buffered_spatial_extrapolation_episode(
    grid: GridV6,
    view: str = "full",
    budget: int = 128,
    gap_deg: float = 20.0,
    seed: int = 808,
) -> tuple[UnifiedRequestV6, np.ndarray, np.ndarray] | None:
    """构建以 `gap_deg` 度 J1 关节缓冲带相隔离的“源半工作空间 -> 目标半工作空间”跨空间外推任务。"""
    if grid.actual is None:
        raise ValueError("Grid actual observations must be loaded")
    q1 = grid.q[:, 0]
    med = float(np.median(q1))
    half_gap = 0.5 * np.deg2rad(gap_deg)
    src_q = np.flatnonzero(q1 <= med - half_gap)
    tgt_q = np.flatnonzero(q1 >= med + half_gap)
    if len(src_q) < 24 or len(tgt_q) < 24:
        return None

    hidden_load = view in ("native", "no_load")
    robot = Robot.from_public(grid.robot_view(view))
    show_flange = view not in ("native", "no_physical") and grid.robot.get("nominal_chain", {}).get("mask")

    def make_row(q_i: int, l_i: int) -> Row:
        nom = grid.nominal[q_i, l_i].copy()
        return Row(
            grid.q[q_i].copy(),
            nom,
            nom if show_flange else None,
            None if hidden_load else np.asarray(grid.loads[l_i]).copy(),
            None if hidden_load else grid.com[l_i].copy(),
        )

    rng = np.random.default_rng(seed)
    all_src_pairs = [(int(qi), int(li)) for qi in src_q for li in range(len(grid.loads))]
    perm = rng.permutation(len(all_src_pairs))[:min(budget, len(all_src_pairs))]
    sel_sup = [(*all_src_pairs[i], 0) for i in perm]

    sup_rows = tuple(make_row(qi, li) for qi, li, _ in sel_sup)
    sup_obs = tuple(
        Observation(
            grid.actual[qi, li, ki, :3, 3].copy(),
            None if view == "no_orientation" else grid.actual[qi, li, ki, :3, :3].copy(),
        )
        for qi, li, ki in sel_sup
    )

    qry_conds = np.array([(int(qi), int(li)) for qi in tgt_q for li in range(len(grid.loads))], dtype=int)
    qry_rows = tuple(make_row(int(qi), int(li)) for qi, li in qry_conds)
    lut = {int(c): idx for idx, c in enumerate(tgt_q)}
    indices = np.array([lut[int(qi)] for qi, _ in qry_conds], dtype=int)

    req = UnifiedRequestV6(
        support_budget=len(sup_rows),
        view=view,
        robot=robot,
        support=sup_rows,
        observations=sup_obs,
        query=qry_rows,
        indices=indices,
        query_q=grid.q[tgt_q].copy(),
    )
    return req, qry_conds, tgt_q.copy()
