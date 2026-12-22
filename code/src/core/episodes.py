"""V10 统一情节构建与 SE(3) 左图册误差合成/反解契约。"""
from __future__ import annotations

import numpy as np

from .assets import configuration_groups, nested_order, select_special, split_groups
from .kinematics import chart_exp, chart_log
from .types import BUDGETS, NUM_LOADS, NUM_REPEATS


def compose_v10(
    t00: np.ndarray,
    g: np.ndarray,
    e: np.ndarray,
    r_arrivals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """将 SE(3) 左图册误差坐标 g(q,l) + e(q,l) + r(q,l,k) 合成为实测位姿矩阵。"""
    t00, g, e, r_arrivals = map(np.asarray, (t00, g, e, r_arrivals))
    nq, nl = g.shape[:2]
    if (
        g.shape != (nq, nl, 6)
        or e.shape != (nq, nl, 6)
        or t00.shape != (nq, nl, 4, 4)
        or r_arrivals.ndim != 4
        or r_arrivals.shape[:2] != (nq, nl)
        or r_arrivals.shape[3] != 6
    ):
        raise ValueError(
            f"Expected G/E ({nq},{nl},6), T00 ({nq},{nl},4,4), and R ({nq},{nl},K,6); "
            f"got G={g.shape}, E={e.shape}, T00={t00.shape}, R={r_arrivals.shape}"
        )
    if not all(np.isfinite(arr).all() for arr in (t00, g, e, r_arrivals)):
        raise ValueError("Non-finite values in GER-v10 pose composition")

    total = (g + e)[:, :, None, :] + r_arrivals
    if np.any(np.linalg.norm(total[..., 3:], axis=-1) >= np.pi - 1e-6):
        raise ValueError("Total rotation error exceeds SE(3) principal logarithm chart")
    pose_mat = chart_exp(total) @ t00[:, :, None, :, :]
    return total, pose_mat


def recover_v10(t00: np.ndarray, pose_mat: np.ndarray) -> np.ndarray:
    """将 SE(3) 实测位姿反解回相对于名义位姿 T00 的左图册切空间误差。"""
    return chart_log(pose_mat @ np.linalg.inv(t00[:, :, None, :, :]))


class InstallationEpisodeBuilderV10:
    """在 400 x 8 x 3 观测网格上构建严格无泄漏的两折支撑/查询索引表。"""

    def __init__(
        self,
        q: np.ndarray,
        bounds: np.ndarray,
        modes: tuple[str, ...],
        pairs: set,
        *,
        num_loads: int = NUM_LOADS,
        num_repeats: int = NUM_REPEATS,
    ):
        self.q = np.array(q, dtype=float, copy=True)
        if self.q.shape != (400, 6):
            raise ValueError("Expected 400 configurations of 6 joint angles")
        self.num_loads = int(num_loads)
        self.num_repeats = int(num_repeats)
        self.groups, self.equiv, self.near = configuration_groups(
            self.q, modes, np.ptp(bounds, axis=1), pairs
        )
        self.pairs = pairs

    def build_tables(self, selection_seed: int) -> dict[str, np.ndarray]:
        """编码用于写入 episodes.npz 的紧凑 int16 情节索引表。"""
        rows = {
            i: [(i, l, k) for l in range(self.num_loads) for k in range(self.num_repeats)]
            for i in range(len(self.q))
        }
        folds = split_groups(self.groups, rows, selection_seed, maximum_budget=BUDGETS[-1])
        tables: dict[str, np.ndarray] = {"budgets": np.array(BUDGETS, dtype=np.int32)}

        for fold, (left, right) in enumerate((folds, folds[::-1])):
            support_groups = {g: self.groups[g] for g in sorted(left)}
            sids = {i for grp in support_groups.values() for i in grp}
            qids = sorted(i for g in right for i in self.groups[g])
            select_special(
                "regular", sids, qids,
                equivalence=self.equiv, near=self.near, inverse_pairs=self.pairs,
            )

            condition_order = tuple(
                dict.fromkeys(
                    row[:2]
                    for row in nested_order(
                        support_groups,
                        [row for i in sorted(sids) for row in rows[i]],
                        selection_seed,
                    )
                )
            )
            query_conds = np.array(
                [(i, l) for i in qids for l in range(self.num_loads)],
                dtype=np.int16,
            )
            tables[f"fold{fold}_query_conditions"] = query_conds

            for repeats in (1, 2, 3):
                sup_order = [(i, l, k) for (i, l) in condition_order for k in range(repeats)]
                if len(sup_order) < BUDGETS[-1]:
                    raise ValueError("Insufficient support pool for maximum budget 512")
                qry_arr = [(i, l, k) for i in qids for l in range(self.num_loads) for k in range(repeats)]
                tables[f"fold{fold}_R{repeats}_support"] = np.array(sup_order[: BUDGETS[-1]], dtype=np.int16)
                tables[f"fold{fold}_R{repeats}_query"] = np.array(qry_arr, dtype=np.int16)

        return tables
