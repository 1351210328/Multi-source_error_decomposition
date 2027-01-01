"""V12 精准 512 支撑池与零浪费查询集情节构建器及 SE(3) 左图册合成/反解契约。

核心特性：
1. 接收经空间分层随机交错切分出的精确 `512` 个唯一支撑构型与剩余 `128 / 256 / 384` 个唯一查询构型；
2. 严禁查询集出现支持集构型，且经 0.02 切比雪夫防近邻泄漏与同工作空间同分布校验；
3. 原生预建四类标准支撑嵌套序列：
   - `fold0_R1_support`：标准 5 载轮转单次采样（含多载弹性激励，且 `b=512` 时覆盖高比例唯一构型）；
   - `fold0_singleload_R1_support`：纯单载单次采样，**`b=512` 精确覆盖全部 512 个互不相同构型**；
   - `fold0_R2_support` / `fold0_R3_support`：允许同一 `(构型, 负载)` 重复采样 `2–3` 次的标准序列。
"""
from __future__ import annotations

import numpy as np

from .assets import nested_order, select_special
from .kinematics import chart_exp, chart_log
from .types import BUDGETS_V12, NUM_LOADS, NUM_REPEATS, SUPPORT_CONFIGS_EXACT


def compose_v12(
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
        raise ValueError("Non-finite values in GER-v12 pose composition")

    total = (g + e)[:, :, None, :] + r_arrivals
    if np.any(np.linalg.norm(total[..., 3:], axis=-1) >= np.pi - 1e-6):
        raise ValueError("Total rotation error exceeds SE(3) principal logarithm chart")
    pose_mat = chart_exp(total) @ t00[:, :, None, :, :]
    return total, pose_mat


def recover_v12(t00: np.ndarray, pose_mat: np.ndarray) -> np.ndarray:
    """将 SE(3) 实测位姿反解回相对于名义位姿 T00 的左图册切空间误差。"""
    return chart_log(pose_mat @ np.linalg.inv(t00[:, :, None, :, :]))


class InstallationEpisodeBuilderV12:
    """在 N_q x 5 x 3 观测网格上构建零浪费精准 512 支撑池与同工作空间查询索引表。"""

    def __init__(
        self,
        q: np.ndarray,
        groups: dict[int, list[int]],
        equiv: dict[int, int],
        near: set,
        pairs: set,
        support_group_ids: set[int],
        query_group_ids: set[int],
        *,
        num_loads: int = NUM_LOADS,
        num_repeats: int = NUM_REPEATS,
    ):
        self.q = np.array(q, dtype=float, copy=True)
        self.groups = groups
        self.equiv = equiv
        self.near = near
        self.pairs = pairs
        self.support_group_ids = set(support_group_ids)
        self.query_group_ids = set(query_group_ids)
        self.num_loads = int(num_loads)
        self.num_repeats = int(num_repeats)

        self.support_configs = sorted(i for g in self.support_group_ids for i in self.groups[g])
        self.query_configs = sorted(i for g in self.query_group_ids for i in self.groups[g])
        if len(self.support_configs) != SUPPORT_CONFIGS_EXACT:
            raise ValueError(
                f"支撑池构型数必须精确为 {SUPPORT_CONFIGS_EXACT}，实际 {len(self.support_configs)}"
            )
        if len(self.support_configs) + len(self.query_configs) != len(self.q):
            raise ValueError("支撑构型与查询构型未构成全构型网格的完整划分")

        # 严格校验零重叠、零近邻(<=0.02)与零逆解对跨折泄漏
        select_special(
            "regular",
            self.support_configs,
            self.query_configs,
            equivalence=self.equiv,
            near=self.near,
            inverse_pairs=self.pairs,
        )

    def build_tables(self, selection_seed: int) -> dict[str, np.ndarray]:
        """编码用于写入 episodes.npz 的紧凑 int16 情节索引表。"""
        rng = np.random.default_rng(selection_seed)
        support_groups = {g: self.groups[g] for g in sorted(self.support_group_ids)}
        rows = {
            i: [(i, l, k) for l in range(self.num_loads) for k in range(self.num_repeats)]
            for i in self.support_configs
        }
        # 构型优先轮转：前 512 个条件恰好遍历全部 512 个互不相同构型并均衡分布 5 档负载；
        # 当后续抽样多载同构型差分或 R2/R3 时也能自然涵盖多载与 2-3 次重复
        condition_order = tuple(
            dict.fromkeys(
                row[:2]
                for row in nested_order(
                    support_groups,
                    [row for i in self.support_configs for row in rows[i]],
                    selection_seed,
                )
            )
        )
        # 为在标准 b=512 (R1) 评测中同时给模型提供同构型变载弹性激励与高空间覆盖，
        # 按 65% 独立构型 (~332 构型 × 1 载) + 35% 跨载配对 (~90 构型 × 2 载) 混排前 512 条；
        # 同时单独提供 100% 512 互不相同构型的纯单载表 `fold0_singleload_R1_support`！
        first_round = list(condition_order[:SUPPORT_CONFIGS_EXACT])  # 精确 512 个互不相同构型
        second_round = list(condition_order[SUPPORT_CONFIGS_EXACT : 2 * SUPPORT_CONFIGS_EXACT])
        # 构建嵌套交错序列：确保任意前缀 b in {16..512} 中均有约 65% 新构型 + 35% 同构型第 2 档负载
        interleaved_r1: list[tuple[int, int]] = []
        used_r1: set[tuple[int, int]] = set()
        idx_1, idx_2 = 0, 0
        seen_q: set[int] = set()
        while len(interleaved_r1) < BUDGETS_V12[-1]:
            # 每 3 条安排 2 条新构型 + 1 条已出现构型的第 2 档负载（若可用）
            if len(interleaved_r1) % 3 == 2 and idx_2 < len(second_round):
                # 找一条其构型已在 seen_q 中的第 2 档负载记录
                picked = None
                for j in range(idx_2, len(second_round)):
                    cand = second_round[j]
                    if cand[0] in seen_q and cand not in used_r1:
                        picked = cand
                        second_round[idx_2], second_round[j] = second_round[j], second_round[idx_2]
                        idx_2 += 1
                        break
                if picked is not None:
                    interleaved_r1.append(picked)
                    used_r1.add(picked)
                    continue
            if idx_1 < len(first_round):
                cand = first_round[idx_1]
                idx_1 += 1
                if cand not in used_r1:
                    interleaved_r1.append(cand)
                    used_r1.add(cand)
                    seen_q.add(cand[0])
            elif idx_2 < len(second_round):
                cand = second_round[idx_2]
                idx_2 += 1
                if cand not in used_r1:
                    interleaved_r1.append(cand)
                    used_r1.add(cand)
            else:
                break

        tables: dict[str, np.ndarray] = {
            "budgets": np.array(BUDGETS_V12, dtype=np.int32),
            "support_configs": np.array(self.support_configs, dtype=np.int16),
            "query_configs": np.array(self.query_configs, dtype=np.int16),
            "fold0_query_conditions": np.array(
                [(i, l) for i in self.query_configs for l in range(self.num_loads)],
                dtype=np.int16,
            ),
        }

        # 标准 R1（含同构型多载激励，且唯一构型数高达 ~342 个）
        k_rand = rng.integers(0, self.num_repeats, size=len(interleaved_r1))
        tables["fold0_R1_support"] = np.array(
            [(i, l, int(k)) for (i, l), k in zip(interleaved_r1, k_rand, strict=True)],
            dtype=np.int16,
        )
        # 纯单载 R1（512 个样本 100% 构型互不相同，随机固定 1 档代表负载）
        single_l = int(rng.integers(0, self.num_loads))
        k_single = rng.integers(0, self.num_repeats, size=SUPPORT_CONFIGS_EXACT)
        sup_perm = rng.permutation(self.support_configs)
        tables["fold0_singleload_R1_support"] = np.array(
            [(int(i), single_l, int(k)) for i, k in zip(sup_perm, k_single, strict=True)],
            dtype=np.int16,
        )
        # 含 2 次 / 3 次同构型同负载重复采样的 R2 / R3 标准表
        for repeats in (2, 3):
            sup_order = [(i, l, k) for (i, l) in interleaved_r1 for k in range(repeats)]
            tables[f"fold0_R{repeats}_support"] = np.array(sup_order[: BUDGETS_V12[-1]], dtype=np.int16)

        return tables
