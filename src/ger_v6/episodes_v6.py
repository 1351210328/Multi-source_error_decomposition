"""GER-v6 Unified Episode & Observation Composition Contract (merging legacy Task A/B).

In GER-v6 (Option R-B):
- R is an installation-unique configuration-conditioned distribution-parameter field
  q -> (mu_R(q), Sigma_R(q)), and every physical arrival (q_i, load_l, repeat_k) is an
  independent draw from N(mu_R(q_i), Sigma_R(q_i)).
- Because there is no artificial sweep-shared field split, legacy Task A (same-sweep) and
  Task B (cross-sweep) collapse cleanly into ONE unified multi-source decomposition and
  probabilistic pose-error prediction task.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _sub in ("geu_v5_2_1", "geu_v5_2", "geu_v5"):
    _p = str(ROOT / "docs" / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from geu_v5.physics import chart_exp, chart_log  # noqa: E402
from geu_v5.tasks import BUDGETS, configuration_groups, nested_order, select_special, split_groups  # noqa: E402
from .elastic_v6 import NUM_LOADS_V6

NUM_REPEATS_V6 = 3


def compose_v6(
    t00: np.ndarray,
    g: np.ndarray,
    e: np.ndarray,
    r_arrivals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compose SE(3) left-chart error coordinates g(q,l) + e(q,l) + r(q,l,k) into observed poses."""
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
        raise ValueError("Non-finite values in GER-v6 pose composition")

    total = (g + e)[:, :, None, :] + r_arrivals  # (N_q, N_load, N_rep, 6)
    if np.any(np.linalg.norm(total[..., 3:], axis=-1) >= np.pi - 1e-6):
        raise ValueError("Total rotation error exceeds SE(3) principal logarithm chart")
    pose = chart_exp(total) @ t00[:, :, None, :, :]
    return total, pose


def recover_v6(t00: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Invert SE(3) pose back into left-chart tangent error relative to nominal T00."""
    return chart_log(pose @ np.linalg.inv(t00[:, :, None, :, :]))


@dataclass(frozen=True)
class UnifiedEpisodeFold:
    fold: int
    repeats: int
    budget: int
    support: tuple[tuple[int, int, int], ...]
    query_conditions: tuple[tuple[int, int], ...]
    query_arrivals: tuple[tuple[int, int, int], ...]


class InstallationEpisodeBuilderV6:
    """Construct leakage-free 2-fold support/query indices over 400 x 8 x 3 observations."""

    def __init__(
        self,
        q: np.ndarray,
        bounds: np.ndarray,
        modes: tuple[str, ...],
        pairs: set,
        *,
        num_loads: int = NUM_LOADS_V6,
        num_repeats: int = NUM_REPEATS_V6,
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
        """Encode compact int16 episode index tables for episodes.npz."""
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
                tables[f"fold{fold}_R{repeats}_support"] = np.array(sup_order[:BUDGETS[-1]], dtype=np.int16)
                tables[f"fold{fold}_R{repeats}_query"] = np.array(qry_arr, dtype=np.int16)

        return tables
