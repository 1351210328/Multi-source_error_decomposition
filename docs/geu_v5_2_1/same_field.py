"""Experiment A: one installation-wide field table, two disjoint configuration folds."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation

from field_cases import V52
from geu_v5.tasks import BUDGETS, configuration_groups, nested_order, select_special, split_groups
from observations import labels, public_payload
from field_sampling import sample


@dataclass(frozen=True)
class EpisodeIndex:
    fold: int
    repeats: int
    budget: int
    support: tuple
    query: tuple


class Installation:
    """All labels reside in the offline evaluator. The public boundary is render()."""

    def __init__(self, q, bounds, modes, pairs, nominal, g, e, spec, *, identity):
        self.q = np.array(q, copy=True)
        if self.q.shape != (400,6) or np.shape(nominal) != (400,6,4,4):
            raise ValueError("One complete 400-configuration installation with six loads required")
        self.nominal = nominal
        r = sample(self.q, bounds, modes, spec, **identity, sweeps=3)
        self.truth, self.pose = labels(nominal, g, e, r)
        self.groups, self.equiv, self.near = configuration_groups(
            q, modes, np.ptp(bounds, axis=1), pairs)
        self.pairs = pairs

    def episodes(self, selection_seed):
        rows = {i: [(i,l,k) for l in range(6) for k in range(3)] for i in range(400)}
        folds = split_groups(self.groups, rows, selection_seed)
        for fold,(left,right) in enumerate((folds, folds[::-1])):
            groups = {g:self.groups[g] for g in sorted(left)}
            sids = {i for group in groups.values() for i in group}
            qids = sorted(i for group in right for i in self.groups[group])
            select_special("regular", sids, qids, equivalence=self.equiv, near=self.near,
                           inverse_pairs=self.pairs)
            # Preserve the v5.1 condition order. Choose repeats globally within the episode.
            condition_order = tuple(dict.fromkeys(row[:2] for row in nested_order(
                groups, [row for i in sorted(sids) for row in rows[i]], selection_seed)))
            for repeats in (1,2,3):
                order = tuple((i,l,k) for i,l in condition_order for k in range(repeats))
                query = tuple((i,l,k) for i in qids for l in range(6) for k in range(repeats))
                for budget in BUDGETS:
                    if len(order) < budget:
                        raise ValueError("Insufficient support pool")
                    yield EpisodeIndex(fold, repeats, budget, order[:budget], query)

    def render(self, refs, visibility, *, support, context):
        """Read both sides from this installation. context(i,l) supplies category metadata only."""
        rows = []
        for i,l,k in refs:
            row = dict(context(i,l))
            nominal = self.nominal[i,l]
            row.update(q_cmd_rad=self.q[i].tolist(), nominal_tcp_xyz_mm=(1000*nominal[:3,3]).tolist(),
                       nominal_tcp_quat_wxyz=Rotation.from_matrix(nominal[:3,:3]).as_quat()[[3,0,1,2]].tolist(),
                       episode_sweep=k)
            if support:
                actual = self.pose[i,l,k]
                row.update(obs_xyz_mm=(1000*actual[:3,3]).tolist(),
                           obs_quat_wxyz=Rotation.from_matrix(actual[:3,:3]).as_quat()[[3,0,1,2]].tolist())
            rows.append(row)
        return public_payload(rows, visibility, support=support)

