"""Same world-frame queries and nested, physical supports across the full 8–256 ladder."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
ROOT = STAGE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.world_sources_v4.data.world_data import episode_class, open_scene as open_world, scene_ids

BUDGETS = (8, 16, 32, 64, 128, 256)
LAYOUTS = ("paired", "spread")


class WorldContext:
    def __init__(self, master, order, budget, layout):
        self.master = master
        self.layout = layout
        self.indices = [master.index_by_row[int(i)] for i in order[:budget]]
        sr = order[:budget]
        unique_poses = len(set(master.scene._rows.pose[sr]))
        super().__init__(master.scene, master.fold, budget, unique_poses, master.seed,
                         master.profile, master.missing_rate, sr, master.query_rows)

    def _make_context(self):
        # Generate nominal data, anonymous groups and missingness only once; select
        # fixed source rows from that common context so equal rows stay identical.
        master = self.master
        old = master.context()
        self._tokens_by_index = master._tokens_by_index
        ctx = dict(old)
        ctx["inputs"] = dict(old["inputs"], support=[old["inputs"]["support"][i] for i in self.indices])
        records = old["metadata"]["records"]
        ctx["metadata"] = dict(old["metadata"], records=dict(records, support=[records["support"][i] for i in self.indices]))
        return ctx


@lru_cache(maxsize=6)
def _world_episode(base_class):
    # Inherited numeric and task methods resolve the collection-scoped physical root.
    return type("WorldEpisode", (WorldContext, base_class), {})


def order_support(scene, groups, rng):
    # Groups keep near-duplicate poses on the same side. One physical pose per
    # group is eligible for support. Each chosen row is an actual original row.
    by_pose_mass = defaultdict(lambda: defaultdict(list))
    for i, (pose, mass) in enumerate(zip(scene._rows.pose, scene._rows.mass)):
        by_pose_mass[int(pose)][int(mass)].append(i)
    choices = []
    for g in groups:
        poses = scene.groups[int(g)]
        tag = poses[int(rng.integers(len(poses)))]
        records = by_pose_mass[int(tag[1:])-1]
        loads = rng.permutation(sorted(records))
        rows = [int(rng.choice(records[int(m)])) for m in loads]
        choices.append(rows)
    spread = [rs[j] for j in range(max(map(len, choices))) for rs in choices if j < len(rs)]
    paired = [i for j in range(0, max(map(len, choices)), 2) for rs in choices for i in rs[j:j+2]]
    if min(len(spread),len(paired)) < max(BUDGETS):
        raise ValueError("Insufficient distinct observed pose–load conditions for the full ladder")
    return {k:np.asarray(v[:max(BUDGETS)],dtype=np.int32) for k,v in zip(LAYOUTS,(paired,spread))}


@lru_cache(maxsize=6)
def _partitions(scene, seed):
    if scene.frame != "scene":
        raise ValueError("Only world-frame scenes are eligible")
    rng = np.random.default_rng(scene._official.stable_seed("world-budget-partition-v1",scene.physical_id,seed))
    a,b=np.array_split(rng.permutation(len(scene.groups)),2)
    folds=[]
    for support_groups,query_groups in ((a,b),(b,a)):
        pool=np.flatnonzero(np.isin(scene.group_by_row,support_groups)).astype(np.int32)
        qr=np.flatnonzero(np.isin(scene.group_by_row,query_groups)).astype(np.int32)
        rng.shuffle(qr)
        folds.append((support_groups,pool,qr))
    return folds


@lru_cache(maxsize=12)
def _masters(scene, seed, profile, missing_rate):
    if profile not in scene._official.PROFILES or not 0 <= missing_rate <= 1:
        raise ValueError("Unsupported field-visibility setting")
    out=[]
    for fold,(_,pool,qr) in enumerate(_partitions(scene,seed)):
        # Canonical full-pool row order also keeps field masks and token mapping
        # fixed when only the support draw changes. Unselected rows never reach
        # the network; WorldEpisode.context exposes only the requested support.
        nposes=len(np.unique(scene._rows.pose[pool]))
        master=episode_class(scene.physical_id)(scene,fold,len(pool),nposes,seed,profile,missing_rate,pool,qr)
        master.index_by_row={int(row):i for i,row in enumerate(pool)}
        out.append(master)
    return out


@lru_cache(maxsize=12)
def _orders(scene, partition_seed, support_seed):
    out=[]
    for fold,(groups,_,_) in enumerate(_partitions(scene,partition_seed)):
        rng=np.random.default_rng(scene._official.stable_seed("world-budget-support-v1",scene.physical_id,partition_seed,support_seed,fold))
        out.append(order_support(scene,rng.permutation(groups),rng))
    return out


def episodes(scene, n_support, seed, profile="mixed", layout="paired", missing_rate=.5, support_seed=None):
    """Two exhaustive query folds. Changing only support_seed preserves all query identities."""
    if n_support not in BUDGETS or layout not in LAYOUTS:
        raise ValueError("Unknown support budget or layout")
    seed=int(seed)
    orders=_orders(scene,seed,seed if support_seed is None else int(support_seed))
    masters=_masters(scene,seed,profile,float(missing_rate))
    factory=_world_episode(episode_class(scene.physical_id))
    return tuple(factory(master,o[layout],n_support,layout) for master,o in zip(masters,orders))
