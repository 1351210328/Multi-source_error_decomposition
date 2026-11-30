"""Support/query contract. Keys and labels stay in the evaluator."""
from __future__ import annotations

from collections import defaultdict, deque
import json
import random

import numpy as np

BUDGETS = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)

PUBLIC_CATEGORIES = {
    "nominal_geometry": ("nominal_chain", "nominal_flange", "nominal_tcp"),
    "load": ("mass_kg", "com_flange_m", "inertia_flange_kg_m2"),
    "geometry_effective": ("effective_geometry",),
    "elastic": ("compliance",),
    "mass_properties": ("link_mass_com",),
    "robot_noise": ("robot_covariance",),
    "sensor_noise": ("sensor_covariance",),
    "support_feedback": ("q_feedback_rad",),
    "support_orientation": ("obs_quat_wxyz",),
}


def split_groups(groups, eligible, seed, maximum_budget=BUDGETS[-1]):
    """Balance groups with respect to actual eligible support records."""
    configs = [q for members in groups.values() for q in members]
    if len(configs) != len(set(configs)) or set(eligible) - set(configs):
        raise ValueError("Configuration-to-group mapping is not a partition")
    if any(len(rows) != len(set(rows)) for rows in eligible.values()):
        raise ValueError("Repeated eligible support record")
    group_order = sorted(groups)
    random.Random(seed).shuffle(group_order)
    weights = {g: sum(len(eligible.get(q, ())) for q in groups[g]) for g in group_order}
    total = sum(weights.values())
    paths = {0: ()}
    for g in group_order:
        for n, subset in list(paths.items()):
            paths.setdefault(n + weights[g], subset + (g,))
    admissible = [n for n in paths if maximum_budget <= n <= total - maximum_budget]
    if not admissible:
        raise ValueError("The two grouped support pools do not have sufficient eligible rows")
    left = set(paths[min(admissible, key=lambda n: (abs(2 * n - total), n))])
    return left, set(group_order) - left


def nested_order(groups, rows, seed):
    """Round-robin configurations, different load conditions, then repeated arrivals."""
    rng = random.Random(seed)
    group_order = sorted(groups)
    rng.shuffle(group_order)
    queues = []
    by_condition = defaultdict(lambda: defaultdict(list))
    for q, load, repeat in rows:
        by_condition[q][load].append(repeat)
    if len(rows) != len(set(rows)):
        raise ValueError("Repeated record ID")
    poses = [q for group in groups.values() for q in group]
    if set(by_condition) - set(poses) or len(poses) != len(set(poses)):
        raise ValueError("Configuration-to-group mapping is not a partition")
    for group in group_order:
        ids = sorted(q for q in groups[group] if q in by_condition)
        rng.shuffle(ids)
        queues.append(deque(ids))
    order = []
    while any(queues):
        for queue in queues:
            if queue:
                order.append(queue.popleft())
    loads = {}
    load_seen = defaultdict(int)
    for q in order:
        loads[q] = sorted(by_condition[q])
        rng.shuffle(loads[q])
        loads[q].sort(key=load_seen.__getitem__)
        if loads[q]:
            load_seen[loads[q][0]] += 1
        for load in loads[q]:
            by_condition[q][load].sort()
            rng.shuffle(by_condition[q][load])
    return [
        (q, load, sequence[repeat])
        for repeat in range(max((len(reps) for q in order for reps in by_condition[q].values()), default=0))
        for idx in range(max(map(len, loads.values()), default=0))
        for q in order if idx < len(loads[q])
        for load in [loads[q][idx]]
        for sequence in [by_condition[q][load]]
        if repeat < len(sequence)
    ]


def coverage(rows):
    conditions = {(q, load) for q, load, _ in rows}
    return {
        "records": len(rows),
        "configurations": len({q for q, _, _ in rows}),
        "conditions": len(conditions),
        "loads": len({load for _, load, _ in rows}),
        "repeat_records": len(rows) - len(conditions),
    }


def axis_delta(a, b, modes):
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if len(modes) != delta.shape[-1] or any(m not in ("periodic", "finite", "multi_turn") for m in modes):
        raise ValueError("Unverified joint axis modes")
    for i, mode in enumerate(modes):
        if mode == "periodic":
            delta[..., i] = (delta[..., i] + np.pi) % (2 * np.pi) - np.pi
    return delta


def configuration_groups(q, modes, scales, inverse_pairs, *, equality=1e-8, near_cutoff=.02):
    """Construct fixed task groups from geometry only, using normalized joint distances."""
    q = np.asarray(q, dtype=float)
    scales = np.asarray(scales, dtype=float)
    if q.ndim != 2 or q.shape[1] != 6 or len(modes) != 6 or scales.shape != (6,) or np.any(scales <= 0):
        raise ValueError("Invalid axes or configured joint scales")
    if not 0 <= equality < near_cutoff or not np.isfinite(q).all() or not np.isfinite(scales).all():
        raise ValueError("Invalid grouping coordinates or thresholds")
    distance = np.max(np.abs(axis_delta(q[:, None], q[None, :], modes)) / scales, axis=-1)
    close = {frozenset((int(a), int(b))) for a,b in np.argwhere(np.triu(distance <= near_cutoff,1))}
    equivalent = {frozenset((int(a), int(b))) for a,b in np.argwhere(np.triu(distance <= equality,1))}

    def components(edges):
        parents = list(range(len(q)))

        def root(x):
            while x != parents[x]:
                parents[x] = parents[parents[x]]
                x = parents[x]
            return x
        for edge in edges:
            a,b = sorted(edge)
            roots = sorted((root(a),root(b)))
            parents[roots[1]]=roots[0]
        return {i:root(i) for i in range(len(q))}

    if any(len(e) != 2 or min(e) < 0 or max(e) >= len(q) for e in inverse_pairs):
        raise ValueError("Invalid pre-registered pair identities")
    equivalent_ids = components(equivalent)
    if any(len({equivalent_ids[i] for i in e}) != 2 or e in close for e in inverse_pairs):
        raise ValueError("An inverse pair needs two non-neighbor configuration branches")
    groups = defaultdict(list)
    for i,g in components(close | inverse_pairs).items():
        groups[g].append(i)
    return dict(groups), equivalent_ids, close


def select_special(kind, support_ids, query_ids, *, equivalence, near, inverse_pairs):
    """Validate explicit exceptions for two diagnostic panels.

    They reuse test installations and have an independent score book. Each
    element of support_ids/query_ids represents a configuration, not a row.
    """
    s, q = set(support_ids), set(query_ids)
    if not s or not q or s & q:
        raise ValueError("Empty task or identical configuration present on both sides")
    if {equivalence[x] for x in s} & {equivalence[x] for x in q}:
        raise ValueError("Equivalent configurations cross the task")
    cross = {frozenset((i, j)) for i in s for j in q}
    if kind == "inverse":
        if not all(any(frozenset((i, j)) in inverse_pairs for i in s) for j in q):
            raise ValueError("Each inverse query needs a preregistered inverse pair")
        if cross & near:
            raise ValueError("Near-neighbor exceptions only belong to local interpolation")
    elif kind == "local":
        if not all(any(frozenset((i, j)) in near for i in s) for j in q):
            raise ValueError("Each local query needs a distinct neighbor")
    elif kind == "regular":
        if cross & (near | inverse_pairs):
            raise ValueError("Near or preregistered pair crosses regular folds")
    else:
        raise ValueError("Unknown evaluation panel")
    return True


def public_payload(rows, visible, *, support, categories=PUBLIC_CATEGORIES, row_features=()):
    """Serialize only the allowed fields. Group and record identities remain private."""
    if set(visible) != set(categories) or any(type(x) is not bool for x in visible.values()):
        raise ValueError("Visibility requires one Boolean per complete category")
    if not visible["nominal_geometry"]:
        raise ValueError("The nominal geometry category is required")
    output = []
    for row in rows:
        public = {"q_cmd_rad": row["q_cmd_rad"], "nominal_tcp_xyz_mm": row["nominal_tcp_xyz_mm"],
                  "nominal_tcp_quat_wxyz": row["nominal_tcp_quat_wxyz"]}
        public.update((k,row[k]) for k in row_features)
        if support:
            public["obs_xyz_mm"] = row["obs_xyz_mm"]
        for name, keys in categories.items():
            if not visible[name] or (not support and name.startswith("support_")):
                continue
            if any(k not in row or row[k] is None for k in keys):
                raise ValueError(f"Incomplete public category {name}")
            public.update((k, row[k]) for k in keys)
        output.append(public)
    task_visible = {k: v for k, v in visible.items() if support or not k.startswith("support_")}
    return json.dumps({"visibility": task_visible, "rows": output}, sort_keys=True, allow_nan=False).encode()

