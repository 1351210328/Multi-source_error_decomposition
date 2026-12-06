"""Grouped cross-fitting inside a single public support prefix."""
from dataclasses import replace
from hashlib import sha256

import numpy as np

from src.models.ger_v0.public import Request, numeric


def group_folds(unique, *, leave_one_out=False):
    """Label *unique* unscaled commands independently of row order and loads."""
    if len(unique) < 2:
        raise ValueError("X6b unavailable with fewer than two unique commands")
    keys = np.where(unique == 0, 0., unique).astype("<f8")
    data = [q.tobytes() for q in keys]
    order = sorted(range(len(data)), key=lambda i: (sha256(b"731:" + data[i]).digest(), data[i]))
    folds = np.empty(len(order), dtype=int)
    k = len(order) if leave_one_out else min(5, len(order))
    folds[order] = np.arange(len(order)) % k
    return folds


def command_groups(request):
    q = np.stack([row.q for row in request.support])
    unique, inverse, count = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    return unique, inverse.ravel(), count


def held_out_requests(request, *, leave_one_out=False):
    """Internal requests allow nonstandard prefix lengths and carry no withheld pose."""
    unique, inverse, _ = command_groups(request)
    folds = group_folds(unique, leave_one_out=leave_one_out)[inverse]
    for k in range(folds.max() + 1):
        keep = np.flatnonzero(folds != k)
        held = np.flatnonzero(folds == k)
        configs, indices = np.unique(inverse[held], return_inverse=True)
        yield held, Request(
            "A", request.robot, tuple(request.support[i] for i in keep),
            tuple(request.observations[i] for i in keep),
            tuple(request.support[i] for i in held), indices.ravel(), unique[configs],
        )


def centers(request, predict, mode="X6a", *, leave_one_out=False):
    """predict returns either query G/E or a (support, query) pair, in mm/rad."""
    if mode not in ("X6a", "X6b") or (leave_one_out and mode != "X6b"):
        raise ValueError("Invalid innovation mode")
    full = replace(request, task="A")
    prediction = predict(full)
    if isinstance(prediction, tuple):
        support, query = prediction
    else:
        support, query = None, prediction
    query = numeric(query, (len(full.query), 12))
    n = len(full.support)
    if mode == "X6a":
        if support is None:
            unique, inverse, _ = command_groups(full)
            support = predict(replace(full, query=full.support, indices=inverse, query_q=unique))
        return numeric(support, (n, 12)), query

    # Construct each center solely from the complement and the public nominal rows.
    out = np.empty((n, 12))
    for held, partial in held_out_requests(full, leave_one_out=leave_one_out):
        value = predict(partial)
        out[held] = numeric(value[1] if isinstance(value, tuple) else value, (len(held), 12))
    return out, query


def neighbors(unique, spatial, mode):
    weights = spatial.copy()
    if mode == "X6b":
        folds = group_folds(unique)
        weights[folds[:, None] == folds] = 0.
    elif mode == "X6a":
        np.fill_diagonal(weights, 0.)
    else:
        raise ValueError("Invalid innovation mode")
    total = weights.sum(axis=1, keepdims=True)
    return np.divide(weights, total, out=np.zeros_like(weights), where=total > 0)


def kernel_for(base, request):
    from .geometry import canonical_law, is_canonical
    if is_canonical(base):
        return canonical_law(base, request.robot, np.stack([r.q for r in request.support]))
    limits = request.robot.limits
    if getattr(base, "geometry", None) is not None:
        from .geometry import specialize
        rows = request.support + request.query
        return specialize(base, limits, np.stack([row.q for row in rows]),
                          np.stack([row.tcp[:3, 3] for row in rows]))
    if limits is None:
        return base.hidden_kernel, base.joint_scale
    return base.visible_kernel, np.ptp(limits, axis=1)
