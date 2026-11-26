"""Support-only pose-group cross-fitting for a nominal-link total-position correction."""

import numpy as np
import torch
from scipy.spatial import cKDTree
from .mechanics import terms


def design(rows, J, free, scale):
    n = len(J)
    rot = rows["link_frames"][:, 1:]  # internal frames after the first revolute joint
    basis = [
        (J[:, :3] * free).reshape(n, 3, -1),
        rot.permute(0, 2, 1, 3).reshape(n, 3, -1),
        rows["fr"],
    ]
    # Fixed translational connection errors and gravity-induced joint deflections.
    # There is no independent rotation of the installation or first-axis frame.
    a = rows["axes"]
    lever = (rows["p"][:, None] - rows["origins"]) / scale
    gp = torch.cross(a, lever, dim=-1)
    blocks = []
    gravity = gp.new_tensor([0.0, 0.0, -1.0])
    for j in range(6):
        d = (rows["origins"][:, j:] - rows["origins"][:, j, None]) / scale
        tau = (torch.cross(a[:, j, None].expand_as(d), d, dim=-1) * gravity).sum(-1)
        dynamic = 0.1 * gp[:, j, :, None] * tau[:, None, :]
        blocks.append(dynamic)
    basis.extend(blocks)
    return torch.cat(basis, -1)


def solve(As, Aq, ys, precision):
    X = As.flatten(0, 1)
    shape = X.shape
    w = 1 / (1 + precision.clamp_min(0) / ys.square().mean().clamp_min(0.001))
    dr = 3.0e-4
    ridge = ys.new_tensor(dr)
    I = torch.eye(min(shape), dtype=ys.dtype)

    def coef(weight):
        v = weight.repeat_interleave(3).sqrt()
        F = v[:, None] * X
        b = v * ys.flatten()
        if shape[1] > shape[0]:
            return F.T @ torch.linalg.solve(F @ F.T + ridge * I, b)
        return torch.linalg.solve(F.T @ F + ridge * I, F.T @ b)

    for _ in range(3):
        beta = coef(w)
        err = (As @ beta - ys).norm(dim=1)
        w = (
            0.7 * torch.quantile(err, 0.5).clamp_min(0.015) / err.clamp_min(0.005)
        ).clamp(0.025, 1.0) / (
            1.0 + precision.clamp_min(0) / ys.square().mean().clamp_min(0.001)
        )
    return Aq @ beta


def pose_groups(q):
    x = q.detach().numpy()
    parent = list(range(len(q)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in cKDTree(x).query_pairs(0.5, p=np.inf):
        parent[root(i)] = root(j)
    by = {}
    for i in range(len(q)):
        by.setdefault(root(i), []).append(i)
    return sorted(by.values(), key=lambda ids: min(tuple(x[i]) for i in ids))


def subset(rows, indices):
    return {k: v[indices] for k, v in rows.items()}


def correction(model, public, base_total, prior, geom_s, geom_q, predict, group_mass):
    s = public["support"]
    q = public["query"]
    y = public["observed"][:, :3]
    groups = pose_groups(s["q"])
    if len(groups) < 5:
        return torch.zeros_like(base_total)
    known = public["mask"].bool()
    free = (~known).double()
    As = design(s, geom_s, free, public["reach"])
    Aq = design(q, geom_q, free, public["reach"])
    mu_s = geom_s[:, :3] @ prior
    mu_q = geom_q[:, :3] @ prior
    precision = public.get("support_extra_variance_mm2", y.new_zeros(len(s["q"])))
    # Fit each candidate to two folds and score on genuinely unseen support poses.
    held_error = []
    differences = []
    for fold in range(3):
        test_groups = groups[fold::3]
        ids = [i for group in test_groups for i in group]
        it = torch.as_tensor(ids, dtype=torch.long)
        other = torch.ones(len(y), dtype=torch.bool)
        other[it] = False
        tmp = dict(
            public,
            support=subset(s, other),
            query=subset(s, it),
            observed=public["observed"][other],
            angle_mask=public["angle_mask"][other],
            support_extra_variance_mm2=precision[other],
        )
        cv = predict(model, tmp, refine=False, exact_mechanics=False)["total"][:, :3]
        a = tmp["support"]
        b = tmp["query"]
        ma, mb = group_mass(model, a, b, y[other], public["rating"])
        local = []
        for row, m in ((a, ma), (b, mb)):
            com = torch.where(
                row["com_mask"].bool(), row["com"], model.com_prior[None, :]
            )
            J, _ = terms(row, public["reach"], public["rating"], m, com)
            local.append((design(row, J, free, public["reach"]), J[:, :3] @ prior))
        alt = local[1][1] + solve(
            local[0][0], local[1][0], y[other] - local[0][1], precision[other]
        )
        start = 0
        for group in test_groups:
            sl = slice(start, start + len(group))
            held_error.append(cv[sl] - y[it[sl]])
            differences.append(alt[sl] - cv[sl])
            start += len(group)
    levels = (0.25, 0.5, 0.75, 1.0)
    choices = []
    for t in levels:
        gain = torch.stack(
            [
                (e.abs().mean() - (e + t * d).abs().mean())
                for e, d in zip(held_error, differences)
            ]
        )
        choices.append(
            float(gain.mean() - 0.7 * gain.std(unbiased=False) / np.sqrt(len(gain)))
        )
    best = int(np.argmax([0.0, *choices]))
    if not best:
        return torch.zeros_like(base_total)
    alternative = mu_q + solve(As, Aq, y - mu_s, precision)
    return levels[best - 1] * (alternative - base_total)
