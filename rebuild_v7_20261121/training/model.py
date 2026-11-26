"""From-scratch support-conditioned neural calibration with an optional conservative bounded-field update."""

from pathlib import Path
import numpy as np
import torch
from torch import nn
from .mechanics import terms, exact, scale_flex
from .bounded import update


class SceneModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.controller = nn.Sequential(
            nn.Linear(14, 28),
            nn.SiLU(),
            nn.Linear(28, 20),
            nn.SiLU(),
            nn.Linear(20, 10),
        )
        self.mass_response = nn.Sequential(
            nn.Linear(5, 12), nn.SiLU(), nn.Linear(12, 1)
        )
        self.register_buffer("center_coef", torch.zeros(3, 15, dtype=torch.float64))
        self.register_buffer("spread_coef", torch.zeros(3, 15, dtype=torch.float64))
        self.register_buffer("bound_coef", torch.zeros(3, 3, dtype=torch.float64))
        self.register_buffer("bound_sd", torch.full((3,), 0.8, dtype=torch.float64))
        self.register_buffer("amplitude_coef", torch.zeros(3, dtype=torch.float64))
        self.register_buffer("com_prior", torch.zeros(3, dtype=torch.float64))
        self.register_buffer("mass_sd", torch.tensor(0.2, dtype=torch.float64))
        self.register_buffer("mass_prior", torch.tensor(0.25, dtype=torch.float64))
        self.double()


def load_model(checkpoint):
    c = torch.load(Path(checkpoint), weights_only=True, map_location="cpu")
    net = SceneModel()
    net.load_state_dict(c["state_dict"])
    return net.eval()


def kernel(a, b, h, ma, mb):
    d = torch.cdist(a["xyz"], b["xyz"]).square()
    angle = (1 - (a["quat"] @ b["quat"].T).square()).clamp_min(0)
    sq = (
        torch.cdist(
            torch.cat(
                (torch.sin(torch.deg2rad(a["q"])), torch.cos(torch.deg2rad(a["q"]))), 1
            ),
            torch.cat(
                (torch.sin(torch.deg2rad(b["q"])), torch.cos(torch.deg2rad(b["q"]))), 1
            ),
        ).square()
        / 6.0
    )
    pose = torch.exp(-d / (2 * h[0] ** 2) - angle / (2 * h[1] ** 2))
    smooth = torch.exp(-d / (2 * (3 * h[0]) ** 2) - angle / (2 * (2 * h[1]) ** 2))
    tok = (
        (a["group"][:, None] >= 0) & (a["group"][:, None] == b["group"][None])
    ).double()
    return (
        pose
        + 0.4 * smooth
        + h[2] * torch.exp(-sq / (2 * h[3] ** 2))
        + h[4] * tok * pose
        + ma[:, None] * mb[None, :] * h[5]
        + 0.12
    )


def group_mass(net, s, q, y, rating):
    baseline = net.mass_prior.clamp(0.02, 0.9)
    center = y.mean(0)
    v = y - center
    scale = y.square().mean().sqrt().clamp_min(0.1)

    def fill(row):
        match = (
            (row["group"][:, None] >= 0)
            & (row["group"][:, None] == s["group"][None, :])
        ).double()
        count = match.sum(1, keepdim=True)
        weights = match / count.clamp_min(1.0)
        E = torch.cat(
            (
                weights @ v / scale,
                weights @ (v.norm(dim=1, keepdim=True) / scale),
                torch.log1p(count) / 4.0,
            ),
            1,
        )
        pred = torch.sigmoid(
            torch.logit(baseline) + net.mass_response(E).flatten()
        ).clamp(0.0, 1.0)
        known = match * s["kg_mask"][None, :]
        given = known.sum(1)
        shared = known @ (s["kg"] / rating) / given.clamp_min(1.0)
        return torch.where(
            row["kg_mask"].bool(),
            row["kg"] / rating,
            torch.where(given > 0, shared, pred),
        )

    return fill(s), fill(q)


def predict(net, public, refine=True, exact_mechanics=True):
    s = public["support"]
    q = public["query"]
    reach, rating = public["reach"], public["rating"]
    y = public["observed"].clone()
    y[:, 3:] = torch.deg2rad(y[:, 3:]) * reach
    am = public["angle_mask"].bool()
    mask = public["mask"].bool()
    new = y.new_tensor
    geo = new([1.0, np.log(reach / 1000), np.log(rating)])
    prior = geo @ net.center_coef
    sd = (geo @ net.spread_coef).clamp(-7.0, 6.0).exp()
    prior = torch.cat((prior[:9], prior[9:].clamp_min(0.0)))
    x = public["theta"]
    known = torch.cat(
        (x[:3], torch.deg2rad(x[3:9]) * reach, x[9:] * scale_flex(reach, rating))
    )
    prior = torch.where(mask, known, prior)
    sy = y[:, :3]
    rad = sy.square().mean().sqrt().clamp_min(0.03)
    features = torch.cat(
        (
            geo[1:],
            torch.log1p(rad)[None],
            torch.log1p(sy.abs().mean(0)),
            s["xyz"].std(0, unbiased=False),
            new([np.log(len(y)) / 5]),
            torch.stack(
                (
                    mask.double().mean(),
                    am.double().mean(),
                    s["kg_mask"].mean(),
                    s["com_mask"].mean(),
                )
            ),
        )
    )
    z = net.controller(features)
    f = torch.tanh(z)
    h = torch.stack(
        (
            0.28 * torch.exp(1.5 * f[0]),
            0.52 * torch.exp(f[1]),
            0.15 * torch.exp(f[2]),
            0.8 * torch.exp(f[3]),
            0.1 * torch.exp(f[4]),
            torch.exp(f[5]),
        )
    )
    ms, mq = group_mass(net, s, q, sy, rating)
    cs = torch.where(s["com_mask"].bool(), s["com"], net.com_prior[None, :])
    cq = torch.where(q["com_mask"].bool(), q["com"], net.com_prior[None, :])
    S, _ = terms(s, reach, rating, ms, cs)
    Q, _ = terms(q, reach, rating, mq, cq)
    K = kernel(s, s, h, ms, ms)
    amp = torch.exp((geo @ net.amplitude_coef + f[6]).clamp(-5, 5))
    noise = 0.003 + 0.06 * torch.exp(2.0 * f[7])
    an = 0.006 + 0.045 * torch.exp(2 * f[8])
    extra = public.get("support_extra_variance_mm2", torch.zeros_like(y[:, 0]))
    L = torch.linalg.cholesky(K + torch.diag(noise + extra / (amp * amp)))
    # Whiten the unknown 15-dimensional state. Known components have zero prior variance.
    widths = sd * (~mask).double() * torch.exp(f[9])
    X = (
        torch.linalg.solve_triangular(
            L, S[:, :3].reshape(len(y), -1), upper=False
        ).reshape(-1, 15)
        * widths
        / amp
    )
    e = y - torch.einsum("ncp,p->nc", S, prior)
    hvec = X.T @ (
        torch.linalg.solve_triangular(L, e[:, :3], upper=False).flatten() / amp
    )
    normal = X.T @ X + torch.eye(15, dtype=y.dtype, device=y.device)
    if am.any():
        rot = S[am, 3:, :].reshape(-1, 15) * widths / an
        normal = normal + rot.T @ rot
        hvec = hvec + rot.T @ (e[am, 3:].flatten() / an)
    est = prior + widths * torch.linalg.solve(normal, hvec)
    est = torch.cat((est[:9], est[9:].clamp_min(0.0)))

    def physical(rows, theta, J, m, com):
        if exact_mechanics:
            return exact(rows, theta, reach, rating, m, com)
        return torch.stack(
            (
                J[:, :, :3] @ theta[:3],
                J[:, :, 3:9] @ theta[3:9],
                J[:, :, 9:] @ theta[9:],
            ),
            1,
        )

    supp = physical(s, est, S, ms, cs).sum(1)
    base = physical(q, est, Q, mq, cq)
    residual = y[:, :3] - supp[:, :3]
    cross = kernel(q, s, h, mq, ms)
    phi = cross @ torch.cholesky_solve(residual, L)
    unknown = torch.cat((phi, torch.zeros_like(phi)), dim=1)
    allparts = torch.cat((base, unknown[:, None]), 1)
    total = allparts.sum(1)
    if exact_mechanics and (~mask).any():
        from .link_residual import correction

        with torch.no_grad():
            delta = correction(
                net, public, total[:, :3], prior, S, Q, predict, group_mass
            )
        unknown = torch.cat((phi + delta, torch.zeros_like(phi)), 1)
        allparts = torch.cat((base, unknown[:, None]), 1)
        total = allparts.sum(1)
    hidden_groups = [
        g
        for g in torch.unique(s["group"])
        if g >= 0 and not s["kg_mask"][s["group"] == g].bool().any()
    ]
    if refine and ((~mask).any() or hidden_groups):

        def arr(v):
            return v.detach().cpu().numpy()

        cur = est
        mid = prior
        spread = sd * torch.exp(f[9])
        fixed = mask
        design = S
        if hidden_groups:
            groupcols = torch.stack([s["group"] == g for g in hidden_groups], 1)
            fractions = torch.stack([ms[col].mean() for col in groupcols.T])
            per_kg, _ = terms(s, reach, rating, torch.ones_like(ms), cs)
            response = per_kg[:, :, 9:] @ est[9:]
            design = torch.cat((S, response[:, :, None] * groupcols[:, None, :]), 2)
            cur = torch.cat((cur, fractions))
            mid = torch.cat((mid, net.mass_prior.expand_as(fractions)))
            spread = torch.cat(
                (spread, net.mass_sd.clamp_min(0.03).expand_as(fractions))
            )
            fixed = torch.cat((fixed, torch.zeros_like(fractions, dtype=torch.bool)))
        updated = update(
            arr(cur),
            arr(mid),
            arr(spread),
            arr(fixed),
            arr(design),
            arr(residual),
            ((arr(y[am, 3:] - supp[am, 3:]), arr(am)) if am.any() else None),
            arr(K),
            reach,
            float(an.detach()),
            arr(torch.exp((geo @ net.bound_coef).clamp(-7.0, 7.0))),
            arr(net.bound_sd),
        )
        est = new(updated[:15])
        mq = mq.clone()
        for g, frac in zip(hidden_groups, updated[15:]):
            mq = torch.where(
                (q["group"] == g) & (~q["kg_mask"].bool()), new(float(frac)), mq
            )
        Q, _ = terms(q, reach, rating, mq, cq)
        adjusted = physical(q, est, Q, mq, cq)[:, :, :3]
        pos = torch.cat((adjusted, (total[:, :3] - adjusted.sum(1))[:, None]), 1)
        allparts = torch.cat((pos, allparts[:, :, 3:]), 2)
    unit = new(
        [
            1.0,
            1.0,
            1.0,
            180 / (np.pi * reach),
            180 / (np.pi * reach),
            180 / (np.pi * reach),
        ]
    )
    return {
        "total": total * unit,
        "parts": allparts * unit,
        "theta": est,
        "mass_fraction": mq,
        "com_mm": cq,
    }
