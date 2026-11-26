"""World-frame mechanics with fifteen scene parameters and no installation-angle coordinate."""

import torch
from .geometry import skew


def scale_flex(reach, rating):
    return 9.81 * rating * reach * reach / 1000.0


def terms(rows, reach, rating, frac, com):
    a = rows["axes"]
    o = rows["origins"]
    p = rows["p"]
    g = a.new_tensor([0.0, 0.0, -9.81])
    point = rows["flange"] + (rows["fr"] @ com.unsqueeze(-1)).squeeze(-1)
    lever = torch.cross(a, (p[:, None] - o) / reach, dim=-1)
    J = torch.cat((lever.transpose(1, 2), a.transpose(1, 2)), 1)
    torque_unit = (torch.cross(a, (point[:, None] - o) / 1000, dim=-1) * g).sum(
        -1
    ) * rating
    scaled = torque_unit * reach / scale_flex(reach, rating)
    eye = torch.eye(3, dtype=p.dtype, device=p.device).expand(len(p), 3, 3)
    T = torch.cat((eye, torch.zeros_like(eye)), 1)
    return torch.cat((T, J, J * (frac[:, None] * scaled)[:, None]), 2), scaled


def exact(rows, param, reach, rating, frac, com):
    """Two-player counterfactual Shapley for joint/load plus additive rigid translation."""
    p = rows["p"]
    a = rows["axes"]
    o = rows["origins"]
    n = len(p)
    g = p.new_tensor([0.0, 0.0, -9.81])
    eye = torch.eye(3, dtype=p.dtype, device=p.device).expand(3, n, 3, 3)
    start = p.new_tensor([1.0, 0.0, 1.0])[:, None, None] * param[3:9] / reach
    enabled = p.new_tensor([0.0, 1.0, 1.0])[:, None, None]

    def pose(angles):
        rot = eye
        tr = p.new_zeros(3, n, 3)
        aa = []
        oo = []
        for j in range(6):
            axis = a[:, j]
            origin = o[:, j]
            aa.append((rot @ axis[..., None]).squeeze(-1))
            oo.append((rot @ origin[..., None]).squeeze(-1) + tr)
            K = skew(axis)
            ang = angles[:, :, j, None, None]
            turn = (
                eye + torch.sin(ang) * K + 2 * torch.sin(0.5 * ang).square() * (K @ K)
            )
            tr = tr + (rot @ ((eye - turn) @ origin[..., None])).squeeze(-1)
            rot = rot @ turn
        return rot, tr, torch.stack(aa, 2), torch.stack(oo, 2)

    angle = start.expand(-1, n, -1)
    for it in range(3):
        r, t, aa, oo = pose(angle)
        if it < 2:
            f = rows["flange"] + (rows["fr"] @ com.unsqueeze(-1)).squeeze(-1)
            point = (r @ f[..., None]).squeeze(-1) + t
            torque = (
                torch.cross(aa, (point[:, :, None] - oo) / 1000.0, dim=-1) * g
            ).sum(-1) * (frac * rating)[None, :, None]
            angle = start + enabled * torque * param[9:] / scale_flex(reach, rating)
    trans = ((r - eye) @ p[..., None]).squeeze(-1) + t
    w = 0.5 * torch.stack(
        (
            r[..., 2, 1] - r[..., 1, 2],
            r[..., 0, 2] - r[..., 2, 0],
            r[..., 1, 0] - r[..., 0, 1],
        ),
        -1,
    )
    speed = w.norm(dim=-1, keepdim=True)
    cs = 0.5 * (r.diagonal(dim1=-1, dim2=-2).sum(-1) - 1)
    angle = torch.atan2(speed, cs[..., None])
    spin = w * torch.where(
        speed > 1e-8, angle / speed.clamp_min(1e-12), torch.ones_like(speed)
    )
    state = torch.cat((trans, spin * reach), -1)
    j = 0.5 * (state[0] + state[2] - state[1])
    l = 0.5 * (state[1] + state[2] - state[0])
    ins = torch.cat((param[:3], torch.zeros_like(param[:3]))).expand(n, 6)
    return torch.stack((ins, j, l), 1)
