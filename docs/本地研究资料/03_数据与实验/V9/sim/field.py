"""A joint mechanics and Gaussian residual estimator for the latent position field."""

import numpy as np
import torch

from V8.geometry_addback.candidate import forward as deployed
from V8.training.mechanics import exact, scale_flex, terms
from V8.training.model import group_mass


KERNEL_NAMES = (
    "constant",
    "mass_slope",
    "short_pose",
    "medium_pose",
    "long_pose",
    "position",
    "orientation",
    "mass_by_pose",
    "microscale",
)
JOINT_FRACTIONS = {"joint_quarter": 0.25, "joint_blend": 0.5, "joint_three_quarters": 0.75, "joint": 1.0}


def kernel_terms(a, b, ma, mb, diagonal=False):
    # Tensor-product terms preserve periodic orientation via the squared quaternion dot.
    if diagonal:
        d2 = ((a["xyz"] - b["xyz"]) ** 2).sum(-1)
        angle = (1 - (a["quat"] * b["quat"]).sum(-1).square()).clamp_min(0)
        mass = ma * mb
    else:
        d2 = torch.cdist(a["xyz"], b["xyz"]).square()
        angle = (1 - (a["quat"] @ b["quat"].T).square()).clamp_min(0)
        mass = ma[:, None] * mb[None, :]
    medium = torch.exp(-0.5 * (d2 / 0.24**2 + angle / 0.53**2))
    return torch.stack(
        (
            torch.ones_like(d2), mass,
            torch.exp(-0.5 * (d2 / 0.10**2 + angle / 0.30**2)),
            medium,
            torch.exp(-0.5 * (d2 / 0.55**2 + angle / 0.90**2)),
            torch.exp(-0.5 * d2 / 0.30**2),
            torch.exp(-0.5 * angle / 0.50**2),
            mass * medium,
            torch.exp(-0.5 * (d2 / 0.018**2 + angle / 0.07**2)),
        ), -1,
    )


@torch.inference_mode()
def posterior(net, packed, prior):
    """Condition a linearized mechanics model and a residual field on support only."""
    support, query = packed["support"], packed["query"]
    y = packed["observed"].clone()
    reach, rating = packed["reach"], packed["rating"]
    geometry = y.new_tensor([1.0, np.log(reach / 1000), np.log(rating)])
    y[:, 3:] *= np.pi * reach / 180
    angular = packed["angle_mask"].bool()
    visible = packed["mask"].bool()
    x = packed["theta"]
    known = torch.cat((x[:3], x[3:9] * (np.pi * reach / 180), x[9:] * scale_flex(reach, rating)))
    center = geometry @ net.center_coef
    center = torch.cat((center[:9], center[9:].clamp_min(0)))
    center = torch.where(visible, known, center)
    widths = (geometry @ net.spread_coef).clamp(-7.0, 6.0).exp() * (~visible)

    ms, mq = group_mass(net, support, query, y[:, :3], rating)
    cs = torch.where(support["com_mask"].bool(), support["com"], net.com_prior[None])
    cq = torch.where(query["com_mask"].bool(), query["com"], net.com_prior[None])
    s_design, _ = terms(support, reach, rating, ms, cs)

    # Support RMS is observable under every visibility profile.
    scale_features = torch.cat((geometry, y[:, :3].square().mean().sqrt().clamp_min(0.03).log()[None]))
    amp = (scale_features @ y.new_tensor(prior["scale"])).clamp(-5.0, 5.0).exp()
    weight = y.new_tensor(prior["weights"])
    kss = (kernel_terms(support, support, ms, ms) @ weight) * amp.square()
    kqs = (kernel_terms(query, support, mq, ms) @ weight) * amp.square()
    kqq = (kernel_terms(query, query, mq, mq, diagonal=True) @ weight) * amp.square()
    extra = packed.get("support_extra_variance_mm2", torch.zeros_like(y[:, 0]))
    # A fitting nugget absorbs linearization and missing-load effects as well as repeat noise.
    nugget = (0.025 if support["kg_mask"].bool().all() else 0.075) * amp.square() + 0.012**2
    noise_angle = 0.035 if packed["mask"][9:].bool().all() else 0.10
    chol = torch.linalg.cholesky(kss + torch.diag(nugget + extra))
    sd = s_design[:, :3] * widths
    whitened = torch.linalg.solve_triangular(chol, sd.reshape(len(y), -1), upper=False).reshape(-1, 15)
    residual_at_prior = y - s_design @ center
    rhs = whitened.T @ torch.linalg.solve_triangular(chol, residual_at_prior[:, :3], upper=False).flatten()
    normal = whitened.T @ whitened + torch.eye(15, dtype=y.dtype, device=y.device)
    if angular.any():
        angle_design = (s_design[angular, 3:] * widths / noise_angle).reshape(-1, 15)
        normal += angle_design.T @ angle_design
        rhs += angle_design.T @ (residual_at_prior[angular, 3:].flatten() / noise_angle)
    normal_chol = torch.linalg.cholesky(normal)
    theta = center + widths * torch.cholesky_solve(rhs[:, None], normal_chol).flatten()
    theta = torch.cat((theta[:9], theta[9:].clamp_min(0)))

    support_mechanical = exact(support, theta, reach, rating, ms, cs).sum(1)
    mechanical = exact(query, theta, reach, rating, mq, cq)
    mechanical[:, :, 3:] *= 180 / (np.pi * reach)
    gain = torch.cholesky_solve(kqs.T, chol).T
    field_mean = gain @ (y[:, :3] - support_mechanical[:, :3])

    field_variance = (kqq - (gain * kqs).sum(-1)).clamp_min(0)
    transfer = (gain @ sd.reshape(len(y), -1)).reshape(-1, 3, 15)
    field_ambiguity = torch.linalg.solve_triangular(normal_chol, transfer.reshape(-1, 15).T, upper=False)
    mechanical_variance = field_ambiguity.square().sum(0).reshape(-1, 3)
    predictive_scale = (field_variance[:, None] + mechanical_variance).sqrt().clamp_min(0.015)
    return {
        "mean": field_mean,
        "mechanical": mechanical,
        "theta": theta,
        "mass_fraction": mq,
        "com_mm": cq,
        "scale": predictive_scale,
        "shape_variance": field_variance,
        "mechanical_ambiguity_variance": mechanical_variance,
    }


def variants(base, field):
    """Predeclared alternatives from the same posterior, including a conservative blend."""
    field_parts = base["parts"].clone()
    field_parts[:, 3, :3] = field["mean"]
    joint_parts = field_parts.clone()
    joint_parts[:, :3] = field["mechanical"]
    return {"v8": base["parts"], "field_only": field_parts,
            **{name: torch.lerp(base["parts"], joint_parts, amount) for name, amount in JOINT_FRACTIONS.items()}}


@torch.inference_mode()
def forward(net, packed, prior, variant, multiplier=None):
    base = deployed(net, packed)
    field = posterior(net, packed, prior)
    parts = variants(base, field)[variant]
    result = dict(base, parts=parts, total=parts.sum(1))
    if variant in JOINT_FRACTIONS:
        alpha = JOINT_FRACTIONS[variant]
        for name in ("theta", "mass_fraction", "com_mm"):
            result[name] = torch.lerp(base[name], field[name], alpha)
    if multiplier is not None:
        half_width = float(multiplier) * field["scale"]
        result["unknown_position_interval_mm"] = torch.stack(
            (parts[:, 3, :3] - half_width, parts[:, 3, :3] + half_width), -1
        )
    result["unknown_position_scale_mm"] = field["scale"]
    result["unknown_position_shape_variance_mm2"] = field["shape_variance"]
    result["unknown_position_mechanical_ambiguity_variance_mm2"] = field["mechanical_ambiguity_variance"]
    return result
