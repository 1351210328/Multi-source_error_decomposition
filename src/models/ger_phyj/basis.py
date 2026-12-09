"""Module 2: Unified Physics Basis (full / no_orientation / no_load) & vectorized SE(3) map."""
from __future__ import annotations

import numpy as np
import torch

from docs.geu_v5.geu_v5.physics import chain_frames, gravity_torques, skew
from src.models.ger_neural.graph import chain as unpack_chain
from src.models.ger_v0.public import Robot

GEOMETRY_DIM = 42
ELASTIC_DIM = 6
GRAVITY = np.array([0.0, 0.0, -9.81], dtype=np.float64)


def build_basis(
    robot: Robot,
    q: np.ndarray,
    mass: np.ndarray | None = None,
    com: np.ndarray | None = None,
) -> tuple[np.ndarray, str, np.ndarray | None]:
    """Build physics response basis strictly from public Robot & Row fields.

    Returns
    -------
    design : np.ndarray
        - mode == 'full': [N, 6, 48] matching ger_physics.response.basis exactly.
        - mode == 'no_load': [N, 6, 54] = [B_G (42), B_E_self (6), B_E_unit_flange (6)].
    mode : {'full', 'no_load', 'none'}
    unit_flange_basis : np.ndarray | None
        When mode == 'no_load', [N, 6, 6] elastic sensitivity to unit-scaled flange mass
        for computing configuration-dependent unknown-load row covariance.
    """
    f = np.asarray(robot.features, dtype=np.float64)
    spec = unpack_chain(robot)
    if spec is None or not (bool(f[208]) and bool(f[227])):
        return None, "none", None

    pre = spec["joint_pre_m"]
    post = spec["joint_post_m"]
    axes = spec["joint_axis_local"]
    flange = spec["link6_to_flange_m"]
    weights = f[202:208]
    centers = f[209:227].reshape(6, 3)

    q = np.asarray(q, dtype=np.float64)
    unique, index = np.unique(q, axis=0, return_inverse=True)
    bodies, directions, origins = chain_frames(unique, pre, axes, post)
    tip = bodies[:, -1] @ flange

    # 42-dim geometric perturbation basis (identical to ger_physics.response.basis)
    frames = np.concatenate((np.broadcast_to(np.eye(4), (len(unique), 1, 4, 4)), bodies), axis=1)
    reach = np.r_[np.linalg.norm(pre[:, :3, 3], axis=1), np.linalg.norm(flange[:3, 3])]
    reach[1:] += np.linalg.norm(post[:, :3, 3], axis=1)
    length = max(float(reach.sum()), 1e-6)
    local = np.maximum(reach, length / 14.0)
    rotation = frames[..., :3, :3]
    blocks = np.zeros((*frames.shape[:2], 6, 6), dtype=np.float64)
    blocks[..., :3, :3] = rotation * local[None, :, None, None]
    blocks[..., :3, 3:] = skew(frames[..., :3, 3]) @ rotation
    blocks[..., 3:, 3:] = rotation * 1e-3
    geometry = blocks.transpose(0, 2, 1, 3).reshape(len(unique), 6, GEOMETRY_DIM)

    screws = np.concatenate((np.cross(origins, directions), directions * 1e-3), axis=2)  # [U, 6, 6]
    denom = float(weights.sum()) * 9.81 * length

    has_load = (
        mass is not None
        and com is not None
        and np.isfinite(mass).all()
        and np.isfinite(com).all()
    )
    if has_load:
        mass_arr = np.asarray(mass, dtype=np.float64)
        com_arr = np.asarray(com, dtype=np.float64)
        torque = gravity_torques(
            bodies[index], directions[index], origins[index],
            weights, centers, tip[index], mass_arr, com_arr, GRAVITY,
        )
        reduced = torque / denom
        elastic = screws[index].transpose(0, 2, 1) * reduced[:, None, :]
        design = np.concatenate((geometry[index], elastic), axis=-1)
        return design, "full", None

    # no_load mode: retain exact 42-dim B_G + exact self-weight B_E + unit-flange-load B_E
    zeros_m = np.zeros(len(unique), dtype=np.float64)
    zeros_c = np.zeros((len(unique), 3), dtype=np.float64)
    tau_self = gravity_torques(
        bodies, directions, origins, weights, centers, tip, zeros_m, zeros_c, GRAVITY
    )
    # Unit-scaled flange mass = total arm weight (dimensionless comparable scale to self-weight)
    ref_mass = np.full(len(unique), float(weights.sum()), dtype=np.float64)
    tau_plus = gravity_torques(
        bodies, directions, origins, weights, centers, tip, ref_mass, zeros_c, GRAVITY
    )
    tau_unit = tau_plus - tau_self

    screws_t = screws.transpose(0, 2, 1)  # [U, 6, 6]
    e_self = screws_t * (tau_self / denom)[:, None, :]
    e_unit = screws_t * (tau_unit / denom)[:, None, :]
    design_u = np.concatenate((geometry, e_self, e_unit), axis=-1)  # [U, 6, 54]
    return design_u[index], "no_load", e_unit[index]


def _torch_skew(v: torch.Tensor) -> torch.Tensor:
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(*v.shape[:-1], 3, 3)


def _torch_exp_rot(phi: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.norm(phi, dim=-1)
    a2 = angle * angle
    small = angle < 1e-4
    safe = torch.where(small, torch.ones_like(angle), angle)
    s1 = torch.where(small, 1.0 - a2 / 6.0 + (a2 * a2) / 120.0, torch.sin(safe) / safe)
    s2 = torch.where(small, 0.5 - a2 / 24.0 + (a2 * a2) / 720.0, (1.0 - torch.cos(safe)) / (safe * safe))
    w = _torch_skew(phi)
    eye = torch.eye(3, dtype=phi.dtype, device=phi.device)
    return eye + s1[..., None, None] * w + s2[..., None, None] * (w @ w)


def _torch_left_jacobian(phi: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.norm(phi, dim=-1)
    a2 = angle * angle
    small = angle < 1e-4
    safe = torch.where(small, torch.ones_like(angle), angle)
    b = torch.where(small, 0.5 - a2 / 24.0 + (a2 * a2) / 720.0, 2.0 * torch.sin(safe / 2.0) ** 2 / (safe * safe))
    c = torch.where(small, 1.0 / 6.0 - a2 / 120.0 + (a2 * a2) / 5040.0, (safe - torch.sin(safe)) / (safe ** 3))
    w = _torch_skew(phi)
    eye = torch.eye(3, dtype=phi.dtype, device=phi.device)
    return eye + b[..., None, None] * w + c[..., None, None] * (w @ w)


def chart_exp_position_and_jacobian(
    xi: torch.Tensor,
    p00_m: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized differentiable position error (mm) and 3x6 Jacobian for position-only obs.

    p(xi) = 1000 * (R(phi) @ p00_m - p00_m) + J_l(phi) @ rho_mm
    xi: [N, 6] (float64), p00_m: [N, 3] (float64)
    Returns (pos_mm: [N, 3], H: [N, 3, 6]).
    """
    rho = xi[..., :3]   # [N, 3] in mm
    phi = xi[..., 3:]   # [N, 3] in rad

    def _pos(rho_in: torch.Tensor, phi_in: torch.Tensor) -> torch.Tensor:
        rot = _torch_exp_rot(phi_in)
        jl = _torch_left_jacobian(phi_in)
        return 1000.0 * ((rot @ p00_m[..., None])[..., 0] - p00_m) + (jl @ rho_in[..., None])[..., 0]

    jl = _torch_left_jacobian(phi)
    rot = _torch_exp_rot(phi)
    pos_mm = 1000.0 * ((rot @ p00_m[..., None])[..., 0] - p00_m) + (jl @ rho[..., None])[..., 0]

    # Exact derivative wrt rho is J_l(phi); vectorized central diff wrt phi (h=1e-6 rad)
    h = 1e-6
    eye3 = torch.eye(3, dtype=xi.dtype, device=xi.device) * h  # [3, 3]
    phi_plus = phi[:, None, :] + eye3[None, :, :]               # [N, 3, 3]
    phi_minus = phi[:, None, :] - eye3[None, :, :]              # [N, 3, 3]
    rho_exp = rho[:, None, :].expand(-1, 3, -1)
    p00_exp = p00_m[:, None, :].expand(-1, 3, -1)

    rot_p = _torch_exp_rot(phi_plus)
    jl_p = _torch_left_jacobian(phi_plus)
    pos_p = 1000.0 * ((rot_p @ p00_exp[..., None])[..., 0] - p00_exp) + (jl_p @ rho_exp[..., None])[..., 0]

    rot_m = _torch_exp_rot(phi_minus)
    jl_m = _torch_left_jacobian(phi_minus)
    pos_m = 1000.0 * ((rot_m @ p00_exp[..., None])[..., 0] - p00_exp) + (jl_m @ rho_exp[..., None])[..., 0]

    # pos_p - pos_m has shape [N, 3 (perturbation axis), 3 (output xyz)] -> transpose last two
    d_phi = ((pos_p - pos_m) / (2.0 * h)).transpose(-1, -2)  # [N, 3, 3]
    H = torch.cat((jl, d_phi), dim=-1)                       # [N, 3, 6]
    return pos_mm, H
