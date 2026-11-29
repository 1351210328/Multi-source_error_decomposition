"""Six-dimensional spatial error chart, geometry and quasi-static balance."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def skew(values):
    x, y, z = np.moveaxis(np.asarray(values, dtype=float), -1, 0)
    zero = np.zeros_like(x)
    return np.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(x.shape + (3, 3))


def pose(translation, rotation):
    translation = np.asarray(translation, dtype=float)
    rotation = np.asarray(rotation, dtype=float)
    shape = np.broadcast_shapes(translation.shape[:-1], rotation.shape[:-2])
    result = np.broadcast_to(np.eye(4), shape + (4, 4)).copy()
    result[..., :3, :3] = rotation
    result[..., :3, 3] = translation
    return result


def exp_rot(phi):
    phi = np.asarray(phi, dtype=float)
    return Rotation.from_rotvec(phi.reshape(-1, 3)).as_matrix().reshape(phi.shape[:-1] + (3, 3))


def log_rot(rotation):
    rotation = np.asarray(rotation, dtype=float)
    return Rotation.from_matrix(rotation.reshape(-1, 3, 3)).as_rotvec().reshape(rotation.shape[:-2] + (3,))


def left_jacobian(phi):
    angle = np.linalg.norm(phi, axis=-1)
    a2 = angle ** 2
    small = angle < 1e-4
    safe = np.where(small, 1.0, angle)
    b = np.where(small, 0.5 - a2 / 24 + a2 * a2 / 720, 2 * np.sin(safe / 2) ** 2 / safe ** 2)
    c = np.where(small, 1 / 6 - a2 / 120 + a2 * a2 / 5040, (safe - np.sin(safe)) / safe ** 3)
    w = skew(phi)
    return np.eye(3) + b[..., None, None] * w + c[..., None, None] * (w @ w)


def chart_exp(chart):
    """Map [rho_mm, phi_rad] to a transform with translation in metres."""
    chart = np.asarray(chart, dtype=float)
    phi = chart[..., 3:]
    translation = (left_jacobian(phi) @ (chart[..., :3, None] / 1000))[..., 0]
    return pose(translation, exp_rot(phi))


def chart_log(transform):
    """Map a transform in metres to [rho_mm, phi_rad]."""
    phi = log_rot(transform[..., :3, :3])
    if np.any(np.linalg.norm(phi, axis=-1) >= np.pi - 1e-6):
        raise ValueError("Rotation is too close to the principal logarithm cut")
    rho = np.linalg.solve(left_jacobian(phi), transform[..., :3, 3, None])[..., 0]
    return np.concatenate((1000 * rho, phi), axis=-1)


def adjoint(transform, twists):
    """Map [v, w] in SI using the adjoint, with translation in metres."""
    r = transform[:3, :3]
    w = r @ twists[3:]
    return np.r_[r @ twists[:3] + np.cross(transform[:3, 3], w), w]


def absorb_base_and_zeros(screws, offsets, base, flange_home, tcp):
    """Compile a spatial POE. Home returned here includes TCP exactly once."""
    effective = []
    prefix = np.asarray(base, dtype=float)
    for screw, delta in zip(screws, offsets, strict=True):
        effective.append(adjoint(prefix, screw))
        prefix = prefix @ chart_exp(screw * delta * [1000, 1000, 1000, 1, 1, 1])
    return np.array(effective), prefix @ flange_home @ tcp


def screw_fk(screws, angles, home):
    result = np.eye(4)
    for s, q in zip(screws, angles, strict=True):
        result = result @ chart_exp(s * q * [1000, 1000, 1000, 1, 1, 1])
    return result @ home


def chain_frames(angles, before, axes, after, base=None):
    """Return body transforms and joint lines for ordered rigid/revolute chain."""
    angles = np.asarray(angles, dtype=float)
    current = np.broadcast_to(np.eye(4) if base is None else base, angles.shape[:-1] + (4, 4))
    bodies, directions, origins = [], [], []
    for i in range(6):
        joint = current @ before[i]
        directions.append(joint[..., :3, :3] @ axes[i])
        origins.append(joint[..., :3, 3])
        z = angles[..., i, None] * axes[i]
        current = joint @ pose(np.zeros(3), exp_rot(z)) @ after[i]
        bodies.append(current)
    return np.stack(bodies, -3), np.stack(directions, -2), np.stack(origins, -2)


def gravity_torques(bodies, directions, origins, masses, body_com, flange, payload_mass, payload_com, gravity):
    """Self weight at link CoMs plus one additional payload at its flange-frame CoM."""
    world_com = (bodies[..., :3, :3] @ body_com[..., None])[..., 0] + bodies[..., :3, 3]
    payload_world = (flange[..., :3, :3] @ payload_com[..., None])[..., 0] + flange[..., :3, 3]
    gravity = np.asarray(gravity, dtype=float)
    force = masses[:, None] * gravity
    payload_force = payload_mass[..., None] * gravity
    torques = []
    for j in range(6):
        arm = world_com[..., j:, :] - origins[..., j, None, :]
        moment = np.cross(arm, force[j:]).sum(axis=-2)
        moment = moment + np.cross(payload_world - origins[..., j, :], payload_force)
        torques.append(np.einsum("...i,...i->...", directions[..., j, :], moment))
    return np.stack(torques, axis=-1)


def solve_static(force, stiffness, shape, *, tolerance=1e-10, max_iterations=40, check_stability=True):
    """Damped fixed point for K d = Q(d), with a separate stability audit."""
    stiffness = np.asarray(stiffness, dtype=float)
    if not np.allclose(stiffness, stiffness.T, atol=1e-10, rtol=0):
        raise ValueError("K must be symmetric")
    chol = np.linalg.cholesky(stiffness)
    inv = np.linalg.inv(stiffness)
    d = np.zeros(shape)

    def step(x):
        return force(x) @ inv.T - x

    norm = np.inf
    for iteration in range(max_iterations):
        residual = step(d)
        norm = float(np.max(np.abs(residual)))
        if norm <= tolerance:
            break
        damping = 1.
        while damping >= 1 / 64:
            trial = d + damping * residual
            if np.max(np.abs(step(trial))) < norm:
                d = trial
                break
            damping /= 2
        else:
            raise RuntimeError("No decreasing static residual step")
    else:
        norm = float(np.max(np.abs(step(d))))
        if norm > tolerance:
            raise RuntimeError(f"Static convergence failed; scaled residual {norm:g}")
    if check_stability:
        dq = np.eye(d.shape[-1]) * 1e-6
        force_jac = np.stack([(force(d + h) - force(d - h)) / 2e-6 for h in dq], axis=-1)
        factor = np.linalg.inv(chol)
        tangent = factor @ (stiffness - force_jac) @ factor.T
        asymmetry = np.max(np.abs(tangent - np.swapaxes(tangent, -1, -2)), axis=(-1, -2))
        scale = np.maximum(1, np.max(np.abs(tangent), axis=(-1, -2)))
        if np.any(asymmetry > 1e-6 * scale):
            raise ArithmeticError("Static tangent is unexpectedly nonconservative")
        normalized = (tangent + np.swapaxes(tangent, -1, -2)) / 2
        margin = float(np.min(np.linalg.eigvalsh(normalized)))
        if margin <= 0:
            raise ArithmeticError("Static equilibrium is locally unstable")
    else:
        margin = None
    return d, {"iterations": iteration + 1, "normalized_residual": norm, "scaled_tangent_min_eigenvalue": margin}


def labels_from_states(states):
    """Axis -3 is ordered 00, 10, 01, 11; compute additive labels in one chart."""
    if states.shape[-3:] != (4, 4, 4):
        raise ValueError("Four SE(3) states required")
    v = chart_log(states @ np.linalg.inv(states[..., 0, :, :])[..., None, :, :])
    v00, v10, v01, v11 = np.moveaxis(v, -2, 0)
    g = ((v10 - v00) + (v11 - v01)) / 2
    e = ((v01 - v00) + (v11 - v10)) / 2
    return v, g, e

