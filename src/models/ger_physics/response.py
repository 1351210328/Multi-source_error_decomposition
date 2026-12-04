"""First-order local frame perturbations and gravity response in the spatial chart."""
import numpy as np

from docs.geu_v5.geu_v5.physics import chain_frames, gravity_torques, skew

GEOMETRY = 42
DIM = GEOMETRY + 6


def basis(robot, q, mass, com):
    """Return [row, spatial axis, parameter] or signal a masked fallback."""
    if not all(robot.get(k, {}).get("mask") for k in
               ("nominal_chain", "link_mass_kg", "link_com_body_m")):
        return None
    if not np.isfinite(mass).all() or not np.isfinite(com).all():
        return None
    chain = robot["nominal_chain"]["value"]
    pre, post, axes, flange = (np.asarray(chain[k]) for k in
                              ("joint_pre_m", "joint_post_m", "joint_axis_local", "link6_to_flange_m"))
    weights = np.asarray(robot["link_mass_kg"]["value"])
    centers = np.asarray(robot["link_com_body_m"]["value"])
    unique, index = np.unique(q, axis=0, return_inverse=True)
    bodies, directions, origins = chain_frames(unique, pre, axes, post)
    tip = bodies[:, -1] @ flange
    # Seven dimensionless local translation/rotation triplets at base and body frames.
    frames = np.concatenate((np.broadcast_to(np.eye(4), (len(unique), 1, 4, 4)), bodies), axis=1)
    reach = np.r_[np.linalg.norm(pre[:, :3, 3], axis=1), np.linalg.norm(flange[:3, 3])]
    reach[1:] += np.linalg.norm(post[:, :3, 3], axis=1)
    length = max(reach.sum(), 1e-6)
    local = np.maximum(reach, length / 14)
    rotation = frames[..., :3, :3]
    blocks = np.zeros((*frames.shape[:2], 6, 6))
    blocks[..., :3, :3] = rotation * local[None, :, None, None]
    blocks[..., :3, 3:] = skew(frames[..., :3, 3]) @ rotation
    blocks[..., 3:, 3:] = rotation * 1e-3
    geometry = blocks.transpose(0, 2, 1, 3).reshape(len(unique), 6, GEOMETRY)
    # Spatial (left-trivialized) screw, not the Cartesian tip velocity.
    screws = np.concatenate((np.cross(origins, directions), directions * 1e-3), axis=2)
    torque = gravity_torques(bodies[index], directions[index], origins[index], weights,
                             centers, tip[index], mass, com, [0., 0., -9.81])
    reduced = torque / (weights.sum() * 9.81 * length)
    elastic = screws[index].transpose(0, 2, 1) * reduced[:, None, :]
    return np.concatenate((geometry[index], elastic), axis=-1)


def grid_basis(grid, view):
    if view in ("no_load", "native", "no_physical"):
        return None
    return basis(grid.robot_view(view), np.repeat(grid.q, len(grid.loads), axis=0),
                 np.tile(grid.loads, len(grid.q)), np.tile(grid.com, (len(grid.q), 1)))
