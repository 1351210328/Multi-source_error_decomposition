"""V10 SE(3)/SO(3) 运动学、李代数图册映射、静重力力矩与刚体螺旋算子。

封装全部零外部版本依赖的刚体几何与力学原语：
- `skew`, `pose`, `exp_rot`, `log_rot`, `left_jacobian`, `chart_exp`, `chart_log`
- `chain_frames`, `gravity_torques`, `labels_from_states`, `tcp_jacobian_and_chart_map`
- `unpack_chain`, `local_ortho_axes`, `rigid_bg_and_screws3d`, `moments_3d_world`
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

GEOMETRY_DIM: int = 42
EXTRINSIC_G_INDICES = np.r_[np.arange(0, 6), np.arange(36, 42)]
INTRINSIC_G_INDICES = np.arange(6, 36)
_GRAVITY_DEFAULT = np.array([0.0, 0.0, -9.81], dtype=np.float64)


def skew(values: np.ndarray) -> np.ndarray:
    """将三维向量 batch 映射为 3x3 反对称矩阵。"""
    x, y, z = np.moveaxis(np.asarray(values, dtype=float), -1, 0)
    zero = np.zeros_like(x)
    return np.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(x.shape + (3, 3))


def pose(translation: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """由平移向量 (..., 3) 与旋转矩阵 (..., 3, 3) 组装 SE(3) 齐次变换矩阵。"""
    translation = np.asarray(translation, dtype=float)
    rotation = np.asarray(rotation, dtype=float)
    shape = np.broadcast_shapes(translation.shape[:-1], rotation.shape[:-2])
    result = np.broadcast_to(np.eye(4), shape + (4, 4)).copy()
    result[..., :3, :3] = rotation
    result[..., :3, 3] = translation
    return result


def exp_rot(phi: np.ndarray) -> np.ndarray:
    """SO(3) 指数映射：旋转向量 (..., 3) -> 旋转矩阵 (..., 3, 3)。"""
    phi = np.asarray(phi, dtype=float)
    return Rotation.from_rotvec(phi.reshape(-1, 3)).as_matrix().reshape(phi.shape[:-1] + (3, 3))


def log_rot(rotation: np.ndarray) -> np.ndarray:
    """SO(3) 对数映射：旋转矩阵 (..., 3, 3) -> 旋转向量 (..., 3)。"""
    rotation = np.asarray(rotation, dtype=float)
    return Rotation.from_matrix(rotation.reshape(-1, 3, 3)).as_rotvec().reshape(rotation.shape[:-2] + (3,))


def left_jacobian(phi: np.ndarray) -> np.ndarray:
    """计算 SO(3) 左雅可比矩阵 J_l(phi)。"""
    angle = np.linalg.norm(phi, axis=-1)
    a2 = angle ** 2
    small = angle < 1e-4
    safe = np.where(small, 1.0, angle)
    b = np.where(small, 0.5 - a2 / 24.0 + a2 * a2 / 720.0, 2.0 * np.sin(safe / 2.0) ** 2 / safe ** 2)
    c = np.where(small, 1.0 / 6.0 - a2 / 120.0 + a2 * a2 / 5040.0, (safe - np.sin(safe)) / safe ** 3)
    w = skew(phi)
    return np.eye(3) + b[..., None, None] * w + c[..., None, None] * (w @ w)


def chart_exp(chart: np.ndarray) -> np.ndarray:
    """SE(3) 左图册指数映射：[rho_mm, phi_rad] -> 平移单位为 m 的齐次变换矩阵。"""
    chart = np.asarray(chart, dtype=float)
    phi = chart[..., 3:]
    translation = (left_jacobian(phi) @ (chart[..., :3, None] / 1000.0))[..., 0]
    return pose(translation, exp_rot(phi))


def chart_log(transform: np.ndarray) -> np.ndarray:
    """SE(3) 左图册对数映射：平移单位为 m 的齐次变换矩阵 -> [rho_mm, phi_rad]。"""
    phi = log_rot(transform[..., :3, :3])
    if np.any(np.linalg.norm(phi, axis=-1) >= np.pi - 1e-6):
        raise ValueError("Rotation is too close to the principal logarithm cut")
    rho = np.linalg.solve(left_jacobian(phi), transform[..., :3, 3, None])[..., 0]
    return np.concatenate((1000.0 * rho, phi), axis=-1)


def chain_frames(
    angles: np.ndarray,
    before: np.ndarray,
    axes: np.ndarray,
    after: np.ndarray,
    base: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算六轴串联机械臂各连杆位姿、关节轴方向矢量与关节原点世界坐标。"""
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


def gravity_torques(
    bodies: np.ndarray,
    directions: np.ndarray,
    origins: np.ndarray,
    masses: np.ndarray,
    body_com: np.ndarray,
    flange: np.ndarray,
    payload_mass: np.ndarray,
    payload_com: np.ndarray,
    gravity: np.ndarray = _GRAVITY_DEFAULT,
) -> np.ndarray:
    """计算 6 个关节驱动轴上的静重力力矩（含连杆自重与法兰末端负载）。"""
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


def labels_from_states(states: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """由四状态 SE(3) 位姿（00、10、01、11）在左图册中计算精确 Shapley 几何与弹性真值。"""
    if states.shape[-3:] != (4, 4, 4):
        raise ValueError("Four SE(3) states required")
    v = chart_log(states @ np.linalg.inv(states[..., 0, :, :])[..., None, :, :])
    v00, v10, v01, v11 = np.moveaxis(v, -2, 0)
    g = ((v10 - v00) + (v11 - v01)) / 2.0
    e = ((v01 - v00) + (v11 - v10)) / 2.0
    return v, g, e


def tcp_jacobian_and_chart_map(chain: dict, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算名义末端位姿 T00、TCP 几何雅可比 J_tcp [mm/rad, rad/rad] 及图册映射 M_{chart<-tcp}。"""
    q = np.asarray(q, dtype=float)
    bodies, directions, origins = chain_frames(q, chain["before"], chain["axes"], chain["after"])
    t00 = bodies[..., -1, :, :] @ chain["flange"]
    p_tcp = t00[..., :3, 3]

    lever = p_tcp[:, None, :] - origins
    jv_mm = 1000.0 * np.cross(directions, lever)
    jw_rad = directions

    j_tcp = np.empty((len(q), 6, 6), dtype=float)
    j_tcp[:, :3, :] = np.swapaxes(jv_mm, 1, 2)
    j_tcp[:, 3:, :] = np.swapaxes(jw_rad, 1, 2)

    m_map = np.broadcast_to(np.eye(6, dtype=float), (len(q), 6, 6)).copy()
    m_map[:, :3, 3:] = 1000.0 * skew(p_tcp)
    return t00, j_tcp, m_map


def _unpack_transform(block: np.ndarray) -> np.ndarray:
    rows = block.reshape(-1, 3, 4)
    return pose(rows[..., 3], rows[..., :3])


def unpack_chain(robot) -> dict | None:
    """从公开 Robot.features (230 维) 解包名义运动学链参数字典。"""
    f = robot.features
    if f.shape != (230,):
        raise ValueError("Unknown public robot layout")
    if not f[188]:
        return None
    return dict(
        joint_pre_m=_unpack_transform(f[:72]),
        joint_post_m=_unpack_transform(f[72:144]),
        joint_axis_local=f[144:162].reshape(6, 3),
        link6_to_flange_m=_unpack_transform(f[162:174])[0],
    )


def local_ortho_axes(axes: np.ndarray) -> np.ndarray:
    """为每个局部关节驱动轴构造确定性的 (6, 2, 3) 正交单位向量基。"""
    ortho = np.zeros((6, 2, 3), dtype=np.float64)
    for j in range(6):
        ax = np.asarray(axes[j], dtype=np.float64)
        ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
        ref = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        b1 = np.cross(ax, ref)
        b1 /= max(float(np.linalg.norm(b1)), 1e-12)
        b2 = np.cross(ax, b1)
        b2 /= max(float(np.linalg.norm(b2)), 1e-12)
        ortho[j, 0] = b1
        ortho[j, 1] = b2
    return ortho


def rigid_bg_and_screws3d(
    q_u: np.ndarray,
    pre: np.ndarray,
    post: np.ndarray,
    axes: np.ndarray,
    ortho_local: np.ndarray,
    flange: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """计算 42 维刚体几何基 B_G、三维空间运动螺旋 S_3d、连杆位姿、关节原点、法兰位姿与特征臂长。"""
    U = len(q_u)
    cur = np.broadcast_to(np.eye(4, dtype=np.float64), (U, 4, 4)).copy()
    bodies = np.empty((U, 6, 4, 4), dtype=np.float64)
    origins = np.empty((U, 6, 3), dtype=np.float64)
    dirs_3d = np.empty((U, 6, 3, 3), dtype=np.float64)

    for j in range(6):
        j_frame = cur @ pre[j]
        r_j = j_frame[:, :3, :3]
        origins[:, j, :] = j_frame[:, :3, 3]
        dirs_3d[:, j, 0, :] = np.einsum("uab,b->ua", r_j, axes[j])
        dirs_3d[:, j, 1, :] = np.einsum("uab,b->ua", r_j, ortho_local[j, 0])
        dirs_3d[:, j, 2, :] = np.einsum("uab,b->ua", r_j, ortho_local[j, 1])

        r_rel = exp_rot(q_u[:, j : j + 1] * axes[j][None, :])
        rel_tf = np.broadcast_to(np.eye(4, dtype=np.float64), (U, 4, 4)).copy()
        rel_tf[:, :3, :3] = r_rel
        cur = j_frame @ rel_tf @ post[j]
        bodies[:, j, :, :] = cur

    tip = bodies[:, -1] @ flange
    frames = np.concatenate((np.broadcast_to(np.eye(4), (U, 1, 4, 4)), bodies), axis=1)
    reach = np.r_[np.linalg.norm(pre[:, :3, 3], axis=1), np.linalg.norm(flange[:3, 3])]
    reach[1:] += np.linalg.norm(post[:, :3, 3], axis=1)
    length = max(float(reach.sum()), 1e-6)
    local = np.maximum(reach, length / 14.0)
    rotation = frames[..., :3, :3]
    blocks = np.zeros((U, 7, 6, 6), dtype=np.float64)
    blocks[..., :3, :3] = rotation * local[None, :, None, None]
    blocks[..., :3, 3:] = skew(frames[..., :3, 3]) @ rotation
    blocks[..., 3:, 3:] = rotation * 1e-3
    bg_u = blocks.transpose(0, 2, 1, 3).reshape(U, 6, GEOMETRY_DIM)

    o_exp = origins[:, :, None, :]
    lin_screw = np.cross(o_exp, dirs_3d)
    rot_screw = dirs_3d * 1e-3
    screws_j_m_6 = np.concatenate((lin_screw, rot_screw), axis=-1)
    screws_3d = screws_j_m_6.transpose(0, 3, 1, 2)
    return bg_u, screws_3d, dirs_3d, bodies, origins, tip, length


def moments_3d_world(
    bodies: np.ndarray,
    origins: np.ndarray,
    tip: np.ndarray,
    weights: np.ndarray,
    centers: np.ndarray,
    mass_arr: np.ndarray,
    com_arr: np.ndarray,
    gravity: np.ndarray = _GRAVITY_DEFAULT,
) -> np.ndarray:
    """计算各关节原点在世界坐标系下的完整三维静重力力矩向量 M_{g,j} [N, 6, 3]（单位 N*m）。"""
    com_world = np.einsum("njab,jb->nja", bodies[:, :, :3, :3], centers) + bodies[:, :, :3, 3]
    load_world = np.einsum("nab,nb->na", tip[:, :3, :3], com_arr) + tip[:, :3, 3]
    f_links = weights[None, :, None] * gravity[None, None, :]
    f_load = mass_arr[:, None] * gravity[None, :]

    moments = np.empty((len(bodies), 6, 3), dtype=np.float64)
    for j in range(6):
        o_j = origins[:, j, :]
        m_links = np.cross(com_world[:, j:, :] - o_j[:, None, :], f_links[:, j:, :]).sum(axis=1)
        m_load = np.cross(load_world - o_j, f_load)
        moments[:, j, :] = m_links + m_load
    return moments
