"""基于公开机器人参数提取精确三维静重力力矩、螺旋雅可比矩阵与零点标定耦合特征。

严格仅使用公开白名单中的 `Robot` 与 `Row` 字段（名义运动学链、连杆质量与质心、关节限位、
额定负载以及可选外部负载质量与质心）提取以下物理量：
1. 42 自由度左平凡化刚体几何算子 B_G(q) [N, 6, 42]，显式区分外参索引（基座 [0:6] + 工具 [36:42]）
   与内参连杆索引（[6:36]）。
2. 投影到各关节局部标准正交坐标系（驱动轴 a_j + 两个正交轴承倾覆轴 b_{j,1}, b_{j,2}）上的
   完整三维无量纲关节重力力矩向量 tau_3d(q, w) [N, 6, 3]，以及对应的 6D 空间运动螺旋
   S_3d(q) [N, 6, 6, 3]（同时支持显式负载工况与仅含自重的 `no_load` 工况）。
3. 将关节零点标定偏置 Delta q_0 精确映射到 42 维 B_G 参数空间的 42x6 零点嵌入矩阵 E_dq0
   （对 URDF `post=I` 与标准 DH `post!=I` 运动链均精确成立），以及用于地球重力零点标定耦合的
   参考姿态自重驱动力矩 tau_self_ref [6]。
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from docs.geu_v5.geu_v5.physics import chain_frames, skew
from src.models.ger_neural.graph import chain as unpack_chain
from src.models.ger_v0.public import Robot

GEOMETRY_DIM = 42
EXTRINSIC_G_INDICES = np.r_[np.arange(0, 6), np.arange(36, 42)]
INTRINSIC_G_INDICES = np.arange(6, 36)
GRAVITY = np.array([0.0, 0.0, -9.81], dtype=np.float64)


def _local_ortho_axes(axes: np.ndarray) -> np.ndarray:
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


def _rigid_bg_and_screws3d(
    q_u: np.ndarray,
    pre: np.ndarray,
    post: np.ndarray,
    axes: np.ndarray,
    ortho_local: np.ndarray,
    flange: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """计算刚体基 B_G [U, 6, 42]、三维空间螺旋 S_3d [U, 6(李代数坐标), 6(关节), 3(局部轴)]、连杆位姿、关节原点、末端法兰位姿与特征臂长。"""
    U = len(q_u)
    cur = np.broadcast_to(np.eye(4, dtype=np.float64), (U, 4, 4)).copy()
    bodies = np.empty((U, 6, 4, 4), dtype=np.float64)
    origins = np.empty((U, 6, 3), dtype=np.float64)
    dirs_3d = np.empty((U, 6, 3, 3), dtype=np.float64)  # 形状 [U, 关节, 3(驱动轴,正交轴1,正交轴2), 3(xyz)]

    from docs.geu_v5.geu_v5.physics import exp_rot
    for j in range(6):
        j_frame = cur @ pre[j]
        r_j = j_frame[:, :3, :3]
        origins[:, j, :] = j_frame[:, :3, 3]
        dirs_3d[:, j, 0, :] = np.einsum("uab,b->ua", r_j, axes[j])
        dirs_3d[:, j, 1, :] = np.einsum("uab,b->ua", r_j, ortho_local[j, 0])
        dirs_3d[:, j, 2, :] = np.einsum("uab,b->ua", r_j, ortho_local[j, 1])

        r_rel = exp_rot(q_u[:, j:j + 1] * axes[j][None, :])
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

    # 左平凡化李代数局部坐标单位 [mm/mrad, rad/mrad] 下的三维关节螺旋：形状 [U, 6(李代数坐标), 6(关节), 3(驱动轴,正交轴1,正交轴2)]
    o_exp = origins[:, :, None, :]  # 形状 [U, 6, 1, 3]
    lin_screw = np.cross(o_exp, dirs_3d)  # 形状 [U, 6(关节), 3(轴向), 3(xyz)]
    rot_screw = dirs_3d * 1e-3
    screws_j_m_6 = np.concatenate((lin_screw, rot_screw), axis=-1)  # 形状 [U, 6(关节), 3(轴向), 6(李代数坐标)]
    screws_3d = screws_j_m_6.transpose(0, 3, 1, 2)  # 形状 [U, 6(李代数坐标), 6(关节), 3(轴向)]
    return bg_u, screws_3d, dirs_3d, bodies, origins, tip, length


def _moments_3d_world(
    bodies: np.ndarray,     # 连杆世界位姿，形状 [N, 6, 4, 4]
    origins: np.ndarray,    # 关节原点世界坐标，形状 [N, 6, 3]
    tip: np.ndarray,        # 末端法兰世界位姿，形状 [N, 4, 4]
    weights: np.ndarray,    # 连杆质量，形状 [6]
    centers: np.ndarray,    # 连杆局部质心，形状 [6, 3]
    mass_arr: np.ndarray,   # 外部负载质量，形状 [N]
    com_arr: np.ndarray,    # 外部负载质心，形状 [N, 3]
) -> np.ndarray:
    """计算每个关节原点在世界坐标系下的完整三维静重力力矩向量 M_{g,j} [N, 6, 3]（单位 N*m）。"""
    com_world = np.einsum("njab,jb->nja", bodies[:, :, :3, :3], centers) + bodies[:, :, :3, 3]
    load_world = np.einsum("nab,nb->na", tip[:, :3, :3], com_arr) + tip[:, :3, 3]
    f_links = weights[None, :, None] * GRAVITY[None, None, :]  # 连杆重力向量，形状 [1, 6, 3]
    f_load = mass_arr[:, None] * GRAVITY[None, :]              # 外部负载重力向量，形状 [N, 3]

    moments = np.empty((len(bodies), 6, 3), dtype=np.float64)
    for j in range(6):
        o_j = origins[:, j, :]
        m_links = np.cross(com_world[:, j:, :] - o_j[:, None, :], f_links[:, j:, :]).sum(axis=1)
        m_load = np.cross(load_world - o_j, f_load)
        moments[:, j, :] = m_links + m_load
    return moments


@dataclass
class MechanicalFeaturesV9:
    """从公开机器人规格与关节构型中提取的刚体几何与三维静力矩物理特征容器。"""

    mode: str                         # 特征工作模式：'full'、'no_load' 或 'none'
    B_G: np.ndarray | None            # [N, 6, 42] 刚体几何线性基矩阵
    S_3d: np.ndarray | None           # [N, 6(李代数坐标), 6(关节), 3(驱动轴,正交轴1,正交轴2)] 空间运动螺旋
    tau_3d: np.ndarray | None         # [N, 6(关节), 3(驱动轴,正交轴1,正交轴2)] 无量纲总重力或自重力矩
    tau_unit_3d: np.ndarray | None    # [N, 6, 3] 无量纲单位法兰负载力矩（仅在 'no_load' 模式下使用）
    tau_self_drive_u: np.ndarray | None  # [U, 6] 唯一构型处的无量纲自重驱动轴力矩
    E_dq0: np.ndarray | None          # [42, 6] 从关节零点标定偏置到 z_G 参数空间的精确线性嵌入矩阵
    tau_self_ref: np.ndarray | None   # [6] 参考零点标定姿态处的无量纲自重驱动力矩
    denom_nm: float
    arm_length_m: float


_MASTERING_CACHE: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}


def _get_mastering_embedding(
    robot_key: bytes,
    pre: np.ndarray,
    post: np.ndarray,
    axes: np.ndarray,
    ortho_local: np.ndarray,
    flange: np.ndarray,
    weights: np.ndarray,
    centers: np.ndarray,
    limits: np.ndarray | None,
    denom: float,
) -> tuple[np.ndarray, np.ndarray]:
    cached = _MASTERING_CACHE.get(robot_key)
    if cached is not None:
        return cached

    if limits is not None and limits.shape == (6, 2):
        lo, hi = limits[:, 0], limits[:, 1]
    else:
        lo, hi = np.full(6, -np.pi), np.full(6, np.pi)

    rng = np.random.default_rng(202609)
    q_cal = lo[None, :] + (0.15 + 0.70 * rng.random((16, 6))) * (hi - lo)[None, :]
    q_ref = np.clip(np.zeros(6, dtype=np.float64), lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo))[None, :]
    q_both = np.vstack((q_ref, q_cal))

    bg_b, s3d_b, dirs_b, bod_b, ori_b, tip_b, _ = _rigid_bg_and_screws3d(
        q_both, pre, post, axes, ortho_local, flange
    )
    # 拟合跨构型满足 B_G(q) @ E_dq0 == S_drive(q) 的精确 42x6 线性映射矩阵 E_dq0
    w_ax = np.array([1.0, 1.0, 1.0, 1000.0, 1000.0, 1000.0], dtype=np.float64)
    A = (bg_b[1:] * w_ax[None, :, None]).reshape(-1, GEOMETRY_DIM)
    Y = (s3d_b[1:, :, :, 0] * w_ax[None, :, None]).reshape(-1, 6)
    e_dq0 = np.linalg.solve(A.T @ A + 1e-6 * np.eye(GEOMETRY_DIM), A.T @ Y)

    m3_ref = _moments_3d_world(
        bod_b[:1], ori_b[:1], tip_b[:1], weights, centers, np.zeros(1), np.zeros((1, 3))
    )
    tau_ref = np.einsum("nja,nja->nj", dirs_b[:1, :, 0, :], m3_ref)[0] / denom
    out = (e_dq0.astype(np.float64), tau_ref.astype(np.float64))
    if len(_MASTERING_CACHE) < 256:
        _MASTERING_CACHE[robot_key] = out
    return out


def extract_mechanical_features_v9(
    robot: Robot,
    q: np.ndarray,
    mass: np.ndarray | None = None,
    com: np.ndarray | None = None,
) -> MechanicalFeaturesV9:
    """严格基于公开 `Robot` 与 `Row` 信息提取完整的刚体几何与三维静重力力矩力学张量。"""
    f = np.asarray(robot.features, dtype=np.float64)
    spec = unpack_chain(robot)
    if spec is None or not (bool(f[208]) and bool(f[227])):
        return MechanicalFeaturesV9("none", None, None, None, None, None, None, None, 1.0, 1.0)

    pre = spec["joint_pre_m"]
    post = spec["joint_post_m"]
    axes = spec["joint_axis_local"]
    flange = spec["link6_to_flange_m"]
    weights = f[202:208]
    centers = f[209:227].reshape(6, 3)
    ortho_local = _local_ortho_axes(axes)

    q = np.asarray(q, dtype=np.float64)
    unique, index = np.unique(q, axis=0, return_inverse=True)
    bg_u, s3d_u, dirs_u, bod_u, ori_u, tip_u, length = _rigid_bg_and_screws3d(
        unique, pre, post, axes, ortho_local, flange
    )
    denom = max(float(weights.sum()) * 9.81 * length, 1e-6)

    lim_arr = np.asarray(robot.limits, dtype=np.float64) if robot.limits is not None else None
    r_key = np.round(np.r_[f, lim_arr.ravel() if lim_arr is not None else np.zeros(12)], 7).tobytes()
    e_dq0, tau_ref = _get_mastering_embedding(
        r_key, pre, post, axes, ortho_local, flange, weights, centers, lim_arr, denom
    )

    # 唯一关节构型上的自重三维力矩（死区间隙调制与 'no_load' 模式均需使用）
    zeros_u = np.zeros(len(unique), dtype=np.float64)
    zeros_cu = np.zeros((len(unique), 3), dtype=np.float64)
    m3_self_u = _moments_3d_world(bod_u, ori_u, tip_u, weights, centers, zeros_u, zeros_cu)
    tau_self_3d_u = np.einsum("ujma,uja->ujm", dirs_u, m3_self_u) / denom  # 自重三维无量纲力矩，形状 [U, 6, 3]
    tau_self_drive_u = tau_self_3d_u[:, :, 0]                              # 自重驱动轴无量纲力矩，形状 [U, 6]

    has_load = (
        mass is not None
        and com is not None
        and np.isfinite(mass).all()
        and np.isfinite(com).all()
    )
    if has_load:
        mass_arr = np.asarray(mass, dtype=np.float64)
        com_arr = np.asarray(com, dtype=np.float64)
        m3_tot = _moments_3d_world(
            bod_u[index], ori_u[index], tip_u[index], weights, centers, mass_arr, com_arr
        )
        tau_3d = np.einsum("njma,nja->njm", dirs_u[index], m3_tot) / denom
        return MechanicalFeaturesV9(
            mode="full",
            B_G=bg_u[index],
            S_3d=s3d_u[index],
            tau_3d=tau_3d,
            tau_unit_3d=None,
            tau_self_drive_u=tau_self_drive_u,
            E_dq0=e_dq0,
            tau_self_ref=tau_ref,
            denom_nm=denom,
            arm_length_m=length,
        )

    # 'no_load' 无负载元数据模式：自重三维力矩 + 单位法兰参考质量三维力矩
    ref_mass = np.full(len(unique), float(weights.sum()), dtype=np.float64)
    m3_plus_u = _moments_3d_world(bod_u, ori_u, tip_u, weights, centers, ref_mass, zeros_cu)
    tau_unit_3d_u = np.einsum("ujma,uja->ujm", dirs_u, m3_plus_u - m3_self_u) / denom

    return MechanicalFeaturesV9(
        mode="no_load",
        B_G=bg_u[index],
        S_3d=s3d_u[index],
        tau_3d=tau_self_3d_u[index],
        tau_unit_3d=tau_unit_3d_u[index],
        tau_self_drive_u=tau_self_drive_u,
        E_dq0=e_dq0,
        tau_self_ref=tau_ref,
        denom_nm=denom,
        arm_length_m=length,
    )


def build_linear_48_basis(mf: MechanicalFeaturesV9) -> tuple[np.ndarray | None, np.ndarray | None]:
    """构造纯净的 48 维线性物理基 [B_G(42), B_{E,drive}(6)] 以及可选的 6 维单位负载柔顺基。"""
    if mf.mode == "none" or mf.B_G is None or mf.S_3d is None or mf.tau_3d is None:
        return None, None
    s_drive = mf.S_3d[:, :, :, 0]        # 驱动轴运动螺旋，形状 [N, 6(李代数坐标), 6(关节)]
    tau_drive = mf.tau_3d[:, :, 0]       # 驱动轴无量纲重力力矩，形状 [N, 6(关节)]
    b_e = s_drive * tau_drive[:, None, :]
    b_48 = np.concatenate((mf.B_G, b_e), axis=-1)
    if mf.tau_unit_3d is not None:
        b_unit = s_drive * mf.tau_unit_3d[:, None, :, 0]
    else:
        b_unit = None
    return b_48, b_unit
