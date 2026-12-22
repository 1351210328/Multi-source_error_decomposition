"""V10 18 自由度非线性静力柔顺求解器与 6D Matérn-5/2 连续随机场。

包含：
1. 6 轴主传动平滑奇对称空程 + 12 自由度离轴轴承倾覆柔度准静态平衡求解器 (`deform_v10`)；
2. 精确四状态 SE(3) 位姿与 Shapley 几何/弹性标签计算 (`evaluate_four_states_v10`)；
3. C^2 阶 6D ARD Matérn-5/2 连续随机场实现 (`ContinuousMatern52Field`)。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist
from scipy.stats import qmc

from .kinematics import exp_rot, labels_from_states
from .types import GRAVITY, NUM_LOADS


@dataclass(frozen=True)
class ElasticSpecV10:
    """单台安装实例的 18 自由度非线性静力柔顺参数规格。"""

    stiffness_nm_rad: np.ndarray           # (6,) 主传动轴扭转刚度 k_j
    offaxis_compliance_rad_nm: np.ndarray  # (6, 2) 正交离轴轴承倾覆柔度
    ortho_axes_local: np.ndarray           # (6, 2, 3) 垂直于局部驱动轴的单位正交基轴
    lost_motion_rad: np.ndarray            # (6,) 半空程死区角
    preload_torque_nm: np.ndarray          # (6,) 预紧过渡力矩宽度
    rated_torque_bound_nm: np.ndarray      # (6,) 100% 额定负载下的硬件力矩上限
    payload_masses_kg: np.ndarray          # (8,) 负载质量序列
    payload_com_m: np.ndarray              # (8, 3) 负载质心偏置序列


def build_ortho_axes(axes: np.ndarray) -> np.ndarray:
    """返回垂直于各规范关节驱动轴的单位正交基 (6, 2, 3)。"""
    ortho = np.zeros((6, 2, 3), dtype=np.float64)
    for j in range(6):
        ax = np.asarray(axes[j], dtype=np.float64)
        ax = ax / np.linalg.norm(ax)
        ref = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        b1 = np.cross(ax, ref)
        b1 /= np.linalg.norm(b1)
        b2 = np.cross(ax, b1)
        b2 /= np.linalg.norm(b2)
        ortho[j, 0] = b1
        ortho[j, 1] = b2
    return ortho


def compliance_map(
    tau: np.ndarray,
    stiffness: np.ndarray,
    lost_motion: np.ndarray,
    preload_torque: np.ndarray,
) -> np.ndarray:
    """平滑奇函数本构柔顺映射 Phi(tau) = tau / k + delta_lm * tanh(tau / tau_0)。"""
    return tau / stiffness + lost_motion * np.tanh(tau / preload_torque)


def differential_stiffness(
    tau: np.ndarray,
    stiffness: np.ndarray,
    lost_motion: np.ndarray,
    preload_torque: np.ndarray,
) -> np.ndarray:
    """力矩状态 tau 处的局部切线刚度 (d Phi / d tau)^(-1)。"""
    u = np.clip(tau / preload_torque, -25.0, 25.0)
    sech2 = 1.0 / np.square(np.cosh(u))
    dphi_dtau = (1.0 / stiffness) + (lost_motion / preload_torque) * sech2
    return 1.0 / dphi_dtau


def chain_frames_with_tilt(
    angles: np.ndarray,
    tilt_rad: np.ndarray | None,
    before: np.ndarray,
    axes: np.ndarray,
    ortho_axes: np.ndarray,
    after: np.ndarray,
    base: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """同时包含各关节驱动角与 2 自由度离轴轴承倾覆角的正向运动学递推。"""
    lead = angles.shape[:-1]
    cur = np.broadcast_to(np.eye(4, dtype=np.float64) if base is None else base, (*lead, 4, 4)).copy()
    bodies = np.empty((*lead, 6, 4, 4), dtype=np.float64)
    directions = np.empty((*lead, 6, 3), dtype=np.float64)
    ortho_world = np.empty((*lead, 6, 2, 3), dtype=np.float64)
    origins = np.empty((*lead, 6, 3), dtype=np.float64)

    for j in range(6):
        j_frame = cur @ before[j]
        r_j = j_frame[..., :3, :3]
        origins[..., j, :] = j_frame[..., :3, 3]
        directions[..., j, :] = np.einsum("...ab,b->...a", r_j, axes[j])
        ortho_world[..., j, 0, :] = np.einsum("...ab,b->...a", r_j, ortho_axes[j, 0])
        ortho_world[..., j, 1, :] = np.einsum("...ab,b->...a", r_j, ortho_axes[j, 1])

        rot_vec = angles[..., j : j + 1] * axes[j]
        if tilt_rad is not None:
            rot_vec = (
                rot_vec
                + tilt_rad[..., j, 0:1] * ortho_axes[j, 0]
                + tilt_rad[..., j, 1:2] * ortho_axes[j, 1]
            )
        r_rel = exp_rot(rot_vec)
        rel_tf = np.broadcast_to(np.eye(4, dtype=np.float64), (*lead, 4, 4)).copy()
        rel_tf[..., :3, :3] = r_rel
        cur = j_frame @ rel_tf @ after[j]
        bodies[..., j, :, :] = cur

    return bodies, directions, ortho_world, origins


def full_gravity_moments_3d(
    bodies: np.ndarray,
    origins: np.ndarray,
    masses: np.ndarray,
    centers: np.ndarray,
    flange: np.ndarray,
    payload_masses: np.ndarray,
    payload_com: np.ndarray,
    gravity: np.ndarray = GRAVITY,
) -> np.ndarray:
    """计算各关节原点处的完整 3D 世界坐标系静重力矩矢量 M_{g,j} [N, L, 6, 3]。"""
    com_world = np.einsum("nljab,jb->nlja", bodies[..., :3, :3], centers) + bodies[..., :3, 3]
    load_world = np.einsum("nlab,lb->nla", flange[..., :3, :3], payload_com) + flange[..., :3, 3]
    f_links = masses[None, None, :, None] * gravity[None, None, None, :]
    f_load = payload_masses[None, :, None] * gravity[None, None, :]

    moments = np.zeros((*bodies.shape[:2], 6, 3), dtype=np.float64)
    for j in range(6):
        o_j = origins[:, :, j, :]
        m_links = np.cross(com_world[:, :, j:, :] - o_j[:, :, None, :], f_links[:, :, j:, :]).sum(axis=2)
        m_load = np.cross(load_world - o_j, f_load)
        moments[:, :, j, :] = m_links + m_load
    return moments


def deform_v10(
    q: np.ndarray,
    chain: dict,
    before: np.ndarray,
    masses: np.ndarray,
    centers: np.ndarray,
    espec: ElasticSpecV10,
    base: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """求解耦合的 18 自由度（6 个主轴扭转 + 12 个离轴轴承倾覆）非线性准静态静力平衡方程。"""
    n_q = len(q)
    n_loads = int(len(espec.payload_masses_kg))
    target = np.broadcast_to(q[:, None, :], (n_q, n_loads, 6))
    d = np.zeros((n_q, n_loads, 6), dtype=np.float64)
    tilt = np.zeros((n_q, n_loads, 6, 2), dtype=np.float64)

    def eval_equilibrium_step(d_cur: np.ndarray, tilt_cur: np.ndarray):
        bodies, dirs, ortho_w, origins = chain_frames_with_tilt(
            target + d_cur, tilt_cur, before, chain["axes"], espec.ortho_axes_local, chain["after"], base
        )
        flange = bodies[..., -1, :, :] @ chain["flange"]
        m3d = full_gravity_moments_3d(
            bodies, origins, masses, centers, flange, espec.payload_masses_kg, espec.payload_com_m
        )
        tau_drive = np.einsum("nlja,nlja->nlj", dirs, m3d)
        tau_ortho = np.einsum("nljma,nlja->nljm", ortho_w, m3d)
        d_next = compliance_map(tau_drive, espec.stiffness_nm_rad, espec.lost_motion_rad, espec.preload_torque_nm)
        tilt_next = np.clip(tau_ortho * espec.offaxis_compliance_rad_nm[None, None, :, :], -0.008, 0.008)
        return flange, tau_drive, d_next - d_cur, tilt_next - tilt_cur

    norm = np.inf
    it = 0
    for it in range(50):
        _, _, res_d, res_t = eval_equilibrium_step(d, tilt)
        norm = float(max(np.max(np.abs(res_d)), np.max(np.abs(res_t))))
        if norm <= 1e-10:
            break
        damping = 1.0
        while damping >= 1.0 / 64.0:
            tr_d = d + damping * res_d
            tr_t = tilt + damping * res_t
            _, _, rd2, rt2 = eval_equilibrium_step(tr_d, tr_t)
            if float(max(np.max(np.abs(rd2)), np.max(np.abs(rt2)))) < norm:
                d, tilt = tr_d, tr_t
                break
            damping *= 0.5
        else:
            raise RuntimeError("Nonlinear 18-DoF VJM static solver failed to find decreasing step")
    if norm > 1e-10:
        raise RuntimeError(f"Nonlinear 18-DoF VJM convergence failed: residual={norm:g}")

    flange_final, tau_star, _, _ = eval_equilibrium_step(d, tilt)
    k_diff = differential_stiffness(tau_star, espec.stiffness_nm_rad, espec.lost_motion_rad, espec.preload_torque_nm)
    return flange_final, d, tilt, {
        "iterations": int(it + 1),
        "residual_rad": float(norm),
        "min_k_diff": float(np.min(k_diff)),
        "max_tilt_mrad": float(np.max(np.abs(tilt)) * 1e3),
    }


def evaluate_four_states_v10(
    model_name: str,
    chain: dict,
    limits: np.ndarray,
    masses: np.ndarray,
    centers: np.ndarray,
    q: np.ndarray,
    g_pert,
    espec: ElasticSpecV10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict, np.ndarray]:
    """计算精确的四状态 SE(3) 位姿（00、10、01、11）以及 Shapley 几何/弹性切空间真值标签。"""
    del model_name
    q = np.asarray(q, dtype=np.float64)
    q_pert = q + g_pert.delta_q0_rad[None, :]
    n_loads = int(len(espec.payload_masses_kg))

    b00, _, _, _ = chain_frames_with_tilt(
        q, None, chain["before"], chain["axes"], espec.ortho_axes_local, chain["after"], None
    )
    t00 = np.repeat((b00[..., -1, :, :] @ chain["flange"])[:, None], n_loads, axis=1)

    b10, _, _, _ = chain_frames_with_tilt(
        q_pert, None, g_pert.before_perturbed, chain["axes"], espec.ortho_axes_local, chain["after"], g_pert.base_offset
    )
    t10 = np.repeat(((b10[..., -1, :, :] @ chain["flange"]) @ g_pert.tool_offset)[:, None], n_loads, axis=1)

    t01, d0, _, s0 = deform_v10(q, chain, chain["before"], masses, centers, espec, base=None)
    f11, d1, _, s1 = deform_v10(
        q_pert, chain, g_pert.before_perturbed, masses, centers, espec, base=g_pert.base_offset
    )
    t11 = f11 @ g_pert.tool_offset

    states = np.stack((t00, t10, t01, t11), axis=-3)
    v, g, e = labels_from_states(states)
    closure = float(np.max(np.abs(g + e - v[..., 3, :] + v[..., 0, :])))

    cmd_nom = np.broadcast_to(q[:, None, :], d0.shape)
    cmd_pert = np.broadcast_to(q_pert[:, None, :], d1.shape)
    lim_lo = limits[:, 0] - 0.012
    lim_hi = limits[:, 1] + 0.012
    legal = True
    for angles in (cmd_nom, cmd_pert, cmd_nom + d0, cmd_pert + d1):
        legal &= bool(np.all(angles >= lim_lo) and np.all(angles <= lim_hi))
    dmax = np.maximum(np.abs(d0).max(axis=(0, 1)), np.abs(d1).max(axis=(0, 1)))
    residual = float(max(s0["residual_rad"], s1["residual_rad"]))
    good = bool(legal and closure < 1e-8 and residual <= 1e-10 and dmax.max() < 0.030)

    diagnostics = {
        "status": "PASS" if good else "FAIL",
        "legal_all_states": legal,
        "equilibrium_residual_max_rad": residual,
        "closure_max_mm_or_rad": closure,
        "dmax_per_joint_rad": dmax.tolist(),
        "max_offaxis_tilt_mrad": float(max(s0["max_tilt_mrad"], s1["max_tilt_mrad"])),
        "k_nm_rad": espec.stiffness_nm_rad.tolist(),
    }
    return t00, g, e, diagnostics, states


def _matern52_kernel(x1: np.ndarray, x2: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """C^2 阶 6D ARD Matérn-5/2 核函数。"""
    d = cdist(x1 / lengths[None, :], x2 / lengths[None, :], metric="euclidean")
    s5 = np.sqrt(5.0) * d
    return (1.0 + s5 + (5.0 / 3.0) * (d * d)) * np.exp(-s5)


@dataclass(frozen=True)
class ContinuousMatern52Field:
    """基于置乱 Sobol 诱导节点的连续 C^2 Matérn-5/2 随机场。"""

    knots: np.ndarray
    lengths: np.ndarray
    chol_uu: np.ndarray
    dual_weights: np.ndarray

    @classmethod
    def create(cls, num_knots: int, out_dim: int, lengths: np.ndarray, seed_int: int) -> "ContinuousMatern52Field":
        rng = np.random.default_rng(seed_int)
        sobol = qmc.Sobol(d=6, scramble=True, seed=int(rng.integers(2**31)))
        m_pow = int(np.round(np.log2(num_knots)))
        knots = sobol.random_base2(m_pow)
        k_uu = _matern52_kernel(knots, knots, lengths) + 1e-9 * np.eye(num_knots)
        chol_uu = cholesky(k_uu, lower=True, check_finite=True)
        z = rng.standard_normal((num_knots, out_dim))
        dual = solve_triangular(chol_uu.T, z, lower=False, check_finite=True)
        return cls(knots=knots, lengths=lengths.copy(), chol_uu=chol_uu, dual_weights=dual)

    def __call__(self, u_norm: np.ndarray) -> np.ndarray:
        k_xu = _matern52_kernel(u_norm, self.knots, self.lengths)
        v = solve_triangular(self.chol_uu, k_xu.T, lower=True, check_finite=True)
        proj_std = np.sqrt(np.maximum(np.sum(v * v, axis=0), 0.25))[:, None]
        return (k_xu @ self.dual_weights) / proj_std
