"""GER-v6 四层级差异化虚拟关节模型（VJM）+ [0% - 80%] 8 级负载序列 + 平滑空程求解器（E）。

相较于 v5.3.2 的升级：
1. 基于机械架构的四层级关节刚度（谐波减速协作臂 vs 紧凑型 / 中型 RV / 重型全 RV 工业臂），
   包含基座至腕部的柔顺度梯度与臂展细长比修正。
2. 硬件力矩包络严格锚定于 1.0 * rated_payload_kg（与测试负载解耦）。
3. 覆盖额定容量 [0% - 80%] 的 8 级工业负载序列（6 档同轴 + 2 档偏心），采用臂展自适应质心力臂。
4. 平滑可微双曲正切空程（减速器力矩反向死区）：
       Phi_j(tau_j) = tau_j / k_j + delta_lm_j * tanh(tau_j / tau_0_j)
   保持机器精度的静力平衡收敛性、正定切线刚度矩阵以及精确的四状态 SE(3) Shapley 闭合特性。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _sub in ("geu_v5_2_1", "geu_v5_2", "geu_v5"):
    _p = str(ROOT / "docs" / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from elastic_candidate import torque_envelope  # noqa: E402
from geu_v5.installation import (  # noqa: E402
    GRAVITY,
    LOAD_SCREEN,
    TOOL_FIXTURE_COM_M,
    TOOL_FIXTURE_KG,
    rigid,
)
from geu_v5.physics import chain_frames, gravity_torques, labels_from_states  # noqa: E402
from .geometry_v6 import GeometricPerturbationV6, characteristic_reach
from .robots_v6 import TierSpec

# 8 级负载 [0% - 80%] 运行包络：6 档同轴阶梯负载 + 2 档偏心力矩负载
LOAD_FRACTIONS_V6 = np.array([0.00, 0.15, 0.30, 0.50, 0.65, 0.80, 0.40, 0.70], dtype=float)
NUM_LOADS_V6 = int(len(LOAD_FRACTIONS_V6))


@dataclass(frozen=True)
class ElasticInstallationSpecV6:
    stiffness_nm_rad: np.ndarray     # (6,) 线性扭转刚度 k_j
    lost_motion_rad: np.ndarray      # (6,) 半空程死区宽度 delta_lm_j
    preload_torque_nm: np.ndarray    # (6,) 过渡力矩宽度 tau_0_j
    rated_torque_bound_nm: np.ndarray  # (6,) 100% 额定负载下的硬件力矩上限
    payload_masses_kg: np.ndarray    # (8,) 末端负载质量序列 (kg)
    payload_com_m: np.ndarray        # (8, 3) 法兰坐标系下的负载质心位置序列 (m)


def payload_com_schedule_v6(chain: dict) -> np.ndarray:
    """计算臂展自适应的法兰坐标系质心位置序列 (8, 3)，单位为米 (m)。"""
    reach_m = characteristic_reach(chain)
    scale = float(np.clip(reach_m / 1.20, 0.45, 2.10))
    coaxial = [0.0, 0.0, 0.042 * scale]
    ecc_x = [0.032 * scale, 0.0, 0.048 * scale]
    ecc_yz = [0.012 * scale, 0.030 * scale, 0.055 * scale]
    return np.array([coaxial] * 6 + [ecc_x, ecc_yz], dtype=float)


def build_elastic_spec_v6(
    chain: dict,
    masses: np.ndarray,
    centers: np.ndarray,
    rating_kg: float,
    tier: TierSpec,
    elastic_seed: int,
    params: dict,
) -> ElasticInstallationSpecV6:
    """抽样生成特定安装实例的四层级关节刚度与平滑空程参数。"""
    reach_m = characteristic_reach(chain)
    load_com = payload_com_schedule_v6(chain)
    max_com_norm = float(np.linalg.norm(load_com, axis=1).max())

    # 将硬件力矩包络严格锚定在 100% 铭牌额定负载（硬件不变量）
    rated_bound = torque_envelope(chain, masses, centers, 1.0 * rating_kg, max_com_norm)

    slenderness = (reach_m / tier.reference_reach_m) ** float(params["e_slenderness_exp"])
    e_scale = float(params["e_compliance_scale"])
    dref_vec = np.array(
        [tier.dref_base_rad] * 3 + [tier.dref_wrist_rad] * 3,
        dtype=float,
    ) * slenderness * e_scale

    rng = np.random.default_rng(elastic_seed)
    w_common = float(params["e_installation_common_log_half_width"])
    w_joint = float(params["e_joint_log_half_width"])
    shared = rng.uniform(-1.0, 1.0) * w_common
    local = rng.uniform(-1.0, 1.0, size=6) * w_joint
    stiffness = (rated_bound / dref_vec) * np.exp(shared + local)

    lm_scale = float(params["e_lost_motion_scale"])
    lm_nom = np.array(
        [tier.lost_motion_base_rad] * 3 + [tier.lost_motion_wrist_rad] * 3,
        dtype=float,
    ) * lm_scale
    # 特定安装实例在空程上的减速器磨损差异
    lm_wear = np.exp(rng.uniform(-0.28, 0.28, size=6))
    lost_motion = lm_nom * lm_wear

    tau_frac = float(params["e_preload_torque_fraction"])
    preload_torque = np.maximum(tau_frac * rated_bound, 1e-4)

    return ElasticInstallationSpecV6(
        stiffness_nm_rad=stiffness,
        lost_motion_rad=lost_motion,
        preload_torque_nm=preload_torque,
        rated_torque_bound_nm=rated_bound,
        payload_masses_kg=LOAD_FRACTIONS_V6 * float(rating_kg),
        payload_com_m=load_com,
    )


def _compliance_map(
    tau: np.ndarray,
    stiffness: np.ndarray,
    lost_motion: np.ndarray,
    preload_torque: np.ndarray,
) -> np.ndarray:
    """平滑奇函数本构柔顺映射 Phi(tau) = tau / k + delta_lm * tanh(tau / tau_0)。"""
    return tau / stiffness + lost_motion * np.tanh(tau / preload_torque)


def _differential_stiffness(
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


def solve_static_v6(
    force_fn,
    espec: ElasticInstallationSpecV6,
    shape: tuple[int, ...],
    *,
    tolerance: float = 1e-10,
    max_iterations: int = 50,
    check_stability: bool = True,
) -> tuple[np.ndarray, dict]:
    """面向非线性平滑空程虚拟关节模型（VJM）静力平衡方程 d = Phi(Q(d)) 的阻尼不动点求解器。"""
    k = espec.stiffness_nm_rad
    lm = espec.lost_motion_rad
    tau0 = espec.preload_torque_nm

    d = np.zeros(shape, dtype=float)

    def step(x: np.ndarray) -> np.ndarray:
        tau = force_fn(x)
        return _compliance_map(tau, k, lm, tau0) - x

    norm = np.inf
    iteration = 0
    for iteration in range(max_iterations):
        residual = step(d)
        norm = float(np.max(np.abs(residual)))
        if norm <= tolerance:
            break
        damping = 1.0
        while damping >= 1.0 / 64.0:
            trial = d + damping * residual
            if float(np.max(np.abs(step(trial)))) < norm:
                d = trial
                break
            damping *= 0.5
        else:
            raise RuntimeError("No decreasing static residual step in nonlinear VJM solver")
    else:
        norm = float(np.max(np.abs(step(d))))
        if norm > tolerance:
            raise RuntimeError(f"Nonlinear VJM static convergence failed; residual {norm:g}")

    if check_stability:
        tau_star = force_fn(d)
        k_diff = _differential_stiffness(tau_star, k, lm, tau0)  # (..., 6)
        inv_sqrt_k = 1.0 / np.sqrt(k_diff)
        dq = np.eye(d.shape[-1], dtype=float) * 1e-6
        force_jac = np.stack([(force_fn(d + h) - force_fn(d - h)) / 2e-6 for h in dq], axis=-1)
        # 归一化切线刚度矩阵：I - K_diff^(-1/2) * (dQ/dd) * K_diff^(-1/2)
        eye6 = np.eye(6, dtype=float)
        scaled_jac = inv_sqrt_k[..., :, None] * force_jac * inv_sqrt_k[..., None, :]
        tangent = eye6 - scaled_jac
        asymmetry = np.max(np.abs(tangent - np.swapaxes(tangent, -1, -2)), axis=(-1, -2))
        scale = np.maximum(1.0, np.max(np.abs(tangent), axis=(-1, -2)))
        if np.any(asymmetry > 1e-5 * scale):
            raise ArithmeticError("Nonlinear VJM static tangent is unexpectedly nonconservative")
        normalized = 0.5 * (tangent + np.swapaxes(tangent, -1, -2))
        margin = float(np.min(np.linalg.eigvalsh(normalized)))
        if margin <= 0.0:
            raise ArithmeticError("Nonlinear VJM static equilibrium is locally unstable")
    else:
        margin = None

    return d, {
        "iterations": int(iteration + 1),
        "normalized_residual": float(norm),
        "scaled_tangent_min_eigenvalue": margin,
    }


def deform_v6(
    q: np.ndarray,
    chain: dict,
    before: np.ndarray,
    masses: np.ndarray,
    centers: np.ndarray,
    espec: ElasticInstallationSpecV6,
    base: np.ndarray | None = None,
    *,
    check_stability: bool = False,
    gravity: np.ndarray = GRAVITY,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """求解全部 8 种负载工况下的准静态平衡变形。"""
    target = np.broadcast_to(q[:, None, :], (len(q), NUM_LOADS_V6, 6))

    def read(angle: np.ndarray):
        body, axes, origins = chain_frames(angle, before, chain["axes"], chain["after"], base)
        flange = body[..., -1, :, :] @ chain["flange"]
        tau = gravity_torques(
            body, axes, origins, masses, centers, flange,
            espec.payload_masses_kg, espec.payload_com_m, gravity,
        )
        return flange, tau

    d, solver = solve_static_v6(
        lambda x: read(target + x)[1],
        espec,
        target.shape,
        check_stability=check_stability,
    )
    return read(target + d)[0], d, solver


def load_screen_v6(
    model_name: str,
    chain: dict,
    angles: np.ndarray,
    before: np.ndarray,
    espec: ElasticInstallationSpecV6,
    base: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """核验全部 8 种负载工况下的公开腕部许用力矩与负载质心偏移限值。"""
    rated, radius, limits = LOAD_SCREEN[model_name]
    b, a, o = chain_frames(angles, before, chain["axes"], chain["after"], base)
    flange = b[..., -1, :, :] @ chain["flange"]
    payload = espec.payload_masses_kg
    total = payload + TOOL_FIXTURE_KG
    center = (payload[:, None] * espec.payload_com_m + TOOL_FIXTURE_KG * TOOL_FIXTURE_COM_M) / total[:, None]
    zeros = np.zeros(6, dtype=float)
    wrist = gravity_torques(b, a, o, zeros, np.zeros((6, 3)), flange, total, center, GRAVITY)[..., 3:]
    valid = np.broadcast_to(
        (total <= rated) & (True if radius is None else np.linalg.norm(center, axis=-1) <= radius),
        wrist.shape[:-1],
    )
    if limits is not None:
        valid = valid & (np.abs(wrist) <= np.asarray(limits)).all(axis=-1)
    return valid, {
        "total_max_kg": float(np.max(total)),
        "largest_combined_CoM_offset_m": float(np.max(np.linalg.norm(center, axis=-1))),
        "wrist_abs_max_Nm": np.max(np.abs(wrist), axis=(0, 1)).tolist(),
        "published_wrist_limit_Nm": limits,
        "published_capacity_kg": rated,
    }


def evaluate_four_states_v6(
    model_name: str,
    chain: dict,
    limits: np.ndarray,
    masses: np.ndarray,
    centers: np.ndarray,
    q: np.ndarray,
    g_pert: GeometricPerturbationV6,
    espec: ElasticInstallationSpecV6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict, np.ndarray]:
    """计算精确的四状态 SE(3) 位姿 (00, 10, 01, 11) 以及 Shapley G/E 切空间标签。"""
    q = np.asarray(q, dtype=float)
    if q.ndim != 2 or q.shape[1] != 6:
        raise ValueError("q must have shape (N, 6)")

    q_pert = q + g_pert.delta_q0_rad[None, :]

    t00 = np.repeat(rigid(q, chain, chain["before"])[:, None], NUM_LOADS_V6, axis=1)
    t10 = np.repeat(
        (rigid(q_pert, chain, g_pert.before_perturbed, g_pert.base_offset) @ g_pert.tool_offset)[:, None],
        NUM_LOADS_V6,
        axis=1,
    )
    t01, d0, s0 = deform_v6(q, chain, chain["before"], masses, centers, espec, check_stability=True)
    f11, d1, s1 = deform_v6(
        q_pert, chain, g_pert.before_perturbed, masses, centers, espec,
        base=g_pert.base_offset, check_stability=True,
    )
    t11 = f11 @ g_pert.tool_offset

    states = np.stack((t00, t10, t01, t11), axis=-3)  # (N, 8, 4, 4, 4)
    v, g, e = labels_from_states(states)
    closure = float(np.max(np.abs(g + e - v[..., 3, :] + v[..., 0, :])))

    cmd_nom = np.broadcast_to(q[:, None, :], d0.shape)
    cmd_pert = np.broadcast_to(q_pert[:, None, :], d1.shape)
    legal = True
    has_screen = model_name in LOAD_SCREEN
    for angles, arm, base in (
        (cmd_nom, chain["before"], None),
        (cmd_pert, g_pert.before_perturbed, g_pert.base_offset),
        (cmd_nom + d0, chain["before"], None),
        (cmd_pert + d1, g_pert.before_perturbed, g_pert.base_offset),
    ):
        if has_screen:
            screen, _ = load_screen_v6(model_name, chain, angles, arm, espec, base)
            legal &= bool(screen.all())
        legal &= bool(np.all(angles >= limits[:, 0]) and np.all(angles <= limits[:, 1]))

    dmax = np.maximum(np.abs(d0).max(axis=(0, 1)), np.abs(d1).max(axis=(0, 1)))
    margin = float(min(s0["scaled_tangent_min_eigenvalue"], s1["scaled_tangent_min_eigenvalue"]))
    residual = float(max(s0["normalized_residual"], s1["normalized_residual"]))
    good = bool(legal and closure < 1e-8 and margin > 0.0 and residual <= 1e-10 and dmax.max() < 0.015)

    diagnostics = {
        "status": "PASS" if good else "FAIL",
        "legal_all_states": legal,
        "tangent_scaled_min": margin,
        "equilibrium_residual_max_rad": residual,
        "closure_max_mm_or_rad": closure,
        "dmax_per_joint_rad": dmax.tolist(),
        "k_nm_rad": espec.stiffness_nm_rad.tolist(),
        "lost_motion_rad": espec.lost_motion_rad.tolist(),
        "preload_torque_nm": espec.preload_torque_nm.tolist(),
        "load_screen_available": has_screen,
    }
    return t00, g, e, diagnostics, states
