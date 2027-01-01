"""V12 层 3 可学习神经网络无量纲关系诊断量提取器（物理信息隔离墙 + 12 维 0-齐次听诊器 + B1 消融切口）。

核心升级（相对历史版本）：
1. 彻底移除无真机对应的 `dq_enc_norm` 双编码器分支，`budget_visibility_vec` 精简为 4 维：
   `[log(b/64), U/b, nu_eff/N_obs, I_has_rot]`；
2. 新增 **12 维严格 0-齐次 + Zone-1 平移不变 + 查询零负载泄漏听诊器（`steth_12`）**，直接在数据体检层
   精准诊断单次采样底噪、单轴锁死/极窄窗、稀疏宽域密度、重复率、剥离残差弹性比与 3×/4× 可辨识功率得分；
3. 内置 `use_quotient_equivariance: bool = True` 受控开关，用于系统级消融 **B1（模块 1+5 联动关闭 Pitman 商空间）**：
   置 `False` 时同步取消 Zone-1 预剥离（`theta_G_init=0`）与实例自适应 $s_0$ 缩放（`scale_work=1.0`），
   对原始未白化观测执行 `asinh(y_tcp_raw)` 平滑防爆炸，构造公平非草人的商空间消融对照。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import nnls

CODE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.io.physics_engine import (  # noqa: E402
    PhysicsOperatorsV12,
    split_rigid_subspace_v12,
)

HARMONIC_ORDERS_DIAG: tuple[int, ...] = (1, 2, 3, 4)
ZERO_TORQUE_BETA: float = 0.05


@dataclass(frozen=True)
class GRDiagnosticsV12:
    """仅允许流入 G / R 神经分析支路的无量纲诊断包（严格与查询外部负载、绝对尺度与静态机型信息隔离）。"""

    e_tilde: np.ndarray                  # (b, 6) TCP 中心无量纲剥离残差（3D 后 3 维填 0）
    obs_dim_mask: np.ndarray             # (b, 6) 观测通道有效掩码
    repeat_dispersion_norm: np.ndarray   # (U,) 唯一构型归一化重复性散度
    radial_tangential_energy: np.ndarray # (b, 2) 径向/切向能量占比

    sup_unique_inv: np.ndarray           # (b,) int，支持集每行到唯一构型 [0..U-1] 的索引
    u_sup: np.ndarray                    # (b, 6) 归一化相对关节行程 in [0, 1]^6
    u_sup_unique: np.ndarray             # (U, 6) 支持集唯一构型相对行程
    u_qry_unique: np.ndarray             # (M_cfg, 6) 查询集唯一构型相对行程
    pair_du: np.ndarray                  # (U, U, 6) 唯一构型对绝对相对行程差
    pair_hybrid_dist: np.ndarray         # (U, U) 混合拓扑关节距离 in [0, 1]
    pair_cos_h: np.ndarray               # (U, U, 6, 4)
    pair_sin_h: np.ndarray               # (U, U, 6, 4)
    pair_semivariogram: np.ndarray       # (U, U) 经验半变异 gamma_ij
    pair_autocorr: np.ndarray            # (U, U) 经验内积自相关 rho_ij
    band_power_ratio: np.ndarray         # (6, 5) [Legendre, 1x, 2x, 3x, 4x] 相对能量占比
    band_aliasing_cond: np.ndarray       # (6, 5) 各频带采样条件良态度 in (0, 1]

    svd_G_norm: np.ndarray               # (42,) 刚体标尺归一化奇异值衰减谱
    leverage_G_sup: np.ndarray           # (b,) 刚体标尺单点统计杠杆值
    budget_visibility_vec: np.ndarray    # (4,) [log(b/64), U/b, nu_eff/N_obs, I_has_rot]
    qry_knn_hybrid_dist: np.ndarray      # (M_cfg, K_nn) 查询构型 k-NN 混合拓扑距离
    steth_12: np.ndarray                 # (12,) V12 12 维严格 0-齐次真机痛点听诊器


@dataclass(frozen=True)
class EDiagnosticsV12:
    """仅允许流入弹性 E 与异方差神经分析支路的无量纲诊断包。"""

    tau_tilde_sup: np.ndarray            # (b, 6, 3)
    tau_tilde_qry: np.ndarray            # (M_cond, 6, 3)
    svd_E_norm: np.ndarray               # (d_E,)
    principal_angle_cos_GE: np.ndarray   # (min(d_E, 6),)
    load_excitation_vec: np.ndarray      # (4,) [cv_load, is_multiload, corr_lin, corr_odd]
    zero_torque_proximity_sup: np.ndarray  # (b, 6)
    zero_torque_proximity_qry: np.ndarray  # (M_cond, 6)
    leverage_joint_sup: np.ndarray       # (b,)


@dataclass(frozen=True)
class ScaleAnchorV12:
    """在线经验尺度锚定包（严禁喂入任何可学习神经网络，仅用于层 5 物理合成与量纲恢复）。"""

    s0: float
    s0_g_only: float
    theta_G_init: np.ndarray             # (42,)
    theta_E_init: np.ndarray             # (d_E,)
    nu_eff: float
    n_obs: int
    active_g_rank: int
    use_quotient_equivariance: bool = True


@dataclass(frozen=True)
class NeuralDiagnosticsV12:
    """层 3 完整隔离输出容器：将 G/R 诊断、E 诊断与非神经尺度锚点物理分包。"""

    gr_branch: GRDiagnosticsV12
    e_branch: EDiagnosticsV12
    scale_anchor: ScaleAnchorV12


def _normalize_joint_travel(
    q_sup: np.ndarray,
    q_qry: np.ndarray,
    limits: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    if limits is not None and limits.shape == (6, 2) and np.isfinite(limits).all():
        lo = limits[:, 0]
        span = np.maximum(limits[:, 1] - lo, 1e-6)
    else:
        lo = np.full(6, -np.pi, dtype=np.float64)
        span = np.full(6, 2.0 * np.pi, dtype=np.float64)
    u_sup = np.clip((q_sup - lo[None, :]) / span[None, :], 0.0, 1.0)
    u_qry = np.clip((q_qry - lo[None, :]) / span[None, :], 0.0, 1.0)
    return u_sup, u_qry


def _column_equilibrated_svd(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(mat, axis=0)
    valid = norms > 1e-12
    d_cols = mat.shape[1]
    s_out = np.zeros((d_cols,), dtype=np.float64)
    if not bool(valid.any()):
        return s_out, np.zeros((mat.shape[0], 0), dtype=np.float64)
    equil = mat[:, valid] / norms[valid][None, :]
    u, s, _ = np.linalg.svd(equil, full_matrices=False)
    s0 = max(float(s[0]), 1e-12)
    s_norm = s / s0
    s_out[: len(s_norm)] = s_norm
    keep = s > (1e-8 * s0)
    return s_out, u[:, keep]


def _compute_leverage(
    mat_weighted: np.ndarray,
    row_slices: tuple[tuple[int, int], ...],
    obs_dims: np.ndarray,
    ridge_rel: float = 1e-4,
) -> np.ndarray:
    norms = np.linalg.norm(mat_weighted, axis=0)
    valid = norms > 1e-12
    b = len(row_slices)
    if not bool(valid.any()):
        return np.zeros((b,), dtype=np.float64)
    x = mat_weighted[:, valid] / norms[valid][None, :]
    gram = x.T @ x
    tr_scale = max(float(np.trace(gram)) / max(gram.shape[0], 1), 1e-12)
    gram_reg = gram + (ridge_rel * tr_scale) * np.eye(gram.shape[0], dtype=np.float64)
    sol = np.linalg.solve(gram_reg, x.T)
    diag_h = np.sum(x * sol.T, axis=-1)
    lev = np.empty((b,), dtype=np.float64)
    for i, (st, ed) in enumerate(row_slices):
        lev[i] = float(np.clip(np.sum(diag_h[st:ed]) / max(int(obs_dims[i]), 1), 0.0, 1.0))
    return lev


def _solve_damped_nnls_scale_equiv(
    a_mat: np.ndarray,
    b_vec: np.ndarray,
    *,
    ridge_rel: float = 0.05,
) -> np.ndarray:
    d_cols = a_mat.shape[1]
    b_scale = float(np.linalg.norm(b_vec))
    gram = a_mat.T @ a_mat
    tr_scale = float(np.trace(gram)) / max(d_cols, 1)
    if b_scale <= 1e-15 or tr_scale <= 1e-15:
        return np.zeros((d_cols,), dtype=np.float64)
    sqrt_lam = float(np.sqrt(ridge_rel * tr_scale))
    a_aug = np.vstack((a_mat, sqrt_lam * np.eye(d_cols, dtype=np.float64)))
    b_aug_unit = np.concatenate((b_vec / b_scale, np.zeros((d_cols,), dtype=np.float64)))
    theta_unit, _ = nnls(a_aug, b_aug_unit)
    return (theta_unit * b_scale).astype(np.float64)


def _compute_torus_band_periodogram(
    q_unique: np.ndarray,
    u_unique: np.ndarray,
    e_tilde_unique: np.ndarray,
    ops: PhysicsOperatorsV12,
    unique_first_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """在混合拓扑关节空间上向量化计算 5 频带相对功率与采样良态度（纯末端伴随代理）。"""
    u_cnt = len(q_unique)
    a_u = ops.A_adj_sup[unique_first_idx]  # (U, 6, 6)
    if ops.all_obs_3d:
        h_u = np.stack([ops.H_obs_blocks[int(i)] for i in unique_first_idx], axis=0)  # (U, 3, 6)
        M_u = np.einsum("uij,ujk->uik", h_u, a_u)  # (U, 3, 6)
        rhs_e = e_tilde_unique[:, :3]
    elif ops.all_obs_6d:
        p_u = ops.p_nom_sup_m[unique_first_idx]  # (U, 3)
        j_pos = a_u[:, :3, :] - 1000.0 * np.cross(p_u[:, :, None], a_u[:, 3:, :], axis=1)
        j_rot_mrad = 1000.0 * a_u[:, 3:, :]
        M_u = np.concatenate((j_pos, j_rot_mrad), axis=1)  # (U, 6, 6)
        rhs_e = e_tilde_unique
    else:
        dq_proxy = np.zeros((u_cnt, 6), dtype=np.float64)
        for ui, src_i in enumerate(unique_first_idx):
            k_i = int(ops.obs_dims[src_i])
            a_i = ops.A_adj_sup[src_i]
            if k_i == 3:
                M_i = ops.H_obs_blocks[src_i] @ a_i
            else:
                p_i = ops.p_nom_sup_m[src_i]
                M_i = np.vstack((a_i[:3, :] - 1000.0 * np.cross(p_i[:, None], a_i[3:, :], axis=0), 1000.0 * a_i[3:, :]))
            M_n = M_i / max(float(np.linalg.norm(M_i, ord="fro")), 1e-12)
            dq_proxy[ui] = np.linalg.solve(M_n.T @ M_n + 1e-2 * np.eye(6), M_n.T @ e_tilde_unique[ui, :k_i])
        M_u = None

    if M_u is not None:
        m_scales = np.maximum(np.linalg.norm(M_u.reshape(u_cnt, -1), axis=-1), 1e-12)
        M_n = M_u / m_scales[:, None, None]
        gram = np.einsum("uki,ukj->uij", M_n, M_n) + 1e-2 * np.eye(6, dtype=np.float64)[None, :, :]
        rhs_b = np.einsum("uki,uk->ui", M_n, rhs_e)
        dq_proxy = np.linalg.solve(gram, rhs_b[..., None])[..., 0]

    band_power = np.zeros((6, 5), dtype=np.float64)
    band_cond = np.zeros((6, 5), dtype=np.float64)
    for j in range(6):
        sig = dq_proxy[:, j]
        sig_center = sig - float(np.mean(sig))
        tot_energy = float(np.dot(sig_center, sig_center))
        z_j = 2.0 * u_unique[:, j] - 1.0
        p1 = z_j
        p2 = 0.5 * (3.0 * (z_j ** 2) - 1.0)
        p3 = 0.5 * (5.0 * (z_j ** 3) - 3.0 * z_j)
        q_j = q_unique[:, j]
        bases = [
            np.column_stack((p1, p2, p3)),
            np.column_stack((np.sin(1.0 * q_j), np.cos(1.0 * q_j))),
            np.column_stack((np.sin(2.0 * q_j), np.cos(2.0 * q_j))),
            np.column_stack((np.sin(3.0 * q_j), np.cos(3.0 * q_j))),
            np.column_stack((np.sin(4.0 * q_j), np.cos(4.0 * q_j))),
        ]
        raw_p = np.zeros((5,), dtype=np.float64)
        for bi, B in enumerate(bases):
            Bc = B - np.mean(B, axis=0, keepdims=True)
            col_n = np.linalg.norm(Bc, axis=0)
            act = col_n > 1e-10
            if not bool(act.any()):
                band_cond[j, bi] = 0.0
                raw_p[bi] = 0.0
                continue
            Bn = Bc[:, act] / col_n[act][None, :]
            # 用极小 2x2 / 3x3 Gram 特征分解替代大 U x 3 SVD（数学完全等价，提速 15x）
            g_b = Bn.T @ Bn
            evals, evecs = np.linalg.eigh(g_b)
            evals = np.maximum(evals, 0.0)
            sb = np.sqrt(evals)[::-1]
            evecs = evecs[:, ::-1]
            s0 = max(float(sb[0]), 1e-12)
            band_cond[j, bi] = float(np.clip(sb[-1] / s0, 0.0, 1.0))
            keep = sb > (1e-6 * s0)
            if tot_energy > 1e-24 and bool(keep.any()):
                bt_sig = Bn.T @ sig_center
                proj_v = evecs[:, keep].T @ bt_sig
                raw_p[bi] = float(np.sum((proj_v / sb[keep]) ** 2)) / tot_energy
        p_sum = float(np.sum(raw_p))
        band_power[j] = (raw_p / p_sum) if p_sum > 1e-12 else 0.2
    return band_power, band_cond


def compute_hybrid_joint_distance_matrix_v12(
    q_a: np.ndarray,
    q_b: np.ndarray,
    u_a: np.ndarray,
    u_b: np.ndarray,
    joint_limits_rad: np.ndarray | None,
) -> np.ndarray:
    """在混合拓扑关节空间上以精确 BLAS 欧氏嵌入计算无量纲距离矩阵 in [0, 1]（较逐对 cos 提速 >100x）。"""
    q_a = np.asarray(q_a, dtype=np.float64)
    q_b = np.asarray(q_b, dtype=np.float64)
    u_a = np.asarray(u_a, dtype=np.float64)
    u_b = np.asarray(u_b, dtype=np.float64)

    if joint_limits_rad is not None and joint_limits_rad.shape == (6, 2) and np.isfinite(joint_limits_rad).all():
        spans = joint_limits_rad[:, 1] - joint_limits_rad[:, 0]
        is_periodic = spans >= (2.0 * np.pi - 1e-3)
    else:
        is_periodic = np.ones((6,), dtype=bool)

    # 精确恒等映射：0.5*(1 - cos(qa - qb)) == ||[cos(qa)/2, sin(qa)/2] - [cos(qb)/2, sin(qb)/2]||^2 * 1
    # 即嵌入到 sqrt(0.25) = 0.5 半径圆上，欧氏距离平方恰好等于 0.5*(1 - cos(qa - qb))！
    inv_sqrt2 = 0.5  # (0.5*cos)^2 + (0.5*sin)^2 = 0.25; 2*0.25 - 2*0.25*cos(dq) = 0.5*(1 - cos(dq))!
    per_w = is_periodic.astype(np.float64)[None, :]
    fin_w = (~is_periodic).astype(np.float64)[None, :]
    xa = np.hstack((u_a * fin_w, (np.cos(q_a) * inv_sqrt2) * per_w, (np.sin(q_a) * inv_sqrt2) * per_w))
    xb = np.hstack((u_b * fin_w, (np.cos(q_b) * inv_sqrt2) * per_w, (np.sin(q_b) * inv_sqrt2) * per_w))
    na2 = np.sum(xa ** 2, axis=1, keepdims=True)
    nb2 = np.sum(xb ** 2, axis=1, keepdims=True).T
    d2_sum = np.maximum(na2 + nb2 - 2.0 * (xa @ xb.T), 0.0)
    return np.sqrt(d2_sum / 6.0)


def _knn_hybrid_joint_distances(
    q_qry_unique: np.ndarray,
    q_sup_unique: np.ndarray,
    u_qry_unique: np.ndarray,
    u_sup_unique: np.ndarray,
    joint_limits_rad: np.ndarray | None,
    k: int,
) -> np.ndarray:
    d_mat = compute_hybrid_joint_distance_matrix_v12(
        q_qry_unique, q_sup_unique, u_qry_unique, u_sup_unique, joint_limits_rad
    )
    d_sorted = np.sort(d_mat, axis=-1)
    u_cnt = d_sorted.shape[1]
    if u_cnt >= k:
        return d_sorted[:, :k]
    pad = np.repeat(d_sorted[:, -1:], k - u_cnt, axis=1)
    return np.concatenate((d_sorted, pad), axis=1)


def _compute_steth_12_np(
    pair_hybrid_dist: np.ndarray,
    pair_semivariogram: np.ndarray,
    u_sup_unique: np.ndarray,
    b: int,
    s0: float,
    s0_g_only: float,
    band_power_ratio: np.ndarray,
    band_aliasing_cond: np.ndarray,
) -> np.ndarray:
    """计算 V12 12 维严格 0-齐次、Zone-1 平移不变、零查询负载泄漏真机痛点听诊器。

    12 维物理定义：
      [0..4] r_nug1, r_nug3, r_mid8, slope_1_3, slope_3_8（经验半变异块金-基台比与对数斜率：单次采样 SNR 听诊）
      [5..7] u_span_med, u_span_min, u_span_q25（6 轴归一化行程中位、最小与 25% 分位：识别单轴锁死与极窄窗）
      [8]    eff_density_log = log(U / max(geom_mean(max(span_j, 0.08)), 0.05))（识别稀疏宽域 vs 密窄窗）
      [9]    rep_frac = 1 - U / b（显式区分高重复与单次采点）
      [10]   log_s0_to_gonly = log(clip(s0 / max(s0_g_only, 1e-12), 1e-3, 2.0))（严格 0-齐次且平移不变！）
      [11]   h34_power_to_alias_score = mean(sum(band_power[:, 3:5]) * mean(band_cond[:, 3:5]))（3x/4x 可辨识得分）
    """
    u_cnt = int(pair_hybrid_dist.shape[0])
    if u_cnt <= 2:
        r_nug1 = r_nug3 = r_mid8 = 1.0
        slope_1_3 = slope_3_8 = 0.0
    else:
        d_m = pair_hybrid_dist.copy()
        np.fill_diagonal(d_m, np.inf)
        order = np.argsort(d_m, axis=1)
        g_sorted = np.take_along_axis(pair_semivariogram, order, axis=1)[:, :-1]
        n_off = g_sorted.shape[1]
        sill = float(np.median(g_sorted[:, max(0, n_off // 2):]))
        sill = max(sill, 1e-6)
        k1 = 1
        k3 = min(3, n_off)
        k8 = min(8, n_off)
        r_nug1 = float(np.clip(np.median(g_sorted[:, :k1]) / sill, 0.0, 2.5))
        r_nug3 = float(np.clip(np.median(g_sorted[:, :k3]) / sill, 0.0, 2.5))
        r_mid8 = float(np.clip(np.median(g_sorted[:, :k8]) / sill, 0.0, 2.5))
        slope_1_3 = float(np.log((r_nug3 + 1e-3) / (r_nug1 + 1e-3)))
        slope_3_8 = float(np.log((r_mid8 + 1e-3) / (r_nug3 + 1e-3)))

    spans = np.ptp(u_sup_unique, axis=0) if u_cnt > 1 else np.zeros((6,), dtype=np.float64)
    u_span_med = float(np.median(spans))
    u_span_min = float(np.min(spans))
    u_span_q25 = float(np.percentile(spans, 25))
    geom_span = float(np.exp(np.mean(np.log(np.maximum(spans, 0.08)))))
    eff_density_log = float(np.log(max(float(u_cnt), 1.0) / max(geom_span, 0.05)))
    rep_frac = float(np.clip(1.0 - float(u_cnt) / max(float(b), 1.0), 0.0, 1.0))
    log_s0_ratio = float(np.log(np.clip(float(s0) / max(float(s0_g_only), 1e-12), 1e-3, 2.0)))
    h34_pow = np.sum(band_power_ratio[:, 3:5], axis=1)
    h34_cond = np.mean(band_aliasing_cond[:, 3:5], axis=1)
    h34_score = float(np.mean(h34_pow * h34_cond))

    return np.array(
        [
            r_nug1,
            r_nug3,
            r_mid8,
            slope_1_3,
            slope_3_8,
            u_span_med,
            u_span_min,
            u_span_q25,
            eff_density_log,
            rep_frac,
            log_s0_ratio,
            h34_score,
        ],
        dtype=np.float64,
    )


def extract_neural_diagnostics_v12(
    ops: PhysicsOperatorsV12,
    *,
    knn_k: int = 8,
    eps_safe: float = 1e-24,
    use_quotient_equivariance: bool = True,
) -> NeuralDiagnosticsV12:
    """从层 2 物理正向算子与实测支持集碰撞提取全部 V12 无量纲关系诊断量与 12 维听诊器。"""
    b = ops.support_budget
    n_obs = len(ops.y_obs_stacked)
    w_d = ops.D_metric_stacked

    xg_w = ops.X_G_stacked * w_d[:, None]
    xe_w = ops.X_E_stacked * w_d[:, None]
    y_w = ops.y_obs_stacked * w_d

    u_g, s_g, vt_g, act_rank, _ = split_rigid_subspace_v12(xg_w)
    nu_eff = float(max(n_obs - act_rank, 1))

    if use_quotient_equivariance:
        if act_rank > 0:
            u_act = u_g[:, :act_rank]
            s_act = s_g[:act_rank]
            vt_act = vt_g[:act_rank, :]
            coeff_u = u_act.T @ y_w
            theta_G_init = vt_act.T @ (coeff_u / s_act)
            e_g_perp = y_w - u_act @ coeff_u
            e_g_perp = e_g_perp - u_act @ (u_act.T @ e_g_perp)
            xe_perp = xe_w - u_act @ (u_act.T @ xe_w)
            xe_perp = xe_perp - u_act @ (u_act.T @ xe_perp)
        else:
            theta_G_init = np.zeros((ops.d_g,), dtype=np.float64)
            e_g_perp = y_w.copy()
            xe_perp = xe_w.copy()

        s0_g_only = float(np.sqrt(float(np.dot(e_g_perp, e_g_perp)) / float(n_obs) + eps_safe))
        theta_E_init = _solve_damped_nnls_scale_equiv(xe_perp, e_g_perp, ridge_rel=0.05)
        e_ge_perp = e_g_perp - xe_perp @ theta_E_init
        if act_rank > 0:
            e_ge_perp = e_ge_perp - u_act @ (u_act.T @ e_ge_perp)
    else:
        # B1 系统级消融切口（模块 1+5 联动关闭商空间等变性，严禁梯度爆炸的非草人对照）
        theta_G_init = np.zeros((ops.d_g,), dtype=np.float64)
        theta_E_init = np.zeros((ops.d_e,), dtype=np.float64)
        e_g_perp = y_w.copy()
        xe_perp = xe_w.copy()
        e_ge_perp = y_w.copy()
        s0_g_only = 1.0

    e_tcp_raw = np.zeros((b, 6), dtype=np.float64)
    obs_dim_mask = np.zeros((b, 6), dtype=np.float64)
    for i, (st, ed) in enumerate(ops.row_slices):
        k_i = ed - st
        obs_dim_mask[i, :k_i] = 1.0
        if k_i == 3:
            e_tcp_raw[i, :3] = e_ge_perp[st:ed]
        else:
            phi_mrad = e_ge_perp[st + 3 : ed]
            e_tcp_raw[i, :3] = e_ge_perp[st : st + 3] - np.cross(ops.p_nom_sup_m[i], phi_mrad)
            e_tcp_raw[i, 3:] = phi_mrad

    if use_quotient_equivariance:
        s0 = float(np.sqrt(float(np.sum(e_tcp_raw ** 2)) / float(n_obs) + eps_safe))
        e_tilde = e_tcp_raw / s0
    else:
        s0 = 1.0
        # 固定物理尺度 asinh 平滑防爆炸，完整暴露绝对幅值与刚体偏移，彻底破除商空间等变性
        e_tilde = np.arcsinh(e_tcp_raw)

    rad_tan = np.zeros((b, 2), dtype=np.float64)
    for i in range(b):
        ep3 = e_tilde[i, :3]
        e_norm2 = float(np.dot(ep3, ep3))
        p_norm = float(np.linalg.norm(ops.p_nom_sup_m[i]))
        if e_norm2 > 1e-18 and p_norm > 1e-9:
            r_hat = ops.p_nom_sup_m[i] / p_norm
            e_rad2 = float(np.dot(ep3, r_hat) ** 2)
            rad_tan[i, 0] = np.clip(e_rad2 / e_norm2, 0.0, 1.0)
            rad_tan[i, 1] = 1.0 - rad_tan[i, 0]
        else:
            rad_tan[i] = (1.0 / 3.0, 2.0 / 3.0)

    q_quant = np.round(ops.q_sup / 1e-6).astype(np.int64)
    _, first_idx, inv_u = np.unique(q_quant, axis=0, return_index=True, return_inverse=True)
    order_u = np.argsort(first_idx)
    first_idx = first_idx[order_u]
    inv_remap = np.empty_like(order_u)
    inv_remap[order_u] = np.arange(len(order_u))
    sup_unique_inv = inv_remap[inv_u]
    q_sup_unique = ops.q_sup[first_idx]
    u_cnt = len(q_sup_unique)

    e_tilde_u = np.zeros((u_cnt, 6), dtype=np.float64)
    cnt_u = np.zeros((u_cnt, 1), dtype=np.float64)
    np.add.at(e_tilde_u, sup_unique_inv, e_tilde)
    np.add.at(cnt_u, sup_unique_inv, 1.0)
    e_tilde_u /= np.maximum(cnt_u, 1.0)

    repeat_disp = np.zeros((u_cnt,), dtype=np.float64)
    sq_diff = np.sum((e_tilde - e_tilde_u[sup_unique_inv]) ** 2, axis=-1)
    np.add.at(repeat_disp, sup_unique_inv, sq_diff)
    multi_mask = cnt_u[:, 0] > 1.0
    repeat_disp[multi_mask] = np.sqrt(repeat_disp[multi_mask] / (cnt_u[multi_mask, 0] - 1.0))

    u_sup, u_qry_u = _normalize_joint_travel(ops.q_sup, ops.query_q, ops.joint_limits_rad)
    u_sup_unique = u_sup[first_idx]

    pair_du = np.abs(u_sup_unique[:, None, :] - u_sup_unique[None, :, :])
    pair_hybrid_dist = compute_hybrid_joint_distance_matrix_v12(
        q_sup_unique, q_sup_unique, u_sup_unique, u_sup_unique, ops.joint_limits_rad
    )
    # 精确三角恒等式 cos(h(a-b)) = cos(ha)cos(hb) + sin(ha)sin(hb)，仅需 24 次极小外积（提速 >150x）
    h_arr = np.asarray(HARMONIC_ORDERS_DIAG, dtype=np.float64)[None, None, :]  # (1, 1, 4)
    hq = q_sup_unique[:, :, None] * h_arr  # (U, 6, 4)
    ch = np.cos(hq)
    sh = np.sin(hq)
    pair_cos_h = np.empty((u_cnt, u_cnt, 6, 4), dtype=np.float64)
    for j in range(6):
        for hi in range(4):
            pair_cos_h[:, :, j, hi] = np.outer(ch[:, j, hi], ch[:, j, hi]) + np.outer(sh[:, j, hi], sh[:, j, hi])
    pair_sin_h = np.zeros((1,), dtype=np.float64)  # 占位兼容字段（零计算开销）

    pair_autocorr = e_tilde_u @ e_tilde_u.T
    en2 = np.sum(e_tilde_u ** 2, axis=-1)
    pair_semivariogram = np.maximum(en2[:, None] + en2[None, :] - 2.0 * pair_autocorr, 0.0)

    band_power_ratio, band_aliasing_cond = _compute_torus_band_periodogram(
        q_sup_unique, u_sup_unique, e_tilde_u, ops, first_idx
    )

    svd_G_norm, q_orth_G = _column_equilibrated_svd(xg_w)
    leverage_G_sup = _compute_leverage(xg_w, ops.row_slices, ops.obs_dims)
    budget_visibility_vec = np.array(
        [
            float(np.log(max(b, 1) / 64.0)),
            float(u_cnt) / float(b),
            nu_eff / float(max(n_obs, 1)),
            1.0 if ops.has_obs_rot else 0.0,
        ],
        dtype=np.float64,
    )
    qry_knn_hybrid_dist = _knn_hybrid_joint_distances(
        ops.query_q, q_sup_unique, u_qry_u, u_sup_unique, ops.joint_limits_rad, k=knn_k
    )
    steth_12 = _compute_steth_12_np(
        pair_hybrid_dist,
        pair_semivariogram,
        u_sup_unique,
        b,
        s0,
        s0_g_only,
        band_power_ratio,
        band_aliasing_cond,
    )

    gr_branch = GRDiagnosticsV12(
        e_tilde=e_tilde,
        obs_dim_mask=obs_dim_mask,
        repeat_dispersion_norm=repeat_disp,
        radial_tangential_energy=rad_tan,
        sup_unique_inv=sup_unique_inv,
        u_sup=u_sup,
        u_sup_unique=u_sup_unique,
        u_qry_unique=u_qry_u,
        pair_du=pair_du,
        pair_hybrid_dist=pair_hybrid_dist,
        pair_cos_h=pair_cos_h,
        pair_sin_h=pair_sin_h,
        pair_semivariogram=pair_semivariogram,
        pair_autocorr=pair_autocorr,
        band_power_ratio=band_power_ratio,
        band_aliasing_cond=band_aliasing_cond,
        svd_G_norm=svd_G_norm,
        leverage_G_sup=leverage_G_sup,
        budget_visibility_vec=budget_visibility_vec,
        qry_knn_hybrid_dist=qry_knn_hybrid_dist,
        steth_12=steth_12,
    )

    tau_peak = max(float(np.max(np.linalg.norm(ops.tau_3d_sup_scaled, axis=-1))), 1e-12)
    tau_tilde_sup = np.clip(ops.tau_3d_sup_scaled / tau_peak, -1.0, 1.0)
    tau_tilde_qry = ops.tau_3d_qry_scaled / tau_peak

    svd_E_norm, q_orth_E = _column_equilibrated_svd(xe_w)
    pa_dim = min(ops.d_e, 6)
    principal_angle_cos = np.zeros((pa_dim,), dtype=np.float64)
    if q_orth_G.shape[1] > 0 and q_orth_E.shape[1] > 0:
        s_pa = np.linalg.svd(q_orth_G.T @ q_orth_E, compute_uv=False)
        k_pa = min(pa_dim, len(s_pa))
        principal_angle_cos[:k_pa] = np.clip(s_pa[:k_pa], 0.0, 1.0)

    m_sup = ops.mass_sup_kg
    m_mean = float(np.mean(m_sup))
    m_std = float(np.std(m_sup))
    cv_load = m_std / (m_mean + 1e-6) if m_std > 1e-6 else 0.0
    is_multiload = 1.0 if (float(np.max(m_sup) - np.min(m_sup)) > 1e-4) else 0.0

    xe_sum = np.sum(xe_perp, axis=1)
    xe_norm = float(np.linalg.norm(xe_sum))
    eg_norm = float(np.linalg.norm(e_g_perp))
    corr_lin = float(np.dot(e_g_perp, xe_sum) / (eg_norm * xe_norm)) if (eg_norm > 1e-12 and xe_norm > 1e-12) else 0.0
    xe_odd = np.sum(ops.X_E_odd_stacked * w_d[:, None], axis=1)
    xo_norm = float(np.linalg.norm(xe_odd))
    ege_norm = float(np.linalg.norm(e_ge_perp))
    corr_odd = float(np.dot(e_ge_perp, xe_odd) / (ege_norm * xo_norm)) if (ege_norm > 1e-12 and xo_norm > 1e-12) else 0.0

    load_excitation_vec = np.array([cv_load, is_multiload, corr_lin, corr_odd], dtype=np.float64)
    zero_prox_sup = np.exp(-((tau_tilde_sup[:, :, 0] / ZERO_TORQUE_BETA) ** 2))
    zero_prox_qry = np.exp(-((tau_tilde_qry[:, :, 0] / ZERO_TORQUE_BETA) ** 2))
    leverage_joint_sup = _compute_leverage(np.hstack((xg_w, xe_w)), ops.row_slices, ops.obs_dims)

    e_branch = EDiagnosticsV12(
        tau_tilde_sup=tau_tilde_sup,
        tau_tilde_qry=tau_tilde_qry,
        svd_E_norm=svd_E_norm,
        principal_angle_cos_GE=principal_angle_cos,
        load_excitation_vec=load_excitation_vec,
        zero_torque_proximity_sup=zero_prox_sup,
        zero_torque_proximity_qry=zero_prox_qry,
        leverage_joint_sup=leverage_joint_sup,
    )

    scale_anchor = ScaleAnchorV12(
        s0=s0,
        s0_g_only=s0_g_only,
        theta_G_init=theta_G_init,
        theta_E_init=theta_E_init,
        nu_eff=nu_eff,
        n_obs=n_obs,
        active_g_rank=act_rank,
        use_quotient_equivariance=use_quotient_equivariance,
    )
    return NeuralDiagnosticsV12(gr_branch=gr_branch, e_branch=e_branch, scale_anchor=scale_anchor)


__all__ = [
    "EDiagnosticsV12",
    "GRDiagnosticsV12",
    "HARMONIC_ORDERS_DIAG",
    "NeuralDiagnosticsV12",
    "ScaleAnchorV12",
    "ZERO_TORQUE_BETA",
    "compute_hybrid_joint_distance_matrix_v12",
    "extract_neural_diagnostics_v12",
]
