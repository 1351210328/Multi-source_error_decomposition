"""V10 层 3 可学习神经网络无量纲关系诊断量提取器（物理信息隔离墙核心实现）。

严格落实 `V10/docs/03_模型输入输出与物理信息隔离设计规范.md` 第四章：
1. 将层 2 解析物理算子与支持集实测观测执行位置-尺度无信息（零虚拟锚点）误差对照碰撞，生成四大类严格无量纲的关系诊断量：
   - 类别一：剥离刚体平移并经在线尺度 s_0 归一化的残差形态特征（去绝对尺度、去外参平移）；
   - 类别二：构型相对几何、经验半变异/自相关与关节环面经验频带功率谱（严格与外部负载隔离）；
   - 类别三：物理标尺几何可辨识度诊断量（奇异值衰减谱、G-E 主夹角、单点杠杆、预算/实测可见性与查询稀疏度）；
   - 类别四：支持集内部归一化无量纲力矩与变载激励指标（严格隔离于独立子包 `EDiagnosticsV10`，禁入 G/R 支路）。
2. 结构性因果与尺度隔离：
   - `GRDiagnosticsV10` 不含任何外部负载、绝对尺寸、绝对力矩或绝对误差尺度；
   - `EDiagnosticsV10` 仅含支持集内归一化相对力矩与无量纲变载指标，不含绝对 kg/N·m 或静态机型特征；
   - `ScaleAnchorV10` 承载在线尺度 s_0 与基准刚体投影参数，**严禁喂入可学习神经网络**，仅用于层 5 物理合成。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import nnls

V10_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = V10_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from V10.src.io.physics_engine import (  # noqa: E402
    PhysicsOperatorsV10,
    split_rigid_subspace_v10,
)

# 关节环面经验频谱谐波阶数与过零齿隙接近度无量纲宽度
HARMONIC_ORDERS_DIAG: tuple[int, ...] = (1, 2, 3, 4)
ZERO_TORQUE_BETA: float = 0.05


@dataclass(frozen=True)
class GRDiagnosticsV10:
    """仅允许流入 G / R 神经分析支路的无量纲诊断包（严格与外部负载、绝对尺度与静态机型信息隔离）。"""

    # 类别一：剥离良态刚体与支持集弹性 E 后的 TCP 中心无量纲残差形态（6D 与 3D 前 3 维语义完全统一）
    e_tilde: np.ndarray                  # (b, 6) TCP 中心归一化剥离残差 [dp_tcp_mm, phi_mrad]/s0（3D 后 3 维填 0）
    obs_dim_mask: np.ndarray             # (b, 6) 观测通道有效掩码（6D 全 1，3D 前 3 为 1 后 3 为 0）
    repeat_dispersion_norm: np.ndarray   # (U,) 剥离支持集弹性后唯一构型上的归一化重复性散度
    radial_tangential_energy: np.ndarray # (b, 2) 位置残差在径向/切向正交子空间上的无量纲能量占比

    # 类别二：构型相对几何与残差空间相关性 / 混合关节空间经验频带功率谱
    sup_unique_inv: np.ndarray           # (b,) int，支持集每行到唯一构型 [0..U-1] 的索引
    u_sup: np.ndarray                    # (b, 6) 归一化相对关节行程 in [0, 1]^6
    u_sup_unique: np.ndarray             # (U, 6) 支持集唯一构型相对行程
    u_qry_unique: np.ndarray             # (M_cfg, 6) 查询集唯一构型相对行程
    pair_du: np.ndarray                  # (U, U, 6) 唯一构型对绝对相对行程差
    pair_hybrid_dist: np.ndarray         # (U, U) 支持集唯一构型对混合拓扑关节距离 in [0, 1]（限位区间用 |du|，整周用圆周弦距）
    pair_cos_h: np.ndarray               # (U, U, 6, 4) cos(h * (q_i - q_j)), h=1..4（仅用于减速器机械圆周谐波分析）
    pair_sin_h: np.ndarray               # (U, U, 6, 4) sin(h * (q_i - q_j)), h=1..4（仅用于减速器机械圆周谐波分析）
    pair_semivariogram: np.ndarray       # (U, U) 剥离残差经验半变异 gamma_ij
    pair_autocorr: np.ndarray            # (U, U) 剥离残差经验内积自相关 rho_ij
    band_power_ratio: np.ndarray         # (6, 5) 各关节 [Legendre正交多项式平滑带, 1x, 2x, 3x, 4x 圆周谐波] 相对能量占比
    band_aliasing_cond: np.ndarray       # (6, 5) 各频带支持集采样条件良态度 in (0, 1]

    # 类别三：支持集刚体可辨识度、杠杆、预算/实测可见性与查询稀疏度（零负载依赖）
    svd_G_norm: np.ndarray               # (42,) 刚体标尺归一化奇异值衰减谱
    leverage_G_sup: np.ndarray           # (b,) 基于刚体标尺的单点统计杠杆值 in [0, 1]
    budget_visibility_vec: np.ndarray    # (5,) [log(b/64), U/b, nu_eff/N_obs, I_has_rot, I_has_obs_q]
    qry_knn_hybrid_dist: np.ndarray      # (M_cfg, K_nn) 查询构型到支持唯一构型的 k-NN 混合拓扑关节距离 in [0, 1]
    dq_enc_norm: np.ndarray | None       # (b, 6) 可选无量纲实测关节角残差（已去均值消零偏并预剥离支持集主轴弹性）


@dataclass(frozen=True)
class EDiagnosticsV10:
    """仅允许流入弹性 E 与异方差神经分析支路的无量纲诊断包（不含绝对 kg / N·m 或静态机型信息）。"""

    tau_tilde_sup: np.ndarray            # (b, 6, 3) 支持集内归一化无量纲三维静力矩 in [-1, 1]
    tau_tilde_qry: np.ndarray            # (M_cond, 6, 3) 查询集按支持集峰值归一化的无量纲三维静力矩
    svd_E_norm: np.ndarray               # (d_E,) 柔顺标尺归一化奇异值衰减谱
    principal_angle_cos_GE: np.ndarray   # (min(d_E, 6),) G-E 子空间主夹角余弦
    load_excitation_vec: np.ndarray      # (4,) [相对载荷离散度, I_multiload, 残差-力矩线性相关, 残差-力矩奇对称相关]
    zero_torque_proximity_sup: np.ndarray  # (b, 6) 力矩过零齿隙接近度 exp(-tau_tilde^2 / beta^2)
    zero_torque_proximity_qry: np.ndarray  # (M_cond, 6) 查询集力矩过零齿隙接近度
    leverage_joint_sup: np.ndarray       # (b,) 联合 [G, E] 物理标尺的单点统计杠杆值 in [0, 1]


@dataclass(frozen=True)
class ScaleAnchorV10:
    """在线经验尺度锚定包（严禁喂入任何可学习神经网络，仅用于层 5 物理合成与量纲恢复）。"""

    s0: float                            # 剥离良态刚体与支持集弹性后的 TCP 中心残差 RMS 标尺（反映 R + 噪声尺度）
    s0_g_only: float                     # 仅剥离良态刚体后的残差 RMS 标尺（包含支持集弹性 E + R + 噪声）
    theta_G_init: np.ndarray             # (42,) 良态刚体子空间无信息基准投影参数
    theta_E_init: np.ndarray             # (d_E,) 支持集非负阻尼弹性预剥离参数（严禁喂入神经网络）
    nu_eff: float                        # 有效剥离残差自由度
    n_obs: int                           # 支持集总观测标量维数
    active_g_rank: int                   # 良态主刚体子空间有效秩（Zone 1）


@dataclass(frozen=True)
class NeuralDiagnosticsV10:
    """层 3 完整隔离输出容器：将 G/R 诊断、E 诊断与非神经尺度锚点物理分包。"""

    gr_branch: GRDiagnosticsV10
    e_branch: EDiagnosticsV10
    scale_anchor: ScaleAnchorV10


def _normalize_joint_travel(
    q_sup: np.ndarray,
    q_qry: np.ndarray,
    limits: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """将关节角归一化至相对行程 [0, 1]^6（若限位缺失则回退至 [-pi, pi]）。"""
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
    """对物理标尺矩阵做列均衡归一化后计算归一化奇异值谱与正交列空间基底。"""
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
    """在列均衡无量纲空间中计算每条支持记录的统计杠杆值 h_ii in [0, 1]。"""
    norms = np.linalg.norm(mat_weighted, axis=0)
    valid = norms > 1e-12
    b = len(row_slices)
    if not bool(valid.any()):
        return np.zeros((b,), dtype=np.float64)
    x = mat_weighted[:, valid] / norms[valid][None, :]
    gram = x.T @ x
    tr_scale = max(float(np.trace(gram)) / max(gram.shape[0], 1), 1e-12)
    gram_reg = gram + (ridge_rel * tr_scale) * np.eye(gram.shape[0], dtype=np.float64)
    sol = np.linalg.solve(gram_reg, x.T)  # (d_eff, N_obs)
    diag_h = np.sum(x * sol.T, axis=-1)   # (N_obs,)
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
    """在支持集上求解严格 1-齐次尺度等变的非负阻尼最小二乘（d_E 维，精确 KKT 解）。"""
    d_cols = a_mat.shape[1]
    b_scale = float(np.linalg.norm(b_vec))
    gram = a_mat.T @ a_mat
    tr_scale = float(np.trace(gram)) / max(d_cols, 1)
    if b_scale <= 1e-15 or tr_scale <= 1e-15:
        return np.zeros((d_cols,), dtype=np.float64)
    # 先将右端向量归一化至单位范数再调用精确 NNLS，确保对任意 alpha > 0 执行完全相同的有效集枢轴（1e-15 级等变）
    sqrt_lam = float(np.sqrt(ridge_rel * tr_scale))
    a_aug = np.vstack((a_mat, sqrt_lam * np.eye(d_cols, dtype=np.float64)))
    b_aug_unit = np.concatenate((b_vec / b_scale, np.zeros((d_cols,), dtype=np.float64)))
    theta_unit, _ = nnls(a_aug, b_aug_unit)
    return (theta_unit * b_scale).astype(np.float64)


def _compute_torus_band_periodogram(
    q_unique: np.ndarray,
    u_unique: np.ndarray,
    e_tilde_unique: np.ndarray,
    ops: PhysicsOperatorsV10,
    unique_first_idx: np.ndarray,
    dq_enc_unique: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """在混合拓扑关节空间上计算 5 频带相对功率与采样良态度。

    - `full` 双编码器视图（提供纯净关节域 `dq_enc_unique`）：直接基于已去零偏且预剥离主轴弹性的关节域残差计算，
      零跨轴雅可比泄漏；
    - `missing_obs_q` / `missing_obs_q_rot` 视图：将 TCP 中心无量纲唯一构型残差经伴随阻尼伪逆映射为关节空间代理。
    """
    u_cnt = len(q_unique)
    if dq_enc_unique is not None:
        dq_proxy = np.asarray(dq_enc_unique, dtype=np.float64)
    else:
        # 通过各唯一构型在 TCP 中心坐标系下的伴随算子执行无量纲阻尼最小二乘投影得到关节空间残差代理
        dq_proxy = np.zeros((u_cnt, 6), dtype=np.float64)
        for ui, src_i in enumerate(unique_first_idx):
            k_i = int(ops.obs_dims[src_i])
            a_i = ops.A_adj_sup[src_i]  # (6, 6) 左坐标卡 [mm/rad, rad/rad]
            if k_i == 3:
                M_i = ops.H_obs_blocks[src_i] @ a_i  # (3, 6) [mm/rad]
            else:
                # 将左坐标卡伴随前 3 行转换为 TCP 中心 3D 位置雅可比（mm/rad），后 3 行乘 1000 转为 mrad/rad
                p_i = ops.p_nom_sup_m[src_i]
                j_pos = a_i[:3, :] - 1000.0 * np.cross(p_i[:, None], a_i[3:, :], axis=0)
                j_rot_mrad = 1000.0 * a_i[3:, :]
                M_i = np.vstack((j_pos, j_rot_mrad))  # (6, 6) [mm/rad, mrad/rad]
            m_scale = max(float(np.linalg.norm(M_i, ord="fro")), 1e-12)
            M_n = M_i / m_scale
            gram = M_n.T @ M_n + 1e-2 * np.eye(6, dtype=np.float64)
            dq_proxy[ui] = np.linalg.solve(gram, M_n.T @ e_tilde_unique[ui, :k_i])

    # 为每个关节构造混合拓扑 5 频带：[非周期行程 Legendre 正交多项式(P1, P2, P3), 1x~4x 机械圆周 2*pi 谐波]
    band_power = np.zeros((6, 5), dtype=np.float64)
    band_cond = np.zeros((6, 5), dtype=np.float64)
    for j in range(6):
        sig = dq_proxy[:, j]
        sig_center = sig - float(np.mean(sig))
        tot_energy = float(np.dot(sig_center, sig_center))
        z_j = 2.0 * u_unique[:, j] - 1.0  # 映射至 [-1, 1] 构造正交 Legendre 多项式，避免有限位端点周期伪影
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
            # 居中正交化基底并评估采样良态度（最小/最大奇异值之比）
            Bc = B - np.mean(B, axis=0, keepdims=True)
            col_n = np.linalg.norm(Bc, axis=0)
            act = col_n > 1e-10
            if not bool(act.any()):
                band_cond[j, bi] = 0.0
                raw_p[bi] = 0.0
                continue
            Bn = Bc[:, act] / col_n[act][None, :]
            ub, sb, _ = np.linalg.svd(Bn, full_matrices=False)
            band_cond[j, bi] = float(np.clip(sb[-1] / max(float(sb[0]), 1e-12), 0.0, 1.0))
            keep = sb > (1e-6 * max(float(sb[0]), 1e-12))
            if tot_energy > 1e-24 and bool(keep.any()):
                proj = ub[:, keep].T @ sig_center
                raw_p[bi] = float(np.dot(proj, proj)) / tot_energy
        p_sum = float(np.sum(raw_p))
        if p_sum > 1e-12:
            band_power[j] = raw_p / p_sum
        else:
            band_power[j] = 0.2
    return band_power, band_cond


def compute_hybrid_joint_distance_matrix_v10(
    q_a: np.ndarray,
    q_b: np.ndarray,
    u_a: np.ndarray,
    u_b: np.ndarray,
    joint_limits_rad: np.ndarray | None,
) -> np.ndarray:
    """在混合拓扑关节空间上计算两组构型之间的无量纲距离矩阵 in [0, 1]。

    严格区分机械谐波周期性与关节构型空间拓扑周期性：
    - 有限位关节（行程 span < 2*pi - 1e-3）：使用归一化行程上的区间距离 |u_a - u_b| in [0, 1]，
      彻底避免将机械硬限位两端（如 -2.8 rad 与 +2.8 rad）误判为近邻；
    - 整周连续旋转关节（行程 span >= 2*pi - 1e-3，或限位缺失回退）：使用圆周弦距离
      sqrt(0.5 * (1 - cos(q_a - q_b))) in [0, 1]；
    - 最终对 6 根轴的归一化距离平方求均值后开方，统一供 k-NN 构图、注意力几何与查询稀疏度复用。
    """
    q_a = np.asarray(q_a, dtype=np.float64)
    q_b = np.asarray(q_b, dtype=np.float64)
    u_a = np.asarray(u_a, dtype=np.float64)
    u_b = np.asarray(u_b, dtype=np.float64)

    if joint_limits_rad is not None and joint_limits_rad.shape == (6, 2) and np.isfinite(joint_limits_rad).all():
        spans = joint_limits_rad[:, 1] - joint_limits_rad[:, 0]
        is_periodic = spans >= (2.0 * np.pi - 1e-3)
    else:
        is_periodic = np.ones((6,), dtype=bool)

    du2 = (u_a[:, None, :] - u_b[None, :, :]) ** 2
    dq = q_a[:, None, :] - q_b[None, :, :]
    circ2 = np.maximum(0.5 * (1.0 - np.cos(dq)), 0.0)
    per_joint_d2 = np.where(is_periodic[None, None, :], circ2, du2)
    return np.sqrt(np.maximum(np.mean(per_joint_d2, axis=-1), 0.0))


def _knn_hybrid_joint_distances(
    q_qry_unique: np.ndarray,
    q_sup_unique: np.ndarray,
    u_qry_unique: np.ndarray,
    u_sup_unique: np.ndarray,
    joint_limits_rad: np.ndarray | None,
    k: int,
) -> np.ndarray:
    """在混合拓扑关节空间上计算每个查询唯一构型到支持唯一构型的最近 k 个无量纲距离。"""
    d_mat = compute_hybrid_joint_distance_matrix_v10(
        q_qry_unique, q_sup_unique, u_qry_unique, u_sup_unique, joint_limits_rad
    )  # (M_cfg, U)
    d_sorted = np.sort(d_mat, axis=-1)
    u_cnt = d_sorted.shape[1]
    if u_cnt >= k:
        return d_sorted[:, :k]
    pad = np.repeat(d_sorted[:, -1:], k - u_cnt, axis=1)
    return np.concatenate((d_sorted, pad), axis=1)


def extract_neural_diagnostics_v10(
    ops: PhysicsOperatorsV10,
    *,
    knn_k: int = 8,
    eps_safe: float = 1e-24,
) -> NeuralDiagnosticsV10:
    """从层 2 物理正向算子与实测支持集碰撞提取全部四大类无量纲关系诊断量。

    严格数学保证：
    1. 尺度不变性：y_obs -> alpha * y_obs (alpha > 0) 时，GRDiagnosticsV10 与 EDiagnosticsV10 严格不变，
       ScaleAnchorV10.s0 / s0_g_only / theta_G_init / theta_E_init 精确缩放 alpha 倍；
    2. 刚体平移不变性：对良态主刚体子空间（Zone 1）内的偏移 y_obs -> y_obs + H_S Phi_G delta_theta_G，
       GRDiagnosticsV10、EDiagnosticsV10 与 ScaleAnchorV10.s0 / theta_E_init 严格不变，theta_G_init 精确平移 delta_theta_G；
    3. 查询端因果负载隔离性：仅在支持集内部使用 (q_S, w_S) 预剥离支持集弹性 E 防止重载机上 E 淹没 R/噪声诊断，
       GRDiagnosticsV10 严禁读取任何查询集负载 w*，且不含任何原始质量/力矩字段。
    """
    b = ops.support_budget
    n_obs = len(ops.y_obs_stacked)
    w_d = ops.D_metric_stacked

    # ------------------------------------------------------------------
    # 步骤 1：在均衡度量 [mm, mrad] 下切分良态主刚体子空间（Zone 1）并执行正交投影 + 支持集非负弹性预剥离
    # ------------------------------------------------------------------
    xg_w = ops.X_G_stacked * w_d[:, None]     # (N_obs, 42)
    xe_w = ops.X_E_stacked * w_d[:, None]     # (N_obs, d_E)
    y_w = ops.y_obs_stacked * w_d             # (N_obs,)

    u_g, s_g, vt_g, act_rank, _ = split_rigid_subspace_v10(xg_w)

    if act_rank > 0:
        u_act = u_g[:, :act_rank]
        s_act = s_g[:act_rank]
        vt_act = vt_g[:act_rank, :]
        coeff_u = u_act.T @ y_w
        theta_G_init = vt_act.T @ (coeff_u / s_act)
        # 两步重正交误差对照投影，消除浮点舍入误差，确保良态刚体偏移剥离精度 < 1e-13
        e_g_perp = y_w - u_act @ coeff_u
        e_g_perp = e_g_perp - u_act @ (u_act.T @ e_g_perp)
        xe_perp = xe_w - u_act @ (u_act.T @ xe_w)
        xe_perp = xe_perp - u_act @ (u_act.T @ xe_perp)
    else:
        theta_G_init = np.zeros((ops.d_g,), dtype=np.float64)
        e_g_perp = y_w.copy()
        xe_perp = xe_w.copy()

    nu_eff = float(max(n_obs - act_rank, 1))
    s0_g_only = float(np.sqrt(float(np.dot(e_g_perp, e_g_perp)) / float(n_obs) + eps_safe))

    # 在支持集刚体误差对照空间内执行严格尺度等变的非负阻尼弹性预剥离（避免重载机上 E 淹没 R 与噪声诊断）
    theta_E_init = _solve_damped_nnls_scale_equiv(xe_perp, e_g_perp, ridge_rel=0.05)
    e_ge_perp = e_g_perp - xe_perp @ theta_E_init
    if act_rank > 0:
        e_ge_perp = e_ge_perp - u_act @ (u_act.T @ e_ge_perp)

    # 将 6D 左坐标卡剥离残差统一转换至 TCP 中心坐标系 [dp_tcp_mm, phi_mrad]，与 3D 观测前 3 维语义完全一致
    e_tcp_raw = np.zeros((b, 6), dtype=np.float64)
    obs_dim_mask = np.zeros((b, 6), dtype=np.float64)
    for i, (st, ed) in enumerate(ops.row_slices):
        k_i = ed - st
        obs_dim_mask[i, :k_i] = 1.0
        if k_i == 3:
            e_tcp_raw[i, :3] = e_ge_perp[st:ed]
        else:
            # e_ge_perp[st+3:ed] 已乘 1000 (mrad)，p_nom 为 m，故 p_nom x phi_mrad 恰好同为 mm 尺度
            phi_mrad = e_ge_perp[st + 3 : ed]
            e_tcp_raw[i, :3] = e_ge_perp[st : st + 3] - np.cross(ops.p_nom_sup_m[i], phi_mrad)
            e_tcp_raw[i, 3:] = phi_mrad

    s0 = float(np.sqrt(float(np.sum(e_tcp_raw ** 2)) / float(n_obs) + eps_safe))
    e_tilde = e_tcp_raw / s0

    # 计算 TCP 3D 位置无量纲残差在基座径向/切向正交子空间上的能量占比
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

    # ------------------------------------------------------------------
    # 步骤 2：支持集唯一构型聚类、跨行散度、构型相对几何与经验半变异/频谱
    # ------------------------------------------------------------------
    q_quant = np.round(ops.q_sup / 1e-6).astype(np.int64)
    _, first_idx, inv_u = np.unique(q_quant, axis=0, return_index=True, return_inverse=True)
    # 按原始出现顺序稳定排列唯一构型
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

    pair_du = np.abs(u_sup_unique[:, None, :] - u_sup_unique[None, :, :])  # (U, U, 6)
    pair_hybrid_dist = compute_hybrid_joint_distance_matrix_v10(
        q_sup_unique, q_sup_unique, u_sup_unique, u_sup_unique, ops.joint_limits_rad
    )  # (U, U)
    dq_pair = q_sup_unique[:, None, :] - q_sup_unique[None, :, :]          # (U, U, 6)
    h_arr = np.asarray(HARMONIC_ORDERS_DIAG, dtype=np.float64)[None, None, None, :]
    pair_cos_h = np.cos(dq_pair[..., None] * h_arr)
    pair_sin_h = np.sin(dq_pair[..., None] * h_arr)

    diff_e = e_tilde_u[:, None, :] - e_tilde_u[None, :, :]
    pair_semivariogram = np.sum(diff_e ** 2, axis=-1)
    pair_autocorr = e_tilde_u @ e_tilde_u.T

    dq_enc_norm: np.ndarray | None = None
    dq_enc_u: np.ndarray | None = None
    if ops.dq_enc_sup is not None:
        # 先沿支持集样本维去均值以消除常数关节零偏 Delta q_0，再逐轴预剥离非负主轴弹性扭转，
        # 避免重载机上弹性扭转淹没关节非刚体残差与重复性抖动，同时严格保持约束 1 与约束 2 不变性。
        dq_centered = ops.dq_enc_sup - np.mean(ops.dq_enc_sup, axis=0, keepdims=True)
        tau_drv_c = ops.tau_3d_sup_scaled[:, :, 0] - np.mean(ops.tau_3d_sup_scaled[:, :, 0], axis=0, keepdims=True)
        dq_peeled = dq_centered.copy()
        for j in range(6):
            denom_j = float(np.dot(tau_drv_c[:, j], tau_drv_c[:, j]))
            if denom_j > 1e-15:
                c_j = max(0.0, float(np.dot(tau_drv_c[:, j], dq_centered[:, j])) / (1.05 * denom_j))
                dq_peeled[:, j] = dq_centered[:, j] - c_j * tau_drv_c[:, j]
        enc_rms = float(np.sqrt(np.mean(dq_peeled ** 2) + eps_safe))
        dq_enc_norm = dq_peeled / enc_rms
        dq_enc_u = np.zeros((u_cnt, 6), dtype=np.float64)
        np.add.at(dq_enc_u, sup_unique_inv, dq_enc_norm)
        dq_enc_u /= np.maximum(cnt_u, 1.0)

    band_power_ratio, band_aliasing_cond = _compute_torus_band_periodogram(
        q_sup_unique, u_sup_unique, e_tilde_u, ops, first_idx, dq_enc_unique=dq_enc_u
    )

    # ------------------------------------------------------------------
    # 步骤 3：物理标尺几何可辨识度诊断量（GR 专属部分零负载依赖）
    # ------------------------------------------------------------------
    svd_G_norm, q_orth_G = _column_equilibrated_svd(xg_w)
    leverage_G_sup = _compute_leverage(xg_w, ops.row_slices, ops.obs_dims)
    budget_visibility_vec = np.array(
        [
            float(np.log(max(b, 1) / 64.0)),
            float(u_cnt) / float(b),
            nu_eff / float(max(n_obs, 1)),
            1.0 if ops.has_obs_rot else 0.0,
            1.0 if ops.has_obs_q else 0.0,
        ],
        dtype=np.float64,
    )
    qry_knn_hybrid_dist = _knn_hybrid_joint_distances(
        ops.query_q, q_sup_unique, u_qry_u, u_sup_unique, ops.joint_limits_rad, k=knn_k
    )

    gr_branch = GRDiagnosticsV10(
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
        dq_enc_norm=dq_enc_norm,
    )

    # ------------------------------------------------------------------
    # 步骤 4：类别四 — 弹性 E 与异方差专属无量纲诊断包（与 G/R 物理隔离）
    # ------------------------------------------------------------------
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

    # 变载激励特征（仅用相对离散度与归一化相关性，严禁暴露绝对 kg）
    m_sup = ops.mass_sup_kg
    m_mean = float(np.mean(m_sup))
    m_std = float(np.std(m_sup))
    cv_load = m_std / (m_mean + 1e-6) if m_std > 1e-6 else 0.0
    is_multiload = 1.0 if (float(np.max(m_sup) - np.min(m_sup)) > 1e-4) else 0.0

    # 残差与静力柔顺基的一阶及奇对称归一化相关性（严格尺度不变 & 良态刚体平移不变）：
    # - corr_lin 在剥离线性弹性之前的 e_g_perp 上计算，反映线性弹性信号强度；
    # - corr_odd 在剥离线性弹性之后的 e_ge_perp 上计算，精准捕捉未解释的非线性奇对称空程信号。
    xe_sum = np.sum(xe_perp, axis=1)
    xe_norm = float(np.linalg.norm(xe_sum))
    eg_norm = float(np.linalg.norm(e_g_perp))
    corr_lin = float(np.dot(e_g_perp, xe_sum) / (eg_norm * xe_norm)) if (eg_norm > 1e-12 and xe_norm > 1e-12) else 0.0
    # 奇对称空程代理：直接复用层 2 共享奇对称空程物理基 X_E_odd_stacked
    xe_odd = np.sum(ops.X_E_odd_stacked * w_d[:, None], axis=1)
    xo_norm = float(np.linalg.norm(xe_odd))
    ege_norm = float(np.linalg.norm(e_ge_perp))
    corr_odd = float(np.dot(e_ge_perp, xe_odd) / (ege_norm * xo_norm)) if (ege_norm > 1e-12 and xo_norm > 1e-12) else 0.0

    load_excitation_vec = np.array([cv_load, is_multiload, corr_lin, corr_odd], dtype=np.float64)
    zero_prox_sup = np.exp(-((tau_tilde_sup[:, :, 0] / ZERO_TORQUE_BETA) ** 2))
    zero_prox_qry = np.exp(-((tau_tilde_qry[:, :, 0] / ZERO_TORQUE_BETA) ** 2))
    leverage_joint_sup = _compute_leverage(np.hstack((xg_w, xe_w)), ops.row_slices, ops.obs_dims)

    e_branch = EDiagnosticsV10(
        tau_tilde_sup=tau_tilde_sup,
        tau_tilde_qry=tau_tilde_qry,
        svd_E_norm=svd_E_norm,
        principal_angle_cos_GE=principal_angle_cos,
        load_excitation_vec=load_excitation_vec,
        zero_torque_proximity_sup=zero_prox_sup,
        zero_torque_proximity_qry=zero_prox_qry,
        leverage_joint_sup=leverage_joint_sup,
    )

    scale_anchor = ScaleAnchorV10(
        s0=s0,
        s0_g_only=s0_g_only,
        theta_G_init=theta_G_init,
        theta_E_init=theta_E_init,
        nu_eff=nu_eff,
        n_obs=n_obs,
        active_g_rank=act_rank,
    )
    return NeuralDiagnosticsV10(gr_branch=gr_branch, e_branch=e_branch, scale_anchor=scale_anchor)


__all__ = [
    "EDiagnosticsV10",
    "GRDiagnosticsV10",
    "HARMONIC_ORDERS_DIAG",
    "NeuralDiagnosticsV10",
    "ScaleAnchorV10",
    "ZERO_TORQUE_BETA",
    "compute_hybrid_joint_distance_matrix_v10",
    "extract_neural_diagnostics_v10",
]
