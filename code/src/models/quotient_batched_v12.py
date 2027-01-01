"""V12 批维零参数 Pitman 位置-尺度商空间等变底座与零误差掩码填充引擎。

核心设计（严格零旧版依赖、零双编码器冗余、原生批维 `(B, ...)` 向量化）：
1. 彻底移除 `full` 双编码器关节域分支，仅保留工业跟踪仪双真机视图 `pose6d` 与 `pos3d`；
2. 原生支持系统级消融 `B1`（`use_quotient_equivariance=False` 联动关闭入口白化与出口还原）；
3. `collate_episodes_v12` 将同视图一批 `B` 个 `PreparedEpisodeV12` 打包为 `BatchedPreparedEpisodeV12`，
   对变长的 `b / U / M_ind / r_valid / M_cfg / M_cond` 实施**严格零贡献掩码填充**（填充槽位观测权重 `w_obs=0`、
   无效节点与无效列对角单位阵隔离，数学上与串行单样本求解严格恒等！）；
4. 提供批维 TCP 坐标变换、批维伴随算子、批维层 5 量纲恢复 `restore_from_quotient_batched_v12` 及黑盒预测器 `QuotientPredictorV12`。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
import torch
from torch import nn

CODE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.core.types import UnifiedRequestV12  # noqa: E402
from src.io.contracts import validate_prediction_v12, validate_request_v12  # noqa: E402
from src.io.diagnostics import (  # noqa: E402
    HARMONIC_ORDERS_DIAG,
    NeuralDiagnosticsV12,
    compute_hybrid_joint_distance_matrix_v12,
    extract_neural_diagnostics_v12,
)
from src.io.physics_engine import (  # noqa: E402
    METRIC_WEIGHTS_6D,
    PhysicsOperatorsV12,
    build_physics_operators_v12,
    split_rigid_subspace_v12,
)
from src.metrics.metrics_v12 import PredictionV12  # noqa: E402
from src.models.qp_gpu_v12 import safe_cholesky_batched  # noqa: E402

CONFIG_HARM_ORDERS: tuple[int, ...] = (1, 2)


# ==============================================================================
# 一、批维 PyTorch 局部切空间变换与正定矩阵安全原语
# ==============================================================================

def skew_torch(v: torch.Tensor) -> torch.Tensor:
    """支持任意前导维 `(..., 3) -> (..., 3, 3)` 的反对称叉乘矩阵。"""
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    z0 = torch.zeros_like(vx)
    return torch.stack((
        torch.stack((z0, -vz, vy), dim=-1),
        torch.stack((vz, z0, -vx), dim=-1),
        torch.stack((-vy, vx, z0), dim=-1),
    ), dim=-2)


def left_bal_to_tcp_bal_torch(xi_bal: torch.Tensor, p_nom_m: torch.Tensor) -> torch.Tensor:
    dp_tcp = xi_bal[..., :3] - torch.cross(p_nom_m, xi_bal[..., 3:], dim=-1)
    return torch.cat((dp_tcp, xi_bal[..., 3:]), dim=-1)


def tcp_bal_to_left_phys_torch(xi_tcp_bal: torch.Tensor, p_nom_m: torch.Tensor) -> torch.Tensor:
    rho = xi_tcp_bal[..., :3] + torch.cross(p_nom_m, xi_tcp_bal[..., 3:], dim=-1)
    xi_left_bal = torch.cat((rho, xi_tcp_bal[..., 3:]), dim=-1)
    inv_d = torch.tensor([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3], dtype=xi_left_bal.dtype, device=xi_left_bal.device)
    return xi_left_bal * inv_d


def tcp_bal_cov_to_left_phys_cov_torch(cov_tcp_bal: torch.Tensor, p_nom_m: torch.Tensor) -> torch.Tensor:
    """支持 `(..., 6, 6)` 与 `(..., 3)` 的批量 TCP 中心协方差 -> 物理左坐标卡协方差精确双射。"""
    lead = p_nom_m.shape[:-1]
    eye3 = torch.eye(3, dtype=cov_tcp_bal.dtype, device=cov_tcp_bal.device).expand(*lead, 3, 3)
    z3 = torch.zeros_like(eye3)
    top = torch.cat((eye3, skew_torch(p_nom_m)), dim=-1)
    bot = torch.cat((z3, eye3), dim=-1)
    t_inv = torch.cat((top, bot), dim=-2)
    cov_left_bal = t_inv @ cov_tcp_bal @ t_inv.transpose(-1, -2)
    inv_d = torch.tensor([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3], dtype=cov_tcp_bal.dtype, device=cov_tcp_bal.device)
    cov_phys = cov_left_bal * (inv_d.view(*([1] * len(lead)), 6, 1) * inv_d.view(*([1] * len(lead)), 1, 6))
    return 0.5 * (cov_phys + cov_phys.transpose(-1, -2))


def ensure_spd_6x6_batched(cov: torch.Tensor, scale2_floor: torch.Tensor) -> torch.Tensor:
    """强制保证 `(B, M, 6, 6)` 协方差对称严格正定，且最小特征值按 `scale^2` 严格齐次缩放。"""
    sym = 0.5 * (cov + cov.transpose(-1, -2))
    inv_d = torch.tensor([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3], dtype=sym.dtype, device=sym.device)
    d_vec = torch.tensor([1.0, 1.0, 1.0, 1e3, 1e3, 1e3], dtype=sym.dtype, device=sym.device)
    sym_bal = sym * (d_vec.view(1, 1, 6, 1) * d_vec.view(1, 1, 1, 6))
    floor = torch.clamp(scale2_floor, min=1e-18).view(-1, 1, 1, 1)
    eye6 = torch.eye(6, dtype=sym.dtype, device=sym.device).view(1, 1, 6, 6)
    cand_bal = sym_bal + floor * eye6
    _, info = torch.linalg.cholesky_ex(cand_bal)
    if bool((info == 0).all()):
        out = cand_bal * (inv_d.view(1, 1, 6, 1) * inv_d.view(1, 1, 1, 6))
        return 0.5 * (out + out.transpose(-1, -2))
    eigvals, eigvecs = torch.linalg.eigh(sym_bal)
    eigvals = torch.maximum(eigvals, floor.squeeze(-1))
    bal_spd = (eigvecs * eigvals.unsqueeze(-2)) @ eigvecs.transpose(-1, -2)
    out = bal_spd * (inv_d.view(1, 1, 6, 1) * inv_d.view(1, 1, 1, 6))
    return 0.5 * (out + out.transpose(-1, -2))


def _equilibrate_col_scales(mat: np.ndarray, floor_ratio: float = 0.20) -> np.ndarray:
    n_rows = max(int(mat.shape[0]), 1)
    rms_col = np.linalg.norm(mat, axis=0) / math.sqrt(float(n_rows))
    pos = rms_col[rms_col > 1e-9]
    rms_ref = max(float(np.median(pos)), 1e-6) if len(pos) > 0 else 1e-6
    return np.maximum(rms_col, floor_ratio * rms_ref)


# ==============================================================================
# 二、零参数混合拓扑几何原语（稀疏图、FPS 地标、混合谱字典）
# ==============================================================================

def _build_sparse_variogram_neighbors(pair_dist: np.ndarray, k_near: int = 20, m_far: int = 12) -> np.ndarray:
    u = pair_dist.shape[0]
    k_tot = min(u, k_near + m_far)
    if u <= k_tot:
        return np.broadcast_to(np.arange(u, dtype=np.int64)[None, :], (u, u)).copy()
    order = np.argsort(pair_dist, axis=-1)
    near = order[:, :k_near]
    rem = order[:, k_near:]
    far_pos = np.linspace(0, rem.shape[1] - 1, num=m_far, dtype=np.int64)
    return np.concatenate((near, rem[:, far_pos]), axis=-1).astype(np.int64)


def _fps_landmarks_hybrid(pair_dist: np.ndarray, max_m: int = 160) -> np.ndarray:
    u = pair_dist.shape[0]
    if u <= max_m:
        return np.arange(u, dtype=np.int64)
    start = int(np.argmin(np.mean(pair_dist, axis=-1)))
    chosen = [start]
    min_d = pair_dist[start].copy()
    for _ in range(1, max_m):
        nxt = int(np.argmax(min_d))
        chosen.append(nxt)
        min_d = np.minimum(min_d, pair_dist[nxt])
    return np.asarray(chosen, dtype=np.int64)


def _build_config_periodic_features(u_arr: np.ndarray, q_arr: np.ndarray, is_periodic: np.ndarray) -> np.ndarray:
    u_safe = np.where(is_periodic[None, :], 0.5, u_arr)
    feats = [u_safe]
    for h in CONFIG_HARM_ORDERS:
        feats.append(np.cos(h * q_arr))
        feats.append(np.sin(h * q_arr))
    return np.concatenate(feats, axis=-1).astype(np.float64)


def _build_joint_spectral_1d_basis(u_arr: np.ndarray, q_arr: np.ndarray, is_periodic: np.ndarray) -> np.ndarray:
    n = u_arr.shape[0]
    basis = np.zeros((n, 6, 11), dtype=np.float64)
    z = 2.0 * u_arr - 1.0
    p1 = z
    p2 = 0.5 * (3.0 * (z ** 2) - 1.0)
    p3 = 0.5 * (5.0 * (z ** 3) - 3.0 * z)
    non_per = (~is_periodic).astype(np.float64)[None, :]
    basis[:, :, 0] = p1 * non_per
    basis[:, :, 1] = p2 * non_per
    basis[:, :, 2] = p3 * non_per
    col = 3
    for h in HARMONIC_ORDERS_DIAG:
        basis[:, :, col] = np.sin(h * q_arr)
        basis[:, :, col + 1] = np.cos(h * q_arr)
        col += 2
    return basis


# ==============================================================================
# 三、单样本与批维隔离张量容器（彻底无 full 双编码器冗余）
# ==============================================================================

@dataclass
class GRDiagTensorsV12:
    """仅流入 G/R 神经分支的纯无量纲诊断张量（单样本，无批维；支持一键打包为批维）。"""

    e_tilde: torch.Tensor                  # (b, 6)
    e_tilde_u: torch.Tensor                # (U, 6)
    obs_dim_mask: torch.Tensor             # (b, 6)
    repeat_dispersion_norm: torch.Tensor   # (U,)
    radial_tangential_energy: torch.Tensor # (b, 2)
    radial_tangential_u: torch.Tensor      # (U, 2)
    sup_unique_inv: torch.Tensor           # (b,) long
    u_sup_unique: torch.Tensor             # (U, 6)
    u_qry_unique: torch.Tensor             # (M_cfg, 6)
    cfg_feat_sup_u: torch.Tensor           # (U, 30)
    cfg_feat_qry_u: torch.Tensor           # (M_cfg, 30)
    pair_du: torch.Tensor                  # (U, U, 6)
    pair_hybrid_dist: torch.Tensor         # (U, U)
    qry_sup_du: torch.Tensor               # (M_cfg, U, 6)
    qry_sup_cos1: torch.Tensor             # (M_cfg, U, 6)
    qry_sup_cos2: torch.Tensor             # (M_cfg, U, 6)
    pair_cos_h: torch.Tensor               # (U, U, 6, 4)
    pair_semivariogram: torch.Tensor       # (U, U)
    pair_autocorr: torch.Tensor            # (U, U)
    band_power_ratio: torch.Tensor         # (6, 5)
    band_aliasing_cond: torch.Tensor       # (6, 5)
    svd_G_norm: torch.Tensor               # (42,)
    leverage_G_u: torch.Tensor             # (U,)
    budget_visibility_vec: torch.Tensor    # (4,)
    steth_12: torch.Tensor                 # (12,) V12 12 维 0-齐次听诊器
    sparse_nbr_idx: torch.Tensor           # (U, K_sp) long
    lm_indices_160: torch.Tensor           # (M_ind,) long（最高 160 点确定性 FPS 地标）
    spec_1d_sup_u: torch.Tensor            # (U, 6, 11)
    spec_1d_qry_u: torch.Tensor            # (M_cfg, 6, 11)


@dataclass
class EDiagTensorsV12:
    """仅流入弹性 E 与异方差神经分支的纯无量纲诊断张量。"""

    svd_E_norm: torch.Tensor                 # (18,)
    principal_angle_cos_GE: torch.Tensor     # (6,)
    load_excitation_vec: torch.Tensor        # (4,)
    zero_torque_proximity_sup: torch.Tensor  # (b, 6)
    zero_torque_proximity_qry: torch.Tensor  # (M_cond, 6)
    leverage_joint_sup: torch.Tensor         # (b,)
    tau_tilde_sup_drv: torch.Tensor          # (b, 6) 仅驱动轴归一化力矩特征（供纯数据基线 S6 使用）
    tau_tilde_qry_drv: torch.Tensor          # (M_cond, 6)


@dataclass
class QuotientPhysicsTensorsV12:
    """单样本零参数 Pitman 商空间物理算子与尺度锚点容器（纯单通道 6D 或 3D）。"""

    canonical_view: str            # 'pose6d' 或 'pos3d'
    d_obs: int                     # 6 或 3
    b: int
    u_cnt: int
    m_cfg: int
    m_cond: int
    well_rank: int
    valid_rank: int
    d_e_end: int                   # 恒为 24（18 线性柔顺 + 6 奇对称空程）
    use_quotient_equivariance: bool

    scale_work: torch.Tensor       # 标量 float64
    theta_G_init: torch.Tensor     # (42,) float64
    y_tcp: torch.Tensor            # (b, d_obs) float64 TCP 中心均衡坐标观测
    X_G_tcp: torch.Tensor          # (b, d_obs, r_valid) float64
    X_E_tcp: torch.Tensor          # (b, d_obs, 24) float64
    A_tcp_sup: torch.Tensor        # (b, d_obs, 6) float64 [mm/mrad, mrad/mrad]
    A_qry_left_u: torch.Tensor     # (M_cfg, 6, 6) float64 = 1e-3 * A_adj_qry_u
    sup_unique_inv: torch.Tensor   # (b,) long
    query_indices: torch.Tensor    # (M_cond,) long
    Phi_G_qry: torch.Tensor        # (M_cond, 6, 42) float64
    Phi_G_red_qry: torch.Tensor    # (M_cond, 6, r_valid) float64
    Phi_E_bal_qry: torch.Tensor    # (M_cond, 6, 24) float64
    p_nom_qry_u_m: torch.Tensor    # (M_cfg, 3) float64
    p_nom_qry_m: torch.Tensor      # (M_cond, 3) float64


@dataclass
class PreparedEpisodeV12:
    """单任务完整隔离商空间包（用于单样本评测、5 契约审计及批量打包输入）。"""

    gr: GRDiagTensorsV12
    eb: EDiagTensorsV12
    phys: QuotientPhysicsTensorsV12


@dataclass
class BatchedPreparedEpisodeV12:
    """批维 `(B, ...)` 零误差掩码填充张量包（全 GPU 并行前向与反传唯一核心输入容器）。"""

    B: int
    canonical_view: str
    d_obs: int
    b_max: int
    u_max: int
    k_sp_max: int
    m_ind_max: int
    r_valid_max: int
    m_cfg_max: int
    m_cond_max: int

    # === 有效掩码（驱动严格零贡献填充！） ===
    sup_valid_mask: torch.Tensor   # (B, b_max) float64 (1.0/0.0)
    u_valid_mask: torch.Tensor     # (B, u_max) bool
    nbr_valid_mask: torch.Tensor   # (B, u_max, k_sp_max) bool
    lm_valid_mask: torch.Tensor    # (B, m_ind_max) bool
    qry_cond_mask: torch.Tensor    # (B, m_cond_max) bool
    well_rank_vec: torch.Tensor    # (B,) long
    valid_rank_vec: torch.Tensor   # (B,) long
    b_vec: torch.Tensor            # (B,) long
    u_cnt_vec: torch.Tensor        # (B,) long
    m_cfg_vec: torch.Tensor        # (B,) long
    m_cond_vec: torch.Tensor       # (B,) long

    # === 神经隔离输入（默认 FP32，fp64 审计模式自动升 FP64） ===
    e_tilde: torch.Tensor                  # (B, b_max, 6)
    e_tilde_u: torch.Tensor                # (B, u_max, 6)
    obs_dim_mask: torch.Tensor             # (B, b_max, 6)
    repeat_dispersion_norm: torch.Tensor   # (B, u_max)
    radial_tangential_energy: torch.Tensor # (B, b_max, 2)
    radial_tangential_u: torch.Tensor      # (B, u_max, 2)
    sup_unique_inv: torch.Tensor           # (B, b_max) long
    cfg_feat_sup_u: torch.Tensor           # (B, u_max, 30)
    cfg_feat_qry_u: torch.Tensor           # (B, m_cfg_max, 30)
    pair_du: torch.Tensor                  # (B, u_max, u_max, 6)
    pair_hybrid_dist: torch.Tensor         # (B, u_max, u_max)
    qry_sup_du: torch.Tensor               # (B, m_cfg_max, u_max, 6)
    qry_sup_cos1: torch.Tensor             # (B, m_cfg_max, u_max, 6)
    qry_sup_cos2: torch.Tensor             # (B, m_cfg_max, u_max, 6)
    pair_cos_h: torch.Tensor               # (B, u_max, u_max, 6, 4)
    pair_semivariogram: torch.Tensor       # (B, u_max, u_max)
    pair_autocorr: torch.Tensor            # (B, u_max, u_max)
    band_power_ratio: torch.Tensor         # (B, 6, 5)
    band_aliasing_cond: torch.Tensor       # (B, 6, 5)
    svd_G_norm: torch.Tensor               # (B, 42)
    leverage_G_u: torch.Tensor             # (B, u_max)
    budget_visibility_vec: torch.Tensor    # (B, 4)
    steth_12: torch.Tensor                 # (B, 12)
    sparse_nbr_idx: torch.Tensor           # (B, u_max, k_sp_max) long
    lm_indices_160: torch.Tensor           # (B, m_ind_max) long
    spec_1d_sup_u: torch.Tensor            # (B, u_max, 6, 11)
    spec_1d_qry_u: torch.Tensor            # (B, m_cfg_max, 6, 11)
    svd_E_norm: torch.Tensor               # (B, 18)
    principal_angle_cos_GE: torch.Tensor   # (B, 6)
    load_excitation_vec: torch.Tensor      # (B, 4)
    zero_torque_proximity_sup: torch.Tensor # (B, b_max, 6)
    zero_torque_proximity_qry: torch.Tensor # (B, m_cond_max, 6)
    leverage_joint_sup: torch.Tensor       # (B, b_max)
    tau_tilde_sup_drv: torch.Tensor        # (B, b_max, 6)
    tau_tilde_qry_drv: torch.Tensor        # (B, m_cond_max, 6)

    # === 物理求解器工作区（全程 FP64，彻底零数值妥协！） ===
    scale_work: torch.Tensor               # (B,) float64
    theta_G_init: torch.Tensor             # (B, 42) float64
    y_tcp: torch.Tensor                    # (B, b_max, d_obs) float64
    X_G_tcp: torch.Tensor                  # (B, b_max, d_obs, r_valid_max) float64
    X_E_tcp: torch.Tensor                  # (B, b_max, d_obs, 24) float64
    A_tcp_sup: torch.Tensor                # (B, b_max, d_obs, 6) float64
    A_qry_left_u: torch.Tensor             # (B, m_cfg_max, 6, 6) float64
    query_indices: torch.Tensor            # (B, m_cond_max) long
    Phi_G_qry: torch.Tensor                # (B, m_cond_max, 6, 42) float64
    Phi_G_red_qry: torch.Tensor            # (B, m_cond_max, 6, r_valid_max) float64
    Phi_E_bal_qry: torch.Tensor            # (B, m_cond_max, 6, 24) float64
    p_nom_qry_u_m: torch.Tensor            # (B, m_cfg_max, 3) float64
    p_nom_qry_m: torch.Tensor              # (B, m_cond_max, 3) float64

    def to(self, device: torch.device | str, non_blocking: bool = False) -> "BatchedPreparedEpisodeV12":
        out = {}
        for k, v in self.__dict__.items():
            out[k] = v.to(device, non_blocking=non_blocking) if isinstance(v, torch.Tensor) else v
        return BatchedPreparedEpisodeV12(**out)

    def pin_memory(self) -> "BatchedPreparedEpisodeV12":
        out = {}
        for k, v in self.__dict__.items():
            out[k] = v.pin_memory() if isinstance(v, torch.Tensor) else v
        return BatchedPreparedEpisodeV12(**out)


def prepare_quotient_workspace_v12(
    ops: PhysicsOperatorsV12,
    diag: NeuralDiagnosticsV12,
    *,
    eps_safe: float = 1e-24,
    max_nyst_landmarks: int = 160,
) -> PreparedEpisodeV12:
    """将层 2 物理算子与层 3 诊断包转化为 V12 纯双视图商空间张量包。"""
    if ops.d_e != 18:
        raise ValueError(f"V12 要求启用 18-DoF 完整柔顺基（include_offaxis_18=True），实际 d_e={ops.d_e}")
    if not (ops.all_obs_6d or ops.all_obs_3d):
        raise ValueError("V12 仅支持纯 6D (pose6d) 或纯 3D (pos3d) 一致观测视图")

    use_q_eq = bool(diag.scale_anchor.use_quotient_equivariance)
    b = ops.support_budget
    d_obs = 6 if ops.all_obs_6d else 3
    n_obs = len(ops.y_obs_stacked)
    w_d = ops.D_metric_stacked
    u_inv = diag.gr_branch.sup_unique_inv
    u_cnt = len(diag.gr_branch.u_sup_unique)
    m_cfg = len(ops.query_q)
    m_cond = len(ops.q_qry)

    first_idx = np.zeros((u_cnt,), dtype=np.int64)
    seen = np.zeros((u_cnt,), dtype=bool)
    for i in range(b):
        ui = int(u_inv[i])
        if not seen[ui]:
            first_idx[ui] = i
            seen[ui] = True

    xg_w = ops.X_G_stacked * w_d[:, None]
    u_g, s_g, vt_g, well_rank, valid_rank = split_rigid_subspace_v12(xg_w)
    s_g0 = max(float(s_g[0]), 1e-12) if len(s_g) > 0 else 1.0

    if valid_rank > 0:
        u_act = u_g[:, :valid_rank]
        s_act = s_g[:valid_rank]
        vt_act = vt_g[:valid_rank, :]
        X_G_red = u_act * (s_act / s_g0)[None, :]
        V_g_red_div_s0 = vt_act.T / s_g0
        Phi_G_red_qry = np.einsum("qab,bk->qak", ops.Phi_G_qry, V_g_red_div_s0)
    else:
        X_G_red = np.zeros((n_obs, 0), dtype=np.float64)
        Phi_G_red_qry = np.zeros((m_cond, 6, 0), dtype=np.float64)
    u_g_z1 = u_g[:, :well_rank] if well_rank > 0 else np.zeros((n_obs, 0), dtype=np.float64)

    y_w = ops.y_obs_stacked * w_d
    if use_q_eq:
        if well_rank > 0:
            coeff_g = u_g_z1.T @ y_w
            theta_G_init = vt_g[:well_rank, :].T @ (coeff_g / s_g[:well_rank])
            y_work_raw = y_w - u_g_z1 @ coeff_g
            y_work_raw = y_work_raw - u_g_z1 @ (u_g_z1.T @ y_work_raw)
        else:
            theta_G_init = np.zeros((ops.d_g,), dtype=np.float64)
            y_work_raw = y_w.copy()
        scale_work = float(np.sqrt(float(np.dot(y_work_raw, y_work_raw)) / float(n_obs) + eps_safe))
        y_work_norm = y_work_raw / scale_work
    else:
        # B1 消融：关闭商空间平移白化与尺度缩放
        theta_G_init = np.zeros((ops.d_g,), dtype=np.float64)
        scale_work = 1.0
        y_work_norm = y_w.copy()

    xe_gen_w = np.hstack((ops.X_E_stacked, ops.X_E_odd_stacked)) * w_d[:, None]  # (N_obs, 24)
    phi_e_gen_qry = np.concatenate((ops.Phi_E_qry, ops.Phi_E_odd_qry), axis=-1)  # (M_cond, 6, 24)
    e_col_gen = _equilibrate_col_scales(xe_gen_w, floor_ratio=0.20)
    X_E_bal_w = xe_gen_w / e_col_gen[None, :]
    Phi_E_bal_qry = phi_e_gen_qry / e_col_gen[None, None, :]

    # 转至 TCP 中心均衡坐标密集张量（d_obs=3 或 6）
    if d_obs == 3:
        y_tcp = y_work_norm.reshape(b, 3)
        X_G_tcp = X_G_red.reshape(b, 3, valid_rank)
        X_E_tcp = X_E_bal_w.reshape(b, 3, 24)
    else:
        p = ops.p_nom_sup_m
        y_l = y_work_norm.reshape(b, 6)
        y_tcp = np.concatenate((y_l[:, :3] - np.cross(p, y_l[:, 3:]), y_l[:, 3:]), axis=-1)
        xg_l = X_G_red.reshape(b, 6, valid_rank)
        if valid_rank > 0:
            xg_dp = xg_l[:, :3, :] - np.cross(p[:, :, None], xg_l[:, 3:, :], axis=1)
            X_G_tcp = np.concatenate((xg_dp, xg_l[:, 3:, :]), axis=1)
        else:
            X_G_tcp = xg_l
        xe_l = X_E_bal_w.reshape(b, 6, 24)
        xe_dp = xe_l[:, :3, :] - np.cross(p[:, :, None], xe_l[:, 3:, :], axis=1)
        X_E_tcp = np.concatenate((xe_dp, xe_l[:, 3:, :]), axis=1)

    # 预计算 TCP 中心均衡伴随雅可比 A_tcp_sup (b, d_obs, 6) 与查询左卡伴随 A_qry_left_u (M_cfg, 6, 6)
    d6 = np.array([1.0, 1.0, 1.0, 1e3, 1e3, 1e3], dtype=np.float64)
    a_sup_bal = (1e-3 * ops.A_adj_sup) * d6[None, :, None]
    a_sup_tcp6 = np.concatenate(
        (a_sup_bal[:, :3, :] - np.cross(ops.p_nom_sup_m[:, :, None], a_sup_bal[:, 3:, :], axis=1), a_sup_bal[:, 3:, :]),
        axis=1,
    )
    A_tcp_sup = a_sup_tcp6[:, :d_obs, :]

    q_first_idx = np.zeros((m_cfg,), dtype=np.int64)
    q_seen = np.zeros((m_cfg,), dtype=bool)
    for m_i in range(m_cond):
        ci = int(ops.query_indices[m_i])
        if not q_seen[ci]:
            q_first_idx[ci] = m_i
            q_seen[ci] = True
    p_nom_qry_u_m = ops.p_nom_qry_m[q_first_idx]
    A_qry_left_u = 1e-3 * ops.A_adj_qry[q_first_idx]

    # 公共混合拓扑构型与频谱特征
    gr_np = diag.gr_branch
    eb_np = diag.e_branch
    q_sup_u = ops.q_sup[first_idx]
    u_sup_u = gr_np.u_sup_unique
    q_qry_u = ops.query_q
    u_qry_u = gr_np.u_qry_unique

    if ops.joint_limits_rad is not None and ops.joint_limits_rad.shape == (6, 2) and np.isfinite(ops.joint_limits_rad).all():
        is_periodic = (ops.joint_limits_rad[:, 1] - ops.joint_limits_rad[:, 0]) >= (2.0 * np.pi - 1e-3)
    else:
        is_periodic = np.ones((6,), dtype=bool)

    qry_sup_du = np.abs(u_qry_u[:, None, :] - u_sup_u[None, :, :])
    dq_qs = q_qry_u[:, None, :] - q_sup_u[None, :, :]
    qry_sup_cos1 = np.cos(dq_qs)
    qry_sup_cos2 = np.cos(2.0 * dq_qs)

    cfg_feat_sup_u = _build_config_periodic_features(u_sup_u, q_sup_u, is_periodic)
    cfg_feat_qry_u = _build_config_periodic_features(u_qry_u, q_qry_u, is_periodic)
    sparse_nbr_idx = _build_sparse_variogram_neighbors(gr_np.pair_hybrid_dist, k_near=20, m_far=12)
    lm_indices_160 = _fps_landmarks_hybrid(gr_np.pair_hybrid_dist, max_m=max_nyst_landmarks)
    spec_1d_sup_u = _build_joint_spectral_1d_basis(u_sup_u, q_sup_u, is_periodic)
    spec_1d_qry_u = _build_joint_spectral_1d_basis(u_qry_u, q_qry_u, is_periodic)

    cnt_u = np.zeros((u_cnt, 1), dtype=np.float64)
    np.add.at(cnt_u, u_inv, 1.0)
    e_tilde_u = np.zeros((u_cnt, 6), dtype=np.float64)
    np.add.at(e_tilde_u, u_inv, gr_np.e_tilde)
    e_tilde_u /= np.maximum(cnt_u, 1.0)
    rad_tan_u = np.zeros((u_cnt, 2), dtype=np.float64)
    np.add.at(rad_tan_u, u_inv, gr_np.radial_tangential_energy)
    rad_tan_u /= np.maximum(cnt_u, 1.0)
    lev_g_u = np.zeros((u_cnt,), dtype=np.float64)
    np.add.at(lev_g_u, u_inv, gr_np.leverage_G_sup)
    lev_g_u /= np.maximum(cnt_u[:, 0], 1.0)

    def _f32(arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(arr, dtype=np.float32))

    def _f64(arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(arr, dtype=np.float64))

    def _i64(arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(arr, dtype=np.int64))

    gr_t = GRDiagTensorsV12(
        e_tilde=_f32(gr_np.e_tilde),
        e_tilde_u=_f32(e_tilde_u),
        obs_dim_mask=_f32(gr_np.obs_dim_mask),
        repeat_dispersion_norm=_f32(gr_np.repeat_dispersion_norm),
        radial_tangential_energy=_f32(gr_np.radial_tangential_energy),
        radial_tangential_u=_f32(rad_tan_u),
        sup_unique_inv=_i64(u_inv),
        u_sup_unique=_f32(u_sup_u),
        u_qry_unique=_f32(u_qry_u),
        cfg_feat_sup_u=_f32(cfg_feat_sup_u),
        cfg_feat_qry_u=_f32(cfg_feat_qry_u),
        pair_du=_f32(gr_np.pair_du),
        pair_hybrid_dist=_f32(gr_np.pair_hybrid_dist),
        qry_sup_du=_f32(qry_sup_du),
        qry_sup_cos1=_f32(qry_sup_cos1),
        qry_sup_cos2=_f32(qry_sup_cos2),
        pair_cos_h=_f32(gr_np.pair_cos_h),
        pair_semivariogram=_f32(gr_np.pair_semivariogram),
        pair_autocorr=_f32(gr_np.pair_autocorr),
        band_power_ratio=_f32(gr_np.band_power_ratio),
        band_aliasing_cond=_f32(gr_np.band_aliasing_cond),
        svd_G_norm=_f32(gr_np.svd_G_norm),
        leverage_G_u=_f32(lev_g_u),
        budget_visibility_vec=_f32(gr_np.budget_visibility_vec),
        steth_12=_f32(gr_np.steth_12),
        sparse_nbr_idx=_i64(sparse_nbr_idx),
        lm_indices_160=_i64(lm_indices_160),
        spec_1d_sup_u=_f32(spec_1d_sup_u),
        spec_1d_qry_u=_f32(spec_1d_qry_u),
    )

    eb_t = EDiagTensorsV12(
        svd_E_norm=_f32(eb_np.svd_E_norm),
        principal_angle_cos_GE=_f32(eb_np.principal_angle_cos_GE),
        load_excitation_vec=_f32(eb_np.load_excitation_vec),
        zero_torque_proximity_sup=_f32(eb_np.zero_torque_proximity_sup),
        zero_torque_proximity_qry=_f32(eb_np.zero_torque_proximity_qry),
        leverage_joint_sup=_f32(eb_np.leverage_joint_sup),
        tau_tilde_sup_drv=_f32(eb_np.tau_tilde_sup[:, :, 0]),
        tau_tilde_qry_drv=_f32(eb_np.tau_tilde_qry[:, :, 0]),
    )

    phys_t = QuotientPhysicsTensorsV12(
        canonical_view=ops.canonical_view,
        d_obs=d_obs,
        b=b,
        u_cnt=u_cnt,
        m_cfg=m_cfg,
        m_cond=m_cond,
        well_rank=well_rank,
        valid_rank=valid_rank,
        d_e_end=24,
        use_quotient_equivariance=use_q_eq,
        scale_work=torch.tensor(scale_work, dtype=torch.float64),
        theta_G_init=_f64(theta_G_init),
        y_tcp=_f64(y_tcp),
        X_G_tcp=_f64(X_G_tcp),
        X_E_tcp=_f64(X_E_tcp),
        A_tcp_sup=_f64(A_tcp_sup),
        A_qry_left_u=_f64(A_qry_left_u),
        sup_unique_inv=_i64(u_inv),
        query_indices=_i64(ops.query_indices),
        Phi_G_qry=_f64(ops.Phi_G_qry),
        Phi_G_red_qry=_f64(Phi_G_red_qry),
        Phi_E_bal_qry=_f64(Phi_E_bal_qry),
        p_nom_qry_u_m=_f64(p_nom_qry_u_m),
        p_nom_qry_m=_f64(ops.p_nom_qry_m),
    )
    return PreparedEpisodeV12(gr=gr_t, eb=eb_t, phys=phys_t)


def collate_episodes_v12(episodes: Sequence[PreparedEpisodeV12]) -> BatchedPreparedEpisodeV12:
    """将同视图的一批 PreparedEpisodeV12 打包为严格零贡献掩码填充的批维张量包。"""
    B = len(episodes)
    if B == 0:
        raise ValueError("空 episode 列表无法打包")
    view = episodes[0].phys.canonical_view
    d_obs = episodes[0].phys.d_obs
    for ep in episodes:
        if ep.phys.canonical_view != view or ep.phys.d_obs != d_obs:
            raise ValueError("collate_episodes_v12 要求同微批内全部样本具备相同视图（6D 或 3D）")

    b_max = max(ep.phys.b for ep in episodes)
    u_max = max(ep.phys.u_cnt for ep in episodes)
    k_sp_max = max(int(ep.gr.sparse_nbr_idx.shape[1]) for ep in episodes)
    m_ind_max = max(int(ep.gr.lm_indices_160.shape[0]) for ep in episodes)
    r_valid_max = max(max(ep.phys.valid_rank for ep in episodes), 1)
    m_cfg_max = max(ep.phys.m_cfg for ep in episodes)
    m_cond_max = max(ep.phys.m_cond for ep in episodes)

    sup_valid_mask = torch.zeros((B, b_max), dtype=torch.float64)
    u_valid_mask = torch.zeros((B, u_max), dtype=torch.bool)
    nbr_valid_mask = torch.zeros((B, u_max, k_sp_max), dtype=torch.bool)
    lm_valid_mask = torch.zeros((B, m_ind_max), dtype=torch.bool)
    qry_cond_mask = torch.zeros((B, m_cond_max), dtype=torch.bool)
    well_rank_vec = torch.zeros((B,), dtype=torch.long)
    valid_rank_vec = torch.zeros((B,), dtype=torch.long)
    b_vec = torch.zeros((B,), dtype=torch.long)
    u_cnt_vec = torch.zeros((B,), dtype=torch.long)
    m_cfg_vec = torch.zeros((B,), dtype=torch.long)
    m_cond_vec = torch.zeros((B,), dtype=torch.long)

    e_tilde = torch.zeros((B, b_max, 6), dtype=torch.float32)
    e_tilde_u = torch.zeros((B, u_max, 6), dtype=torch.float32)
    obs_dim_mask = torch.zeros((B, b_max, 6), dtype=torch.float32)
    repeat_dispersion_norm = torch.zeros((B, u_max), dtype=torch.float32)
    radial_tangential_energy = torch.zeros((B, b_max, 2), dtype=torch.float32)
    radial_tangential_u = torch.zeros((B, u_max, 2), dtype=torch.float32)
    sup_unique_inv = torch.zeros((B, b_max), dtype=torch.long)
    cfg_feat_sup_u = torch.zeros((B, u_max, 30), dtype=torch.float32)
    cfg_feat_qry_u = torch.zeros((B, m_cfg_max, 30), dtype=torch.float32)
    pair_du = torch.zeros((B, u_max, u_max, 6), dtype=torch.float32)
    pair_hybrid_dist = torch.zeros((B, u_max, u_max), dtype=torch.float32)
    qry_sup_du = torch.zeros((B, m_cfg_max, u_max, 6), dtype=torch.float32)
    qry_sup_cos1 = torch.ones((B, m_cfg_max, u_max, 6), dtype=torch.float32)
    qry_sup_cos2 = torch.ones((B, m_cfg_max, u_max, 6), dtype=torch.float32)
    pair_cos_h = torch.ones((B, u_max, u_max, 6, 4), dtype=torch.float32)
    pair_semivariogram = torch.zeros((B, u_max, u_max), dtype=torch.float32)
    pair_autocorr = torch.zeros((B, u_max, u_max), dtype=torch.float32)
    band_power_ratio = torch.zeros((B, 6, 5), dtype=torch.float32)
    band_aliasing_cond = torch.zeros((B, 6, 5), dtype=torch.float32)
    svd_G_norm = torch.zeros((B, 42), dtype=torch.float32)
    leverage_G_u = torch.zeros((B, u_max), dtype=torch.float32)
    budget_visibility_vec = torch.zeros((B, 4), dtype=torch.float32)
    steth_12 = torch.zeros((B, 12), dtype=torch.float32)
    sparse_nbr_idx = torch.zeros((B, u_max, k_sp_max), dtype=torch.long)
    lm_indices_160 = torch.zeros((B, m_ind_max), dtype=torch.long)
    spec_1d_sup_u = torch.zeros((B, u_max, 6, 11), dtype=torch.float32)
    spec_1d_qry_u = torch.zeros((B, m_cfg_max, 6, 11), dtype=torch.float32)
    svd_E_norm = torch.zeros((B, 18), dtype=torch.float32)
    principal_angle_cos_GE = torch.zeros((B, 6), dtype=torch.float32)
    load_excitation_vec = torch.zeros((B, 4), dtype=torch.float32)
    zero_torque_proximity_sup = torch.zeros((B, b_max, 6), dtype=torch.float32)
    zero_torque_proximity_qry = torch.zeros((B, m_cond_max, 6), dtype=torch.float32)
    leverage_joint_sup = torch.zeros((B, b_max), dtype=torch.float32)
    tau_tilde_sup_drv = torch.zeros((B, b_max, 6), dtype=torch.float32)
    tau_tilde_qry_drv = torch.zeros((B, m_cond_max, 6), dtype=torch.float32)

    scale_work = torch.ones((B,), dtype=torch.float64)
    theta_G_init = torch.zeros((B, 42), dtype=torch.float64)
    y_tcp = torch.zeros((B, b_max, d_obs), dtype=torch.float64)
    X_G_tcp = torch.zeros((B, b_max, d_obs, r_valid_max), dtype=torch.float64)
    X_E_tcp = torch.zeros((B, b_max, d_obs, 24), dtype=torch.float64)
    A_tcp_sup = torch.zeros((B, b_max, d_obs, 6), dtype=torch.float64)
    A_qry_left_u = torch.zeros((B, m_cfg_max, 6, 6), dtype=torch.float64)
    query_indices = torch.zeros((B, m_cond_max), dtype=torch.long)
    Phi_G_qry = torch.zeros((B, m_cond_max, 6, 42), dtype=torch.float64)
    Phi_G_red_qry = torch.zeros((B, m_cond_max, 6, r_valid_max), dtype=torch.float64)
    Phi_E_bal_qry = torch.zeros((B, m_cond_max, 6, 24), dtype=torch.float64)
    p_nom_qry_u_m = torch.zeros((B, m_cfg_max, 3), dtype=torch.float64)
    p_nom_qry_m = torch.zeros((B, m_cond_max, 3), dtype=torch.float64)

    for i, ep in enumerate(episodes):
        gr, eb, ph = ep.gr, ep.eb, ep.phys
        bi, ui, mci, mco = ph.b, ph.u_cnt, ph.m_cfg, ph.m_cond
        ki = int(gr.sparse_nbr_idx.shape[1])
        mi = int(gr.lm_indices_160.shape[0])
        ri = ph.valid_rank

        sup_valid_mask[i, :bi] = 1.0
        u_valid_mask[i, :ui] = True
        nbr_valid_mask[i, :ui, :ki] = True
        lm_valid_mask[i, :mi] = True
        qry_cond_mask[i, :mco] = True
        well_rank_vec[i] = ph.well_rank
        valid_rank_vec[i] = ri
        b_vec[i] = bi
        u_cnt_vec[i] = ui
        m_cfg_vec[i] = mci
        m_cond_vec[i] = mco

        e_tilde[i, :bi] = gr.e_tilde
        e_tilde_u[i, :ui] = gr.e_tilde_u
        obs_dim_mask[i, :bi] = gr.obs_dim_mask
        repeat_dispersion_norm[i, :ui] = gr.repeat_dispersion_norm
        radial_tangential_energy[i, :bi] = gr.radial_tangential_energy
        radial_tangential_u[i, :ui] = gr.radial_tangential_u
        sup_unique_inv[i, :bi] = gr.sup_unique_inv
        cfg_feat_sup_u[i, :ui] = gr.cfg_feat_sup_u
        cfg_feat_qry_u[i, :mci] = gr.cfg_feat_qry_u
        pair_du[i, :ui, :ui] = gr.pair_du
        pair_hybrid_dist[i, :ui, :ui] = gr.pair_hybrid_dist
        qry_sup_du[i, :mci, :ui] = gr.qry_sup_du
        qry_sup_cos1[i, :mci, :ui] = gr.qry_sup_cos1
        qry_sup_cos2[i, :mci, :ui] = gr.qry_sup_cos2
        pair_cos_h[i, :ui, :ui] = gr.pair_cos_h
        pair_semivariogram[i, :ui, :ui] = gr.pair_semivariogram
        pair_autocorr[i, :ui, :ui] = gr.pair_autocorr
        band_power_ratio[i] = gr.band_power_ratio
        band_aliasing_cond[i] = gr.band_aliasing_cond
        svd_G_norm[i] = gr.svd_G_norm
        leverage_G_u[i, :ui] = gr.leverage_G_u
        budget_visibility_vec[i] = gr.budget_visibility_vec
        steth_12[i] = gr.steth_12
        sparse_nbr_idx[i, :ui, :ki] = gr.sparse_nbr_idx
        lm_indices_160[i, :mi] = gr.lm_indices_160
        spec_1d_sup_u[i, :ui] = gr.spec_1d_sup_u
        spec_1d_qry_u[i, :mci] = gr.spec_1d_qry_u
        svd_E_norm[i] = eb.svd_E_norm
        principal_angle_cos_GE[i] = eb.principal_angle_cos_GE
        load_excitation_vec[i] = eb.load_excitation_vec
        zero_torque_proximity_sup[i, :bi] = eb.zero_torque_proximity_sup
        zero_torque_proximity_qry[i, :mco] = eb.zero_torque_proximity_qry
        leverage_joint_sup[i, :bi] = eb.leverage_joint_sup
        tau_tilde_sup_drv[i, :bi] = eb.tau_tilde_sup_drv
        tau_tilde_qry_drv[i, :mco] = eb.tau_tilde_qry_drv

        scale_work[i] = ph.scale_work
        theta_G_init[i] = ph.theta_G_init
        y_tcp[i, :bi] = ph.y_tcp
        if ri > 0:
            X_G_tcp[i, :bi, :, :ri] = ph.X_G_tcp
            Phi_G_red_qry[i, :mco, :, :ri] = ph.Phi_G_red_qry
        X_E_tcp[i, :bi] = ph.X_E_tcp
        A_tcp_sup[i, :bi] = ph.A_tcp_sup
        A_qry_left_u[i, :mci] = ph.A_qry_left_u
        query_indices[i, :mco] = ph.query_indices
        Phi_G_qry[i, :mco] = ph.Phi_G_qry
        Phi_E_bal_qry[i, :mco] = ph.Phi_E_bal_qry
        p_nom_qry_u_m[i, :mci] = ph.p_nom_qry_u_m
        p_nom_qry_m[i, :mco] = ph.p_nom_qry_m

    return BatchedPreparedEpisodeV12(
        B=B,
        canonical_view=view,
        d_obs=d_obs,
        b_max=b_max,
        u_max=u_max,
        k_sp_max=k_sp_max,
        m_ind_max=m_ind_max,
        r_valid_max=r_valid_max,
        m_cfg_max=m_cfg_max,
        m_cond_max=m_cond_max,
        sup_valid_mask=sup_valid_mask,
        u_valid_mask=u_valid_mask,
        nbr_valid_mask=nbr_valid_mask,
        lm_valid_mask=lm_valid_mask,
        qry_cond_mask=qry_cond_mask,
        well_rank_vec=well_rank_vec,
        valid_rank_vec=valid_rank_vec,
        b_vec=b_vec,
        u_cnt_vec=u_cnt_vec,
        m_cfg_vec=m_cfg_vec,
        m_cond_vec=m_cond_vec,
        e_tilde=e_tilde,
        e_tilde_u=e_tilde_u,
        obs_dim_mask=obs_dim_mask,
        repeat_dispersion_norm=repeat_dispersion_norm,
        radial_tangential_energy=radial_tangential_energy,
        radial_tangential_u=radial_tangential_u,
        sup_unique_inv=sup_unique_inv,
        cfg_feat_sup_u=cfg_feat_sup_u,
        cfg_feat_qry_u=cfg_feat_qry_u,
        pair_du=pair_du,
        pair_hybrid_dist=pair_hybrid_dist,
        qry_sup_du=qry_sup_du,
        qry_sup_cos1=qry_sup_cos1,
        qry_sup_cos2=qry_sup_cos2,
        pair_cos_h=pair_cos_h,
        pair_semivariogram=pair_semivariogram,
        pair_autocorr=pair_autocorr,
        band_power_ratio=band_power_ratio,
        band_aliasing_cond=band_aliasing_cond,
        svd_G_norm=svd_G_norm,
        leverage_G_u=leverage_G_u,
        budget_visibility_vec=budget_visibility_vec,
        steth_12=steth_12,
        sparse_nbr_idx=sparse_nbr_idx,
        lm_indices_160=lm_indices_160,
        spec_1d_sup_u=spec_1d_sup_u,
        spec_1d_qry_u=spec_1d_qry_u,
        svd_E_norm=svd_E_norm,
        principal_angle_cos_GE=principal_angle_cos_GE,
        load_excitation_vec=load_excitation_vec,
        zero_torque_proximity_sup=zero_torque_proximity_sup,
        zero_torque_proximity_qry=zero_torque_proximity_qry,
        leverage_joint_sup=leverage_joint_sup,
        tau_tilde_sup_drv=tau_tilde_sup_drv,
        tau_tilde_qry_drv=tau_tilde_qry_drv,
        scale_work=scale_work,
        theta_G_init=theta_G_init,
        y_tcp=y_tcp,
        X_G_tcp=X_G_tcp,
        X_E_tcp=X_E_tcp,
        A_tcp_sup=A_tcp_sup,
        A_qry_left_u=A_qry_left_u,
        query_indices=query_indices,
        Phi_G_qry=Phi_G_qry,
        Phi_G_red_qry=Phi_G_red_qry,
        Phi_E_bal_qry=Phi_E_bal_qry,
        p_nom_qry_u_m=p_nom_qry_u_m,
        p_nom_qry_m=p_nom_qry_m,
    )


@dataclass
class BatchedModelOutputV12:
    """批维 `(B, ...)` 层 5 可微输出（物理左坐标卡 [mm, rad]，严格代数闭合）。"""

    y_hat: torch.Tensor              # (B, m_cond_max, 6) float64
    g_hat: torch.Tensor              # (B, m_cond_max, 6) float64
    e_hat: torch.Tensor              # (B, m_cond_max, 6) float64
    r_mean: torch.Tensor             # (B, m_cfg_max, 6) float64
    r_hat_cond: torch.Tensor         # (B, m_cond_max, 6) float64
    pred_cov: torch.Tensor           # (B, m_cond_max, 6, 6) float64
    gate_stats: dict[str, torch.Tensor] | None = None  # 软门控激活度只读统计


def restore_from_quotient_batched_v12(
    batch: BatchedPreparedEpisodeV12,
    *,
    gamma_g_end: torch.Tensor,          # (B, r_valid_max)
    theta_e_end: torch.Tensor,          # (B, 24)
    r_end_cfg_left: torch.Tensor,       # (B, m_cfg_max, 6)
    cov_end_cond_left: torch.Tensor,    # (B, m_cond_max, 6, 6)
    zero_torque_cov_mult: torch.Tensor | None = None,  # (B, m_cond_max)
    gate_stats: dict[str, torch.Tensor] | None = None,
) -> BatchedModelOutputV12:
    """批维层 5 量纲恢复与物理闭合合成（严格保证 y_hat == g_hat + e_hat + r_hat_cond 与正定性）。"""
    s = batch.scale_work  # (B,)
    s2 = s * s

    g_base = torch.einsum("bmij,bj->bmi", batch.Phi_G_qry, batch.theta_G_init)
    g_delta = s[:, None, None] * torch.einsum("bmak,bk->bma", batch.Phi_G_red_qry, gamma_g_end)
    g_hat = g_base + g_delta
    e_hat = s[:, None, None] * torch.einsum("bmak,bk->bma", batch.Phi_E_bal_qry, theta_e_end)
    r_mean = s[:, None, None] * r_end_cfg_left
    pred_cov = s2[:, None, None, None] * cov_end_cond_left

    if zero_torque_cov_mult is not None:
        pred_cov = pred_cov * zero_torque_cov_mult[:, :, None, None]

    pred_cov = ensure_spd_6x6_batched(pred_cov, scale2_floor=1e-8 * s2)
    q_idx = batch.query_indices.unsqueeze(-1).expand(-1, -1, 6)  # (B, m_cond_max, 6)
    r_cond = torch.gather(r_mean, 1, q_idx)
    y_hat = g_hat + e_hat + r_cond
    return BatchedModelOutputV12(
        y_hat=y_hat,
        g_hat=g_hat,
        e_hat=e_hat,
        r_mean=r_mean,
        r_hat_cond=r_cond,
        pred_cov=pred_cov,
        gate_stats=gate_stats,
    )


class V12ModelBase(nn.Module):
    """V12 批维零损 GPU 并行模型抽象基类。"""

    route_name: str = "base_v12"
    use_quotient_equivariance: bool = True

    def neural_modules(self) -> tuple[nn.Module, ...]:
        raise NotImplementedError

    def forward_batch(self, batch: BatchedPreparedEpisodeV12) -> BatchedModelOutputV12:
        raise NotImplementedError

    def forward_episode(self, ep: PreparedEpisodeV12) -> BatchedModelOutputV12:
        dev = next(self.parameters()).device
        batched = collate_episodes_v12([ep]).to(dev)
        return self.forward_batch(batched)

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))


class QuotientPredictorV12:
    """严格符合黑盒契约 `UnifiedRequestV12 -> PredictionV12` 的单任务推理封装（强制纯 FP64 审计精度）。"""

    def __init__(self, model: V12ModelBase, device: str | torch.device = "cpu", *, force_fp64: bool = True) -> None:
        self.model = model.to(device)
        if force_fp64:
            self.model.double()
        self.model.eval()
        self.device = torch.device(device)
        self.use_quotient_equivariance = bool(getattr(model, "use_quotient_equivariance", True))

    @torch.no_grad()
    def __call__(self, req: UnifiedRequestV12) -> PredictionV12:
        vreq = validate_request_v12(req)
        ops = build_physics_operators_v12(vreq, include_offaxis_18=True)
        diag = extract_neural_diagnostics_v12(ops, use_quotient_equivariance=self.use_quotient_equivariance)
        ep = prepare_quotient_workspace_v12(
            ops,
            diag,
            max_nyst_landmarks=int(getattr(self.model, "max_nyst_landmarks", 160)),
        )
        batched = collate_episodes_v12([ep]).to(self.device)
        out = self.model.forward_batch(batched)
        m_cond = ep.phys.m_cond
        m_cfg = ep.phys.m_cfg
        diag_out = None
        if out.gate_stats is not None:
            diag_out = {k: float(v[0].detach().cpu().item()) for k, v in out.gate_stats.items()}
        pred = PredictionV12(
            y_hat=out.y_hat[0, :m_cond].detach().cpu().numpy().astype(np.float64),
            g_hat=out.g_hat[0, :m_cond].detach().cpu().numpy().astype(np.float64),
            e_hat=out.e_hat[0, :m_cond].detach().cpu().numpy().astype(np.float64),
            r_mean=out.r_mean[0, :m_cfg].detach().cpu().numpy().astype(np.float64),
            config_indices=ops.query_indices.copy(),
            pred_cov=out.pred_cov[0, :m_cond].detach().cpu().numpy().astype(np.float64),
            diagnostics=diag_out,
        )
        validate_prediction_v12(pred, req)
        return pred


__all__ = [
    "BatchedModelOutputV12",
    "BatchedPreparedEpisodeV12",
    "EDiagTensorsV12",
    "GRDiagTensorsV12",
    "PreparedEpisodeV12",
    "QuotientPhysicsTensorsV12",
    "QuotientPredictorV12",
    "V12ModelBase",
    "collate_episodes_v12",
    "ensure_spd_6x6_batched",
    "left_bal_to_tcp_bal_torch",
    "prepare_quotient_workspace_v12",
    "restore_from_quotient_batched_v12",
    "skew_torch",
    "tcp_bal_cov_to_left_phys_cov_torch",
    "tcp_bal_to_left_phys_torch",
]
