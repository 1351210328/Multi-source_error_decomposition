"""V10 统一零参数 Pitman 位置-尺度商空间等变底座与可微物理求解原语。

核心职责（零可学习参数、零虚拟先验锚点）：
1. Pitman 位置-尺度商空间白化（`prepare_quotient_workspace_v10`）：
   - 单通道视图（`missing_obs_q` / `missing_obs_q_rot`）：在 Zone-1 良态刚体误差对照空间去平移并以 `s0_g_only` 归一，
     使所有路线天然机器精度满足约束 1（尺度等变）与约束 2（Zone-1 刚体平移等变）；
   - 双编码器视图（`full`）：将一阶伴随差分末端残余与去均值关节编码器偏差以联合残余尺度 `s0_dual` 统一归一化，
     同步严格通过纯连杆/外参平移（Test 3A）与耦合关节零偏平移（Test 3B）两项门禁；
2. 统一 24 维广义弹性基（18 维线性柔顺 + 6 维奇对称空程，全对齐 `mm/mrad`）及确定性列范数均衡；
3. 严格可微有效集 KKT 凸二次规划（`DifferentiableNNLSQP`，Amos & Kolter 2017），满足 1-齐次尺度等变；
4. 局部切空间 TCP 中心坐标与 6×6 协方差 PyTorch 双射变换、安全正定 Cholesky 与查询过零齿隙偶然方差调制；
5. 物理信息隔离容器：将进入神经网络的纯无量纲诊断量（`GRDiagTensors`、`EDiagTensors`）与物理工作区彻底分离，
   同时预计算零参数混合拓扑稀疏邻接、FPS 诱导地标与单轴混合谱基，保障 GPU 训练与推理极速无循环。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.optimize import nnls as scipy_nnls
import torch
from torch import nn

V10_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = V10_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ger_v6.data_v6 import UnifiedRequestV6  # noqa: E402
from V10.src.io.contracts import validate_prediction_v10, validate_request_v10  # noqa: E402
from V10.src.io.diagnostics import (  # noqa: E402
    HARMONIC_ORDERS_DIAG,
    NeuralDiagnosticsV10,
    compute_hybrid_joint_distance_matrix_v10,
    extract_neural_diagnostics_v10,
)
from V10.src.io.physics_engine import (  # noqa: E402
    METRIC_WEIGHTS_6D,
    ODD_BACKLASH_BETA_V10,
    PhysicsOperatorsV10,
    build_physics_operators_v10,
    split_rigid_subspace_v10,
)
from V10.src.metrics.metrics_v10 import PredictionV10  # noqa: E402

# 18 维柔顺基中：6 维主轴驱动索引与 12 维轴承离轴倾覆索引
DRIVE_E18_INDICES: tuple[int, ...] = (0, 3, 6, 9, 12, 15)
OFFAXIS_E18_INDICES: tuple[int, ...] = (1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17)
# 左坐标卡 [mm, rad] <-> 均衡坐标 [mm, mrad] 缩放常数
METRIC_6D_NP: np.ndarray = np.asarray(METRIC_WEIGHTS_6D, dtype=np.float64)
INV_METRIC_6D_NP: np.ndarray = 1.0 / METRIC_6D_NP
# 关节构型周期谐波阶数（用于跨路线共享构型编码，零静态机型信息）
CONFIG_HARM_ORDERS: tuple[int, ...] = (1, 2)


# ==============================================================================
# 一、严格可微有效集 KKT 非负凸二次规划（Amos & Kolter 2017）
# ==============================================================================

def _solve_nnls_qp_numpy(q_mat: np.ndarray, c_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """在 float64 中以有效集牛顿法（配 SciPy NNLS 兜底）求解严格 1-齐次凸 QP：min_{x>=0} 0.5 x^T Q x - c^T x。

    先按 ||c||_2 归一化右端项再求解，确保对任意尺度因子 alpha > 0 走完全一致的枢轴路径（1e-14 级尺度等变）。
    """
    d = q_mat.shape[0]
    q_sym = 0.5 * (q_mat + q_mat.T)
    c_norm = float(np.linalg.norm(c_vec))
    tr_scale = max(float(np.trace(q_sym)) / max(d, 1), 1e-12)
    if c_norm <= 1e-15:
        return np.zeros((d,), dtype=np.float64), np.zeros((d,), dtype=bool)

    q_reg = q_sym + (1e-10 * tr_scale) * np.eye(d, dtype=np.float64)
    c_u = c_vec / c_norm

    # 快速检查无约束最优解是否已满足非负约束
    try:
        x_unc = np.linalg.solve(q_reg, c_u)
        if bool(np.all(x_unc >= 0.0)):
            return (x_unc * c_norm).astype(np.float64), np.ones((d,), dtype=bool)
    except np.linalg.LinAlgError:
        pass

    # 将 Q = L L^T 转化为精确最小二乘 ||L^T x - L^{-1} c_u||_2^2，用 Lawson-Hanson 精确有限步 NNLS 求解
    try:
        L = np.linalg.cholesky(q_reg)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(q_reg)
        eigvals = np.maximum(eigvals, 1e-9 * tr_scale)
        L = np.linalg.cholesky((eigvecs * eigvals) @ eigvecs.T)
    rhs = np.linalg.solve(L, c_u)
    x_u, _ = scipy_nnls(L.T, rhs)

    # 基于精确 KKT 互补条件判定非激活（自由）变量集合 F，并用精确子块 Cholesky 微调至 1e-14 精度
    grad_u = q_reg @ x_u - c_u
    free_mask = (x_u > 1e-11) | (grad_u < -1e-11)
    if bool(free_mask.any()):
        idx = np.flatnonzero(free_mask)
        try:
            x_f = np.linalg.solve(q_reg[np.ix_(idx, idx)], c_u[idx])
            if bool(np.all(x_f >= -1e-12)):
                x_u = np.zeros((d,), dtype=np.float64)
                x_u[idx] = np.maximum(x_f, 0.0)
                free_mask = np.zeros((d,), dtype=bool)
                free_mask[idx[x_f > 1e-12]] = True
        except np.linalg.LinAlgError:
            pass
    return (x_u * c_norm).astype(np.float64), free_mask


class _DifferentiableNNLSQPFunction(torch.autograd.Function):
    """带精确 KKT 有效集隐式微分的非负凸二次规划原语：min_{x>=0} 0.5 x^T Q x - c^T x。"""

    @staticmethod
    def forward(ctx, q_mat: torch.Tensor, c_vec: torch.Tensor) -> torch.Tensor:
        q_np = q_mat.detach().to(device="cpu", dtype=torch.float64).numpy()
        c_np = c_vec.detach().to(device="cpu", dtype=torch.float64).numpy()
        x_np, free_np = _solve_nnls_qp_numpy(q_np, c_np)
        x_t = torch.as_tensor(x_np, dtype=q_mat.dtype, device=q_mat.device)
        free_t = torch.as_tensor(free_np, dtype=torch.bool, device=q_mat.device)
        ctx.save_for_backward(q_mat, x_t, free_t)
        return x_t

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q_mat, x_star, free_mask = ctx.saved_tensors
        d = q_mat.shape[0]
        u = torch.zeros_like(grad_out)
        if bool(free_mask.any()):
            q_sym = 0.5 * (q_mat + q_mat.T)
            tr_scale = torch.clamp(torch.trace(q_sym) / max(d, 1), min=1e-12)
            idx = torch.nonzero(free_mask, as_tuple=False).squeeze(-1)
            q_ff = q_sym.index_select(0, idx).index_select(1, idx)
            q_ff = q_ff + (1e-9 * tr_scale) * torch.eye(idx.numel(), dtype=q_mat.dtype, device=q_mat.device)
            v_f = grad_out.index_select(0, idx).unsqueeze(-1)
            try:
                L = torch.linalg.cholesky(q_ff)
                u_f = torch.cholesky_solve(v_f, L).squeeze(-1)
            except RuntimeError:
                u_f = torch.linalg.lstsq(q_ff, v_f).solution.squeeze(-1)
            u = u.index_put((idx,), u_f)
        grad_c = u
        grad_q = -0.5 * (torch.outer(u, x_star) + torch.outer(x_star, u))
        return grad_q, grad_c


def solve_nnls_qp_diff(q_mat: torch.Tensor, c_vec: torch.Tensor) -> torch.Tensor:
    """求解带精确 KKT 隐式微分的非负凸二次规划 min_{x>=0} 0.5 x^T Q x - c^T x。"""
    return _DifferentiableNNLSQPFunction.apply(q_mat, c_vec)


# ==============================================================================
# 二、PyTorch 局部切空间坐标变换与正定矩阵安全原语
# ==============================================================================

def skew_torch(v: torch.Tensor) -> torch.Tensor:
    """构造三维向量批量反对称叉乘矩阵 [v]_x，输入 (..., 3) -> 输出 (..., 3, 3)。"""
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    z0 = torch.zeros_like(vx)
    return torch.stack((
        torch.stack((z0, -vz, vy), dim=-1),
        torch.stack((vz, z0, -vx), dim=-1),
        torch.stack((-vy, vx, z0), dim=-1),
    ), dim=-2)


def left_bal_to_tcp_bal_torch(xi_bal: torch.Tensor, p_nom_m: torch.Tensor) -> torch.Tensor:
    """均衡坐标 [mm, mrad] 下：左坐标卡 -> 一阶 TCP 中心坐标 [dp_tcp_mm, phi_mrad]。"""
    dp_tcp = xi_bal[..., :3] - torch.cross(p_nom_m, xi_bal[..., 3:], dim=-1)
    return torch.cat((dp_tcp, xi_bal[..., 3:]), dim=-1)


def tcp_bal_to_left_bal_torch(xi_tcp_bal: torch.Tensor, p_nom_m: torch.Tensor) -> torch.Tensor:
    """均衡坐标 [mm, mrad] 下：一阶 TCP 中心坐标 -> 左坐标卡 [rho_mm, phi_mrad]。"""
    rho = xi_tcp_bal[..., :3] + torch.cross(p_nom_m, xi_tcp_bal[..., 3:], dim=-1)
    return torch.cat((rho, xi_tcp_bal[..., 3:]), dim=-1)


def tcp_bal_to_left_phys_torch(xi_tcp_bal: torch.Tensor, p_nom_m: torch.Tensor) -> torch.Tensor:
    """将 TCP 中心均衡坐标 [dp_tcp_mm, phi_mrad] 还原回物理左坐标卡 [rho_mm, phi_rad]。"""
    xi_left_bal = tcp_bal_to_left_bal_torch(xi_tcp_bal, p_nom_m)
    inv_d = torch.tensor([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3], dtype=xi_left_bal.dtype, device=xi_left_bal.device)
    return xi_left_bal * inv_d


def tcp_bal_cov_to_left_phys_cov_torch(cov_tcp_bal: torch.Tensor, p_nom_m: torch.Tensor) -> torch.Tensor:
    """将 TCP 中心均衡协方差 [mm^2, mm*mrad, mrad^2] 精确双射转换至物理左坐标卡 [mm^2, mm*rad, rad^2]。"""
    n = p_nom_m.shape[0]
    eye3 = torch.eye(3, dtype=cov_tcp_bal.dtype, device=cov_tcp_bal.device).unsqueeze(0).expand(n, 3, 3)
    z3 = torch.zeros_like(eye3)
    top = torch.cat((eye3, skew_torch(p_nom_m)), dim=-1)
    bot = torch.cat((z3, eye3), dim=-1)
    t_inv = torch.cat((top, bot), dim=-2)  # (N, 6, 6)
    cov_left_bal = t_inv @ cov_tcp_bal @ t_inv.transpose(-1, -2)
    inv_d = torch.tensor([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3], dtype=cov_tcp_bal.dtype, device=cov_tcp_bal.device)
    cov_phys = cov_left_bal * (inv_d[None, :, None] * inv_d[None, None, :])
    return 0.5 * (cov_phys + cov_phys.transpose(-1, -2))


def safe_cholesky(mat: torch.Tensor, min_jitter: float = 1e-9, max_tries: int = 6) -> torch.Tensor:
    """带自适应对角抖动与特征值兜底的数值安全 Cholesky 分解。"""
    sym = 0.5 * (mat + mat.transpose(-1, -2))
    d = sym.shape[-1]
    eye = torch.eye(d, dtype=sym.dtype, device=sym.device)
    if sym.ndim > 2:
        eye = eye.expand_as(sym)
    tr_ref = torch.clamp(torch.diagonal(sym, dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1), min=1e-12)
    eps = min_jitter
    for _ in range(max_tries):
        L, info = torch.linalg.cholesky_ex(sym + (eps * tr_ref) * eye)
        if bool((info == 0).all()):
            return L
        eps *= 10.0
    eigvals, eigvecs = torch.linalg.eigh(sym)
    floor = torch.clamp(tr_ref.squeeze(-1) * 1e-7, min=1e-10)
    eigvals = torch.maximum(eigvals, floor)
    spd = (eigvecs * eigvals.unsqueeze(-2)) @ eigvecs.transpose(-1, -2)
    return torch.linalg.cholesky(0.5 * (spd + spd.transpose(-1, -2)) + (1e-8 * tr_ref) * eye)


def ensure_spd_6x6(cov: torch.Tensor, scale2_floor: torch.Tensor) -> torch.Tensor:
    """强制保证批量 6×6 协方差对称严格正定，且最小特征值严格按 scale^2 齐次缩放以保持约束 1。

    优先在均衡坐标下直接叠加齐次正定底线 `scale2_floor * I_6`（避开各向同性矩阵特征值重根导致的 eigh 反向 NaN），
    仅当检测到非正定异常时才回退至特征值截断修复。
    """
    sym = 0.5 * (cov + cov.transpose(-1, -2))
    inv_d = torch.tensor([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3], dtype=sym.dtype, device=sym.device)
    d_vec = torch.tensor([1.0, 1.0, 1.0, 1e3, 1e3, 1e3], dtype=sym.dtype, device=sym.device)
    sym_bal = sym * (d_vec[None, :, None] * d_vec[None, None, :])
    floor = torch.clamp(scale2_floor, min=1e-18)
    eye6 = torch.eye(6, dtype=sym.dtype, device=sym.device).unsqueeze(0)
    cand_bal = sym_bal + floor * eye6
    _, info = torch.linalg.cholesky_ex(cand_bal)
    if bool((info == 0).all()):
        out = cand_bal * (inv_d[None, :, None] * inv_d[None, None, :])
        return 0.5 * (out + out.transpose(-1, -2))
    eigvals, eigvecs = torch.linalg.eigh(sym_bal)
    eigvals = torch.clamp(eigvals, min=floor)
    bal_spd = (eigvecs * eigvals.unsqueeze(-2)) @ eigvecs.transpose(-1, -2)
    out = bal_spd * (inv_d[None, :, None] * inv_d[None, None, :])
    return 0.5 * (out + out.transpose(-1, -2))


def build_tcp_obs_system(
    phys: QuotientPhysicsTensors,
) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """将商空间观测与物理标尺统一转换至 TCP 中心均衡坐标密集张量（6D 为 d_obs=6，3D 为 d_obs=3）。

    返回 `(d_obs, y_tcp [b, d_obs], X_G_tcp [b, d_obs, r_valid], X_E_tcp [b, d_obs, d_e], Q_G1_tcp [b*d_obs, r1])`：
    - 3D 视图（`all_obs_3d`）：观测本就是 3D TCP 位置（mm），直接重排为 `(b, 3, ...)`；
    - 6D 视图（`all_obs_6d`）：对 `(b, 6)` 左坐标卡均衡量施加切空间一阶线性双射 `T_bal(p)` 转至 `[dp_tcp_mm, phi_mrad]`；
    - `Q_G1_tcp` 为 TCP 中心坐标系下 Zone-1 良态刚体子空间的精确标准正交基，用于严格锁死 G/R 刚体优先可辨识性。
    """
    b = phys.b
    r_valid = phys.valid_rank
    r1 = phys.well_rank
    d_e = phys.d_e_end
    if phys.all_obs_3d:
        d_obs = 3
        y_tcp = phys.y_work_norm.reshape(b, 3)
        xg_tcp = phys.X_G_red.reshape(b, 3, r_valid)
        xe_tcp = phys.X_E_bal_w.reshape(b, 3, d_e)
    elif phys.all_obs_6d:
        d_obs = 6
        p = phys.p_nom_sup_m  # (b, 3)
        y_l = phys.y_work_norm.reshape(b, 6)
        y_tcp = left_bal_to_tcp_bal_torch(y_l, p)

        xg_l = phys.X_G_red.reshape(b, 6, r_valid)
        if r_valid > 0:
            p_exp = p.unsqueeze(-1).expand(b, 3, r_valid)
            xg_dp = xg_l[:, :3, :] - torch.cross(p_exp, xg_l[:, 3:, :], dim=1)
            xg_tcp = torch.cat((xg_dp, xg_l[:, 3:, :]), dim=1)
        else:
            xg_tcp = xg_l

        xe_l = phys.X_E_bal_w.reshape(b, 6, d_e)
        p_exp_e = p.unsqueeze(-1).expand(b, 3, d_e)
        xe_dp = xe_l[:, :3, :] - torch.cross(p_exp_e, xe_l[:, 3:, :], dim=1)
        xe_tcp = torch.cat((xe_dp, xe_l[:, 3:, :]), dim=1)
    else:
        raise NotImplementedError("V10 当前支持全 6D 或全 3D 一致观测视图（与 full / missing_obs_q / missing_obs_q_rot 对齐）")

    if r1 > 0:
        xg1_flat = xg_tcp[:, :, :r1].reshape(b * d_obs, r1)
        q_g1, _ = torch.linalg.qr(xg1_flat, mode="reduced")
    else:
        q_g1 = torch.zeros((b * d_obs, 0), dtype=y_tcp.dtype, device=y_tcp.device)
    return d_obs, y_tcp, xg_tcp, xe_tcp, q_g1


def build_adjoint_tcp_mrad_torch(
    phys: "QuotientPhysicsTensors",
) -> tuple[torch.Tensor, torch.Tensor]:
    """构造 TCP 中心均衡坐标下的精确关节伴随雅可比算子（零参数，单位 [mm/mrad, mrad/mrad]）。

    返回：
    - `A_tcp_sup`：形状 `(b, d_obs, 6)`，将 6D 关节误差 (mrad) 映射至支持集 TCP 观测坐标（3D 为前 3 行，6D 为完整 6 行）；
    - `A_tcp_qry_u`：形状 `(M_cfg, 6, 6)`，将唯一查询构型的 6D 关节误差 (mrad) 映射至 6D TCP 均衡坐标。
    """
    dev = phys.A_adj_sup.device
    d6 = torch.tensor([1.0, 1.0, 1.0, 1e3, 1e3, 1e3], dtype=torch.float64, device=dev)
    b = phys.b
    m_cfg = phys.m_cfg
    d_obs = 3 if phys.all_obs_3d else 6

    a_sup_bal = (1e-3 * phys.A_adj_sup) * d6[None, :, None]  # (b, 6, 6)
    p_s = phys.p_nom_sup_m.unsqueeze(-1).expand(b, 3, 6)
    a_sup_tcp6 = torch.cat((a_sup_bal[:, :3, :] - torch.cross(p_s, a_sup_bal[:, 3:, :], dim=1), a_sup_bal[:, 3:, :]), dim=1)
    a_sup_obs = a_sup_tcp6[:, :d_obs, :]

    a_qry_bal = (1e-3 * phys.A_adj_qry_u) * d6[None, :, None]  # (M_cfg, 6, 6)
    p_q = phys.p_nom_qry_u_m.unsqueeze(-1).expand(m_cfg, 3, 6)
    a_qry_tcp6 = torch.cat((a_qry_bal[:, :3, :] - torch.cross(p_q, a_qry_bal[:, 3:, :], dim=1), a_qry_bal[:, 3:, :]), dim=1)
    return a_sup_obs, a_qry_tcp6


def _equilibrate_col_scales(mat: np.ndarray, floor_ratio: float = 0.20) -> np.ndarray:
    """尺度无关、3D 安全的弹性列均衡定标器（防止 3D 视图下腕部不可观列除以 1e-6 导致 6D 旋转分量百万倍爆炸）。"""
    n_rows = max(int(mat.shape[0]), 1)
    rms_col = np.linalg.norm(mat, axis=0) / math.sqrt(float(n_rows))
    pos = rms_col[rms_col > 1e-9]
    rms_ref = max(float(np.median(pos)), 1e-6) if len(pos) > 0 else 1e-6
    return np.maximum(rms_col, floor_ratio * rms_ref)


def project_zone1_orth_vec(v: torch.Tensor, u_z1: torch.Tensor) -> torch.Tensor:
    """将观测空间向量 v (N_obs,) 两步重正交投影至 Zone-1 良态刚体子空间正交补。"""
    if u_z1.shape[1] == 0:
        return v
    out = v - u_z1 @ (u_z1.T @ v)
    out = out - u_z1 @ (u_z1.T @ out)
    return out


def project_zone1_orth_mat(m: torch.Tensor, u_z1: torch.Tensor) -> torch.Tensor:
    """将矩阵 m (N_obs, K) 两步重正交投影至 Zone-1 良态刚体子空间正交补。"""
    if u_z1.shape[1] == 0:
        return m
    out = m - u_z1 @ (u_z1.T @ m)
    out = out - u_z1 @ (u_z1.T @ out)
    return out


# ==============================================================================
# 三、零参数混合拓扑几何原语（稀疏图、FPS 地标、混合谱字典）
# ==============================================================================

def _build_sparse_variogram_neighbors(pair_dist: np.ndarray, k_near: int = 20, m_far: int = 12) -> np.ndarray:
    """基于公共混合拓扑距离构造 O(U) 稀疏变差邻接索引 (U, K_sp)，兼顾短程近邻与长程分层台基。"""
    u = pair_dist.shape[0]
    k_tot = min(u, k_near + m_far)
    if u <= k_tot:
        return np.broadcast_to(np.arange(u, dtype=np.int64)[None, :], (u, u)).copy()
    order = np.argsort(pair_dist, axis=-1)  # (U, U)，首列为自身 0 距离
    near = order[:, :k_near]
    rem = order[:, k_near:]
    far_pos = np.linspace(0, rem.shape[1] - 1, num=m_far, dtype=np.int64)
    far = rem[:, far_pos]
    return np.concatenate((near, far), axis=-1).astype(np.int64)


def _build_knn_indices(dist_mat: np.ndarray, k: int) -> np.ndarray:
    """返回距离矩阵每行最近的 min(k, cols) 个列索引。"""
    cols = dist_mat.shape[1]
    k_eff = min(cols, k)
    order = np.argsort(dist_mat, axis=-1)[:, :k_eff]
    return order.astype(np.int64)


def _fps_landmarks_hybrid(pair_dist: np.ndarray, max_m: int = 40) -> np.ndarray:
    """基于混合拓扑距离的确定性最远点采样（FPS），返回诱导地标在唯一支持构型中的索引。"""
    u = pair_dist.shape[0]
    if u <= max_m:
        return np.arange(u, dtype=np.int64)
    # 以平均距离最小的中心构型作为确定性起点，保证排序完全可复现且不受任意编号影响
    start = int(np.argmin(np.mean(pair_dist, axis=-1)))
    chosen = [start]
    min_d = pair_dist[start].copy()
    for _ in range(1, max_m):
        nxt = int(np.argmax(min_d))
        chosen.append(nxt)
        min_d = np.minimum(min_d, pair_dist[nxt])
    return np.asarray(chosen, dtype=np.int64)


def _build_landmark_interp_weights(dist_to_lm: np.ndarray, k_interp: int = 8) -> np.ndarray:
    """构造每个构型到 M_ind 个 FPS 地标的稀疏局部核插值权重矩阵 (N, M_ind)，行和严格为 1。"""
    n, m = dist_to_lm.shape
    k_eff = min(m, k_interp)
    idx = np.argsort(dist_to_lm, axis=-1)[:, :k_eff]  # (N, k_eff)
    d_sel = np.take_along_axis(dist_to_lm, idx, axis=-1)
    # 自适应带宽为各点第 k_eff 近邻距离（防零下界 0.05），确保稀疏与高密度预算均平滑
    bw = np.maximum(d_sel[:, -1:], 0.05)
    w_loc = np.exp(-1.5 * ((d_sel / bw) ** 2))
    w_loc /= np.maximum(np.sum(w_loc, axis=-1, keepdims=True), 1e-12)
    W = np.zeros((n, m), dtype=np.float64)
    np.put_along_axis(W, idx, w_loc, axis=-1)
    return W


def _build_config_periodic_features(u_arr: np.ndarray, q_arr: np.ndarray, is_periodic: np.ndarray) -> np.ndarray:
    """构造 30 维混合拓扑无量纲构型特征 [u_bounded_or_0(6), cos(1q), sin(1q), cos(2q), sin(2q)]。

    对有限位轴保留相对行程 u_j；对整周轴屏蔽端点跳变的 u_j（置 0.5）以保持拓扑闭合，
    机械圆周谐波始终按物理整圈 2*pi 求值，严格零查询负载依赖。
    """
    u_safe = np.where(is_periodic[None, :], 0.5, u_arr)
    feats = [u_safe]
    for h in CONFIG_HARM_ORDERS:
        feats.append(np.cos(h * q_arr))
        feats.append(np.sin(h * q_arr))
    return np.concatenate(feats, axis=-1).astype(np.float64)  # (N, 30)


def _build_joint_spectral_1d_basis(u_arr: np.ndarray, q_arr: np.ndarray, is_periodic: np.ndarray) -> np.ndarray:
    """构造每轴 11 维（6 轴共 66 维）混合拓扑单轴物理谱字典（Legendre P1..P3 + 2*pi 圆周 1x..4x 谐波）。

    返回形状 (N, 6, 11)：
    - 索引 0..2：非周期光滑带（有限位轴为 Legendre P1, P2, P3；整周轴置 0 避免端点跳变）；
    - 索引 3..10：1x..4x 机械圆周谐波 [sin(hq), cos(hq)]（h=1..4）。
    """
    n = u_arr.shape[0]
    basis = np.zeros((n, 6, 11), dtype=np.float64)
    z = 2.0 * u_arr - 1.0  # [-1, 1]
    p1 = z
    p2 = 0.5 * (3.0 * (z ** 2) - 1.0)
    p3 = 0.5 * (5.0 * (z ** 3) - 3.0 * z)
    non_per = (~is_periodic).astype(np.float64)[None, :]
    basis[:, :, 0] = p1 * non_per
    basis[:, :, 1] = p2 * non_per
    basis[:, :, 2] = p3 * non_per
    col = 3
    for h in HARMONIC_ORDERS_DIAG:  # 1, 2, 3, 4
        basis[:, :, col] = np.sin(h * q_arr)
        basis[:, :, col + 1] = np.cos(h * q_arr)
        col += 2
    return basis


# ==============================================================================
# 四、隔离诊断张量容器与零参数 Pitman 商空间工作区容器
# ==============================================================================

@dataclass
class GRDiagTensors:
    """仅允许流入 G/R 神经分支的纯无量纲 PyTorch 诊断张量（零负载、零绝对尺度、零静态机型信息）。"""

    e_tilde: torch.Tensor                  # (b, 6)
    e_tilde_u: torch.Tensor                # (U, 6)
    obs_dim_mask: torch.Tensor             # (b, 6)
    repeat_dispersion_norm: torch.Tensor   # (U,)
    radial_tangential_energy: torch.Tensor # (b, 2)
    radial_tangential_u: torch.Tensor      # (U, 2)
    sup_unique_inv: torch.Tensor           # (b,) long
    u_sup: torch.Tensor                    # (b, 6)
    u_sup_unique: torch.Tensor             # (U, 6)
    u_qry_unique: torch.Tensor             # (M_cfg, 6)
    cfg_feat_sup_u: torch.Tensor           # (U, 30) 混合拓扑无量纲构型特征
    cfg_feat_qry_u: torch.Tensor           # (M_cfg, 30)
    pair_du: torch.Tensor                  # (U, U, 6)
    pair_hybrid_dist: torch.Tensor         # (U, U)
    qry_sup_hybrid_dist: torch.Tensor      # (M_cfg, U)
    qry_sup_du: torch.Tensor               # (M_cfg, U, 6)
    qry_sup_cos1: torch.Tensor             # (M_cfg, U, 6)
    qry_sup_sin1: torch.Tensor             # (M_cfg, U, 6)
    qry_sup_cos2: torch.Tensor             # (M_cfg, U, 6)
    qry_sup_sin2: torch.Tensor             # (M_cfg, U, 6)
    pair_cos_h: torch.Tensor               # (U, U, 6, 4)
    pair_sin_h: torch.Tensor               # (U, U, 6, 4)
    pair_semivariogram: torch.Tensor       # (U, U)
    pair_autocorr: torch.Tensor            # (U, U)
    band_power_ratio: torch.Tensor         # (6, 5)
    band_aliasing_cond: torch.Tensor       # (6, 5)
    svd_G_norm: torch.Tensor               # (42,)
    leverage_G_sup: torch.Tensor           # (b,)
    leverage_G_u: torch.Tensor             # (U,)
    budget_visibility_vec: torch.Tensor    # (5,)
    qry_knn_hybrid_dist: torch.Tensor      # (M_cfg, K_nn)
    dq_enc_norm: torch.Tensor | None       # (b, 6) 或 None
    dq_enc_norm_u: torch.Tensor | None     # (U, 6) 或 None
    sparse_nbr_idx: torch.Tensor           # (U, K_sp) long
    knn_sup_idx: torch.Tensor              # (U, K_g) long
    knn_qry_idx: torch.Tensor              # (M_cfg, K_g) long
    lm_indices: torch.Tensor               # (M_ind,) long
    lm_dist_mat: torch.Tensor              # (M_ind, M_ind)
    lm_interp_sup_u: torch.Tensor          # (U, M_ind)
    lm_interp_qry_u: torch.Tensor          # (M_cfg, M_ind)
    spec_1d_sup_u: torch.Tensor            # (U, 6, 11)
    spec_1d_qry_u: torch.Tensor            # (M_cfg, 6, 11)

    def to(self, device: torch.device | str) -> "GRDiagTensors":
        out = {}
        for k, v in self.__dict__.items():
            out[k] = v.to(device) if isinstance(v, torch.Tensor) else v
        return GRDiagTensors(**out)


@dataclass
class EDiagTensors:
    """仅允许流入弹性 E 与异方差神经分支的纯无量纲 PyTorch 诊断张量（零绝对 kg / N·m）。"""

    tau_tilde_sup: torch.Tensor              # (b, 6, 3)
    tau_tilde_qry: torch.Tensor              # (M_cond, 6, 3)
    svd_E_norm: torch.Tensor                 # (18,)
    principal_angle_cos_GE: torch.Tensor     # (6,)
    load_excitation_vec: torch.Tensor        # (4,)
    zero_torque_proximity_sup: torch.Tensor  # (b, 6)
    zero_torque_proximity_qry: torch.Tensor  # (M_cond, 6)
    leverage_joint_sup: torch.Tensor         # (b,)

    def to(self, device: torch.device | str) -> "EDiagTensors":
        return EDiagTensors(**{k: v.to(device) for k, v in self.__dict__.items()})


@dataclass
class QuotientPhysicsTensors:
    """零参数 Pitman 商空间物理算子与尺度锚点容器（严禁直接喂入任何可学习神经网络）。"""

    canonical_view: str
    has_dual_encoder: bool
    all_obs_6d: bool
    all_obs_3d: bool
    b: int
    u_cnt: int
    m_cfg: int
    m_cond: int
    n_obs: int
    well_rank: int
    valid_rank: int
    d_e_end: int                             # 单通道 24（18+6）；双编码器末端域 12（离轴轴承）

    # 商空间归一化观测与在线锚点（仅用于物理求解器与层 5 量纲恢复）
    scale_work: torch.Tensor                 # 标量 float64
    theta_G_init: torch.Tensor               # (42,) float64
    y_work_norm: torch.Tensor                # (N_obs,) float64（均衡度量下）
    y_work_tcp_dense: torch.Tensor           # (b, 6) float64（TCP 中心均衡坐标，3D 后 3 维填 0）
    D_metric_stacked: torch.Tensor           # (N_obs,) float64
    obs_dims: torch.Tensor                   # (b,) long
    sup_unique_inv: torch.Tensor             # (b,) long
    sup_unique_first_idx: torch.Tensor       # (U,) long
    query_indices: torch.Tensor              # (M_cond,) long

    # 刚体奇异坐标算子（Zone 1: [:well_rank] 零阻尼；Zone 2: [well_rank:valid_rank] 相对阻尼）
    u_g_z1: torch.Tensor                     # (N_obs, well_rank) float64
    X_G_red: torch.Tensor                    # (N_obs, valid_rank) float64，最大奇异值为 1
    Phi_G_red_qry: torch.Tensor              # (M_cond, 6, valid_rank) float64
    Phi_G_qry: torch.Tensor                  # (M_cond, 6, 42) float64
    V_g_red_div_s0: torch.Tensor             # (42, valid_rank) float64，delta_theta_G = V_g_red_div_s0 @ gamma_g

    # 列均衡广义弹性算子（单通道 24 维；双编码器末端域 12 维离轴）
    X_E_bal_w: torch.Tensor                  # (N_obs, d_e_end) float64
    Phi_E_bal_qry: torch.Tensor              # (M_cond, 6, d_e_end) float64

    # 伴随算子、名义 TCP 位置与观测投影（用于坐标变换与 3D 投影）
    A_adj_sup: torch.Tensor                  # (b, 6, 6) float64
    A_adj_sup_u: torch.Tensor                # (U, 6, 6) float64
    A_adj_qry: torch.Tensor                  # (M_cond, 6, 6) float64
    A_adj_qry_u: torch.Tensor                # (M_cfg, 6, 6) float64
    p_nom_sup_m: torch.Tensor                # (b, 3) float64
    p_nom_sup_u_m: torch.Tensor              # (U, 3) float64
    p_nom_qry_m: torch.Tensor                # (M_cond, 3) float64
    p_nom_qry_u_m: torch.Tensor              # (M_cfg, 3) float64
    H_obs_dense: torch.Tensor | None         # (b, 6, 6) 或 (b, 3, 6) 或 None

    # 双编码器关节域商空间通道（仅 full 视图非 None）
    dq0_init_rad: torch.Tensor | None        # (6,) float64
    dq_enc_work_norm: torch.Tensor | None    # (b, 6) float64（已去均值、乘 1000 转 mrad 再除 scale_work）
    tau_drv_bal_sup: torch.Tensor | None     # (b, 6) float64 列均衡驱动力矩
    tanh_drv_bal_sup: torch.Tensor | None    # (b, 6) float64 列均衡奇对称空程基
    Phi_E_jnt_bal_qry: torch.Tensor | None   # (M_cond, 6, 12) float64 [6 驱动, 6 空程]

    def to(self, device: torch.device | str) -> "QuotientPhysicsTensors":
        out = {}
        for k, v in self.__dict__.items():
            out[k] = v.to(device) if isinstance(v, torch.Tensor) else v
        return QuotientPhysicsTensors(**out)


@dataclass
class PreparedEpisodeV10:
    """层 1-3 完整隔离准备后的单任务数据包（供 GPU 训练与黑盒推理共用）。"""

    gr: GRDiagTensors
    eb: EDiagTensors
    phys: QuotientPhysicsTensors

    def to(self, device: torch.device | str) -> "PreparedEpisodeV10":
        return PreparedEpisodeV10(
            gr=self.gr.to(device),
            eb=self.eb.to(device),
            phys=self.phys.to(device),
        )


def prepare_quotient_workspace_v10(
    ops: PhysicsOperatorsV10,
    diag: NeuralDiagnosticsV10,
    *,
    eps_safe: float = 1e-24,
) -> PreparedEpisodeV10:
    """将层 2 物理算子与层 3 诊断包转化为零参数 Pitman 商空间张量包（严格隔离神经输入与物理算子）。"""
    if ops.d_e != 18:
        raise ValueError(f"V10 统一候选模型要求启用 18-DoF 完整柔顺基（include_offaxis_18=True），实际 d_e={ops.d_e}")

    b = ops.support_budget
    n_obs = len(ops.y_obs_stacked)
    w_d = ops.D_metric_stacked
    u_inv = diag.gr_branch.sup_unique_inv
    u_cnt = len(diag.gr_branch.u_sup_unique)
    m_cfg = len(ops.query_q)
    m_cond = len(ops.q_qry)

    # 唯一构型首次出现索引（用于取 A_adj_sup_u, p_nom_sup_u_m）
    first_idx = np.zeros((u_cnt,), dtype=np.int64)
    seen = np.zeros((u_cnt,), dtype=bool)
    for i in range(b):
        ui = int(u_inv[i])
        if not seen[ui]:
            first_idx[ui] = i
            seen[ui] = True

    # ------------------------------------------------------------------
    # 1. 刚体双段 SVD 奇异坐标构造（Zone 1 零阻尼，Zone 2 相对阻尼）
    # ------------------------------------------------------------------
    xg_w = ops.X_G_stacked * w_d[:, None]
    u_g, s_g, vt_g, well_rank, valid_rank = split_rigid_subspace_v10(xg_w)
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
        V_g_red_div_s0 = np.zeros((ops.d_g, 0), dtype=np.float64)
        Phi_G_red_qry = np.zeros((m_cond, 6, 0), dtype=np.float64)
    u_g_z1 = u_g[:, :well_rank] if well_rank > 0 else np.zeros((n_obs, 0), dtype=np.float64)

    # ------------------------------------------------------------------
    # 2. Pitman 商空间白化（区分单通道 vs. 双编码器全量视图）
    # ------------------------------------------------------------------
    has_dual = ops.dq_enc_sup is not None
    if has_dual:
        assert ops.dq_enc_sup is not None
        # 一阶伴随差分：y_end = y_tcp - H_S A_adj dq_enc
        y_end_list = []
        for i, (st, ed) in enumerate(ops.row_slices):
            a_dq = ops.H_obs_blocks[i] @ (ops.A_adj_sup[i] @ ops.dq_enc_sup[i])
            y_end_list.append(ops.y_obs_stacked[st:ed] - a_dq)
        y_end_w = np.concatenate(y_end_list, axis=0) * w_d

        if well_rank > 0:
            coeff_end = u_g_z1.T @ y_end_w
            theta_G_init = vt_g[:well_rank, :].T @ (coeff_end / s_g[:well_rank])
            y_work_raw = y_end_w - u_g_z1 @ coeff_end
            y_work_raw = y_work_raw - u_g_z1 @ (u_g_z1.T @ y_work_raw)
        else:
            theta_G_init = np.zeros((ops.d_g,), dtype=np.float64)
            y_work_raw = y_end_w.copy()

        dq0_init_rad = np.mean(ops.dq_enc_sup, axis=0)  # (6,)
        dq_centered_mrad = 1000.0 * (ops.dq_enc_sup - dq0_init_rad[None, :])  # (b, 6) mrad
        scale_work = float(
            np.sqrt(
                (float(np.dot(y_work_raw, y_work_raw)) + float(np.sum(dq_centered_mrad ** 2)))
                / float(n_obs + 6 * b)
                + eps_safe
            )
        )
        y_work_norm = y_work_raw / scale_work
        dq_enc_work_norm = dq_centered_mrad / scale_work

        # 末端域仅辨识 12 维轴承离轴倾覆柔顺；关节域直接辨识 6 维主轴驱动 + 6 维奇对称空程
        off_idx = list(OFFAXIS_E18_INDICES)
        drv_idx = list(DRIVE_E18_INDICES)
        xe_end_w = ops.X_E_stacked[:, off_idx] * w_d[:, None]  # (N_obs, 12)
        e_col_end = _equilibrate_col_scales(xe_end_w, floor_ratio=0.20)
        X_E_bal_w = xe_end_w / e_col_end[None, :]
        Phi_E_bal_qry = ops.Phi_E_qry[:, :, off_idx] / e_col_end[None, None, :]
        d_e_end = 12

        # 关节域 12 维广义弹性基（6 驱动力矩 + 6 奇对称 tanh）列均衡
        tau_drv_sup = ops.tau_3d_sup_scaled[:, :, 0]  # (b, 6)
        tau_peak = max(float(np.max(np.linalg.norm(ops.tau_3d_sup_scaled, axis=-1))), 1e-12)
        tanh_drv_sup = np.tanh(np.clip(tau_drv_sup / tau_peak, -1.0, 1.0) / ODD_BACKLASH_BETA_V10)  # (b, 6)
        c_drv = _equilibrate_col_scales(tau_drv_sup, floor_ratio=0.20)
        c_odd = _equilibrate_col_scales(tanh_drv_sup, floor_ratio=0.20)
        tau_drv_bal_sup = tau_drv_sup / c_drv[None, :]
        tanh_drv_bal_sup = tanh_drv_sup / c_odd[None, :]
        Phi_E_jnt_bal_qry = np.concatenate(
            (
                ops.Phi_E_qry[:, :, drv_idx] / c_drv[None, None, :],
                ops.Phi_E_odd_qry / c_odd[None, None, :],
            ),
            axis=-1,
        )  # (M_cond, 6, 12)
    else:
        y_w = ops.y_obs_stacked * w_d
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

        # 统一 24 维广义弹性基 [18 线性柔顺, 6 奇对称空程] 确定性 3D 安全列均衡
        xe_gen_w = np.hstack((ops.X_E_stacked, ops.X_E_odd_stacked)) * w_d[:, None]  # (N_obs, 24)
        phi_e_gen_qry = np.concatenate((ops.Phi_E_qry, ops.Phi_E_odd_qry), axis=-1)  # (M_cond, 6, 24)
        e_col_gen = _equilibrate_col_scales(xe_gen_w, floor_ratio=0.20)
        X_E_bal_w = xe_gen_w / e_col_gen[None, :]
        Phi_E_bal_qry = phi_e_gen_qry / e_col_gen[None, None, :]
        d_e_end = 24

        dq0_init_rad = None
        dq_enc_work_norm = None
        tau_drv_bal_sup = None
        tanh_drv_bal_sup = None
        Phi_E_jnt_bal_qry = None

    # 商空间观测转 TCP 中心均衡坐标 (b, 6)，3D 后 3 维填 0
    y_work_tcp_dense = np.zeros((b, 6), dtype=np.float64)
    for i, (st, ed) in enumerate(ops.row_slices):
        k_i = ed - st
        if k_i == 3:
            y_work_tcp_dense[i, :3] = y_work_norm[st:ed]
        else:
            phi_m = y_work_norm[st + 3 : ed]
            y_work_tcp_dense[i, :3] = y_work_norm[st : st + 3] - np.cross(ops.p_nom_sup_m[i], phi_m)
            y_work_tcp_dense[i, 3:] = phi_m

    # ------------------------------------------------------------------
    # 3. 零参数混合拓扑公共几何原语（严格仅依赖构型 q 与限位，零查询负载）
    # ------------------------------------------------------------------
    gr_np = diag.gr_branch
    eb_np = diag.e_branch
    q_sup_u = ops.q_sup[first_idx]
    u_sup_u = gr_np.u_sup_unique
    q_qry_u = ops.query_q
    u_qry_u = gr_np.u_qry_unique

    if ops.joint_limits_rad is not None and ops.joint_limits_rad.shape == (6, 2) and np.isfinite(ops.joint_limits_rad).all():
        spans = ops.joint_limits_rad[:, 1] - ops.joint_limits_rad[:, 0]
        is_periodic = spans >= (2.0 * np.pi - 1e-3)
    else:
        is_periodic = np.ones((6,), dtype=bool)

    qry_sup_hybrid_dist = compute_hybrid_joint_distance_matrix_v10(
        q_qry_u, q_sup_u, u_qry_u, u_sup_u, ops.joint_limits_rad
    )  # (M_cfg, U)
    qry_sup_du = np.abs(u_qry_u[:, None, :] - u_sup_u[None, :, :])
    dq_qs = q_qry_u[:, None, :] - q_sup_u[None, :, :]
    qry_sup_cos1, qry_sup_sin1 = np.cos(dq_qs), np.sin(dq_qs)
    qry_sup_cos2, qry_sup_sin2 = np.cos(2.0 * dq_qs), np.sin(2.0 * dq_qs)

    cfg_feat_sup_u = _build_config_periodic_features(u_sup_u, q_sup_u, is_periodic)
    cfg_feat_qry_u = _build_config_periodic_features(u_qry_u, q_qry_u, is_periodic)
    sparse_nbr_idx = _build_sparse_variogram_neighbors(gr_np.pair_hybrid_dist, k_near=20, m_far=12)
    knn_sup_idx = _build_knn_indices(gr_np.pair_hybrid_dist, k=16)
    knn_qry_idx = _build_knn_indices(qry_sup_hybrid_dist, k=16)

    lm_indices = _fps_landmarks_hybrid(gr_np.pair_hybrid_dist, max_m=40)
    lm_dist_mat = gr_np.pair_hybrid_dist[np.ix_(lm_indices, lm_indices)]
    lm_interp_sup_u = _build_landmark_interp_weights(gr_np.pair_hybrid_dist[:, lm_indices], k_interp=8)
    lm_interp_qry_u = _build_landmark_interp_weights(qry_sup_hybrid_dist[:, lm_indices], k_interp=8)

    spec_1d_sup_u = _build_joint_spectral_1d_basis(u_sup_u, q_sup_u, is_periodic)
    spec_1d_qry_u = _build_joint_spectral_1d_basis(u_qry_u, q_qry_u, is_periodic)

    # 聚合到唯一构型的无量纲节点统计（严格来自 GRDiagnosticsV10）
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

    dq_enc_norm_u: np.ndarray | None = None
    if gr_np.dq_enc_norm is not None:
        dq_enc_norm_u = np.zeros((u_cnt, 6), dtype=np.float64)
        np.add.at(dq_enc_norm_u, u_inv, gr_np.dq_enc_norm)
        dq_enc_norm_u /= np.maximum(cnt_u, 1.0)

    # 查询唯一构型的名义 TCP 位置与伴随算子
    q_first_idx = np.zeros((m_cfg,), dtype=np.int64)
    q_seen = np.zeros((m_cfg,), dtype=bool)
    for m_i in range(m_cond):
        ci = int(ops.query_indices[m_i])
        if not q_seen[ci]:
            q_first_idx[ci] = m_i
            q_seen[ci] = True
    p_nom_qry_u_m = ops.p_nom_qry_m[q_first_idx]
    A_adj_qry_u = ops.A_adj_qry[q_first_idx]

    # 神经网络诊断张量使用 float32（与 1e-13 精确不变的输入配合，GPU 极速且保持 1e-7 级严格等变）
    def _f32(arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(arr, dtype=np.float32))

    def _f64(arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(arr, dtype=np.float64))

    def _i64(arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(arr, dtype=np.int64))

    gr_t = GRDiagTensors(
        e_tilde=_f32(gr_np.e_tilde),
        e_tilde_u=_f32(e_tilde_u),
        obs_dim_mask=_f32(gr_np.obs_dim_mask),
        repeat_dispersion_norm=_f32(gr_np.repeat_dispersion_norm),
        radial_tangential_energy=_f32(gr_np.radial_tangential_energy),
        radial_tangential_u=_f32(rad_tan_u),
        sup_unique_inv=_i64(u_inv),
        u_sup=_f32(gr_np.u_sup),
        u_sup_unique=_f32(u_sup_u),
        u_qry_unique=_f32(u_qry_u),
        cfg_feat_sup_u=_f32(cfg_feat_sup_u),
        cfg_feat_qry_u=_f32(cfg_feat_qry_u),
        pair_du=_f32(gr_np.pair_du),
        pair_hybrid_dist=_f32(gr_np.pair_hybrid_dist),
        qry_sup_hybrid_dist=_f32(qry_sup_hybrid_dist),
        qry_sup_du=_f32(qry_sup_du),
        qry_sup_cos1=_f32(qry_sup_cos1),
        qry_sup_sin1=_f32(qry_sup_sin1),
        qry_sup_cos2=_f32(qry_sup_cos2),
        qry_sup_sin2=_f32(qry_sup_sin2),
        pair_cos_h=_f32(gr_np.pair_cos_h),
        pair_sin_h=_f32(gr_np.pair_sin_h),
        pair_semivariogram=_f32(gr_np.pair_semivariogram),
        pair_autocorr=_f32(gr_np.pair_autocorr),
        band_power_ratio=_f32(gr_np.band_power_ratio),
        band_aliasing_cond=_f32(gr_np.band_aliasing_cond),
        svd_G_norm=_f32(gr_np.svd_G_norm),
        leverage_G_sup=_f32(gr_np.leverage_G_sup),
        leverage_G_u=_f32(lev_g_u),
        budget_visibility_vec=_f32(gr_np.budget_visibility_vec),
        qry_knn_hybrid_dist=_f32(gr_np.qry_knn_hybrid_dist),
        dq_enc_norm=_f32(gr_np.dq_enc_norm) if gr_np.dq_enc_norm is not None else None,
        dq_enc_norm_u=_f32(dq_enc_norm_u) if dq_enc_norm_u is not None else None,
        sparse_nbr_idx=_i64(sparse_nbr_idx),
        knn_sup_idx=_i64(knn_sup_idx),
        knn_qry_idx=_i64(knn_qry_idx),
        lm_indices=_i64(lm_indices),
        lm_dist_mat=_f32(lm_dist_mat),
        lm_interp_sup_u=_f32(lm_interp_sup_u),
        lm_interp_qry_u=_f32(lm_interp_qry_u),
        spec_1d_sup_u=_f32(spec_1d_sup_u),
        spec_1d_qry_u=_f32(spec_1d_qry_u),
    )

    eb_t = EDiagTensors(
        tau_tilde_sup=_f32(eb_np.tau_tilde_sup),
        tau_tilde_qry=_f32(eb_np.tau_tilde_qry),
        svd_E_norm=_f32(eb_np.svd_E_norm),
        principal_angle_cos_GE=_f32(eb_np.principal_angle_cos_GE),
        load_excitation_vec=_f32(eb_np.load_excitation_vec),
        zero_torque_proximity_sup=_f32(eb_np.zero_torque_proximity_sup),
        zero_torque_proximity_qry=_f32(eb_np.zero_torque_proximity_qry),
        leverage_joint_sup=_f32(eb_np.leverage_joint_sup),
    )

    phys_t = QuotientPhysicsTensors(
        canonical_view=ops.canonical_view,
        has_dual_encoder=has_dual,
        all_obs_6d=ops.all_obs_6d,
        all_obs_3d=ops.all_obs_3d,
        b=b,
        u_cnt=u_cnt,
        m_cfg=m_cfg,
        m_cond=m_cond,
        n_obs=n_obs,
        well_rank=well_rank,
        valid_rank=valid_rank,
        d_e_end=d_e_end,
        scale_work=torch.tensor(scale_work, dtype=torch.float64),
        theta_G_init=_f64(theta_G_init),
        y_work_norm=_f64(y_work_norm),
        y_work_tcp_dense=_f64(y_work_tcp_dense),
        D_metric_stacked=_f64(w_d),
        obs_dims=_i64(ops.obs_dims),
        sup_unique_inv=_i64(u_inv),
        sup_unique_first_idx=_i64(first_idx),
        query_indices=_i64(ops.query_indices),
        u_g_z1=_f64(u_g_z1),
        X_G_red=_f64(X_G_red),
        Phi_G_red_qry=_f64(Phi_G_red_qry),
        Phi_G_qry=_f64(ops.Phi_G_qry),
        V_g_red_div_s0=_f64(V_g_red_div_s0),
        X_E_bal_w=_f64(X_E_bal_w),
        Phi_E_bal_qry=_f64(Phi_E_bal_qry),
        A_adj_sup=_f64(ops.A_adj_sup),
        A_adj_sup_u=_f64(ops.A_adj_sup[first_idx]),
        A_adj_qry=_f64(ops.A_adj_qry),
        A_adj_qry_u=_f64(A_adj_qry_u),
        p_nom_sup_m=_f64(ops.p_nom_sup_m),
        p_nom_sup_u_m=_f64(ops.p_nom_sup_m[first_idx]),
        p_nom_qry_m=_f64(ops.p_nom_qry_m),
        p_nom_qry_u_m=_f64(p_nom_qry_u_m),
        H_obs_dense=_f64(ops.H_obs_dense) if ops.H_obs_dense is not None else None,
        dq0_init_rad=_f64(dq0_init_rad) if dq0_init_rad is not None else None,
        dq_enc_work_norm=_f64(dq_enc_work_norm) if dq_enc_work_norm is not None else None,
        tau_drv_bal_sup=_f64(tau_drv_bal_sup) if tau_drv_bal_sup is not None else None,
        tanh_drv_bal_sup=_f64(tanh_drv_bal_sup) if tanh_drv_bal_sup is not None else None,
        Phi_E_jnt_bal_qry=_f64(Phi_E_jnt_bal_qry) if Phi_E_jnt_bal_qry is not None else None,
    )
    return PreparedEpisodeV10(gr=gr_t, eb=eb_t, phys=phys_t)


# ==============================================================================
# 五、五条路线统一输出容器、抽象基类与黑盒预测器封装
# ==============================================================================

@dataclass
class ModelForwardOutputV10:
    """V10 模型层 5 可微输出（所有张量均在物理左坐标卡 [mm, rad] 下，严格闭合）。"""

    y_hat: torch.Tensor              # (M_cond, 6) float64
    g_hat: torch.Tensor              # (M_cond, 6) float64
    e_hat: torch.Tensor              # (M_cond, 6) float64
    r_mean: torch.Tensor             # (M_cfg, 6) float64（按唯一构型，天然与负载无关）
    pred_cov: torch.Tensor           # (M_cond, 6, 6) float64 对称严格正定
    aux_reg_loss: torch.Tensor | None = None  # 仅允许用于 SE-PDDEQ 整步 Jacobian 稳定性正则（推理期忽略）


def restore_from_quotient_v10(
    phys: QuotientPhysicsTensors,
    *,
    gamma_g_end: torch.Tensor,             # (valid_rank,) 商空间刚体奇异增量
    theta_e_end: torch.Tensor,             # (d_e_end,) 商空间非负末端弹性参数
    r_end_cfg_left: torch.Tensor,          # (M_cfg, 6) 商空间末端残差均值（物理左坐标卡比例）
    cov_end_cond_left: torch.Tensor,       # (M_cond, 6, 6) 商空间末端协方差（物理左坐标卡比例）
    dq0_jnt_mrad: torch.Tensor | None = None,        # (6,) 商空间关节零偏增量 (mrad)
    theta_e_jnt: torch.Tensor | None = None,         # (12,) 商空间关节非负弹性参数
    r_jnt_cfg_mrad: torch.Tensor | None = None,      # (M_cfg, 6) 商空间关节残差 (mrad)
    cov_jnt_cond_mrad2: torch.Tensor | None = None,  # (M_cond, 6, 6) 商空间关节协方差 (mrad^2)
    zero_torque_cov_mult: torch.Tensor | None = None,  # (M_cond,) 查询过零齿隙偶然方差调制倍率 (>=0.5)
    aux_reg_loss: torch.Tensor | None = None,
) -> ModelForwardOutputV10:
    """层 5 统一量纲恢复与双通道精确合成（严格满足 y_hat == g_hat + e_hat + r_hat_cond 与正定性）。"""
    s = phys.scale_work
    s2 = s * s

    # 1) 末端域 G / E / R
    g_base = torch.einsum("qab,b->qa", phys.Phi_G_qry, phys.theta_G_init)
    if phys.valid_rank > 0:
        g_delta = s * torch.einsum("qak,k->qa", phys.Phi_G_red_qry, gamma_g_end)
    else:
        g_delta = torch.zeros_like(g_base)
    g_hat = g_base + g_delta
    e_hat = s * torch.einsum("qak,k->qa", phys.Phi_E_bal_qry, theta_e_end)
    r_mean = s * r_end_cfg_left
    pred_cov = s2 * cov_end_cond_left

    # 2) 若为双编码器 full 视图，精确叠加关节域推前量
    if phys.has_dual_encoder:
        assert phys.dq0_init_rad is not None and phys.Phi_E_jnt_bal_qry is not None
        g_jnt_init = torch.einsum("qab,b->qa", phys.A_adj_qry, phys.dq0_init_rad)
        if dq0_jnt_mrad is not None:
            g_jnt_delta = s * torch.einsum("qab,b->qa", 1e-3 * phys.A_adj_qry, dq0_jnt_mrad)
        else:
            g_jnt_delta = torch.zeros_like(g_jnt_init)
        g_hat = g_hat + g_jnt_init + g_jnt_delta

        if theta_e_jnt is not None:
            e_hat = e_hat + s * torch.einsum("qak,k->qa", phys.Phi_E_jnt_bal_qry, theta_e_jnt)
        if r_jnt_cfg_mrad is not None:
            r_mean = r_mean + s * torch.einsum("cab,cb->ca", 1e-3 * phys.A_adj_qry_u, r_jnt_cfg_mrad)
        if cov_jnt_cond_mrad2 is not None:
            a_mrad = 1e-3 * phys.A_adj_qry  # (M_cond, 6, 6)
            cov_jnt_push = a_mrad @ cov_jnt_cond_mrad2 @ a_mrad.transpose(-1, -2)
            pred_cov = pred_cov + s2 * cov_jnt_push

    # 3) 查询端过零齿隙偶然方差调制（严格不改变 G / E / R 均值，仅平滑调制总协方差）
    if zero_torque_cov_mult is not None:
        pred_cov = pred_cov * zero_torque_cov_mult[:, None, None]

    pred_cov = ensure_spd_6x6(pred_cov, scale2_floor=1e-8 * s2)
    r_cond = r_mean[phys.query_indices]
    y_hat = g_hat + e_hat + r_cond
    return ModelForwardOutputV10(
        y_hat=y_hat,
        g_hat=g_hat,
        e_hat=e_hat,
        r_mean=r_mean,
        pred_cov=pred_cov,
        aux_reg_loss=aux_reg_loss,
    )


class V10ModelBase(nn.Module):
    """V10 五条平行候选模型的统一抽象基类。"""

    route_name: str = "base"

    def neural_modules(self) -> tuple[nn.Module, ...]:
        """返回需接受 `verify_blacklist_isolation` 签名审计的所有可学习神经子模块。"""
        raise NotImplementedError

    def forward_episode(self, ep: PreparedEpisodeV10) -> ModelForwardOutputV10:
        """在零参数商空间数据包上执行可微端到端前向推断。"""
        raise NotImplementedError

    def count_parameters(self) -> int:
        """统计全部可训练神经网络参数量。"""
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))


class QuotientPredictorV10:
    """将任意 V10ModelBase 包装为严格符合黑盒契约 `UnifiedRequestV6 -> PredictionV10` 的预测器。"""

    def __init__(self, model: V10ModelBase, device: str | torch.device = "cpu") -> None:
        self.model = model.to(device)
        self.model.eval()
        self.device = torch.device(device)

    @torch.no_grad()
    def __call__(self, req: UnifiedRequestV6) -> PredictionV10:
        vreq = validate_request_v10(req)
        ops = build_physics_operators_v10(vreq, include_offaxis_18=True)
        diag = extract_neural_diagnostics_v10(ops)
        ep = prepare_quotient_workspace_v10(ops, diag).to(self.device)
        out = self.model.forward_episode(ep)
        pred = PredictionV10(
            y_hat=out.y_hat.detach().cpu().numpy().astype(np.float64),
            g_hat=out.g_hat.detach().cpu().numpy().astype(np.float64),
            e_hat=out.e_hat.detach().cpu().numpy().astype(np.float64),
            r_mean=out.r_mean.detach().cpu().numpy().astype(np.float64),
            config_indices=ops.query_indices.copy(),
            pred_cov=out.pred_cov.detach().cpu().numpy().astype(np.float64),
        )
        validate_prediction_v10(pred, req)
        return pred


__all__ = [
    "CONFIG_HARM_ORDERS",
    "DRIVE_E18_INDICES",
    "EDiagTensors",
    "GRDiagTensors",
    "ModelForwardOutputV10",
    "OFFAXIS_E18_INDICES",
    "PreparedEpisodeV10",
    "QuotientPhysicsTensors",
    "QuotientPredictorV10",
    "V10ModelBase",
    "build_adjoint_tcp_mrad_torch",
    "build_tcp_obs_system",
    "ensure_spd_6x6",
    "left_bal_to_tcp_bal_torch",
    "prepare_quotient_workspace_v10",
    "project_zone1_orth_mat",
    "project_zone1_orth_vec",
    "restore_from_quotient_v10",
    "safe_cholesky",
    "skew_torch",
    "solve_nnls_qp_diff",
    "tcp_bal_cov_to_left_phys_cov_torch",
    "tcp_bal_to_left_bal_torch",
    "tcp_bal_to_left_phys_torch",
]
