"""AO-LGP（摊销算子正交李代数高斯过程）核心数学求解引擎。

实现以下三大核心机制：
1. 算子正交投影李代数再生核希尔伯特空间（RKHS）核函数：
       K_{perp, a}(q, q') = K_{0,a}(q, q') - Psi_a(q) Psi_a(q')^T
   通过在机器人关节位形流形 Q_M 上的确定性拟蒙特卡洛（6D Halton）积分测度 nu_M 下施加
   正交条件 <F_{phys, a}, f_{R, a}>_{L^2(nu_M)} = 0 的高斯条件化实现。
2. 端到端一致的 6x6 伴随前推异方差广义信息矩阵求解器，具备站点级谱压缩缓存与精确非平稳后验协方差追踪。
3. 面向 (theta_G, theta_E) in R^{d_G} x R_+^{d_E} 的马氏柔度锥一致条件舒尔（Schur）修正：
       theta_G^* = theta_G^{unc} + Sigma_{GE} Sigma_{EE}^{-1} (P_{R_+}(theta_E^{unc}) - theta_E^{unc}),
   消除单负载或偏置负载工况下跨算子共线性引起的残差畸变。
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
import torch.nn.functional as F

from src.models.ger_phyj.basis import GEOMETRY_DIM, chart_exp_position_and_jacobian
from src.models.ger_phyj.solver import matern32_ard

_PRIMES_6D = (2, 3, 5, 7, 11, 13)


def halton_sequence_6d(n_points: int = 64, skip: int = 17) -> np.ndarray:
    """生成 (0, 1)^6 空间内的确定性低差异度 6D Halton 数值积分节点。

    用于在每台机器人的关节流形 Q_M = [q_min, q_max] 上定义严格归纳式、与查询集无关的
    勒贝格（Lebesgue）积分测度 nu_M。
    """
    pts = np.empty((n_points, 6), dtype=np.float64)
    for dim, base in enumerate(_PRIMES_6D):
        for i in range(n_points):
            idx = i + skip + 1
            f = 1.0
            r = 0.0
            while idx > 0:
                f /= float(base)
                r += f * (idx % base)
                idx //= base
            pts[i, dim] = r
    return pts


def build_operator_orthogonal_factors(
    X_nu: torch.Tensor,          # [M_nu, 6] 位于 [0, 1]^6 内的归一化积分节点
    F_nu: torch.Tensor,          # [M_nu, 6, d_p] 积分节点处的物理切空间灵敏度基
    chol_z_phys: torch.Tensor,   # [d_p, d_p] (theta_G, theta_{E,0}) 先验协方差的下三角 Cholesky 因子
    r_length: torch.Tensor,      # [6] ARD 各向异性核长度尺度
    ortho_lambda: torch.Tensor,  # [6] 各轴正谱正交化正则阻尼项
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """构建低秩正交投影因子 P_nu [6, M_nu, d_p] 以及 Gu-Wang 方差保持缩放系数 v_bar [6]。

    对于任意归一化位形集合 X [N, 6]：
        Psi_a(X) = K_0(X, X_nu; r_length) @ P_nu[a]   -> [6, N, d_p]
        K_{perp, a}(X_1, X_2) = K_0(X_1, X_2) - Psi_a(X_1) @ Psi_a(X_2)^T
        tilde_K_{perp, a}(X_1, X_2) = K_{perp, a}(X_1, X_2) / v_bar[a]，
    其中 v_bar[a] = mean_{u in X_nu}(1 - ||Psi_a(u)||^2) 用于恢复工作空间平均单位边缘方差
    （参见 Gu & Wang, 2018, Annals of Statistics），同时严格保持舒尔补半正定性与定理 1 正交性。
    """
    K_nunu = matern32_ard(X_nu, X_nu, r_length, same=True)  # [M_nu, M_nu]
    A = torch.matmul(F_nu.permute(1, 0, 2), chol_z_phys.unsqueeze(0))  # [6, M_nu, d_p]
    d_p = A.shape[-1]
    eye_p = torch.eye(d_p, dtype=torch.float64, device=X_nu.device).unsqueeze(0)

    KA = torch.matmul(K_nunu.unsqueeze(0), A)  # [6, M_nu, d_p]
    H = torch.matmul(A.transpose(-1, -2), KA)
    H = 0.5 * (H + H.transpose(-1, -2))

    tr_mean = (torch.diagonal(H, dim1=-2, dim2=-1).sum(dim=-1) / max(float(d_p), 1.0)).clamp_min(1e-8)
    reg = (ortho_lambda * tr_mean + 1e-8)[:, None, None] * eye_p
    L_H = torch.linalg.cholesky(H + reg)  # [6, d_p, d_p]

    P_nu_T = torch.linalg.solve_triangular(L_H, A.transpose(-1, -2), upper=False)
    P_nu = P_nu_T.transpose(-1, -2)  # [6, M_nu, d_p]

    # 计算积分节点处的投影因子 Psi(X_nu) = K_nunu @ P_nu = KA @ L_H^{-T}，形状为 [6, M_nu, d_p]
    psi_nu = torch.matmul(K_nunu.unsqueeze(0), P_nu)
    v_bar = (1.0 - (psi_nu * psi_nu).sum(dim=-1)).mean(dim=-1).clamp(min=0.20, max=1.0)  # [6]
    return X_nu, P_nu, v_bar


def eval_psi_factors(
    X: torch.Tensor,             # [N, 6]
    X_nu: torch.Tensor | None,   # [M_nu, 6] 或 None（当禁用正交核时）
    P_nu: torch.Tensor | None,   # [6, M_nu, d_p] 或 None
    r_length: torch.Tensor,      # [6]
) -> torch.Tensor | None:
    """在归一化关节位形 X 处计算低秩正交投影因子 Psi(X) [6, N, d_p]。"""
    if X_nu is None or P_nu is None:
        return None
    K_x_nu = matern32_ard(X, X_nu, r_length, same=False)  # [N, M_nu]
    return torch.matmul(K_x_nu.unsqueeze(0), P_nu)        # [6, N, d_p]


def _mahalanobis_cone_schur_projection(
    z_raw: torch.Tensor,       # [d] 无约束高斯最大后验（MAP）估计
    mu_z: torch.Tensor,        # [d] 先验均值
    chol_z: torch.Tensor,      # [d, d] 先验协方差的下三角 Cholesky 因子
    inv_root: torch.Tensor,    # [d, d] L_prec^{-1}，使得 P_post^{-1} = inv_root^T @ inv_root
    *,
    g_dim: int = GEOMETRY_DIM,
    enable_cone: bool = True,
    enable_schur: bool = True,
    tau: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """将弹性柔度参数 z[g_dim:] 投影至正锥 R_+^{d_E}，并对几何参数 z[:g_dim] 施加精确的马氏舒尔条件更新。

    在后验协方差 Sigma_{z,post} = C C^T（其中 C = chol_z @ inv_root^T）度量下，
    固定 z_E^+ = softplus_tau(z_E^{unc}) 将在 z_G 上诱导最小马氏距离条件均值修正：
        z_G^* = z_G^{unc} + Sigma_{GE} Sigma_{EE}^{-1} (z_E^+ - z_E^{unc})。
    """
    if not enable_cone or z_raw.shape[0] <= g_dim:
        u_eff = torch.linalg.solve_triangular(chol_z, (z_raw - mu_z).unsqueeze(-1), upper=False).squeeze(-1)
        return z_raw, u_eff

    z_g_unc = z_raw[:g_dim]
    z_e_unc = z_raw[g_dim:]
    # 向正柔度锥 R_+^{d_E} 执行平滑 C^infty 投影
    z_e_pos = F.softplus(z_e_unc / tau) * tau
    delta_e = z_e_pos - z_e_unc

    if enable_schur:
        # 后验协方差分解因子 C = chol_z @ inv_root^T -> Sigma_{z,post} = C @ C^T
        C = torch.matmul(chol_z, inv_root.transpose(-1, -2))  # [d, d]
        C_g = C[:g_dim, :]                                    # [g_dim, d]
        C_e = C[g_dim:, :]                                    # [d_e, d]
        d_e = z_e_unc.shape[0]
        eye_e = torch.eye(d_e, dtype=torch.float64, device=z_raw.device)
        Sigma_ge = torch.matmul(C_g, C_e.transpose(-1, -2))   # [g_dim, d_e]
        Sigma_ee = torch.matmul(C_e, C_e.transpose(-1, -2)) + 1e-8 * eye_e
        L_ee = torch.linalg.cholesky(0.5 * (Sigma_ee + Sigma_ee.T))
        alpha_e = torch.cholesky_solve(delta_e.unsqueeze(-1), L_ee, upper=False).squeeze(-1)
        z_g_star = z_g_unc + torch.matmul(Sigma_ge, alpha_e)
    else:
        z_g_star = z_g_unc

    z_map = torch.cat((z_g_star, z_e_pos), dim=0)
    u_eff = torch.linalg.solve_triangular(chol_z, (z_map - mu_z).unsqueeze(-1), upper=False).squeeze(-1)
    return z_map, u_eff


@dataclass
class AOLGPSolveResult:
    z_map: torch.Tensor             # [d] 后验物理参数估计
    g_hat: torch.Tensor             # [Q_rows, 6] 几何误差预测
    e_hat: torch.Tensor             # [Q_rows, 6] 弹性误差预测
    r_mean_norm: torch.Tensor       # [M, 6] 经 r_scale_eff 归一化的残差均值
    reduction: torch.Tensor         # [6, U, M]（full_axis_mode=True）或 [R_eff, M, 6]（False）方差缩减因子
    epistemic: torch.Tensor         # [d, M, 6] 经 r_scale_eff 归一化的参数认知因子
    r_scale_eff: torch.Tensor       # [6] 后验经验贝叶斯校准后的有效幅值尺度
    r_length: torch.Tensor          # [6] ARD 各向异性核长度尺度
    gamma_eb: torch.Tensor          # [2] 平动与转动经验贝叶斯乘子
    full_axis_mode: bool            # True 表示各轴解耦对角缩减 [6, U, M]；False 表示跨轴耦合缩减 [R_eff, M, 6]
    psi_qry: torch.Tensor | None    # [6, M, d_p] 查询点处的低秩正交投影因子
    k_diag_qry: torch.Tensor        # [M, 6] 精确非平稳先验核对角元 1 - ||Psi_qry||^2


@dataclass
class _CompressedSites:
    """与标量经验贝叶斯幅值乘子 gamma_eb 无关的站点级充分统计量缓存。"""
    configs: torch.Tensor           # [R_eff] 唯一位形长整型索引
    root_r_base: torch.Tensor       # [R_eff, 6] 未缩放基准尺度（r_scale=1）下的特征根因子
    data_r: torch.Tensor            # [R_eff, d+1]
    info_orth: torch.Tensor         # [d+1, d+1]
    U: int


class AOLGPSolver:
    """统一的算子正交与 6x6 伴随异方差李代数高斯过程求解器。"""

    def __init__(
        self,
        *,
        gn_steps: int = 3,
        eb_refine: bool = True,
        positive_e: bool = True,
        cone_schur: bool = True,
        joint_marginalize: bool = True,
    ):
        self.gn_steps = int(gn_steps)
        self.eb_refine = bool(eb_refine)
        self.positive_e = bool(positive_e)
        self.cone_schur = bool(cone_schur)
        self.joint_marginalize = bool(joint_marginalize)

    @staticmethod
    def _k_prior_diag(psi: torch.Tensor | None, n_pts: int, device: torch.device) -> torch.Tensor:
        """计算精确的非平稳先验核对角元 k_{perp, a}(q, q) = 1 - ||Psi_a(q)||^2 -> [N, 6]。"""
        if psi is None:
            return torch.ones((n_pts, 6), dtype=torch.float64, device=device)
        # psi 形状为 [6, N, d_p] -> 平方范数 [6, N] -> 转置为 [N, 6]
        diag = 1.0 - (psi * psi).sum(dim=-1).transpose(0, 1)
        return diag.clamp_min(1e-6)

    def _compress_sites(
        self,
        d_obs: torch.Tensor,     # [n, k]
        H_obs: torch.Tensor,     # [n, k, 6]
        row_cov: torch.Tensor,   # [n, k, k] SPD
        B_sup: torch.Tensor,     # [n, 6, d]
        inv_idx: torch.Tensor,   # [n] long
        U: int,
        chol_z: torch.Tensor,    # [d, d]
    ) -> _CompressedSites:
        """将 n 条任意秩异方差观测谱压缩为 R_eff <= 6*U 个站点充分统计量。"""
        n, k = d_obs.shape
        d = chol_z.shape[0]
        device = d_obs.device

        eye_k = torch.eye(k, dtype=torch.float64, device=device)
        L_row = torch.linalg.cholesky(0.5 * (row_cov + row_cov.transpose(-1, -2)) + 1e-14 * eye_k[None])
        HP = torch.matmul(H_obs, torch.matmul(B_sup, chol_z))            # [n, k, d]
        rhs = torch.cat((H_obs, d_obs.unsqueeze(-1), HP), dim=-1)        # [n, k, 6+1+d]
        W = torch.linalg.solve_triangular(L_row, rhs, upper=False)       # [n, k, 7+d]
        W_R = W[:, :, :6]                                                # [n, k, 6]
        W_Z = W[:, :, 6:]                                                # [n, k, d+1]

        G_site = torch.zeros((U, 6, 6), dtype=torch.float64, device=device)
        C_site = torch.zeros((U, 6, d + 1), dtype=torch.float64, device=device)
        G_site.index_add_(0, inv_idx, torch.matmul(W_R.transpose(-1, -2), W_R))
        C_site.index_add_(0, inv_idx, torch.matmul(W_R.transpose(-1, -2), W_Z))
        M_total = W_Z.reshape(-1, d + 1).T @ W_Z.reshape(-1, d + 1)

        G_site = 0.5 * (G_site + G_site.transpose(-1, -2))
        eigvals, eigvecs = torch.linalg.eigh(G_site)
        thresh = eigvals[:, -1:].clamp_min(1e-24) * 1e-10
        active = eigvals > thresh
        safe_ev = torch.where(active, eigvals.clamp_min(1e-24), torch.ones_like(eigvals))
        sqrt_ev = torch.where(active, torch.sqrt(safe_ev), torch.zeros_like(eigvals))
        inv_sqrt_ev = torch.where(active, 1.0 / torch.sqrt(safe_ev), torch.zeros_like(eigvals))

        Q_T = eigvecs.transpose(-1, -2)
        A_all = sqrt_ev.unsqueeze(-1) * Q_T                              # [U, 6, 6]
        Z_all = inv_sqrt_ev.unsqueeze(-1) * torch.matmul(Q_T, C_site)    # [U, 6, d+1]

        Z_proj_gram = torch.matmul(Z_all.transpose(-1, -2), Z_all).sum(dim=0)
        info_orth = M_total - Z_proj_gram

        mask_flat = active.reshape(-1)
        configs = torch.arange(U, device=device).repeat_interleave(6)[mask_flat]
        root_r_base = A_all.reshape(-1, 6)[mask_flat]
        data_r = Z_all.reshape(-1, d + 1)[mask_flat]
        return _CompressedSites(
            configs=configs,
            root_r_base=root_r_base,
            data_r=data_r,
            info_orth=info_orth,
            U=U,
        )

    def _solve_from_sites(
        self,
        sites: _CompressedSites,
        mu_z: torch.Tensor,             # [d]
        chol_z: torch.Tensor,           # [d, d]
        r_scale: torch.Tensor,          # [6]
        shared_var: torch.Tensor,       # [6]
        K0_uu: torch.Tensor,            # [U, U]
        K0_target: torch.Tensor | None, # [U, M_t] 或 None
        psi_sup: torch.Tensor | None,   # [6, U, d_p] 或 None
        psi_tgt: torch.Tensor | None,   # [6, M_t, d_p] 或 None
        *,
        g_dim: int = GEOMETRY_DIM,
        enforce_pos_e: bool = True,
    ):
        """基于预压缩的站点充分统计量求解联合算子正交高斯过程后验。"""
        d = mu_z.shape[0]
        device = mu_z.device
        configs = sites.configs
        R_eff = len(configs)
        root_r = sites.root_r_base * r_scale[None, :]  # [R_eff, 6]

        # 基础平稳空间协方差项：K_0[u_r, u_s] * (root_r @ root_r^T)
        K_sub = K0_uu[configs][:, configs]
        prior_mat = K_sub * (root_r @ root_r.T)

        # 减去算子正交低秩投影项 sum_{a=1}^6 M_a M_a^T（无需分配 [6, R_eff, R_eff] 大张量！）
        if psi_sup is not None:
            ortho_sub = torch.zeros_like(prior_mat)
            for a in range(6):
                psi_a_cfg = psi_sup[a, configs, :]               # [R_eff, d_p]
                m_a = root_r[:, a:a + 1] * psi_a_cfg             # [R_eff, d_p]
                ortho_sub = ortho_sub + torch.matmul(m_a, m_a.T)
            prior_mat = prior_mat - ortho_sub

        # 每个唯一位形共享的模型失配本底方差
        nuisance = sites.root_r_base * torch.sqrt(shared_var)[None, :]
        same_cfg = (configs[:, None] == configs[None, :]).to(torch.float64)
        prior_mat = prior_mat + same_cfg * (nuisance @ nuisance.T)
        prior_mat = 0.5 * (prior_mat + prior_mat.T) + (1.0 + 1e-9) * torch.eye(
            R_eff, dtype=torch.float64, device=device
        )

        F_chol = torch.linalg.cholesky(prior_mat)                           # [R_eff, R_eff]
        white = torch.linalg.solve_triangular(F_chol, sites.data_r, upper=False)  # [R_eff, d+1]
        info_gp = white.T @ white
        info = sites.info_orth + info_gp

        eye_d = torch.eye(d, dtype=torch.float64, device=device)
        prec = 0.5 * (info[1:, 1:] + info[1:, 1:].T) + eye_d
        L_prec = torch.linalg.cholesky(prec + 1e-10 * eye_d)
        inv_root = torch.linalg.solve_triangular(L_prec, eye_d, upper=False)
        u_map = inv_root.T @ (inv_root @ info[1:, 0])
        z_raw = mu_z + chol_z @ u_map

        z_map, u_eff = _mahalanobis_cone_schur_projection(
            z_raw,
            mu_z,
            chol_z,
            inv_root,
            g_dim=g_dim,
            enable_cone=(self.positive_e and enforce_pos_e and g_dim == GEOMETRY_DIM),
            enable_schur=self.cone_schur,
        )

        resid_w = white[:, 0] - white[:, 1:] @ u_eff                        # [R_eff]
        prec_inv = inv_root.T @ inv_root
        tr_gp = torch.einsum("ij,ji->", prec_inv, info_gp[1:, 1:])

        if K0_target is None:
            return z_map, u_eff, resid_w, tr_gp, float(R_eff), None, None, None

        M_t = K0_target.shape[1]
        if psi_sup is not None and psi_tgt is not None:
            # K_{perp, a}(Q_S, Q_tgt) = K0_target - Psi_S[a] @ Psi_T[a]^T -> [6, U, M_t]
            K_perp_tgt = K0_target.unsqueeze(0) - torch.matmul(psi_sup, psi_tgt.transpose(-1, -2))
            cross = K_perp_tgt[:, configs, :].permute(1, 2, 0) * root_r[:, None, :]  # [R_eff, M_t, 6]
        else:
            cross = K0_target[configs, :, None] * root_r[:, None, :]                 # [R_eff, M_t, 6]

        red = torch.linalg.solve_triangular(
            F_chol, cross.reshape(R_eff, M_t * 6), upper=False
        ).reshape(R_eff, M_t, 6)
        products = (white.T @ red.reshape(R_eff, M_t * 6)).reshape(d + 1, M_t, 6)
        r_mean_norm = products[0] - torch.einsum("d,dma->ma", u_eff, products[1:])
        epistemic = (inv_root @ products[1:].reshape(d, M_t * 6)).reshape(d, M_t, 6)
        return z_map, u_eff, resid_w, tr_gp, float(R_eff), r_mean_norm, red, epistemic

    def _fast_diag_ortho_step(
        self,
        y_obs: torch.Tensor,            # [n, 6]
        B_sup: torch.Tensor,            # [n, 6, d]
        inv_idx: torch.Tensor,          # [n] long
        counts: torch.Tensor,           # [U] float64
        mu_z: torch.Tensor,             # [d]
        chol_z: torch.Tensor,           # [d, d]
        r_scale: torch.Tensor,          # [6]
        shared_var: torch.Tensor,       # [6]
        row_var_diag: torch.Tensor,     # [6] 同方差对角行噪声方差
        K0_uu: torch.Tensor,            # [U, U]
        K0_uq: torch.Tensor | None,     # [U, M] 或 None
        psi_sup: torch.Tensor | None,   # [6, U, d_p] 或 None
        psi_qry: torch.Tensor | None,   # [6, M, d_p] 或 None
        *,
        g_dim: int = GEOMETRY_DIM,
        enforce_pos_e: bool = True,
    ):
        """当观测行协方差在 6 个坐标轴间呈对角解耦时的精确 O(6 U^3) 快速求解路径。"""
        d = mu_z.shape[0]
        U = counts.shape[0]
        device = y_obs.device

        d0 = y_obs - torch.einsum("nab,b->na", B_sup, mu_z)
        P_sup = torch.matmul(B_sup, chol_z)
        V = torch.cat((d0.unsqueeze(-1), P_sup), dim=-1)                    # [n, 6, d+1]

        sums = torch.zeros((U, 6, d + 1), dtype=torch.float64, device=device)
        sums.index_add_(0, inv_idx, V)
        means = sums / counts[:, None, None]

        dev = (V - means[inv_idx]) / torch.sqrt(row_var_diag)[None, :, None]
        dev_flat = dev.reshape(-1, d + 1)
        info_within = dev_flat.T @ dev_flat

        if psi_sup is not None:
            K_perp_uu = K0_uu.unsqueeze(0) - torch.matmul(psi_sup, psi_sup.transpose(-1, -2))  # [6, U, U]
        else:
            K_perp_uu = K0_uu.unsqueeze(0).expand(6, -1, -1)

        diag_extra = (
            shared_var[:, None]
            + row_var_diag[:, None] / counts[None, :]
            + 1e-9 * (r_scale * r_scale)[:, None]
        )
        V_mat = (r_scale * r_scale)[:, None, None] * K_perp_uu + torch.diag_embed(diag_extra)
        V_mat = 0.5 * (V_mat + V_mat.transpose(-1, -2))
        F_chol = torch.linalg.cholesky(V_mat)                               # [6, U, U]

        means_t = means.transpose(0, 1)                                     # [6, U, d+1]
        white = torch.linalg.solve_triangular(F_chol, means_t, upper=False)
        info_axes = torch.matmul(white.transpose(-1, -2), white)            # [6, d+1, d+1]
        info = info_within + info_axes.sum(dim=0)

        eye_d = torch.eye(d, dtype=torch.float64, device=device)
        prec = 0.5 * (info[1:, 1:] + info[1:, 1:].T) + eye_d
        L_prec = torch.linalg.cholesky(prec + 1e-10 * eye_d)
        inv_root = torch.linalg.solve_triangular(L_prec, eye_d, upper=False)
        u_map = inv_root.T @ (inv_root @ info[1:, 0])
        z_raw = mu_z + chol_z @ u_map

        z_map, u_eff = _mahalanobis_cone_schur_projection(
            z_raw,
            mu_z,
            chol_z,
            inv_root,
            g_dim=g_dim,
            enable_cone=(self.positive_e and enforce_pos_e and g_dim == GEOMETRY_DIM),
            enable_schur=self.cone_schur,
        )

        resid_w = white[:, :, 0] - torch.einsum("aud,d->au", white[:, :, 1:], u_eff)  # [6, U]
        prec_inv = inv_root.T @ inv_root
        tr_axes = torch.einsum("ij,aji->a", prec_inv, info_axes[:, 1:, 1:])           # [6]

        if K0_uq is None:
            return z_map, u_eff, resid_w, tr_axes, None, None, None

        if psi_sup is not None and psi_qry is not None:
            K_perp_uq = K0_uq.unsqueeze(0) - torch.matmul(psi_sup, psi_qry.transpose(-1, -2))  # [6, U, M]
        else:
            K_perp_uq = K0_uq.unsqueeze(0).expand(6, -1, -1)

        root = torch.linalg.solve_triangular(
            F_chol, r_scale[:, None, None] * K_perp_uq, upper=False
        )  # [6, U, M]
        products = torch.matmul(white.transpose(-1, -2), root)              # [6, d+1, M]
        prod_dm6 = products.permute(1, 2, 0)
        r_mean_norm = prod_dm6[0] - torch.einsum("d,dma->ma", u_eff, prod_dm6[1:])
        epistemic = torch.matmul(inv_root, prod_dm6[1:].reshape(d, -1)).reshape(d, -1, 6)
        return z_map, u_eff, resid_w, tr_axes, r_mean_norm, root, epistemic

    @staticmethod
    def _eb_scalar(
        ss: torch.Tensor,
        df: torch.Tensor,
        kappa: torch.Tensor,
        eb_strength: torch.Tensor,
        lo: float = 0.42,
        hi: float = 2.15,
    ) -> torch.Tensor:
        df_safe = df.clamp_min(1.0)
        ratio = (kappa + ss) / (kappa + df_safe)
        gamma2 = 1.0 + eb_strength * (ratio - 1.0)
        return torch.sqrt(torch.clamp(gamma2, lo * lo, hi * hi))

    def solve_unified(
        self,
        *,
        mode: str,
        B_sup: torch.Tensor,               # [n, 6, d]
        B_qry: torch.Tensor,               # [Q_rows, 6, d]
        X_sup_u: torch.Tensor,             # [U, 6]
        X_qry_u: torch.Tensor,             # [M, 6]
        inv_idx: torch.Tensor,             # [n] long
        counts: torch.Tensor,              # [U] float64
        prior: dict[str, torch.Tensor],
        rep_cov_sup_u: torch.Tensor | None = None,  # [U, 6, 6] 支撑位形集 Q_S 上的内禀异方差协方差（对角模式时为 None）
        y_obs: torch.Tensor | None = None,          # [n, 6] 适用于 full / no_load / no_physical / native 视图
        y_pos_mm: torch.Tensor | None = None,       # [n, 3] 适用于 no_orientation 仅位置视图
        p00_m: torch.Tensor | None = None,          # [n, 3] 适用于 no_orientation 的名义 TCP 位置
        e_unit_sup: torch.Tensor | None = None,     # [n, 6, 6] 适用于 no_load 潜旋量边缘化的单位负载弹性基
        X_nu: torch.Tensor | None = None,           # [M_nu, 6] K_perp 的数值积分节点
        P_nu: torch.Tensor | None = None,           # [6, M_nu, d_p] K_perp 的低秩投影因子
    ) -> AOLGPSolveResult:
        """横跨全部 5 种观测机制的单一统一贝叶斯推断求解入口。"""
        r_length = prior["r_length"]
        mu_z, chol_z = prior["mu_z"], prior["chol_z"]
        r_scale = prior["r_scale"]
        shared_var = prior["shared_var"]
        row_var = prior["row_var"]
        g_dim = int(prior.get("g_dim", GEOMETRY_DIM))
        enforce_pos_e = (g_dim == GEOMETRY_DIM)
        U = int(X_sup_u.shape[0])
        M = int(X_qry_u.shape[0])
        device = X_sup_u.device

        K0_uu = matern32_ard(X_sup_u, X_sup_u, r_length, same=True)
        K0_uq = matern32_ard(X_sup_u, X_qry_u, r_length, same=False)
        psi_sup = eval_psi_factors(X_sup_u, X_nu, P_nu, r_length)
        psi_qry = eval_psi_factors(X_qry_u, X_nu, P_nu, r_length)
        k_diag_qry = self._k_prior_diag(psi_qry, M, device)

        # 情形 A：对角行噪声快速求解路径（无运动学链视图，或 'full' 视图下的同方差消融 ab2）
        if mode in ("full", "no_physical", "native") and rep_cov_sup_u is None:
            assert y_obs is not None
            z_map, _, resid_w, tr_axes, r_mean_norm, root, epistemic = self._fast_diag_ortho_step(
                y_obs, B_sup, inv_idx, counts, mu_z, chol_z, r_scale, shared_var, row_var,
                K0_uu, None if self.eb_refine else K0_uq, psi_sup, psi_qry,
                g_dim=g_dim, enforce_pos_e=enforce_pos_e,
            )
            ss = torch.stack(((resid_w[:3] ** 2).sum(), (resid_w[3:] ** 2).sum()))
            df = torch.stack((3.0 * U - tr_axes[:3].sum(), 3.0 * U - tr_axes[3:].sum()))
            gamma_eb = self._eb_scalar(ss, df, prior["kappa"], prior["eb_strength"])
            r_scale_eff = r_scale * gamma_eb.repeat_interleave(3)
            if self.eb_refine:
                z_map, _, _, _, r_mean_norm, root, epistemic = self._fast_diag_ortho_step(
                    y_obs, B_sup, inv_idx, counts, mu_z, chol_z, r_scale_eff, shared_var, row_var,
                    K0_uu, K0_uq, psi_sup, psi_qry, g_dim=g_dim, enforce_pos_e=enforce_pos_e,
                )
            if not self.joint_marginalize:
                epistemic = torch.zeros_like(epistemic)
            return AOLGPSolveResult(
                z_map=z_map,
                g_hat=torch.einsum("qab,b->qa", B_qry[:, :, :g_dim], z_map[:g_dim]),
                e_hat=torch.einsum("qab,b->qa", B_qry[:, :, g_dim:], z_map[g_dim:]),
                r_mean_norm=r_mean_norm,
                reduction=root,
                epistemic=epistemic,
                r_scale_eff=r_scale_eff,
                r_length=r_length,
                gamma_eb=gamma_eb,
                full_axis_mode=True,
                psi_qry=psi_qry,
                k_diag_qry=k_diag_qry,
            )

        # 构建每个支撑样本行的内禀 6x6 观测协方差：Sigma_rep(q_i) + diag(row_var_disc)
        n = B_sup.shape[0]
        if rep_cov_sup_u is not None:
            base_row_cov6 = rep_cov_sup_u[inv_idx] + torch.diag(row_var)[None, :, :]
        else:
            base_row_cov6 = torch.diag(row_var)[None, :, :].expand(n, -1, -1)

        # 情形 B：面向 'full' 与 'no_load' 视图的统一 6x6 异方差求解路径
        if mode in ("full", "no_load"):
            assert y_obs is not None
            if mode == "no_load" and e_unit_sup is not None and prior.get("noload_row_sd") is not None:
                # 未知潜旋量的解析高斯边缘化：
                # Cov[L_E(q, w_i) theta_E | q_i] = L_{E,unit}(q_i) Omega_w L_{E,unit}(q_i)^T
                B_sd = e_unit_sup * prior["noload_row_sd"][None, None, :]
                row_cov = base_row_cov6 + torch.matmul(B_sd, B_sd.transpose(-1, -2))
            else:
                row_cov = base_row_cov6

            H_eye = torch.eye(6, dtype=torch.float64, device=device).expand(n, -1, -1)
            d0 = y_obs - torch.einsum("nab,b->na", B_sup, mu_z)
            sites = self._compress_sites(d0, H_eye, row_cov, B_sup, inv_idx, U, chol_z)

            z_map, _, resid_w, tr_gp, r_eff, r_mean_norm, red, epistemic = self._solve_from_sites(
                sites, mu_z, chol_z, r_scale, shared_var,
                K0_uu, None if self.eb_refine else K0_uq,
                psi_sup, None if self.eb_refine else psi_qry,
                g_dim=g_dim, enforce_pos_e=enforce_pos_e,
            )
            ss_all = (resid_w ** 2).sum()
            df_all = torch.tensor(r_eff, dtype=torch.float64, device=device) - tr_gp
            gamma_s = self._eb_scalar(
                ss_all, df_all, prior["kappa"][0], prior["eb_strength"][0],
                lo=0.48 if mode == "no_load" else 0.42,
                hi=2.05,
            )
            gamma_eb = torch.stack((gamma_s, gamma_s))
            r_scale_eff = r_scale * gamma_eb.repeat_interleave(3)

            if self.eb_refine:
                z_map, _, _, _, _, r_mean_norm, red, epistemic = self._solve_from_sites(
                    sites, mu_z, chol_z, r_scale_eff, shared_var,
                    K0_uu, K0_uq, psi_sup, psi_qry,
                    g_dim=g_dim, enforce_pos_e=enforce_pos_e,
                )
            if not self.joint_marginalize:
                epistemic = torch.zeros_like(epistemic)

            return AOLGPSolveResult(
                z_map=z_map,
                g_hat=torch.einsum("qab,b->qa", B_qry[:, :, :g_dim], z_map[:g_dim]),
                e_hat=torch.einsum("qab,b->qa", B_qry[:, :, g_dim:], z_map[g_dim:]),
                r_mean_norm=r_mean_norm,
                reduction=red,
                epistemic=epistemic,
                r_scale_eff=r_scale_eff,
                r_length=r_length,
                gamma_eb=gamma_eb,
                full_axis_mode=False,
                psi_qry=psi_qry,
                k_diag_qry=k_diag_qry,
            )

        # 情形 C：面向 'no_orientation' 姿态删失观测的迭代式拉普拉斯-高斯-牛顿非线性 SE(3) 流形投影求解路径
        if mode == "no_orientation":
            assert y_pos_mm is not None and p00_m is not None
            damping = prior["gn_damping"]
            z_cur = mu_z
            r_sup_cur = torch.zeros((U, 6), dtype=torch.float64, device=device)
            sites_last: _CompressedSites | None = None

            for step in range(self.gn_steps):
                xi_sup = torch.einsum("nab,b->na", B_sup, z_cur) + r_sup_cur[inv_idx]
                pos_pred, H = chart_exp_position_and_jacobian(xi_sup, p00_m)  # [n, 3], [n, 3, 6]
                lin_shift = torch.einsum("nab,b->na", B_sup, z_cur - mu_z) + r_sup_cur[inv_idx]
                d_tilde = (y_pos_mm - pos_pred) + torch.einsum("nka,na->nk", H, lin_shift)
                # 完整 6x6 异方差协方差 Sigma_rep(q_i) 向 3D 位置空间的精确 3x3 雅可比前推：
                row_cov3 = torch.matmul(torch.matmul(H, base_row_cov6), H.transpose(-1, -2))

                is_last = (step == self.gn_steps - 1)
                sites = self._compress_sites(d_tilde, H, row_cov3, B_sup, inv_idx, U, chol_z)
                if is_last:
                    sites_last = sites
                    K_t = None if self.eb_refine else K0_uq
                    psi_t = None if self.eb_refine else psi_qry
                else:
                    K_t = K0_uu
                    psi_t = psi_sup

                z_new, _, resid_w, tr_gp, r_eff, r_mean_norm, red, epistemic = self._solve_from_sites(
                    sites, mu_z, chol_z, r_scale, shared_var,
                    K0_uu, K_t, psi_sup, psi_t,
                    g_dim=g_dim, enforce_pos_e=enforce_pos_e,
                )
                if not is_last:
                    z_cur = (1.0 - damping) * z_cur + damping * z_new
                    r_sup_new = r_mean_norm * r_scale[None, :]
                    r_sup_cur = (1.0 - damping) * r_sup_cur + damping * r_sup_new
                else:
                    z_cur = z_new

            assert sites_last is not None
            ss_all = (resid_w ** 2).sum()
            df_all = torch.tensor(r_eff, dtype=torch.float64, device=device) - tr_gp
            gamma_t = self._eb_scalar(ss_all, df_all, prior["kappa"][0], prior["eb_strength"][0], lo=0.45, hi=2.0)
            gamma_eb = torch.stack((gamma_t, torch.ones_like(gamma_t)))
            r_scale_eff = r_scale * gamma_eb.repeat_interleave(3)

            if self.eb_refine:
                z_cur, _, _, _, _, r_mean_norm, red, epistemic = self._solve_from_sites(
                    sites_last, mu_z, chol_z, r_scale_eff, shared_var,
                    K0_uu, K0_uq, psi_sup, psi_qry,
                    g_dim=g_dim, enforce_pos_e=enforce_pos_e,
                )
            if not self.joint_marginalize:
                epistemic = torch.zeros_like(epistemic)

            return AOLGPSolveResult(
                z_map=z_cur,
                g_hat=torch.einsum("qab,b->qa", B_qry[:, :, :g_dim], z_cur[:g_dim]),
                e_hat=torch.einsum("qab,b->qa", B_qry[:, :, g_dim:], z_cur[g_dim:]),
                r_mean_norm=r_mean_norm,
                reduction=red,
                epistemic=epistemic,
                r_scale_eff=r_scale_eff,
                r_length=r_length,
                gamma_eb=gamma_eb,
                full_axis_mode=False,
                psi_qry=psi_qry,
                k_diag_qry=k_diag_qry,
            )

        raise ValueError(f"Unsupported AO-LGP observation mode: {mode!r}")
