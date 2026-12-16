"""模块 3 与模块 4：可微展开联合高斯-牛顿（Gauss-Newton）GP 求解器与在线经验贝叶斯（Online EB）。"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from .basis import GEOMETRY_DIM, chart_exp_position_and_jacobian


@dataclass
class SolveResult:
    z_map: torch.Tensor            # [d]
    g_hat: torch.Tensor            # [Q_rows, 6]
    e_hat: torch.Tensor            # [Q_rows, 6]
    r_mean_norm: torch.Tensor      # [M, 6]，按有效尺度 r_scale 归一化（任务 A）
    reduction: torch.Tensor        # [6, U, M] 或 [R_eff, M, 6]，已归一化
    epistemic: torch.Tensor        # [d, M, 6]，已归一化
    r_scale_eff: torch.Tensor      # [6]，经在线经验贝叶斯（Online EB）校准后的有效尺度
    r_length: torch.Tensor         # [6]，ARD 核长度尺度
    eta: float
    gamma_eb: torch.Tensor         # [2]，（平移、旋转）在线经验贝叶斯缩放乘子
    full_axis_mode: bool           # True 表示 reduction 形状为 [6, U, M]，False 表示形状为 [R_eff, M, 6]


def matern32_ard(a: torch.Tensor, b: torch.Tensor, length: torch.Tensor, *, same: bool = False) -> torch.Tensor:
    """在零距离 d=0 处无 NaN 梯度奇异的可微 6D ARD Matern 3/2 空间相关矩阵。"""
    xa = a / length[None, :]
    xb = b / length[None, :]
    diff = xa[:, None, :] - xb[None, :, :]
    sq = (diff * diff).sum(dim=-1)
    if same:
        eye = torch.eye(len(a), dtype=torch.bool, device=a.device)
        safe_sq = torch.where(eye, torch.ones_like(sq), sq.clamp_min(1e-24))
        dist = torch.sqrt(safe_sq)
        u = math.sqrt(3.0) * dist
        k = (1.0 + u) * torch.exp(-u)
        return torch.where(eye, torch.ones_like(k), k)
    dist = torch.sqrt(sq.clamp_min(1e-24))
    u = math.sqrt(3.0) * dist
    return (1.0 + u) * torch.exp(-u)


def _soft_positive_elastic(z: torch.Tensor, tau: float = 1e-3) -> torch.Tensor:
    """施加于柔顺度参数 z[42:] 上的平滑物理非负约束。"""
    if z.shape[0] <= GEOMETRY_DIM:
        return z
    g_part = z[:GEOMETRY_DIM]
    e_part = F.softplus(z[GEOMETRY_DIM:] / tau) * tau
    return torch.cat((g_part, e_part), dim=0)


class JointGPSolver:
    """融合展开高斯-牛顿（Unrolled GN）与在线经验贝叶斯（Online EB）的可微联合高斯场推断求解器。"""

    def __init__(
        self,
        eta: float = 0.3,
        gn_steps: int = 3,
        eb_refine: bool = True,
        positive_e: bool = True,
        joint_marginalize: bool = True,
    ):
        self.eta = float(eta)
        self.gn_steps = int(gn_steps)
        self.eb_refine = bool(eb_refine)
        self.positive_e = bool(positive_e)
        self.joint_marginalize = bool(joint_marginalize)

    def _full_step(
        self,
        y_obs: torch.Tensor,       # [n, 6]
        B_sup: torch.Tensor,       # [n, 6, d]
        inv_idx: torch.Tensor,     # [n] long
        counts: torch.Tensor,      # [U] float64
        mu_z: torch.Tensor,        # [d]
        chol_z: torch.Tensor,      # [d, d]
        r_scale: torch.Tensor,     # [6]
        shared_var: torch.Tensor,  # [6]
        row_var: torch.Tensor,     # [6]
        K_uu: torch.Tensor,        # [U, U]
        K_uq: torch.Tensor | None, # [U, M] 或 None
        *,
        g_dim: int = GEOMETRY_DIM,
        enforce_pos_e: bool = True,
    ):
        d = mu_z.shape[0]
        U = counts.shape[0]
        device = y_obs.device

        # 围绕先验均值 mu_z 中心化；通过 chol_z 投影设计矩阵
        d0 = y_obs - torch.einsum("nab,b->na", B_sup, mu_z)        # [n, 6]
        P_sup = torch.matmul(B_sup, chol_z)                        # [n, 6, d]
        V = torch.cat((d0.unsqueeze(-1), P_sup), dim=-1)           # [n, 6, d+1]

        # 唯一关节构型均值聚合
        sums = torch.zeros((U, 6, d + 1), dtype=torch.float64, device=device)
        sums.index_add_(0, inv_idx, V)
        means = sums / counts[:, None, None]                       # [U, 6, d+1]

        # 构型内负载对比项（消去残差场 R 与几何项 G，从而干净地分离出弹性项 E）
        dev = (V - means[inv_idx]) / torch.sqrt(row_var)[None, :, None]
        dev_flat = dev.reshape(-1, d + 1)
        info_within = dev_flat.T @ dev_flat                        # [d+1, d+1]

        # 跨全部 6 个坐标轴的批量 Cholesky 分解：[6, U, U]
        eye_u = torch.eye(U, dtype=torch.float64, device=device)
        diag_extra = (shared_var[:, None] + row_var[:, None] / counts[None, :]
                      + 1e-10 * (r_scale * r_scale)[:, None])      # [6, U]
        V_mat = (r_scale * r_scale)[:, None, None] * K_uu[None] + torch.diag_embed(diag_extra)
        F_chol = torch.linalg.cholesky(V_mat)                      # [6, U, U]

        # 对构型均值进行白化变换：means_t [6, U, d+1]
        means_t = means.transpose(0, 1)
        white = torch.linalg.solve_triangular(F_chol, means_t, upper=False)  # [6, U, d+1]
        info_axes = torch.matmul(white.transpose(-1, -2), white)   # [6, d+1, d+1]
        info = info_within + info_axes.sum(dim=0)                  # [d+1, d+1]

        eye_d = torch.eye(d, dtype=torch.float64, device=device)
        prec = info[1:, 1:] + eye_d
        L_prec = torch.linalg.cholesky(prec)
        inv_root = torch.linalg.solve_triangular(L_prec, eye_d, upper=False)  # prec^-1 = inv_root^T @ inv_root
        u_map = inv_root.T @ (inv_root @ info[1:, 0])
        z_raw = mu_z + chol_z @ u_map
        if self.positive_e and enforce_pos_e and g_dim == GEOMETRY_DIM and z_raw.shape[0] > GEOMETRY_DIM:
            z_map = _soft_positive_elastic(z_raw)
            u_eff = torch.linalg.solve_triangular(chol_z, (z_map - mu_z).unsqueeze(-1), upper=False).squeeze(-1)
        else:
            z_map = z_raw
            u_eff = u_map

        # 用于在线经验贝叶斯的精确白化残差与有效自由度
        resid_w = white[:, :, 0] - torch.einsum("aud,d->au", white[:, :, 1:], u_eff)  # [6, U]
        prec_inv = inv_root.T @ inv_root
        # 计算各坐标轴 a 的迹 tr(prec^-1 @ info_axes[a, 1:, 1:])
        tr_axes = torch.einsum("ij,aji->a", prec_inv, info_axes[:, 1:, 1:])  # [6]

        if K_uq is None:
            return z_map, u_eff, resid_w, tr_axes, None, None, None

        # 归一化查询集 GP 方差缩减项与认知不确定性修正项
        root = torch.linalg.solve_triangular(
            F_chol, r_scale[:, None, None] * K_uq[None], upper=False
        )  # [6, U, M]
        products = torch.matmul(white.transpose(-1, -2), root)  # [6, d+1, M]
        # 转置为 [d+1, M, 6]
        prod_dm6 = products.permute(1, 2, 0)
        r_mean_norm = prod_dm6[0] - torch.einsum("d,dma->ma", u_eff, prod_dm6[1:])  # [M, 6]
        epistemic = torch.matmul(inv_root, prod_dm6[1:].reshape(d, -1)).reshape(d, -1, 6)
        return z_map, u_eff, resid_w, tr_axes, r_mean_norm, root, epistemic

    def _compute_eb_gamma(
        self,
        resid_w: torch.Tensor,   # [6, U] 或 [R_eff]
        tr_axes: torch.Tensor,   # [6] 或 [2]
        n_obs_group: torch.Tensor,  # [2]
        kappa: torch.Tensor,     # [2]
        eb_strength: torch.Tensor,  # [2]
    ) -> torch.Tensor:
        if resid_w.ndim == 2:
            ss = torch.stack(((resid_w[:3] ** 2).sum(), (resid_w[3:] ** 2).sum()))
            df = torch.stack((n_obs_group[0] - tr_axes[:3].sum(), n_obs_group[1] - tr_axes[3:].sum()))
        else:
            ss = resid_w  # 已为形状 [2]
            df = n_obs_group - tr_axes
        df = df.clamp_min(1.0)
        raw_ratio = (kappa + ss) / (kappa + df)
        gamma2 = 1.0 + eb_strength * (raw_ratio - 1.0)
        return torch.sqrt(torch.clamp(gamma2, 0.40 ** 2, 2.20 ** 2))

    def solve_full(
        self,
        y_obs: torch.Tensor,       # [n, 6]
        B_sup: torch.Tensor,       # [n, 6, d]
        B_qry: torch.Tensor,       # [Q_rows, 6, d]
        X_sup_u: torch.Tensor,     # [U, 6]，按关节跨度归一化
        X_qry_u: torch.Tensor,     # [M, 6]，按关节跨度归一化
        inv_idx: torch.Tensor,     # [n] long
        counts: torch.Tensor,      # [U] float64
        prior: dict[str, torch.Tensor],
    ) -> SolveResult:
        r_length = prior["r_length"]
        K_uu = matern32_ard(X_sup_u, X_sup_u, r_length, same=True)
        K_uq = matern32_ard(X_sup_u, X_qry_u, r_length, same=False)

        mu_z, chol_z = prior["mu_z"], prior["chol_z"]
        r_scale = prior["r_scale"]
        shared_var, row_var = prior["shared_var"], prior["row_var"]
        g_dim = int(prior.get("g_dim", GEOMETRY_DIM))
        enforce_pos_e = (g_dim == GEOMETRY_DIM)
        U = float(counts.shape[0])

        # 第 1 步求解：使用图超先验预测的初始幅度尺度
        z_map, u_map, resid_w, tr_axes, r_mean_norm, root, epistemic = self._full_step(
            y_obs, B_sup, inv_idx, counts, mu_z, chol_z, r_scale, shared_var, row_var,
            K_uu, None if self.eb_refine else K_uq, g_dim=g_dim, enforce_pos_e=enforce_pos_e,
        )

        # 在线经验贝叶斯幅度校准
        n_grp = torch.tensor([3.0 * U, 3.0 * U], dtype=torch.float64, device=y_obs.device)
        gamma_eb = self._compute_eb_gamma(resid_w, tr_axes, n_grp, prior["kappa"], prior["eb_strength"])
        r_scale_eff = r_scale * gamma_eb.repeat_interleave(3)

        if self.eb_refine:
            z_map, u_map, _, _, r_mean_norm, root, epistemic = self._full_step(
                y_obs, B_sup, inv_idx, counts, mu_z, chol_z, r_scale_eff, shared_var, row_var,
                K_uu, K_uq, g_dim=g_dim, enforce_pos_e=enforce_pos_e,
            )

        if not self.joint_marginalize:
            epistemic = torch.zeros_like(epistemic)

        g_hat = torch.einsum("qab,b->qa", B_qry[:, :, :g_dim], z_map[:g_dim])
        e_hat = torch.einsum("qab,b->qa", B_qry[:, :, g_dim:], z_map[g_dim:])
        return SolveResult(
            z_map=z_map,
            g_hat=g_hat,
            e_hat=e_hat,
            r_mean_norm=r_mean_norm,
            reduction=root,
            epistemic=epistemic,
            r_scale_eff=r_scale_eff,
            r_length=r_length,
            eta=self.eta,
            gamma_eb=gamma_eb,
            full_axis_mode=True,
        )

    def _partial_step(
        self,
        d_obs: torch.Tensor,        # [n, k]（仅位置观测时 k=3，各向异性 no_load 时 k=6）
        H_obs: torch.Tensor,        # [n, k, 6]
        row_cov: torch.Tensor,      # [n, k, k] 对称正定（SPD）逐行噪声协方差
        B_sup: torch.Tensor,        # [n, 6, d]
        inv_idx: torch.Tensor,      # [n] long
        U: int,
        mu_z: torch.Tensor,         # [d]
        chol_z: torch.Tensor,       # [d, d]
        r_scale: torch.Tensor,      # [6]
        shared_var: torch.Tensor,   # [6]
        K_uu: torch.Tensor,         # [U, U]
        K_target: torch.Tensor,     # [U, M_t]
        *,
        g_dim: int = GEOMETRY_DIM,
        enforce_pos_e: bool = True,
    ):
        """向量化批量站点压缩的部分观测联合 GP 求解（零 Python 循环）。"""
        n, k = d_obs.shape
        d = mu_z.shape[0]
        device = d_obs.device

        # 按 chol(row_cov) 对每行进行白化：[n, k, k]
        eye_k = torch.eye(k, dtype=torch.float64, device=device)
        L_row = torch.linalg.cholesky(row_cov + 1e-12 * eye_k[None])
        H_scaled = H_obs * r_scale[None, None, :]                           # [n, k, 6]
        HP = torch.matmul(H_obs, torch.matmul(B_sup, chol_z))               # [n, k, d]
        rhs_mat = torch.cat((H_scaled, d_obs.unsqueeze(-1), HP), dim=-1)    # [n, k, 6+1+d]
        W = torch.linalg.solve_triangular(L_row, rhs_mat, upper=False)      # [n, k, 7+d]
        W_R = W[:, :, :6]                                                   # [n, k, 6]
        W_Z = W[:, :, 6:]                                                   # [n, k, d+1]

        # 利用 index_add_ 累加精确站点充分统计量
        G_site = torch.zeros((U, 6, 6), dtype=torch.float64, device=device)
        C_site = torch.zeros((U, 6, d + 1), dtype=torch.float64, device=device)
        G_site.index_add_(0, inv_idx, torch.matmul(W_R.transpose(-1, -2), W_R))
        C_site.index_add_(0, inv_idx, torch.matmul(W_R.transpose(-1, -2), W_Z))
        M_total = (W_Z.reshape(-1, d + 1).T @ W_Z.reshape(-1, d + 1))       # [d+1, d+1]

        # 对称化并对 [U, 6, 6] 执行批量特征分解
        G_site = 0.5 * (G_site + G_site.transpose(-1, -2))
        eigvals, eigvecs = torch.linalg.eigh(G_site)                        # [U, 6], [U, 6, 6]
        thresh = eigvals[:, -1:].clamp_min(1e-24) * 1e-10
        active = eigvals > thresh                                           # [U, 6]
        # 对有效特征对计算数值安全的平方根与逆平方根
        safe_ev = torch.where(active, eigvals.clamp_min(1e-24), torch.ones_like(eigvals))
        sqrt_ev = torch.where(active, torch.sqrt(safe_ev), torch.zeros_like(eigvals))
        inv_sqrt_ev = torch.where(active, 1.0 / torch.sqrt(safe_ev), torch.zeros_like(eigvals))

        # A_u = diag(sqrt_ev) @ Q^T -> [U, 6, 6]; Z_tilde = diag(inv_sqrt_ev) @ Q^T @ C -> [U, 6, d+1]
        Q_T = eigvecs.transpose(-1, -2)                                     # [U, 6, 6]
        A_all = sqrt_ev.unsqueeze(-1) * Q_T                                 # [U, 6, 6]
        Z_all = inv_sqrt_ev.unsqueeze(-1) * torch.matmul(Q_T, C_site)       # [U, 6, d+1]

        # 精确正交残差 Fisher 信息矩阵（站点内正交于残差场 R 的负载对比信息）
        Z_proj_gram = torch.matmul(Z_all.transpose(-1, -2), Z_all).sum(dim=0)  # [d+1, d+1]
        info_orth = M_total - Z_proj_gram

        # 仅展平有效压缩观测分量（R_eff <= 6*U）
        mask_flat = active.reshape(-1)                                      # [6*U]
        configs = torch.arange(U, device=device).repeat_interleave(6)[mask_flat]  # [R_eff]
        root_r = A_all.reshape(-1, 6)[mask_flat]                            # [R_eff, 6]
        data_r = Z_all.reshape(-1, d + 1)[mask_flat]                        # [R_eff, d+1]

        # 压缩后的空间 GP 先验协方差矩阵 [R_eff, R_eff]
        R_eff = len(configs)
        K_sub = K_uu[configs][:, configs]                                   # [R_eff, R_eff]
        prior_mat = K_sub * (root_r @ root_r.T)
        nuisance = root_r * (torch.sqrt(shared_var) / r_scale)[None, :]
        same_cfg = (configs[:, None] == configs[None, :]).to(torch.float64)
        prior_mat = prior_mat + same_cfg * (nuisance @ nuisance.T)
        prior_mat = prior_mat + (1.0 + 1e-10) * torch.eye(R_eff, dtype=torch.float64, device=device)

        F_chol = torch.linalg.cholesky(prior_mat)                           # [R_eff, R_eff]
        white = torch.linalg.solve_triangular(F_chol, data_r, upper=False)  # [R_eff, d+1]
        info_gp = white.T @ white
        info = info_orth + info_gp

        eye_d = torch.eye(d, dtype=torch.float64, device=device)
        prec = 0.5 * (info[1:, 1:] + info[1:, 1:].T) + eye_d
        # 防止 info_orth 相减产生极微小的数值非正定性
        L_prec = torch.linalg.cholesky(prec + 1e-10 * eye_d)
        inv_root = torch.linalg.solve_triangular(L_prec, eye_d, upper=False)
        u_map = inv_root.T @ (inv_root @ info[1:, 0])
        z_raw = mu_z + chol_z @ u_map
        if self.positive_e and enforce_pos_e and g_dim == GEOMETRY_DIM and z_raw.shape[0] > GEOMETRY_DIM:
            z_map = _soft_positive_elastic(z_raw)
            u_eff = torch.linalg.solve_triangular(chol_z, (z_map - mu_z).unsqueeze(-1), upper=False).squeeze(-1)
        else:
            z_map = z_raw
            u_eff = u_map

        # 目标查询集 GP 交叉协方差 [R_eff, M_t, 6]
        cross = K_target[configs, :, None] * root_r[:, None, :]             # [R_eff, M_t, 6]
        M_t = K_target.shape[1]
        red = torch.linalg.solve_triangular(
            F_chol, cross.reshape(R_eff, M_t * 6), upper=False
        ).reshape(R_eff, M_t, 6)
        products = (white.T @ red.reshape(R_eff, M_t * 6)).reshape(d + 1, M_t, 6)
        r_mean_norm = products[0] - torch.einsum("d,dma->ma", u_eff, products[1:])
        epistemic = (inv_root @ products[1:].reshape(d, M_t * 6)).reshape(d, M_t, 6)

        # 用于在线经验贝叶斯的全局白化残差向量
        resid_w = white[:, 0] - white[:, 1:] @ u_eff                        # [R_eff]
        prec_inv = inv_root.T @ inv_root
        tr_gp = torch.einsum("ij,ji->", prec_inv, info_gp[1:, 1:])
        return z_map, u_eff, resid_w, tr_gp, float(R_eff), r_mean_norm, red, epistemic

    def solve_position_only(
        self,
        y_pos_mm: torch.Tensor,     # [n, 3] = 1000 * (obs_pos - p00)
        p00_m: torch.Tensor,        # [n, 3] 名义 TCP 位置（单位：m）
        B_sup: torch.Tensor,        # [n, 6, d]
        B_qry: torch.Tensor,        # [Q_rows, 6, d]
        X_sup_u: torch.Tensor,      # [U, 6]
        X_qry_u: torch.Tensor,      # [M, 6]
        inv_idx: torch.Tensor,      # [n] long
        prior: dict[str, torch.Tensor],
    ) -> SolveResult:
        """面向仅位置（no_orientation）观测的展开阻尼高斯-牛顿联合 GP 求解器。"""
        r_length = prior["r_length"]
        K_uu = matern32_ard(X_sup_u, X_sup_u, r_length, same=True)
        K_uq = matern32_ard(X_sup_u, X_qry_u, r_length, same=False)

        mu_z, chol_z = prior["mu_z"], prior["chol_z"]
        r_scale = prior["r_scale"]
        shared_var, row_var = prior["shared_var"], prior["row_var"]
        damping = prior["gn_damping"]
        U = X_sup_u.shape[0]
        device = y_pos_mm.device

        z_cur = mu_z
        r_sup_cur = torch.zeros((U, 6), dtype=torch.float64, device=device)

        # 在联合变量 (z, r_sup) 上执行展开高斯-牛顿迭代
        for step in range(self.gn_steps):
            xi_sup = torch.einsum("nab,b->na", B_sup, z_cur) + r_sup_cur[inv_idx]  # [n, 6]
            pos_pred, H = chart_exp_position_and_jacobian(xi_sup, p00_m)           # [n, 3], [n, 3, 6]
            # 相对于先验均值 mu_z 的线性化新息向量：
            # y_pos - pos_pred + H @ (B_sup @ (z_cur - mu_z) + r_sup_cur[inv])
            lin_shift = torch.einsum("nab,b->na", B_sup, z_cur - mu_z) + r_sup_cur[inv_idx]
            d_tilde = (y_pos_mm - pos_pred) + torch.einsum("nka,na->nk", H, lin_shift)
            H_rw = H * torch.sqrt(row_var)[None, None, :]
            row_cov = torch.matmul(H_rw, H_rw.transpose(-1, -2))

            is_last = (step == self.gn_steps - 1)
            K_tgt = K_uq if is_last else K_uu
            z_new, _, resid_w, tr_gp, r_eff, r_mean_norm, red, epistemic = self._partial_step(
                d_tilde, H, row_cov, B_sup, inv_idx, U, mu_z, chol_z, r_scale, shared_var, K_uu, K_tgt
            )
            if not is_last:
                z_cur = (1.0 - damping) * z_cur + damping * z_new
                r_sup_new = r_mean_norm * r_scale[None, :]
                r_sup_cur = (1.0 - damping) * r_sup_cur + damping * r_sup_new
            else:
                z_cur = z_new

        # 面向平移/旋转分量的在线经验贝叶斯标量幅度自适应校准
        ss_all = (resid_w ** 2).sum()
        kappa_m = prior["kappa"][0]
        eb_m = prior["eb_strength"][0]
        df_all = torch.clamp(torch.tensor(r_eff, dtype=torch.float64, device=device) - tr_gp, min=1.0)
        raw_ratio = (kappa_m + ss_all) / (kappa_m + df_all)
        gamma_t = torch.sqrt(torch.clamp(1.0 + eb_m * (raw_ratio - 1.0), 0.45 ** 2, 2.0 ** 2))
        gamma_eb = torch.stack((gamma_t, torch.ones_like(gamma_t)))
        r_scale_eff = r_scale * gamma_eb.repeat_interleave(3)

        if self.eb_refine:
            # 在收敛线性化点处使用经经验贝叶斯校准的 r_scale_eff 执行最终重求解
            z_cur, _, _, _, _, r_mean_norm, red, epistemic = self._partial_step(
                d_tilde, H, row_cov, B_sup, inv_idx, U, mu_z, chol_z, r_scale_eff, shared_var, K_uu, K_uq
            )

        if not self.joint_marginalize:
            epistemic = torch.zeros_like(epistemic)

        g_hat = torch.einsum("qab,b->qa", B_qry[:, :, :GEOMETRY_DIM], z_cur[:GEOMETRY_DIM])
        e_hat = torch.einsum("qab,b->qa", B_qry[:, :, GEOMETRY_DIM:], z_cur[GEOMETRY_DIM:])
        return SolveResult(
            z_map=z_cur,
            g_hat=g_hat,
            e_hat=e_hat,
            r_mean_norm=r_mean_norm,
            reduction=red,
            epistemic=epistemic,
            r_scale_eff=r_scale_eff,
            r_length=r_length,
            eta=self.eta,
            gamma_eb=gamma_eb,
            full_axis_mode=False,
        )

    def solve_no_load(
        self,
        y_obs: torch.Tensor,        # [n, 6]
        B_sup: torch.Tensor,        # [n, 6, 54]
        B_qry: torch.Tensor,        # [Q_rows, 6, 54]
        E_unit_sup: torch.Tensor,   # [n, 6, 6]
        X_sup_u: torch.Tensor,      # [U, 6]
        X_qry_u: torch.Tensor,      # [M, 6]
        inv_idx: torch.Tensor,      # [n] long
        prior: dict[str, torch.Tensor],
    ) -> SolveResult:
        """面向 no_load 视图的各向异性联合 GP 求解：保留 42 维 B_G 与自重/平均法兰负载弹性项 E。"""
        r_length = prior["r_length"]
        K_uu = matern32_ard(X_sup_u, X_sup_u, r_length, same=True)
        K_uq = matern32_ard(X_sup_u, X_qry_u, r_length, same=False)

        mu_z, chol_z = prior["mu_z"], prior["chol_z"]
        r_scale = prior["r_scale"]
        shared_var, row_var = prior["shared_var"], prior["row_var"]
        noload_row_sd = prior["noload_row_sd"]  # [6]
        n = y_obs.shape[0]
        U = X_sup_u.shape[0]
        device = y_obs.device

        # 由未知逐行负载弹性变形导出的各向异性逐行协方差：
        # Sigma_row(q) = diag(row_var) + B_unit(q) @ diag(noload_row_sd^2) @ B_unit(q)^T
        B_sd = E_unit_sup * noload_row_sd[None, None, :]                    # [n, 6, 6]
        row_cov = torch.diag(row_var)[None] + torch.matmul(B_sd, B_sd.transpose(-1, -2))
        H_eye = torch.eye(6, dtype=torch.float64, device=device).expand(n, -1, -1)
        d0 = y_obs - torch.einsum("nab,b->na", B_sup, mu_z)

        z_map, _, resid_w, tr_gp, r_eff, r_mean_norm, red, epistemic = self._partial_step(
            d0, H_eye, row_cov, B_sup, inv_idx, U, mu_z, chol_z, r_scale, shared_var, K_uu, K_uq
        )

        # 面向 no_load 视图的温和在线经验贝叶斯校准
        ss_all = (resid_w ** 2).sum()
        kappa_m = prior["kappa"][0]
        eb_m = prior["eb_strength"][0]
        df_all = torch.clamp(torch.tensor(r_eff, dtype=torch.float64, device=device) - tr_gp, min=1.0)
        raw_ratio = (kappa_m + ss_all) / (kappa_m + df_all)
        gamma_s = torch.sqrt(torch.clamp(1.0 + eb_m * (raw_ratio - 1.0), 0.5 ** 2, 2.0 ** 2))
        gamma_eb = torch.stack((gamma_s, gamma_s))
        r_scale_eff = r_scale * gamma_eb.repeat_interleave(3)

        if self.eb_refine:
            z_map, _, _, _, _, r_mean_norm, red, epistemic = self._partial_step(
                d0, H_eye, row_cov, B_sup, inv_idx, U, mu_z, chol_z, r_scale_eff, shared_var, K_uu, K_uq
            )

        if not self.joint_marginalize:
            epistemic = torch.zeros_like(epistemic)

        g_hat = torch.einsum("qab,b->qa", B_qry[:, :, :GEOMETRY_DIM], z_map[:GEOMETRY_DIM])
        # 总期望弹性误差 E = E_self + E_avg_flange
        e_hat = torch.einsum("qab,b->qa", B_qry[:, :, GEOMETRY_DIM:], z_map[GEOMETRY_DIM:])
        return SolveResult(
            z_map=z_map,
            g_hat=g_hat,
            e_hat=e_hat,
            r_mean_norm=r_mean_norm,
            reduction=red,
            epistemic=epistemic,
            r_scale_eff=r_scale_eff,
            r_length=r_length,
            eta=self.eta,
            gamma_eb=gamma_eb,
            full_axis_mode=False,
        )
