"""V10 外部全球顶刊经典与混合 SOTA 对照基线（无需跨机型元训练，零虚拟先验，逐机在线辨识）。

包含 4 个来自机器人学与空间统计学顶级期刊、分属不同技术路线的代表性 SOTA 方法：
1. `POEVJMLSPredictor`（S1: `poe_vjm_ls`）
   - 文献依据：Kamali & Bonev (2019), *IEEE/ASME Transactions on Mechatronics*, 24(6):2733–2744;
     Klimchik et al. (2015), *Mechanism and Machine Theory*; Dumas et al. (2011), *RCIM*.
   - 技术路线：纯物理 POE 刚体运动学（48D）+ 非负 18-DoF VJM 静力柔顺耦合标定（R ≡ 0）。
2. `POEVJMKronKrigPredictor`（S2: `poe_vjm_kron_krig`）
   - 文献依据：Min, Ni, Chen, Liu, & Lee (2024), *IEEE Transactions on Industrial Electronics*, 71(4):3884–3893
     ("A Robot Positional Error Compensation Method Based on Improved Kriging Interpolation and Kronecker Products");
     Zeng, Tian, & Liao (2016), *RCIM*, 42:113–120.
   - 技术路线：经典两步混合标定（步 1 POE+VJM 分离 G/E；步 2 在支持集上以 L-BFGS-B 极大化边缘似然在线优化
     6D 各向异性 ARD Matérn-3/2 空间核 + Kronecker 通道协方差矩阵，实现多输出 Kriging 残差补偿）。
3. `UniversalREMLGPPredictor`（S3: `universal_reml_gp`）
   - 文献依据：Harville (1974), *Biometrika*; Stein (1999), *Interpolation of Spatial Data*;
     Rasmussen & Williams (2006), *Gaussian Processes for Machine Learning*.
   - 技术路线：经典纯统计一步联合混合效应通用 Kriging（Profile REML 在线极大似然优化核长度尺度与信噪比，
     零神经网络、无深度核、无伴随推前关节算子核，代表纯统计建模上限）。
4. `PhysResMLPPredictor`（S4: `phys_res_mlp`）
   - 文献依据：Tan, Yang, & Ding (2023), *RCIM*, 80:102476; Cao et al. (2022), *IEEE TIE*, 69(4):3865–3875.
   - 技术路线：物理机理（POE+VJM）+ 逐机在线残差神经网络（3 层残差 MLP + 异方差方差头 + 强 L2 正则，
     严格仅输入构型特征以保 R 零负载泄漏，零虚拟先验）。

所有基线均严格遵守 V10 统一黑盒输入输出契约（支持 full / missing_obs_q / missing_obs_q_rot 三档视图，
输出完整闭合 y_hat == g_hat + e_hat + r_hat_cond 且协方差严格对称正定）。
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize
import torch
from torch import nn

from src.ger_v6.data_v6 import UnifiedRequestV6
from V10.src.io.contracts import validate_prediction_v10, validate_request_v10
from V10.src.io.diagnostics import extract_neural_diagnostics_v10
from V10.src.io.physics_engine import build_physics_operators_v10
from V10.src.metrics.metrics_v10 import PredictionV10
from V10.src.models.quotient_base import (
    PreparedEpisodeV10,
    build_tcp_obs_system,
    prepare_quotient_workspace_v10,
    restore_from_quotient_v10,
    safe_cholesky,
    solve_nnls_qp_diff,
    tcp_bal_cov_to_left_phys_cov_torch,
    tcp_bal_to_left_phys_torch,
)


def _solve_ge_ls_qp_np(
    y_tcp: np.ndarray,       # (b, d_obs)
    xg_tcp: np.ndarray,      # (b, d_obs, r_g)
    xe_tcp: np.ndarray,      # (b, d_obs, d_e)
    well_rank: int,
    lam_g2: float,
    lam_e: float,
    cov_scale_floor: float = 1e-4,
) -> dict[str, np.ndarray | float]:
    """统一物理 POE 刚体 + 非负广义 VJM 弹性耦合最小二乘（精确 Schur 补 + NNLS-QP + 外包络协方差）。"""
    b, d_obs = y_tcp.shape
    r_g = xg_tcp.shape[-1]
    d_e = xe_tcp.shape[-1]

    G_flat = xg_tcp.reshape(b * d_obs, r_g)
    E_flat = xe_tcp.reshape(b * d_obs, d_e)
    y_flat = y_tcp.reshape(b * d_obs)

    H_GG = G_flat.T @ G_flat
    H_GE = G_flat.T @ E_flat
    H_EE = E_flat.T @ E_flat
    g_G = G_flat.T @ y_flat
    g_E = E_flat.T @ y_flat

    if r_g > 0:
        tr_g = max(float(np.trace(H_GG)) / max(r_g, 1), 1e-12)
        pen_g = np.zeros((r_g,), dtype=np.float64)
        if well_rank < r_g:
            pen_g[well_rank:] = lam_g2 * tr_g
        H_GG_reg = 0.5 * (H_GG + H_GG.T) + np.diag(pen_g) + (1e-10 * tr_g) * np.eye(r_g)
        A_inv_GE = np.linalg.solve(H_GG_reg, H_GE)
        A_inv_gG = np.linalg.solve(H_GG_reg, g_G)
    else:
        H_GG_reg = np.zeros((0, 0), dtype=np.float64)
        A_inv_GE = np.zeros((0, d_e), dtype=np.float64)
        A_inv_gG = np.zeros((0,), dtype=np.float64)

    tr_e = max(float(np.trace(H_EE)) / max(d_e, 1), 1e-12)
    Q_E = 0.5 * (H_EE + H_EE.T) - H_GE.T @ A_inv_GE + (lam_e * tr_e) * np.eye(d_e)
    Q_E = 0.5 * (Q_E + Q_E.T)
    c_E = g_E - H_GE.T @ A_inv_gG

    theta_e_t = solve_nnls_qp_diff(
        torch.as_tensor(Q_E, dtype=torch.float64),
        torch.as_tensor(c_E, dtype=torch.float64),
    )
    theta_E = theta_e_t.detach().cpu().numpy().astype(np.float64)
    gamma_G = (A_inv_gG - A_inv_GE @ theta_E) if r_g > 0 else np.zeros((0,), dtype=np.float64)

    res_flat = y_flat - (G_flat @ gamma_G if r_g > 0 else 0.0) - E_flat @ theta_E
    res_bd = res_flat.reshape(b, d_obs)

    # 自由度修正经验通道残差协方差（防止小预算下严重欠覆盖）
    p_eff = min(well_rank + min(d_e, b // 2), max(b * d_obs - d_obs, 0))
    dof_scale = float(b * d_obs) / float(max(b * d_obs - p_eff, d_obs))
    dof_scale = min(dof_scale, 4.0)
    sigma_res = (res_bd.T @ res_bd) / float(max(b, 1)) * dof_scale
    tr_r = max(float(np.trace(sigma_res)) / float(d_obs), cov_scale_floor)
    sigma_res = 0.5 * (sigma_res + sigma_res.T) + (0.05 * tr_r + cov_scale_floor) * np.eye(d_obs)

    # 联合参数外包络逆信息矩阵（用于推前认知协方差）
    d_tot = r_g + d_e
    H_tot = np.zeros((d_tot, d_tot), dtype=np.float64)
    if r_g > 0:
        H_tot[:r_g, :r_g] = H_GG_reg
        H_tot[:r_g, r_g:] = H_GE
        H_tot[r_g:, :r_g] = H_GE.T
    H_tot[r_g:, r_g:] = 0.5 * (H_EE + H_EE.T) + (lam_e * tr_e) * np.eye(d_e)
    sigma2_scalar = max(float(np.mean(res_flat ** 2)) * dof_scale, cov_scale_floor)
    H_inv = np.linalg.inv(0.5 * (H_tot + H_tot.T) + 1e-9 * max(tr_g if r_g > 0 else 1.0, tr_e) * np.eye(d_tot))
    Sigma_GE = sigma2_scalar * (0.5 * (H_inv + H_inv.T))

    return {
        "gamma_G": gamma_G,
        "theta_E": theta_E,
        "res_bd": res_bd,
        "sigma_res": sigma_res,
        "sigma2_scalar": sigma2_scalar,
        "Sigma_GE": Sigma_GE,
    }


def _pack_prediction(ep: PreparedEpisodeV10, ops_query_indices: np.ndarray, req: UnifiedRequestV6, out) -> PredictionV10:
    pred = PredictionV10(
        y_hat=out.y_hat.detach().cpu().numpy().astype(np.float64),
        g_hat=out.g_hat.detach().cpu().numpy().astype(np.float64),
        e_hat=out.e_hat.detach().cpu().numpy().astype(np.float64),
        r_mean=out.r_mean.detach().cpu().numpy().astype(np.float64),
        config_indices=ops_query_indices.copy(),
        pred_cov=out.pred_cov.detach().cpu().numpy().astype(np.float64),
    )
    validate_prediction_v10(pred, req)
    return pred


def _make_rot_floor_6x6(cov3_cfg: np.ndarray, sigma2: float) -> np.ndarray:
    """将 3D 位置协方差 (M_cfg, 3, 3) 扩展为保守 6×6 TCP 均衡协方差（旋转维补合理尺度下界）。"""
    m_cfg = cov3_cfg.shape[0]
    out = np.zeros((m_cfg, 6, 6), dtype=np.float64)
    out[:, :3, :3] = cov3_cfg
    rot_var = max(float(sigma2), 0.05)
    out[:, 3, 3] = rot_var
    out[:, 4, 4] = rot_var
    out[:, 5, 5] = rot_var
    return out


# ==============================================================================
# S1: POE-VJM-LS（纯物理刚体 + 18-DoF 非负弹性耦合标定，Kamali & Bonev 2019 / Klimchik 2015）
# ==============================================================================
class POEVJMLSPredictor:
    """S1：纯物理 POE 刚体运动学 + 非负 18-DoF VJM 静力弹性耦合最小二乘标定基线（R ≡ 0）。"""

    baseline_name: str = "poe_vjm_ls"

    def __init__(self, *, lam_g2: float = 1e-2, lam_e: float = 1e-2, lam_e_jnt: float = 1e-2) -> None:
        self.lam_g2 = float(lam_g2)
        self.lam_e = float(lam_e)
        self.lam_e_jnt = float(lam_e_jnt)

    def __call__(self, req: UnifiedRequestV6) -> PredictionV10:
        vreq = validate_request_v10(req)
        ops = build_physics_operators_v10(vreq, include_offaxis_18=True)
        diag = extract_neural_diagnostics_v10(ops)
        ep = prepare_quotient_workspace_v10(ops, diag)
        phys = ep.phys

        d_obs, y_tcp_t, xg_tcp_t, xe_tcp_t, _ = build_tcp_obs_system(phys)
        sol_end = _solve_ge_ls_qp_np(
            y_tcp_t.numpy(), xg_tcp_t.numpy(), xe_tcp_t.numpy(),
            well_rank=phys.well_rank, lam_g2=self.lam_g2, lam_e=self.lam_e,
        )

        m_cfg = phys.m_cfg
        r_end_left = torch.zeros((m_cfg, 6), dtype=torch.float64)
        cov_res_cfg = np.broadcast_to(sol_end["sigma_res"][None, :, :], (m_cfg, d_obs, d_obs)).copy()
        cov_tcp6 = cov_res_cfg if d_obs == 6 else _make_rot_floor_6x6(cov_res_cfg, float(sol_end["sigma2_scalar"]))
        cov_krig_left = tcp_bal_cov_to_left_phys_cov_torch(torch.as_tensor(cov_tcp6), phys.p_nom_qry_u_m)
        Phi_GE_qry = torch.cat((phys.Phi_G_red_qry, phys.Phi_E_bal_qry), dim=-1)
        cov_epi_end = torch.einsum("mab,bc,mdc->mad", Phi_GE_qry, torch.as_tensor(sol_end["Sigma_GE"]), Phi_GE_qry)
        cov_end_cond = cov_krig_left[phys.query_indices] + cov_epi_end

        dq0_jnt_mrad, theta_e_jnt, r_jnt_cfg, cov_jnt_cond = None, None, None, None
        if phys.has_dual_encoder:
            assert phys.dq_enc_work_norm is not None and phys.tau_drv_bal_sup is not None
            assert phys.tanh_drv_bal_sup is not None and phys.Phi_E_jnt_bal_qry is not None
            b = phys.b
            X_G_j = np.broadcast_to(np.eye(6, dtype=np.float64)[None, :, :], (b, 6, 6)).copy()
            X_E_j = np.zeros((b, 6, 12), dtype=np.float64)
            t_drv = phys.tau_drv_bal_sup.numpy()
            t_odd = phys.tanh_drv_bal_sup.numpy()
            for j in range(6):
                X_E_j[:, j, j] = t_drv[:, j]
                X_E_j[:, j, 6 + j] = t_odd[:, j]
            sol_j = _solve_ge_ls_qp_np(
                phys.dq_enc_work_norm.numpy(), X_G_j, X_E_j,
                well_rank=6, lam_g2=self.lam_g2, lam_e=self.lam_e_jnt,
            )
            dq0_jnt_mrad = torch.as_tensor(sol_j["gamma_G"])
            theta_e_jnt = torch.as_tensor(sol_j["theta_E"])
            r_jnt_cfg = torch.zeros((m_cfg, 6), dtype=torch.float64)
            Phi_GE_j = torch.cat((1e-3 * phys.A_adj_qry, phys.Phi_E_jnt_bal_qry), dim=-1)
            cov_end_cond = cov_end_cond + torch.einsum("mab,bc,mdc->mad", Phi_GE_j, torch.as_tensor(sol_j["Sigma_GE"]), Phi_GE_j)
            cov_jnt_cond = torch.as_tensor(
                np.broadcast_to(sol_j["sigma_res"][None, :, :], (phys.m_cond, 6, 6)).copy()
            )

        out = restore_from_quotient_v10(
            phys,
            gamma_g_end=torch.as_tensor(sol_end["gamma_G"]),
            theta_e_end=torch.as_tensor(sol_end["theta_E"]),
            r_end_cfg_left=r_end_left,
            cov_end_cond_left=cov_end_cond,
            dq0_jnt_mrad=dq0_jnt_mrad,
            theta_e_jnt=theta_e_jnt,
            r_jnt_cfg_mrad=r_jnt_cfg,
            cov_jnt_cond_mrad2=cov_jnt_cond,
        )
        return _pack_prediction(ep, ops.query_indices, req, out)


# ==============================================================================
# S2: POE-VJM + Kronecker Kriging (Min et al., IEEE TIE 2024; Zeng et al., RCIM 2016)
# ==============================================================================
def _ard_matern32_blocks(
    du_ss: np.ndarray,   # (U, U, 6)
    du_qs: np.ndarray,   # (M, U, 6)
    ell: np.ndarray,     # (6,) > 0
) -> tuple[np.ndarray, np.ndarray]:
    """计算 6D 各向异性 ARD Matérn-3/2 空间相关矩阵 K_ss (U, U) 与 K_qs (M, U)。"""
    inv_l = 1.0 / np.maximum(ell, 1e-3)
    r_ss = np.sqrt(np.maximum(np.sum((du_ss * inv_l[None, None, :]) ** 2, axis=-1), 0.0))
    s_ss = math.sqrt(3.0) * r_ss
    K_ss = (1.0 + s_ss) * np.exp(-s_ss)

    r_qs = np.sqrt(np.maximum(np.sum((du_qs * inv_l[None, None, :]) ** 2, axis=-1), 0.0))
    s_qs = math.sqrt(3.0) * r_qs
    K_qs = (1.0 + s_qs) * np.exp(-s_qs)
    return 0.5 * (K_ss + K_ss.T), K_qs


def _fit_kronecker_kriging_mle(
    res_bd: np.ndarray,      # (b, d)
    u_inv: np.ndarray,       # (b,) in [0..U-1]
    u_cnt: int,
    du_ss: np.ndarray,       # (U, U, 6)
    du_qs: np.ndarray,       # (M, U, 6)
    *,
    init_ell: float = 0.65,
    init_nugget: float = 0.12,
    max_iter: int = 25,
) -> tuple[np.ndarray, np.ndarray]:
    """按 Min et al. (IEEE TIE 2024) Kronecker 乘积分解思想，以 L-BFGS-B 在线极大化剖面边际似然。

    模型：vec(R_U) ~ N(0, Sigma_ch ⊗ (K_ss(ell) + nugget * W_U^{-1}))，
    先按唯一构型聚合支持集均值（带重复计数权重 w_u），再利用剖面 MLE 闭式解析消去 Sigma_ch，
    使 L-BFGS-B 仅需优化 7 维超参 [log(ell_1..6), log(nugget)]，兼具精确多输出耦合与 O(U^3) 极速！
    """
    b, d = res_bd.shape
    w_u = np.bincount(u_inv, minlength=u_cnt).astype(np.float64)
    w_u_safe = np.maximum(w_u, 1.0)
    r_u = np.zeros((u_cnt, d), dtype=np.float64)
    np.add.at(r_u, u_inv, res_bd)
    r_u /= w_u_safe[:, None]

    # 组内重复方差估计（若存在多负载/重复采样，提供无偏噪声先验参考）
    diff_rep = res_bd - r_u[u_inv]
    n_rep_dof = max(b - u_cnt, 0)
    var_within = (diff_rep.T @ diff_rep) / float(n_rep_dof) if n_rep_dof >= d else None

    if u_cnt < 4:
        sig_fallback = (res_bd.T @ res_bd) / float(max(b, 1)) + 1e-4 * np.eye(d)
        return np.zeros((du_qs.shape[0], d), dtype=np.float64), np.broadcast_to(sig_fallback[None], (du_qs.shape[0], d, d)).copy()

    inv_wu = 1.0 / w_u_safe
    eye_u = np.eye(u_cnt, dtype=np.float64)
    eye_d = np.eye(d, dtype=np.float64)

    def _neg_profile_mll(theta: np.ndarray) -> float:
        ell = np.exp(np.clip(theta[:6], math.log(0.08), math.log(4.0)))
        nug = float(np.exp(np.clip(theta[6], math.log(1e-3), math.log(5.0))))
        inv_l = 1.0 / ell
        r_ss = np.sqrt(np.maximum(np.sum((du_ss * inv_l[None, None, :]) ** 2, axis=-1), 0.0))
        s_ss = math.sqrt(3.0) * r_ss
        C = (1.0 + s_ss) * np.exp(-s_ss) + np.diag(nug * inv_wu) + 1e-6 * eye_u
        try:
            L = np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            return 1e12
        logdet_C = 2.0 * float(np.sum(np.log(np.diag(L))))
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, r_u))  # (U, d)
        S_ch = (r_u.T @ alpha) / float(u_cnt)
        S_ch = 0.5 * (S_ch + S_ch.T) + 1e-8 * eye_d
        sign, logdet_S = np.linalg.slogdet(S_ch)
        if sign <= 0.0:
            return 1e12
        # 剖面多元负对数似然 + 温和超参正则（防止小预算下个别轴长度尺度发散或塌缩）
        reg = 0.05 * float(np.sum((theta[:6] - math.log(init_ell)) ** 2)) + 0.02 * float((theta[6] - math.log(init_nugget)) ** 2)
        return 0.5 * (float(d) * logdet_C + float(u_cnt) * float(logdet_S)) + reg

    x0 = np.array([math.log(init_ell)] * 6 + [math.log(init_nugget)], dtype=np.float64)
    bounds = [(math.log(0.08), math.log(4.0))] * 6 + [(math.log(1e-3), math.log(5.0))]
    if u_cnt >= 10:
        res_opt = minimize(_neg_profile_mll, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": int(max_iter), "ftol": 1e-4})
        best_x = res_opt.x if np.all(np.isfinite(res_opt.x)) else x0
    else:
        best_x = x0

    ell_opt = np.exp(np.clip(best_x[:6], math.log(0.08), math.log(4.0)))
    nug_opt = float(np.exp(np.clip(best_x[6], math.log(1e-3), math.log(5.0))))
    K_ss, K_qs = _ard_matern32_blocks(du_ss, du_qs, ell_opt)
    C = K_ss + np.diag(nug_opt * inv_wu) + 1e-6 * eye_u
    L = np.linalg.cholesky(C)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, r_u))  # (U, d)
    r_mean_cfg = K_qs @ alpha  # (M_cfg, d)

    # 通道协方差矩阵 Sigma_ch（兼顾自由度修正与组内噪声下界）
    dof_f = float(u_cnt) / float(max(u_cnt - 3, 1))
    S_ch = ((r_u.T @ alpha) / float(u_cnt)) * min(dof_f, 2.0)
    S_ch = 0.5 * (S_ch + S_ch.T)
    tr_s = max(float(np.trace(S_ch)) / float(d), 1e-5)
    S_ch = S_ch + (0.02 * tr_s + 1e-5) * eye_d

    # Kronecker 条件空间方差（含观测噪声 nugget 以覆盖单点新观测）
    v_mat = np.linalg.solve(L, K_qs.T)  # (U, M_cfg)
    var_space = np.maximum(1.0 - np.sum(v_mat ** 2, axis=0), 1e-4) + nug_opt  # (M_cfg,)
    cov_cfg = var_space[:, None, None] * S_ch[None, :, :]
    if var_within is not None:
        cov_cfg = cov_cfg + 0.15 * (0.5 * (var_within + var_within.T))[None, :, :]
    return r_mean_cfg, cov_cfg


class POEVJMKronKrigPredictor:
    """S2：物理 POE+VJM 标定 + Kronecker 多输出各向异性 Kriging（Min et al., IEEE TIE 2024）。"""

    baseline_name: str = "poe_vjm_kron_krig"

    def __init__(
        self,
        *,
        lam_g2: float = 5e-3,
        lam_e: float = 5e-3,
        init_ell: float = 0.65,
        init_nugget: float = 0.12,
        max_iter: int = 25,
    ) -> None:
        self.lam_g2 = float(lam_g2)
        self.lam_e = float(lam_e)
        self.init_ell = float(init_ell)
        self.init_nugget = float(init_nugget)
        self.max_iter = int(max_iter)

    def __call__(self, req: UnifiedRequestV6) -> PredictionV10:
        vreq = validate_request_v10(req)
        ops = build_physics_operators_v10(vreq, include_offaxis_18=True)
        diag = extract_neural_diagnostics_v10(ops)
        ep = prepare_quotient_workspace_v10(ops, diag)
        phys, gr = ep.phys, ep.gr

        d_obs, y_tcp_t, xg_tcp_t, xe_tcp_t, _ = build_tcp_obs_system(phys)
        sol_end = _solve_ge_ls_qp_np(
            y_tcp_t.numpy(), xg_tcp_t.numpy(), xe_tcp_t.numpy(),
            well_rank=phys.well_rank, lam_g2=self.lam_g2, lam_e=self.lam_e,
        )

        du_ss = gr.pair_du.numpy().astype(np.float64)
        du_qs = gr.qry_sup_du.numpy().astype(np.float64)
        u_inv_np = phys.sup_unique_inv.numpy()

        r_tcp_cfg, cov_krig_obs = _fit_kronecker_kriging_mle(
            sol_end["res_bd"], u_inv_np, phys.u_cnt, du_ss, du_qs,
            init_ell=self.init_ell, init_nugget=self.init_nugget, max_iter=self.max_iter,
        )
        m_cfg = phys.m_cfg
        if d_obs == 6:
            r_tcp6 = r_tcp_cfg
            cov_tcp6 = cov_krig_obs
        else:
            r_tcp6 = np.zeros((m_cfg, 6), dtype=np.float64)
            r_tcp6[:, :3] = r_tcp_cfg
            cov_tcp6 = _make_rot_floor_6x6(cov_krig_obs, float(sol_end["sigma2_scalar"]))

        r_end_left = tcp_bal_to_left_phys_torch(torch.as_tensor(r_tcp6), phys.p_nom_qry_u_m)
        cov_krig_left = tcp_bal_cov_to_left_phys_cov_torch(torch.as_tensor(cov_tcp6), phys.p_nom_qry_u_m)
        Phi_GE_qry = torch.cat((phys.Phi_G_red_qry, phys.Phi_E_bal_qry), dim=-1)
        cov_epi_end = torch.einsum("mab,bc,mdc->mad", Phi_GE_qry, torch.as_tensor(sol_end["Sigma_GE"]), Phi_GE_qry)
        cov_end_cond = cov_krig_left[phys.query_indices] + cov_epi_end

        dq0_jnt_mrad, theta_e_jnt, r_jnt_cfg, cov_jnt_cond = None, None, None, None
        if phys.has_dual_encoder:
            assert phys.dq_enc_work_norm is not None and phys.tau_drv_bal_sup is not None
            assert phys.tanh_drv_bal_sup is not None and phys.Phi_E_jnt_bal_qry is not None
            b = phys.b
            X_G_j = np.broadcast_to(np.eye(6, dtype=np.float64)[None, :, :], (b, 6, 6)).copy()
            X_E_j = np.zeros((b, 6, 12), dtype=np.float64)
            t_drv = phys.tau_drv_bal_sup.numpy()
            t_odd = phys.tanh_drv_bal_sup.numpy()
            for j in range(6):
                X_E_j[:, j, j] = t_drv[:, j]
                X_E_j[:, j, 6 + j] = t_odd[:, j]
            sol_j = _solve_ge_ls_qp_np(
                phys.dq_enc_work_norm.numpy(), X_G_j, X_E_j,
                well_rank=6, lam_g2=self.lam_g2, lam_e=self.lam_e,
            )
            r_j_cfg, cov_j_cfg = _fit_kronecker_kriging_mle(
                sol_j["res_bd"], u_inv_np, phys.u_cnt, du_ss, du_qs,
                init_ell=self.init_ell, init_nugget=self.init_nugget, max_iter=self.max_iter,
            )
            dq0_jnt_mrad = torch.as_tensor(sol_j["gamma_G"])
            theta_e_jnt = torch.as_tensor(sol_j["theta_E"])
            r_jnt_cfg = torch.as_tensor(r_j_cfg)
            Phi_GE_j = torch.cat((1e-3 * phys.A_adj_qry, phys.Phi_E_jnt_bal_qry), dim=-1)
            cov_end_cond = cov_end_cond + torch.einsum("mab,bc,mdc->mad", Phi_GE_j, torch.as_tensor(sol_j["Sigma_GE"]), Phi_GE_j)
            cov_jnt_cond = torch.as_tensor(cov_j_cfg)[phys.query_indices]

        out = restore_from_quotient_v10(
            phys,
            gamma_g_end=torch.as_tensor(sol_end["gamma_G"]),
            theta_e_end=torch.as_tensor(sol_end["theta_E"]),
            r_end_cfg_left=r_end_left,
            cov_end_cond_left=cov_end_cond,
            dq0_jnt_mrad=dq0_jnt_mrad,
            theta_e_jnt=theta_e_jnt,
            r_jnt_cfg_mrad=r_jnt_cfg,
            cov_jnt_cond_mrad2=cov_jnt_cond,
        )
        return _pack_prediction(ep, ops.query_indices, req, out)


# ==============================================================================
# S3: Universal-REML-GP（纯统计一步联合 Profile REML 通用 Kriging，Harville 1974 / Stein 1999）
# ==============================================================================
def _matern52_iso(dist_mat: np.ndarray, ell: float) -> np.ndarray:
    s = math.sqrt(5.0) * (dist_mat / max(ell, 1e-3))
    return (1.0 + s + (s * s) / 3.0) * np.exp(-s)


def _solve_universal_reml_domain_np(
    y_obs: np.ndarray,       # (b, d_obs)
    X_G: np.ndarray,         # (b, d_obs, r_g)
    X_E: np.ndarray,         # (b, d_obs, d_e)
    well_rank: int,
    u_inv: np.ndarray,       # (b,)
    u_cnt: int,
    dist_ss: np.ndarray,     # (U, U)
    dist_qs: np.ndarray,     # (M_cfg, U)
    lam_g2: float,
    lam_e: float,
    ell_grid: tuple[float, ...] = (0.25, 0.45, 0.75, 1.25),
    eta_grid: tuple[float, ...] = (1.0, 4.0, 16.0),
) -> dict[str, np.ndarray | float]:
    """纯统计一步联合 Profile REML（固定物理基 X_G, X_E + 经典各向同性 Matérn-5/2 空间核，零神经网络）。"""
    b, d_obs = y_obs.shape
    r_g = X_G.shape[-1]
    d_e = X_E.shape[-1]
    m_cfg = dist_qs.shape[0]

    w_u = np.bincount(u_inv, minlength=u_cnt).astype(np.float64)
    w_u_safe = np.maximum(w_u, 1.0)
    sqrt_wu = np.sqrt(w_u_safe)
    inv_sqrt_wu = 1.0 / sqrt_wu
    eye_u = np.eye(u_cnt, dtype=np.float64)

    G_flat = X_G.reshape(b * d_obs, r_g)
    E_flat = X_E.reshape(b * d_obs, d_e)
    y_flat = y_obs.reshape(b * d_obs)
    M_all = np.concatenate((X_G, X_E, y_obs[:, :, None]), axis=-1)  # (b, d_obs, r_g + d_e + 1)

    def _eval_reml(ell: float, eta: float, need_pred: bool = False):
        K_ss = _matern52_iso(dist_ss, ell)
        K_sc = (sqrt_wu[:, None] * K_ss) * sqrt_wu[None, :]
        B_u = eye_u + eta * K_sc + 1e-6 * eye_u
        L_B = np.linalg.cholesky(B_u)
        logdet_V = float(d_obs) * 2.0 * float(np.sum(np.log(np.diag(L_B))))

        # 精确 Woodbury 应用 V^{-1} M_all：V = I_{b*d} + eta * (Z K_ss Z^T ⊗ I_d)
        p_dim = M_all.shape[-1]
        S_u = np.zeros((u_cnt, d_obs, p_dim), dtype=np.float64)
        np.add.at(S_u, u_inv, M_all)
        S_norm = (inv_sqrt_wu[:, None, None] * S_u).reshape(u_cnt, d_obs * p_dim)
        B_inv_S = np.linalg.solve(L_B.T, np.linalg.solve(L_B, S_norm)).reshape(u_cnt, d_obs, p_dim)
        delta_u = (S_norm.reshape(u_cnt, d_obs, p_dim) - B_inv_S) * inv_sqrt_wu[:, None, None]
        Vinv_M = (M_all - delta_u[u_inv]).reshape(b * d_obs, p_dim)

        VG = Vinv_M[:, :r_g]
        VE = Vinv_M[:, r_g : r_g + d_e]
        Vy = Vinv_M[:, -1]

        H_GG = G_flat.T @ VG
        H_GE = G_flat.T @ VE
        H_EE = E_flat.T @ VE
        g_G = G_flat.T @ Vy
        g_E = E_flat.T @ Vy

        if r_g > 0:
            tr_g = max(float(np.trace(H_GG)) / max(r_g, 1), 1e-12)
            pen_g = np.zeros((r_g,), dtype=np.float64)
            if well_rank < r_g:
                pen_g[well_rank:] = lam_g2 * tr_g
            H_GG_reg = 0.5 * (H_GG + H_GG.T) + np.diag(pen_g) + (1e-10 * tr_g) * np.eye(r_g)
            L_GG = np.linalg.cholesky(H_GG_reg)
            logdet_HGG = 2.0 * float(np.sum(np.log(np.diag(L_GG))))
            A_inv_GE = np.linalg.solve(L_GG.T, np.linalg.solve(L_GG, H_GE))
            A_inv_gG = np.linalg.solve(L_GG.T, np.linalg.solve(L_GG, g_G))
        else:
            H_GG_reg = np.zeros((0, 0), dtype=np.float64)
            logdet_HGG = 0.0
            A_inv_GE = np.zeros((0, d_e), dtype=np.float64)
            A_inv_gG = np.zeros((0,), dtype=np.float64)

        tr_e = max(float(np.trace(H_EE)) / max(d_e, 1), 1e-12)
        Q_E = 0.5 * (H_EE + H_EE.T) - H_GE.T @ A_inv_GE + (lam_e * tr_e) * np.eye(d_e)
        Q_E = 0.5 * (Q_E + Q_E.T)
        c_E = g_E - H_GE.T @ A_inv_gG

        if not need_pred:
            # Profile REML 似然近似评估（用无约束快速岭解提速网格搜索，最终选定最优超参后跑精确 NNLS-QP！）
            theta_e_fast = np.maximum(np.linalg.solve(Q_E + 1e-9 * tr_e * np.eye(d_e), c_E), 0.0)
            gamma_g_fast = (A_inv_gG - A_inv_GE @ theta_e_fast) if r_g > 0 else np.zeros((0,), dtype=np.float64)
            res = y_flat - (G_flat @ gamma_g_fast if r_g > 0 else 0.0) - E_flat @ theta_e_fast
            Vres = Vy - (VG @ gamma_g_fast if r_g > 0 else 0.0) - VE @ theta_e_fast
            quad = max(float(np.dot(res, Vres)), 1e-12)
            nu = float(max(b * d_obs - well_rank, 1))
            nll_reml = 0.5 * (logdet_V + logdet_HGG + nu * math.log(quad / nu))
            return nll_reml, None

        theta_E = solve_nnls_qp_diff(
            torch.as_tensor(Q_E, dtype=torch.float64),
            torch.as_tensor(c_E, dtype=torch.float64),
        ).detach().cpu().numpy().astype(np.float64)
        gamma_G = (A_inv_gG - A_inv_GE @ theta_E) if r_g > 0 else np.zeros((0,), dtype=np.float64)
        res = y_flat - (G_flat @ gamma_G if r_g > 0 else 0.0) - E_flat @ theta_E
        Vres = (Vy - (VG @ gamma_G if r_g > 0 else 0.0) - VE @ theta_E).reshape(b, d_obs)

        # 通道级各向异性方差剖面估计（允许各轴有独立噪声刻度但无神经网络旋转）
        res_bd = res.reshape(b, d_obs)
        nu_per_d = float(max(b - well_rank / float(d_obs) - min(d_e, b) / float(d_obs), 1.0))
        sigma2_ch = np.maximum(np.sum(res_bd * Vres, axis=0) / nu_per_d, 1e-6)  # (d_obs,)
        sigma2_reml = float(np.mean(sigma2_ch))

        # 精确 Universal Kriging 均值与条件方差
        g_u = np.zeros((u_cnt, d_obs), dtype=np.float64)
        np.add.at(g_u, u_inv, Vres)
        K_qs = _matern52_iso(dist_qs, ell)
        r_mean_cfg = eta * (K_qs @ g_u)  # (M_cfg, d_obs)

        rhs_k = (K_qs * sqrt_wu[None, :]).T  # (U, M_cfg)
        sol_k = np.linalg.solve(L_B, rhs_k)
        var_space = np.maximum(eta * (1.0 - eta * np.sum(sol_k ** 2, axis=0)), 1e-6) + 1.0  # (M_cfg,)
        cov_krig_cfg = np.zeros((m_cfg, d_obs, d_obs), dtype=np.float64)
        for c in range(d_obs):
            cov_krig_cfg[:, c, c] = var_space * sigma2_ch[c]

        d_tot = r_g + d_e
        H_tot = np.zeros((d_tot, d_tot), dtype=np.float64)
        if r_g > 0:
            H_tot[:r_g, :r_g] = H_GG_reg
            H_tot[:r_g, r_g:] = H_GE
            H_tot[r_g:, :r_g] = H_GE.T
        H_tot[r_g:, r_g:] = 0.5 * (H_EE + H_EE.T) + (lam_e * tr_e) * np.eye(d_e)
        H_inv = np.linalg.inv(0.5 * (H_tot + H_tot.T) + 1e-9 * max(tr_e, 1e-6) * np.eye(d_tot))
        Sigma_GE = sigma2_reml * (0.5 * (H_inv + H_inv.T))

        return 0.0, {
            "gamma_G": gamma_G,
            "theta_E": theta_E,
            "r_mean_cfg": r_mean_cfg,
            "cov_krig_cfg": cov_krig_cfg,
            "Sigma_GE": Sigma_GE,
            "sigma2_reml": sigma2_reml,
            "best_ell": ell,
            "best_eta": eta,
        }

    # 粗网格初筛 + 围绕最优点局部精修，兼顾速度与全球最优稳定性
    best_score, best_pair = float("inf"), (0.45, 4.0)
    for ell_c in ell_grid:
        for eta_c in eta_grid:
            sc, _ = _eval_reml(ell_c, eta_c, need_pred=False)
            if sc < best_score:
                best_score, best_pair = sc, (ell_c, eta_c)
    ell0, eta0 = best_pair
    for ell_f in (ell0 * 0.72, ell0, ell0 * 1.35):
        for eta_f in (eta0 * 0.5, eta0, eta0 * 2.0):
            sc, _ = _eval_reml(float(np.clip(ell_f, 0.08, 3.0)), float(np.clip(eta_f, 0.1, 64.0)), need_pred=False)
            if sc < best_score:
                best_score, best_pair = sc, (float(np.clip(ell_f, 0.08, 3.0)), float(np.clip(eta_f, 0.1, 64.0)))
    _, sol = _eval_reml(best_pair[0], best_pair[1], need_pred=True)
    assert sol is not None
    return sol


class UniversalREMLGPPredictor:
    """S3：经典纯统计一步联合 Profile REML 通用 Kriging（Harville 1974 / Stein 1999，无神经网络）。"""

    baseline_name: str = "universal_reml_gp"

    def __init__(self, *, lam_g2: float = 2e-3, lam_e: float = 2e-3) -> None:
        self.lam_g2 = float(lam_g2)
        self.lam_e = float(lam_e)

    def __call__(self, req: UnifiedRequestV6) -> PredictionV10:
        vreq = validate_request_v10(req)
        ops = build_physics_operators_v10(vreq, include_offaxis_18=True)
        diag = extract_neural_diagnostics_v10(ops)
        ep = prepare_quotient_workspace_v10(ops, diag)
        phys, gr = ep.phys, ep.gr

        d_obs, y_tcp_t, xg_tcp_t, xe_tcp_t, _ = build_tcp_obs_system(phys)
        dist_ss = gr.pair_hybrid_dist.numpy().astype(np.float64)
        dist_qs = gr.qry_sup_hybrid_dist.numpy().astype(np.float64)
        u_inv_np = phys.sup_unique_inv.numpy()

        sol_end = _solve_universal_reml_domain_np(
            y_tcp_t.numpy(), xg_tcp_t.numpy(), xe_tcp_t.numpy(),
            well_rank=phys.well_rank, u_inv=u_inv_np, u_cnt=phys.u_cnt,
            dist_ss=dist_ss, dist_qs=dist_qs, lam_g2=self.lam_g2, lam_e=self.lam_e,
        )
        m_cfg = phys.m_cfg
        if d_obs == 6:
            r_tcp6 = sol_end["r_mean_cfg"]
            cov_tcp6 = sol_end["cov_krig_cfg"]
        else:
            r_tcp6 = np.zeros((m_cfg, 6), dtype=np.float64)
            r_tcp6[:, :3] = sol_end["r_mean_cfg"]
            cov_tcp6 = _make_rot_floor_6x6(sol_end["cov_krig_cfg"], float(sol_end["sigma2_reml"]))

        r_end_left = tcp_bal_to_left_phys_torch(torch.as_tensor(r_tcp6), phys.p_nom_qry_u_m)
        cov_krig_left = tcp_bal_cov_to_left_phys_cov_torch(torch.as_tensor(cov_tcp6), phys.p_nom_qry_u_m)
        Phi_GE_qry = torch.cat((phys.Phi_G_red_qry, phys.Phi_E_bal_qry), dim=-1)
        cov_epi_end = torch.einsum("mab,bc,mdc->mad", Phi_GE_qry, torch.as_tensor(sol_end["Sigma_GE"]), Phi_GE_qry)
        cov_end_cond = cov_krig_left[phys.query_indices] + cov_epi_end

        dq0_jnt_mrad, theta_e_jnt, r_jnt_cfg, cov_jnt_cond = None, None, None, None
        if phys.has_dual_encoder:
            assert phys.dq_enc_work_norm is not None and phys.tau_drv_bal_sup is not None
            assert phys.tanh_drv_bal_sup is not None and phys.Phi_E_jnt_bal_qry is not None
            b = phys.b
            X_G_j = np.broadcast_to(np.eye(6, dtype=np.float64)[None, :, :], (b, 6, 6)).copy()
            X_E_j = np.zeros((b, 6, 12), dtype=np.float64)
            t_drv = phys.tau_drv_bal_sup.numpy()
            t_odd = phys.tanh_drv_bal_sup.numpy()
            for j in range(6):
                X_E_j[:, j, j] = t_drv[:, j]
                X_E_j[:, j, 6 + j] = t_odd[:, j]
            sol_j = _solve_universal_reml_domain_np(
                phys.dq_enc_work_norm.numpy(), X_G_j, X_E_j,
                well_rank=6, u_inv=u_inv_np, u_cnt=phys.u_cnt,
                dist_ss=dist_ss, dist_qs=dist_qs, lam_g2=self.lam_g2, lam_e=self.lam_e,
            )
            dq0_jnt_mrad = torch.as_tensor(sol_j["gamma_G"])
            theta_e_jnt = torch.as_tensor(sol_j["theta_E"])
            r_jnt_cfg = torch.as_tensor(sol_j["r_mean_cfg"])
            Phi_GE_j = torch.cat((1e-3 * phys.A_adj_qry, phys.Phi_E_jnt_bal_qry), dim=-1)
            cov_end_cond = cov_end_cond + torch.einsum("mab,bc,mdc->mad", Phi_GE_j, torch.as_tensor(sol_j["Sigma_GE"]), Phi_GE_j)
            cov_jnt_cond = torch.as_tensor(sol_j["cov_krig_cfg"])[phys.query_indices]

        out = restore_from_quotient_v10(
            phys,
            gamma_g_end=torch.as_tensor(sol_end["gamma_G"]),
            theta_e_end=torch.as_tensor(sol_end["theta_E"]),
            r_end_cfg_left=r_end_left,
            cov_end_cond_left=cov_end_cond,
            dq0_jnt_mrad=dq0_jnt_mrad,
            theta_e_jnt=theta_e_jnt,
            r_jnt_cfg_mrad=r_jnt_cfg,
            cov_jnt_cond_mrad2=cov_jnt_cond,
        )
        return _pack_prediction(ep, ops.query_indices, req, out)


# ==============================================================================
# S4: Phys-ResMLP（物理 POE+VJM + 逐机残差神经网络混合补偿，Tan et al. RCIM 2023 / Cao et al. IEEE TIE 2022）
# ==============================================================================
class _PerRobotResMLP(nn.Module):
    """逐机在线拟合的 3 层残差 MLP（严格仅吃构型特征，带平滑 GELU 与异方差对角 log-var 头）。"""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden)
        self.block1 = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.block2 = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.mean_head = nn.Linear(hidden, out_dim)
        self.logvar_head = nn.Linear(hidden, out_dim)
        # 温和零初值保证训练初期平稳退化回物理基线
        nn.init.zeros_(self.mean_head.weight)
        nn.init.zeros_(self.mean_head.bias)
        nn.init.zeros_(self.logvar_head.weight)
        nn.init.constant_(self.logvar_head.bias, -1.0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.nn.functional.gelu(self.in_proj(x))
        h = h + 0.5 * self.block1(h)
        h = h + 0.5 * self.block2(h)
        mu = self.mean_head(h)
        logvar = self.logvar_head(h).clamp(-6.0, 3.0)
        return mu, logvar


def _fit_per_robot_resmlp(
    x_sup_u: np.ndarray,     # (U, F) 仅构型特征，零负载信息
    x_qry_u: np.ndarray,     # (M_cfg, F)
    res_bd: np.ndarray,      # (b, d)
    u_inv: np.ndarray,       # (b,)
    u_cnt: int,
    *,
    hidden: int = 64,
    steps: int = 120,
    lr: float = 8e-3,
    weight_decay: float = 3e-2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """在单台机械臂当前支持集唯一构型残余上在线训练轻量残差 MLP（带内部验证早停防小样本过拟合）。"""
    b, d = res_bd.shape
    w_u = np.bincount(u_inv, minlength=u_cnt).astype(np.float64)
    w_u_safe = np.maximum(w_u, 1.0)
    r_u = np.zeros((u_cnt, d), dtype=np.float64)
    np.add.at(r_u, u_inv, res_bd)
    r_u /= w_u_safe[:, None]

    # 极少样本（U < 12）时直接退化为安全零均值 + 经验方差，避免神经网络灾难性过拟合
    emp_var = np.maximum(np.var(res_bd, axis=0), 1e-4)
    if u_cnt < 12:
        m_cfg = x_qry_u.shape[0]
        cov_fb = np.zeros((m_cfg, d, d), dtype=np.float64)
        for c in range(d):
            cov_fb[:, c, c] = emp_var[c] * 1.5
        return np.zeros((m_cfg, d), dtype=np.float64), cov_fb

    # 内部确定性切分 85% 拟合 + 15% 早停验证（完全只使用当前支持集！）
    rng = np.random.default_rng(seed + u_cnt)
    perm = rng.permutation(u_cnt)
    n_val = max(2, int(round(0.15 * u_cnt)))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    # 零均值标准化输入与输出提升收敛稳定性
    x_mean = x_sup_u[tr_idx].mean(axis=0, keepdims=True)
    x_std = np.maximum(x_sup_u[tr_idx].std(axis=0, keepdims=True), 1e-3)
    xs_tr = torch.as_tensor((x_sup_u[tr_idx] - x_mean) / x_std, dtype=torch.float32)
    xs_va = torch.as_tensor((x_sup_u[val_idx] - x_mean) / x_std, dtype=torch.float32)
    xq = torch.as_tensor((x_qry_u - x_mean) / x_std, dtype=torch.float32)

    y_scale = np.maximum(np.std(r_u[tr_idx], axis=0, keepdims=True), 1e-3)
    ys_tr = torch.as_tensor(r_u[tr_idx] / y_scale, dtype=torch.float32)
    ys_va = torch.as_tensor(r_u[val_idx] / y_scale, dtype=torch.float32)
    wt_tr = torch.as_tensor(w_u_safe[tr_idx] / np.mean(w_u_safe[tr_idx]), dtype=torch.float32).unsqueeze(-1)

    torch.manual_seed(seed)
    net = _PerRobotResMLP(in_dim=x_sup_u.shape[1], out_dim=d, hidden=hidden)
    # 小样本自动加大权重衰减防过拟合
    eff_wd = weight_decay * (2.5 if u_cnt < 40 else 1.0)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=eff_wd)

    best_val_mse = float("inf")
    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    with torch.enable_grad():
        for step in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            mu_tr, lv_tr = net(xs_tr)
            if step < int(steps * 0.45):
                # 前半段专注稳健均方拟合
                loss = torch.mean(wt_tr * ((mu_tr - ys_tr) ** 2))
            else:
                # 后半段联合异方差高斯 NLL + MSE 校准方差头
                inv_v = torch.exp(-lv_tr)
                loss = torch.mean(wt_tr * (0.5 * ((mu_tr - ys_tr) ** 2) * inv_v + 0.5 * lv_tr + 0.5 * ((mu_tr - ys_tr) ** 2)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()

            if (step + 1) % 10 == 0 or step == steps - 1:
                with torch.no_grad():
                    mu_va, _ = net(xs_va)
                    v_mse = float(torch.mean((mu_va - ys_va) ** 2).item())
                    if v_mse < best_val_mse:
                        best_val_mse = v_mse
                        best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        mu_va, lv_va = net(xs_va)
        # 在内部验证集上做经验方差刻度校准，保证预测区间不严重欠覆盖
        va_sq = ((mu_va - ys_va) ** 2).numpy().astype(np.float64)
        va_pred_v = np.exp(lv_va.numpy().astype(np.float64))
        cal_ratio = float(np.clip(np.mean(va_sq / np.maximum(va_pred_v, 1e-4)), 0.5, 4.0))

        mu_q, lv_q = net(xq)
        r_mean_cfg = mu_q.numpy().astype(np.float64) * y_scale
        var_q = (np.exp(lv_q.numpy().astype(np.float64)) * cal_ratio) * (y_scale ** 2)
        var_q = np.maximum(var_q, 0.05 * emp_var[None, :] + 1e-5)

    m_cfg = x_qry_u.shape[0]
    cov_cfg = np.zeros((m_cfg, d, d), dtype=np.float64)
    for c in range(d):
        cov_cfg[:, c, c] = var_q[:, c]
    return r_mean_cfg, cov_cfg


class PhysResMLPPredictor:
    """S4：物理 POE+VJM 标定 + 逐机在线残差 MLP 混合补偿（Tan et al. RCIM 2023 / Cao et al. IEEE TIE 2022）。"""

    baseline_name: str = "phys_res_mlp"

    def __init__(
        self,
        *,
        lam_g2: float = 5e-3,
        lam_e: float = 5e-3,
        hidden: int = 64,
        steps: int = 120,
        lr: float = 8e-3,
        weight_decay: float = 3e-2,
    ) -> None:
        self.lam_g2 = float(lam_g2)
        self.lam_e = float(lam_e)
        self.hidden = int(hidden)
        self.steps = int(steps)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)

    def __call__(self, req: UnifiedRequestV6) -> PredictionV10:
        vreq = validate_request_v10(req)
        ops = build_physics_operators_v10(vreq, include_offaxis_18=True)
        diag = extract_neural_diagnostics_v10(ops)
        ep = prepare_quotient_workspace_v10(ops, diag)
        phys, gr = ep.phys, ep.gr

        d_obs, y_tcp_t, xg_tcp_t, xe_tcp_t, _ = build_tcp_obs_system(phys)
        sol_end = _solve_ge_ls_qp_np(
            y_tcp_t.numpy(), xg_tcp_t.numpy(), xe_tcp_t.numpy(),
            well_rank=phys.well_rank, lam_g2=self.lam_g2, lam_e=self.lam_e,
        )
        x_sup_u = gr.cfg_feat_sup_u.numpy().astype(np.float64)
        x_qry_u = gr.cfg_feat_qry_u.numpy().astype(np.float64)
        u_inv_np = phys.sup_unique_inv.numpy()

        r_tcp_cfg, cov_mlp_obs = _fit_per_robot_resmlp(
            x_sup_u, x_qry_u, sol_end["res_bd"], u_inv_np, phys.u_cnt,
            hidden=self.hidden, steps=self.steps, lr=self.lr, weight_decay=self.weight_decay,
        )
        m_cfg = phys.m_cfg
        if d_obs == 6:
            r_tcp6 = r_tcp_cfg
            cov_tcp6 = cov_mlp_obs
        else:
            r_tcp6 = np.zeros((m_cfg, 6), dtype=np.float64)
            r_tcp6[:, :3] = r_tcp_cfg
            cov_tcp6 = _make_rot_floor_6x6(cov_mlp_obs, float(sol_end["sigma2_scalar"]))

        r_end_left = tcp_bal_to_left_phys_torch(torch.as_tensor(r_tcp6), phys.p_nom_qry_u_m)
        cov_krig_left = tcp_bal_cov_to_left_phys_cov_torch(torch.as_tensor(cov_tcp6), phys.p_nom_qry_u_m)
        Phi_GE_qry = torch.cat((phys.Phi_G_red_qry, phys.Phi_E_bal_qry), dim=-1)
        cov_epi_end = torch.einsum("mab,bc,mdc->mad", Phi_GE_qry, torch.as_tensor(sol_end["Sigma_GE"]), Phi_GE_qry)
        cov_end_cond = cov_krig_left[phys.query_indices] + cov_epi_end

        dq0_jnt_mrad, theta_e_jnt, r_jnt_cfg, cov_jnt_cond = None, None, None, None
        if phys.has_dual_encoder:
            assert phys.dq_enc_work_norm is not None and phys.tau_drv_bal_sup is not None
            assert phys.tanh_drv_bal_sup is not None and phys.Phi_E_jnt_bal_qry is not None
            b = phys.b
            X_G_j = np.broadcast_to(np.eye(6, dtype=np.float64)[None, :, :], (b, 6, 6)).copy()
            X_E_j = np.zeros((b, 6, 12), dtype=np.float64)
            t_drv = phys.tau_drv_bal_sup.numpy()
            t_odd = phys.tanh_drv_bal_sup.numpy()
            for j in range(6):
                X_E_j[:, j, j] = t_drv[:, j]
                X_E_j[:, j, 6 + j] = t_odd[:, j]
            sol_j = _solve_ge_ls_qp_np(
                phys.dq_enc_work_norm.numpy(), X_G_j, X_E_j,
                well_rank=6, lam_g2=self.lam_g2, lam_e=self.lam_e,
            )
            r_j_cfg, cov_j_cfg = _fit_per_robot_resmlp(
                x_sup_u, x_qry_u, sol_j["res_bd"], u_inv_np, phys.u_cnt,
                hidden=self.hidden, steps=self.steps, lr=self.lr, weight_decay=self.weight_decay, seed=142,
            )
            dq0_jnt_mrad = torch.as_tensor(sol_j["gamma_G"])
            theta_e_jnt = torch.as_tensor(sol_j["theta_E"])
            r_jnt_cfg = torch.as_tensor(r_j_cfg)
            Phi_GE_j = torch.cat((1e-3 * phys.A_adj_qry, phys.Phi_E_jnt_bal_qry), dim=-1)
            cov_end_cond = cov_end_cond + torch.einsum("mab,bc,mdc->mad", Phi_GE_j, torch.as_tensor(sol_j["Sigma_GE"]), Phi_GE_j)
            cov_jnt_cond = torch.as_tensor(cov_j_cfg)[phys.query_indices]

        out = restore_from_quotient_v10(
            phys,
            gamma_g_end=torch.as_tensor(sol_end["gamma_G"]),
            theta_e_end=torch.as_tensor(sol_end["theta_E"]),
            r_end_cfg_left=r_end_left,
            cov_end_cond_left=cov_end_cond,
            dq0_jnt_mrad=dq0_jnt_mrad,
            theta_e_jnt=theta_e_jnt,
            r_jnt_cfg_mrad=r_jnt_cfg,
            cov_jnt_cond_mrad2=cov_jnt_cond,
        )
        return _pack_prediction(ep, ops.query_indices, req, out)


__all__ = [
    "POEVJMKronKrigPredictor",
    "POEVJMLSPredictor",
    "PhysResMLPPredictor",
    "UniversalREMLGPPredictor",
]
