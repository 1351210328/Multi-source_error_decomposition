"""V12 外部全球顶刊经典与混合单机 SOTA 对照基线（S1–S4，纯双真机视图 pose6d / pos3d，零虚拟先验）。

包含 4 个代表性单机在线标定/补偿基线：
1. `POEVJMLSPredictorV12`（S1: `poe_vjm_ls`）：POE 刚体 + 非负 18-DoF VJM 静力柔顺耦合标定（R ≡ 0）；
2. `POEVJMKronKrigPredictorV12`（S2: `poe_vjm_kron_krig`）：两步 POE+VJM + Kronecker 多输出各向异性 ARD Matérn-3/2 Kriging；
3. `UniversalREMLGPPredictorV12`（S3: `universal_reml_gp`）：纯统计一步联合 Profile REML 通用 Kriging（无神经网络）；
4. `PhysResMLPPredictorV12`（S4: `phys_res_mlp`）：POE+VJM + 逐机在线残差 MLP（支持显式随机种子 `721`, `721*2`, `721*3`）。
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize
import torch
from torch import nn

from src.core.types import UnifiedRequestV12
from src.io.contracts import validate_prediction_v12, validate_request_v12
from src.io.diagnostics import compute_hybrid_joint_distance_matrix_v12, extract_neural_diagnostics_v12
from src.io.physics_engine import build_physics_operators_v12
from src.metrics.metrics_v12 import PredictionV12
from src.models.qp_gpu_v12 import solve_nnls_qp_batched_gpu
from src.models.quotient_batched_v12 import (
    PreparedEpisodeV12,
    collate_episodes_v12,
    prepare_quotient_workspace_v12,
    restore_from_quotient_batched_v12,
    tcp_bal_cov_to_left_phys_cov_torch,
    tcp_bal_to_left_phys_torch,
)


def _solve_ge_ls_qp_np_v12(
    y_tcp: np.ndarray,
    xg_tcp: np.ndarray,
    xe_tcp: np.ndarray,
    well_rank: int,
    lam_g2: float,
    lam_e: float,
    cov_scale_floor: float = 1e-4,
) -> dict[str, np.ndarray | float]:
    """统一物理 POE 刚体 + 24D 非负广义 VJM 弹性耦合最小二乘（Zone-2 自身迹标定 + Schur + NNLS-QP）。"""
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
            tr_g2 = max(float(np.mean(np.diag(H_GG)[well_rank:])), 1e-12)
            pen_g[well_rank:] = lam_g2 * tr_g2
        H_GG_reg = 0.5 * (H_GG + H_GG.T) + np.diag(pen_g) + (1e-10 * tr_g) * np.eye(r_g)
        A_inv_GE = np.linalg.solve(H_GG_reg, H_GE)
        A_inv_gG = np.linalg.solve(H_GG_reg, g_G)
    else:
        tr_g = 1.0
        H_GG_reg = np.zeros((0, 0), dtype=np.float64)
        A_inv_GE = np.zeros((0, d_e), dtype=np.float64)
        A_inv_gG = np.zeros((0,), dtype=np.float64)

    tr_e = max(float(np.trace(H_EE)) / max(d_e, 1), 1e-12)
    Q_E = 0.5 * (H_EE + H_EE.T) - H_GE.T @ A_inv_GE + (lam_e * tr_e) * np.eye(d_e)
    Q_E = 0.5 * (Q_E + Q_E.T)
    c_E = g_E - H_GE.T @ A_inv_gG

    theta_E = solve_nnls_qp_batched_gpu(
        torch.as_tensor(Q_E, dtype=torch.float64),
        torch.as_tensor(c_E, dtype=torch.float64),
    ).detach().cpu().numpy().astype(np.float64)
    gamma_G = (A_inv_gG - A_inv_GE @ theta_E) if r_g > 0 else np.zeros((0,), dtype=np.float64)

    res_flat = y_flat - (G_flat @ gamma_G if r_g > 0 else 0.0) - E_flat @ theta_E
    res_bd = res_flat.reshape(b, d_obs)

    p_eff = min(well_rank + min(d_e, b // 2), max(b * d_obs - d_obs, 0))
    dof_scale = min(float(b * d_obs) / float(max(b * d_obs - p_eff, d_obs)), 4.0)
    sigma_res = (res_bd.T @ res_bd) / float(max(b, 1)) * dof_scale
    tr_r = max(float(np.trace(sigma_res)) / float(d_obs), cov_scale_floor)
    sigma_res = 0.5 * (sigma_res + sigma_res.T) + (0.05 * tr_r + cov_scale_floor) * np.eye(d_obs)

    d_tot = r_g + d_e
    H_tot = np.zeros((d_tot, d_tot), dtype=np.float64)
    if r_g > 0:
        H_tot[:r_g, :r_g] = H_GG_reg
        H_tot[:r_g, r_g:] = H_GE
        H_tot[r_g:, :r_g] = H_GE.T
    H_tot[r_g:, r_g:] = 0.5 * (H_EE + H_EE.T) + (lam_e * tr_e) * np.eye(d_e)
    sigma2_scalar = max(float(np.mean(res_flat ** 2)) * dof_scale, cov_scale_floor)
    H_inv = np.linalg.inv(0.5 * (H_tot + H_tot.T) + 1e-9 * max(tr_g, tr_e) * np.eye(d_tot))
    Sigma_GE = sigma2_scalar * (0.5 * (H_inv + H_inv.T))

    return {
        "gamma_G": gamma_G,
        "theta_E": theta_E,
        "res_bd": res_bd,
        "sigma_res": sigma_res,
        "sigma2_scalar": sigma2_scalar,
        "Sigma_GE": Sigma_GE,
    }


def _make_rot_floor_6x6(cov3_cfg: np.ndarray, sigma2: float) -> np.ndarray:
    m_cfg = cov3_cfg.shape[0]
    out = np.zeros((m_cfg, 6, 6), dtype=np.float64)
    out[:, :3, :3] = cov3_cfg
    rot_var = max(float(sigma2), 0.05)
    out[:, 3, 3] = rot_var
    out[:, 4, 4] = rot_var
    out[:, 5, 5] = rot_var
    return out


def _restore_single_classical_v12(
    ep: PreparedEpisodeV12,
    req: UnifiedRequestV12,
    *,
    gamma_g: np.ndarray,
    theta_e: np.ndarray,
    r_tcp6: np.ndarray,
    cov_tcp6: np.ndarray,
    sigma_ge: np.ndarray,
) -> PredictionV12:
    batch = collate_episodes_v12([ep])
    r_valid = ep.phys.valid_rank
    gamma_pad = torch.zeros((1, batch.r_valid_max), dtype=torch.float64)
    if r_valid > 0:
        gamma_pad[0, :r_valid] = torch.as_tensor(gamma_g, dtype=torch.float64)
    theta_t = torch.as_tensor(theta_e, dtype=torch.float64).unsqueeze(0)

    r_end_left = tcp_bal_to_left_phys_torch(
        torch.as_tensor(r_tcp6, dtype=torch.float64).unsqueeze(0), batch.p_nom_qry_u_m
    )
    cov_krig_left = tcp_bal_cov_to_left_phys_cov_torch(
        torch.as_tensor(cov_tcp6, dtype=torch.float64).unsqueeze(0), batch.p_nom_qry_u_m
    )
    q_idx_cov = batch.query_indices.view(1, batch.m_cond_max, 1, 1).expand(1, batch.m_cond_max, 6, 6)
    cov_krig_cond = torch.gather(cov_krig_left, 1, q_idx_cov)

    d_tot = batch.r_valid_max + 24
    sig_pad = torch.zeros((1, d_tot, d_tot), dtype=torch.float64)
    if r_valid > 0:
        sig_pad[0, :r_valid, :r_valid] = torch.as_tensor(sigma_ge[:r_valid, :r_valid], dtype=torch.float64)
        sig_pad[0, :r_valid, batch.r_valid_max:] = torch.as_tensor(sigma_ge[:r_valid, r_valid:], dtype=torch.float64)
        sig_pad[0, batch.r_valid_max:, :r_valid] = torch.as_tensor(sigma_ge[r_valid:, :r_valid], dtype=torch.float64)
    sig_pad[0, batch.r_valid_max:, batch.r_valid_max:] = torch.as_tensor(sigma_ge[r_valid:, r_valid:], dtype=torch.float64)
    Phi_GE_qry = torch.cat((batch.Phi_G_red_qry, batch.Phi_E_bal_qry), dim=-1)
    cov_epi_end = torch.einsum("bmij,bjk,bmlk->bmil", Phi_GE_qry, sig_pad, Phi_GE_qry)
    cov_end_cond = cov_krig_cond + cov_epi_end

    out = restore_from_quotient_batched_v12(
        batch,
        gamma_g_end=gamma_pad,
        theta_e_end=theta_t,
        r_end_cfg_left=r_end_left,
        cov_end_cond_left=cov_end_cond,
    )
    m_cond, m_cfg = ep.phys.m_cond, ep.phys.m_cfg
    pred = PredictionV12(
        y_hat=out.y_hat[0, :m_cond].detach().cpu().numpy().astype(np.float64),
        g_hat=out.g_hat[0, :m_cond].detach().cpu().numpy().astype(np.float64),
        e_hat=out.e_hat[0, :m_cond].detach().cpu().numpy().astype(np.float64),
        r_mean=out.r_mean[0, :m_cfg].detach().cpu().numpy().astype(np.float64),
        config_indices=ep.phys.query_indices.numpy().copy(),
        pred_cov=out.pred_cov[0, :m_cond].detach().cpu().numpy().astype(np.float64),
    )
    validate_prediction_v12(pred, req)
    return pred


# ==============================================================================
# S1: POE-VJM-LS
# ==============================================================================
class POEVJMLSPredictorV12:
    """S1：纯物理 POE 刚体运动学 + 非负 18-DoF VJM 静力弹性耦合标定基线（R ≡ 0）。"""

    baseline_name: str = "poe_vjm_ls"

    def __init__(self, *, lam_g2: float = 5e-3, lam_e: float = 1e-2) -> None:
        self.lam_g2 = float(lam_g2)
        self.lam_e = float(lam_e)

    def __call__(self, req: UnifiedRequestV12) -> PredictionV12:
        vreq = validate_request_v12(req)
        ops = build_physics_operators_v12(vreq, include_offaxis_18=True)
        diag = extract_neural_diagnostics_v12(ops)
        ep = prepare_quotient_workspace_v12(ops, diag)
        phys = ep.phys

        sol = _solve_ge_ls_qp_np_v12(
            phys.y_tcp.numpy(), phys.X_G_tcp.numpy(), phys.X_E_tcp.numpy(),
            well_rank=phys.well_rank, lam_g2=self.lam_g2, lam_e=self.lam_e,
        )
        m_cfg, d_obs = phys.m_cfg, phys.d_obs
        r_tcp6 = np.zeros((m_cfg, 6), dtype=np.float64)
        cov_res = np.broadcast_to(sol["sigma_res"][None, :, :], (m_cfg, d_obs, d_obs)).copy()
        cov_tcp6 = cov_res if d_obs == 6 else _make_rot_floor_6x6(cov_res, float(sol["sigma2_scalar"]))
        return _restore_single_classical_v12(
            ep, req,
            gamma_g=sol["gamma_G"], theta_e=sol["theta_E"],
            r_tcp6=r_tcp6, cov_tcp6=cov_tcp6, sigma_ge=sol["Sigma_GE"],
        )


# ==============================================================================
# S2: POE-VJM + Kronecker Kriging (Min et al., IEEE TIE 2024)
# ==============================================================================
def _ard_matern32_blocks(du_ss: np.ndarray, du_qs: np.ndarray, ell: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inv_l = 1.0 / np.maximum(ell, 1e-3)
    r_ss = np.sqrt(np.maximum(np.sum((du_ss * inv_l[None, None, :]) ** 2, axis=-1), 0.0))
    s_ss = math.sqrt(3.0) * r_ss
    K_ss = (1.0 + s_ss) * np.exp(-s_ss)

    r_qs = np.sqrt(np.maximum(np.sum((du_qs * inv_l[None, None, :]) ** 2, axis=-1), 0.0))
    s_qs = math.sqrt(3.0) * r_qs
    K_qs = (1.0 + s_qs) * np.exp(-s_qs)
    return 0.5 * (K_ss + K_ss.T), K_qs


def _fit_kronecker_kriging_mle(
    res_bd: np.ndarray,
    u_inv: np.ndarray,
    u_cnt: int,
    du_ss: np.ndarray,
    du_qs: np.ndarray,
    *,
    init_ell: float = 0.65,
    init_nugget: float = 0.12,
    max_iter: int = 25,
) -> tuple[np.ndarray, np.ndarray]:
    b, d = res_bd.shape
    w_u = np.bincount(u_inv, minlength=u_cnt).astype(np.float64)
    w_u_safe = np.maximum(w_u, 1.0)
    r_u = np.zeros((u_cnt, d), dtype=np.float64)
    np.add.at(r_u, u_inv, res_bd)
    r_u /= w_u_safe[:, None]

    diff_rep = res_bd - r_u[u_inv]
    n_rep_dof = max(b - u_cnt, 0)
    var_within = (diff_rep.T @ diff_rep) / float(n_rep_dof) if n_rep_dof >= d else None

    if u_cnt < 4:
        sig_fb = (res_bd.T @ res_bd) / float(max(b, 1)) + 1e-4 * np.eye(d)
        return np.zeros((du_qs.shape[0], d), dtype=np.float64), np.broadcast_to(sig_fb[None], (du_qs.shape[0], d, d)).copy()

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
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, r_u))
        S_ch = (r_u.T @ alpha) / float(u_cnt)
        S_ch = 0.5 * (S_ch + S_ch.T) + 1e-8 * eye_d
        sign, logdet_S = np.linalg.slogdet(S_ch)
        if sign <= 0.0:
            return 1e12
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
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, r_u))
    r_mean_cfg = K_qs @ alpha

    dof_f = min(float(u_cnt) / float(max(u_cnt - 3, 1)), 2.0)
    S_ch = ((r_u.T @ alpha) / float(u_cnt)) * dof_f
    S_ch = 0.5 * (S_ch + S_ch.T)
    tr_s = max(float(np.trace(S_ch)) / float(d), 1e-5)
    S_ch = S_ch + (0.02 * tr_s + 1e-5) * eye_d

    v_mat = np.linalg.solve(L, K_qs.T)
    var_space = np.maximum(1.0 - np.sum(v_mat ** 2, axis=0), 1e-4) + nug_opt
    cov_cfg = var_space[:, None, None] * S_ch[None, :, :]
    if var_within is not None:
        cov_cfg = cov_cfg + 0.15 * (0.5 * (var_within + var_within.T))[None, :, :]
    return r_mean_cfg, cov_cfg


class POEVJMKronKrigPredictorV12:
    """S2：两步物理 POE+VJM + Kronecker 多输出各向异性 Kriging（Min et al., IEEE TIE 2024）。"""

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

    def __call__(self, req: UnifiedRequestV12) -> PredictionV12:
        vreq = validate_request_v12(req)
        ops = build_physics_operators_v12(vreq, include_offaxis_18=True)
        diag = extract_neural_diagnostics_v12(ops)
        ep = prepare_quotient_workspace_v12(ops, diag)
        phys, gr = ep.phys, ep.gr

        sol = _solve_ge_ls_qp_np_v12(
            phys.y_tcp.numpy(), phys.X_G_tcp.numpy(), phys.X_E_tcp.numpy(),
            well_rank=phys.well_rank, lam_g2=self.lam_g2, lam_e=self.lam_e,
        )
        r_tcp_cfg, cov_krig_obs = _fit_kronecker_kriging_mle(
            sol["res_bd"],
            phys.sup_unique_inv.numpy(),
            phys.u_cnt,
            gr.pair_du.numpy().astype(np.float64),
            gr.qry_sup_du.numpy().astype(np.float64),
            init_ell=self.init_ell,
            init_nugget=self.init_nugget,
            max_iter=self.max_iter,
        )
        m_cfg, d_obs = phys.m_cfg, phys.d_obs
        if d_obs == 6:
            r_tcp6, cov_tcp6 = r_tcp_cfg, cov_krig_obs
        else:
            r_tcp6 = np.zeros((m_cfg, 6), dtype=np.float64)
            r_tcp6[:, :3] = r_tcp_cfg
            cov_tcp6 = _make_rot_floor_6x6(cov_krig_obs, float(sol["sigma2_scalar"]))
        return _restore_single_classical_v12(
            ep, req,
            gamma_g=sol["gamma_G"], theta_e=sol["theta_E"],
            r_tcp6=r_tcp6, cov_tcp6=cov_tcp6, sigma_ge=sol["Sigma_GE"],
        )


# ==============================================================================
# S3: Universal-REML-GP (Harville 1974 / Stein 1999)
# ==============================================================================
def _matern52_iso(dist_mat: np.ndarray, ell: float) -> np.ndarray:
    s = math.sqrt(5.0) * (dist_mat / max(ell, 1e-3))
    return (1.0 + s + (s * s) / 3.0) * np.exp(-s)


def _solve_universal_reml_domain_np(
    y_obs: np.ndarray,
    X_G: np.ndarray,
    X_E: np.ndarray,
    well_rank: int,
    u_inv: np.ndarray,
    u_cnt: int,
    dist_ss: np.ndarray,
    dist_qs: np.ndarray,
    lam_g2: float,
    lam_e: float,
    ell_grid: tuple[float, ...] = (0.25, 0.45, 0.75, 1.25),
    eta_grid: tuple[float, ...] = (1.0, 4.0, 16.0),
) -> dict[str, np.ndarray | float]:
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
    M_all = np.concatenate((X_G, X_E, y_obs[:, :, None]), axis=-1)

    def _eval_reml(ell: float, eta: float, need_pred: bool = False):
        K_ss = _matern52_iso(dist_ss, ell)
        K_sc = (sqrt_wu[:, None] * K_ss) * sqrt_wu[None, :]
        B_u = eye_u + eta * K_sc + 1e-6 * eye_u
        L_B = np.linalg.cholesky(B_u)
        logdet_V = float(d_obs) * 2.0 * float(np.sum(np.log(np.diag(L_B))))

        p_dim = M_all.shape[-1]
        S_u = np.zeros((u_cnt, d_obs, p_dim), dtype=np.float64)
        np.add.at(S_u, u_inv, M_all)
        S_norm = (inv_sqrt_wu[:, None, None] * S_u).reshape(u_cnt, d_obs * p_dim)
        B_inv_S = np.linalg.solve(L_B.T, np.linalg.solve(L_B, S_norm)).reshape(u_cnt, d_obs, p_dim)
        delta_u = (S_norm.reshape(u_cnt, d_obs, p_dim) - B_inv_S) * inv_sqrt_wu[:, None, None]
        Vinv_M = (M_all - delta_u[u_inv]).reshape(b * d_obs, p_dim)

        VG, VE, Vy = Vinv_M[:, :r_g], Vinv_M[:, r_g : r_g + d_e], Vinv_M[:, -1]
        H_GG = G_flat.T @ VG
        H_GE = G_flat.T @ VE
        H_EE = E_flat.T @ VE
        g_G = G_flat.T @ Vy
        g_E = E_flat.T @ Vy

        if r_g > 0:
            tr_g = max(float(np.trace(H_GG)) / max(r_g, 1), 1e-12)
            pen_g = np.zeros((r_g,), dtype=np.float64)
            if well_rank < r_g:
                tr_g2 = max(float(np.mean(np.diag(H_GG)[well_rank:])), 1e-12)
                pen_g[well_rank:] = lam_g2 * tr_g2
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
            theta_e_fast = np.maximum(np.linalg.solve(Q_E + 1e-9 * tr_e * np.eye(d_e), c_E), 0.0)
            gamma_g_fast = (A_inv_gG - A_inv_GE @ theta_e_fast) if r_g > 0 else np.zeros((0,), dtype=np.float64)
            res = y_flat - (G_flat @ gamma_g_fast if r_g > 0 else 0.0) - E_flat @ theta_e_fast
            Vres = Vy - (VG @ gamma_g_fast if r_g > 0 else 0.0) - VE @ theta_e_fast
            quad = max(float(np.dot(res, Vres)), 1e-12)
            nu = float(max(b * d_obs - well_rank, 1))
            return 0.5 * (logdet_V + logdet_HGG + nu * math.log(quad / nu)), None

        theta_E = solve_nnls_qp_batched_gpu(
            torch.as_tensor(Q_E, dtype=torch.float64),
            torch.as_tensor(c_E, dtype=torch.float64),
        ).detach().cpu().numpy().astype(np.float64)
        gamma_G = (A_inv_gG - A_inv_GE @ theta_E) if r_g > 0 else np.zeros((0,), dtype=np.float64)
        res = y_flat - (G_flat @ gamma_G if r_g > 0 else 0.0) - E_flat @ theta_E
        Vres = (Vy - (VG @ gamma_G if r_g > 0 else 0.0) - VE @ theta_E).reshape(b, d_obs)

        res_bd = res.reshape(b, d_obs)
        nu_per_d = float(max(b - well_rank / float(d_obs) - min(d_e, b) / float(d_obs), 1.0))
        sigma2_ch = np.maximum(np.sum(res_bd * Vres, axis=0) / nu_per_d, 1e-6)
        sigma2_reml = float(np.mean(sigma2_ch))

        g_u = np.zeros((u_cnt, d_obs), dtype=np.float64)
        np.add.at(g_u, u_inv, Vres)
        K_qs = _matern52_iso(dist_qs, ell)
        r_mean_cfg = eta * (K_qs @ g_u)

        rhs_k = (K_qs * sqrt_wu[None, :]).T
        sol_k = np.linalg.solve(L_B, rhs_k)
        var_space = np.maximum(eta * (1.0 - eta * np.sum(sol_k ** 2, axis=0)), 1e-6) + 1.0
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
        }

    best_score, best_pair = float("inf"), (0.45, 4.0)
    for ell_c in ell_grid:
        for eta_c in eta_grid:
            sc, _ = _eval_reml(ell_c, eta_c, need_pred=False)
            if sc < best_score:
                best_score, best_pair = sc, (ell_c, eta_c)
    ell0, eta0 = best_pair
    for ell_f in (ell0 * 0.72, ell0, ell0 * 1.35):
        for eta_f in (eta0 * 0.5, eta0, eta0 * 2.0):
            ef = float(np.clip(ell_f, 0.08, 3.0))
            tf = float(np.clip(eta_f, 0.1, 64.0))
            sc, _ = _eval_reml(ef, tf, need_pred=False)
            if sc < best_score:
                best_score, best_pair = sc, (ef, tf)
    _, sol = _eval_reml(best_pair[0], best_pair[1], need_pred=True)
    assert sol is not None
    return sol


class UniversalREMLGPPredictorV12:
    """S3：经典纯统计一步联合 Profile REML 通用 Kriging（Harville 1974 / Stein 1999，无神经网络）。"""

    baseline_name: str = "universal_reml_gp"

    def __init__(self, *, lam_g2: float = 2e-3, lam_e: float = 2e-3) -> None:
        self.lam_g2 = float(lam_g2)
        self.lam_e = float(lam_e)

    def __call__(self, req: UnifiedRequestV12) -> PredictionV12:
        vreq = validate_request_v12(req)
        ops = build_physics_operators_v12(vreq, include_offaxis_18=True)
        diag = extract_neural_diagnostics_v12(ops)
        ep = prepare_quotient_workspace_v12(ops, diag)
        phys, gr = ep.phys, ep.gr

        u_cnt = phys.u_cnt
        u_inv_np = phys.sup_unique_inv.numpy()
        first_idx = np.zeros((u_cnt,), dtype=np.int64)
        seen = np.zeros((u_cnt,), dtype=bool)
        for i in range(phys.b):
            ui = int(u_inv_np[i])
            if not seen[ui]:
                first_idx[ui] = i
                seen[ui] = True
        dist_ss = gr.pair_hybrid_dist.numpy().astype(np.float64)
        dist_qs = compute_hybrid_joint_distance_matrix_v12(
            ops.query_q,
            ops.q_sup[first_idx],
            diag.gr_branch.u_qry_unique,
            diag.gr_branch.u_sup_unique,
            ops.joint_limits_rad,
        )

        sol = _solve_universal_reml_domain_np(
            phys.y_tcp.numpy(), phys.X_G_tcp.numpy(), phys.X_E_tcp.numpy(),
            well_rank=phys.well_rank, u_inv=u_inv_np, u_cnt=u_cnt,
            dist_ss=dist_ss, dist_qs=dist_qs, lam_g2=self.lam_g2, lam_e=self.lam_e,
        )
        m_cfg, d_obs = phys.m_cfg, phys.d_obs
        if d_obs == 6:
            r_tcp6, cov_tcp6 = sol["r_mean_cfg"], sol["cov_krig_cfg"]
        else:
            r_tcp6 = np.zeros((m_cfg, 6), dtype=np.float64)
            r_tcp6[:, :3] = sol["r_mean_cfg"]
            cov_tcp6 = _make_rot_floor_6x6(sol["cov_krig_cfg"], float(sol["sigma2_reml"]))
        return _restore_single_classical_v12(
            ep, req,
            gamma_g=sol["gamma_G"], theta_e=sol["theta_E"],
            r_tcp6=r_tcp6, cov_tcp6=cov_tcp6, sigma_ge=sol["Sigma_GE"],
        )


# ==============================================================================
# S4: Phys-ResMLP（支持 721, 721*2, 721*3 多种子独立评测）
# ==============================================================================
class _PerRobotResMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden)
        self.block1 = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.block2 = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.mean_head = nn.Linear(hidden, out_dim)
        self.logvar_head = nn.Linear(hidden, out_dim)
        nn.init.zeros_(self.mean_head.weight)
        nn.init.zeros_(self.mean_head.bias)
        nn.init.zeros_(self.logvar_head.weight)
        nn.init.constant_(self.logvar_head.bias, -1.0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.nn.functional.gelu(self.in_proj(x))
        h = h + 0.5 * self.block1(h)
        h = h + 0.5 * self.block2(h)
        return self.mean_head(h), self.logvar_head(h).clamp(-6.0, 3.0)


def _fit_per_robot_resmlp(
    x_sup_u: np.ndarray,
    x_qry_u: np.ndarray,
    res_bd: np.ndarray,
    u_inv: np.ndarray,
    u_cnt: int,
    *,
    hidden: int = 64,
    steps: int = 120,
    lr: float = 8e-3,
    weight_decay: float = 3e-2,
    seed: int = 721,
) -> tuple[np.ndarray, np.ndarray]:
    b, d = res_bd.shape
    w_u = np.bincount(u_inv, minlength=u_cnt).astype(np.float64)
    w_u_safe = np.maximum(w_u, 1.0)
    r_u = np.zeros((u_cnt, d), dtype=np.float64)
    np.add.at(r_u, u_inv, res_bd)
    r_u /= w_u_safe[:, None]

    emp_var = np.maximum(np.var(res_bd, axis=0), 1e-4)
    if u_cnt < 12:
        m_cfg = x_qry_u.shape[0]
        cov_fb = np.zeros((m_cfg, d, d), dtype=np.float64)
        for c in range(d):
            cov_fb[:, c, c] = emp_var[c] * 1.5
        return np.zeros((m_cfg, d), dtype=np.float64), cov_fb

    rng = np.random.default_rng(int(seed) + u_cnt)
    perm = rng.permutation(u_cnt)
    n_val = max(2, int(round(0.15 * u_cnt)))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    x_mean = x_sup_u[tr_idx].mean(axis=0, keepdims=True)
    x_std = np.maximum(x_sup_u[tr_idx].std(axis=0, keepdims=True), 1e-3)
    xs_tr = torch.as_tensor((x_sup_u[tr_idx] - x_mean) / x_std, dtype=torch.float32)
    xs_va = torch.as_tensor((x_sup_u[val_idx] - x_mean) / x_std, dtype=torch.float32)
    xq = torch.as_tensor((x_qry_u - x_mean) / x_std, dtype=torch.float32)

    y_scale = np.maximum(np.std(r_u[tr_idx], axis=0, keepdims=True), 1e-3)
    ys_tr = torch.as_tensor(r_u[tr_idx] / y_scale, dtype=torch.float32)
    ys_va = torch.as_tensor(r_u[val_idx] / y_scale, dtype=torch.float32)
    wt_tr = torch.as_tensor(w_u_safe[tr_idx] / np.mean(w_u_safe[tr_idx]), dtype=torch.float32).unsqueeze(-1)

    torch.manual_seed(int(seed))
    net = _PerRobotResMLP(in_dim=x_sup_u.shape[1], out_dim=d, hidden=hidden)
    eff_wd = weight_decay * (2.5 if u_cnt < 40 else 1.0)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=eff_wd)

    best_val_mse = float("inf")
    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    with torch.enable_grad():
        for step in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            mu_tr, lv_tr = net(xs_tr)
            if step < int(steps * 0.45):
                loss = torch.mean(wt_tr * ((mu_tr - ys_tr) ** 2))
            else:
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


class PhysResMLPPredictorV12:
    """S4：物理 POE+VJM + 逐机在线残差 MLP 混合补偿（Tan et al. RCIM 2023 / Cao et al. IEEE TIE 2022）。"""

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
        seed: int = 721,
    ) -> None:
        self.lam_g2 = float(lam_g2)
        self.lam_e = float(lam_e)
        self.hidden = int(hidden)
        self.steps = int(steps)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)

    def __call__(self, req: UnifiedRequestV12) -> PredictionV12:
        vreq = validate_request_v12(req)
        ops = build_physics_operators_v12(vreq, include_offaxis_18=True)
        diag = extract_neural_diagnostics_v12(ops)
        ep = prepare_quotient_workspace_v12(ops, diag)
        phys, gr = ep.phys, ep.gr

        sol = _solve_ge_ls_qp_np_v12(
            phys.y_tcp.numpy(), phys.X_G_tcp.numpy(), phys.X_E_tcp.numpy(),
            well_rank=phys.well_rank, lam_g2=self.lam_g2, lam_e=self.lam_e,
        )
        r_tcp_cfg, cov_mlp_obs = _fit_per_robot_resmlp(
            gr.cfg_feat_sup_u.numpy().astype(np.float64),
            gr.cfg_feat_qry_u.numpy().astype(np.float64),
            sol["res_bd"],
            phys.sup_unique_inv.numpy(),
            phys.u_cnt,
            hidden=self.hidden,
            steps=self.steps,
            lr=self.lr,
            weight_decay=self.weight_decay,
            seed=self.seed,
        )
        m_cfg, d_obs = phys.m_cfg, phys.d_obs
        if d_obs == 6:
            r_tcp6, cov_tcp6 = r_tcp_cfg, cov_mlp_obs
        else:
            r_tcp6 = np.zeros((m_cfg, 6), dtype=np.float64)
            r_tcp6[:, :3] = r_tcp_cfg
            cov_tcp6 = _make_rot_floor_6x6(cov_mlp_obs, float(sol["sigma2_scalar"]))
        return _restore_single_classical_v12(
            ep, req,
            gamma_g=sol["gamma_G"], theta_e=sol["theta_E"],
            r_tcp6=r_tcp6, cov_tcp6=cov_tcp6, sigma_ge=sol["Sigma_GE"],
        )


__all__ = [
    "POEVJMKronKrigPredictorV12",
    "POEVJMLSPredictorV12",
    "PhysResMLPPredictorV12",
    "UniversalREMLGPPredictorV12",
]
