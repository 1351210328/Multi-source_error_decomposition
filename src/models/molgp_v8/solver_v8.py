"""Unified Single-Pass Operator-Orthogonal & Cone-Consistent SE(3) GP Solver (MO-LGP v8).

Key mathematical advances & bug fixes over legacy v6/v7 solvers:
1. Exact Universal-Kriging Epistemic Sensitivity Operator:
       D_net(q*, w*) = B_qry(q*, w*) L_z - K_{perp, *S} V^{-1} B_S L_z
   (Legacy solvers omitted the primary `B_qry L_z` term, causing severe under-coverage in
   `no_orientation` [cov95=0.483], `no_load`, small budgets, and extrapolations, while forcing
   the aleatoric repeatability head to inflate by ~3.8x during NLL training.)
2. Differentiable Cone-Consistent Mean & Square-Root Covariance Update:
   Smoothly couples the positive compliance cone projection theta_E^+ = softplus_tau(theta_E^{unc})
   with both the Mahalanobis Schur mean update on theta_G AND the conditional Schur covariance
   contraction J_cone J_cone^T -> Sigma_{GG} - Sigma_{GE} Sigma_{EE}^{-1} Sigma_{EG} at cone boundaries.
3. Clean Removal of Redundant 2-Stage Heuristic Online-EB Re-Solve Patch (retaining an optional
   single-factor flag `legacy_eb_patch=False` solely for controlled ablation verification).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from src.models.ger_aolgp_v7.aolgp_solver import (
    _CompressedSites,
    build_operator_orthogonal_factors,
    eval_psi_factors,
    halton_sequence_6d,
)
from src.models.ger_phyj.basis import GEOMETRY_DIM, chart_exp_position_and_jacobian
from src.models.ger_phyj.solver import matern32_ard

__all__ = [
    "MOLGPSolveResult",
    "MOLGPSolverV8",
    "build_operator_orthogonal_factors",
    "eval_psi_factors",
    "halton_sequence_6d",
]


def _cone_consistent_mean_and_whitened_root(
    z_raw: torch.Tensor,       # [d] unconstrained Gaussian MAP
    mu_z: torch.Tensor,        # [d]
    chol_z: torch.Tensor,      # [d, d] lower Cholesky of prior covariance
    inv_root: torch.Tensor,    # [d, d] L_prec^{-1} so unconstrained Cov(u | D_S) = inv_root^T @ inv_root
    *,
    g_dim: int = GEOMETRY_DIM,
    enable_cone: bool = True,
    enable_schur: bool = True,
    e_floor_frac: float = 0.0,
    tau: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (z_map [d], u_eff [d], cone_u_root [d, d]) where Cov_cone(u | D_S) = cone_u_root^T @ cone_u_root."""
    if not enable_cone or z_raw.shape[0] <= g_dim:
        u_eff = torch.linalg.solve_triangular(chol_z, (z_raw - mu_z).unsqueeze(-1), upper=False).squeeze(-1)
        return z_raw, u_eff, inv_root

    z_g_unc = z_raw[:g_dim]
    z_e_unc = z_raw[g_dim:]
    d_e = z_e_unc.shape[0]
    floor_e = torch.zeros(d_e, dtype=z_raw.dtype, device=z_raw.device)
    if e_floor_frac > 0.0 and g_dim == GEOMETRY_DIM and d_e >= 6:
        floor_e[:6] = float(e_floor_frac) * torch.clamp(mu_z[g_dim:g_dim + 6], min=1e-5)

    scaled = (z_e_unc - floor_e) / tau
    z_e_pos = floor_e + F.softplus(scaled) * tau
    gate = torch.sigmoid(scaled)  # [d_e] in (0, 1): local cone tangent activation
    delta_e = z_e_pos - z_e_unc

    # Unconstrained parameter covariance factor C = chol_z @ inv_root^T -> Sigma_{z|D} = C @ C^T
    C = torch.matmul(chol_z, inv_root.transpose(-1, -2))  # [d, d]
    C_g = C[:g_dim, :]                                    # [g_dim, d]
    C_e = C[g_dim:, :]                                    # [d_e, d]

    if enable_schur:
        d_e = z_e_unc.shape[0]
        eye_e = torch.eye(d_e, dtype=torch.float64, device=z_raw.device)
        Sigma_ge = torch.matmul(C_g, C_e.transpose(-1, -2))
        Sigma_ee = torch.matmul(C_e, C_e.transpose(-1, -2)) + 1e-8 * eye_e
        L_ee = torch.linalg.cholesky(0.5 * (Sigma_ee + Sigma_ee.T))

        alpha_e = torch.cholesky_solve(delta_e.unsqueeze(-1), L_ee, upper=False).squeeze(-1)
        z_g_star = z_g_unc + torch.matmul(Sigma_ge, alpha_e)

        # Smooth cone-consistent covariance factor J_cone [d, d]:
        # When gate -> 1 (interior): J_cone = C.
        # When gate -> 0 (boundary): J_cone_e = 0, J_cone_g @ J_cone_g^T = Sigma_GG - Sigma_GE Sigma_EE^{-1} Sigma_EG.
        damped_Ce = (1.0 - gate)[:, None] * C_e
        gain_T = torch.cholesky_solve(damped_Ce, L_ee, upper=False)  # Sigma_EE^{-1} (1 - gate) C_e
        J_g = C_g - torch.matmul(Sigma_ge, gain_T)
        J_e = gate[:, None] * C_e
        J_cone = torch.cat((J_g, J_e), dim=0)
    else:
        z_g_star = z_g_unc
        J_e = gate[:, None] * C_e
        J_cone = torch.cat((C_g, J_e), dim=0)

    z_map = torch.cat((z_g_star, z_e_pos), dim=0)
    u_eff = torch.linalg.solve_triangular(chol_z, (z_map - mu_z).unsqueeze(-1), upper=False).squeeze(-1)
    # Transform parameter-space factor J_cone back to whitened u-space: cone_u_root^T = chol_z^{-1} J_cone
    cone_u_root_T = torch.linalg.solve_triangular(chol_z, J_cone, upper=False)
    return z_map, u_eff, cone_u_root_T.transpose(-1, -2)


@dataclass
class MOLGPSolveResult:
    z_map: torch.Tensor             # [d] posterior parameter estimate
    g_hat: torch.Tensor             # [Q_rows, 6] predicted geometric error
    e_hat: torch.Tensor             # [Q_rows, 6] predicted elastic error
    r_mean_norm: torch.Tensor       # [M_cfg, 6] normalized by r_scale_eff
    reduction: torch.Tensor         # [6, U, M_cfg] (full_axis_mode=True) or [R_eff, M_cfg, 6] (False)
    gp_u_sens: torch.Tensor         # [d, M_cfg, 6] physical-unit d(r_hat)/d(u) sensitivity (= s_a * products[1:])
    cone_u_root: torch.Tensor       # [d, d] cone-consistent whitened posterior covariance root
    P_qry: torch.Tensor             # [Q_rows, 6, d] query physical sensitivity B_qry @ chol_z
    r_scale_eff: torch.Tensor       # [6] effective GP amplitude
    r_length: torch.Tensor          # [6] ARD lengthscales
    full_axis_mode: bool
    psi_qry: torch.Tensor | None    # [6, M_cfg, d_p]
    k_diag_qry: torch.Tensor        # [M_cfg, 6]
    gamma_gp: torch.Tensor          # [6] single-pass Cochran structural (GP + epistemic) scale
    gamma_cond: torch.Tensor        # [6] single-pass Cochran condition (within-pose noise) scale


class MOLGPSolverV8:
    """Clean single-pass Operator-Orthogonal & Cone-Consistent SE(3) Laplace-GN GP Solver."""

    def __init__(
        self,
        *,
        gn_steps: int = 3,
        positive_e: bool = True,
        cone_schur: bool = True,
        cochran_calibrate: bool = True,
        nu0_cochran: float = 16.0,
        e_floor_multiload: float = 0.12,
        e_floor_noload: float = 0.30,
        legacy_eb_patch: bool = False,
    ):
        self.gn_steps = int(gn_steps)
        self.positive_e = bool(positive_e)
        self.cone_schur = bool(cone_schur)
        self.cochran_calibrate = bool(cochran_calibrate)
        self.nu0_cochran = float(nu0_cochran)
        self.e_floor_multiload = float(e_floor_multiload)
        self.e_floor_noload = float(e_floor_noload)
        self.legacy_eb_patch = bool(legacy_eb_patch)

    def _e_floor_for_dim(self, d: int, g_dim: int) -> float:
        if not self.positive_e or g_dim != GEOMETRY_DIM:
            return 0.0
        return self.e_floor_noload if d > 48 else self.e_floor_multiload

    def _cochran_scales_fast(
        self,
        y_obs: torch.Tensor,
        B_sup: torch.Tensor,
        z_map: torch.Tensor,
        inv_idx: torch.Tensor,
        counts: torch.Tensor,
        row_var_diag: torch.Tensor,
        resid_w: torch.Tensor,
        tr_axes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = y_obs.device
        ones = torch.ones(6, dtype=torch.float64, device=device)
        if not self.cochran_calibrate:
            return ones, ones
        with torch.no_grad():
            nu0 = self.nu0_cochran
            U = int(counts.shape[0])
            n = int(y_obs.shape[0])
            ss_gp_p = (resid_w[:3] ** 2).sum()
            df_gp_p = (3.0 * U - tr_axes[:3].sum()).clamp_min(1.0)
            ss_gp_r = (resid_w[3:] ** 2).sum()
            df_gp_r = (3.0 * U - tr_axes[3:].sum()).clamp_min(1.0)
            g2_gp_p = torch.clamp((nu0 + ss_gp_p) / (nu0 + df_gp_p), 0.80, 400.0)
            g2_gp_r = torch.clamp((nu0 + ss_gp_r) / (nu0 + df_gp_r), 0.80, 400.0)

            df_w = float(max(3 * (n - U), 0))
            if df_w >= 6.0:
                res_all = y_obs - torch.einsum("nab,b->na", B_sup, z_map)
                sums = torch.zeros((U, 6), dtype=torch.float64, device=device)
                sums.index_add_(0, inv_idx, res_all)
                means = sums / counts[:, None]
                dev = (res_all - means[inv_idx]) / torch.sqrt(row_var_diag.clamp_min(1e-12))[None, :]
                ss_wp = (dev[:, :3] ** 2).sum()
                ss_wr = (dev[:, 3:] ** 2).sum()
                g2_c_p = torch.clamp((nu0 + ss_wp) / (nu0 + df_w), 0.80, 400.0)
                g2_c_r = torch.clamp((nu0 + ss_wr) / (nu0 + df_w), 0.80, 400.0)
            else:
                g2_c_p, g2_c_r = g2_gp_p, g2_gp_r

            g_gp = torch.sqrt(torch.stack((g2_gp_p, g2_gp_r))).repeat_interleave(3)
            g_cd = torch.sqrt(torch.stack((g2_c_p, g2_c_r))).repeat_interleave(3)
            return g_gp, g_cd

    def _cochran_scales_sites(
        self,
        sites: _CompressedSites,
        z_map: torch.Tensor,
        mu_z: torch.Tensor,
        chol_z: torch.Tensor,
        resid_w: torch.Tensor,
        tr_gp: torch.Tensor,
        r_eff: float,
        n_sup: int,
        k_obs: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = z_map.device
        ones = torch.ones(6, dtype=torch.float64, device=device)
        if not self.cochran_calibrate:
            return ones, ones
        with torch.no_grad():
            nu0 = self.nu0_cochran
            p_n2 = (sites.root_r_base[:, :3] ** 2).sum(dim=-1)
            r_n2 = (sites.root_r_base[:, 3:] ** 2).sum(dim=-1) * 1e6
            w_pos = p_n2 / (p_n2 + r_n2 + 1e-24)
            w_rot = 1.0 - w_pos
            frac_df = torch.clamp(1.0 - tr_gp / max(r_eff, 1.0), min=0.10)

            ss_p = (w_pos * (resid_w ** 2)).sum()
            df_p = (w_pos.sum() * frac_df).clamp_min(1.0)
            g2_gp_p = torch.clamp((nu0 + ss_p) / (nu0 + df_p), 0.80, 400.0)

            has_rot = (k_obs == 6) and bool(w_rot.sum() > 1.0)
            if has_rot:
                ss_r = (w_rot * (resid_w ** 2)).sum()
                df_r = (w_rot.sum() * frac_df).clamp_min(1.0)
                g2_gp_r = torch.clamp((nu0 + ss_r) / (nu0 + df_r), 0.80, 400.0)
            else:
                g2_gp_r = torch.clamp(g2_gp_p, 1.0, 400.0)

            u_eff = torch.linalg.solve_triangular(chol_z, (z_map - mu_z).unsqueeze(-1), upper=False).squeeze(-1)
            u1 = torch.cat((torch.ones(1, dtype=torch.float64, device=device), -u_eff))
            ss_w = torch.clamp(u1 @ sites.info_orth @ u1, min=0.0)
            df_w = max(float(k_obs * n_sup) - float(r_eff), 0.0)

            if df_w >= 6.0:
                if k_obs == 6:
                    g2_c_p = torch.clamp((nu0 + 0.5 * ss_w) / (nu0 + 0.5 * df_w), 0.80, 400.0)
                    g2_c_r = g2_c_p
                else:
                    g2_c_p = torch.clamp((nu0 + ss_w) / (nu0 + df_w), 0.80, 400.0)
                    g2_c_r = torch.clamp(g2_c_p, 1.0, 400.0)
            else:
                g2_c_p, g2_c_r = g2_gp_p, g2_gp_r

            g_gp = torch.sqrt(torch.stack((g2_gp_p, g2_gp_r))).repeat_interleave(3)
            g_cd = torch.sqrt(torch.stack((g2_c_p, g2_c_r))).repeat_interleave(3)
            return g_gp, g_cd

    @staticmethod
    def _k_prior_diag(psi: torch.Tensor | None, n_pts: int, device: torch.device) -> torch.Tensor:
        if psi is None:
            return torch.ones((n_pts, 6), dtype=torch.float64, device=device)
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
        n, k = d_obs.shape
        d = chol_z.shape[0]
        device = d_obs.device

        eye_k = torch.eye(k, dtype=torch.float64, device=device)
        L_row = torch.linalg.cholesky(0.5 * (row_cov + row_cov.transpose(-1, -2)) + 1e-14 * eye_k[None])
        HP = torch.matmul(H_obs, torch.matmul(B_sup, chol_z))
        rhs = torch.cat((H_obs, d_obs.unsqueeze(-1), HP), dim=-1)
        W = torch.linalg.solve_triangular(L_row, rhs, upper=False)
        W_R = W[:, :, :6]
        W_Z = W[:, :, 6:]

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
        A_all = sqrt_ev.unsqueeze(-1) * Q_T
        Z_all = inv_sqrt_ev.unsqueeze(-1) * torch.matmul(Q_T, C_site)
        info_orth = M_total - torch.matmul(Z_all.transpose(-1, -2), Z_all).sum(dim=0)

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
        mu_z: torch.Tensor,
        chol_z: torch.Tensor,
        r_scale: torch.Tensor,
        shared_var: torch.Tensor,
        K0_uu: torch.Tensor,
        K0_target: torch.Tensor | None,
        psi_sup: torch.Tensor | None,
        psi_tgt: torch.Tensor | None,
        *,
        g_dim: int = GEOMETRY_DIM,
        enforce_pos_e: bool = True,
    ):
        d = mu_z.shape[0]
        device = mu_z.device
        configs = sites.configs
        R_eff = len(configs)
        root_r = sites.root_r_base * r_scale[None, :]

        K_sub = K0_uu[configs][:, configs]
        prior_mat = K_sub * (root_r @ root_r.T)

        if psi_sup is not None:
            ortho_sub = torch.zeros_like(prior_mat)
            for a in range(6):
                m_a = root_r[:, a:a + 1] * psi_sup[a, configs, :]
                ortho_sub = ortho_sub + torch.matmul(m_a, m_a.T)
            prior_mat = prior_mat - ortho_sub

        nuisance = sites.root_r_base * torch.sqrt(shared_var)[None, :]
        same_cfg = (configs[:, None] == configs[None, :]).to(torch.float64)
        prior_mat = prior_mat + same_cfg * (nuisance @ nuisance.T)
        prior_mat = 0.5 * (prior_mat + prior_mat.T) + (1.0 + 1e-9) * torch.eye(
            R_eff, dtype=torch.float64, device=device
        )

        F_chol = torch.linalg.cholesky(prior_mat)
        white = torch.linalg.solve_triangular(F_chol, sites.data_r, upper=False)
        info_gp = white.T @ white
        info = sites.info_orth + info_gp

        eye_d = torch.eye(d, dtype=torch.float64, device=device)
        prec = 0.5 * (info[1:, 1:] + info[1:, 1:].T) + eye_d
        L_prec = torch.linalg.cholesky(prec + 1e-10 * eye_d)
        inv_root = torch.linalg.solve_triangular(L_prec, eye_d, upper=False)
        u_map = inv_root.T @ (inv_root @ info[1:, 0])
        z_raw = mu_z + chol_z @ u_map

        z_map, u_eff, cone_u_root = _cone_consistent_mean_and_whitened_root(
            z_raw,
            mu_z,
            chol_z,
            inv_root,
            g_dim=g_dim,
            enable_cone=(self.positive_e and enforce_pos_e and g_dim == GEOMETRY_DIM),
            enable_schur=self.cone_schur,
            e_floor_frac=self._e_floor_for_dim(d, g_dim) if enforce_pos_e else 0.0,
        )

        resid_w = white[:, 0] - white[:, 1:] @ u_eff
        prec_inv = inv_root.T @ inv_root
        tr_gp = torch.einsum("ij,ji->", prec_inv, info_gp[1:, 1:])

        if K0_target is None:
            return z_map, cone_u_root, resid_w, tr_gp, float(R_eff), None, None, None

        M_t = K0_target.shape[1]
        if psi_sup is not None and psi_tgt is not None:
            K_perp_tgt = K0_target.unsqueeze(0) - torch.matmul(psi_sup, psi_tgt.transpose(-1, -2))
            cross = K_perp_tgt[:, configs, :].permute(1, 2, 0) * root_r[:, None, :]
        else:
            cross = K0_target[configs, :, None] * root_r[:, None, :]

        red = torch.linalg.solve_triangular(
            F_chol, cross.reshape(R_eff, M_t * 6), upper=False
        ).reshape(R_eff, M_t, 6)
        products = (white.T @ red.reshape(R_eff, M_t * 6)).reshape(d + 1, M_t, 6)
        r_mean_norm = products[0] - torch.einsum("d,dma->ma", u_eff, products[1:])
        gp_u_sens = products[1:] * r_scale[None, None, :]  # [d, M_t, 6] in physical chart units
        return z_map, cone_u_root, resid_w, tr_gp, float(R_eff), r_mean_norm, red, gp_u_sens

    def _fast_diag_ortho_step(
        self,
        y_obs: torch.Tensor,
        B_sup: torch.Tensor,
        inv_idx: torch.Tensor,
        counts: torch.Tensor,
        mu_z: torch.Tensor,
        chol_z: torch.Tensor,
        r_scale: torch.Tensor,
        shared_var: torch.Tensor,
        row_var_diag: torch.Tensor,
        K0_uu: torch.Tensor,
        K0_uq: torch.Tensor | None,
        psi_sup: torch.Tensor | None,
        psi_qry: torch.Tensor | None,
        *,
        g_dim: int = GEOMETRY_DIM,
        enforce_pos_e: bool = True,
    ):
        d = mu_z.shape[0]
        U = counts.shape[0]
        device = y_obs.device

        d0 = y_obs - torch.einsum("nab,b->na", B_sup, mu_z)
        P_sup = torch.matmul(B_sup, chol_z)
        V = torch.cat((d0.unsqueeze(-1), P_sup), dim=-1)

        sums = torch.zeros((U, 6, d + 1), dtype=torch.float64, device=device)
        sums.index_add_(0, inv_idx, V)
        means = sums / counts[:, None, None]

        dev = (V - means[inv_idx]) / torch.sqrt(row_var_diag)[None, :, None]
        dev_flat = dev.reshape(-1, d + 1)
        info_within = dev_flat.T @ dev_flat

        if psi_sup is not None:
            K_perp_uu = K0_uu.unsqueeze(0) - torch.matmul(psi_sup, psi_sup.transpose(-1, -2))
        else:
            K_perp_uu = K0_uu.unsqueeze(0).expand(6, -1, -1)

        diag_extra = (
            shared_var[:, None]
            + row_var_diag[:, None] / counts[None, :]
            + 1e-9 * (r_scale * r_scale)[:, None]
        )
        V_mat = (r_scale * r_scale)[:, None, None] * K_perp_uu + torch.diag_embed(diag_extra)
        V_mat = 0.5 * (V_mat + V_mat.transpose(-1, -2))
        F_chol = torch.linalg.cholesky(V_mat)

        means_t = means.transpose(0, 1)
        white = torch.linalg.solve_triangular(F_chol, means_t, upper=False)
        info_axes = torch.matmul(white.transpose(-1, -2), white)
        info = info_within + info_axes.sum(dim=0)

        eye_d = torch.eye(d, dtype=torch.float64, device=device)
        prec = 0.5 * (info[1:, 1:] + info[1:, 1:].T) + eye_d
        L_prec = torch.linalg.cholesky(prec + 1e-10 * eye_d)
        inv_root = torch.linalg.solve_triangular(L_prec, eye_d, upper=False)
        u_map = inv_root.T @ (inv_root @ info[1:, 0])
        z_raw = mu_z + chol_z @ u_map

        z_map, u_eff, cone_u_root = _cone_consistent_mean_and_whitened_root(
            z_raw,
            mu_z,
            chol_z,
            inv_root,
            g_dim=g_dim,
            enable_cone=(self.positive_e and enforce_pos_e and g_dim == GEOMETRY_DIM),
            enable_schur=self.cone_schur,
            e_floor_frac=self._e_floor_for_dim(d, g_dim) if enforce_pos_e else 0.0,
        )

        resid_w = white[:, :, 0] - torch.einsum("aud,d->au", white[:, :, 1:], u_eff)
        prec_inv = inv_root.T @ inv_root
        tr_axes = torch.einsum("ij,aji->a", prec_inv, info_axes[:, 1:, 1:])

        if K0_uq is None:
            return z_map, cone_u_root, resid_w, tr_axes, None, None, None

        if psi_sup is not None and psi_qry is not None:
            K_perp_uq = K0_uq.unsqueeze(0) - torch.matmul(psi_sup, psi_qry.transpose(-1, -2))
        else:
            K_perp_uq = K0_uq.unsqueeze(0).expand(6, -1, -1)

        root = torch.linalg.solve_triangular(
            F_chol, r_scale[:, None, None] * K_perp_uq, upper=False
        )
        products = torch.matmul(white.transpose(-1, -2), root)
        prod_dm6 = products.permute(1, 2, 0)
        r_mean_norm = prod_dm6[0] - torch.einsum("d,dma->ma", u_eff, prod_dm6[1:])
        gp_u_sens = prod_dm6[1:] * r_scale[None, None, :]
        return z_map, cone_u_root, resid_w, tr_axes, r_mean_norm, root, gp_u_sens

    @staticmethod
    def _eb_scalar(ss: torch.Tensor, df: torch.Tensor, kappa: torch.Tensor, eb_strength: torch.Tensor) -> torch.Tensor:
        ratio = (kappa + ss) / (kappa + df.clamp_min(1.0))
        gamma2 = 1.0 + eb_strength * (ratio - 1.0)
        return torch.sqrt(torch.clamp(gamma2, 0.45 * 0.45, 2.05 * 2.05))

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
        rep_cov_sup_u: torch.Tensor | None = None,
        y_obs: torch.Tensor | None = None,
        y_pos_mm: torch.Tensor | None = None,
        p00_m: torch.Tensor | None = None,
        e_unit_sup: torch.Tensor | None = None,
        X_nu: torch.Tensor | None = None,
        P_nu: torch.Tensor | None = None,
    ) -> MOLGPSolveResult:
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
        P_qry = torch.matmul(B_qry, chol_z)  # [Q_rows, 6, d]

        # Case A: Diagonal row noise fast path (chainless views or homoscedastic ablation)
        if mode in ("full", "no_physical", "native") and rep_cov_sup_u is None:
            assert y_obs is not None
            z_map, cone_u_root, resid_w, tr_axes, r_mean_norm, root, gp_u_sens = self._fast_diag_ortho_step(
                y_obs, B_sup, inv_idx, counts, mu_z, chol_z, r_scale, shared_var, row_var,
                K0_uu, None if self.legacy_eb_patch else K0_uq, psi_sup, psi_qry,
                g_dim=g_dim, enforce_pos_e=enforce_pos_e,
            )
            r_scale_eff = r_scale
            if self.legacy_eb_patch:
                ss = torch.stack(((resid_w[:3] ** 2).sum(), (resid_w[3:] ** 2).sum()))
                df = torch.stack((3.0 * U - tr_axes[:3].sum(), 3.0 * U - tr_axes[3:].sum()))
                gamma_eb = self._eb_scalar(ss, df, prior["kappa"], prior["eb_strength"])
                r_scale_eff = r_scale * gamma_eb.repeat_interleave(3)
                z_map, cone_u_root, _, _, r_mean_norm, root, gp_u_sens = self._fast_diag_ortho_step(
                    y_obs, B_sup, inv_idx, counts, mu_z, chol_z, r_scale_eff, shared_var, row_var,
                    K0_uu, K0_uq, psi_sup, psi_qry, g_dim=g_dim, enforce_pos_e=enforce_pos_e,
                )
            g_gp, g_cd = self._cochran_scales_fast(
                y_obs, B_sup, z_map, inv_idx, counts, row_var, resid_w, tr_axes
            )
            return MOLGPSolveResult(
                z_map=z_map,
                g_hat=torch.einsum("qab,b->qa", B_qry[:, :, :g_dim], z_map[:g_dim]),
                e_hat=torch.einsum("qab,b->qa", B_qry[:, :, g_dim:], z_map[g_dim:]),
                r_mean_norm=r_mean_norm,
                reduction=root,
                gp_u_sens=gp_u_sens,
                cone_u_root=cone_u_root,
                P_qry=P_qry,
                r_scale_eff=r_scale_eff,
                r_length=r_length,
                full_axis_mode=True,
                psi_qry=psi_qry,
                k_diag_qry=k_diag_qry,
                gamma_gp=g_gp,
                gamma_cond=g_cd,
            )

        n = B_sup.shape[0]
        if rep_cov_sup_u is not None:
            base_row_cov6 = rep_cov_sup_u[inv_idx] + torch.diag(row_var)[None, :, :]
        else:
            base_row_cov6 = torch.diag(row_var)[None, :, :].expand(n, -1, -1)

        # Case B: Unified 6x6 Heteroscedastic Solve for 'full' and 'no_load'
        if mode in ("full", "no_load"):
            assert y_obs is not None
            if mode == "no_load" and e_unit_sup is not None and prior.get("noload_row_sd") is not None:
                B_sd = e_unit_sup * prior["noload_row_sd"][None, None, :]
                row_cov = base_row_cov6 + torch.matmul(B_sd, B_sd.transpose(-1, -2))
            else:
                row_cov = base_row_cov6

            H_eye = torch.eye(6, dtype=torch.float64, device=device).expand(n, -1, -1)
            d0 = y_obs - torch.einsum("nab,b->na", B_sup, mu_z)
            sites = self._compress_sites(d0, H_eye, row_cov, B_sup, inv_idx, U, chol_z)

            z_map, cone_u_root, resid_w, tr_gp, r_eff, r_mean_norm, red, gp_u_sens = self._solve_from_sites(
                sites, mu_z, chol_z, r_scale, shared_var,
                K0_uu, None if self.legacy_eb_patch else K0_uq,
                psi_sup, None if self.legacy_eb_patch else psi_qry,
                g_dim=g_dim, enforce_pos_e=enforce_pos_e,
            )
            r_scale_eff = r_scale
            if self.legacy_eb_patch:
                ss_all = (resid_w ** 2).sum()
                df_all = torch.tensor(r_eff, dtype=torch.float64, device=device) - tr_gp
                g_s = self._eb_scalar(ss_all, df_all, prior["kappa"][0], prior["eb_strength"][0])
                r_scale_eff = r_scale * torch.stack((g_s, g_s)).repeat_interleave(3)
                z_map, cone_u_root, _, _, _, r_mean_norm, red, gp_u_sens = self._solve_from_sites(
                    sites, mu_z, chol_z, r_scale_eff, shared_var,
                    K0_uu, K0_uq, psi_sup, psi_qry,
                    g_dim=g_dim, enforce_pos_e=enforce_pos_e,
                )
            g_gp, g_cd = self._cochran_scales_sites(
                sites, z_map, mu_z, chol_z, resid_w, tr_gp, r_eff, n, 6
            )
            return MOLGPSolveResult(
                z_map=z_map,
                g_hat=torch.einsum("qab,b->qa", B_qry[:, :, :g_dim], z_map[:g_dim]),
                e_hat=torch.einsum("qab,b->qa", B_qry[:, :, g_dim:], z_map[g_dim:]),
                r_mean_norm=r_mean_norm,
                reduction=red,
                gp_u_sens=gp_u_sens,
                cone_u_root=cone_u_root,
                P_qry=P_qry,
                r_scale_eff=r_scale_eff,
                r_length=r_length,
                full_axis_mode=False,
                psi_qry=psi_qry,
                k_diag_qry=k_diag_qry,
                gamma_gp=g_gp,
                gamma_cond=g_cd,
            )

        # Case C: Nonlinear SE(3) Manifold Projection ('no_orientation') via Unrolled Laplace-GN
        if mode == "no_orientation":
            assert y_pos_mm is not None and p00_m is not None
            damping = prior["gn_damping"]
            z_cur = mu_z
            r_sup_cur = torch.zeros((U, 6), dtype=torch.float64, device=device)
            sites_last: _CompressedSites | None = None

            for step in range(self.gn_steps):
                xi_sup = torch.einsum("nab,b->na", B_sup, z_cur) + r_sup_cur[inv_idx]
                pos_pred, H = chart_exp_position_and_jacobian(xi_sup, p00_m)
                lin_shift = torch.einsum("nab,b->na", B_sup, z_cur - mu_z) + r_sup_cur[inv_idx]
                d_tilde = (y_pos_mm - pos_pred) + torch.einsum("nka,na->nk", H, lin_shift)
                row_cov3 = torch.matmul(torch.matmul(H, base_row_cov6), H.transpose(-1, -2))

                is_last = (step == self.gn_steps - 1)
                sites = self._compress_sites(d_tilde, H, row_cov3, B_sup, inv_idx, U, chol_z)
                if is_last:
                    sites_last = sites
                    K_t = None if self.legacy_eb_patch else K0_uq
                    psi_t = None if self.legacy_eb_patch else psi_qry
                else:
                    K_t = K0_uu
                    psi_t = psi_sup

                z_new, cone_u_root, resid_w, tr_gp, r_eff, r_mean_norm, red, gp_u_sens = self._solve_from_sites(
                    sites, mu_z, chol_z, r_scale, shared_var,
                    K0_uu, K_t, psi_sup, psi_t,
                    g_dim=g_dim, enforce_pos_e=enforce_pos_e,
                )
                if not is_last:
                    z_cur = (1.0 - damping) * z_cur + damping * z_new
                    r_sup_cur = (1.0 - damping) * r_sup_cur + damping * (r_mean_norm * r_scale[None, :])
                else:
                    z_cur = z_new

            r_scale_eff = r_scale
            if self.legacy_eb_patch:
                assert sites_last is not None
                ss_all = (resid_w ** 2).sum()
                df_all = torch.tensor(r_eff, dtype=torch.float64, device=device) - tr_gp
                g_t = self._eb_scalar(ss_all, df_all, prior["kappa"][0], prior["eb_strength"][0])
                r_scale_eff = r_scale * torch.stack((g_t, torch.ones_like(g_t))).repeat_interleave(3)
                z_cur, cone_u_root, _, _, _, r_mean_norm, red, gp_u_sens = self._solve_from_sites(
                    sites_last, mu_z, chol_z, r_scale_eff, shared_var,
                    K0_uu, K0_uq, psi_sup, psi_qry,
                    g_dim=g_dim, enforce_pos_e=enforce_pos_e,
                )
            assert sites_last is not None
            g_gp, g_cd = self._cochran_scales_sites(
                sites_last, z_cur, mu_z, chol_z, resid_w, tr_gp, r_eff, n, 3
            )
            return MOLGPSolveResult(
                z_map=z_cur,
                g_hat=torch.einsum("qab,b->qa", B_qry[:, :, :g_dim], z_cur[:g_dim]),
                e_hat=torch.einsum("qab,b->qa", B_qry[:, :, g_dim:], z_cur[g_dim:]),
                r_mean_norm=r_mean_norm,
                reduction=red,
                gp_u_sens=gp_u_sens,
                cone_u_root=cone_u_root,
                P_qry=P_qry,
                r_scale_eff=r_scale_eff,
                r_length=r_length,
                full_axis_mode=False,
                psi_qry=psi_qry,
                k_diag_qry=k_diag_qry,
                gamma_gp=g_gp,
                gamma_cond=g_cd,
            )

        raise ValueError(f"Unsupported MO-LGP observation mode: {mode!r}")
