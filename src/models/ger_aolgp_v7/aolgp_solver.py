"""Core Mathematical Engine of AO-LGP (Amortized Operator-Orthogonal Lie-Algebraic GP).

Implements:
1. Operator-Orthogonal Projected Lie-Algebraic RKHS Kernel:
       K_{perp, a}(q, q') = K_{0,a}(q, q') - Psi_a(q) Psi_a(q')^T
   via Gaussian conditioning on <F_{phys, a}, f_{R, a}>_{L^2(nu_M)} = 0 over a deterministic
   quasi-Monte-Carlo (6D Halton) quadrature measure nu_M on the robot's configuration manifold Q_M.
2. Coherent End-to-End 6x6 Adjoint-Pushforward Heteroscedastic Generalized-Information Solver
   with cached site spectral compression and exact non-stationary posterior covariance tracking.
3. Mahalanobis Cone-Consistent Conditional Schur Update for (theta_G, theta_E) in R^{d_G} x R_+^{d_E}:
       theta_G^* = theta_G^{unc} + Sigma_{GE} Sigma_{EE}^{-1} (P_{R_+}(theta_E^{unc}) - theta_E^{unc}),
   eliminating inter-operator collinear residual distortion under single-load or offset-load regimes.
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
    """Deterministic low-discrepancy 6D Halton quadrature nodes in (0, 1)^6.

    Used to define the strictly inductive, query-independent Lebesgue quadrature measure nu_M
    on each robot's joint manifold Q_M = [q_min, q_max].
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
    X_nu: torch.Tensor,          # [M_nu, 6] normalized quadrature nodes in [0, 1]^6
    F_nu: torch.Tensor,          # [M_nu, 6, d_p] physical tangent basis at quadrature nodes
    chol_z_phys: torch.Tensor,   # [d_p, d_p] lower Cholesky of prior covariance on (theta_G, theta_{E,0})
    r_length: torch.Tensor,      # [6] ARD lengthscales
    ortho_lambda: torch.Tensor,  # [6] positive spectral orthogonality nugget per axis
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct low-rank projection factors P_nu [6, M_nu, d_p] and Gu-Wang variance-preserving scale v_bar [6].

    For any normalized configuration set X [N, 6]:
        Psi_a(X) = K_0(X, X_nu; r_length) @ P_nu[a]   -> [6, N, d_p]
        K_{perp, a}(X_1, X_2) = K_0(X_1, X_2) - Psi_a(X_1) @ Psi_a(X_2)^T
        tilde_K_{perp, a}(X_1, X_2) = K_{perp, a}(X_1, X_2) / v_bar[a],
    where v_bar[a] = mean_{u in X_nu}(1 - ||Psi_a(u)||^2) restores unit workspace-mean marginal variance
    (Gu & Wang, 2018, Annals of Statistics) while preserving exact Schur-complement PSD and Theorem 1 orthogonality.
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

    # Psi(X_nu) = K_nunu @ P_nu = KA @ L_H^{-T}: [6, M_nu, d_p]
    psi_nu = torch.matmul(K_nunu.unsqueeze(0), P_nu)
    v_bar = (1.0 - (psi_nu * psi_nu).sum(dim=-1)).mean(dim=-1).clamp(min=0.20, max=1.0)  # [6]
    return X_nu, P_nu, v_bar


def eval_psi_factors(
    X: torch.Tensor,             # [N, 6]
    X_nu: torch.Tensor | None,   # [M_nu, 6] or None (when orthogonal kernel is disabled)
    P_nu: torch.Tensor | None,   # [6, M_nu, d_p] or None
    r_length: torch.Tensor,      # [6]
) -> torch.Tensor | None:
    """Evaluate Psi(X) [6, N, d_p] at normalized configurations X."""
    if X_nu is None or P_nu is None:
        return None
    K_x_nu = matern32_ard(X, X_nu, r_length, same=False)  # [N, M_nu]
    return torch.matmul(K_x_nu.unsqueeze(0), P_nu)        # [6, N, d_p]


def _mahalanobis_cone_schur_projection(
    z_raw: torch.Tensor,       # [d] unconstrained Gaussian MAP estimate
    mu_z: torch.Tensor,        # [d]
    chol_z: torch.Tensor,      # [d, d] lower triangular prior Cholesky
    inv_root: torch.Tensor,    # [d, d] L_prec^{-1} so P_post^{-1} = inv_root^T @ inv_root
    *,
    g_dim: int = GEOMETRY_DIM,
    enable_cone: bool = True,
    enable_schur: bool = True,
    tau: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project elastic compliance z[g_dim:] onto R_+^{d_E} with exact Mahalanobis Schur update on z[:g_dim].

    Under posterior covariance Sigma_{z,post} = C C^T (where C = chol_z @ inv_root^T),
    fixing z_E^+ = softplus_tau(z_E^{unc}) induces the minimum-Mahalanobis conditional mean on z_G:
        z_G^* = z_G^{unc} + Sigma_{GE} Sigma_{EE}^{-1} (z_E^+ - z_E^{unc}).
    """
    if not enable_cone or z_raw.shape[0] <= g_dim:
        u_eff = torch.linalg.solve_triangular(chol_z, (z_raw - mu_z).unsqueeze(-1), upper=False).squeeze(-1)
        return z_raw, u_eff

    z_g_unc = z_raw[:g_dim]
    z_e_unc = z_raw[g_dim:]
    # Smooth C^infty projection onto the positive compliance cone R_+^{d_E}
    z_e_pos = F.softplus(z_e_unc / tau) * tau
    delta_e = z_e_pos - z_e_unc

    if enable_schur:
        # C = chol_z @ inv_root^T -> Sigma_{z,post} = C @ C^T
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
    z_map: torch.Tensor             # [d]
    g_hat: torch.Tensor             # [Q_rows, 6]
    e_hat: torch.Tensor             # [Q_rows, 6]
    r_mean_norm: torch.Tensor       # [M, 6] normalized by r_scale_eff
    reduction: torch.Tensor         # [6, U, M] (full_axis_mode=True) or [R_eff, M, 6] (False)
    epistemic: torch.Tensor         # [d, M, 6] normalized by r_scale_eff
    r_scale_eff: torch.Tensor       # [6] effective scale after Posterior EB
    r_length: torch.Tensor          # [6] ARD lengthscales
    gamma_eb: torch.Tensor          # [2] (trans, rot) EB multipliers
    full_axis_mode: bool            # True -> diagonal-axis reduction [6, U, M]; False -> coupled [R_eff, M, 6]
    psi_qry: torch.Tensor | None    # [6, M, d_p] low-rank orthogonal projection factor on query points
    k_diag_qry: torch.Tensor        # [M, 6] exact non-stationary prior diagonal 1 - ||Psi_qry||^2


@dataclass
class _CompressedSites:
    """Cached site sufficient statistics independent of scalar EB amplitude multiplier gamma_eb."""
    configs: torch.Tensor           # [R_eff] long
    root_r_base: torch.Tensor       # [R_eff, 6] using unscaled r_scale=1
    data_r: torch.Tensor            # [R_eff, d+1]
    info_orth: torch.Tensor         # [d+1, d+1]
    U: int


class AOLGPSolver:
    """Unified Operator-Orthogonal & 6x6 Adjoint-Heteroscedastic Lie-Algebraic GP Solver."""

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
        """Exact non-stationary prior diagonal k_{perp, a}(q, q) = 1 - ||Psi_a(q)||^2 -> [N, 6]."""
        if psi is None:
            return torch.ones((n_pts, 6), dtype=torch.float64, device=device)
        # psi: [6, N, d_p] -> sq norm [6, N] -> transpose [N, 6]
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
        """Compress n arbitrary-rank heteroscedastic observations into R_eff <= 6*U site statistics."""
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
        K0_target: torch.Tensor | None, # [U, M_t] or None
        psi_sup: torch.Tensor | None,   # [6, U, d_p] or None
        psi_tgt: torch.Tensor | None,   # [6, M_t, d_p] or None
        *,
        g_dim: int = GEOMETRY_DIM,
        enforce_pos_e: bool = True,
    ):
        """Solve Joint Operator-Orthogonal GP from pre-compressed site sufficient statistics."""
        d = mu_z.shape[0]
        device = mu_z.device
        configs = sites.configs
        R_eff = len(configs)
        root_r = sites.root_r_base * r_scale[None, :]  # [R_eff, 6]

        # Base stationary spatial covariance term: K_0[u_r, u_s] * (root_r @ root_r^T)
        K_sub = K0_uu[configs][:, configs]
        prior_mat = K_sub * (root_r @ root_r.T)

        # Subtract operator-orthogonal low-rank projection sum_{a=1}^6 M_a M_a^T (zero [6, R_eff, R_eff] alloc!)
        if psi_sup is not None:
            ortho_sub = torch.zeros_like(prior_mat)
            for a in range(6):
                psi_a_cfg = psi_sup[a, configs, :]               # [R_eff, d_p]
                m_a = root_r[:, a:a + 1] * psi_a_cfg             # [R_eff, d_p]
                ortho_sub = ortho_sub + torch.matmul(m_a, m_a.T)
            prior_mat = prior_mat - ortho_sub

        # Shared per-config model-discrepancy floor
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
        row_var_diag: torch.Tensor,     # [6] homoscedastic diagonal row variance
        K0_uu: torch.Tensor,            # [U, U]
        K0_uq: torch.Tensor | None,     # [U, M] or None
        psi_sup: torch.Tensor | None,   # [6, U, d_p] or None
        psi_qry: torch.Tensor | None,   # [6, M, d_p] or None
        *,
        g_dim: int = GEOMETRY_DIM,
        enforce_pos_e: bool = True,
    ):
        """Exact O(6 U^3) fast path when observation row covariance is diagonal across the 6 axes."""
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
        rep_cov_sup_u: torch.Tensor | None = None,  # [U, 6, 6] intrinsic heteroscedastic cov on Q_S (or None for diag)
        y_obs: torch.Tensor | None = None,          # [n, 6] for full / no_load / no_physical / native
        y_pos_mm: torch.Tensor | None = None,       # [n, 3] for no_orientation
        p00_m: torch.Tensor | None = None,          # [n, 3] for no_orientation
        e_unit_sup: torch.Tensor | None = None,     # [n, 6, 6] for no_load latent-wrench marginalization
        X_nu: torch.Tensor | None = None,           # [M_nu, 6] quadrature nodes for K_perp
        P_nu: torch.Tensor | None = None,           # [6, M_nu, d_p] projection factor for K_perp
    ) -> AOLGPSolveResult:
        """Single unified inference equation across all 5 observation regimes."""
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

        # Case A: Diagonal row noise fast path (chainless views or homoscedastic ablation ab2 in 'full')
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

        # Build intrinsic per-support-row 6x6 covariance: Sigma_rep(q_i) + diag(row_var_disc)
        n = B_sup.shape[0]
        if rep_cov_sup_u is not None:
            base_row_cov6 = rep_cov_sup_u[inv_idx] + torch.diag(row_var)[None, :, :]
        else:
            base_row_cov6 = torch.diag(row_var)[None, :, :].expand(n, -1, -1)

        # Case B: Unified 6x6 Heteroscedastic Solve for 'full' and 'no_load'
        if mode in ("full", "no_load"):
            assert y_obs is not None
            if mode == "no_load" and e_unit_sup is not None and prior.get("noload_row_sd") is not None:
                # Analytic latent-wrench Gaussian marginalization:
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

        # Case C: Nonlinear SE(3) Manifold Projection Censoring ('no_orientation') via Iterative Laplace-GN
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
                # Exact 3x3 pushforward of full 6x6 heteroscedastic covariance Sigma_rep(q_i):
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
