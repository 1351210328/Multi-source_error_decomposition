"""Zero-Retraining Real-World Sim-to-Real Inference Adapters & 3D Metrology Scorers.

Strictly freezes all GER-v6 simulation-trained neural weights and adapts them to real
3D position-only metrology across BOTH:
  - `no_orientation` (chain + explicit payload + 3D measured position, e.g. KUKA KR300)
  - `pos_only_no_load` (chain + NO external payload + 3D measured position, e.g. UR5/R2700/R3100/R3330)
  - `native_pos_only` (NO chain + NO payload + 3D measured position)

Also exposes:
  - Exact 3D position projections of decomposed components (g_pos_mm, e_pos_mm, r_pos_mm)
  - Exact 3x3 predictive covariance projection H_pos @ Sigma @ H_pos^T -> 3D NLL & cov50/80/95
  - Extracted physical joint torsional stiffness K_hat (N*m/rad) directly from solver z_map[42:48]
  - `g_only` ablation mode (zeroing elastic basis) for E-Real-3 high-torque extrapolation tests
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cholesky
from scipy.stats import chi2
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docs.geu_v5.geu_v5.physics import skew  # noqa: E402
from src.ger_v6.data_v6 import UnifiedRequestV6  # noqa: E402
from src.models.ger_phyj.basis import GEOMETRY_DIM, build_basis  # noqa: E402
from src.models.ger_phyj.robot_graph import extract_robot_graph  # noqa: E402
from src.models.ger_phyj.neural_basis import base_tip_basis, extract_chainless_features  # noqa: E402
from src.models.ger_phyj_v6.baselines_extra_v6 import (  # noqa: E402
    PhysLSBaselineV6,
    PhysMLPBaselineV6,
    PhysMLPPredictorV6,
    solve_phys_ls_core,
)
from src.models.ger_phyj_v6.deep_baseline_v6 import (  # noqa: E402
    DeepMLPBaselineV6,
    DeepMLPPredictorV6,
)
from src.models.ger_phyj_v6.phyj_v6 import (  # noqa: E402
    PhyJDGPv6,
    compute_tcp_jacobian_and_map,
)
from src.models.ger_phyj_v6.priors_v6 import PhysBaselineV6, _extract_public_span, matern32_ard_np  # noqa: E402


CHI2_3D_50 = float(chi2.ppf(0.50, df=3))
CHI2_3D_80 = float(chi2.ppf(0.80, df=3))
CHI2_3D_95 = float(chi2.ppf(0.95, df=3))


def project_chart_to_pos_mm(xi: np.ndarray, p00_m: np.ndarray) -> np.ndarray:
    """First-order exact projection of SE(3) left-chart error xi (mm, rad) to 3D TCP pos error (mm)."""
    # dp_mm = rho_mm + 1000 * (phi x p00_m) = rho_mm - 1000 * skew(p00_m) @ phi
    return xi[:, :3] + 1000.0 * np.cross(xi[:, 3:], p00_m)


def project_cov_to_pos_mm2(cov6: np.ndarray, p00_m: np.ndarray) -> np.ndarray:
    """Project 6x6 left-chart covariance (mm, rad) to 3x3 TCP position covariance (mm^2)."""
    n = len(p00_m)
    H = np.zeros((n, 3, 6), dtype=np.float64)
    H[:, :, :3] = np.eye(3)[None]
    H[:, :, 3:] = -1000.0 * skew(p00_m)
    cov3 = np.matmul(np.matmul(H, cov6), H.swapaxes(-1, -2))
    cov3 = 0.5 * (cov3 + cov3.swapaxes(-1, -2))
    return cov3 + 1e-8 * np.eye(3)[None]


@dataclass
class RealPrediction3D:
    y_pos_mm: np.ndarray          # (Q, 3) total predicted 3D TCP position error (mm)
    g_pos_mm: np.ndarray          # (Q, 3) geometric component in 3D TCP space (mm)
    e_pos_mm: np.ndarray          # (Q, 3) elastic component in 3D TCP space (mm)
    r_pos_mm: np.ndarray          # (Q, 3) residual field mean in 3D TCP space (mm)
    pos_cov_mm2: np.ndarray       # (Q, 3, 3) total predictive 3x3 covariance (mm^2)
    rep_cov_mm2: np.ndarray       # (Q, 3, 3) local arrival 3x3 covariance (mm^2)
    z_map: np.ndarray | None      # (d,) identified physical latent vector if available
    stiffness_nm_rad: np.ndarray | None  # (6,) identified joint torsional stiffness (N*m/rad)


def score_real_3d(pred: RealPrediction3D, y_true_mm: np.ndarray) -> dict:
    """Compute exact 3D metrology compensation accuracy and probabilistic calibration metrics."""
    err = pred.y_pos_mm - y_true_mm  # (Q, 3)
    norms = np.linalg.norm(err, axis=-1)
    n = len(y_true_mm)

    # 3D Multivariate Gaussian NLL & Mahalanobis squared distances
    d2 = np.empty(n, dtype=np.float64)
    logdet = np.empty(n, dtype=np.float64)
    for i in range(n):
        c = 0.5 * (pred.pos_cov_mm2[i] + pred.pos_cov_mm2[i].T)
        vals, vecs = np.linalg.eigh(c)
        vals = np.maximum(vals, 1e-8)
        proj = vecs.T @ err[i]
        d2[i] = float(np.sum((proj ** 2) / vals))
        logdet[i] = float(np.sum(np.log(vals)))
    nll_3d = float(0.5 * np.mean(logdet + d2 + 3.0 * math.log(2.0 * math.pi)))

    # Progressive component subtraction RMSEs
    r_raw = np.linalg.norm(y_true_mm, axis=-1)
    r_g = np.linalg.norm(y_true_mm - pred.g_pos_mm, axis=-1)
    r_ge = np.linalg.norm(y_true_mm - pred.g_pos_mm - pred.e_pos_mm, axis=-1)
    r_ger = norms

    return {
        "n_query": int(n),
        "raw_rmse_mm": float(np.sqrt(np.mean(r_raw ** 2))),
        "rmse_3d_mm": float(np.sqrt(np.mean(r_ger ** 2))),
        "mae_3d_mm": float(np.mean(r_ger)),
        "p95_3d_mm": float(np.percentile(r_ger, 95)),
        "max_3d_mm": float(np.max(r_ger)),
        "rmse_xyz_mm": np.sqrt(np.mean(err ** 2, axis=0)).tolist(),
        "reduction_pct": float(100.0 * (1.0 - np.sqrt(np.mean(r_ger ** 2)) / max(np.sqrt(np.mean(r_raw ** 2)), 1e-9))),
        "nll_3d": nll_3d,
        "cov50": float(np.mean(d2 <= CHI2_3D_50)),
        "cov80": float(np.mean(d2 <= CHI2_3D_80)),
        "cov95": float(np.mean(d2 <= CHI2_3D_95)),
        "stage_rmse_mm": {
            "raw": float(np.sqrt(np.mean(r_raw ** 2))),
            "after_G": float(np.sqrt(np.mean(r_g ** 2))),
            "after_GE": float(np.sqrt(np.mean(r_ge ** 2))),
            "after_GER": float(np.sqrt(np.mean(r_ger ** 2))),
        },
        "comp_rms_mm": {
            "G": float(np.sqrt(np.mean(np.sum(pred.g_pos_mm ** 2, axis=-1)))),
            "E": float(np.sqrt(np.mean(np.sum(pred.e_pos_mm ** 2, axis=-1)))),
            "R": float(np.sqrt(np.mean(np.sum(pred.r_pos_mm ** 2, axis=-1)))),
        },
    }


def _z_to_stiffness(z_map: np.ndarray, denom_nm: float) -> np.ndarray | None:
    if z_map is None or len(z_map) < GEOMETRY_DIM + 6:
        return None
    ze = np.maximum(z_map[GEOMETRY_DIM:GEOMETRY_DIM + 6], 1e-6)
    return 1000.0 * float(denom_nm) / ze


class RealPhyJAdapterV6:
    """Zero-retraining adapter for frozen PhyJDGPv6 on real 3D position-only metrology.

    Supports:
      - chain + load + 3D pos (`no_orientation`)
      - chain + NO load + 3D pos (`pos_only_no_load` using 54-dim B_G + e_self + e_unit & no_load hyperprior!)
      - NO chain + 3D pos (`native_pos_only` via neural basis + position projection)
      - `g_only=True` (zeroes elastic columns) & `no_gp=True` (zeroes R_mean) for E-Real-3 diagnostics!
    """

    def __init__(self, model: PhyJDGPv6, *, g_only: bool = False, no_gp: bool = False):
        self.model = model
        self.model.eval()
        self.g_only = bool(g_only)
        self.no_gp = bool(no_gp)

    @torch.inference_mode()
    def __call__(self, req: UnifiedRequestV6, denom_nm: float = 1.0) -> RealPrediction3D:
        rows_all = list(req.support) + list(req.query)
        n = len(req.support)
        q_all = np.stack([r.q for r in rows_all])
        q_sup, q_qry = q_all[:n], q_all[n:]
        p00_sup = np.stack([r.tcp[:3, 3] for r in req.support])
        p00_qry = np.stack([r.tcp[:3, 3] for r in req.query])
        y_pos_mm = np.stack([
            1000.0 * (obs.position - row.tcp[:3, 3])
            for obs, row in zip(req.observations, req.support, strict=True)
        ])

        has_load = all(r.mass is not None and r.com is not None for r in rows_all)
        mass_all = np.array([float(r.mass) for r in rows_all]) if has_load else None
        com_all = np.stack([r.com for r in rows_all]) if has_load else None
        design_all, b_mode, _ = build_basis(req.robot, q_all, mass_all, com_all)

        span_np = np.ptp(np.asarray(req.robot.limits, dtype=np.float64), axis=1) if req.robot.limits is not None else np.full(6, 2.0 * np.pi)
        u_q, inv_np, _ = np.unique(q_sup, axis=0, return_inverse=True, return_counts=True)
        X_sup_u = self.model._to_t(u_q / span_np[None, :])
        X_qry_u = self.model._to_t(req.query_q / span_np[None, :])
        inv_t = torch.as_tensor(inv_np, dtype=torch.long, device=self.model.device)

        if design_all is None:
            # Chainless native_pos_only mode via neural basis + position-only solver
            tcp_all = np.stack([r.tcp for r in rows_all])
            rating = float(req.robot.features[228]) if bool(req.robot.features[229]) else None
            rx_all, ls_all = extract_chainless_features(q_all, tcp_all, mass_all, com_all, rating)
            bt_all = base_tip_basis(tcp_all)
            kappa = torch.exp(torch.clamp(self.model.hyperprior.log_kappa, math.log(2.0), math.log(500.0)))
            eb_s = torch.sigmoid(self.model.hyperprior.eb_gate)
            des_t, prior = self.model.neural_basis(
                self.model._to_t(rx_all, dtype=torch.float32),
                self.model._to_t(ls_all, dtype=torch.float32),
                self.model._to_t(bt_all, dtype=torch.float64),
                self.model.r_mean_sd_anchor,
                self.model.r_length_anchor,
                kappa, eb_s, native=(not has_load),
            )
            prior = dict(prior)
            prior.setdefault(
                "gn_damping",
                torch.tensor(0.75, dtype=torch.float64, device=self.model.device),
            )
            res = self.model.solver.solve_position_only(
                self.model._to_t(y_pos_mm), self.model._to_t(p00_sup),
                des_t[:n], des_t[n:], X_sup_u, X_qry_u, inv_t, prior,
            )
            rep_cov = self.model._compute_het_rep_cov(None, None, None, None, len(req.query_q), prior["row_var"])
            pred_cov = self.model._assemble_marginal_pred_cov(res, rep_cov)
            z_np, stiff = None, None
        else:
            # Physical mode: either full (48-dim with explicit load) or pos_only_no_load (54-dim B_G + e_self + e_unit)
            if self.g_only:
                design_all = design_all.copy()
                design_all[:, :, GEOMETRY_DIM:] = 0.0
            nodes_np, edges_np = extract_robot_graph(req.robot)
            nodes_t = self.model._to_t(nodes_np, dtype=torch.float32)
            edges_t = self.model._to_t(edges_np, dtype=torch.float32)
            no_load_flag = (b_mode == "no_load")
            prior = self.model.hyperprior(
                nodes_t, edges_t, self.model.r_mean_sd_anchor, self.model.r_length_anchor, no_load=no_load_flag
            )
            if self.g_only:
                # Collapse elastic prior mean/std to tiny values so G-only cannot cheat via elastic prior mean
                prior = dict(prior)
                mu_new = prior["mu_z"].clone()
                mu_new[GEOMETRY_DIM:] = 0.0
                chol_new = prior["chol_z"].clone()
                chol_new[GEOMETRY_DIM:, :] = 0.0
                chol_new[:, GEOMETRY_DIM:] = 0.0
                chol_new[GEOMETRY_DIM:, GEOMETRY_DIM:] = 1e-6 * torch.eye(len(mu_new) - GEOMETRY_DIM, dtype=torch.float64, device=mu_new.device)
                prior["mu_z"] = mu_new
                prior["chol_z"] = chol_new

            res = self.model.solver.solve_position_only(
                self.model._to_t(y_pos_mm), self.model._to_t(p00_sup),
                self.model._to_t(design_all[:n]), self.model._to_t(design_all[n:]),
                X_sup_u, X_qry_u, inv_t, prior,
            )
            jm = compute_tcp_jacobian_and_map(req.robot, req.query_q)
            j_t, m_t = (self.model._to_t(jm[0]), self.model._to_t(jm[1])) if jm is not None else (None, None)
            rep_cov = self.model._compute_het_rep_cov(nodes_t, edges_t, j_t, m_t, len(req.query_q), prior["row_var"])
            pred_cov = self.model._assemble_marginal_pred_cov(res, rep_cov)
            z_np = res.z_map.cpu().numpy()
            stiff = _z_to_stiffness(z_np, denom_nm)

        r_scale = res.r_scale_eff.cpu().numpy()
        g_hat = res.g_hat.cpu().numpy()
        e_hat = np.zeros_like(g_hat) if self.g_only else res.e_hat.cpu().numpy()
        r_mean = np.zeros((len(req.query_q), 6), dtype=np.float64) if self.no_gp else (res.r_mean_norm.cpu().numpy() * r_scale[None, :])

        g_pos = project_chart_to_pos_mm(g_hat, p00_qry)
        e_pos = project_chart_to_pos_mm(e_hat, p00_qry)
        r_pos = project_chart_to_pos_mm(r_mean[req.indices], p00_qry)
        pos_cov = project_cov_to_pos_mm2(pred_cov.cpu().numpy()[req.indices], p00_qry)
        rep_pos_cov = project_cov_to_pos_mm2(rep_cov.cpu().numpy()[req.indices], p00_qry)

        return RealPrediction3D(
            y_pos_mm=g_pos + e_pos + r_pos,
            g_pos_mm=g_pos,
            e_pos_mm=e_pos,
            r_pos_mm=r_pos,
            pos_cov_mm2=pos_cov,
            rep_cov_mm2=rep_pos_cov,
            z_map=z_np,
            stiffness_nm_rad=stiff,
        )


class RealPhysGPAdapterV6:
    """Fair classical 48-DoF Physics+GP baseline supporting BOTH explicit load & self-weight no_load."""

    def __init__(self, anchor_path: Path, *, g_only: bool = False):
        self.base = PhysBaselineV6(anchor_path)
        self.g_only = bool(g_only)

    def __call__(self, req: UnifiedRequestV6, denom_nm: float = 1.0) -> RealPrediction3D:
        rows_all = list(req.support) + list(req.query)
        n = len(req.support)
        q_all = np.stack([r.q for r in rows_all])
        p00_sup = np.stack([r.tcp[:3, 3] for r in req.support])
        p00_qry = np.stack([r.tcp[:3, 3] for r in req.query])
        y_pos_mm = np.stack([
            1000.0 * (obs.position - row.tcp[:3, 3])
            for obs, row in zip(req.observations, req.support, strict=True)
        ])
        has_load = all(r.mass is not None and r.com is not None for r in rows_all)
        mass_all = np.array([float(r.mass) for r in rows_all]) if has_load else None
        com_all = np.stack([r.com for r in rows_all]) if has_load else None

        design_all, b_mode, _ = build_basis(req.robot, q_all, mass_all, com_all)
        if design_all is None:
            pred = self.base.fallback(req)
            g_pos = project_chart_to_pos_mm(pred.g_hat, p00_qry)
            e_pos = project_chart_to_pos_mm(pred.e_hat, p00_qry)
            r_pos = project_chart_to_pos_mm(pred.r_mean[req.indices], p00_qry)
            pcov = project_cov_to_pos_mm2(pred.r_marginal_cov[req.indices], p00_qry)
            return RealPrediction3D(g_pos + e_pos + r_pos, g_pos, e_pos, r_pos, pcov, pcov, None, None)

        # In no_load mode, use 48-dim [B_G (42), e_self (6)] so Phys_v6 fairly handles self-weight!
        B_48 = design_all[:, :, :48].copy()
        if self.g_only:
            B_48[:, :, GEOMETRY_DIM:] = 0.0
        B_sup, B_qry = B_48[:n], B_48[n:]
        q_sup = q_all[:n]
        span = _extract_public_span(req.robot, q_sup)
        u_q, inv_idx, _ = np.unique(q_sup, axis=0, return_inverse=True, return_counts=True)
        X_sup_u = u_q / span[None, :]
        X_qry_u = req.query_q / span[None, :]
        K_uu = matern32_ard_np(X_sup_u, X_sup_u, self.base.r_length)
        K_uq = matern32_ard_np(X_sup_u, X_qry_u, self.base.r_length)

        d = len(self.base.mu_z)
        M = len(X_qry_u)
        mu_z = self.base.mu_z.copy()
        chol_z = self.base.chol_z.copy()
        if self.g_only:
            mu_z[GEOMETRY_DIM:] = 0.0
            chol_z[GEOMETRY_DIM:, :] = 0.0
            chol_z[:, GEOMETRY_DIM:] = 0.0
            chol_z[GEOMETRY_DIM:, GEOMETRY_DIM:] = 1e-6 * np.eye(6)

        H = np.zeros((n, 3, 6), dtype=np.float64)
        H[:, :, :3] = np.eye(3)[None]
        H[:, :, 3:] = -1000.0 * skew(p00_sup)

        d0 = y_pos_mm - np.einsum("nka,nab,b->nk", H, B_sup, mu_z)
        HP = np.matmul(H, np.matmul(B_sup, chol_z))
        H_r = H * self.base.r_sd[None, None, :]
        K_ss_row = K_uu[np.ix_(inv_idx, inv_idx)]
        cov_y = np.einsum("nik,mjk,nm->nimj", H_r, H_r, K_ss_row).reshape(3 * n, 3 * n)
        H_rw = H * np.sqrt(self.base.row_var)[None, None, :]
        row_blk = np.matmul(H_rw, H_rw.swapaxes(-1, -2))
        for i in range(n):
            cov_y[3 * i:3 * i + 3, 3 * i:3 * i + 3] += row_blk[i] + 1e-6 * np.eye(3)
        F_y = cholesky(0.5 * (cov_y + cov_y.T), lower=True)
        W = np.linalg.solve(F_y, np.concatenate((d0.reshape(-1, 1), HP.reshape(3 * n, d)), axis=-1))
        info = W.T @ W
        prec = 0.5 * (info[1:, 1:] + info[1:, 1:].T) + np.eye(d)
        L_p = cholesky(prec, lower=True)
        inv_root = np.linalg.solve(L_p, np.eye(d))
        u_map = inv_root.T @ (inv_root @ info[1:, 0])
        z_map = mu_z + chol_z @ u_map
        z_map[GEOMETRY_DIM:] = np.maximum(z_map[GEOMETRY_DIM:], 0.0)

        K_sq_row = K_uq[inv_idx, :]
        cross = (H_r[:, :, None, :] * self.base.r_sd[None, None, None, :] * K_sq_row[:, None, :, None]).reshape(3 * n, 6 * M)
        red = np.linalg.solve(F_y, cross)
        prod = W.T @ red
        r_mean = (prod[0] - u_map @ prod[1:]).reshape(M, 6)
        epi = (inv_root @ prod[1:]).reshape(d, M, 6)
        red_m = red.reshape(3 * n, M, 6)

        r_marg_cov = np.zeros((M, 6, 6), dtype=np.float64)
        for m in range(M):
            c_m = np.diag(self.base.r_sd ** 2 + self.base.row_var) - red_m[:, m, :].T @ red_m[:, m, :] + epi[:, m, :].T @ epi[:, m, :]
            vals, vecs = np.linalg.eigh(0.5 * (c_m + c_m.T))
            r_marg_cov[m] = (vecs * np.maximum(vals, 1e-10)) @ vecs.T

        g_hat = np.einsum("qab,b->qa", B_qry[:, :, :GEOMETRY_DIM], z_map[:GEOMETRY_DIM])
        e_hat = np.zeros_like(g_hat) if self.g_only else np.einsum("qab,b->qa", B_qry[:, :, GEOMETRY_DIM:], z_map[GEOMETRY_DIM:])
        g_pos = project_chart_to_pos_mm(g_hat, p00_qry)
        e_pos = project_chart_to_pos_mm(e_hat, p00_qry)
        r_pos = project_chart_to_pos_mm(r_mean[req.indices], p00_qry)
        pos_cov = project_cov_to_pos_mm2(r_marg_cov[req.indices], p00_qry)
        rep_cov = project_cov_to_pos_mm2(np.broadcast_to(np.diag(self.base.row_var), (len(p00_qry), 6, 6)), p00_qry)

        return RealPrediction3D(
            y_pos_mm=g_pos + e_pos + r_pos,
            g_pos_mm=g_pos,
            e_pos_mm=e_pos,
            r_pos_mm=r_pos,
            pos_cov_mm2=pos_cov,
            rep_cov_mm2=rep_cov,
            z_map=z_map,
            stiffness_nm_rad=_z_to_stiffness(z_map, denom_nm),
        )


class RealPhysLSAdapterV6:
    """Fair classical industrial 48-DoF Phys-LS baseline (no GP) supporting explicit load & self-weight."""

    def __init__(self, anchor_path: Path, *, g_only: bool = False):
        self.base = PhysLSBaselineV6(anchor_path)
        self.g_only = bool(g_only)

    def __call__(self, req: UnifiedRequestV6, denom_nm: float = 1.0) -> RealPrediction3D:
        rows_all = list(req.support) + list(req.query)
        n = len(req.support)
        q_all = np.stack([r.q for r in rows_all])
        p00_sup = np.stack([r.tcp[:3, 3] for r in req.support])
        p00_qry = np.stack([r.tcp[:3, 3] for r in req.query])
        y_obs = np.zeros((n, 6), dtype=np.float64)
        for i, (obs, row) in enumerate(zip(req.observations, req.support, strict=True)):
            y_obs[i, :3] = 1000.0 * (obs.position - row.tcp[:3, 3])
        has_load = all(r.mass is not None and r.com is not None for r in rows_all)
        mass_all = np.array([float(r.mass) for r in rows_all]) if has_load else None
        com_all = np.stack([r.com for r in rows_all]) if has_load else None

        design_all, _, _ = build_basis(req.robot, q_all, mass_all, com_all)
        if design_all is None:
            pred = self.base.fallback(req)
            g_pos = project_chart_to_pos_mm(pred.g_hat, p00_qry)
            e_pos = project_chart_to_pos_mm(pred.e_hat, p00_qry)
            r_pos = project_chart_to_pos_mm(pred.r_mean[req.indices], p00_qry)
            pcov = project_cov_to_pos_mm2(pred.r_marginal_cov[req.indices], p00_qry)
            return RealPrediction3D(g_pos + e_pos + r_pos, g_pos, e_pos, r_pos, pcov, pcov, None, None)

        B_48 = design_all[:, :, :48].copy()
        mu_z = self.base.mu_z.copy()
        chol_z = self.base.chol_z.copy()
        if self.g_only:
            B_48[:, :, GEOMETRY_DIM:] = 0.0
            mu_z[GEOMETRY_DIM:] = 0.0
            chol_z[GEOMETRY_DIM:, :] = 0.0
            chol_z[:, GEOMETRY_DIM:] = 0.0
            chol_z[GEOMETRY_DIM:, GEOMETRY_DIM:] = 1e-6 * np.eye(6)

        _, _, g_hat, e_hat, emp_var = solve_phys_ls_core(
            B_48[:n], B_48[n:], y_obs, False, p00_sup, mu_z, chol_z, self.base.obs_sd,
        )
        g_pos = project_chart_to_pos_mm(g_hat, p00_qry)
        e_pos = np.zeros_like(g_pos) if self.g_only else project_chart_to_pos_mm(e_hat, p00_qry)
        r_pos = np.zeros_like(g_pos)
        pos_cov = np.broadcast_to(np.diag(np.maximum(emp_var[:3], 1e-6)), (len(p00_qry), 3, 3)).copy()
        return RealPrediction3D(g_pos + e_pos, g_pos, e_pos, r_pos, pos_cov, pos_cov, None, None)


class RealGenericPredictorAdapterV6:
    """Wraps DeepMLPPredictorV6 or PhysMLPPredictorV6 to return RealPrediction3D."""

    def __init__(self, pred_fn):
        self.pred_fn = pred_fn

    def __call__(self, req: UnifiedRequestV6, denom_nm: float = 1.0) -> RealPrediction3D:
        p00_qry = np.stack([r.tcp[:3, 3] for r in req.query])
        pred = self.pred_fn(req)
        g_pos = project_chart_to_pos_mm(pred.g_hat, p00_qry)
        e_pos = project_chart_to_pos_mm(pred.e_hat, p00_qry)
        r_pos = project_chart_to_pos_mm(pred.r_mean[req.indices], p00_qry)
        pos_cov = project_cov_to_pos_mm2(pred.r_marginal_cov[req.indices], p00_qry)
        return RealPrediction3D(g_pos + e_pos + r_pos, g_pos, e_pos, r_pos, pos_cov, pos_cov, None, None)
