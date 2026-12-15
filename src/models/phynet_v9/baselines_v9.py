"""Fair, Bug-Free Representative Baselines for GER-v9 & 9-Robot Real-World Benchmarks.

Fixes the v6-v8 'strawman fallback' bugs (`mode != 'full' -> zero V0 stub` on 6D zero-load IPA UR10
and `no_load` simulation, plus unnormalized cobot-biased prior mean blow-up on heavy KUKA R2700):
1. `PhysCalibLSV9`  : Classical 48-DoF kinematic + static-compliance regularized least-squares
                      calibration (works seamlessly across BOTH multi-load and zero-load 6D/3D!).
2. `PureGPV9`       : Source-agnostic ARD Matern-3/2 Gaussian Process directly interpolating total
                      pose error over joint & payload features with empirical variance calibration.
3. `TwoStagePhysGPV9`: Fair analytical 48-DoF linear physics + standard joint-space Matern-3/2 GP
                      with empirical chi-square variance calibration (the pure analytical ceiling
                      without neural context-mastering prior, neural 3D-moment compliance, or DKL).
4. `DeepMLPV9`      : Trainable source-agnostic Context-Conditioned Deep Residual Neural Network
                      (Neural Process style: Support Set Encoder + Query Residual MLP predicting
                      total 6D error mean and heteroscedastic covariance).
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docs.geu_v5.geu_v5.physics import chart_log, skew  # noqa: E402
from src.ger_v6.data_v6 import UnifiedRequestV6  # noqa: E402
from src.ger_v9.metrics_v9 import PredictionV9  # noqa: E402
from src.models.ger_phyj.neural_basis import BASE_TIP_DIM, base_tip_basis, extract_chainless_features  # noqa: E402
from src.models.ger_phyj_v6.priors_v6 import _extract_public_span, matern32_ard_np  # noqa: E402
from src.models.phynet_v9.physics_features_v9 import (  # noqa: E402
    GEOMETRY_DIM,
    build_linear_48_basis,
    extract_mechanical_features_v9,
)


def _pos_H_np(p00_m: np.ndarray) -> np.ndarray:
    n = len(p00_m)
    H = np.zeros((n, 3, 6), dtype=np.float64)
    H[:, :, :3] = np.eye(3, dtype=np.float64)[None]
    H[:, :, 3:] = -1000.0 * skew(p00_m)
    return H


def _size_scaled_prior_48(
    robot, mu_z_base: np.ndarray, chol_z_base: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Scale compliance prior mean & columns mildly by robot mass class to avoid cobot-bias on 1-ton arms."""
    f = np.asarray(robot.features, dtype=np.float64)
    mu = mu_z_base.copy()
    chol = chol_z_base.copy()
    if bool(f[208]):
        arm_mass = max(float(f[202:208].sum()), 5.0)
        # Heavy cast-iron arms (>250 kg) have ~3x lower dimensionless twist dref than 20 kg cobots
        mass_damp = float(np.clip((45.0 / arm_mass) ** 0.30, 0.25, 1.45))
        mu[GEOMETRY_DIM:] *= mass_damp
        chol[GEOMETRY_DIM:, GEOMETRY_DIM:] *= mass_damp
    return mu, chol


def _conditional_nonneg_z_np(
    u_map: np.ndarray,
    mu_z: np.ndarray,
    chol: np.ndarray,
    prec: np.ndarray,
    g_dim: int = GEOMETRY_DIM,
) -> tuple[np.ndarray, np.ndarray]:
    """Enforce z[g_dim:] >= 0 with exact conditional Gaussian update on u[:g_dim]."""
    z_raw = mu_z + chol @ u_map
    if len(mu_z) <= g_dim or np.all(z_raw[g_dim:] >= 0.0):
        return z_raw, u_map
    z_e = np.maximum(z_raw[g_dim:], 0.0)
    u_e = np.linalg.solve(chol[g_dim:, g_dim:], z_e - mu_z[g_dim:])
    du_e = u_e - u_map[g_dim:]
    u_g = u_map[:g_dim] - np.linalg.solve(
        prec[:g_dim, :g_dim] + 1e-10 * np.eye(g_dim),
        prec[:g_dim, g_dim:] @ du_e,
    )
    u_eff = np.concatenate((u_g, u_e))
    return mu_z + chol @ u_eff, u_eff


def _extract_obs_arrays(req: UnifiedRequestV6) -> tuple[bool, np.ndarray, np.ndarray]:
    n = len(req.support)
    has_rot = all(obs.orientation is not None for obs in req.observations)
    p00_sup = np.stack([r.tcp[:3, 3] for r in req.support])
    if has_rot:
        y_obs = np.empty((n, 6), dtype=np.float64)
        for i, (obs, row) in enumerate(zip(req.observations, req.support, strict=True)):
            T_obs = np.eye(4, dtype=np.float64)
            T_obs[:3, :3] = obs.orientation
            T_obs[:3, 3] = obs.position
            y_obs[i] = chart_log(T_obs @ np.linalg.inv(row.tcp))
    else:
        y_obs = np.stack([
            1000.0 * (obs.position - row.tcp[:3, 3])
            for obs, row in zip(req.observations, req.support, strict=True)
        ])
    return has_rot, y_obs, p00_sup


# ---------------------------------------------------------------------------
# Baseline 1: PhysCalibLSV9 (Classical 48-DoF Kinematic + Compliance LS, No GP)
# ---------------------------------------------------------------------------
class PhysCalibLSV9:
    """Fair classical 48-DoF physical regularized least-squares calibration across ALL regimes."""

    def __init__(self, anchor_path: Path, *, g_only: bool = False):
        with np.load(anchor_path, allow_pickle=False) as d:
            self.mu_z = d["phys_mean"].astype(np.float64)
            self.chol_z = d["phys_chol"].astype(np.float64)
            r_sd = np.maximum(d["r_mean_sd"].astype(np.float64), 1e-4)
            arr_sd = np.maximum(d["r_arrival_sd"].astype(np.float64), 1e-5)
            self.obs_sd = np.sqrt(r_sd ** 2 + arr_sd ** 2)
            self.arr_var = arr_sd ** 2
        self.g_only = bool(g_only)
        self.last_prior_mu_z: np.ndarray | None = None
        self.last_post_z_map: np.ndarray | None = None

    def __call__(self, req: UnifiedRequestV6) -> PredictionV9:
        rows_all = list(req.support) + list(req.query)
        n = len(req.support)
        m_qry = len(req.query)
        m_cfg = len(req.query_q)
        q_all = np.stack([r.q for r in rows_all])
        tcp_all = np.stack([r.tcp for r in rows_all])
        has_load = all(r.mass is not None and r.com is not None for r in rows_all)
        mass_all = np.array([float(r.mass) for r in rows_all]) if has_load else None
        com_all = np.stack([r.com for r in rows_all]) if has_load else None

        mf = extract_mechanical_features_v9(req.robot, q_all, mass_all, com_all)
        b_48, _ = build_linear_48_basis(mf)
        if b_48 is None:
            # Chainless fallback: exact 12-D Base+Tip rigid LS
            B_all = base_tip_basis(tcp_all)
            mu_z = np.zeros(BASE_TIP_DIM, dtype=np.float64)
            chol = np.diag([2.5, 2.5, 2.5, 0.6, 0.6, 0.6, 2.5, 2.5, 2.5, 0.6, 0.6, 0.6])
            g_dim = BASE_TIP_DIM
        else:
            B_all = b_48.copy()
            mu_z, chol = _size_scaled_prior_48(req.robot, self.mu_z, self.chol_z)
            g_dim = GEOMETRY_DIM
            if self.g_only:
                B_all[:, :, g_dim:] = 0.0
                mu_z[g_dim:] = 0.0
                chol[g_dim:, :] = 0.0
                chol[:, g_dim:] = 0.0
                chol[g_dim:, g_dim:] = 1e-6 * np.eye(6)

        has_rot, y_sup, p00_sup = _extract_obs_arrays(req)
        B_sup, B_qry = B_all[:n], B_all[n:]
        d = B_all.shape[-1]

        if has_rot:
            inv_sd = 1.0 / np.maximum(self.obs_sd, 1e-6)
            d_obs = y_sup - np.einsum("nab,b->na", B_sup, mu_z)
            A = (np.matmul(B_sup, chol) * inv_sd[None, :, None]).reshape(6 * n, d)
            b = (d_obs * inv_sd[None, :]).reshape(6 * n)
        else:
            H = _pos_H_np(p00_sup)
            pos_sd = np.maximum(self.obs_sd[:3], 1e-4)
            d_obs = y_sup - np.einsum("nka,nab,b->nk", H, B_sup, mu_z)
            A = (np.matmul(H, np.matmul(B_sup, chol)) / pos_sd[None, :, None]).reshape(3 * n, d)
            b = (d_obs / pos_sd[None, :]).reshape(3 * n)

        prec = 0.5 * (A.T @ A + (A.T @ A).T) + np.eye(d)
        cf = cho_factor(prec, lower=True)
        u_hat = cho_solve(cf, A.T @ b)
        if d > g_dim and not self.g_only:
            z_hat, _ = _conditional_nonneg_z_np(u_hat, mu_z, chol, prec, g_dim=g_dim)
        else:
            z_hat = mu_z + chol @ u_hat
        self.last_prior_mu_z = mu_z if d > g_dim else None
        self.last_post_z_map = z_hat if d > g_dim else None

        g_sup = np.einsum("nab,b->na", B_sup[:, :, :g_dim], z_hat[:g_dim])
        e_sup = np.einsum("nab,b->na", B_sup[:, :, g_dim:], z_hat[g_dim:]) if d > g_dim else np.zeros_like(g_sup)
        g_hat = np.einsum("qab,b->qa", B_qry[:, :, :g_dim], z_hat[:g_dim])
        e_hat = np.einsum("qab,b->qa", B_qry[:, :, g_dim:], z_hat[g_dim:]) if d > g_dim else np.zeros_like(g_hat)

        # Epistemic parameter covariance + empirical residual variance
        inv_prec = cho_solve(cf, np.eye(d))
        cov_z = chol @ inv_prec @ chol.T
        epi_diag = np.einsum("qad,de,qae->qa", B_qry, cov_z, B_qry)

        floor_var = np.maximum(self.obs_sd ** 2, 1e-8)
        if has_rot:
            res = y_sup - (g_sup + e_sup)
            dof = max(n - d / 6.0, 1.0)
            emp_var = np.maximum(np.sum(res ** 2, axis=0) / dof, 0.25 * floor_var)
        else:
            H = _pos_H_np(p00_sup)
            res3 = y_sup - np.einsum("nka,na->nk", H, g_sup + e_sup)
            dof = max(n - d / 3.0, 1.0)
            emp_var = floor_var.copy()
            emp_var[:3] = np.maximum(np.sum(res3 ** 2, axis=0) / dof, 0.25 * floor_var[:3])
            emp_var[3:] = np.maximum(floor_var[3:] * 2.5, 1e-8)

        pred_cov = np.zeros((m_qry, 6, 6), dtype=np.float64)
        for a in range(6):
            pred_cov[:, a, a] = emp_var[a] + epi_diag[:, a]
        rep_cov = np.broadcast_to(np.diag(self.arr_var), (m_cfg, 6, 6)).copy()

        return PredictionV9(
            g_hat=g_hat,
            e_hat=e_hat,
            y_hat=g_hat + e_hat,
            config_indices=req.indices.copy(),
            r_mean=np.zeros((m_cfg, 6), dtype=np.float64),
            pred_cov=pred_cov,
            rep_cov=rep_cov,
            block_covariance_fn=None,
        )


# ---------------------------------------------------------------------------
# Baseline 2: PureGPV9 (Source-Agnostic Pure ARD Matern-3/2 Gaussian Process)
# ---------------------------------------------------------------------------
class PureGPV9:
    """Source-agnostic ARD Matern-3/2 GP directly interpolating total pose error over (q, load)."""

    def __init__(self, anchor_path: Path):
        with np.load(anchor_path, allow_pickle=False) as d:
            self.r_length = d["r_length"].astype(np.float64)
            self.gp_sd = np.maximum(d["r_mean_sd"].astype(np.float64) * 3.0, 1e-4)
            self.arr_sd = np.maximum(d["r_arrival_sd"].astype(np.float64), 1e-5)
            self.nugget_var = np.maximum((self.arr_sd ** 2) * 2.5, 1e-8)

    def _features(self, req: UnifiedRequestV6, rows) -> np.ndarray:
        q = np.stack([r.q for r in rows])
        span = _extract_public_span(req.robot, q)
        x_q = q / span[None, :]
        has_load = all(r.mass is not None and r.com is not None for r in rows)
        if not has_load:
            return x_q
        rating = float(req.robot.features[228]) if bool(req.robot.features[229]) else 25.0
        m_norm = np.array([float(r.mass) for r in rows])[:, None] / max(rating, 1.0)
        c_arr = np.stack([r.com for r in rows]) / 0.15
        return np.hstack((x_q, m_norm, c_arr))

    def __call__(self, req: UnifiedRequestV6) -> PredictionV9:
        n = len(req.support)
        m_qry = len(req.query)
        m_cfg = len(req.query_q)
        has_rot, y_sup, p00_sup = _extract_obs_arrays(req)

        x_sup = self._features(req, req.support)
        x_qry = self._features(req, req.query)
        lens = (
            self.r_length
            if x_sup.shape[1] == 6
            else np.r_[self.r_length, np.array([0.55, 0.80, 0.80, 0.80])]
        )

        k_ss = matern32_ard_np(x_sup, x_sup, lens)
        k_sq = matern32_ard_np(x_sup, x_qry, lens)

        y_hat = np.zeros((m_qry, 6), dtype=np.float64)
        pred_cov = np.zeros((m_qry, 6, 6), dtype=np.float64)

        if has_rot:
            for a in range(6):
                s2 = float(self.gp_sd[a] ** 2)
                nv = float(self.nugget_var[a])
                mat = s2 * k_ss + (nv + 1e-8 * s2) * np.eye(n)
                cf = cho_factor(mat, lower=True)
                alpha = cho_solve(cf, y_sup[:, a])
                w = np.linalg.solve(cf[0], y_sup[:, a])
                gamma2 = float(np.clip((12.0 + np.sum(w ** 2)) / (12.0 + n), 0.5, 250.0))
                y_hat[:, a] = (s2 * k_sq.T) @ alpha
                v = np.linalg.solve(cf[0], np.sqrt(s2) * k_sq)
                p_var = gamma2 * (np.maximum(s2 - np.sum(v ** 2, axis=0), 1e-10) + nv)
                pred_cov[:, a, a] = p_var
        else:
            # 3D position observations directly interpolated in mm, zero orientation mean
            H_qry = _pos_H_np(np.stack([r.tcp[:3, 3] for r in req.query]))
            for a in range(3):
                s2 = float((self.gp_sd[a] * 1.4) ** 2)
                nv = float(self.nugget_var[a] * 2.0)
                mat = s2 * k_ss + (nv + 1e-8 * s2) * np.eye(n)
                cf = cho_factor(mat, lower=True)
                alpha = cho_solve(cf, y_sup[:, a])
                w = np.linalg.solve(cf[0], y_sup[:, a])
                gamma2 = float(np.clip((12.0 + np.sum(w ** 2)) / (12.0 + n), 0.5, 250.0))
                y_hat[:, a] = (s2 * k_sq.T) @ alpha
                v = np.linalg.solve(cf[0], np.sqrt(s2) * k_sq)
                pred_cov[:, a, a] = gamma2 * (np.maximum(s2 - np.sum(v ** 2, axis=0), 1e-8) + nv)
            for a in range(3, 6):
                pred_cov[:, a, a] = (self.gp_sd[a] ** 2) * 2.0 + self.nugget_var[a]
            _ = H_qry

        # Aggregate condition-level y_hat onto unique query configs for r_mean reporting
        r_mean_cfg = np.zeros((m_cfg, 6), dtype=np.float64)
        cnt = np.zeros((m_cfg, 1), dtype=np.float64)
        np.add.at(r_mean_cfg, req.indices, y_hat)
        np.add.at(cnt, req.indices, 1.0)
        r_mean_cfg /= np.maximum(cnt, 1.0)
        rep_cov = np.broadcast_to(np.diag(self.arr_sd ** 2), (m_cfg, 6, 6)).copy()

        return PredictionV9(
            g_hat=np.zeros((m_qry, 6), dtype=np.float64),
            e_hat=np.zeros((m_qry, 6), dtype=np.float64),
            y_hat=y_hat,
            config_indices=req.indices.copy(),
            r_mean=r_mean_cfg,
            pred_cov=pred_cov,
            rep_cov=rep_cov,
            block_covariance_fn=None,
        )


# ---------------------------------------------------------------------------
# Baseline 3: TwoStagePhysGPV9 (Fair Analytical 48-D Linear Physics + Joint GP)
# ---------------------------------------------------------------------------
class TwoStagePhysGPV9:
    """Fair analytical 48-DoF linear physics + standard joint Matern-3/2 GP across ALL regimes."""

    def __init__(self, anchor_path: Path, *, g_only: bool = False):
        self.ls_fallback = PhysCalibLSV9(anchor_path, g_only=g_only)
        with np.load(anchor_path, allow_pickle=False) as d:
            self.mu_z = d["phys_mean"].astype(np.float64)
            self.chol_z = d["phys_chol"].astype(np.float64)
            self.r_sd = np.maximum(d["r_mean_sd"].astype(np.float64), 1e-4)
            self.row_var = np.maximum(d["phys_row"].astype(np.float64), 1e-10)
            self.shared_var = np.maximum(d["phys_shared"].astype(np.float64), 1e-10)
            self.r_length = d["r_length"].astype(np.float64)
            self.arr_var = np.maximum(d["r_arrival_sd"].astype(np.float64), 1e-5) ** 2
        self.g_only = bool(g_only)
        self.last_prior_mu_z: np.ndarray | None = None
        self.last_post_z_map: np.ndarray | None = None

    def __call__(self, req: UnifiedRequestV6) -> PredictionV9:
        rows_all = list(req.support) + list(req.query)
        n = len(req.support)
        m_qry = len(req.query)
        q_all = np.stack([r.q for r in rows_all])
        has_load = all(r.mass is not None and r.com is not None for r in rows_all)
        mass_all = np.array([float(r.mass) for r in rows_all]) if has_load else None
        com_all = np.stack([r.com for r in rows_all]) if has_load else None

        mf = extract_mechanical_features_v9(req.robot, q_all, mass_all, com_all)
        b_48, _ = build_linear_48_basis(mf)
        if b_48 is None:
            self.last_prior_mu_z = None
            self.last_post_z_map = None
            return self.ls_fallback(req)

        B_all = b_48.copy()
        mu_z, chol = _size_scaled_prior_48(req.robot, self.mu_z, self.chol_z)
        if self.g_only:
            B_all[:, :, GEOMETRY_DIM:] = 0.0
            mu_z[GEOMETRY_DIM:] = 0.0
            chol[GEOMETRY_DIM:, :] = 0.0
            chol[:, GEOMETRY_DIM:] = 0.0
            chol[GEOMETRY_DIM:, GEOMETRY_DIM:] = 1e-6 * np.eye(6)

        B_sup, B_qry = B_all[:n], B_all[n:]
        q_sup = q_all[:n]
        span = _extract_public_span(req.robot, q_sup)
        u_q, inv_idx, counts = np.unique(q_sup, axis=0, return_inverse=True, return_counts=True)
        X_sup_u = u_q / span[None, :]
        X_qry_u = req.query_q / span[None, :]
        K_uu = matern32_ard_np(X_sup_u, X_sup_u, self.r_length)
        K_uq = matern32_ard_np(X_sup_u, X_qry_u, self.r_length)
        K_qq = matern32_ard_np(X_qry_u, X_qry_u, self.r_length)

        d = B_all.shape[-1]
        U = len(u_q)
        M = len(X_qry_u)
        has_rot, y_sup, p00_sup = _extract_obs_arrays(req)
        block_cov_fn = None

        if has_rot:
            d_obs = y_sup - np.einsum("nab,b->na", B_sup, mu_z)
            P_sup = np.matmul(B_sup, chol)
            V = np.concatenate((d_obs[..., None], P_sup), axis=-1)
            sums = np.zeros((U, 6, d + 1), dtype=np.float64)
            np.add.at(sums, inv_idx, V)
            means = sums / counts[:, None, None]

            dev = (V - means[inv_idx]) / np.sqrt(self.row_var)[None, :, None]
            info = dev.reshape(-1, d + 1).T @ dev.reshape(-1, d + 1)

            white_list, root_list = [], []
            for a in range(6):
                s2 = float(self.r_sd[a] ** 2)
                V_mat = s2 * K_uu + np.diag(self.shared_var[a] + self.row_var[a] / counts + 1e-9 * s2)
                F_c = cholesky(0.5 * (V_mat + V_mat.T), lower=True)
                w_a = np.linalg.solve(F_c, means[:, a, :])
                info += w_a.T @ w_a
                white_list.append(w_a)
                root_list.append(np.linalg.solve(F_c, float(self.r_sd[a]) * K_uq))

            prec = 0.5 * (info[1:, 1:] + info[1:, 1:].T) + np.eye(d)
            L_p = cholesky(prec, lower=True)
            inv_root = np.linalg.solve(L_p, np.eye(d))
            u_map = inv_root.T @ (inv_root @ info[1:, 0])
            if not self.g_only:
                z_map, u_eff = _conditional_nonneg_z_np(u_map, mu_z, chol, prec, g_dim=GEOMETRY_DIM)
            else:
                z_map = mu_z + chol @ u_map
                u_eff = u_map

            r_mean = np.zeros((M, 6), dtype=np.float64)
            gp_sens = np.zeros((d, M, 6), dtype=np.float64)
            ss_gp = np.zeros(6, dtype=np.float64)
            for a in range(6):
                prod = white_list[a].T @ root_list[a]
                r_mean[:, a] = (prod[0] - u_eff @ prod[1:]) * self.r_sd[a]
                gp_sens[:, :, a] = prod[1:] * self.r_sd[a]
                res_w = white_list[a][:, 0] - white_list[a][:, 1:] @ u_eff
                ss_gp[a] = float(np.sum(res_w ** 2))

            g2_p = float(np.clip((16.0 + ss_gp[:3].sum()) / (16.0 + max(3 * U - 24, 1)), 0.75, 300.0))
            g2_r = float(np.clip((16.0 + ss_gp[3:].sum()) / (16.0 + max(3 * U - 24, 1)), 0.75, 300.0))
            gamma = np.sqrt(np.array([g2_p, g2_p, g2_p, g2_r, g2_r, g2_r]))

            P_qry = np.matmul(B_qry, chol)
            j_epi = np.einsum("ij,qaj->qia", inv_root, P_qry - gp_sens[:, req.indices, :].transpose(1, 2, 0))
            epi_cov = np.einsum("qia,qib->qab", j_epi, j_epi)

            pred_cov = np.zeros((m_qry, 6, 6), dtype=np.float64)
            for a in range(6):
                s2 = float(self.r_sd[a] ** 2)
                red_d = np.sum(root_list[a] ** 2, axis=0) * s2
                gp_d = np.maximum(s2 - red_d, 1e-10)[req.indices]
                pred_cov[:, a, a] = gp_d + self.row_var[a] + self.shared_var[a]
            pred_cov = (pred_cov + epi_cov) * (gamma[None, :, None] * gamma[None, None, :])
            pred_cov_ref = pred_cov
            j_epi_cal = j_epi * gamma[None, None, :]

            def _blk_cov(blk: np.ndarray, rows_blk: np.ndarray | None = None) -> np.ndarray:
                blk = np.asarray(blk, dtype=int)
                b = len(blk)
                if rows_blk is None:
                    rows_blk = np.array([int(np.flatnonzero(req.indices == c)[0]) for c in blk], dtype=int)
                else:
                    rows_blk = np.asarray(rows_blk, dtype=int)
                k_bb = K_qq[np.ix_(blk, blk)]
                cov = np.zeros((6 * b, 6 * b), dtype=np.float64)
                for ax in range(6):
                    sc = float(self.r_sd[ax] * gamma[ax])
                    rb_a = root_list[ax][:, blk] * sc
                    cov[ax::6, ax::6] = (sc ** 2) * k_bb - rb_a.T @ rb_a
                jb = j_epi_cal[rows_blk].transpose(1, 0, 2).reshape(d, 6 * b)
                cov += jb.T @ jb
                for ii, ri in enumerate(rows_blk):
                    sl = slice(6 * ii, 6 * ii + 6)
                    cov[sl, sl] = pred_cov_ref[ri]
                cov = 0.5 * (cov + cov.T)
                vals, vecs = np.linalg.eigh(cov)
                return (vecs * np.maximum(vals, 1e-9)) @ vecs.T

            block_cov_fn = _blk_cov
        else:
            H = _pos_H_np(p00_sup)
            d_obs = y_sup - np.einsum("nka,nab,b->nk", H, B_sup, mu_z)
            HP = np.matmul(H, np.matmul(B_sup, chol))
            H_r = H * self.r_sd[None, None, :]
            K_ss_row = K_uu[np.ix_(inv_idx, inv_idx)]
            cov_y = np.einsum("nik,mjk,nm->nimj", H_r, H_r, K_ss_row).reshape(3 * n, 3 * n)
            H_rw = H * np.sqrt(self.row_var + self.shared_var)[None, None, :]
            row_blk = np.matmul(H_rw, H_rw.swapaxes(-1, -2))
            for i in range(n):
                cov_y[3 * i:3 * i + 3, 3 * i:3 * i + 3] += row_blk[i] + 1e-6 * np.eye(3)
            F_y = cholesky(0.5 * (cov_y + cov_y.T), lower=True)
            W = np.linalg.solve(F_y, np.concatenate((d_obs.reshape(-1, 1), HP.reshape(3 * n, d)), axis=-1))
            info = W.T @ W
            prec = 0.5 * (info[1:, 1:] + info[1:, 1:].T) + np.eye(d)
            L_p = cholesky(prec, lower=True)
            inv_root = np.linalg.solve(L_p, np.eye(d))
            u_map = inv_root.T @ (inv_root @ info[1:, 0])
            if not self.g_only:
                z_map, u_eff = _conditional_nonneg_z_np(u_map, mu_z, chol, prec, g_dim=GEOMETRY_DIM)
            else:
                z_map = mu_z + chol @ u_map
                u_eff = u_map

            res_w = W[:, 0] - W[:, 1:] @ u_eff
            g2 = float(np.clip((16.0 + np.sum(res_w ** 2)) / (16.0 + max(3 * n - 24, 1)), 0.75, 300.0))

            K_sq_row = K_uq[inv_idx, :]
            cross = (H_r[:, :, None, :] * self.r_sd[None, None, None, :] * K_sq_row[:, None, :, None]).reshape(3 * n, 6 * M)
            red = np.linalg.solve(F_y, cross)
            prod = W.T @ red
            r_mean = (prod[0] - u_eff @ prod[1:]).reshape(M, 6)
            gp_sens = prod[1:].reshape(d, M, 6)
            red_m = red.reshape(3 * n, M, 6)

            P_qry = np.matmul(B_qry, chol)
            j_epi = np.einsum("ij,qaj->qia", inv_root, P_qry - gp_sens[:, req.indices, :].transpose(1, 2, 0))
            epi_cov = np.einsum("qia,qib->qab", j_epi, j_epi)

            gp_cfg = np.zeros((M, 6, 6), dtype=np.float64)
            for m_i in range(M):
                c_m = np.diag(self.r_sd ** 2 + self.row_var + self.shared_var) - red_m[:, m_i, :].T @ red_m[:, m_i, :]
                vals, vecs = np.linalg.eigh(0.5 * (c_m + c_m.T))
                gp_cfg[m_i] = (vecs * np.maximum(vals, 1e-10)) @ vecs.T
            pred_cov = g2 * (gp_cfg[req.indices] + epi_cov)
            _ = K_qq

        self.last_prior_mu_z = mu_z
        self.last_post_z_map = z_map
        pred_cov = 0.5 * (pred_cov + np.swapaxes(pred_cov, -1, -2))
        g_hat = np.einsum("qab,b->qa", B_qry[:, :, :GEOMETRY_DIM], z_map[:GEOMETRY_DIM])
        e_hat = np.zeros_like(g_hat) if self.g_only else np.einsum("qab,b->qa", B_qry[:, :, GEOMETRY_DIM:], z_map[GEOMETRY_DIM:])
        rep_cov = np.broadcast_to(np.diag(self.arr_var), (M, 6, 6)).copy()

        return PredictionV9(
            g_hat=g_hat,
            e_hat=e_hat,
            y_hat=g_hat + e_hat + r_mean[req.indices],
            config_indices=req.indices.copy(),
            r_mean=r_mean,
            pred_cov=pred_cov,
            rep_cov=rep_cov,
            block_covariance_fn=block_cov_fn,
        )


# ---------------------------------------------------------------------------
# Baseline 4: DeepMLPV9 (Trainable Pure Context-Conditioned Neural Network)
# ---------------------------------------------------------------------------
class DeepMLPV9(nn.Module):
    """Source-agnostic Context-Conditioned Neural Process / Residual MLP baseline."""

    def __init__(self, width: int = 192, dropout: float = 0.05):
        super().__init__()
        self.width = width
        # Support item encoder: [row_x(35), obs_err_scaled(6), has_rot(1)] = 42 dims
        self.sup_enc = nn.Sequential(
            nn.Linear(42, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
        )
        # Query decoder: [row_x(35), ctx_mean(W), ctx_max(W)] = 35 + 2*W
        self.qry_in = nn.Linear(35 + 2 * width, width)
        self.res1 = nn.Sequential(
            nn.LayerNorm(width), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, width),
        )
        self.res2 = nn.Sequential(
            nn.LayerNorm(width), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, width),
        )
        self.mean_head = nn.Linear(width, 6)
        self.logsd_head = nn.Linear(width, 6)

        self.register_buffer("out_scale", torch.tensor([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3], dtype=torch.float64))
        self.register_buffer("init_sd", torch.tensor([0.6, 0.6, 0.6, 5e-4, 5e-4, 5e-4], dtype=torch.float64))
        nn.init.zeros_(self.mean_head.weight)
        nn.init.zeros_(self.mean_head.bias)
        nn.init.zeros_(self.logsd_head.weight)
        nn.init.zeros_(self.logsd_head.bias)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward_arrays(
        self,
        rx_sup: torch.Tensor,      # [n, 35] float32
        y_sup_6d: torch.Tensor,    # [n, 6] float64 (mm, rad; rot=0 when missing)
        has_rot: bool,
        rx_qry: torch.Tensor,      # [Q, 35] float32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = rx_sup.shape[0]
        q_n = rx_qry.shape[0]
        y_scaled = torch.cat((y_sup_6d[:, :3], y_sup_6d[:, 3:] * 1000.0), dim=-1).to(torch.float32)
        y_comp = torch.sign(y_scaled) * torch.log1p(torch.abs(y_scaled))
        rot_flag = torch.full((n, 1), 1.0 if has_rot else 0.0, dtype=torch.float32, device=rx_sup.device)

        h_s = self.sup_enc(torch.cat((rx_sup, y_comp, rot_flag), dim=-1))
        ctx = torch.cat((h_s.mean(dim=0), h_s.amax(dim=0)), dim=-1).unsqueeze(0).expand(q_n, -1)

        h = self.qry_in(torch.cat((rx_qry, ctx), dim=-1))
        h = h + 0.5 * self.res1(h)
        h = h + 0.5 * self.res2(h)

        mean = self.mean_head(h).to(torch.float64) * self.out_scale[None, :]
        sd = self.init_sd[None, :] * torch.exp(torch.clamp(self.logsd_head(h).to(torch.float64), -3.5, 3.0))
        return mean, sd

    def save_checkpoint(self, path: Path, extra: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_type": "DeepMLPV9",
            "width": self.width,
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "extra": extra or {},
        }, path)

    @classmethod
    def load_checkpoint(cls, path: Path, device: str | torch.device = "cpu") -> "DeepMLPV9":
        p = torch.load(Path(path), map_location="cpu", weights_only=False)
        m = cls(width=int(p.get("width", 192)))
        m.load_state_dict(p["state_dict"], strict=True)
        m.to(device)
        m.eval()
        return m


class DeepMLPPredictorV9:
    """Inference wrapper adapting DeepMLPV9 into PredictionV9."""

    def __init__(self, model: DeepMLPV9):
        self.model = model
        self.model.eval()

    @torch.inference_mode()
    def __call__(self, req: UnifiedRequestV6) -> PredictionV9:
        rows_all = list(req.support) + list(req.query)
        n = len(req.support)
        m_qry = len(req.query)
        m_cfg = len(req.query_q)

        q_all = np.stack([r.q for r in rows_all])
        tcp_all = np.stack([r.tcp for r in rows_all])
        has_load = all(r.mass is not None and r.com is not None for r in rows_all)
        mass_all = np.array([float(r.mass) for r in rows_all]) if has_load else None
        com_all = np.stack([r.com for r in rows_all]) if has_load else None
        rating = float(req.robot.features[228]) if bool(req.robot.features[229]) else None
        rx_all, _ = extract_chainless_features(q_all, tcp_all, mass_all, com_all, rating)

        has_rot, y_sup, _ = _extract_obs_arrays(req)
        y_sup_6d = np.zeros((n, 6), dtype=np.float64)
        if has_rot:
            y_sup_6d[:] = y_sup
        else:
            y_sup_6d[:, :3] = y_sup

        dev = self.model.device
        mean_t, sd_t = self.model.forward_arrays(
            torch.as_tensor(rx_all[:n], dtype=torch.float32, device=dev),
            torch.as_tensor(y_sup_6d, dtype=torch.float64, device=dev),
            has_rot,
            torch.as_tensor(rx_all[n:], dtype=torch.float32, device=dev),
        )
        y_hat = mean_t.cpu().numpy()
        sd_np = sd_t.cpu().numpy()
        pred_cov = np.zeros((m_qry, 6, 6), dtype=np.float64)
        for a in range(6):
            pred_cov[:, a, a] = sd_np[:, a] ** 2

        r_mean_cfg = np.zeros((m_cfg, 6), dtype=np.float64)
        cnt = np.zeros((m_cfg, 1), dtype=np.float64)
        np.add.at(r_mean_cfg, req.indices, y_hat)
        np.add.at(cnt, req.indices, 1.0)
        r_mean_cfg /= np.maximum(cnt, 1.0)

        rep_cov = np.zeros((m_cfg, 6, 6), dtype=np.float64)
        for c in range(m_cfg):
            rep_cov[c] = pred_cov[req.indices == c].mean(axis=0)

        return PredictionV9(
            g_hat=np.zeros((m_qry, 6), dtype=np.float64),
            e_hat=np.zeros((m_qry, 6), dtype=np.float64),
            y_hat=y_hat,
            config_indices=req.indices.copy(),
            r_mean=r_mean_cfg,
            pred_cov=pred_cov,
            rep_cov=rep_cov,
            block_covariance_fn=None,
        )
