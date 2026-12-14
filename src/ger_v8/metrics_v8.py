"""GER-v8 Objective, Transparent & Unit-Rigorous Multi-Source Evaluation Metrics.

Fixes every metric flaw uncovered in the full-project audit:
1. True Physical Units vs. Dimensionless NRMSE (Zero Unit Mislabeling):
   - Physical TCP 3D positional & rotational decomposition RMSEs in exact `mm` and `deg`:
     `G_pos_mm`, `G_rot_deg`, `E_pos_mm`, `E_rot_deg`, `R_pos_mm`, `R_rot_deg` (using exact
     4-state Shapley projection onto the TCP frame so G_tcp + E_tcp + R_tcp closes exactly!).
   - Dimensionless Normalized Relative RMSEs (all 6 components exposed, never hiding rotation or R_mean):
     `G_nrmse_t`, `G_nrmse_r`, `E_nrmse_t`, `E_nrmse_r`, `R_nrmse_t`, `R_nrmse_r`.
2. Observable-Aligned Probabilistic Calibration (True Chi-Square Mahalanobis Ellipsoids):
   - `pos3d_nll` & `cov95_pos3d`: Exact 3D TCP position distribution calibration (fair & observable
     across ALL 5 views including `no_orientation` single-SMR laser tracker!).
   - `joint6d_nll`, `marg6d_nll`, & `cov95_pose6d`: Exact 6D SE(3) pose Mahalanobis ellipsoid calibration.
3. Strictly Separated Intrinsic Aleatoric Repeatability Field Evaluation:
   - `rep_std_ratio`: Median ratio pred_rep_pos_std / true_rep_pos_std (ideal = 1.000; catches inflation!).
   - `rep_std_rmse_mm`: Absolute RMSE (mm) of predicted 3D repeatability std vs true repeatability std.
   - `rep_cov_w2` & `het_spearman_rho`: Pure aleatoric Bures-Wasserstein distance and spatial rank alignment.
4. Inter-Source Error Crosstalk (`abs_crosstalk_GE`, `abs_crosstalk_ER`).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.stats import chi2, spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _sub in ("geu_v5_2_1", "geu_v5_2", "geu_v5"):
    _p = str(ROOT / "docs" / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from geu_v5.physics import chart_exp, log_rot, skew  # noqa: E402
from src.ger_v6.metrics_v6 import _spd_sqrt  # noqa: E402

CHI2_3D_95 = float(chi2.ppf(0.95, df=3))   # 7.814727903251179
CHI2_6D_95 = float(chi2.ppf(0.95, df=6))   # 12.591587243743977


@dataclass
class PredictionV8:
    """Complete prediction contract separating total predictive covariance from intrinsic aleatoric covariance."""
    g_hat: np.ndarray                    # (M_cond, 6) left-chart geometric prediction [mm, rad]
    e_hat: np.ndarray                    # (M_cond, 6) left-chart elastic prediction [mm, rad]
    y_hat: np.ndarray                    # (M_cond, 6) left-chart total mean prediction
    config_indices: np.ndarray           # (M_cond,) mapping query condition row -> unique config [0..M_cfg-1]
    r_mean: np.ndarray                   # (M_cfg, 6) predicted systematic residual field mu_R(q)
    pred_cov: np.ndarray                 # (M_cond, 6, 6) OR (M_cfg, 6, 6) full predictive covariance (epistemic + aleatoric)
    rep_cov: np.ndarray                  # (M_cfg, 6, 6) stripped intrinsic aleatoric repeatability covariance Sigma_rep(q)
    block_covariance_fn: object | None = None  # callable(blk_cfg_idx, row_idx_for_blk) -> (6*B, 6*B)


CORE_KEYS_V8 = (
    # 1. True physical-unit TCP decomposition RMSEs (mm / deg)
    "G_pos_mm",
    "G_rot_deg",
    "E_pos_mm",
    "E_rot_deg",
    "R_pos_mm",
    "R_rot_deg",
    # 2. Dimensionless relative decomposition errors (all 6 exposed)
    "G_nrmse_t",
    "G_nrmse_r",
    "E_nrmse_t",
    "E_nrmse_r",
    "R_nrmse_t",
    "R_nrmse_r",
    # 3. Total compensation RMSE across all arrivals
    "pos_rmse_mm",
    "rot_rmse_deg",
    # 4. Observable 3D & Full 6D probabilistic calibration
    "pos3d_nll",
    "marg6d_nll",
    "joint6d_nll",
    # 5. Pure intrinsic aleatoric repeatability field recovery
    "rep_std_rmse_mm",
    "rep_cov_w2",
)

# True for MSE-stored metrics (take sqrt after macro pooling), False for additive expectations
CORE_IS_SQUARED_V8 = np.array(
    [True] * 14 + [False, False, False] + [True, True],
    dtype=bool,
)

AUX_KEYS_V8 = (
    "cov95_pos3d",
    "cov95_pose6d",
    "rep_std_ratio",
    "het_spearman_rho",
    "abs_crosstalk_GE",
    "abs_crosstalk_ER",
)


def _chart_to_tcp_pos_mm(xi: np.ndarray, t00: np.ndarray) -> np.ndarray:
    """Exact TCP 3D displacement (mm) from left-chart twist xi [..., 6] at nominal pose t00 [..., 4, 4]."""
    pose = chart_exp(xi) @ t00
    return 1000.0 * (pose[..., :3, 3] - t00[..., :3, 3])


def _shapley_tcp_decomposition_mm(
    g_xi: np.ndarray,       # (M_cond, 6)
    e_xi: np.ndarray,       # (M_cond, 6)
    r_xi: np.ndarray,       # (M_cond, 6)
    t00: np.ndarray,        # (M_cond, 4, 4)
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map left-chart (G, E, R_mean) into exact Shapley TCP 3D displacements (mm) matching generator truth."""
    p10 = _chart_to_tcp_pos_mm(g_xi, t00)
    p01 = _chart_to_tcp_pos_mm(e_xi, t00)
    p11 = _chart_to_tcp_pos_mm(g_xi + e_xi, t00)
    p_tot = _chart_to_tcp_pos_mm(g_xi + e_xi + r_xi, t00)
    g_mm = 0.5 * (p10 + (p11 - p01))
    e_mm = 0.5 * (p01 + (p11 - p10))
    r_mm = p_tot - p11
    return g_mm, e_mm, r_mm


def _pos_jacobian_3x6(p00_m: np.ndarray) -> np.ndarray:
    """First-order pushforward Jacobian H [N, 3, 6] mapping left-chart [drho_mm, dphi_rad] -> dp_tcp_mm."""
    n = len(p00_m)
    H = np.zeros((n, 3, 6), dtype=np.float64)
    H[:, :, :3] = np.eye(3, dtype=np.float64)[None, :, :]
    H[:, :, 3:] = -1000.0 * skew(p00_m)
    return H


def _pure_covariance_w2_sq(chol_true: np.ndarray, cov_pred: np.ndarray, axis_scale: np.ndarray) -> float:
    """Standardized zero-mean Bures-Wasserstein squared distance W2^2(N(0, Sigma_true), N(0, Sigma_pred))."""
    inv_s = 1.0 / np.asarray(axis_scale, dtype=np.float64)
    l_t = chol_true * inv_s[None, :, None]
    c_t = np.einsum("nij,nkj->nik", l_t, l_t)
    c_p = cov_pred * (inv_s[None, :, None] * inv_s[None, None, :])
    c_p = 0.5 * (c_p + np.swapaxes(c_p, -1, -2)) + 1e-12 * np.eye(6)[None, :, :]

    sqrt_t = _spd_sqrt(c_t)
    inner = np.einsum("nij,njk,nkl->nil", sqrt_t, c_p, sqrt_t)
    sqrt_inner = _spd_sqrt(inner)
    bures = np.trace(c_t + c_p - 2.0 * sqrt_inner, axis1=1, axis2=2)
    return float(np.mean(np.maximum(bures, 0.0) / 6.0))


def score_episode_v8(
    pred: PredictionV8,
    query_conditions: np.ndarray,   # (M_cond, 2) [q_idx, load_idx]
    unique_q_indices: np.ndarray,   # (M_cfg,)
    nominal_m: np.ndarray,          # (400, 8, 4, 4)
    actual_pose_m: np.ndarray,      # (400, 8, 3, 4, 4)
    truth: dict[str, np.ndarray],
    reference: dict,                # ge: [4], r_mean: [2], axis: [6]
    *,
    blocks: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Score one query episode objectively across physical decomposition, calibration, and aleatoric recovery."""
    query_conditions = np.asarray(query_conditions, dtype=int)
    unique_q_indices = np.asarray(unique_q_indices, dtype=int)
    q_idx, l_idx = query_conditions.T
    cfg_inv = pred.config_indices
    m_cond = len(q_idx)
    m_cfg = len(unique_q_indices)
    num_rep = actual_pose_m.shape[2]

    nom_cond = nominal_m[q_idx, l_idx]  # (M_cond, 4, 4)
    g_true = truth["G"][q_idx, l_idx]   # (M_cond, 6)
    e_true = truth["E"][q_idx, l_idx]   # (M_cond, 6)
    rm_true = truth["R_mean"][unique_q_indices]   # (M_cfg, 6)
    rchol_true = truth["R_chol"][unique_q_indices]  # (M_cfg, 6, 6)

    # 1. Exact Physical TCP Decomposition Errors (mm & deg)
    g_tcp_hat, e_tcp_hat, r_tcp_hat_cond = _shapley_tcp_decomposition_mm(
        pred.g_hat, pred.e_hat, pred.r_mean[cfg_inv], nom_cond
    )
    if "G_tcp_mm" in truth and "E_tcp_mm" in truth and "R_mean_tcp_mm" in truth:
        g_tcp_true = truth["G_tcp_mm"][q_idx, l_idx]
        e_tcp_true = truth["E_tcp_mm"][q_idx, l_idx]
        r_tcp_true_cfg = truth["R_mean_tcp_mm"][unique_q_indices]
    else:
        g_tcp_true, e_tcp_true, r_tcp_cond_t = _shapley_tcp_decomposition_mm(
            g_true, e_true, rm_true[cfg_inv], nom_cond
        )
        r_tcp_true_cfg = np.array([r_tcp_cond_t[cfg_inv == c].mean(axis=0) for c in range(m_cfg)])

    # Average predicted R_tcp across loads at each unique query config
    r_tcp_hat_cfg = np.zeros((m_cfg, 3), dtype=np.float64)
    cnt_cfg = np.zeros((m_cfg, 1), dtype=np.float64)
    np.add.at(r_tcp_hat_cfg, cfg_inv, r_tcp_hat_cond)
    np.add.at(cnt_cfg, cfg_inv, 1.0)
    r_tcp_hat_cfg /= np.maximum(cnt_cfg, 1.0)

    err_g_pos = g_tcp_hat - g_tcp_true
    err_e_pos = e_tcp_hat - e_tcp_true
    err_r_pos_cfg = r_tcp_hat_cfg - r_tcp_true_cfg

    g_pos_mse = float(np.mean(np.sum(err_g_pos ** 2, axis=-1)))
    e_pos_mse = float(np.mean(np.sum(err_e_pos ** 2, axis=-1)))
    r_pos_mse = float(np.mean(np.sum(err_r_pos_cfg ** 2, axis=-1)))

    g_rot_mse = float(np.mean(np.sum(np.rad2deg(pred.g_hat[:, 3:] - g_true[:, 3:]) ** 2, axis=-1)))
    e_rot_mse = float(np.mean(np.sum(np.rad2deg(pred.e_hat[:, 3:] - e_true[:, 3:]) ** 2, axis=-1)))
    r_rot_mse = float(np.mean(np.sum(np.rad2deg(pred.r_mean[:, 3:] - rm_true[:, 3:]) ** 2, axis=-1)))

    # 2. Dimensionless Normalized Relative Errors (all 6 components exposed!)
    ge_scales = np.asarray(reference["ge"], dtype=np.float64)         # [G_t, G_r, E_t, E_r]
    rm_scales = np.asarray(reference.get("r_mean", reference["r"]), dtype=np.float64)  # [Rm_t, Rm_r]
    axis_scale = np.asarray(reference["axis"], dtype=np.float64)      # [6]

    dg = pred.g_hat - g_true
    de = pred.e_hat - e_true
    drm = pred.r_mean - rm_true

    g_nrmse_t2 = float(np.mean(np.sum(dg[:, :3] ** 2, axis=1)) / (ge_scales[0] ** 2))
    g_nrmse_r2 = float(np.mean(np.sum(dg[:, 3:] ** 2, axis=1)) / (ge_scales[1] ** 2))
    e_nrmse_t2 = float(np.mean(np.sum(de[:, :3] ** 2, axis=1)) / (ge_scales[2] ** 2))
    e_nrmse_r2 = float(np.mean(np.sum(de[:, 3:] ** 2, axis=1)) / (ge_scales[3] ** 2))
    r_nrmse_t2 = float(np.mean(np.sum(drm[:, :3] ** 2, axis=1)) / (rm_scales[0] ** 2))
    r_nrmse_r2 = float(np.mean(np.sum(drm[:, 3:] ** 2, axis=1)) / (rm_scales[1] ** 2))

    # 3. Total SE(3) Compensation Error across all M_cond x 3 independent arrivals
    fitted = chart_exp(pred.y_hat) @ nom_cond               # (M_cond, 4, 4)
    act_q = actual_pose_m[q_idx, l_idx]                     # (M_cond, 3, 4, 4)
    pos_diff_mm = 1000.0 * (act_q[..., :3, 3] - fitted[:, None, :3, 3])  # (M_cond, 3, 3)
    pos_mse = float(np.mean(np.sum(pos_diff_mm ** 2, axis=-1)))

    rel_rot = np.einsum("nij,nkjl->nkil", np.swapaxes(fitted[:, :3, :3], -1, -2), act_q[..., :3, :3])
    ang_deg = np.rad2deg(np.linalg.norm(log_rot(rel_rot), axis=-1))
    rot_mse = float(np.mean(ang_deg ** 2))

    # Expand predictive covariance to condition level (M_cond, 6, 6)
    if pred.pred_cov.shape[0] == m_cond:
        cov_cond = pred.pred_cov
    else:
        cov_cond = pred.pred_cov[cfg_inv]

    # 4a. Observable 3D TCP Position Calibration (Exact 3D Mahalanobis Ellipsoid & 3D NLL in mm)
    p00_cond = nom_cond[:, :3, 3]
    H_cond = _pos_jacobian_3x6(p00_cond)  # (M_cond, 3, 6)
    cov_pos3 = np.einsum("nia,nab,njb->nij", H_cond, cov_cond, H_cond)
    cov_pos3 = 0.5 * (cov_pos3 + np.swapaxes(cov_pos3, -1, -2)) + 1e-8 * np.eye(3)[None, :, :]
    chol_pos3 = np.linalg.cholesky(cov_pos3)  # (M_cond, 3, 3)
    logdet_pos3 = 2.0 * np.sum(np.log(np.diagonal(chol_pos3, axis1=1, axis2=2)), axis=1)  # (M_cond,)

    flat_chol3 = np.repeat(chol_pos3, num_rep, axis=0)
    flat_dp3 = pos_diff_mm.reshape(-1, 3, 1)
    white3 = np.linalg.solve(flat_chol3, flat_dp3)[..., 0]  # (M_cond*3, 3)
    maha3_sq = np.sum(white3 ** 2, axis=1)
    logdet3_flat = np.repeat(logdet_pos3, num_rep, axis=0)
    pos3d_nll = float(0.5 * np.mean((maha3_sq + logdet3_flat) / 3.0 + np.log(2.0 * np.pi)))
    cov95_pos3d = float(np.mean(maha3_sq <= CHI2_3D_95))

    # 4b. Full 6D SE(3) Pose Calibration (Exact 6D Mahalanobis Ellipsoid, Marginal NLL & Multi-Site Block Joint NLL)
    inv_s = 1.0 / axis_scale
    cov6_std = cov_cond * (inv_s[None, :, None] * inv_s[None, None, :])
    cov6_std = 0.5 * (cov6_std + np.swapaxes(cov6_std, -1, -2)) + 1e-9 * np.eye(6)[None, :, :]
    chol6_std = np.linalg.cholesky(cov6_std)
    logdet6 = 2.0 * np.sum(np.log(np.diagonal(chol6_std, axis1=1, axis2=2)), axis=1)

    y_true_arr = truth["total"][q_idx, l_idx]  # (M_cond, 3, 6)
    res6_std = (y_true_arr - pred.y_hat[:, None, :]) * inv_s[None, None, :]
    flat_chol6 = np.repeat(chol6_std, num_rep, axis=0)
    white6 = np.linalg.solve(flat_chol6, res6_std.reshape(-1, 6, 1))[..., 0]
    maha6_sq = np.sum(white6 ** 2, axis=1)
    logdet6_flat = np.repeat(logdet6, num_rep, axis=0)
    marg6d_nll = float(0.5 * np.mean((maha6_sq + logdet6_flat) / 6.0 + np.log(2.0 * np.pi)))
    cov95_pose6d = float(np.mean(maha6_sq <= CHI2_6D_95))

    if blocks is not None and pred.block_covariance_fn is not None:
        b_nlls = []
        first_row = np.array([int(np.flatnonzero(cfg_inv == c)[0]) for c in range(m_cfg)], dtype=int)
        for blk in blocks:
            blk = np.asarray(blk, dtype=int)
            rows_blk = first_row[blk]
            b_size = len(blk) * 6
            units = np.tile(axis_scale, len(blk))
            try:
                cov_blk = pred.block_covariance_fn(blk, rows_blk)
            except TypeError:
                cov_blk = pred.block_covariance_fn(blk)
            cov_blk_std = cov_blk / np.outer(units, units)
            cov_blk_std = 0.5 * (cov_blk_std + cov_blk_std.T) + 1e-8 * np.eye(b_size)
            l_blk = np.linalg.cholesky(cov_blk_std)
            ld_blk = 2.0 * float(np.sum(np.log(np.diagonal(l_blk))))
            for k in range(num_rep):
                tgt = ((y_true_arr[rows_blk, k] - pred.y_hat[rows_blk]) * inv_s[None, :]).reshape(-1, 1)
                w_b = np.linalg.solve(l_blk, tgt)[..., 0]
                b_nlls.append(0.5 * ((float(np.sum(w_b ** 2)) + ld_blk) / b_size + np.log(2.0 * np.pi)))
        joint6d_nll = float(np.mean(b_nlls))
    else:
        joint6d_nll = marg6d_nll

    # 5. Pure Intrinsic Aleatoric Repeatability Field Recovery (Strictly Stripped from Epistemic Variance!)
    first_row_cfg = np.array([int(np.flatnonzero(cfg_inv == c)[0]) for c in range(m_cfg)], dtype=int)
    H_cfg = _pos_jacobian_3x6(nom_cond[first_row_cfg, :3, 3])  # (M_cfg, 3, 6)
    cov_true_cfg = np.einsum("nij,nkj->nik", rchol_true, rchol_true)
    true_rep_pos3 = np.einsum("nia,nab,njb->nij", H_cfg, cov_true_cfg, H_cfg)
    pred_rep_pos3 = np.einsum("nia,nab,njb->nij", H_cfg, pred.rep_cov, H_cfg)

    true_rep_std = np.sqrt(np.maximum(np.trace(true_rep_pos3, axis1=1, axis2=2), 1e-12))
    pred_rep_std = np.sqrt(np.maximum(np.trace(pred_rep_pos3, axis1=1, axis2=2), 1e-12))

    rep_std_mse = float(np.mean((pred_rep_std - true_rep_std) ** 2))
    rep_std_ratio = float(np.median(pred_rep_std / np.maximum(true_rep_std, 1e-9)))
    rep_w2_sq = _pure_covariance_w2_sq(rchol_true, pred.rep_cov, axis_scale)
    if np.std(pred_rep_std) > 1e-11 and np.std(true_rep_std) > 1e-11:
        het_rho = float(spearmanr(pred_rep_std, true_rep_std).statistic)
    else:
        het_rho = 0.0

    # 6. Inter-Source Error Crosstalk
    eg_flat = err_g_pos.ravel()
    ee_flat = err_e_pos.ravel()
    er_flat = (r_tcp_hat_cond - r_tcp_true_cfg[cfg_inv]).ravel()
    ct_ge = float(abs(np.corrcoef(eg_flat, ee_flat)[0, 1])) if (np.std(eg_flat) > 1e-11 and np.std(ee_flat) > 1e-11) else 0.0
    ct_er = float(abs(np.corrcoef(ee_flat, er_flat)[0, 1])) if (np.std(ee_flat) > 1e-11 and np.std(er_flat) > 1e-11) else 0.0

    core = np.array([
        g_pos_mse, g_rot_mse, e_pos_mse, e_rot_mse, r_pos_mse, r_rot_mse,
        g_nrmse_t2, g_nrmse_r2, e_nrmse_t2, e_nrmse_r2, r_nrmse_t2, r_nrmse_r2,
        pos_mse, rot_mse,
        pos3d_nll, marg6d_nll, joint6d_nll,
        rep_std_mse, rep_w2_sq,
    ], dtype=np.float64)

    aux = {
        "cov95_pos3d": cov95_pos3d,
        "cov95_pose6d": cov95_pose6d,
        "rep_std_ratio": rep_std_ratio,
        "het_spearman_rho": het_rho,
        "abs_crosstalk_GE": ct_ge,
        "abs_crosstalk_ER": ct_er,
    }
    if not np.isfinite(core).all():
        raise ValueError(f"Non-finite GER-v8 core evaluation score: {core}")
    return core, aux
