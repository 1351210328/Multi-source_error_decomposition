"""GER-v6 统一多源误差分解与分布场评估指标。

以单一、严谨的统一计分板替代旧版拆分的任务 A / 任务 B 指标：
1. 误差源分解（标准化 RMSE）：G_t、G_r、E_t、E_r、R_mean_t、R_mean_r、R_arrival_t、R_arrival_r
2. 总位姿补偿（跨全部独立查询到达样本）：position_rmse_mm、rotation_rmse_deg
3. 到达样本概率校准：marginal_nll、joint_nll、cov95、joint_cov95
4. 相对于真实分布场 (mu_R(q), Sigma_R(q)) 的精确解析分布场散度：
   field_kl（逐维平均高斯散度 KL(P_true || P_pred)）与 field_w2（标准化 2-Wasserstein 距离）。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh
from scipy.special import ndtri

ROOT = Path(__file__).resolve().parents[2]
for _sub in ("geu_v5_2_1", "geu_v5_2", "geu_v5"):
    _p = str(ROOT / "docs" / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from geu_v5.physics import chart_exp, log_rot  # noqa: E402

LEVELS_V6 = np.array([0.50, 0.80, 0.95], dtype=float)
Z_V6 = ndtri((1.0 + LEVELS_V6) / 2.0)

UNIFIED_CORE_KEYS = (
    "G_t",
    "G_r",
    "E_t",
    "E_r",
    "R_mean_t",
    "R_mean_r",
    "R_arrival_t",
    "R_arrival_r",
    "position_mm",
    "rotation_deg",
    "marginal_nll",
    "joint_nll",
    "field_kl",
    "field_w2",
)
# 前 10 项指标与 field_w2 在宏观开方聚合前以均方值形式存储；
# NLL 与 KL 为可加期望值，直接取均值聚合。
UNIFIED_IS_SQUARED = np.array(
    [True] * 10 + [False, False, False, True],
    dtype=bool,
)


@dataclass
class UnifiedPredictionV6:
    """任意模型在 GER-v6 查询情节上返回的统一预测结果。"""
    g_hat: np.ndarray            # (M_cond, 6) 预测几何误差
    e_hat: np.ndarray            # (M_cond, 6) 预测弹性误差
    y_hat: np.ndarray            # (M_cond, 6) 预测条件均值总误差 (g + e + r_mean[idx])
    config_indices: np.ndarray   # (M_cond,) 将每个查询工况行映射到唯一查询构型 [0..M_cfg-1]
    r_mean: np.ndarray           # (M_cfg, 6) 唯一查询构型处的预测均值 mu_R(q_i)
    r_marginal_cov: np.ndarray   # (M_cfg, 6, 6) 唯一查询构型处的预测边缘协方差 Sigma_R(q_i)
    # 跨唯一查询构型的可选空间互协方差函数，用于计算多位点分块联合负对数似然（Joint NLL）：
    # callable(block_indices) -> 对应 block_indices 上的 (6*B, 6*B) 完整协方差矩阵
    block_covariance_fn: object | None = None


def _spd_sqrt(mat: np.ndarray) -> np.ndarray:
    """形状为 (..., 6, 6) 的批量对称正定矩阵平方根。"""
    vals, vecs = np.linalg.eigh(0.5 * (mat + np.swapaxes(mat, -1, -2)))
    vals = np.maximum(vals, 1e-14)
    return np.einsum("...ik,...k,...jk->...ij", vecs, np.sqrt(vals), vecs)


def gaussian_kl_and_w2(
    mu_true: np.ndarray,
    chol_true: np.ndarray,
    mu_pred: np.ndarray,
    cov_pred: np.ndarray,
    axis_scale: np.ndarray,
) -> tuple[float, float]:
    """计算逐维解析散度 KL(N_true || N_pred) 与标准化平方 Wasserstein 距离 W2^2(N_true, N_pred)。"""
    inv_s = 1.0 / np.asarray(axis_scale, dtype=float)
    d_mu = (mu_pred - mu_true) * inv_s[None, :]  # (M, 6)

    l_true_std = chol_true * inv_s[None, :, None]
    cov_true_std = np.einsum("nij,nkj->nik", l_true_std, l_true_std)
    cov_pred_std = cov_pred * (inv_s[None, :, None] * inv_s[None, None, :])
    cov_pred_std = 0.5 * (cov_pred_std + np.swapaxes(cov_pred_std, -1, -2)) + 1e-10 * np.eye(6)[None, :, :]

    l_pred_std = np.linalg.cholesky(cov_pred_std)

    # 迹项：Trace(Sigma_pred^(-1) Sigma_true) = || L_pred^(-1) L_true ||_F^2
    v_mat = np.linalg.solve(l_pred_std, l_true_std)
    trace_term = np.sum(v_mat * v_mat, axis=(1, 2))

    # 马氏距离项：(mu_pred - mu_true)^T Sigma_pred^(-1) (mu_pred - mu_true)
    w_vec = np.linalg.solve(l_pred_std, d_mu[..., None])[..., 0]
    maha_term = np.sum(w_vec * w_vec, axis=1)

    logdet_true = 2.0 * np.sum(np.log(np.maximum(np.diagonal(l_true_std, axis1=1, axis2=2), 1e-15)), axis=1)
    logdet_pred = 2.0 * np.sum(np.log(np.maximum(np.diagonal(l_pred_std, axis1=1, axis2=2), 1e-15)), axis=1)

    kl_per_dim = 0.5 * (trace_term + maha_term - 6.0 + (logdet_pred - logdet_true)) / 6.0

    # 标准化 2-Wasserstein 距离平方（对 6 维取逐维平均以消除量纲）：
    sqrt_true = _spd_sqrt(cov_true_std)
    inner = np.einsum("nij,njk,nkl->nil", sqrt_true, cov_pred_std, sqrt_true)
    sqrt_inner = _spd_sqrt(inner)
    bures_sq = np.trace(cov_true_std + cov_pred_std - 2.0 * sqrt_inner, axis1=1, axis2=2)
    bures_sq = np.maximum(bures_sq, 0.0)
    w2_sq = (np.sum(d_mu * d_mu, axis=1) + bures_sq) / 6.0

    return float(np.mean(kl_per_dim)), float(np.mean(w2_sq))


def score_unified_episode_v6(
    pred: UnifiedPredictionV6,
    query_conditions: np.ndarray,   # (M_cond, 2) 整型索引 [q_idx, load_idx]
    unique_q_indices: np.ndarray,   # (M_cfg,) 网格中的唯一构型整型索引
    nominal_m: np.ndarray,          # (400, 8, 4, 4)
    actual_pose_m: np.ndarray,      # (400, 8, 3, 4, 4)
    truth: dict[str, np.ndarray],   # G, E, R (400,8,3,6), R_mean (400,6), R_chol (400,6,6), total
    reference: dict,                # ge: [4], r: [2], axis: [6]
    *,
    blocks: np.ndarray | None = None,
    rng_seed: int = 731,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """按照统一 GER-v6 评估契约对单个“安装实例-折-预算”情节进行评分。"""
    q_idx, l_idx = query_conditions.T
    cfg_inv = pred.config_indices
    num_rep = actual_pose_m.shape[2]

    g_true = truth["G"][q_idx, l_idx]  # (M_cond, 6)
    e_true = truth["E"][q_idx, l_idx]  # (M_cond, 6)
    ge_scales = np.asarray(reference["ge"], dtype=float)  # [G_t, G_r, E_t, E_r]
    r_scales = np.asarray(reference["r"], dtype=float)    # [R_t, R_r]
    axis_scale = np.asarray(reference["axis"], dtype=float)  # [6]

    dg = pred.g_hat - g_true
    de = pred.e_hat - e_true
    g_t2 = float(np.mean(np.sum(dg[:, :3] ** 2, axis=1)) / (ge_scales[0] ** 2))
    g_r2 = float(np.mean(np.sum(dg[:, 3:] ** 2, axis=1)) / (ge_scales[1] ** 2))
    e_t2 = float(np.mean(np.sum(de[:, :3] ** 2, axis=1)) / (ge_scales[2] ** 2))
    e_r2 = float(np.mean(np.sum(de[:, 3:] ** 2, axis=1)) / (ge_scales[3] ** 2))

    # 相对于真实 mu_R(q) 的场均值恢复误差
    r_mean_true = truth["R_mean"][unique_q_indices]  # (M_cfg, 6)
    r_chol_true = truth["R_chol"][unique_q_indices]  # (M_cfg, 6, 6)
    drm = pred.r_mean - r_mean_true
    rm_t2 = float(np.mean(np.sum(drm[:, :3] ** 2, axis=1)) / (r_scales[0] ** 2))
    rm_r2 = float(np.mean(np.sum(drm[:, 3:] ** 2, axis=1)) / (r_scales[1] ** 2))

    # 跨全部 M_cond x 3 次独立物理到达样本的到达残差 R 恢复误差
    r_arr_true = truth["R"][q_idx, l_idx]  # (M_cond, 3, 6)
    r_pred_cond = pred.r_mean[cfg_inv][:, None, :]  # (M_cond, 1, 6)
    dra = r_pred_cond - r_arr_true
    ra_t2 = float(np.mean(np.sum(dra[..., :3] ** 2, axis=-1)) / (r_scales[0] ** 2))
    ra_r2 = float(np.mean(np.sum(dra[..., 3:] ** 2, axis=-1)) / (r_scales[1] ** 2))

    # 跨全部 M_cond x 3 次到达样本的总 SE(3) 位姿补偿误差
    nom_q = nominal_m[q_idx, l_idx]  # (M_cond, 4, 4)
    fitted = chart_exp(pred.y_hat) @ nom_q  # (M_cond, 4, 4)
    act_q = actual_pose_m[q_idx, l_idx]  # (M_cond, 3, 4, 4)
    pos_diff_mm = 1000.0 * (act_q[..., :3, 3] - fitted[:, None, :3, 3])
    pos_mse = float(np.mean(np.sum(pos_diff_mm ** 2, axis=-1)))

    rel_rot = np.einsum("nij,nkjl->nkil", np.swapaxes(fitted[:, :3, :3], -1, -2), act_q[..., :3, :3])
    ang_deg = np.rad2deg(np.linalg.norm(log_rot(rel_rot), axis=-1))
    rot_mse = float(np.mean(ang_deg ** 2))

    # 跨全部 M_cond x 3 次到达样本的标准化边缘负对数似然（Marginal NLL）与经验覆盖率
    inv_s = 1.0 / axis_scale
    cov_cfg_std = pred.r_marginal_cov * (inv_s[None, :, None] * inv_s[None, None, :])
    cov_cfg_std = 0.5 * (cov_cfg_std + np.swapaxes(cov_cfg_std, -1, -2)) + 1e-10 * np.eye(6)[None, :, :]
    chol_cfg_std = np.linalg.cholesky(cov_cfg_std)  # (M_cfg, 6, 6)
    logdet_cfg = 2.0 * np.sum(np.log(np.diagonal(chol_cfg_std, axis1=1, axis2=2)), axis=1)  # (M_cfg,)

    # 扩展至 (M_cond, 3, 6)：注意总残差 y_true - y_hat = (G+E 估计残差) + (r_arr - r_pred)
    y_true_arr = truth["total"][q_idx, l_idx]  # (M_cond, 3, 6)
    res_std = (y_true_arr - pred.y_hat[:, None, :]) * inv_s[None, None, :]  # (M_cond, 3, 6)
    chol_cond = chol_cfg_std[cfg_inv]  # (M_cond, 6, 6)
    flat_chol = np.repeat(chol_cond, num_rep, axis=0)
    flat_res = res_std.reshape(-1, 6, 1)
    white = np.linalg.solve(flat_chol, flat_res)[..., 0]  # (M_cond*3, 6)
    logdet_flat = np.repeat(logdet_cfg[cfg_inv], num_rep, axis=0)
    marg_nll = float(0.5 * np.mean((np.sum(white ** 2, axis=1) + logdet_flat) / 6.0 + np.log(2.0 * np.pi)))

    # 置信区间覆盖率（50%、80%、95%）
    sd_std = np.sqrt(np.diagonal(cov_cfg_std, axis1=1, axis2=2))  # (M_cfg, 6)
    sd_flat = np.repeat(sd_std[cfg_inv], num_rep, axis=0)
    z_abs = np.abs(res_std.reshape(-1, 6)) / np.maximum(sd_flat, 1e-12)
    coverage = np.mean(z_abs[None, :, :] <= Z_V6[:, None, None], axis=(1, 2))

    rng = np.random.default_rng(rng_seed)
    pt_noise = rng.standard_normal((6, 128))
    rad_draws = np.max(np.abs(chol_cfg_std @ pt_noise) / np.maximum(sd_std[..., None], 1e-12), axis=1)
    simul_thresh = np.quantile(rad_draws, LEVELS_V6, axis=1)  # (3, M_cfg)
    simul_flat = np.repeat(simul_thresh[:, cfg_inv], num_rep, axis=1)
    joint_coverage = np.mean(z_abs.max(axis=1)[None, :] <= simul_flat, axis=1)

    # 跨唯一查询构型的多位点分块联合负对数似然（Joint NLL，对重复到达 0..2 求均值）
    if blocks is not None and pred.block_covariance_fn is not None:
        # 在分块内每个构型的单工况全部 3 次重复到达上评分，使各到达样本保持条件独立
        b_nlls = []
        # 将 [0..M_cfg-1] 中的每个唯一查询构型 c 映射到其在 query_conditions 中首次出现的行索引
        first_row = np.array([int(np.flatnonzero(cfg_inv == c)[0]) for c in range(len(unique_q_indices))])
        for blk in blocks:
            blk = np.asarray(blk, dtype=int)
            b_size = len(blk) * 6
            units = np.tile(axis_scale, len(blk))
            cov_blk = pred.block_covariance_fn(blk) / np.outer(units, units)
            cov_blk = 0.5 * (cov_blk + cov_blk.T) + 1e-9 * np.eye(b_size)
            l_blk = np.linalg.cholesky(cov_blk)
            ld_blk = 2.0 * float(np.sum(np.log(np.diagonal(l_blk))))
            rows_blk = first_row[blk]
            for k in range(num_rep):
                target = ((y_true_arr[rows_blk, k] - pred.y_hat[rows_blk]) * inv_s[None, :]).reshape(-1, 1)
                w_b = np.linalg.solve(l_blk, target)[..., 0]
                b_nlls.append(0.5 * ((float(np.sum(w_b ** 2)) + ld_blk) / b_size + np.log(2.0 * np.pi)))
        joint_nll = float(np.mean(b_nlls))
    else:
        joint_nll = marg_nll

    # 相对于真实分布场 (mu_R(q), Sigma_R(q)) 的精确解析分布场散度
    field_kl, field_w2_sq = gaussian_kl_and_w2(
        r_mean_true, r_chol_true, pred.r_mean, pred.r_marginal_cov, axis_scale
    )

    core = np.array(
        [
            g_t2, g_r2, e_t2, e_r2,
            rm_t2, rm_r2, ra_t2, ra_r2,
            pos_mse, rot_mse,
            marg_nll, joint_nll, field_kl, field_w2_sq,
        ],
        dtype=float,
    )
    aux = {
        "coverage": coverage,
        "joint_coverage": joint_coverage,
    }
    if not np.isfinite(core).all():
        raise ValueError(f"Non-finite unified GER-v6 evaluation score: {core}")
    return core, aux
