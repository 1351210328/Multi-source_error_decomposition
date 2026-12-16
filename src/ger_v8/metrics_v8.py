"""GER-v8 客观、透明且量纲严格的多源误差分解评估指标体系。

修复了全项目审计中发现的所有指标缺陷：
1. 真实物理量纲与无量纲 NRMSE 严格区分（彻底杜绝单位误标）：
   - 精确以 `mm` 与 `deg` 表示的 TCP 物理 3D 位置与姿态分解均方根误差（RMSE）：
     `G_pos_mm`、`G_rot_deg`、`E_pos_mm`、`E_rot_deg`、`R_pos_mm`、`R_rot_deg`（采用精确的
     四状态 Shapley 值向 TCP 坐标系投影，使得 G_tcp + E_tcp + R_tcp 达到机器精度闭合！）。
   - 无量纲归一化相对均方根误差（完整公开全部 6 个分量，绝不隐藏姿态项或 R_mean 项）：
     `G_nrmse_t`、`G_nrmse_r`、`E_nrmse_t`、`E_nrmse_r`、`R_nrmse_t`、`R_nrmse_r`。
2. 与可观测量对齐的概率校准指标（真实卡方马氏椭球）：
   - `pos3d_nll` 与 `cov95_pos3d`：精确的 3D TCP 位置分布概率校准（在包含 `no_orientation`
     单靶球激光跟踪仪场景在内的全部 5 种观测视图下均公平且直接可观测！）。
   - `joint6d_nll`、`marg6d_nll` 与 `cov95_pose6d`：精确的 6D SE(3) 位姿马氏椭球概率校准。
3. 严格剥离认知方差后的内禀偶然重复定位场评估：
   - `rep_std_ratio`：预测位置重复性标准差与真实重复性标准差的中位数之比（理想值 = 1.000；精准捕捉方差膨胀！）。
   - `rep_std_rmse_mm`：预测 3D 重复定位标准差相对于真实重复定位标准差的绝对 RMSE（mm）。
   - `rep_cov_w2` 与 `het_spearman_rho`：纯偶然协方差 Bures-Wasserstein 距离与空间秩相关对齐度。
4. 跨误差源串扰度指标（`abs_crosstalk_GE`、`abs_crosstalk_ER`）。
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

CHI2_3D_95 = float(chi2.ppf(0.95, df=3))   # 3 自由度 95% 卡方分位数（7.814727903251179）
CHI2_6D_95 = float(chi2.ppf(0.95, df=6))   # 6 自由度 95% 卡方分位数（12.591587243743977）


@dataclass
class PredictionV8:
    """将总预测协方差与内禀偶然重复定位协方差严格分离的完整预测输出契约。"""
    g_hat: np.ndarray                    # (M_cond, 6) 左局部坐标图下的几何误差预测 [mm, rad]
    e_hat: np.ndarray                    # (M_cond, 6) 左局部坐标图下的弹性误差预测 [mm, rad]
    y_hat: np.ndarray                    # (M_cond, 6) 左局部坐标图下的总均值误差预测
    config_indices: np.ndarray           # (M_cond,) 查询工况行到唯一位形索引 [0..M_cfg-1] 的映射
    r_mean: np.ndarray                   # (M_cfg, 6) 预测的系统残差均值场 mu_R(q)
    pred_cov: np.ndarray                 # (M_cond, 6, 6) 或 (M_cfg, 6, 6) 完整预测协方差（认知 + 偶然）
    rep_cov: np.ndarray                  # (M_cfg, 6, 6) 剥离后的纯内禀偶然重复定位协方差 Sigma_rep(q)
    block_covariance_fn: object | None = None  # 可调用对象：(blk_cfg_idx, row_idx_for_blk) -> (6*B, 6*B)


CORE_KEYS_V8 = (
    # 1. 真实物理量纲的 TCP 分解均方根误差（mm / deg）
    "G_pos_mm",
    "G_rot_deg",
    "E_pos_mm",
    "E_rot_deg",
    "R_pos_mm",
    "R_rot_deg",
    # 2. 无量纲相对分解误差（全部 6 个分量完整公开）
    "G_nrmse_t",
    "G_nrmse_r",
    "E_nrmse_t",
    "E_nrmse_r",
    "R_nrmse_t",
    "R_nrmse_r",
    # 3. 跨所有重复到达样本的总位姿补偿 RMSE
    "pos_rmse_mm",
    "rot_rmse_deg",
    # 4. 可观测 3D 与完整 6D 概率校准指标
    "pos3d_nll",
    "marg6d_nll",
    "joint6d_nll",
    # 5. 纯内禀偶然重复定位场恢复指标
    "rep_std_rmse_mm",
    "rep_cov_w2",
)

# 以均方误差（MSE）形式累计存储的指标标记为 True（宏平均汇总后开平方），可加期望类指标标记为 False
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
    """在名义位姿 t00 [..., 4, 4] 处由左局部坐标旋量 xi [..., 6] 计算精确 TCP 3D 位置位移（mm）。"""
    pose = chart_exp(xi) @ t00
    return 1000.0 * (pose[..., :3, 3] - t00[..., :3, 3])


def _shapley_tcp_decomposition_mm(
    g_xi: np.ndarray,       # (M_cond, 6)
    e_xi: np.ndarray,       # (M_cond, 6)
    r_xi: np.ndarray,       # (M_cond, 6)
    t00: np.ndarray,        # (M_cond, 4, 4)
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将左局部坐标下的 (G, E, R_mean) 映射为与数据生成器真值严格一致的精确 Shapley TCP 3D 位移（mm）。"""
    p10 = _chart_to_tcp_pos_mm(g_xi, t00)
    p01 = _chart_to_tcp_pos_mm(e_xi, t00)
    p11 = _chart_to_tcp_pos_mm(g_xi + e_xi, t00)
    p_tot = _chart_to_tcp_pos_mm(g_xi + e_xi + r_xi, t00)
    g_mm = 0.5 * (p10 + (p11 - p01))
    e_mm = 0.5 * (p01 + (p11 - p10))
    r_mm = p_tot - p11
    return g_mm, e_mm, r_mm


def _pos_jacobian_3x6(p00_m: np.ndarray) -> np.ndarray:
    """将左局部坐标微元 [drho_mm, dphi_rad] 映射至 dp_tcp_mm 的一阶前推雅可比矩阵 H [N, 3, 6]。"""
    n = len(p00_m)
    H = np.zeros((n, 3, 6), dtype=np.float64)
    H[:, :, :3] = np.eye(3, dtype=np.float64)[None, :, :]
    H[:, :, 3:] = -1000.0 * skew(p00_m)
    return H


def _pure_covariance_w2_sq(chol_true: np.ndarray, cov_pred: np.ndarray, axis_scale: np.ndarray) -> float:
    """标准化零均值高斯分布间的 Bures-Wasserstein 平方距离 W2^2(N(0, Sigma_true), N(0, Sigma_pred))。"""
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
    query_conditions: np.ndarray,   # (M_cond, 2) 查询工况对 [q_idx, load_idx]
    unique_q_indices: np.ndarray,   # (M_cfg,) 唯一查询位形索引
    nominal_m: np.ndarray,          # (400, 8, 4, 4) 名义位姿矩阵
    actual_pose_m: np.ndarray,      # (400, 8, 3, 4, 4) 实际观测位姿矩阵
    truth: dict[str, np.ndarray],
    reference: dict,                # 参考归一化尺度：ge: [4], r_mean: [2], axis: [6]
    *,
    blocks: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """从物理误差分解、概率校准与偶然重复定位恢复三个维度对单个查询任务进行客观评分。"""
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

    # 1. 精确物理 TCP 分解误差（mm 与 deg）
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

    # 在每个唯一查询位形处对跨负载预测的 R_tcp 取均值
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

    # 2. 无量纲归一化相对误差（全部 6 个分量均公开评估！）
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

    # 3. 跨全部 M_cond x 3 次独立重复到达样本的总 SE(3) 位姿补偿误差
    fitted = chart_exp(pred.y_hat) @ nom_cond               # (M_cond, 4, 4)
    act_q = actual_pose_m[q_idx, l_idx]                     # (M_cond, 3, 4, 4)
    pos_diff_mm = 1000.0 * (act_q[..., :3, 3] - fitted[:, None, :3, 3])  # (M_cond, 3, 3)
    pos_mse = float(np.mean(np.sum(pos_diff_mm ** 2, axis=-1)))

    rel_rot = np.einsum("nij,nkjl->nkil", np.swapaxes(fitted[:, :3, :3], -1, -2), act_q[..., :3, :3])
    ang_deg = np.rad2deg(np.linalg.norm(log_rot(rel_rot), axis=-1))
    rot_mse = float(np.mean(ang_deg ** 2))

    # 将预测协方差展开至工况行维度 (M_cond, 6, 6)
    if pred.pred_cov.shape[0] == m_cond:
        cov_cond = pred.pred_cov
    else:
        cov_cond = pred.pred_cov[cfg_inv]

    # 4a. 可观测 3D TCP 位置概率校准（精确 3D 马氏椭球与以 mm 计量的 3D NLL）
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

    # 4b. 完整 6D SE(3) 位姿概率校准（精确 6D 马氏椭球、边缘 NLL 与多站点分块联合 NLL）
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

    # 5. 纯内禀偶然重复定位场恢复评估（已严格从参数认知方差中剥离！）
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

    # 6. 跨误差源串扰度评估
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
