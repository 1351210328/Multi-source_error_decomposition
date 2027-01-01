"""V12 核心指标、双真机视图 50%/50% 选模评分与批维向量化可微训练损失模块。

严格锁定：
1. 虚拟集 10 项核心指标（`SIM_METRIC_KEYS_V12`）及 `pos3d` 专属 3D 概率指标（`cov95_pos3d`, `marg3d_nll`）；
2. Validation 选模权重严格对称锁定 **`pose6d : pos3d = 0.50 : 0.50`**（无 `full` 冗余）；
3. 支持批维 `(B, M, ...)` 及单任务 `(M, ...)` 统一计算的 5 项纯净物理+概率可微训练损失（绝不添加任何面向真机的作弊项）。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

CODE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.core.kinematics import chart_exp, log_rot, skew  # noqa: E402
from src.core.types import POS3D_VIEW_V12, POSE6D_VIEW_V12, normalize_view_v12  # noqa: E402

CHI2_3D_95: float = float(chi2.ppf(0.95, df=3))
CHI2_6D_95: float = float(chi2.ppf(0.95, df=6))
LOG_2PI: float = float(math.log(2.0 * math.pi))

SIM_METRIC_KEYS_V12: tuple[str, ...] = (
    "pos_rmse_mm",
    "rot_rmse_deg",
    "G_pos_rmse_mm",
    "G_rot_rmse_deg",
    "E_pos_rmse_mm",
    "E_rot_rmse_deg",
    "R_pos_rmse_mm",
    "R_rot_rmse_deg",
    "cov95_pose6d",
    "marg6d_nll",
)
SIM_METRIC_IS_SQUARED_V12: np.ndarray = np.array(
    [True, True, True, True, True, True, True, True, False, False],
    dtype=bool,
)

REAL_6D_METRIC_KEYS_V12: tuple[str, ...] = (
    "pos_rmse_mm",
    "rot_rmse_deg",
    "cov95_pose6d",
    "marg6d_nll",
)
REAL_3D_METRIC_KEYS_V12: tuple[str, ...] = (
    "pos_rmse_mm",
    "cov95_pos3d",
    "marg3d_nll",
)
REAL_DIFF_METRIC_KEYS_V12: tuple[str, ...] = (
    "delta_G_pos_rmse_mm",
    "delta_G_rot_rmse_deg",
    "delta_E_pos_rmse_mm",
    "delta_E_rot_rmse_deg",
)


@dataclass
class PredictionV12:
    """V12 黑盒统一预测输出契约（所有 6D 向量均位于名义位姿左局部坐标卡 [rho_mm(3), phi_rad(3)]）。"""

    y_hat: np.ndarray           # (M_cond, 6)
    g_hat: np.ndarray           # (M_cond, 6)
    e_hat: np.ndarray           # (M_cond, 6)
    r_mean: np.ndarray          # (M_cfg, 6) 或 (M_cond, 6)
    config_indices: np.ndarray  # (M_cond,)
    pred_cov: np.ndarray        # (M_cond, 6, 6) 或 (M_cfg, 6, 6)
    diagnostics: dict[str, float] | None = None  # 可选软门控激活度等只读诊断记录

    @property
    def r_hat_cond(self) -> np.ndarray:
        if self.r_mean.shape[0] == self.y_hat.shape[0] and self.r_mean.shape[0] != (
            int(self.config_indices.max()) + 1 if len(self.config_indices) else 0
        ):
            return self.r_mean
        if self.r_mean.shape[0] == self.y_hat.shape[0] and np.array_equal(
            self.config_indices, np.arange(self.y_hat.shape[0])
        ):
            return self.r_mean
        return self.r_mean[self.config_indices]

    @property
    def cov6_cond(self) -> np.ndarray:
        if self.pred_cov.shape[0] == self.y_hat.shape[0]:
            return self.pred_cov
        return self.pred_cov[self.config_indices]

    @classmethod
    def from_legacy(cls, pred) -> "PredictionV12":
        if isinstance(pred, cls):
            return pred
        return cls(
            y_hat=np.asarray(pred.y_hat, dtype=np.float64),
            g_hat=np.asarray(pred.g_hat, dtype=np.float64),
            e_hat=np.asarray(pred.e_hat, dtype=np.float64),
            r_mean=np.asarray(pred.r_mean, dtype=np.float64),
            config_indices=np.asarray(pred.config_indices, dtype=int),
            pred_cov=np.asarray(pred.pred_cov, dtype=np.float64),
            diagnostics=getattr(pred, "diagnostics", None),
        )


def _chart_to_tcp_pos_mm(xi: np.ndarray, t00: np.ndarray) -> np.ndarray:
    pose_m = chart_exp(xi) @ t00
    return 1000.0 * (pose_m[..., :3, 3] - t00[..., :3, 3])


def project_chart_to_pos_mm_v12(xi: np.ndarray, p00_m: np.ndarray) -> np.ndarray:
    """将左坐标卡旋量精确前推至 TCP 3D 位置位移（mm）。"""
    xi = np.asarray(xi, dtype=np.float64)
    p00_m = np.asarray(p00_m, dtype=np.float64)
    n = len(p00_m)
    t00 = np.broadcast_to(np.eye(4, dtype=np.float64), (n, 4, 4)).copy()
    t00[:, :3, 3] = p00_m
    return _chart_to_tcp_pos_mm(xi, t00)


def project_cov_to_pos_mm2_v12(cov6: np.ndarray, p00_m: np.ndarray) -> np.ndarray:
    """通过一阶前推雅可比 H = [I_3, -1000 * skew(p00_m)] 将 6D 协方差边缘投影至 3D 位置子空间（mm^2）。"""
    p00_m = np.asarray(p00_m, dtype=np.float64)
    n = len(p00_m)
    H = np.zeros((n, 3, 6), dtype=np.float64)
    H[:, :, :3] = np.eye(3, dtype=np.float64)[None, :, :]
    H[:, :, 3:] = -1000.0 * skew(p00_m)
    cov3 = np.einsum("nij,njk,nlk->nil", H, np.asarray(cov6, dtype=np.float64), H)
    return 0.5 * (cov3 + np.swapaxes(cov3, -1, -2))


def shapley_tcp_decomposition_mm(
    g_xi: np.ndarray,
    e_xi: np.ndarray,
    r_xi: np.ndarray,
    t00: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """四状态 SE(3) Shapley TCP 3D 位置分解（mm）。"""
    p10 = _chart_to_tcp_pos_mm(g_xi, t00)
    p01 = _chart_to_tcp_pos_mm(e_xi, t00)
    p11 = _chart_to_tcp_pos_mm(g_xi + e_xi, t00)
    p_tot = _chart_to_tcp_pos_mm(g_xi + e_xi + r_xi, t00)
    return 0.5 * (p10 + (p11 - p01)), 0.5 * (p01 + (p11 - p10)), p_tot - p11


def _single_point_gaussian_stats(
    err: np.ndarray,
    cov: np.ndarray,
    chi2_95: float,
    jitter: float = 1e-9,
) -> tuple[float, float]:
    err = np.asarray(err, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)
    if err.ndim == 2:
        err = err[:, None, :]
    n, k, d = err.shape
    eye_d = np.eye(d, dtype=np.float64)
    d2_all = np.empty((n, k), dtype=np.float64)
    ld_all = np.empty(n, dtype=np.float64)
    for i in range(n):
        c = 0.5 * (cov[i] + cov[i].T)
        eps = jitter
        L = None
        for _ in range(6):
            try:
                L = np.linalg.cholesky(c + eps * eye_d)
                break
            except np.linalg.LinAlgError:
                eps *= 10.0
        if L is None:
            eigvals, eigvecs = np.linalg.eigh(c)
            eigvals = np.maximum(eigvals, 1e-6)
            L = np.linalg.cholesky((eigvecs * eigvals) @ eigvecs.T)
        ld_all[i] = 2.0 * float(np.sum(np.log(np.diag(L))))
        sol = np.linalg.solve(L, err[i].T)
        d2_all[i] = np.sum(sol ** 2, axis=0)
    cov95 = float(np.mean(d2_all <= chi2_95))
    nll_per_dim = float(np.mean(0.5 * (d2_all + ld_all[:, None] + d * LOG_2PI)) / float(d))
    return cov95, nll_per_dim


def score_sim_episode_v12(
    pred: PredictionV12,
    query_conditions: np.ndarray,
    unique_q_indices: np.ndarray,
    nominal_m: np.ndarray,
    actual_pose_m: np.ndarray,
    truth: dict[str, np.ndarray],
) -> np.ndarray:
    """计算单个虚拟集查询任务上的 V12 10 项核心指标累计向量。"""
    pred = PredictionV12.from_legacy(pred)
    query_conditions = np.asarray(query_conditions, dtype=int)
    unique_q_indices = np.asarray(unique_q_indices, dtype=int)
    q_idx, l_idx = query_conditions.T
    cfg_inv = pred.config_indices
    m_cfg = len(unique_q_indices)

    nom_cond = nominal_m[q_idx, l_idx]
    act_q = actual_pose_m[q_idx, l_idx]
    total_true = truth["total"][q_idx, l_idx]

    fitted_pose = chart_exp(pred.y_hat) @ nom_cond
    pos_err_mm = 1000.0 * (act_q[..., :3, 3] - fitted_pose[:, None, :3, 3])
    pos_mse_mm2 = float(np.mean(np.sum(pos_err_mm ** 2, axis=-1)))

    rot_rel = np.einsum("njki,njkl->njil", fitted_pose[:, None, :3, :3], act_q[..., :3, :3])
    rot_err_deg = np.degrees(np.linalg.norm(log_rot(rot_rel), axis=-1))
    rot_mse_deg2 = float(np.mean(rot_err_deg ** 2))

    r_hat_cond = pred.r_hat_cond
    g_tcp_hat, e_tcp_hat, r_tcp_hat_cond = shapley_tcp_decomposition_mm(
        pred.g_hat, pred.e_hat, r_hat_cond, nom_cond
    )
    g_tcp_true = truth["G_tcp_mm"][q_idx, l_idx]
    e_tcp_true = truth["E_tcp_mm"][q_idx, l_idx]
    r_tcp_true_cfg = truth["R_mean_tcp_mm"][unique_q_indices]

    r_tcp_hat_cfg = np.zeros((m_cfg, 3), dtype=np.float64)
    cnt_cfg = np.zeros((m_cfg, 1), dtype=np.float64)
    np.add.at(r_tcp_hat_cfg, cfg_inv, r_tcp_hat_cond)
    np.add.at(cnt_cfg, cfg_inv, 1.0)
    r_tcp_hat_cfg /= np.maximum(cnt_cfg, 1.0)

    g_pos_mse = float(np.mean(np.sum((g_tcp_hat - g_tcp_true) ** 2, axis=-1)))
    e_pos_mse = float(np.mean(np.sum((e_tcp_hat - e_tcp_true) ** 2, axis=-1)))
    r_pos_mse = float(np.mean(np.sum((r_tcp_hat_cfg - r_tcp_true_cfg) ** 2, axis=-1)))

    g_rot_true = truth["G"][q_idx, l_idx, 3:]
    e_rot_true = truth["E"][q_idx, l_idx, 3:]
    r_rot_true_cfg = truth["R_mean"][unique_q_indices, 3:]
    if pred.r_mean.shape[0] == m_cfg:
        r_rot_hat_cfg = pred.r_mean[:, 3:]
    else:
        r_rot_hat_cfg = np.zeros((m_cfg, 3), dtype=np.float64)
        np.add.at(r_rot_hat_cfg, cfg_inv, r_hat_cond[:, 3:])
        r_rot_hat_cfg /= np.maximum(cnt_cfg, 1.0)

    rad2deg = 180.0 / math.pi
    g_rot_mse = float(np.mean(np.sum(((pred.g_hat[:, 3:] - g_rot_true) * rad2deg) ** 2, axis=-1)))
    e_rot_mse = float(np.mean(np.sum(((pred.e_hat[:, 3:] - e_rot_true) * rad2deg) ** 2, axis=-1)))
    r_rot_mse = float(np.mean(np.sum(((r_rot_hat_cfg - r_rot_true_cfg) * rad2deg) ** 2, axis=-1)))

    err6 = total_true - pred.y_hat[:, None, :]
    cov95_6d, marg6d_nll = _single_point_gaussian_stats(err6, pred.cov6_cond, CHI2_6D_95)

    return np.array(
        [
            pos_mse_mm2,
            rot_mse_deg2,
            g_pos_mse,
            g_rot_mse,
            e_pos_mse,
            e_rot_mse,
            r_pos_mse,
            r_rot_mse,
            cov95_6d,
            marg6d_nll,
        ],
        dtype=np.float64,
    )


def finalize_sim_metrics_v12(raw_avg_vec: np.ndarray) -> dict[str, float]:
    raw_avg_vec = np.asarray(raw_avg_vec, dtype=np.float64)
    vals = np.where(SIM_METRIC_IS_SQUARED_V12, np.sqrt(np.maximum(raw_avg_vec, 0.0)), raw_avg_vec)
    return {k: float(v) for k, v in zip(SIM_METRIC_KEYS_V12, vals, strict=True)}


def compute_validation_selection_score_v12(
    val_by_view: dict[str, dict],
    budget: str = "512",
) -> float:
    """基于 V12 双真机视图（pose6d : pos3d = 0.50 : 0.50）计算 Validation 选模综合评分（越小越优）。"""
    view_weights = {POSE6D_VIEW_V12: 0.50, POS3D_VIEW_V12: 0.50}
    normalized_by_view: dict[str, dict] = {}
    for k, v in val_by_view.items():
        normalized_by_view[normalize_view_v12(k)] = v

    total_score = 0.0
    total_w = 0.0
    for view, w in view_weights.items():
        if view not in normalized_by_view:
            continue
        metrics = normalized_by_view[view]["metrics"][str(budget)]
        decomp_pos = 0.6 * metrics["G_pos_rmse_mm"] + 0.6 * metrics["E_pos_rmse_mm"] + 0.5 * metrics["R_pos_rmse_mm"]
        if view == POS3D_VIEW_V12:
            total_acc = 2.0 * metrics["pos_rmse_mm"]
            prob_cal = 0.0
            d3 = normalized_by_view[view].get("diag_3d_prob", {})
            nll3 = metrics.get("marg3d_nll", d3.get("marg3d_nll"))
            cov3 = metrics.get("cov95_pos3d", d3.get("cov95_pos3d"))
            if nll3 is not None:
                prob_cal += 0.35 * float(nll3)
            if cov3 is not None:
                prob_cal += 2.5 * abs(float(cov3) - 0.95)
            total_score += w * (total_acc + decomp_pos + prob_cal)
        else:
            total_acc = 2.0 * metrics["pos_rmse_mm"] + 4.0 * metrics["rot_rmse_deg"]
            decomp_rot = 1.5 * (
                metrics["G_rot_rmse_deg"] + metrics["E_rot_rmse_deg"] + metrics["R_rot_rmse_deg"]
            )
            prob_cal = 0.35 * metrics["marg6d_nll"] + 2.5 * abs(metrics["cov95_pose6d"] - 0.95)
            total_score += w * (total_acc + decomp_pos + decomp_rot + prob_cal)
        total_w += w
    if total_w <= 0.0:
        raise ValueError("Validation 结果中不包含任何合法 V12 双视图（pose6d / pos3d）")
    return float(total_score / total_w)


def score_real_6d_v12(
    pred: PredictionV12,
    nominal_qry_m: np.ndarray,
    obs_pos_qry_m: np.ndarray,
    obs_rot_qry_mats: np.ndarray,
    y_qry_6d: np.ndarray,
) -> dict[str, float]:
    pred = PredictionV12.from_legacy(pred)
    t_pred = chart_exp(pred.y_hat) @ nominal_qry_m
    pos_err_mm = 1000.0 * (obs_pos_qry_m - t_pred[:, :3, 3])
    pos_rmse = float(np.sqrt(np.mean(np.sum(pos_err_mm ** 2, axis=-1))))

    dR = np.einsum("nji,njk->nik", t_pred[:, :3, :3], obs_rot_qry_mats)
    rot_err_deg = np.degrees(Rotation.from_matrix(dR).magnitude())
    rot_rmse = float(np.sqrt(np.mean(rot_err_deg ** 2)))

    err6 = y_qry_6d - pred.y_hat
    cov95_6d, marg6d_nll = _single_point_gaussian_stats(err6, pred.cov6_cond, CHI2_6D_95)
    return {
        "pos_rmse_mm": pos_rmse,
        "rot_rmse_deg": rot_rmse,
        "cov95_pose6d": cov95_6d,
        "marg6d_nll": marg6d_nll,
    }


def score_real_3d_v12(
    y_pos_hat_mm: np.ndarray,
    pos_cov_mm2: np.ndarray,
    y_pos_true_mm: np.ndarray,
) -> dict[str, float]:
    err3 = np.asarray(y_pos_true_mm, dtype=np.float64) - np.asarray(y_pos_hat_mm, dtype=np.float64)
    pos_rmse = float(np.sqrt(np.mean(np.sum(err3 ** 2, axis=-1))))
    cov95_3d, marg3d_nll = _single_point_gaussian_stats(err3, pos_cov_mm2, CHI2_3D_95)
    return {
        "pos_rmse_mm": pos_rmse,
        "cov95_pos3d": cov95_3d,
        "marg3d_nll": marg3d_nll,
    }


def score_delta_pos_rmse_mm(delta_hat_mm: np.ndarray, delta_true_mm: np.ndarray) -> float:
    diff = np.asarray(delta_hat_mm, dtype=np.float64) - np.asarray(delta_true_mm, dtype=np.float64)
    return float(np.sqrt(np.mean(np.sum(diff ** 2, axis=-1))))


def score_delta_rot_rmse_deg(delta_hat_rad: np.ndarray, delta_true_rad: np.ndarray) -> float:
    diff_deg = np.degrees(np.asarray(delta_hat_rad, dtype=np.float64) - np.asarray(delta_true_rad, dtype=np.float64))
    return float(np.sqrt(np.mean(np.sum(diff_deg ** 2, axis=-1))))


def compute_v12_training_loss(
    y_hat,
    g_hat,
    e_hat,
    r_hat,
    pred_cov,
    y_true,
    g_true,
    e_true,
    r_true,
    *,
    p00_m=None,
    valid_mask=None,
    obs_is_3d: bool = False,
    rot_scale: float = 180.0 / math.pi,
    w_total: float = 1.0,
    w_g: float = 0.5,
    w_e: float = 0.5,
    w_r: float = 0.4,
    w_nll: float = 0.25,
    jitter: float = 1e-6,
):
    """V12 严格限定的 5 项纯净物理+概率可微训练损失（原生支持批维 `(B, M, 6)` 与掩码 `valid_mask`）。"""
    import torch

    def _masked_mean(vals):
        if valid_mask is None:
            return torch.mean(vals)
        m = valid_mask.to(dtype=vals.dtype)
        return torch.sum(vals * m) / m.sum().clamp_min(1.0)

    def _to_tcp_pos_mm(xi_6):
        if p00_m is None:
            return xi_6[..., :3]
        return xi_6[..., :3] - 1000.0 * torch.cross(p00_m, xi_6[..., 3:], dim=-1)

    def _pose_mse(pred_6, target_6):
        pos_sq = torch.sum((_to_tcp_pos_mm(pred_6) - _to_tcp_pos_mm(target_6)) ** 2, dim=-1)
        if obs_is_3d:
            return _masked_mean(pos_sq)
        rot_sq = torch.sum(((pred_6[..., 3:] - target_6[..., 3:]) * rot_scale) ** 2, dim=-1)
        return _masked_mean(pos_sq + rot_sq)

    loss_total = _pose_mse(y_hat, y_true)
    loss_g = _pose_mse(g_hat, g_true)
    loss_e = _pose_mse(e_hat, e_true)
    loss_r = _pose_mse(r_hat, r_true)

    cov_sym6 = 0.5 * (pred_cov + pred_cov.transpose(-1, -2))
    if obs_is_3d:
        err3 = (_to_tcp_pos_mm(y_true) - _to_tcp_pos_mm(y_hat)).unsqueeze(-1)
        if p00_m is None:
            cov3 = cov_sym6[..., :3, :3]
        else:
            px, py, pz = p00_m[..., 0], p00_m[..., 1], p00_m[..., 2]
            z0 = torch.zeros_like(px)
            skew_p = torch.stack((
                torch.stack((z0, -pz, py), dim=-1),
                torch.stack((pz, z0, -px), dim=-1),
                torch.stack((-py, px, z0), dim=-1),
            ), dim=-2)
            eye3 = torch.eye(3, dtype=pred_cov.dtype, device=pred_cov.device).expand_as(skew_p)
            H_pos = torch.cat((eye3, -1000.0 * skew_p), dim=-1)
            cov3 = H_pos @ cov_sym6 @ H_pos.transpose(-1, -2)
        eye3_j = torch.eye(3, dtype=pred_cov.dtype, device=pred_cov.device)
        cov3 = 0.5 * (cov3 + cov3.transpose(-1, -2)) + jitter * eye3_j
        L3, _ = torch.linalg.cholesky_ex(cov3)
        sol3 = torch.linalg.solve_triangular(L3, err3, upper=False)
        d2 = torch.sum(sol3.squeeze(-1) ** 2, dim=-1)
        logdet = 2.0 * torch.sum(torch.log(torch.diagonal(L3, dim1=-2, dim2=-1).clamp_min(1e-12)), dim=-1)
        loss_nll = _masked_mean(0.5 * (d2 + logdet + 3.0 * LOG_2PI) / 3.0)
        nll_key = "loss_marg3d_nll"
    else:
        err = (y_true - y_hat).unsqueeze(-1)
        eye6 = torch.eye(6, dtype=pred_cov.dtype, device=pred_cov.device)
        cov_sym = cov_sym6 + jitter * eye6
        L, _ = torch.linalg.cholesky_ex(cov_sym)
        sol = torch.linalg.solve_triangular(L, err, upper=False)
        d2 = torch.sum(sol.squeeze(-1) ** 2, dim=-1)
        logdet = 2.0 * torch.sum(torch.log(torch.diagonal(L, dim1=-2, dim2=-1).clamp_min(1e-12)), dim=-1)
        loss_nll = _masked_mean(0.5 * (d2 + logdet + 6.0 * LOG_2PI) / 6.0)
        nll_key = "loss_marg6d_nll"

    total = w_total * loss_total + w_g * loss_g + w_e * loss_e + w_r * loss_r + w_nll * loss_nll
    terms = {
        "loss_total": float(loss_total.detach().item()),
        "loss_g": float(loss_g.detach().item()),
        "loss_e": float(loss_e.detach().item()),
        "loss_r": float(loss_r.detach().item()),
        nll_key: float(loss_nll.detach().item()),
        "loss_all": float(total.detach().item()),
    }
    return total, terms
