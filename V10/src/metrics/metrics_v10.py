"""V10 唯一合法的 10 项核心指标、真机 6D/3D 与差分指标及可微训练损失边界。

严格遵循 `V10/docs/01_实验设计与测评指标体系规划.md`：
1. 虚拟集全链路（训练损失 / Validation b=512 选模 / Test-ID & Test-OOD）严格锁定以下 10 个核心指标：
   - 总补偿精度 (2)：`pos_rmse_mm`, `rot_rmse_deg`
   - 物理分解精度 (6)：`G_pos_rmse_mm`, `G_rot_rmse_deg`, `E_pos_rmse_mm`, `E_rot_rmse_deg`,
                      `R_pos_rmse_mm`, `R_rot_rmse_deg`
   - 概率不确定度校准 (2)：`cov95_pose6d`, `marg6d_nll`
2. 真实机械臂评测（与模型内部架构完全解耦）：
   - 6D 真机 (4)：`pos_rmse_mm`, `rot_rmse_deg`, `cov95_pose6d`, `marg6d_nll`
   - 3D 真机 (3)：`pos_rmse_mm`, `cov95_pos3d`, `marg3d_nll`
   - 受控单源物理差分 (6)：`delta_G_pos_rmse_mm`, `delta_G_rot_rmse_deg`,
                           `delta_E_pos_rmse_mm`, `delta_E_rot_rmse_deg`,
                           `delta_R_pos_rmse_mm`, `delta_R_rot_rmse_deg`
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

V10_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = V10_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
for _sub in ("geu_v5_2_1", "geu_v5_2", "geu_v5"):
    _p = str(PROJECT_ROOT / "docs" / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from geu_v5.physics import chart_exp, log_rot, skew  # noqa: E402

CHI2_3D_95: float = float(chi2.ppf(0.95, df=3))  # 7.814727903251179
CHI2_6D_95: float = float(chi2.ppf(0.95, df=6))  # 12.591587243743977
LOG_2PI: float = float(math.log(2.0 * math.pi))

# 虚拟集唯一合法的 10 个核心指标（严格按顺序）
SIM_METRIC_KEYS_V10: tuple[str, ...] = (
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

# 前 8 项为均方根类指标（先汇总均方 MSE 再开方），后 2 项为直接期望平均
SIM_METRIC_IS_SQUARED_V10: np.ndarray = np.array(
    [True, True, True, True, True, True, True, True, False, False],
    dtype=bool,
)

REAL_6D_METRIC_KEYS_V10: tuple[str, ...] = (
    "pos_rmse_mm",
    "rot_rmse_deg",
    "cov95_pose6d",
    "marg6d_nll",
)

REAL_3D_METRIC_KEYS_V10: tuple[str, ...] = (
    "pos_rmse_mm",
    "cov95_pos3d",
    "marg3d_nll",
)

REAL_DIFF_METRIC_KEYS_V10: tuple[str, ...] = (
    "delta_G_pos_rmse_mm",
    "delta_G_rot_rmse_deg",
    "delta_E_pos_rmse_mm",
    "delta_E_rot_rmse_deg",
    "delta_R_pos_rmse_mm",
    "delta_R_rot_rmse_deg",
)


@dataclass
class PredictionV10:
    """V10 黑盒统一预测输出契约（与模型内部架构完全解耦）。

    所有 6D 误差向量均位于名义位姿左局部坐标卡 [rho_mm(3), phi_rad(3)] 下，
    满足 T_pred = chart_exp(xi) @ T_nom。
    """

    y_hat: np.ndarray           # (M_cond, 6) 总预测均值
    g_hat: np.ndarray           # (M_cond, 6) 几何误差预测分量
    e_hat: np.ndarray           # (M_cond, 6) 静力弹性误差预测分量
    r_mean: np.ndarray          # (M_cfg, 6) 或 (M_cond, 6) 系统残差均值分量
    config_indices: np.ndarray  # (M_cond,) 查询行到唯一构型索引 [0..M_cfg-1] 的映射
    pred_cov: np.ndarray        # (M_cond, 6, 6) 或 (M_cfg, 6, 6) 单点 6D 预测协方差矩阵

    @property
    def r_hat_cond(self) -> np.ndarray:
        """返回与查询工况行一一对齐的 (M_cond, 6) 系统残差均值预测。"""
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
        """返回与查询工况行一一对齐的 (M_cond, 6, 6) 单点 6D 协方差矩阵。"""
        if self.pred_cov.shape[0] == self.y_hat.shape[0]:
            return self.pred_cov
        return self.pred_cov[self.config_indices]

    @classmethod
    def from_legacy(cls, pred) -> "PredictionV10":
        """将任意包含同名字段的旧版 PredictionV8/V9 对象零拷贝适配为 PredictionV10。"""
        if isinstance(pred, cls):
            return pred
        return cls(
            y_hat=np.asarray(pred.y_hat, dtype=np.float64),
            g_hat=np.asarray(pred.g_hat, dtype=np.float64),
            e_hat=np.asarray(pred.e_hat, dtype=np.float64),
            r_mean=np.asarray(pred.r_mean, dtype=np.float64),
            config_indices=np.asarray(pred.config_indices, dtype=int),
            pred_cov=np.asarray(pred.pred_cov, dtype=np.float64),
        )


def _chart_to_tcp_pos_mm(xi: np.ndarray, t00: np.ndarray) -> np.ndarray:
    """将左坐标卡 6D 误差旋量 xi [..., 6] 映射为名义位姿 t00 [..., 4, 4] 处的精确 TCP 3D 位置位移（mm）。"""
    pose = chart_exp(xi) @ t00
    return 1000.0 * (pose[..., :3, 3] - t00[..., :3, 3])


def project_chart_to_pos_mm_v10(xi: np.ndarray, p00_m: np.ndarray) -> np.ndarray:
    """将左坐标卡旋量 [rho_mm, phi_rad] 精确前推至 TCP 3D 位置位移（mm）。

    当仅提供名义位置 p00_m [N, 3] 时构造单位姿态名义位姿并调用精确 SE(3) 指数映射，
    与一阶近似相比在大姿态角下无截断误差。
    """
    xi = np.asarray(xi, dtype=np.float64)
    p00_m = np.asarray(p00_m, dtype=np.float64)
    n = len(p00_m)
    t00 = np.broadcast_to(np.eye(4, dtype=np.float64), (n, 4, 4)).copy()
    t00[:, :3, 3] = p00_m
    return _chart_to_tcp_pos_mm(xi, t00)


def project_cov_to_pos_mm2_v10(cov6: np.ndarray, p00_m: np.ndarray) -> np.ndarray:
    """通过一阶前推雅可比 H = [I_3, -1000 * skew(p00_m)] 将 6D 协方差边缘投影至 3D 位置子空间（mm^2）。"""
    p00_m = np.asarray(p00_m, dtype=np.float64)
    n = len(p00_m)
    H = np.zeros((n, 3, 6), dtype=np.float64)
    H[:, :, :3] = np.eye(3, dtype=np.float64)[None, :, :]
    H[:, :, 3:] = -1000.0 * skew(p00_m)
    cov3 = np.einsum("nij,njk,nlk->nil", H, np.asarray(cov6, dtype=np.float64), H)
    cov3 = 0.5 * (cov3 + np.swapaxes(cov3, -1, -2))
    return cov3


def shapley_tcp_decomposition_mm(
    g_xi: np.ndarray,
    e_xi: np.ndarray,
    r_xi: np.ndarray,
    t00: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """与生成器真值严格同口径的四状态 SE(3) Shapley TCP 3D 位置分解（mm）。"""
    p10 = _chart_to_tcp_pos_mm(g_xi, t00)
    p01 = _chart_to_tcp_pos_mm(e_xi, t00)
    p11 = _chart_to_tcp_pos_mm(g_xi + e_xi, t00)
    p_tot = _chart_to_tcp_pos_mm(g_xi + e_xi + r_xi, t00)
    g_mm = 0.5 * (p10 + (p11 - p01))
    e_mm = 0.5 * (p01 + (p11 - p10))
    r_mm = p_tot - p11
    return g_mm, e_mm, r_mm


def _single_point_gaussian_stats(
    err: np.ndarray,
    cov: np.ndarray,
    chi2_95: float,
    jitter: float = 1e-9,
) -> tuple[float, float]:
    """计算单点 D 维高斯分布的经验 95% 马氏椭球覆盖率与边缘负对数似然（nat/dim）。

    支持 err 形状为 (N, D) 或 (N, K, D)，cov 形状为 (N, D, D)。
    """
    err = np.asarray(err, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)
    if err.ndim == 2:
        err = err[:, None, :]  # (N, 1, D)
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
        sol = np.linalg.solve(L, err[i].T)  # (D, K)
        d2_all[i] = np.sum(sol ** 2, axis=0)

    cov95 = float(np.mean(d2_all <= chi2_95))
    nll_per_dim = float(np.mean(0.5 * (d2_all + ld_all[:, None] + d * LOG_2PI)) / float(d))
    return cov95, nll_per_dim


def score_sim_episode_v10(
    pred: PredictionV10,
    query_conditions: np.ndarray,
    unique_q_indices: np.ndarray,
    nominal_m: np.ndarray,
    actual_pose_m: np.ndarray,
    truth: dict[str, np.ndarray],
) -> np.ndarray:
    """计算单个虚拟集查询任务上的 V10 唯一合法 10 项核心指标累计向量（前 8 项为均方值，后 2 项为标量）。

    返回长度为 10 的一维数组，顺序严格对齐 `SIM_METRIC_KEYS_V10`。
    """
    pred = PredictionV10.from_legacy(pred)
    query_conditions = np.asarray(query_conditions, dtype=int)
    unique_q_indices = np.asarray(unique_q_indices, dtype=int)
    q_idx, l_idx = query_conditions.T
    cfg_inv = pred.config_indices
    m_cfg = len(unique_q_indices)

    nom_cond = nominal_m[q_idx, l_idx]           # (M_cond, 4, 4)
    act_q = actual_pose_m[q_idx, l_idx]          # (M_cond, K, 4, 4)
    total_true = truth["total"][q_idx, l_idx]    # (M_cond, K, 6)

    # 1. 总位姿补偿均方误差（mm^2, deg^2）
    fitted_pose = chart_exp(pred.y_hat) @ nom_cond  # (M_cond, 4, 4)
    pos_err_mm = 1000.0 * (act_q[..., :3, 3] - fitted_pose[:, None, :3, 3])
    pos_mse_mm2 = float(np.mean(np.sum(pos_err_mm ** 2, axis=-1)))

    rot_rel = np.einsum("njki,njkl->njil", fitted_pose[:, None, :3, :3], act_q[..., :3, :3])
    rot_err_deg = np.degrees(np.linalg.norm(log_rot(rot_rel), axis=-1))
    rot_mse_deg2 = float(np.mean(rot_err_deg ** 2))

    # 2. 物理分解精度（6 项）：精确 Shapley TCP 3D 位置均方误差 + 旋转向量均方误差
    r_hat_cond = pred.r_hat_cond
    g_tcp_hat, e_tcp_hat, r_tcp_hat_cond = shapley_tcp_decomposition_mm(
        pred.g_hat, pred.e_hat, r_hat_cond, nom_cond
    )
    g_tcp_true = truth["G_tcp_mm"][q_idx, l_idx]
    e_tcp_true = truth["E_tcp_mm"][q_idx, l_idx]
    r_tcp_true_cfg = truth["R_mean_tcp_mm"][unique_q_indices]

    # 按唯一构型聚合 R_tcp_hat（消除同一构型多负载重复计权）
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

    # 3. 单点 6D 概率不确定度校准（cov95_pose6d 与 marg6d_nll）
    err6 = total_true - pred.y_hat[:, None, :]  # (M_cond, K, 6)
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


def finalize_sim_metrics_v10(raw_avg_vec: np.ndarray) -> dict[str, float]:
    """将聚合后的 10 维均方/期望统计向量转化为最终 V10 指标字典。"""
    raw_avg_vec = np.asarray(raw_avg_vec, dtype=np.float64)
    vals = np.where(SIM_METRIC_IS_SQUARED_V10, np.sqrt(np.maximum(raw_avg_vec, 0.0)), raw_avg_vec)
    return {k: float(v) for k, v in zip(SIM_METRIC_KEYS_V10, vals, strict=True)}


def compute_validation_selection_score_v10(
    val_by_view: dict[str, dict],
    budget: str = "512",
) -> float:
    """基于 V10 唯一 10 项核心指标计算 Validation 选模综合评分（越小越优，固定 b=512）。

    严格评估两大类、共三项合法视图：
      - `full`（全量输入，权重 0.40）；
      - `missing_obs_q`（仅缺失实测关节角，保留实测 3D 姿态，权重 0.30）；
      - `missing_obs_q_rot`（实测关节角与实测 3D 姿态双缺失，兼容 `no_orientation`/`missing_obs`，权重 0.30）。
    """
    view_weights = {"full": 0.40, "missing_obs_q": 0.30, "missing_obs_q_rot": 0.30}
    normalized_by_view: dict[str, dict] = {}
    for k, v in val_by_view.items():
        nk = "missing_obs_q_rot" if k in ("missing_obs", "no_orientation") else k
        normalized_by_view[nk] = v
    total_score = 0.0
    total_w = 0.0
    for view, w in view_weights.items():
        if view not in normalized_by_view:
            continue
        metrics = normalized_by_view[view]["metrics"][str(budget)]
        decomp_pos = 0.6 * metrics["G_pos_rmse_mm"] + 0.6 * metrics["E_pos_rmse_mm"] + 0.5 * metrics["R_pos_rmse_mm"]
        if view == "missing_obs_q_rot":
            # 3D 缺失姿态视图仅基于可观测的 3D 位置精度与（若提供）3D 边缘概率指标选模，
            # 与 obs_is_3d=True 训练损失及 8 台 3D 真机评测严格对齐，避免不可观 6D 零空间主导选模。
            total_acc = 2.0 * metrics["pos_rmse_mm"]
            prob_cal = 0.0
            if "marg3d_nll" in metrics:
                prob_cal += 0.35 * metrics["marg3d_nll"]
            if "cov95_pos3d" in metrics:
                prob_cal += 2.5 * abs(metrics["cov95_pos3d"] - 0.95)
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
        raise ValueError("Validation 结果中不包含任何合法 V10 视图（full / missing_obs_q / missing_obs_q_rot）")
    return float(total_score / total_w)


def score_real_6d_v10(
    pred: PredictionV10,
    nominal_qry_m: np.ndarray,
    obs_pos_qry_m: np.ndarray,
    obs_rot_qry_mats: np.ndarray,
    y_qry_6d: np.ndarray,
) -> dict[str, float]:
    """计算 6D 真机（如 IPA UR10）上的 4 项核心指标：pos_rmse_mm, rot_rmse_deg, cov95_pose6d, marg6d_nll。"""
    pred = PredictionV10.from_legacy(pred)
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


def score_real_3d_v10(
    y_pos_hat_mm: np.ndarray,
    pos_cov_mm2: np.ndarray,
    y_pos_true_mm: np.ndarray,
) -> dict[str, float]:
    """计算 3D 单靶球真机上的 3 项核心指标：pos_rmse_mm, cov95_pos3d, marg3d_nll。"""
    err3 = np.asarray(y_pos_true_mm, dtype=np.float64) - np.asarray(y_pos_hat_mm, dtype=np.float64)
    pos_rmse = float(np.sqrt(np.mean(np.sum(err3 ** 2, axis=-1))))
    cov95_3d, marg3d_nll = _single_point_gaussian_stats(err3, pos_cov_mm2, CHI2_3D_95)
    return {
        "pos_rmse_mm": pos_rmse,
        "cov95_pos3d": cov95_3d,
        "marg3d_nll": marg3d_nll,
    }


def score_delta_pos_rmse_mm(delta_hat_mm: np.ndarray, delta_true_mm: np.ndarray) -> float:
    """计算受控单源物理差分的位置 RMSE（mm）：sqrt(mean(||Delta_hat - Delta_true||_2^2))。"""
    diff = np.asarray(delta_hat_mm, dtype=np.float64) - np.asarray(delta_true_mm, dtype=np.float64)
    return float(np.sqrt(np.mean(np.sum(diff ** 2, axis=-1))))


def score_delta_rot_rmse_deg(delta_hat_rad: np.ndarray, delta_true_rad: np.ndarray) -> float:
    """计算受控单源物理差分的姿态角 RMSE（deg）：sqrt(mean(||Delta_rot_hat - Delta_rot_true||_2^2))。"""
    diff_deg = np.degrees(np.asarray(delta_hat_rad, dtype=np.float64) - np.asarray(delta_true_rad, dtype=np.float64))
    return float(np.sqrt(np.mean(np.sum(diff_deg ** 2, axis=-1))))


def compute_v10_training_loss(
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
    obs_is_3d: bool = False,
    rot_scale: float = 180.0 / math.pi,
    w_total: float = 1.0,
    w_g: float = 0.5,
    w_e: float = 0.5,
    w_r: float = 0.4,
    w_nll: float = 0.25,
    jitter: float = 1e-6,
):
    """V10 严格限定的可微训练损失函数边界（PyTorch 实现）。

    严格仅包含：总位姿 MSE + G/E/R 分量 MSE + 单点边缘高斯 NLL。
    - `obs_is_3d=False`（`full` 与 `missing_obs_q` 6D 视图）：监督完整 6D 位置/姿态 MSE + 6D `marg6d_nll`；
    - `obs_is_3d=True`（`missing_obs_q_rot` 3D 单靶球视图）：仅监督 3D 可观测空间（TCP 3D 位置 MSE + 经
      `H_pos = [I_3, -1000 * skew(p00_m)]` 边缘投影后的 3D `marg3d_nll`），与 8 台 3D 真机评测严格同口径，
      避免在无姿态观测的视图下强迫网络靠虚拟集先验拟合不可观姿态零空间。
    禁止包含任何分块 joint6d_nll、rep_kl 或无量纲辅助损失项。
    """
    import torch

    def _to_tcp_pos_mm(xi_6):
        if p00_m is None:
            return xi_6[..., :3]
        return xi_6[..., :3] - 1000.0 * torch.cross(p00_m, xi_6[..., 3:], dim=-1)

    def _pose_mse(pred_6, target_6):
        pos_mse = torch.mean(torch.sum((_to_tcp_pos_mm(pred_6) - _to_tcp_pos_mm(target_6)) ** 2, dim=-1))
        if obs_is_3d:
            return pos_mse
        rot_mse = torch.mean(torch.sum(((pred_6[..., 3:] - target_6[..., 3:]) * rot_scale) ** 2, dim=-1))
        return pos_mse + rot_mse

    loss_total = _pose_mse(y_hat, y_true)
    loss_g = _pose_mse(g_hat, g_true)
    loss_e = _pose_mse(e_hat, e_true)
    loss_r = _pose_mse(r_hat, r_true)

    cov_sym6 = 0.5 * (pred_cov + pred_cov.transpose(-1, -2))
    if obs_is_3d:
        err3 = (_to_tcp_pos_mm(y_true) - _to_tcp_pos_mm(y_hat)).unsqueeze(-1)  # (..., 3, 1)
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
            H_pos = torch.cat((eye3, -1000.0 * skew_p), dim=-1)  # (..., 3, 6)
            cov3 = H_pos @ cov_sym6 @ H_pos.transpose(-1, -2)
        eye3_j = torch.eye(3, dtype=pred_cov.dtype, device=pred_cov.device)
        cov3 = 0.5 * (cov3 + cov3.transpose(-1, -2)) + jitter * eye3_j
        L3 = torch.linalg.cholesky(cov3)
        sol3 = torch.linalg.solve_triangular(L3, err3, upper=False)
        d2 = torch.sum(sol3.squeeze(-1) ** 2, dim=-1)
        logdet = 2.0 * torch.sum(torch.log(torch.diagonal(L3, dim1=-2, dim2=-1).clamp_min(1e-12)), dim=-1)
        loss_nll = torch.mean(0.5 * (d2 + logdet + 3.0 * LOG_2PI) / 3.0)
        nll_key = "loss_marg3d_nll"
    else:
        err = (y_true - y_hat).unsqueeze(-1)  # (..., 6, 1)
        eye6 = torch.eye(6, dtype=pred_cov.dtype, device=pred_cov.device)
        cov_sym = cov_sym6 + jitter * eye6
        L = torch.linalg.cholesky(cov_sym)
        sol = torch.linalg.solve_triangular(L, err, upper=False)
        d2 = torch.sum(sol.squeeze(-1) ** 2, dim=-1)
        logdet = 2.0 * torch.sum(torch.log(torch.diagonal(L, dim1=-2, dim2=-1).clamp_min(1e-12)), dim=-1)
        loss_nll = torch.mean(0.5 * (d2 + logdet + 6.0 * LOG_2PI) / 6.0)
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
