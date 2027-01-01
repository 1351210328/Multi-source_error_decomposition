"""V12 层 1 外部输入强校验与层 5 外部输出强校验契约模块。

严格遵循 V12 双真机视图规范：
1. 唯一合法输入视图为两档真实工业跟踪仪工位：`pose6d`（6D 激光跟踪仪完整位姿）与 `pos3d`（3D 单靶球位置）；
   已彻底移除无真机场景的 `full` 双编码器视图与 `obs_q_rad` 字段；
2. 机器人名义物理信息（运动链、连杆质量与质心）与负载信息（`mass`, `com`；空载须显式填 `0.0`）一律不允许缺失；
3. 校验层 5 输出 `PredictionV12` 的张量形状、数值有限性、精确代数闭合（`y_hat == g_hat + e_hat + r_hat_cond`）
   以及 6×6 单点协方差严格对称正定性。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.core.types import (  # noqa: E402
    POS3D_VIEW_V12,
    POSE6D_VIEW_V12,
    Robot,
    UnifiedRequestV12,
    normalize_view_v12,
)
from src.metrics.metrics_v12 import PredictionV12  # noqa: E402


@dataclass(frozen=True)
class ValidatedRequestV12:
    """经 V12 层 1 强校验后的标准化外部请求容器（仅允许送入层 2 解析物理引擎）。"""

    raw_view: str
    canonical_view: str            # 'pose6d' 或 'pos3d'
    support_budget: int
    robot: Robot
    q_sup: np.ndarray              # (b, 6) 名义指令关节角 (rad)
    tcp_sup: np.ndarray            # (b, 4, 4) 支持集名义 TCP 齐次矩阵 (m)
    mass_sup: np.ndarray           # (b,) 支持集外部负载质量 (kg，非空非负，空载为 0.0)
    com_sup: np.ndarray            # (b, 3) 支持集外部负载质心 (m，非空，空载为 0)
    obs_pos_sup: np.ndarray        # (b, 3) 实测末端 TCP 3D 位置 (m)
    obs_rot_sup: np.ndarray | None # (b, 3, 3) 实测末端旋转矩阵（pose6d 提供，pos3d 为 None）
    obs_rot_mask: np.ndarray       # (b,) bool，标记每条支持记录是否包含实测 3D 末端姿态
    q_qry: np.ndarray              # (M_cond, 6) 查询集名义指令关节角 (rad)
    tcp_qry: np.ndarray            # (M_cond, 4, 4) 查询集名义 TCP 齐次矩阵 (m)
    mass_qry: np.ndarray           # (M_cond,) 查询集外部负载质量 (kg，非空非负)
    com_qry: np.ndarray            # (M_cond, 3) 查询集外部负载质心 (m，非空)
    query_q: np.ndarray            # (M_cfg, 6) 查询集唯一关节构型 (rad)
    query_indices: np.ndarray      # (M_cond,) int，查询行到唯一构型索引映射
    has_obs_rot: bool              # 是否具备实测 3D 末端姿态


def _validate_robot_mandatory_fields(robot: Robot) -> None:
    """强制校验机器人名义物理信息（运动链、连杆质量与质心）完整可用，不允许缺失。"""
    f = np.asarray(robot.features, dtype=np.float64)
    if f.ndim != 1 or len(f) < 230:
        raise ValueError(f"V12 要求 Robot.features 为长度 230 的一维数组，实际形状为 {f.shape}")
    if not (f[188] == 1.0 and np.isfinite(f[:188]).all()):
        raise ValueError("V12 强制要求机器人名义运动学链（nominal_chain）完整提供，不允许缺失")
    if not (f[208] == 1.0 and np.isfinite(f[202:208]).all() and (f[202:208] > 0.0).all()):
        raise ValueError("V12 强制要求连杆名义质量（link_mass_kg）完整提供且严格为正，不允许缺失")
    if not (f[227] == 1.0 and np.isfinite(f[209:227]).all()):
        raise ValueError("V12 强制要求连杆名义质心（link_com_body_m）完整提供，不允许缺失")


def _extract_mandatory_rows(rows: tuple, role: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """提取并强制校验支持集/查询集工况行：指令关节角、名义位姿与负载（质量+质心）均不允许缺失。"""
    if not rows:
        raise ValueError(f"V12 {role} 行集合不能为空")
    n = len(rows)
    q_arr = np.empty((n, 6), dtype=np.float64)
    tcp_arr = np.empty((n, 4, 4), dtype=np.float64)
    mass_arr = np.empty((n,), dtype=np.float64)
    com_arr = np.empty((n, 3), dtype=np.float64)
    for i, r in enumerate(rows):
        q = np.asarray(r.q, dtype=np.float64)
        tcp = np.asarray(r.tcp, dtype=np.float64)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError(f"V12 {role}[{i}].q 必须为有限的 6 维名义指令关节角")
        if tcp.shape != (4, 4) or not np.isfinite(tcp).all():
            raise ValueError(f"V12 {role}[{i}].tcp 必须为有限的 4×4 齐次变换矩阵")
        if r.mass is None or r.com is None:
            raise ValueError(
                f"V12 强制要求负载信息（mass 与 com）不允许缺失（空载请显式填入 0.0 kg 与 [0, 0, 0] m），"
                f"但在 {role}[{i}] 中检测到缺失"
            )
        m_val = float(np.asarray(r.mass, dtype=np.float64).reshape(()))
        c_val = np.asarray(r.com, dtype=np.float64)
        if not np.isfinite(m_val) or m_val < 0.0:
            raise ValueError(f"V12 {role}[{i}].mass 必须为有限非负数，实际为 {m_val}")
        if c_val.shape != (3,) or not np.isfinite(c_val).all():
            raise ValueError(f"V12 {role}[{i}].com 必须为有限的 3 维质心坐标")
        q_arr[i] = q
        tcp_arr[i] = tcp
        mass_arr[i] = m_val
        com_arr[i] = c_val
    return q_arr, tcp_arr, mass_arr, com_arr


def validate_request_v12(req: UnifiedRequestV12) -> ValidatedRequestV12:
    """按 V12 层 1 输入规范严格校验 UnifiedRequestV12。"""
    norm_view = normalize_view_v12(req.view)
    _validate_robot_mandatory_fields(req.robot)

    b = len(req.support)
    if b <= 0 or len(req.observations) != b:
        raise ValueError(f"支持集工况数 ({b}) 与观测数 ({len(req.observations)}) 必须正且严格相等")
    if int(req.support_budget) != b:
        raise ValueError(f"support_budget ({req.support_budget}) 与实际支持集条数 ({b}) 不一致")

    q_sup, tcp_sup, mass_sup, com_sup = _extract_mandatory_rows(req.support, "support")
    q_qry, tcp_qry, mass_qry, com_qry = _extract_mandatory_rows(req.query, "query")

    obs_pos_sup = np.empty((b, 3), dtype=np.float64)
    obs_rot_mask = np.zeros((b,), dtype=bool)
    obs_rot_buf = np.broadcast_to(np.eye(3, dtype=np.float64), (b, 3, 3)).copy()
    for i, obs in enumerate(req.observations):
        if obs.position is None:
            raise ValueError(f"V12 强制要求实测 3D 末端位置不可缺失，但 observations[{i}].position 为 None")
        pos = np.asarray(obs.position, dtype=np.float64)
        if pos.shape != (3,) or not np.isfinite(pos).all():
            raise ValueError(f"V12 observations[{i}].position 必须为有限 3 维坐标")
        obs_pos_sup[i] = pos
        if obs.orientation is not None and norm_view == POSE6D_VIEW_V12:
            rot = np.asarray(obs.orientation, dtype=np.float64)
            if rot.shape != (3, 3) or not np.isfinite(rot).all():
                raise ValueError(f"V12 observations[{i}].orientation 必须为有限 3×3 旋转矩阵")
            obs_rot_buf[i] = rot
            obs_rot_mask[i] = True

    has_obs_rot = bool(obs_rot_mask.any())
    if norm_view == POSE6D_VIEW_V12 and not bool(obs_rot_mask.all()):
        raise ValueError("V12 'pose6d' 视图要求所有支持样本必须提供实测 3D 末端姿态")
    if norm_view == POS3D_VIEW_V12 and has_obs_rot:
        obs_rot_mask[:] = False
        has_obs_rot = False

    query_q = np.asarray(req.query_q, dtype=np.float64)
    query_indices = np.asarray(req.indices, dtype=int)
    if query_q.ndim != 2 or query_q.shape[1] != 6 or not np.isfinite(query_q).all():
        raise ValueError(f"query_q 必须为有限的 (M_cfg, 6) 数组，实际形状为 {query_q.shape}")
    if query_indices.shape != (len(q_qry),) or (query_indices < 0).any() or (query_indices >= len(query_q)).any():
        raise ValueError("query_indices 长度或索引范围与 query / query_q 不一致")

    return ValidatedRequestV12(
        raw_view=str(req.view),
        canonical_view=norm_view,
        support_budget=b,
        robot=req.robot,
        q_sup=q_sup,
        tcp_sup=tcp_sup,
        mass_sup=mass_sup,
        com_sup=com_sup,
        obs_pos_sup=obs_pos_sup,
        obs_rot_sup=obs_rot_buf if has_obs_rot else None,
        obs_rot_mask=obs_rot_mask,
        q_qry=q_qry,
        tcp_qry=tcp_qry,
        mass_qry=mass_qry,
        com_qry=com_qry,
        query_q=query_q,
        query_indices=query_indices,
        has_obs_rot=has_obs_rot,
    )


def validate_prediction_v12(
    pred: PredictionV12,
    req: UnifiedRequestV12,
    *,
    closure_tol: float = 1e-10,
    min_eig_tol: float = 0.0,
) -> None:
    """按 V12 层 5 外部输出契约严格校验 PredictionV12 的形状、闭合性与协方差正定性。"""
    pred = PredictionV12.from_legacy(pred)
    m_cond = len(req.query)
    m_cfg = len(req.query_q)

    for name, arr, exp_shape in (
        ("y_hat", pred.y_hat, (m_cond, 6)),
        ("g_hat", pred.g_hat, (m_cond, 6)),
        ("e_hat", pred.e_hat, (m_cond, 6)),
    ):
        if arr.shape != exp_shape:
            raise ValueError(f"PredictionV12.{name} 形状不匹配：期望 {exp_shape}，实际 {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"PredictionV12.{name} 含非法 NaN/Inf 数值")

    if pred.r_mean.shape not in ((m_cfg, 6), (m_cond, 6)):
        raise ValueError(f"PredictionV12.r_mean 形状须为 {(m_cfg, 6)} 或 {(m_cond, 6)}，实际 {pred.r_mean.shape}")
    if not np.isfinite(pred.r_mean).all():
        raise ValueError("PredictionV12.r_mean 含非法 NaN/Inf 数值")

    if not np.array_equal(pred.config_indices, np.asarray(req.indices, dtype=int)):
        raise ValueError("PredictionV12.config_indices 必须与输入 req.indices 严格一致")

    r_cond = pred.r_hat_cond
    closure_err = float(np.max(np.abs(pred.y_hat - (pred.g_hat + pred.e_hat + r_cond))))
    if closure_err > closure_tol:
        raise ValueError(
            f"PredictionV12 违背严格代数闭合 y_hat == g_hat + e_hat + r_hat_cond："
            f"最大偏差={closure_err:.3e} > 阈值={closure_tol:.3e}"
        )

    cov6 = pred.cov6_cond
    if cov6.shape != (m_cond, 6, 6) or not np.isfinite(cov6).all():
        raise ValueError(f"PredictionV12.pred_cov 形状或有限性非法：{cov6.shape}")

    asym = float(np.max(np.abs(cov6 - np.swapaxes(cov6, -1, -2))))
    scale_ref = max(1.0, float(np.max(np.abs(cov6))))
    if asym > 1e-8 * scale_ref:
        raise ValueError(f"PredictionV12.pred_cov 未满足对称性：最大不对称偏差={asym:.3e}")

    eigvals = np.linalg.eigvalsh(0.5 * (cov6 + np.swapaxes(cov6, -1, -2)))
    min_eig = float(np.min(eigvals))
    if min_eig <= min_eig_tol:
        raise ValueError(f"PredictionV12.pred_cov 未满足严格正定性：最小特征值={min_eig:.3e}")


__all__ = [
    "POS3D_VIEW_V12",
    "POSE6D_VIEW_V12",
    "ValidatedRequestV12",
    "validate_prediction_v12",
    "validate_request_v12",
]
