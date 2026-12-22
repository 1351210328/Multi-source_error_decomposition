"""V10 真实机械臂黑盒评测流水线（实验一：总误差与多预算；实验二：受控单源物理差分 6 指标）。

严格遵循 `V10/docs/01_实验设计与测评指标体系规划.md` 第三章：
1. 严格同分布 5 折随机构型簇划分（零跨空间外推、零未见负载外推、零同点泄漏）。
2. 完全与模型内部架构解耦（Model-Agnostic 黑盒接口）：
   - `Real3DAdapterV10` 直接由 `pred.y_hat` 投影获得 3D 总位置预测 `y_pos_mm`，并独立投影 `g_hat/e_hat/r_hat`。
   - 双口径汇总：同时输出 12 序列明细与 9 台独立物理机械臂等权宏平均。
3. 真机实验一：在 9 台真机（12 序列）上测试 b ∈ {8, 16, 32, 64, 128, 256, 512 / b_max}：
   - 6D 真机（IPA UR10 3 序列）：pos_rmse_mm, rot_rmse_deg, cov95_pose6d, marg6d_nll
   - 3D 真机（其余 8 台单靶球真机）：pos_rmse_mm, cov95_pos3d, marg3d_nll
4. 真机实验二：受控单源物理差分验证 6 指标（delta_{G/E/R}_{pos/rot}_rmse）：
   - 来源 G：保持实测位姿 T_obs 不动，施加精确非线性 SE(3) 零点与基座/工具外参重标定偏移（ΔE=0, ΔR=0）；
   - 来源 E（操作 A，首要铁证）：KR300 与 UNIMORE KR210 共 1,960 对严格同关节角（||Δq||=0）天然多负载实测差分（ΔG=0, ΔR=0）；
   - 来源 E（操作 B，6D 姿态补充）：IPA UR10 上基于非同构 18-DoF 非线性三维静力平衡方程的受控 6D 多负载差分；
   - 来源 R：在 6D 关节空间构造与模型不同构的紧支 Wendland C^2 非刚体探针，并在全构型集上向 54 维刚体+静力流形正交提纯（ΔG=0, ΔE=0）。
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
import sys
from typing import Callable

import numpy as np
from scipy.optimize import nnls
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

V10_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = V10_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
for _sub in ("geu_v5_2_1", "geu_v5_2", "geu_v5"):
    _p = str(PROJECT_ROOT / "docs" / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from geu_v5.physics import chain_frames, chart_exp, chart_log, gravity_torques  # noqa: E402
from src.ger_v6.data_v6 import UnifiedRequestV6  # noqa: E402
from src.ger_v6.r_field_v6 import tcp_jacobian_and_chart_map  # noqa: E402
from src.ger_v6.real_robots_v6 import (  # noqa: E402
    GRAVITY,
    RealRobotDatasetV6,
    _chain_fk_all,
    build_real_request,
    build_real_request_6d,
    load_alvin_ur10,
    load_internal_real,
    load_ipa_ur10_6d,
    load_kr300_real,
    load_romano_kuka_multiload,
    load_tsinghua_ur5,
)
from src.ger_v8.protocol_and_generator import (  # noqa: E402
    ElasticSpecV8,
    _build_ortho_axes,
    deform_v8,
)

from V10.src.io import build_physics_operators_v10, validate_request_v10  # noqa: E402
from V10.src.metrics.metrics_v10 import (  # noqa: E402
    PredictionV10,
    project_chart_to_pos_mm_v10,
    project_cov_to_pos_mm2_v10,
    score_delta_pos_rmse_mm,
    score_delta_rot_rmse_deg,
    score_real_3d_v10,
    score_real_6d_v10,
)

# V10 真机评测支持集预算梯度（小序列自动截断至折内最大可用点数 b_max）
REAL_BUDGETS_V10: tuple[int, ...] = (8, 16, 32, 64, 128, 256, 512)

# 12 个序列到 9 台独立物理机械臂 ID 的映射（用于 9 机等权宏平均）
SEQUENCE_TO_PHYSICAL_ROBOT_V10: dict[str, str] = {
    "Ext_IPA_UR10_6D_Series_C": "R1_IPA_UR10",
    "Ext_IPA_UR10_6D_Series_B": "R1_IPA_UR10",
    "Ext_IPA_UR10_6D_Series_D": "R1_IPA_UR10",
    "KR300_SW1": "R2_KUKA_KR300",
    "KR300_SW2": "R2_KUKA_KR300",
    "Ext_KUKA_Romano_3Load": "R3_UNIMORE_KR210",
    "Ext_UR5_Tsinghua": "R4_TSINGHUA_UR5",
    "Ext_UR10_TMAC": "R5_NIST_UR10",
    "UR5": "R6_INTERNAL_UR5",
    "R2700": "R7_INTERNAL_KR210_R2700",
    "R3100": "R8_INTERNAL_KR210_R3100",
    "R3330": "R9_INTERNAL_KR240_R3330",
}


@dataclass
class RealPrediction3DV10:
    """3D 单靶球真机统一黑盒预测输出（直接从 pred.y_hat 投影总位置，绝不绕过总输出头）。"""

    y_pos_mm: np.ndarray     # (M, 3) 直接从 pred.y_hat 投影的总 3D 位置误差预测
    g_pos_mm: np.ndarray     # (M, 3) 几何分量 3D 位置预测
    e_pos_mm: np.ndarray     # (M, 3) 静力弹性分量 3D 位置预测
    r_pos_mm: np.ndarray     # (M, 3) 残差分量 3D 位置预测
    pos_cov_mm2: np.ndarray  # (M, 3, 3) 单点 3D 位置预测协方差


class Real3DAdapterV10:
    """将任意黑盒 `UnifiedRequestV6 -> PredictionV10` 预测器适配为 3D 单靶球输出。"""

    def __init__(self, predictor: Callable[[UnifiedRequestV6], PredictionV10]):
        self.predictor = predictor

    def __call__(self, req: UnifiedRequestV6) -> RealPrediction3DV10:
        pred = PredictionV10.from_legacy(self.predictor(req))
        p00_qry = np.stack([r.tcp[:3, 3] for r in req.query], axis=0)
        return RealPrediction3DV10(
            y_pos_mm=project_chart_to_pos_mm_v10(pred.y_hat, p00_qry),
            g_pos_mm=project_chart_to_pos_mm_v10(pred.g_hat, p00_qry),
            e_pos_mm=project_chart_to_pos_mm_v10(pred.e_hat, p00_qry),
            r_pos_mm=project_chart_to_pos_mm_v10(pred.r_hat_cond, p00_qry),
            pos_cov_mm2=project_cov_to_pos_mm2_v10(pred.cov6_cond, p00_qry),
        )


def group_kfold_v10(groups: np.ndarray, k: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    """以唯一关节构型簇为单位执行 5 折同分布随机打乱划分（零同点泄漏、零跨空间外推）。"""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    rng.shuffle(ug)
    folds = np.array_split(ug, k)
    out = []
    for f in folds:
        q_mask = np.isin(groups, f)
        out.append((np.where(~q_mask)[0], np.where(q_mask)[0]))
    return out


def subsample_iid_v10(
    indices: np.ndarray,
    budget: int,
    seed: int = 0,
    strata: np.ndarray | None = None,
) -> np.ndarray:
    """在支持集折内按目标预算随机抽样（多负载数据集按负载层均衡抽样以严格保持同分布）。"""
    if len(indices) <= budget:
        return indices.copy()
    rng = np.random.default_rng(seed)
    if strata is None:
        return np.sort(rng.choice(indices, size=budget, replace=False))
    vals = np.unique(strata[indices])
    per = max(1, budget // len(vals))
    chosen, rem = [], []
    for v in vals:
        sub = indices[strata[indices] == v]
        k = min(per, len(sub))
        pick = rng.choice(sub, size=k, replace=False)
        chosen.append(pick)
        left = np.setdiff1d(sub, pick)
        if len(left) > 0:
            rem.append(left)
    out = np.concatenate(chosen)
    if len(out) < budget and rem:
        pool = np.concatenate(rem)
        extra = rng.choice(pool, size=min(budget - len(out), len(pool)), replace=False)
        out = np.concatenate((out, extra))
    return np.sort(out[:budget])


def load_all_real_robots_v10(real_data_root: Path) -> list[RealRobotDatasetV6]:
    """加载全部 9 台真实机械臂（12 个评测序列：3 套 6D IPA UR10 + 9 套 3D 序列）。"""
    real_root = Path(real_data_root)
    v8_real = real_root / "real"
    ext_open = v8_real / "registered" / "external_open"
    if not ext_open.exists():
        ext_open = v8_real / "external_open"
    xacro_kr210 = v8_real / "registered" / "v001" / "kuka_nominal" / "kr210_r2700_2_macro.xacro"

    datasets: list[RealRobotDatasetV6] = [
        load_ipa_ur10_6d(ext_open, series="Series_C"),
        load_ipa_ur10_6d(ext_open, series="Series_B"),
        load_ipa_ur10_6d(ext_open, series="Series_D"),
        load_kr300_real(v8_real, subworkspace=1),
        load_kr300_real(v8_real, subworkspace=2),
        load_romano_kuka_multiload(ext_open, xacro_kr210, subset="64pt_3load"),
        load_tsinghua_ur5(ext_open),
        load_alvin_ur10(ext_open),
        load_internal_real(real_root, "UR5"),
        load_internal_real(real_root, "R2700"),
        load_internal_real(real_root, "R3100"),
        load_internal_real(real_root, "R3330"),
    ]
    return datasets


def _avg_metric_dicts(items: list[dict[str, float]]) -> dict[str, float]:
    keys = list(items[0].keys())
    return {k: float(np.mean([it[k] for it in items])) for k in keys}


def _macro_by_physical_robot(per_sequence: dict[str, dict]) -> dict:
    """按 9 台独立物理机械臂等权宏平均汇总同口径指标。"""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for seq_name, val in per_sequence.items():
        robot_id = SEQUENCE_TO_PHYSICAL_ROBOT_V10.get(seq_name, seq_name)
        grouped[robot_id].append(val)

    per_robot: dict[str, dict] = {}
    for rid, items in sorted(grouped.items()):
        # 仅对各序列共同拥有的数值指标求平均
        common_keys = set(items[0].keys())
        for it in items[1:]:
            common_keys &= set(it.keys())
        per_robot[rid] = {
            k: float(np.mean([it[k] for it in items]))
            for k in sorted(common_keys)
            if isinstance(items[0][k], (int, float))
        }

    # 全 9 机共同指标（pos_rmse_mm）与 3D/6D 分口径宏平均
    macro_all: dict[str, float] = {}
    if per_robot:
        shared = set(next(iter(per_robot.values())).keys())
        for d in per_robot.values():
            shared &= set(d.keys())
        for k in sorted(shared):
            macro_all[k] = float(np.mean([d[k] for d in per_robot.values()]))
    return {"per_physical_robot": per_robot, "macro_9_robots": macro_all}


def _resolve_mandatory_payload_v10(ds: RealRobotDatasetV6) -> tuple[np.ndarray, np.ndarray]:
    """按 V10 强制输入规范解析真机负载信息（负载不允许缺失，空载工况显式返回 0.0 kg 与 [0, 0, 0] m）。"""
    n = len(ds.q_rad)
    pay_kg = np.zeros(n, dtype=np.float64) if ds.payload_kg is None else np.asarray(ds.payload_kg, dtype=np.float64)
    pay_com = np.zeros((n, 3), dtype=np.float64) if ds.payload_com_m is None else np.asarray(ds.payload_com_m, dtype=np.float64)
    return pay_kg, pay_com


def run_real_exp1_total_and_budgets_v10(
    predictor: Callable[[UnifiedRequestV6], PredictionV10],
    datasets: list[RealRobotDatasetV6],
    *,
    budgets: tuple[int, ...] = REAL_BUDGETS_V10,
    n_folds: int = 5,
    seed: int = 42,
    return_fold_details: bool = False,
) -> dict:
    """真机实验一：9 台真机（12 序列）同分布 5 折随机划分 × 多支持集预算（8..512 / b_max）。"""
    adapter_3d = Real3DAdapterV10(predictor)
    per_seq: dict[str, dict] = {}
    fold_details: dict[str, dict[str, list[dict[str, float]]]] = {}

    for ds in datasets:
        is_6d = ds.obs_rot_mats is not None
        folds = group_kfold_v10(ds.groups, k=n_folds, seed=seed)
        strata = ds.payload_kg if ds.payload_kg is not None else None
        pay_kg_all, pay_com_all = _resolve_mandatory_payload_v10(ds)
        seq_by_budget: dict[str, dict[str, float]] = {}
        seq_folds: dict[str, list[dict[str, float]]] = {}

        for b in budgets:
            fold_scores: list[dict[str, float]] = []
            eff_budgets: list[int] = []
            for fi, (sup_all, qry_idx) in enumerate(folds):
                sup_idx = subsample_iid_v10(sup_all, int(b), seed=seed + 101 * fi + int(b), strata=strata)
                eff_budgets.append(len(sup_idx))
                if is_6d:
                    req, y_qry_6d = build_real_request_6d(
                        ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                        payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                    )
                    pred = PredictionV10.from_legacy(predictor(req))
                    sc = score_real_6d_v10(
                        pred, ds.nominal_tcp_m[qry_idx], ds.obs_pos_m[qry_idx], ds.obs_rot_mats[qry_idx], y_qry_6d
                    )
                else:
                    req, y_qry_mm = build_real_request(
                        ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                        payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                    )
                    pred3 = adapter_3d(req)
                    sc = score_real_3d_v10(pred3.y_pos_mm, pred3.pos_cov_mm2, y_qry_mm)
                fold_scores.append(sc)
            avg_sc = _avg_metric_dicts(fold_scores)
            avg_sc["effective_budget_mean"] = float(np.mean(eff_budgets))
            seq_by_budget[str(b)] = avg_sc
            if return_fold_details:
                seq_folds[str(b)] = fold_scores

        per_seq[ds.name] = {
            "display_name": ds.display_name,
            "physical_robot": SEQUENCE_TO_PHYSICAL_ROBOT_V10.get(ds.name, ds.name),
            "mode": "6D" if is_6d else "3D",
            "n_samples": len(ds.q_rad),
            "by_budget": seq_by_budget,
        }
        if return_fold_details:
            fold_details[ds.name] = seq_folds

    # 双口径汇总：按预算计算 12 序列均值 + 9 台独立物理机械臂等权宏平均
    summary_by_budget: dict[str, dict] = {}
    for b in budgets:
        bk = str(b)
        seq_slice = {name: info["by_budget"][bk] for name, info in per_seq.items()}
        macro9 = _macro_by_physical_robot(seq_slice)
        s_6d = [info["by_budget"][bk] for info in per_seq.values() if info["mode"] == "6D"]
        s_3d = [info["by_budget"][bk] for info in per_seq.values() if info["mode"] == "3D"]
        summary_by_budget[bk] = {
            "mean_12_sequences_pos_rmse_mm": float(np.mean([v["pos_rmse_mm"] for v in seq_slice.values()])),
            "macro_9_robots": macro9["macro_9_robots"],
            "mean_6d_sequences": _avg_metric_dicts(s_6d) if s_6d else {},
            "mean_3d_sequences": _avg_metric_dicts(s_3d) if s_3d else {},
        }

    out = {
        "budgets": [int(b) for b in budgets],
        "per_sequence": per_seq,
        "summary_by_budget": summary_by_budget,
    }
    if return_fold_details:
        out["fold_details"] = fold_details
    return out


def _extract_robot_chain_arrays(ds: RealRobotDatasetV6) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """从 RealRobotDatasetV6.robot 提取公开名义链与连杆质量/质心参数。"""
    f = ds.robot.features
    pre = np.broadcast_to(np.eye(4, dtype=np.float64), (6, 4, 4)).copy()
    post = np.broadcast_to(np.eye(4, dtype=np.float64), (6, 4, 4)).copy()
    flange = np.eye(4, dtype=np.float64)
    pre[:, :3, :] = f[:72].reshape(6, 3, 4)
    post[:, :3, :] = f[72:144].reshape(6, 3, 4)
    axes = f[144:162].reshape(6, 3)
    flange[:3, :] = f[162:174].reshape(3, 4)
    weights = f[202:208].copy()
    centers = f[209:227].reshape(6, 3).copy()
    rating = float(f[228])
    return pre, post, axes, flange, weights, centers, rating


def _build_ge_manifold_on_unique_q(
    ds: RealRobotDatasetV6,
    u_q: np.ndarray,
) -> np.ndarray:
    """在唯一构型集 u_q 上构建刚体几何（48 维）+ 自重/额定负载静力矩（12 维）切空间基底。

    严格在唯一关节构型集上构造并按列单位化，确保正交提纯后的 R 探针在多负载真机上
    严格只依赖构型 q（ΔR(q, w1) == ΔR(q, w2)），同时对任意负载下的 G 与 E 基底正交。
    """
    pre, post, axes, flange, weights, centers, rating = _extract_robot_chain_arrays(ds)
    m = len(u_q)
    chain_dict = {"before": pre, "after": post, "axes": axes, "flange": flange}
    _, j_tcp, m_map = tcp_jacobian_and_chart_map(chain_dict, u_q)
    b_q = np.einsum("nij,njk->nik", m_map, j_tcp)  # (M, 6, 6) [mm, rad]

    # 对平移（mm）与旋转（mrad）赋予同量级度量权重以保证 SVD 秩判定良态
    metric_w = np.array([1.0, 1.0, 1.0, 1000.0, 1000.0, 1000.0], dtype=np.float64)[None, :]

    cols: list[np.ndarray] = []
    eye6 = np.broadcast_to(np.eye(6, dtype=np.float64), (m, 6, 6))
    for k in range(6):
        cols.append((eye6[:, :, k] * metric_w).reshape(-1))
    for k in range(6):
        cols.append((b_q[:, :, k] * metric_w).reshape(-1))

    t_nom0 = _chain_fk_all(u_q, pre, axes, post, flange)
    inv_t0 = np.linalg.inv(t_nom0)
    eps = 1e-5
    for k in range(6):
        dxi = np.zeros(6, dtype=np.float64)
        dxi[k] = eps
        t1 = t_nom0 @ chart_exp(dxi)
        cols.append(((chart_log(t1 @ inv_t0) / eps) * metric_w).reshape(-1))
    for j in range(6):
        ortho = np.eye(3, dtype=np.float64)[:, np.argmax(np.abs(axes[j])) != np.arange(3)]
        for a in range(3):
            pre_p = pre.copy()
            pre_p[j, a, 3] += eps * 1e-3
            t1 = _chain_fk_all(u_q, pre_p, axes, post, flange)
            cols.append(((chart_log(t1 @ inv_t0) / eps) * metric_w).reshape(-1))
        for a in range(2):
            pre_p = pre.copy()
            dxi = np.r_[np.zeros(3), ortho[:, a] * eps]
            pre_p[j] = pre_p[j] @ chart_exp(dxi)
            t1 = _chain_fk_all(u_q, pre_p, axes, post, flange)
            cols.append(((chart_log(t1 @ inv_t0) / eps) * metric_w).reshape(-1))

    # 同时纳入零负载自重静力矩与典型偏心额定负载静力矩基底（共 12 维），覆盖任意线性负载组合
    bodies, directions, origins = chain_frames(u_q, pre, axes, post)
    tip = bodies[:, -1] @ flange
    com_ref = (
        np.mean(ds.payload_com_m, axis=0)
        if ds.payload_com_m is not None
        else np.array([0.0, 0.0, 0.15], dtype=np.float64)
    )
    for m_val, c_val in (
        (np.zeros(m, dtype=np.float64), np.zeros((m, 3), dtype=np.float64)),
        (np.full(m, max(rating, 1.0), dtype=np.float64), np.broadcast_to(com_ref, (m, 3))),
    ):
        tau_g = gravity_torques(bodies, directions, origins, weights, centers, tip, m_val, c_val, GRAVITY)
        for j in range(6):
            scale_j = max(float(np.std(tau_g[:, j])), float(np.mean(np.abs(tau_g[:, j]))), 1.0)
            cols.append(((b_q[:, :, j] * (tau_g[:, j:j + 1] / scale_j)) * metric_w).reshape(-1))

    mat = np.column_stack(cols)
    col_norms = np.linalg.norm(mat, axis=0, keepdims=True)
    valid = col_norms[0] > 1e-12
    return mat[:, valid] / col_norms[:, valid]


def eval_real_delta_G_v10(
    predictor: Callable[[UnifiedRequestV6], PredictionV10],
    ds: RealRobotDatasetV6,
    *,
    budget: int = 256,
    n_folds: int = 5,
    seed: int = 1001,
) -> dict[str, float | None]:
    """真机实验二（来源 G）：保持实测读数 T_obs 不动，精确 SE(3) 零点与外参重标定差分（ΔE≡0, ΔR≡0）。"""
    rng = np.random.default_rng(seed)
    pre, post, axes, flange, _, _, _ = _extract_robot_chain_arrays(ds)
    is_6d = ds.obs_rot_mats is not None
    adapter_3d = Real3DAdapterV10(predictor)

    # 施加物理真实的已知控制器零点重标定偏移与基座/工具刚体配准偏移
    dq0 = rng.uniform(0.06, 0.14, size=6) * rng.choice([-1.0, 1.0], size=6) * (np.pi / 180.0)
    xi_base = np.r_[rng.normal(0.0, 1.0, size=3), rng.normal(0.0, 0.0012, size=3)]
    xi_tool = np.r_[rng.normal(0.0, 1.0, size=3), rng.normal(0.0, 0.0005, size=3)]
    t_base = chart_exp(xi_base)
    t_tool = chart_exp(xi_tool)

    fk0 = _chain_fk_all(ds.q_rad, pre, axes, post, flange)
    fk1 = np.einsum("ij,njk,kl->nil", t_base, _chain_fk_all(ds.q_rad + dq0[None, :], pre, axes, post, flange), t_tool)
    rel_se3 = fk1 @ np.linalg.inv(fk0)
    nom_shifted = rel_se3 @ ds.nominal_tcp_m
    ds_shifted = replace(ds, nominal_tcp_m=nom_shifted)

    folds = group_kfold_v10(ds.groups, k=n_folds, seed=42)
    strata = ds.payload_kg if ds.payload_kg is not None else None
    pay_kg_all, pay_com_all = _resolve_mandatory_payload_v10(ds)
    pos_diffs_hat, pos_diffs_true = [], []
    rot_diffs_hat, rot_diffs_true = [], []

    for fi, (sup_all, qry_idx) in enumerate(folds):
        sup_idx = subsample_iid_v10(sup_all, budget, seed=42 + 101 * fi + budget, strata=strata)
        if is_6d:
            req0, y0_6d = build_real_request_6d(
                ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
            )
            req1, y1_6d = build_real_request_6d(
                ds_shifted, sup_idx, qry_idx, include_chain=True, include_load=True,
                payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
            )
            p0 = PredictionV10.from_legacy(predictor(req0))
            p1 = PredictionV10.from_legacy(predictor(req1))
            g0_pos = project_chart_to_pos_mm_v10(p0.g_hat, ds.nominal_tcp_m[qry_idx, :3, 3])
            g1_pos = project_chart_to_pos_mm_v10(p1.g_hat, nom_shifted[qry_idx, :3, 3])
            pos_diffs_hat.append(g1_pos - g0_pos)
            pos_diffs_true.append(1000.0 * (ds.nominal_tcp_m[qry_idx, :3, 3] - nom_shifted[qry_idx, :3, 3]))
            rot_diffs_hat.append(p1.g_hat[:, 3:] - p0.g_hat[:, 3:])
            rot_diffs_true.append(y1_6d[:, 3:] - y0_6d[:, 3:])
        else:
            req0, _ = build_real_request(
                ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
            )
            req1, _ = build_real_request(
                ds_shifted, sup_idx, qry_idx, include_chain=True, include_load=True,
                payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
            )
            p0 = adapter_3d(req0)
            p1 = adapter_3d(req1)
            pos_diffs_hat.append(p1.g_pos_mm - p0.g_pos_mm)
            pos_diffs_true.append(1000.0 * (ds.nominal_tcp_m[qry_idx, :3, 3] - nom_shifted[qry_idx, :3, 3]))

    d_pos_rmse = score_delta_pos_rmse_mm(np.concatenate(pos_diffs_hat, axis=0), np.concatenate(pos_diffs_true, axis=0))
    d_rot_rmse = (
        score_delta_rot_rmse_deg(np.concatenate(rot_diffs_hat, axis=0), np.concatenate(rot_diffs_true, axis=0))
        if is_6d else None
    )
    return {
        "delta_G_pos_rmse_mm": d_pos_rmse,
        "delta_G_rot_rmse_deg": d_rot_rmse,
    }


def eval_real_delta_E_natural_v10(
    predictor: Callable[[UnifiedRequestV6], PredictionV10],
    ds: RealRobotDatasetV6,
    *,
    budget: int = 256,
    n_folds: int = 5,
    q_match_tol_rad: float = 1e-3,
) -> dict[str, float | int | None]:
    """真机实验二（来源 E 操作 A）：多负载真机严格同关节角（||Δq||=0）天然实测差分（ΔG≡0, ΔR≡0）。

    完全对齐 `KR300 SW1 (569) + KR300 SW2 (623) + UNIMORE KR210 (384×2=768) = 1,960` 对天然实测配对口径。
    """
    if ds.payload_kg is None or len(np.unique(np.round(ds.payload_kg, 2))) < 2:
        raise ValueError(f"数据集 {ds.name} 不含多档真实负载，无法执行天然同构型变载差分")

    adapter_3d = Real3DAdapterV10(predictor)
    loads_sorted = sorted(np.unique(np.round(ds.payload_kg, 2)).tolist())

    # 1) 构造精确同构型配对表 pairs: (N_pairs, 2) -> [idx_low_load, idx_high_load]
    pair_blocks: list[np.ndarray] = []
    if ds.name == "Ext_KUKA_Romano_3Load" and len(ds.q_rad) == 1152:
        # UNIMORE KR210 64pt x 6 逼近方向 x 3 档负载按块对齐：0..383 (39kg), 384..767 (79kg), 768..1151 (105kg)
        base_idx = np.arange(384, dtype=int)
        pair_blocks.append(np.column_stack((base_idx, base_idx + 384)))  # 79 - 39 kg (384 对)
        pair_blocks.append(np.column_stack((base_idx, base_idx + 768)))  # 105 - 39 kg (384 对)
    else:
        # KR300 等多负载序列：采用 cKDTree 匹配最低载与最高载间的同构型实测点对（容差 1e-3 rad）
        m_lo, m_hi = loads_sorted[0], loads_sorted[-1]
        idx_lo = np.where(np.isclose(np.round(ds.payload_kg, 2), m_lo))[0]
        idx_hi = np.where(np.isclose(np.round(ds.payload_kg, 2), m_hi))[0]
        tree = cKDTree(ds.q_rad[idx_hi])
        dists, nn = tree.query(ds.q_rad[idx_lo], k=1)
        matched = dists < q_match_tol_rad
        if np.any(matched):
            pair_blocks.append(np.column_stack((idx_lo[matched], idx_hi[nn[matched]])))

    if not pair_blocks:
        raise RuntimeError(f"数据集 {ds.name} 未匹配到任何同构型变载实测点对")
    pairs = np.vstack(pair_blocks)

    folds = group_kfold_v10(ds.groups, k=n_folds, seed=42)
    de_hat_list, de_true_list = [], []

    for fi, (sup_all, qry_idx) in enumerate(folds):
        qry_set = set(qry_idx.tolist())
        fold_pairs = np.array(
            [p for p in pairs if int(p[0]) in qry_set and int(p[1]) in qry_set],
            dtype=int,
        )
        if len(fold_pairs) == 0:
            continue
        sup_idx = subsample_iid_v10(sup_all, budget, seed=42 + 101 * fi + budget, strata=ds.payload_kg)
        qry_both = np.concatenate((fold_pairs[:, 0], fold_pairs[:, 1]))
        req, _ = build_real_request(ds, sup_idx, qry_both, include_chain=True, include_load=True)
        pred3 = adapter_3d(req)
        mp = len(fold_pairs)
        de_hat_list.append(pred3.e_pos_mm[mp:] - pred3.e_pos_mm[:mp])
        de_true_list.append(1000.0 * (ds.obs_pos_m[fold_pairs[:, 1]] - ds.obs_pos_m[fold_pairs[:, 0]]))

    if not de_true_list:
        raise RuntimeError(f"数据集 {ds.name} 5 折测试集中未匹配到任何同构型变载点对")

    de_hat = np.vstack(de_hat_list)
    de_true = np.vstack(de_true_list)
    return {
        "n_pairs": int(len(de_true)),
        "true_delta_E_rms_mm": float(np.sqrt(np.mean(np.sum(de_true ** 2, axis=-1)))),
        "delta_E_pos_rmse_mm": score_delta_pos_rmse_mm(de_hat, de_true),
        "delta_E_rot_rmse_deg": None,
    }


def eval_real_delta_E_6d_controlled_v10(
    predictor: Callable[[UnifiedRequestV6], PredictionV10],
    ds: RealRobotDatasetV6,
    *,
    budget: int = 256,
    n_folds: int = 5,
    seed: int = 2002,
) -> dict[str, float]:
    """真机实验二（来源 E 操作 B）：6D 空载真机（IPA UR10）上基于非同构 18-DoF 非线性静力平衡的受控 6D 变载差分。"""
    if ds.obs_rot_mats is None:
        raise ValueError(f"数据集 {ds.name} 不含 6D 姿态实测，不适用 6D 受控静力差分")

    rng = np.random.default_rng(seed)
    pre, post, axes, flange, weights, centers, rating = _extract_robot_chain_arrays(ds)
    n = len(ds.q_rad)
    ortho_axes = _build_ortho_axes(axes)
    chain_dict = {"before": pre, "after": post, "axes": axes, "flange": flange}

    # 为每个样本随机挂配 3 档虚拟负载（0% / 40% / 80% 额定负载），支持集与待预测集严格同分布
    # deform_v8 固定按 8 槽位批量求解，前 3 槽位填入目标三档负载、后 5 槽位补零占位
    load_levels = np.array([0.0, 0.4, 0.8], dtype=np.float64) * rating
    load_idx_all = rng.integers(0, len(load_levels), size=n)
    payload_kg = load_levels[load_idx_all]
    com_levels = np.array([[0.0, 0.0, 0.08], [0.05, 0.0, 0.09], [0.02, 0.05, 0.10]], dtype=np.float64)
    payload_com = com_levels[load_idx_all]

    masses_8 = np.zeros(8, dtype=np.float64)
    masses_8[:3] = load_levels
    coms_8 = np.zeros((8, 3), dtype=np.float64)
    coms_8[:3] = com_levels

    # 构建与下游模型线性静力基底非同构的 18-DoF 非线性 VJM（主轴扭转 + 12 维离轴轴承倾覆 + 平滑空程）
    k_lo, k_hi = ds.literature_stiffness_range_nm_rad
    k_base = np.exp(rng.uniform(np.log(k_lo * 1.2), np.log(k_hi * 0.8), size=6))
    k_base[3:] *= 0.45
    off_comp = (0.12 / np.maximum(k_base[:, None], 1.0)) * rng.uniform(0.8, 1.2, size=(6, 2))
    lm_rad = np.array([3.5e-5, 3.5e-5, 3.5e-5, 4.5e-5, 4.5e-5, 4.5e-5], dtype=np.float64)
    tau0 = np.array([1.5, 2.5, 1.5, 0.4, 0.4, 0.3], dtype=np.float64)

    espec = ElasticSpecV8(
        stiffness_nm_rad=k_base,
        offaxis_compliance_rad_nm=off_comp,
        ortho_axes_local=ortho_axes,
        lost_motion_rad=lm_rad,
        preload_torque_nm=tau0,
        rated_torque_bound_nm=np.maximum(tau0 / 0.03, 1.0),
        payload_masses_kg=masses_8,
        payload_com_m=coms_8,
    )
    t_def_8, _, _, _ = deform_v8(ds.q_rad, chain_dict, pre, weights, centers, espec, base=None)  # (N, 8, 4, 4)
    t_def = t_def_8[:, :3]  # 仅取前 3 档有效负载 (N, 3, 4, 4)
    t_zero_load = t_def[:, 0]  # 0% 外载状态
    # 相对 0% 负载的精确 6D 静力外载增量 Delta_E(q, w_l) = T_def(q, w_l) @ T_def(q, 0)^{-1}
    inv_t0 = np.linalg.inv(t_zero_load)
    dT_by_load = np.einsum("nlij,njk->nlik", t_def, inv_t0)  # (N, 3, 4, 4)
    dT_assigned = dT_by_load[np.arange(n), load_idx_all]     # (N, 4, 4)

    # 将受控外载 6D 变形叠加到真机实测位姿底色上
    obs_pos_inj = ds.obs_pos_m + (dT_assigned[:, :3, 3] + np.einsum("nij,nj->ni", dT_assigned[:, :3, :3] - np.eye(3)[None], ds.obs_pos_m))
    obs_rot_inj = np.einsum("nij,njk->nik", dT_assigned[:, :3, :3], ds.obs_rot_mats)
    # 精确查询真值：80% 负载相对于 0% 负载的纯外载弹性增量
    dT_80_0 = dT_by_load[:, 2]
    dE_true_pos_mm = 1000.0 * (
        dT_80_0[:, :3, 3] + np.einsum("nij,nj->ni", dT_80_0[:, :3, :3] - np.eye(3)[None], ds.nominal_tcp_m[:, :3, 3])
    )
    dE_true_rot_rad = Rotation.from_matrix(dT_80_0[:, :3, :3]).as_rotvec()

    folds = group_kfold_v10(ds.groups, k=n_folds, seed=42)
    pos_hat_all, pos_true_all = [], []
    rot_hat_all, rot_true_all = [], []

    for fi, (sup_all, qry_idx) in enumerate(folds):
        sup_idx = subsample_iid_v10(sup_all, budget, seed=42 + 101 * fi + budget, strata=payload_kg)
        # 在同一支持集上分别查询 0% 负载与 80% 负载下的弹性输出头增量
        m_q0 = payload_kg.copy()
        c_q0 = payload_com.copy()
        m_q0[qry_idx] = load_levels[0]
        c_q0[qry_idx] = com_levels[0]

        m_q8 = payload_kg.copy()
        c_q8 = payload_com.copy()
        m_q8[qry_idx] = load_levels[2]
        c_q8[qry_idx] = com_levels[2]

        req0, _ = build_real_request_6d(
            ds, sup_idx, qry_idx, include_chain=True, include_load=True,
            obs_pos_override_m=obs_pos_inj, obs_rot_override_mats=obs_rot_inj,
            payload_override_kg=m_q0, payload_com_override_m=c_q0,
        )
        req8, _ = build_real_request_6d(
            ds, sup_idx, qry_idx, include_chain=True, include_load=True,
            obs_pos_override_m=obs_pos_inj, obs_rot_override_mats=obs_rot_inj,
            payload_override_kg=m_q8, payload_com_override_m=c_q8,
        )
        p0 = PredictionV10.from_legacy(predictor(req0))
        p8 = PredictionV10.from_legacy(predictor(req8))

        e0_pos = project_chart_to_pos_mm_v10(p0.e_hat, ds.nominal_tcp_m[qry_idx, :3, 3])
        e8_pos = project_chart_to_pos_mm_v10(p8.e_hat, ds.nominal_tcp_m[qry_idx, :3, 3])
        pos_hat_all.append(e8_pos - e0_pos)
        pos_true_all.append(dE_true_pos_mm[qry_idx])
        rot_hat_all.append(p8.e_hat[:, 3:] - p0.e_hat[:, 3:])
        rot_true_all.append(dE_true_rot_rad[qry_idx])

    return {
        "delta_E_pos_rmse_mm": score_delta_pos_rmse_mm(np.concatenate(pos_hat_all, axis=0), np.concatenate(pos_true_all, axis=0)),
        "delta_E_rot_rmse_deg": score_delta_rot_rmse_deg(np.concatenate(rot_hat_all, axis=0), np.concatenate(rot_true_all, axis=0)),
    }


def _construct_orthogonal_joint_probe_v10(
    ds: RealRobotDatasetV6,
    *,
    target_pos_rms_mm: float = 0.65,
    seed: int = 3003,
) -> np.ndarray:
    """在唯一 6D 关节构型空间构造紧支 Wendland C^2 非刚体探针并向 60 维 G+E 流形正交提纯。

    探针核函数为 Wendland C^2（与模型 Matérn/ARD 核不同构且无硬编码谐波频率）；
    先在唯一构型集 u_q 上完成构造与正交提纯，再映射回全部观测行，从而严格保证：
    1) 在多负载真机上 ΔR(q, w1) == ΔR(q, w2)（严格与负载无关）；
    2) 与刚体几何及自重/外载静力流形严格正交（ΔG≡0, ΔE≡0）。
    """
    rng = np.random.default_rng(seed)
    pre, post, axes, flange, _, _, _ = _extract_robot_chain_arrays(ds)
    # 聚类唯一关节构型（1e-5 rad 精度去重，确保同构型不同负载共享完全一致的探针值）
    q_quant = np.round(ds.q_rad / 1e-5).astype(np.int64)
    _, first_idx, inv_u = np.unique(q_quant, axis=0, return_index=True, return_inverse=True)
    u_q = ds.q_rad[first_idx]
    m = len(u_q)

    chain_dict = {"before": pre, "after": post, "axes": axes, "flange": flange}
    _, j_tcp, m_map = tcp_jacobian_and_chart_map(chain_dict, u_q)

    q_min = u_q.min(axis=0)
    q_span = np.maximum(u_q.max(axis=0) - q_min, 1e-3)
    u_norm = (u_q - q_min[None, :]) / q_span[None, :]

    # 在 6D 关节空间放置随机紧支 Wendland C^2 径向基函数：phi(r) = (1 - r)_+^4 * (4r + 1)
    n_centers = min(48, max(12, m // 2))
    centers_u = u_norm[rng.choice(m, size=n_centers, replace=False)]
    radius = 0.85
    dists = np.linalg.norm(u_norm[:, None, :] - centers_u[None, :, :], axis=-1) / radius
    r_clamped = np.minimum(dists, 1.0)
    phi = ((1.0 - r_clamped) ** 4) * (4.0 * r_clamped + 1.0)
    weights_q = rng.normal(0.0, 1.0, size=(n_centers, 6))
    dq_probe = phi @ weights_q  # (M, 6)

    xi_raw_u = np.einsum("nij,nj->ni", m_map, np.einsum("nij,nj->ni", j_tcp, dq_probe))  # (M, 6)

    # 在同量纲 [mm, mrad] 度量下向 60 维刚体几何 + 静力重力矩流形执行两步重正交 SVD 提纯
    # 阈值 1e-6 位于真实可辨识流形（>=1e-2）与有限差分截断噪声（<=1e-7）之间的 6 个数量级断崖正中
    metric_w = np.array([1.0, 1.0, 1.0, 1000.0, 1000.0, 1000.0], dtype=np.float64)[None, :]
    basis = _build_ge_manifold_on_unique_q(ds, u_q)  # (M*6, D)
    U, s_vals, _ = np.linalg.svd(basis, full_matrices=False)
    keep = s_vals > (1e-6 * s_vals[0])
    U_orth = U[:, keep]

    v_w = (xi_raw_u * metric_w).reshape(-1)
    v_w_orth = v_w - U_orth @ (U_orth.T @ v_w)
    v_w_orth = v_w_orth - U_orth @ (U_orth.T @ v_w_orth)
    xi_orth_u = v_w_orth.reshape(m, 6) / metric_w

    # 映射回全部观测行，并按目标 TCP 位置 RMS 幅度缩放
    xi_orth = xi_orth_u[inv_u]
    pos_probe_mm = project_chart_to_pos_mm_v10(xi_orth, ds.nominal_tcp_m[:, :3, 3])
    cur_rms = float(np.sqrt(np.mean(np.sum(pos_probe_mm ** 2, axis=-1))))
    if cur_rms < 1e-8:
        raise RuntimeError(f"数据集 {ds.name} 构型自由度不足，正交非刚体探针退化为零")
    xi_orth *= (target_pos_rms_mm / cur_rms)
    return xi_orth


def eval_real_delta_R_v10(
    predictor: Callable[[UnifiedRequestV6], PredictionV10],
    ds: RealRobotDatasetV6,
    *,
    budget: int = 256,
    n_folds: int = 5,
    seed: int = 3003,
) -> dict[str, float | None]:
    """真机实验二（来源 R）：6D 关节空间正交非刚体残差探针差分（ΔG≡0, ΔE≡0）。"""
    is_6d = ds.obs_rot_mats is not None
    adapter_3d = Real3DAdapterV10(predictor)
    xi_probe = _construct_orthogonal_joint_probe_v10(ds, target_pos_rms_mm=0.65, seed=seed)

    # 将正交非刚体探针经精确 SE(3) 左乘叠加到真机实测位姿底色
    dT_probe = chart_exp(xi_probe)
    obs_pos_inj = ds.obs_pos_m + (
        dT_probe[:, :3, 3] + np.einsum("nij,nj->ni", dT_probe[:, :3, :3] - np.eye(3)[None], ds.obs_pos_m)
    )
    obs_rot_inj = np.einsum("nij,njk->nik", dT_probe[:, :3, :3], ds.obs_rot_mats) if is_6d else None
    dR_true_pos_mm = 1000.0 * (obs_pos_inj - ds.obs_pos_m)
    dR_true_rot_rad = xi_probe[:, 3:]

    folds = group_kfold_v10(ds.groups, k=n_folds, seed=42)
    strata = ds.payload_kg if ds.payload_kg is not None else None
    pay_kg_all, pay_com_all = _resolve_mandatory_payload_v10(ds)
    pos_hat_all, pos_true_all = [], []
    rot_hat_all, rot_true_all = [], []

    for fi, (sup_all, qry_idx) in enumerate(folds):
        sup_idx = subsample_iid_v10(sup_all, budget, seed=42 + 101 * fi + budget, strata=strata)
        if is_6d:
            req0, _ = build_real_request_6d(
                ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
            )
            req1, _ = build_real_request_6d(
                ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                obs_pos_override_m=obs_pos_inj, obs_rot_override_mats=obs_rot_inj,
                payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
            )
            p0 = PredictionV10.from_legacy(predictor(req0))
            p1 = PredictionV10.from_legacy(predictor(req1))
            r0_pos = project_chart_to_pos_mm_v10(p0.r_hat_cond, ds.nominal_tcp_m[qry_idx, :3, 3])
            r1_pos = project_chart_to_pos_mm_v10(p1.r_hat_cond, ds.nominal_tcp_m[qry_idx, :3, 3])
            pos_hat_all.append(r1_pos - r0_pos)
            pos_true_all.append(dR_true_pos_mm[qry_idx])
            rot_hat_all.append(p1.r_hat_cond[:, 3:] - p0.r_hat_cond[:, 3:])
            rot_true_all.append(dR_true_rot_rad[qry_idx])
        else:
            req0, _ = build_real_request(
                ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
            )
            req1, _ = build_real_request(
                ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                obs_pos_override_m=obs_pos_inj,
                payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
            )
            p0 = adapter_3d(req0)
            p1 = adapter_3d(req1)
            pos_hat_all.append(p1.r_pos_mm - p0.r_pos_mm)
            pos_true_all.append(dR_true_pos_mm[qry_idx])

    return {
        "delta_R_pos_rmse_mm": score_delta_pos_rmse_mm(np.concatenate(pos_hat_all, axis=0), np.concatenate(pos_true_all, axis=0)),
        "delta_R_rot_rmse_deg": (
            score_delta_rot_rmse_deg(np.concatenate(rot_hat_all, axis=0), np.concatenate(rot_true_all, axis=0))
            if is_6d else None
        ),
    }


def _rms3_mm(arr: np.ndarray) -> float:
    """计算 3D 位置向量序列 (N, 3) 的欧氏均方根幅值（mm）。"""
    return float(np.sqrt(np.mean(np.sum(np.asarray(arr, dtype=np.float64) ** 2, axis=-1))))


def _fit_objective_ge_ref_pos_mm_v10(
    req: UnifiedRequestV6,
    p00_qry_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """构建完全与待测模型无关的外部统一物理参考基线（刚体 SVD-OLS + 非负 18-DoF 线性弹性交替拟合）。

    返回：
    - `ge_ref_pos_mm`：形状 `(M, 3)`，查询点上的纯物理刚体+弹性 3D 位置补偿预测（mm）；
    - `Q_ge`：形状 `(3*M, r)`，查询点 3D 位置空间刚体+弹性流形的标准正交基，用于提取防作弊客观正交非刚体余量。
    """
    vreq = validate_request_v10(req)
    ops = build_physics_operators_v10(vreq, include_offaxis_18=True)
    y_w = ops.y_obs_stacked * ops.D_metric_stacked
    xg_w = ops.X_G_stacked * ops.D_metric_stacked[:, None]
    xe_w = ops.X_E_stacked * ops.D_metric_stacked[:, None]

    u, s, vt = np.linalg.svd(xg_w, full_matrices=False)
    s0 = max(float(s[0]), 1e-12) if len(s) > 0 else 1.0
    keep = s > (1e-3 * s0)
    u_k, s_k, vt_k = u[:, keep], s[keep], vt[keep, :]
    theta_e = np.zeros((xe_w.shape[1],), dtype=np.float64)
    reg_eye = 1e-2 * np.sqrt(float(len(y_w))) * np.eye(xe_w.shape[1], dtype=np.float64)
    zeros_e = np.zeros((xe_w.shape[1],), dtype=np.float64)
    for _ in range(3):
        res_e = y_w - xe_w @ theta_e
        theta_g = vt_k.T @ ((u_k.T @ res_e) / s_k) if len(s_k) > 0 else np.zeros((xg_w.shape[1],), dtype=np.float64)
        res_g = y_w - xg_w @ theta_g
        xe_aug = np.vstack((xe_w, reg_eye))
        y_aug = np.concatenate((res_g, zeros_e))
        theta_e, _ = nnls(xe_aug, y_aug)
    res_e = y_w - xe_w @ theta_e
    theta_g = vt_k.T @ ((u_k.T @ res_e) / s_k) if len(s_k) > 0 else np.zeros((xg_w.shape[1],), dtype=np.float64)

    ge_qry_6d = np.einsum("qab,b->qa", ops.Phi_G_qry, theta_g) + np.einsum("qab,b->qa", ops.Phi_E_qry, theta_e)
    ge_ref_pos_mm = project_chart_to_pos_mm_v10(ge_qry_6d, p00_qry_m)

    m = len(p00_qry_m)
    phi_g_pos = np.stack(
        [project_chart_to_pos_mm_v10(ops.Phi_G_qry[:, :, k], p00_qry_m) for k in range(ops.Phi_G_qry.shape[2])],
        axis=-1,
    )
    phi_e_pos = np.stack(
        [project_chart_to_pos_mm_v10(ops.Phi_E_qry[:, :, k], p00_qry_m) for k in range(ops.Phi_E_qry.shape[2])],
        axis=-1,
    )
    b_ge = np.concatenate((phi_g_pos.reshape(m * 3, -1), phi_e_pos.reshape(m * 3, -1)), axis=1)
    u_q, s_q, _ = np.linalg.svd(b_ge, full_matrices=False)
    s_q0 = max(float(s_q[0]), 1e-12) if len(s_q) > 0 else 1.0
    q_ge = u_q[:, s_q > (1e-3 * s_q0)]
    return ge_ref_pos_mm, q_ge


def eval_real_natural_R_v10(
    predictor: Callable[[UnifiedRequestV6], PredictionV10],
    datasets: list[RealRobotDatasetV6],
    *,
    budget: int = 512,
    n_folds: int = 5,
    leak_budget: int = 256,
    seed: int = 42,
    q_match_tol_rad: float = 1e-3,
) -> dict:
    """真机实验二（来源 R 操作 A）：零人工探针纯真机天然非刚体残差实测验证（与来源 E 操作 A 完全对称）。

    在全部 9 台真机（12 序列）与实验一同分布 5 折划分下，输出四项防作弊天然实测指标：
    1. 相对外部统一纯物理参考基线 `RefGE` 的完整模型净降幅（`r_net_gain_over_ref_ge_mm`）；
    2. 外部统一 `G+E` 正交补子空间上的客观非刚体解释方差（`obj_orth_r2`）与相关度（`obj_orth_corr`）；
    3. 多负载真机（1,960 对同关节角变载实测点对）上 `R` 输出头的负载零泄漏（`r_load_leak_rms_mm`）；
    4. 多逼近重复构型真机（如 `UNIMORE KR210`）上剥离不可约随机噪声底后的确定性可重复信号误差。
    """
    adapter_3d = Real3DAdapterV10(predictor)
    per_seq: dict[str, dict] = {}
    multiload_leak: dict[str, dict] = {}
    repeat_struct: dict[str, dict] = {}

    for ds in datasets:
        is_6d = ds.obs_rot_mats is not None
        folds = group_kfold_v10(ds.groups, k=n_folds, seed=seed)
        strata = ds.payload_kg if ds.payload_kg is not None else None
        pay_kg, pay_com = _resolve_mandatory_payload_v10(ds)

        err_raw_all, err_ge_all, err_ger_all = [], [], []
        err_ref_ge_all, r_orth_hat_all, e_orth_ref_all = [], [], []
        q_idx_all, obs_pos_err_all, ge_hat_all, ger_hat_all = [], [], [], []

        for fi, (sup_all, qry_idx) in enumerate(folds):
            sup_idx = subsample_iid_v10(sup_all, int(budget), seed=seed + 101 * fi + int(budget), strata=strata)
            p_nom_qry = ds.nominal_tcp_m[qry_idx, :3, 3]
            y_true_pos_mm = 1000.0 * (ds.obs_pos_m[qry_idx] - p_nom_qry)

            if is_6d:
                req, _ = build_real_request_6d(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    payload_override_kg=pay_kg, payload_com_override_m=pay_com,
                )
                pred = PredictionV10.from_legacy(predictor(req))
                t_full = chart_exp(pred.y_hat) @ ds.nominal_tcp_m[qry_idx]
                t_ge = chart_exp(pred.g_hat + pred.e_hat) @ ds.nominal_tcp_m[qry_idx]
                err_ger = 1000.0 * (ds.obs_pos_m[qry_idx] - t_full[:, :3, 3])
                err_ge = 1000.0 * (ds.obs_pos_m[qry_idx] - t_ge[:, :3, 3])
                r_pos_mm = project_chart_to_pos_mm_v10(pred.r_hat_cond, p_nom_qry)
                ger_pos_mm = 1000.0 * (t_full[:, :3, 3] - p_nom_qry)
                ge_pos_mm = 1000.0 * (t_ge[:, :3, 3] - p_nom_qry)
            else:
                req, y_qry_mm = build_real_request(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    payload_override_kg=pay_kg, payload_com_override_m=pay_com,
                )
                pred3 = adapter_3d(req)
                y_true_pos_mm = y_qry_mm
                ger_pos_mm = pred3.y_pos_mm
                ge_pos_mm = pred3.g_pos_mm + pred3.e_pos_mm
                r_pos_mm = pred3.r_pos_mm
                err_ger = y_qry_mm - ger_pos_mm
                err_ge = y_qry_mm - ge_pos_mm

            ge_ref_mm, q_ge = _fit_objective_ge_ref_pos_mm_v10(req, p_nom_qry)
            e_ref = y_true_pos_mm - ge_ref_mm

            ef = e_ref.reshape(-1)
            rf = r_pos_mm.reshape(-1)
            e_orth = (ef - q_ge @ (q_ge.T @ ef)).reshape(-1, 3)
            r_orth = (rf - q_ge @ (q_ge.T @ rf)).reshape(-1, 3)

            err_raw_all.append(y_true_pos_mm)
            err_ge_all.append(err_ge)
            err_ger_all.append(err_ger)
            err_ref_ge_all.append(e_ref)
            e_orth_ref_all.append(e_orth)
            r_orth_hat_all.append(r_orth)

            q_idx_all.append(qry_idx)
            obs_pos_err_all.append(y_true_pos_mm)
            ge_hat_all.append(ge_pos_mm)
            ger_hat_all.append(ger_pos_mm)

        raw_cat = np.vstack(err_raw_all)
        ge_cat = np.vstack(err_ge_all)
        ger_cat = np.vstack(err_ger_all)
        ref_cat = np.vstack(err_ref_ge_all)
        eo_cat = np.vstack(e_orth_ref_all)
        ro_cat = np.vstack(r_orth_hat_all)

        rmse_raw = _rms3_mm(raw_cat)
        rmse_ge = _rms3_mm(ge_cat)
        rmse_ger = _rms3_mm(ger_cat)
        rmse_ref_ge = _rms3_mm(ref_cat)
        eo_rms = _rms3_mm(eo_cat)
        ro_err_rms = _rms3_mm(eo_cat - ro_cat)
        eo_energy = float(np.sum(eo_cat ** 2))
        if eo_energy <= 1e-12:
            r2_obj_orth = 0.0
            cos_obj_orth = 0.0
        else:
            r2_obj_orth = float(1.0 - float(np.sum((eo_cat - ro_cat) ** 2)) / eo_energy)
            cos_obj_orth = float(
                np.dot(eo_cat.reshape(-1), ro_cat.reshape(-1))
                / max(float(np.linalg.norm(eo_cat) * np.linalg.norm(ro_cat)), 1e-12)
            )

        per_seq[ds.name] = {
            "physical_robot": SEQUENCE_TO_PHYSICAL_ROBOT_V10.get(ds.name, ds.name),
            "mode": "6D" if is_6d else "3D",
            "rmse_uncalibrated_mm": rmse_raw,
            "rmse_ref_ge_ols_mm": rmse_ref_ge,
            "rmse_model_ge_only_mm": rmse_ge,
            "rmse_model_ger_full_mm": rmse_ger,
            "r_net_gain_over_model_ge_mm": rmse_ge - rmse_ger,
            "r_net_gain_over_ref_ge_mm": rmse_ref_ge - rmse_ger,
            "obj_orth_nonge_rms_mm": eo_rms,
            "obj_orth_r_pred_err_mm": ro_err_rms,
            "obj_orth_r2": r2_obj_orth,
            "obj_orth_corr": cos_obj_orth,
        }

        # 指标 3：多负载同构型 R 输出头负载零泄漏检验（1,960 对真实变载同构型）
        if ds.payload_kg is not None and len(np.unique(np.round(ds.payload_kg, 2))) >= 2:
            loads_sorted = sorted(np.unique(np.round(ds.payload_kg, 2)).tolist())
            pair_blocks: list[np.ndarray] = []
            if ds.name == "Ext_KUKA_Romano_3Load" and len(ds.q_rad) == 1152:
                base_idx = np.arange(384, dtype=int)
                pair_blocks.append(np.column_stack((base_idx, base_idx + 384)))
                pair_blocks.append(np.column_stack((base_idx, base_idx + 768)))
            else:
                m_lo, m_hi = loads_sorted[0], loads_sorted[-1]
                idx_lo = np.where(np.isclose(np.round(ds.payload_kg, 2), m_lo))[0]
                idx_hi = np.where(np.isclose(np.round(ds.payload_kg, 2), m_hi))[0]
                tree = cKDTree(ds.q_rad[idx_hi])
                dists, nn = tree.query(ds.q_rad[idx_lo], k=1)
                matched = dists < q_match_tol_rad
                if np.any(matched):
                    pair_blocks.append(np.column_stack((idx_lo[matched], idx_hi[nn[matched]])))
            if pair_blocks:
                pairs = np.vstack(pair_blocks)
                dr_leak_list = []
                for fi, (sup_all, qry_idx) in enumerate(folds):
                    qry_set = set(qry_idx.tolist())
                    fp = np.array([p for p in pairs if int(p[0]) in qry_set and int(p[1]) in qry_set], dtype=int)
                    if len(fp) == 0:
                        continue
                    sup_idx = subsample_iid_v10(
                        sup_all, int(leak_budget), seed=seed + 101 * fi + int(leak_budget), strata=ds.payload_kg
                    )
                    qry_both = np.concatenate((fp[:, 0], fp[:, 1]))
                    req_p, _ = build_real_request(ds, sup_idx, qry_both, include_chain=True, include_load=True)
                    p3 = adapter_3d(req_p)
                    mp_n = len(fp)
                    dr_leak_list.append(p3.r_pos_mm[mp_n:] - p3.r_pos_mm[:mp_n])
                if dr_leak_list:
                    dr_leak = np.vstack(dr_leak_list)
                    multiload_leak[ds.name] = {
                        "n_pairs": int(len(dr_leak)),
                        "r_load_leak_rms_mm": _rms3_mm(dr_leak),
                        "r_load_leak_max_mm": float(np.max(np.linalg.norm(dr_leak, axis=-1))),
                    }

        # 指标 4：多逼近重复构型上的确定性可重复结构 vs 不可约随机噪声剥离
        q_all = np.concatenate(q_idx_all)
        y_all = np.vstack(obs_pos_err_all)
        ge_a = np.vstack(ge_hat_all)
        ger_a = np.vstack(ger_hat_all)
        pay_r = np.round(pay_kg[q_all], 2)
        buckets: dict[tuple[int, float], list[int]] = defaultdict(list)
        for idx_row, (g_id, p_val) in enumerate(zip(ds.groups[q_all], pay_r)):
            buckets[(int(g_id), float(p_val))].append(idx_row)
        rep_err_ge, rep_err_ger, noise_floor_list = [], [], []
        for idxs in buckets.values():
            if len(idxs) >= 2:
                y_bar = np.mean(y_all[idxs], axis=0)
                ge_bar = np.mean(ge_a[idxs], axis=0)
                ger_bar = np.mean(ger_a[idxs], axis=0)
                rep_err_ge.append(y_bar - ge_bar)
                rep_err_ger.append(y_bar - ger_bar)
                for r_i in idxs:
                    noise_floor_list.append(y_all[r_i] - y_bar)
        if rep_err_ge:
            r_ge_rms = _rms3_mm(np.vstack(rep_err_ge))
            r_ger_rms = _rms3_mm(np.vstack(rep_err_ger))
            repeat_struct[ds.name] = {
                "n_repeated_cells": int(len(rep_err_ge)),
                "irreducible_repeat_noise_rms_mm": _rms3_mm(np.vstack(noise_floor_list)),
                "repeatable_signal_err_ge_only_mm": r_ge_rms,
                "repeatable_signal_err_ger_full_mm": r_ger_rms,
                "repeatable_signal_gain_pct": float(100.0 * (r_ge_rms - r_ger_rms) / max(r_ge_rms, 1e-12)),
            }

    metric_keys = (
        "rmse_uncalibrated_mm",
        "rmse_ref_ge_ols_mm",
        "rmse_model_ge_only_mm",
        "rmse_model_ger_full_mm",
        "r_net_gain_over_model_ge_mm",
        "r_net_gain_over_ref_ge_mm",
        "obj_orth_nonge_rms_mm",
        "obj_orth_r_pred_err_mm",
        "obj_orth_r2",
        "obj_orth_corr",
    )
    macro9 = _macro_by_physical_robot(per_seq)
    s_6d = [v for v in per_seq.values() if v["mode"] == "6D"]
    s_3d = [v for v in per_seq.values() if v["mode"] == "3D"]
    mean_6d = {k: float(np.mean([v[k] for v in s_6d])) for k in metric_keys} if s_6d else {}
    mean_3d = {k: float(np.mean([v[k] for v in s_3d])) for k in metric_keys} if s_3d else {}
    mean_load_leak = (
        float(np.mean([v["r_load_leak_rms_mm"] for v in multiload_leak.values()]))
        if multiload_leak else None
    )
    return {
        "budget": int(budget),
        "leak_budget": int(leak_budget),
        "summary_natural_R": {
            "nat_R_ref_ge_mm": macro9["macro_9_robots"].get("rmse_ref_ge_ols_mm"),
            "nat_R_full_ger_mm": macro9["macro_9_robots"].get("rmse_model_ger_full_mm"),
            "nat_R_gain_over_ref_ge_mm": macro9["macro_9_robots"].get("r_net_gain_over_ref_ge_mm"),
            "nat_R_obj_orth_r2": macro9["macro_9_robots"].get("obj_orth_r2"),
            "nat_R_obj_orth_corr": macro9["macro_9_robots"].get("obj_orth_corr"),
            "nat_R_load_leak_rms_mm": mean_load_leak,
            "nat_R_repeatable_err_mm": (
                repeat_struct["Ext_KUKA_Romano_3Load"]["repeatable_signal_err_ger_full_mm"]
                if "Ext_KUKA_Romano_3Load" in repeat_struct
                else (
                    float(np.mean([v["repeatable_signal_err_ger_full_mm"] for v in repeat_struct.values()]))
                    if repeat_struct else None
                )
            ),
        },
        "macro_9_robots": macro9["macro_9_robots"],
        "per_physical_robot": macro9["per_physical_robot"],
        "mean_6d_sequences": mean_6d,
        "mean_3d_sequences": mean_3d,
        "per_sequence": per_seq,
        "multiload_r_leak": multiload_leak,
        "repeatable_structure": repeat_struct,
    }


def run_real_exp2_single_source_diff_v10(
    predictor: Callable[[UnifiedRequestV6], PredictionV10],
    datasets: list[RealRobotDatasetV6],
    *,
    budget: int = 256,
    n_folds: int = 5,
    include_natural_r: bool = True,
    natural_r_budget: int = 512,
) -> dict:
    """真机实验二总控入口：运行全部 6 项受控单源物理差分分解指标，并默认同步执行来源 R 操作 A（纯真机天然验证）。"""
    delta_G_by_seq: dict[str, dict] = {}
    delta_E_natural_by_seq: dict[str, dict] = {}
    delta_E_6d_controlled_by_seq: dict[str, dict] = {}
    delta_R_by_seq: dict[str, dict] = {}

    for ds in datasets:
        delta_G_by_seq[ds.name] = eval_real_delta_G_v10(predictor, ds, budget=budget, n_folds=n_folds)
        delta_R_by_seq[ds.name] = eval_real_delta_R_v10(predictor, ds, budget=budget, n_folds=n_folds)
        if ds.payload_kg is not None and len(np.unique(np.round(ds.payload_kg, 2))) >= 2:
            delta_E_natural_by_seq[ds.name] = eval_real_delta_E_natural_v10(predictor, ds, budget=budget, n_folds=n_folds)
        if ds.obs_rot_mats is not None:
            delta_E_6d_controlled_by_seq[ds.name] = eval_real_delta_E_6d_controlled_v10(
                predictor, ds, budget=budget, n_folds=n_folds
            )

    def _safe_mean(d: dict[str, dict], key: str) -> float | None:
        vals = [v[key] for v in d.values() if v.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    out = {
        "budget": int(budget),
        "summary_6_metrics": {
            "delta_G_pos_rmse_mm": _safe_mean(delta_G_by_seq, "delta_G_pos_rmse_mm"),
            "delta_G_rot_rmse_deg": _safe_mean(delta_G_by_seq, "delta_G_rot_rmse_deg"),
            "delta_E_pos_rmse_mm_natural": _safe_mean(delta_E_natural_by_seq, "delta_E_pos_rmse_mm"),
            "delta_E_pos_rmse_mm_6d_controlled": _safe_mean(delta_E_6d_controlled_by_seq, "delta_E_pos_rmse_mm"),
            "delta_E_rot_rmse_deg_6d_controlled": _safe_mean(delta_E_6d_controlled_by_seq, "delta_E_rot_rmse_deg"),
            "delta_R_pos_rmse_mm": _safe_mean(delta_R_by_seq, "delta_R_pos_rmse_mm"),
            "delta_R_rot_rmse_deg": _safe_mean(delta_R_by_seq, "delta_R_rot_rmse_deg"),
        },
        "delta_G_by_sequence": delta_G_by_seq,
        "delta_G_macro_9_robots": _macro_by_physical_robot(delta_G_by_seq),
        "delta_E_natural_multiload": delta_E_natural_by_seq,
        "delta_E_6d_controlled": delta_E_6d_controlled_by_seq,
        "delta_R_by_sequence": delta_R_by_seq,
        "delta_R_macro_9_robots": _macro_by_physical_robot(delta_R_by_seq),
    }
    if include_natural_r:
        nat_r = eval_real_natural_R_v10(
            predictor, datasets, budget=natural_r_budget, n_folds=n_folds, leak_budget=budget
        )
        out["summary_natural_R"] = nat_r["summary_natural_R"]
        out["natural_R_verification"] = nat_r
    return out
