"""V12 真实机械臂黑盒评测流水线（8 机 11 序主口径 + 9 机 12 序辅口径，协议 A 天然 R，废除反事实协议 B）。

严格遵循 V12 终审定稿规范：
1. **双口径并行汇总**：
   - **8 机 11 序主口径**（剔除仅 80 点的 `Ext_UR10_TMAC`，含 1 台 6D 机械臂 3 序列 + 7 台 3D 机械臂 8 序列）；
   - **9 机 12 序完整辅口径**（保留 `Ext_UR10_TMAC` 作附录完整存档）；
2. **真机实验一（总精度与概率校准）**：`b=512` 主口径 + 可选预算曲线，同步导出逐样本误差向量供 10,000 次 Bootstrap；
3. **真机实验二（物理单源归因）**：
   - 来源 `G`（精确 SE(3) 零点与基座/工具重标定偏移差分，$\Delta E\equiv 0,\Delta R\equiv 0$）；
   - 来源 `E`（操作 A：1,960 对同关节角天然多载实测差分 + 操作 B：IPA UR10 6D 18-DoF 非线性受控静力差分）；
   - 来源 `R`（**仅保留协议 A 纯真机天然无修改非刚体残差验证**：相对客观 `RefGE` 净降幅、正交解释率 `obj_orth_r2`、
     相关系数 `obj_orth_corr`、1,960 对变载 `R` 零泄漏及 `KR210` 可重复信号误差；正式淘汰反事实人工探针协议 B！）；
4. 原生支持 `fold_seed ∈ {721, 721*2, 721*3}` 三套折划分复核。
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np
from scipy.optimize import nnls
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

CODE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.core.kinematics import chart_exp, chart_log  # noqa: E402
from src.core.physics_field import ElasticSpecV12, build_ortho_axes, deform_v12  # noqa: E402
from src.core.real_robots import (  # noqa: E402
    RealRobotDatasetV12,
    build_real_request,
    build_real_request_6d,
    chain_fk_all as _chain_fk_all,
    load_alvin_ur10,
    load_internal_real,
    load_ipa_ur10_6d,
    load_kr300_real,
    load_romano_kuka_multiload,
    load_tsinghua_ur5,
)
from src.core.types import UnifiedRequestV12  # noqa: E402
from src.io.contracts import validate_request_v12  # noqa: E402
from src.io.physics_engine import build_physics_operators_v12  # noqa: E402
from src.metrics.metrics_v12 import (  # noqa: E402
    CHI2_3D_95,
    CHI2_6D_95,
    LOG_2PI,
    PredictionV12,
    project_chart_to_pos_mm_v12,
    project_cov_to_pos_mm2_v12,
    score_delta_pos_rmse_mm,
    score_delta_rot_rmse_deg,
    score_real_3d_v12,
    score_real_6d_v12,
)

REAL_BUDGETS_V12: tuple[int, ...] = (16, 32, 64, 128, 256, 512)
EXCLUDED_TINY_ROBOT_SEQS_V12: frozenset[str] = frozenset({"Ext_UR10_TMAC"})

SEQUENCE_TO_PHYSICAL_ROBOT_V12: dict[str, str] = {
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
class RealPrediction3DV12:
    y_pos_mm: np.ndarray
    g_pos_mm: np.ndarray
    e_pos_mm: np.ndarray
    r_pos_mm: np.ndarray
    pos_cov_mm2: np.ndarray


class Real3DAdapterV12:
    def __init__(self, predictor: Callable[[UnifiedRequestV12], PredictionV12]):
        self.predictor = predictor

    def __call__(self, req: UnifiedRequestV12) -> RealPrediction3DV12:
        pred = PredictionV12.from_legacy(self.predictor(req))
        p00_qry = np.stack([r.tcp[:3, 3] for r in req.query], axis=0)
        return RealPrediction3DV12(
            y_pos_mm=project_chart_to_pos_mm_v12(pred.y_hat, p00_qry),
            g_pos_mm=project_chart_to_pos_mm_v12(pred.g_hat, p00_qry),
            e_pos_mm=project_chart_to_pos_mm_v12(pred.e_hat, p00_qry),
            r_pos_mm=project_chart_to_pos_mm_v12(pred.r_hat_cond, p00_qry),
            pos_cov_mm2=project_cov_to_pos_mm2_v12(pred.cov6_cond, p00_qry),
        )


def group_kfold_v12(groups: np.ndarray, k: int = 5, seed: int = 721) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(int(seed))
    ug = np.unique(groups)
    rng.shuffle(ug)
    folds = np.array_split(ug, k)
    out = []
    for f in folds:
        q_mask = np.isin(groups, f)
        out.append((np.where(~q_mask)[0], np.where(q_mask)[0]))
    return out


def subsample_iid_v12(
    indices: np.ndarray,
    budget: int,
    seed: int = 721,
    strata: np.ndarray | None = None,
) -> np.ndarray:
    if len(indices) <= budget:
        return indices.copy()
    rng = np.random.default_rng(int(seed))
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


def load_all_real_robots_v12(real_data_root: Path, *, include_alvin_80: bool = True) -> list[RealRobotDatasetV12]:
    """加载全部 9 台真实机械臂（12 序列）；若 `include_alvin_80=False` 则返回主口径 8 机 11 序。"""
    real_root = Path(real_data_root)
    open_root = real_root / "open_source"
    xacro_kr210 = real_root / "nominal" / "kuka_xacro" / "kr210_r2700_2_macro.xacro"
    datasets: list[RealRobotDatasetV12] = [
        load_ipa_ur10_6d(open_root, series="Series_C"),
        load_ipa_ur10_6d(open_root, series="Series_B"),
        load_ipa_ur10_6d(open_root, series="Series_D"),
        load_kr300_real(real_root, subworkspace=1),
        load_kr300_real(real_root, subworkspace=2),
        load_romano_kuka_multiload(open_root, xacro_kr210, subset="64pt_3load"),
        load_tsinghua_ur5(open_root),
    ]
    if include_alvin_80:
        datasets.append(load_alvin_ur10(open_root))
    datasets.extend([
        load_internal_real(real_root, "UR5"),
        load_internal_real(real_root, "R2700"),
        load_internal_real(real_root, "R3100"),
        load_internal_real(real_root, "R3330"),
    ])
    return datasets


def _avg_metric_dicts(items: list[dict[str, float]]) -> dict[str, float]:
    keys = [k for k in items[0].keys() if isinstance(items[0][k], (int, float))]
    return {k: float(np.mean([it[k] for it in items])) for k in keys}


def _macro_by_physical_robot_v12(
    per_sequence: dict[str, dict],
    *,
    exclude_seqs: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for seq_name, val in per_sequence.items():
        if seq_name in exclude_seqs:
            continue
        rid = SEQUENCE_TO_PHYSICAL_ROBOT_V12.get(seq_name, seq_name)
        grouped[rid].append(val)

    per_robot: dict[str, dict] = {}
    for rid, items in sorted(grouped.items()):
        common_keys = set(k for k, v in items[0].items() if isinstance(v, (int, float)) and np.isfinite(v))
        for it in items[1:]:
            common_keys &= set(k for k, v in it.items() if isinstance(v, (int, float)) and np.isfinite(v))
        per_robot[rid] = {k: float(np.mean([it[k] for it in items])) for k in sorted(common_keys)}

    macro: dict[str, float] = {}
    if per_robot:
        shared = set(next(iter(per_robot.values())).keys())
        for d in per_robot.values():
            shared &= set(d.keys())
        for k in sorted(shared):
            macro[k] = float(np.mean([d[k] for d in per_robot.values()]))
    return {"per_physical_robot": per_robot, "macro": macro}


def _resolve_mandatory_payload_v12(ds: RealRobotDatasetV12) -> tuple[np.ndarray, np.ndarray]:
    n = len(ds.q_rad)
    pay_kg = np.zeros(n, dtype=np.float64) if ds.payload_kg is None else np.asarray(ds.payload_kg, dtype=np.float64)
    pay_com = np.zeros((n, 3), dtype=np.float64) if ds.payload_com_m is None else np.asarray(ds.payload_com_m, dtype=np.float64)
    return pay_kg, pay_com


def _persample_gaussian_nll_cov(err: np.ndarray, cov: np.ndarray, chi2_95: float) -> tuple[np.ndarray, np.ndarray]:
    n, d = err.shape
    eye_d = np.eye(d, dtype=np.float64)
    hit = np.empty((n,), dtype=np.float64)
    nll = np.empty((n,), dtype=np.float64)
    for i in range(n):
        c = 0.5 * (cov[i] + cov[i].T)
        eps = 1e-9
        L = None
        for _ in range(6):
            try:
                L = np.linalg.cholesky(c + eps * eye_d)
                break
            except np.linalg.LinAlgError:
                eps *= 10.0
        if L is None:
            ev, evec = np.linalg.eigh(c)
            L = np.linalg.cholesky((evec * np.maximum(ev, 1e-6)) @ evec.T)
        ld = 2.0 * float(np.sum(np.log(np.diag(L))))
        sol = np.linalg.solve(L, err[i])
        d2 = float(np.sum(sol ** 2))
        hit[i] = 1.0 if d2 <= chi2_95 else 0.0
        nll[i] = 0.5 * (d2 + ld + d * LOG_2PI) / float(d)
    return hit, nll


def run_real_exp1_total_and_budgets_v12(
    predictor: Callable[[UnifiedRequestV12], PredictionV12],
    datasets: list[RealRobotDatasetV12],
    *,
    budgets: tuple[int, ...] = (512,),
    n_folds: int = 5,
    fold_seed: int = 721,
    export_persample_budget: int | None = 512,
) -> dict[str, Any]:
    """真机实验一：8 机 11 序主口径 + 9 机 12 序辅口径，同步导出逐样本误差向量供配对 Bootstrap。"""
    adapter_3d = Real3DAdapterV12(predictor)
    per_seq: dict[str, dict] = {}
    persample_export: dict[str, dict[str, np.ndarray]] = {}

    for ds in datasets:
        is_6d = ds.obs_rot_mats is not None
        folds = group_kfold_v12(ds.groups, k=n_folds, seed=fold_seed)
        strata = ds.payload_kg if ds.payload_kg is not None else None
        pay_kg_all, pay_com_all = _resolve_mandatory_payload_v12(ds)
        seq_by_budget: dict[str, dict[str, float]] = {}

        for b in budgets:
            fold_scores: list[dict[str, float]] = []
            eff_budgets: list[int] = []
            ps_pos_sq, ps_rot_sq, ps_hit, ps_nll = [], [], [], []
            want_ps = (export_persample_budget is not None and int(b) == int(export_persample_budget))

            for fi, (sup_all, qry_idx) in enumerate(folds):
                sup_idx = subsample_iid_v12(sup_all, int(b), seed=int(fold_seed) + 101 * fi + int(b), strata=strata)
                eff_budgets.append(len(sup_idx))
                if is_6d:
                    req, y_qry_6d = build_real_request_6d(
                        ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                        payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                    )
                    pred = PredictionV12.from_legacy(predictor(req))
                    sc = score_real_6d_v12(
                        pred, ds.nominal_tcp_m[qry_idx], ds.obs_pos_m[qry_idx], ds.obs_rot_mats[qry_idx], y_qry_6d
                    )
                    if want_ps:
                        t_pred = chart_exp(pred.y_hat) @ ds.nominal_tcp_m[qry_idx]
                        pe = 1000.0 * (ds.obs_pos_m[qry_idx] - t_pred[:, :3, 3])
                        dR = np.einsum("nji,njk->nik", t_pred[:, :3, :3], ds.obs_rot_mats[qry_idx])
                        re = np.degrees(Rotation.from_matrix(dR).magnitude())
                        hit6, nll6 = _persample_gaussian_nll_cov(y_qry_6d - pred.y_hat, pred.cov6_cond, CHI2_6D_95)
                        ps_pos_sq.append(np.sum(pe ** 2, axis=-1))
                        ps_rot_sq.append(re ** 2)
                        ps_hit.append(hit6)
                        ps_nll.append(nll6)
                else:
                    req, y_qry_mm = build_real_request(
                        ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                        payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                    )
                    pred3 = adapter_3d(req)
                    sc = score_real_3d_v12(pred3.y_pos_mm, pred3.pos_cov_mm2, y_qry_mm)
                    if want_ps:
                        err3 = y_qry_mm - pred3.y_pos_mm
                        hit3, nll3 = _persample_gaussian_nll_cov(err3, pred3.pos_cov_mm2, CHI2_3D_95)
                        ps_pos_sq.append(np.sum(err3 ** 2, axis=-1))
                        ps_hit.append(hit3)
                        ps_nll.append(nll3)
                fold_scores.append(sc)

            avg_sc = _avg_metric_dicts(fold_scores)
            avg_sc["effective_budget_mean"] = float(np.mean(eff_budgets))
            seq_by_budget[str(b)] = avg_sc
            if want_ps:
                entry_ps = {
                    "pos_sq_mm2": np.concatenate(ps_pos_sq, axis=0),
                    "cov95_hit": np.concatenate(ps_hit, axis=0),
                    "nll": np.concatenate(ps_nll, axis=0),
                }
                if is_6d:
                    entry_ps["rot_sq_deg2"] = np.concatenate(ps_rot_sq, axis=0)
                persample_export[ds.name] = entry_ps

        per_seq[ds.name] = {
            "display_name": ds.display_name,
            "physical_robot": SEQUENCE_TO_PHYSICAL_ROBOT_V12.get(ds.name, ds.name),
            "mode": "6D" if is_6d else "3D",
            "n_samples": len(ds.q_rad),
            "by_budget": seq_by_budget,
        }

    # 双口径（8 机 11 序主口径 + 9 机 12 序辅口径）汇总
    summary_8_primary: dict[str, Any] = {}
    summary_9_appendix: dict[str, Any] = {}
    for b in budgets:
        bk = str(b)
        seq_all = {name: info["by_budget"][bk] for name, info in per_seq.items()}
        seq_8 = {name: val for name, val in seq_all.items() if name not in EXCLUDED_TINY_ROBOT_SEQS_V12}

        m8 = _macro_by_physical_robot_v12(seq_all, exclude_seqs=EXCLUDED_TINY_ROBOT_SEQS_V12)
        s6_8 = [info["by_budget"][bk] for name, info in per_seq.items() if info["mode"] == "6D" and name not in EXCLUDED_TINY_ROBOT_SEQS_V12]
        s3_8_map = {name: info["by_budget"][bk] for name, info in per_seq.items() if info["mode"] == "3D" and name not in EXCLUDED_TINY_ROBOT_SEQS_V12}
        m3_7rob = _macro_by_physical_robot_v12(s3_8_map)
        summary_8_primary[bk] = {
            "mean_11_sequences_pos_rmse_mm": float(np.mean([v["pos_rmse_mm"] for v in seq_8.values()])),
            "macro_8_robots": m8["macro"],
            "mean_6d_3seq": _avg_metric_dicts(s6_8) if s6_8 else {},
            "mean_3d_8seq": _avg_metric_dicts(list(s3_8_map.values())) if s3_8_map else {},
            "macro_3d_7robots": m3_7rob["macro"],
        }

        m9 = _macro_by_physical_robot_v12(seq_all)
        s6_9 = [info["by_budget"][bk] for info in per_seq.values() if info["mode"] == "6D"]
        s3_9_map = {name: info["by_budget"][bk] for name, info in per_seq.items() if info["mode"] == "3D"}
        m3_8rob = _macro_by_physical_robot_v12(s3_9_map)
        summary_9_appendix[bk] = {
            "mean_12_sequences_pos_rmse_mm": float(np.mean([v["pos_rmse_mm"] for v in seq_all.values()])),
            "macro_9_robots": m9["macro"],
            "mean_6d_3seq": _avg_metric_dicts(s6_9) if s6_9 else {},
            "mean_3d_9seq": _avg_metric_dicts(list(s3_9_map.values())) if s3_9_map else {},
            "macro_3d_8robots": m3_8rob["macro"],
        }

    return {
        "fold_seed": int(fold_seed),
        "budgets": [int(b) for b in budgets],
        "summary_8_robots_primary": summary_8_primary,
        "summary_9_robots_appendix": summary_9_appendix,
        "per_sequence": per_seq,
        "persample_export": persample_export,
    }


def _extract_robot_chain_arrays_v12(ds: RealRobotDatasetV12):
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


def eval_real_delta_G_v12(
    predictor: Callable[[UnifiedRequestV12], PredictionV12],
    ds: RealRobotDatasetV12,
    *,
    budget: int = 512,
    n_folds: int = 5,
    fold_seed: int = 721,
    pert_seed: int = 721 * 3 + 1,
) -> dict[str, Any]:
    """真机实验二（来源 G）：精确 SE(3) 零点与基座/工具重标定偏移差分（ΔE≡0, ΔR≡0）。"""
    rng = np.random.default_rng(int(pert_seed))
    pre, post, axes, flange, _, _, _ = _extract_robot_chain_arrays_v12(ds)
    is_6d = ds.obs_rot_mats is not None
    adapter_3d = Real3DAdapterV12(predictor)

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

    folds = group_kfold_v12(ds.groups, k=n_folds, seed=fold_seed)
    strata = ds.payload_kg if ds.payload_kg is not None else None
    pay_kg_all, pay_com_all = _resolve_mandatory_payload_v12(ds)
    pos_diffs_hat, pos_diffs_true = [], []
    rot_diffs_hat, rot_diffs_true = [], []

    for fi, (sup_all, qry_idx) in enumerate(folds):
        sup_idx = subsample_iid_v12(sup_all, budget, seed=int(fold_seed) + 101 * fi + budget, strata=strata)
        if is_6d:
            req0, y0_6d = build_real_request_6d(
                ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
            )
            req1, y1_6d = build_real_request_6d(
                ds_shifted, sup_idx, qry_idx, include_chain=True, include_load=True,
                payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
            )
            p0 = PredictionV12.from_legacy(predictor(req0))
            p1 = PredictionV12.from_legacy(predictor(req1))
            g0_pos = project_chart_to_pos_mm_v12(p0.g_hat, ds.nominal_tcp_m[qry_idx, :3, 3])
            g1_pos = project_chart_to_pos_mm_v12(p1.g_hat, nom_shifted[qry_idx, :3, 3])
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

    ph = np.concatenate(pos_diffs_hat, axis=0)
    pt = np.concatenate(pos_diffs_true, axis=0)
    out: dict[str, Any] = {
        "delta_G_pos_rmse_mm": score_delta_pos_rmse_mm(ph, pt),
        "delta_G_rot_rmse_deg": None,
        "_ps_pos_sq": np.sum((ph - pt) ** 2, axis=-1),
    }
    if is_6d:
        rh = np.concatenate(rot_diffs_hat, axis=0)
        rt = np.concatenate(rot_diffs_true, axis=0)
        out["delta_G_rot_rmse_deg"] = score_delta_rot_rmse_deg(rh, rt)
        out["_ps_rot_sq"] = np.sum((np.degrees(rh - rt)) ** 2, axis=-1)
    return out


def eval_real_delta_E_natural_v12(
    predictor: Callable[[UnifiedRequestV12], PredictionV12],
    ds: RealRobotDatasetV12,
    *,
    budget: int = 512,
    n_folds: int = 5,
    fold_seed: int = 721,
    q_match_tol_rad: float = 1e-3,
) -> dict[str, Any]:
    """真机实验二（来源 E 操作 A）：1,960 对同关节角天然多负载实测差分（ΔG≡0, ΔR≡0）。"""
    adapter_3d = Real3DAdapterV12(predictor)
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

    pairs = np.vstack(pair_blocks)
    folds = group_kfold_v12(ds.groups, k=n_folds, seed=fold_seed)
    de_hat_list, de_true_list = [], []

    for fi, (sup_all, qry_idx) in enumerate(folds):
        qry_set = set(qry_idx.tolist())
        fp = np.array([p for p in pairs if int(p[0]) in qry_set and int(p[1]) in qry_set], dtype=int)
        if len(fp) == 0:
            continue
        sup_idx = subsample_iid_v12(sup_all, budget, seed=int(fold_seed) + 101 * fi + budget, strata=ds.payload_kg)
        qry_both = np.concatenate((fp[:, 0], fp[:, 1]))
        req, _ = build_real_request(ds, sup_idx, qry_both, include_chain=True, include_load=True)
        pred3 = adapter_3d(req)
        mp = len(fp)
        de_hat_list.append(pred3.e_pos_mm[mp:] - pred3.e_pos_mm[:mp])
        de_true_list.append(1000.0 * (ds.obs_pos_m[fp[:, 1]] - ds.obs_pos_m[fp[:, 0]]))

    de_hat = np.vstack(de_hat_list)
    de_true = np.vstack(de_true_list)
    return {
        "n_pairs": int(len(de_true)),
        "true_delta_E_rms_mm": float(np.sqrt(np.mean(np.sum(de_true ** 2, axis=-1)))),
        "delta_E_pos_rmse_mm": score_delta_pos_rmse_mm(de_hat, de_true),
        "_ps_pos_sq": np.sum((de_hat - de_true) ** 2, axis=-1),
    }


def eval_real_delta_E_6d_controlled_v12(
    predictor: Callable[[UnifiedRequestV12], PredictionV12],
    ds: RealRobotDatasetV12,
    *,
    budget: int = 512,
    n_folds: int = 5,
    fold_seed: int = 721,
    pert_seed: int = 721 * 3 + 2,
) -> dict[str, Any]:
    """真机实验二（来源 E 操作 B）：IPA UR10 6D 真机基于非同构 18-DoF 非线性静力平衡的受控 6D 变载差分。"""
    rng = np.random.default_rng(int(pert_seed))
    pre, post, axes, flange, weights, centers, rating = _extract_robot_chain_arrays_v12(ds)
    n = len(ds.q_rad)
    ortho_axes = build_ortho_axes(axes)
    chain_dict = {"before": pre, "after": post, "axes": axes, "flange": flange}

    load_levels = np.array([0.0, 0.4, 0.8], dtype=np.float64) * rating
    load_idx_all = rng.integers(0, len(load_levels), size=n)
    payload_kg = load_levels[load_idx_all]
    com_levels = np.array([[0.0, 0.0, 0.08], [0.05, 0.0, 0.09], [0.02, 0.05, 0.10]], dtype=np.float64)
    payload_com = com_levels[load_idx_all]

    k_lo, k_hi = ds.literature_stiffness_range_nm_rad
    k_base = np.exp(rng.uniform(np.log(k_lo * 1.2), np.log(k_hi * 0.8), size=6))
    k_base[3:] *= 0.45
    off_comp = (0.12 / np.maximum(k_base[:, None], 1.0)) * rng.uniform(0.8, 1.2, size=(6, 2))
    lm_rad = np.array([3.5e-5, 3.5e-5, 3.5e-5, 4.5e-5, 4.5e-5, 4.5e-5], dtype=np.float64)
    tau0 = np.array([1.5, 2.5, 1.5, 0.4, 0.4, 0.3], dtype=np.float64)

    espec = ElasticSpecV12(
        stiffness_nm_rad=k_base,
        offaxis_compliance_rad_nm=off_comp,
        ortho_axes_local=ortho_axes,
        lost_motion_rad=lm_rad,
        preload_torque_nm=tau0,
        rated_torque_bound_nm=np.maximum(tau0 / 0.03, 1.0),
        payload_masses_kg=load_levels,
        payload_com_m=com_levels,
    )
    t_def, _, _, _ = deform_v12(ds.q_rad, chain_dict, pre, weights, centers, espec, base=None)
    inv_t0 = np.linalg.inv(t_def[:, 0])
    dT_by_load = np.einsum("nlij,njk->nlik", t_def, inv_t0)
    dT_assigned = dT_by_load[np.arange(n), load_idx_all]

    obs_pos_inj = ds.obs_pos_m + (
        dT_assigned[:, :3, 3] + np.einsum("nij,nj->ni", dT_assigned[:, :3, :3] - np.eye(3)[None], ds.obs_pos_m)
    )
    obs_rot_inj = np.einsum("nij,njk->nik", dT_assigned[:, :3, :3], ds.obs_rot_mats)
    dT_80_0 = dT_by_load[:, 2]
    dE_true_pos_mm = 1000.0 * (
        dT_80_0[:, :3, 3] + np.einsum("nij,nj->ni", dT_80_0[:, :3, :3] - np.eye(3)[None], ds.nominal_tcp_m[:, :3, 3])
    )
    dE_true_rot_rad = Rotation.from_matrix(dT_80_0[:, :3, :3]).as_rotvec()

    folds = group_kfold_v12(ds.groups, k=n_folds, seed=fold_seed)
    pos_hat_all, pos_true_all, rot_hat_all, rot_true_all = [], [], [], []
    for fi, (sup_all, qry_idx) in enumerate(folds):
        sup_idx = subsample_iid_v12(sup_all, budget, seed=int(fold_seed) + 101 * fi + budget, strata=payload_kg)
        m_q0, c_q0 = payload_kg.copy(), payload_com.copy()
        m_q0[qry_idx], c_q0[qry_idx] = load_levels[0], com_levels[0]
        m_q8, c_q8 = payload_kg.copy(), payload_com.copy()
        m_q8[qry_idx], c_q8[qry_idx] = load_levels[2], com_levels[2]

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
        p0 = PredictionV12.from_legacy(predictor(req0))
        p8 = PredictionV12.from_legacy(predictor(req8))
        e0_pos = project_chart_to_pos_mm_v12(p0.e_hat, ds.nominal_tcp_m[qry_idx, :3, 3])
        e8_pos = project_chart_to_pos_mm_v12(p8.e_hat, ds.nominal_tcp_m[qry_idx, :3, 3])
        pos_hat_all.append(e8_pos - e0_pos)
        pos_true_all.append(dE_true_pos_mm[qry_idx])
        rot_hat_all.append(p8.e_hat[:, 3:] - p0.e_hat[:, 3:])
        rot_true_all.append(dE_true_rot_rad[qry_idx])

    ph, pt = np.concatenate(pos_hat_all, axis=0), np.concatenate(pos_true_all, axis=0)
    rh, rt = np.concatenate(rot_hat_all, axis=0), np.concatenate(rot_true_all, axis=0)
    return {
        "delta_E_pos_rmse_mm": score_delta_pos_rmse_mm(ph, pt),
        "delta_E_rot_rmse_deg": score_delta_rot_rmse_deg(rh, rt),
        "_ps_pos_sq": np.sum((ph - pt) ** 2, axis=-1),
        "_ps_rot_sq": np.sum((np.degrees(rh - rt)) ** 2, axis=-1),
    }


def _rms3_mm(arr: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum(np.asarray(arr, dtype=np.float64) ** 2, axis=-1))))


def _fit_objective_ge_ref_pos_mm_v12(req: UnifiedRequestV12, p00_qry_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vreq = validate_request_v12(req)
    ops = build_physics_operators_v12(vreq, include_offaxis_18=True)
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
        theta_e, _ = nnls(np.vstack((xe_w, reg_eye)), np.concatenate((res_g, zeros_e)))
    res_e = y_w - xe_w @ theta_e
    theta_g = vt_k.T @ ((u_k.T @ res_e) / s_k) if len(s_k) > 0 else np.zeros((xg_w.shape[1],), dtype=np.float64)

    ge_qry_6d = np.einsum("qab,b->qa", ops.Phi_G_qry, theta_g) + np.einsum("qab,b->qa", ops.Phi_E_qry, theta_e)
    ge_ref_pos_mm = project_chart_to_pos_mm_v12(ge_qry_6d, p00_qry_m)

    m = len(p00_qry_m)
    phi_g_pos = np.stack([project_chart_to_pos_mm_v12(ops.Phi_G_qry[:, :, k], p00_qry_m) for k in range(ops.Phi_G_qry.shape[2])], axis=-1)
    phi_e_pos = np.stack([project_chart_to_pos_mm_v12(ops.Phi_E_qry[:, :, k], p00_qry_m) for k in range(ops.Phi_E_qry.shape[2])], axis=-1)
    b_ge = np.concatenate((phi_g_pos.reshape(m * 3, -1), phi_e_pos.reshape(m * 3, -1)), axis=1)
    u_q, s_q, _ = np.linalg.svd(b_ge, full_matrices=False)
    s_q0 = max(float(s_q[0]), 1e-12) if len(s_q) > 0 else 1.0
    q_ge = u_q[:, s_q > (1e-3 * s_q0)]
    return ge_ref_pos_mm, q_ge


def eval_real_natural_R_v12(
    predictor: Callable[[UnifiedRequestV12], PredictionV12],
    datasets: list[RealRobotDatasetV12],
    *,
    budget: int = 512,
    n_folds: int = 5,
    fold_seed: int = 721,
    q_match_tol_rad: float = 1e-3,
) -> dict[str, Any]:
    """真机实验二（协议 A 唯一主协议）：纯真机零修改天然非刚体残差实测验证（8 机主口径 + 9 机辅口径）。"""
    adapter_3d = Real3DAdapterV12(predictor)
    per_seq: dict[str, dict] = {}
    multiload_leak: dict[str, dict] = {}
    repeat_struct: dict[str, dict] = {}

    for ds in datasets:
        is_6d = ds.obs_rot_mats is not None
        folds = group_kfold_v12(ds.groups, k=n_folds, seed=fold_seed)
        strata = ds.payload_kg if ds.payload_kg is not None else None
        pay_kg, pay_com = _resolve_mandatory_payload_v12(ds)

        err_raw_all, err_ge_all, err_ger_all = [], [], []
        err_ref_ge_all, r_orth_hat_all, e_orth_ref_all = [], [], []
        q_idx_all, obs_pos_err_all, ge_hat_all, ger_hat_all = [], [], [], []

        for fi, (sup_all, qry_idx) in enumerate(folds):
            sup_idx = subsample_iid_v12(sup_all, int(budget), seed=int(fold_seed) + 101 * fi + int(budget), strata=strata)
            p_nom_qry = ds.nominal_tcp_m[qry_idx, :3, 3]
            y_true_pos_mm = 1000.0 * (ds.obs_pos_m[qry_idx] - p_nom_qry)

            if is_6d:
                req, _ = build_real_request_6d(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    payload_override_kg=pay_kg, payload_com_override_m=pay_com,
                )
                pred = PredictionV12.from_legacy(predictor(req))
                t_full = chart_exp(pred.y_hat) @ ds.nominal_tcp_m[qry_idx]
                t_ge = chart_exp(pred.g_hat + pred.e_hat) @ ds.nominal_tcp_m[qry_idx]
                err_ger = 1000.0 * (ds.obs_pos_m[qry_idx] - t_full[:, :3, 3])
                err_ge = 1000.0 * (ds.obs_pos_m[qry_idx] - t_ge[:, :3, 3])
                r_pos_mm = project_chart_to_pos_mm_v12(pred.r_hat_cond, p_nom_qry)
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

            ge_ref_mm, q_ge = _fit_objective_ge_ref_pos_mm_v12(req, p_nom_qry)
            e_ref = y_true_pos_mm - ge_ref_mm
            ef, rf = e_ref.reshape(-1), r_pos_mm.reshape(-1)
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

        rmse_raw, rmse_ge, rmse_ger, rmse_ref_ge = _rms3_mm(raw_cat), _rms3_mm(ge_cat), _rms3_mm(ger_cat), _rms3_mm(ref_cat)
        eo_rms, ro_err_rms = _rms3_mm(eo_cat), _rms3_mm(eo_cat - ro_cat)
        eo_energy = float(np.sum(eo_cat ** 2))
        if eo_energy <= 1e-12:
            r2_obj_orth, cos_obj_orth = 0.0, 0.0
        else:
            r2_obj_orth = float(1.0 - float(np.sum((eo_cat - ro_cat) ** 2)) / eo_energy)
            cos_obj_orth = float(
                np.dot(eo_cat.reshape(-1), ro_cat.reshape(-1))
                / max(float(np.linalg.norm(eo_cat) * np.linalg.norm(ro_cat)), 1e-12)
            )

        per_seq[ds.name] = {
            "physical_robot": SEQUENCE_TO_PHYSICAL_ROBOT_V12.get(ds.name, ds.name),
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

        # 多载同构型 R 零泄漏检验（1,960 对）
        if ds.payload_kg is not None and len(np.unique(np.round(ds.payload_kg, 2))) >= 2:
            loads_sorted = sorted(np.unique(np.round(ds.payload_kg, 2)).tolist())
            pair_blocks = []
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
                    sup_idx = subsample_iid_v12(
                        sup_all, int(budget), seed=int(fold_seed) + 101 * fi + int(budget), strata=ds.payload_kg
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

        # 重复构型确定性可重复信号误差
        q_all = np.concatenate(q_idx_all)
        y_all, ge_a, ger_a = np.vstack(obs_pos_err_all), np.vstack(ge_hat_all), np.vstack(ger_hat_all)
        pay_r = np.round(pay_kg[q_all], 2)
        buckets: dict[tuple[int, float], list[int]] = defaultdict(list)
        for idx_row, (g_id, p_val) in enumerate(zip(ds.groups[q_all], pay_r)):
            buckets[(int(g_id), float(p_val))].append(idx_row)
        rep_err_ge, rep_err_ger, noise_floor_list = [], [], []
        for idxs in buckets.values():
            if len(idxs) >= 2:
                y_bar, ge_bar, ger_bar = np.mean(y_all[idxs], axis=0), np.mean(ge_a[idxs], axis=0), np.mean(ger_a[idxs], axis=0)
                rep_err_ge.append(y_bar - ge_bar)
                rep_err_ger.append(y_bar - ger_bar)
                for r_i in idxs:
                    noise_floor_list.append(y_all[r_i] - y_bar)
        if rep_err_ge:
            r_ge_rms, r_ger_rms = _rms3_mm(np.vstack(rep_err_ge)), _rms3_mm(np.vstack(rep_err_ger))
            repeat_struct[ds.name] = {
                "n_repeated_cells": int(len(rep_err_ge)),
                "irreducible_repeat_noise_rms_mm": _rms3_mm(np.vstack(noise_floor_list)),
                "repeatable_signal_err_ge_only_mm": r_ge_rms,
                "repeatable_signal_err_ger_full_mm": r_ger_rms,
                "repeatable_signal_gain_pct": float(100.0 * (r_ge_rms - r_ger_rms) / max(r_ge_rms, 1e-12)),
            }

    macro8 = _macro_by_physical_robot_v12(per_seq, exclude_seqs=EXCLUDED_TINY_ROBOT_SEQS_V12)["macro"]
    macro9 = _macro_by_physical_robot_v12(per_seq)["macro"]
    mean_load_leak = float(np.mean([v["r_load_leak_rms_mm"] for v in multiload_leak.values()])) if multiload_leak else None
    rep_err = (
        repeat_struct["Ext_KUKA_Romano_3Load"]["repeatable_signal_err_ger_full_mm"]
        if "Ext_KUKA_Romano_3Load" in repeat_struct
        else (float(np.mean([v["repeatable_signal_err_ger_full_mm"] for v in repeat_struct.values()])) if repeat_struct else None)
    )
    return {
        "budget": int(budget),
        "summary_8_robots_primary": {
            "nat_R_ref_ge_mm": macro8.get("rmse_ref_ge_ols_mm"),
            "nat_R_full_ger_mm": macro8.get("rmse_model_ger_full_mm"),
            "nat_R_gain_over_ref_ge_mm": macro8.get("r_net_gain_over_ref_ge_mm"),
            "nat_R_obj_orth_r2": macro8.get("obj_orth_r2"),
            "nat_R_obj_orth_corr": macro8.get("obj_orth_corr"),
            "nat_R_load_leak_rms_mm": mean_load_leak,
            "nat_R_repeatable_err_mm": rep_err,
        },
        "summary_9_robots_appendix": {
            "nat_R_ref_ge_mm": macro9.get("rmse_ref_ge_ols_mm"),
            "nat_R_full_ger_mm": macro9.get("rmse_model_ger_full_mm"),
            "nat_R_gain_over_ref_ge_mm": macro9.get("r_net_gain_over_ref_ge_mm"),
            "nat_R_obj_orth_r2": macro9.get("obj_orth_r2"),
            "nat_R_obj_orth_corr": macro9.get("obj_orth_corr"),
            "nat_R_load_leak_rms_mm": mean_load_leak,
            "nat_R_repeatable_err_mm": rep_err,
        },
        "per_sequence": per_seq,
        "multiload_r_leak": multiload_leak,
        "repeatable_structure": repeat_struct,
    }


def run_real_exp2_single_source_v12(
    predictor: Callable[[UnifiedRequestV12], PredictionV12],
    datasets: list[RealRobotDatasetV12],
    *,
    budget: int = 512,
    n_folds: int = 5,
    fold_seed: int = 721,
) -> dict[str, Any]:
    """真机实验二总控（严格剔除反事实协议 B，专注 ΔG、ΔE 天然/6D受控 与 协议 A 天然 R）。"""
    delta_G_by_seq: dict[str, dict] = {}
    delta_E_natural_by_seq: dict[str, dict] = {}
    delta_E_6d_controlled_by_seq: dict[str, dict] = {}
    ps_exp2: dict[str, dict[str, np.ndarray]] = {}

    for ds in datasets:
        dg = eval_real_delta_G_v12(predictor, ds, budget=budget, n_folds=n_folds, fold_seed=fold_seed)
        ps_exp2[f"dG__{ds.name}"] = {k[4:]: v for k, v in dg.items() if k.startswith("_ps_")}
        delta_G_by_seq[ds.name] = {k: v for k, v in dg.items() if not k.startswith("_ps_")}

        if ds.payload_kg is not None and len(np.unique(np.round(ds.payload_kg, 2))) >= 2:
            de_nat = eval_real_delta_E_natural_v12(predictor, ds, budget=budget, n_folds=n_folds, fold_seed=fold_seed)
            ps_exp2[f"dEnat__{ds.name}"] = {k[4:]: v for k, v in de_nat.items() if k.startswith("_ps_")}
            delta_E_natural_by_seq[ds.name] = {k: v for k, v in de_nat.items() if not k.startswith("_ps_")}

        if ds.obs_rot_mats is not None:
            de_6d = eval_real_delta_E_6d_controlled_v12(predictor, ds, budget=budget, n_folds=n_folds, fold_seed=fold_seed)
            ps_exp2[f"dE6d__{ds.name}"] = {k[4:]: v for k, v in de_6d.items() if k.startswith("_ps_")}
            delta_E_6d_controlled_by_seq[ds.name] = {k: v for k, v in de_6d.items() if not k.startswith("_ps_")}

    nat_r = eval_real_natural_R_v12(predictor, datasets, budget=budget, n_folds=n_folds, fold_seed=fold_seed)

    def _safe_mean(d: dict[str, dict], key: str, exclude: frozenset[str] = frozenset()) -> float | None:
        vals = [v[key] for name, v in d.items() if name not in exclude and v.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    dg_macro8 = _macro_by_physical_robot_v12(delta_G_by_seq, exclude_seqs=EXCLUDED_TINY_ROBOT_SEQS_V12)["macro"]
    dg_macro9 = _macro_by_physical_robot_v12(delta_G_by_seq)["macro"]

    return {
        "fold_seed": int(fold_seed),
        "budget": int(budget),
        "summary_8_robots_primary": {
            "delta_G_pos_rmse_mm_11seq": _safe_mean(delta_G_by_seq, "delta_G_pos_rmse_mm", EXCLUDED_TINY_ROBOT_SEQS_V12),
            "delta_G_pos_rmse_mm_macro8": dg_macro8.get("delta_G_pos_rmse_mm"),
            "delta_G_rot_rmse_deg_6d": _safe_mean(delta_G_by_seq, "delta_G_rot_rmse_deg", EXCLUDED_TINY_ROBOT_SEQS_V12),
            "delta_E_pos_rmse_mm_natural": _safe_mean(delta_E_natural_by_seq, "delta_E_pos_rmse_mm"),
            "delta_E_pos_rmse_mm_6d_controlled": _safe_mean(delta_E_6d_controlled_by_seq, "delta_E_pos_rmse_mm"),
            "delta_E_rot_rmse_deg_6d_controlled": _safe_mean(delta_E_6d_controlled_by_seq, "delta_E_rot_rmse_deg"),
            **nat_r["summary_8_robots_primary"],
        },
        "summary_9_robots_appendix": {
            "delta_G_pos_rmse_mm_12seq": _safe_mean(delta_G_by_seq, "delta_G_pos_rmse_mm"),
            "delta_G_pos_rmse_mm_macro9": dg_macro9.get("delta_G_pos_rmse_mm"),
            "delta_G_rot_rmse_deg_6d": _safe_mean(delta_G_by_seq, "delta_G_rot_rmse_deg"),
            "delta_E_pos_rmse_mm_natural": _safe_mean(delta_E_natural_by_seq, "delta_E_pos_rmse_mm"),
            "delta_E_pos_rmse_mm_6d_controlled": _safe_mean(delta_E_6d_controlled_by_seq, "delta_E_pos_rmse_mm"),
            "delta_E_rot_rmse_deg_6d_controlled": _safe_mean(delta_E_6d_controlled_by_seq, "delta_E_rot_rmse_deg"),
            **nat_r["summary_9_robots_appendix"],
        },
        "delta_G_by_sequence": delta_G_by_seq,
        "delta_E_natural_multiload": delta_E_natural_by_seq,
        "delta_E_6d_controlled": delta_E_6d_controlled_by_seq,
        "natural_R_verification": nat_r,
        "persample_exp2": ps_exp2,
    }


__all__ = [
    "EXCLUDED_TINY_ROBOT_SEQS_V12",
    "REAL_BUDGETS_V12",
    "Real3DAdapterV12",
    "RealPrediction3DV12",
    "SEQUENCE_TO_PHYSICAL_ROBOT_V12",
    "eval_real_delta_E_6d_controlled_v12",
    "eval_real_delta_E_natural_v12",
    "eval_real_delta_G_v12",
    "eval_real_natural_R_v12",
    "group_kfold_v12",
    "load_all_real_robots_v12",
    "run_real_exp1_total_and_budgets_v12",
    "run_real_exp2_single_source_v12",
    "subsample_iid_v12",
]
