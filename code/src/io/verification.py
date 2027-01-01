"""V12 输入输出级 5 项架构约束验收检验套件（双真机视图 `pose6d` / `pos3d`，训练前强制通过）。

严格核验：
1. 物理信息隔离静态审计（诊断包与神经签名零黑名单字段，且 G/R 诊断对查询外部负载严格 `0.0` 泄漏）；
2. 结构尺度等变性验证（约束 1：仅将观测误差乘以 alpha，G/E/R 精确缩放 alpha 倍、pred_cov 缩放 alpha^2 倍）；
3. 刚体流形平移等变性验证（约束 2：在 Zone 1 刚体子空间叠加偏移，G 精确平移而 E/R/pred_cov 不变）；
4. 因果负载不变性验证（约束 3：同构型不同负载查询点，G 与 R 严格相等）；
5. 双视图（pose6d / pos3d）、非法缺失拦截与输出代数闭合/正定契约验证。
"""
from __future__ import annotations

from dataclasses import fields, replace
import inspect
from pathlib import Path
import sys
from typing import Callable

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.core.kinematics import chart_exp, chart_log, pose  # noqa: E402
from src.core.types import Observation, UnifiedRequestV12  # noqa: E402
from src.io.contracts import validate_prediction_v12, validate_request_v12  # noqa: E402
from src.io.diagnostics import (  # noqa: E402
    EDiagnosticsV12,
    GRDiagnosticsV12,
    extract_neural_diagnostics_v12,
)
from src.io.physics_engine import (  # noqa: E402
    build_physics_operators_v12,
    split_rigid_subspace_v12,
)
from src.metrics.metrics_v12 import PredictionV12  # noqa: E402

BLACKLIST_NEURAL_INPUT_NAMES: frozenset[str] = frozenset({
    "robot",
    "robot_features",
    "nominal_chain",
    "link_mass_kg",
    "link_com_body_m",
    "payload_rating_kg",
    "mass_kg",
    "mass_sup_kg",
    "mass_qry_kg",
    "y_obs",
    "y_obs_stacked",
    "y_obs_dense",
    "obs_pos",
    "s0",
    "s0_g_only",
    "theta_G_init",
    "theta_E_init",
    "phys_mean",
    "phys_chol",
    "r_mean_sd",
    "r_arrival_sd",
    "denom_nm",
    "arm_length_m",
})


def scale_request_error_v12(req: UnifiedRequestV12, alpha: float) -> UnifiedRequestV12:
    """保持机械臂尺寸、质量、关节角与负载严格不变，仅将支持集观测误差在左坐标卡内缩放 alpha 倍。"""
    alpha = float(alpha)
    if alpha <= 0.0:
        raise ValueError(f"尺度因子 alpha 必须严格为正，实际为 {alpha}")
    new_obs: list[Observation] = []
    for row, obs in zip(req.support, req.observations, strict=True):
        if obs.orientation is not None:
            t_obs = pose(obs.position, obs.orientation)
            xi = chart_log(t_obs @ np.linalg.inv(row.tcp))
            t_scaled = chart_exp(alpha * xi) @ row.tcp
            new_obs.append(Observation(position=t_scaled[:3, 3].copy(), orientation=t_scaled[:3, :3].copy()))
        else:
            dp_m = obs.position - row.tcp[:3, 3]
            new_obs.append(Observation(position=(row.tcp[:3, 3] + alpha * dp_m).copy(), orientation=None))
    return replace(req, observations=tuple(new_obs))


def shift_request_geometry_v12(
    req: UnifiedRequestV12,
    delta_theta_g: np.ndarray,
) -> tuple[UnifiedRequestV12, np.ndarray]:
    """在微扰切空间内向支持集叠加良态主刚体子空间（Zone 1）的物理一致刚体偏移。"""
    vreq = validate_request_v12(req)
    ops = build_physics_operators_v12(vreq)
    delta_theta_g = np.asarray(delta_theta_g, dtype=np.float64).reshape(ops.d_g)

    xg_w = ops.X_G_stacked * ops.D_metric_stacked[:, None]
    _, _, vt_g, well_rank, _ = split_rigid_subspace_v12(xg_w)
    if well_rank == 0:
        return req, np.zeros((len(req.query), 6), dtype=np.float64)

    vt_well = vt_g[:well_rank, :]
    delta_ident = vt_well.T @ (vt_well @ delta_theta_g)

    new_obs: list[Observation] = []
    for i, (row, obs) in enumerate(zip(req.support, req.observations, strict=True)):
        d_xi = ops.Phi_G_sup[i] @ delta_ident
        if obs.orientation is not None:
            t_obs = pose(obs.position, obs.orientation)
            xi_old = chart_log(t_obs @ np.linalg.inv(row.tcp))
            t_new = chart_exp(xi_old + d_xi) @ row.tcp
            new_obs.append(Observation(position=t_new[:3, 3].copy(), orientation=t_new[:3, :3].copy()))
        else:
            d_pos_mm = ops.H_obs_blocks[i] @ d_xi
            new_obs.append(Observation(position=(obs.position + d_pos_mm * 1e-3).copy(), orientation=None))

    expected_qry_delta_g = np.einsum("qab,b->qa", ops.Phi_G_qry, delta_ident)
    return replace(req, observations=tuple(new_obs)), expected_qry_delta_g


def verify_blacklist_isolation(
    req: UnifiedRequestV12,
    *,
    neural_modules: tuple[object, ...] = (),
) -> dict[str, float | bool]:
    """检验 1：验证层 3 诊断包与给定神经网络子模块签名不含禁区黑名单字段，且 GR 诊断对查询负载零泄漏。"""
    for cls_obj in (GRDiagnosticsV12, EDiagnosticsV12):
        fnames = {f.name for f in fields(cls_obj)}
        hit = fnames & BLACKLIST_NEURAL_INPUT_NAMES
        if hit:
            raise AssertionError(f"诊断容器 {cls_obj.__name__} 违背物理信息隔离红线: {sorted(hit)}")

    for mod in neural_modules:
        fn = getattr(mod, "forward", mod)
        sig = inspect.signature(fn)
        hit = set(sig.parameters.keys()) & BLACKLIST_NEURAL_INPUT_NAMES
        if hit:
            raise AssertionError(f"神经模块 {type(mod).__name__} 直接接收禁区参数: {sorted(hit)}")

    diag0 = extract_neural_diagnostics_v12(build_physics_operators_v12(validate_request_v12(req)))
    shifted_qry = tuple(
        replace(
            r,
            mass=np.asarray(float(r.mass) + 40.0, dtype=np.float64),
            com=np.asarray(r.com, dtype=np.float64) + np.array([-0.03, 0.04, 0.06]),
        )
        for r in req.query
    )
    diag1 = extract_neural_diagnostics_v12(build_physics_operators_v12(validate_request_v12(replace(req, query=shifted_qry))))

    max_gr_load_leak = 0.0
    for f in fields(GRDiagnosticsV12):
        v0 = getattr(diag0.gr_branch, f.name)
        v1 = getattr(diag1.gr_branch, f.name)
        if v0 is None and v1 is None:
            continue
        diff = float(np.max(np.abs(np.asarray(v0) - np.asarray(v1))))
        max_gr_load_leak = max(max_gr_load_leak, diff)
    if max_gr_load_leak != 0.0:
        raise AssertionError(f"GRDiagnosticsV12 发生查询端外部负载信息泄漏: max_diff={max_gr_load_leak:.3e}")

    return {"passed": True, "max_gr_load_leak": max_gr_load_leak}


def verify_scale_equivariance(
    predictor: Callable[[UnifiedRequestV12], PredictionV12],
    req: UnifiedRequestV12,
    *,
    alphas: tuple[float, ...] = (0.37, 2.85),
    rtol: float = 1e-10,
    atol: float = 1e-10,
) -> dict[str, float | bool]:
    """检验 2（约束 1）：验证尺度等变性（y/G/E/R 精确缩放 alpha 倍、pred_cov 缩放 alpha^2 倍）。"""
    base = PredictionV12.from_legacy(predictor(req))
    validate_prediction_v12(base, req)
    max_mean_err = 0.0
    max_cov_err = 0.0
    for a in alphas:
        req_a = scale_request_error_v12(req, a)
        pa = PredictionV12.from_legacy(predictor(req_a))
        validate_prediction_v12(pa, req_a)
        for name in ("y_hat", "g_hat", "e_hat", "r_hat_cond"):
            v0 = getattr(base, name)
            va = getattr(pa, name)
            scale = max(1.0, float(np.max(np.abs(a * v0))))
            max_mean_err = max(max_mean_err, float(np.max(np.abs(va - a * v0))) / scale)
        c0 = base.cov6_cond
        ca = pa.cov6_cond
        c_scale = max(1.0, float(np.max(np.abs((a ** 2) * c0))))
        max_cov_err = max(max_cov_err, float(np.max(np.abs(ca - (a ** 2) * c0))) / c_scale)

    passed = bool(max_mean_err <= max(rtol, atol) and max_cov_err <= max(rtol, atol))
    if not passed:
        raise AssertionError(f"尺度等变性检验失败: max_mean_err={max_mean_err:.3e}, max_cov_err={max_cov_err:.3e}")
    return {"passed": True, "max_mean_rel_err": max_mean_err, "max_cov_rel_err": max_cov_err}


def verify_geometry_translation_equivariance(
    predictor: Callable[[UnifiedRequestV12], PredictionV12],
    req: UnifiedRequestV12,
    *,
    seed: int = 721,
    rtol: float = 1e-10,
    atol: float = 1e-10,
) -> dict[str, float | bool]:
    """检验 3（约束 2）：验证 Zone-1 刚体平移等变性（G 精确平移，E/R/pred_cov 严格不变）。"""
    rng = np.random.default_rng(seed)
    delta_theta = rng.normal(0.0, 1e-4, size=42)
    req_s, exp_dg = shift_request_geometry_v12(req, delta_theta)
    p0 = PredictionV12.from_legacy(predictor(req))
    ps = PredictionV12.from_legacy(predictor(req_s))
    validate_prediction_v12(ps, req_s)

    dg_scale = max(1.0, float(np.max(np.abs(p0.g_hat + exp_dg))))
    err_g = float(np.max(np.abs((ps.g_hat - p0.g_hat) - exp_dg))) / dg_scale
    err_e = float(np.max(np.abs(ps.e_hat - p0.e_hat))) / max(1.0, float(np.max(np.abs(p0.e_hat))))
    err_r = float(np.max(np.abs(ps.r_hat_cond - p0.r_hat_cond))) / max(1.0, float(np.max(np.abs(p0.r_hat_cond))))
    err_c = float(np.max(np.abs(ps.cov6_cond - p0.cov6_cond))) / max(1.0, float(np.max(np.abs(p0.cov6_cond))))
    max_err = max(err_g, err_e, err_r, err_c)
    if max_err > max(rtol, atol):
        raise AssertionError(
            f"刚体平移等变性检验失败: err_g={err_g:.3e}, err_e={err_e:.3e}, err_r={err_r:.3e}, err_c={err_c:.3e}"
        )
    return {"passed": True, "err_g": err_g, "err_e": err_e, "err_r": err_r, "err_cov": err_c}


def verify_causal_load_invariance(
    predictor: Callable[[UnifiedRequestV12], PredictionV12],
    req: UnifiedRequestV12,
    *,
    tol: float = 1e-11,
) -> dict[str, float | bool]:
    """检验 4（约束 3）：验证同构型不同负载查询点下 G 与 R 严格相等。"""
    p = PredictionV12.from_legacy(predictor(req))
    max_g_diff = 0.0
    max_r_diff = 0.0
    r_c = p.r_hat_cond
    for cfg_id in np.unique(req.indices):
        rows = np.where(req.indices == cfg_id)[0]
        if len(rows) < 2:
            continue
        max_g_diff = max(max_g_diff, float(np.max(np.abs(p.g_hat[rows] - p.g_hat[rows[0]]))))
        max_r_diff = max(max_r_diff, float(np.max(np.abs(r_c[rows] - r_c[rows[0]]))))
    if max(max_g_diff, max_r_diff) > tol:
        raise AssertionError(f"因果负载不变性检验失败: max_g_diff={max_g_diff:.3e}, max_r_diff={max_r_diff:.3e}")
    return {"passed": True, "max_g_diff": max_g_diff, "max_r_diff": max_r_diff}


def verify_views_and_rejection_contracts(req_pose6d: UnifiedRequestV12) -> dict[str, bool]:
    """检验 5：验证双视图合法性、拒绝非法缺失负载与拒绝非法视图 `full`。"""
    validate_request_v12(req_pose6d)
    bad_load = replace(req_pose6d, support=(replace(req_pose6d.support[0], mass=None),) + req_pose6d.support[1:])
    rejected_load = False
    try:
        validate_request_v12(bad_load)
    except ValueError:
        rejected_load = True

    rejected_full = False
    try:
        validate_request_v12(replace(req_pose6d, view="full"))
    except ValueError:
        rejected_full = True

    if not (rejected_load and rejected_full):
        raise AssertionError(f"非法输入拦截失败: rejected_load={rejected_load}, rejected_full={rejected_full}")
    return {"passed": True, "rejected_missing_load": rejected_load, "rejected_legacy_full_view": rejected_full}


def run_full_contract_audit_v12(
    predictor: Callable[[UnifiedRequestV12], PredictionV12],
    req_pose6d: UnifiedRequestV12,
    req_pos3d: UnifiedRequestV12,
    *,
    neural_modules: tuple[object, ...] = (),
    tol: float = 1e-10,
) -> dict[str, dict]:
    """一次性在双真机视图（pose6d + pos3d）上执行全部 5 项物理对称与隔离契约硬核审计。"""
    report: dict[str, dict] = {}
    for name, req in (("pose6d", req_pose6d), ("pos3d", req_pos3d)):
        report[name] = {
            "isolation": verify_blacklist_isolation(req, neural_modules=neural_modules),
            "scale_equiv": verify_scale_equivariance(predictor, req, rtol=tol, atol=tol),
            "geom_shift_equiv": verify_geometry_translation_equivariance(predictor, req, rtol=tol, atol=tol),
            "causal_load_inv": verify_causal_load_invariance(predictor, req, tol=tol),
        }
    report["rejection_contracts"] = verify_views_and_rejection_contracts(req_pose6d)
    return report


__all__ = [
    "BLACKLIST_NEURAL_INPUT_NAMES",
    "run_full_contract_audit_v12",
    "scale_request_error_v12",
    "shift_request_geometry_v12",
    "verify_blacklist_isolation",
    "verify_causal_load_invariance",
    "verify_geometry_translation_equivariance",
    "verify_scale_equivariance",
    "verify_views_and_rejection_contracts",
]
