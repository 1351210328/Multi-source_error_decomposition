"""V10 输入输出级 5 项架构约束验收检验套件（所有模型训练前强制通过）。

严格落实 `V10/docs/03_模型输入输出与物理信息隔离设计规范.md` 第七章：
1. 物理信息隔离静态审计（检查诊断包与神经网络签名不含禁区字段，且 G/R 诊断对外部负载严格零泄漏）；
2. 结构尺度等变性验证（约束 1：仅将观测误差乘以 alpha，验证 G/E/R 精确缩放 alpha 倍、pred_cov 缩放 alpha^2 倍）；
3. 刚体流形平移等变性验证（约束 2：在满秩刚体子空间叠加偏移，验证 G 精确平移而 E/R/pred_cov 不变）；
4. 因果负载不变性验证（约束 3：同构型不同负载查询点，验证 G 与 R 严格相等）；
5. 两档视图、非法缺失拦截与输出闭合/正定契约验证（支持 full 与 missing_obs，拦截缺少负载或名义物理的非法输入）。
"""
from __future__ import annotations

from dataclasses import fields, replace
import inspect
from pathlib import Path
import sys
from typing import Callable

import numpy as np

V10_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = V10_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
for _sub in ("geu_v5_2_1", "geu_v5_2", "geu_v5"):
    _p = str(PROJECT_ROOT / "docs" / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from geu_v5.physics import chart_exp, chart_log, pose  # noqa: E402
from src.ger_v6.data_v6 import UnifiedRequestV6  # noqa: E402
from src.models.ger_v0.public import Observation, Robot, Row  # noqa: E402
from V10.src.io.contracts import validate_prediction_v10, validate_request_v10  # noqa: E402
from V10.src.io.diagnostics import (  # noqa: E402
    EDiagnosticsV10,
    GRDiagnosticsV10,
    NeuralDiagnosticsV10,
    extract_neural_diagnostics_v10,
)
from V10.src.io.physics_engine import (  # noqa: E402
    build_physics_operators_v10,
    split_rigid_subspace_v10,
)
from V10.src.metrics.metrics_v10 import PredictionV10  # noqa: E402

# 严禁出现在可学习神经网络直接输入参数名或诊断包属性中的黑名单标识符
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


def scale_request_error_v10(req: UnifiedRequestV6, alpha: float) -> UnifiedRequestV6:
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
    obs_q = getattr(req, "obs_q_rad", None)
    if obs_q is not None:
        q_cmd = np.stack([r.q for r in req.support], axis=0)
        obs_q_scaled = q_cmd + alpha * (np.asarray(obs_q, dtype=np.float64) - q_cmd)
        return replace(req, observations=tuple(new_obs), obs_q_rad=obs_q_scaled)
    return replace(req, observations=tuple(new_obs))


def shift_request_geometry_v10(
    req: UnifiedRequestV6,
    delta_theta_g: np.ndarray,
) -> tuple[UnifiedRequestV6, np.ndarray]:
    """在微扰切空间内向支持集叠加良态主刚体子空间（Zone 1）的物理一致刚体偏移。

    - 在 missing_obs_q / missing_obs_q_rot 视图下，投影至全部良态主刚体子空间（Zone 1）；
    - 在含双编码器 obs_q_rad 的 full 视图下，额外投影至与伴随子空间 X_adj 严格正交的纯连杆+外参子空间，
      确保 obs_q_rad 保持不变时与末端位姿平移完全物理自洽（无双通道零偏矛盾）；耦合关节零偏平移由
      `shift_request_joint_zero_v10` 独立测试。
    返回 (偏移后的新请求, 查询集期望刚体精确增量 Phi_G(q*) @ delta_theta_g)。
    """
    vreq = validate_request_v10(req)
    ops = build_physics_operators_v10(vreq)
    delta_theta_g = np.asarray(delta_theta_g, dtype=np.float64).reshape(ops.d_g)

    # 仅保留良态主刚体子空间（Zone 1）分量，与各模型的双段刚体零阻尼边界严格对齐
    xg_w = ops.X_G_stacked * ops.D_metric_stacked[:, None]
    u_g, s_g, vt_g, well_rank, _ = split_rigid_subspace_v10(xg_w)
    if well_rank == 0:
        return req, np.zeros((len(req.query), 6), dtype=np.float64)

    u_well = u_g[:, :well_rank]
    s_well = s_g[:well_rank]
    vt_well = vt_g[:well_rank, :]

    if vreq.has_obs_q:
        # 在 Zone 1 内将偏移正交化至与 X_adj（关节零偏子空间）严格正交，构造纯连杆+外参刚体偏移
        xa_w = ops.X_adj_stacked * ops.D_metric_stacked[:, None]
        proj_adj = u_well.T @ xa_w  # (well_rank, 6)
        u_pa, s_pa, _ = np.linalg.svd(proj_adj, full_matrices=True)
        r_pa = int(np.sum(s_pa > (1e-8 * max(float(s_pa[0]), 1e-12)))) if len(s_pa) else 0
        c_raw = s_well * (vt_well @ delta_theta_g)  # u_well 坐标下的位移分量
        if r_pa < well_rank:
            q_link = u_pa[:, r_pa:]  # (well_rank, well_rank - r_pa)，严格满足 proj_adj.T @ q_link == 0
            c_orth = q_link @ (q_link.T @ c_raw)
            delta_ident = vt_well.T @ (c_orth / s_well)
        else:
            delta_ident = np.zeros((ops.d_g,), dtype=np.float64)
    else:
        delta_ident = vt_well.T @ (vt_well @ delta_theta_g)

    new_obs: list[Observation] = []
    for i, (row, obs) in enumerate(zip(req.support, req.observations, strict=True)):
        d_xi = ops.Phi_G_sup[i] @ delta_ident  # (6,) [mm, rad]
        if obs.orientation is not None:
            t_obs = pose(obs.position, obs.orientation)
            xi_old = chart_log(t_obs @ np.linalg.inv(row.tcp))
            t_new = chart_exp(xi_old + d_xi) @ row.tcp
            new_obs.append(Observation(position=t_new[:3, 3].copy(), orientation=t_new[:3, :3].copy()))
        else:
            d_pos_mm = ops.H_obs_blocks[i] @ d_xi  # (3,) mm
            new_obs.append(Observation(position=(obs.position + d_pos_mm * 1e-3).copy(), orientation=None))

    expected_qry_delta_g = np.einsum("qab,b->qa", ops.Phi_G_qry, delta_ident)
    return replace(req, observations=tuple(new_obs)), expected_qry_delta_g


def shift_request_joint_zero_v10(
    req: UnifiedRequestV6,
    delta_q0_rad: np.ndarray,
) -> tuple[UnifiedRequestV6, np.ndarray]:
    """在局部切空间内对含双编码器的请求同步施加耦合关节零偏平移 Delta q_0。

    物理含义：当机械臂关节标定零点偏移 Delta q_0 时，关节输出侧实测角 obs_q_rad 同步平移 +Delta q_0，
    同时末端位姿在局部切空间内同步平移 +H_i @ A_adj(q_i) @ Delta q_0。
    返回 (同步偏移后的新请求, 查询集期望刚体精确增量 A_adj(q*) @ Delta q_0)。
    """
    obs_q = getattr(req, "obs_q_rad", None)
    if obs_q is None:
        raise ValueError("shift_request_joint_zero_v10 仅适用于携带 obs_q_rad 的双编码器请求")
    vreq = validate_request_v10(req)
    ops = build_physics_operators_v10(vreq)
    dq0 = np.asarray(delta_q0_rad, dtype=np.float64).reshape(6)

    # 仅保留既在伴随算子 X_adj 下满秩可辨识、又完全落在良态主刚体子空间（Zone 1）内的关节零偏分量
    # （在 b >= 16 的 6D 场景中覆盖全部 6 轴；在极低预算 b = 8 场景中排除落入 Zone 2 病态尾部的方向）
    xg_w = ops.X_G_stacked * ops.D_metric_stacked[:, None]
    u_g, _, _, well_rank, _ = split_rigid_subspace_v10(xg_w)
    xa_w = ops.X_adj_stacked * ops.D_metric_stacked[:, None]
    _, s_a, vt_a = np.linalg.svd(xa_w, full_matrices=False)
    keep = s_a > (1e-8 * max(float(s_a[0]), 1e-12))
    v_row = vt_a[keep, :]
    dq0_ident = v_row.T @ (v_row @ dq0)

    if well_rank == 0:
        dq0_ident = np.zeros((6,), dtype=np.float64)
    else:
        u_well = u_g[:, :well_rank]
        res_adj = xa_w - u_well @ (u_well.T @ xa_w)
        # 求位于 res_adj 零空间（即完全落在 Zone 1 内）的关节零偏子空间
        _, s_res, vt_res = np.linalg.svd(res_adj, full_matrices=True)
        xa_norm = max(float(np.linalg.norm(xa_w)), 1e-12)
        in_zone1 = np.zeros((6,), dtype=bool)
        in_zone1[: len(s_res)] = s_res < (1e-6 * xa_norm)
        in_zone1[len(s_res) :] = True
        if bool(in_zone1.any()):
            v_z1 = vt_res[in_zone1, :]
            dq0_ident = v_z1.T @ (v_z1 @ dq0_ident)
        else:
            dq0_ident = np.zeros((6,), dtype=np.float64)

    new_obs: list[Observation] = []
    for i, (row, obs) in enumerate(zip(req.support, req.observations, strict=True)):
        d_xi = ops.A_adj_sup[i] @ dq0_ident  # (6,) [mm, rad]
        if obs.orientation is not None:
            t_obs = pose(obs.position, obs.orientation)
            xi_old = chart_log(t_obs @ np.linalg.inv(row.tcp))
            t_new = chart_exp(xi_old + d_xi) @ row.tcp
            new_obs.append(Observation(position=t_new[:3, 3].copy(), orientation=t_new[:3, :3].copy()))
        else:
            d_pos_mm = ops.H_obs_blocks[i] @ d_xi  # (3,) mm
            new_obs.append(Observation(position=(obs.position + d_pos_mm * 1e-3).copy(), orientation=None))

    obs_q_shifted = np.asarray(obs_q, dtype=np.float64) + dq0_ident[None, :]
    expected_qry_delta_g = np.einsum("qab,b->qa", ops.A_adj_qry, dq0_ident)
    return replace(req, observations=tuple(new_obs), obs_q_rad=obs_q_shifted), expected_qry_delta_g


def verify_blacklist_isolation(
    req: UnifiedRequestV6,
    *,
    neural_modules: tuple[object, ...] = (),
) -> dict[str, float | bool]:
    """检验 1：验证层 3 诊断包与给定神经网络子模块签名中完全不含禁区黑名单字段，且 GR 诊断对负载变化零泄漏。"""
    for cls_obj in (GRDiagnosticsV10, EDiagnosticsV10):
        fnames = {f.name for f in fields(cls_obj)}
        hit = fnames & BLACKLIST_NEURAL_INPUT_NAMES
        if hit:
            raise AssertionError(f"诊断容器 {cls_obj.__name__} 违背物理信息隔离红线，包含禁区字段: {sorted(hit)}")

    for mod in neural_modules:
        fn = getattr(mod, "forward", mod)
        sig = inspect.signature(fn)
        hit = set(sig.parameters.keys()) & BLACKLIST_NEURAL_INPUT_NAMES
        if hit:
            raise AssertionError(f"神经模块 {type(mod).__name__} 直接接收禁区参数: {sorted(hit)}")

    # 校验查询端外部负载变化对 GRDiagnosticsV10 的数值影响严格为 0.0
    # （支持集内部允许使用 (q_S, w_S) 预剥离弹性 E 以防重载机上 E 淹没 R/噪声诊断，但查询负载 w* 严禁泄漏）
    vreq0 = validate_request_v10(req)
    ops0 = build_physics_operators_v10(vreq0)
    diag0 = extract_neural_diagnostics_v10(ops0)

    shifted_qry = tuple(
        replace(r, mass=np.asarray(float(r.mass) + 40.0, dtype=np.float64), com=np.asarray(r.com, dtype=np.float64) + np.array([-0.03, 0.04, 0.06]))
        for r in req.query
    )
    req_load_alt = replace(req, query=shifted_qry)
    diag1 = extract_neural_diagnostics_v10(build_physics_operators_v10(validate_request_v10(req_load_alt)))

    max_gr_load_leak = 0.0
    for f in fields(GRDiagnosticsV10):
        v0 = getattr(diag0.gr_branch, f.name)
        v1 = getattr(diag1.gr_branch, f.name)
        if v0 is None and v1 is None:
            continue
        diff = float(np.max(np.abs(np.asarray(v0) - np.asarray(v1))))
        max_gr_load_leak = max(max_gr_load_leak, diff)
    if max_gr_load_leak != 0.0:
        raise AssertionError(f"GRDiagnosticsV10 发生查询端外部负载信息泄漏：max_diff={max_gr_load_leak:.3e}")

    return {"passed": True, "max_gr_load_leak": max_gr_load_leak}


def verify_scale_equivariance(
    predictor: Callable[[UnifiedRequestV6], PredictionV10],
    req: UnifiedRequestV6,
    *,
    alphas: tuple[float, ...] = (0.1, 3.7, 15.0),
    rtol: float = 1e-5,
) -> dict[str, float | bool]:
    """检验 2（约束 1）：验证尺度等变性 A(alpha * D_S) == (alpha*G, alpha*E, alpha*R, alpha^2*Sigma)。"""
    p0 = PredictionV10.from_legacy(predictor(req))
    validate_prediction_v10(p0, req)
    max_rel_err = 0.0

    for alpha in alphas:
        req_s = scale_request_error_v10(req, alpha)
        ps = PredictionV10.from_legacy(predictor(req_s))
        validate_prediction_v10(ps, req_s)

        for a_s, a_exp in (
            (ps.y_hat, alpha * p0.y_hat),
            (ps.g_hat, alpha * p0.g_hat),
            (ps.e_hat, alpha * p0.e_hat),
            (ps.r_hat_cond, alpha * p0.r_hat_cond),
            (ps.cov6_cond, (alpha ** 2) * p0.cov6_cond),
        ):
            denom = max(float(np.max(np.abs(a_exp))), 1e-9)
            rel = float(np.max(np.abs(a_s - a_exp))) / denom
            max_rel_err = max(max_rel_err, rel)
            if rel > rtol:
                raise AssertionError(f"尺度等变性验证失败（alpha={alpha}）：相对误差={rel:.3e} > 阈值={rtol:.3e}")

    return {"passed": True, "max_rel_err": max_rel_err}


def verify_geometric_shift_equivariance(
    predictor: Callable[[UnifiedRequestV6], PredictionV10],
    req: UnifiedRequestV6,
    *,
    seed: int = 20261218,
    shift_scale: float = 0.25,
    rtol: float = 1e-4,
) -> dict[str, float | bool]:
    """检验 3（约束 2）：验证满秩可辨识刚体子空间上的平移等变性（G 精确平移，E/R/Sigma 保持不变）。"""
    rng = np.random.default_rng(seed)
    delta_theta_g = rng.normal(0.0, shift_scale, size=(42,))
    req_sh, exp_dg = shift_request_geometry_v10(req, delta_theta_g)

    p0 = PredictionV10.from_legacy(predictor(req))
    p1 = PredictionV10.from_legacy(predictor(req_sh))
    validate_prediction_v10(p0, req)
    validate_prediction_v10(p1, req_sh)

    dg_err = float(np.max(np.abs((p1.g_hat - p0.g_hat) - exp_dg))) / max(float(np.max(np.abs(exp_dg))), 1e-9)
    e_drift = float(np.max(np.abs(p1.e_hat - p0.e_hat))) / max(float(np.max(np.abs(p0.e_hat))), float(np.max(np.abs(exp_dg))), 1e-9)
    r_drift = float(np.max(np.abs(p1.r_hat_cond - p0.r_hat_cond))) / max(float(np.max(np.abs(p0.r_hat_cond))), float(np.max(np.abs(exp_dg))), 1e-9)
    cov_drift = float(np.max(np.abs(p1.cov6_cond - p0.cov6_cond))) / max(float(np.max(np.abs(p0.cov6_cond))), 1e-9)

    max_err = max(dg_err, e_drift, r_drift, cov_drift)
    if max_err > rtol:
        raise AssertionError(
            f"刚体平移等变性验证失败：dg_err={dg_err:.3e}, e_drift={e_drift:.3e}, "
            f"r_drift={r_drift:.3e}, cov_drift={cov_drift:.3e} (阈值={rtol:.3e})"
        )

    out: dict[str, float | bool] = {
        "passed": True,
        "dg_rel_err": dg_err,
        "e_drift": e_drift,
        "r_drift": r_drift,
        "cov_drift": cov_drift,
        "joint_zero_shift_checked": False,
    }

    # 当 full 视图携带双编码器 obs_q_rad 且存在落在 Zone 1 内的可辨识关节零偏方向时，同步验收耦合关节零偏平移等变性
    vreq_chk = validate_request_v10(req)
    if vreq_chk.has_obs_q and getattr(req, "obs_q_rad", None) is not None:
        delta_q0 = rng.normal(0.0, 2e-3, size=(6,))
        req_q0, exp_dg_q0 = shift_request_joint_zero_v10(req, delta_q0)
        if float(np.max(np.abs(exp_dg_q0))) > 1e-9:
            p_q0 = PredictionV10.from_legacy(predictor(req_q0))
            validate_prediction_v10(p_q0, req_q0)

            q0_dg_err = float(np.max(np.abs((p_q0.g_hat - p0.g_hat) - exp_dg_q0))) / max(float(np.max(np.abs(exp_dg_q0))), 1e-9)
            q0_e_drift = float(np.max(np.abs(p_q0.e_hat - p0.e_hat))) / max(float(np.max(np.abs(p0.e_hat))), float(np.max(np.abs(exp_dg_q0))), 1e-9)
            q0_r_drift = float(np.max(np.abs(p_q0.r_hat_cond - p0.r_hat_cond))) / max(float(np.max(np.abs(p0.r_hat_cond))), float(np.max(np.abs(exp_dg_q0))), 1e-9)
            q0_cov_drift = float(np.max(np.abs(p_q0.cov6_cond - p0.cov6_cond))) / max(float(np.max(np.abs(p0.cov6_cond))), 1e-9)
            if max(q0_dg_err, q0_e_drift, q0_r_drift, q0_cov_drift) > rtol:
                raise AssertionError(
                    f"双编码器耦合关节零偏平移等变性验证失败：dg_err={q0_dg_err:.3e}, "
                    f"e_drift={q0_e_drift:.3e}, r_drift={q0_r_drift:.3e}, cov_drift={q0_cov_drift:.3e} (阈值={rtol:.3e})"
                )
            out.update({
                "joint_zero_shift_checked": True,
                "q0_dg_rel_err": q0_dg_err,
                "q0_e_drift": q0_e_drift,
                "q0_r_drift": q0_r_drift,
                "q0_cov_drift": q0_cov_drift,
            })

    return out


def verify_causal_load_invariance(
    predictor: Callable[[UnifiedRequestV6], PredictionV10],
    req: UnifiedRequestV6,
    *,
    atol: float = 1e-12,
) -> dict[str, float | bool]:
    """检验 4（约束 3）：验证同构型不同外部负载下 G 与 R 输出严格不变。"""
    base_rows = req.query[: min(8, len(req.query))]
    q_unique = np.stack([r.q for r in base_rows], axis=0)
    m = len(base_rows)
    rows_lo = tuple(
        replace(r, mass=np.asarray(0.0, dtype=np.float64), com=np.zeros(3, dtype=np.float64))
        for r in base_rows
    )
    rows_hi = tuple(
        replace(r, mass=np.asarray(35.0, dtype=np.float64), com=np.array([0.05, 0.03, 0.12], dtype=np.float64))
        for r in base_rows
    )
    req_pair = replace(
        req,
        query=rows_lo + rows_hi,
        query_q=q_unique,
        indices=np.concatenate((np.arange(m, dtype=int), np.arange(m, dtype=int))),
    )
    pred = PredictionV10.from_legacy(predictor(req_pair))
    validate_prediction_v10(pred, req_pair)

    g_leak = float(np.max(np.abs(pred.g_hat[:m] - pred.g_hat[m:])))
    r_cond = pred.r_hat_cond
    r_leak = float(np.max(np.abs(r_cond[:m] - r_cond[m:])))
    if g_leak > atol or r_leak > atol:
        raise AssertionError(f"因果负载不变性验证失败：G 泄漏={g_leak:.3e}，R 泄漏={r_leak:.3e}")
    return {"passed": True, "g_load_leak": g_leak, "r_load_leak": r_leak}


def verify_views_and_mandatory_rejection(
    predictor: Callable[[UnifiedRequestV6], PredictionV10],
    req_full: UnifiedRequestV6,
) -> dict[str, bool]:
    """检验 5：验证 full、missing_obs_q 与 missing_obs_q_rot 三项合法视图均正常通过，且缺失负载或名义物理时被正确拦截。"""
    # 1) 全量输入 full 视图校验
    p_full = PredictionV10.from_legacy(predictor(req_full))
    validate_prediction_v10(p_full, req_full)

    # 2a) 仅缺失实测关节角 missing_obs_q 视图校验（保留实测 3D 姿态，屏蔽 obs_q_rad）
    req_miss_q = (
        replace(req_full, view="missing_obs_q", obs_q_rad=None)
        if hasattr(req_full, "obs_q_rad")
        else replace(req_full, view="missing_obs_q")
    )
    p_miss_q = PredictionV10.from_legacy(predictor(req_miss_q))
    validate_prediction_v10(p_miss_q, req_miss_q)

    # 2b) 实测关节角与实测 3D 姿态双缺失 missing_obs_q_rot 视图校验
    obs_3d = tuple(Observation(position=o.position.copy(), orientation=None) for o in req_full.observations)
    req_miss = (
        replace(req_full, view="missing_obs_q_rot", observations=obs_3d, obs_q_rad=None)
        if hasattr(req_full, "obs_q_rad")
        else replace(req_full, view="missing_obs_q_rot", observations=obs_3d)
    )
    p_miss = PredictionV10.from_legacy(predictor(req_miss))
    validate_prediction_v10(p_miss, req_miss)

    # 3) 非法缺失负载信息（mass=None）必须被 Layer-1 校验器拦截
    bad_sup = (replace(req_full.support[0], mass=None, com=None),) + req_full.support[1:]
    req_no_load = replace(req_full, support=bad_sup)
    try:
        validate_request_v10(req_no_load)
    except ValueError:
        rejected_missing_load = True
    else:
        rejected_missing_load = False
    if not rejected_missing_load:
        raise AssertionError("层 1 输入校验未能拦截缺失负载信息（mass=None）的非法请求")

    # 4) 非法缺失名义物理信息（nominal_chain mask=0）必须被拦截
    bad_feat = req_full.robot.features.copy()
    bad_feat[188] = 0.0
    req_no_chain = replace(req_full, robot=Robot(features=bad_feat, limits=req_full.robot.limits))
    try:
        validate_request_v10(req_no_chain)
    except ValueError:
        rejected_missing_chain = True
    else:
        rejected_missing_chain = False
    if not rejected_missing_chain:
        raise AssertionError("层 1 输入校验未能拦截缺失机器人名义运动链的非法请求")

    # 5) 已废除的 no_load 视图标识必须被拦截
    req_bad_view = replace(req_full, view="no_load")
    try:
        validate_request_v10(req_bad_view)
    except ValueError:
        rejected_no_load_view = True
    else:
        rejected_no_load_view = False
    if not rejected_no_load_view:
        raise AssertionError("层 1 输入校验未能拦截已废除的 'no_load' 视图")

    return {
        "passed": True,
        "full_ok": True,
        "missing_obs_q_ok": True,
        "missing_obs_q_rot_ok": True,
        "rejected_missing_load": rejected_missing_load,
        "rejected_missing_chain": rejected_missing_chain,
        "rejected_no_load_view": rejected_no_load_view,
    }


def run_io_contract_verification_suite_v10(
    predictor: Callable[[UnifiedRequestV6], PredictionV10],
    req_full: UnifiedRequestV6,
    *,
    neural_modules: tuple[object, ...] = (),
    alphas: tuple[float, ...] = (0.1, 3.7, 15.0),
    scale_rtol: float = 1e-5,
    shift_rtol: float = 1e-4,
) -> dict[str, dict]:
    """一键运行 V10 第七章全部 5 项输入输出与架构约束验收检验。"""
    return {
        "1_blacklist_isolation": verify_blacklist_isolation(req_full, neural_modules=neural_modules),
        "2_scale_equivariance": verify_scale_equivariance(predictor, req_full, alphas=alphas, rtol=scale_rtol),
        "3_geometric_shift_equivariance": verify_geometric_shift_equivariance(predictor, req_full, rtol=shift_rtol),
        "4_causal_load_invariance": verify_causal_load_invariance(predictor, req_full),
        "5_views_and_mandatory_rejection": verify_views_and_mandatory_rejection(predictor, req_full),
    }


__all__ = [
    "BLACKLIST_NEURAL_INPUT_NAMES",
    "run_io_contract_verification_suite_v10",
    "scale_request_error_v10",
    "shift_request_geometry_v10",
    "shift_request_joint_zero_v10",
    "verify_blacklist_isolation",
    "verify_causal_load_invariance",
    "verify_geometric_shift_equivariance",
    "verify_scale_equivariance",
    "verify_views_and_mandatory_rejection",
]
