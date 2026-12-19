"""V10 输入输出契约、零参数物理引擎、无量纲诊断隔离墙与 5 项架构约束全量自检测试。

逐条对照 `V10/docs/03_模型输入输出与物理信息隔离设计规范.md` 进行代码级审查验证。
"""
from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
for _sub in ("geu_v5_2_1", "geu_v5_2", "geu_v5"):
    _p = str(PROJECT_ROOT / "docs" / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from geu_v5.physics import chart_exp  # noqa: E402
from src.ger_v6.data_v6 import UnifiedRequestV6  # noqa: E402
from src.ger_v6.real_robots_v6 import (  # noqa: E402
    _build_kr300_chain,
    _chain_fk_all,
    _chain_to_public_robot,
)
from src.models.ger_v0.public import Observation, Robot, Row  # noqa: E402
from V10.src.dataset.loader import UnifiedRequestV10, build_request_v10  # noqa: E402
from V10.src.io import (  # noqa: E402
    EDiagnosticsV10,
    GRDiagnosticsV10,
    build_physics_operators_v10,
    compute_hybrid_joint_distance_matrix_v10,
    extract_neural_diagnostics_v10,
    left_chart_to_tcp_centered_np,
    run_io_contract_verification_suite_v10,
    scale_request_error_v10,
    shift_request_geometry_v10,
    shift_request_joint_zero_v10,
    split_rigid_subspace_v10,
    tcp_centered_to_left_chart_np,
    validate_prediction_v10,
    validate_request_v10,
)
from V10.src.metrics.metrics_v10 import PredictionV10  # noqa: E402


def _make_synthetic_request(
    *,
    b: int = 64,
    m_qry: int = 16,
    view: str = "full",
    multiload: bool = True,
    seed: int = 20261218,
) -> UnifiedRequestV6:
    """基于真实 KR300 运动学链构造满足物理一致性的标准测试请求。"""
    rng = np.random.default_rng(seed)
    pre, post, axes, flange, limits = _build_kr300_chain()
    pub = _chain_to_public_robot(pre, post, axes, flange, limits, total_mass_kg=1120.0, payload_rating_kg=300.0)
    robot = Robot.from_public(pub)

    q_sup = rng.uniform(limits[:, 0] + 0.25, limits[:, 1] - 0.25, size=(b, 6))
    q_qry = rng.uniform(limits[:, 0] + 0.25, limits[:, 1] - 0.25, size=(m_qry, 6))
    nom_sup = _chain_fk_all(q_sup, pre, axes, post, flange)
    nom_qry = _chain_fk_all(q_qry, pre, axes, post, flange)

    if multiload:
        load_levels = np.array([0.0, 40.0, 120.0], dtype=np.float64)
        mass_sup = rng.choice(load_levels, size=b)
        mass_qry = rng.choice(load_levels, size=m_qry)
        com_sup = np.where(mass_sup[:, None] > 0.0, np.array([[0.15, -0.04, 0.06]]), np.zeros((1, 3)))
        com_qry = np.where(mass_qry[:, None] > 0.0, np.array([[0.15, -0.04, 0.06]]), np.zeros((1, 3)))
    else:
        mass_sup = np.zeros(b, dtype=np.float64)
        mass_qry = np.zeros(m_qry, dtype=np.float64)
        com_sup = np.zeros((b, 3), dtype=np.float64)
        com_qry = np.zeros((m_qry, 3), dtype=np.float64)

    # 注入小量级真实物理误差（mm 级平移 + mrad 级姿态）
    xi_err = np.column_stack((
        rng.normal(0.0, 1.5, size=(b, 3)),
        rng.normal(0.0, 1.2e-3, size=(b, 3)),
    ))
    t_obs = chart_exp(xi_err) @ nom_sup

    sup_rows = tuple(
        Row(q=q_sup[i], tcp=nom_sup[i], flange=nom_sup[i], mass=np.asarray(mass_sup[i]), com=com_sup[i])
        for i in range(b)
    )
    qry_rows = tuple(
        Row(q=q_qry[i], tcp=nom_qry[i], flange=nom_qry[i], mass=np.asarray(mass_qry[i]), com=com_qry[i])
        for i in range(m_qry)
    )
    obs_rows = tuple(
        Observation(
            position=t_obs[i, :3, 3].copy(),
            orientation=t_obs[i, :3, :3].copy() if view == "full" else None,
        )
        for i in range(b)
    )
    return UnifiedRequestV6(
        support_budget=b,
        view=view,
        robot=robot,
        support=sup_rows,
        observations=obs_rows,
        query=qry_rows,
        indices=np.arange(m_qry, dtype=int),
        query_q=q_qry.copy(),
    )


class _ToyIsolatedAnalyzerNet(nn.Module):
    """用于验证物理隔离签名审计与可微无量纲判决的极简测试模块（仅接收隔离诊断包）。"""

    def __init__(self) -> None:
        super().__init__()
        self.gr_head = nn.Linear(6, 2, bias=False)
        self.e_head = nn.Linear(4, 1, bias=False)

    def forward(self, gr_diag: GRDiagnosticsV10, e_diag: EDiagnosticsV10) -> tuple[float, float, float]:
        bv = torch.as_tensor(gr_diag.budget_visibility_vec, dtype=torch.float64)
        enc_stat = (
            float(np.mean(np.abs(gr_diag.dq_enc_norm)))
            if gr_diag.dq_enc_norm is not None
            else 0.0
        )
        gr_in = torch.cat((bv, torch.tensor([enc_stat], dtype=torch.float64)), dim=0)
        le = torch.as_tensor(e_diag.load_excitation_vec, dtype=torch.float64)
        out_gr = torch.sigmoid(self.gr_head(gr_in.float())).double()
        out_e = torch.sigmoid(self.e_head(le.float())).double()
        # 仅返回无量纲相对参数：(核平滑尺度, R 相对信噪比, E 相对阻尼系数)
        ell = float(0.2 + 0.6 * out_gr[0].item())
        eta_r = float(0.05 + 0.25 * out_gr[1].item())
        lam_e = float(0.02 + 0.15 * out_e[0].item())
        return ell, eta_r, lam_e


class _ReferenceIsolatedPredictorV10:
    """严格遵循 V10 五段式隔离数据流的参考位置-尺度无信息隔离预测器（仅用于验证 I/O 验收套件闭环）。"""

    def __init__(self) -> None:
        self.analyzer = _ToyIsolatedAnalyzerNet()

    def __call__(self, req: UnifiedRequestV6) -> PredictionV10:
        # 层 1：强制输入校验
        vreq = validate_request_v10(req)
        # 层 2：零学习参数解析物理引擎
        ops = build_physics_operators_v10(vreq, include_offaxis_18=False)
        # 层 3：物理信息隔离墙 -> 四大类无量纲关系诊断量
        diag = extract_neural_diagnostics_v10(ops)
        # 层 4：神经网络仅吃无量纲诊断包，输出无量纲分析判决
        ell, eta_r, lam_e = self.analyzer(diag.gr_branch, diag.e_branch)

        # 层 5：在均衡度量下利用解析误差对照残差与在线尺度 s0 合成严格满足全部架构约束的输出
        w_d = ops.D_metric_stacked
        xg_w = ops.X_G_stacked * w_d[:, None]
        xe_w = ops.X_E_stacked * w_d[:, None]
        y_w = ops.y_obs_stacked * w_d
        s0 = diag.scale_anchor.s0

        # 1) 在刚体误差对照子空间中辨识弹性参数 theta_E（严格不受刚体平移影响、严格 1-齐次缩放）
        u_g, s_g, vt_g = np.linalg.svd(xg_w, full_matrices=False)
        r_g = diag.scale_anchor.active_g_rank
        if r_g > 0:
            u_act = u_g[:, :r_g]
            xe_perp = xe_w - u_act @ (u_act.T @ xe_w)
            y_perp = y_w - u_act @ (u_act.T @ y_w)
        else:
            xe_perp = xe_w
            y_perp = y_w

        gram_e = xe_perp.T @ xe_perp
        tr_e = max(float(np.trace(gram_e)) / max(ops.d_e, 1), 1e-12)
        theta_e = np.linalg.solve(gram_e + (lam_e * tr_e) * np.eye(ops.d_e), xe_perp.T @ y_perp)
        theta_e = np.maximum(theta_e, 0.0)  # 被动非负柔顺锥投影

        # 2) 条件刚体参数 theta_G = theta_G_init - G_pinv @ (X_E @ theta_E)，确保对 Delta_theta_G 精确平移
        if r_g > 0:
            y_minus_e = y_w - xe_w @ theta_e
            theta_g = vt_g[:r_g, :].T @ ((u_g[:, :r_g].T @ y_minus_e) / s_g[:r_g])
        else:
            theta_g = np.zeros((ops.d_g,), dtype=np.float64)

        # 3) 剥离 G 与 E 后的无负载依赖残差，通过值线性核权重插值至查询唯一构型
        res_ge_w = y_w - xg_w @ theta_g - xe_w @ theta_e
        u_inv = diag.gr_branch.sup_unique_inv
        u_cnt = len(diag.gr_branch.u_sup_unique)
        res_u_6 = np.zeros((u_cnt, 6), dtype=np.float64)
        cnt_u = np.zeros((u_cnt, 1), dtype=np.float64)
        for i, (st, ed) in enumerate(ops.row_slices):
            k_i = ed - st
            # 3D 观测仅填充位置通道，经度量逆权重还原回 [mm, rad]
            vec6 = np.zeros(6, dtype=np.float64)
            vec6[:k_i] = res_ge_w[st:ed] / (1.0 if k_i == 3 else w_d[st:ed])
            res_u_6[u_inv[i]] += vec6
            cnt_u[u_inv[i]] += 1.0
        res_u_6 /= np.maximum(cnt_u, 1.0)

        # 查询构型到支持唯一构型的关节环面核相似度（仅依赖构型 u，严格与负载无关）
        dq_qm = diag.gr_branch.u_qry_unique[:, None, :] - diag.gr_branch.u_sup_unique[None, :, :]
        dist2 = np.sum(dq_qm ** 2, axis=-1)
        w_kern = np.exp(-0.5 * dist2 / (ell ** 2))
        w_norm = w_kern / (np.sum(w_kern, axis=-1, keepdims=True) + 1e-12)
        r_mean_cfg = (eta_r / (1.0 + eta_r)) * (w_norm @ res_u_6)  # (M_cfg, 6)

        g_hat = np.einsum("qab,b->qa", ops.Phi_G_qry, theta_g)
        e_hat = np.einsum("qab,b->qa", ops.Phi_E_qry, theta_e)
        r_cond = r_mean_cfg[ops.query_indices]
        y_hat = g_hat + e_hat + r_cond

        # 4) 在线尺度 s0^2 定标的对称正定 6D 协方差（随查询局部混合拓扑稀疏度自适应放宽）
        knn_d = np.mean(diag.gr_branch.qry_knn_hybrid_dist, axis=-1)  # (M_cfg,)
        base_diag = np.array([1.0, 1.0, 1.0, 1e-6, 1e-6, 1e-6], dtype=np.float64)
        cov_cfg = (s0 ** 2) * (1.0 + knn_d)[:, None, None] * np.diag(base_diag)[None, :, :]
        cov_cond = cov_cfg[ops.query_indices]

        pred = PredictionV10(
            y_hat=y_hat,
            g_hat=g_hat,
            e_hat=e_hat,
            r_mean=r_mean_cfg,
            config_indices=ops.query_indices,
            pred_cov=cov_cond,
        )
        validate_prediction_v10(pred, req)
        return pred


def test_1_layer1_mandatory_and_missing_contracts() -> None:
    req_full = _make_synthetic_request(b=32, m_qry=12, view="full", multiload=True)
    obs_q = np.stack([r.q for r in req_full.support], axis=0) + 1e-4
    v_full = validate_request_v10(req_full, obs_q_rad=obs_q)
    assert v_full.canonical_view == "full" and v_full.has_obs_rot and v_full.has_obs_q

    req_miss_q = replace(req_full, view="missing_obs_q")
    v_miss_q = validate_request_v10(req_miss_q, obs_q_rad=obs_q)
    assert v_miss_q.canonical_view == "missing_obs_q" and v_miss_q.has_obs_rot and (not v_miss_q.has_obs_q)

    req_miss = _make_synthetic_request(b=32, m_qry=12, view="missing_obs_q_rot", multiload=False)
    v_miss = validate_request_v10(req_miss)
    assert v_miss.canonical_view == "missing_obs_q_rot" and (not v_miss.has_obs_rot) and (not v_miss.has_obs_q)
    assert np.all(v_miss.mass_sup == 0.0) and np.all(v_miss.com_sup == 0.0)

    # 校验缺失实测姿态却声明 full 视图必须被拦截
    bad_full = replace(req_miss, view="full")
    try:
        validate_request_v10(bad_full)
        raise AssertionError("full 视图缺失实测 3D 姿态应当报错")
    except ValueError:
        pass

    # 校验缺少连杆质量时必须被拦截
    f_bad = req_full.robot.features.copy()
    f_bad[208] = 0.0
    try:
        validate_request_v10(replace(req_full, robot=Robot(f_bad, req_full.robot.limits)))
        raise AssertionError("缺失 link_mass_kg 应当报错")
    except ValueError:
        pass
    # 校验通过 UnifiedRequestV10 自动透传 obs_q_rad（仅 full 保留，missing_obs_q 与 missing_obs_q_rot 强制置 None）
    req_v10_full = build_request_v10(req_full, view="full", obs_q_sup=obs_q)
    assert isinstance(req_v10_full, UnifiedRequestV10)
    assert validate_request_v10(req_v10_full).has_obs_q is True
    req_v10_mq = build_request_v10(req_full, view="missing_obs_q", obs_q_sup=obs_q)
    assert req_v10_mq.obs_q_rad is None and validate_request_v10(req_v10_mq).has_obs_q is False
    # 校验带 obs_q_rad 的请求在尺度等变缩放下保持严格同步缩放
    req_v10_scaled = scale_request_error_v10(req_v10_full, 4.0)
    q_cmd_s = np.stack([r.q for r in req_full.support], axis=0)
    assert np.allclose(req_v10_scaled.obs_q_rad - q_cmd_s, 4.0 * (obs_q - q_cmd_s), atol=1e-14)
    print("[PASS] Test 1: 层 1 强制输入契约与三项视图校验（full / missing_obs_q / missing_obs_q_rot / 非法缺失拦截）")


def test_2_layer2_zero_param_physics_engine() -> None:
    req_full = _make_synthetic_request(b=32, m_qry=10, view="full", multiload=True)
    vreq = validate_request_v10(req_full)
    ops6 = build_physics_operators_v10(vreq, include_offaxis_18=False)
    ops18 = build_physics_operators_v10(vreq, include_offaxis_18=True)
    assert ops6.Phi_G_sup.shape == (32, 6, 42) and ops6.Phi_E_sup.shape == (32, 6, 6)
    assert ops6.Phi_E_odd_sup.shape == (32, 6, 6) and ops6.X_E_odd_stacked.shape == (192, 6)
    assert ops18.Phi_E_sup.shape == (32, 6, 18) and ops18.A_adj_sup.shape == (32, 6, 6)
    assert ops6.y_obs_dense is not None and ops6.y_obs_dense.shape == (32, 6)
    assert not hasattr(ops6, "robot"), "PhysicsOperatorsV10 严禁挂载 Robot 静态档案对象"

    req_3d = _make_synthetic_request(b=24, m_qry=8, view="no_orientation", multiload=True)
    ops_3d = build_physics_operators_v10(validate_request_v10(req_3d))
    assert ops_3d.all_obs_3d and ops_3d.y_obs_dense is not None and ops_3d.y_obs_dense.shape == (24, 3)
    assert ops_3d.H_obs_dense is not None and ops_3d.H_obs_dense.shape == (24, 3, 6)

    # 验证左坐标卡 <-> TCP 中心坐标系精确线性双射，及双段刚体切分在 b=8 低预算下的自由度保底
    xi_rt = tcp_centered_to_left_chart_np(
        left_chart_to_tcp_centered_np(ops6.y_obs_dense, ops6.p_nom_sup_m), ops6.p_nom_sup_m
    )
    assert np.allclose(xi_rt, ops6.y_obs_dense, atol=1e-12)
    req_b8 = _make_synthetic_request(b=8, m_qry=8, view="no_orientation", multiload=True, seed=888)
    ops_b8 = build_physics_operators_v10(validate_request_v10(req_b8))
    _, _, _, well_b8, valid_b8 = split_rigid_subspace_v10(ops_b8.X_G_stacked * ops_b8.D_metric_stacked[:, None])
    assert well_b8 <= len(ops_b8.y_obs_stacked) // 2 and well_b8 < valid_b8
    print("[PASS] Test 2: 层 2 零参数解析物理引擎（6D/18D 柔顺、TCP 双射、双段刚体切分与静态信息隔离）")


def test_3_layer3_diagnostics_invariance_and_budgets() -> None:
    # 1) 全预算兼容性（含极少样本 b=8 的 3D 欠定情形）
    for view in ("full", "no_orientation"):
        for b in (8, 16, 64, 128):
            req = _make_synthetic_request(b=b, m_qry=12, view=view, multiload=True, seed=100 + b)
            diag = extract_neural_diagnostics_v10(build_physics_operators_v10(validate_request_v10(req)))
            assert np.isfinite(diag.scale_anchor.s0) and diag.scale_anchor.s0 > 0.0
            assert np.allclose(diag.gr_branch.band_power_ratio.sum(axis=-1), 1.0, atol=1e-10)
            assert np.all((diag.gr_branch.leverage_G_sup >= 0.0) & (diag.gr_branch.leverage_G_sup <= 1.0))
            assert np.all(np.isfinite(diag.e_branch.tau_tilde_sup))

    # 2) 严格尺度不变性（含双编码器 obs_q_rad：alpha 缩放下 GR/E 诊断包不变，s0/theta_G_init 精确缩放 alpha 倍）
    req0_base = _make_synthetic_request(b=64, m_qry=12, view="full", multiload=True, seed=2026)
    rng_q = np.random.default_rng(20260)
    q0_sup = np.stack([r.q for r in req0_base.support], axis=0)
    obs_q0 = q0_sup + rng_q.normal(0.0, 2e-3, size=(1, 6)) + rng_q.normal(0.0, 4e-4, size=q0_sup.shape)
    req0 = build_request_v10(req0_base, view="full", obs_q_sup=obs_q0)
    d0 = extract_neural_diagnostics_v10(build_physics_operators_v10(validate_request_v10(req0)))
    assert d0.gr_branch.dq_enc_norm is not None
    assert np.allclose(np.mean(d0.gr_branch.dq_enc_norm, axis=0), 0.0, atol=1e-12)
    for alpha in (0.1, 3.7, 15.0):
        req_a = scale_request_error_v10(req0, alpha)
        da = extract_neural_diagnostics_v10(build_physics_operators_v10(validate_request_v10(req_a)))
        for branch_name in ("gr_branch", "e_branch"):
            b0 = getattr(d0, branch_name)
            ba = getattr(da, branch_name)
            for f in fields(type(b0)):
                v0, va = getattr(b0, f.name), getattr(ba, f.name)
                if v0 is None:
                    continue
                diff = float(np.max(np.abs(np.asarray(va) - np.asarray(v0))))
                assert diff < 1e-8, f"尺度不变性受损: {branch_name}.{f.name} alpha={alpha} diff={diff:.3e}"
        rel_s0 = abs(da.scale_anchor.s0 - alpha * d0.scale_anchor.s0) / (alpha * d0.scale_anchor.s0)
        rel_tg = float(np.max(np.abs(da.scale_anchor.theta_G_init - alpha * d0.scale_anchor.theta_G_init))) / max(
            float(np.max(np.abs(alpha * d0.scale_anchor.theta_G_init))), 1e-9
        )
        assert rel_s0 < 1e-8 and rel_tg < 1e-8, f"尺度锚点缩放偏差: rel_s0={rel_s0:.3e}, rel_tg={rel_tg:.3e}"

    # 3) 严格刚体平移不变性（含 full 视图下与 X_adj 正交的纯连杆/外参偏移 + 耦合关节零偏 Delta q_0 偏移）
    rng = np.random.default_rng(77)
    req_sh_link, _ = shift_request_geometry_v10(req0, rng.normal(0.0, 0.25, size=42))
    ops0_full = build_physics_operators_v10(validate_request_v10(req0))
    ops_sh_link = build_physics_operators_v10(validate_request_v10(req_sh_link))
    dy_link_w = (ops_sh_link.y_obs_stacked - ops0_full.y_obs_stacked) * ops0_full.D_metric_stacked
    xa_w0 = ops0_full.X_adj_stacked * ops0_full.D_metric_stacked[:, None]
    adj_orth_err = float(np.max(np.abs(xa_w0.T @ dy_link_w))) / max(float(np.linalg.norm(xa_w0) * np.linalg.norm(dy_link_w)), 1e-12)
    assert adj_orth_err < 1e-10, f"full 视图纯连杆/外参偏移未与关节零偏子空间正交: {adj_orth_err:.3e}"
    for req_sh, tag in (
        (req_sh_link, "42D 纯连杆外参刚体偏移"),
        (shift_request_joint_zero_v10(req0, rng.normal(0.0, 3e-3, size=6))[0], "双编码器耦合关节零偏"),
    ):
        d_sh = extract_neural_diagnostics_v10(build_physics_operators_v10(validate_request_v10(req_sh)))
        for branch_name in ("gr_branch", "e_branch"):
            b0 = getattr(d0, branch_name)
            b1 = getattr(d_sh, branch_name)
            for f in fields(type(b0)):
                v0, v1 = getattr(b0, f.name), getattr(b1, f.name)
                if v0 is None:
                    continue
                diff = float(np.max(np.abs(np.asarray(v1) - np.asarray(v0))))
                assert diff < 1e-7, f"{tag}不变性受损: {branch_name}.{f.name} diff={diff:.3e}"
        rel_s0_sh = abs(d_sh.scale_anchor.s0 - d0.scale_anchor.s0) / d0.scale_anchor.s0
        assert rel_s0_sh < 1e-7, f"{tag}导致 s0 漂移: {rel_s0_sh:.3e}"

    # 4) 验证重载主导弹性信号下，支持集非负弹性预剥离有效降低 E 对 GRDiagnosticsV10 的淹没
    theta_e_heavy = np.array([25.0, 40.0, 35.0, 15.0, 15.0, 10.0], dtype=np.float64)
    y_heavy_e = np.einsum("nab,b->na", ops0_full.Phi_E_sup, theta_e_heavy)
    obs_heavy = []
    for i, (row, obs) in enumerate(zip(req0.support, req0.observations, strict=True)):
        from geu_v5.physics import chart_log, pose as mk_pose
        xi_old = chart_log(mk_pose(obs.position, obs.orientation) @ np.linalg.inv(row.tcp))
        t_h = chart_exp(xi_old * 0.05 + y_heavy_e[i]) @ row.tcp
        obs_heavy.append(Observation(position=t_h[:3, 3].copy(), orientation=t_h[:3, :3].copy()))
    req_heavy = replace(req0, observations=tuple(obs_heavy))
    d_heavy = extract_neural_diagnostics_v10(build_physics_operators_v10(validate_request_v10(req_heavy)))
    assert d_heavy.scale_anchor.s0 < 0.25 * d_heavy.scale_anchor.s0_g_only, (
        f"重载下弹性预剥离未生效: s0={d_heavy.scale_anchor.s0:.4f}, s0_g_only={d_heavy.scale_anchor.s0_g_only:.4f}"
    )

    # 5) 验证混合拓扑关节距离：有限位关节两端 (-2.8 vs +2.8) 绝不跨限位回绕成近邻，整周关节正确采用圆周距离
    lim_mix = np.array([
        [-3.0, 3.0],                 # J1 有限位 (< 2*pi)
        [-2.0, 2.0],                 # J2 有限位
        [-2.0, 2.0],                 # J3 有限位
        [-2.0 * np.pi, 2.0 * np.pi], # J4 整周旋转 (>= 2*pi)
        [-2.0, 2.0],                 # J5 有限位
        [-2.0 * np.pi, 2.0 * np.pi], # J6 整周旋转 (>= 2*pi)
    ], dtype=np.float64)
    q_lim_pair = np.array([[-2.8, 0.0, 0.0, 0.0, 0.0, 0.0], [2.8, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    u_lim_pair = (q_lim_pair - lim_mix[:, 0][None, :]) / (lim_mix[:, 1] - lim_mix[:, 0])[None, :]
    d_mix = compute_hybrid_joint_distance_matrix_v10(q_lim_pair, q_lim_pair, u_lim_pair, u_lim_pair, lim_mix)
    assert d_mix[0, 1] > d_mix[0, 2], f"有限位关节 (-2.8 vs +2.8) 错误回绕: d(-2.8,2.8)={d_mix[0,1]:.4f}, d(-2.8,0)={d_mix[0,2]:.4f}"
    q_circ = np.array([[0.0, 0.0, 0.0, -np.pi + 0.05, 0.0, 0.0], [0.0, 0.0, 0.0, np.pi - 0.05, 0.0, 0.0]])
    u_circ = (q_circ - lim_mix[:, 0][None, :]) / (lim_mix[:, 1] - lim_mix[:, 0])[None, :]
    d_circ = compute_hybrid_joint_distance_matrix_v10(q_circ, q_circ, u_circ, u_circ, lim_mix)
    assert d_circ[0, 1] < 0.05, f"整周旋转关节未按圆周距离计算: d={d_circ[0,1]:.4f}"
    print("[PASS] Test 3: 层 3 无量纲诊断量（重载弹性预剥离、混合拓扑关节距离、TCP 中心化、尺度与物理一致刚体平移不变）")


def test_4_full_five_item_verification_suite() -> None:
    pred = _ReferenceIsolatedPredictorV10()
    req_6d_base = _make_synthetic_request(b=64, m_qry=16, view="full", multiload=True, seed=9001)
    rng_q4 = np.random.default_rng(90010)
    q_sup4 = np.stack([r.q for r in req_6d_base.support], axis=0)
    obs_q4 = q_sup4 + rng_q4.normal(0.0, 2e-3, size=(1, 6)) + rng_q4.normal(0.0, 4e-4, size=q_sup4.shape)
    req_6d = build_request_v10(req_6d_base, view="full", obs_q_sup=obs_q4)
    rep_6d = run_io_contract_verification_suite_v10(
        pred, req_6d, neural_modules=(pred.analyzer,), scale_rtol=1e-5, shift_rtol=1e-4
    )
    assert all(item["passed"] for item in rep_6d.values())
    assert rep_6d["3_geometric_shift_equivariance"]["joint_zero_shift_checked"] is True

    # 同样验证 3D 单靶球（missing_obs）下 5 项架构约束闭环通过
    req_3d = _make_synthetic_request(b=64, m_qry=16, view="no_orientation", multiload=True, seed=9002)
    from V10.src.io.verification import (
        verify_blacklist_isolation,
        verify_causal_load_invariance,
        verify_geometric_shift_equivariance,
        verify_scale_equivariance,
    )
    r1 = verify_blacklist_isolation(req_3d, neural_modules=(pred.analyzer,))
    r2 = verify_scale_equivariance(pred, req_3d, rtol=1e-5)
    r3 = verify_geometric_shift_equivariance(pred, req_3d, rtol=1e-4)
    r4 = verify_causal_load_invariance(pred, req_3d)
    assert r1["passed"] and r2["passed"] and r3["passed"] and r4["passed"]
    print(
        f"[PASS] Test 4: 第七章 5 项输入输出验收套件闭环（6D scale_err={rep_6d['2_scale_equivariance']['max_rel_err']:.2e}, "
        f"6D shift_err={rep_6d['3_geometric_shift_equivariance']['dg_rel_err']:.2e}, "
        f"6D q0_shift_err={rep_6d['3_geometric_shift_equivariance']['q0_dg_rel_err']:.2e}, "
        f"3D scale_err={r2['max_rel_err']:.2e}, 3D shift_err={r3['dg_rel_err']:.2e}）"
    )


if __name__ == "__main__":
    test_1_layer1_mandatory_and_missing_contracts()
    test_2_layer2_zero_param_physics_engine()
    test_3_layer3_diagnostics_invariance_and_budgets()
    test_4_full_five_item_verification_suite()
    print("=== ALL V10 I/O & PHYSICS ISOLATION TESTS PASSED ===")
