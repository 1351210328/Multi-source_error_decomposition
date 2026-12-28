"""V11 数据集生成器、10 项核心指标与虚拟/真机黑盒评测全链路自动化自检测试。"""
from __future__ import annotations

from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.core.types import UnifiedRequestV11  # noqa: E402
from src.core.real_robots import (  # noqa: E402
    RealRobotDatasetV11,
    build_kr300_chain as _build_kr300_chain,
    build_real_request,
    chain_fk_all as _chain_fk_all,
    chain_to_public_robot as _chain_to_public_robot,
    compute_denom_nm as _compute_denom_nm,
    spatial_groups as _spatial_groups,
    std_dh_to_pre_post as _std_dh_to_pre_post,
)
from src.core.types import Robot  # noqa: E402

from src.dataset.generator import (  # noqa: E402
    RuntimeV11,
    build_audit_report_v11,
    evaluate_pilot_scale_parity_gate_v11,
    generate_installation_v11,
)
from src.dataset.loader import (  # noqa: E402
    ProductionV11,
    SIM_BUDGETS_V11,
    VALID_VIEWS_V11,
)
from src.dataset.protocol import (  # noqa: E402
    DEFAULT_V11_PROTOCOL_PATH,
    load_v11_protocol,
    payload_com_schedule_v11,
)
from src.eval.eval_real_v11 import (  # noqa: E402
    Real3DAdapterV11,
    _build_ge_manifold_on_unique_q,
    _construct_orthogonal_joint_probe_v11,
    eval_real_delta_E_6d_controlled_v11,
    eval_real_delta_E_natural_v11,
    eval_real_delta_G_v11,
    eval_real_delta_R_v11,
    eval_real_natural_R_v11,
    run_real_exp1_total_and_budgets_v11,
    run_real_exp2_single_source_diff_v11,
)
from src.eval.eval_sim_v11 import (  # noqa: E402
    evaluate_sim_split_v11,
    evaluate_sim_test_suite_v11,
    evaluate_validation_selection_v11,
)
from src.metrics.metrics_v11 import (  # noqa: E402
    PredictionV11,
    SIM_METRIC_KEYS_V11,
    compute_v11_training_loss,
    compute_validation_selection_score_v11,
    finalize_sim_metrics_v11,
    score_sim_episode_v11,
)


class _DummyZeroPredictorV11:
    """用于测试黑盒接口与非加性 3D 投影适配器的最小预测器。"""

    def __call__(self, req: UnifiedRequestV11) -> PredictionV11:
        m_cond = len(req.query)
        m_cfg = len(req.query_q)
        cov6 = np.broadcast_to(np.diag([1.0, 1.0, 1.0, 1e-4, 1e-4, 1e-4]), (m_cond, 6, 6)).copy()
        return PredictionV11(
            y_hat=np.zeros((m_cond, 6), dtype=np.float64),
            g_hat=np.zeros((m_cond, 6), dtype=np.float64),
            e_hat=np.zeros((m_cond, 6), dtype=np.float64),
            r_mean=np.zeros((m_cfg, 6), dtype=np.float64),
            config_indices=np.asarray(req.indices, dtype=int),
            pred_cov=cov6,
        )


def test_1_protocol_and_payload_com() -> None:
    raw, tiers, profiles = load_v11_protocol(DEFAULT_V11_PROTOCOL_PATH)
    assert len(profiles) == 65
    assert len(tiers) == 4
    com_ur5 = payload_com_schedule_v11(profiles["UR5"].characteristic_reach_m, raw["parameters"])
    com_210 = payload_com_schedule_v11(profiles["R-2000iC/210L"].characteristic_reach_m, raw["parameters"])
    assert com_ur5.shape == (8, 3) and com_210.shape == (8, 3)
    assert 0.04 < com_ur5[0, 2] < 0.07
    assert 0.18 < com_210[0, 2] < 0.22
    assert 0.27 < float(np.linalg.norm(com_210[7])) < 0.33
    print("[PASS] Test 1: V11 协议校验与显式负载质心调度")


def test_2_shard_generation_and_metrics() -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="v11_smoke_"))
    try:
        rt = RuntimeV11(
            CODE_ROOT,
            DEFAULT_V11_PROTOCOL_PATH,
            CODE_ROOT / "configs" / "split_manifest.v11.json",
        )
        receipts = []
        for model_name, test_slot in (("UR5", 0), ("UR5", 2), ("R-2000iC/210L", 0)):
            rec = generate_installation_v11(rt, model_name, slot=test_slot, output=tmp_dir, resume=False)
            receipts.append(rec)
            shard_dir = tmp_dir / f"{rt.signatures[model_name]}.{test_slot}"
            with np.load(shard_dir / "observations.npz") as obs, np.load(shard_dir / "truth.npz") as tr:
                assert obs["q_rad"].shape == (400, 6)
                assert obs["obs_q_rad"].shape == (400, 8, 3, 6)
                assert np.isfinite(obs["obs_q_rad"]).all()
                # 验证双编码器输出侧实测角相对指令角存在物理非零偏差（含零偏+柔顺+残差+抖动），且同构型跨负载随弹性变化
                dq_obs = obs["obs_q_rad"] - obs["q_rad"][:, None, None, :]
                assert float(np.sqrt(np.mean(dq_obs ** 2))) > 1e-4
                assert float(np.max(np.abs(obs["obs_q_rad"][:, 5, 0, :] - obs["obs_q_rad"][:, 0, 0, :]))) > 1e-4
                assert obs["nominal_m"].shape == (400, 8, 4, 4)
                assert obs["pose_m"].shape == (400, 8, 3, 4, 4)
                assert obs["payload_com_m"].shape == (8, 3)
                assert tr["R_chol"].shape == (400, 6, 6)
                assert tr["G_tcp_mm"].shape == (400, 8, 3)
                assert tr["E_tcp_mm"].shape == (400, 8, 3)
                assert tr["R_mean_tcp_mm"].shape == (400, 3)
                assert rec["scale_stats"]["se3_closure_err"] < 1e-8
                assert rec["scale_stats"]["pos_closure_err_mm"] < 1e-8
                assert rec["scale_stats"]["min_xy_clearance_m"] >= 0.90

                # 构造完美真值 Oracle 预测器验证 10 项核心指标精确闭合
                q_sel = np.arange(20, dtype=int)
                q_conds = np.array([(qi, li) for qi in q_sel for li in range(8)], dtype=int)
                cfg_inv = np.repeat(np.arange(len(q_sel), dtype=int), 8)
                g_t = tr["G"][q_conds[:, 0], q_conds[:, 1]]
                e_t = tr["E"][q_conds[:, 0], q_conds[:, 1]]
                rm_t = tr["R_mean"][q_sel]
                L_t = tr["R_chol"][q_sel]
                cov_t = np.einsum("nij,nkj->nik", L_t, L_t)
                oracle = PredictionV11(
                    y_hat=g_t + e_t + rm_t[cfg_inv],
                    g_hat=g_t,
                    e_hat=e_t,
                    r_mean=rm_t,
                    config_indices=cfg_inv,
                    pred_cov=cov_t,
                )
                raw_vec = score_sim_episode_v11(
                    oracle, q_conds, q_sel, obs["nominal_m"], obs["pose_m"],
                    {k: tr[k] for k in tr.files},
                )
                metrics = finalize_sim_metrics_v11(raw_vec)
                assert tuple(metrics.keys()) == SIM_METRIC_KEYS_V11
                assert len(metrics) == 10
                # 左坐标卡四状态 Shapley 重建与物理四状态真值仅存在 O(||G||*||E||) 亚微米级李括号差
                assert metrics["G_pos_rmse_mm"] < 5e-3, f"G_pos_rmse_mm={metrics['G_pos_rmse_mm']}"
                assert metrics["E_pos_rmse_mm"] < 5e-3, f"E_pos_rmse_mm={metrics['E_pos_rmse_mm']}"
                assert metrics["R_pos_rmse_mm"] < 5e-3, f"R_pos_rmse_mm={metrics['R_pos_rmse_mm']}"
                assert metrics["G_rot_rmse_deg"] < 1e-7
                assert metrics["E_rot_rmse_deg"] < 1e-7
                assert metrics["R_rot_rmse_deg"] < 1e-7
                assert 0.85 <= metrics["cov95_pose6d"] <= 1.00
                print(
                    f"  [Oracle {model_name}] pos={metrics['pos_rmse_mm']:.4f}mm "
                    f"G/E/R_pos={metrics['G_pos_rmse_mm']:.2e}/{metrics['E_pos_rmse_mm']:.2e}/{metrics['R_pos_rmse_mm']:.2e}mm "
                    f"cov95={metrics['cov95_pose6d']:.3f}"
                )

        # 写指纹并生成审计报告，端到端验证 ProductionV11 -> evaluate_sim_split_v11 -> Validation 选模
        from src.core.types import write_json_atomic
        write_json_atomic(tmp_dir / "generation_fingerprint.json", {
            "version": str(rt.protocol["version"]),
            "architecture": "GER-v11",
            "protocol_sha256": rt.protocol_hash,
            "manifest_sha256": rt.manifest_hash,
            "generator_sha256": rt.generator_hash,
        })
        # 取 UR5 的一个 Validation 槽位生成分片，端到端校验 ProductionV11 读取与 eval_sim_v11 全 7 档预算
        val_slot = next(s for s, r in rt.roles["UR5"].items() if r.startswith("Validation"))
        generate_installation_v11(rt, "UR5", slot=val_slot, output=tmp_dir, resume=False)
        rep_dir = tmp_dir / "report"
        audit_summary = build_audit_report_v11(rt, tmp_dir, rep_dir)
        assert audit_summary["verified_total"] >= 3

        ds_prod = ProductionV11(tmp_dir, manifest_path=CODE_ROOT / "configs" / "split_manifest.v11.json", report_dir=rep_dir)
        val_recs = ds_prod.records("Validation")
        assert len(val_recs) >= 1
        assert val_recs[0].sampling_regime in ("full_workspace", "subspace_cell")
        assert "v11_high_order_3x4x_energy_share" in audit_summary["scale_parity_gate"]["checks"]
        # 验证 evaluate_sim_test_suite_v11 三项视图下实测姿态与双编码器 obs_q_rad 的精确透传与屏蔽
        seen_sim_masks: dict[str, tuple[bool, bool]] = {}

        class _SimSpyPredictor(_DummyZeroPredictorV11):
            def __call__(self, req):
                has_rot = all(o.orientation is not None for o in req.observations)
                obs_q = getattr(req, "obs_q_rad", None)
                has_obs_q = obs_q is not None and obs_q.shape == (req.support_budget, 6)
                seen_sim_masks[req.view] = (has_rot, has_obs_q)
                return super().__call__(req)

        sim_suite = evaluate_sim_test_suite_v11(
            _SimSpyPredictor,
            lambda: ProductionV11(tmp_dir, manifest_path=CODE_ROOT / "configs" / "split_manifest.v11.json", report_dir=rep_dir),
            val_recs,
            budgets=SIM_BUDGETS_V11,
            workers=1,
        )
        assert seen_sim_masks["full"] == (True, True), f"full 视图应同时含姿态与 obs_q_rad: {seen_sim_masks}"
        assert seen_sim_masks["missing_obs_q"] == (True, False), f"missing_obs_q 应仅缺 obs_q_rad: {seen_sim_masks}"
        assert seen_sim_masks["missing_obs_q_rot"] == (False, False), f"missing_obs_q_rot 应双缺失: {seen_sim_masks}"
        assert set(sim_suite["full_budget_curve"]["metrics"].keys()) == {str(b) for b in SIM_BUDGETS_V11}
        assert tuple(sim_suite["b512_completeness_comparison"]["full"].keys()) == SIM_METRIC_KEYS_V11
        assert tuple(sim_suite["b512_completeness_comparison"]["missing_obs_q"].keys()) == SIM_METRIC_KEYS_V11
        assert tuple(sim_suite["b512_completeness_comparison"]["missing_obs_q_rot"].keys()) == SIM_METRIC_KEYS_V11
        assert VALID_VIEWS_V11 == ("full", "missing_obs_q", "missing_obs_q_rot")
        val_sel = evaluate_validation_selection_v11(
            _DummyZeroPredictorV11,
            lambda: ProductionV11(tmp_dir, manifest_path=CODE_ROOT / "configs" / "split_manifest.v11.json", report_dir=rep_dir),
            val_recs,
            views=("full", "missing_obs_q", "missing_obs_q_rot"),
            workers=1,
        )
        assert np.isfinite(val_sel["selection_score"]) and set(val_sel["by_view"].keys()) == {
            "full", "missing_obs_q", "missing_obs_q_rot"
        }

        # 验证先导门禁函数执行无误（含亚米级单调性逻辑）
        gate = evaluate_pilot_scale_parity_gate_v11(receipts)
        assert "checks" in gate and gate["checks"]["global_se3_closure_err"]["passed"]

        # 验证 Validation b=512 三项合法视图选模评分函数与带 p00_m TCP 投影的 PyTorch 可微训练损失
        dummy_val = {
            "full": {"metrics": {"512": metrics}},
            "missing_obs_q": {"metrics": {"512": metrics}},
            "missing_obs_q_rot": {"metrics": {"512": metrics}},
        }
        sel_score = compute_validation_selection_score_v11(dummy_val, budget="512")
        assert np.isfinite(sel_score)
        # 验证 missing_obs_q_rot 验证选模不受不可观 6D 姿态与 marg6d_nll 扰动影响
        metrics_alt_rot = dict(metrics)
        metrics_alt_rot["rot_rmse_deg"] = metrics["rot_rmse_deg"] + 9.9
        metrics_alt_rot["marg6d_nll"] = metrics["marg6d_nll"] + 9.9
        dummy_val_alt = dict(dummy_val, missing_obs_q_rot={"metrics": {"512": metrics_alt_rot}})
        assert abs(compute_validation_selection_score_v11(dummy_val_alt, budget="512") - sel_score) < 1e-12

        y_hat = torch.zeros((16, 6), dtype=torch.float64, requires_grad=True)
        g_hat = torch.zeros((16, 6), dtype=torch.float64, requires_grad=True)
        e_hat = torch.zeros((16, 6), dtype=torch.float64, requires_grad=True)
        r_hat = torch.zeros((16, 6), dtype=torch.float64, requires_grad=True)
        cov = torch.eye(6, dtype=torch.float64).unsqueeze(0).repeat(16, 1, 1) * 0.25
        y_t = torch.randn((16, 6), dtype=torch.float64) * 0.1
        p00_m = torch.randn((16, 3), dtype=torch.float64)
        loss_tcp, terms = compute_v11_training_loss(y_hat, g_hat, e_hat, r_hat, cov, y_t, y_t, y_t, y_t, p00_m=p00_m)
        loss_base, _ = compute_v11_training_loss(y_hat, g_hat, e_hat, r_hat, cov, y_t, y_t, y_t, y_t, p00_m=None)
        assert abs(float(loss_tcp.item()) - float(loss_base.item())) > 1e-3, "p00_m TCP 投影应生效"
        loss_tcp.backward()
        assert torch.isfinite(loss_tcp) and y_hat.grad is not None and torch.isfinite(y_hat.grad).all()
        assert set(terms.keys()) == {"loss_total", "loss_g", "loss_e", "loss_r", "loss_marg6d_nll", "loss_all"}

        # 验证 missing_obs_q_rot (obs_is_3d=True) 仅监督 3D 可观测空间，对 H_pos 不可观零空间零梯度
        y_hat_3d = torch.zeros((16, 6), dtype=torch.float64, requires_grad=True)
        loss_3d, terms_3d = compute_v11_training_loss(
            y_hat_3d, g_hat.detach(), e_hat.detach(), r_hat.detach(), cov, y_t, y_t, y_t, y_t,
            p00_m=p00_m, obs_is_3d=True,
        )
        loss_3d.backward()
        assert torch.isfinite(loss_3d) and "loss_marg3d_nll" in terms_3d
        # 构造 H_pos 零空间向量 delta = [1000*(p x w), w]，其对 loss_3d 的方向导数必须严格为 0
        w_null = torch.randn((16, 3), dtype=torch.float64)
        null_vec = torch.cat((1000.0 * torch.cross(p00_m, w_null, dim=-1), w_null), dim=-1)
        null_rel_deriv = float(
            torch.max(
                torch.abs(torch.sum(y_hat_3d.grad * null_vec, dim=-1))
                / (torch.linalg.norm(y_hat_3d.grad, dim=-1) * torch.linalg.norm(null_vec, dim=-1) + 1e-12)
            ).item()
        )
        assert null_rel_deriv < 1e-12, f"3D 损失对不可观零空间存在非零方向导数: {null_rel_deriv:.3e}"
        print("[PASS] Test 2: GER-v11 落盘分片、审计回读、eval_sim_v11 7 档预算与 6D/3D 可微训练损失")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_3_real_eval_exp1_and_exp2() -> None:
    rng = np.random.default_rng(20261217)

    # 1) 构造 6D 协作臂合成真机对象（UR10 官方运动学链，45 构型）
    ur10_dh = [
        (0.0, np.pi / 2.0, 0.1273, 0.0),
        (-0.612, 0.0, 0.0, 0.0),
        (-0.5723, 0.0, 0.0, 0.0),
        (0.0, np.pi / 2.0, 0.163941, 0.0),
        (0.0, -np.pi / 2.0, 0.1157, 0.0),
        (0.0, 0.0, 0.0922, 0.0),
    ]
    pre_u, post_u, axes_u, flange_u = _std_dh_to_pre_post(ur10_dh)
    limits_u = np.broadcast_to(np.array([-2.0, 2.0]), (6, 2)).copy()
    link_masses_u = np.array([7.1, 12.7, 4.27, 2.0, 2.0, 0.365], dtype=np.float64)
    pub_u = _chain_to_public_robot(pre_u, post_u, axes_u, flange_u, limits_u, float(link_masses_u.sum()), 10.0, link_masses_u)
    rob_u = Robot.from_public(pub_u)
    q_u = rng.uniform(-1.5, 1.5, size=(45, 6))
    nom_u = _chain_fk_all(q_u, pre_u, axes_u, post_u, flange_u)
    obs_pos_u = nom_u[:, :3, 3] + rng.normal(0.0, 0.002, size=(45, 3))
    obs_rot_u = nom_u[:, :3, :3].copy()
    ds_6d = RealRobotDatasetV11(
        name="Ext_IPA_UR10_6D_Series_C",
        display_name="Synthetic 6D UR10",
        robot_public=pub_u,
        robot=rob_u,
        q_rad=q_u,
        nominal_tcp_m=nom_u,
        obs_pos_m=obs_pos_u,
        obs_rot_mats=obs_rot_u,
        payload_kg=None,
        payload_com_m=None,
        batch_id=np.array(["s"] * 45),
        groups=_spatial_groups(q_u, tol_rad=0.015),
        fk_residual_mm=0.0,
        denom_nm=_compute_denom_nm(rob_u),
        iso_repeatability_mm=0.05,
        literature_stiffness_range_nm_rad=(2.0e4, 1.2e5),
    )

    # 2) 构造 3D 多负载重载真机对象（KR300 运动学链，25 构型 x 2 档负载 = 50 行，含 25 对近似同构型配对）
    pre_k, post_k, axes_k, flange_k, limits_k = _build_kr300_chain()
    pub_k = _chain_to_public_robot(pre_k, post_k, axes_k, flange_k, limits_k, 1120.0, 300.0)
    rob_k = Robot.from_public(pub_k)
    q_base = rng.uniform(limits_k[:, 0] + 0.3, limits_k[:, 1] - 0.3, size=(25, 6))
    # 模拟真实 KR300 伺服到位微抖（~1e-4 rad），验证 cKDTree 1e-3 rad 容差能完整匹配全部 25 对
    q_k = np.vstack([q_base, q_base + rng.normal(0.0, 1e-4, size=q_base.shape)])
    pay_k = np.r_[np.full(25, 4.0), np.full(25, 120.0)]
    com_k = np.broadcast_to(np.array([0.164, -0.044, 0.049]), (50, 3)).copy()
    nom_k = _chain_fk_all(q_k, pre_k, axes_k, post_k, flange_k)
    obs_pos_k = nom_k[:, :3, 3].copy()
    obs_pos_k[25:, 2] -= 0.0005
    # 同样构造严格同构型版本验证 R 探针在多负载下严格负载无关
    q_k_exact = np.vstack([q_base, q_base])
    nom_k_exact = _chain_fk_all(q_k_exact, pre_k, axes_k, post_k, flange_k)
    ds_3d_exact = RealRobotDatasetV11(
        name="KR300_SW1", display_name="Exact Multi-Load KR300",
        robot_public=pub_k, robot=rob_k, q_rad=q_k_exact, nominal_tcp_m=nom_k_exact,
        obs_pos_m=nom_k_exact[:, :3, 3].copy(), payload_kg=pay_k, payload_com_m=com_k,
        batch_id=np.array(["l4"] * 25 + ["l120"] * 25), groups=_spatial_groups(q_k_exact, tol_rad=0.015),
        fk_residual_mm=0.0, denom_nm=_compute_denom_nm(rob_k),
        iso_repeatability_mm=0.06, literature_stiffness_range_nm_rad=(2.0e5, 3.0e6),
    )
    ds_3d = RealRobotDatasetV11(
        name="KR300_SW1",
        display_name="Synthetic Multi-Load KR300",
        robot_public=pub_k,
        robot=rob_k,
        q_rad=q_k,
        nominal_tcp_m=nom_k,
        obs_pos_m=obs_pos_k,
        payload_kg=pay_k,
        payload_com_m=com_k,
        batch_id=np.array(["l4"] * 25 + ["l120"] * 25),
        groups=_spatial_groups(q_k, tol_rad=0.015),
        fk_residual_mm=0.0,
        denom_nm=_compute_denom_nm(rob_k),
        iso_repeatability_mm=0.06,
        literature_stiffness_range_nm_rad=(2.0e5, 3.0e6),
    )

    pred = _DummyZeroPredictorV11()
    # 验证 Real3DAdapterV11 直接投影 pred.y_hat 而非 g+e+r
    class _NonAdditivePred:
        def __call__(self, req):
            p = pred(req)
            p.y_hat = np.ones_like(p.y_hat) * 2.0  # y_hat != g_hat + e_hat + r_hat (0)
            return p

    req_chk, _ = build_real_request(ds_3d, np.arange(10), np.arange(10, 15), include_chain=True, include_load=True)
    p3_chk = Real3DAdapterV11(_NonAdditivePred())(req_chk)
    assert np.linalg.norm(p3_chk.y_pos_mm) > 1.0 and np.linalg.norm(p3_chk.g_pos_mm) == 0.0

    # 验证 6D 关节空间正交非刚体探针严格正交于 60 维 G+E 流形，且在多负载下严格负载无关
    xi_probe = _construct_orthogonal_joint_probe_v11(ds_6d, target_pos_rms_mm=0.65, seed=3003)
    basis_60 = _build_ge_manifold_on_unique_q(ds_6d, ds_6d.q_rad)
    U, s_vals, _ = np.linalg.svd(basis_60, full_matrices=False)
    U_orth = U[:, s_vals > 1e-6 * s_vals[0]]
    metric_w = np.array([1.0, 1.0, 1.0, 1000.0, 1000.0, 1000.0], dtype=np.float64)[None, :]
    proj_leak = float(np.max(np.abs(U_orth.T @ (xi_probe * metric_w).reshape(-1))))
    assert proj_leak < 1e-12, f"R 探针向 G+E 流形泄漏过大: {proj_leak}"

    xi_probe_ml = _construct_orthogonal_joint_probe_v11(ds_3d_exact, target_pos_rms_mm=0.65, seed=3003)
    load_leak = float(np.max(np.abs(xi_probe_ml[:25] - xi_probe_ml[25:])))
    assert load_leak == 0.0, f"多负载下 R 探针必须严格与负载无关，实际差异={load_leak}"

    # 验证空载真机在实验一中同样强制传入有效负载信息（绝不掉入 no_load）
    seen_views: list[str] = []

    class _SpyPred(_DummyZeroPredictorV11):
        def __call__(self, req: UnifiedRequestV11) -> PredictionV11:
            seen_views.append(req.view)
            assert all(r.mass is not None and r.com is not None for r in req.support)
            assert all(r.mass is not None and r.com is not None for r in req.query)
            return super().__call__(req)

    # 运行真机实验一与实验二全套流程
    exp1 = run_real_exp1_total_and_budgets_v11(_SpyPred(), [ds_6d, ds_3d], budgets=(8, 16, 32), n_folds=5)
    assert set(seen_views) == {"full", "no_orientation"}, f"真机视图异常: {set(seen_views)}"
    assert set(exp1["per_sequence"]["Ext_IPA_UR10_6D_Series_C"]["by_budget"]["16"].keys()) >= {
        "pos_rmse_mm", "rot_rmse_deg", "cov95_pose6d", "marg6d_nll"
    }
    assert set(exp1["per_sequence"]["KR300_SW1"]["by_budget"]["16"].keys()) >= {
        "pos_rmse_mm", "cov95_pos3d", "marg3d_nll"
    }
    dg = eval_real_delta_G_v11(pred, ds_6d, budget=16, n_folds=5)
    assert dg["delta_G_pos_rmse_mm"] > 0.0 and dg["delta_G_rot_rmse_deg"] > 0.0
    de_nat = eval_real_delta_E_natural_v11(pred, ds_3d, budget=16, n_folds=5)
    assert de_nat["n_pairs"] == 25 and abs(de_nat["delta_E_pos_rmse_mm"] - 0.5) < 0.35
    de_nat_exact = eval_real_delta_E_natural_v11(pred, ds_3d_exact, budget=16, n_folds=5)
    assert de_nat_exact["n_pairs"] == 25 and de_nat_exact["delta_E_pos_rmse_mm"] < 1e-12
    de_6d = eval_real_delta_E_6d_controlled_v11(pred, ds_6d, budget=16, n_folds=5)
    assert de_6d["delta_E_pos_rmse_mm"] > 0.0 and de_6d["delta_E_rot_rmse_deg"] > 0.0
    dr = eval_real_delta_R_v11(pred, ds_6d, budget=16, n_folds=5)
    assert dr["delta_R_pos_rmse_mm"] > 0.0 and dr["delta_R_rot_rmse_deg"] > 0.0

    # 验证真机实验二来源 R 操作 A（零人工探针纯真机天然非刚体验证）正式封装与总控兼容性
    nat_r = eval_real_natural_R_v11(pred, [ds_6d, ds_3d_exact], budget=32, n_folds=5, leak_budget=16)
    assert set(nat_r["summary_natural_R"].keys()) >= {
        "nat_R_ref_ge_mm",
        "nat_R_full_ger_mm",
        "nat_R_gain_over_ref_ge_mm",
        "nat_R_obj_orth_r2",
        "nat_R_load_leak_rms_mm",
    }
    # 零预测器在客观正交非刚体子空间上 R^2 应严格等于 0.0，多负载 R 零泄漏应严格为 0.0
    assert abs(nat_r["per_sequence"]["Ext_IPA_UR10_6D_Series_C"]["obj_orth_r2"]) < 1e-12
    assert nat_r["multiload_r_leak"]["KR300_SW1"]["r_load_leak_rms_mm"] == 0.0
    exp2_full = run_real_exp2_single_source_diff_v11(
        pred, [ds_6d, ds_3d_exact], budget=16, n_folds=5, include_natural_r=True, natural_r_budget=32
    )
    assert "summary_6_metrics" in exp2_full and "summary_natural_R" in exp2_full
    assert "natural_R_verification" in exp2_full
    print(
        f"[PASS] Test 3: 真机实验一/实验二（含来源 R 操作 A 天然实测）全链路闭环"
        f"（R 正交泄漏={proj_leak:.2e}，R 负载泄漏={load_leak:.1e}，天然配对={de_nat['n_pairs']}对）"
    )


if __name__ == "__main__":
    test_1_protocol_and_payload_com()
    test_2_shard_generation_and_metrics()
    test_3_real_eval_exp1_and_exp2()
    print("=== ALL V11 PIPELINE TESTS PASSED ===")
