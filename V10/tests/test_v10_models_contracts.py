"""V10 五条平行候选深度神经网络全量随机权重架构门禁与端到端梯度验收测试。

在启动任何训练进程之前，强制对全部 5 条路线（ec_nreml / se_pddeq / po_icnp / pfg_vnp / js_pno）
在**完全随机初始化权重**下逐一验收：
1. 物理信息隔离静态审计（签名黑名单 + 查询端外部负载零泄漏）；
2. 约束 1：结构尺度等变性（alpha in {0.1, 3.7, 15.0}，三视图全通）；
3. 约束 2：Zone-1 良态刚体平移等变性（含 full 双编码器 Test 3A 纯连杆外参偏移与 Test 3B 耦合关节零偏）；
4. 约束 3：同构型变载因果负载不变性（G / R 查询负载零泄漏）与输出闭合/SPD 6×6 协方差；
5. 低预算压力稳健性（b=8, 16 的 6D 与 3D 视图）与 6D/3D 损失端到端梯度可微性核验。
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from V10.src.dataset.loader import build_request_v10  # noqa: E402
from V10.src.io import (  # noqa: E402
    build_physics_operators_v10,
    extract_neural_diagnostics_v10,
    run_io_contract_verification_suite_v10,
    validate_prediction_v10,
    validate_request_v10,
    verify_blacklist_isolation,
    verify_causal_load_invariance,
    verify_geometric_shift_equivariance,
    verify_scale_equivariance,
)
from V10.src.metrics.metrics_v10 import compute_v10_training_loss  # noqa: E402
from V10.src.models.quotient_base import QuotientPredictorV10, prepare_quotient_workspace_v10  # noqa: E402
from V10.src.models.registry import (  # noqa: E402
    ALL_ROUTES_V10,
    build_v10_champion_model,
    build_v10_model,
)
from V10.tests.test_v10_io_isolation import _make_synthetic_request  # noqa: E402


def _make_three_view_requests(b: int = 48, m_qry: int = 12, seed: int = 20261220):
    req_base = _make_synthetic_request(b=b, m_qry=m_qry, view="full", multiload=True, seed=seed)
    rng = np.random.default_rng(seed + 7)
    q_sup = np.stack([r.q for r in req_base.support], axis=0)
    obs_q = q_sup + rng.normal(0.0, 2e-3, size=(1, 6)) + rng.normal(0.0, 4e-4, size=q_sup.shape)
    req_full = build_request_v10(req_base, view="full", obs_q_sup=obs_q)
    req_miss_q = build_request_v10(req_base, view="missing_obs_q", obs_q_sup=obs_q)
    req_3d_base = _make_synthetic_request(b=b, m_qry=m_qry, view="no_orientation", multiload=True, seed=seed + 1)
    req_3d = build_request_v10(req_3d_base, view="missing_obs_q_rot", obs_q_sup=None)
    return req_full, req_miss_q, req_3d


def test_all_five_routes_random_init_contracts() -> None:
    req_full, req_miss_q, req_3d = _make_three_view_requests(b=48, m_qry=12, seed=20261220)
    req_b8_6d, _, req_b8_3d = _make_three_view_requests(b=8, m_qry=6, seed=20261288)
    req_b16_6d, _, req_b16_3d = _make_three_view_requests(b=16, m_qry=6, seed=20261299)

    for idx, route in enumerate(ALL_ROUTES_V10):
        torch.manual_seed(1000 + idx)
        t0 = time.perf_counter()
        model = build_v10_model(route)
        n_params = model.count_parameters()
        assert n_params >= 50_000, f"{route} 参数量过低（{n_params}），疑似退化为非深层网络"
        predictor = QuotientPredictorV10(model, device="cpu")
        mods = model.neural_modules()

        # 1) full 双编码器视图完整 5 项门禁（含 Test 3A 纯连杆外参偏移 + Test 3B 耦合关节零偏）
        rep_full = run_io_contract_verification_suite_v10(
            predictor, req_full, neural_modules=mods, scale_rtol=1e-5, shift_rtol=1e-4
        )
        assert all(v["passed"] for v in rep_full.values())
        assert rep_full["3_geometric_shift_equivariance"]["joint_zero_shift_checked"] is True

        # 2) missing_obs_q 6D 单通道视图门禁
        r_mq_s = verify_scale_equivariance(predictor, req_miss_q, rtol=1e-5)
        r_mq_g = verify_geometric_shift_equivariance(predictor, req_miss_q, rtol=1e-4)
        r_mq_l = verify_causal_load_invariance(predictor, req_miss_q)
        assert r_mq_s["passed"] and r_mq_g["passed"] and r_mq_l["passed"]

        # 3) missing_obs_q_rot 3D 单靶球视图门禁
        r_3d_b = verify_blacklist_isolation(req_3d, neural_modules=mods)
        r_3d_s = verify_scale_equivariance(predictor, req_3d, rtol=1e-5)
        r_3d_g = verify_geometric_shift_equivariance(predictor, req_3d, rtol=1e-4)
        r_3d_l = verify_causal_load_invariance(predictor, req_3d)
        assert r_3d_b["passed"] and r_3d_s["passed"] and r_3d_g["passed"] and r_3d_l["passed"]

        # 4) 极低预算压力稳健性（b=8, 16 的 6D/3D 视图均不得出现 NaN/Inf 或非法协方差）
        for low_req in (req_b8_6d, req_b8_3d, req_b16_6d, req_b16_3d):
            pred_low = predictor(low_req)
            validate_prediction_v10(pred_low, low_req)

        # 5) 端到端梯度流核验（6D full + missing_obs_q + 3D missing_obs_q_rot）
        model.train()
        for vreq_src, is_3d in ((req_full, False), (req_miss_q, False), (req_3d, True)):
            model.zero_grad(set_to_none=True)
            ops = build_physics_operators_v10(validate_request_v10(vreq_src), include_offaxis_18=True)
            diag = extract_neural_diagnostics_v10(ops)
            ep = prepare_quotient_workspace_v10(ops, diag)
            out = model.forward_episode(ep)
            m_cond = out.y_hat.shape[0]
            y_t = torch.randn((m_cond, 6), dtype=torch.float64) * 0.5
            g_t = torch.randn((m_cond, 6), dtype=torch.float64) * 0.3
            e_t = torch.randn((m_cond, 6), dtype=torch.float64) * 0.15
            r_t = y_t - g_t - e_t
            loss, _ = compute_v10_training_loss(
                out.y_hat, out.g_hat, out.e_hat, out.r_mean[ep.phys.query_indices], out.pred_cov,
                y_t, g_t, e_t, r_t, p00_m=ep.phys.p_nom_qry_m, obs_is_3d=is_3d,
            )
            if out.aux_reg_loss is not None:
                loss = loss + 1e-3 * out.aux_reg_loss
            assert torch.isfinite(loss), f"{route} 训练损失非有限（is_3d={is_3d}）"
            loss.backward()
            grad_norms = [float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None]
            assert len(grad_norms) > 0 and all(np.isfinite(g) for g in grad_norms), f"{route} 反向梯度出现 NaN/Inf"
            assert sum(g > 0.0 for g in grad_norms) >= 5, f"{route} 过少可训练参数收到非零梯度（is_3d={is_3d}）"
        model.eval()

        dt = time.perf_counter() - t0
        print(
            f"[PASS] {route:9s} | params={n_params:7d} | "
            f"full(s={rep_full['2_scale_equivariance']['max_rel_err']:.1e}, "
            f"g={rep_full['3_geometric_shift_equivariance']['dg_rel_err']:.1e}, "
            f"q0={rep_full['3_geometric_shift_equivariance']['q0_dg_rel_err']:.1e}) | "
            f"mq(s={r_mq_s['max_rel_err']:.1e}, g={r_mq_g['dg_rel_err']:.1e}) | "
            f"3d(s={r_3d_s['max_rel_err']:.1e}, g={r_3d_g['dg_rel_err']:.1e}) | "
            f"{dt:.2f}s"
        )


def test_v10_champion_preset_random_init_contracts() -> None:
    """核验最终定型冠军预设（EC-NREML v4-Het, M=160, d=80）在随机权重下全数通过 5 项物理契约与 6D/3D 梯度。"""
    req_full, req_miss_q, req_3d = _make_three_view_requests(b=48, m_qry=12, seed=20261224)
    torch.manual_seed(20261224)
    model = build_v10_champion_model()
    assert model.count_parameters() == 302_031, f"冠军预设参数量异常: {model.count_parameters()}"
    predictor = QuotientPredictorV10(model, device="cpu")
    mods = model.neural_modules()

    rep_full = run_io_contract_verification_suite_v10(
        predictor, req_full, neural_modules=mods, scale_rtol=1e-5, shift_rtol=1e-4
    )
    assert all(v["passed"] for v in rep_full.values())
    for r_vw in (req_miss_q, req_3d):
        assert verify_blacklist_isolation(r_vw, neural_modules=mods)["passed"]
        assert verify_scale_equivariance(predictor, r_vw, rtol=1e-5)["passed"]
        assert verify_geometric_shift_equivariance(predictor, r_vw, rtol=1e-4)["passed"]
        assert verify_causal_load_invariance(predictor, r_vw)["passed"]

    model.train()
    for vreq_src, is_3d in ((req_full, False), (req_3d, True)):
        model.zero_grad(set_to_none=True)
        ops = build_physics_operators_v10(validate_request_v10(vreq_src), include_offaxis_18=True)
        diag = extract_neural_diagnostics_v10(ops)
        ep = prepare_quotient_workspace_v10(ops, diag)
        out = model.forward_episode(ep)
        m_cond = out.y_hat.shape[0]
        y_t = torch.randn((m_cond, 6), dtype=torch.float64) * 0.5
        g_t = torch.randn((m_cond, 6), dtype=torch.float64) * 0.3
        e_t = torch.randn((m_cond, 6), dtype=torch.float64) * 0.15
        r_t = y_t - g_t - e_t
        loss, _ = compute_v10_training_loss(
            out.y_hat, out.g_hat, out.e_hat, out.r_mean[ep.phys.query_indices], out.pred_cov,
            y_t, g_t, e_t, r_t, p00_m=ep.phys.p_nom_qry_m, obs_is_3d=is_3d,
        )
        assert torch.isfinite(loss)
        loss.backward()
        grad_norms = [float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None]
        assert len(grad_norms) > 0 and all(np.isfinite(g) for g in grad_norms)
    model.eval()
    print(
        f"[PASS] champion_ec_nreml_v4_het | params={model.count_parameters()} | "
        f"full(s={rep_full['2_scale_equivariance']['max_rel_err']:.1e}, "
        f"g={rep_full['3_geometric_shift_equivariance']['dg_rel_err']:.1e}, "
        f"q0={rep_full['3_geometric_shift_equivariance']['q0_dg_rel_err']:.1e})"
    )


if __name__ == "__main__":
    test_all_five_routes_random_init_contracts()
    test_v10_champion_preset_random_init_contracts()
    print("=== ALL 5 V10 PARALLEL ROUTES + CHAMPION PRESET PASSED RANDOM-WEIGHT CONTRACT GATE ===")
