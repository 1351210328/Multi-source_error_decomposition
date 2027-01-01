"""V11 主力架构（EC-NREML 默认配置与冠军预设）随机权重物理对称契约与 6D/3D 梯度验收测试。"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import time

import numpy as np
import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.io import (  # noqa: E402
    build_physics_operators_v11,
    extract_neural_diagnostics_v11,
    run_io_contract_verification_suite_v11,
    validate_request_v11,
    verify_blacklist_isolation,
    verify_causal_load_invariance,
    verify_geometric_shift_equivariance,
    verify_scale_equivariance,
)
from src.metrics.metrics_v11 import compute_v11_training_loss  # noqa: E402
from src.models.quotient_base import QuotientPredictorV11, prepare_quotient_workspace_v11  # noqa: E402
from src.models.registry import ALL_ROUTES_V11, build_v11_champion_model, build_v11_model  # noqa: E402
from tests.test_v11_io_isolation import _make_synthetic_request  # noqa: E402


def _make_three_view_requests(*, b: int = 48, m_qry: int = 12, seed: int = 20261228):
    req_full = _make_synthetic_request(b=b, m_qry=m_qry, view="full", multiload=True, seed=seed)
    req_mq = replace(req_full, view="missing_obs_q", obs_q_rad=None)
    obs_3d = tuple(replace(o, orientation=None) for o in req_full.observations)
    req_3d = replace(req_full, view="missing_obs_q_rot", observations=obs_3d, obs_q_rad=None)
    return req_full, req_mq, req_3d


def _verify_model_contracts(label: str, model, seed: int) -> None:
    t0 = time.perf_counter()
    req_full, req_mq, req_3d = _make_three_view_requests(b=48, m_qry=12, seed=seed)
    predictor = QuotientPredictorV11(model, device="cpu")
    mods = model.neural_modules()

    rep_full = run_io_contract_verification_suite_v11(
        predictor, req_full, neural_modules=mods, scale_rtol=1e-5, shift_rtol=1e-4
    )
    assert all(v["passed"] for v in rep_full.values()), f"{label} full 视图契约失败: {rep_full}"

    r_mq_s = verify_scale_equivariance(predictor, req_mq, rtol=1e-5)
    r_mq_g = verify_geometric_shift_equivariance(predictor, req_mq, rtol=1e-4)
    assert verify_blacklist_isolation(req_mq, neural_modules=mods)["passed"]
    assert r_mq_s["passed"] and r_mq_g["passed"]
    assert verify_causal_load_invariance(predictor, req_mq)["passed"]

    r_3d_s = verify_scale_equivariance(predictor, req_3d, rtol=1e-5)
    r_3d_g = verify_geometric_shift_equivariance(predictor, req_3d, rtol=1e-4)
    assert verify_blacklist_isolation(req_3d, neural_modules=mods)["passed"]
    assert r_3d_s["passed"] and r_3d_g["passed"]
    assert verify_causal_load_invariance(predictor, req_3d)["passed"]

    model.train()
    for vreq_src, is_3d in ((req_full, False), (req_mq, False), (req_3d, True)):
        model.zero_grad(set_to_none=True)
        ops = build_physics_operators_v11(validate_request_v11(vreq_src), include_offaxis_18=True)
        diag = extract_neural_diagnostics_v11(ops)
        ep = prepare_quotient_workspace_v11(ops, diag)
        out = model.forward_episode(ep)
        m_cond = out.y_hat.shape[0]
        y_t = torch.randn((m_cond, 6), dtype=torch.float64) * 0.5
        g_t = torch.randn((m_cond, 6), dtype=torch.float64) * 0.3
        e_t = torch.randn((m_cond, 6), dtype=torch.float64) * 0.15
        r_t = y_t - g_t - e_t
        loss, _ = compute_v11_training_loss(
            out.y_hat, out.g_hat, out.e_hat, out.r_mean[ep.phys.query_indices], out.pred_cov,
            y_t, g_t, e_t, r_t, p00_m=ep.phys.p_nom_qry_m, obs_is_3d=is_3d,
        )
        assert torch.isfinite(loss), f"{label} 训练损失非有限（is_3d={is_3d}）"
        loss.backward()
        grad_norms = [float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None]
        assert len(grad_norms) > 0 and all(np.isfinite(g) for g in grad_norms)
        assert sum(g > 0.0 for g in grad_norms) >= 5
    model.eval()
    dt = time.perf_counter() - t0
    print(
        f"[PASS] {label:26s} | params={model.count_parameters():7d} | "
        f"full(s={rep_full['2_scale_equivariance']['max_rel_err']:.1e}, "
        f"g={rep_full['3_geometric_shift_equivariance']['dg_rel_err']:.1e}, "
        f"q0={rep_full['3_geometric_shift_equivariance'].get('q0_dg_rel_err', 0.0):.1e}) | "
        f"mq(s={r_mq_s['max_rel_err']:.1e}) | 3d(s={r_3d_s['max_rel_err']:.1e}) | {dt:.2f}s"
    )


def main() -> None:
    assert ALL_ROUTES_V11 == ("ec_nreml",), f"V11 精简注册表应仅含 ec_nreml，实际为 {ALL_ROUTES_V11}"
    torch.manual_seed(20261228)
    _verify_model_contracts("ec_nreml_default", build_v11_model("ec_nreml"), seed=20261228)
    torch.manual_seed(20261229)
    champ = build_v11_champion_model()
    assert champ.count_parameters() == 302_031, f"冠军预设参数量异常: {champ.count_parameters()}"
    _verify_model_contracts("champion_ec_nreml_v11_het", champ, seed=20261229)
    print("=== ALL V11 MODEL CONTRACT & GRADIENT TESTS PASSED ===")


if __name__ == "__main__":
    main()
