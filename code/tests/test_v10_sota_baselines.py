"""V10 外部全球顶刊 8 大 SOTA 基线契约自检与 95% 置信度显著性检验单元测试。"""
from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.core.real_robots import (
    RealRobotDatasetV10,
    build_kr300_chain as _build_kr300_chain,
    build_real_request,
    build_real_request_6d,
    chain_fk_all as _chain_fk_all,
    chain_to_public_robot as _chain_to_public_robot,
    compute_denom_nm as _compute_denom_nm,
    spatial_groups as _spatial_groups,
)
from src.core.types import Robot
from src.baselines import (
    ALL_SOTA_NAMES,
    META_SOTA_NAMES,
    build_meta_sota_model,
    make_sota_baseline_predictor,
)
from src.dataset.loader import (
    FULL_VIEW_V10,
    MISSING_OBS_Q_ROT_VIEW_V10,
    MISSING_OBS_Q_VIEW_V10,
    build_request_v10,
)
from src.metrics.metrics_v10 import chart_exp
from src.metrics.significance_v10 import (
    holm_bonferroni_adjust,
    paired_significance_suite,
    summarize_pairwise_vs_champion,
)


def _make_synthetic_requests():
    rng = np.random.default_rng(2026)
    pre, post, axes, flange, limits = _build_kr300_chain()
    pub = _chain_to_public_robot(pre, post, axes, flange, limits, 1120.0, 300.0)
    rob = Robot.from_public(pub)
    n = 48
    q_half = rng.uniform(limits[:, 0] + 0.3, limits[:, 1] - 0.3, size=(24, 6))
    q = np.vstack((q_half, q_half))
    pay = np.array([10.0] * 24 + [110.0] * 24, dtype=np.float64)
    com = np.tile(np.array([[0.0, 0.0, 0.18]], dtype=np.float64), (n, 1))
    nom = _chain_fk_all(q, pre, axes, post, flange)

    # 注入合成平滑非刚体 + 刚体零偏 + 弹性误差
    dq_err = 0.0015 + 0.0004 * np.sin(2.0 * q) + 1e-6 * pay[:, None]
    act = _chain_fk_all(q + dq_err, pre, axes, post, flange)
    ds_6d = RealRobotDatasetV10(
        name="SYNTH_6D",
        display_name="Synth6D",
        robot_public=pub,
        robot=rob,
        q_rad=q,
        nominal_tcp_m=nom,
        obs_pos_m=act[:, :3, 3],
        obs_rot_mats=act[:, :3, :3],
        payload_kg=pay,
        payload_com_m=com,
        batch_id=np.array(["a"] * 24 + ["b"] * 24),
        groups=_spatial_groups(q, tol_rad=0.015),
        fk_residual_mm=0.0,
        denom_nm=_compute_denom_nm(rob),
        iso_repeatability_mm=0.05,
        literature_stiffness_range_nm_rad=(2e5, 3e6),
    )
    ds_3d = RealRobotDatasetV10(
        name="SYNTH_3D",
        display_name="Synth3D",
        robot_public=pub,
        robot=rob,
        q_rad=q,
        nominal_tcp_m=nom,
        obs_pos_m=act[:, :3, 3],
        obs_rot_mats=None,
        payload_kg=pay,
        payload_com_m=com,
        batch_id=np.array(["a"] * 24 + ["b"] * 24),
        groups=_spatial_groups(q, tol_rad=0.015),
        fk_residual_mm=0.0,
        denom_nm=_compute_denom_nm(rob),
        iso_repeatability_mm=0.05,
        literature_stiffness_range_nm_rad=(2e5, 3e6),
    )
    sup_idx = np.concatenate((np.arange(0, 18), np.arange(24, 42)))
    qry_idx = np.concatenate((np.arange(18, 24), np.arange(42, 48)))  # 前 6 轻载，后 6 同构型重载！
    req6_raw, _ = build_real_request_6d(ds_6d, sup_idx, qry_idx, include_chain=True, include_load=True)
    req3_raw, _ = build_real_request(ds_3d, sup_idx, qry_idx, include_chain=True, include_load=True)

    obs_q_sup = q[sup_idx] + dq_err[sup_idx]
    req_full = build_request_v10(req6_raw, view=FULL_VIEW_V10, obs_q_sup=obs_q_sup)
    req_mq = build_request_v10(req6_raw, view=MISSING_OBS_Q_VIEW_V10, obs_q_sup=None)
    req_3d = build_request_v10(req3_raw, view=MISSING_OBS_Q_ROT_VIEW_V10, obs_q_sup=None)
    return req_full, req_mq, req_3d


def test_1_all_8_sota_contracts() -> None:
    req_full, req_mq, req_3d = _make_synthetic_requests()
    for name in ALL_SOTA_NAMES:
        t0 = time.perf_counter()
        kw = {"steps": 20} if name == "phys_res_mlp" else None
        pred_fn = make_sota_baseline_predictor(name, kwargs=kw)
        for vname, req in (("full", req_full), ("mq", req_mq), ("3d", req_3d)):
            p = pred_fn(req)
            assert np.isfinite(p.y_hat).all() and np.isfinite(p.pred_cov).all()
            # 1) 严格加性闭合 y_hat == g_hat + e_hat + r_hat_cond
            err_close = float(np.max(np.abs(p.y_hat - (p.g_hat + p.e_hat + p.r_hat_cond))))
            assert err_close < 1e-10, f"{name}/{vname} 闭合误差过大: {err_close}"
            # 2) R 输出头严格与查询负载无关（前 6 轻载与后 6 同构型重载的 r_hat_cond 必须完全相等！）
            r_load_leak = float(np.max(np.abs(p.r_hat_cond[:6] - p.r_hat_cond[6:])))
            assert r_load_leak < 1e-12, f"{name}/{vname} R 存在负载泄漏: {r_load_leak}"
            # 3) 协方差严格对称正定
            eigs = np.linalg.eigvalsh(p.cov6_cond)
            assert float(np.min(eigs)) > 0.0, f"{name}/{vname} 协方差非正定"
        dt = time.perf_counter() - t0
        n_p = build_meta_sota_model(name).count_parameters() if name in META_SOTA_NAMES else 0
        print(f"[PASS] SOTA {name:18s} | params={n_p:7d} | 3-view closed & SPD & 0-load-leak | {dt:.2f}s")


def test_2_significance_suite() -> None:
    rng = np.random.default_rng(123)
    champ = rng.normal(0.25, 0.04, size=200)
    strong_worse = champ + rng.normal(0.10, 0.03, size=200)
    tiny_noise = champ + rng.normal(0.0, 0.01, size=200)

    r_sig = paired_significance_suite(champ, strong_worse, lower_is_better=True, n_boot=2000, seed=42)
    assert r_sig["mean_gain"] > 0.08 and r_sig["ci95_lo"] > 0.0 and r_sig["p_wilcoxon"] < 1e-10
    assert r_sig["significant_95_raw"] is True and r_sig["stars_raw"] == "***"

    r_ns = paired_significance_suite(champ, tiny_noise, lower_is_better=True, n_boot=2000, seed=42)
    assert r_ns["significant_95_raw"] is False

    # 校验 Holm-Bonferroni 单调性与精确倍率
    adj = holm_bonferroni_adjust([0.001, 0.02, 0.04, 0.20])
    assert abs(adj[0] - 0.004) < 1e-12
    assert abs(adj[1] - 0.06) < 1e-12
    assert abs(adj[2] - 0.08) < 1e-12
    assert abs(adj[3] - 0.20) < 1e-12

    summ = summarize_pairwise_vs_champion(champ, {"b1": strong_worse, "b2": tiny_noise}, lower_is_better=True, n_boot=2000)
    assert summ["b1"]["significant_95_holm"] is True and summ["b2"]["significant_95_holm"] is False
    print("[PASS] Test 2: 95% 置信度 Bootstrap CI / 配对 t / Wilcoxon / Holm-Bonferroni 检验逻辑精确通过")


if __name__ == "__main__":
    test_1_all_8_sota_contracts()
    test_2_significance_suite()
    print("=== ALL V10 SOTA BASELINE & SIGNIFICANCE TESTS PASSED ===")
