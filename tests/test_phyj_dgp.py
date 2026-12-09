"""Unit, physics, exactness, 5-view, ablation, permutation invariance, gradient & bootstrap tests for PhyJ-DGP."""
from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import torch

from docs.geu_v5.geu_v5.physics import chain_frames, chart_exp, pose
from src.models.ger_joint.posterior import Posterior
from src.models.ger_phyj.basis import build_basis, chart_exp_position_and_jacobian
from src.models.ger_phyj.model import VALID_ABLATIONS, PhyJDGP, PhyJPredictor
from src.models.ger_phyj.neural_basis import base_tip_basis, extract_chainless_features
from src.models.ger_phyj.robot_graph import fit_robot_graph_stats
from src.models.ger_phyj.solver import JointGPSolver
from src.models.ger_phyj.test_eval import bootstrap_paired_diff
from src.models.ger_phyj.train import differentiable_block_nll
from src.models.ger_v0.model import FeatureScale, Model as V0Model
from src.models.ger_v0.probability import Kernel
from src.models.ger_v0.public import Observation, Request, Robot, Row


def _synthetic_robot_dict(*, hide_load_rating: bool = False, hide_physical: bool = False) -> dict:
    if hide_physical:
        out = {}
        if not hide_load_rating:
            out["payload_rating_kg"] = {"mask": True, "value": 10.0}
        return out
    pre = np.tile(np.eye(4), (6, 1, 1))
    post = np.tile(np.eye(4), (6, 1, 1))
    pre[:, :3, 3] = np.array([
        [0.0, 0.0, 0.35],
        [0.15, 0.0, 0.0],
        [0.0, 0.0, 0.65],
        [0.10, 0.0, 0.55],
        [0.0, 0.0, 0.12],
        [0.0, 0.0, 0.10],
    ])
    post[:, :3, 3] = np.array([
        [0.0, 0.0, 0.05],
        [0.0, 0.0, 0.05],
        [0.0, 0.0, 0.05],
        [0.0, 0.0, 0.05],
        [0.0, 0.0, 0.02],
        [0.0, 0.0, 0.02],
    ])
    axes = np.array([
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
    ])
    flange = np.eye(4)
    flange[:3, 3] = [0.0, 0.0, 0.08]
    limits = np.array([[-2.8, 2.8], [-1.5, 1.5], [-2.0, 2.0], [-3.0, 3.0], [-2.0, 2.0], [-3.1, 3.1]])
    out = {
        "nominal_chain": {
            "mask": True,
            "value": {
                "joint_pre_m": pre.tolist(),
                "joint_post_m": post.tolist(),
                "joint_axis_local": axes.tolist(),
                "link6_to_flange_m": flange.tolist(),
            },
        },
        "joint_limits_rad": {"mask": True, "value": limits.tolist()},
        "link_mass_kg": {"mask": True, "value": [18.0, 15.0, 10.0, 6.0, 3.0, 1.5]},
        "link_com_body_m": {"mask": True, "value": [[0.0, 0.0, 0.15]] * 6},
    }
    if not hide_load_rating:
        out["payload_rating_kg"] = {"mask": True, "value": 10.0}
    return out


def _synthetic_base() -> V0Model:
    scale = FeatureScale(np.zeros(290), np.ones(290))
    kern = Kernel(np.array([0.30, 0.36, 0.42, 0.48, 0.54, 0.60]), 0.3, np.array([0.6, 0.6, 0.6, 1e-4, 1e-4, 1e-4]))
    geom = {
        "visible": {
            "descriptor": "flange_sobol128_centered_v1",
            "population_scale": [0.6, 0.6, 0.6, 1e-4, 1e-4, 1e-4],
            "amplitude": {
                "lo": [-5.0, -5.0],
                "hi": [5.0, 5.0],
                "mean": [0.0, 0.0],
                "std": [1.0, 1.0],
                "bias": [np.log(0.6), np.log(1e-4)],
                "coef": [[0.0, 0.0], [0.0, 0.0]],
            },
        },
        "hidden": {
            "descriptor": "flange_sobol128_centered_v1",
            "population_scale": [0.6, 0.6, 0.6, 1e-4, 1e-4, 1e-4],
            "amplitude": {
                "lo": [-5.0, -5.0],
                "hi": [5.0, 5.0],
                "mean": [0.0, 0.0],
                "std": [1.0, 1.0],
                "bias": [np.log(0.6), np.log(1e-4)],
                "coef": [[0.0, 0.0], [0.0, 0.0]],
            },
            "span_prior": [4.0] * 6,
            "span_uncertainty": 0.1,
        },
    }
    return V0Model(scale, np.zeros((291, 12)), np.full(6, 4.0), kern, kern, np.full(6, 1e-6), np.full(6, 1e-6), geom)


def test_chart_exp_position_and_jacobian_matches_public():
    rng = np.random.default_rng(123)
    N = 12
    xi_np = np.column_stack((rng.normal(0, 3.0, (N, 3)), rng.normal(0, 0.01, (N, 3))))
    p00_np = rng.uniform(-1.5, 1.5, (N, 3))
    rot_np = np.tile(np.eye(3), (N, 1, 1))
    nom_np = pose(p00_np, rot_np)

    pos_t, H_t = chart_exp_position_and_jacobian(torch.tensor(xi_np), torch.tensor(p00_np))
    pos_out = pos_t.numpy()
    H_out = H_t.numpy()

    for i in range(N):
        obs = Observation(p00_np[i], None)
        innov, H_ref = obs.local_model(nom_np[i], xi_np[i])
        np.testing.assert_allclose(pos_out[i], -innov, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(H_out[i], H_ref, atol=1e-6, rtol=1e-7)


def test_solver_full_matches_legacy_joint_posterior():
    """Verify exact equivalence of JointGPSolver.solve_full (EB off) against ger_joint.Posterior."""
    rng = np.random.default_rng(7)
    robot = Robot.from_public(_synthetic_robot_dict())
    U, M = 8, 5
    q_u = rng.uniform(-1.0, 1.0, (U, 6))
    q_q = rng.uniform(-1.0, 1.0, (M, 6))
    q_sup = np.repeat(q_u, 2, axis=0)
    mass_sup = np.tile(np.array([0.0, 8.0]), U)
    com_sup = np.tile(np.array([0.0, 0.0, 0.05]), (2 * U, 1))
    mass_q = np.full(M, 4.0)
    com_q = np.tile(np.array([0.0, 0.0, 0.05]), (M, 1))

    q_all = np.vstack((q_sup, q_q))
    B_all, mode, _ = build_basis(robot, q_all, np.r_[mass_sup, mass_q], np.vstack((com_sup, com_q)))
    assert mode == "full"
    B_sup, B_qry = B_all[:2 * U], B_all[2 * U:]

    d = 48
    mu_z = np.r_[np.zeros(42), np.full(6, 200.0)]
    chol_z = np.diag(np.r_[np.full(42, 0.5), np.full(6, 50.0)])
    r_scale = np.array([0.6, 0.6, 0.6, 1e-4, 1e-4, 1e-4])
    r_length = np.array([0.30, 0.36, 0.42, 0.48, 0.54, 0.60])
    shared_var = np.array([1e-4] * 3 + [1e-10] * 3)
    row_var = np.array([1e-4] * 3 + [1e-10] * 3)
    span = np.ptp(robot.limits, axis=1)

    z_true = mu_z + chol_z @ rng.normal(0, 0.1, d)
    z_true[42:] = np.maximum(z_true[42:], 50.0)
    y_obs = np.einsum("nab,b->na", B_sup, z_true) + rng.normal(0, 0.05, (2 * U, 6))

    kern = Kernel(r_length, 0.3, r_scale)
    centers = np.einsum("nab,b->na", B_sup, mu_z)
    obs_list = list(zip(y_obs - centers, [np.eye(6)] * len(y_obs)))
    post_ref = Posterior(kern, q_sup / span, obs_list, B_sup, mu_z, chol_z, shared_var, row_var, q_q / span)
    field_ref = post_ref.field("A", True)

    u_q, inv_np, cnt_np = np.unique(q_sup, axis=0, return_inverse=True, return_counts=True)
    prior = {
        "mu_z": torch.tensor(mu_z),
        "chol_z": torch.tensor(chol_z),
        "r_scale": torch.tensor(r_scale),
        "r_length": torch.tensor(r_length),
        "shared_var": torch.tensor(shared_var),
        "row_var": torch.tensor(row_var),
        "kappa": torch.tensor([30.0, 30.0]),
        "eb_strength": torch.tensor([0.0, 0.0]),
    }
    solver = JointGPSolver(eta=0.3, eb_refine=False, positive_e=False)
    res = solver.solve_full(
        torch.tensor(y_obs), torch.tensor(B_sup), torch.tensor(B_qry),
        torch.tensor(u_q / span), torch.tensor(q_q / span),
        torch.tensor(inv_np, dtype=torch.long), torch.tensor(cnt_np, dtype=torch.float64),
        prior,
    )

    np.testing.assert_allclose(res.z_map.numpy(), post_ref.mean, atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose((res.r_mean_norm * res.r_scale_eff[None]).numpy(), field_ref.mean, atol=1e-7, rtol=1e-7)


def test_phyj_all_5_views_permutation_ablations_and_gradients():
    rng = np.random.default_rng(42)
    rob_dict = _synthetic_robot_dict()
    robot = Robot.from_public(rob_dict)
    base = _synthetic_base()
    stats = fit_robot_graph_stats([robot])

    phys_mean = np.r_[np.zeros(42), np.full(6, 200.0)]
    phys_chol = np.diag(np.r_[np.full(42, 0.5), np.full(6, 50.0)])
    phys_shared = np.array([1e-4] * 3 + [1e-10] * 3)
    phys_row = np.array([1e-4] * 3 + [1e-10] * 3)
    model = PhyJDGP(
        base, stats, phys_mean, phys_chol, phys_shared, phys_row,
        config={"hidden": 32, "neural_width": 64, "gn_steps": 2, "dropout": 0.05},
    )

    q_sup = rng.uniform(-1.0, 1.0, (8, 6))
    q_qry = rng.uniform(-1.0, 1.0, (4, 6))
    chain = rob_dict["nominal_chain"]["value"]
    pre, post_m, axes, flange = (np.asarray(chain[k]) for k in ("joint_pre_m", "joint_post_m", "joint_axis_local", "link6_to_flange_m"))
    b_s, _, _ = chain_frames(q_sup, pre, axes, post_m)
    t_s = b_s[:, -1] @ flange
    b_q, _, _ = chain_frames(q_qry, pre, axes, post_m)
    t_q = b_q[:, -1] @ flange

    xi_true = np.column_stack((rng.normal(0, 1.0, (8, 3)), rng.normal(0, 1e-3, (8, 3))))
    obs_poses = np.array([chart_exp(xi_true[i]) @ t_s[i] for i in range(8)])

    sup_rows = tuple(Row(q_sup[i], t_s[i], t_s[i], np.asarray(float(i % 2) * 5.0), np.array([0.0, 0.0, 0.05])) for i in range(8))
    qry_rows = tuple(Row(q_qry[i], t_q[i], t_q[i], np.asarray(2.0), np.array([0.0, 0.0, 0.05])) for i in range(4))
    obs_full = tuple(Observation(obs_poses[i, :3, 3], obs_poses[i, :3, :3]) for i in range(8))
    obs_pos = tuple(Observation(obs_poses[i, :3, 3], None) for i in range(8))

    perm = rng.permutation(8)
    req_full = Request("A", robot, sup_rows, obs_full, qry_rows, np.arange(4), q_qry)
    req_perm = Request("A", robot, tuple(sup_rows[i] for i in perm), tuple(obs_full[i] for i in perm), qry_rows, np.arange(4), q_qry)
    req_pos = Request("A", robot, sup_rows, obs_pos, qry_rows, np.arange(4), q_qry)

    rob_nl = Robot.from_public(_synthetic_robot_dict(hide_load_rating=True))
    sup_nl = tuple(Row(q_sup[i], t_s[i], t_s[i], None, None) for i in range(8))
    qry_nl = tuple(Row(q_qry[i], t_q[i], t_q[i], None, None) for i in range(4))
    req_nl = Request("A", rob_nl, sup_nl, obs_full, qry_nl, np.arange(4), q_qry)

    rob_np = Robot.from_public(_synthetic_robot_dict(hide_physical=True, hide_load_rating=False))
    sup_np = tuple(Row(q_sup[i], t_s[i], None, np.asarray(float(i % 2) * 5.0), np.array([0.0, 0.0, 0.05])) for i in range(8))
    qry_np = tuple(Row(q_qry[i], t_q[i], None, np.asarray(2.0), np.array([0.0, 0.0, 0.05])) for i in range(4))
    req_np = Request("A", rob_np, sup_np, obs_full, qry_np, np.arange(4), q_qry)
    req_np_perm = Request("A", rob_np, tuple(sup_np[i] for i in perm), tuple(obs_full[i] for i in perm), qry_np, np.arange(4), q_qry)

    rob_nat = Robot.from_public(_synthetic_robot_dict(hide_physical=True, hide_load_rating=True))
    sup_nat = tuple(Row(q_sup[i], t_s[i], None, None, None) for i in range(8))
    qry_nat = tuple(Row(q_qry[i], t_q[i], None, None, None) for i in range(4))
    req_nat = Request("A", rob_nat, sup_nat, obs_full, qry_nat, np.arange(4), q_qry)

    # 1. All 5 views SPD & permutation invariance
    model.eval()
    pred = PhyJPredictor(model)
    pa1, pb1 = pred(req_full)
    pa2, pb2 = pred(req_perm)
    np.testing.assert_allclose(pa1.g_hat, pa2.g_hat, atol=1e-8)
    np.testing.assert_allclose(pa1.e_hat, pa2.e_hat, atol=1e-8)
    np.testing.assert_allclose(pa1.field.mean, pa2.field.mean, atol=1e-8)
    np.testing.assert_allclose(pa1.field.covariance(), pa2.field.covariance(), atol=1e-8)
    np.linalg.cholesky(pa1.field.covariance())
    np.linalg.cholesky(pb1.field.covariance())

    for req in (req_pos, req_nl, req_np, req_nat):
        pa, pb = pred(req)
        assert np.isfinite(pa.g_hat).all() and np.isfinite(pa.e_hat).all() and np.isfinite(pa.field.mean).all()
        np.linalg.cholesky(pa.field.covariance())
        np.linalg.cholesky(pb.field.covariance())

    pnp1, _ = pred(req_np)
    pnp2, _ = pred(req_np_perm)
    np.testing.assert_allclose(pnp1.g_hat, pnp2.g_hat, atol=1e-8)
    np.testing.assert_allclose(pnp1.e_hat, pnp2.e_hat, atol=1e-8)

    # 2. All 6 ablations smoke test across views
    for ab in VALID_ABLATIONS:
        if ab is None:
            continue
        m_ab = PhyJDGP(base, stats, phys_mean, phys_chol, phys_shared, phys_row, config={"hidden": 32, "neural_width": 64, "ablation": ab})
        m_ab.eval()
        p_ab = PhyJPredictor(m_ab)
        for req in (req_full, req_pos, req_nl, req_np, req_nat):
            pa, pb = p_ab(req)
            assert np.isfinite(pa.g_hat).all() and np.isfinite(pa.field.mean).all()
            np.linalg.cholesky(pa.field.covariance())

    # 3. Checkpoint save/load roundtrip
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "test.pt"
        model.save_checkpoint(ck)
        reloaded = PhyJDGP.load_checkpoint(ck, base, device="cpu")
        pa_r, _ = PhyJPredictor(reloaded)(req_full)
        np.testing.assert_allclose(pa1.g_hat, pa_r.g_hat, atol=1e-12)

    # 4. End-to-end differentiability check on both chain (full) and chainless (no_physical, native)
    model.train()
    r_axis = torch.tensor([0.7, 0.7, 0.7, 1e-4, 1e-4, 1e-4], dtype=torch.float64)
    span = np.ptp(robot.limits, axis=1)
    mass_all = np.r_[[float(i % 2) * 5.0 for i in range(8)], [2.0] * 4]
    com_all = np.tile([0.0, 0.0, 0.05], (12, 1))
    B_all, _, _ = build_basis(robot, np.vstack((q_sup, q_qry)), mass_all, com_all)
    res_f = model.predict_tensors(robot, q_sup, q_qry, q_qry, "full", B_sup=B_all[:8], B_qry=B_all[8:], y_obs=xi_true)
    loss_f = (res_f.g_hat ** 2).mean() + (res_f.e_hat ** 2).mean() + differentiable_block_nll(
        res_f, torch.tensor(q_qry / span), torch.zeros((4, 6), dtype=torch.float64), torch.arange(4), r_axis, 1.0
    )
    tcp_all = np.concatenate((t_s, t_q), axis=0)
    rx_np, ls_np = extract_chainless_features(np.vstack((q_sup, q_qry)), tcp_all, mass_all, com_all, 10.0)
    bt_all = base_tip_basis(tcp_all)
    res_np = model.predict_tensors(
        rob_np, q_sup, q_qry, q_qry, "no_physical",
        y_obs=xi_true, row_x_all=rx_np, load_scale_all=ls_np, bt_basis_all=bt_all,
    )
    loss_np = (res_np.g_hat ** 2).mean() + (res_np.e_hat ** 2).mean() + differentiable_block_nll(
        res_np, torch.tensor(q_qry / 4.0), torch.zeros((4, 6), dtype=torch.float64), torch.arange(4), r_axis, 1.0
    )
    (loss_f + loss_np).backward()
    grads_ok = [p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()]
    assert any(grads_ok)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_bootstrap_paired_diff_exact():
    rng = np.random.default_rng(9)
    N = 40
    ids = np.array([f"id_{i}" for i in range(N)])
    models = np.array(["M1"] * 20 + ["M2"] * 20)
    core_ref = np.full((N, 1, 14), 1.0)
    core_cand = np.full((N, 1, 14), 0.25)
    out = bootstrap_paired_diff(
        {"ids": ids, "models": models, "core": core_ref},
        {"ids": ids, "models": models, "core": core_cand},
        budget_idx=0, n_boot=200, seed=7,
    )
    # G_t is squared -> sqrt(1.0) - sqrt(0.25) = 0.5; A_joint_nll is linear -> 1.0 - 0.25 = 0.75
    assert abs(out["G_t"]["diff"] - 0.5) < 1e-9
    assert abs(out["A_joint_nll"]["diff"] - 0.75) < 1e-9
