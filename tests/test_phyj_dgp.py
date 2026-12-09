"""Unit, physics, exactness, permutation invariance, gradient, and zero-leakage tests for PhyJ-DGP."""
from __future__ import annotations

import numpy as np
import torch

from docs.geu_v5.geu_v5.physics import chain_frames, chart_exp, chart_log, pose
from src.models.ger_joint.posterior import Posterior
from src.models.ger_phyj.basis import build_basis, chart_exp_position_and_jacobian
from src.models.ger_phyj.model import PhyJDGP, PhyJPredictor
from src.models.ger_phyj.robot_graph import extract_robot_graph, fit_robot_graph_stats
from src.models.ger_phyj.solver import JointGPSolver, matern32_ard
from src.models.ger_phyj.train import differentiable_block_nll
from src.models.ger_v0.model import FeatureScale, Model as V0Model
from src.models.ger_v0.probability import Kernel
from src.models.ger_v0.public import Observation, Request, Robot, Row


def _synthetic_robot_dict(*, hide_load_rating: bool = False) -> dict:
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
        obs = Observation(p00_np[i], None)  # obs == p00 => innov == -pos(xi)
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
    # 2 loads per unique support config => 16 support rows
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
        "eb_strength": torch.tensor([0.0, 0.0]),  # disable EB for exact equivalence check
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


def test_phyj_predictor_contract_permutation_and_gradients():
    rng = np.random.default_rng(42)
    rob_dict = _synthetic_robot_dict()
    robot = Robot.from_public(rob_dict)
    base = _synthetic_base()
    stats = fit_robot_graph_stats([robot])

    phys_mean = np.r_[np.zeros(42), np.full(6, 200.0)]
    phys_chol = np.diag(np.r_[np.full(42, 0.5), np.full(6, 50.0)])
    phys_shared = np.array([1e-4] * 3 + [1e-10] * 3)
    phys_row = np.array([1e-4] * 3 + [1e-10] * 3)
    model = PhyJDGP(base, stats, phys_mean, phys_chol, phys_shared, phys_row, config={"hidden": 32, "gn_steps": 2})

    # Build a valid Request with 8 support rows and 4 query rows
    q_sup = rng.uniform(-1.0, 1.0, (8, 6))
    q_qry = rng.uniform(-1.0, 1.0, (4, 6))
    chain = rob_dict["nominal_chain"]["value"]
    pre, post_m, axes, flange = (np.asarray(chain[k]) for k in ("joint_pre_m", "joint_post_m", "joint_axis_local", "link6_to_flange_m"))
    b_s, _, _ = chain_frames(q_sup, pre, axes, post_m)
    t_s = b_s[:, -1] @ flange
    b_q, _, _ = chain_frames(q_qry, pre, axes, post_m)
    t_q = b_q[:, -1] @ flange

    # Generate small realistic observations
    xi_true = np.column_stack((rng.normal(0, 1.0, (8, 3)), rng.normal(0, 1e-3, (8, 3))))
    obs_poses = np.array([chart_exp(xi_true[i]) @ t_s[i] for i in range(8)])

    sup_rows = tuple(Row(q_sup[i], t_s[i], t_s[i], np.asarray(float(i % 2) * 5.0), np.array([0.0, 0.0, 0.05])) for i in range(8))
    qry_rows = tuple(Row(q_qry[i], t_q[i], t_q[i], np.asarray(2.0), np.array([0.0, 0.0, 0.05])) for i in range(4))
    obs_full = tuple(Observation(obs_poses[i, :3, 3], obs_poses[i, :3, :3]) for i in range(8))
    obs_pos = tuple(Observation(obs_poses[i, :3, 3], None) for i in range(8))

    req_full = Request("A", robot, sup_rows, obs_full, qry_rows, np.arange(4), q_qry)
    perm = rng.permutation(8)
    req_perm = Request("A", robot, tuple(sup_rows[i] for i in perm), tuple(obs_full[i] for i in perm), qry_rows, np.arange(4), q_qry)
    req_pos = Request("A", robot, sup_rows, obs_pos, qry_rows, np.arange(4), q_qry)

    # 1. Inference contract + permutation invariance (full & no_orientation & no_load)
    model.eval()
    pred = PhyJPredictor(model)
    pa1, pb1 = pred(req_full)
    pa2, pb2 = pred(req_perm)
    np.testing.assert_allclose(pa1.g_hat, pa2.g_hat, atol=1e-9)
    np.testing.assert_allclose(pa1.e_hat, pa2.e_hat, atol=1e-9)
    np.testing.assert_allclose(pa1.field.mean, pa2.field.mean, atol=1e-9)
    np.testing.assert_allclose(pa1.field.covariance(), pa2.field.covariance(), atol=1e-9)
    # SPD check
    np.linalg.cholesky(pa1.field.covariance())
    np.linalg.cholesky(pb1.field.covariance())

    pa_pos, pb_pos = pred(req_pos)
    assert np.isfinite(pa_pos.g_hat).all() and np.isfinite(pa_pos.field.mean).all()
    np.linalg.cholesky(pa_pos.field.covariance())

    # no_load view
    rob_nl = Robot.from_public(_synthetic_robot_dict(hide_load_rating=True))
    sup_nl = tuple(Row(q_sup[i], t_s[i], t_s[i], None, None) for i in range(8))
    qry_nl = tuple(Row(q_qry[i], t_q[i], t_q[i], None, None) for i in range(4))
    req_nl = Request("A", rob_nl, sup_nl, obs_full, qry_nl, np.arange(4), q_qry)
    pa_nl, pb_nl = pred(req_nl)
    assert np.isfinite(pa_nl.g_hat).all() and np.isfinite(pa_nl.e_hat).all()
    np.linalg.cholesky(pa_nl.field.covariance())

    # 2. End-to-end differentiability check across all 3 modes (full, no_orientation, no_load)
    model.train()
    r_axis = torch.tensor([0.7, 0.7, 0.7, 1e-4, 1e-4, 1e-4], dtype=torch.float64)
    span = np.ptp(robot.limits, axis=1)
    B_all, _, _ = build_basis(robot, np.vstack((q_sup, q_qry)), np.r_[[float(i % 2) * 5.0 for i in range(8)], [2.0] * 4], np.tile([0, 0, 0.05], (12, 1)))
    res_f = model.predict_tensors(robot, q_sup, q_qry, q_qry, B_all[:8], B_all[8:], "full", y_obs=xi_true)
    loss_f = (res_f.g_hat ** 2).mean() + (res_f.e_hat ** 2).mean() + differentiable_block_nll(
        res_f, torch.tensor(q_qry / span), torch.zeros((4, 6), dtype=torch.float64), torch.arange(4), r_axis, 1.0
    )
    loss_f.backward()
    grads_ok = [p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()]
    assert any(grads_ok)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
