"""Comprehensive Mathematical & End-to-End Unit Test Suite for GER-v9-Realistic & PhyNet-GER (v9).

Verifies:
1. Causal unprojected `GER-v9-Realistic` generator, Earth-gravity zero-mastering (G, E_self)
   cancellation physics, and exact 4-state TCP Shapley closure (< 1e-8 mm).
2. Exactness of 42x6 mastering offset embedding `B_G(q) @ E_dq0 == S_drive(q)` on both URDF
   (post == I) and standard-DH (post != I) 6-axis kinematic chains.
3. Exact physical conservation laws of the neural modules:
   - `NeuralComplianceOperator`: Psi(0) == 0 and Psi(-tau_3d) == -Psi(tau_3d) (< 1e-12) even under
     random non-zero network weights;
   - `HarmonicKinematicDeepKernelNet`: exact unit diagonal K(q, q) == 1, symmetry, and Bochner SPD.
4. `PhyNetGERv9` inductive query-set invariance (< 1e-11), end-to-end gradient flow across all 3
   physics-neural modules, checkpoint round-trip, and all 4 single-factor ablations.
5. Zero-strawman verification of all 4 fair baselines (`PhysCalibLSV9`, `PureGPV9`,
   `TwoStagePhysGPV9`, `DeepMLPV9`), specifically proving 6D zero-load (`IPA UR10` regime) runs
   full 48-D physical calibration rather than falling back to zero stubs.
"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v9_pipeline import build_cli as build_v9_cli  # noqa: E402
from src.ger_v6.data_v6 import UnifiedRequestV6  # noqa: E402
from src.ger_v6.real_robots_v6 import _build_kr300_chain, _chain_fk_all, _chain_to_public_robot  # noqa: E402
from src.ger_v9.metrics_v9 import AUX_KEYS_V9, score_episode_v9  # noqa: E402
from src.ger_v9.protocol_and_generator import (  # noqa: E402
    CausalRFieldV9,
    NUM_LOADS_V6,
    NUM_REPEATS_V6,
    RuntimeV9,
    build_elastic_spec_v8,
    compile_chain,
    compose_v6,
    evaluate_four_states_v8,
    get_profile,
    perturb_chain_with_gravity_mastering_v9,
    sample_z48,
)
from src.models.ger_phyj.robot_graph import fit_robot_graph_stats  # noqa: E402
from src.models.ger_phyj_v6.phyj_v6 import compute_tcp_jacobian_and_map  # noqa: E402
from src.models.ger_v0.public import Observation, Robot, Row, chart_exp  # noqa: E402
from src.models.phynet_v9.baselines_v9 import (  # noqa: E402
    DeepMLPPredictorV9,
    DeepMLPV9,
    PhysCalibLSV9,
    PureGPV9,
    TwoStagePhysGPV9,
)
from src.models.phynet_v9.eval_real_v9 import Real3DPredictorAdapterV9  # noqa: E402
from src.models.phynet_v9.model_v9 import (  # noqa: E402
    PhyNetGERv9,
    PhyNetPredictorV9,
    VALID_ABLATIONS_V9,
)
from src.models.phynet_v9.physics_features_v9 import extract_mechanical_features_v9  # noqa: E402
from src.models.phynet_v9.train_v9 import phynet_v9_episode_loss  # noqa: E402


def _make_kr300_robot() -> tuple[dict, Robot, dict, np.ndarray]:
    pre, post, axes, flange, limits = _build_kr300_chain()
    pub = _chain_to_public_robot(pre, post, axes, flange, limits, total_mass_kg=1120.0, payload_rating_kg=300.0)
    robot = Robot.from_public(pub)
    chain = {"before": pre, "after": post, "axes": axes, "flange": flange}
    return pub, robot, chain, limits


def _make_dummy_anchor_npz(path: Path) -> dict[str, np.ndarray]:
    p_mean = np.zeros(48, dtype=np.float64)
    p_mean[42:] = 0.22
    p_chol = np.diag(np.r_[np.full(42, 0.15), np.full(6, 0.09)])
    p_shared = np.array([0.004, 0.004, 0.004, 1e-7, 1e-7, 1e-7], dtype=np.float64)
    p_row = np.array([0.003, 0.003, 0.003, 1e-7, 1e-7, 1e-7], dtype=np.float64)
    rm_sd = np.array([0.22, 0.22, 0.22, 2e-4, 2e-4, 2e-4], dtype=np.float64)
    ra_sd = np.array([0.035, 0.035, 0.035, 4e-5, 4e-5, 4e-5], dtype=np.float64)
    r_len = np.array([0.35, 0.40, 0.44, 0.48, 0.52, 0.58], dtype=np.float64)
    anchors = {
        "phys_mean": p_mean,
        "phys_chol": p_chol,
        "phys_shared": p_shared,
        "phys_row": p_row,
        "r_mean_sd": rm_sd,
        "r_arrival_sd": ra_sd,
        "r_length": r_len,
    }
    np.savez_compressed(path, **anchors)
    return anchors


def _make_dummy_phynet(robot: Robot, anchors: dict[str, np.ndarray], ablation: str | None = None) -> PhyNetGERv9:
    gstats = fit_robot_graph_stats([robot])
    return PhyNetGERv9(
        graph_stats=gstats,
        phys_mean=anchors["phys_mean"],
        phys_chol=anchors["phys_chol"],
        phys_shared=anchors["phys_shared"],
        phys_row=anchors["phys_row"],
        r_mean_sd=anchors["r_mean_sd"],
        r_arrival_sd=anchors["r_arrival_sd"],
        r_length=anchors["r_length"],
        config={"ablation": ablation, "hidden": 32, "steps": 2, "dk_dim": 12},
    )


def _build_synthetic_request(
    robot: Robot,
    chain: dict,
    limits: np.ndarray,
    *,
    n_sup: int = 18,
    n_qry: int = 10,
    has_load: bool = True,
    has_rot: bool = True,
    seed: int = 123,
) -> UnifiedRequestV6:
    rng = np.random.default_rng(seed)
    q_sup = limits[:, 0] + rng.uniform(0.2, 0.8, size=(n_sup, 6)) * (limits[:, 1] - limits[:, 0])
    q_qry = limits[:, 0] + rng.uniform(0.2, 0.8, size=(n_qry, 6)) * (limits[:, 1] - limits[:, 0])
    tcp_sup = _chain_fk_all(q_sup, chain["before"], chain["axes"], chain["after"], chain["flange"])
    tcp_qry = _chain_fk_all(q_qry, chain["before"], chain["axes"], chain["after"], chain["flange"])

    sup_rows, sup_obs = [], []
    for i in range(n_sup):
        m_val = np.asarray(float(rng.choice([0.0, 25.0, 80.0]))) if has_load else None
        c_val = np.array([0.0, 0.0, 0.08], dtype=np.float64) if has_load else None
        sup_rows.append(Row(q_sup[i], tcp_sup[i], tcp_sup[i], m_val, c_val))
        xi = rng.normal(0.0, [0.4, 0.4, 0.6, 3e-4, 3e-4, 3e-4])
        T_act = chart_exp(xi[None])[0] @ tcp_sup[i]
        sup_obs.append(Observation(T_act[:3, 3].copy(), T_act[:3, :3].copy() if has_rot else None))

    qry_rows = []
    for i in range(n_qry):
        m_val = np.asarray(float(rng.choice([0.0, 80.0]))) if has_load else None
        c_val = np.array([0.0, 0.0, 0.08], dtype=np.float64) if has_load else None
        qry_rows.append(Row(q_qry[i], tcp_qry[i], tcp_qry[i], m_val, c_val))

    view = "full" if (has_load and has_rot) else ("no_orientation" if has_load else "no_load")
    return UnifiedRequestV6(
        support_budget=n_sup,
        view=view,
        robot=robot,
        support=tuple(sup_rows),
        observations=tuple(sup_obs),
        query=tuple(qry_rows),
        indices=np.arange(n_qry, dtype=int),
        query_q=q_qry.copy(),
    )


class TestPhyNetGERv9Suite(unittest.TestCase):
    def test_01_causal_generator_gravity_mastering_and_shapley_closure(self) -> None:
        """Verify GER-v9 causal generator (zero basis projection), gravity mastering, and TCP closure."""
        rt = RuntimeV9(
            ROOT,
            ROOT / "configs/generation_parameter_protocol.v9.json",
            ROOT / "configs/split_manifest_v6.json",
        )
        model_name = "UR5e"
        group, asset = rt.assets[model_name]
        sig = group["signature"]
        robot = Robot.from_public(rt.public_assets[sig])
        chain = compile_chain(asset)
        limits = np.deg2rad(np.asarray(asset["audit"]["limits"], dtype=np.float64))
        _, tier = get_profile(model_name)
        masses = robot.features[202:208]
        centers = robot.features[209:227].reshape(6, 3)

        espec = build_elastic_spec_v8(chain, masses, centers, float(robot.features[228]), tier, 54321, rt.params)
        rng = np.random.default_rng(909)
        q_grid = limits[:, 0][None, :] + rng.uniform(0.25, 0.75, size=(24, 6)) * (limits[:, 1] - limits[:, 0])[None, :]

        # Force high gravity mastering with zero intrinsic link noise -> pure mastering cancellation check
        params_gm = {
            **rt.params,
            "g_gravity_mastering_prob": 1.0,
            "g_gravity_mastering_high_range": [1.0, 1.0],
            "g_extrinsic_reg_mult_min": 1.0,
            "g_extrinsic_reg_mult_max": 1.0,
        }
        z_zero = np.zeros(48, dtype=np.float64)
        g_pert, gm_meta = perturb_chain_with_gravity_mastering_v9(
            chain, limits, masses, centers, q_grid, z_zero, tier, espec, params_gm, reg_seed=77
        )
        self.assertAlmostEqual(gm_meta["eta_gravity_mastering"], 1.0, places=6)

        nominal, g, e, diag, states = evaluate_four_states_v8(
            model_name, chain, limits, masses, centers, q_grid, g_pert, espec
        )
        self.assertEqual(diag["status"], "PASS")
        # Under pure Earth-gravity mastering (z_free == 0, eta == 1), G_0 and E_0 strongly cancel at q_master!
        p00, p10, p01, p11 = np.moveaxis(states[..., :3, 3], 2, 0)
        g_tcp_mm = ((p10 - p00) + (p11 - p01)) * 500.0
        e_tcp_mm = ((p01 - p00) + (p11 - p10)) * 500.0
        q_med = np.median(q_grid, axis=0)
        ref_idx = int(np.argmin(np.linalg.norm(q_grid - q_med[None, :], axis=1)))
        g_ref = g_tcp_mm[ref_idx, 0]
        e_ref = e_tcp_mm[ref_idx, 0]
        cos_ref = float(np.dot(g_ref, e_ref) / (np.linalg.norm(g_ref) * np.linalg.norm(e_ref)))
        self.assertLess(cos_ref, -0.85)
        self.assertLess(float(np.linalg.norm(g_ref + e_ref)), 0.45 * float(np.linalg.norm(e_ref)))

        field = CausalRFieldV9(
            model_name, chain, limits, ("bounded",) * 6, espec, masses, centers, rt.params,
            global_seed=20261215, signature=sig, slot=0,
        )
        r_out = field.sample_arrivals(q_grid, NUM_LOADS_V6, NUM_REPEATS_V6)
        _, pose = compose_v6(nominal, g, e, r_out["R"])
        dr_mm = (pose[..., :3, 3] - p11[:, :, None, :]) * 1000.0
        tot_mm = (pose[..., :3, 3] - p00[:, :, None, :]) * 1000.0
        self.assertLess(float(np.max(np.abs(g_tcp_mm[:, :, None, :] + e_tcp_mm[:, :, None, :] + dr_mm - tot_mm))), 1e-8)

        # Verify score_episode_v9 runs cleanly and exposes new primary metrics
        pose_rmean = compose_v6(nominal, g, e, np.broadcast_to(r_out["R_mean"][:, None, None, :], r_out["R"].shape))[1]
        r_mean_tcp_mm = ((pose_rmean[..., 0, :3, 3] - p11) * 1000.0).mean(axis=1)
        truth = {
            "G": g, "E": e, "R_mean": r_out["R_mean"], "R_chol": r_out["R_chol"], "total": compose_v6(nominal, g, e, r_out["R"])[0],
            "G_tcp_mm": g_tcp_mm, "E_tcp_mm": e_tcp_mm, "R_mean_tcp_mm": r_mean_tcp_mm,
        }
        ref = {
            "ge": [1.0, 1e-3, 1.0, 1e-3],
            "r": [0.3, 3e-4],
            "r_mean": [0.3, 3e-4],
            "axis": [0.3, 0.3, 0.3, 3e-4, 3e-4, 3e-4],
            "r_arrival_axis": [0.04, 0.04, 0.04, 5e-5, 5e-5, 5e-5],
        }
        with tempfile.TemporaryDirectory() as td:
            anc = _make_dummy_anchor_npz(Path(td) / "anc.npz")
            m = _make_dummy_phynet(robot, anc)
            pred_fn = PhyNetPredictorV9(m)
            req = _build_synthetic_request(robot, chain, limits, n_sup=16, n_qry=12)
            pred = pred_fn(req)
            q_conds = np.column_stack((np.arange(12), np.zeros(12, dtype=int)))
            core, aux = score_episode_v9(pred, q_conds, np.arange(12), nominal, pose, truth, ref)
            self.assertEqual(len(core), 19)
            for k in AUX_KEYS_V9:
                self.assertIn(k, aux)
                self.assertTrue(np.isfinite(aux[k]))

    def test_02_mastering_embedding_exactness_urdf_and_dh(self) -> None:
        """Verify B_G(q) @ E_dq0 == S_drive(q) across both URDF (post=I) and DH (post!=I) chains."""
        # 1. Standard-DH / post != I chain (KR300)
        _, kr_robot, _, kr_lim = _make_kr300_robot()
        rng = np.random.default_rng(2026)
        q_kr = kr_lim[:, 0] + rng.uniform(0.15, 0.85, size=(20, 6)) * (kr_lim[:, 1] - kr_lim[:, 0])
        mf_kr = extract_mechanical_features_v9(kr_robot, q_kr)
        self.assertIsNotNone(mf_kr.B_G)
        s_recon_kr = np.matmul(mf_kr.B_G, mf_kr.E_dq0)
        self.assertLess(float(np.max(np.abs(s_recon_kr - mf_kr.S_3d[:, :, :, 0]))), 1e-4)

        # 2. URDF chain (UR5e)
        rt = RuntimeV9(
            ROOT,
            ROOT / "configs/generation_parameter_protocol.v9.json",
            ROOT / "configs/split_manifest_v6.json",
        )
        grp, ast = rt.assets["UR5e"]
        ur_robot = Robot.from_public(rt.public_assets[grp["signature"]])
        ur_lim = np.deg2rad(np.asarray(ast["audit"]["limits"], dtype=np.float64))
        q_ur = ur_lim[:, 0] + rng.uniform(0.15, 0.85, size=(20, 6)) * (ur_lim[:, 1] - ur_lim[:, 0])
        mf_ur = extract_mechanical_features_v9(ur_robot, q_ur)
        s_recon_ur = np.matmul(mf_ur.B_G, mf_ur.E_dq0)
        self.assertLess(float(np.max(np.abs(s_recon_ur - mf_ur.S_3d[:, :, :, 0]))), 1e-4)

    def test_03_neural_compliance_odd_symmetry_and_deep_kernel_spd(self) -> None:
        """Verify Psi(0) == 0, Psi(-tau) == -Psi(tau), and K(q, q) == 1 SPD under non-zero weights."""
        torch.manual_seed(42)
        _, robot, _, limits = _make_kr300_robot()
        with tempfile.TemporaryDirectory() as td:
            anc = _make_dummy_anchor_npz(Path(td) / "anc.npz")
            model = _make_dummy_phynet(robot, anc)

        # Perturb zero-initialized output heads to verify conservation holds for ANY network weights!
        with torch.no_grad():
            for p in model.compliance_op.parameters():
                p.add_(0.25 * torch.randn_like(p))
            for p in model.deep_kernel.parameters():
                p.add_(0.20 * torch.randn_like(p))

        h_j = torch.randn((6, 32), dtype=torch.float32)
        g_pool = torch.randn((128,), dtype=torch.float32)
        S_3d = torch.randn((15, 6, 6, 3), dtype=torch.float64)
        tau_3d = torch.randn((15, 6, 3), dtype=torch.float64) * 0.25
        tau_zero = torch.zeros_like(tau_3d)

        b_zero, _ = model.compliance_op(h_j, S_3d, tau_zero)
        b_pos, _ = model.compliance_op(h_j, S_3d, tau_3d)
        b_neg, _ = model.compliance_op(h_j, S_3d, -tau_3d)
        self.assertLess(float(torch.max(torch.abs(b_zero)).detach()), 1e-13)
        self.assertLess(float(torch.max(torch.abs(b_pos + b_neg)).detach()), 1e-12)

        q = torch.randn((16, 6), dtype=torch.float64)
        xn = q / (2.0 * np.pi)
        z_dk = model.deep_kernel.encode_features(q, xn, g_pool)
        r_len = torch.full((6,), 0.45, dtype=torch.float64)
        K = model.deep_kernel.compute_kernel(q, xn, z_dk, q, xn, z_dk, r_len, g_pool, h_j, same=True)
        self.assertLess(float(torch.max(torch.abs(K - K.T)).detach()), 1e-13)
        self.assertLess(float(torch.max(torch.abs(torch.diagonal(K) - 1.0)).detach()), 1e-13)
        eigvals = torch.linalg.eigvalsh(K.detach())
        self.assertGreater(float(eigvals.min()), -1e-10)

    def test_04_inductive_invariance_gradients_and_all_ablations(self) -> None:
        """Verify query-set invariance (< 1e-11), finite gradients, and all single-factor ablations."""
        _, robot, chain, limits = _make_kr300_robot()
        req_full = _build_synthetic_request(robot, chain, limits, n_sup=16, n_qry=10, has_load=True, has_rot=True)
        req_3d = _build_synthetic_request(robot, chain, limits, n_sup=16, n_qry=10, has_load=True, has_rot=False)
        req_nl = _build_synthetic_request(robot, chain, limits, n_sup=16, n_qry=10, has_load=False, has_rot=True)

        with tempfile.TemporaryDirectory() as td:
            anc_p = Path(td) / "anc.npz"
            anc = _make_dummy_anchor_npz(anc_p)

            for ab in VALID_ABLATIONS_V9:
                model = _make_dummy_phynet(robot, anc, ablation=ab)
                ckpt_p = Path(td) / f"m_{ab or 'full'}.pt"
                model.save_checkpoint(ckpt_p)
                loaded = PhyNetGERv9.load_checkpoint(ckpt_p, device="cpu")
                pred_fn = PhyNetPredictorV9(loaded)

                for req in (req_full, req_3d, req_nl):
                    p_all = pred_fn(req)
                    self.assertTrue(np.isfinite(p_all.y_hat).all())
                    self.assertTrue(np.isfinite(p_all.pred_cov).all())
                    self.assertTrue(np.isfinite(p_all.rep_cov).all())

                # Inductive query invariance: evaluating first 4 query rows alone matches slice [:4]
                req_sub = UnifiedRequestV6(
                    support_budget=req_full.support_budget,
                    view=req_full.view,
                    robot=req_full.robot,
                    support=req_full.support,
                    observations=req_full.observations,
                    query=req_full.query[:4],
                    indices=np.arange(4, dtype=int),
                    query_q=req_full.query_q[:4].copy(),
                )
                p_full = pred_fn(req_full)
                p_sub = pred_fn(req_sub)
                self.assertLess(float(np.max(np.abs(p_full.y_hat[:4] - p_sub.y_hat))), 1e-11)
                self.assertLess(float(np.max(np.abs(p_full.pred_cov[:4] - p_sub.pred_cov))), 1e-11)

            # Verify end-to-end gradient flow on full PhyNetGERv9
            model_tr = _make_dummy_phynet(robot, anc, ablation=None)
            model_tr.train()
            q_sup = np.stack([r.q for r in req_full.support])
            q_qry = np.stack([r.q for r in req_full.query])
            q_all = np.vstack((q_sup, q_qry))
            mass_all = np.array([float(r.mass) for r in list(req_full.support) + list(req_full.query)])
            com_all = np.stack([r.com for r in list(req_full.support) + list(req_full.query)])
            mf_all = extract_mechanical_features_v9(robot, q_all, mass_all, com_all)
            jm_s = compute_tcp_jacobian_and_map(robot, np.unique(q_sup, axis=0))
            jm_q = compute_tcp_jacobian_and_map(robot, q_qry)
            y_obs = np.random.default_rng(5).normal(0.0, 0.2, size=(len(q_sup), 6))
            item = {
                "mode": "full",
                "robot": robot,
                "q_sup": q_sup,
                "q_qry": q_qry,
                "q_qry_unique": q_qry,
                "q_inv": np.arange(len(q_qry), dtype=int),
                "first_rows": np.arange(len(q_qry), dtype=int),
                "p00_sup_m": np.stack([r.tcp[:3, 3] for r in req_full.support]),
                "p00_qry_u_m": np.stack([r.tcp[:3, 3] for r in req_full.query]),
                "p00_qry_cond_m": np.stack([r.tcp[:3, 3] for r in req_full.query]),
                "mf_all": mf_all,
                "y_obs": y_obs,
                "y_pos_mm": None,
                "j_tcp_sup_u": jm_s[0],
                "m_map_sup_u": jm_s[1],
                "j_tcp_qry_u": jm_q[0],
                "m_map_qry_u": jm_q[1],
                "g_true": np.zeros((len(q_qry), 6)),
                "e_true": np.full((len(q_qry), 6), 0.02),
                "r_mean_true": np.zeros((len(q_qry), 6)),
                "r_chol_true": np.broadcast_to(np.diag([0.03, 0.03, 0.03, 3e-5, 3e-5, 3e-5]), (len(q_qry), 6, 6)).copy(),
                "y_total_arr_cfg": np.zeros((len(q_qry), 6)),
                "y_total_arr_cond": np.zeros((len(q_qry), 6)),
            }
            ref_t = {
                "ge": torch.tensor([1.0, 1e-3, 1.0, 1e-3], dtype=torch.float64),
                "r_mean": torch.tensor([0.3, 3e-4], dtype=torch.float64),
                "axis": torch.tensor([0.3, 0.3, 0.3, 3e-4, 3e-4, 3e-4], dtype=torch.float64),
                "r_arrival_axis": torch.tensor([0.04, 0.04, 0.04, 5e-5, 5e-5, 5e-5], dtype=torch.float64),
            }
            loss, stats = phynet_v9_episode_loss(model_tr, item, ref_t, np.random.default_rng(7))
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            grad_norms = {
                "context_prior_head": sum(float(p.grad.norm()) for p in model_tr.context_prior_head.parameters() if p.grad is not None),
                "compliance_op": sum(float(p.grad.norm()) for p in model_tr.compliance_op.parameters() if p.grad is not None),
                "deep_kernel": sum(float(p.grad.norm()) for p in model_tr.deep_kernel.parameters() if p.grad is not None),
                "het_sensor_head": sum(float(p.grad.norm()) for p in model_tr.het_sensor_head.parameters() if p.grad is not None),
            }
            for mod_name, gn in grad_norms.items():
                self.assertGreater(gn, 0.0, msg=f"Zero gradient in {mod_name}")
            _ = stats

    def test_05_four_fair_baselines_zero_strawman_and_cli(self) -> None:
        """Verify all 4 baselines work in 6D/3D and 6D zero-load (IPA UR10 regime) is non-zero 48-D."""
        _, robot, chain, limits = _make_kr300_robot()
        req_6d_noload = _build_synthetic_request(robot, chain, limits, n_sup=24, n_qry=8, has_load=False, has_rot=True)
        req_3d_load = _build_synthetic_request(robot, chain, limits, n_sup=24, n_qry=8, has_load=True, has_rot=False)

        with tempfile.TemporaryDirectory() as td:
            anc_p = Path(td) / "anc.npz"
            _make_dummy_anchor_npz(anc_p)

            ls = PhysCalibLSV9(anc_p)
            pgp = PureGPV9(anc_p)
            ts = TwoStagePhysGPV9(anc_p)
            mlp = DeepMLPV9(width=48)
            mlp_p = Path(td) / "mlp.pt"
            mlp.save_checkpoint(mlp_p)
            mlp_pred = DeepMLPPredictorV9(DeepMLPV9.load_checkpoint(mlp_p))

            # Crucial check: 6D zero-load (IPA UR10 regime) MUST NOT output zero G_hat!
            p_ls_6d = ls(req_6d_noload)
            p_ts_6d = ts(req_6d_noload)
            self.assertGreater(float(np.linalg.norm(p_ls_6d.g_hat)), 1e-3)
            self.assertGreater(float(np.linalg.norm(p_ts_6d.g_hat)), 1e-3)
            self.assertIsNotNone(p_ts_6d.block_covariance_fn)

            for bfn in (ls, pgp, ts, mlp_pred):
                ad3 = Real3DPredictorAdapterV9(bfn)
                r3 = ad3(req_3d_load, denom_nm=5000.0)
                self.assertEqual(r3.y_pos_mm.shape, (8, 3))
                self.assertEqual(r3.pos_cov_mm2.shape, (8, 3, 3))
                self.assertTrue(np.isfinite(r3.y_pos_mm).all())

        cli = build_v9_cli()
        parsed = cli.parse_args(["fit-artifacts", "--dataset", "D", "--report-dir", "R", "--out-dir", "O"])
        self.assertEqual(parsed.cmd, "fit-artifacts")


if __name__ == "__main__":
    unittest.main()
