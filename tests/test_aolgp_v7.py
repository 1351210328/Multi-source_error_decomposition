"""Machine-precision mathematical unit tests for AO-LGP (v7)."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ger_v6.data_v6 import UnifiedRequestV6  # noqa: E402
from src.ger_v6.real_robots_v6 import (  # noqa: E402
    _build_kr300_chain,
    _chain_fk_all,
    _chain_to_public_robot,
)
from src.models.ger_aolgp_v7.aolgp_model import (  # noqa: E402
    AOLGPPredictorV7,
    AOLGPv7,
    BoundaryOrthogonalLatentBasis,
    VALID_ABLATIONS_V7,
)
from src.models.ger_aolgp_v7.aolgp_solver import (  # noqa: E402
    AOLGPSolver,
    _mahalanobis_cone_schur_projection,
    build_operator_orthogonal_factors,
    eval_psi_factors,
    halton_sequence_6d,
)
from src.models.ger_aolgp_v7.real_adapter_v7 import RealAOLGPAdapterV7  # noqa: E402
from src.models.ger_phyj.basis import build_basis  # noqa: E402
from src.models.ger_phyj.neural_basis import base_tip_basis, extract_chainless_features  # noqa: E402
from src.models.ger_phyj.robot_graph import fit_robot_graph_stats  # noqa: E402
from src.models.ger_phyj.solver import matern32_ard  # noqa: E402
from src.models.ger_v0.data import visible  # noqa: E402
from src.models.ger_v0.public import Observation, Robot, Row  # noqa: E402


class TestAOLGPMathV7(unittest.TestCase):
    def test_exact_gaussian_conditioning_equivalence_6x6_and_diag(self) -> None:
        """Verify fast AOLGPSolver matches brute-force joint Gaussian conditioning to < 1e-8."""
        torch.manual_seed(42)
        U, M, M_nu, d = 7, 5, 16, 12
        g_dim = 8
        # Build repeated loads at U unique support configs (n = 15)
        inv_idx = torch.tensor([0, 0, 1, 1, 1, 2, 3, 3, 4, 5, 5, 6, 6, 6, 2], dtype=torch.long)
        n = len(inv_idx)
        counts = torch.bincount(inv_idx).to(torch.float64)

        X_sup_u = torch.rand((U, 6), dtype=torch.float64)
        X_qry_u = torch.rand((M, 6), dtype=torch.float64)
        X_nu = torch.tensor(halton_sequence_6d(M_nu), dtype=torch.float64)
        F_nu = torch.randn((M_nu, 6, d), dtype=torch.float64) * 0.4

        B_sup = torch.randn((n, 6, d), dtype=torch.float64) * 0.3
        B_qry = torch.randn((M, 6, d), dtype=torch.float64) * 0.3
        y_obs = torch.randn((n, 6), dtype=torch.float64)

        mu_z = torch.randn(d, dtype=torch.float64) * 0.2
        A_z = torch.randn((d, d), dtype=torch.float64) * 0.25
        cov_z = A_z @ A_z.T + 0.2 * torch.eye(d, dtype=torch.float64)
        chol_z = torch.linalg.cholesky(cov_z)

        r_length = torch.tensor([0.35, 0.40, 0.45, 0.50, 0.55, 0.60], dtype=torch.float64)
        r_scale = torch.tensor([0.5, 0.6, 0.55, 0.02, 0.025, 0.03], dtype=torch.float64)
        shared_var = torch.tensor([0.02, 0.02, 0.02, 1e-5, 1e-5, 1e-5], dtype=torch.float64)
        row_var = torch.tensor([0.01, 0.015, 0.012, 2e-5, 2e-5, 2e-5], dtype=torch.float64)
        ortho_lam = torch.full((6,), 0.05, dtype=torch.float64)

        _, P_nu, _ = build_operator_orthogonal_factors(X_nu, F_nu, chol_z, r_length, ortho_lam)

        # Full non-diagonal 6x6 heteroscedastic covariance on support configs
        G_rand = torch.randn((U, 6, 6), dtype=torch.float64) * 0.08
        rep_cov_sup_u = torch.matmul(G_rand, G_rand.transpose(-1, -2)) + 0.01 * torch.eye(6, dtype=torch.float64)[None]

        prior = {
            "mu_z": mu_z,
            "chol_z": chol_z,
            "r_scale": r_scale,
            "r_length": r_length,
            "shared_var": shared_var,
            "row_var": row_var,
            "kappa": torch.tensor([30.0, 30.0], dtype=torch.float64),
            "eb_strength": torch.zeros(2, dtype=torch.float64),  # gamma_eb = 1 for exact linear test
            "g_dim": g_dim,
        }
        solver = AOLGPSolver(eb_refine=False, positive_e=False, cone_schur=False, joint_marginalize=True)
        res = solver.solve_unified(
            mode="full",
            B_sup=B_sup,
            B_qry=B_qry,
            X_sup_u=X_sup_u,
            X_qry_u=X_qry_u,
            inv_idx=inv_idx,
            counts=counts,
            prior=prior,
            rep_cov_sup_u=rep_cov_sup_u,
            y_obs=y_obs,
            X_nu=X_nu,
            P_nu=P_nu,
        )

        # Brute-force exact Gaussian conditioning over (z [d], f_R(Q_S) [6U], f_R(Q_qry) [6M])
        X_all_u = torch.cat((X_sup_u, X_qry_u), dim=0)
        K0_all = matern32_ard(X_all_u, X_all_u, r_length, same=True)
        psi_all = eval_psi_factors(X_all_u, X_nu, P_nu, r_length)  # [6, U+M, d]
        tot_u = U + M
        Sigma_f = torch.zeros((6 * tot_u, 6 * tot_u), dtype=torch.float64)
        for a in range(6):
            K_perp_a = K0_all - (psi_all[a] @ psi_all[a].T)
            Sigma_f[a::6, a::6] = (r_scale[a] ** 2) * K_perp_a

        # Shared config discrepancy on Q_S
        Sigma_sh = torch.block_diag(*[torch.diag(shared_var) for _ in range(U)])
        # Observation mapping: y = B_sup_flat @ z + S_sel @ (f_S + sh_S) + eps_row
        B_sup_flat = B_sup.reshape(6 * n, d)
        B_qry_flat = B_qry.reshape(6 * M, d)
        S_sel = torch.zeros((6 * n, 6 * U), dtype=torch.float64)
        for i in range(n):
            u_i = int(inv_idx[i].item())
            S_sel[6 * i:6 * (i + 1), 6 * u_i:6 * (u_i + 1)] = torch.eye(6, dtype=torch.float64)

        Sigma_row_all = torch.block_diag(*[rep_cov_sup_u[int(inv_idx[i])] + torch.diag(row_var) for i in range(n)])
        Sigma_ff_SS = Sigma_f[:6 * U, :6 * U]
        Sigma_ff_SQ = Sigma_f[:6 * U, 6 * U:]
        Sigma_ff_QQ = Sigma_f[6 * U:, 6 * U:]

        Sigma_yy = (
            B_sup_flat @ cov_z @ B_sup_flat.T
            + S_sel @ (Sigma_ff_SS + Sigma_sh) @ S_sel.T
            + Sigma_row_all
        )
        mu_y = B_sup_flat @ mu_z
        dy = y_obs.reshape(-1) - mu_y
        alpha = torch.linalg.solve(Sigma_yy, dy)

        z_post_bf = mu_z + cov_z @ B_sup_flat.T @ alpha
        r_qry_bf = (Sigma_ff_SQ.T @ S_sel.T @ alpha).reshape(M, 6)

        # Brute-force posterior covariance of f_R(Q_qry) given y (marginalizing over unknown z!):
        # Cov(f_Q | y) = Sigma_ff_QQ - Cov(f_Q, y) @ Sigma_yy^{-1} @ Cov(y, f_Q)
        Cross_fq_y = Sigma_ff_SQ.T @ S_sel.T
        Post_fq_bf = Sigma_ff_QQ - Cross_fq_y @ torch.linalg.solve(Sigma_yy, Cross_fq_y.T)

        # Assemble solver's query R-field posterior covariance (Sigma_ff_QQ - red^T red + epi^T epi)
        s = res.r_scale_eff
        red_flat = (res.reduction * s[None, None, :]).reshape(res.reduction.shape[0], 6 * M)
        epi_flat = (res.epistemic * s[None, None, :]).reshape(res.epistemic.shape[0], 6 * M)
        Post_fq_solver = Sigma_ff_QQ - (red_flat.T @ red_flat) + (epi_flat.T @ epi_flat)

        self.assertLess(float(torch.max(torch.abs(res.z_map - z_post_bf))), 1e-8)
        self.assertLess(float(torch.max(torch.abs(res.r_mean_norm * s[None, :] - r_qry_bf))), 1e-8)
        self.assertLess(float(torch.max(torch.abs(Post_fq_solver - Post_fq_bf))), 1e-8)

        # Also verify diagonal fast path matches coupled 6x6 site path to < 1e-8 when rep_cov is zero/diagonal!
        res_diag_fast = solver.solve_unified(
            mode="full", B_sup=B_sup, B_qry=B_qry, X_sup_u=X_sup_u, X_qry_u=X_qry_u,
            inv_idx=inv_idx, counts=counts, prior=prior, rep_cov_sup_u=None,
            y_obs=y_obs, X_nu=X_nu, P_nu=P_nu,
        )
        zero_rep = torch.zeros((U, 6, 6), dtype=torch.float64)
        res_site_same = solver.solve_unified(
            mode="full", B_sup=B_sup, B_qry=B_qry, X_sup_u=X_sup_u, X_qry_u=X_qry_u,
            inv_idx=inv_idx, counts=counts, prior=prior, rep_cov_sup_u=zero_rep,
            y_obs=y_obs, X_nu=X_nu, P_nu=P_nu,
        )
        self.assertTrue(res_diag_fast.full_axis_mode)
        self.assertFalse(res_site_same.full_axis_mode)
        self.assertLess(float(torch.max(torch.abs(res_diag_fast.z_map - res_site_same.z_map))), 1e-7)
        self.assertLess(float(torch.max(torch.abs(res_diag_fast.r_mean_norm - res_site_same.r_mean_norm))), 1e-7)

    def test_theorem1_operator_orthogonal_zero_stealing(self) -> None:
        """Verify K_perp projects GP draws & posterior onto orthogonal complement of F_phys as lambda -> 0+."""
        torch.manual_seed(7)
        M_nu, d = 48, 10
        X_nu = torch.tensor(halton_sequence_6d(M_nu), dtype=torch.float64)
        F_nu = torch.randn((M_nu, 6, d), dtype=torch.float64)
        chol_z = torch.eye(d, dtype=torch.float64)
        r_length = torch.full((6,), 0.45, dtype=torch.float64)

        K0 = matern32_ard(X_nu, X_nu, r_length, same=True)
        _, P_nu, _ = build_operator_orthogonal_factors(
            X_nu, F_nu, chol_z, r_length, ortho_lambda=torch.full((6,), 1e-7, dtype=torch.float64)
        )
        psi_nu = eval_psi_factors(X_nu, X_nu, P_nu, r_length)
        K_perp_0 = K0 - (psi_nu[0] @ psi_nu[0].T)

        # Variance of physical projection F_{nu,0}^T f(X_nu) under K_perp vs K_0:
        A0 = F_nu[:, 0, :]
        proj_var_unproj = float(torch.trace(A0.T @ K0 @ A0))
        proj_var_ortho = float(torch.trace(A0.T @ K_perp_0 @ A0))
        self.assertLess(proj_var_ortho / proj_var_unproj, 1e-5)

    def test_mahalanobis_cone_schur_beats_euclidean_clamp(self) -> None:
        """Verify Mahalanobis Cone-Schur projection yields lower posterior energy than naive clamping."""
        torch.manual_seed(19)
        d, g_dim = 10, 7
        mu_z = torch.zeros(d, dtype=torch.float64)
        chol_z = torch.eye(d, dtype=torch.float64)
        # Create strong negative collinear coupling between z_G and z_E in posterior covariance
        R_mat = torch.randn((d, d), dtype=torch.float64)
        R_mat[:g_dim, g_dim:] -= 2.5
        inv_root = R_mat  # C = chol_z @ inv_root.T -> Sigma_post = R_mat.T @ R_mat
        C = chol_z @ inv_root.T
        Sigma_post = C @ C.T + 1e-8 * torch.eye(d, dtype=torch.float64)
        Lambda_post = torch.linalg.inv(Sigma_post)

        z_raw = torch.cat((torch.ones(g_dim, dtype=torch.float64), torch.tensor([-0.4, -0.3, 0.2], dtype=torch.float64)))
        z_schur, _ = _mahalanobis_cone_schur_projection(
            z_raw, mu_z, chol_z, inv_root, g_dim=g_dim, enable_cone=True, enable_schur=True
        )
        z_naive, _ = _mahalanobis_cone_schur_projection(
            z_raw, mu_z, chol_z, inv_root, g_dim=g_dim, enable_cone=True, enable_schur=False
        )
        e_schur = float((z_schur - z_raw) @ Lambda_post @ (z_schur - z_raw))
        e_naive = float((z_naive - z_raw) @ Lambda_post @ (z_naive - z_raw))
        self.assertTrue(torch.all(z_schur[g_dim:] > 0))
        self.assertLess(e_schur, e_naive * 0.5)

    def test_theorem2_boundary_orthogonality_and_all_views_end_to_end(self) -> None:
        """Verify P_{partial M}^perp orthogonality, zero query leakage, and all 5 views + 7 ablations."""
        pre, post, axes, flange, limits = _build_kr300_chain()
        pub = _chain_to_public_robot(pre, post, axes, flange, limits, total_mass_kg=1120.0, payload_rating_kg=300.0)
        robot = Robot.from_public(pub)
        g_stats = fit_robot_graph_stats([robot])

        rng = np.random.default_rng(123)
        q_all = rng.uniform(limits[:, 0] * 0.5, limits[:, 1] * 0.5, size=(20, 6))
        masses = rng.uniform(0.0, 210.0, size=20)
        coms = np.zeros((20, 3), dtype=np.float64)
        design_full, _, _ = build_basis(robot, q_all, masses, coms)
        tcps = _chain_fk_all(q_all, pre, axes, post, flange)

        # 1. Verify BoundaryOrthogonalLatentBasis support orthogonality & zero transductive query leakage
        lb = BoundaryOrthogonalLatentBasis(width=64, dropout=0.0).eval()
        rx, ls = extract_chainless_features(q_all, tcps, masses, coms, 300.0)
        bt = base_tip_basis(tcps)
        d1, _ = lb(
            torch.tensor(rx), torch.tensor(ls), torch.tensor(bt), n_sup=12,
            a2_sd=torch.ones(6, dtype=torch.float64), k1_len=torch.full((6,), 0.4, dtype=torch.float64),
            kappa=torch.full((2,), 30.0, dtype=torch.float64), eb_strength=torch.zeros(2, dtype=torch.float64),
            native=False, orthogonalize_boundary=True,
        )
        # Perturb query row 19 and ensure query row 12 design is bitwise identical!
        rx2, bt2 = rx.copy(), bt.copy()
        rx2[19] += 3.0
        bt2[19] *= 2.0
        d2, _ = lb(
            torch.tensor(rx2), torch.tensor(ls), torch.tensor(bt2), n_sup=12,
            a2_sd=torch.ones(6, dtype=torch.float64), k1_len=torch.full((6,), 0.4, dtype=torch.float64),
            kappa=torch.full((2,), 30.0, dtype=torch.float64), eb_strength=torch.zeros(2, dtype=torch.float64),
            native=False, orthogonalize_boundary=True,
        )
        self.assertLess(float(torch.max(torch.abs(d1[12] - d2[12])).detach().item()), 1e-12)

        # Check support-set weighted inner product <B_partial, Phi_static> is near 0
        w = lb.metric_weight[None, :, None]
        B_s = (d1[:12, :, :12] * w).reshape(-1, 12)
        P_s = (d1[:12, :, 12:36] * w).reshape(-1, 24)
        cos_max = float((torch.max(torch.abs(B_s.T @ P_s)) / (torch.norm(B_s) * torch.norm(P_s))).detach().item())
        self.assertLess(cos_max, 1e-3)

        # 2. End-to-end forward + backward across all 5 views & all 7 ablations
        phys_mean = np.r_[np.zeros(42), np.full(6, 0.05)]
        phys_chol = np.diag(np.r_[np.full(42, 0.3), np.full(6, 0.04)])
        phys_shared = np.array([0.02, 0.02, 0.02, 1e-6, 1e-6, 1e-6])
        phys_row = np.array([0.01, 0.01, 0.01, 1e-6, 1e-6, 1e-6])
        r_mean_sd = np.array([0.3, 0.3, 0.3, 2e-4, 2e-4, 2e-4])
        r_arr_sd = np.array([0.05, 0.05, 0.05, 4e-5, 4e-5, 4e-5])
        r_len = np.array([0.35, 0.4, 0.44, 0.48, 0.52, 0.58])

        for ab in VALID_ABLATIONS_V7:
            model = AOLGPv7(
                graph_stats=g_stats,
                phys_mean=phys_mean,
                phys_chol=phys_chol,
                phys_shared=phys_shared,
                phys_row=phys_row,
                r_mean_sd=r_mean_sd,
                r_arrival_sd=r_arr_sd,
                r_length=r_len,
                config={"hidden": 32, "neural_width": 64, "steps": 2, "ablation": ab},
            )
            model.train()
            # Backward check on 'full' view
            y_obs = rng.normal(0.0, 0.2, size=(12, 6))
            out = model.predict_tensors(
                robot=robot,
                q_sup=q_all[:12],
                q_qry=q_all[12:],
                q_qry_unique=q_all[12:],
                mode="full",
                B_sup=design_full[:12],
                B_qry=design_full[12:],
                y_obs=y_obs,
            )
            loss = (out.base.g_hat ** 2).mean() + (out.base.e_hat ** 2).mean() + out.pred_cov_qry.mean() + out.pac_kl
            loss.backward()
            self.assertTrue(math.isfinite(float(loss.item())))

            # Official Predictor check across all 5 views + RealAOLGPAdapterV7 check
            model.eval()
            pred_fn = AOLGPPredictorV7(model)
            real_adapter = RealAOLGPAdapterV7(model)
            for view in ("full", "no_orientation", "no_load", "no_physical", "native"):
                pub_v = dict(pub)
                if view in ("no_physical", "native"):
                    pub_v = {
                        **pub,
                        "nominal_chain": {"mask": False, "value": None},
                        "link_mass_kg": {"mask": False, "value": None},
                        "link_com_body_m": {"mask": False, "value": None},
                    }
                rob_v = Robot.from_public(pub_v)
                has_l = view not in ("no_load", "native")
                has_r = view != "no_orientation"
                sup_rows = [
                    Row(
                        q=q_all[i], flange=tcps[i], tcp=tcps[i],
                        mass=np.array(masses[i]) if has_l else None, com=coms[i] if has_l else None,
                    )
                    for i in range(12)
                ]
                qry_rows = [
                    Row(
                        q=q_all[i], flange=tcps[i], tcp=tcps[i],
                        mass=np.array(masses[i]) if has_l else None, com=coms[i] if has_l else None,
                    )
                    for i in range(12, 20)
                ]
                obs = [
                    Observation(
                        position=tcps[i, :3, 3] + rng.normal(0.0, 5e-4, size=3),
                        orientation=tcps[i, :3, :3] if has_r else None,
                    )
                    for i in range(12)
                ]
                req = UnifiedRequestV6(
                    support_budget=12,
                    view=view,
                    robot=rob_v,
                    support=tuple(sup_rows),
                    observations=tuple(obs),
                    query=tuple(qry_rows),
                    query_q=q_all[12:],
                    indices=np.arange(8, dtype=int),
                )
                pred = pred_fn(req)
                self.assertEqual(pred.y_hat.shape, (8, 6))
                self.assertTrue(np.all(np.isfinite(pred.y_hat)))
                blk_cov = pred.block_covariance_fn(np.array([0, 2, 5]))
                self.assertEqual(blk_cov.shape, (18, 18))
                self.assertGreater(float(np.linalg.eigvalsh(blk_cov).min()), 0.0)
                if view in ("no_orientation", "no_load", "native"):
                    r3d = real_adapter(req, denom_nm=25000.0)
                    self.assertEqual(r3d.y_pos_mm.shape, (8, 3))
                    self.assertTrue(np.all(np.isfinite(r3d.y_pos_mm)))


if __name__ == "__main__":
    unittest.main()
