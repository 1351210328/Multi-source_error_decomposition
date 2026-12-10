"""Comprehensive physical, mathematical, and end-to-end contract unit tests for GER-v6.

Runnable directly with standard library unittest (`python -m unittest tests/test_ger_v6.py`) or pytest.
"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ger_v6.data_v6 import EpisodeV6, GridV6  # noqa: E402
from src.ger_v6.elastic_v6 import (  # noqa: E402
    LOAD_FRACTIONS_V6,
    NUM_LOADS_V6,
    _compliance_map,
    _differential_stiffness,
    evaluate_four_states_v6,
)
from src.ger_v6.episodes_v6 import NUM_REPEATS_V6  # noqa: E402
from src.ger_v6.generator_v6 import (  # noqa: E402
    MODES,
    RuntimeV6,
    generate_installation_v6,
    validate_shard_v6,
)
from src.ger_v6.geometry_v6 import perturb_chain_v6  # noqa: E402
from src.ger_v6.metrics_v6 import (  # noqa: E402
    UNIFIED_CORE_KEYS,
    UnifiedPredictionV6,
    score_unified_episode_v6,
)
from src.ger_v6.r_field_v6 import InstallationRFieldV6  # noqa: E402
from src.ger_v6.robots_v6 import ROBOT_PROFILES, TIERS  # noqa: E402


class TestGERv6(unittest.TestCase):
    runtime_v6: RuntimeV6

    @classmethod
    def setUpClass(cls) -> None:
        cls.runtime_v6 = RuntimeV6(
            ROOT,
            ROOT / "configs/generation_parameter_protocol.v6.json",
            ROOT / "configs/split_manifest_v6.json",
        )

    def test_all_65_models_covered_and_tiered(self) -> None:
        self.assertEqual(len(self.runtime_v6.assets), 65)
        self.assertEqual(set(self.runtime_v6.assets.keys()), set(ROBOT_PROFILES.keys()))
        t1 = TIERS["tier1_harmonic_cobot"]
        t2 = TIERS["tier2_compact_industrial"]
        t3 = TIERS["tier3_medium_hybrid_rv"]
        t4 = TIERS["tier4_heavy_all_rv"]
        self.assertTrue(t1.dref_base_rad > t2.dref_base_rad > t3.dref_base_rad > t4.dref_base_rad > 0.0)
        self.assertTrue(t1.dref_wrist_rad > t2.dref_wrist_rad > t3.dref_wrist_rad > t4.dref_wrist_rad > 0.0)

    def test_r_field_same_q_exact_smooth_and_independent_arrivals(self) -> None:
        case = self.runtime_v6.build_case("UR5e", 0)
        rf = InstallationRFieldV6(
            "UR5e", case.chain, case.limits, MODES, self.runtime_v6.params,
            global_seed=91001, signature=case.signature, slot=0,
        )
        q_mid = 0.5 * (case.limits[:, 0] + case.limits[:, 1])
        q_near = q_mid + np.array([1e-3, -1e-3, 1e-3, -1e-3, 1e-3, -1e-3])
        q_far = q_mid + np.array([0.8, -0.6, 0.7, -0.8, 0.7, -0.6])

        # 1. Exact determinism: same q must yield bit-for-bit identical distribution parameters
        p1 = rf.distribution_params(q_mid)
        p2 = rf.distribution_params(q_mid.copy())
        self.assertTrue(np.array_equal(p1["mu_chart"], p2["mu_chart"]))
        self.assertTrue(np.array_equal(p1["cov_chart"], p2["cov_chart"]))
        self.assertTrue(np.array_equal(p1["chol_chart"], p2["chol_chart"]))

        # 2. Smooth continuity: nearby q yields slightly different yet much closer parameters than far q
        p_near = rf.distribution_params(q_near)
        p_far = rf.distribution_params(q_far)
        d_mu_near = float(np.linalg.norm(p1["mu_tcp"][:3] - p_near["mu_tcp"][:3]))
        d_mu_far = float(np.linalg.norm(p1["mu_tcp"][:3] - p_far["mu_tcp"][:3]))
        d_cov_near = float(np.linalg.norm(p1["cov_tcp"][:3, :3] - p_near["cov_tcp"][:3, :3]))
        d_cov_far = float(np.linalg.norm(p1["cov_tcp"][:3, :3] - p_far["cov_tcp"][:3, :3]))
        self.assertGreater(d_mu_near, 0.0)
        self.assertLess(d_mu_near, 0.05 * d_mu_far)
        self.assertGreater(d_cov_near, 0.0)
        self.assertLess(d_cov_near, 0.05 * d_cov_far)

        # 3. Independent per-arrival sampling across loads and repeats + Monte Carlo moment consistency
        q_batch = np.stack([q_mid, q_near, q_far], axis=0)
        arr = rf.sample_arrivals(q_batch, NUM_LOADS_V6, 2000)
        r_draws = arr["R"]  # (3, 8, 2000, 6)
        self.assertFalse(np.allclose(r_draws[:, 0, 0, :], r_draws[:, 1, 0, :]))
        emp_mean = r_draws[0].reshape(-1, 6).mean(axis=0)
        emp_cov = np.cov(r_draws[0].reshape(-1, 6), rowvar=False)
        true_cov = p1["chol_chart"] @ p1["chol_chart"].T
        self.assertTrue(np.allclose(emp_mean, p1["mu_chart"], atol=0.025, rtol=0.06))
        self.assertTrue(np.allclose(emp_cov, true_cov, atol=0.025, rtol=0.10))

    def test_distinct_installations_have_distinct_r_fields(self) -> None:
        case0 = self.runtime_v6.build_case("UR5e", 0)
        rf0 = InstallationRFieldV6(
            "UR5e", case0.chain, case0.limits, MODES, self.runtime_v6.params,
            global_seed=91001, signature=case0.signature, slot=0,
        )
        rf1 = InstallationRFieldV6(
            "UR5e", case0.chain, case0.limits, MODES, self.runtime_v6.params,
            global_seed=91001, signature=case0.signature, slot=1,
        )
        meta0 = rf0.summary_metadata()
        meta1 = rf1.summary_metadata()
        self.assertNotEqual(meta0["kappa_mu"], meta1["kappa_mu"])
        self.assertNotEqual(meta0["lengths_mu"], meta1["lengths_mu"])
        self.assertNotEqual(meta0["kappa_rep"], meta1["kappa_rep"])
        self.assertNotEqual(meta0["joint_rep_factors"], meta1["joint_rep_factors"])
        self.assertNotEqual(meta0["gamma_sigma"], meta1["gamma_sigma"])
        self.assertNotEqual(meta0["sigma_q0_rad"], meta1["sigma_q0_rad"])

        q_test = (
            np.linspace(0.25, 0.75, 16)[:, None]
            * (case0.limits[:, 1] - case0.limits[:, 0])[None, :]
            + case0.limits[:, 0][None, :]
        )
        p0 = rf0.distribution_params(q_test)
        p1 = rf1.distribution_params(q_test)
        self.assertGreater(float(np.linalg.norm(p0["mu_tcp"][:, :3] - p1["mu_tcp"][:, :3])), 0.1)
        self.assertGreater(float(np.linalg.norm(p0["cov_tcp"][:, :3, :3] - p1["cov_tcp"][:, :3, :3])), 1e-4)

    def test_g_restores_mastering_zero_offset_and_axial_tolerance(self) -> None:
        case = self.runtime_v6.build_case("M-710iC/50", 0)
        q = np.zeros((4, 6), dtype=float)
        q[:, 1] = np.linspace(-0.3, 0.3, 4)

        z_master = np.zeros(48, dtype=float)
        z_master[1] = 1.5
        gp_master = perturb_chain_v6(case.chain, z_master, case.tier, self.runtime_v6.params)
        self.assertNotEqual(gp_master.delta_q0_rad[1], 0.0)
        _, g_m, _, diag_m, _ = evaluate_four_states_v6(
            case.model, case.chain, case.limits, case.mass, case.com, q, gp_master, case.espec
        )
        self.assertEqual(diag_m["status"], "PASS")
        self.assertGreater(float(np.linalg.norm(g_m[..., :3])), 0.5)

        z_axial = np.zeros(48, dtype=float)
        local_axis_idx = int(np.argmax(case.chain["axes"][1]))
        z_axial[6 + 5 * 1 + local_axis_idx] = 1.8
        gp_axial = perturb_chain_v6(case.chain, z_axial, case.tier, self.runtime_v6.params)
        _, g_ax, _, diag_ax, _ = evaluate_four_states_v6(
            case.model, case.chain, case.limits, case.mass, case.com, q, gp_axial, case.espec
        )
        self.assertEqual(diag_ax["status"], "PASS")
        self.assertGreater(float(np.linalg.norm(g_ax[..., :3])), 0.1)

    def test_e_80pct_loads_and_smooth_lost_motion(self) -> None:
        self.assertEqual(NUM_LOADS_V6, 8)
        self.assertEqual(float(LOAD_FRACTIONS_V6.min()), 0.0)
        self.assertEqual(float(LOAD_FRACTIONS_V6.max()), 0.80)

        k = np.array([1e5] * 6)
        lm = np.array([8e-5] * 6)
        tau0 = np.array([15.0] * 6)
        tau = np.linspace(-100.0, 100.0, 21)[:, None] * np.ones((1, 6))
        d = _compliance_map(tau, k, lm, tau0)
        self.assertTrue(np.allclose(d + _compliance_map(-tau, k, lm, tau0), 0.0, atol=1e-15))
        self.assertTrue(np.all(np.diff(d[:, 0]) > 0.0))

        k_diff_zero = _differential_stiffness(np.zeros(6), k, lm, tau0)
        k_diff_high = _differential_stiffness(np.full(6, 100.0), k, lm, tau0)
        self.assertTrue(np.all(k_diff_zero < k_diff_high))
        self.assertTrue(np.all(k_diff_high <= k + 1e-9))

    def test_full_shard_generation_and_unified_oracle_scoring(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            receipt = generate_installation_v6(self.runtime_v6, "UR5e", 21000, tmp_path)
            self.assertEqual(receipt["observations"], 400 * NUM_LOADS_V6 * NUM_REPEATS_V6)
            shard_dir = tmp_path / f"{receipt['request']['fk_signature']}.21000"
            validate_shard_v6(shard_dir, receipt)

            case = self.runtime_v6.build_case("UR5e", 0)
            with np.load(shard_dir / "observations.npz", allow_pickle=False) as obs, np.load(
                shard_dir / "truth.npz", allow_pickle=False
            ) as truth_npz, np.load(shard_dir / "episodes.npz", allow_pickle=False) as ep_npz:
                truth = {k: truth_npz[k] for k in truth_npz.files}
                robot_meta = {
                    "nominal_chain": {"mask": True, "value": {
                        "joint_pre_m": case.chain["before"].tolist(),
                        "joint_post_m": case.chain["after"].tolist(),
                        "joint_axis_local": case.chain["axes"].tolist(),
                        "link6_to_flange_m": case.chain["flange"].tolist(),
                    }},
                    "joint_limits_rad": {"mask": True, "value": case.limits.tolist()},
                    "payload_rating_kg": {"mask": True, "value": 5.0},
                }
                grid = GridV6(
                    obs["q_rad"], obs["nominal_m"], obs["payload_kg"], obs["payload_com_m"],
                    robot_meta, obs["pose_m"],
                )
                ep = EpisodeV6(grid, ep_npz, fold=0, repeats=1)
                reqs = list(ep.public_requests("full", shard_dir.name, budgets=(32, 512)))
                self.assertEqual([r.support_budget for r in reqs], [32, 512])

                q_idx, l_idx = ep.query.T
                r_chol = truth["R_chol"][ep.configs]
                r_cov = np.einsum("nij,nkj->nik", r_chol, r_chol)
                r_mean_q = truth["R_mean"][ep.configs]
                g_q = truth["G"][q_idx, l_idx]
                e_q = truth["E"][q_idx, l_idx]
                y_hat = g_q + e_q + r_mean_q[ep.indices]

                oracle_pred = UnifiedPredictionV6(
                    g_hat=g_q,
                    e_hat=e_q,
                    y_hat=y_hat,
                    config_indices=ep.indices,
                    r_mean=r_mean_q,
                    r_marginal_cov=r_cov,
                )
                ref = {
                    "ge": [1.5, 0.001, 1.0, 0.001],
                    "r": [0.35, 0.0002],
                    "axis": [0.2, 0.2, 0.2, 1e-4, 1e-4, 1e-4],
                }
                core, aux = score_unified_episode_v6(
                    oracle_pred, ep.query, ep.configs, grid.nominal, grid.actual, truth, ref
                )
                metrics = dict(zip(UNIFIED_CORE_KEYS, core))
                self.assertLess(metrics["G_t"], 1e-24)
                self.assertLess(metrics["E_t"], 1e-24)
                self.assertLess(metrics["R_mean_t"], 1e-24)
                self.assertLess(abs(metrics["field_kl"]), 1e-9)
                self.assertLess(metrics["field_w2"], 1e-9)
                self.assertTrue(0.90 <= float(aux["coverage"][2]) <= 0.99)


if __name__ == "__main__":
    unittest.main()
