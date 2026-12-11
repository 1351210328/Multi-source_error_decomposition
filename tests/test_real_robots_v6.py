"""Local unit test for Real-Robot Sim-to-Real adapters, counterfactuals, and 3D scoring."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ger_v6.real_robots_v6 import (  # noqa: E402
    RealRobotDatasetV6,
    _build_kr300_chain,
    _chain_fk_all,
    _chain_to_public_robot,
    _compute_denom_nm,
    _spatial_groups,
    build_real_request,
    compute_self_gravity_torque_norm,
    inject_physical_counterfactual,
)
from src.models.ger_phyj_v6.baselines_extra_v6 import PhysMLPBaselineV6, PhysMLPPredictorV6  # noqa: E402
from src.models.ger_phyj_v6.deep_baseline_v6 import DeepMLPBaselineV6, DeepMLPPredictorV6  # noqa: E402
from src.models.ger_phyj_v6.phyj_v6 import PhyJDGPv6  # noqa: E402
from src.models.ger_phyj_v6.real_adapter_v6 import (  # noqa: E402
    RealGenericPredictorAdapterV6,
    RealPhyJAdapterV6,
    RealPhysGPAdapterV6,
    RealPhysLSAdapterV6,
    score_real_3d,
)
from src.models.ger_v0.public import Robot  # noqa: E402


class TestRealRobotsV6(unittest.TestCase):
    def test_adapters_and_counterfactuals_end_to_end(self) -> None:
        rng = np.random.default_rng(7)
        pre, post, axes, flange, limits = _build_kr300_chain()
        pub = _chain_to_public_robot(pre, post, axes, flange, limits, total_mass_kg=1120.0, payload_rating_kg=300.0)
        robot = Robot.from_public(pub)
        q_rad = rng.uniform(-0.8, 0.8, size=(40, 6))
        nom_tcp = _chain_fk_all(q_rad, pre, axes, post, flange)
        obs_pos = nom_tcp[:, :3, 3] + rng.normal(0.0, 0.001, size=(40, 3))

        ds = RealRobotDatasetV6(
            name="KR300_MOCK",
            display_name="KR300 Mock",
            robot_public=pub,
            robot=robot,
            q_rad=q_rad,
            nominal_tcp_m=nom_tcp,
            obs_pos_m=obs_pos,
            payload_kg=rng.choice([4.0, 72.0, 120.0], size=40),
            payload_com_m=np.broadcast_to([0.16, -0.04, 0.05], (40, 3)).copy(),
            batch_id=np.array(["b1"] * 40),
            groups=_spatial_groups(q_rad),
            fk_residual_mm=1.0,
            denom_nm=_compute_denom_nm(robot),
            iso_repeatability_mm=0.06,
            literature_stiffness_range_nm_rad=(2e5, 3e6),
        )

        # Test self-weight torque & counterfactual injection
        tau, n23 = compute_self_gravity_torque_norm(ds)
        self.assertEqual(tau.shape, (40, 6))
        self.assertTrue(np.all(n23 >= 0.0))
        for kind in ("G", "E"):
            obs_i, dmm, mkg, comm = inject_physical_counterfactual(ds, kind, seed=11)
            self.assertEqual(obs_i.shape, (40, 3))
            self.assertTrue(np.isfinite(dmm).all() and np.linalg.norm(dmm) > 1e-4)

        with tempfile.TemporaryDirectory() as tmp:
            anchor = Path(tmp) / "anchor.npz"
            np.savez(
                anchor,
                phys_mean=np.r_[np.zeros(42), np.full(6, 0.05)],
                phys_chol=np.eye(48) * 0.05,
                phys_shared=np.full(6, 1e-4),
                phys_row=np.full(6, 1e-4),
                r_mean_sd=np.array([0.2, 0.2, 0.2, 2e-4, 2e-4, 2e-4]),
                r_arrival_sd=np.array([0.05, 0.05, 0.05, 5e-5, 5e-5, 5e-5]),
                r_length=np.full(6, 0.45),
                v0_rx_mean=np.zeros(35),
                v0_rx_sd=np.ones(35),
                v0_w_g=np.zeros((35, 6)),
                v0_b_g=np.zeros(6),
                v0_w_e=np.zeros((35, 6)),
                v0_b_e=np.zeros(6),
            )
            from src.models.ger_phyj.robot_graph import extract_robot_graph
            nd, ed = extract_robot_graph(robot)
            gstats = {
                "node_center": [0.0] * nd.shape[-1], "node_scale": [1.0] * nd.shape[-1],
                "edge_center": [0.0] * ed.shape[-1], "edge_scale": [1.0] * ed.shape[-1],
            }
            with np.load(anchor) as d:
                phyj = PhyJDGPv6(
                    gstats, d["phys_mean"], d["phys_chol"], d["phys_shared"], d["phys_row"],
                    d["r_mean_sd"], d["r_arrival_sd"], d["r_length"],
                    config={"hidden": 32, "neural_width": 64},
                )
            deep = DeepMLPBaselineV6(np.zeros(35), np.ones(35), np.array([0.2, 0.2, 0.2, 1e-4, 1e-4, 1e-4]), width=64, ctx_dim=32)
            pmlp = PhysMLPBaselineV6(np.zeros(35), np.ones(35), np.array([0.2, 0.2, 0.2, 1e-4, 1e-4, 1e-4]), width=64, ctx_dim=32)

            adapters = {
                "Phys-LS": RealPhysLSAdapterV6(anchor),
                "Phys-GP": RealPhysGPAdapterV6(anchor),
                "DeepMLP": RealGenericPredictorAdapterV6(DeepMLPPredictorV6(deep)),
                "Phys+MLP": RealGenericPredictorAdapterV6(PhysMLPPredictorV6(pmlp, anchor)),
                "PhyJ": RealPhyJAdapterV6(phyj),
                "PhyJ_Gonly": RealPhyJAdapterV6(phyj, g_only=True),
            }

            sup_idx = np.arange(0, 24)
            qry_idx = np.arange(24, 40)
            for inc_load, inc_chain in ((True, True), (False, True), (False, False)):
                req, y_q = build_real_request(ds, sup_idx, qry_idx, include_load=inc_load, include_chain=inc_chain)
                for name, fn in adapters.items():
                    pred = fn(req, denom_nm=ds.denom_nm)
                    sc = score_real_3d(pred, y_q)
                    self.assertTrue(np.isfinite(sc["rmse_3d_mm"]), f"{name} nonfinite rmse")
                    self.assertTrue(np.isfinite(sc["nll_3d"]), f"{name} nonfinite nll3d")
                    if name == "PhyJ" and inc_chain:
                        self.assertIsNotNone(pred.stiffness_nm_rad)
                        self.assertTrue(np.all(pred.stiffness_nm_rad > 0))


if __name__ == "__main__":
    unittest.main()
