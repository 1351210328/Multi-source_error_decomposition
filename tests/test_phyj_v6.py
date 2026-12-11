"""Unit & smoke tests for GER-v6 baselines (V0, Phys, DeepMLP) and Model H_v6 (PhyJ-DGP v6)."""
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

from src.ger_v6.data_v6 import EpisodeV6, GridV6  # noqa: E402
from src.ger_v6.generator_v6 import RuntimeV6, generate_installation_v6  # noqa: E402
from src.ger_v6.metrics_v6 import score_unified_episode_v6  # noqa: E402
from src.models.ger_phyj.basis import build_basis  # noqa: E402
from src.models.ger_phyj.neural_basis import base_tip_basis, extract_chainless_features  # noqa: E402
from src.models.ger_phyj.robot_graph import NODE_DIM, EDGE_DIM  # noqa: E402
from src.models.ger_phyj_v6.deep_baseline_v6 import DeepMLPBaselineV6, DeepMLPPredictorV6  # noqa: E402
from src.models.ger_phyj_v6.phyj_v6 import (  # noqa: E402
    PhyJDGPv6,
    PhyJPredictorV6,
    VALID_ABLATIONS_V6,
    compute_tcp_jacobian_and_map,
)
from src.models.ger_phyj_v6.priors_v6 import PhysBaselineV6, V0BaselineV6  # noqa: E402
from src.models.ger_phyj_v6.train_v6 import ALL_VIEWS_V6, phyj_v6_episode_loss  # noqa: E402
from src.models.ger_v0.data import nominal_assets  # noqa: E402
from src.models.ger_v0.public import Robot  # noqa: E402


class TestPhyJv6(unittest.TestCase):
    def test_all_models_and_5_views_forward_backward_and_score(self) -> None:
        rt = RuntimeV6(
            ROOT,
            ROOT / "configs/generation_parameter_protocol.v6.json",
            ROOT / "configs/split_manifest_v6.json",
        )
        assets = nominal_assets(rt.manifest)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rec = generate_installation_v6(rt, "UR5e", 21009, tmp_path)
            sig = rec["request"]["fk_signature"]
            sdir = tmp_path / f"{sig}.21009"

            # Create synthetic anchor file for unit test
            anchor = tmp_path / "anchor.npz"
            np.savez(
                anchor,
                phys_mean=np.r_[np.zeros(42), np.full(6, 0.2)],
                phys_chol=np.eye(48) * 0.1,
                phys_shared=np.array([1e-3] * 3 + [1e-8] * 3),
                phys_row=np.array([2e-3] * 3 + [2e-8] * 3),
                r_mean_sd=np.array([0.25] * 3 + [1e-4] * 3),
                r_arrival_sd=np.array([0.03] * 3 + [2e-5] * 3),
                r_length=np.array([0.35, 0.4, 0.44, 0.48, 0.52, 0.58]),
                v0_rx_mean=np.zeros(35),
                v0_rx_sd=np.ones(35),
                v0_w_g=np.zeros((35, 6)),
                v0_b_g=np.zeros(6),
                v0_w_e=np.zeros((35, 6)),
                v0_b_e=np.zeros(6),
            )
            gstats = {
                "node_center": [0.0] * NODE_DIM,
                "node_scale": [1.0] * NODE_DIM,
                "edge_center": [0.0] * EDGE_DIM,
                "edge_scale": [1.0] * EDGE_DIM,
            }
            ref = {
                "ge": [1.5, 0.001, 1.0, 0.001],
                "r": [0.35, 0.0002],
                "axis": [0.22, 0.22, 0.22, 1e-4, 1e-4, 1e-4],
                "cuts": [0.45, 0.75],
            }

            with np.load(sdir / "observations.npz") as obs, np.load(sdir / "truth.npz") as tnpz, np.load(
                sdir / "episodes.npz"
            ) as epz:
                truth = {k: tnpz[k] for k in tnpz.files}
                grid = GridV6(
                    obs["q_rad"], obs["nominal_m"], obs["payload_kg"], obs["payload_com_m"],
                    assets[sig], obs["pose_m"],
                )
                ep = EpisodeV6(grid, epz, fold=0, repeats=1)

                # Test V0_v6, Phys_v6, DeepMLP_v6, and PhyJDGPv6 across all 5 views
                v0 = V0BaselineV6(anchor)
                phys = PhysBaselineV6(anchor)
                deep = DeepMLPPredictorV6(DeepMLPBaselineV6(np.zeros(35), np.ones(35), np.asarray(ref["axis"], dtype=np.float32)))
                with np.load(anchor) as d:
                    phyj = PhyJDGPv6(
                        gstats, d["phys_mean"], d["phys_chol"], d["phys_shared"], d["phys_row"],
                        d["r_mean_sd"], d["r_arrival_sd"], d["r_length"],
                        config={"hidden": 32, "neural_width": 64},
                    )
                phyj_pred = PhyJPredictorV6(phyj)

                for view in ALL_VIEWS_V6:
                    req = next(ep.public_requests(view, sdir.name, budgets=(32,)))
                    for model_fn in (v0, phys, deep, phyj_pred):
                        pred = model_fn(req)
                        core, aux = score_unified_episode_v6(
                            pred, ep.query, ep.configs, grid.nominal, grid.actual, truth, ref
                        )
                        self.assertTrue(np.isfinite(core).all(), f"Nonfinite core for {model_fn} on {view}")

                # Verify differentiable backward pass of PhyJDGPv6 across full + no_orientation + no_load + native
                phyj.train()
                ref_t = {
                    "ge": torch.tensor(ref["ge"], dtype=torch.float64),
                    "r": torch.tensor(ref["r"], dtype=torch.float64),
                    "axis": torch.tensor(ref["axis"], dtype=torch.float64),
                }
                rng = np.random.default_rng(7)
                sup = ep.support[:24]
                sq, sl, sk = sup.T
                sel_q = ep.configs[:20]
                qq = np.repeat(sel_q, 2)
                ql = np.tile([0, 5], len(sel_q))
                q_sup = grid.q[sq]
                q_qry = grid.q[qq]
                q_qry_u = grid.q[sel_q]
                q_all = np.vstack((q_sup, q_qry))
                nom_all = np.concatenate((grid.nominal[sq, sl], grid.nominal[qq, ql]), axis=0)
                act_sup = grid.actual[sq, sl, sk]
                from docs.geu_v5.geu_v5.physics import chart_log
                y_obs = chart_log(act_sup @ np.linalg.inv(grid.nominal[sq, sl]))

                for mode in ("full", "no_orientation", "no_load", "no_physical", "native"):
                    phyj.zero_grad()
                    robot = Robot.from_public(grid.robot_view(mode))
                    has_load = mode not in ("no_load", "native")
                    m_all = np.concatenate((grid.loads[sl], grid.loads[ql])) if has_load else None
                    c_all = np.vstack((grid.com[sl], grid.com[ql])) if has_load else None
                    item = {
                        "mode": mode,
                        "robot": robot,
                        "q_sup": q_sup,
                        "q_qry": q_qry,
                        "q_qry_unique": q_qry_u,
                        "g_true": truth["G"][qq, ql],
                        "e_true": truth["E"][qq, ql],
                        "r_mean_true": truth["R_mean"][sel_q],
                        "r_chol_true": truth["R_chol"][sel_q],
                        "r_arr_true": truth["R"][sel_q, 0, 0],
                    }
                    if mode in ("no_physical", "native"):
                        rating = float(robot.features[228]) if bool(robot.features[229]) else None
                        rx, ls = extract_chainless_features(q_all, nom_all, m_all, c_all, rating)
                        item.update(row_x_all=rx, load_scale_all=ls, bt_basis_all=base_tip_basis(nom_all), y_obs=y_obs)
                    else:
                        des, _, eu = build_basis(robot, q_all, m_all, c_all)
                        j_t, m_t = compute_tcp_jacobian_and_map(robot, q_qry_u)
                        item.update(B_sup=des[:24], B_qry=des[24:], j_tcp_qry=j_t, m_map_qry=m_t)
                        if mode == "no_orientation":
                            item["y_pos_mm"] = 1000.0 * (act_sup[:, :3, 3] - grid.nominal[sq, sl, :3, 3])
                            item["p00_m"] = grid.nominal[sq, sl, :3, 3]
                        else:
                            item["y_obs"] = y_obs
                            if eu is not None:
                                item["e_unit_sup"] = eu[:24]
                    loss, _ = phyj_v6_episode_loss(phyj, item, ref_t, rng)
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()

                # Verify all 6 ablation configs instantiate and run full view cleanly
                with np.load(anchor) as d:
                    for ab in VALID_ABLATIONS_V6:
                        if ab is None:
                            continue
                        m_ab = PhyJDGPv6(
                            gstats, d["phys_mean"], d["phys_chol"], d["phys_shared"], d["phys_row"],
                            d["r_mean_sd"], d["r_arrival_sd"], d["r_length"],
                            config={"hidden": 32, "neural_width": 64, "ablation": ab},
                        )
                        req = next(ep.public_requests("full", sdir.name, budgets=(32,)))
                        pred = PhyJPredictorV6(m_ab)(req)
                        self.assertTrue(np.isfinite(pred.y_hat).all(), f"Ablation {ab} produced nonfinite y_hat")

                # Verify new perfect-paper baselines (Phys-LS_v6 & Phys+MLP_v6) and diagnostics
                from src.models.ger_phyj_v6.baselines_extra_v6 import (
                    PhysLSBaselineV6,
                    PhysMLPBaselineV6,
                    PhysMLPPredictorV6,
                )
                from scripts.eval_v6_perfect_suite import _diag_one_record, _DIAG_CTX

                phys_ls = PhysLSBaselineV6(anchor)
                with np.load(anchor) as d:
                    pmlp = PhysMLPBaselineV6(d["v0_rx_mean"], d["v0_rx_sd"], np.asarray(ref["axis"], dtype=np.float32), width=64, ctx_dim=32)
                pmlp_ckpt = tmp_path / "phys_mlp_test.pt"
                pmlp.save_checkpoint(pmlp_ckpt)
                pmlp_loaded = PhysMLPBaselineV6.load_checkpoint(pmlp_ckpt)
                pmlp_pred = PhysMLPPredictorV6(pmlp_loaded, anchor)

                for view in ALL_VIEWS_V6:
                    req = next(ep.public_requests(view, sdir.name, budgets=(32,)))
                    for name, pred_fn in (("Phys-LS", phys_ls), ("Phys+MLP", pmlp_pred)):
                        pred = pred_fn(req)
                        self.assertTrue(np.isfinite(pred.y_hat).all(), f"{name} {view} nonfinite")
                        core, _ = score_unified_episode_v6(pred, ep.query, ep.configs, grid.nominal, grid.actual, truth, ref)
                        self.assertTrue(np.isfinite(core).all(), f"{name} {view} core nonfinite")

                # Verify repeats=2 & repeats=3 episodes work cleanly
                for rep_k in (1, 2, 3):
                    ep_r = EpisodeV6(grid, epz, fold=0, repeats=rep_k)
                    req_r = next(ep_r.public_requests("full", sdir.name, budgets=(48,)))
                    pred_r = phyj_pred(req_r)
                    self.assertIsNotNone(phyj_pred.last_rep_cov)
                    self.assertEqual(phyj_pred.last_rep_cov.shape, (len(ep_r.configs), 6, 6))
                    self.assertTrue(np.isfinite(pred_r.y_hat).all())

                # Verify diagnostic worker (8-load backlash, heteroscedastic alignment, crosstalk)
                class _MockRec:
                    model = "test_robot"
                    tier = "tier1_harmonic_cobot"
                    directory = sdir.name

                class _MockTestDS:
                    def grid(self, r):
                        return grid
                    def test_labels(self, r):
                        return truth
                    def episodes(self, r, g, repeats=1):
                        return [EpisodeV6(g, epz, fold=0, repeats=repeats)]

                _DIAG_CTX["predictor"] = phyj_pred
                _DIAG_CTX["ds"] = _MockTestDS()
                _DIAG_CTX["ref"] = ref
                d_row = _diag_one_record((_MockRec(), "full", (32, 48)))
                self.assertEqual(d_row["budgets"]["48"]["per_load_e2"].shape, (8,))
                self.assertEqual(d_row["budgets"]["48"]["gram"].shape, (3, 3))
                self.assertIsNotNone(d_row["budgets"]["48"]["het"])
                self.assertTrue(np.isfinite(d_row["budgets"]["48"]["het"]["logdet_mae"]))


if __name__ == "__main__":
    unittest.main()
