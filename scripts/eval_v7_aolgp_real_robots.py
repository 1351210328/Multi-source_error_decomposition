"""Complete 9-Robot (12-Series) Zero-Shot Sim-to-Real & 6D Orientation Decomposition Suite for AO-LGP (v7).

Evaluates frozen 8-epoch AO-LGP (v7: 3 seeds + key ablations ab1, ab2, ab3) side-by-side with
predecessor Model_H_v6 and all 4 baselines (DeepMLP_v6, Phys+MLP_v6, Phys-LS_v6, Phys_v6)
across ALL 9 qualified real robots (5 open-source + 4 internal = 12 series) with 0 gradient steps:
  1. Real-Main 1(a): All 3 IPA UR10 6-DoF series (4,900 Leica T-MAC poses) — 3D Pos + 3D Rot + 6D NLL.
  2. Real-Main 1(b): All 12 real-robot series 5-fold grouped CV 3D Position + 3D NLL + native + 100pt LHS.
  3. Real-Main 2(E): Dual multi-load real robots (KR300 SW1/SW2 + UNIMORE Romano KR210 = 1,960 pairs dE),
                     3 unseen heavy-load extrapolations (120 kg & 105 kg), and 12-series stiffness K_hat.
  4. Real-Main 2(G): Cross-subworkspace (KR300 SW1<->SW2) + Horizontal Half-Workspace (Zone A <-> Zone B)
                     G-only extrapolation in BOTH 3D Orientation (3 IPA 6D series) & 3D Position (9 3D series).
  5. Real-Main 2(R): Progressive residual whitening (Raw -> G -> GE -> GER) in 3D Rot + 3D Pos,
                     AND direct real-world repeatability std Sigma_rep in Pos + 6D Rot (incl. exact tol=1e-3 R3100).
  6. Real-A1..A5:    9-robot counterfactuals (3D + 6D rot), 7-robot zero-load self-weight high-torque extrapolation,
                     KR210 R3100 4-batch invariance, and KR240 273->68 historical split.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import pearsonr, spearmanr
import torch

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_v6_real_robots import (  # noqa: E402
    run_e_real_1_kr300,
    run_e_real_2_and_6_all_robots,
    run_e_real_4_counterfactual,
    run_e_real_5_cross_session,
)
from scripts.eval_v6_real_robots_comprehensive import (  # noqa: E402
    _avg_dicts,
    _knn_autocorr,
    eval_romano_kuka_suite,
    group_kfold_indices,
    score_real_6d_detailed,
    subsample_balanced,
)
from src.ger_v6.real_robots_v6 import (  # noqa: E402
    RealRobotDatasetV6,
    build_real_request,
    build_real_request_6d,
    compute_self_gravity_torque_norm,
    inject_physical_counterfactual,
    inject_physical_counterfactual_6d,
    load_alvin_ur10,
    load_internal_real,
    load_ipa_ur10_6d,
    load_kr300_real,
    load_romano_kuka_multiload,
    load_tsinghua_ur5,
)
from src.models.ger_aolgp_v7.aolgp_model import AOLGPPredictorV7, AOLGPv7  # noqa: E402
from src.models.ger_aolgp_v7.real_adapter_v7 import RealAOLGPAdapterV7  # noqa: E402
from src.models.ger_phyj_v6.baselines_extra_v6 import (  # noqa: E402
    PhysLSBaselineV6,
    PhysMLPBaselineV6,
    PhysMLPPredictorV6,
)
from src.models.ger_phyj_v6.deep_baseline_v6 import (  # noqa: E402
    DeepMLPBaselineV6,
    DeepMLPPredictorV6,
)
from src.models.ger_phyj_v6.phyj_v6 import PhyJDGPv6, PhyJPredictorV6  # noqa: E402
from src.models.ger_phyj_v6.priors_v6 import PhysBaselineV6  # noqa: E402
from src.models.ger_phyj_v6.real_adapter_v6 import (  # noqa: E402
    RealGenericPredictorAdapterV6,
    RealPhyJAdapterV6,
    RealPhysGPAdapterV6,
    RealPhysLSAdapterV6,
    project_cov_to_pos_mm2,
    score_real_3d,
)
from src.models.ger_v0.public import chart_exp  # noqa: E402


def eval_ipa_6d_aolgp(
    ds: RealRobotDatasetV6,
    predictors_6d: dict,
    aolgp_3seeds_6d: list,
    aolgp_adapter_3d_s17: RealAOLGPAdapterV7,
) -> dict:
    folds = group_kfold_indices(ds.groups, k=5, seed=42)
    b_max = min(256, min(len(tr) for tr, _ in folds))
    _, tau_norm = compute_self_gravity_torque_norm(ds)

    main_bmax = {}
    for mname, pfn in predictors_6d.items():
        fscores = []
        for fi, (tr, te) in enumerate(folds):
            sup = subsample_balanced(tr, b_max, seed=300 + fi)
            req, y6 = build_real_request_6d(ds, sup, te, include_chain=True)
            sc, _ = score_real_6d_detailed(pfn(req), ds, te, y6)
            fscores.append(sc)
        main_bmax[mname] = _avg_dicts(fscores)

    s_metrics = []
    pos_stages = [[], [], [], []]
    rot_stages = [[], [], [], []]
    rot_mags = [[], [], [], []]
    q_list, tau_list, stiff_list = [], [], []

    for si, pfn in enumerate(aolgp_3seeds_6d):
        fscores = []
        for fi, (tr, te) in enumerate(folds):
            sup = subsample_balanced(tr, b_max, seed=300 + fi)
            req, y6 = build_real_request_6d(ds, sup, te, include_chain=True)
            pred = pfn(req)
            sc, vecs = score_real_6d_detailed(pred, ds, te, y6)
            fscores.append(sc)
            if si == 0:
                for k_i in range(4):
                    pos_stages[k_i].append(vecs["pos"][k_i])
                    rot_stages[k_i].append(vecs["rot"][k_i])
                    rot_mags[k_i].append(vecs["rot_mag"][k_i])
                q_list.append(ds.q_rad[te])
                tau_list.append(tau_norm[te])
                ad_pred = aolgp_adapter_3d_s17(req, denom_nm=ds.denom_nm)
                if ad_pred.stiffness_nm_rad is not None:
                    stiff_list.append(ad_pred.stiffness_nm_rad)
        s_metrics.append(_avg_dicts(fscores))

    aolgp3_sum = {}
    for k in ("pos_rmse_mm", "pos_reduction_pct", "rot_rmse_deg", "rot_reduction_pct", "nll_6d", "nll_3d", "cov95_6d"):
        vals = np.array([m[k] for m in s_metrics], dtype=float)
        aolgp3_sum[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=0))}

    nat_scores = []
    for fi, (tr, te) in enumerate(folds):
        sup = subsample_balanced(tr, b_max, seed=300 + fi)
        req, y6 = build_real_request_6d(ds, sup, te, include_chain=False)
        sc, _ = score_real_6d_detailed(aolgp_3seeds_6d[0](req), ds, te, y6)
        nat_scores.append(sc)

    q_cat = np.concatenate(q_list, axis=0)
    tau_cat = np.concatenate(tau_list, axis=0)
    p_cats = [np.concatenate(x, axis=0) for x in pos_stages]
    r_cats = [np.concatenate(x, axis=0) for x in rot_stages]
    rm_cats = [np.concatenate(x, axis=0) for x in rot_mags]
    lbls = ("raw", "after_G", "after_GE", "after_GER")

    whitening_6d = {
        "pos_rmse_mm": {lbls[i]: float(np.sqrt(np.mean(np.sum(p_cats[i] ** 2, axis=1)))) for i in range(4)},
        "rot_rmse_deg": {lbls[i]: float(np.sqrt(np.mean(rm_cats[i] ** 2))) for i in range(4)},
        "pos_grav_corr_abs_z": {
            lbls[i]: float(abs(pearsonr(p_cats[i][:, 2], tau_cat).statistic)) if np.std(p_cats[i][:, 2]) > 1e-10 else 0.0
            for i in range(4)
        },
        "rot_grav_corr_abs_mag": {
            lbls[i]: float(abs(pearsonr(rm_cats[i], tau_cat).statistic)) if np.std(rm_cats[i]) > 1e-10 else 0.0
            for i in range(4)
        },
        "pos_spatial_autocorr_knn5": {lbls[i]: _knn_autocorr(q_cat, p_cats[i], k=5) for i in range(4)},
        "rot_spatial_autocorr_knn5": {lbls[i]: _knn_autocorr(q_cat, r_cats[i], k=5) for i in range(4)},
    }
    stiff_med = np.median(np.stack(stiff_list, axis=0), axis=0) if stiff_list else None

    return {
        "display_name": ds.display_name,
        "n_rows": int(len(ds.q_rad)),
        "n_groups": int(len(np.unique(ds.groups))),
        "b_max": int(b_max),
        "fk_residual_mm": float(ds.fk_residual_mm),
        "raw_pos_rmse_mm": float(np.sqrt(np.mean(np.sum(ds.raw_err_mm ** 2, axis=1)))),
        "raw_rot_rmse_deg": float(np.sqrt(np.mean(ds.raw_rot_err_deg ** 2))),
        "main_bmax_6d": main_bmax,
        "aolgp_v7_3seed_bmax_6d": aolgp3_sum,
        "native_6d_bmax": _avg_dicts(nat_scores),
        "identified_stiffness_j2_j3_median_nm_rad": float(np.median(stiff_med[1:3])) if stiff_med is not None else None,
        "identified_stiffness_all6_median_nm_rad": stiff_med.tolist() if stiff_med is not None else None,
        "whitening_6d": whitening_6d,
    }


def eval_halfspace_G_v7(
    datasets_3d: list[RealRobotDatasetV6],
    datasets_6d: list[RealRobotDatasetV6],
    adapters_3d: dict,
    predictors_6d: dict,
    model_keys: tuple[str, ...],
) -> dict:
    out = {"pos_3d": {}, "pose_6d": {}}

    def _split_zones(ds: RealRobotDatasetV6):
        ug = np.unique(ds.groups)
        g_j1 = np.array([ds.q_rad[ds.groups == g, 0].mean() for g in ug])
        med = float(np.median(g_j1))
        za_g = set(ug[g_j1 <= med].tolist())
        if len(za_g) == len(ug):
            za_g = set(ug[: len(ug) // 2].tolist())
        za = np.array([i for i, g in enumerate(ds.groups) if g in za_g], dtype=int)
        zb = np.array([i for i, g in enumerate(ds.groups) if g not in za_g], dtype=int)
        return za, zb, float(np.degrees(ds.q_rad[:, 0].max() - ds.q_rad[:, 0].min()))

    for ds in datasets_3d:
        za, zb, j1_span = _split_zones(ds)
        has_load = ds.payload_kg is not None
        d_entry = {"n_zone_A": int(len(za)), "n_zone_B": int(len(zb)), "j1_span_deg": j1_span, "models": {}}
        for mname in model_keys:
            ad = adapters_3d[mname]
            dirs = {}
            for dtag, src, tgt in [("ZoneA_to_ZoneB", za, zb), ("ZoneB_to_ZoneA", zb, za)]:
                strata = ds.payload_kg if has_load else None
                sup = subsample_balanced(src, min(256, len(src)), seed=707, strata=strata)
                req, yq = build_real_request(ds, sup, tgt, include_load=has_load, include_chain=True)
                sc = score_real_3d(ad(req, denom_nm=ds.denom_nm), yq)
                dirs[dtag] = sc["stage_rmse_mm"]
            bi_mean = {k: 0.5 * (dirs["ZoneA_to_ZoneB"][k] + dirs["ZoneB_to_ZoneA"][k]) for k in ("raw", "after_G", "after_GE", "after_GER")}
            bi_mean["G_only_reduction_pct"] = float(100.0 * (1.0 - bi_mean["after_G"] / max(bi_mean["raw"], 1e-9)))
            bi_mean["GE_reduction_pct"] = float(100.0 * (1.0 - bi_mean["after_GE"] / max(bi_mean["raw"], 1e-9)))
            d_entry["models"][mname] = {"directions": dirs, "bidirectional_mean": bi_mean}
        out["pos_3d"][ds.name] = d_entry

    for ds in datasets_6d:
        za, zb, j1_span = _split_zones(ds)
        d_entry = {"n_zone_A": int(len(za)), "n_zone_B": int(len(zb)), "j1_span_deg": j1_span, "models": {}}
        for mname in model_keys:
            pfn = predictors_6d[mname]
            dirs = {}
            for dtag, src, tgt in [("ZoneA_to_ZoneB", za, zb), ("ZoneB_to_ZoneA", zb, za)]:
                sup = subsample_balanced(src, min(256, len(src)), seed=707)
                req, y6 = build_real_request_6d(ds, sup, tgt, include_chain=True)
                sc, _ = score_real_6d_detailed(pfn(req), ds, tgt, y6)
                dirs[dtag] = {"pos_mm": sc["stage_pos_mm"], "rot_deg": sc["stage_rot_deg"]}
            bi_pos = {k: 0.5 * (dirs["ZoneA_to_ZoneB"]["pos_mm"][k] + dirs["ZoneB_to_ZoneA"]["pos_mm"][k]) for k in ("raw", "after_G", "after_GE", "after_GER")}
            bi_rot = {k: 0.5 * (dirs["ZoneA_to_ZoneB"]["rot_deg"][k] + dirs["ZoneB_to_ZoneA"]["rot_deg"][k]) for k in ("raw", "after_G", "after_GE", "after_GER")}
            d_entry["models"][mname] = {
                "directions": dirs,
                "bidirectional_mean": {
                    "pos_mm": bi_pos,
                    "rot_deg": bi_rot,
                    "pos_G_only_reduction_pct": float(100.0 * (1.0 - bi_pos["after_G"] / max(bi_pos["raw"], 1e-9))),
                    "rot_G_only_reduction_pct": float(100.0 * (1.0 - bi_rot["after_G"] / max(bi_rot["raw"], 1e-9))),
                },
            }
        out["pose_6d"][ds.name] = d_entry
    return out


def eval_repeatability_v7(
    ipa_c: RealRobotDatasetV6,
    ipa_d: RealRobotDatasetV6,
    ipa_b: RealRobotDatasetV6,
    rom_216: RealRobotDatasetV6,
    r3100: RealRobotDatasetV6,
    predictors_6d: dict,
    adapters_3d: dict,
    rep_models: tuple[str, ...],
) -> dict:
    out = {}

    def _extract_clusters(q_rad: np.ndarray, tol_rad: float, min_size: int) -> list[list[int]]:
        tree = cKDTree(q_rad)
        pairs = tree.query_pairs(r=tol_rad)
        adj = {i: set() for i in range(len(q_rad))}
        for i, j in pairs:
            adj[i].add(j)
            adj[j].add(i)
        vis, comps = set(), []
        for i in range(len(q_rad)):
            if i not in vis and adj[i]:
                st, comp = [i], []
                while st:
                    u = st.pop()
                    if u in vis:
                        continue
                    vis.add(u)
                    comp.append(u)
                    st.extend(adj[u])
                if len(comp) >= min_size:
                    comps.append(sorted(comp))
        return comps

    for tag, ds_rep, min_sz in [("IPA_UR10_Series_D_ISO_6D", ipa_d, 3), ("IPA_UR10_Series_B_Repeats_6D", ipa_b, 2)]:
        comps = _extract_clusters(ds_rep.q_rad, tol_rad=1e-3, min_size=min_sz)
        rep_idx = np.array([c[0] for c in comps], dtype=int)
        emp_pos_mm = np.array([float(np.sqrt(np.sum(np.var(ds_rep.obs_pos_m[c] * 1000.0, axis=0, ddof=1)))) for c in comps])
        emp_rot_deg = np.array([
            float(np.degrees(np.sqrt(np.sum(np.var(
                Rotation.from_matrix(np.einsum("ij,njk->nik", ds_rep.obs_rot_mats[c[0]].T, ds_rep.obs_rot_mats[c])).as_rotvec(),
                axis=0, ddof=1,
            )))))
            for c in comps
        ])
        reach_m = np.linalg.norm(ds_rep.nominal_tcp_m[rep_idx, :3, 3], axis=-1)

        sup_c = subsample_balanced(np.arange(len(ipa_c.q_rad)), 256, seed=800)
        ds_comb = RealRobotDatasetV6(
            name="rep6d", display_name="rep6d",
            robot_public=ipa_c.robot_public, robot=ipa_c.robot,
            q_rad=np.concatenate([ipa_c.q_rad[sup_c], ds_rep.q_rad[rep_idx]], axis=0),
            nominal_tcp_m=np.concatenate([ipa_c.nominal_tcp_m[sup_c], ds_rep.nominal_tcp_m[rep_idx]], axis=0),
            obs_pos_m=np.concatenate([ipa_c.obs_pos_m[sup_c], ds_rep.obs_pos_m[rep_idx]], axis=0),
            obs_rot_mats=np.concatenate([ipa_c.obs_rot_mats[sup_c], ds_rep.obs_rot_mats[rep_idx]], axis=0),
            payload_kg=None, payload_com_m=None,
            batch_id=np.array(["C"] * len(sup_c) + ["R"] * len(rep_idx)),
            groups=np.arange(len(sup_c) + len(rep_idx)),
            fk_residual_mm=ipa_c.fk_residual_mm, denom_nm=ipa_c.denom_nm,
            iso_repeatability_mm=ipa_c.iso_repeatability_mm,
            literature_stiffness_range_nm_rad=ipa_c.literature_stiffness_range_nm_rad,
        )
        req, _ = build_real_request_6d(ds_comb, np.arange(len(sup_c)), np.arange(len(sup_c), len(sup_c) + len(rep_idx)), include_chain=True)
        entry = {
            "n_repeat_clusters": int(len(comps)),
            "empirical_pos_std_mm": {"min": float(emp_pos_mm.min()), "median": float(np.median(emp_pos_mm)), "mean": float(emp_pos_mm.mean()), "max": float(emp_pos_mm.max())},
            "empirical_rot_std_deg": {"min": float(emp_rot_deg.min()), "median": float(np.median(emp_rot_deg)), "mean": float(emp_rot_deg.mean()), "max": float(emp_rot_deg.max())},
            "models": {},
        }
        for mname in rep_models:
            pfn = predictors_6d[mname]
            pred = pfn(req)
            rep_cov6 = getattr(pfn, "last_rep_cov", None)
            if rep_cov6 is None:
                rep_cov6 = pred.r_marginal_cov
            rc6 = rep_cov6[pred.config_indices]
            rc3 = project_cov_to_pos_mm2(rc6, ds_rep.nominal_tcp_m[rep_idx, :3, 3])
            p_pos = np.sqrt(np.maximum(np.trace(rc3, axis1=1, axis2=2), 1e-12))
            p_rot = np.degrees(np.sqrt(np.maximum(np.trace(rc6[:, 3:, 3:], axis1=1, axis2=2), 1e-14)))
            entry["models"][mname] = {
                "pred_pos_std_mm_median": float(np.median(p_pos)),
                "pos_pearson_r": float(pearsonr(p_pos, emp_pos_mm).statistic) if np.std(p_pos) > 1e-10 else 0.0,
                "pos_spearman_rho": float(spearmanr(p_pos, emp_pos_mm).statistic) if np.std(p_pos) > 1e-10 else 0.0,
                "pos_reach_spearman": float(spearmanr(reach_m, p_pos).statistic) if np.std(p_pos) > 1e-10 else 0.0,
                "pred_rot_std_deg_median": float(np.median(p_rot)),
                "rot_pearson_r": float(pearsonr(p_rot, emp_rot_deg).statistic) if np.std(p_rot) > 1e-10 else 0.0,
                "rot_spearman_rho": float(spearmanr(p_rot, emp_rot_deg).statistic) if np.std(p_rot) > 1e-10 else 0.0,
            }
        out[tag] = entry

    # Romano KUKA 216pt x 6-dir
    comps_rom = _extract_clusters(rom_216.q_rad, tol_rad=1e-4, min_size=6)
    rep_rom = np.array([c[0] for c in comps_rom], dtype=int)
    emp_rom = np.array([float(np.sqrt(np.sum(np.var(rom_216.obs_pos_m[c] * 1000.0, axis=0, ddof=1)))) for c in comps_rom])
    reach_rom = np.linalg.norm(rom_216.nominal_tcp_m[rep_rom, :3, 3], axis=-1)
    folds_rom = group_kfold_indices(np.arange(len(comps_rom)), k=5, seed=91)
    rom_entry = {
        "n_repeat_clusters": int(len(comps_rom)),
        "empirical_pos_std_mm": {"min": float(emp_rom.min()), "median": float(np.median(emp_rom)), "mean": float(emp_rom.mean()), "max": float(emp_rom.max())},
        "models": {},
    }
    for mname in rep_models:
        ad = adapters_3d[mname]
        pred_all = np.zeros(len(comps_rom), dtype=np.float64)
        for fi, (tr_c, te_c) in enumerate(folds_rom):
            sup_rows = np.array([idx for ci in tr_c for idx in comps_rom[ci]], dtype=int)
            sup = subsample_balanced(sup_rows, min(256, len(sup_rows)), seed=900 + fi)
            req, _ = build_real_request(rom_216, sup, rep_rom[te_c], include_load=True, include_chain=True)
            pr = ad(req, denom_nm=rom_216.denom_nm)
            pred_all[te_c] = np.sqrt(np.maximum(np.trace(pr.rep_cov_mm2, axis1=1, axis2=2), 1e-12))
        rom_entry["models"][mname] = {
            "pred_pos_std_mm_median": float(np.median(pred_all)),
            "pos_pearson_r": float(pearsonr(pred_all, emp_rom).statistic) if np.std(pred_all) > 1e-10 else 0.0,
            "pos_spearman_rho": float(spearmanr(pred_all, emp_rom).statistic) if np.std(pred_all) > 1e-10 else 0.0,
            "pos_reach_spearman": float(spearmanr(reach_rom, pred_all).statistic) if np.std(pred_all) > 1e-10 else 0.0,
        }
    out["Romano_KUKA_216pt_6Dir_Repeats"] = rom_entry

    # KUKA KR210 R3100 exact same-pose repeats (tol_rad=1e-3!)
    comps_31 = _extract_clusters(r3100.q_rad, tol_rad=1e-3, min_size=2)
    rep_31 = np.array([c[0] for c in comps_31], dtype=int)
    emp_31 = np.array([float(np.sqrt(np.sum(np.var(r3100.obs_pos_m[c] * 1000.0, axis=0, ddof=1)))) for c in comps_31])
    non_rep = np.array([i for i in range(len(r3100.q_rad)) if i not in set(sum(comps_31, []))], dtype=int)
    req31, _ = build_real_request(r3100, non_rep, rep_31, include_load=False, include_chain=True)
    r31_entry = {
        "n_repeat_clusters": int(len(comps_31)),
        "empirical_pos_std_mm": {"min": float(emp_31.min()), "median": float(np.median(emp_31)), "mean": float(emp_31.mean()), "max": float(emp_31.max())},
        "models": {},
    }
    for mname in rep_models:
        pr = adapters_3d[mname](req31, denom_nm=r3100.denom_nm)
        ps = np.sqrt(np.maximum(np.trace(pr.rep_cov_mm2, axis1=1, axis2=2), 1e-12))
        r31_entry["models"][mname] = {
            "pred_pos_std_mm_median": float(np.median(ps)),
            "pos_pearson_r": float(pearsonr(ps, emp_31).statistic) if np.std(ps) > 1e-10 else 0.0,
            "pos_spearman_rho": float(spearmanr(ps, emp_31).statistic) if np.std(ps) > 1e-10 else 0.0,
        }
    out["KUKA_R3100_Repeats_ExactTol"] = r31_entry
    return out


def eval_self_weight_extrap_v7(datasets_noload: list[RealRobotDatasetV6], sw_adapters: dict) -> dict:
    out = {}
    for ds in datasets_noload:
        _, norm_j23 = compute_self_gravity_torque_norm(ds)
        ug = np.unique(ds.groups)
        g_tau = np.array([norm_j23[ds.groups == g].mean() for g in ug])
        med_t = float(np.median(g_tau))
        low_g = set(ug[g_tau <= med_t].tolist())
        sup_all = np.array([i for i, g in enumerate(ds.groups) if g in low_g], dtype=int)
        qry_idx = np.array([i for i, g in enumerate(ds.groups) if g not in low_g], dtype=int)
        sup_idx = subsample_balanced(sup_all, min(256, len(sup_all)), seed=909)
        req, yq = build_real_request(ds, sup_idx, qry_idx, include_load=False, include_chain=True)
        tq = norm_j23[qry_idx]
        dres = {
            "sup_mean_torque_nm": float(norm_j23[sup_idx].mean()),
            "qry_mean_torque_nm": float(tq.mean()),
            "models": {},
        }
        for vn, vf in sw_adapters.items():
            pr = vf(req, denom_nm=ds.denom_nm)
            sc = score_real_3d(pr, yq)
            rg = yq - pr.g_pos_mm
            rge = yq - pr.g_pos_mm - pr.e_pos_mm
            dres["models"][vn] = {
                "raw_rmse_mm": sc["raw_rmse_mm"],
                "rmse_3d_mm": sc["rmse_3d_mm"],
                "grav_corr_after_G_z": float(pearsonr(rg[:, 2], tq).statistic) if np.std(tq) > 1e-8 else 0.0,
                "grav_corr_after_GE_z": float(pearsonr(rge[:, 2], tq).statistic) if np.std(tq) > 1e-8 else 0.0,
            }
        out[ds.name] = dres
    return out


def eval_counterfactual_6d_v7(ipa_c: RealRobotDatasetV6, predictors_6d: dict, model_keys: tuple[str, ...]) -> dict:
    out = {}
    folds_c = group_kfold_indices(ipa_c.groups, k=5, seed=444)
    sup_all_c, qry_c = folds_c[0]
    sup_c = subsample_balanced(sup_all_c, 192, seed=445)
    qry_c = subsample_balanced(qry_c, 256, seed=446)
    for kind in ("G", "E"):
        kres6 = {}
        for mname in model_keys:
            pfn = predictors_6d[mname]
            rec_p, leak_p, rec_r, leak_r = [], [], [], []
            for s_i in range(5):
                p_inj, r_inj, dp_mm, dr_rad, m_kg, com_m = inject_physical_counterfactual_6d(ipa_c, kind, seed=2000 + s_i)
                use_l = (kind == "E")
                req_b, _ = build_real_request_6d(ipa_c, sup_c, qry_c, include_chain=True, include_load=use_l, payload_override_kg=m_kg, payload_com_override_m=com_m)
                req_i, _ = build_real_request_6d(ipa_c, sup_c, qry_c, include_chain=True, include_load=use_l, obs_pos_override_m=p_inj, obs_rot_override_mats=r_inj, payload_override_kg=m_kg, payload_com_override_m=com_m)
                pb, pi = pfn(req_b), pfn(req_i)
                nom_q = ipa_c.nominal_tcp_m[qry_c]

                def _comp_delta(xi_i, xi_b):
                    Ti = chart_exp(xi_i) @ nom_q
                    Tb = chart_exp(xi_b) @ nom_q
                    dpos = 1000.0 * (Ti[:, :3, 3] - Tb[:, :3, 3])
                    drot = Rotation.from_matrix(np.einsum("nij,nkj->nik", Ti[:, :3, :3], Tb[:, :3, :3])).as_rotvec()
                    return dpos, np.degrees(drot)

                dg_p, dg_r = _comp_delta(pi.g_hat, pb.g_hat)
                de_p, de_r = _comp_delta(pi.e_hat, pb.e_hat)
                dt_p = dp_mm[qry_c]
                dt_r = np.degrees(dr_rad[qry_c])
                ip_rms = float(np.sqrt(np.mean(np.sum(dt_p ** 2, axis=1))))
                ir_rms = float(np.sqrt(np.mean(np.sum(dt_r ** 2, axis=1))))

                tp_p, lk_p = (dg_p, de_p) if kind == "G" else (de_p, dg_p)
                tp_r, lk_r = (dg_r, de_r) if kind == "G" else (de_r, dg_r)
                rec_p.append(100.0 * (1.0 - float(np.sqrt(np.mean(np.sum((tp_p - dt_p) ** 2, axis=1)))) / max(ip_rms, 1e-9)))
                leak_p.append(100.0 * float(np.sqrt(np.mean(np.sum(lk_p ** 2, axis=1)))) / max(ip_rms, 1e-9))
                rec_r.append(100.0 * (1.0 - float(np.sqrt(np.mean(np.sum((tp_r - dt_r) ** 2, axis=1)))) / max(ir_rms, 1e-9)))
                leak_r.append(100.0 * float(np.sqrt(np.mean(np.sum(lk_r ** 2, axis=1)))) / max(ir_rms, 1e-9))
            lbl_lk = "E_leak_pct" if kind == "G" else "G_leak_pct"
            kres6[mname] = {
                "pos_recovery_rate_pct": float(np.mean(rec_p)),
                f"pos_{lbl_lk}": float(np.mean(leak_p)),
                "rot_recovery_rate_pct": float(np.mean(rec_r)),
                f"rot_{lbl_lk}": float(np.mean(leak_r)),
            }
        out[f"inject_{kind}"] = kres6
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v8-root", type=Path, required=True)
    ap.add_argument("--v6-exp-root", type=Path, required=True)
    ap.add_argument("--v7-exp-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    ext_open_root = args.v8_root / "real/registered/external_open"
    xacro_2700 = args.v8_root / "real/registered/v001/kuka_nominal/kr210_r2700_2_macro.xacro"
    anchor = args.v6_exp_root / "artifacts/phys_anchor_v6.npz"

    print("Loading frozen AO-LGP v7, Model H_v6 & baseline checkpoints (0 real-robot gradient steps)...", flush=True)
    v7_s17 = AOLGPv7.load_checkpoint(args.v7_exp_root / "aolgp_v7_formal/seed_17/best.pt", device="cpu")
    v7_s29 = AOLGPv7.load_checkpoint(args.v7_exp_root / "aolgp_v7_formal/seed_29/best.pt", device="cpu")
    v7_s43 = AOLGPv7.load_checkpoint(args.v7_exp_root / "aolgp_v7_formal/seed_43/best.pt", device="cpu")
    v7_ab1 = AOLGPv7.load_checkpoint(args.v7_exp_root / "ablations/AOLGP_ab1_no_ortho_kernel/best.pt", device="cpu")
    v7_ab2 = AOLGPv7.load_checkpoint(args.v7_exp_root / "ablations/AOLGP_ab2_no_adjoint_het/best.pt", device="cpu")
    v7_ab3 = AOLGPv7.load_checkpoint(args.v7_exp_root / "ablations/AOLGP_ab3_no_pac_hyperprior/best.pt", device="cpu")

    v6_s17 = PhyJDGPv6.load_checkpoint(args.v6_exp_root / "phyj_v6_formal/seed_17/best.pt", device="cpu")
    m_deep = DeepMLPBaselineV6.load_checkpoint(args.v6_exp_root / "artifacts/deep_mlp_v6/best.pt", device="cpu")
    m_pmlp = PhysMLPBaselineV6.load_checkpoint(args.v6_exp_root / "artifacts/phys_mlp_v6/best.pt", device="cpu")

    adapters_3d = {
        "Phys-LS_v6": RealPhysLSAdapterV6(anchor),
        "Phys_v6": RealPhysGPAdapterV6(anchor),
        "DeepMLP_v6": RealGenericPredictorAdapterV6(DeepMLPPredictorV6(m_deep)),
        "Phys+MLP_v6": RealGenericPredictorAdapterV6(PhysMLPPredictorV6(m_pmlp, anchor)),
        "Model_H_v6_seed_17": RealPhyJAdapterV6(v6_s17),
        "AOLGP_ab1_no_ortho_kernel": RealAOLGPAdapterV7(v7_ab1),
        "AOLGP_ab2_no_adjoint_het": RealAOLGPAdapterV7(v7_ab2),
        "AOLGP_ab3_no_pac_hyperprior": RealAOLGPAdapterV7(v7_ab3),
        "AOLGP_v7_seed_17": RealAOLGPAdapterV7(v7_s17),
    }
    aolgp3_3d_list = [RealAOLGPAdapterV7(v7_s17), RealAOLGPAdapterV7(v7_s29), RealAOLGPAdapterV7(v7_s43)]
    aolgp3_3d_dict = {
        "seed_17": aolgp3_3d_list[0],
        "seed_29": aolgp3_3d_list[1],
        "seed_43": aolgp3_3d_list[2],
    }

    predictors_6d = {
        "Phys-LS_v6": PhysLSBaselineV6(anchor),
        "Phys_v6": PhysBaselineV6(anchor),
        "DeepMLP_v6": DeepMLPPredictorV6(m_deep),
        "Phys+MLP_v6": PhysMLPPredictorV6(m_pmlp, anchor),
        "Model_H_v6_seed_17": PhyJPredictorV6(v6_s17),
        "AOLGP_ab1_no_ortho_kernel": AOLGPPredictorV7(v7_ab1),
        "AOLGP_ab2_no_adjoint_het": AOLGPPredictorV7(v7_ab2),
        "AOLGP_ab3_no_pac_hyperprior": AOLGPPredictorV7(v7_ab3),
        "AOLGP_v7_seed_17": AOLGPPredictorV7(v7_s17),
    }
    aolgp3_6d_list = [AOLGPPredictorV7(v7_s17), AOLGPPredictorV7(v7_s29), AOLGPPredictorV7(v7_s43)]

    print("Loading all 9 real robots (12 evaluation series)...", flush=True)
    ipa_c = load_ipa_ur10_6d(ext_open_root, "Series_C")
    ipa_b = load_ipa_ur10_6d(ext_open_root, "Series_B")
    ipa_d = load_ipa_ur10_6d(ext_open_root, "Series_D")
    kr_sw1 = load_kr300_real(args.v8_root / "real", 1)
    kr_sw2 = load_kr300_real(args.v8_root / "real", 2)
    rom_3l = load_romano_kuka_multiload(ext_open_root, xacro_2700, "64pt_3load")
    rom_216 = load_romano_kuka_multiload(ext_open_root, xacro_2700, "216pt_6dir_39kg")
    rom_lhs = load_romano_kuka_multiload(ext_open_root, xacro_2700, "100pt_lhs_39kg")
    thu_u5 = load_tsinghua_ur5(ext_open_root)
    alv_u10 = load_alvin_ur10(ext_open_root)
    int_u5 = load_internal_real(args.v8_root, "UR5")
    int_27 = load_internal_real(args.v8_root, "R2700")
    int_31 = load_internal_real(args.v8_root, "R3100")
    int_33 = load_internal_real(args.v8_root, "R3330")

    summary = {
        "version": "aolgp_v7_real_robots_9robots_12series_v1",
        "method": "AO-LGP",
        "ipa_ur10_6d_all3_series": {},
        "kr300_multiload_suite": {},
        "romano_kuka_multiload": {},
        "all_3d_robots_5fold_cv": {},
        "all_3d_robots_stiffness_whitening": {},
        "horizontal_halfspace_G_transfer": {},
        "repeatability_pos_and_6d_rot": {},
        "secondary_archive": {},
    }

    # 1. All 3 IPA UR10 6-DoF Series
    print("\n=== [1/6] All 3 IPA UR10 6-DoF Series (4,900 Real 6D Poses) ===", flush=True)
    for tag, ds_i in [("Series_C_Random", ipa_c), ("Series_B_JointGrid", ipa_b), ("Series_D_ISO9283", ipa_d)]:
        r_i = eval_ipa_6d_aolgp(ds_i, predictors_6d, aolgp3_6d_list, adapters_3d["AOLGP_v7_seed_17"])
        summary["ipa_ur10_6d_all3_series"][tag] = r_i
        a3 = r_i["aolgp_v7_3seed_bmax_6d"]
        print(
            f"  {tag:20s}: pos {r_i['raw_pos_rmse_mm']:.3f} -> {a3['pos_rmse_mm']['mean']:.4f}+-{a3['pos_rmse_mm']['std']:.4f} mm (-{a3['pos_reduction_pct']['mean']:.1f}%) | "
            f"rot {r_i['raw_rot_rmse_deg']:.4f} -> {a3['rot_rmse_deg']['mean']:.4f}+-{a3['rot_rmse_deg']['std']:.4f} deg (-{a3['rot_reduction_pct']['mean']:.1f}%) | "
            f"6D_NLL={a3['nll_6d']['mean']:.3f}",
            flush=True,
        )

    # 2. KR300 Multi-Load Suite + Romano Multi-Load Suite
    print("\n=== [2/6] Dual Multi-Load Real Robots: KUKA KR300 (SW1/SW2) + UNIMORE KR210 (RCIM 2026) ===", flush=True)
    summary["kr300_multiload_suite"] = run_e_real_1_kr300(kr_sw1, kr_sw2, adapters_3d)
    rom_res = eval_romano_kuka_suite(rom_3l, rom_lhs, adapters_3d, aolgp3_3d_list)
    rom_res["aolgp_v7_3seed_bmax"] = rom_res.pop("model_h_v6_3seed_bmax")
    summary["romano_kuka_multiload"] = rom_res

    # 3. All remaining 3D series 5-fold CV, budgets, stiffness K_hat & progressive whitening
    print("\n=== [3/6] All 3D Real-Robot Series 5-Fold CV, Stiffness K_hat & Whitening ===", flush=True)
    rem_3d = [kr_sw1, kr_sw2, thu_u5, alv_u10, int_u5, int_27, int_31, int_33]
    e2_res, e6_res = run_e_real_2_and_6_all_robots(rem_3d, adapters_3d, aolgp3_3d_dict)
    for r_key in e2_res:
        if "model_h_v6_3seed_bmax" in e2_res[r_key]:
            e2_res[r_key]["aolgp_v7_3seed_bmax"] = e2_res[r_key].pop("model_h_v6_3seed_bmax")
    summary["all_3d_robots_5fold_cv"] = e2_res
    summary["all_3d_robots_stiffness_whitening"] = e6_res

    # 4. Horizontal Half-Workspace G-only Transfer (Pos + 6D Rot)
    print("\n=== [4/6] Horizontal Half-Workspace G-only Transfer Across All 9 Robots (Pos + 6D Rot) ===", flush=True)
    core_keys = (
        "DeepMLP_v6", "Phys+MLP_v6", "Phys-LS_v6", "Phys_v6",
        "Model_H_v6_seed_17", "AOLGP_ab1_no_ortho_kernel", "AOLGP_v7_seed_17",
    )
    summary["horizontal_halfspace_G_transfer"] = eval_halfspace_G_v7(
        [kr_sw1, kr_sw2, rom_3l, thu_u5, alv_u10, int_u5, int_27, int_31, int_33],
        [ipa_c, ipa_b, ipa_d],
        adapters_3d, predictors_6d, core_keys,
    )
    for dn, dv in summary["horizontal_halfspace_G_transfer"]["pose_6d"].items():
        am = dv["models"]["AOLGP_v7_seed_17"]["bidirectional_mean"]
        hm = dv["models"]["Model_H_v6_seed_17"]["bidirectional_mean"]
        print(
            f"  [6D {dn:20s}] Rot G-only: raw={am['rot_deg']['raw']:.4f} -> AO-LGP={am['rot_deg']['after_G']:.4f} (-{am['rot_G_only_reduction_pct']:.1f}%) "
            f"[H_v6={hm['rot_deg']['after_G']:.4f}]",
            flush=True,
        )

    # 5. Direct Real-World Repeatability Sigma_rep (Pos + 6D Rot)
    print("\n=== [5/6] Direct Real-World Repeatability Sigma_rep (Pos + 6D Rot) ===", flush=True)
    rep_keys = ("AOLGP_v7_seed_17", "AOLGP_ab2_no_adjoint_het", "Model_H_v6_seed_17", "Phys_v6")
    summary["repeatability_pos_and_6d_rot"] = eval_repeatability_v7(
        ipa_c, ipa_d, ipa_b, rom_216, int_31, predictors_6d, adapters_3d, rep_keys
    )
    for rk, rv in summary["repeatability_pos_and_6d_rot"].items():
        am = rv["models"]["AOLGP_v7_seed_17"]
        print(
            f"  {rk:30s} (n={rv['n_repeat_clusters']:3d}): emp_pos={rv['empirical_pos_std_mm']['median']:.4f}mm "
            f"vs AO-LGP={am['pred_pos_std_mm_median']:.4f}mm (r={am['pos_pearson_r']:+.3f})",
            flush=True,
        )

    # 6. Secondary / Boundary Archive (Counterfactual 3D+6D, Self-Weight Extrap, R3100 4-Batch)
    print("\n=== [6/6] Secondary Archive (Counterfactual 3D+6D, Self-Weight Extrap, Session Split) ===", flush=True)
    cf_models_3d = {k: adapters_3d[k] for k in core_keys}
    cf_3d_all = run_e_real_4_counterfactual(
        [kr_sw1, rom_3l, thu_u5, alv_u10, int_u5, int_27, int_31, int_33], cf_models_3d, n_seeds=5
    )
    cf_6d_ipa = eval_counterfactual_6d_v7(ipa_c, predictors_6d, core_keys)

    sw_adapters = {
        "Phys_GP_G_only": RealPhysGPAdapterV6(anchor, g_only=True),
        "Phys_GP_G_Eself": RealPhysGPAdapterV6(anchor, g_only=False),
        "AOLGP_G_only_GP": RealAOLGPAdapterV7(v7_s17, g_only=True, no_gp=False),
        "AOLGP_Full": RealAOLGPAdapterV7(v7_s17, g_only=False, no_gp=False),
    }
    sw_extrap = eval_self_weight_extrap_v7(
        [ipa_c, thu_u5, alv_u10, int_u5, int_27, int_31, int_33], sw_adapters
    )
    sess_res = run_e_real_5_cross_session(int_31, cf_models_3d)

    tr_33 = np.where(int_33.batch_id == "train")[0]
    va_33 = np.where(int_33.batch_id != "train")[0]
    req_33, yq_33 = build_real_request(int_33, tr_33, va_33, include_load=False, include_chain=True)
    kr240_hist = {
        "n_train": int(len(tr_33)),
        "n_val": int(len(va_33)),
        "models": {
            mn: score_real_3d(ad(req_33, denom_nm=int_33.denom_nm), yq_33)
            for mn, ad in cf_models_3d.items()
        },
    }

    summary["secondary_archive"] = {
        "counterfactual_3d_8robots": cf_3d_all,
        "counterfactual_6d_ipa_ur10": cf_6d_ipa,
        "self_weight_torque_extrap_7robots": sw_extrap,
        "cross_session_r3100": sess_res,
        "kr240_historical_273_to_68": kr240_hist,
    }

    summary["elapsed_seconds"] = float(time.perf_counter() - t0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL AO-LGP v7 9-ROBOT & 6D EXPERIMENTS DONE in {summary['elapsed_seconds']/60.0:.2f} min -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
