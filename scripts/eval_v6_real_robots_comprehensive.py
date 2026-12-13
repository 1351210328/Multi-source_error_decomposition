"""Comprehensive 9-Robot Zero-Shot Sim-to-Real & 6D Orientation Decomposition Suite.

Executes the full horizontal rollout across ALL 9 qualified real robots (5 open-source + 4 internal,
totaling 12 evaluation series) with 0 real-robot gradient steps:
  1. Pillar 1 (Total Error - Position & 6D Orientation):
     - All 3 Fraunhofer IPA UR10 6-DoF series (Series_C 2,773 random, Series_B 1,495 joint-grid,
       Series_D 632 ISO 9283 cubes = 4,900 6-DoF Leica T-MAC poses): 3D pos + 3D rot + 6D Joint NLL.
     - Newly ingested UNIMORE Multi-Load KUKA KR210 (Romano et al., RCIM 2026, Mendeley 6k37n6v5k5:
       39 / 79 / 105 kg, 1,152 multi-load rows + 100-pt LHS independent evaluation).
  2. Pillar 2 (Horizontal Component Decomposition E / G / R in Position + 6D Orientation):
     - E: Romano KUKA 768 exact paired delta-E (105-39 kg & 79-39 kg) + unseen 105 kg extrapolation
          + zero-shot stiffness K_hat across ALL 12 series (9 robots) + 6D orientation torque audit.
     - G: Bidirectional Half-Workspace (Zone A <-> Zone B by J1 median) G-only global kinematic
          extrapolation across ALL 12 series (3D position on all 12 + 3D orientation on all 3 IPA 6D series!).
     - R: Progressive whitening (Raw -> G -> GE -> GER) in 3D position (all 12 series) & 3D orientation
          (all 3 IPA 6D series), PLUS direct real-world repeatability std Sigma_rep (Module 5) in BOTH
          3D position AND 3D orientation (IPA Series_D ISO, IPA Series_B, Romano KUKA 216pt 6-dir, R3100).
  3. Secondary / Boundary Archive (Principle 1 & Principle 2):
     - Counterfactual delta-G / delta-E rolled out across all new robots (incl. 6D orientation delta-G_rot / delta-E_rot).
     - Zero-load self-weight high-torque extrapolation rolled out across open-source zero-load robots.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import chi2, pearsonr, spearmanr
import torch

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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

CHI2_6D_50 = float(chi2.ppf(0.50, df=6))
CHI2_6D_80 = float(chi2.ppf(0.80, df=6))
CHI2_6D_95 = float(chi2.ppf(0.95, df=6))


def group_kfold_indices(groups: np.ndarray, k: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    rng.shuffle(ug)
    folds = np.array_split(ug, k)
    out = []
    for f in folds:
        q_mask = np.isin(groups, f)
        out.append((np.where(~q_mask)[0], np.where(q_mask)[0]))
    return out


def subsample_balanced(indices: np.ndarray, budget: int, seed: int = 0, strata: np.ndarray | None = None) -> np.ndarray:
    if len(indices) <= budget:
        return indices.copy()
    rng = np.random.default_rng(seed)
    if strata is None:
        return np.sort(rng.choice(indices, size=budget, replace=False))
    vals = np.unique(strata[indices])
    per = max(1, budget // len(vals))
    chosen, rem = [], []
    for v in vals:
        sub = indices[strata[indices] == v]
        k = min(per, len(sub))
        pick = rng.choice(sub, size=k, replace=False)
        chosen.append(pick)
        left = np.setdiff1d(sub, pick)
        if len(left) > 0:
            rem.append(left)
    out = np.concatenate(chosen)
    if len(out) < budget and rem:
        pool = np.concatenate(rem)
        extra = rng.choice(pool, size=min(budget - len(out), len(pool)), replace=False)
        out = np.concatenate((out, extra))
    return np.sort(out[:budget])


def _avg_dicts(items: list[dict]) -> dict:
    out = {}
    for k, v in items[0].items():
        if isinstance(v, dict):
            out[k] = _avg_dicts([it[k] for it in items])
        elif isinstance(v, (int, float)):
            out[k] = float(np.mean([it[k] for it in items]))
        elif isinstance(v, list):
            out[k] = np.mean([it[k] for it in items], axis=0).tolist()
    return out


def _knn_autocorr(q_rad: np.ndarray, res: np.ndarray, k: int = 5) -> float:
    if len(q_rad) <= k + 2:
        return 0.0
    tree = cKDTree(q_rad)
    _, idxs = tree.query(q_rad, k=k + 1)
    nbr_mean = res[idxs[:, 1:]].mean(axis=1)
    a, b = res.reshape(-1), nbr_mean.reshape(-1)
    if np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return 0.0
    return float(pearsonr(a, b).statistic)


def score_real_6d_detailed(pred, ds: RealRobotDatasetV6, qry_idx: np.ndarray, y_qry_6d: np.ndarray) -> dict:
    """Exact 6D scorer + per-stage 3D pos & 3D rot residual vectors for whitening & G-transfer."""
    nom_qry = ds.nominal_tcp_m[qry_idx]
    p_true = ds.obs_pos_m[qry_idx]
    R_true = ds.obs_rot_mats[qry_idx]

    raw_pos_vec = 1000.0 * (p_true - nom_qry[:, :3, 3])
    raw_dR = np.einsum("nji,njk->nik", nom_qry[:, :3, :3], R_true)
    raw_rot_vec_deg = np.degrees(Rotation.from_matrix(raw_dR).as_rotvec())
    raw_pos_mm = np.linalg.norm(raw_pos_vec, axis=-1)
    raw_rot_deg = np.linalg.norm(raw_rot_vec_deg, axis=-1)

    def _stage_vecs(xi_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        T_p = chart_exp(xi_hat) @ nom_qry
        p_vec = 1000.0 * (p_true - T_p[:, :3, 3])
        r_vec = np.degrees(Rotation.from_matrix(np.einsum("nji,njk->nik", T_p[:, :3, :3], R_true)).as_rotvec())
        return p_vec, r_vec, np.linalg.norm(p_vec, axis=-1), np.linalg.norm(r_vec, axis=-1)

    pv_g, rv_g, pm_g, rd_g = _stage_vecs(pred.g_hat)
    pv_ge, rv_ge, pm_ge, rd_ge = _stage_vecs(pred.g_hat + pred.e_hat)
    pv_ger, rv_ger, pm_ger, rd_ger = _stage_vecs(pred.y_hat)

    err6 = pred.y_hat - y_qry_6d
    cov6 = pred.r_marginal_cov[pred.config_indices]
    n = len(qry_idx)
    d2 = np.empty(n, dtype=np.float64)
    logdet = np.empty(n, dtype=np.float64)
    for i in range(n):
        c = 0.5 * (cov6[i] + cov6[i].T)
        vals, vecs = np.linalg.eigh(c)
        vals = np.maximum(vals, 1e-10)
        proj = vecs.T @ err6[i]
        d2[i] = float(np.sum((proj ** 2) / vals))
        logdet[i] = float(np.sum(np.log(vals)))
    nll_6d = float(0.5 * np.mean(logdet + d2 + 6.0 * math.log(2.0 * math.pi)))

    cov3 = project_cov_to_pos_mm2(cov6, nom_qry[:, :3, 3])
    err3 = -pv_ger
    d2_3 = np.empty(n, dtype=np.float64)
    ld_3 = np.empty(n, dtype=np.float64)
    for i in range(n):
        c = 0.5 * (cov3[i] + cov3[i].T)
        vals, vecs = np.linalg.eigh(c)
        vals = np.maximum(vals, 1e-8)
        proj = vecs.T @ err3[i]
        d2_3[i] = float(np.sum((proj ** 2) / vals))
        ld_3[i] = float(np.sum(np.log(vals)))
    nll_3d = float(0.5 * np.mean(ld_3 + d2_3 + 3.0 * math.log(2.0 * math.pi)))

    raw_p_rms = float(np.sqrt(np.mean(raw_pos_mm ** 2)))
    raw_r_rms = float(np.sqrt(np.mean(raw_rot_deg ** 2)))
    p_rms = float(np.sqrt(np.mean(pm_ger ** 2)))
    r_rms = float(np.sqrt(np.mean(rd_ger ** 2)))

    metrics = {
        "n_query": int(n),
        "raw_pos_rmse_mm": raw_p_rms,
        "pos_rmse_mm": p_rms,
        "pos_mae_mm": float(np.mean(pm_ger)),
        "pos_p95_mm": float(np.percentile(pm_ger, 95)),
        "pos_reduction_pct": float(100.0 * (1.0 - p_rms / max(raw_p_rms, 1e-9))),
        "raw_rot_rmse_deg": raw_r_rms,
        "rot_rmse_deg": r_rms,
        "rot_mae_deg": float(np.mean(rd_ger)),
        "rot_p95_deg": float(np.percentile(rd_ger, 95)),
        "rot_reduction_pct": float(100.0 * (1.0 - r_rms / max(raw_r_rms, 1e-9))),
        "nll_6d": nll_6d,
        "nll_3d": nll_3d,
        "cov95_6d": float(np.mean(d2 <= CHI2_6D_95)),
        "stage_pos_mm": {
            "raw": raw_p_rms,
            "after_G": float(np.sqrt(np.mean(pm_g ** 2))),
            "after_GE": float(np.sqrt(np.mean(pm_ge ** 2))),
            "after_GER": p_rms,
        },
        "stage_rot_deg": {
            "raw": raw_r_rms,
            "after_G": float(np.sqrt(np.mean(rd_g ** 2))),
            "after_GE": float(np.sqrt(np.mean(rd_ge ** 2))),
            "after_GER": r_rms,
        },
    }
    vecs = {
        "pos": (raw_pos_vec, pv_g, pv_ge, pv_ger),
        "rot": (raw_rot_vec_deg, rv_g, rv_ge, rv_ger),
        "rot_mag": (raw_rot_deg, rd_g, rd_ge, rd_ger),
    }
    return metrics, vecs


# ---------------------------------------------------------------------------
# 1. All 3 IPA UR10 6D Series: Total 6D Error + Stiffness + 6D Pos/Rot Whitening
# ---------------------------------------------------------------------------
def eval_ipa_6d_series(
    ds: RealRobotDatasetV6,
    predictors_6d: dict,
    h3_6d: list,
    h_adapter_3d_s17: RealPhyJAdapterV6,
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

    # 3-seed Model H_v6 6D + 6D whitening & stiffness extraction
    s_metrics = []
    pos_stages = [[], [], [], []]
    rot_stages = [[], [], [], []]
    rot_mags = [[], [], [], []]
    q_list, tau_list, stiff_list = [], [], []

    for si, pfn in enumerate(h3_6d):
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
                # Also extract physical stiffness via RealPhyJAdapterV6 on same 6D support
                ad_pred = h_adapter_3d_s17(req, denom_nm=ds.denom_nm)
                if ad_pred.stiffness_nm_rad is not None:
                    stiff_list.append(ad_pred.stiffness_nm_rad)
        s_metrics.append(_avg_dicts(fscores))

    h3_sum = {}
    for k in ("pos_rmse_mm", "pos_reduction_pct", "rot_rmse_deg", "rot_reduction_pct", "nll_6d", "nll_3d", "cov95_6d"):
        vals = np.array([m[k] for m in s_metrics], dtype=float)
        h3_sum[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=0))}

    # Native 6D (no DH chain)
    nat_scores = []
    for fi, (tr, te) in enumerate(folds):
        sup = subsample_balanced(tr, b_max, seed=300 + fi)
        req, y6 = build_real_request_6d(ds, sup, te, include_chain=False)
        sc, _ = score_real_6d_detailed(h3_6d[0](req), ds, te, y6)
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
        "model_h_v6_3seed_bmax_6d": h3_sum,
        "native_6d_bmax": _avg_dicts(nat_scores),
        "identified_stiffness_j2_j3_median_nm_rad": float(np.median(stiff_med[1:3])) if stiff_med is not None else None,
        "identified_stiffness_all6_median_nm_rad": stiff_med.tolist() if stiff_med is not None else None,
        "whitening_6d": whitening_6d,
    }


# ---------------------------------------------------------------------------
# 2. Romano Multi-Load KUKA KR210: 5-Fold CV + Paired dE + 105kg Extrap + 100LHS
# ---------------------------------------------------------------------------
def eval_romano_kuka_suite(
    ds_3load: RealRobotDatasetV6,
    ds_100lhs: RealRobotDatasetV6,
    adapters_3d: dict,
    h3_3d: list,
) -> dict:
    folds = group_kfold_indices(ds_3load.groups, k=5, seed=42)
    b_max = min(256, min(len(tr) for tr, _ in folds))
    _, tau_norm = compute_self_gravity_torque_norm(ds_3load)

    # 2A. 5-fold group CV across 39/79/105 kg (N=1,152, 64 spatial groups)
    main_bmax = {}
    for mname, ad in adapters_3d.items():
        fs = []
        for fi, (tr, te) in enumerate(folds):
            sup = subsample_balanced(tr, b_max, seed=100 + fi, strata=ds_3load.payload_kg)
            req, yq = build_real_request(ds_3load, sup, te, include_load=True, include_chain=True)
            fs.append(score_real_3d(ad(req, denom_nm=ds_3load.denom_nm), yq))
        main_bmax[mname] = _avg_dicts(fs)

    s_metrics, stiff_list = [], []
    q_all, r0_all, r1_all, r2_all, r3_all, tau_all = [], [], [], [], [], []
    for si, ad in enumerate(h3_3d):
        fs = []
        for fi, (tr, te) in enumerate(folds):
            sup = subsample_balanced(tr, b_max, seed=100 + fi, strata=ds_3load.payload_kg)
            req, yq = build_real_request(ds_3load, sup, te, include_load=True, include_chain=True)
            pr = ad(req, denom_nm=ds_3load.denom_nm)
            fs.append(score_real_3d(pr, yq))
            if si == 0:
                if pr.stiffness_nm_rad is not None:
                    stiff_list.append(pr.stiffness_nm_rad)
                q_all.append(ds_3load.q_rad[te]); tau_all.append(tau_norm[te])
                r0_all.append(yq); r1_all.append(yq - pr.g_pos_mm)
                r2_all.append(yq - pr.g_pos_mm - pr.e_pos_mm); r3_all.append(yq - pr.y_pos_mm)
        s_metrics.append(_avg_dicts(fs))

    h3_sum = {}
    for k in ("rmse_3d_mm", "mae_3d_mm", "p95_3d_mm", "reduction_pct", "nll_3d", "cov95"):
        vals = np.array([m[k] for m in s_metrics], dtype=float)
        h3_sum[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=0))}

    nat_fs = []
    for fi, (tr, te) in enumerate(folds):
        sup = subsample_balanced(tr, b_max, seed=100 + fi, strata=ds_3load.payload_kg)
        req, yq = build_real_request(ds_3load, sup, te, include_load=True, include_chain=False)
        nat_fs.append(score_real_3d(h3_3d[0](req, denom_nm=ds_3load.denom_nm), yq))

    q_cat = np.concatenate(q_all); t_cat = np.concatenate(tau_all)
    rcats = [np.concatenate(x) for x in (r0_all, r1_all, r2_all, r3_all)]
    lbls = ("raw", "after_G", "after_GE", "after_GER")
    whitening = {
        "rmse_mm": {lbls[i]: float(np.sqrt(np.mean(np.sum(rcats[i] ** 2, axis=1)))) for i in range(4)},
        "grav_corr_abs_z": {
            lbls[i]: float(abs(pearsonr(rcats[i][:, 2], t_cat).statistic)) if np.std(rcats[i][:, 2]) > 1e-10 else 0.0
            for i in range(4)
        },
        "spatial_autocorr_knn5": {lbls[i]: _knn_autocorr(q_cat, rcats[i], k=5) for i in range(4)},
    }
    stiff_med = np.median(np.stack(stiff_list, axis=0), axis=0) if stiff_list else None

    # 2B. Exact same-pose same-direction paired dE: (105 - 39 kg, 384 pairs) & (79 - 39 kg, 384 pairs)
    paired_dE = {}
    for tag, off_hi in [("105_minus_39kg", 768), ("79_minus_39kg", 384)]:
        dE_true = ds_3load.raw_err_mm[off_hi:off_hi + 384] - ds_3load.raw_err_mm[0:384]
        p_entry = {
            "n_pairs": 384,
            "true_delta_E_rms_mm": float(np.sqrt(np.mean(np.sum(dE_true ** 2, axis=1)))),
            "true_delta_E_mean_z_mm": float(dE_true[:, 2].mean()),
            "models": {},
        }
        for mname, ad in adapters_3d.items():
            deh_l, det_l, dgh_l = [], [], []
            for fi, (tr, te) in enumerate(folds):
                sup = subsample_balanced(tr, b_max, seed=100 + fi, strata=ds_3load.payload_kg)
                te_set = set(te.tolist())
                p_idx = [k for k in range(384) if (k in te_set and (k + off_hi) in te_set)]
                qry_both = np.array(p_idx + [k + off_hi for k in p_idx], dtype=int)
                req, _ = build_real_request(ds_3load, sup, qry_both, include_load=True, include_chain=True)
                pr = ad(req, denom_nm=ds_3load.denom_nm)
                mp = len(p_idx)
                deh_l.append(pr.e_pos_mm[mp:] - pr.e_pos_mm[:mp])
                det_l.append(dE_true[p_idx])
                dgh_l.append(pr.g_pos_mm[mp:] - pr.g_pos_mm[:mp])
            deh = np.concatenate(deh_l); det = np.concatenate(det_l); dgh = np.concatenate(dgh_l)
            err = deh - det
            p_entry["models"][mname] = {
                "delta_E_rmse_3d_mm": float(np.sqrt(np.mean(np.sum(err ** 2, axis=1)))),
                "delta_E_rmse_z_mm": float(np.sqrt(np.mean(err[:, 2] ** 2))),
                "delta_E_r2_z": float(1.0 - np.sum(err[:, 2] ** 2) / max(np.sum((det[:, 2] - det[:, 2].mean()) ** 2), 1e-12)),
                "delta_E_cos_sim": float(np.sum(deh * det) / max(np.linalg.norm(deh) * np.linalg.norm(det), 1e-12)),
                "G_load_invariance_rms_mm": float(np.sqrt(np.mean(np.sum(dgh ** 2, axis=1)))),
                "pred_delta_E_mean_z_mm": float(deh[:, 2].mean()),
            }
        paired_dE[tag] = p_entry

    # 2C. Spatially disjoint 3-fold group CV Cross-Payload Extrapolation (39 + 79 -> unseen 105 kg) & Interp (39 + 105 -> 79 kg)
    folds3 = group_kfold_indices(ds_3load.groups, k=3, seed=303)
    cross_payload = {}
    for tname, sup_loads, qry_load in [
        ("extrap_to_105kg", (39.0, 79.0), 105.0),
        ("interp_to_79kg", (39.0, 105.0), 79.0),
    ]:
        tres = {}
        for mname, ad in adapters_3d.items():
            fs = []
            for fi, (tr_g, te_g) in enumerate(folds3):
                sup_pool = tr_g[np.isin(ds_3load.payload_kg[tr_g], sup_loads)]
                q_sub = te_g[np.isclose(ds_3load.payload_kg[te_g], qry_load)]
                sup = subsample_balanced(sup_pool, min(256, len(sup_pool)), seed=400 + fi, strata=ds_3load.payload_kg)
                req, yq = build_real_request(ds_3load, sup, q_sub, include_load=True, include_chain=True)
                fs.append(score_real_3d(ad(req, denom_nm=ds_3load.denom_nm), yq))
            tres[mname] = _avg_dicts(fs)
        cross_payload[tname] = tres

    # 2D. Independent 100pt LHS test evaluation conditioned on 64pt grid
    sup_grid = subsample_balanced(np.arange(len(ds_3load.q_rad)), 256, seed=555, strata=ds_3load.payload_kg)
    ds_comb = RealRobotDatasetV6(
        name="rom_comb", display_name="rom_comb",
        robot_public=ds_3load.robot_public, robot=ds_3load.robot,
        q_rad=np.concatenate([ds_3load.q_rad[sup_grid], ds_100lhs.q_rad], axis=0),
        nominal_tcp_m=np.concatenate([ds_3load.nominal_tcp_m[sup_grid], ds_100lhs.nominal_tcp_m], axis=0),
        obs_pos_m=np.concatenate([ds_3load.obs_pos_m[sup_grid], ds_100lhs.obs_pos_m], axis=0),
        payload_kg=np.concatenate([ds_3load.payload_kg[sup_grid], ds_100lhs.payload_kg], axis=0),
        payload_com_m=np.concatenate([ds_3load.payload_com_m[sup_grid], ds_100lhs.payload_com_m], axis=0),
        batch_id=np.array(["tr"] * len(sup_grid) + ["lhs"] * len(ds_100lhs.q_rad)),
        groups=np.arange(len(sup_grid) + len(ds_100lhs.q_rad)),
        fk_residual_mm=ds_3load.fk_residual_mm, denom_nm=ds_3load.denom_nm,
        iso_repeatability_mm=ds_3load.iso_repeatability_mm,
        literature_stiffness_range_nm_rad=ds_3load.literature_stiffness_range_nm_rad,
    )
    req_lhs, y_lhs = build_real_request(
        ds_comb, np.arange(len(sup_grid)), np.arange(len(sup_grid), len(sup_grid) + len(ds_100lhs.q_rad)),
        include_load=True, include_chain=True,
    )
    eval_100lhs = {mname: score_real_3d(ad(req_lhs, denom_nm=ds_3load.denom_nm), y_lhs) for mname, ad in adapters_3d.items()}

    return {
        "display_name": ds_3load.display_name,
        "n_rows": int(len(ds_3load.q_rad)),
        "n_groups": int(len(np.unique(ds_3load.groups))),
        "fk_residual_mm": float(ds_3load.fk_residual_mm),
        "raw_rmse_mm": float(np.sqrt(np.mean(np.sum(ds_3load.raw_err_mm ** 2, axis=1)))),
        "b_max": int(b_max),
        "main_bmax": main_bmax,
        "model_h_v6_3seed_bmax": h3_sum,
        "native_pos_only_bmax": _avg_dicts(nat_fs),
        "identified_stiffness_j2_j3_median_nm_rad": float(np.median(stiff_med[1:3])) if stiff_med is not None else None,
        "whitening": whitening,
        "paired_delta_E": paired_dE,
        "cross_payload": cross_payload,
        "eval_64grid_to_100LHS": eval_100lhs,
    }


# ---------------------------------------------------------------------------
# 3. Horizontal Half-Workspace (Zone A <-> Zone B) G-only Transfer Across ALL Robots (Pos + 6D Rot!)
# ---------------------------------------------------------------------------
def eval_horizontal_halfspace_G_transfer(
    datasets_3d: list[RealRobotDatasetV6],
    datasets_6d: list[RealRobotDatasetV6],
    adapters_3d: dict,
    predictors_6d: dict,
) -> dict:
    """Split each robot's spatial groups into two disjoint half-workspaces by J1 median (Zone A <-> Zone B)
    and evaluate bidirectional Raw -> G-only -> GE -> GER extrapolation across ALL models."""
    out = {"pos_3d": {}, "pose_6d": {}}
    core_models = ("DeepMLP_v6", "Phys+MLP_v6", "Phys-LS_v6", "Phys_v6", "Model_H_v6_seed_17")

    def _split_zones(ds: RealRobotDatasetV6) -> tuple[np.ndarray, np.ndarray, float]:
        ug = np.unique(ds.groups)
        g_j1 = np.array([ds.q_rad[ds.groups == g, 0].mean() for g in ug])
        med = float(np.median(g_j1))
        za_g = set(ug[g_j1 <= med].tolist())
        # ensure non-empty both sides even if ties exist
        if len(za_g) == len(ug):
            half = len(ug) // 2
            za_g = set(ug[np.argsort(g_j1)[:half]].tolist())
        za = np.array([i for i, g in enumerate(ds.groups) if g in za_g], dtype=int)
        zb = np.array([i for i, g in enumerate(ds.groups) if g not in za_g], dtype=int)
        span_deg = float(np.degrees(g_j1.max() - g_j1.min()))
        return za, zb, span_deg

    for ds in datasets_3d:
        za, zb, span_deg = _split_zones(ds)
        has_load = ds.payload_kg is not None
        res_ds = {"n_zone_a": int(len(za)), "n_zone_b": int(len(zb)), "j1_span_deg": span_deg, "models": {}}
        for mname in core_models:
            ad = adapters_3d[mname]
            dirs = []
            for s_idx, q_idx, sd in ((za, zb, 711), (zb, za, 722)):
                sup = subsample_balanced(s_idx, min(256, len(s_idx)), seed=sd, strata=ds.payload_kg)
                req, yq = build_real_request(ds, sup, q_idx, include_load=has_load, include_chain=True)
                sc = score_real_3d(ad(req, denom_nm=ds.denom_nm), yq)
                st = sc["stage_rmse_mm"]
                dirs.append({
                    "raw": st["raw"],
                    "after_G": st["after_G"],
                    "after_GE": st["after_GE"],
                    "after_GER": st["after_GER"],
                    "G_only_reduction_pct": float(100.0 * (1.0 - st["after_G"] / max(st["raw"], 1e-9))),
                    "GE_reduction_pct": float(100.0 * (1.0 - st["after_GE"] / max(st["raw"], 1e-9))),
                    "GER_reduction_pct": float(100.0 * (1.0 - st["after_GER"] / max(st["raw"], 1e-9))),
                })
            res_ds["models"][mname] = {"A_to_B": dirs[0], "B_to_A": dirs[1], "bidirectional_mean": _avg_dicts(dirs)}
        out["pos_3d"][ds.name] = res_ds

    for ds in datasets_6d:
        za, zb, span_deg = _split_zones(ds)
        res_ds = {"n_zone_a": int(len(za)), "n_zone_b": int(len(zb)), "j1_span_deg": span_deg, "models": {}}
        for mname in core_models:
            pfn = predictors_6d[mname]
            dirs = []
            for s_idx, q_idx, sd in ((za, zb, 733), (zb, za, 744)):
                sup = subsample_balanced(s_idx, min(256, len(s_idx)), seed=sd)
                req, y6 = build_real_request_6d(ds, sup, q_idx, include_chain=True)
                sc, _ = score_real_6d_detailed(pfn(req), ds, q_idx, y6)
                sp, sr = sc["stage_pos_mm"], sc["stage_rot_deg"]
                dirs.append({
                    "pos_mm": sp,
                    "rot_deg": sr,
                    "pos_G_only_reduction_pct": float(100.0 * (1.0 - sp["after_G"] / max(sp["raw"], 1e-9))),
                    "pos_GER_reduction_pct": float(100.0 * (1.0 - sp["after_GER"] / max(sp["raw"], 1e-9))),
                    "rot_G_only_reduction_pct": float(100.0 * (1.0 - sr["after_G"] / max(sr["raw"], 1e-9))),
                    "rot_GE_reduction_pct": float(100.0 * (1.0 - sr["after_GE"] / max(sr["raw"], 1e-9))),
                    "rot_GER_reduction_pct": float(100.0 * (1.0 - sr["after_GER"] / max(sr["raw"], 1e-9))),
                })
            res_ds["models"][mname] = {"A_to_B": dirs[0], "B_to_A": dirs[1], "bidirectional_mean": _avg_dicts(dirs)}
        out["pose_6d"][ds.name] = res_ds

    return out


# ---------------------------------------------------------------------------
# 4. Direct Real-World Repeatability (R & Module 5) in 3D Position AND 3D Orientation!
# ---------------------------------------------------------------------------
def eval_repeatability_pos_and_rot(
    ipa_c: RealRobotDatasetV6,
    ipa_d: RealRobotDatasetV6,
    ipa_b: RealRobotDatasetV6,
    rom_216: RealRobotDatasetV6,
    r3100: RealRobotDatasetV6,
    predictors_6d: dict,
    adapters_3d: dict,
) -> dict:
    out = {}

    def _extract_clusters(q_rad: np.ndarray, tol_rad: float = 1e-3, min_size: int = 2) -> list[list[int]]:
        tree = cKDTree(q_rad)
        pairs = list(tree.query_pairs(tol_rad))
        adj = {i: [] for i in range(len(q_rad))}
        for i, j in pairs:
            adj[i].append(j); adj[j].append(i)
        vis, comps = set(), []
        for i in range(len(q_rad)):
            if i not in vis and adj[i]:
                st, comp = [i], []
                while st:
                    u = st.pop()
                    if u in vis:
                        continue
                    vis.add(u); comp.append(u)
                    st.extend(adj[u])
                if len(comp) >= min_size:
                    comps.append(sorted(comp))
        return comps

    # 4A. IPA UR10 6D (Series_D ISO 9283 & Series_B): BOTH 3D Position std AND 3D Orientation std!
    for tag, ds_rep, min_sz in [
        ("IPA_UR10_Series_D_ISO_6D", ipa_d, 3),
        ("IPA_UR10_Series_B_Repeats_6D", ipa_b, 2),
    ]:
        comps = _extract_clusters(ds_rep.q_rad, tol_rad=1e-3, min_size=min_sz)
        rep_idx = np.array([c[0] for c in comps], dtype=int)
        emp_pos_mm = np.array([
            float(np.sqrt(np.sum(np.var(ds_rep.obs_pos_m[c] * 1000.0, axis=0, ddof=1))))
            for c in comps
        ], dtype=np.float64)
        emp_rot_deg = []
        for c in comps:
            R0 = ds_rep.obs_rot_mats[c[0]]
            dvecs = Rotation.from_matrix(np.einsum("ij,njk->nik", R0.T, ds_rep.obs_rot_mats[c])).as_rotvec()
            emp_rot_deg.append(float(np.degrees(np.sqrt(np.sum(np.var(dvecs, axis=0, ddof=1))))))
        emp_rot_deg = np.asarray(emp_rot_deg, dtype=np.float64)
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
            "empirical_pos_std_mm": {
                "min": float(emp_pos_mm.min()), "median": float(np.median(emp_pos_mm)),
                "mean": float(emp_pos_mm.mean()), "max": float(emp_pos_mm.max()),
            },
            "empirical_rot_std_deg": {
                "min": float(emp_rot_deg.min()), "median": float(np.median(emp_rot_deg)),
                "mean": float(emp_rot_deg.mean()), "max": float(emp_rot_deg.max()),
            },
            "models": {},
        }
        for mname in ("Model_H_v6_seed_17", "H_v6_ab5_no_het_rep", "Phys_v6"):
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
                "pred_pos_std_mm_range": [float(p_pos.min()), float(p_pos.max())],
                "pos_pearson_r": float(pearsonr(p_pos, emp_pos_mm).statistic) if np.std(p_pos) > 1e-10 else 0.0,
                "pos_spearman_rho": float(spearmanr(p_pos, emp_pos_mm).statistic) if np.std(p_pos) > 1e-10 else 0.0,
                "pos_reach_spearman": float(spearmanr(reach_m, p_pos).statistic) if np.std(p_pos) > 1e-10 else 0.0,
                "pred_rot_std_deg_median": float(np.median(p_rot)),
                "pred_rot_std_deg_range": [float(p_rot.min()), float(p_rot.max())],
                "rot_pearson_r": float(pearsonr(p_rot, emp_rot_deg).statistic) if np.std(p_rot) > 1e-10 else 0.0,
                "rot_spearman_rho": float(spearmanr(p_rot, emp_rot_deg).statistic) if np.std(p_rot) > 1e-10 else 0.0,
                "rot_reach_spearman": float(spearmanr(reach_m, p_rot).statistic) if np.std(p_rot) > 1e-10 else 0.0,
            }
        out[tag] = entry

    # 4B. Romano KUKA 216pt x 6 approach directions (216 exact clusters = 1,296 rows)
    comps_rom = _extract_clusters(rom_216.q_rad, tol_rad=1e-4, min_size=6)
    rep_rom = np.array([c[0] for c in comps_rom], dtype=int)
    emp_rom = np.array([float(np.sqrt(np.sum(np.var(rom_216.obs_pos_m[c] * 1000.0, axis=0, ddof=1)))) for c in comps_rom])
    reach_rom = np.linalg.norm(rom_216.nominal_tcp_m[rep_rom, :3, 3], axis=-1)
    # 5-fold group CV over the 216 clusters so query clusters are strictly unseen
    folds_rom = group_kfold_indices(np.arange(len(comps_rom)), k=5, seed=91)
    rom_entry = {
        "n_repeat_clusters": int(len(comps_rom)),
        "empirical_pos_std_mm": {
            "min": float(emp_rom.min()), "median": float(np.median(emp_rom)),
            "mean": float(emp_rom.mean()), "max": float(emp_rom.max()),
        },
        "empirical_reach_spearman": float(spearmanr(reach_rom, emp_rom).statistic),
        "models": {},
    }
    for mname in ("Model_H_v6_seed_17", "H_v6_ab5_no_het_rep", "Phys_v6"):
        ad = adapters_3d[mname]
        pred_all = np.zeros(len(comps_rom), dtype=np.float64)
        for fi, (tr_c, te_c) in enumerate(folds_rom):
            sup_rows = np.array([idx for ci in tr_c for idx in comps_rom[ci]], dtype=int)
            sup = subsample_balanced(sup_rows, min(256, len(sup_rows)), seed=900 + fi)
            qry = rep_rom[te_c]
            req, _ = build_real_request(rom_216, sup, qry, include_load=True, include_chain=True)
            pr = ad(req, denom_nm=rom_216.denom_nm)
            pred_all[te_c] = np.sqrt(np.maximum(np.trace(pr.rep_cov_mm2, axis1=1, axis2=2), 1e-12))
        rom_entry["models"][mname] = {
            "pred_pos_std_mm_median": float(np.median(pred_all)),
            "pred_pos_std_mm_range": [float(pred_all.min()), float(pred_all.max())],
            "pos_pearson_r": float(pearsonr(pred_all, emp_rom).statistic) if np.std(pred_all) > 1e-10 else 0.0,
            "pos_spearman_rho": float(spearmanr(pred_all, emp_rom).statistic) if np.std(pred_all) > 1e-10 else 0.0,
            "pos_reach_spearman": float(spearmanr(reach_rom, pred_all).statistic) if np.std(pred_all) > 1e-10 else 0.0,
        }
    out["Romano_KUKA_216pt_6Dir_Repeats"] = rom_entry

    # 4C. Internal KUKA KR210 R3100 (28 repeat pairs)
    comps_31 = _extract_clusters(r3100.q_rad, tol_rad=1e-2, min_size=2)
    rep_31 = np.array([c[0] for c in comps_31], dtype=int)
    emp_31 = np.array([float(np.sqrt(np.sum(np.var(r3100.obs_pos_m[c] * 1000.0, axis=0, ddof=1)))) for c in comps_31])
    non_rep = np.array([i for i in range(len(r3100.q_rad)) if i not in set(sum(comps_31, []))], dtype=int)
    req31, _ = build_real_request(r3100, non_rep, rep_31, include_load=False, include_chain=True)
    r31_entry = {
        "n_repeat_clusters": int(len(comps_31)),
        "empirical_pos_std_mm": {
            "min": float(emp_31.min()), "median": float(np.median(emp_31)),
            "mean": float(emp_31.mean()), "max": float(emp_31.max()),
        },
        "models": {},
    }
    for mname in ("Model_H_v6_seed_17", "H_v6_ab5_no_het_rep", "Phys_v6"):
        pr = adapters_3d[mname](req31, denom_nm=r3100.denom_nm)
        ps = np.sqrt(np.maximum(np.trace(pr.rep_cov_mm2, axis1=1, axis2=2), 1e-12))
        r31_entry["models"][mname] = {
            "pred_pos_std_mm_median": float(np.median(ps)),
            "pred_pos_std_mm_range": [float(ps.min()), float(ps.max())],
            "pos_pearson_r": float(pearsonr(ps, emp_31).statistic) if np.std(ps) > 1e-10 else 0.0,
            "pos_spearman_rho": float(spearmanr(ps, emp_31).statistic) if np.std(ps) > 1e-10 else 0.0,
        }
    out["KUKA_R3100_Repeats"] = r31_entry
    return out


# ---------------------------------------------------------------------------
# 5. Secondary Diagnostics Horizontal Rollout (Counterfactual 3D+6D & Self-Weight Extrap)
# ---------------------------------------------------------------------------
def eval_secondary_horizontal_diagnostics(
    ipa_c: RealRobotDatasetV6,
    datasets_3d_cf: list[RealRobotDatasetV6],
    datasets_noload_open: list[RealRobotDatasetV6],
    adapters_3d: dict,
    predictors_6d: dict,
    anchor: Path,
    m_s17: PhyJDGPv6,
) -> dict:
    out = {"counterfactual_3d": {}, "counterfactual_6d_ipa_ur10": {}, "self_weight_torque_extrap_open": {}}
    core_models = ("DeepMLP_v6", "Phys+MLP_v6", "Phys-LS_v6", "Phys_v6", "Model_H_v6_seed_17")

    # 5A. 3D Counterfactual injection across ALL remaining 3D robots (5 seeds each)
    for ds in datasets_3d_cf:
        folds = group_kfold_indices(ds.groups, k=5, seed=444)
        sup_all, qry_idx = folds[0]
        sup_idx = subsample_balanced(sup_all, min(192, len(sup_all)), seed=445)
        out["counterfactual_3d"][ds.name] = {}
        for kind in ("G", "E"):
            kres = {}
            for mname in core_models:
                ad = adapters_3d[mname]
                recs, l1s, l2s, inj_l = [], [], [], []
                for s_i in range(5):
                    obs_inj, delta_mm, m_kg, com_m = inject_physical_counterfactual(ds, kind, seed=1000 + s_i)
                    use_l = (kind == "E")
                    req_b, _ = build_real_request(ds, sup_idx, qry_idx, include_load=use_l, include_chain=True, payload_override_kg=m_kg, payload_com_override_m=com_m)
                    req_i, _ = build_real_request(ds, sup_idx, qry_idx, include_load=use_l, include_chain=True, obs_pos_override_m=obs_inj, payload_override_kg=m_kg, payload_com_override_m=com_m)
                    pb = ad(req_b, denom_nm=ds.denom_nm)
                    pi = ad(req_i, denom_nm=ds.denom_nm)
                    dg, de, dr = pi.g_pos_mm - pb.g_pos_mm, pi.e_pos_mm - pb.e_pos_mm, pi.r_pos_mm - pb.r_pos_mm
                    dt = delta_mm[qry_idx]
                    irms = float(np.sqrt(np.mean(np.sum(dt ** 2, axis=1))))
                    inj_l.append(irms)
                    tp, o1, o2 = (dg, de, dr) if kind == "G" else (de, dg, dr)
                    erms = float(np.sqrt(np.mean(np.sum((tp - dt) ** 2, axis=1))))
                    recs.append(100.0 * (1.0 - erms / max(irms, 1e-9)))
                    l1s.append(100.0 * float(np.sqrt(np.mean(np.sum(o1 ** 2, axis=1)))) / max(irms, 1e-9))
                    l2s.append(100.0 * float(np.sqrt(np.mean(np.sum(o2 ** 2, axis=1)))) / max(irms, 1e-9))
                lbl1 = "E_leak_pct" if kind == "G" else "G_leak_pct"
                kres[mname] = {
                    "injected_rms_mm": float(np.mean(inj_l)),
                    "recovery_rate_pct": float(np.mean(recs)),
                    lbl1: float(np.mean(l1s)),
                    "R_leak_pct": float(np.mean(l2s)),
                }
            out["counterfactual_3d"][ds.name][f"inject_{kind}"] = kres

    # 5B. 6D Position + Orientation Counterfactual on IPA UR10 Series_C (5 seeds)
    folds_c = group_kfold_indices(ipa_c.groups, k=5, seed=444)
    sup_all_c, qry_c = folds_c[0]
    sup_c = subsample_balanced(sup_all_c, 192, seed=445)
    qry_c = subsample_balanced(qry_c, 256, seed=446)
    for kind in ("G", "E"):
        kres6 = {}
        for mname in core_models:
            pfn = predictors_6d[mname]
            rec_p, leak_p, rec_r, leak_r, ip_l, ir_l = [], [], [], [], [], []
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
                ip_l.append(ip_rms); ir_l.append(ir_rms)

                tp_p, lk_p = (dg_p, de_p) if kind == "G" else (de_p, dg_p)
                tp_r, lk_r = (dg_r, de_r) if kind == "G" else (de_r, dg_r)
                rec_p.append(100.0 * (1.0 - float(np.sqrt(np.mean(np.sum((tp_p - dt_p) ** 2, axis=1)))) / max(ip_rms, 1e-9)))
                leak_p.append(100.0 * float(np.sqrt(np.mean(np.sum(lk_p ** 2, axis=1)))) / max(ip_rms, 1e-9))
                rec_r.append(100.0 * (1.0 - float(np.sqrt(np.mean(np.sum((tp_r - dt_r) ** 2, axis=1)))) / max(ir_rms, 1e-9)))
                leak_r.append(100.0 * float(np.sqrt(np.mean(np.sum(lk_r ** 2, axis=1)))) / max(ir_rms, 1e-9))

            lbl_lk = "E_leak_pct" if kind == "G" else "G_leak_pct"
            kres6[mname] = {
                "injected_pos_rms_mm": float(np.mean(ip_l)),
                "pos_recovery_rate_pct": float(np.mean(rec_p)),
                f"pos_{lbl_lk}": float(np.mean(leak_p)),
                "injected_rot_rms_deg": float(np.mean(ir_l)),
                "rot_recovery_rate_pct": float(np.mean(rec_r)),
                f"rot_{lbl_lk}": float(np.mean(leak_r)),
            }
        out["counterfactual_6d_ipa_ur10"][f"inject_{kind}"] = kres6

    # 5C. Self-Weight High-Torque Extrapolation on open-source zero-load robots
    sw_variants = {
        "Phys_GP_G_only": RealPhysGPAdapterV6(anchor, g_only=True),
        "Phys_GP_G_Eself": RealPhysGPAdapterV6(anchor, g_only=False),
        "Model_H_v6_G_only_GP": RealPhyJAdapterV6(m_s17, g_only=True, no_gp=False),
        "Model_H_v6_Full": RealPhyJAdapterV6(m_s17, g_only=False, no_gp=False),
    }
    for ds in datasets_noload_open:
        _, norm_j23 = compute_self_gravity_torque_norm(ds)
        ug = np.unique(ds.groups)
        g_tau = np.array([norm_j23[ds.groups == g].mean() for g in ug])
        med_t = float(np.median(g_tau))
        low_g = set(ug[g_tau <= med_t].tolist())
        sup_all = np.array([i for i, g in enumerate(ds.groups) if g in low_g], dtype=int)
        qry_idx = np.array([i for i, g in enumerate(ds.groups) if g not in low_g], dtype=int)
        sup_idx = subsample_balanced(sup_all, min(256, len(sup_all)), seed=909)
        req, yq = build_real_request(ds, sup_idx, qry_idx, include_load=False, include_chain=True)
        dres = {
            "sup_mean_torque_nm": float(norm_j23[sup_idx].mean()),
            "qry_mean_torque_nm": float(norm_j23[qry_idx].mean()),
            "models": {},
        }
        tq = norm_j23[qry_idx]
        for vn, vf in sw_variants.items():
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
        out["self_weight_torque_extrap_open"][ds.name] = dres

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v8-root", type=Path, required=True)
    ap.add_argument("--exp-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    ext_open_root = args.v8_root / "real/registered/external_open"
    xacro_2700 = args.v8_root / "real/registered/v001/kuka_nominal/kr210_r2700_2_macro.xacro"
    anchor = args.exp_root / "artifacts/phys_anchor_v6.npz"

    print("Loading frozen 8-epoch checkpoints (0 real-robot gradient steps)...", flush=True)
    m_s17 = PhyJDGPv6.load_checkpoint(args.exp_root / "phyj_v6_formal/seed_17/best.pt", device="cpu")
    m_s29 = PhyJDGPv6.load_checkpoint(args.exp_root / "phyj_v6_formal/seed_29/best.pt", device="cpu")
    m_s43 = PhyJDGPv6.load_checkpoint(args.exp_root / "phyj_v6_formal/seed_43/best.pt", device="cpu")
    m_ab1 = PhyJDGPv6.load_checkpoint(args.exp_root / "ablations/H_v6_ab1_no_hyperprior/best.pt", device="cpu")
    m_ab5 = PhyJDGPv6.load_checkpoint(args.exp_root / "ablations/H_v6_ab5_no_het_rep/best.pt", device="cpu")
    m_deep = DeepMLPBaselineV6.load_checkpoint(args.exp_root / "artifacts/deep_mlp_v6/best.pt", device="cpu")
    m_pmlp = PhysMLPBaselineV6.load_checkpoint(args.exp_root / "artifacts/phys_mlp_v6/best.pt", device="cpu")

    adapters_3d = {
        "Phys-LS_v6": RealPhysLSAdapterV6(anchor),
        "Phys_v6": RealPhysGPAdapterV6(anchor),
        "DeepMLP_v6": RealGenericPredictorAdapterV6(DeepMLPPredictorV6(m_deep)),
        "Phys+MLP_v6": RealGenericPredictorAdapterV6(PhysMLPPredictorV6(m_pmlp, anchor)),
        "Model_H_v6_seed_17": RealPhyJAdapterV6(m_s17),
        "H_v6_ab1_no_hyperprior": RealPhyJAdapterV6(m_ab1),
        "H_v6_ab5_no_het_rep": RealPhyJAdapterV6(m_ab5),
    }
    h3_3d = [RealPhyJAdapterV6(m_s17), RealPhyJAdapterV6(m_s29), RealPhyJAdapterV6(m_s43)]

    predictors_6d = {
        "Phys-LS_v6": PhysLSBaselineV6(anchor),
        "Phys_v6": PhysBaselineV6(anchor),
        "DeepMLP_v6": DeepMLPPredictorV6(m_deep),
        "Phys+MLP_v6": PhysMLPPredictorV6(m_pmlp, anchor),
        "Model_H_v6_seed_17": PhyJPredictorV6(m_s17),
        "H_v6_ab1_no_hyperprior": PhyJPredictorV6(m_ab1),
        "H_v6_ab5_no_het_rep": PhyJPredictorV6(m_ab5),
    }
    h3_6d = [PhyJPredictorV6(m_s17), PhyJPredictorV6(m_s29), PhyJPredictorV6(m_s43)]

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
        "version": "ger_v6_real_robots_comprehensive_9robots_v1",
        "ipa_ur10_6d_all3_series": {},
        "romano_kuka_multiload": {},
        "horizontal_halfspace_G_transfer": {},
        "repeatability_pos_and_6d_rot": {},
        "secondary_horizontal_diagnostics": {},
    }

    print("\n=== [1/5] All 3 IPA UR10 6-DoF Series (4,900 Real 6D Poses: Pos + Rot + 6D Whitening + Stiffness) ===", flush=True)
    for tag, ds_i in [("Series_C_Random", ipa_c), ("Series_B_JointGrid", ipa_b), ("Series_D_ISO9283", ipa_d)]:
        r_i = eval_ipa_6d_series(ds_i, predictors_6d, h3_6d, adapters_3d["Model_H_v6_seed_17"])
        summary["ipa_ur10_6d_all3_series"][tag] = r_i
        h3 = r_i["model_h_v6_3seed_bmax_6d"]
        wh = r_i["whitening_6d"]
        print(
            f"  {tag:20s}: pos {r_i['raw_pos_rmse_mm']:.3f} -> {h3['pos_rmse_mm']['mean']:.4f}±{h3['pos_rmse_mm']['std']:.4f} mm (-{h3['pos_reduction_pct']['mean']:.1f}%) | "
            f"rot {r_i['raw_rot_rmse_deg']:.4f} -> {h3['rot_rmse_deg']['mean']:.4f}±{h3['rot_rmse_deg']['std']:.4f} deg (-{h3['rot_reduction_pct']['mean']:.1f}%) | "
            f"6D_NLL={h3['nll_6d']['mean']:.3f} | K_J23={r_i['identified_stiffness_j2_j3_median_nm_rad']:.2e} | "
            f"rot_whiten kNN: {wh['rot_spatial_autocorr_knn5']['raw']:.3f}->{wh['rot_spatial_autocorr_knn5']['after_GER']:.3f}",
            flush=True,
        )

    print("\n=== [2/5] UNIMORE Romano KUKA KR210 Multi-Load (39/79/105 kg, RCIM 2026) ===", flush=True)
    rom_res = eval_romano_kuka_suite(rom_3l, rom_lhs, adapters_3d, h3_3d)
    summary["romano_kuka_multiload"] = rom_res
    rh = rom_res["model_h_v6_3seed_bmax"]
    r_de = rom_res["paired_delta_E"]["105_minus_39kg"]["models"]["Model_H_v6_seed_17"]
    r_ex = rom_res["cross_payload"]["extrap_to_105kg"]["Model_H_v6_seed_17"]
    print(
        f"  Romano 5-Fold CV: raw={rom_res['raw_rmse_mm']:.3f} -> H_v6={rh['rmse_3d_mm']['mean']:.4f}±{rh['rmse_3d_mm']['std']:.4f} mm (-{rh['reduction_pct']['mean']:.1f}%) "
        f"NLL={rh['nll_3d']['mean']:+.3f} K_J23={rom_res['identified_stiffness_j2_j3_median_nm_rad']:.2e}",
        flush=True,
    )
    print(
        f"  Romano dE(105-39): dE_3D={r_de['delta_E_rmse_3d_mm']:.4f} dE_Z={r_de['delta_E_rmse_z_mm']:.4f} R2_Z={r_de['delta_E_r2_z']:+.3f} cos={r_de['delta_E_cos_sim']:.4f} G_inv={r_de['G_load_invariance_rms_mm']:.4f}",
        flush=True,
    )
    print(
        f"  Romano Extrap->105kg: raw={r_ex['raw_rmse_mm']:.3f} -> H_v6={r_ex['rmse_3d_mm']:.4f} (-{r_ex['reduction_pct']:.1f}%) NLL={r_ex['nll_3d']:+.3f}",
        flush=True,
    )

    print("\n=== [3/5] Horizontal Half-Workspace (Zone A <-> Zone B) G-only Transfer Across ALL 9 Robots ===", flush=True)
    all_3d_list = [kr_sw1, kr_sw2, rom_3l, thu_u5, alv_u10, int_u5, int_27, int_31, int_33]
    all_6d_list = [ipa_c, ipa_b, ipa_d]
    g_horiz = eval_horizontal_halfspace_G_transfer(all_3d_list, all_6d_list, adapters_3d, predictors_6d)
    summary["horizontal_halfspace_G_transfer"] = g_horiz
    for dn, dv in g_horiz["pos_3d"].items():
        hm = dv["models"]["Model_H_v6_seed_17"]["bidirectional_mean"]
        pm = dv["models"]["Phys_v6"]["bidirectional_mean"]
        dm = dv["models"]["DeepMLP_v6"]["bidirectional_mean"]
        print(
            f"  [3D {dn:22s}] Raw={hm['raw']:.3f} -> H_v6 G-only={hm['after_G']:.3f} (-{hm['G_only_reduction_pct']:.1f}%) "
            f"[Phys_v6={pm['after_G']:.3f}, DeepMLP={dm['after_G']:.3f}] -> GER={hm['after_GER']:.3f}",
            flush=True,
        )
    for dn, dv in g_horiz["pose_6d"].items():
        hm = dv["models"]["Model_H_v6_seed_17"]["bidirectional_mean"]
        pm = dv["models"]["Phys_v6"]["bidirectional_mean"]
        dm = dv["models"]["DeepMLP_v6"]["bidirectional_mean"]
        print(
            f"  [6D {dn:22s}] Pos G-only: {hm['pos_mm']['raw']:.3f}->{hm['pos_mm']['after_G']:.3f}mm (-{hm['pos_G_only_reduction_pct']:.1f}%) | "
            f"Rot G-only: {hm['rot_deg']['raw']:.4f}->{hm['rot_deg']['after_G']:.4f}deg (-{hm['rot_G_only_reduction_pct']:.1f}%) "
            f"[Phys_v6={pm['rot_deg']['after_G']:.4f}, DeepMLP={dm['rot_deg']['after_G']:.4f}]",
            flush=True,
        )

    print("\n=== [4/5] Direct Real-World Repeatability (R & Module 5) in Position + 6D Orientation ===", flush=True)
    rep_res = eval_repeatability_pos_and_rot(ipa_c, ipa_d, ipa_b, rom_216, int_31, predictors_6d, adapters_3d)
    summary["repeatability_pos_and_6d_rot"] = rep_res
    for rk, rv in rep_res.items():
        hm = rv["models"]["Model_H_v6_seed_17"]
        pm = rv["models"]["Phys_v6"]
        rot_str = ""
        if "empirical_rot_std_deg" in rv:
            rot_str = (
                f" | ROT emp={rv['empirical_rot_std_deg']['median']:.4f}deg vs H_v6={hm['pred_rot_std_deg_median']:.4f}deg "
                f"(r={hm['rot_pearson_r']:+.3f}, Phys={pm['pred_rot_std_deg_median']:.4f}deg)"
            )
        print(
            f"  {rk:30s} (n={rv['n_repeat_clusters']:3d}): POS emp={rv['empirical_pos_std_mm']['median']:.4f}mm "
            f"vs H_v6={hm['pred_pos_std_mm_median']:.4f}mm (r={hm['pos_pearson_r']:+.3f}, Phys={pm['pred_pos_std_mm_median']:.4f}mm){rot_str}",
            flush=True,
        )

    print("\n=== [5/5] Secondary Diagnostics Horizontal Rollout (Counterfactual 3D+6D & Open Self-Weight Extrap) ===", flush=True)
    cf_3d_targets = [kr_sw1, rom_3l, thu_u5, alv_u10, int_31, int_33]
    noload_open = [ipa_c, thu_u5, alv_u10]
    sec_res = eval_secondary_horizontal_diagnostics(ipa_c, cf_3d_targets, noload_open, adapters_3d, predictors_6d, anchor, m_s17)
    summary["secondary_horizontal_diagnostics"] = sec_res
    cf6_g = sec_res["counterfactual_6d_ipa_ur10"]["inject_G"]["Model_H_v6_seed_17"]
    cf6_e = sec_res["counterfactual_6d_ipa_ur10"]["inject_E"]["Model_H_v6_seed_17"]
    print(
        f"  6D Counterfactual IPA UR10 H_v6: dG pos_rec={cf6_g['pos_recovery_rate_pct']:.1f}% rot_rec={cf6_g['rot_recovery_rate_pct']:.1f}% (E_leak_rot={cf6_g['rot_E_leak_pct']:.2f}%) | "
        f"dE pos_rec={cf6_e['pos_recovery_rate_pct']:.1f}% rot_rec={cf6_e['rot_recovery_rate_pct']:.1f}% (G_leak_rot={cf6_e['rot_G_leak_pct']:.2f}%)",
        flush=True,
    )

    summary["elapsed_seconds"] = float(time.perf_counter() - t0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL COMPREHENSIVE 9-ROBOT & 6D EXPERIMENTS DONE in {summary['elapsed_seconds']/60.0:.2f} min -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
