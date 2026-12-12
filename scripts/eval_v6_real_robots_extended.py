"""Extended Zero-Shot Real-World Validation Suite (P2-2 + P2-3 + P3):

1. Open-Source 4-Robot Benchmark Expansion (Zero Fine-Tuning on Real Data!):
   - Fraunhofer IPA UR10 6-DoF (Leica T-MAC, Series_C 2,773 random 6D poses + Series_C -> Series_D ISO 9283):
     FULL 6D position (mm) + orientation (deg) + 6D Joint NLL + cov95!
   - Tsinghua External UR5 (GTS3800 Laser Tracker, 1,020 poses, FK residual 0.013 mm)
   - Alvin External UR10 (Leica T-MAC, 80 poses, FK residual 0.0015 mm)
   - ABB IRB 120 (IEEE TNNLS 2022, 1,042 poses, ABB brand expansion!)

2. P2-2 Global Geometric (G) Transfer Dissection (Decomposed Cross-Region & Cross-Session):
   - KUKA KR300 SW1 -> SW2 & SW2 -> SW1: Raw vs G-only vs G+E vs G+E+R
   - KUKA KR210 R3100 batch1 -> batch2/3/4: Raw vs G-only vs G+E vs G+E+R

3. P2-3 + P3 Direct Real-World Repeatability (R & Module 5) Validation:
   - Fraunhofer IPA UR10 Series_D (ISO 9283 cubes, 31 repeat clusters)
   - Fraunhofer IPA UR10 Series_B (293 near-exact repeat pairs)
   - KUKA KR210 R3100 (28 exact/near-exact repeat pairs)
   Compares Model H_v6 Module 5 pose-dependent predicted repeatability sigma_rep(q)
   against real measured same-pose repeatability dispersion (vs ab5 & Phys_v6 constant baselines).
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
    load_abb_irb120,
    load_alvin_ur10,
    load_internal_real,
    load_ipa_ur10_6d,
    load_kr300_real,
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
    RealDeepMLPAdapterV6,
    RealPhyJAdapterV6,
    RealPhysGPAdapterV6,
    RealPhysLSAdapterV6,
    RealPhysMLPAdapterV6,
    project_chart_to_pos_mm,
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


def subsample_support(tr_idx: np.ndarray, budget: int, seed: int = 0) -> np.ndarray:
    if len(tr_idx) <= budget:
        return tr_idx.copy()
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(tr_idx, size=budget, replace=False))


def score_real_6d(pred, ds: RealRobotDatasetV6, qry_idx: np.ndarray, y_qry_6d: np.ndarray) -> dict:
    """Exact 6D (position mm + geodesic rotation deg + 6D joint NLL + cov95) scorer."""
    nom_qry = ds.nominal_tcp_m[qry_idx]
    p_true = ds.obs_pos_m[qry_idx]
    R_true = ds.obs_rot_mats[qry_idx]

    # Raw 6D errors
    raw_pos_mm = np.linalg.norm(1000.0 * (p_true - nom_qry[:, :3, 3]), axis=-1)
    raw_rot_deg = np.degrees(Rotation.from_matrix(np.einsum("nji,njk->nik", nom_qry[:, :3, :3], R_true)).magnitude())

    # Predicted corrected pose T_pred = chart_exp(y_hat) @ T_nom
    def _stage_err(xi_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        T_p = chart_exp(xi_hat) @ nom_qry
        pos_e = np.linalg.norm(1000.0 * (T_p[:, :3, 3] - p_true), axis=-1)
        rot_e = np.degrees(Rotation.from_matrix(np.einsum("nji,njk->nik", T_p[:, :3, :3], R_true)).magnitude())
        return pos_e, rot_e

    pos_ger, rot_ger = _stage_err(pred.y_hat)
    pos_g, rot_g = _stage_err(pred.g_hat)
    pos_ge, rot_ge = _stage_err(pred.g_hat + pred.e_hat)

    # 6D Joint NLL & Mahalanobis coverage on left-chart residual (y_hat - y_qry_6d)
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

    # Also 3D projected position NLL for direct cross-table comparability
    cov3 = project_cov_to_pos_mm2(cov6, nom_qry[:, :3, 3])
    err3 = 1000.0 * ((chart_exp(pred.y_hat) @ nom_qry)[:, :3, 3] - p_true)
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
    p_rms = float(np.sqrt(np.mean(pos_ger ** 2)))
    r_rms = float(np.sqrt(np.mean(rot_ger ** 2)))

    return {
        "n_query": int(n),
        "raw_pos_rmse_mm": raw_p_rms,
        "pos_rmse_mm": p_rms,
        "pos_mae_mm": float(np.mean(pos_ger)),
        "pos_p95_mm": float(np.percentile(pos_ger, 95)),
        "pos_reduction_pct": float(100.0 * (1.0 - p_rms / max(raw_p_rms, 1e-9))),
        "raw_rot_rmse_deg": raw_r_rms,
        "rot_rmse_deg": r_rms,
        "rot_mae_deg": float(np.mean(rot_ger)),
        "rot_p95_deg": float(np.percentile(rot_ger, 95)),
        "rot_reduction_pct": float(100.0 * (1.0 - r_rms / max(raw_r_rms, 1e-9))),
        "nll_6d": nll_6d,
        "nll_3d": nll_3d,
        "cov50_6d": float(np.mean(d2 <= CHI2_6D_50)),
        "cov80_6d": float(np.mean(d2 <= CHI2_6D_80)),
        "cov95_6d": float(np.mean(d2 <= CHI2_6D_95)),
        "stage_pos_mm": {
            "raw": raw_p_rms,
            "after_G": float(np.sqrt(np.mean(pos_g ** 2))),
            "after_GE": float(np.sqrt(np.mean(pos_ge ** 2))),
            "after_GER": p_rms,
        },
        "stage_rot_deg": {
            "raw": raw_r_rms,
            "after_G": float(np.sqrt(np.mean(rot_g ** 2))),
            "after_GE": float(np.sqrt(np.mean(rot_ge ** 2))),
            "after_GER": r_rms,
        },
    }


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


def _knn_autocorr(q_rad: np.ndarray, res_mm: np.ndarray, k: int = 5) -> float:
    if len(q_rad) <= k + 1:
        return 0.0
    tree = cKDTree(q_rad)
    _, idxs = tree.query(q_rad, k=k + 1)
    nbr_mean = res_mm[idxs[:, 1:]].mean(axis=1)
    a, b = res_mm.reshape(-1), nbr_mean.reshape(-1)
    if np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return 0.0
    return float(pearsonr(a, b).statistic)


def run_open_3d_robot(ds: RealRobotDatasetV6, adapters_3d: dict, h3_adapters: list) -> dict:
    """5-fold group CV + budget curve + native对照 + stiffness & whitening for 3D open robots."""
    folds = group_kfold_indices(ds.groups, k=5, seed=42)
    b_max = min(256, min(len(tr) for tr, _ in folds))
    budgets = [b for b in (16, 32, 64, 128, 256) if b <= b_max]
    if b_max not in budgets:
        budgets.append(b_max)

    main_bmax = {}
    for mname, ad in adapters_3d.items():
        fscores = []
        for fi, (tr, te) in enumerate(folds):
            sup = subsample_support(tr, b_max, seed=100 + fi)
            req, y_qry = build_real_request(ds, sup, te, include_load=False, include_chain=True)
            pred = ad(req, denom_nm=ds.denom_nm)
            fscores.append(score_real_3d(pred, y_qry))
        main_bmax[mname] = _avg_dicts(fscores)

    # 3-seed Model H_v6
    s_metrics = []
    for ad in h3_adapters:
        fscores = []
        for fi, (tr, te) in enumerate(folds):
            sup = subsample_support(tr, b_max, seed=100 + fi)
            req, y_qry = build_real_request(ds, sup, te, include_load=False, include_chain=True)
            pred = ad(req, denom_nm=ds.denom_nm)
            fscores.append(score_real_3d(pred, y_qry))
        s_metrics.append(_avg_dicts(fscores))
    h3_summary = {}
    for k in ("rmse_3d_mm", "mae_3d_mm", "p95_3d_mm", "reduction_pct", "nll_3d", "cov95"):
        vals = np.array([m[k] for m in s_metrics], dtype=float)
        h3_summary[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=0))}

    # Native pos-only (no DH chain)
    nat_scores = []
    for fi, (tr, te) in enumerate(folds):
        sup = subsample_support(tr, b_max, seed=100 + fi)
        req, y_qry = build_real_request(ds, sup, te, include_load=False, include_chain=False)
        pred = h3_adapters[0](req, denom_nm=ds.denom_nm)
        nat_scores.append(score_real_3d(pred, y_qry))

    # Budget curve for Model H_v6 seed 17 & Phys_v6
    bcurve = {}
    for mname in ("Model_H_v6_seed_17", "Phys_v6", "Phys-LS_v6"):
        ad = adapters_3d[mname]
        bcurve[mname] = {}
        for b in budgets:
            fscores = []
            for fi, (tr, te) in enumerate(folds):
                sup = subsample_support(tr, b, seed=200 + fi)
                req, y_qry = build_real_request(ds, sup, te, include_load=False, include_chain=True)
                pred = ad(req, denom_nm=ds.denom_nm)
                fscores.append(score_real_3d(pred, y_qry))
            bcurve[mname][str(b)] = _avg_dicts(fscores)

    # Stiffness & progressive whitening on fold 0..4 pooled
    stiff_list, q_all, y_all, g_all, e_all, r_all = [], [], [], [], [], []
    for fi, (tr, te) in enumerate(folds):
        sup = subsample_support(tr, b_max, seed=100 + fi)
        req, y_qry = build_real_request(ds, sup, te, include_load=False, include_chain=True)
        pred = h3_adapters[0](req, denom_nm=ds.denom_nm)
        if pred.stiffness_nm_rad is not None:
            stiff_list.append(pred.stiffness_nm_rad)
        q_all.append(ds.q_rad[te]); y_all.append(y_qry)
        g_all.append(pred.g_pos_mm); e_all.append(pred.e_pos_mm); r_all.append(pred.r_pos_mm)
    q_cat = np.concatenate(q_all); y_cat = np.concatenate(y_all)
    g_cat = np.concatenate(g_all); e_cat = np.concatenate(e_all); r_cat = np.concatenate(r_all)
    _, tau_norm = compute_self_gravity_torque_norm(ds)
    # align tau_norm to concatenated fold order
    tau_cat = np.concatenate([tau_norm[te] for _, te in folds])

    def _grav_c(res):
        return float(abs(pearsonr(res[:, 2], tau_cat).statistic)) if np.std(res[:, 2]) > 1e-10 else 0.0

    stiff_med = np.median(np.stack(stiff_list, axis=0), axis=0) if stiff_list else None
    whitening = {
        "rmse_mm": {
            "raw": float(np.sqrt(np.mean(np.sum(y_cat ** 2, axis=1)))),
            "after_G": float(np.sqrt(np.mean(np.sum((y_cat - g_cat) ** 2, axis=1)))),
            "after_GE": float(np.sqrt(np.mean(np.sum((y_cat - g_cat - e_cat) ** 2, axis=1)))),
            "after_GER": float(np.sqrt(np.mean(np.sum((y_cat - g_cat - e_cat - r_cat) ** 2, axis=1)))),
        },
        "grav_corr_abs_z": {
            "raw": _grav_c(y_cat),
            "after_G": _grav_c(y_cat - g_cat),
            "after_GE": _grav_c(y_cat - g_cat - e_cat),
            "after_GER": _grav_c(y_cat - g_cat - e_cat - r_cat),
        },
        "spatial_autocorr_knn5": {
            "raw": _knn_autocorr(q_cat, y_cat),
            "after_G": _knn_autocorr(q_cat, y_cat - g_cat),
            "after_GE": _knn_autocorr(q_cat, y_cat - g_cat - e_cat),
            "after_GER": _knn_autocorr(q_cat, y_cat - g_cat - e_cat - r_cat),
        },
    }

    return {
        "display_name": ds.display_name,
        "source_kind": ds.source_kind,
        "n_rows": int(len(ds.q_rad)),
        "n_groups": int(len(np.unique(ds.groups))),
        "fk_residual_mm": float(ds.fk_residual_mm),
        "raw_rmse_mm": float(np.sqrt(np.mean(np.sum(ds.raw_err_mm ** 2, axis=1)))),
        "b_max": int(b_max),
        "main_bmax": main_bmax,
        "model_h_v6_3seed_bmax": h3_summary,
        "native_pos_only_bmax": _avg_dicts(nat_scores),
        "budget_curve": bcurve,
        "identified_stiffness_j2_j3_median_nm_rad": float(np.median(stiff_med[1:3])) if stiff_med is not None else None,
        "whitening": whitening,
    }


def run_ipa_6d_benchmark(ds_c: RealRobotDatasetV6, ds_d: RealRobotDatasetV6, predictors_6d: dict, h3_6d: list) -> dict:
    """Full 6D (position + orientation) 5-fold group CV on IPA UR10 Series_C + cross-task C->D."""
    folds = group_kfold_indices(ds_c.groups, k=5, seed=42)
    b_max = 256
    main_bmax = {}
    for mname, pred_fn in predictors_6d.items():
        fscores = []
        for fi, (tr, te) in enumerate(folds):
            sup = subsample_support(tr, b_max, seed=300 + fi)
            req, y6 = build_real_request_6d(ds_c, sup, te, include_chain=True)
            pred = pred_fn(req)
            fscores.append(score_real_6d(pred, ds_c, te, y6))
        main_bmax[mname] = _avg_dicts(fscores)

    # 3-seed Model H_v6 6D
    s_metrics = []
    for pfn in h3_6d:
        fscores = []
        for fi, (tr, te) in enumerate(folds):
            sup = subsample_support(tr, b_max, seed=300 + fi)
            req, y6 = build_real_request_6d(ds_c, sup, te, include_chain=True)
            pred = pfn(req)
            fscores.append(score_real_6d(pred, ds_c, te, y6))
        s_metrics.append(_avg_dicts(fscores))
    h3_sum = {}
    for k in ("pos_rmse_mm", "pos_reduction_pct", "rot_rmse_deg", "rot_reduction_pct", "nll_6d", "nll_3d", "cov95_6d"):
        vals = np.array([m[k] for m in s_metrics], dtype=float)
        h3_sum[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=0))}

    # Native 6D (no chain)
    nat_scores = []
    for fi, (tr, te) in enumerate(folds):
        sup = subsample_support(tr, b_max, seed=300 + fi)
        req, y6 = build_real_request_6d(ds_c, sup, te, include_chain=False)
        pred = h3_6d[0](req)
        nat_scores.append(score_real_6d(pred, ds_c, te, y6))

    # Budget curve b=16..256 for Model H_v6 seed 17 & Phys_v6
    bcurve = {}
    for mname in ("Model_H_v6_seed_17", "Phys_v6", "Phys-LS_v6"):
        pfn = predictors_6d[mname]
        bcurve[mname] = {}
        for b in (16, 32, 64, 128, 256):
            fscores = []
            for fi, (tr, te) in enumerate(folds):
                sup = subsample_support(tr, b, seed=400 + fi)
                req, y6 = build_real_request_6d(ds_c, sup, te, include_chain=True)
                pred = pfn(req)
                fscores.append(score_real_6d(pred, ds_c, te, y6))
            bcurve[mname][str(b)] = _avg_dicts(fscores)

    # Cross-task 6D transfer: support from Series_C (256 random) -> query all Series_D (632 ISO 9283 cubes)
    # Build combined temporary dataset so build_real_request_6d works cleanly
    sup_c = subsample_support(np.arange(len(ds_c.q_rad)), 256, seed=500)
    ds_cd = RealRobotDatasetV6(
        name="IPA_C_to_D", display_name="IPA C->D",
        robot_public=ds_c.robot_public, robot=ds_c.robot,
        q_rad=np.concatenate([ds_c.q_rad[sup_c], ds_d.q_rad], axis=0),
        nominal_tcp_m=np.concatenate([ds_c.nominal_tcp_m[sup_c], ds_d.nominal_tcp_m], axis=0),
        obs_pos_m=np.concatenate([ds_c.obs_pos_m[sup_c], ds_d.obs_pos_m], axis=0),
        obs_rot_mats=np.concatenate([ds_c.obs_rot_mats[sup_c], ds_d.obs_rot_mats], axis=0),
        payload_kg=None, payload_com_m=None,
        batch_id=np.array(["C"] * len(sup_c) + ["D"] * len(ds_d.q_rad)),
        groups=np.arange(len(sup_c) + len(ds_d.q_rad)),
        fk_residual_mm=ds_c.fk_residual_mm, denom_nm=ds_c.denom_nm,
        iso_repeatability_mm=ds_c.iso_repeatability_mm,
        literature_stiffness_range_nm_rad=ds_c.literature_stiffness_range_nm_rad,
        source_kind="open_source",
    )
    sup_i = np.arange(len(sup_c))
    qry_i = np.arange(len(sup_c), len(sup_c) + len(ds_d.q_rad))
    cross_cd = {}
    for mname, pfn in predictors_6d.items():
        req, y6 = build_real_request_6d(ds_cd, sup_i, qry_i, include_chain=True)
        pred = pfn(req)
        cross_cd[mname] = score_real_6d(pred, ds_cd, qry_i, y6)

    return {
        "display_name": ds_c.display_name,
        "source_kind": "open_source",
        "n_rows_series_c": int(len(ds_c.q_rad)),
        "n_groups_series_c": int(len(np.unique(ds_c.groups))),
        "fk_residual_mm": float(ds_c.fk_residual_mm),
        "raw_pos_rmse_mm": float(np.sqrt(np.mean(np.sum(ds_c.raw_err_mm ** 2, axis=1)))),
        "raw_rot_rmse_deg": float(np.sqrt(np.mean(ds_c.raw_rot_err_deg ** 2))),
        "main_bmax_6d": main_bmax,
        "model_h_v6_3seed_bmax_6d": h3_sum,
        "native_6d_bmax": _avg_dicts(nat_scores),
        "budget_curve_6d": bcurve,
        "cross_task_C_to_D_iso": cross_cd,
    }


def run_p2_global_G_transfer(kr_sw1: RealRobotDatasetV6, kr_sw2: RealRobotDatasetV6, r3100: RealRobotDatasetV6, adapters_3d: dict) -> dict:
    """P2-2: Explicit stage-by-stage (Raw -> G-only -> G+E -> G+E+R) cross-region & cross-session transfer."""
    out = {}

    def _eval_transfer(ds_src: RealRobotDatasetV6, ds_tgt: RealRobotDatasetV6, has_load: bool) -> dict:
        sup_idx = subsample_support(np.arange(len(ds_src.q_rad)), 256, seed=700)
        ds_comb = RealRobotDatasetV6(
            name="comb", display_name="comb",
            robot_public=ds_src.robot_public, robot=ds_src.robot,
            q_rad=np.concatenate([ds_src.q_rad[sup_idx], ds_tgt.q_rad], axis=0),
            nominal_tcp_m=np.concatenate([ds_src.nominal_tcp_m[sup_idx], ds_tgt.nominal_tcp_m], axis=0),
            obs_pos_m=np.concatenate([ds_src.obs_pos_m[sup_idx], ds_tgt.obs_pos_m], axis=0),
            payload_kg=np.concatenate([ds_src.payload_kg[sup_idx], ds_tgt.payload_kg], axis=0) if has_load else None,
            payload_com_m=np.concatenate([ds_src.payload_com_m[sup_idx], ds_tgt.payload_com_m], axis=0) if has_load else None,
            batch_id=np.array(["src"] * len(sup_idx) + ["tgt"] * len(ds_tgt.q_rad)),
            groups=np.arange(len(sup_idx) + len(ds_tgt.q_rad)),
            fk_residual_mm=ds_src.fk_residual_mm, denom_nm=ds_src.denom_nm,
            iso_repeatability_mm=ds_src.iso_repeatability_mm,
            literature_stiffness_range_nm_rad=ds_src.literature_stiffness_range_nm_rad,
        )
        req, y_qry = build_real_request(
            ds_comb, np.arange(len(sup_idx)), np.arange(len(sup_idx), len(sup_idx) + len(ds_tgt.q_rad)),
            include_load=has_load, include_chain=True,
        )
        res = {}
        for mname in ("Model_H_v6_seed_17", "Phys_v6", "Phys-LS_v6", "Phys+MLP_v6", "DeepMLP_v6"):
            pred = adapters_3d[mname](req, denom_nm=ds_src.denom_nm)
            sc = score_real_3d(pred, y_qry)
            res[mname] = {
                "stage_rmse_mm": sc["stage_rmse_mm"],
                "comp_rms_mm": sc["comp_rms_mm"],
                "G_only_reduction_pct": float(100.0 * (1.0 - sc["stage_rmse_mm"]["after_G"] / sc["stage_rmse_mm"]["raw"])),
                "GE_reduction_pct": float(100.0 * (1.0 - sc["stage_rmse_mm"]["after_GE"] / sc["stage_rmse_mm"]["raw"])),
                "GER_reduction_pct": float(100.0 * (1.0 - sc["stage_rmse_mm"]["after_GER"] / sc["stage_rmse_mm"]["raw"])),
            }
        return res

    out["KR300_SW1_to_SW2"] = _eval_transfer(kr_sw1, kr_sw2, has_load=True)
    out["KR300_SW2_to_SW1"] = _eval_transfer(kr_sw2, kr_sw1, has_load=True)

    # R3100 cross-session batch1 -> batch2/3/4 stage-by-stage
    b1_idx = np.where(r3100.batch_id == "batch1")[0]
    other_idx = np.where(r3100.batch_id != "batch1")[0]
    req_r31, y_r31 = build_real_request(r3100, b1_idx, other_idx, include_load=False, include_chain=True)
    r31_res = {}
    for mname in ("Model_H_v6_seed_17", "Phys_v6", "Phys-LS_v6", "DeepMLP_v6"):
        pred = adapters_3d[mname](req_r31, denom_nm=r3100.denom_nm)
        sc = score_real_3d(pred, y_r31)
        r31_res[mname] = {
            "stage_rmse_mm": sc["stage_rmse_mm"],
            "comp_rms_mm": sc["comp_rms_mm"],
            "G_only_reduction_pct": float(100.0 * (1.0 - sc["stage_rmse_mm"]["after_G"] / sc["stage_rmse_mm"]["raw"])),
            "GE_reduction_pct": float(100.0 * (1.0 - sc["stage_rmse_mm"]["after_GE"] / sc["stage_rmse_mm"]["raw"])),
            "GER_reduction_pct": float(100.0 * (1.0 - sc["stage_rmse_mm"]["after_GER"] / sc["stage_rmse_mm"]["raw"])),
        }
    out["R3100_b1_to_b234"] = r31_res
    return out


def run_real_repeatability_R_audit(
    ipa_c: RealRobotDatasetV6,
    ipa_d: RealRobotDatasetV6,
    ipa_b: RealRobotDatasetV6,
    r3100: RealRobotDatasetV6,
    predictors_6d: dict,
    adapters_3d: dict,
) -> dict:
    """P2-3 + P3: Direct real-world same-pose repeatability (R & Module 5) verification."""
    out = {}

    def _extract_repeat_clusters(ds: RealRobotDatasetV6, tol_rad: float = 1e-3, min_size: int = 2):
        tree = cKDTree(ds.q_rad)
        pairs = list(tree.query_pairs(tol_rad))
        adj = {i: [] for i in range(len(ds.q_rad))}
        for i, j in pairs:
            adj[i].append(j); adj[j].append(i)
        vis, comps = set(), []
        for i in range(len(ds.q_rad)):
            if i not in vis and adj[i]:
                st = [i]; comp = []
                while st:
                    u = st.pop()
                    if u in vis: continue
                    vis.add(u); comp.append(u)
                    st.extend(adj[u])
                if len(comp) >= min_size:
                    comps.append(comp)
        return comps

    # 1) IPA Series_D (ISO 9283 cubes, clusters >= 3) & Series_B (293 repeat pairs) conditioned on Series_C
    for tag, ds_rep, min_sz in [
        ("IPA_UR10_Series_D_ISO", ipa_d, 3),
        ("IPA_UR10_Series_B_Repeats", ipa_b, 2),
    ]:
        comps = _extract_repeat_clusters(ds_rep, tol_rad=1e-3, min_size=min_sz)
        rep_idx = np.array([c[0] for c in comps], dtype=int)
        # Empirical unbiased 3D arrival std per repeat pose: sqrt(sum(var_xyz, ddof=1))
        emp_std_mm = np.array([
            float(np.sqrt(np.sum(np.var(ds_rep.obs_pos_m[c] * 1000.0, axis=0, ddof=1))))
            for c in comps
        ], dtype=np.float64)
        emp_rot_std_deg = []
        for c in comps:
            R0 = ds_rep.obs_rot_mats[c[0]]
            dvecs = Rotation.from_matrix(np.einsum("ij,njk->nik", R0.T, ds_rep.obs_rot_mats[c])).as_rotvec()
            emp_rot_std_deg.append(float(np.degrees(np.sqrt(np.sum(np.var(dvecs, axis=0, ddof=1))))))
        emp_rot_std_deg = np.asarray(emp_rot_std_deg, dtype=np.float64)
        reach_m = np.linalg.norm(ds_rep.nominal_tcp_m[rep_idx, :3, 3], axis=-1)

        # Condition on 256 Series_C poses, predict local arrival std at rep_idx
        sup_c = subsample_support(np.arange(len(ipa_c.q_rad)), 256, seed=800)
        ds_comb = RealRobotDatasetV6(
            name="rep_comb", display_name="rep_comb",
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
            "n_repeat_poses": int(len(comps)),
            "cluster_size_median": float(np.median([len(c) for c in comps])),
            "empirical_3d_std_mm": {
                "min": float(emp_std_mm.min()), "median": float(np.median(emp_std_mm)),
                "mean": float(emp_std_mm.mean()), "max": float(emp_std_mm.max()),
            },
            "empirical_rot_std_deg": {
                "median": float(np.median(emp_rot_std_deg)), "mean": float(emp_rot_std_deg.mean()),
            },
            "reach_m_range": [float(reach_m.min()), float(reach_m.max())],
            "empirical_std_vs_reach_spearman": float(spearmanr(reach_m, emp_std_mm).statistic),
            "models": {},
        }
        for mname in ("Model_H_v6_seed_17", "H_v6_ab5_no_het_rep", "Phys_v6"):
            pfn = predictors_6d[mname]
            pred = pfn(req)
            rep_cov6 = getattr(pfn, "last_rep_cov", None)
            if rep_cov6 is None:
                rep_cov6 = pred.r_marginal_cov
            rep_cov6_q = rep_cov6[pred.config_indices]
            rep_cov3_q = project_cov_to_pos_mm2(rep_cov6_q, ds_rep.nominal_tcp_m[rep_idx, :3, 3])
            pred_std_mm = np.sqrt(np.maximum(np.trace(rep_cov3_q, axis1=1, axis2=2), 1e-12))
            pred_rot_deg = np.degrees(np.sqrt(np.maximum(np.trace(rep_cov6_q[:, 3:, 3:], axis1=1, axis2=2), 1e-14)))
            p_r = float(pearsonr(pred_std_mm, emp_std_mm).statistic) if np.std(pred_std_mm) > 1e-10 else 0.0
            s_r = float(spearmanr(pred_std_mm, emp_std_mm).statistic) if np.std(pred_std_mm) > 1e-10 else 0.0
            r_reach = float(spearmanr(reach_m, pred_std_mm).statistic) if np.std(pred_std_mm) > 1e-10 else 0.0
            entry["models"][mname] = {
                "pred_rep_std_mm_median": float(np.median(pred_std_mm)),
                "pred_rep_std_mm_range": [float(pred_std_mm.min()), float(pred_std_mm.max())],
                "pred_rot_std_deg_median": float(np.median(pred_rot_deg)),
                "pearson_vs_empirical": p_r,
                "spearman_vs_empirical": s_r,
                "spearman_vs_reach": r_reach,
            }
        out[tag] = entry

    # 2) KUKA KR210 R3100 exact/near-exact repeat pairs (28 pairs)
    comps_r31 = _extract_repeat_clusters(r3100, tol_rad=1e-3, min_size=2)
    rep_i31 = np.array([c[0] for c in comps_r31], dtype=int)
    emp31 = np.array([float(np.sqrt(np.sum(np.var(r3100.obs_pos_m[c] * 1000.0, axis=0, ddof=1)))) for c in comps_r31])
    non_rep = np.array([i for i in range(len(r3100.q_rad)) if i not in set(sum(comps_r31, []))], dtype=int)
    req31, _ = build_real_request(r3100, non_rep, rep_i31, include_load=False, include_chain=True)
    r31_entry = {
        "n_repeat_poses": int(len(comps_r31)),
        "empirical_3d_std_mm": {
            "min": float(emp31.min()), "median": float(np.median(emp31)),
            "mean": float(emp31.mean()), "max": float(emp31.max()),
        },
        "models": {},
    }
    for mname in ("Model_H_v6_seed_17", "H_v6_ab5_no_het_rep", "Phys_v6"):
        pred31 = adapters_3d[mname](req31, denom_nm=r3100.denom_nm)
        pred_s = np.sqrt(np.maximum(np.trace(pred31.rep_cov_mm2, axis1=1, axis2=2), 1e-12))
        p_r = float(pearsonr(pred_s, emp31).statistic) if np.std(pred_s) > 1e-10 else 0.0
        s_r = float(spearmanr(pred_s, emp31).statistic) if np.std(pred_s) > 1e-10 else 0.0
        r31_entry["models"][mname] = {
            "pred_rep_std_mm_median": float(np.median(pred_s)),
            "pred_rep_std_mm_range": [float(pred_s.min()), float(pred_s.max())],
            "pearson_vs_empirical": p_r,
            "spearman_vs_empirical": s_r,
        }
    out["KUKA_R3100_Repeats"] = r31_entry
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v8-root", type=Path, required=True)
    ap.add_argument("--exp-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    ext_open_root = args.v8_root / "real/registered/external_open"
    anchor = args.exp_root / "artifacts/ger_v6_prior_anchor.json"

    print("Loading frozen 8-epoch checkpoints (ZERO real-robot fine-tuning)...", flush=True)
    m_s17 = PhyJDGPv6.load_checkpoint(args.exp_root / "phyj_v6_formal/seed_17/phyj_v6_best.pt", device="cpu")
    m_s29 = PhyJDGPv6.load_checkpoint(args.exp_root / "phyj_v6_formal/seed_29/phyj_v6_best.pt", device="cpu")
    m_s43 = PhyJDGPv6.load_checkpoint(args.exp_root / "phyj_v6_formal/seed_43/phyj_v6_best.pt", device="cpu")
    m_ab1 = PhyJDGPv6.load_checkpoint(args.exp_root / "ablations/H_v6_ab1_no_hyperprior/phyj_v6_best.pt", device="cpu")
    m_ab5 = PhyJDGPv6.load_checkpoint(args.exp_root / "ablations/H_v6_ab5_no_het_rep/phyj_v6_best.pt", device="cpu")
    m_deep = DeepMLPBaselineV6.load_checkpoint(args.exp_root / "artifacts/deep_mlp_20ep/deep_mlp_v6_best.pt", device="cpu")
    m_pmlp = PhysMLPBaselineV6.load_checkpoint(args.exp_root / "artifacts/phys_mlp_20ep/phys_mlp_v6_best.pt", device="cpu")

    adapters_3d = {
        "Phys-LS_v6": RealPhysLSAdapterV6(anchor),
        "Phys_v6": RealPhysGPAdapterV6(anchor),
        "DeepMLP_v6": RealDeepMLPAdapterV6(m_deep),
        "Phys+MLP_v6": RealPhysMLPAdapterV6(m_pmlp, anchor),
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

    print("Loading 4 new open-source real robots + KR300/R3100...", flush=True)
    ds_ipa_c = load_ipa_ur10_6d(ext_open_root, "Series_C")
    ds_ipa_d = load_ipa_ur10_6d(ext_open_root, "Series_D")
    ds_ipa_b = load_ipa_ur10_6d(ext_open_root, "Series_B")
    ds_thu_u5 = load_tsinghua_ur5(ext_open_root)
    ds_alv_u10 = load_alvin_ur10(ext_open_root)
    ds_abb = load_abb_irb120(ext_open_root)
    ds_kr1 = load_kr300_real(args.v8_root / "real", 1)
    ds_kr2 = load_kr300_real(args.v8_root / "real", 2)
    ds_r31 = load_internal_real(args.v8_root, "R3100")

    for d in (ds_ipa_c, ds_ipa_d, ds_ipa_b, ds_thu_u5, ds_alv_u10, ds_abb):
        r_p = float(np.sqrt(np.mean(np.sum(d.raw_err_mm ** 2, axis=1))))
        r_r = f", rot_rms={np.sqrt(np.mean(d.raw_rot_err_deg**2)):.4f} deg" if d.raw_rot_err_deg is not None else ""
        print(f"  {d.name:22s}: n={len(d.q_rad):4d}, grps={len(np.unique(d.groups)):4d}, fk_res={d.fk_residual_mm:.4f} mm, raw_pos={r_p:.4f} mm{r_r}", flush=True)

    summary = {
        "version": "ger_v6_real_robots_extended_v1",
        "open_source_6d_ipa_ur10": {},
        "open_source_3d_robots": {},
        "P2_global_G_transfer": {},
        "P2_P3_real_repeatability_R": {},
    }

    print("\n=== [1/4] Fraunhofer IPA UR10 6-DoF (Position + Orientation) ===", flush=True)
    summary["open_source_6d_ipa_ur10"] = run_ipa_6d_benchmark(ds_ipa_c, ds_ipa_d, predictors_6d, h3_6d)
    h6 = summary["open_source_6d_ipa_ur10"]["model_h_v6_3seed_bmax_6d"]
    print(
        f"  IPA UR10 6D H_v6 (3s): pos={h6['pos_rmse_mm']['mean']:.4f}±{h6['pos_rmse_mm']['std']:.4f} mm "
        f"(-{h6['pos_reduction_pct']['mean']:.1f}%), rot={h6['rot_rmse_deg']['mean']:.4f}±{h6['rot_rmse_deg']['std']:.4f} deg "
        f"(-{h6['rot_reduction_pct']['mean']:.1f}%), NLL6D={h6['nll_6d']['mean']:.3f}, cov95={h6['cov95_6d']['mean']:.3f}",
        flush=True,
    )

    print("\n=== [2/4] Open-Source 3D Robots (Tsinghua UR5, Alvin UR10, ABB IRB 120) ===", flush=True)
    for ds_item in (ds_thu_u5, ds_alv_u10, ds_abb):
        res_item = run_open_3d_robot(ds_item, adapters_3d, h3_3d)
        summary["open_source_3d_robots"][ds_item.name] = res_item
        hs = res_item["model_h_v6_3seed_bmax"]
        print(
            f"  {ds_item.name:18s}: raw={res_item['raw_rmse_mm']:.3f} -> H_v6={hs['rmse_3d_mm']['mean']:.4f}±{hs['rmse_3d_mm']['std']:.4f} mm "
            f"(-{hs['reduction_pct']['mean']:.1f}%), NLL3D={hs['nll_3d']['mean']:.3f}, K_J23={res_item['identified_stiffness_j2_j3_median_nm_rad']:.2e}",
            flush=True,
        )

    print("\n=== [3/4] P2-2 Global Geometric (G) Transfer Dissection (KR300 & R3100) ===", flush=True)
    summary["P2_global_G_transfer"] = run_p2_global_G_transfer(ds_kr1, ds_kr2, ds_r31, adapters_3d)
    for tk, tv in summary["P2_global_G_transfer"].items():
        hv = tv["Model_H_v6_seed_17"]
        st = hv["stage_rmse_mm"]
        print(
            f"  {tk:18s} H_v6: Raw={st['raw']:.3f} -> G={st['after_G']:.3f} (-{hv['G_only_reduction_pct']:.1f}%) "
            f"-> GE={st['after_GE']:.3f} (-{hv['GE_reduction_pct']:.1f}%) -> GER={st['after_GER']:.3f} (-{hv['GER_reduction_pct']:.1f}%)",
            flush=True,
        )

    print("\n=== [4/4] P2-3 + P3 Real-World Repeatability (R & Module 5) Direct Verification ===", flush=True)
    summary["P2_P3_real_repeatability_R"] = run_real_repeatability_R_audit(ds_ipa_c, ds_ipa_d, ds_ipa_b, ds_r31, predictors_6d, adapters_3d)
    for rk, rv in summary["P2_P3_real_repeatability_R"].items():
        hm = rv["models"]["Model_H_v6_seed_17"]
        ab5m = rv["models"]["H_v6_ab5_no_het_rep"]
        print(
            f"  {rk:26s} (n={rv['n_repeat_poses']:3d}): emp_med={rv['empirical_3d_std_mm']['median']:.4f} mm | "
            f"H_v6 pred={hm['pred_rep_std_mm_median']:.4f} (r={hm['pearson_vs_empirical']:+.3f}, rho={hm['spearman_vs_empirical']:+.3f}) | "
            f"ab5 pred={ab5m['pred_rep_std_mm_median']:.4f} (r={ab5m['pearson_vs_empirical']:+.3f})",
            flush=True,
        )

    summary["elapsed_seconds"] = float(time.perf_counter() - t0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL EXTENDED REAL-ROBOT EXPERIMENTS DONE in {summary['elapsed_seconds']/60.0:.2f} min -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
