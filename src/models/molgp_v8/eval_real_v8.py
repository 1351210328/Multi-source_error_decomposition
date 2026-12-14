"""Objective 9-Robot (12-Series) Zero-Shot Sim-to-Real Evaluation Suite for MO-LGP (v8).

Evaluates frozen simulation-trained MO-LGP (v8) checkpoints (0 real-robot gradient steps) alongside
zero-training analytical physical rulers (`PhysLS_v8`, `PhysGP_v8`) and single-factor ablations across
ALL 9 real robots (12 series, including 4,900 Leica T-MAC 6-DoF poses) organized around 4 strict pillars:

  - Pillar R1 (Compensation & True Chi-Square Calibration):
      5-fold grouped CV across all 3 IPA UR10 6-DoF series (Pos mm, Rot deg, 3D/6D NLL, true chi2_3/chi2_6 cov95,
      native 6D) + all 9 3D series (budgets 16..256, 3D NLL, true chi2_3 cov95, native 3D, UNIMORE 100pt LHS).
  - Pillar R2 (Multi-Load Elastic Isolation & Transparent Prior-vs-Posterior Stiffness Audit):
      1,960 exact same-pose paired dE_real across KR300 (SW1/SW2) & UNIMORE KR210 (RCIM 2026),
      3 unseen heavy-load extrapolations (120 kg & 105 kg), G load invariance, and an explicit
      `Prior K` vs `Posterior K` comparison across all 12 series (zero false claims on zero-load robots).
  - Pillar R3 (Buffered Spatial Extrapolation):
      Cross-subworkspace transfer (KR300 SW1 <-> SW2) + 20-deg J1-buffered horizontal half-workspace
      extrapolation across all 12 series in both 3D Position (mm) and 3D Orientation (deg).
  - Pillar R4 (All-12-Series Progressive Whitening & Direct Repeatability Field Sigma_rep):
      Unfiltered 12-series progressive residual whitening (RMSE, gravity-torque correlation, kNN-5 spatial
      autocorrelation) + 4 real repeatability datasets evaluating both magnitude ratio and spatial correlation.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from dataclasses import dataclass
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

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ger_v6.data_v6 import UnifiedRequestV6  # noqa: E402
from src.ger_v6.real_robots_v6 import (  # noqa: E402
    RealRobotDatasetV6,
    build_real_request,
    build_real_request_6d,
    compute_self_gravity_torque_norm,
    load_alvin_ur10,
    load_internal_real,
    load_ipa_ur10_6d,
    load_kr300_real,
    load_romano_kuka_multiload,
    load_tsinghua_ur5,
)
from src.ger_v8.metrics_v8 import PredictionV8  # noqa: E402
from src.models.ger_phyj.basis import GEOMETRY_DIM  # noqa: E402
from src.models.ger_phyj_v6.real_adapter_v6 import (  # noqa: E402
    RealPhysGPAdapterV6,
    RealPhysLSAdapterV6,
    RealPrediction3D,
    _z_to_stiffness,
    project_chart_to_pos_mm,
    project_cov_to_pos_mm2,
    score_real_3d,
)
from src.models.ger_v0.public import chart_exp  # noqa: E402
from src.models.molgp_v8.eval_sim_v8 import AnalyticalRulerAdapterV8  # noqa: E402
from src.models.molgp_v8.model_v8 import MOLGPPredictorV8, MOLGPv8  # noqa: E402

CHI2_3D_95 = float(chi2.ppf(0.95, df=3))
CHI2_6D_95 = float(chi2.ppf(0.95, df=6))


@dataclass
class RealPrediction3DV8(RealPrediction3D):
    prior_stiffness_nm_rad: np.ndarray | None = None


class RealMOLGP3DAdapterV8:
    """Zero-retraining 3D metrology adapter for frozen MOLGPv8 exposing both Prior & Posterior stiffness."""

    def __init__(self, model: MOLGPv8, *, g_only: bool = False, no_gp: bool = False):
        self.model = model
        self.model.eval()
        self.g_only = bool(g_only)
        self.no_gp = bool(no_gp)
        # Fixed-tool zero-load real metrology campaigns have constant SMR/T-MAC mass (absorbed in z[48:54]),
        # not pose-to-pose random payload switching.
        self.predictor = MOLGPPredictorV8(
            model,
            include_latent_load_noise=False,
            g_only=self.g_only,
        )

    @torch.inference_mode()
    def __call__(self, req: UnifiedRequestV6, denom_nm: float = 1.0) -> RealPrediction3DV8:
        pred8 = self.predictor(req)
        p00_qry = np.stack([r.tcp[:3, 3] for r in req.query])

        g_pos = project_chart_to_pos_mm(pred8.g_hat, p00_qry)
        e_pos = np.zeros_like(g_pos) if self.g_only else project_chart_to_pos_mm(pred8.e_hat, p00_qry)
        if self.no_gp:
            r_pos = np.zeros_like(g_pos)
        else:
            r_pos = project_chart_to_pos_mm(pred8.r_mean[pred8.config_indices], p00_qry)

        cov6_cond = pred8.pred_cov if pred8.pred_cov.shape[0] == len(p00_qry) else pred8.pred_cov[pred8.config_indices]
        rep6_cond = pred8.rep_cov[pred8.config_indices]
        pos_cov = project_cov_to_pos_mm2(cov6_cond, p00_qry)
        rep_pos_cov = project_cov_to_pos_mm2(rep6_cond, p00_qry)

        z_post = self.predictor.last_post_z_map
        z_prior = self.predictor.last_prior_mu_z
        post_k = _z_to_stiffness(z_post, denom_nm) if z_post is not None else None
        prior_k = _z_to_stiffness(z_prior, denom_nm) if z_prior is not None else None

        return RealPrediction3DV8(
            y_pos_mm=g_pos + e_pos + r_pos,
            g_pos_mm=g_pos,
            e_pos_mm=e_pos,
            r_pos_mm=r_pos,
            pos_cov_mm2=pos_cov,
            rep_cov_mm2=rep_pos_cov,
            z_map=z_post,
            stiffness_nm_rad=post_k,
            prior_stiffness_nm_rad=prior_k,
        )


def group_kfold_v8(groups: np.ndarray, k: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    rng.shuffle(ug)
    folds = np.array_split(ug, k)
    out = []
    for f in folds:
        q_mask = np.isin(groups, f)
        out.append((np.where(~q_mask)[0], np.where(q_mask)[0]))
    return out


def subsample_balanced_v8(
    indices: np.ndarray,
    budget: int,
    seed: int = 0,
    strata: np.ndarray | None = None,
) -> np.ndarray:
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


def avg_dicts_v8(items: list[dict]) -> dict:
    out = {}
    for k, v in items[0].items():
        if isinstance(v, dict):
            out[k] = avg_dicts_v8([it[k] for it in items])
        elif isinstance(v, (int, float)):
            out[k] = float(np.mean([it[k] for it in items]))
        elif isinstance(v, list):
            out[k] = np.mean([it[k] for it in items], axis=0).tolist()
    return out


def knn_autocorr_v8(q_rad: np.ndarray, res: np.ndarray, k: int = 5) -> float:
    if len(q_rad) <= k + 2:
        return 0.0
    tree = cKDTree(q_rad)
    _, idxs = tree.query(q_rad, k=k + 1)
    nbr_mean = res[idxs[:, 1:]].mean(axis=1)
    a, b = res.reshape(-1), nbr_mean.reshape(-1)
    if np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return 0.0
    return float(pearsonr(a, b).statistic)


def score_real_6d_v8(
    pred: PredictionV8,
    ds: RealRobotDatasetV6,
    qry_idx: np.ndarray,
    y_qry_6d: np.ndarray,
) -> tuple[dict, dict]:
    """Native PredictionV8 6D scorer computing exact 3D/6D Mahalanobis cov95, NLL, and stage residuals."""
    nom_qry = ds.nominal_tcp_m[qry_idx]
    p_true = ds.obs_pos_m[qry_idx]
    R_true = ds.obs_rot_mats[qry_idx]
    n = len(qry_idx)

    raw_pos_vec = 1000.0 * (p_true - nom_qry[:, :3, 3])
    raw_dR = np.einsum("nji,njk->nik", nom_qry[:, :3, :3], R_true)
    raw_rot_vec_deg = np.degrees(Rotation.from_matrix(raw_dR).as_rotvec())
    raw_pos_mm = np.linalg.norm(raw_pos_vec, axis=-1)
    raw_rot_deg = np.linalg.norm(raw_rot_vec_deg, axis=-1)

    def _stage_vecs(xi_hat: np.ndarray):
        T_p = chart_exp(xi_hat) @ nom_qry
        p_vec = 1000.0 * (p_true - T_p[:, :3, 3])
        r_vec = np.degrees(Rotation.from_matrix(np.einsum("nji,njk->nik", T_p[:, :3, :3], R_true)).as_rotvec())
        return p_vec, r_vec, np.linalg.norm(p_vec, axis=-1), np.linalg.norm(r_vec, axis=-1)

    pv_g, rv_g, pm_g, rd_g = _stage_vecs(pred.g_hat)
    pv_ge, rv_ge, pm_ge, rd_ge = _stage_vecs(pred.g_hat + pred.e_hat)
    pv_ger, rv_ger, pm_ger, rd_ger = _stage_vecs(pred.y_hat)

    err6 = pred.y_hat - y_qry_6d
    cov6 = pred.pred_cov if pred.pred_cov.shape[0] == n else pred.pred_cov[pred.config_indices]

    d2_6 = np.empty(n, dtype=np.float64)
    ld_6 = np.empty(n, dtype=np.float64)
    for i in range(n):
        c = 0.5 * (cov6[i] + cov6[i].T)
        vals, vecs = np.linalg.eigh(c)
        vals = np.maximum(vals, 1e-11)
        proj = vecs.T @ err6[i]
        d2_6[i] = float(np.sum((proj ** 2) / vals))
        ld_6[i] = float(np.sum(np.log(vals)))
    nll_6d = float(0.5 * np.mean(ld_6 + d2_6 + 6.0 * math.log(2.0 * math.pi)))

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
        "cov95_pos3d": float(np.mean(d2_3 <= CHI2_3D_95)),
        "cov95_6d": float(np.mean(d2_6 <= CHI2_6D_95)),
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
# Pillar R1(a) + R4(a-6D): All 3 IPA UR10 6-DoF Series
# ---------------------------------------------------------------------------
def eval_ipa_6d_series_v8(
    ds: RealRobotDatasetV6,
    predictors_6d: dict[str, object],
    molgp_seeds_6d: list[MOLGPPredictorV8],
) -> dict:
    folds = group_kfold_v8(ds.groups, k=5, seed=42)
    b_max = min(256, min(len(tr) for tr, _ in folds))
    _, tau_norm = compute_self_gravity_torque_norm(ds)

    main_bmax = {}
    for mname, pfn in predictors_6d.items():
        fscores = []
        for fi, (tr, te) in enumerate(folds):
            sup = subsample_balanced_v8(tr, b_max, seed=300 + fi)
            req, y6 = build_real_request_6d(ds, sup, te, include_chain=True)
            sc, _ = score_real_6d_v8(pfn(req), ds, te, y6)
            fscores.append(sc)
        main_bmax[mname] = avg_dicts_v8(fscores)

    s_metrics = []
    pos_stages = [[], [], [], []]
    rot_stages = [[], [], [], []]
    rot_mags = [[], [], [], []]
    q_list, tau_list, prior_k_list, post_k_list = [], [], [], []

    for si, pfn in enumerate(molgp_seeds_6d):
        fscores = []
        for fi, (tr, te) in enumerate(folds):
            sup = subsample_balanced_v8(tr, b_max, seed=300 + fi)
            req, y6 = build_real_request_6d(ds, sup, te, include_chain=True)
            pred = pfn(req)
            sc, vecs = score_real_6d_v8(pred, ds, te, y6)
            fscores.append(sc)
            if si == 0:
                for k_i in range(4):
                    pos_stages[k_i].append(vecs["pos"][k_i])
                    rot_stages[k_i].append(vecs["rot"][k_i])
                    rot_mags[k_i].append(vecs["rot_mag"][k_i])
                q_list.append(ds.q_rad[te])
                tau_list.append(tau_norm[te])
                if pfn.last_prior_mu_z is not None:
                    prior_k_list.append(_z_to_stiffness(pfn.last_prior_mu_z, ds.denom_nm))
                if pfn.last_post_z_map is not None:
                    post_k_list.append(_z_to_stiffness(pfn.last_post_z_map, ds.denom_nm))
        s_metrics.append(avg_dicts_v8(fscores))

    seed_sum = {}
    for k in (
        "pos_rmse_mm", "pos_reduction_pct", "rot_rmse_deg", "rot_reduction_pct",
        "nll_6d", "nll_3d", "cov95_pos3d", "cov95_6d",
    ):
        vals = np.array([m[k] for m in s_metrics], dtype=float)
        seed_sum[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=0))}

    nat_scores = []
    for fi, (tr, te) in enumerate(folds):
        sup = subsample_balanced_v8(tr, b_max, seed=300 + fi)
        req, y6 = build_real_request_6d(ds, sup, te, include_chain=False)
        sc, _ = score_real_6d_v8(molgp_seeds_6d[0](req), ds, te, y6)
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
        "pos_spatial_autocorr_knn5": {lbls[i]: knn_autocorr_v8(q_cat, p_cats[i], k=5) for i in range(4)},
        "rot_spatial_autocorr_knn5": {lbls[i]: knn_autocorr_v8(q_cat, r_cats[i], k=5) for i in range(4)},
    }

    prior_med = np.median(np.stack(prior_k_list, axis=0), axis=0) if prior_k_list else None
    post_med = np.median(np.stack(post_k_list, axis=0), axis=0) if post_k_list else None

    return {
        "display_name": ds.display_name,
        "n_rows": int(len(ds.q_rad)),
        "n_groups": int(len(np.unique(ds.groups))),
        "b_max": int(b_max),
        "fk_residual_mm": float(ds.fk_residual_mm),
        "raw_pos_rmse_mm": float(np.sqrt(np.mean(np.sum(ds.raw_err_mm ** 2, axis=1)))),
        "raw_rot_rmse_deg": float(np.sqrt(np.mean(ds.raw_rot_err_deg ** 2))),
        "main_bmax_6d": main_bmax,
        "molgp_v8_multiseed_bmax_6d": seed_sum,
        "native_6d_bmax": avg_dicts_v8(nat_scores),
        "stiffness_audit": _format_stiffness_audit(ds, prior_med, post_med),
        "whitening_6d": whitening_6d,
    }


def _format_stiffness_audit(
    ds: RealRobotDatasetV6,
    prior_all6: np.ndarray | None,
    post_all6: np.ndarray | None,
) -> dict:
    if prior_all6 is None or post_all6 is None:
        return {"has_load_variation": bool(ds.payload_kg is not None)}
    pr_j23 = float(np.median(prior_all6[1:3]))
    po_j23 = float(np.median(post_all6[1:3]))
    lo, hi = ds.literature_stiffness_range_nm_rad
    return {
        "has_load_variation": bool(ds.payload_kg is not None),
        "literature_range_nm_rad": [float(lo), float(hi)],
        "prior_j2_j3_median_nm_rad": pr_j23,
        "posterior_j2_j3_median_nm_rad": po_j23,
        "post_over_prior_ratio_j23": float(po_j23 / max(pr_j23, 1e-9)),
        "abs_log_shift_j23": float(abs(math.log(max(po_j23, 1e-9) / max(pr_j23, 1e-9)))),
        "in_literature_range": bool(lo <= po_j23 <= hi),
        "prior_all6_nm_rad": prior_all6.tolist(),
        "posterior_all6_nm_rad": post_all6.tolist(),
    }


# ---------------------------------------------------------------------------
# Pillar R1(b) + R2(c) + R4(a-3D): All 9 3D Real-Robot Series 5-Fold CV
# ---------------------------------------------------------------------------
def eval_all_3d_series_cv_v8(
    datasets_3d: list[RealRobotDatasetV6],
    adapters_3d: dict[str, object],
    molgp_seeds_3d: list[RealMOLGP3DAdapterV8],
) -> dict:
    out = {}
    for ds in datasets_3d:
        folds = group_kfold_v8(ds.groups, k=5, seed=2026)
        max_sup = min(len(tr) for tr, _ in folds)
        budgets = [b for b in (16, 32, 64, 128, 256) if b <= max_sup]
        if max_sup not in budgets and max_sup < 256:
            budgets.append(max_sup)
        b_max = budgets[-1]
        has_load = ds.payload_kg is not None
        _, tau_norm = compute_self_gravity_torque_norm(ds)

        main_bmax = {}
        budget_curves = {m: {} for m in adapters_3d}
        for mname, ad in adapters_3d.items():
            for b in budgets:
                fscores = []
                for fi, (tr, te) in enumerate(folds):
                    sup = subsample_balanced_v8(tr, b, seed=1000 + 17 * b + fi, strata=ds.payload_kg if has_load else None)
                    req, yq = build_real_request(ds, sup, te, include_load=has_load, include_chain=True)
                    fscores.append(score_real_3d(ad(req, denom_nm=ds.denom_nm), yq))
                agg = avg_dicts_v8(fscores)
                budget_curves[mname][str(b)] = {
                    "rmse_3d_mm": agg["rmse_3d_mm"],
                    "nll_3d": agg["nll_3d"],
                    "cov95": agg["cov95"],
                }
                if b == b_max:
                    main_bmax[mname] = agg

        s_metrics = []
        q_all, tau_all = [], []
        r_stages = [[], [], [], []]
        prior_k_list, post_k_list = [], []
        for si, ad in enumerate(molgp_seeds_3d):
            fs = []
            for fi, (tr, te) in enumerate(folds):
                sup = subsample_balanced_v8(tr, b_max, seed=1000 + 17 * b_max + fi, strata=ds.payload_kg if has_load else None)
                req, yq = build_real_request(ds, sup, te, include_load=has_load, include_chain=True)
                pr = ad(req, denom_nm=ds.denom_nm)
                fs.append(score_real_3d(pr, yq))
                if si == 0:
                    q_all.append(ds.q_rad[te])
                    tau_all.append(tau_norm[te])
                    r_stages[0].append(yq)
                    r_stages[1].append(yq - pr.g_pos_mm)
                    r_stages[2].append(yq - pr.g_pos_mm - pr.e_pos_mm)
                    r_stages[3].append(yq - pr.y_pos_mm)
                    if pr.prior_stiffness_nm_rad is not None:
                        prior_k_list.append(pr.prior_stiffness_nm_rad)
                    if pr.stiffness_nm_rad is not None:
                        post_k_list.append(pr.stiffness_nm_rad)
            s_metrics.append(avg_dicts_v8(fs))

        seed_sum = {}
        for k in ("rmse_3d_mm", "mae_3d_mm", "p95_3d_mm", "reduction_pct", "nll_3d", "cov95"):
            vals = np.array([m[k] for m in s_metrics], dtype=float)
            seed_sum[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=0))}

        # Chainless 3D position-only ('native_3d')
        nat_fs = []
        for fi, (tr, te) in enumerate(folds):
            sup = subsample_balanced_v8(tr, b_max, seed=1000 + 17 * b_max + fi, strata=ds.payload_kg if has_load else None)
            req, yq = build_real_request(ds, sup, te, include_load=has_load, include_chain=False)
            nat_fs.append(score_real_3d(molgp_seeds_3d[0](req, denom_nm=ds.denom_nm), yq))

        q_cat = np.concatenate(q_all, axis=0)
        t_cat = np.concatenate(tau_all, axis=0)
        rcats = [np.concatenate(x, axis=0) for x in r_stages]
        lbls = ("raw", "after_G", "after_GE", "after_GER")
        whitening_3d = {
            "rmse_mm": {lbls[i]: float(np.sqrt(np.mean(np.sum(rcats[i] ** 2, axis=1)))) for i in range(4)},
            "grav_corr_abs_z": {
                lbls[i]: float(abs(pearsonr(rcats[i][:, 2], t_cat).statistic)) if np.std(rcats[i][:, 2]) > 1e-10 else 0.0
                for i in range(4)
            },
            "spatial_autocorr_knn5": {lbls[i]: knn_autocorr_v8(q_cat, rcats[i], k=5) for i in range(4)},
        }
        prior_med = np.median(np.stack(prior_k_list, axis=0), axis=0) if prior_k_list else None
        post_med = np.median(np.stack(post_k_list, axis=0), axis=0) if post_k_list else None

        out[ds.name] = {
            "display_name": ds.display_name,
            "n_rows": int(len(ds.q_rad)),
            "n_groups": int(len(np.unique(ds.groups))),
            "fk_residual_mm": float(ds.fk_residual_mm),
            "b_max": int(b_max),
            "budgets": budgets,
            "main_bmax_3d": main_bmax,
            "molgp_v8_multiseed_bmax_3d": seed_sum,
            "native_3d_bmax": avg_dicts_v8(nat_fs),
            "budget_curves": budget_curves,
            "stiffness_audit": _format_stiffness_audit(ds, prior_med, post_med),
            "whitening_3d": whitening_3d,
        }
    return out


# ---------------------------------------------------------------------------
# Pillar R2(a, b) + R3(a): Multi-Load Real Robots (KR300 SW1/SW2 + UNIMORE KR210)
# ---------------------------------------------------------------------------
def eval_multiload_pillar_v8(
    kr_sw1: RealRobotDatasetV6,
    kr_sw2: RealRobotDatasetV6,
    rom_3l: RealRobotDatasetV6,
    rom_lhs: RealRobotDatasetV6,
    adapters_3d: dict[str, object],
) -> dict:
    res = {
        "kr300_paired_delta_E": {},
        "kr300_cross_payload": {},
        "kr300_cross_subworkspace": {},
        "unimore_kr210_paired_delta_E": {},
        "unimore_kr210_cross_payload": {},
        "unimore_kr210_100lhs": {},
    }

    # 1. KR300 exact ||dq||=0 paired delta-E (120kg - 4kg: 569 + 623 = 1,192 pairs)
    for ds in (kr_sw1, kr_sw2):
        idx_lo = np.where(np.isclose(ds.payload_kg, 4.0))[0]
        idx_hi = np.where(np.isclose(ds.payload_kg, 120.0))[0]
        tree = cKDTree(ds.q_rad[idx_hi])
        dists, nn = tree.query(ds.q_rad[idx_lo], k=1)
        matched = dists < 1e-3
        pairs = np.column_stack((idx_lo[matched], idx_hi[nn[matched]]))
        folds = group_kfold_v8(ds.groups[pairs[:, 0]], k=5, seed=101)
        true_de_all = 1000.0 * (ds.obs_pos_m[pairs[:, 1]] - ds.obs_pos_m[pairs[:, 0]])

        sw_entry = {
            "n_pairs": int(len(pairs)),
            "true_delta_E_rms_mm": float(np.sqrt(np.mean(np.sum(true_de_all ** 2, axis=-1)))),
            "true_delta_E_mean_z_mm": float(true_de_all[:, 2].mean()),
            "models": {},
        }
        for mname, fn in adapters_3d.items():
            dt_l, dp_l, dg_l = [], [], []
            for fi, (_, q_pos) in enumerate(folds):
                hp = pairs[q_pos]
                hg = set(ds.groups[hp[:, 0]].tolist())
                sup_pool = np.array([i for i in range(len(ds.q_rad)) if ds.groups[i] not in hg], dtype=int)
                sup_idx = subsample_balanced_v8(sup_pool, 256, seed=200 + fi, strata=ds.payload_kg)
                qry_idx = np.concatenate((hp[:, 0], hp[:, 1]))
                req, _ = build_real_request(ds, sup_idx, qry_idx, include_load=True, include_chain=True)
                pr = fn(req, denom_nm=ds.denom_nm)
                mp = len(hp)
                dp_l.append(pr.e_pos_mm[mp:] - pr.e_pos_mm[:mp])
                dg_l.append(pr.g_pos_mm[mp:] - pr.g_pos_mm[:mp])
                dt_l.append(1000.0 * (ds.obs_pos_m[hp[:, 1]] - ds.obs_pos_m[hp[:, 0]]))
            dt, dp, dg = np.vstack(dt_l), np.vstack(dp_l), np.vstack(dg_l)
            err = dp - dt
            sw_entry["models"][mname] = {
                "delta_E_rmse_3d_mm": float(np.sqrt(np.mean(np.sum(err ** 2, axis=-1)))),
                "delta_E_rmse_z_mm": float(np.sqrt(np.mean(err[:, 2] ** 2))),
                "delta_E_r2_3d": float(1.0 - np.sum(err ** 2) / max(np.sum((dt - dt.mean(0)) ** 2), 1e-12)),
                "delta_E_cos_sim": float(np.sum(dt * dp) / max(np.linalg.norm(dt) * np.linalg.norm(dp), 1e-12)),
                "G_load_invariance_rms_mm": float(np.sqrt(np.mean(np.sum(dg ** 2, axis=-1)))),
                "pred_delta_E_mean_z_mm": float(dp[:, 2].mean()),
            }
        res["kr300_paired_delta_E"][ds.name] = sw_entry

        # KR300 Cross-Payload Extrapolation (4 + mid -> unseen 120 kg) & Interpolation
        loads = sorted(np.unique(ds.payload_kg).tolist())
        m_lo, m_mid, m_hi = loads[0], loads[1], loads[2]
        res["kr300_cross_payload"][ds.name] = {}
        folds3 = group_kfold_v8(ds.groups, k=3, seed=303)
        for tname, sup_loads, qry_load in [
            ("extrap_to_120kg", (m_lo, m_mid), m_hi),
            (f"interp_to_{int(m_mid)}kg", (m_lo, m_hi), m_mid),
        ]:
            t_entry = {}
            for mname, fn in adapters_3d.items():
                fs = []
                for fi, (tr_g, te_g) in enumerate(folds3):
                    sup_pool = tr_g[np.isin(ds.payload_kg[tr_g], sup_loads)]
                    q_sub = te_g[np.isclose(ds.payload_kg[te_g], qry_load)]
                    sup_idx = subsample_balanced_v8(sup_pool, 256, seed=400 + fi, strata=ds.payload_kg)
                    req, yq = build_real_request(ds, sup_idx, q_sub, include_load=True, include_chain=True)
                    fs.append(score_real_3d(fn(req, denom_nm=ds.denom_nm), yq))
                t_entry[mname] = avg_dicts_v8(fs)
            res["kr300_cross_payload"][ds.name][tname] = t_entry

    # 2. KR300 Cross-Subworkspace Transfer (SW1 <-> SW2)
    for src_ds, tgt_ds, tag in ((kr_sw1, kr_sw2, "SW1_to_SW2"), (kr_sw2, kr_sw1, "SW2_to_SW1")):
        sup_idx = subsample_balanced_v8(np.arange(len(src_ds.q_rad)), 256, seed=505, strata=src_ds.payload_kg)
        qry_idx = np.arange(len(tgt_ds.q_rad))
        req_src, _ = build_real_request(src_ds, sup_idx, sup_idx[:1], include_load=True, include_chain=True)
        req_tgt, y_tgt = build_real_request(tgt_ds, qry_idx[:1], qry_idx, include_load=True, include_chain=True)
        req_cross = UnifiedRequestV6(
            support_budget=len(req_src.support),
            view="no_orientation",
            robot=src_ds.robot,
            support=req_src.support,
            observations=req_src.observations,
            query=req_tgt.query,
            query_q=req_tgt.query_q,
            indices=req_tgt.indices,
        )
        res["kr300_cross_subworkspace"][tag] = {
            mname: score_real_3d(fn(req_cross, denom_nm=src_ds.denom_nm), y_tgt)
            for mname, fn in adapters_3d.items()
        }

    # 3. UNIMORE KR210 Paired delta-E (768 pairs: 105-39kg & 79-39kg), 105kg Extrapolation & 100pt LHS
    folds5_rom = group_kfold_v8(rom_3l.groups, k=5, seed=42)
    b_rom = min(256, min(len(tr) for tr, _ in folds5_rom))
    for tag, off_hi in [("105_minus_39kg", 768), ("79_minus_39kg", 384)]:
        dE_true = rom_3l.raw_err_mm[off_hi:off_hi + 384] - rom_3l.raw_err_mm[0:384]
        p_entry = {
            "n_pairs": 384,
            "true_delta_E_rms_mm": float(np.sqrt(np.mean(np.sum(dE_true ** 2, axis=1)))),
            "true_delta_E_mean_z_mm": float(dE_true[:, 2].mean()),
            "models": {},
        }
        for mname, ad in adapters_3d.items():
            deh_l, det_l, dgh_l = [], [], []
            for fi, (tr, te) in enumerate(folds5_rom):
                sup = subsample_balanced_v8(tr, b_rom, seed=100 + fi, strata=rom_3l.payload_kg)
                te_set = set(te.tolist())
                p_idx = [k for k in range(384) if (k in te_set and (k + off_hi) in te_set)]
                qry_both = np.array(p_idx + [k + off_hi for k in p_idx], dtype=int)
                req, _ = build_real_request(rom_3l, sup, qry_both, include_load=True, include_chain=True)
                pr = ad(req, denom_nm=rom_3l.denom_nm)
                mp = len(p_idx)
                deh_l.append(pr.e_pos_mm[mp:] - pr.e_pos_mm[:mp])
                det_l.append(dE_true[p_idx])
                dgh_l.append(pr.g_pos_mm[mp:] - pr.g_pos_mm[:mp])
            deh, det, dgh = np.concatenate(deh_l), np.concatenate(det_l), np.concatenate(dgh_l)
            err = deh - det
            p_entry["models"][mname] = {
                "delta_E_rmse_3d_mm": float(np.sqrt(np.mean(np.sum(err ** 2, axis=1)))),
                "delta_E_rmse_z_mm": float(np.sqrt(np.mean(err[:, 2] ** 2))),
                "delta_E_r2_z": float(1.0 - np.sum(err[:, 2] ** 2) / max(np.sum((det[:, 2] - det[:, 2].mean()) ** 2), 1e-12)),
                "delta_E_cos_sim": float(np.sum(deh * det) / max(np.linalg.norm(deh) * np.linalg.norm(det), 1e-12)),
                "G_load_invariance_rms_mm": float(np.sqrt(np.mean(np.sum(dgh ** 2, axis=1)))),
                "pred_delta_E_mean_z_mm": float(deh[:, 2].mean()),
            }
        res["unimore_kr210_paired_delta_E"][tag] = p_entry

    folds3_rom = group_kfold_v8(rom_3l.groups, k=3, seed=303)
    for tname, sup_loads, qry_load in [
        ("extrap_to_105kg", (39.0, 79.0), 105.0),
        ("interp_to_79kg", (39.0, 105.0), 79.0),
    ]:
        tres = {}
        for mname, ad in adapters_3d.items():
            fs = []
            for fi, (tr_g, te_g) in enumerate(folds3_rom):
                sup_pool = tr_g[np.isin(rom_3l.payload_kg[tr_g], sup_loads)]
                q_sub = te_g[np.isclose(rom_3l.payload_kg[te_g], qry_load)]
                sup = subsample_balanced_v8(sup_pool, min(256, len(sup_pool)), seed=400 + fi, strata=rom_3l.payload_kg)
                req, yq = build_real_request(rom_3l, sup, q_sub, include_load=True, include_chain=True)
                fs.append(score_real_3d(ad(req, denom_nm=rom_3l.denom_nm), yq))
            tres[mname] = avg_dicts_v8(fs)
        res["unimore_kr210_cross_payload"][tname] = tres

    sup_grid = subsample_balanced_v8(np.arange(len(rom_3l.q_rad)), 256, seed=555, strata=rom_3l.payload_kg)
    ds_comb = RealRobotDatasetV6(
        name="rom_comb", display_name="rom_comb",
        robot_public=rom_3l.robot_public, robot=rom_3l.robot,
        q_rad=np.concatenate([rom_3l.q_rad[sup_grid], rom_lhs.q_rad], axis=0),
        nominal_tcp_m=np.concatenate([rom_3l.nominal_tcp_m[sup_grid], rom_lhs.nominal_tcp_m], axis=0),
        obs_pos_m=np.concatenate([rom_3l.obs_pos_m[sup_grid], rom_lhs.obs_pos_m], axis=0),
        payload_kg=np.concatenate([rom_3l.payload_kg[sup_grid], rom_lhs.payload_kg], axis=0),
        payload_com_m=np.concatenate([rom_3l.payload_com_m[sup_grid], rom_lhs.payload_com_m], axis=0),
        batch_id=np.array(["tr"] * len(sup_grid) + ["lhs"] * len(rom_lhs.q_rad)),
        groups=np.arange(len(sup_grid) + len(rom_lhs.q_rad)),
        fk_residual_mm=rom_3l.fk_residual_mm, denom_nm=rom_3l.denom_nm,
        iso_repeatability_mm=rom_3l.iso_repeatability_mm,
        literature_stiffness_range_nm_rad=rom_3l.literature_stiffness_range_nm_rad,
    )
    req_lhs, y_lhs = build_real_request(
        ds_comb, np.arange(len(sup_grid)), np.arange(len(sup_grid), len(sup_grid) + len(rom_lhs.q_rad)),
        include_load=True, include_chain=True,
    )
    res["unimore_kr210_100lhs"] = {
        mname: score_real_3d(ad(req_lhs, denom_nm=rom_3l.denom_nm), y_lhs)
        for mname, ad in adapters_3d.items()
    }
    return res


# ---------------------------------------------------------------------------
# Pillar R3(b): 20-deg Buffered Spatial Half-Workspace Extrapolation (3D + 6D)
# ---------------------------------------------------------------------------
def eval_buffered_spatial_extrap_v8(
    datasets_3d: list[RealRobotDatasetV6],
    datasets_6d: list[RealRobotDatasetV6],
    adapters_3d: dict[str, object],
    predictors_6d: dict[str, object],
    model_keys: tuple[str, ...],
    target_gap_deg: float = 20.0,
) -> dict:
    """Bidirectional spatial half-workspace extrapolation with an explicit J1 buffer dead-zone."""
    out = {"pos_3d": {}, "pose_6d": {}}

    def _split_buffered_zones(ds: RealRobotDatasetV6):
        ug = np.unique(ds.groups)
        g_j1 = np.array([ds.q_rad[ds.groups == g, 0].mean() for g in ug])
        span_deg = float(np.degrees(ds.q_rad[:, 0].max() - ds.q_rad[:, 0].min()))
        eff_gap_deg = min(target_gap_deg, 0.25 * span_deg)
        half_gap_rad = 0.5 * math.radians(eff_gap_deg)
        med = float(np.median(g_j1))

        za_g = set(ug[g_j1 <= med - half_gap_rad].tolist())
        zb_g = set(ug[g_j1 >= med + half_gap_rad].tolist())
        if len(za_g) < 4 or len(zb_g) < 4:
            # Fallback to 35th / 65th percentile groups if J1 cluster distribution is discrete
            lo_q, hi_q = np.quantile(g_j1, [0.35, 0.65])
            za_g = set(ug[g_j1 <= lo_q].tolist())
            zb_g = set(ug[g_j1 >= hi_q].tolist())
            eff_gap_deg = float(np.degrees(max(hi_q - lo_q, 0.0)))

        za = np.array([i for i, g in enumerate(ds.groups) if g in za_g], dtype=int)
        zb = np.array([i for i, g in enumerate(ds.groups) if g in zb_g], dtype=int)
        return za, zb, span_deg, eff_gap_deg

    for ds in datasets_3d:
        za, zb, j1_span, gap_deg = _split_buffered_zones(ds)
        has_load = ds.payload_kg is not None
        d_entry = {
            "n_zone_A": int(len(za)),
            "n_zone_B": int(len(zb)),
            "j1_span_deg": j1_span,
            "buffer_gap_deg": gap_deg,
            "models": {},
        }
        for mname in model_keys:
            ad = adapters_3d[mname]
            dirs = {}
            for dtag, src, tgt in [("ZoneA_to_ZoneB", za, zb), ("ZoneB_to_ZoneA", zb, za)]:
                strata = ds.payload_kg if has_load else None
                sup = subsample_balanced_v8(src, min(256, len(src)), seed=707, strata=strata)
                req, yq = build_real_request(ds, sup, tgt, include_load=has_load, include_chain=True)
                sc = score_real_3d(ad(req, denom_nm=ds.denom_nm), yq)
                dirs[dtag] = {
                    **sc["stage_rmse_mm"],
                    "cov95": sc["cov95"],
                    "nll_3d": sc["nll_3d"],
                }
            bi = {
                k: 0.5 * (dirs["ZoneA_to_ZoneB"][k] + dirs["ZoneB_to_ZoneA"][k])
                for k in ("raw", "after_G", "after_GE", "after_GER", "cov95", "nll_3d")
            }
            bi["G_reduction_pct"] = float(100.0 * (1.0 - bi["after_G"] / max(bi["raw"], 1e-9)))
            bi["GE_reduction_pct"] = float(100.0 * (1.0 - bi["after_GE"] / max(bi["raw"], 1e-9)))
            bi["GER_reduction_pct"] = float(100.0 * (1.0 - bi["after_GER"] / max(bi["raw"], 1e-9)))
            d_entry["models"][mname] = {"directions": dirs, "bidirectional_mean": bi}
        out["pos_3d"][ds.name] = d_entry

    for ds in datasets_6d:
        za, zb, j1_span, gap_deg = _split_buffered_zones(ds)
        d_entry = {
            "n_zone_A": int(len(za)),
            "n_zone_B": int(len(zb)),
            "j1_span_deg": j1_span,
            "buffer_gap_deg": gap_deg,
            "models": {},
        }
        for mname in model_keys:
            pfn = predictors_6d[mname]
            dirs = {}
            for dtag, src, tgt in [("ZoneA_to_ZoneB", za, zb), ("ZoneB_to_ZoneA", zb, za)]:
                sup = subsample_balanced_v8(src, min(256, len(src)), seed=707)
                req, y6 = build_real_request_6d(ds, sup, tgt, include_chain=True)
                sc, _ = score_real_6d_v8(pfn(req), ds, tgt, y6)
                dirs[dtag] = {
                    "pos_mm": sc["stage_pos_mm"],
                    "rot_deg": sc["stage_rot_deg"],
                    "cov95_6d": sc["cov95_6d"],
                    "nll_6d": sc["nll_6d"],
                }
            bi_pos = {
                k: 0.5 * (dirs["ZoneA_to_ZoneB"]["pos_mm"][k] + dirs["ZoneB_to_ZoneA"]["pos_mm"][k])
                for k in ("raw", "after_G", "after_GE", "after_GER")
            }
            bi_rot = {
                k: 0.5 * (dirs["ZoneA_to_ZoneB"]["rot_deg"][k] + dirs["ZoneB_to_ZoneA"]["rot_deg"][k])
                for k in ("raw", "after_G", "after_GE", "after_GER")
            }
            d_entry["models"][mname] = {
                "directions": dirs,
                "bidirectional_mean": {
                    "pos_mm": bi_pos,
                    "rot_deg": bi_rot,
                    "cov95_6d": 0.5 * (dirs["ZoneA_to_ZoneB"]["cov95_6d"] + dirs["ZoneB_to_ZoneA"]["cov95_6d"]),
                    "nll_6d": 0.5 * (dirs["ZoneA_to_ZoneB"]["nll_6d"] + dirs["ZoneB_to_ZoneA"]["nll_6d"]),
                    "pos_G_reduction_pct": float(100.0 * (1.0 - bi_pos["after_G"] / max(bi_pos["raw"], 1e-9))),
                    "pos_GER_reduction_pct": float(100.0 * (1.0 - bi_pos["after_GER"] / max(bi_pos["raw"], 1e-9))),
                    "rot_G_reduction_pct": float(100.0 * (1.0 - bi_rot["after_G"] / max(bi_rot["raw"], 1e-9))),
                    "rot_GER_reduction_pct": float(100.0 * (1.0 - bi_rot["after_GER"] / max(bi_rot["raw"], 1e-9))),
                },
            }
        out["pose_6d"][ds.name] = d_entry
    return out


# ---------------------------------------------------------------------------
# Pillar R4(b): Direct Real-World Repeatability Field Sigma_rep (Magnitude + Rank)
# ---------------------------------------------------------------------------
def eval_repeatability_pillar_v8(
    ipa_c: RealRobotDatasetV6,
    ipa_d: RealRobotDatasetV6,
    ipa_b: RealRobotDatasetV6,
    rom_216: RealRobotDatasetV6,
    r3100: RealRobotDatasetV6,
    predictors_6d: dict[str, object],
    adapters_3d: dict[str, object],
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

        sup_c = subsample_balanced_v8(np.arange(len(ipa_c.q_rad)), 256, seed=800)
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
        req, _ = build_real_request_6d(
            ds_comb, np.arange(len(sup_c)), np.arange(len(sup_c), len(sup_c) + len(rep_idx)), include_chain=True
        )
        emp_pos_med = float(np.median(emp_pos_mm))
        emp_rot_med = float(np.median(emp_rot_deg))
        entry = {
            "n_repeat_clusters": int(len(comps)),
            "empirical_pos_std_mm": {"min": float(emp_pos_mm.min()), "median": emp_pos_med, "mean": float(emp_pos_mm.mean()), "max": float(emp_pos_mm.max())},
            "empirical_rot_std_deg": {"min": float(emp_rot_deg.min()), "median": emp_rot_med, "mean": float(emp_rot_deg.mean()), "max": float(emp_rot_deg.max())},
            "models": {},
        }
        for mname in rep_models:
            pfn = predictors_6d[mname]
            pred = pfn(req)
            rc6 = pred.rep_cov[pred.config_indices]
            rc3 = project_cov_to_pos_mm2(rc6, ds_rep.nominal_tcp_m[rep_idx, :3, 3])
            p_pos = np.sqrt(np.maximum(np.trace(rc3, axis1=1, axis2=2), 1e-12))
            p_rot = np.degrees(np.sqrt(np.maximum(np.trace(rc6[:, 3:, 3:], axis1=1, axis2=2), 1e-14)))
            entry["models"][mname] = {
                "pred_pos_std_mm_median": float(np.median(p_pos)),
                "pos_std_mag_ratio": float(np.median(p_pos) / max(emp_pos_med, 1e-9)),
                "pos_std_rmse_mm": float(np.sqrt(np.mean((p_pos - emp_pos_mm) ** 2))),
                "pos_pearson_r": float(pearsonr(p_pos, emp_pos_mm).statistic) if np.std(p_pos) > 1e-10 else 0.0,
                "pos_spearman_rho": float(spearmanr(p_pos, emp_pos_mm).statistic) if np.std(p_pos) > 1e-10 else 0.0,
                "pos_reach_spearman": float(spearmanr(reach_m, p_pos).statistic) if np.std(p_pos) > 1e-10 else 0.0,
                "pred_rot_std_deg_median": float(np.median(p_rot)),
                "rot_std_mag_ratio": float(np.median(p_rot) / max(emp_rot_med, 1e-9)),
                "rot_pearson_r": float(pearsonr(p_rot, emp_rot_deg).statistic) if np.std(p_rot) > 1e-10 else 0.0,
                "rot_spearman_rho": float(spearmanr(p_rot, emp_rot_deg).statistic) if np.std(p_rot) > 1e-10 else 0.0,
            }
        out[tag] = entry

    # UNIMORE Romano KUKA KR210 216pt x 6-dir repeats
    comps_rom = _extract_clusters(rom_216.q_rad, tol_rad=1e-4, min_size=6)
    rep_rom = np.array([c[0] for c in comps_rom], dtype=int)
    emp_rom = np.array([float(np.sqrt(np.sum(np.var(rom_216.obs_pos_m[c] * 1000.0, axis=0, ddof=1)))) for c in comps_rom])
    emp_rom_med = float(np.median(emp_rom))
    reach_rom = np.linalg.norm(rom_216.nominal_tcp_m[rep_rom, :3, 3], axis=-1)
    folds_rom = group_kfold_v8(np.arange(len(comps_rom)), k=5, seed=91)
    rom_entry = {
        "n_repeat_clusters": int(len(comps_rom)),
        "empirical_pos_std_mm": {"min": float(emp_rom.min()), "median": emp_rom_med, "mean": float(emp_rom.mean()), "max": float(emp_rom.max())},
        "models": {},
    }
    for mname in rep_models:
        ad = adapters_3d[mname]
        pred_all = np.zeros(len(comps_rom), dtype=np.float64)
        for fi, (tr_c, te_c) in enumerate(folds_rom):
            sup_rows = np.array([idx for ci in tr_c for idx in comps_rom[ci]], dtype=int)
            sup = subsample_balanced_v8(sup_rows, min(256, len(sup_rows)), seed=900 + fi)
            req, _ = build_real_request(rom_216, sup, rep_rom[te_c], include_load=True, include_chain=True)
            pr = ad(req, denom_nm=rom_216.denom_nm)
            pred_all[te_c] = np.sqrt(np.maximum(np.trace(pr.rep_cov_mm2, axis1=1, axis2=2), 1e-12))
        rom_entry["models"][mname] = {
            "pred_pos_std_mm_median": float(np.median(pred_all)),
            "pos_std_mag_ratio": float(np.median(pred_all) / max(emp_rom_med, 1e-9)),
            "pos_std_rmse_mm": float(np.sqrt(np.mean((pred_all - emp_rom) ** 2))),
            "pos_pearson_r": float(pearsonr(pred_all, emp_rom).statistic) if np.std(pred_all) > 1e-10 else 0.0,
            "pos_spearman_rho": float(spearmanr(pred_all, emp_rom).statistic) if np.std(pred_all) > 1e-10 else 0.0,
            "pos_reach_spearman": float(spearmanr(reach_rom, pred_all).statistic) if np.std(pred_all) > 1e-10 else 0.0,
        }
    out["Romano_KUKA_216pt_6Dir_Repeats"] = rom_entry

    # KUKA KR210 R3100 exact repeats (tol_rad=1e-3)
    comps_31 = _extract_clusters(r3100.q_rad, tol_rad=1e-3, min_size=2)
    rep_31 = np.array([c[0] for c in comps_31], dtype=int)
    emp_31 = np.array([float(np.sqrt(np.sum(np.var(r3100.obs_pos_m[c] * 1000.0, axis=0, ddof=1)))) for c in comps_31])
    emp_31_med = float(np.median(emp_31))
    non_rep = np.array([i for i in range(len(r3100.q_rad)) if i not in set(sum(comps_31, []))], dtype=int)
    req31, _ = build_real_request(r3100, non_rep, rep_31, include_load=False, include_chain=True)
    r31_entry = {
        "n_repeat_clusters": int(len(comps_31)),
        "empirical_pos_std_mm": {"min": float(emp_31.min()), "median": emp_31_med, "mean": float(emp_31.mean()), "max": float(emp_31.max())},
        "models": {},
    }
    for mname in rep_models:
        pr = adapters_3d[mname](req31, denom_nm=r3100.denom_nm)
        ps = np.sqrt(np.maximum(np.trace(pr.rep_cov_mm2, axis1=1, axis2=2), 1e-12))
        r31_entry["models"][mname] = {
            "pred_pos_std_mm_median": float(np.median(ps)),
            "pos_std_mag_ratio": float(np.median(ps) / max(emp_31_med, 1e-9)),
            "pos_std_rmse_mm": float(np.sqrt(np.mean((ps - emp_31) ** 2))),
            "pos_pearson_r": float(pearsonr(ps, emp_31).statistic) if np.std(ps) > 1e-10 else 0.0,
            "pos_spearman_rho": float(spearmanr(ps, emp_31).statistic) if np.std(ps) > 1e-10 else 0.0,
        }
    out["KUKA_R3100_Repeats_ExactTol"] = r31_entry
    return out


# ---------------------------------------------------------------------------
# Master 9-Robot (12-Series) Evaluation Runner
# ---------------------------------------------------------------------------
def run_real_robots_suite_v8(
    *,
    v8_real_root: Path,
    anchor_path: Path,
    molgp_checkpoints: list[Path],
    ablation_checkpoints: dict[str, Path] | None = None,
) -> dict:
    """Execute all 4 real-world pillars across all 9 real robots (12 series) with 0 gradient steps."""
    t0 = time.perf_counter()
    ext_open_root = Path(v8_real_root) / "real/registered/external_open"
    xacro_2700 = Path(v8_real_root) / "real/registered/v001/kuka_nominal/kr210_r2700_2_macro.xacro"

    models_main = [MOLGPv8.load_checkpoint(p, device="cpu") for p in molgp_checkpoints]
    ab_models = {k: MOLGPv8.load_checkpoint(p, device="cpu") for k, p in (ablation_checkpoints or {}).items()}

    # Ensure V0 stub exists in anchor_path wrapper if analytical rulers need chainless fallback
    ruler_ls_6d = AnalyticalRulerAdapterV8("PhysLS", anchor_path)
    ruler_gp_6d = AnalyticalRulerAdapterV8("PhysGP", anchor_path)
    stub_anchor = anchor_path.parent / "phys_anchor_v8_with_v0stub.npz"
    use_anchor_3d = stub_anchor if stub_anchor.exists() else anchor_path

    adapters_3d: dict[str, object] = {
        "PhysLS_v8": RealPhysLSAdapterV6(use_anchor_3d),
        "PhysGP_v8": RealPhysGPAdapterV6(use_anchor_3d),
        "MOLGP_v8": RealMOLGP3DAdapterV8(models_main[0]),
    }
    predictors_6d: dict[str, object] = {
        "PhysLS_v8": ruler_ls_6d,
        "PhysGP_v8": ruler_gp_6d,
        "MOLGP_v8": MOLGPPredictorV8(models_main[0], include_latent_load_noise=False),
    }
    for ab_name, ab_m in ab_models.items():
        adapters_3d[ab_name] = RealMOLGP3DAdapterV8(ab_m)
        predictors_6d[ab_name] = MOLGPPredictorV8(ab_m, include_latent_load_noise=False)

    molgp_seeds_3d = [RealMOLGP3DAdapterV8(m) for m in models_main]
    molgp_seeds_6d = [MOLGPPredictorV8(m, include_latent_load_noise=False) for m in models_main]

    print("[Real-v8] Loading all 9 real robots (12 evaluation series)...", flush=True)
    ipa_c = load_ipa_ur10_6d(ext_open_root, "Series_C")
    ipa_b = load_ipa_ur10_6d(ext_open_root, "Series_B")
    ipa_d = load_ipa_ur10_6d(ext_open_root, "Series_D")
    kr_sw1 = load_kr300_real(Path(v8_real_root) / "real", 1)
    kr_sw2 = load_kr300_real(Path(v8_real_root) / "real", 2)
    rom_3l = load_romano_kuka_multiload(ext_open_root, xacro_2700, "64pt_3load")
    rom_216 = load_romano_kuka_multiload(ext_open_root, xacro_2700, "216pt_6dir_39kg")
    rom_lhs = load_romano_kuka_multiload(ext_open_root, xacro_2700, "100pt_lhs_39kg")
    thu_u5 = load_tsinghua_ur5(ext_open_root)
    alv_u10 = load_alvin_ur10(ext_open_root)
    int_u5 = load_internal_real(Path(v8_real_root), "UR5")
    int_27 = load_internal_real(Path(v8_real_root), "R2700")
    int_31 = load_internal_real(Path(v8_real_root), "R3100")
    int_33 = load_internal_real(Path(v8_real_root), "R3330")

    all_3d_9series = [kr_sw1, kr_sw2, rom_3l, thu_u5, alv_u10, int_u5, int_27, int_31, int_33]
    all_6d_3series = [ipa_c, ipa_b, ipa_d]

    print("[Real-v8] Pillar R1(a) & R4(a-6D): Evaluating all 3 Fraunhofer IPA UR10 6-DoF series (4,900 poses)...", flush=True)
    ipa_res = {}
    for tag, ds_i in [("Series_C_Random", ipa_c), ("Series_B_JointGrid", ipa_b), ("Series_D_ISO9283", ipa_d)]:
        r_i = eval_ipa_6d_series_v8(ds_i, predictors_6d, molgp_seeds_6d)
        ipa_res[tag] = r_i
        ms = r_i["molgp_v8_multiseed_bmax_6d"]
        print(
            f"  {tag:20s}: pos {r_i['raw_pos_rmse_mm']:.3f} -> {ms['pos_rmse_mm']['mean']:.4f} mm "
            f"| rot {r_i['raw_rot_rmse_deg']:.4f} -> {ms['rot_rmse_deg']['mean']:.4f} deg "
            f"| cov95_3d={ms['cov95_pos3d']['mean']:.3f} cov95_6d={ms['cov95_6d']['mean']:.3f} NLL6D={ms['nll_6d']['mean']:.3f}",
            flush=True,
        )

    print("[Real-v8] Pillar R1(b), R2(c) & R4(a-3D): Evaluating all 9 3D series (5-fold CV, budgets, Prior vs Post K, whitening)...", flush=True)
    cv_3d_res = eval_all_3d_series_cv_v8(all_3d_9series, adapters_3d, molgp_seeds_3d)
    for dname, dv in cv_3d_res.items():
        ms = dv["molgp_v8_multiseed_bmax_3d"]
        ka = dv["stiffness_audit"]
        print(
            f"  {dname:26s}: RMSE={ms['rmse_3d_mm']['mean']:.4f} mm (-{ms['reduction_pct']['mean']:.1f}%) "
            f"cov95={ms['cov95']['mean']:.3f} NLL3D={ms['nll_3d']['mean']:.3f} | "
            f"K_j23 prior={ka.get('prior_j2_j3_median_nm_rad', 0):.2e} -> post={ka.get('posterior_j2_j3_median_nm_rad', 0):.2e} "
            f"(ratio={ka.get('post_over_prior_ratio_j23', 1.0):.3f})",
            flush=True,
        )

    print("[Real-v8] Pillar R2(a, b) & R3(a): Evaluating Multi-Load Paired dE (1,960 pairs) & Heavy-Load Extrapolation...", flush=True)
    multiload_res = eval_multiload_pillar_v8(kr_sw1, kr_sw2, rom_3l, rom_lhs, adapters_3d)

    print("[Real-v8] Pillar R3(b): Evaluating 20-deg Buffered Spatial Half-Workspace Extrapolation across all 12 series...", flush=True)
    extrap_keys = tuple(predictors_6d.keys())
    spatial_extrap_res = eval_buffered_spatial_extrap_v8(
        all_3d_9series, all_6d_3series, adapters_3d, predictors_6d, extrap_keys, target_gap_deg=20.0
    )

    print("[Real-v8] Pillar R4(b): Evaluating Direct Real-World Repeatability Sigma_rep (Magnitude + Spatial Rank)...", flush=True)
    rep_keys = tuple(k for k in ("MOLGP_v8", "ab_no_adjoint_het", "ab_no_morph_prior", "PhysGP_v8") if k in predictors_6d)
    rep_res = eval_repeatability_pillar_v8(
        ipa_c, ipa_d, ipa_b, rom_216, int_31, predictors_6d, adapters_3d, rep_keys
    )
    for rk, rv in rep_res.items():
        mm = rv["models"]["MOLGP_v8"]
        print(
            f"  {rk:32s} (n={rv['n_repeat_clusters']:3d}): emp={rv['empirical_pos_std_mm']['median']:.4f} mm "
            f"vs pred={mm['pred_pos_std_mm_median']:.4f} mm (ratio={mm['pos_std_mag_ratio']:.3f}, "
            f"rho={mm['pos_spearman_rho']:+.3f})",
            flush=True,
        )

    # Consolidated 12-series Prior vs Posterior Stiffness table & 12-series Whitening table
    stiffness_table_12 = {}
    whitening_table_12 = {}
    for tag, ri in ipa_res.items():
        stiffness_table_12[f"IPA_6D_{tag}"] = ri["stiffness_audit"]
        whitening_table_12[f"IPA_6D_{tag}"] = ri["whitening_6d"]
    for dname, dv in cv_3d_res.items():
        stiffness_table_12[dname] = dv["stiffness_audit"]
        whitening_table_12[dname] = dv["whitening_3d"]

    return {
        "version": "molgp_v8_real_robots_9robots_12series_v1",
        "method": "MO-LGP_v8",
        "elapsed_seconds": float(time.perf_counter() - t0),
        "pillar_R1_ipa_6d": ipa_res,
        "pillar_R1_all_3d_cv": cv_3d_res,
        "pillar_R2_multiload_and_extrap": multiload_res,
        "pillar_R2_stiffness_prior_vs_posterior_12series": stiffness_table_12,
        "pillar_R3_buffered_spatial_extrapolation_12series": spatial_extrap_res,
        "pillar_R4_whitening_all_12series": whitening_table_12,
        "pillar_R4_repeatability_4datasets": rep_res,
    }
