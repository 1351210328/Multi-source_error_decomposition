"""Realistic 9-Robot (12-Series) Zero-Shot Sim-to-Real Evaluation Suite for PhyNet-GER (v9).

Governing Principles:
1. Real-World Performance Priority & Zero Strawman Baselines:
   - Evaluates frozen simulation-trained `PhyNet-GER v9` (0 real-robot gradient updates) against
     ALL FOUR fair, bug-free baselines (`PhysCalibLS_v9`, `PureGP_v9`, `TwoStagePhysGP_v9`,
     and trained `DeepMLP_v9`) plus single-factor neural-physics ablations across all 9 real robots
     (12 series, including 4,900 Leica T-MAC 6-DoF poses).
   - Fixes the legacy 6D `IPA UR10` baseline bug where `PhysLS/PhysGP` fell back to zero stubs.
2. Realistic Industrial Multi-Load & Heavy-Load Protocol:
   - Never asks a model to predict a heavy-load regime from 0 heavy-load measurements.
   - Evaluates:
     (a) 1,960 exact same-pose paired deflections `Delta E_real(q)` & `G` load invariance on
         `KUKA KR300` (SW1/SW2) and `UNIMORE KUKA KR210`;
     (b) Realistic **Hybrid Fast-Light + Few-Shot Target Heavy-Load Calibration**: rapid light-load
         sweep + `K_heavy in {4, 8, 16, 32}` real target heavy-load calibration points (`120 kg` on
         KR300, `105 kg` on UNIMORE KR210) -> workspace-wide heavy-load query prediction;
     (c) Multi-load interpolation (`light + heavy -> intermediate load`).
   - Drops pseudo-metrics (no single-load stiffness inversion claims; no unphysical `after_G < raw`
     monotonic decay requirement under Earth-gravity mastering; drops `n=1` cluster R3100 repeat).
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
from src.ger_v9.metrics_v9 import PredictionV9  # noqa: E402
from src.models.ger_phyj_v6.real_adapter_v6 import (  # noqa: E402
    RealPrediction3D,
    _z_to_stiffness,
    project_chart_to_pos_mm,
    project_cov_to_pos_mm2,
    score_real_3d,
)
from src.models.ger_v0.public import chart_exp  # noqa: E402
from src.models.phynet_v9.baselines_v9 import (  # noqa: E402
    DeepMLPPredictorV9,
    DeepMLPV9,
    PhysCalibLSV9,
    PureGPV9,
    TwoStagePhysGPV9,
)
from src.models.phynet_v9.model_v9 import PhyNetGERv9, PhyNetPredictorV9  # noqa: E402

CHI2_3D_95 = float(chi2.ppf(0.95, df=3))
CHI2_6D_95 = float(chi2.ppf(0.95, df=6))


@dataclass
class RealPrediction3DV9(RealPrediction3D):
    prior_stiffness_nm_rad: np.ndarray | None = None


class Real3DPredictorAdapterV9:
    """Unified 3D metrology adapter wrapping ANY `UnifiedRequestV6 -> PredictionV9` predictor."""

    def __init__(self, predictor):
        self.predictor = predictor

    @torch.inference_mode()
    def __call__(self, req: UnifiedRequestV6, denom_nm: float = 1.0) -> RealPrediction3DV9:
        pred = self.predictor(req)
        p00_qry = np.stack([r.tcp[:3, 3] for r in req.query])

        g_pos = project_chart_to_pos_mm(pred.g_hat, p00_qry)
        e_pos = project_chart_to_pos_mm(pred.e_hat, p00_qry)
        r_pos = project_chart_to_pos_mm(pred.r_mean[pred.config_indices], p00_qry)

        cov6_cond = pred.pred_cov if pred.pred_cov.shape[0] == len(p00_qry) else pred.pred_cov[pred.config_indices]
        rep6_cond = pred.rep_cov[pred.config_indices]
        pos_cov = project_cov_to_pos_mm2(cov6_cond, p00_qry)
        rep_pos_cov = project_cov_to_pos_mm2(rep6_cond, p00_qry)

        z_post = getattr(self.predictor, "last_post_z_map", None)
        z_prior = getattr(self.predictor, "last_prior_mu_z", None)
        post_k = _z_to_stiffness(z_post, denom_nm) if z_post is not None else None
        prior_k = _z_to_stiffness(z_prior, denom_nm) if z_prior is not None else None

        return RealPrediction3DV9(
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


def group_kfold_v9(groups: np.ndarray, k: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    rng.shuffle(ug)
    folds = np.array_split(ug, k)
    out = []
    for f in folds:
        q_mask = np.isin(groups, f)
        out.append((np.where(~q_mask)[0], np.where(q_mask)[0]))
    return out


def subsample_balanced_v9(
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


def avg_dicts_v9(items: list[dict]) -> dict:
    out = {}
    for k, v in items[0].items():
        if isinstance(v, dict):
            out[k] = avg_dicts_v9([it[k] for it in items])
        elif isinstance(v, (int, float)):
            out[k] = float(np.mean([it[k] for it in items]))
        elif isinstance(v, list):
            out[k] = np.mean([it[k] for it in items], axis=0).tolist()
    return out


def knn_autocorr_v9(q_rad: np.ndarray, res: np.ndarray, k: int = 5) -> float:
    if len(q_rad) <= k + 2:
        return 0.0
    tree = cKDTree(q_rad)
    _, idxs = tree.query(q_rad, k=k + 1)
    nbr_mean = res[idxs[:, 1:]].mean(axis=1)
    a, b = res.reshape(-1), nbr_mean.reshape(-1)
    if np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return 0.0
    return float(pearsonr(a, b).statistic)


def score_real_6d_v9(
    pred: PredictionV9,
    ds: RealRobotDatasetV6,
    qry_idx: np.ndarray,
    y_qry_6d: np.ndarray,
) -> tuple[dict, dict]:
    """Exact 6-DoF SE(3) scorer computing Pos (mm), Rot (deg), p95, 3D/6D NLL, and chi2 cov95."""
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
            "after_GE": float(np.sqrt(np.mean(pm_ge ** 2))),
            "after_GER": p_rms,
        },
        "stage_rot_deg": {
            "raw": raw_r_rms,
            "after_GE": float(np.sqrt(np.mean(rd_ge ** 2))),
            "after_GER": r_rms,
        },
    }
    vecs = {
        "pos": (raw_pos_vec, pv_ge, pv_ger),
        "rot": (raw_rot_vec_deg, rv_ge, rv_ger),
        "rot_mag": (raw_rot_deg, rd_ge, rd_ger),
    }
    return metrics, vecs


# ---------------------------------------------------------------------------
# Pillar Real-1(a): Fraunhofer IPA UR10 6-DoF Series (4,900 Poses, Budgets 16..256)
# ---------------------------------------------------------------------------
def eval_ipa_6d_series_v9(
    ds: RealRobotDatasetV6,
    predictors_6d: dict[str, object],
    phynet_seeds_6d: list[PhyNetPredictorV9],
) -> dict:
    folds = group_kfold_v9(ds.groups, k=5, seed=42)
    max_sup = min(len(tr) for tr, _ in folds)
    budgets = [b for b in (16, 32, 64, 128, 256) if b <= max_sup]
    if max_sup not in budgets and max_sup < 256:
        budgets.append(max_sup)
    b_max = budgets[-1]
    _, tau_norm = compute_self_gravity_torque_norm(ds)

    main_bmax = {}
    budget_curves = {m: {} for m in predictors_6d}
    for mname, pfn in predictors_6d.items():
        for b in budgets:
            fscores = []
            for fi, (tr, te) in enumerate(folds):
                sup = subsample_balanced_v9(tr, b, seed=300 + 13 * b + fi)
                req, y6 = build_real_request_6d(ds, sup, te, include_chain=True)
                sc, _ = score_real_6d_v9(pfn(req), ds, te, y6)
                fscores.append(sc)
            agg = avg_dicts_v9(fscores)
            budget_curves[mname][str(b)] = {
                "pos_rmse_mm": agg["pos_rmse_mm"],
                "pos_p95_mm": agg["pos_p95_mm"],
                "rot_rmse_deg": agg["rot_rmse_deg"],
                "nll_6d": agg["nll_6d"],
                "cov95_pos3d": agg["cov95_pos3d"],
                "cov95_6d": agg["cov95_6d"],
            }
            if b == b_max:
                main_bmax[mname] = agg

    s_metrics = []
    pos_stages = [[], [], []]
    rot_stages = [[], [], []]
    rot_mags = [[], [], []]
    q_list, tau_list = [], []

    for si, pfn in enumerate(phynet_seeds_6d):
        fscores = []
        for fi, (tr, te) in enumerate(folds):
            sup = subsample_balanced_v9(tr, b_max, seed=300 + 13 * b_max + fi)
            req, y6 = build_real_request_6d(ds, sup, te, include_chain=True)
            pred = pfn(req)
            sc, vecs = score_real_6d_v9(pred, ds, te, y6)
            fscores.append(sc)
            if si == 0:
                for k_i in range(3):
                    pos_stages[k_i].append(vecs["pos"][k_i])
                    rot_stages[k_i].append(vecs["rot"][k_i])
                    rot_mags[k_i].append(vecs["rot_mag"][k_i])
                q_list.append(ds.q_rad[te])
                tau_list.append(tau_norm[te])
        s_metrics.append(avg_dicts_v9(fscores))

    seed_sum = {}
    for k in (
        "pos_rmse_mm", "pos_p95_mm", "pos_reduction_pct",
        "rot_rmse_deg", "rot_p95_deg", "rot_reduction_pct",
        "nll_6d", "nll_3d", "cov95_pos3d", "cov95_6d",
    ):
        vals = np.array([m[k] for m in s_metrics], dtype=float)
        seed_sum[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=0))}

    q_cat = np.concatenate(q_list, axis=0)
    tau_cat = np.concatenate(tau_list, axis=0)
    p_cats = [np.concatenate(x, axis=0) for x in pos_stages]
    r_cats = [np.concatenate(x, axis=0) for x in rot_stages]
    rm_cats = [np.concatenate(x, axis=0) for x in rot_mags]
    lbls = ("raw", "after_GE", "after_GER")

    structure_reduction_6d = {
        "pos_rmse_mm": {lbls[i]: float(np.sqrt(np.mean(np.sum(p_cats[i] ** 2, axis=1)))) for i in range(3)},
        "rot_rmse_deg": {lbls[i]: float(np.sqrt(np.mean(rm_cats[i] ** 2))) for i in range(3)},
        "pos_grav_corr_abs_z": {
            lbls[i]: float(abs(pearsonr(p_cats[i][:, 2], tau_cat).statistic)) if np.std(p_cats[i][:, 2]) > 1e-10 else 0.0
            for i in range(3)
        },
        "pos_spatial_autocorr_knn5": {lbls[i]: knn_autocorr_v9(q_cat, p_cats[i], k=5) for i in range(3)},
        "rot_spatial_autocorr_knn5": {lbls[i]: knn_autocorr_v9(q_cat, r_cats[i], k=5) for i in range(3)},
    }

    return {
        "display_name": ds.display_name,
        "n_rows": int(len(ds.q_rad)),
        "n_groups": int(len(np.unique(ds.groups))),
        "b_max": int(b_max),
        "budgets": budgets,
        "raw_pos_rmse_mm": float(np.sqrt(np.mean(np.sum(ds.raw_err_mm ** 2, axis=1)))),
        "raw_rot_rmse_deg": float(np.sqrt(np.mean(ds.raw_rot_err_deg ** 2))),
        "main_bmax_6d": main_bmax,
        "budget_curves_6d": budget_curves,
        "phynet_v9_multiseed_bmax_6d": seed_sum,
        "structure_reduction_6d": structure_reduction_6d,
    }


# ---------------------------------------------------------------------------
# Pillar Real-1(b): All 9 3D Real-Robot Series 5-Fold CV (Budgets 16..256)
# ---------------------------------------------------------------------------
def eval_all_3d_series_cv_v9(
    datasets_3d: list[RealRobotDatasetV6],
    adapters_3d: dict[str, Real3DPredictorAdapterV9],
    phynet_seeds_3d: list[Real3DPredictorAdapterV9],
) -> dict:
    out = {}
    for ds in datasets_3d:
        folds = group_kfold_v9(ds.groups, k=5, seed=2026)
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
                    sup = subsample_balanced_v9(
                        tr, b, seed=1000 + 17 * b + fi, strata=ds.payload_kg if has_load else None
                    )
                    req, yq = build_real_request(ds, sup, te, include_load=has_load, include_chain=True)
                    fscores.append(score_real_3d(ad(req, denom_nm=ds.denom_nm), yq))
                agg = avg_dicts_v9(fscores)
                budget_curves[mname][str(b)] = {
                    "rmse_3d_mm": agg["rmse_3d_mm"],
                    "p95_3d_mm": agg["p95_3d_mm"],
                    "nll_3d": agg["nll_3d"],
                    "cov95": agg["cov95"],
                }
                if b == b_max:
                    main_bmax[mname] = agg

        s_metrics = []
        q_all, tau_all = [], []
        r_stages = [[], [], []]
        prior_k_list, post_k_list = [], []
        for si, ad in enumerate(phynet_seeds_3d):
            fs = []
            for fi, (tr, te) in enumerate(folds):
                sup = subsample_balanced_v9(
                    tr, b_max, seed=1000 + 17 * b_max + fi, strata=ds.payload_kg if has_load else None
                )
                req, yq = build_real_request(ds, sup, te, include_load=has_load, include_chain=True)
                pr = ad(req, denom_nm=ds.denom_nm)
                fs.append(score_real_3d(pr, yq))
                if si == 0:
                    q_all.append(ds.q_rad[te])
                    tau_all.append(tau_norm[te])
                    r_stages[0].append(yq)
                    r_stages[1].append(yq - pr.g_pos_mm - pr.e_pos_mm)
                    r_stages[2].append(yq - pr.y_pos_mm)
                    if has_load and pr.prior_stiffness_nm_rad is not None:
                        prior_k_list.append(pr.prior_stiffness_nm_rad)
                    if has_load and pr.stiffness_nm_rad is not None:
                        post_k_list.append(pr.stiffness_nm_rad)
            s_metrics.append(avg_dicts_v9(fs))

        seed_sum = {}
        for k in ("rmse_3d_mm", "mae_3d_mm", "p95_3d_mm", "reduction_pct", "nll_3d", "cov95"):
            vals = np.array([m[k] for m in s_metrics], dtype=float)
            seed_sum[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=0))}

        q_cat = np.concatenate(q_all, axis=0)
        t_cat = np.concatenate(tau_all, axis=0)
        rcats = [np.concatenate(x, axis=0) for x in r_stages]
        lbls = ("raw", "after_GE", "after_GER")
        structure_reduction_3d = {
            "rmse_mm": {lbls[i]: float(np.sqrt(np.mean(np.sum(rcats[i] ** 2, axis=1)))) for i in range(3)},
            "grav_corr_abs_z": {
                lbls[i]: float(abs(pearsonr(rcats[i][:, 2], t_cat).statistic)) if np.std(rcats[i][:, 2]) > 1e-10 else 0.0
                for i in range(3)
            },
            "spatial_autocorr_knn5": {lbls[i]: knn_autocorr_v9(q_cat, rcats[i], k=5) for i in range(3)},
        }

        multiload_stiffness_diag = None
        if has_load and prior_k_list and post_k_list:
            pr_med = np.median(np.stack(prior_k_list, axis=0), axis=0)
            po_med = np.median(np.stack(post_k_list, axis=0), axis=0)
            lo, hi = ds.literature_stiffness_range_nm_rad
            po_j23 = float(np.median(po_med[1:3]))
            multiload_stiffness_diag = {
                "literature_range_nm_rad": [float(lo), float(hi)],
                "prior_j2_j3_median_nm_rad": float(np.median(pr_med[1:3])),
                "posterior_j2_j3_median_nm_rad": po_j23,
                "in_literature_range": bool(lo <= po_j23 <= hi),
                "posterior_all6_nm_rad": po_med.tolist(),
            }

        out[ds.name] = {
            "display_name": ds.display_name,
            "n_rows": int(len(ds.q_rad)),
            "n_groups": int(len(np.unique(ds.groups))),
            "has_load_variation": bool(has_load),
            "raw_rmse_3d_mm": float(np.sqrt(np.mean(np.sum(ds.raw_err_mm ** 2, axis=1)))),
            "b_max": int(b_max),
            "budgets": budgets,
            "main_bmax_3d": main_bmax,
            "budget_curves_3d": budget_curves,
            "phynet_v9_multiseed_bmax_3d": seed_sum,
            "multiload_stiffness_diagnostic": multiload_stiffness_diag,
            "structure_reduction_3d": structure_reduction_3d,
        }
    return out


# ---------------------------------------------------------------------------
# Pillar Real-2: Paired Multi-Load dE_real (1,960 pairs) & Realistic Hybrid Heavy-Load Calibration
# ---------------------------------------------------------------------------
def _eval_hybrid_heavy_real_series(
    ds: RealRobotDatasetV6,
    adapters_3d: dict[str, Real3DPredictorAdapterV9],
    *,
    light_load_kg: float,
    heavy_load_kg: float,
    light_budget_cap: int,
    heavy_shots_list: tuple[int, ...],
    seed: int = 909,
) -> dict:
    """Realistic industrial protocol: fast light-load sweep + K_heavy target heavy-load points -> heavy query."""
    folds = group_kfold_v9(ds.groups, k=5, seed=seed)
    res_by_shots = {}
    for k_h in heavy_shots_list:
        k_entry = {}
        for mname, ad in adapters_3d.items():
            fscores = []
            for fi, (tr_idx, te_idx) in enumerate(folds):
                tr_light = tr_idx[np.isclose(ds.payload_kg[tr_idx], light_load_kg)]
                tr_heavy = tr_idx[np.isclose(ds.payload_kg[tr_idx], heavy_load_kg)]
                te_heavy = te_idx[np.isclose(ds.payload_kg[te_idx], heavy_load_kg)]
                if len(tr_heavy) < 2 or len(te_heavy) == 0:
                    continue
                sup_l = subsample_balanced_v9(tr_light, min(light_budget_cap, len(tr_light)), seed=seed + 31 * fi)
                sup_h = subsample_balanced_v9(tr_heavy, min(int(k_h), len(tr_heavy)), seed=seed + 97 * fi + k_h)
                sup_idx = np.sort(np.concatenate((sup_l, sup_h)))
                req, yq = build_real_request(ds, sup_idx, te_heavy, include_load=True, include_chain=True)
                fscores.append(score_real_3d(ad(req, denom_nm=ds.denom_nm), yq))
            k_entry[mname] = avg_dicts_v9(fscores)
        res_by_shots[str(k_h)] = k_entry
    return {
        "light_load_kg": float(light_load_kg),
        "target_heavy_load_kg": float(heavy_load_kg),
        "light_budget_cap": int(light_budget_cap),
        "heavy_shots_evaluated": list(heavy_shots_list),
        "by_heavy_shots": res_by_shots,
    }


def eval_multiload_pillar_v9(
    kr_sw1: RealRobotDatasetV6,
    kr_sw2: RealRobotDatasetV6,
    rom_3l: RealRobotDatasetV6,
    rom_lhs: RealRobotDatasetV6,
    adapters_3d: dict[str, Real3DPredictorAdapterV9],
) -> dict:
    res = {
        "kr300_paired_delta_E": {},
        "kr300_hybrid_heavy_120kg_calibration": {},
        "kr300_payload_interpolation": {},
        "kr300_cross_subworkspace": {},
        "unimore_kr210_paired_delta_E": {},
        "unimore_kr210_hybrid_heavy_105kg_calibration": {},
        "unimore_kr210_payload_interpolation": {},
        "unimore_kr210_100lhs": {},
    }

    # 1. KR300 exact ||dq||=0 paired delta-E (120kg - 4kg: 569 + 623 = 1,192 pairs) & Hybrid 120kg calibration
    for ds in (kr_sw1, kr_sw2):
        idx_lo = np.where(np.isclose(ds.payload_kg, 4.0))[0]
        idx_hi = np.where(np.isclose(ds.payload_kg, 120.0))[0]
        tree = cKDTree(ds.q_rad[idx_hi])
        dists, nn = tree.query(ds.q_rad[idx_lo], k=1)
        matched = dists < 1e-3
        pairs = np.column_stack((idx_lo[matched], idx_hi[nn[matched]]))
        folds = group_kfold_v9(ds.groups[pairs[:, 0]], k=5, seed=101)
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
                sup_idx = subsample_balanced_v9(sup_pool, 256, seed=200 + fi, strata=ds.payload_kg)
                qry_idx = np.concatenate((hp[:, 0], hp[:, 1]))
                req, _ = build_real_request(ds, sup_idx, qry_idx, include_load=True, include_chain=True)
                pr = fn(req, denom_nm=ds.denom_nm)
                mp = len(hp)
                # For source-agnostic models (e_pos_mm == 0), total predicted shift is y_pos_mm[mp:] - y_pos_mm[:mp]
                e_diff = pr.e_pos_mm[mp:] - pr.e_pos_mm[:mp]
                if float(np.max(np.abs(pr.e_pos_mm))) < 1e-12:
                    e_diff = pr.y_pos_mm[mp:] - pr.y_pos_mm[:mp]
                dp_l.append(e_diff)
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
            }
        res["kr300_paired_delta_E"][ds.name] = sw_entry

        # Realistic Hybrid Heavy-Load Calibration: 4kg light sweep (128 pts) + {4, 8, 16, 32} real 120kg points -> 120kg query
        res["kr300_hybrid_heavy_120kg_calibration"][ds.name] = _eval_hybrid_heavy_real_series(
            ds, adapters_3d,
            light_load_kg=4.0, heavy_load_kg=120.0,
            light_budget_cap=128, heavy_shots_list=(4, 8, 16, 32), seed=404,
        )

        # Payload Interpolation: (4kg + 120kg) -> intermediate load (66kg / 80kg)
        loads = sorted(np.unique(ds.payload_kg).tolist())
        m_lo, m_mid, m_hi = loads[0], loads[1], loads[2]
        folds3 = group_kfold_v9(ds.groups, k=3, seed=303)
        interp_entry = {}
        for mname, fn in adapters_3d.items():
            fs = []
            for fi, (tr_g, te_g) in enumerate(folds3):
                sup_pool = tr_g[np.isin(ds.payload_kg[tr_g], (m_lo, m_hi))]
                q_sub = te_g[np.isclose(ds.payload_kg[te_g], m_mid)]
                sup_idx = subsample_balanced_v9(sup_pool, 256, seed=400 + fi, strata=ds.payload_kg)
                req, yq = build_real_request(ds, sup_idx, q_sub, include_load=True, include_chain=True)
                fs.append(score_real_3d(fn(req, denom_nm=ds.denom_nm), yq))
            interp_entry[mname] = avg_dicts_v9(fs)
        res["kr300_payload_interpolation"][f"{ds.name}_interp_to_{int(m_mid)}kg"] = interp_entry

    # 2. KR300 Cross-Subworkspace Transfer (SW1 <-> SW2, all operational loads present in source workspace)
    for src_ds, tgt_ds, tag in ((kr_sw1, kr_sw2, "SW1_to_SW2"), (kr_sw2, kr_sw1, "SW2_to_SW1")):
        sup_idx = subsample_balanced_v9(np.arange(len(src_ds.q_rad)), 256, seed=505, strata=src_ds.payload_kg)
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

    # 3. UNIMORE KR210 Paired delta-E (768 pairs), Realistic Hybrid 105kg Calibration, 79kg Interp & 100pt LHS
    folds5_rom = group_kfold_v9(rom_3l.groups, k=5, seed=42)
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
                sup = subsample_balanced_v9(tr, b_rom, seed=100 + fi, strata=rom_3l.payload_kg)
                te_set = set(te.tolist())
                p_idx = [k for k in range(384) if (k in te_set and (k + off_hi) in te_set)]
                qry_both = np.array(p_idx + [k + off_hi for k in p_idx], dtype=int)
                req, _ = build_real_request(rom_3l, sup, qry_both, include_load=True, include_chain=True)
                pr = ad(req, denom_nm=rom_3l.denom_nm)
                mp = len(p_idx)
                e_diff = pr.e_pos_mm[mp:] - pr.e_pos_mm[:mp]
                if float(np.max(np.abs(pr.e_pos_mm))) < 1e-12:
                    e_diff = pr.y_pos_mm[mp:] - pr.y_pos_mm[:mp]
                deh_l.append(e_diff)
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
            }
        res["unimore_kr210_paired_delta_E"][tag] = p_entry

    # Realistic Hybrid Heavy-Load Calibration on UNIMORE KR210: 39kg sweep (96 pts) + {4, 8, 16, 32} real 105kg shots -> 105kg query
    res["unimore_kr210_hybrid_heavy_105kg_calibration"] = _eval_hybrid_heavy_real_series(
        rom_3l, adapters_3d,
        light_load_kg=39.0, heavy_load_kg=105.0,
        light_budget_cap=96, heavy_shots_list=(4, 8, 16, 32), seed=606,
    )

    # UNIMORE Payload Interpolation (39kg + 105kg -> 79kg)
    folds3_rom = group_kfold_v9(rom_3l.groups, k=3, seed=303)
    rom_interp = {}
    for mname, ad in adapters_3d.items():
        fs = []
        for fi, (tr_g, te_g) in enumerate(folds3_rom):
            sup_pool = tr_g[np.isin(rom_3l.payload_kg[tr_g], (39.0, 105.0))]
            q_sub = te_g[np.isclose(rom_3l.payload_kg[te_g], 79.0)]
            sup = subsample_balanced_v9(sup_pool, min(256, len(sup_pool)), seed=400 + fi, strata=rom_3l.payload_kg)
            req, yq = build_real_request(rom_3l, sup, q_sub, include_load=True, include_chain=True)
            fs.append(score_real_3d(ad(req, denom_nm=rom_3l.denom_nm), yq))
        rom_interp[mname] = avg_dicts_v9(fs)
    res["unimore_kr210_payload_interpolation"]["interp_to_79kg"] = rom_interp

    # Independent 100-pose Latin Hypercube Sampling test set
    sup_grid = subsample_balanced_v9(np.arange(len(rom_3l.q_rad)), 256, seed=555, strata=rom_3l.payload_kg)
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
# Pillar Real-3: 20-deg Buffered Spatial Generalization (All 12 Series)
# ---------------------------------------------------------------------------
def eval_buffered_spatial_generalization_v9(
    datasets_3d: list[RealRobotDatasetV6],
    datasets_6d: list[RealRobotDatasetV6],
    adapters_3d: dict[str, Real3DPredictorAdapterV9],
    predictors_6d: dict[str, object],
    target_gap_deg: float = 20.0,
) -> dict:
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
        for mname, ad in adapters_3d.items():
            dirs = {}
            for dtag, src, tgt in [("ZoneA_to_ZoneB", za, zb), ("ZoneB_to_ZoneA", zb, za)]:
                strata = ds.payload_kg if has_load else None
                sup = subsample_balanced_v9(src, min(256, len(src)), seed=707, strata=strata)
                req, yq = build_real_request(ds, sup, tgt, include_load=has_load, include_chain=True)
                sc = score_real_3d(ad(req, denom_nm=ds.denom_nm), yq)
                dirs[dtag] = {
                    "raw": sc["stage_rmse_mm"]["raw"],
                    "after_GE": sc["stage_rmse_mm"]["after_GE"],
                    "after_GER": sc["stage_rmse_mm"]["after_GER"],
                    "cov95": sc["cov95"],
                    "nll_3d": sc["nll_3d"],
                }
            bi = {
                k: 0.5 * (dirs["ZoneA_to_ZoneB"][k] + dirs["ZoneB_to_ZoneA"][k])
                for k in ("raw", "after_GE", "after_GER", "cov95", "nll_3d")
            }
            bi["GER_reduction_pct"] = float(100.0 * (1.0 - bi["after_GER"] / max(bi["raw"], 1e-9)))
            d_entry["models"][mname] = bi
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
        for mname, pfn in predictors_6d.items():
            dirs = {}
            for dtag, src, tgt in [("ZoneA_to_ZoneB", za, zb), ("ZoneB_to_ZoneA", zb, za)]:
                sup = subsample_balanced_v9(src, min(256, len(src)), seed=707)
                req, y6 = build_real_request_6d(ds, sup, tgt, include_chain=True)
                sc, _ = score_real_6d_v9(pfn(req), ds, tgt, y6)
                dirs[dtag] = {
                    "raw_pos_mm": sc["raw_pos_rmse_mm"],
                    "pos_rmse_mm": sc["pos_rmse_mm"],
                    "raw_rot_deg": sc["raw_rot_rmse_deg"],
                    "rot_rmse_deg": sc["rot_rmse_deg"],
                    "cov95_6d": sc["cov95_6d"],
                    "nll_6d": sc["nll_6d"],
                }
            bi = {
                k: 0.5 * (dirs["ZoneA_to_ZoneB"][k] + dirs["ZoneB_to_ZoneA"][k])
                for k in ("raw_pos_mm", "pos_rmse_mm", "raw_rot_deg", "rot_rmse_deg", "cov95_6d", "nll_6d")
            }
            bi["pos_reduction_pct"] = float(100.0 * (1.0 - bi["pos_rmse_mm"] / max(bi["raw_pos_mm"], 1e-9)))
            bi["rot_reduction_pct"] = float(100.0 * (1.0 - bi["rot_rmse_deg"] / max(bi["raw_rot_deg"], 1e-9)))
            d_entry["models"][mname] = bi
        out["pose_6d"][ds.name] = d_entry
    return out


# ---------------------------------------------------------------------------
# Pillar Real-4: Statistically Valid Multi-Repeat Benchmarks (Drops n=1 R3100!)
# ---------------------------------------------------------------------------
def eval_repeatability_pillar_v9(
    ipa_c: RealRobotDatasetV6,
    ipa_d: RealRobotDatasetV6,
    ipa_b: RealRobotDatasetV6,
    rom_216: RealRobotDatasetV6,
    predictors_6d: dict[str, object],
    adapters_3d: dict[str, Real3DPredictorAdapterV9],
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

    for tag, ds_rep, min_sz in [("IPA_UR10_Series_D_ISO_6D", ipa_d, 3), ("IPA_UR10_Series_B_Repeats_6D", ipa_b, 3)]:
        comps = _extract_clusters(ds_rep.q_rad, tol_rad=1e-3, min_size=min_sz)
        if len(comps) < 5:
            continue
        rep_idx = np.array([c[0] for c in comps], dtype=int)
        emp_pos_mm = np.array([
            float(np.sqrt(np.sum(np.var(ds_rep.obs_pos_m[c] * 1000.0, axis=0, ddof=1))))
            for c in comps
        ])
        sup_c = subsample_balanced_v9(np.arange(len(ipa_c.q_rad)), 256, seed=800)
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
        entry = {
            "n_repeat_clusters": int(len(comps)),
            "empirical_pos_std_mm_median": emp_pos_med,
            "models": {},
        }
        for mname, pfn in predictors_6d.items():
            pred = pfn(req)
            rc6 = pred.rep_cov[pred.config_indices]
            rc3 = project_cov_to_pos_mm2(rc6, ds_rep.nominal_tcp_m[rep_idx, :3, 3])
            p_pos = np.sqrt(np.maximum(np.trace(rc3, axis1=1, axis2=2), 1e-12))
            entry["models"][mname] = {
                "pred_pos_std_mm_median": float(np.median(p_pos)),
                "pos_std_mag_ratio": float(np.median(p_pos) / max(emp_pos_med, 1e-9)),
                "pos_std_rmse_mm": float(np.sqrt(np.mean((p_pos - emp_pos_mm) ** 2))),
                "pos_spearman_rho": float(spearmanr(p_pos, emp_pos_mm).statistic) if np.std(p_pos) > 1e-10 else 0.0,
            }
        out[tag] = entry

    # UNIMORE Romano KUKA KR210 216pt x 6-dir repeats (n_clusters = 216)
    comps_rom = _extract_clusters(rom_216.q_rad, tol_rad=1e-4, min_size=6)
    rep_rom = np.array([c[0] for c in comps_rom], dtype=int)
    emp_rom = np.array([
        float(np.sqrt(np.sum(np.var(rom_216.obs_pos_m[c] * 1000.0, axis=0, ddof=1))))
        for c in comps_rom
    ])
    emp_rom_med = float(np.median(emp_rom))
    folds_rom = group_kfold_v9(np.arange(len(comps_rom)), k=5, seed=91)
    rom_entry = {
        "n_repeat_clusters": int(len(comps_rom)),
        "empirical_pos_std_mm_median": emp_rom_med,
        "models": {},
    }
    for mname, ad in adapters_3d.items():
        pred_all = np.zeros(len(comps_rom), dtype=np.float64)
        for fi, (tr_c, te_c) in enumerate(folds_rom):
            sup_rows = np.array([idx for ci in tr_c for idx in comps_rom[ci]], dtype=int)
            sup = subsample_balanced_v9(sup_rows, min(256, len(sup_rows)), seed=900 + fi)
            req, _ = build_real_request(rom_216, sup, rep_rom[te_c], include_load=True, include_chain=True)
            pr = ad(req, denom_nm=rom_216.denom_nm)
            pred_all[te_c] = np.sqrt(np.maximum(np.trace(pr.rep_cov_mm2, axis1=1, axis2=2), 1e-12))
        rom_entry["models"][mname] = {
            "pred_pos_std_mm_median": float(np.median(pred_all)),
            "pos_std_mag_ratio": float(np.median(pred_all) / max(emp_rom_med, 1e-9)),
            "pos_std_rmse_mm": float(np.sqrt(np.mean((pred_all - emp_rom) ** 2))),
            "pos_pearson_r": float(pearsonr(pred_all, emp_rom).statistic) if np.std(pred_all) > 1e-10 else 0.0,
            "pos_spearman_rho": float(spearmanr(pred_all, emp_rom).statistic) if np.std(pred_all) > 1e-10 else 0.0,
        }
    out["UNIMORE_KUKA_KR210_216pt_6Dir_Repeats"] = rom_entry
    return out


# ---------------------------------------------------------------------------
# Macro Aggregator Across All 12 Real-Robot Series & Budgets
# ---------------------------------------------------------------------------
def _compute_12series_macro_summary(ipa_res: dict, cv_3d_res: dict, model_names: list[str]) -> dict:
    """Compute macro-averaged 3D position RMSE (mm) & cov95 across all 12 real-robot series."""
    out = {}
    for m in model_names:
        pos_bmax, cov_bmax = [], []
        by_b = {str(b): [] for b in (16, 32, 64, 128, 256)}
        for ri in ipa_res.values():
            pos_bmax.append(ri["main_bmax_6d"][m]["pos_rmse_mm"])
            cov_bmax.append(ri["main_bmax_6d"][m]["cov95_pos3d"])
            for bk, bv in ri["budget_curves_6d"][m].items():
                if bk in by_b:
                    by_b[bk].append(bv["pos_rmse_mm"])
        for dv in cv_3d_res.values():
            pos_bmax.append(dv["main_bmax_3d"][m]["rmse_3d_mm"])
            cov_bmax.append(dv["main_bmax_3d"][m]["cov95"])
            for bk, bv in dv["budget_curves_3d"][m].items():
                if bk in by_b:
                    by_b[bk].append(bv["rmse_3d_mm"])
        out[m] = {
            "macro_12series_pos_rmse_bmax_mm": float(np.mean(pos_bmax)),
            "macro_12series_cov95_pos3d_bmax": float(np.mean(cov_bmax)),
            "macro_pos_rmse_by_budget_mm": {
                bk: float(np.mean(vals)) for bk, vals in by_b.items() if vals
            },
        }
    return out


# ---------------------------------------------------------------------------
# Master 9-Robot (12-Series) Evaluation Runner
# ---------------------------------------------------------------------------
def run_real_robots_suite_v9(
    *,
    v8_real_root: Path,
    anchor_path: Path,
    phynet_checkpoints: list[Path],
    deep_mlp_checkpoint: Path | None = None,
    ablation_checkpoints: dict[str, Path] | None = None,
) -> dict:
    """Execute all 4 realistic pillars across all 9 real robots (12 series) with 0 gradient steps."""
    t0 = time.perf_counter()
    ext_open_root = Path(v8_real_root) / "real/registered/external_open"
    xacro_2700 = Path(v8_real_root) / "real/registered/v001/kuka_nominal/kr210_r2700_2_macro.xacro"

    models_main = [PhyNetGERv9.load_checkpoint(p, device="cpu") for p in phynet_checkpoints]
    ab_models = {k: PhyNetGERv9.load_checkpoint(p, device="cpu") for k, p in (ablation_checkpoints or {}).items()}

    predictors_6d: dict[str, object] = {
        "PhysCalibLS_v9": PhysCalibLSV9(anchor_path),
        "PureGP_v9": PureGPV9(anchor_path),
        "TwoStagePhysGP_v9": TwoStagePhysGPV9(anchor_path),
    }
    if deep_mlp_checkpoint is not None and Path(deep_mlp_checkpoint).exists():
        predictors_6d["DeepMLP_v9"] = DeepMLPPredictorV9(DeepMLPV9.load_checkpoint(deep_mlp_checkpoint, device="cpu"))

    predictors_6d["PhyNet_v9"] = PhyNetPredictorV9(models_main[0], include_latent_load_noise=False)
    for ab_name, ab_m in ab_models.items():
        predictors_6d[ab_name] = PhyNetPredictorV9(ab_m, include_latent_load_noise=False)

    adapters_3d: dict[str, Real3DPredictorAdapterV9] = {
        mname: Real3DPredictorAdapterV9(pfn) for mname, pfn in predictors_6d.items()
    }
    phynet_seeds_6d = [PhyNetPredictorV9(m, include_latent_load_noise=False) for m in models_main]
    phynet_seeds_3d = [Real3DPredictorAdapterV9(pfn) for pfn in phynet_seeds_6d]

    print("[Real-v9] Loading all 9 real robots (12 evaluation series)...", flush=True)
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

    print("[Real-v9] Pillar R1(a): Fraunhofer IPA UR10 6-DoF series (4,900 poses, fair 48-D baselines, budgets 16..256)...", flush=True)
    ipa_res = {}
    for tag, ds_i in [("Series_C_Random", ipa_c), ("Series_B_JointGrid", ipa_b), ("Series_D_ISO9283", ipa_d)]:
        r_i = eval_ipa_6d_series_v9(ds_i, predictors_6d, phynet_seeds_6d)
        ipa_res[tag] = r_i
        pm = r_i["main_bmax_6d"]["PhyNet_v9"]
        tg = r_i["main_bmax_6d"]["TwoStagePhysGP_v9"]
        print(
            f"  {tag:20s}: PhyNet={pm['pos_rmse_mm']:.4f}mm/{pm['rot_rmse_deg']:.4f}deg "
            f"(TwoStagePhysGP={tg['pos_rmse_mm']:.4f}mm/{tg['rot_rmse_deg']:.4f}deg) "
            f"| cov95_6d={pm['cov95_6d']:.3f}",
            flush=True,
        )

    print("[Real-v9] Pillar R1(b): All 9 3D series 5-fold CV (budgets 16..256)...", flush=True)
    cv_3d_res = eval_all_3d_series_cv_v9(all_3d_9series, adapters_3d, phynet_seeds_3d)
    for dname, dv in cv_3d_res.items():
        pm = dv["main_bmax_3d"]["PhyNet_v9"]
        tg = dv["main_bmax_3d"]["TwoStagePhysGP_v9"]
        b16_p = dv["budget_curves_3d"]["PhyNet_v9"].get("16", {}).get("rmse_3d_mm", float("nan"))
        b16_t = dv["budget_curves_3d"]["TwoStagePhysGP_v9"].get("16", {}).get("rmse_3d_mm", float("nan"))
        print(
            f"  {dname:26s}: b=16 PhyNet={b16_p:.3f} vs PhysGP={b16_t:.3f} mm | "
            f"b_max PhyNet={pm['rmse_3d_mm']:.4f} vs PhysGP={tg['rmse_3d_mm']:.4f} mm (cov95={pm['cov95']:.3f})",
            flush=True,
        )

    print("[Real-v9] Pillar R2: Paired Multi-Load dE_real (1,960 pairs) & Realistic Hybrid Heavy-Load Calibration...", flush=True)
    multiload_res = eval_multiload_pillar_v9(kr_sw1, kr_sw2, rom_3l, rom_lhs, adapters_3d)

    print("[Real-v9] Pillar R3: 20-deg Buffered Spatial Generalization across all 12 series...", flush=True)
    spatial_res = eval_buffered_spatial_generalization_v9(
        all_3d_9series, all_6d_3series, adapters_3d, predictors_6d, target_gap_deg=20.0
    )

    print("[Real-v9] Pillar R4: Statistically Valid Multi-Repeat Repeatability Benchmarks...", flush=True)
    rep_res = eval_repeatability_pillar_v9(ipa_c, ipa_d, ipa_b, rom_216, predictors_6d, adapters_3d)

    macro_12 = _compute_12series_macro_summary(ipa_res, cv_3d_res, list(predictors_6d.keys()))
    print("\n[Real-v9] === 12-Series Macro Summary (3D Pos RMSE mm across Budgets) ===", flush=True)
    for mname, mv in macro_12.items():
        bc_str = " ".join(f"b{k}={v:.4f}" for k, v in mv["macro_pos_rmse_by_budget_mm"].items())
        print(
            f"  {mname:26s}: b_max={mv['macro_12series_pos_rmse_bmax_mm']:.4f}mm "
            f"(cov95={mv['macro_12series_cov95_pos3d_bmax']:.3f}) | {bc_str}",
            flush=True,
        )

    return {
        "version": "phynet_v9_real_robots_9robots_12series_v1",
        "method": "PhyNet-GER_v9",
        "elapsed_seconds": float(time.perf_counter() - t0),
        "macro_12series_summary": macro_12,
        "pillar_R1_ipa_6d": ipa_res,
        "pillar_R1_all_3d_cv": cv_3d_res,
        "pillar_R2_multiload_and_hybrid_heavy": multiload_res,
        "pillar_R3_buffered_spatial_generalization_12series": spatial_res,
        "pillar_R4_repeatability_valid_benchmarks": rep_res,
    }
