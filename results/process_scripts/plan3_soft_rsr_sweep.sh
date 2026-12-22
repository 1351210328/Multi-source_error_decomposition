#!/usr/bin/env bash
set -euo pipefail
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"
ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
DIR="$ROOT/logs/three_plans_r"
OUT_DIR="$ROOT/reports/probe_r_three_plans"
mkdir -p "$DIR" "$OUT_DIR"

cat <<'PY' > "$DIR/run_plan3_soft_rsr.py"
import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import torch

ROOT = Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition")
CODE = ROOT / "code/releases/8dcaee211e454e723102d49afdfbc0748921a6e8"
DATASET_DIR = ROOT / "datasets/ger_v10_formal_b4605a65"
REPORT_DIR = ROOT / "reports/ger_v10_formal_b4605a65"
MANIFEST = CODE / "configs/split_manifest_v6.json"
CKPT = ROOT / "experiments/v10_selected_champion/ec_nreml_v4_het_m160_best_val.pt"
OUT_JSON = ROOT / "reports/probe_r_three_plans/plan3_soft_rsr_sweep.json"

sys.path.insert(0, str(CODE))

from src.ger_v6.r_field_v6 import tcp_jacobian_and_chart_map
from src.ger_v6.real_robots_v6 import build_real_request, build_real_request_6d
from V10.src.dataset.loader import (
    MISSING_OBS_Q_ROT_VIEW_V10,
    MISSING_OBS_Q_VIEW_V10,
    ProductionV10,
    build_request_v10,
    to_legacy_episode_view_v10,
)
from V10.src.eval.eval_real_v10 import (
    SEQUENCE_TO_PHYSICAL_ROBOT_V10,
    _build_ge_manifold_on_unique_q,
    _construct_orthogonal_joint_probe_v10,
    _extract_robot_chain_arrays,
    _resolve_mandatory_payload_v10,
    group_kfold_v10,
    load_all_real_robots_v10,
    subsample_iid_v10,
)
from V10.src.io import build_physics_operators_v10, extract_neural_diagnostics_v10, validate_request_v10
from V10.src.metrics.metrics_v10 import (
    CHI2_3D_95,
    PredictionV10,
    _single_point_gaussian_stats,
    chart_exp,
    compute_validation_selection_score_v10,
    finalize_sim_metrics_v10,
    project_chart_to_pos_mm_v10,
    project_cov_to_pos_mm2_v10,
    score_delta_pos_rmse_mm,
    score_sim_episode_v10,
)
from V10.src.models.ec_nreml import _SpectralKroneckerREMLBlock, _build_composite_kernel_blocks
from V10.src.models.quotient_base import (
    build_tcp_obs_system,
    prepare_quotient_workspace_v10,
    restore_from_quotient_v10,
    tcp_bal_cov_to_left_phys_cov_torch,
    tcp_bal_to_left_phys_torch,
)
from V10.src.models.registry import load_v10_checkpoint

# 8 档固定软正交阻尼系数 gamma + 2 档零自由常数的物理自适应方差封顶 (tau_cap=1.0, 0.5)
GAMMA_SPECS = [
    ("g=1.00 (Base)",  "fixed", 1.00),
    ("g=0.50",         "fixed", 0.50),
    ("g=0.35",         "fixed", 0.35),
    ("g=0.25",         "fixed", 0.25),
    ("g=0.15",         "fixed", 0.15),
    ("g=0.10",         "fixed", 0.10),
    ("g=0.05",         "fixed", 0.05),
    ("g=0.00 (RSR)",   "fixed", 0.00),
    ("cap_tau=1.0",    "cap",   1.00),
    ("cap_tau=0.5",    "cap",   0.50),
]

OFFICIAL_FULL_B512 = {
    "pos_rmse_mm": 0.23227713065270966,
    "rot_rmse_deg": 0.02347788089464937,
    "G_pos_rmse_mm": 0.20367703695258482,
    "G_rot_rmse_deg": 0.01783677302602731,
    "E_pos_rmse_mm": 0.12023508479129356,
    "E_rot_rmse_deg": 0.010511914489326769,
    "R_pos_rmse_mm": 0.29244980634334605,
    "R_rot_rmse_deg": 0.02722807186065318,
    "cov95_pose6d": 0.9416783117138364,
    "marg6d_nll": -4.083146416577251,
}

@torch.no_grad()
def _solve_all_gammas(model, req_v10, device):
    """一次前向提取共享诊断与伴随核基，同时在 10 档软正交阻尼因子下精确求解。"""
    vreq = validate_request_v10(req_v10)
    ops = build_physics_operators_v10(vreq, include_offaxis_18=True)
    diag = extract_neural_diagnostics_v10(ops)
    ep = prepare_quotient_workspace_v10(ops, diag).to(device)
    gr, eb, phys = ep.gr, ep.eb, ep.phys

    task_ctx, _ = model.variogram_gat(gr, eb)
    hp = model.deep_kernel_net(gr, task_ctx)
    if model.use_heteroscedastic_noise:
        w_end, _, zt_mult = model.noise_net(gr, eb, task_ctx)
    else:
        w_end = torch.ones((phys.b,), dtype=torch.float64, device=device)
        zt_mult = torch.ones((phys.m_cond,), dtype=torch.float64, device=device)

    d_obs, y_tcp, xg_tcp, xe_tcp, _ = build_tcp_obs_system(phys)
    K_ss_e, K_qs_e, k_qq_e = _build_composite_kernel_blocks(
        gr, hp["phi_sup"], hp["phi_qry"], hp["ell_end"], hp["ell_dkl_end"], hp["w_ker_end"]
    )
    K_ss_j, K_qs_j, k_qq_j = _build_composite_kernel_blocks(
        gr, hp["phi_sup"], hp["phi_qry"], hp["ell_jnt"], hp["ell_dkl_jnt"], hp["w_ker_jnt"]
    )
    eta_end_eff = hp["eta_r_end"]
    L_e_end = hp["L_e_end"][:d_obs, :d_obs]
    if d_obs == 6:
        Q_ch_end = hp["Q_ch_end"]
    else:
        Q_ch_end, _ = torch.linalg.qr(hp["Q_ch_end"][:3, :3], mode="complete")
    eig_ch_end = hp["eig_ch_end"][:d_obs]

    Psi_raw, Phi_raw, delta_nyst_left = model._build_adjoint_joint_operator_basis(
        gr=gr, phys=phys, K_ss_j=K_ss_j, K_qs_j=K_qs_j, k_qq_j=k_qq_j,
        Q_ch_jnt=hp["Q_ch_jnt"], eig_ch_jnt=hp["eig_ch_jnt"],
        eta_op_jnt=hp["eta_op_jnt"], eta_spec_band=hp["eta_spec_band"],
    )

    # 精确拆分 Psi_raw = Psi_perp + Psi_par (Zone-1 刚体子空间双侧投影)
    r1 = phys.well_rank
    if r1 > 0:
        p_flat = Psi_raw.reshape(phys.b * d_obs, -1)
        Xg1 = xg_tcp[:, :, :r1].reshape(phys.b * d_obs, r1)
        q_idx_np = ops.query_indices
        q_first_np = np.zeros((phys.m_cfg,), dtype=np.int64)
        seen_np = np.zeros((phys.m_cfg,), dtype=bool)
        for mi, ci in enumerate(q_idx_np):
            if not seen_np[ci]:
                q_first_np[ci] = mi
                seen_np[ci] = True
        Phi_g1_u = phys.Phi_G_red_qry[torch.as_tensor(q_first_np, dtype=torch.long, device=device), :, :r1]
        GtG = Xg1.T @ Xg1 + 1e-10 * torch.eye(r1, dtype=torch.float64, device=device)
        C_z1 = torch.linalg.solve(GtG, Xg1.T @ p_flat)
        Psi_par = (Xg1 @ C_z1).view(phys.b, d_obs, -1)
        Phi_par = torch.einsum("mar,rk->mak", Phi_g1_u, C_z1)
        Psi_perp = Psi_raw - Psi_par
        Phi_perp = Phi_raw - Phi_par
    else:
        Psi_perp, Phi_perp = Psi_raw, Phi_raw
        Psi_par = torch.zeros_like(Psi_raw)
        Phi_par = torch.zeros_like(Phi_raw)

    eta_op_val = float(hp["eta_op_jnt"].item())
    m_cfg = phys.m_cfg
    Phi_GE_qry = torch.cat((phys.Phi_G_red_qry, phys.Phi_E_bal_qry), dim=-1)
    if d_obs == 3:
        sigma_r_full = (hp["L_e_end"] @ hp["Q_ch_end"]) @ (hp["eig_ch_end"][:, None] * (hp["L_e_end"] @ hp["Q_ch_end"]).T)
        rot_floor_base = hp["sigma_e_ch"][3:, 3:] + eta_end_eff * sigma_r_full[3:, 3:]
    else:
        rot_floor_base = None

    preds = {}
    for gname, kind, val in GAMMA_SPECS:
        if kind == "fixed":
            gam = float(val)
        else:
            gam = float(min(1.0, np.sqrt(val / max(eta_op_val, 1e-8))))
        Psi_g = Psi_perp + gam * Psi_par
        Phi_g = Phi_perp + gam * Phi_par

        sol_end = _SpectralKroneckerREMLBlock.solve_domain(
            y_obs=y_tcp, X_G=xg_tcp, X_E=xe_tcp, well_rank=phys.well_rank,
            w_obs=w_end, u_inv=phys.sup_unique_inv, u_cnt=phys.u_cnt,
            K_ss=K_ss_e, K_qs=K_qs_e, k_qq_diag=k_qq_e, eta_r=eta_end_eff,
            L_e_ch=L_e_end, Q_ch=Q_ch_end, eig_ch=eig_ch_end,
            lam_g2=hp["lam_g2"], lam_e=hp["lam_e"],
            Psi_J=Psi_g, Phi_J_qry_left=Phi_g,
            p_nom_qry_u_m=phys.p_nom_qry_u_m, delta_nyst_qry_left=delta_nyst_left,
        )
        if d_obs == 6:
            r_end_tcp = sol_end["r_mean_cfg"]
            cov_krig_tcp6 = sol_end["cov_krig_cfg"]
        else:
            r_end_tcp = torch.zeros((m_cfg, 6), dtype=torch.float64, device=device)
            r_end_tcp[:, :3] = sol_end["r_mean_cfg"]
            cov_krig_tcp6 = torch.zeros((m_cfg, 6, 6), dtype=torch.float64, device=device)
            cov_krig_tcp6[:, :3, :3] = sol_end["cov_krig_cfg"]
            cov_krig_tcp6[:, 3:, 3:] = (sol_end["sigma2_reml"] * rot_floor_base).unsqueeze(0)

        r_end_left = tcp_bal_to_left_phys_torch(r_end_tcp, phys.p_nom_qry_u_m)
        cov_krig_left = tcp_bal_cov_to_left_phys_cov_torch(cov_krig_tcp6, phys.p_nom_qry_u_m)
        if sol_end["r_jnt_op_left"] is not None:
            r_end_left = r_end_left + sol_end["r_jnt_op_left"]
        if sol_end["cov_jnt_op_left"] is not None:
            cov_krig_left = cov_krig_left + sol_end["cov_jnt_op_left"]
        cov_krig_cond = cov_krig_left[phys.query_indices]
        cov_epi_end = torch.einsum("mab,bc,mdc->mad", Phi_GE_qry, sol_end["Sigma_GE_outer"], Phi_GE_qry)
        cov_end_cond = cov_krig_cond + cov_epi_end

        out = restore_from_quotient_v10(
            phys,
            gamma_g_end=sol_end["gamma_G"],
            theta_e_end=sol_end["theta_E"],
            r_end_cfg_left=r_end_left,
            cov_end_cond_left=cov_end_cond,
            zero_torque_cov_mult=zt_mult,
        )
        preds[gname] = PredictionV10(
            y_hat=out.y_hat.detach().cpu().numpy().astype(np.float64),
            g_hat=out.g_hat.detach().cpu().numpy().astype(np.float64),
            e_hat=out.e_hat.detach().cpu().numpy().astype(np.float64),
            r_mean=out.r_mean.detach().cpu().numpy().astype(np.float64),
            config_indices=ops.query_indices.copy(),
            pred_cov=out.pred_cov.detach().cpu().numpy().astype(np.float64),
        )
    return preds

def _construct_harm_probe(ds, target_pos_rms_mm: float = 0.65, seed: int = 3003) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pre, post, axes, flange, _, _, _ = _extract_robot_chain_arrays(ds)
    q_quant = np.round(ds.q_rad / 1e-5).astype(np.int64)
    _, first_idx, inv_u = np.unique(q_quant, axis=0, return_index=True, return_inverse=True)
    u_q = ds.q_rad[first_idx]
    m = len(u_q)
    chain_dict = {"before": pre, "after": post, "axes": axes, "flange": flange}
    _, j_tcp, m_map = tcp_jacobian_and_chart_map(chain_dict, u_q)
    dq_probe = np.zeros((m, 6), dtype=np.float64)
    for h, amp in ((2, 1.0), (3, 0.7), (4, 0.45)):
        dq_probe += rng.normal(0.0, amp, size=(1, 6)) * np.cos(h * u_q) + rng.normal(0.0, amp, size=(1, 6)) * np.sin(h * u_q)
    xi_raw_u = np.einsum("nij,nj->ni", m_map, np.einsum("nij,nj->ni", j_tcp, dq_probe))
    metric_w = np.array([1.0, 1.0, 1.0, 1000.0, 1000.0, 1000.0], dtype=np.float64)[None, :]
    basis = _build_ge_manifold_on_unique_q(ds, u_q)
    U, s_vals, _ = np.linalg.svd(basis, full_matrices=False)
    U_orth = U[:, s_vals > (1e-6 * s_vals[0])]
    v_w = (xi_raw_u * metric_w).reshape(-1)
    v_w_orth = v_w - U_orth @ (U_orth.T @ v_w)
    v_w_orth = v_w_orth - U_orth @ (U_orth.T @ v_w_orth)
    xi_orth = (v_w_orth.reshape(m, 6) / metric_w)[inv_u]
    pos_mm = project_chart_to_pos_mm_v10(xi_orth, ds.nominal_tcp_m[:, :3, 3])
    cur_rms = float(np.sqrt(np.mean(np.sum(pos_mm ** 2, axis=-1))))
    return xi_orth * (target_pos_rms_mm / max(cur_rms, 1e-12))

# ---- Part A: 12 真机序列（按序列 12 核并行） ----
_RCTX = {}
def _init_real_worker():
    torch.set_num_threads(1)
    model, _ = load_v10_checkpoint(CKPT, device="cpu")
    model.eval()
    _RCTX["model"] = model
    _RCTX["datasets"] = {d.name: d for d in load_all_real_robots_v10(ROOT / "V8")}

def _eval_one_real_seq(seq_name: str):
    model = _RCTX["model"]
    ds = _RCTX["datasets"][seq_name]
    is_6d = ds.obs_rot_mats is not None
    dev = torch.device("cpu")
    folds = group_kfold_v10(ds.groups, k=5, seed=42)
    strata = ds.payload_kg if ds.payload_kg is not None else None
    pay_kg, pay_com = _resolve_mandatory_payload_v10(ds)

    xi_wide = _construct_orthogonal_joint_probe_v10(ds, target_pos_rms_mm=0.65, seed=3003)
    xi_harm = _construct_harm_probe(ds, target_pos_rms_mm=0.65, seed=3003)

    def _inject(xi):
        dT = chart_exp(xi)
        p_inj = ds.obs_pos_m + (dT[:, :3, 3] + np.einsum("nij,nj->ni", dT[:, :3, :3] - np.eye(3)[None], ds.obs_pos_m))
        r_inj = np.einsum("nij,njk->nik", dT[:, :3, :3], ds.obs_rot_mats) if is_6d else None
        return p_inj, r_inj, 1000.0 * (p_inj - ds.obs_pos_m)

    p_w, r_w, gt_w = _inject(xi_wide)
    p_h, r_h, gt_h = _inject(xi_harm)

    gnames = [g[0] for g in GAMMA_SPECS]
    acc = {gn: {"err_exp1": [], "err_ge1": [], "dy_w": [], "dr_w": [], "dy_h": [], "dr_h": [], "gt_w": [], "gt_h": []} for gn in gnames}

    for fi, (sup_all, qry_idx) in enumerate(folds):
        sup_idx = subsample_iid_v10(sup_all, 256, seed=42 + 101 * fi + 256, strata=strata)
        pn = ds.nominal_tcp_m[qry_idx, :3, 3]
        if is_6d:
            req0, _ = build_real_request_6d(ds, sup_idx, qry_idx, include_chain=True, include_load=True, payload_override_kg=pay_kg, payload_com_override_m=pay_com)
            req_w, _ = build_real_request_6d(ds, sup_idx, qry_idx, include_chain=True, include_load=True, obs_pos_override_m=p_w, obs_rot_override_mats=r_w, payload_override_kg=pay_kg, payload_com_override_m=pay_com)
            req_h, _ = build_real_request_6d(ds, sup_idx, qry_idx, include_chain=True, include_load=True, obs_pos_override_m=p_h, obs_rot_override_mats=r_h, payload_override_kg=pay_kg, payload_com_override_m=pay_com)
        else:
            req0, y_true_mm = build_real_request(ds, sup_idx, qry_idx, include_chain=True, include_load=True, payload_override_kg=pay_kg, payload_com_override_m=pay_com)
            req_w, _ = build_real_request(ds, sup_idx, qry_idx, include_chain=True, include_load=True, obs_pos_override_m=p_w, payload_override_kg=pay_kg, payload_com_override_m=pay_com)
            req_h, _ = build_real_request(ds, sup_idx, qry_idx, include_chain=True, include_load=True, obs_pos_override_m=p_h, payload_override_kg=pay_kg, payload_com_override_m=pay_com)

        p0s = _solve_all_gammas(model, req0, dev)
        pws = _solve_all_gammas(model, req_w, dev)
        phs = _solve_all_gammas(model, req_h, dev)

        for gn in gnames:
            p0, pw, ph = p0s[gn], pws[gn], phs[gn]
            if is_6d:
                tf = chart_exp(p0.y_hat) @ ds.nominal_tcp_m[qry_idx]
                tge = chart_exp(p0.g_hat + p0.e_hat) @ ds.nominal_tcp_m[qry_idx]
                acc[gn]["err_exp1"].append(1000.0 * (ds.obs_pos_m[qry_idx] - tf[:, :3, 3]))
                acc[gn]["err_ge1"].append(1000.0 * (ds.obs_pos_m[qry_idx] - tge[:, :3, 3]))
            else:
                acc[gn]["err_exp1"].append(y_true_mm - project_chart_to_pos_mm_v10(p0.y_hat, pn))
                acc[gn]["err_ge1"].append(y_true_mm - project_chart_to_pos_mm_v10(p0.g_hat + p0.e_hat, pn))
            acc[gn]["dy_w"].append(project_chart_to_pos_mm_v10(pw.y_hat - p0.y_hat, pn))
            acc[gn]["dr_w"].append(project_chart_to_pos_mm_v10(pw.r_hat_cond - p0.r_hat_cond, pn))
            acc[gn]["dy_h"].append(project_chart_to_pos_mm_v10(ph.y_hat - p0.y_hat, pn))
            acc[gn]["dr_h"].append(project_chart_to_pos_mm_v10(ph.r_hat_cond - p0.r_hat_cond, pn))
            acc[gn]["gt_w"].append(gt_w[qry_idx])
            acc[gn]["gt_h"].append(gt_h[qry_idx])

    rms3 = lambda x: float(np.sqrt(np.mean(np.sum(np.vstack(x) ** 2, axis=-1))))
    out = {}
    for gn in gnames:
        a = acc[gn]
        out[gn] = {
            "exp1_pos_mm": rms3(a["err_exp1"]),
            "exp1_ge_only_mm": rms3(a["err_ge1"]),
            "wide_dy_mm": score_delta_pos_rmse_mm(np.vstack(a["dy_w"]), np.vstack(a["gt_w"])),
            "wide_dR_mm": score_delta_pos_rmse_mm(np.vstack(a["dr_w"]), np.vstack(a["gt_w"])),
            "harm_dy_mm": score_delta_pos_rmse_mm(np.vstack(a["dy_h"]), np.vstack(a["gt_h"])),
            "harm_dR_mm": score_delta_pos_rmse_mm(np.vstack(a["dr_h"]), np.vstack(a["gt_h"])),
        }
    return seq_name, SEQUENCE_TO_PHYSICAL_ROBOT_V10.get(seq_name, seq_name), out

# ---- Part B: Val-530 (53 机型全覆盖 × 10 台/机型 = 530 台，32 核并行) ----
_VCTX = {}
def _init_val_worker():
    torch.set_num_threads(1)
    model, _ = load_v10_checkpoint(CKPT, device="cpu")
    model.eval()
    _VCTX["model"] = model
    _VCTX["ds"] = ProductionV10(DATASET_DIR, manifest_path=MANIFEST, report_dir=REPORT_DIR)

def _eval_one_val_rec(rec):
    model = _VCTX["model"]
    ds = _VCTX["ds"]
    dev = torch.device("cpu")
    grid = ds.grid(rec, observations=True)
    truth = ds.validation_labels(rec)
    folds = ds.episodes(rec, grid, repeats=1)
    gnames = [g[0] for g in GAMMA_SPECS]
    views = (MISSING_OBS_Q_VIEW_V10, MISSING_OBS_Q_ROT_VIEW_V10)
    res_vecs = {vw: {gn: [] for gn in gnames} for vw in views}
    res_p3 = {gn: [] for gn in gnames}

    for vw in views:
        legacy_vw = to_legacy_episode_view_v10(vw)
        for ep in folds:
            if vw == MISSING_OBS_Q_ROT_VIEW_V10:
                q_idx, l_idx = np.asarray(ep.query, dtype=int).T
                nom_cond = grid.nominal[q_idx, l_idx]
                act_q = grid.actual[q_idx, l_idx]
            else:
                nom_cond, act_q = None, None
            req = list(ep.public_requests(legacy_vw, rec.directory, budgets=(512,)))[0]
            req_v10 = build_request_v10(req, view=vw, obs_q_sup=None)
            preds = _solve_all_gammas(model, req_v10, dev)
            for gn in gnames:
                pr = preds[gn]
                res_vecs[vw][gn].append(score_sim_episode_v10(pr, ep.query, ep.configs, grid.nominal, grid.actual, truth))
                if vw == MISSING_OBS_Q_ROT_VIEW_V10:
                    fp = chart_exp(pr.y_hat) @ nom_cond
                    pe = 1000.0 * (act_q[..., :3, 3] - fp[:, None, :3, 3])
                    c3 = project_cov_to_pos_mm2_v10(pr.cov6_cond, nom_cond[:, :3, 3])
                    cov3, nll3 = _single_point_gaussian_stats(pe, c3, CHI2_3D_95, jitter=1e-9)
                    res_p3[gn].append(np.array([cov3, nll3], dtype=np.float64))

    return {
        "model": rec.model,
        "vecs": {vw: {gn: np.mean(res_vecs[vw][gn], axis=0) for gn in gnames} for vw in views},
        "p3": {gn: np.mean(res_p3[gn], axis=0) for gn in gnames},
    }

def main():
    t0 = time.perf_counter()
    gnames = [g[0] for g in GAMMA_SPECS]
    ctx = mp.get_context("spawn")

    # 1) 真机 12 序列并发扫描
    seq_names = [d.name for d in load_all_real_robots_v10(ROOT / "V8")]
    print(f"[PLAN 3A: REAL 12-SEQ SOFT-RSR SWEEP] 12 seqs x 5 folds x 10 gamma specs", flush=True)
    real_by_seq = {}
    with ProcessPoolExecutor(max_workers=12, mp_context=ctx, initializer=_init_real_worker) as pool:
        for sname, rid, out in pool.map(_eval_one_real_seq, seq_names):
            real_by_seq[sname] = {"physical_robot": rid, "by_gamma": out}
    t_real = time.perf_counter() - t0
    print(f"  [PLAN 3A DONE] elapsed={t_real:.1f}s", flush=True)

    # 2) Val-530 (每机型等额前 10 台 = 530 台，覆盖全部 53 种机型) 32 核并发扫描
    ds = ProductionV10(DATASET_DIR, manifest_path=MANIFEST, report_dir=REPORT_DIR)
    by_m = defaultdict(list)
    for r in ds.records("Validation"):
        by_m[r.model].append(r)
    val_sub = []
    for m_name in sorted(by_m.keys()):
        val_sub.extend(by_m[m_name][:10])
    print(f"[PLAN 3B: VAL-530 (53 models x 10) SOFT-RSR SWEEP] n={len(val_sub)}, workers=32", flush=True)
    t1 = time.perf_counter()
    v_rows = []
    with ProcessPoolExecutor(max_workers=32, mp_context=ctx, initializer=_init_val_worker) as pool:
        step = max(1, len(val_sub) // 5)
        for idx, row in enumerate(pool.map(_eval_one_val_rec, val_sub, chunksize=4), 1):
            v_rows.append(row)
            if idx % step == 0 or idx == len(val_sub):
                dt = time.perf_counter() - t1
                print(f"  Val-530 progress {idx:3d}/{len(val_sub)} | elapsed={dt:5.1f}s", flush=True)

    # 汇总双端帕累托表
    real_summary = {}
    val_summary = {}
    for gn in gnames:
        r_keys = ("exp1_pos_mm", "exp1_ge_only_mm", "wide_dy_mm", "wide_dR_mm", "harm_dy_mm", "harm_dR_mm")
        m12 = {k: float(np.mean([v["by_gamma"][gn][k] for v in real_by_seq.values()])) for k in r_keys}
        by_rob = defaultdict(list)
        for v in real_by_seq.values():
            by_rob[v["physical_robot"]].append(v["by_gamma"][gn])
        m9 = {k: float(np.mean([np.mean([it[k] for it in items]) for items in by_rob.values()])) for k in r_keys}
        real_summary[gn] = {"mean_12_seq": m12, "macro_9_robots": m9}

        v_info = {}
        for vw in (MISSING_OBS_Q_VIEW_V10, MISSING_OBS_Q_ROT_VIEW_V10):
            bm = defaultdict(list)
            bp3 = defaultdict(list)
            for row in v_rows:
                bm[row["model"]].append(row["vecs"][vw][gn])
                if vw == MISSING_OBS_Q_ROT_VIEW_V10:
                    bp3[row["model"]].append(row["p3"][gn])
            met = finalize_sim_metrics_v10(np.stack([np.mean(vs, axis=0) for vs in bm.values()], axis=0).mean(axis=0))
            if vw == MISSING_OBS_Q_ROT_VIEW_V10:
                p3m = np.stack([np.mean(vs, axis=0) for vs in bp3.values()], axis=0).mean(axis=0)
                met["cov95_pos3d"] = float(p3m[0])
                met["marg3d_nll"] = float(p3m[1])
            v_info[vw] = met
        sc = compute_validation_selection_score_v10(
            {"full": {"metrics": {"512": OFFICIAL_FULL_B512}}, "missing_obs_q": {"metrics": {"512": v_info["missing_obs_q"]}}, "missing_obs_q_rot": {"metrics": {"512": v_info["missing_obs_q_rot"]}}},
            budget="512",
        )
        v_info["official_val_score_3view"] = sc
        val_summary[gn] = v_info

    payload = {
        "elapsed_s": time.perf_counter() - t0,
        "val_subset_n": len(val_sub),
        "real_summary": real_summary,
        "val_summary": val_summary,
        "real_by_seq": real_by_seq,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================================================================================================================================")
    print("PLAN 3 PARETO SWEEP: SOFT-RSR (Val-530 53-Model Macro vs Real 12-Seq Exp1 & Exp2)")
    print("================================================================================================================================")
    print(f"{'Gamma Spec':14s} | {'RealE1':>6s} {'RealGE':>6s} {'WideΔR':>7s} {'HarmΔR':>7s} | {'V6D_y':>6s} {'V6D_G':>6s} {'V6D_R':>6s} {'cov6d':>6s} | {'V3D_G':>6s} {'V3D_E':>6s} {'cov3d':>6s} | {'ValScore':>8s}")
    print("-" * 128)
    for gn in gnames:
        rm = real_summary[gn]["mean_12_seq"]
        v6 = val_summary[gn]["missing_obs_q"]
        v3 = val_summary[gn]["missing_obs_q_rot"]
        sc = val_summary[gn]["official_val_score_3view"]
        print(
            f"{gn:14s} | {rm['exp1_pos_mm']:6.4f} {rm['exp1_ge_only_mm']:6.4f} {rm['wide_dR_mm']:7.4f} {rm['harm_dR_mm']:7.4f} | "
            f"{v6['pos_rmse_mm']:6.4f} {v6['G_pos_rmse_mm']:6.4f} {v6['R_pos_rmse_mm']:6.4f} {v6['cov95_pose6d']:6.4f} | "
            f"{v3['G_pos_rmse_mm']:6.4f} {v3['E_pos_rmse_mm']:6.4f} {v3['cov95_pos3d']:6.4f} | {sc:+8.5f}"
        )
    print(f"\nSaved Plan 3 JSON to: {OUT_JSON} ({payload['elapsed_s']:.1f}s)")

if __name__ == "__main__":
    main()
PY
"$PY" -u "$DIR/run_plan3_soft_rsr.py"
