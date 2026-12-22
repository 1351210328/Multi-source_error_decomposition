#!/usr/bin/env bash
set -euo pipefail
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"
ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
SCRIPT="$ROOT/logs/val2120_probe_bc_check.py"

mkdir -p "$ROOT/logs" "$ROOT/reports"
cat <<'PY' > "$SCRIPT"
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
OUT_JSON = ROOT / "reports/val2120_probe_bc_check.json"

sys.path.insert(0, str(CODE))

from V10.src.dataset.loader import (
    MISSING_OBS_Q_ROT_VIEW_V10,
    MISSING_OBS_Q_VIEW_V10,
    ProductionV10,
    build_request_v10,
    to_legacy_episode_view_v10,
)
from V10.src.io import (
    build_physics_operators_v10,
    extract_neural_diagnostics_v10,
    validate_request_v10,
)
from V10.src.metrics.metrics_v10 import (
    CHI2_3D_95,
    PredictionV10,
    _single_point_gaussian_stats,
    chart_exp,
    compute_validation_selection_score_v10,
    finalize_sim_metrics_v10,
    project_cov_to_pos_mm2_v10,
    score_sim_episode_v10,
)
from V10.src.models.ec_nreml import _SpectralKroneckerREMLBlock, _build_composite_kernel_blocks
from V10.src.models.quotient_base import (
    build_adjoint_tcp_mrad_torch,
    build_tcp_obs_system,
    prepare_quotient_workspace_v10,
    restore_from_quotient_v10,
    tcp_bal_cov_to_left_phys_cov_torch,
    tcp_bal_to_left_phys_torch,
)
from V10.src.models.registry import load_v10_checkpoint

MODES = ("baseline", "probe_b_dq0", "probe_c_z1")
VIEWS = (MISSING_OBS_Q_VIEW_V10, MISSING_OBS_Q_ROT_VIEW_V10)
BUDGET = 512

# 官方 Val-2120 full 视图基准（full 视图走双编码器分支，完全不经过 Psi_J，三模式严格恒等）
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

_WCTX = {}

def _init_worker():
    torch.set_num_threads(1)
    model, _ = load_v10_checkpoint(CKPT, device="cpu")
    model.eval()
    _WCTX["model"] = model
    _WCTX["ds"] = ProductionV10(DATASET_DIR, manifest_path=MANIFEST, report_dir=REPORT_DIR)

@torch.no_grad()
def _run_three_modes_on_request(model, req_v10):
    vreq = validate_request_v10(req_v10)
    ops = build_physics_operators_v10(vreq, include_offaxis_18=True)
    diag = extract_neural_diagnostics_v10(ops)
    ep = prepare_quotient_workspace_v10(ops, diag)
    gr, eb, phys = ep.gr, ep.eb, ep.phys
    dev = phys.y_work_norm.device

    task_ctx, _ = model.variogram_gat(gr, eb)
    hp = model.deep_kernel_net(gr, task_ctx)
    if model.use_heteroscedastic_noise:
        w_end, _, zt_mult = model.noise_net(gr, eb, task_ctx)
    else:
        w_end = torch.ones((phys.b,), dtype=torch.float64, device=dev)
        zt_mult = torch.ones((phys.m_cond,), dtype=torch.float64, device=dev)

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

    p_flat = Psi_raw.reshape(phys.b * d_obs, -1)

    # PROBE_B: 双侧一致剥离 6D 恒定关节零偏 A_adj(q) * c
    A_tcp_sup, _ = build_adjoint_tcp_mrad_torch(phys)
    A_sup_flat = A_tcp_sup.reshape(phys.b * d_obs, 6)
    A_qry_left = 1e-3 * phys.A_adj_qry_u
    AtA = A_sup_flat.T @ A_sup_flat + 1e-8 * torch.eye(6, dtype=torch.float64, device=dev)
    C_dq0 = torch.linalg.solve(AtA, A_sup_flat.T @ p_flat)
    Psi_b = (p_flat - A_sup_flat @ C_dq0).view(phys.b, d_obs, -1)
    Phi_b = Phi_raw - torch.einsum("mab,bk->mak", A_qry_left, C_dq0)

    # PROBE_C: 双侧一致正交化剥离 Zone-1 刚体子空间（RSR）
    r1 = phys.well_rank
    if r1 > 0:
        Xg1 = xg_tcp[:, :, :r1].reshape(phys.b * d_obs, r1)
        q_idx_np = ops.query_indices
        q_first_np = np.zeros((phys.m_cfg,), dtype=np.int64)
        seen_np = np.zeros((phys.m_cfg,), dtype=bool)
        for mi, ci in enumerate(q_idx_np):
            if not seen_np[ci]:
                q_first_np[ci] = mi
                seen_np[ci] = True
        Phi_g1_u = phys.Phi_G_red_qry[torch.as_tensor(q_first_np, dtype=torch.long), :, :r1]
        GtG = Xg1.T @ Xg1 + 1e-10 * torch.eye(r1, dtype=torch.float64, device=dev)
        C_z1 = torch.linalg.solve(GtG, Xg1.T @ p_flat)
        Psi_c = (p_flat - Xg1 @ C_z1).view(phys.b, d_obs, -1)
        Phi_c = Phi_raw - torch.einsum("mar,rk->mak", Phi_g1_u, C_z1)
    else:
        Psi_c, Phi_c = Psi_raw, Phi_raw

    m_cfg = phys.m_cfg
    Phi_GE_qry = torch.cat((phys.Phi_G_red_qry, phys.Phi_E_bal_qry), dim=-1)
    if d_obs == 3:
        sigma_r_full = (hp["L_e_end"] @ hp["Q_ch_end"]) @ (hp["eig_ch_end"][:, None] * (hp["L_e_end"] @ hp["Q_ch_end"]).T)
        rot_floor_base = hp["sigma_e_ch"][3:, 3:] + eta_end_eff * sigma_r_full[3:, 3:]
    else:
        rot_floor_base = None

    preds = {}
    for mname, psi_m, phi_m in (
        ("baseline", Psi_raw, Phi_raw),
        ("probe_b_dq0", Psi_b, Phi_b),
        ("probe_c_z1", Psi_c, Phi_c),
    ):
        sol_end = _SpectralKroneckerREMLBlock.solve_domain(
            y_obs=y_tcp, X_G=xg_tcp, X_E=xe_tcp, well_rank=phys.well_rank,
            w_obs=w_end, u_inv=phys.sup_unique_inv, u_cnt=phys.u_cnt,
            K_ss=K_ss_e, K_qs=K_qs_e, k_qq_diag=k_qq_e, eta_r=eta_end_eff,
            L_e_ch=L_e_end, Q_ch=Q_ch_end, eig_ch=eig_ch_end,
            lam_g2=hp["lam_g2"], lam_e=hp["lam_e"],
            Psi_J=psi_m, Phi_J_qry_left=phi_m,
            p_nom_qry_u_m=phys.p_nom_qry_u_m, delta_nyst_qry_left=delta_nyst_left,
        )
        if d_obs == 6:
            r_end_tcp = sol_end["r_mean_cfg"]
            cov_krig_tcp6 = sol_end["cov_krig_cfg"]
        else:
            r_end_tcp = torch.zeros((m_cfg, 6), dtype=torch.float64, device=dev)
            r_end_tcp[:, :3] = sol_end["r_mean_cfg"]
            cov_krig_tcp6 = torch.zeros((m_cfg, 6, 6), dtype=torch.float64, device=dev)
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
        preds[mname] = PredictionV10(
            y_hat=out.y_hat.detach().cpu().numpy().astype(np.float64),
            g_hat=out.g_hat.detach().cpu().numpy().astype(np.float64),
            e_hat=out.e_hat.detach().cpu().numpy().astype(np.float64),
            r_mean=out.r_mean.detach().cpu().numpy().astype(np.float64),
            config_indices=ops.query_indices.copy(),
            pred_cov=out.pred_cov.detach().cpu().numpy().astype(np.float64),
        )
    return preds

def _eval_one_val_record(rec):
    ds = _WCTX["ds"]
    model = _WCTX["model"]
    grid = ds.grid(rec, observations=True)
    truth = ds.validation_labels(rec)
    folds = ds.episodes(rec, grid, repeats=1)

    res_vecs = {vw: {m: [] for m in MODES} for vw in VIEWS}
    res_p3 = {m: [] for m in MODES}

    for vw in VIEWS:
        legacy_view = to_legacy_episode_view_v10(vw)
        for ep in folds:
            if vw == MISSING_OBS_Q_ROT_VIEW_V10:
                q_idx, l_idx = np.asarray(ep.query, dtype=int).T
                nom_cond = grid.nominal[q_idx, l_idx]
                act_q = grid.actual[q_idx, l_idx]
            else:
                nom_cond = None
                act_q = None
            req = list(ep.public_requests(legacy_view, rec.directory, budgets=(BUDGET,)))[0]
            req_v10 = build_request_v10(req, view=vw, obs_q_sup=None)
            preds = _run_three_modes_on_request(model, req_v10)
            for m in MODES:
                pred = preds[m]
                vec = score_sim_episode_v10(pred, ep.query, ep.configs, grid.nominal, grid.actual, truth)
                res_vecs[vw][m].append(vec)
                if vw == MISSING_OBS_Q_ROT_VIEW_V10:
                    fitted_pose = chart_exp(pred.y_hat) @ nom_cond
                    pos_err_mm = 1000.0 * (act_q[..., :3, 3] - fitted_pose[:, None, :3, 3])
                    cov3_mm2 = project_cov_to_pos_mm2_v10(pred.cov6_cond, nom_cond[:, :3, 3])
                    cov3, nll3 = _single_point_gaussian_stats(pos_err_mm, cov3_mm2, CHI2_3D_95, jitter=1e-9)
                    res_p3[m].append(np.array([cov3, nll3], dtype=np.float64))

    return {
        "directory": rec.directory,
        "model": rec.model,
        "tier": rec.tier,
        "vecs": {vw: {m: np.mean(res_vecs[vw][m], axis=0) for m in MODES} for vw in VIEWS},
        "p3": {m: np.mean(res_p3[m], axis=0) for m in MODES},
    }

def main():
    t0 = time.perf_counter()
    ds = ProductionV10(DATASET_DIR, manifest_path=MANIFEST, report_dir=REPORT_DIR)
    records = ds.records("Validation")
    n_tot = len(records)
    workers = 32
    print(f"[VAL-2120 ZERO-RISK CHECK] n_records={n_tot}, workers={workers}, modes={MODES}", flush=True)

    rows = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_worker) as pool:
        step = max(1, n_tot // 10)
        for idx, r in enumerate(pool.map(_eval_one_val_record, records, chunksize=8), 1):
            rows.append(r)
            if idx % step == 0 or idx == n_tot:
                dt = time.perf_counter() - t0
                eta = (dt / idx) * (n_tot - idx)
                print(f"  progress {idx:4d}/{n_tot} | elapsed={dt:6.1f}s | eta={eta:5.1f}s", flush=True)

    summary = {"n_installations": n_tot, "elapsed_s": time.perf_counter() - t0, "modes": {}}

    for m in MODES:
        m_info = {"by_view": {}, "by_tier": {}, "dist_vs_baseline": {}}
        for vw in VIEWS:
            by_model = defaultdict(list)
            by_tier = defaultdict(lambda: defaultdict(list))
            p3_by_model = defaultdict(list)
            for r in rows:
                by_model[r["model"]].append(r["vecs"][vw][m])
                by_tier[r["tier"]][r["model"]].append(r["vecs"][vw][m])
                if vw == MISSING_OBS_Q_ROT_VIEW_V10:
                    p3_by_model[r["model"]].append(r["p3"][m])

            macro_raw = np.stack([np.mean(vs, axis=0) for vs in by_model.values()], axis=0).mean(axis=0)
            met = finalize_sim_metrics_v10(macro_raw)
            if vw == MISSING_OBS_Q_ROT_VIEW_V10:
                p3_macro = np.stack([np.mean(vs, axis=0) for vs in p3_by_model.values()], axis=0).mean(axis=0)
                met["cov95_pos3d"] = float(p3_macro[0])
                met["marg3d_nll"] = float(p3_macro[1])
            m_info["by_view"][vw] = met

            m_info["by_tier"][vw] = {}
            for t, md in sorted(by_tier.items()):
                traw = np.stack([np.mean(vs, axis=0) for vs in md.values()], axis=0).mean(axis=0)
                m_info["by_tier"][vw][t] = finalize_sim_metrics_v10(traw)

            if m != "baseline":
                dist_d = {}
                for k_name, col_i in (("pos_mm", 0), ("G_pos_mm", 2), ("E_pos_mm", 4), ("R_pos_mm", 6)):
                    b_vals = np.array([np.sqrt(max(r["vecs"][vw]["baseline"][col_i], 0.0)) for r in rows])
                    m_vals = np.array([np.sqrt(max(r["vecs"][vw][m][col_i], 0.0)) for r in rows])
                    diff = m_vals - b_vals
                    dist_d[k_name] = {
                        "base_p50": float(np.median(b_vals)),
                        "mode_p50": float(np.median(m_vals)),
                        "base_p95": float(np.percentile(b_vals, 95)),
                        "mode_p95": float(np.percentile(m_vals, 95)),
                        "base_max": float(np.max(b_vals)),
                        "mode_max": float(np.max(m_vals)),
                        "win_rate_pct": float(100.0 * np.mean(diff < 0.0)),
                        "mean_diff_mm": float(np.mean(diff)),
                        "p95_worse_diff_mm": float(np.percentile(diff, 95)),
                        "max_worse_diff_mm": float(np.max(diff)),
                    }
                m_info["dist_vs_baseline"][vw] = dist_d

        val_by_view_official = {
            "full": {"metrics": {"512": OFFICIAL_FULL_B512}},
            "missing_obs_q": {"metrics": {"512": m_info["by_view"]["missing_obs_q"]}},
            "missing_obs_q_rot": {"metrics": {"512": m_info["by_view"]["missing_obs_q_rot"]}},
        }
        m_info["official_val_score_3view"] = compute_validation_selection_score_v10(val_by_view_official, budget="512")
        summary["modes"][m] = m_info

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n==================================================================================")
    print("FULL VAL-2120 (2,120 INSTANCES, 53 MODELS MACRO-AVG, b=512) ZERO-RISK CHECK RESULT")
    print("==================================================================================")
    for vw in VIEWS:
        print(f"\n>>> View: {vw}")
        header = f"{'Mode':14s} | {'pos_mm':>7s} {'rot_d':>7s} | {'G_pos':>7s} {'G_rot':>7s} | {'E_pos':>7s} {'E_rot':>7s} | {'R_pos':>7s} {'R_rot':>7s} | {'cov95':>6s} {'nll':>7s}"
        if vw == MISSING_OBS_Q_ROT_VIEW_V10:
            header += f" | {'cov3d':>6s} {'nll3d':>7s}"
        print(header)
        print("-" * len(header))
        b_met = summary["modes"]["baseline"]["by_view"][vw]
        for m in MODES:
            met = summary["modes"][m]["by_view"][vw]
            line = (
                f"{m:14s} | {met['pos_rmse_mm']:7.4f} {met['rot_rmse_deg']:7.4f} | "
                f"{met['G_pos_rmse_mm']:7.4f} {met['G_rot_rmse_deg']:7.4f} | "
                f"{met['E_pos_rmse_mm']:7.4f} {met['E_rot_rmse_deg']:7.4f} | "
                f"{met['R_pos_rmse_mm']:7.4f} {met['R_rot_rmse_deg']:7.4f} | "
                f"{met['cov95_pose6d']:6.4f} {met['marg6d_nll']:7.3f}"
            )
            if vw == MISSING_OBS_Q_ROT_VIEW_V10:
                line += f" | {met['cov95_pos3d']:6.4f} {met['marg3d_nll']:7.3f}"
            print(line)
            if m != "baseline":
                d_pos = met['pos_rmse_mm'] - b_met['pos_rmse_mm']
                d_g = met['G_pos_rmse_mm'] - b_met['G_pos_rmse_mm']
                d_e = met['E_pos_rmse_mm'] - b_met['E_pos_rmse_mm']
                d_r = met['R_pos_rmse_mm'] - b_met['R_pos_rmse_mm']
                print(
                    f"  delta vs base: pos={d_pos:+.4f} ({100*d_pos/b_met['pos_rmse_mm']:+.2f}%) | "
                    f"G_pos={d_g:+.4f} ({100*d_g/b_met['G_pos_rmse_mm']:+.2f}%) | "
                    f"E_pos={d_e:+.4f} ({100*d_e/b_met['E_pos_rmse_mm']:+.2f}%) | "
                    f"R_pos={d_r:+.4f} ({100*d_r/b_met['R_pos_rmse_mm']:+.2f}%)"
                )

        print(f"\n  [Per-Installation Distribution & Tail Check across 2,120 installations ({vw})]")
        for m in ("probe_b_dq0", "probe_c_z1"):
            print(f"    -- {m} vs baseline --")
            for k_name, d in summary["modes"][m]["dist_vs_baseline"][vw].items():
                print(
                    f"      {k_name:8s}: P50 {d['base_p50']:.4f}->{d['mode_p50']:.4f} | "
                    f"P95 {d['base_p95']:.4f}->{d['mode_p95']:.4f} | "
                    f"Max {d['base_max']:.4f}->{d['mode_max']:.4f} | "
                    f"WinRate={d['win_rate_pct']:5.1f}% | P95_worse={d['p95_worse_diff_mm']:+.4f}mm"
                )

        print(f"\n  [By-Tier Breakdown ({vw})]")
        for t in sorted(summary["modes"]["baseline"]["by_tier"][vw].keys()):
            bt = summary["modes"]["baseline"]["by_tier"][vw][t]
            pb = summary["modes"]["probe_b_dq0"]["by_tier"][vw][t]
            pc = summary["modes"]["probe_c_z1"]["by_tier"][vw][t]
            print(
                f"    {t:26s} | Base(y/G/E/R)={bt['pos_rmse_mm']:.4f}/{bt['G_pos_rmse_mm']:.4f}/{bt['E_pos_rmse_mm']:.4f}/{bt['R_pos_rmse_mm']:.4f} | "
                f"PrB={pb['pos_rmse_mm']:.4f}/{pb['G_pos_rmse_mm']:.4f}/{pb['E_pos_rmse_mm']:.4f}/{pb['R_pos_rmse_mm']:.4f} | "
                f"PrC={pc['pos_rmse_mm']:.4f}/{pc['G_pos_rmse_mm']:.4f}/{pc['E_pos_rmse_mm']:.4f}/{pc['R_pos_rmse_mm']:.4f}"
            )

    print("\n>>> Official 3-View Validation Selection Score (lower is better):")
    for m in MODES:
        sc = summary["modes"][m]["official_val_score_3view"]
        print(f"  {m:14s}: {sc:+.6f}")
    print(f"\nSaved full JSON to: {OUT_JSON} | total elapsed={summary['elapsed_s']:.1f}s")

if __name__ == "__main__":
    main()
PY
"$PY" -u "$SCRIPT"
