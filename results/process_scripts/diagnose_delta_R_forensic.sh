#!/usr/bin/env bash
set -euo pipefail
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"
ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
CODE="$ROOT/code/releases/8dcaee211e454e723102d49afdfbc0748921a6e8"

CUDA_VISIBLE_DEVICES=0 "$PY" - <<'PY'
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition")
CODE = ROOT / "code/releases/8dcaee211e454e723102d49afdfbc0748921a6e8"
sys.path.insert(0, str(CODE))

from V10.src.eval.eval_real_v10 import (
    _construct_orthogonal_joint_probe_v10, _resolve_mandatory_payload_v10,
    group_kfold_v10, load_all_real_robots_v10, subsample_iid_v10,
)
from src.ger_v6.real_robots_v6 import build_real_request, build_real_request_6d
from V10.src.io import build_physics_operators_v10, extract_neural_diagnostics_v10, validate_request_v10
from V10.src.metrics.metrics_v10 import chart_exp, project_chart_to_pos_mm_v10, score_delta_pos_rmse_mm
from V10.src.models.ec_nreml import _SpectralKroneckerREMLBlock, _build_composite_kernel_blocks
from V10.src.models.quotient_base import (
    build_tcp_obs_system, prepare_quotient_workspace_v10, tcp_bal_to_left_phys_torch,
)
from V10.src.models.registry import load_v10_checkpoint

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {dev}")

# 自动定位 v3 checkpoint 路径
v3_candidates = list((ROOT / "experiments/v10_selected_champion_r3_archive").glob("*.pt"))
v3_cp = v3_candidates[0] if v3_candidates else None
print(f"v3 checkpoint resolved: {v3_cp}")

datasets = {d.name: d for d in load_all_real_robots_v10(ROOT / "V8")}
ckpts = [
    ("ec_v4_het_s2 (M=160 Het)",   ROOT / "experiments/v10_selected_champion/ec_nreml_v4_het_m160_best_val.pt"),
    ("ec_v4_homo_s3 (M=160 Homo)", ROOT / "experiments/v10_rigorous_multiseed_5f2bc066/C1_m160_homo_s3/best_val.pt"),
]
if v3_cp is not None:
    ckpts.append(("ec_v3_homo (M=80 Homo)", v3_cp))

@torch.no_grad()
def extract_hp_and_ep(model, req):
    vreq = validate_request_v10(req)
    ops = build_physics_operators_v10(vreq, include_offaxis_18=True)
    diag = extract_neural_diagnostics_v10(ops)
    ep = prepare_quotient_workspace_v10(ops, diag).to(dev)
    gr, eb, phys = ep.gr, ep.eb, ep.phys
    task_ctx, _ = model.variogram_gat(gr, eb)
    hp = model.deep_kernel_net(gr, task_ctx)
    if model.use_heteroscedastic_noise:
        w_end, w_jnt, zt_mult = model.noise_net(gr, eb, task_ctx)
    else:
        w_end = torch.ones((phys.b,), dtype=torch.float64, device=dev)
        w_jnt = torch.ones((phys.b,), dtype=torch.float64, device=dev)
        zt_mult = torch.ones((phys.m_cond,), dtype=torch.float64, device=dev)
    return ep, hp, w_end

@torch.no_grad()
def solve_with_hp(model, ep, hp, w_end, *, orth_psi_mode: str = "none", disable_adj_op: bool = False, zero_mean_nyst: bool = False):
    gr, phys = ep.gr, ep.phys
    d_obs, y_tcp, xg_tcp, xe_tcp, q_g1 = build_tcp_obs_system(phys)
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

    n_nyst = 0
    if disable_adj_op:
        Psi_J, Phi_J_qry_left, delta_nyst_left = None, None, None
    else:
        Psi_J, Phi_J_qry_left, delta_nyst_left = model._build_adjoint_joint_operator_basis(
            gr=gr, phys=phys, K_ss_j=K_ss_j, K_qs_j=K_qs_j, k_qq_j=k_qq_j,
            Q_ch_jnt=hp["Q_ch_jnt"], eig_ch_jnt=hp["eig_ch_jnt"],
            eta_op_jnt=hp["eta_op_jnt"], eta_spec_band=hp["eta_spec_band"],
        )
        n_nyst = Psi_J.shape[-1] - 66
        if zero_mean_nyst:
            # 仅扣除关节空间 Nyström 特征的恒定零偏均值（不碰刚体连杆，仅剥离 6 个恒定关节零偏）
            # 重新构造零均值 F_sup / F_qry 推前即可，或等价地在关节函数空间扣除常数 1：
            # 对 Psi_nyst (b, d_obs, M_ind*6) 与 Phi_nyst (M_cfg, 6, M_ind*6)，先算出 F_sup 均值，
            # 这里直接对 (Psi_J, Phi_J_qry_left) 做仅针对 A_adj(q)*c (6 维零偏基) 的双侧一致投影！
            from V10.src.models.quotient_base import build_adjoint_tcp_mrad_torch
            A_tcp_sup, _ = build_adjoint_tcp_mrad_torch(phys)  # (b, d_obs, 6)
            A_sup_flat = A_tcp_sup.reshape(phys.b * d_obs, 6)
            A_qry_left = 1e-3 * phys.A_adj_qry_u               # (M_cfg, 6, 6)
            p_flat = Psi_J.reshape(phys.b * d_obs, -1)
            # C = argmin ||A_sup_flat C - p_flat||_2 (带极小岭防 3D 腕部轴奇异)
            AtA = A_sup_flat.T @ A_sup_flat + 1e-8 * torch.eye(6, dtype=torch.float64, device=dev)
            C_dq0 = torch.linalg.solve(AtA, A_sup_flat.T @ p_flat)  # (6, D_J)
            Psi_J = (p_flat - A_sup_flat @ C_dq0).view(phys.b, d_obs, -1)
            Phi_J_qry_left = Phi_J_qry_left - torch.einsum("mab,bk->mak", A_qry_left, C_dq0)

        if orth_psi_mode in ("z1", "z12"):
            # 严格双侧一致正交投影（保证 span(X_G, Psi_J) 总表达力零损失！）
            r_sel = phys.well_rank if orth_psi_mode == "z1" else phys.valid_rank
            if r_sel > 0:
                Xg_sel = xg_tcp[:, :, :r_sel].reshape(phys.b * d_obs, r_sel)
                # 唯一查询构型对应的 Phi_G_red_qry_u (M_cfg, 6, r_sel)
                # 找每个唯一查询构型的首次出现索引
                q_first = torch.zeros((phys.m_cfg,), dtype=torch.long, device=dev)
                seen = torch.zeros((phys.m_cfg,), dtype=torch.bool, device=dev)
                for mi in range(phys.m_cond):
                    ci = int(phys.query_indices[mi].item())
                    if not seen[ci]:
                        q_first[ci] = mi
                        seen[ci] = True
                Phi_g_u = phys.Phi_G_red_qry[q_first, :, :r_sel]  # (M_cfg, 6, r_sel)
                p_flat = Psi_J.reshape(phys.b * d_obs, -1)
                GtG = Xg_sel.T @ Xg_sel + 1e-10 * torch.eye(r_sel, dtype=torch.float64, device=dev)
                C_g = torch.linalg.solve(GtG, Xg_sel.T @ p_flat)  # (r_sel, D_J)
                Psi_J = (p_flat - Xg_sel @ C_g).view(phys.b, d_obs, -1)
                Phi_J_qry_left = Phi_J_qry_left - torch.einsum("mar,rk->mak", Phi_g_u, C_g)

    sol = _SpectralKroneckerREMLBlock.solve_domain(
        y_obs=y_tcp, X_G=xg_tcp, X_E=xe_tcp, well_rank=phys.well_rank,
        w_obs=w_end, u_inv=phys.sup_unique_inv, u_cnt=phys.u_cnt,
        K_ss=K_ss_e, K_qs=K_qs_e, k_qq_diag=k_qq_e, eta_r=eta_end_eff,
        L_e_ch=L_e_end, Q_ch=Q_ch_end, eig_ch=eig_ch_end,
        lam_g2=hp["lam_g2"], lam_e=hp["lam_e"],
        Psi_J=Psi_J, Phi_J_qry_left=Phi_J_qry_left,
        p_nom_qry_u_m=phys.p_nom_qry_u_m, delta_nyst_qry_left=delta_nyst_left,
    )
    s = phys.scale_work
    wr = phys.well_rank
    gamma = sol["gamma_G"]
    g_base = torch.einsum("qab,b->qa", phys.Phi_G_qry, phys.theta_G_init)
    g_z1_reml = s * torch.einsum("qak,k->qa", phys.Phi_G_red_qry[:, :, :wr], gamma[:wr]) if wr > 0 else torch.zeros_like(g_base)
    g_z2_reml = s * torch.einsum("qak,k->qa", phys.Phi_G_red_qry[:, :, wr:], gamma[wr:]) if phys.valid_rank > wr else torch.zeros_like(g_base)
    g_tot = g_base + g_z1_reml + g_z2_reml
    e_tot = s * torch.einsum("qak,k->qa", phys.Phi_E_bal_qry, sol["theta_E"])

    m_cfg = phys.m_cfg
    if d_obs == 6:
        r_tcp = sol["r_mean_cfg"]
    else:
        r_tcp = torch.zeros((m_cfg, 6), dtype=torch.float64, device=dev)
        r_tcp[:, :3] = sol["r_mean_cfg"]
    r_cart_left = s * tcp_bal_to_left_phys_torch(r_tcp, phys.p_nom_qry_u_m)[phys.query_indices]
    if sol["r_jnt_op_left"] is not None:
        r_op_left = s * sol["r_jnt_op_left"][phys.query_indices]
    else:
        r_op_left = torch.zeros_like(r_cart_left)
    r_tot = r_cart_left + r_op_left
    y_tot = g_tot + e_tot + r_tot

    # 精确拆解伴随核内部：Nyström (前 n_nyst 列) vs 66D 谱基 (后 66 列) 的各自贡献与与 Z1 的共线度
    collin_z1_nyst, collin_z1_spec = 0.0, 0.0
    if Psi_J is not None and orth_psi_mode == "none" and (not zero_mean_nyst) and wr > 0:
        p_nyst = Psi_J[:, :, :n_nyst].reshape(phys.b * d_obs, n_nyst)
        p_spec = Psi_J[:, :, n_nyst:].reshape(phys.b * d_obs, 66)
        u_n, s_n, _ = torch.linalg.svd(p_nyst, full_matrices=False)
        Q_n = u_n[:, s_n > (1e-3 * s_n[0])]
        u_s, s_s, _ = torch.linalg.svd(p_spec, full_matrices=False)
        Q_s = u_s[:, s_s > (1e-3 * s_s[0])]
        collin_z1_nyst = float(torch.linalg.svdvals(q_g1.T @ Q_n).max())
        collin_z1_spec = float(torch.linalg.svdvals(q_g1.T @ Q_s).max())

    return {
        "y": y_tot.cpu().numpy(), "g_tot": g_tot.cpu().numpy(),
        "g_base": g_base.cpu().numpy(), "g_z1_reml": g_z1_reml.cpu().numpy(),
        "g_z1_tot": (g_base + g_z1_reml).cpu().numpy(), "g_z2": g_z2_reml.cpu().numpy(),
        "e": e_tot.cpu().numpy(), "r_tot": r_tot.cpu().numpy(),
        "r_cart": r_cart_left.cpu().numpy(), "r_op": r_op_left.cpu().numpy(),
        "well_rank": wr, "valid_rank": phys.valid_rank, "scale_work": float(s),
        "collin_z1_nyst": collin_z1_nyst, "collin_z1_spec": collin_z1_spec,
        "psi_dim": 0 if Psi_J is None else int(Psi_J.shape[-1]),
    }

rms = lambda x: float(np.sqrt(np.mean(np.sum(x**2, -1))))
def corr_vec(a, b):
    af, bf = a.reshape(-1), b.reshape(-1)
    na, nb = np.linalg.norm(af), np.linalg.norm(bf)
    return 0.0 if (na < 1e-12 or nb < 1e-12) else float(np.dot(af, bf) / (na * nb))

for seq in ("KR300_SW1", "Ext_IPA_UR10_6D_Series_B", "R2700"):
    ds = datasets[seq]
    is_6d = ds.obs_rot_mats is not None
    xi_probe = _construct_orthogonal_joint_probe_v10(ds, target_pos_rms_mm=0.65, seed=3003)
    dT = chart_exp(xi_probe)
    obs_pos_inj = ds.obs_pos_m + (dT[:, :3, 3] + np.einsum("nij,nj->ni", dT[:, :3, :3] - np.eye(3)[None], ds.obs_pos_m))
    obs_rot_inj = np.einsum("nij,njk->nik", dT[:, :3, :3], ds.obs_rot_mats) if is_6d else None
    dR_true = 1000.0 * (obs_pos_inj - ds.obs_pos_m)
    folds = group_kfold_v10(ds.groups, k=5, seed=42)
    strata = ds.payload_kg if ds.payload_kg is not None else None
    pay_kg, pay_com = _resolve_mandatory_payload_v10(ds)
    sup_all, qry_idx = folds[0]
    sup_idx = subsample_iid_v10(sup_all, 256, seed=42 + 256, strata=strata)
    pn = ds.nominal_tcp_m[qry_idx, :3, 3]
    gt = dR_true[qry_idx]

    if is_6d:
        req0, _ = build_real_request_6d(ds, sup_idx, qry_idx, include_chain=True, include_load=True, payload_override_kg=pay_kg, payload_com_override_m=pay_com)
        req1, _ = build_real_request_6d(ds, sup_idx, qry_idx, include_chain=True, include_load=True, obs_pos_override_m=obs_pos_inj, obs_rot_override_mats=obs_rot_inj, payload_override_kg=pay_kg, payload_com_override_m=pay_com)
    else:
        req0, _ = build_real_request(ds, sup_idx, qry_idx, include_chain=True, include_load=True, payload_override_kg=pay_kg, payload_com_override_m=pay_com)
        req1, _ = build_real_request(ds, sup_idx, qry_idx, include_chain=True, include_load=True, obs_pos_override_m=obs_pos_inj, payload_override_kg=pay_kg, payload_com_override_m=pay_com)

    print(f"\n==========================================================================")
    print(f"FORENSIC ROOT-CAUSE: {seq} (6D={is_6d}, N_sup={len(sup_idx)}, gt_rms={rms(gt):.4f} mm)")
    print(f"==========================================================================")
    for tag, cp in ckpts:
        model, _ = load_v10_checkpoint(cp, device=dev)
        ep0, hp0, w0 = extract_hp_and_ep(model, req0)
        ep1, hp1, w1 = extract_hp_and_ep(model, req1)

        out0 = solve_with_hp(model, ep0, hp0, w0)
        out1 = solve_with_hp(model, ep1, hp1, w1)

        def proj(arr):
            return project_chart_to_pos_mm_v10(arr, pn)

        print(f"\n--- {tag} | Zone-1={out0['well_rank']}, Zone-2={out0['valid_rank']-out0['well_rank']}, Psi_dim={out0['psi_dim']} ---")
        print(f"  scale_work: {out0['scale_work']:.4f}->{out1['scale_work']:.4f} | max_cos(Nyst,Z1)={out0['collin_z1_nyst']:.4f}, max_cos(Spec66,Z1)={out0['collin_z1_spec']:.4f}")
        print(f"  HP drift  : lam_g2={float(hp0['lam_g2']):.5f}->{float(hp1['lam_g2']):.5f} | "
              f"eta_op={float(hp0['eta_op_jnt']):.3f}->{float(hp1['eta_op_jnt']):.3f} | "
              f"eta_end={float(hp0['eta_r_end']):.3f}->{float(hp1['eta_r_end']):.3f} | "
              f"spec={float(hp0['eta_spec_band'].mean()):.3f}->{float(hp1['eta_spec_band'].mean()):.3f} | "
              f"w_diff={float((w1-w0).abs().mean()/w0.mean()):.4f}")

        d_gtot = proj(out1["g_tot"] - out0["g_tot"])
        d_gbase = proj(out1["g_base"] - out0["g_base"])
        d_gz1r = proj(out1["g_z1_reml"] - out0["g_z1_reml"])
        d_gz1t = proj(out1["g_z1_tot"] - out0["g_z1_tot"])
        d_gz2 = proj(out1["g_z2"] - out0["g_z2"])
        d_e = proj(out1["e"] - out0["e"])
        d_rcart = proj(out1["r_cart"] - out0["r_cart"])
        d_rop = proj(out1["r_op"] - out0["r_op"])
        d_rtot = proj(out1["r_tot"] - out0["r_tot"])
        print(f"  [1. EXACT DECOMP of ACTUAL ΔG, ΔE, ΔR (mm)]")
        print(f"    ΔG_tot={rms(d_gtot):.4f}  ==>  Zone-1_total={rms(d_gz1t):.4f} (Pitman_init={rms(d_gbase):.4f}, Z1_REML={rms(d_gz1r):.4f})  |  Zone-2_REML={rms(d_gz2):.4f}")
        print(f"    ΔR_tot={rms(d_rtot):.4f}  ==>  R_cart={rms(d_rcart):.4f}  |  R_adjoint_op={rms(d_rop):.4f}  |  ΔE={rms(d_e):.4f}")
        print(f"    Cosine(ΔG_Z1, ΔR_op)={corr_vec(d_gz1t, d_rop):+.4f}  |  Cosine(ΔG_Z2, ΔR_op)={corr_vec(d_gz2, d_rop):+.4f}  |  Cosine(ΔG_tot, ΔR_tot)={corr_vec(d_gtot, d_rtot):+.4f}")

        def cf_mix(thaw_keys, thaw_w=False, **kw):
            h = {k: (hp1[k] if k in thaw_keys else hp0[k]) for k in hp0}
            w = w1 if thaw_w else w0
            o0 = out0 if not kw else solve_with_hp(model, ep0, hp0, w0, **kw)
            o1 = solve_with_hp(model, ep1, h, w, **kw)
            dy = proj(o1["y"] - o0["y"])
            dr = proj(o1["r_tot"] - o0["r_tot"])
            dg1 = proj(o1["g_z1_tot"] - o0["g_z1_tot"])
            dg2 = proj(o1["g_z2"] - o0["g_z2"])
            return score_delta_pos_rmse_mm(dy, gt), score_delta_pos_rmse_mm(dr, gt), rms(dg1), rms(dg2)

        print(f"  [2. COUNTERFACTUALS & 2-SIDED STRUCTURAL PROBES]")
        cfs = [
            ("CF0_FREEZE_ALL_HP (pure linear solver)", set(), False, {}),
            ("CF1_THAW_ONLY_lam_g2", {"lam_g2"}, False, {}),
            ("CF2_THAW_ONLY_eta_op+spec", {"eta_op_jnt", "eta_spec_band"}, False, {}),
            ("CF4_THAW_ONLY_noise_w_end", set(), True, {}),
            ("ACTUAL_FULL_HP1 (normal req1)", set(hp0.keys()), True, {}),
            ("PROBE_A: disable_adj_op (cart only)", set(), False, {"disable_adj_op": True}),
            ("PROBE_B: 2-sided strip 6D dq0 only", set(), False, {"zero_mean_nyst": True}),
            ("PROBE_C: 2-sided orth Psi to Z1 only", set(), False, {"orth_psi_mode": "z1"}),
            ("PROBE_D: 2-sided orth Psi to Z1+Z2", set(), False, {"orth_psi_mode": "z12"}),
        ]
        for cname, keys, tw, kw in cfs:
            ry, rr, g1, g2 = cf_mix(keys, tw, **kw)
            print(f"    {cname:40s}: RMSE(Δy)={ry:.4f} | RMSE(ΔR)={rr:.4f} | ΔG_Z1={g1:.4f} | ΔG_Z2={g2:.4f}")
PY