"""Train-Only Anchor Fitting & Coherent 3-Term Meta-Bayesian Trainer for MO-LGP (v8).

Fixes the legacy training-vs-evaluation NLL target mismatch:
- Legacy `aolgp_train.py` trained Block-NLL against `r_arr_true - r_mean_pred` while putting
  parameter epistemic variance into the covariance denominator!
- `train_v8.py` trains `differentiable_total_block_nll` on the EXACT total arrival residual
      e_total = (G_true + E_true + R_arr_true) - (G_hat + E_hat + mu_R_hat)
  against the exact total predictive covariance (GP_post + Universal-Kriging Epistemic + Sigma_rep
  + Sigma_disc + Latent-Load), 100% matching true predictive calibration!
- Clean 3-term objective (zero stitched ad-hoc regularizers):
      L_total = L_decomp(G, E, mu_R) + L_TotalBlockNLL(y_arr | D_S) + L_aleatoric(Sigma_rep).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import cholesky
from scipy.spatial.distance import pdist
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docs.geu_v5.geu_v5.physics import chart_log  # noqa: E402
from src.ger_v6.data_v6 import RecordV6  # noqa: E402
from src.ger_v8.data_v8 import ProductionV8  # noqa: E402
from src.models.ger_phyj.basis import GEOMETRY_DIM, build_basis  # noqa: E402
from src.models.ger_phyj.neural_basis import base_tip_basis, extract_chainless_features  # noqa: E402
from src.models.ger_phyj.robot_graph import extract_robot_graph  # noqa: E402
from src.models.ger_phyj.solver import matern32_ard  # noqa: E402
from src.models.ger_phyj_v6.phyj_v6 import compute_tcp_jacobian_and_map  # noqa: E402
from src.models.ger_phyj_v6.priors_v6 import _safe_scale  # noqa: E402
from src.models.ger_phyj_v6.train_v6 import (  # noqa: E402
    ALL_VIEWS_V6,
    DEFAULT_VIEW_PROBS_V6,
    PARTIAL_BUDGETS_V6,
    differentiable_field_kl,
)
from src.models.ger_v0.public import BUDGETS, Robot  # noqa: E402
from src.models.molgp_v8.model_v8 import MOLGPOutputV8, MOLGPv8  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Parallel Train-Only Anchor & Reference Scale Fitter for GER-v8
# ---------------------------------------------------------------------------
_FIT_DS_V8: ProductionV8 | None = None


def _init_fit_worker_v8(ds_root: str, manifest_path: str, report_dir: str) -> None:
    global _FIT_DS_V8
    _FIT_DS_V8 = ProductionV8(Path(ds_root), manifest_path=Path(manifest_path), report_dir=Path(report_dir))


def _process_train_record_v8(rec: RecordV6) -> dict:
    assert _FIT_DS_V8 is not None
    grid = _FIT_DS_V8.grid(rec, observations=False)
    truth = _FIT_DS_V8.train_labels(rec)
    robot = Robot.from_public(grid.robot)

    g = truth["G"]            # (400, 8, 6)
    e = truth["E"]            # (400, 8, 6)
    r = truth["R"]            # (400, 8, 3, 6)
    r_mean = truth["R_mean"]  # (400, 6)
    r_chol = truth["R_chol"]  # (400, 6, 6)

    ge_sq = np.r_[(g ** 2).mean(axis=(0, 1)), (e ** 2).mean(axis=(0, 1))]
    r_sq = (r ** 2).mean(axis=(0, 1, 2))
    rm_sq = (r_mean ** 2).mean(axis=0)
    r_cov_diag = np.einsum("nij,nij->ni", r_chol, r_chol).mean(axis=0)

    span = np.ptp(grid.robot["joint_limits_rad"]["value"], axis=1)
    dists = pdist((grid.q / span)[:120])

    nq, nl = g.shape[:2]
    q_rep = np.repeat(grid.q, nl, axis=0)
    m_rep = np.tile(grid.loads, nq)
    c_rep = np.tile(grid.com, (nq, 1))
    design, mode, _ = build_basis(robot, q_rep, m_rep, c_rep)
    assert design is not None and mode == "full"

    w_ax = np.array([1.0, 1.0, 1.0, 1000.0, 1000.0, 1000.0], dtype=np.float64)
    Bg = (design[:, :, :GEOMETRY_DIM] * w_ax[None, :, None]).reshape(-1, GEOMETRY_DIM)
    yg = (g.reshape(-1, 6) * w_ax[None, :]).reshape(-1)
    zg = np.linalg.solve(Bg.T @ Bg + 1e-4 * np.eye(GEOMETRY_DIM), Bg.T @ yg)

    Be = (design[:, :, GEOMETRY_DIM:] * w_ax[None, :, None]).reshape(-1, 6)
    ye = (e.reshape(-1, 6) * w_ax[None, :]).reshape(-1)
    ze = np.linalg.solve(Be.T @ Be + 1e-4 * np.eye(6), Be.T @ ye)
    z_inst = np.r_[zg, ze]

    g_fit = np.einsum("nab,b->na", design[:, :, :GEOMETRY_DIM], zg)
    e_fit = np.einsum("nab,b->na", design[:, :, GEOMETRY_DIM:], ze)
    g_res_sq = ((g.reshape(-1, 6) - g_fit) ** 2).mean(axis=0)
    e_res_sq = ((e.reshape(-1, 6) - e_fit) ** 2).mean(axis=0)

    return {
        "model": rec.model,
        "ge_sq": ge_sq,
        "r_sq": r_sq,
        "rm_sq": rm_sq,
        "r_cov_diag": r_cov_diag,
        "dists_q": np.quantile(dists, [1.0 / 3.0, 2.0 / 3.0]),
        "z_inst": z_inst,
        "g_res_sq": g_res_sq,
        "e_res_sq": e_res_sq,
    }


def fit_train_artifacts_v8(
    ds_root: Path,
    out_dir: Path,
    *,
    manifest_path: Path = ROOT / "configs/split_manifest_v6.json",
    report_dir: Path,
    workers: int = 32,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = ProductionV8(ds_root, manifest_path=manifest_path, report_dir=report_dir)
    train_recs = ds.records("Train")
    if len(train_recs) != 7420:
        raise ValueError(f"Expected 7,420 Train records in GER-v8, got {len(train_recs)}")

    seen_sigs = set()
    node_list, edge_list = [], []
    for rec in train_recs:
        if rec.signature not in seen_sigs:
            seen_sigs.add(rec.signature)
            robot = Robot.from_public(ds.assets[rec.signature])
            n, e = extract_robot_graph(robot)
            node_list.append(n)
            edge_list.append(e)
    nodes_all = np.concatenate(node_list, axis=0)
    edges_all = np.concatenate(edge_list, axis=0)
    graph_stats = {
        "node_center": nodes_all.mean(axis=0).tolist(),
        "node_scale": _safe_scale(nodes_all.std(axis=0), floor=1e-3).tolist(),
        "edge_center": edges_all.mean(axis=0).tolist(),
        "edge_scale": _safe_scale(edges_all.std(axis=0), floor=1e-3).tolist(),
    }

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_fit_worker_v8,
        initargs=(str(ds_root), str(manifest_path), str(report_dir)),
    ) as pool:
        results = list(pool.map(_process_train_record_v8, train_recs, chunksize=32))

    by_model: dict[str, list[dict]] = {}
    for item in results:
        by_model.setdefault(item["model"], []).append(item)

    ge_pooled = np.mean([np.mean([x["ge_sq"] for x in rows], axis=0) for rows in by_model.values()], axis=0)
    r_pooled = np.mean([np.mean([x["r_sq"] for x in rows], axis=0) for rows in by_model.values()], axis=0)
    rm_pooled = np.mean([np.mean([x["rm_sq"] for x in rows], axis=0) for rows in by_model.values()], axis=0)
    rcov_pooled = np.mean([np.mean([x["r_cov_diag"] for x in rows], axis=0) for rows in by_model.values()], axis=0)
    cuts = np.mean([np.mean([x["dists_q"] for x in rows], axis=0) for rows in by_model.values()], axis=0)

    reference = {
        "version": "8.0.0",
        "train_installations": len(train_recs),
        "train_models": len(by_model),
        "ge": np.sqrt(ge_pooled.reshape(4, 3).sum(axis=1)).tolist(),
        "r": np.sqrt(r_pooled.reshape(2, 3).sum(axis=1)).tolist(),
        "r_mean": np.sqrt(rm_pooled.reshape(2, 3).sum(axis=1)).tolist(),
        "axis": np.sqrt(r_pooled).tolist(),
        "r_mean_axis": np.sqrt(rm_pooled).tolist(),
        "r_arrival_axis": np.sqrt(rcov_pooled).tolist(),
        "cuts": cuts.tolist(),
    }

    z_all = np.stack([x["z_inst"] for x in results], axis=0)
    phys_mean = np.zeros(48, dtype=np.float64)
    phys_mean[GEOMETRY_DIM:] = np.maximum(z_all[:, GEOMETRY_DIM:].mean(axis=0), 1e-4)
    z_centered = z_all - phys_mean[None, :]
    cov_g = (z_centered[:, :GEOMETRY_DIM].T @ z_centered[:, :GEOMETRY_DIM]) / len(z_all)
    cov_g = 0.5 * (cov_g + cov_g.T) + 1e-6 * np.eye(GEOMETRY_DIM)
    cov_e = (z_centered[:, GEOMETRY_DIM:].T @ z_centered[:, GEOMETRY_DIM:]) / len(z_all)
    cov_e = 0.5 * (cov_e + cov_e.T) + 1e-6 * np.eye(6)
    phys_cov = np.zeros((48, 48), dtype=np.float64)
    phys_cov[:GEOMETRY_DIM, :GEOMETRY_DIM] = cov_g
    phys_cov[GEOMETRY_DIM:, GEOMETRY_DIM:] = cov_e
    phys_chol = cholesky(phys_cov, lower=True)

    g_res_var = np.mean([x["g_res_sq"] for x in results], axis=0)
    e_res_var = np.mean([x["e_res_sq"] for x in results], axis=0)

    (out_dir / "reference_v8.json").write_text(json.dumps(reference, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "graph_stats_v8.json").write_text(json.dumps(graph_stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(
        out_dir / "phys_anchor_v8.npz",
        phys_mean=phys_mean,
        phys_chol=phys_chol,
        phys_shared=g_res_var,
        phys_row=rcov_pooled + e_res_var,
        r_mean_sd=np.sqrt(rm_pooled),
        r_arrival_sd=np.sqrt(rcov_pooled),
        r_length=np.array([0.35, 0.40, 0.44, 0.48, 0.52, 0.58], dtype=np.float64),
    )
    return {"reference": reference, "graph_stats": graph_stats}


# ---------------------------------------------------------------------------
# 2. Fast Episode Loader & Coherent 3-Term Loss for MO-LGP (v8)
# ---------------------------------------------------------------------------
_LOADER_DS_V8: ProductionV8 | None = None


def _init_loader_worker_v8(ds_root: str, manifest_path: str, report_dir: str) -> None:
    torch.set_num_threads(1)
    global _LOADER_DS_V8
    _LOADER_DS_V8 = ProductionV8(Path(ds_root), manifest_path=Path(manifest_path), report_dir=Path(report_dir))


def _prepare_molgp_episode(job: tuple[RecordV6, int, str, int, int]) -> dict:
    assert _LOADER_DS_V8 is not None
    rec, fold, mode, budget, ep_seed = job
    rng = np.random.default_rng(ep_seed)
    grid = _LOADER_DS_V8.grid(rec, observations=True)
    truth = _LOADER_DS_V8.train_labels(rec)
    ep = _LOADER_DS_V8.episodes(rec, grid, repeats=1)[fold]

    sup_idx = ep.support[:budget]
    sq, sl, sk = sup_idx.T

    m_all = len(ep.configs)
    m_sub = min(96, m_all)
    sel_cfg_pos = np.sort(rng.choice(m_all, size=m_sub, replace=False))
    sel_q_ids = ep.configs[sel_cfg_pos]

    qry_q_list, qry_l_list, qry_cfg_inv, first_row_for_cfg = [], [], [], []
    for c_idx, q_id in enumerate(sel_q_ids):
        ls = rng.choice(len(grid.loads), size=2, replace=False)
        first_row_for_cfg.append(len(qry_q_list))
        for l_id in ls:
            qry_q_list.append(int(q_id))
            qry_l_list.append(int(l_id))
            qry_cfg_inv.append(c_idx)
    qq = np.array(qry_q_list, dtype=int)
    ql = np.array(qry_l_list, dtype=int)
    q_inv = np.array(qry_cfg_inv, dtype=int)
    first_rows = np.array(first_row_for_cfg, dtype=int)

    q_sup = grid.q[sq]
    q_qry = grid.q[qq]
    q_qry_u = grid.q[sel_q_ids]
    q_all = np.vstack((q_sup, q_qry))

    nom_sup = grid.nominal[sq, sl]
    nom_qry = grid.nominal[qq, ql]
    nom_all = np.concatenate((nom_sup, nom_qry), axis=0)
    act_sup = grid.actual[sq, sl, sk]

    g_true = truth["G"][qq, ql]
    e_true = truth["E"][qq, ql]
    r_mean_true = truth["R_mean"][sel_q_ids]
    r_chol_true = truth["R_chol"][sel_q_ids]
    # Exact realized total arrival on first_rows (independent repeat draw k_rand) for Total Block-NLL!
    k_rand = rng.integers(0, 3, size=m_sub)
    y_total_arr_cfg = truth["total"][qq[first_rows], ql[first_rows], k_rand]  # (m_sub, 6)

    robot_public = grid.robot_view(mode)
    robot = Robot.from_public(robot_public)
    has_load = mode not in ("no_load", "native")
    mass_all = np.concatenate((grid.loads[sl], grid.loads[ql])) if has_load else None
    com_all = np.vstack((grid.com[sl], grid.com[ql])) if has_load else None

    item = {
        "mode": mode,
        "robot": robot,
        "q_sup": q_sup,
        "q_qry": q_qry,
        "q_qry_unique": q_qry_u,
        "q_inv": q_inv,
        "first_rows": first_rows,
        "g_true": g_true,
        "e_true": e_true,
        "r_mean_true": r_mean_true,
        "r_chol_true": r_chol_true,
        "y_total_arr_cfg": y_total_arr_cfg,
    }

    if mode in ("no_physical", "native"):
        rating = float(robot.features[228]) if bool(robot.features[229]) else None
        rx_all, ls_all = extract_chainless_features(q_all, nom_all, mass_all, com_all, rating)
        item["row_x_all"] = rx_all
        item["load_scale_all"] = ls_all
        item["bt_basis_all"] = base_tip_basis(nom_all)
        item["y_obs"] = chart_log(act_sup @ np.linalg.inv(nom_sup))
        return item

    design_all, b_mode, e_unit_all = build_basis(robot, q_all, mass_all, com_all)
    n = len(sq)
    item["B_sup"] = design_all[:n]
    item["B_qry"] = design_all[n:]

    u_q_sup = np.unique(q_sup, axis=0)
    jm_s = compute_tcp_jacobian_and_map(robot, u_q_sup)
    if jm_s is not None:
        item["j_tcp_sup_u"], item["m_map_sup_u"] = jm_s
    jm_q = compute_tcp_jacobian_and_map(robot, q_qry_u)
    if jm_q is not None:
        item["j_tcp_qry"], item["m_map_qry"] = jm_q

    if mode == "no_orientation":
        item["y_pos_mm"] = 1000.0 * (act_sup[:, :3, 3] - nom_sup[:, :3, 3])
        item["p00_m"] = nom_sup[:, :3, 3]
    else:
        item["y_obs"] = chart_log(act_sup @ np.linalg.inv(nom_sup))
        if b_mode == "no_load":
            item["e_unit_sup"] = e_unit_all[:n]
            item["e_unit_qry"] = e_unit_all[n:]
            rx_all, ls_all = extract_chainless_features(q_all, nom_all, None, None, None)
            item["row_x_all"] = rx_all
            item["load_scale_all"] = ls_all
            item["bt_basis_all"] = base_tip_basis(nom_all)
    return item


def differentiable_total_block_nll(
    out: MOLGPOutputV8,
    X_qry_u: torch.Tensor,          # [M_cfg, 6]
    y_total_arr_cfg: torch.Tensor,  # [M_cfg, 6] exact realized total arrival on first_rows
    first_rows: torch.Tensor,       # [M_cfg] long row index per unique query config
    blk: torch.Tensor,              # [K] long block of unique config indices
    r_axis: torch.Tensor,           # [6]
) -> torch.Tensor:
    """Exact differentiable Multi-Site Total Block Joint NLL matching evaluation target 100%."""
    res = out.base
    K = len(blk)
    device = X_qry_u.device
    s_mean = res.r_scale_eff
    s_cov = res.r_scale_eff * res.gamma_gp
    rows_blk = first_rows[blk]  # [K]

    # 1. Cross-site Orthogonal GP Posterior Covariance [6*K, 6*K]
    K0_bb = matern32_ard(X_qry_u[blk], X_qry_u[blk], res.r_length, same=True)
    cov_phys = torch.zeros((6 * K, 6 * K), dtype=torch.float64, device=device)
    for a in range(6):
        if res.psi_qry is not None:
            psi_ab = res.psi_qry[a, blk, :]
            k_perp_ab = K0_bb - torch.matmul(psi_ab, psi_ab.transpose(-1, -2))
        else:
            k_perp_ab = K0_bb
        cov_phys[a::6, a::6] = (s_cov[a] * s_cov[a]) * k_perp_ab

    if res.full_axis_mode:
        red_blk = res.reduction[:, :, blk]
        for a in range(6):
            sub = red_blk[a]
            cov_phys[a::6, a::6] = cov_phys[a::6, a::6] - (s_cov[a] * s_cov[a]) * (sub.T @ sub)
    else:
        red_blk = (res.reduction[:, blk, :] * s_cov[None, None, :]).reshape(res.reduction.shape[0], 6 * K)
        cov_phys = cov_phys - (red_blk.T @ red_blk)

    # 2. Cross-site Universal-Kriging Cone-Consistent Parameter Epistemic Covariance!
    p_blk_T = res.P_qry[rows_blk].transpose(-1, -2)          # [K, d, 6]
    gp_sens_blk = res.gp_u_sens[:, blk, :].permute(1, 0, 2)  # [K, d, 6]
    j_epi_blk = torch.matmul(res.cone_u_root.unsqueeze(0), p_blk_T - gp_sens_blk) * res.gamma_gp[None, None, :]
    j_flat = j_epi_blk.permute(1, 0, 2).reshape(j_epi_blk.shape[1], 6 * K)         # [d, 6*K]
    cov_phys = cov_phys + torch.matmul(j_flat.transpose(0, 1), j_flat)

    # 3. Exact single-site diagonal blocks from out.pred_cov_cond[rows_blk] (includes rep_cov + disc + latent load)
    for i in range(K):
        sl = slice(6 * i, 6 * (i + 1))
        cov_phys[sl, sl] = out.pred_cov_cond[rows_blk[i]]

    cov_phys = 0.5 * (cov_phys + cov_phys.T)
    inv_axis = (1.0 / r_axis).repeat(K)
    cov_std = cov_phys * (inv_axis[:, None] * inv_axis[None, :])
    vals, vecs = torch.linalg.eigh(cov_std)
    cov_std_spd = torch.matmul(vecs * torch.clamp(vals, min=1e-7).unsqueeze(-2), vecs.transpose(-1, -2))
    L = torch.linalg.cholesky(0.5 * (cov_std_spd + cov_std_spd.T))

    y_hat_blk = res.g_hat[rows_blk] + res.e_hat[rows_blk] + (res.r_mean_norm[blk] * s_mean[None, :])
    diff_std = ((y_total_arr_cfg[blk] - y_hat_blk) / r_axis[None, :]).reshape(-1)
    w = torch.linalg.solve_triangular(L, diff_std[:, None], upper=False).squeeze(-1)
    logdet = 2.0 * torch.log(torch.diagonal(L)).sum()
    return 0.5 * ((w @ w + logdet) / (6 * K) + math.log(2.0 * math.pi))


def molgp_v8_episode_loss(
    model: MOLGPv8,
    item: dict,
    ref_tensors: dict[str, torch.Tensor],
    rng: np.random.Generator,
) -> tuple[torch.Tensor, dict[str, float]]:
    mode = item["mode"]
    eff_mode = "native" if (mode == "no_load" and model.ablation == "ab_no_latent_load_phys") else mode
    out = model.predict_tensors(
        robot=item["robot"],
        q_sup=item["q_sup"],
        q_qry=item["q_qry"],
        q_qry_unique=item["q_qry_unique"],
        qry_cfg_inv=item["q_inv"],
        mode=eff_mode,
        B_sup=item.get("B_sup"),
        B_qry=item.get("B_qry"),
        y_obs=item.get("y_obs"),
        y_pos_mm=item.get("y_pos_mm"),
        p00_m=item.get("p00_m"),
        e_unit_sup=item.get("e_unit_sup"),
        e_unit_qry=item.get("e_unit_qry"),
        row_x_all=item.get("row_x_all"),
        load_scale_all=item.get("load_scale_all"),
        bt_basis_all=item.get("bt_basis_all"),
        j_tcp_sup_u=item.get("j_tcp_sup_u"),
        m_map_sup_u=item.get("m_map_sup_u"),
        j_tcp_qry=item.get("j_tcp_qry"),
        m_map_qry=item.get("m_map_qry"),
    )
    res = out.base
    dev = model.device
    g_true = torch.as_tensor(item["g_true"], dtype=torch.float64, device=dev)
    e_true = torch.as_tensor(item["e_true"], dtype=torch.float64, device=dev)
    rm_true = torch.as_tensor(item["r_mean_true"], dtype=torch.float64, device=dev)
    rchol_true = torch.as_tensor(item["r_chol_true"], dtype=torch.float64, device=dev)
    y_arr_cfg = torch.as_tensor(item["y_total_arr_cfg"], dtype=torch.float64, device=dev)
    first_rows = torch.as_tensor(item["first_rows"], dtype=torch.long, device=dev)

    gt_s, gr_s, et_s, er_s = ref_tensors["ge"]
    rmt_s, rmr_s = ref_tensors["r_mean"]
    r_axis = ref_tensors["axis"]

    # Term 1: Canonical Multi-Source Decomposition Risk (G, E, mu_R)
    dg = res.g_hat - g_true
    de = res.e_hat - e_true
    loss_gt = (dg[:, :3] ** 2).sum(-1).mean() / (gt_s * gt_s)
    loss_gr = (dg[:, 3:] ** 2).sum(-1).mean() / (gr_s * gr_s)
    loss_et = (de[:, :3] ** 2).sum(-1).mean() / (et_s * et_s)
    loss_er = (de[:, 3:] ** 2).sum(-1).mean() / (er_s * er_s)

    rm_pred = res.r_mean_norm * res.r_scale_eff[None, :]
    drm = rm_pred - rm_true
    loss_rt = (drm[:, :3] ** 2).sum(-1).mean() / (rmt_s * rmt_s)
    loss_rr = (drm[:, 3:] ** 2).sum(-1).mean() / (rmr_s * rmr_s)

    # Term 2: Coherent Multi-Site Total Block Joint NLL
    M = len(item["q_qry_unique"])
    K = min(16, M)
    robot = item["robot"]
    span = np.ptp(np.asarray(robot.limits, dtype=np.float64), axis=1) if robot.limits is not None else np.full(6, 2.0 * np.pi)
    X_qry_u = torch.as_tensor(item["q_qry_unique"] / span[None, :], dtype=torch.float64, device=dev)
    blk_t = torch.as_tensor(rng.choice(M, size=K, replace=False), dtype=torch.long, device=dev)
    nll = differentiable_total_block_nll(out, X_qry_u, y_arr_cfg, first_rows, blk_t, r_axis)

    # Term 3: Pure Intrinsic Aleatoric Measure Consistency KL(N(0, Sigma_rep^*) || N(0, Sigma_rep_hat))
    zeros_k = torch.zeros((K, 6), dtype=torch.float64, device=dev)
    rep_kl = differentiable_field_kl(
        zeros_k, rchol_true[blk_t], zeros_k, out.rep_cov_qry_cfg[blk_t], ref_tensors["r_arrival_axis"]
    )

    w_e = 1.0 if eff_mode in ("no_load", "native") else (2.5 if eff_mode == "no_physical" else 3.5)
    loss_decomp = 2.5 * (loss_gt + loss_gr) + w_e * (loss_et + loss_er) + 1.0 * (loss_rt + loss_rr)
    total = loss_decomp + 1.2 * nll + 0.25 * rep_kl

    return total, {
        "loss": float(total.detach().item()),
        "G_t2": float(loss_gt.detach().item()),
        "G_r2": float(loss_gr.detach().item()),
        "E_t2": float(loss_et.detach().item()),
        "E_r2": float(loss_er.detach().item()),
        "R_t2": float(loss_rt.detach().item()),
        "R_r2": float(loss_rr.detach().item()),
        "nll": float(nll.detach().item()),
        "rep_kl": float(rep_kl.detach().item()),
    }


def train_molgp_v8(
    model: MOLGPv8,
    ds_root: Path,
    manifest_path: Path,
    report_dir: Path,
    reference: dict,
    output_dir: Path,
    *,
    epochs: int = 8,
    batch_size: int = 8,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-3,
    seed: int = 17,
    loader_workers: int = 8,
    samples_per_epoch: int | None = None,
    views: tuple[str, ...] = ALL_VIEWS_V6,
    view_probs: tuple[float, ...] = DEFAULT_VIEW_PROBS_V6,
    epoch_callback=None,
) -> list[dict]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ds = ProductionV8(ds_root, manifest_path=manifest_path, report_dir=report_dir)
    train_recs = ds.records("Train")

    dev = model.device
    ref_tensors = {
        "ge": torch.tensor(reference["ge"], dtype=torch.float64, device=dev),
        "r_mean": torch.tensor(reference.get("r_mean", reference["r"]), dtype=torch.float64, device=dev),
        "axis": torch.tensor(reference["axis"], dtype=torch.float64, device=dev),
        "r_arrival_axis": torch.tensor(reference["r_arrival_axis"], dtype=torch.float64, device=dev),
    }

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n_ep_items = len(train_recs) if samples_per_epoch is None else min(samples_per_epoch, len(train_recs))
    total_steps = max(1, (n_ep_items // batch_size) * epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.05)

    probs = np.asarray(view_probs, dtype=float)
    probs /= probs.sum()

    history = []
    with ProcessPoolExecutor(
        max_workers=loader_workers,
        initializer=_init_loader_worker_v8,
        initargs=(str(ds_root), str(manifest_path), str(report_dir)),
    ) as pool:
        for ep_idx in range(1, epochs + 1):
            t0 = time.perf_counter()
            rng = np.random.default_rng(seed * 1000 + ep_idx)
            perm = rng.permutation(len(train_recs))[:n_ep_items]

            jobs = []
            for rec_i in perm:
                mode = str(rng.choice(views, p=probs))
                fold = int(rng.integers(0, 2))
                b_choices = PARTIAL_BUDGETS_V6 if mode in ("no_orientation", "no_load") else BUDGETS
                budget = int(rng.choice(b_choices))
                jobs.append((train_recs[int(rec_i)], fold, mode, budget, int(rng.integers(2**31))))

            model.train()
            optimizer.zero_grad(set_to_none=True)
            acc_count = 0
            ok_count = 0
            skip_count = 0
            keys = ("loss", "G_t2", "G_r2", "E_t2", "E_r2", "R_t2", "R_r2", "nll", "rep_kl")
            sums = {k: 0.0 for k in keys}

            for item in pool.map(_prepare_molgp_episode, jobs, chunksize=16):
                try:
                    loss, stats = molgp_v8_episode_loss(model, item, ref_tensors, rng)
                    if not torch.isfinite(loss):
                        skip_count += 1
                        continue
                    (loss / float(batch_size)).backward()
                    acc_count += 1
                    ok_count += 1
                    for k in keys:
                        sums[k] += stats[k]
                except RuntimeError:
                    skip_count += 1
                    optimizer.zero_grad(set_to_none=True)
                    acc_count = 0
                    continue

                if acc_count >= batch_size:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    acc_count = 0

            if acc_count > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            model.eval()
            denom = max(ok_count, 1)
            avgs = {k: v / denom for k, v in sums.items()}
            dt_m = (time.perf_counter() - t0) / 60.0
            print(
                f"[MO-LGP ep={ep_idx:02d}/{epochs}] {dt_m:.2f}m ok={ok_count} skip={skip_count} | "
                f"loss={avgs['loss']:.4f} G=({avgs['G_t2']:.3f},{avgs['G_r2']:.3f}) "
                f"E=({avgs['E_t2']:.3f},{avgs['E_r2']:.3f}) R=({avgs['R_t2']:.3f},{avgs['R_r2']:.3f}) "
                f"nll={avgs['nll']:.4f} repKL={avgs['rep_kl']:.4f}",
                flush=True,
            )
            ckpt_path = output_dir / f"epoch_{ep_idx:02d}.pt"
            model.save_checkpoint(ckpt_path, extra={"epoch": ep_idx, "train_metrics": avgs})
            cb_res = epoch_callback(ep_idx, ckpt_path) if epoch_callback is not None else None
            history.append({
                "epoch": ep_idx,
                "minutes": dt_m,
                "ok": ok_count,
                "skip": skip_count,
                "train": avgs,
                "val_monitor": cb_res,
            })
    return history
