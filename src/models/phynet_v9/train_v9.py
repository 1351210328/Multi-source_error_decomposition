"""Train-Only Artifact Fitting & End-to-End Physics-Informed Neural Trainer for PhyNet-GER (v9).

Key design focused strictly on real-world performance & main metrics:
1. Train episodes focus 100% on realistic known-chain industrial views ('full', 'no_orientation', 'no_load')
   with strong coverage of practical small-to-medium calibration budgets (16, 32, 64, 128, 256) PLUS
   hybrid (fast light-load + few-shot heavy-load) calibration episodes so the Support-Context Encoder
   masters few-shot & multi-load real-world adaptation.
2. Clean, coherent 3-term differentiable loss:
   L = L_decomp(G, E, R_mean) + L_NLL(y_arr | D_S; both 6D block & 3D TCP position) + L_aleat(Sigma_rep).
3. Also includes a clean trainer for the `DeepMLPV9` pure neural network baseline on identical data.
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
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docs.geu_v5.geu_v5.physics import chart_log  # noqa: E402
from src.ger_v6.data_v6 import RecordV6  # noqa: E402
from src.ger_v9.data_v9 import (  # noqa: E402
    HEAVY_LOAD_INDICES,
    LIGHT_LOAD_INDICES,
    ProductionV9,
    REALISTIC_VIEWS_V9,
)
from src.models.ger_phyj.neural_basis import extract_chainless_features  # noqa: E402
from src.models.ger_phyj_v6.phyj_v6 import compute_tcp_jacobian_and_map  # noqa: E402
from src.models.ger_phyj_v6.train_v6 import differentiable_field_kl  # noqa: E402
from src.models.ger_v0.public import Robot  # noqa: E402
from src.models.molgp_v8.train_v8 import fit_train_artifacts_v8  # noqa: E402
from src.models.phynet_v9.baselines_v9 import DeepMLPV9  # noqa: E402
from src.models.phynet_v9.model_v9 import (  # noqa: E402
    PhyNetGERv9,
    PhyNetSolveResultV9,
    _pos_obs_jacobian_torch,
)
from src.models.phynet_v9.physics_features_v9 import extract_mechanical_features_v9  # noqa: E402

TRAIN_BUDGETS_V9 = (16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
DEFAULT_VIEW_PROBS_V9 = (0.42, 0.36, 0.22)  # ('full', 'no_orientation', 'no_load')


def fit_train_artifacts_v9(
    ds_root: Path,
    out_dir: Path,
    *,
    manifest_path: Path = ROOT / "configs/split_manifest_v6.json",
    report_dir: Path,
    workers: int = 32,
) -> dict:
    """Fit Train-only reference & physical anchor artifacts and write v9-named copies."""
    out_dir = Path(out_dir)
    res = fit_train_artifacts_v8(
        ds_root, out_dir, manifest_path=manifest_path, report_dir=report_dir, workers=workers
    )
    for src_n, dst_n in [
        ("reference_v8.json", "reference_v9.json"),
        ("graph_stats_v8.json", "graph_stats_v9.json"),
        ("phys_anchor_v8.npz", "phys_anchor_v9.npz"),
    ]:
        (out_dir / dst_n).write_bytes((out_dir / src_n).read_bytes())
    return res


_LOADER_DS_V9: ProductionV9 | None = None


def _init_loader_worker_v9(ds_root: str, manifest_path: str, report_dir: str) -> None:
    torch.set_num_threads(1)
    global _LOADER_DS_V9
    _LOADER_DS_V9 = ProductionV9(Path(ds_root), manifest_path=Path(manifest_path), report_dir=Path(report_dir))


def _prepare_phynet_episode(job: tuple[RecordV6, int, str, int, bool, int]) -> dict:
    assert _LOADER_DS_V9 is not None
    rec, fold, mode, budget, use_hybrid_heavy, ep_seed = job
    rng = np.random.default_rng(ep_seed)
    grid = _LOADER_DS_V9.grid(rec, observations=True)
    truth = _LOADER_DS_V9.train_labels(rec)
    ep = _LOADER_DS_V9.episodes(rec, grid, repeats=1)[fold]

    has_load = (mode != "no_load")
    if use_hybrid_heavy and has_load:
        # Realistic hybrid calibration: fast light-load points + few-shot target heavy-load points
        sup_q_u = list(dict.fromkeys(int(qi) for qi, _, _ in ep.support))
        l_pool = [(qi, li, 0) for qi in sup_q_u for li in LIGHT_LOAD_INDICES]
        h_pool = [(qi, li, 0) for qi in sup_q_u for li in HEAVY_LOAD_INDICES]
        n_h = int(rng.choice([4, 8, 16, 24]))
        n_l = min(max(budget - n_h, 16), len(l_pool))
        sel_l = [l_pool[i] for i in rng.choice(len(l_pool), size=n_l, replace=False)]
        sel_h = [h_pool[i] for i in rng.choice(len(h_pool), size=min(n_h, len(h_pool)), replace=False)]
        sup_idx = np.array(sel_l + sel_h, dtype=int)
    else:
        sup_idx = ep.support[:budget]
    sq, sl, sk = sup_idx.T

    m_all = len(ep.configs)
    m_sub = min(80, m_all)
    sel_cfg_pos = np.sort(rng.choice(m_all, size=m_sub, replace=False))
    sel_q_ids = ep.configs[sel_cfg_pos]

    qry_q_list, qry_l_list, qry_cfg_inv, first_row_for_cfg = [], [], [], []
    load_choices = HEAVY_LOAD_INDICES if (use_hybrid_heavy and has_load) else tuple(range(len(grid.loads)))
    for c_idx, q_id in enumerate(sel_q_ids):
        ls = rng.choice(load_choices, size=min(2, len(load_choices)), replace=False)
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
    act_sup = grid.actual[sq, sl, sk]

    g_true = truth["G"][qq, ql]
    e_true = truth["E"][qq, ql]
    r_mean_true = truth["R_mean"][sel_q_ids]
    r_chol_true = truth["R_chol"][sel_q_ids]
    k_rand = rng.integers(0, 3, size=m_sub)
    y_total_arr_cfg = truth["total"][qq[first_rows], ql[first_rows], k_rand]

    robot_public = grid.robot_view(mode)
    robot = Robot.from_public(robot_public)
    mass_all = np.concatenate((grid.loads[sl], grid.loads[ql])) if has_load else None
    com_all = np.vstack((grid.com[sl], grid.com[ql])) if has_load else None

    mf_all = extract_mechanical_features_v9(robot, q_all, mass_all, com_all)
    u_q_sup = np.unique(q_sup, axis=0)
    jm_s = compute_tcp_jacobian_and_map(robot, u_q_sup)
    jm_q = compute_tcp_jacobian_and_map(robot, q_qry_u)

    y_obs = None if mode == "no_orientation" else chart_log(act_sup @ np.linalg.inv(nom_sup))
    y_pos_mm = 1000.0 * (act_sup[:, :3, 3] - nom_sup[:, :3, 3]) if mode == "no_orientation" else None

    rating = float(robot.features[228]) if bool(robot.features[229]) else None
    rx_all, _ = extract_chainless_features(q_all, np.concatenate((nom_sup, nom_qry), axis=0), mass_all, com_all, rating)

    return {
        "mode": mode,
        "robot": robot,
        "q_sup": q_sup,
        "q_qry": q_qry,
        "q_qry_unique": q_qry_u,
        "q_inv": q_inv,
        "first_rows": first_rows,
        "p00_sup_m": nom_sup[:, :3, 3],
        "p00_qry_u_m": nom_qry[first_rows, :3, 3],
        "p00_qry_cond_m": nom_qry[:, :3, 3],
        "mf_all": mf_all,
        "y_obs": y_obs,
        "y_pos_mm": y_pos_mm,
        "j_tcp_sup_u": None if jm_s is None else jm_s[0],
        "m_map_sup_u": None if jm_s is None else jm_s[1],
        "j_tcp_qry_u": None if jm_q is None else jm_q[0],
        "m_map_qry_u": None if jm_q is None else jm_q[1],
        "g_true": g_true,
        "e_true": e_true,
        "r_mean_true": r_mean_true,
        "r_chol_true": r_chol_true,
        "y_total_arr_cfg": y_total_arr_cfg,
        "y_total_arr_cond": truth["total"][qq, ql, rng.integers(0, 3, size=len(qq))],
        "rx_sup": rx_all[:len(sq)],
        "rx_qry": rx_all[len(sq):],
    }


def _differentiable_block_nll_v9(
    res: PhyNetSolveResultV9,
    pred_cov_cond: torch.Tensor,
    y_total_arr_cfg: torch.Tensor,
    first_rows: torch.Tensor,
    blk: torch.Tensor,
    r_axis: torch.Tensor,
) -> torch.Tensor:
    assert res.K_qq is not None
    K = len(blk)
    device = pred_cov_cond.device
    s_cov = res.r_scale * res.gamma_gp
    rows_blk = first_rows[blk]

    k_bb = res.K_qq[blk][:, blk]
    cov_k6 = k_bb[:, :, None, None] * torch.diag(s_cov * s_cov)[None, None, :, :]
    cov_phys = cov_k6.permute(0, 2, 1, 3).reshape(6 * K, 6 * K)

    red_blk = (res.reduction[:, blk, :] * s_cov[None, None, :]).reshape(res.reduction.shape[0], 6 * K)
    cov_phys = cov_phys - (red_blk.T @ red_blk)

    p_blk_T = res.P_qry[rows_blk].transpose(-1, -2)
    gp_sens_blk = res.gp_u_sens[:, blk, :].permute(1, 0, 2)
    j_epi_blk = torch.matmul(res.inv_root.unsqueeze(0), p_blk_T - gp_sens_blk) * res.gamma_gp[None, None, :]
    j_flat = j_epi_blk.permute(1, 0, 2).reshape(j_epi_blk.shape[1], 6 * K)
    cov_phys = cov_phys + torch.matmul(j_flat.transpose(0, 1), j_flat)

    blk_mask = torch.kron(
        torch.eye(K, dtype=torch.float64, device=device),
        torch.ones((6, 6), dtype=torch.float64, device=device),
    )
    diag_blks = torch.block_diag(*[pred_cov_cond[rows_blk[i]] for i in range(K)])
    cov_phys = cov_phys * (1.0 - blk_mask) + diag_blks

    cov_phys = 0.5 * (cov_phys + cov_phys.T)
    inv_axis = (1.0 / r_axis).repeat(K)
    cov_std = cov_phys * (inv_axis[:, None] * inv_axis[None, :])
    vals, vecs = torch.linalg.eigh(cov_std)
    cov_spd = torch.matmul(vecs * torch.clamp(vals, min=1e-7).unsqueeze(-2), vecs.transpose(-1, -2))
    L = torch.linalg.cholesky(0.5 * (cov_spd + cov_spd.T))

    y_hat_blk = res.g_hat[rows_blk] + res.e_hat[rows_blk] + res.r_mean[blk]
    diff_std = ((y_total_arr_cfg[blk] - y_hat_blk) / r_axis[None, :]).reshape(-1)
    w = torch.linalg.solve_triangular(L, diff_std[:, None], upper=False).squeeze(-1)
    logdet = 2.0 * torch.log(torch.diagonal(L)).sum()
    return 0.5 * ((w @ w + logdet) / (6 * K) + math.log(2.0 * math.pi))


def phynet_v9_episode_loss(
    model: PhyNetGERv9,
    item: dict,
    ref_tensors: dict[str, torch.Tensor],
    rng: np.random.Generator,
) -> tuple[torch.Tensor, dict[str, float]]:
    dev = model.device
    res, pred_cov_cond, rep_cov_qry_cfg, _ = model.forward_episode(
        robot=item["robot"],
        q_sup=item["q_sup"],
        q_qry=item["q_qry"],
        q_qry_unique=item["q_qry_unique"],
        qry_cfg_inv=item["q_inv"],
        p00_sup_m=item["p00_sup_m"],
        p00_qry_u_m=item["p00_qry_u_m"],
        mf_all=item["mf_all"],
        y_obs=item["y_obs"],
        y_pos_mm=item["y_pos_mm"],
        j_tcp_sup_u=item["j_tcp_sup_u"],
        m_map_sup_u=item["m_map_sup_u"],
        j_tcp_qry_u=item["j_tcp_qry_u"],
        m_map_qry_u=item["m_map_qry_u"],
        need_k_qq=True,
    )

    g_true = torch.as_tensor(item["g_true"], dtype=torch.float64, device=dev)
    e_true = torch.as_tensor(item["e_true"], dtype=torch.float64, device=dev)
    rm_true = torch.as_tensor(item["r_mean_true"], dtype=torch.float64, device=dev)
    rchol_true = torch.as_tensor(item["r_chol_true"], dtype=torch.float64, device=dev)
    y_arr_cfg = torch.as_tensor(item["y_total_arr_cfg"], dtype=torch.float64, device=dev)
    first_rows = torch.as_tensor(item["first_rows"], dtype=torch.long, device=dev)

    gt_s, gr_s, et_s, er_s = ref_tensors["ge"]
    rmt_s, rmr_s = ref_tensors["r_mean"]
    r_axis = ref_tensors["axis"]

    # 1. Multi-source physical decomposition loss (G, E, R_mean) + direct total compensation MSE
    dg = res.g_hat - g_true
    de = res.e_hat - e_true
    drm = res.r_mean - rm_true
    loss_gt = (dg[:, :3] ** 2).sum(-1).mean() / (gt_s * gt_s)
    loss_gr = (dg[:, 3:] ** 2).sum(-1).mean() / (gr_s * gr_s)
    loss_et = (de[:, :3] ** 2).sum(-1).mean() / (et_s * et_s)
    loss_er = (de[:, 3:] ** 2).sum(-1).mean() / (er_s * er_s)
    loss_rt = (drm[:, :3] ** 2).sum(-1).mean() / (rmt_s * rmt_s)
    loss_rr = (drm[:, 3:] ** 2).sum(-1).mean() / (rmr_s * rmr_s)

    # Direct observable 3D TCP position MSE (mm^2) ensuring primary accuracy metric is razor-sharp!
    p00_c = torch.as_tensor(item["p00_qry_cond_m"], dtype=torch.float64, device=dev)
    H_c = _pos_obs_jacobian_torch(p00_c)
    q_inv_t = torch.as_tensor(item["q_inv"], dtype=torch.long, device=dev)
    y_hat_cond = res.g_hat + res.e_hat + res.r_mean[q_inv_t]
    y_arr_cond = torch.as_tensor(item["y_total_arr_cond"], dtype=torch.float64, device=dev)
    dp_mm = torch.matmul(H_c, (y_arr_cond - y_hat_cond).unsqueeze(-1)).squeeze(-1)
    pos_mse_mm2 = (dp_mm ** 2).sum(-1).mean()

    # 2. Total Joint Block NLL
    M = len(item["q_qry_unique"])
    K = min(16, M)
    blk_t = torch.as_tensor(rng.choice(M, size=K, replace=False), dtype=torch.long, device=dev)
    nll = _differentiable_block_nll_v9(res, pred_cov_cond, y_arr_cfg, first_rows, blk_t, r_axis)

    # 3. Pure intrinsic aleatoric repeatability KL
    zeros_k = torch.zeros((K, 6), dtype=torch.float64, device=dev)
    rep_kl = differentiable_field_kl(
        zeros_k, rchol_true[blk_t], zeros_k, rep_cov_qry_cfg[blk_t], ref_tensors["r_arrival_axis"]
    )

    mode = item["mode"]
    w_e = 1.2 if mode == "no_load" else 3.2
    w_g_rot = 0.8 if mode == "no_orientation" else 2.5
    loss_decomp = (
        2.5 * loss_gt + w_g_rot * loss_gr
        + w_e * (loss_et + loss_er)
        + 1.6 * loss_rt + 1.0 * loss_rr
        + 1.5 * pos_mse_mm2
    )
    total = loss_decomp + 1.1 * nll + 0.25 * rep_kl

    return total, {
        "loss": float(total.detach().item()),
        "pos_rmse": float(math.sqrt(max(pos_mse_mm2.detach().item(), 0.0))),
        "G_t2": float(loss_gt.detach().item()),
        "E_t2": float(loss_et.detach().item()),
        "R_t2": float(loss_rt.detach().item()),
        "R_r2": float(loss_rr.detach().item()),
        "nll": float(nll.detach().item()),
        "rep_kl": float(rep_kl.detach().item()),
    }


def train_phynet_v9(
    model: PhyNetGERv9,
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
    loader_workers: int = 10,
    samples_per_epoch: int | None = None,
    views: tuple[str, ...] = REALISTIC_VIEWS_V9,
    view_probs: tuple[float, ...] = DEFAULT_VIEW_PROBS_V9,
    epoch_callback=None,
) -> list[dict]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ds = ProductionV9(ds_root, manifest_path=manifest_path, report_dir=report_dir)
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
        initializer=_init_loader_worker_v9,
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
                budget = int(rng.choice(TRAIN_BUDGETS_V9))
                use_hybrid = bool(mode != "no_load" and budget >= 48 and rng.random() < 0.22)
                jobs.append((train_recs[int(rec_i)], fold, mode, budget, use_hybrid, int(rng.integers(2**31))))

            model.train()
            optimizer.zero_grad(set_to_none=True)
            acc_count = 0
            ok_count = 0
            skip_count = 0
            keys = ("loss", "pos_rmse", "G_t2", "E_t2", "R_t2", "R_r2", "nll", "rep_kl")
            sums = {k: 0.0 for k in keys}

            for item in pool.map(_prepare_phynet_episode, jobs, chunksize=16):
                try:
                    loss, stats = phynet_v9_episode_loss(model, item, ref_tensors, rng)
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
                f"[PhyNet-v9 ep={ep_idx:02d}/{epochs}] {dt_m:.2f}m ok={ok_count} skip={skip_count} | "
                f"loss={avgs['loss']:.4f} pos={avgs['pos_rmse']:.3f}mm "
                f"G={avgs['G_t2']:.3f} E={avgs['E_t2']:.3f} R=({avgs['R_t2']:.3f},{avgs['R_r2']:.3f}) "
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


def train_deep_mlp_v9(
    model: DeepMLPV9,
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
    loader_workers: int = 10,
    samples_per_epoch: int | None = None,
    epoch_callback=None,
) -> list[dict]:
    """Train source-agnostic DeepMLPV9 baseline under identical episode budget & dataset."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ds = ProductionV9(ds_root, manifest_path=manifest_path, report_dir=report_dir)
    train_recs = ds.records("Train")
    dev = model.device
    r_axis = torch.tensor(reference["axis"], dtype=torch.float64, device=dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n_ep_items = len(train_recs) if samples_per_epoch is None else min(samples_per_epoch, len(train_recs))
    total_steps = max(1, (n_ep_items // batch_size) * epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.05)
    probs = np.asarray(DEFAULT_VIEW_PROBS_V9, dtype=float)
    probs /= probs.sum()

    history = []
    with ProcessPoolExecutor(
        max_workers=loader_workers,
        initializer=_init_loader_worker_v9,
        initargs=(str(ds_root), str(manifest_path), str(report_dir)),
    ) as pool:
        for ep_idx in range(1, epochs + 1):
            t0 = time.perf_counter()
            rng = np.random.default_rng(seed * 1000 + 500 + ep_idx)
            perm = rng.permutation(len(train_recs))[:n_ep_items]
            jobs = [
                (
                    train_recs[int(ri)],
                    int(rng.integers(0, 2)),
                    str(rng.choice(REALISTIC_VIEWS_V9, p=probs)),
                    int(rng.choice(TRAIN_BUDGETS_V9)),
                    False,
                    int(rng.integers(2**31)),
                )
                for ri in perm
            ]
            model.train()
            optimizer.zero_grad(set_to_none=True)
            acc = 0
            ok = 0
            loss_sum = 0.0
            for item in pool.map(_prepare_phynet_episode, jobs, chunksize=16):
                has_rot = (item["y_obs"] is not None)
                y_sup_6 = np.zeros((len(item["q_sup"]), 6), dtype=np.float64)
                if has_rot:
                    y_sup_6[:] = item["y_obs"]
                else:
                    y_sup_6[:, :3] = item["y_pos_mm"]

                mean, sd = model.forward_arrays(
                    torch.as_tensor(item["rx_sup"], dtype=torch.float32, device=dev),
                    torch.as_tensor(y_sup_6, dtype=torch.float64, device=dev),
                    has_rot,
                    torch.as_tensor(item["rx_qry"], dtype=torch.float32, device=dev),
                )
                y_true = torch.as_tensor(item["y_total_arr_cond"], dtype=torch.float64, device=dev)
                diff = (y_true - mean) / r_axis[None, :]
                sd_std = sd / r_axis[None, :]
                nll = 0.5 * ((diff / sd_std) ** 2 + 2.0 * torch.log(sd_std) + math.log(2.0 * math.pi)).mean()
                mse = (diff ** 2).mean()
                loss = 2.0 * mse + nll
                if not torch.isfinite(loss):
                    continue
                (loss / float(batch_size)).backward()
                acc += 1
                ok += 1
                loss_sum += float(loss.detach().item())
                if acc >= batch_size:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    acc = 0
            if acc > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            model.eval()
            avg_l = loss_sum / max(ok, 1)
            dt_m = (time.perf_counter() - t0) / 60.0
            print(f"[DeepMLP-v9 ep={ep_idx:02d}/{epochs}] {dt_m:.2f}m ok={ok} loss={avg_l:.4f}", flush=True)
            ckpt_path = output_dir / f"epoch_{ep_idx:02d}.pt"
            model.save_checkpoint(ckpt_path, extra={"epoch": ep_idx, "loss": avg_l})
            cb_res = epoch_callback(ep_idx, ckpt_path) if epoch_callback is not None else None
            history.append({"epoch": ep_idx, "minutes": dt_m, "loss": avg_l, "val_monitor": cb_res})
    return history
