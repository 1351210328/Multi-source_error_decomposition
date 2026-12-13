"""GPU-Accelerated End-to-End Meta-Bayesian Trainer for AO-LGP (v7).

Minimizes the unified Meta-Bayesian Variational / Composite Risk over Train (7,420 installations):
  L_total = L_{decomp}(G, E, R_mean) + L_{Block-NLL}(K_perp, Sigma_rep)
          + alpha_KL * KL(P_{R|q}^* || P_{R|q,D_S}) + beta_PAC * KL(Q_psi(theta | G_M) || P_0).
Strictly uses Validation (2,120) for model selection and never accesses Test-ID or Test-OOD.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from concurrent.futures import ProcessPoolExecutor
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
from src.ger_v6.data_v6 import ProductionV6, RecordV6  # noqa: E402
from src.models.ger_aolgp_v7.aolgp_model import AOLGPOutputV7, AOLGPv7  # noqa: E402
from src.models.ger_phyj.basis import build_basis  # noqa: E402
from src.models.ger_phyj.neural_basis import base_tip_basis, extract_chainless_features  # noqa: E402
from src.models.ger_phyj.solver import matern32_ard  # noqa: E402
from src.models.ger_phyj_v6.phyj_v6 import compute_tcp_jacobian_and_map  # noqa: E402
from src.models.ger_phyj_v6.train_v6 import (  # noqa: E402
    ALL_VIEWS_V6,
    DEFAULT_VIEW_PROBS_V6,
    PARTIAL_BUDGETS_V6,
    differentiable_field_kl,
)
from src.models.ger_v0.public import BUDGETS, Robot  # noqa: E402

_LOADER_DS_V7: ProductionV6 | None = None


def _init_loader_worker_v7(ds_root: str, manifest_path: str, report_dir: str) -> None:
    torch.set_num_threads(1)
    global _LOADER_DS_V7
    _LOADER_DS_V7 = ProductionV6(
        Path(ds_root),
        manifest_path=Path(manifest_path),
        report_dir=Path(report_dir),
    )


def _prepare_aolgp_episode(job: tuple[RecordV6, int, str, int, int]) -> dict:
    """Prepare one Train installation episode including BOTH support & query Adjoint-Jacobians."""
    assert _LOADER_DS_V7 is not None
    rec, fold, mode, budget, ep_seed = job
    rng = np.random.default_rng(ep_seed)
    grid = _LOADER_DS_V7.grid(rec, observations=True)
    truth = _LOADER_DS_V7.train_labels(rec)
    ep = _LOADER_DS_V7.episodes(rec, grid, repeats=1)[fold]

    sup_idx = ep.support[:budget]
    sq, sl, sk = sup_idx.T

    m_all = len(ep.configs)
    m_sub = min(96, m_all)
    sel_cfg_pos = np.sort(rng.choice(m_all, size=m_sub, replace=False))
    sel_q_ids = ep.configs[sel_cfg_pos]

    qry_q_list, qry_l_list, qry_cfg_inv = [], [], []
    for c_idx, q_id in enumerate(sel_q_ids):
        ls = rng.choice(len(grid.loads), size=2, replace=False)
        for l_id in ls:
            qry_q_list.append(int(q_id))
            qry_l_list.append(int(l_id))
            qry_cfg_inv.append(c_idx)
    qq = np.array(qry_q_list, dtype=int)
    ql = np.array(qry_l_list, dtype=int)
    q_inv = np.array(qry_cfg_inv, dtype=int)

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
    l_rand = rng.integers(0, len(grid.loads), size=m_sub)
    k_rand = rng.integers(0, 3, size=m_sub)
    r_arr_true = truth["R"][sel_q_ids, l_rand, k_rand]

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
        "g_true": g_true,
        "e_true": e_true,
        "r_mean_true": r_mean_true,
        "r_chol_true": r_chol_true,
        "r_arr_true": r_arr_true,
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
            rx_all, ls_all = extract_chainless_features(q_all, nom_all, None, None, None)
            item["row_x_all"] = rx_all
            item["load_scale_all"] = ls_all
            item["bt_basis_all"] = base_tip_basis(nom_all)
    return item


def differentiable_aolgp_block_nll(
    out: AOLGPOutputV7,
    X_qry_u: torch.Tensor,      # [M, 6]
    r_arr_true: torch.Tensor,   # [M, 6]
    blk: torch.Tensor,          # [K]
    r_axis: torch.Tensor,       # [6]
) -> torch.Tensor:
    """Exact differentiable block Joint NLL under non-stationary K_perp and heteroscedastic Sigma_rep."""
    res = out.base
    K = len(blk)
    device = X_qry_u.device
    s = res.r_scale_eff  # [6]

    K0_bb = matern32_ard(X_qry_u[blk], X_qry_u[blk], res.r_length, same=True)  # [K, K]
    cov_phys = torch.zeros((6 * K, 6 * K), dtype=torch.float64, device=device)
    for a in range(6):
        if res.psi_qry is not None:
            psi_ab = res.psi_qry[a, blk, :]  # [K, d_p]
            k_perp_ab = K0_bb - torch.matmul(psi_ab, psi_ab.transpose(-1, -2))
        else:
            k_perp_ab = K0_bb
        cov_phys[a::6, a::6] = (s[a] * s[a]) * k_perp_ab

    if res.full_axis_mode:
        red_blk = res.reduction[:, :, blk]
        for a in range(6):
            sub = red_blk[a]
            cov_phys[a::6, a::6] = cov_phys[a::6, a::6] - (s[a] * s[a]) * (sub.T @ sub)
    else:
        red_blk = (res.reduction[:, blk, :] * s[None, None, :]).reshape(res.reduction.shape[0], 6 * K)
        cov_phys = cov_phys - (red_blk.T @ red_blk)

    epi_blk = (res.epistemic[:, blk, :] * s[None, None, :]).reshape(res.epistemic.shape[0], 6 * K)
    cov_phys = cov_phys + (epi_blk.T @ epi_blk)

    rep_blk = out.rep_cov_qry[blk]
    cov_phys = cov_phys + torch.block_diag(*[rep_blk[i] for i in range(K)])
    cov_phys = 0.5 * (cov_phys + cov_phys.T)

    inv_axis = (1.0 / r_axis).repeat(K)
    cov_std = cov_phys * (inv_axis[:, None] * inv_axis[None, :])
    vals, vecs = torch.linalg.eigh(cov_std)
    safe_vals = torch.clamp(vals, min=1e-7)
    cov_std_spd = torch.matmul(vecs * safe_vals.unsqueeze(-2), vecs.transpose(-1, -2))
    L = torch.linalg.cholesky(0.5 * (cov_std_spd + cov_std_spd.T))

    mean_phys = res.r_mean_norm[blk] * s[None, :]
    diff_std = ((r_arr_true[blk] - mean_phys) / r_axis[None, :]).reshape(-1)
    w = torch.linalg.solve_triangular(L, diff_std[:, None], upper=False).squeeze(-1)
    logdet = 2.0 * torch.log(torch.diagonal(L)).sum()
    return 0.5 * ((w @ w + logdet) / (6 * K) + math.log(2.0 * math.pi))


def aolgp_v7_episode_loss(
    model: AOLGPv7,
    item: dict,
    ref_tensors: dict[str, torch.Tensor],
    rng: np.random.Generator,
    *,
    pac_beta: float = 0.015,
) -> tuple[torch.Tensor, dict[str, float]]:
    mode = item["mode"]
    eff_mode = "native" if (mode == "no_load" and model.ablation == "AOLGP_ab6_no_latent_orth") else mode
    out = model.predict_tensors(
        robot=item["robot"],
        q_sup=item["q_sup"],
        q_qry=item["q_qry"],
        q_qry_unique=item["q_qry_unique"],
        mode=eff_mode,
        B_sup=item.get("B_sup"),
        B_qry=item.get("B_qry"),
        y_obs=item.get("y_obs"),
        y_pos_mm=item.get("y_pos_mm"),
        p00_m=item.get("p00_m"),
        e_unit_sup=item.get("e_unit_sup"),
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
    rarr_true = torch.as_tensor(item["r_arr_true"], dtype=torch.float64, device=dev)

    gt_s, gr_s, et_s, er_s = ref_tensors["ge"]
    rt_s, rr_s = ref_tensors["r"]
    r_axis = ref_tensors["axis"]

    dg = res.g_hat - g_true
    de = res.e_hat - e_true
    loss_gt = (dg[:, :3] ** 2).sum(-1).mean() / (gt_s * gt_s)
    loss_gr = (dg[:, 3:] ** 2).sum(-1).mean() / (gr_s * gr_s)
    loss_et = (de[:, :3] ** 2).sum(-1).mean() / (et_s * et_s)
    loss_er = (de[:, 3:] ** 2).sum(-1).mean() / (er_s * er_s)

    rm_pred = res.r_mean_norm * res.r_scale_eff[None, :]
    drm = rm_pred - rm_true
    loss_rt = (drm[:, :3] ** 2).sum(-1).mean() / (rt_s * rt_s)
    loss_rr = (drm[:, 3:] ** 2).sum(-1).mean() / (rr_s * rr_s)

    M = len(item["q_qry_unique"])
    K = min(16, M)
    robot = item["robot"]
    span = np.ptp(np.asarray(robot.limits, dtype=np.float64), axis=1) if robot.limits is not None else np.full(6, 2.0 * np.pi)
    X_qry_u = torch.as_tensor(item["q_qry_unique"] / span[None, :], dtype=torch.float64, device=dev)
    blk_t = torch.as_tensor(rng.choice(M, size=K, replace=False), dtype=torch.long, device=dev)

    nll = differentiable_aolgp_block_nll(out, X_qry_u, rarr_true, blk_t, r_axis)
    fkl = differentiable_field_kl(rm_true[blk_t], rchol_true[blk_t], rm_pred[blk_t], out.pred_cov_qry[blk_t], r_axis)
    rep_kl = differentiable_field_kl(
        torch.zeros_like(rm_true[blk_t]), rchol_true[blk_t],
        torch.zeros_like(rm_pred[blk_t]), out.rep_cov_qry[blk_t], r_axis,
    )

    w_e = 1.0 if eff_mode in ("no_load", "native") else (2.5 if eff_mode == "no_physical" else 3.5)
    total = (
        2.5 * (loss_gt + loss_gr)
        + w_e * (loss_et + loss_er)
        + 1.0 * (loss_rt + loss_rr)
        + 1.0 * nll
        + 0.08 * fkl
        + 0.05 * rep_kl
        + pac_beta * out.pac_kl
    )
    return total, {
        "loss": float(total.detach().item()),
        "G_t2": float(loss_gt.detach().item()),
        "E_t2": float(loss_et.detach().item()),
        "R_t2": float(loss_rt.detach().item()),
        "nll": float(nll.detach().item()),
        "fkl": float(fkl.detach().item()),
        "pac_kl": float(out.pac_kl.detach().item()),
    }


def train_aolgp_v7(
    model: AOLGPv7,
    ds_root: Path,
    manifest_path: Path,
    report_dir: Path,
    reference: dict,
    output_dir: Path,
    *,
    epochs: int = 8,
    batch_size: int = 8,
    lr: float = 1.2e-3,
    weight_decay: float = 1e-3,
    pac_beta: float = 0.015,
    seed: int = 17,
    loader_workers: int = 8,
    samples_per_epoch: int | None = None,
    views: tuple[str, ...] = ALL_VIEWS_V6,
    view_probs: tuple[float, ...] = DEFAULT_VIEW_PROBS_V6,
    epoch_callback=None,
) -> list[dict]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ds = ProductionV6(ds_root, manifest_path=manifest_path, report_dir=report_dir)
    train_recs = ds.records("Train")

    dev = model.device
    ref_tensors = {
        "ge": torch.tensor(reference["ge"], dtype=torch.float64, device=dev),
        "r": torch.tensor(reference["r"], dtype=torch.float64, device=dev),
        "axis": torch.tensor(reference["axis"], dtype=torch.float64, device=dev),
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
        initializer=_init_loader_worker_v7,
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
            sums = {"loss": 0.0, "G_t2": 0.0, "E_t2": 0.0, "R_t2": 0.0, "nll": 0.0, "fkl": 0.0, "pac_kl": 0.0}

            for item in pool.map(_prepare_aolgp_episode, jobs, chunksize=16):
                try:
                    loss, stats = aolgp_v7_episode_loss(model, item, ref_tensors, rng, pac_beta=pac_beta)
                    if not torch.isfinite(loss):
                        skip_count += 1
                        continue
                    (loss / float(batch_size)).backward()
                    acc_count += 1
                    ok_count += 1
                    for k, v in stats.items():
                        sums[k] += v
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
                f"[AO-LGP ep={ep_idx:02d}/{epochs}] {dt_m:.2f}m ok={ok_count} skip={skip_count} "
                f"loss={avgs['loss']:.4f} G2={avgs['G_t2']:.4f} E2={avgs['E_t2']:.4f} "
                f"R2={avgs['R_t2']:.4f} nll={avgs['nll']:.4f} fkl={avgs['fkl']:.4f} pacKL={avgs['pac_kl']:.4f}",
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
