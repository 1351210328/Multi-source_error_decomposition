"""GPU-Accelerated End-to-End Differentiable Trainers for PhyJDGPv6 (Model H_v6) & DeepMLPBaselineV6.

Strictly trains on GER-v6 Train (7,420 installations) with Validation-only per-epoch selection.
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
from src.models.ger_phyj.basis import build_basis  # noqa: E402
from src.models.ger_phyj.neural_basis import base_tip_basis, extract_chainless_features  # noqa: E402
from src.models.ger_phyj.solver import matern32_ard  # noqa: E402
from src.models.ger_phyj_v6.deep_baseline_v6 import DeepMLPBaselineV6  # noqa: E402
from src.models.ger_phyj_v6.phyj_v6 import (  # noqa: E402
    PhyJDGPv6,
    SolveResultV6,
    compute_tcp_jacobian_and_map,
)
from src.models.ger_v0.public import BUDGETS, Robot  # noqa: E402

ALL_VIEWS_V6 = ("full", "no_orientation", "no_load", "no_physical", "native")
DEFAULT_VIEW_PROBS_V6 = (0.35, 0.25, 0.15, 0.15, 0.10)
PARTIAL_BUDGETS_V6 = (16, 32, 48, 64, 96, 128, 192, 256, 384, 512)


# ---------------------------------------------------------------------------
# Fast Parallel CPU Episode Prefetcher for GER-v6 Train Shards
# ---------------------------------------------------------------------------
_LOADER_DS: ProductionV6 | None = None


def _init_loader_worker(ds_root: str, manifest_path: str, report_dir: str) -> None:
    torch.set_num_threads(1)
    global _LOADER_DS
    _LOADER_DS = ProductionV6(
        Path(ds_root),
        manifest_path=Path(manifest_path),
        report_dir=Path(report_dir),
    )


def _prepare_train_episode(job: tuple[RecordV6, int, str, int, int, bool]) -> dict:
    """Load one Train installation shard and construct a randomized support/query training episode."""
    assert _LOADER_DS is not None
    rec, fold, mode, budget, ep_seed, for_deep_mlp = job
    rng = np.random.default_rng(ep_seed)
    grid = _LOADER_DS.grid(rec, observations=True)
    truth = _LOADER_DS.train_labels(rec)
    ep = _LOADER_DS.episodes(rec, grid, repeats=1)[fold]

    # Support rows: budget prefix of fold_R1_support
    sup_idx = ep.support[:budget]  # (b, 3): [q_i, l_i, k_i]
    sq, sl, sk = sup_idx.T

    # Subsample 96 query configurations (or all ~200 if small) x 2 loads per config -> 192 query rows for fast GPU step
    m_all = len(ep.configs)
    m_sub = min(96, m_all)
    sel_cfg_pos = np.sort(rng.choice(m_all, size=m_sub, replace=False))
    sel_q_ids = ep.configs[sel_cfg_pos]  # (m_sub,)
    # Pick 2 distinct loads per selected query config for fast diverse E supervision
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

    # Ground-truth targets on query rows and unique query configs
    g_true = truth["G"][qq, ql]           # (Q_rows, 6)
    e_true = truth["E"][qq, ql]           # (Q_rows, 6)
    r_mean_true = truth["R_mean"][sel_q_ids]  # (m_sub, 6)
    r_chol_true = truth["R_chol"][sel_q_ids]  # (m_sub, 6, 6)
    # Pick 1 independent realized arrival per unique query config (random load & repeat) for Block NLL
    l_rand = rng.integers(0, len(grid.loads), size=m_sub)
    k_rand = rng.integers(0, 3, size=m_sub)
    r_arr_true = truth["R"][sel_q_ids, l_rand, k_rand]  # (m_sub, 6)

    robot_public = grid.robot_view(mode)
    robot = Robot.from_public(robot_public)
    has_load = mode not in ("no_load", "native")
    mass_all = np.concatenate((grid.loads[sl], grid.loads[ql])) if has_load else None
    com_all = np.vstack((grid.com[sl], grid.com[ql])) if has_load else None

    if for_deep_mlp:
        rating = float(robot.features[228]) if bool(robot.features[229]) else None
        rx_all, _ = extract_chainless_features(q_all, nom_all, mass_all, com_all, rating)
        n = len(sq)
        y_sup = np.zeros((n, 6), dtype=np.float32)
        y_mask = np.zeros((n, 6), dtype=np.float32)
        if mode == "no_orientation":
            y_sup[:, :3] = (1000.0 * (act_sup[:, :3, 3] - nom_sup[:, :3, 3])).astype(np.float32)
            y_mask[:, :3] = 1.0
        else:
            y_sup = chart_log(act_sup @ np.linalg.inv(nom_sup)).astype(np.float32)
            y_mask[:, :] = 1.0
        return {
            "mode": mode,
            "rx_sup": rx_all[:n],
            "rx_qry": rx_all[n:],
            "y_sup": y_sup,
            "y_mask": y_mask,
            "q_inv": q_inv,
            "g_true": g_true,
            "e_true": e_true,
            "r_mean_true": r_mean_true,
            "r_arr_true": r_arr_true,
        }

    # For PhyJDGPv6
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
    jm = compute_tcp_jacobian_and_map(robot, q_qry_u)
    if jm is not None:
        item["j_tcp_qry"], item["m_map_qry"] = jm
    if mode == "no_orientation":
        item["y_pos_mm"] = 1000.0 * (act_sup[:, :3, 3] - nom_sup[:, :3, 3])
        item["p00_m"] = nom_sup[:, :3, 3]
    else:
        item["y_obs"] = chart_log(act_sup @ np.linalg.inv(nom_sup))
        if b_mode == "no_load":
            item["e_unit_sup"] = e_unit_all[:n]
            # Also attach chainless features in case H_v6_ab6 routes no_load -> native
            rx_all, ls_all = extract_chainless_features(q_all, nom_all, None, None, None)
            item["row_x_all"] = rx_all
            item["load_scale_all"] = ls_all
            item["bt_basis_all"] = base_tip_basis(nom_all)
    return item


# ---------------------------------------------------------------------------
# Unified Differentiable Losses for PhyJDGPv6
# ---------------------------------------------------------------------------
def differentiable_unified_block_nll(
    out: SolveResultV6,
    X_qry_u: torch.Tensor,  # [M, 6]
    r_arr_true: torch.Tensor,  # [M, 6]
    blk: torch.Tensor,      # [K]
    r_axis: torch.Tensor,   # [6]
) -> torch.Tensor:
    """Exact differentiable standardized per-scalar block Joint NLL with heteroscedastic rep_cov."""
    res = out.base
    K = len(blk)
    device = X_qry_u.device
    s = res.r_scale_eff  # [6]

    K_bb = matern32_ard(X_qry_u[blk], X_qry_u[blk], res.r_length, same=True)
    cov_phys = torch.kron(K_bb, torch.diag(s * s))

    if res.full_axis_mode:
        red_blk = res.reduction[:, :, blk]  # [6, U, K]
        for a in range(6):
            sub = red_blk[a]
            cov_phys[a::6, a::6] = cov_phys[a::6, a::6] - (s[a] * s[a]) * (sub.T @ sub)
    else:
        red_blk = (res.reduction[:, blk, :] * s[None, None, :]).reshape(res.reduction.shape[0], 6 * K)
        cov_phys = cov_phys - (red_blk.T @ red_blk)

    epi_blk = (res.epistemic[:, blk, :] * s[None, None, :]).reshape(res.epistemic.shape[0], 6 * K)
    cov_phys = cov_phys + (epi_blk.T @ epi_blk)

    # Add block-diagonal configuration-conditioned heteroscedastic arrival noise Sigma_rep(q)
    rep_blk = out.rep_cov_qry[blk]  # [K, 6, 6]
    cov_phys = cov_phys + torch.block_diag(*[rep_blk[i] for i in range(K)])
    cov_phys = 0.5 * (cov_phys + cov_phys.T)

    inv_axis = (1.0 / r_axis).repeat(K)
    cov_std = cov_phys * (inv_axis[:, None] * inv_axis[None, :]) + 1e-7 * torch.eye(6 * K, dtype=torch.float64, device=device)
    L = torch.linalg.cholesky(cov_std)

    mean_phys = res.r_mean_norm[blk] * s[None, :]
    diff_std = ((r_arr_true[blk] - mean_phys) / r_axis[None, :]).reshape(-1)
    w = torch.linalg.solve_triangular(L, diff_std[:, None], upper=False).squeeze(-1)
    logdet = 2.0 * torch.log(torch.diagonal(L)).sum()
    return 0.5 * ((w @ w + logdet) / (6 * K) + math.log(2.0 * math.pi))


def differentiable_field_kl(
    mu_true: torch.Tensor,      # [M, 6]
    chol_true: torch.Tensor,    # [M, 6, 6]
    mu_pred: torch.Tensor,      # [M, 6]
    cov_pred: torch.Tensor,     # [M, 6, 6]
    r_axis: torch.Tensor,       # [6]
) -> torch.Tensor:
    """Differentiable per-dim Gaussian KL(N(mu_true, Sigma_true) || N(mu_pred, Sigma_pred))."""
    inv_s = 1.0 / r_axis
    d_mu = (mu_pred - mu_true) * inv_s[None, :]
    l_true_std = chol_true * inv_s[None, :, None]
    cov_pred_std = cov_pred * (inv_s[None, :, None] * inv_s[None, None, :])
    cov_pred_std = 0.5 * (cov_pred_std + cov_pred_std.transpose(-1, -2)) + 1e-7 * torch.eye(
        6, dtype=torch.float64, device=mu_true.device
    )[None]
    l_pred_std = torch.linalg.cholesky(cov_pred_std)

    v = torch.linalg.solve_triangular(l_pred_std, l_true_std, upper=False)
    tr_term = (v * v).sum(dim=(1, 2))
    w = torch.linalg.solve_triangular(l_pred_std, d_mu.unsqueeze(-1), upper=False).squeeze(-1)
    maha_term = (w * w).sum(dim=1)
    ld_true = 2.0 * torch.log(torch.diagonal(l_true_std, dim1=1, dim2=2).clamp_min(1e-12)).sum(dim=1)
    ld_pred = 2.0 * torch.log(torch.diagonal(l_pred_std, dim1=1, dim2=2).clamp_min(1e-12)).sum(dim=1)
    return (0.5 * (tr_term + maha_term - 6.0 + (ld_pred - ld_true)) / 6.0).mean()


def phyj_v6_episode_loss(
    model: PhyJDGPv6,
    item: dict,
    ref_tensors: dict[str, torch.Tensor],
    rng: np.random.Generator,
) -> tuple[torch.Tensor, dict[str, float]]:
    mode = item["mode"]
    eff_mode = "native" if (mode == "no_load" and model.ablation == "H_v6_ab6_no_noload_phys") else mode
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

    nll = differentiable_unified_block_nll(out, X_qry_u, rarr_true, blk_t, r_axis)
    fkl = differentiable_field_kl(rm_true[blk_t], rchol_true[blk_t], rm_pred[blk_t], out.pred_cov_qry[blk_t], r_axis)
    # Direct calibration on aleatoric rep_cov_qry vs true r_chol_true (centered, pure covariance match)
    rep_kl = differentiable_field_kl(
        torch.zeros_like(rm_true[blk_t]), rchol_true[blk_t],
        torch.zeros_like(rm_pred[blk_t]), out.rep_cov_qry[blk_t], r_axis,
    )

    w_e = 1.0 if mode in ("no_load", "native") else (2.5 if mode == "no_physical" else 3.5)
    total = (
        2.5 * (loss_gt + loss_gr)
        + w_e * (loss_et + loss_er)
        + 1.0 * (loss_rt + loss_rr)
        + 1.0 * nll
        + 0.08 * fkl
        + 0.05 * rep_kl
    )
    return total, {
        "loss": float(total.detach().item()),
        "G_t2": float(loss_gt.detach().item()),
        "E_t2": float(loss_et.detach().item()),
        "R_t2": float(loss_rt.detach().item()),
        "nll": float(nll.detach().item()),
        "fkl": float(fkl.detach().item()),
    }


def train_phyj_v6(
    model: PhyJDGPv6,
    ds_root: Path,
    manifest_path: Path,
    report_dir: Path,
    reference: dict,
    output_dir: Path,
    *,
    epochs: int = 4,
    batch_size: int = 8,
    lr: float = 1.2e-3,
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
        initializer=_init_loader_worker,
        initargs=(str(ds_root), str(manifest_path), str(report_dir)),
    ) as pool:
        for ep_idx in range(1, epochs + 1):
            t0 = time.perf_counter()
            rng = np.random.default_rng(seed * 1000 + ep_idx)
            perm = rng.permutation(len(train_recs))[:n_ep_items]

            jobs = []
            for j_i, rec_i in enumerate(perm):
                mode = str(rng.choice(views, p=probs))
                fold = int(rng.integers(0, 2))
                b_choices = PARTIAL_BUDGETS_V6 if mode in ("no_orientation", "no_load") else BUDGETS
                budget = int(rng.choice(b_choices))
                jobs.append((train_recs[int(rec_i)], fold, mode, budget, int(rng.integers(2**31)), False))

            model.train()
            optimizer.zero_grad(set_to_none=True)
            acc = 0
            log_sums = {"loss": 0.0, "G_t2": 0.0, "E_t2": 0.0, "R_t2": 0.0, "nll": 0.0, "fkl": 0.0}
            n_ok = 0
            n_skip = 0

            for item in pool.map(_prepare_train_episode, jobs, chunksize=4):
                try:
                    loss, stats = phyj_v6_episode_loss(model, item, ref_tensors, rng)
                    if not torch.isfinite(loss):
                        n_skip += 1
                        continue
                    (loss / batch_size).backward()
                    acc += 1
                    n_ok += 1
                    for k, v in stats.items():
                        log_sums[k] += v
                except Exception:
                    n_skip += 1
                    continue

                if acc >= batch_size:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    acc = 0

            if acc > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            dt = time.perf_counter() - t0
            ep_stats = {k: v / max(n_ok, 1) for k, v in log_sums.items()}
            ep_stats.update(epoch=ep_idx, n_ok=n_ok, n_skip=n_skip, seconds=dt, lr=float(optimizer.param_groups[0]["lr"]))
            ckpt_path = output_dir / f"epoch_{ep_idx:02d}.pt"
            model.save_checkpoint(ckpt_path, extra=ep_stats)
            print(
                f"[PhyJ-v6 ep={ep_idx:02d}/{epochs}] {dt/60.0:.2f}m ok={n_ok} skip={n_skip} "
                f"loss={ep_stats['loss']:.4f} G2={ep_stats['G_t2']:.4f} E2={ep_stats['E_t2']:.4f} "
                f"R2={ep_stats['R_t2']:.4f} nll={ep_stats['nll']:.4f} fkl={ep_stats['fkl']:.4f}",
                flush=True,
            )
            if epoch_callback is not None:
                ep_stats["val_monitor"] = epoch_callback(ep_idx, ckpt_path)
            history.append(ep_stats)
    return history


def train_deep_mlp_v6(
    model: DeepMLPBaselineV6,
    ds_root: Path,
    manifest_path: Path,
    report_dir: Path,
    reference: dict,
    output_dir: Path,
    *,
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 1.0e-3,
    weight_decay: float = 1e-4,
    seed: int = 17,
    loader_workers: int = 8,
    epoch_callback=None,
) -> list[dict]:
    """Train DeepMLPBaselineV6 end-to-end on GPU across all 5 views and budgets."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ds = ProductionV6(ds_root, manifest_path=manifest_path, report_dir=report_dir)
    train_recs = ds.records("Train")

    dev = model.device
    gt_s, gr_s, et_s, er_s = torch.tensor(reference["ge"], dtype=torch.float64, device=dev)
    rt_s, rr_s = torch.tensor(reference["r"], dtype=torch.float64, device=dev)
    r_axis = torch.tensor(reference["axis"], dtype=torch.float64, device=dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, (len(train_recs) // batch_size) * epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.05)

    probs = np.asarray(DEFAULT_VIEW_PROBS_V6, dtype=float)
    probs /= probs.sum()

    history = []
    with ProcessPoolExecutor(
        max_workers=loader_workers,
        initializer=_init_loader_worker,
        initargs=(str(ds_root), str(manifest_path), str(report_dir)),
    ) as pool:
        for ep_idx in range(1, epochs + 1):
            t0 = time.perf_counter()
            rng = np.random.default_rng(seed * 2000 + ep_idx)
            perm = rng.permutation(len(train_recs))

            jobs = [
                (
                    train_recs[int(ri)],
                    int(rng.integers(0, 2)),
                    str(rng.choice(ALL_VIEWS_V6, p=probs)),
                    int(rng.choice(BUDGETS)),
                    int(rng.integers(2**31)),
                    True,
                )
                for ri in perm
            ]

            model.train()
            optimizer.zero_grad(set_to_none=True)
            acc = 0
            loss_sum = 0.0
            n_ok = 0

            for item in pool.map(_prepare_train_episode, jobs, chunksize=8):
                rx_sup = torch.as_tensor(item["rx_sup"], dtype=torch.float32, device=dev)
                y_sup = torch.as_tensor(item["y_sup"], dtype=torch.float32, device=dev)
                y_mask = torch.as_tensor(item["y_mask"], dtype=torch.float32, device=dev)
                rx_qry = torch.as_tensor(item["rx_qry"], dtype=torch.float32, device=dev)

                g_hat, e_hat, rm_cond, rsd_cond = model(rx_sup, y_sup, y_mask, rx_qry)
                g_true = torch.as_tensor(item["g_true"], dtype=torch.float64, device=dev)
                e_true = torch.as_tensor(item["e_true"], dtype=torch.float64, device=dev)
                q_inv = torch.as_tensor(item["q_inv"], dtype=torch.long, device=dev)
                rm_true = torch.as_tensor(item["r_mean_true"], dtype=torch.float64, device=dev)[q_inv]
                rarr_true = torch.as_tensor(item["r_arr_true"], dtype=torch.float64, device=dev)[q_inv]

                dg = g_hat - g_true
                de = e_hat - e_true
                drm = rm_cond - rm_true

                l_g = (dg[:, :3] ** 2).sum(-1).mean() / (gt_s * gt_s) + (dg[:, 3:] ** 2).sum(-1).mean() / (gr_s * gr_s)
                l_e = (de[:, :3] ** 2).sum(-1).mean() / (et_s * et_s) + (de[:, 3:] ** 2).sum(-1).mean() / (er_s * er_s)
                l_r = (drm[:, :3] ** 2).sum(-1).mean() / (rt_s * rt_s) + (drm[:, 3:] ** 2).sum(-1).mean() / (rr_s * rr_s)

                # Standardized diagonal Gaussian NLL on total prediction error (g+e+rm vs actual arrival)
                res_std = ((g_true + e_true + rarr_true) - (g_hat + e_hat + rm_cond)) / r_axis[None, :]
                sd_std = (rsd_cond / r_axis[None, :]).clamp_min(1e-4)
                l_nll = 0.5 * ((res_std / sd_std) ** 2 + 2.0 * torch.log(sd_std) + math.log(2.0 * math.pi)).mean()

                loss = 2.5 * l_g + 2.5 * l_e + 1.0 * l_r + 1.0 * l_nll
                if not torch.isfinite(loss):
                    continue
                (loss / batch_size).backward()
                acc += 1
                n_ok += 1
                loss_sum += float(loss.detach().item())

                if acc >= batch_size:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    acc = 0

            if acc > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            dt = time.perf_counter() - t0
            ep_stats = {"epoch": ep_idx, "loss": loss_sum / max(n_ok, 1), "seconds": dt, "n_ok": n_ok}
            ckpt = output_dir / f"epoch_{ep_idx:02d}.pt"
            model.save_checkpoint(ckpt, extra=ep_stats)
            print(f"[DeepMLP-v6 ep={ep_idx:02d}/{epochs}] {dt/60.0:.2f}m loss={ep_stats['loss']:.4f}", flush=True)
            if epoch_callback is not None:
                ep_stats["val_monitor"] = epoch_callback(ep_idx, ckpt)
            history.append(ep_stats)
    return history
