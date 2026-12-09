"""GPU-accelerated end-to-end differentiable trainer for Model H (PhyJ-DGP) across all 5 views."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from docs.geu_v5.geu_v5.physics import chart_log
from src.model_competition.evaluation_panel import masked_order
from src.model_competition.tasks import train_episodes
from src.models.ger_probability.geometry import canonical_law
from src.models.ger_v0.data import BUDGETS, Production
from src.models.ger_v0.public import Robot

from .basis import build_basis
from .model import PhyJDGP
from .neural_basis import base_tip_basis, extract_chainless_features
from .robot_graph import fit_robot_graph_stats
from .solver import SolveResult, matern32_ard

ALL_VIEWS = ("full", "no_orientation", "no_load", "no_physical", "native")
TRAIN_BUDGETS_PARTIAL = (16, 32, 64, 128, 256, 512)


def differentiable_block_nll(
    res: SolveResult,
    X_qry_u: torch.Tensor,     # [M, 6]
    r_true: torch.Tensor,      # [M, 6]
    blk: torch.Tensor,         # [K] long
    r_axis: torch.Tensor,      # [6]
    c_task: float,
) -> torch.Tensor:
    """Exact differentiable standardized per-scalar block Joint NLL matching evaluation_scores."""
    K = len(blk)
    device = X_qry_u.device
    K_bb = matern32_ard(X_qry_u[blk], X_qry_u[blk], res.r_length, same=True)
    eye6 = torch.eye(6, dtype=torch.float64, device=device)
    cov_norm = torch.kron(K_bb, eye6)

    c2 = c_task * c_task
    if res.full_axis_mode:
        red_blk = res.reduction[:, :, blk]
        for a in range(6):
            sub = red_blk[a]
            cov_norm[a::6, a::6] = cov_norm[a::6, a::6] - c2 * (sub.T @ sub)
    else:
        red_blk = res.reduction[:, blk, :].reshape(res.reduction.shape[0], 6 * K)
        cov_norm = cov_norm - c2 * (red_blk.T @ red_blk)

    epi_blk = res.epistemic[:, blk, :].reshape(res.epistemic.shape[0], 6 * K)
    cov_norm = cov_norm + c2 * (epi_blk.T @ epi_blk)
    cov_norm = 0.5 * (cov_norm + cov_norm.T) + 1e-8 * torch.eye(6 * K, dtype=torch.float64, device=device)

    ratio = (res.r_scale_eff / r_axis).repeat(K)
    cov_std = cov_norm * (ratio[:, None] * ratio[None, :])
    L = torch.linalg.cholesky(cov_std)

    mean_phys = (c_task * res.r_mean_norm[blk]) * res.r_scale_eff[None, :]
    diff_std = ((r_true[blk] - mean_phys) / r_axis[None, :]).reshape(-1)
    w = torch.linalg.solve_triangular(L, diff_std[:, None], upper=False).squeeze(-1)
    logdet = 2.0 * torch.log(torch.diagonal(L)).sum()
    return 0.5 * ((w @ w + logdet) / (6 * K) + math.log(2.0 * math.pi))


def episode_loss(
    model: PhyJDGP,
    item: dict,
    ref_tensors: dict[str, torch.Tensor],
    weights: dict[str, float],
    rng: np.random.Generator,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute multi-objective G/E/R + Joint NLL loss for one Train episode across all 5 views."""
    mode = item["mode"]
    robot = item["robot"]
    # For H_ab6_no_noload_phys, route no_load to native chainless branch during training too
    eff_mode = "native" if (mode == "no_load" and model.ablation == "H_ab6_no_noload_phys") else mode

    res = model.predict_tensors(
        robot=robot,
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
    )

    device = model.device
    g_true = torch.as_tensor(item["g_true"], dtype=torch.float64, device=device)
    e_true = torch.as_tensor(item["e_true"], dtype=torch.float64, device=device)
    r_true_a = torch.as_tensor(item["r_true_a"], dtype=torch.float64, device=device)
    r_true_b = torch.as_tensor(item["r_true_b"], dtype=torch.float64, device=device)

    gt_s, gr_s, et_s, er_s = ref_tensors["ge"]
    rt_s, rr_s = ref_tensors["r"]
    r_axis = ref_tensors["axis"]

    dg = res.g_hat - g_true
    de = res.e_hat - e_true
    loss_gt = (dg[:, :3] ** 2).sum(-1).mean() / (gt_s * gt_s)
    loss_gr = (dg[:, 3:] ** 2).sum(-1).mean() / (gr_s * gr_s)
    loss_et = (de[:, :3] ** 2).sum(-1).mean() / (et_s * et_s)
    loss_er = (de[:, 3:] ** 2).sum(-1).mean() / (er_s * er_s)

    r_pred_a = res.r_mean_norm * res.r_scale_eff[None, :]
    dr_a = r_pred_a - r_true_a
    loss_rt = (dr_a[:, :3] ** 2).sum(-1).mean() / (rt_s * rt_s)
    loss_rr = (dr_a[:, 3:] ** 2).sum(-1).mean() / (rr_s * rr_s)

    M = len(item["q_qry_unique"])
    K = min(16, M)
    _, span_np = canonical_law(model.base, robot, item["q_sup"])
    X_qry_u = torch.as_tensor(item["q_qry_unique"] / span_np, dtype=torch.float64, device=device)
    blk_idx = rng.choice(M, size=K, replace=False)
    blk_t = torch.as_tensor(blk_idx, dtype=torch.long, device=device)

    nll_a = differentiable_block_nll(res, X_qry_u, r_true_a, blk_t, r_axis, 1.0)
    nll_b = differentiable_block_nll(res, X_qry_u, r_true_b, blk_t, r_axis, res.eta)

    if mode in ("no_load", "native"):
        total = (
            weights["g"] * (loss_gt + loss_gr)
            + weights["e_noload"] * (loss_et + loss_er)
            + weights["r"] * (loss_rt + loss_rr)
            + weights["nll"] * (nll_a + 0.5 * nll_b)
        )
    elif mode == "no_physical":
        total = (
            weights["g"] * (loss_gt + loss_gr)
            + 2.0 * (loss_et + loss_er)
            + weights["r"] * (loss_rt + loss_rr)
            + weights["nll"] * (nll_a + 0.5 * nll_b)
        )
    else:
        total = (
            weights["g"] * (loss_gt + loss_gr)
            + weights["e"] * (loss_et + loss_er)
            + weights["r"] * (loss_rt + loss_rr)
            + weights["nll"] * (nll_a + 0.5 * nll_b)
        )

    logs = {
        "loss": float(total.detach().item()),
        "G_t2": float(loss_gt.detach().item()),
        "G_r2": float(loss_gr.detach().item()),
        "E_t2": float(loss_et.detach().item()),
        "E_r2": float(loss_er.detach().item()),
        "R_t2": float(loss_rt.detach().item()),
        "nll_a": float(nll_a.detach().item()),
        "nll_b": float(nll_b.detach().item()),
    }
    return total, logs


_W_DS: Production | None = None
_W_H_AB6: bool = False


def _init_loader(dataset_root: str, h_ab6: bool = False):
    global _W_DS, _W_H_AB6
    torch.set_num_threads(1)
    _W_DS = Production(Path(dataset_root))
    _W_H_AB6 = bool(h_ab6)


def _prepare_train_item(task: tuple[int, str, int, int]) -> dict:
    """Load one Train installation and build strictly public inputs + Train labels."""
    rec_idx, mode, budget, fold_idx = task
    rec = _W_DS.records("Train")[rec_idx]
    eps = train_episodes(_W_DS, rec)
    ep = eps[fold_idx]
    if mode in ("no_load", "native"):
        ep = masked_order(ep, rec.directory)
    grid = ep.grid
    ge_all, r_all = _W_DS.train_labels(rec)

    robot = Robot.from_public(grid.robot_view(mode))
    sup = ep.support[:budget]
    qs, ls, ss = sup.T
    qq, lq = ep.query.T
    n = len(sup)

    q_sup, q_qry = grid.q[qs], grid.q[qq]
    q_all = np.concatenate((q_sup, q_qry), axis=0)
    tcp_sup, tcp_qry = grid.nominal[qs, ls], grid.nominal[qq, lq]
    tcp_all = np.concatenate((tcp_sup, tcp_qry), axis=0)

    item = {
        "mode": mode,
        "budget": budget,
        "robot": robot,
        "q_sup": q_sup,
        "q_qry": q_qry,
        "q_qry_unique": grid.q[ep.configs],
        "g_true": ge_all[qq, lq, :6],
        "e_true": ge_all[qq, lq, 6:],
        "r_true_a": r_all[ep.configs, 0],
        "r_true_b": r_all[ep.configs, 1],
    }

    act_sup = grid.actual[qs, ls, ss]
    if mode == "no_orientation":
        p00_m = tcp_sup[:, :3, 3]
        item["p00_m"] = p00_m
        item["y_pos_mm"] = 1000.0 * (act_sup[:, :3, 3] - p00_m)
    else:
        rel = act_sup.copy()
        rel[:, :3, :3] = act_sup[:, :3, :3] @ tcp_sup[:, :3, :3].swapaxes(1, 2)
        rel[:, :3, 3] -= (rel[:, :3, :3] @ tcp_sup[:, :3, 3:4])[..., 0]
        item["y_obs"] = chart_log(rel)

    use_chainless = mode in ("no_physical", "native") or (mode == "no_load" and _W_H_AB6)
    if use_chainless:
        has_load = (mode == "no_physical")
        mass_all = np.concatenate((grid.loads[ls], grid.loads[lq]), axis=0) if has_load else None
        com_all = np.concatenate((grid.com[ls], grid.com[lq]), axis=0) if has_load else None
        rating = float(robot.features[228]) if (has_load and bool(robot.features[229])) else None
        row_x, load_sc = extract_chainless_features(q_all, tcp_all, mass_all, com_all, rating)
        item["row_x_all"] = row_x
        item["load_scale_all"] = load_sc
        item["bt_basis_all"] = base_tip_basis(tcp_all)
    else:
        if mode == "no_load":
            mass_all, com_all = None, None
        else:
            mass_all = np.concatenate((grid.loads[ls], grid.loads[lq]), axis=0)
            com_all = np.concatenate((grid.com[ls], grid.com[lq]), axis=0)
        design, _, e_unit = build_basis(robot, q_all, mass_all, com_all)
        item["B_sup"] = design[:n]
        item["B_qry"] = design[n:]
        if mode == "no_load":
            item["e_unit_sup"] = e_unit[:n]

    return item


def collect_train_graph_stats(dataset: Production, allowed_indices: list[int] | None = None) -> dict:
    """Compute robot graph standardization statistics strictly over Train robots (or LCO subset)."""
    recs = dataset.records("Train")
    indices = range(len(recs)) if allowed_indices is None else allowed_indices
    seen = set()
    robots = []
    for idx in indices:
        rec = recs[idx]
        if rec.signature not in seen:
            seen.add(rec.signature)
            grid = dataset.grid(rec)
            robots.append(Robot.from_public(grid.robot_view("full")))
    return fit_robot_graph_stats(robots)


def train_phyj_dgp(
    model: PhyJDGP,
    dataset_root: Path,
    reference: dict,
    output_dir: Path,
    *,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 2.5e-3,
    weight_decay: float = 1e-3,
    grad_clip: float = 2.0,
    seed: int = 17,
    loader_workers: int = 16,
    samples_per_epoch: int | None = None,
    allowed_indices: list[int] | None = None,
    modes: tuple[str, ...] = ALL_VIEWS,
    mode_probs: tuple[float, ...] = (0.36, 0.20, 0.14, 0.15, 0.15),
    all_13_budgets: bool = True,
    loss_weights: dict[str, float] | None = None,
    epoch_callback=None,
) -> list[dict]:
    """Train PhyJDGP end-to-end on GPU strictly on Train (or Train-subset for LCO-CV)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ds = Production(dataset_root)
    pool_indices = np.arange(len(ds.records("Train"))) if allowed_indices is None else np.asarray(allowed_indices, dtype=int)
    n_epoch = len(pool_indices) if samples_per_epoch is None else min(int(samples_per_epoch), len(pool_indices))

    weights = loss_weights or {
        "g": 2.0,
        "e": 15.0,
        "e_noload": 0.4,
        "r": 0.5,
        "nll": 1.2,
    }

    device = model.device
    ref_tensors = {
        "ge": torch.tensor(reference["ge"], dtype=torch.float64, device=device),
        "r": torch.tensor(reference["r"], dtype=torch.float64, device=device),
        "axis": torch.tensor(reference["axis"], dtype=torch.float64, device=device),
    }

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, math.ceil(n_epoch / batch_size))
    total_steps = epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.05)

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    budgets_full = BUDGETS if all_13_budgets else TRAIN_BUDGETS_PARTIAL
    probs = np.asarray(mode_probs, dtype=float)
    probs = probs / probs.sum()
    history = []

    with ProcessPoolExecutor(
        max_workers=loader_workers,
        initializer=_init_loader,
        initargs=(str(dataset_root), model.ablation == "H_ab6_no_noload_phys"),
    ) as pool:
        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            model.train()
            chosen = rng.permutation(pool_indices)[:n_epoch]
            tasks = []
            for rec_idx in chosen:
                mode = str(rng.choice(modes, p=probs))
                b_pool = budgets_full if mode == "full" else TRAIN_BUDGETS_PARTIAL
                budget = int(rng.choice(b_pool))
                fold_idx = int(rng.integers(0, 2))
                tasks.append((int(rec_idx), mode, budget, fold_idx))

            stats_by_mode = {m: [] for m in modes}
            optimizer.zero_grad(set_to_none=True)
            accum = 0
            updates = 0
            skipped = 0

            for idx, item in enumerate(pool.map(_prepare_train_item, tasks, chunksize=4)):
                try:
                    loss, logs = episode_loss(model, item, ref_tensors, weights, rng)
                    if not torch.isfinite(loss):
                        skipped += 1
                        continue
                    (loss / batch_size).backward()
                    stats_by_mode[item["mode"]].append(logs)
                    accum += 1
                except Exception as exc:
                    skipped += 1
                    if skipped <= 5:
                        print(f"  [warn] skipped item {idx} ({item['mode']} b={item['budget']}): {exc}", flush=True)
                    continue

                if accum >= batch_size or idx == len(tasks) - 1:
                    if accum > 0:
                        if accum < batch_size:
                            scale = batch_size / accum
                            for p in model.parameters():
                                if p.grad is not None:
                                    p.grad.mul_(scale)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                        updates += 1
                        accum = 0

                if (idx + 1) % 1000 == 0 or idx + 1 == len(tasks):
                    el = time.perf_counter() - t0
                    parts = []
                    for mm in ("full", "no_physical", "native"):
                        if stats_by_mode.get(mm):
                            gt = math.sqrt(np.mean([x["G_t2"] for x in stats_by_mode[mm]]))
                            et = math.sqrt(np.mean([x["E_t2"] for x in stats_by_mode[mm]]))
                            na = float(np.mean([x["nll_a"] for x in stats_by_mode[mm]]))
                            parts.append(f"{mm[:4]}:G={gt:.3f}/E={et:.3f}/N={na:.3f}")
                    print(
                        f"Epoch {epoch}/{epochs} [{idx+1}/{len(tasks)}] ({el:.1f}s, upd={updates}, skip={skipped}) | " + " ".join(parts),
                        flush=True,
                    )

            dt = time.perf_counter() - t0
            summary = {
                "epoch": epoch,
                "seconds": dt,
                "updates": updates,
                "skipped": skipped,
                "lr": optimizer.param_groups[0]["lr"],
            }
            for m in modes:
                rows = stats_by_mode[m]
                if rows:
                    summary[m] = {
                        "count": len(rows),
                        "loss": float(np.mean([x["loss"] for x in rows])),
                        "G_t": math.sqrt(float(np.mean([x["G_t2"] for x in rows]))),
                        "G_r": math.sqrt(float(np.mean([x["G_r2"] for x in rows]))),
                        "E_t": math.sqrt(float(np.mean([x["E_t2"] for x in rows]))),
                        "E_r": math.sqrt(float(np.mean([x["E_r2"] for x in rows]))),
                        "R_t": math.sqrt(float(np.mean([x["R_t2"] for x in rows]))),
                        "nll_a": float(np.mean([x["nll_a"] for x in rows])),
                        "nll_b": float(np.mean([x["nll_b"] for x in rows])),
                    }
            ckpt_path = output_dir / f"checkpoint_ep{epoch:02d}.pt"
            model.save_checkpoint(ckpt_path, extra={"epoch": epoch, "train_summary": summary})
            if epoch_callback is not None:
                summary["val_monitor"] = epoch_callback(epoch, ckpt_path)
            history.append(summary)
            (output_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    return history
