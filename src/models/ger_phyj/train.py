"""Fast end-to-end differentiable training engine for Model H (PhyJ-DGP)."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from docs.geu_v5.geu_v5.physics import chart_log
from src.model_competition.tasks import train_episodes
from src.models.ger_v0.data import Production
from src.models.ger_v0.public import Robot

from .basis import build_basis
from .model import PhyJDGP
from .robot_graph import extract_robot_graph, fit_robot_graph_stats
from .solver import SolveResult, matern32_ard

TRAIN_BUDGETS_FULL = (16, 32, 64, 128, 256, 512)
TRAIN_BUDGETS_PARTIAL = (32, 128, 512)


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
    cov_norm = torch.kron(K_bb, eye6)  # [6K, 6K]

    c2 = c_task * c_task
    if res.full_axis_mode:
        # res.reduction: [6, U, M]
        red_blk = res.reduction[:, :, blk]  # [6, U, K]
        for a in range(6):
            sub = red_blk[a]  # [U, K]
            cov_norm[a::6, a::6] = cov_norm[a::6, a::6] - c2 * (sub.T @ sub)
    else:
        # res.reduction: [R_eff, M, 6]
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
    """Compute multi-objective G/E/R + Joint NLL loss for one Train episode."""
    mode = item["mode"]
    robot = item["robot"]
    res = model.predict_tensors(
        robot=robot,
        q_sup=item["q_sup"],
        q_qry=item["q_qry"],
        q_qry_unique=item["q_qry_unique"],
        B_sup=item["B_sup"],
        B_qry=item["B_qry"],
        mode=mode,
        y_obs=item.get("y_obs"),
        y_pos_mm=item.get("y_pos_mm"),
        p00_m=item.get("p00_m"),
        e_unit_sup=item.get("e_unit_sup"),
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

    # Sample two 16-config blocks for exact differentiable Joint NLL (Task A + Task B)
    M = len(item["q_qry_unique"])
    K = min(16, M)
    X_qry_u = torch.as_tensor(item["X_qry_u"], dtype=torch.float64, device=device)
    blk_idx = rng.choice(M, size=K, replace=False)
    blk_t = torch.as_tensor(blk_idx, dtype=torch.long, device=device)

    nll_a = differentiable_block_nll(res, X_qry_u, r_true_a, blk_t, r_axis, 1.0)
    nll_b = differentiable_block_nll(res, X_qry_u, r_true_b, blk_t, r_axis, res.eta)

    # Balanced multi-objective loss: sqrt(MSE+eps) or MSE?
    # Note: MSE is smooth & unbiased; weight E higher since E scale in full is ~0.005 while G is ~0.22.
    if mode == "no_load":
        # In no_load, E has irreducible per-row hidden-load variance, so emphasize G + R + NLL
        total = (
            weights["g"] * (loss_gt + loss_gr)
            + 0.25 * weights["e_noload"] * (loss_et + loss_er)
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


# Worker global state for fast multiprocess Train data prefetching
_W_DS: Production | None = None


def _init_loader(dataset_root: str):
    global _W_DS
    _W_DS = Production(Path(dataset_root))


def _prepare_train_item(task: tuple[int, str, int, int]) -> dict:
    """Load one Train installation and prepare strictly public inputs + Train labels."""
    rec_idx, mode, budget, fold_idx = task
    rec = _W_DS.records("Train")[rec_idx]
    eps = train_episodes(_W_DS, rec)
    ep = eps[fold_idx]
    grid = ep.grid
    ge_all, r_all = _W_DS.train_labels(rec)

    view = "no_load" if mode == "no_load" else ("no_orientation" if mode == "no_orientation" else "full")
    robot = Robot.from_public(grid.robot_view(view))

    sup = ep.support[:budget]
    qs, ls, ss = sup.T
    qq, lq = ep.query.T
    n = len(sup)

    q_all = np.concatenate((grid.q[qs], grid.q[qq]), axis=0)
    if mode == "no_load":
        mass_all, com_all = None, None
    else:
        mass_all = np.concatenate((grid.loads[ls], grid.loads[lq]), axis=0)
        com_all = np.concatenate((grid.com[ls], grid.com[lq]), axis=0)

    design, basis_mode, e_unit = build_basis(robot, q_all, mass_all, com_all)
    if basis_mode == "none":
        raise RuntimeError(f"Missing physical chain for Train record {rec.directory}")

    span = np.ptp(robot.limits, axis=1)
    q_qry_unique = grid.q[ep.configs]
    item = {
        "mode": mode,
        "budget": budget,
        "robot": robot,
        "q_sup": grid.q[qs],
        "q_qry": grid.q[qq],
        "q_qry_unique": q_qry_unique,
        "X_qry_u": q_qry_unique / span,
        "B_sup": design[:n],
        "B_qry": design[n:],
        "g_true": ge_all[qq, lq, :6],
        "e_true": ge_all[qq, lq, 6:],
        "r_true_a": r_all[ep.configs, 0],
        "r_true_b": r_all[ep.configs, 1],
    }

    nom_sup = grid.nominal[qs, ls]
    act_sup = grid.actual[qs, ls, ss]
    if mode == "no_orientation":
        p00_m = nom_sup[:, :3, 3]
        item["p00_m"] = p00_m
        item["y_pos_mm"] = 1000.0 * (act_sup[:, :3, 3] - p00_m)
    else:
        rel = act_sup.copy()
        rel[:, :3, :3] = act_sup[:, :3, :3] @ nom_sup[:, :3, :3].swapaxes(1, 2)
        rel[:, :3, 3] -= (rel[:, :3, :3] @ nom_sup[:, :3, 3:4])[..., 0]
        item["y_obs"] = chart_log(rel)
        if mode == "no_load":
            item["e_unit_sup"] = e_unit[:n]

    return item


def collect_train_graph_stats(dataset: Production) -> dict:
    """Compute robot graph standardization statistics strictly over unique Train robots."""
    seen = set()
    robots = []
    for rec in dataset.records("Train"):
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
    epochs: int = 4,
    batch_size: int = 32,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    grad_clip: float = 2.0,
    seed: int = 17,
    loader_workers: int = 12,
    samples_per_epoch: int | None = None,
    mode_probs: tuple[float, float, float] = (0.55, 0.25, 0.20),
    loss_weights: dict[str, float] | None = None,
) -> list[dict]:
    """Train PhyJDGP end-to-end strictly on Train installations."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ds = Production(dataset_root)
    n_train = len(ds.records("Train"))
    n_epoch = n_train if samples_per_epoch is None else min(int(samples_per_epoch), n_train)

    weights = loss_weights or {
        "g": 2.0,
        "e": 15.0,
        "e_noload": 0.5,
        "r": 0.5,
        "nll": 1.0,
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
    modes = ("full", "no_orientation", "no_load")
    history = []

    with ProcessPoolExecutor(
        max_workers=loader_workers,
        initializer=_init_loader,
        initargs=(str(dataset_root),),
    ) as pool:
        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            model.train()
            order = rng.permutation(n_train)[:n_epoch]
            tasks = []
            for rec_idx in order:
                mode = str(rng.choice(modes, p=mode_probs))
                budgets = TRAIN_BUDGETS_FULL if mode == "full" else TRAIN_BUDGETS_PARTIAL
                budget = int(rng.choice(budgets))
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
                    f_logs = stats_by_mode["full"]
                    f_str = ""
                    if f_logs:
                        gt = math.sqrt(np.mean([x["G_t2"] for x in f_logs]))
                        et = math.sqrt(np.mean([x["E_t2"] for x in f_logs]))
                        na = float(np.mean([x["nll_a"] for x in f_logs]))
                        f_str = f" | full G_t={gt:.4f} E_t={et:.5f} NLL_A={na:.4f}"
                    print(
                        f"Epoch {epoch}/{epochs} [{idx+1}/{len(tasks)}] ({el:.1f}s, upd={updates}, skip={skipped}){f_str}",
                        flush=True,
                    )

            dt = time.perf_counter() - t0
            summary = {"epoch": epoch, "seconds": dt, "updates": updates, "skipped": skipped, "lr": optimizer.param_groups[0]["lr"]}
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
            history.append(summary)
            ckpt_path = output_dir / f"checkpoint_ep{epoch:02d}.pt"
            model.save_checkpoint(ckpt_path, extra={"epoch": epoch, "train_summary": summary})
            (output_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    return history
