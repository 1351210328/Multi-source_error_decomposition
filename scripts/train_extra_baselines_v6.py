"""GPU Trainer & Strict Validation Selector for DeepMLP_v6 (20 ep) and Phys+MLP_v6 (20 ep).

Both models train strictly on GER-v6 Train (7,420 installs) with CosineAnnealingLR and
select best.pt strictly on Validation (Val424 monitor + full Validation 2,120 audit).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docs.geu_v5.geu_v5.physics import chart_log, skew  # noqa: E402
from src.ger_v6.data_v6 import ProductionV6, RecordV6  # noqa: E402
from src.models.ger_phyj.basis import build_basis  # noqa: E402
from src.models.ger_phyj.neural_basis import extract_chainless_features  # noqa: E402
from src.models.ger_phyj_v6.baselines_extra_v6 import (  # noqa: E402
    PhysMLPBaselineV6,
    PhysMLPPredictorV6,
    solve_phys_ls_core,
)
from src.models.ger_phyj_v6.deep_baseline_v6 import (  # noqa: E402
    DeepMLPBaselineV6,
    DeepMLPPredictorV6,
)
from src.models.ger_phyj_v6.eval_v6 import (  # noqa: E402
    evaluate_split_v6,
    fmt_v6_row,
    strip_raw_rows,
    validation_monitor_panel_v6,
)
from src.models.ger_phyj_v6.train_v6 import (  # noqa: E402
    ALL_VIEWS_V6,
    DEFAULT_VIEW_PROBS_V6,
    PARTIAL_BUDGETS_V6,
)
from src.models.ger_v0.public import Robot  # noqa: E402


_W_DS: ProductionV6 | None = None
_W_ANCHOR: dict | None = None


def _init_worker(ds_root: str, manifest_path: str, report_dir: str, anchor_path: str) -> None:
    torch.set_num_threads(1)
    global _W_DS, _W_ANCHOR
    _W_DS = ProductionV6(Path(ds_root), manifest_path=Path(manifest_path), report_dir=Path(report_dir))
    with np.load(anchor_path, allow_pickle=False) as d:
        _W_ANCHOR = {
            "mu_z": d["phys_mean"].astype(np.float64),
            "chol_z": d["phys_chol"].astype(np.float64),
            "obs_sd": np.sqrt(
                np.maximum(d["r_mean_sd"].astype(np.float64), 1e-4) ** 2
                + np.maximum(d["r_arrival_sd"].astype(np.float64), 1e-5) ** 2
            ),
        }


def _prep_episode(job: tuple[RecordV6, int, str, int, int, bool]) -> dict:
    assert _W_DS is not None and _W_ANCHOR is not None
    rec, fold, mode, budget, ep_seed, use_phys_ls = job
    rng = np.random.default_rng(ep_seed)
    grid = _W_DS.grid(rec, observations=True)
    truth = _W_DS.train_labels(rec)
    ep = _W_DS.episodes(rec, grid, repeats=1)[fold]

    sup_idx = ep.support[:budget]
    sq, sl, sk = sup_idx.T
    n = len(sq)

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
    q_all = np.vstack((q_sup, q_qry))
    nom_sup = grid.nominal[sq, sl]
    nom_qry = grid.nominal[qq, ql]
    nom_all = np.concatenate((nom_sup, nom_qry), axis=0)
    act_sup = grid.actual[sq, sl, sk]

    g_true = truth["G"][qq, ql]
    e_true = truth["E"][qq, ql]
    r_mean_true = truth["R_mean"][sel_q_ids]
    l_rand = rng.integers(0, len(grid.loads), size=m_sub)
    k_rand = rng.integers(0, 3, size=m_sub)
    r_arr_true = truth["R"][sel_q_ids, l_rand, k_rand]

    robot = Robot.from_public(grid.robot_view(mode))
    has_load = mode not in ("no_load", "native")
    mass_all = np.concatenate((grid.loads[sl], grid.loads[ql])) if has_load else None
    com_all = np.vstack((grid.com[sl], grid.com[ql])) if has_load else None
    rating = float(robot.features[228]) if bool(robot.features[229]) else None
    rx_all, _ = extract_chainless_features(q_all, nom_all, mass_all, com_all, rating)

    has_rot = mode != "no_orientation"
    y_sup = np.zeros((n, 6), dtype=np.float64)
    y_mask = np.zeros((n, 6), dtype=np.float32)
    if has_rot:
        y_sup = chart_log(act_sup @ np.linalg.inv(nom_sup))
        y_mask[:, :] = 1.0
    else:
        y_sup[:, :3] = 1000.0 * (act_sup[:, :3, 3] - nom_sup[:, :3, 3])
        y_mask[:, :3] = 1.0

    item = {
        "mode": mode,
        "rx_sup": rx_all[:n].astype(np.float32),
        "rx_qry": rx_all[n:].astype(np.float32),
        "y_sup": y_sup.astype(np.float32),
        "y_mask": y_mask,
        "q_inv": q_inv,
        "g_true": g_true,
        "e_true": e_true,
        "r_mean_true": r_mean_true,
        "r_arr_true": r_arr_true,
    }

    if use_phys_ls:
        design_all, b_mode, _ = build_basis(robot, q_all, mass_all, com_all)
        if design_all is not None and b_mode == "full":
            p00_m = nom_sup[:, :3, 3]
            g_ps, e_ps, g_pq, e_pq, _ = solve_phys_ls_core(
                design_all[:n], design_all[n:], y_sup, has_rot, p00_m,
                _W_ANCHOR["mu_z"], _W_ANCHOR["chol_z"], _W_ANCHOR["obs_sd"],
            )
            if has_rot:
                ge_ps = (g_ps + e_ps).astype(np.float32)
            else:
                H = np.zeros((n, 3, 6), dtype=np.float64)
                H[:, :, :3] = np.eye(3)[None]
                H[:, :, 3:] = -1000.0 * skew(p00_m)
                ge_ps = np.zeros((n, 6), dtype=np.float32)
                ge_ps[:, :3] = np.einsum("nka,na->nk", H, g_ps + e_ps).astype(np.float32)
            item["ge_phys_sup"] = ge_ps
            item["g_phys_qry"] = g_pq.astype(np.float32)
            item["e_phys_qry"] = e_pq.astype(np.float32)
            item["has_phys"] = 1.0
        else:
            item["ge_phys_sup"] = np.zeros((n, 6), dtype=np.float32)
            item["g_phys_qry"] = np.zeros((len(qq), 6), dtype=np.float32)
            item["e_phys_qry"] = np.zeros((len(qq), 6), dtype=np.float32)
            item["has_phys"] = 0.0
    return item


def composite_val_score_v6(val_by_view: dict) -> float:
    total, w_sum = 0.0, 0.0
    for view, entry in val_by_view.items():
        m = entry["metrics"]["512"]
        w = 1.5 if view == "full" else 1.0
        sc = 1.5 * m["G_t"] + 1.5 * m["E_t"] + 0.8 * m["R_mean_t"] + 0.8 * m["joint_nll"] + 0.15 * m["field_kl"]
        total += w * sc
        w_sum += w
    return float(total / max(w_sum, 1e-6))


def _make_prod_ds(ds_root: Path, manifest: Path, report_dir: Path) -> ProductionV6:
    return ProductionV6(ds_root, manifest_path=manifest, report_dir=report_dir)


def _make_deep_pred(ckpt: Path) -> DeepMLPPredictorV6:
    return DeepMLPPredictorV6(DeepMLPBaselineV6.load_checkpoint(ckpt, device="cpu"))


def _make_phys_mlp_pred(ckpt: Path, anchor: Path) -> PhysMLPPredictorV6:
    return PhysMLPPredictorV6(PhysMLPBaselineV6.load_checkpoint(ckpt, device="cpu"), anchor)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("deep_mlp_v6", "phys_mlp_v6"), required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/split_manifest_v6.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--loader-workers", type=int, default=8)
    parser.add_argument("--eval-workers", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=2)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    anchor_path = args.artifacts_dir / "phys_anchor_v6.npz"
    ref = json.loads((args.artifacts_dir / "reference_v6.json").read_text(encoding="utf-8"))
    with np.load(anchor_path, allow_pickle=False) as d:
        rx_mean = d["v0_rx_mean"]
        rx_sd = d["v0_rx_sd"]

    use_phys_ls = args.model == "phys_mlp_v6"
    if use_phys_ls:
        model: nn.Module = PhysMLPBaselineV6(rx_mean, rx_sd, np.asarray(ref["axis"], dtype=np.float32)).to(args.device)
    else:
        model = DeepMLPBaselineV6(rx_mean, rx_sd, np.asarray(ref["axis"], dtype=np.float32)).to(args.device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{args.model}] device={args.device} epochs={args.epochs} params={n_params:,}", flush=True)

    ds_factory = partial(_make_prod_ds, args.dataset, args.manifest, args.report_dir)
    ds = ds_factory()
    train_recs = ds.records("Train")
    val_mon = validation_monitor_panel_v6(ds, per_model=8)
    val_all = ds.records("Validation")

    dev = torch.device(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    ge_scale = torch.tensor(ref["ge"], dtype=torch.float64, device=dev)
    r_scale = torch.tensor(ref["r"], dtype=torch.float64, device=dev)
    axis_scale = torch.tensor(ref["axis"], dtype=torch.float64, device=dev)
    rng = np.random.default_rng(args.seed)

    history = []
    epoch_scores = {}
    t_all = time.perf_counter()

    with ProcessPoolExecutor(
        max_workers=args.loader_workers,
        initializer=_init_worker,
        initargs=(str(args.dataset), str(args.manifest), str(args.report_dir), str(anchor_path)),
    ) as pool:
        for ep in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            model.train()
            order = rng.permutation(len(train_recs))
            jobs = []
            for idx in order:
                mode = str(rng.choice(ALL_VIEWS_V6, p=DEFAULT_VIEW_PROBS_V6))
                fold = int(rng.integers(0, 2))
                budget = int(rng.choice(PARTIAL_BUDGETS_V6))
                ep_seed = int(rng.integers(0, 2**31 - 1))
                jobs.append((train_recs[idx], fold, mode, budget, ep_seed, use_phys_ls))

            loss_sum, n_ok = 0.0, 0
            opt.zero_grad(set_to_none=True)
            acc = 0

            for item in pool.map(_prep_episode, jobs, chunksize=8):
                rx_sup = torch.as_tensor(item["rx_sup"], dtype=torch.float32, device=dev)
                rx_qry = torch.as_tensor(item["rx_qry"], dtype=torch.float32, device=dev)
                y_sup = torch.as_tensor(item["y_sup"], dtype=torch.float32, device=dev)
                y_mask = torch.as_tensor(item["y_mask"], dtype=torch.float32, device=dev)
                q_inv = torch.as_tensor(item["q_inv"], dtype=torch.long, device=dev)
                g_true = torch.as_tensor(item["g_true"], dtype=torch.float64, device=dev)
                e_true = torch.as_tensor(item["e_true"], dtype=torch.float64, device=dev)
                rm_true = torch.as_tensor(item["r_mean_true"], dtype=torch.float64, device=dev)
                ra_true = torch.as_tensor(item["r_arr_true"], dtype=torch.float64, device=dev)

                if use_phys_ls:
                    g_hat, e_hat, rm_cond, rsd_cond = model(
                        rx_sup, y_sup, y_mask,
                        torch.as_tensor(item["ge_phys_sup"], dtype=torch.float32, device=dev),
                        rx_qry,
                        torch.as_tensor(item["g_phys_qry"], dtype=torch.float32, device=dev),
                        torch.as_tensor(item["e_phys_qry"], dtype=torch.float32, device=dev),
                        float(item["has_phys"]),
                    )
                else:
                    g_hat, e_hat, rm_cond, rsd_cond = model(rx_sup, y_sup, y_mask, rx_qry)

                m_cfg = len(rm_true)
                rm_hat = torch.zeros((m_cfg, 6), dtype=torch.float64, device=dev)
                rv_hat = torch.zeros((m_cfg, 6), dtype=torch.float64, device=dev)
                cnt = torch.zeros((m_cfg, 1), dtype=torch.float64, device=dev)
                rm_hat.index_add_(0, q_inv, rm_cond)
                rv_hat.index_add_(0, q_inv, rsd_cond ** 2)
                cnt.index_add_(0, q_inv, torch.ones((len(q_inv), 1), dtype=torch.float64, device=dev))
                rm_hat = rm_hat / torch.clamp(cnt, min=1.0)
                rv_hat = torch.clamp(rv_hat / torch.clamp(cnt, min=1.0), min=1e-10)

                err_g = g_hat - g_true
                err_e = e_hat - e_true
                loss_g = (err_g[:, :3].pow(2).sum(-1).mean() / (ge_scale[0] ** 2)) + 0.5 * (
                    err_g[:, 3:].pow(2).sum(-1).mean() / (ge_scale[1] ** 2)
                )
                loss_e = (err_e[:, :3].pow(2).sum(-1).mean() / (ge_scale[2] ** 2)) + 0.5 * (
                    err_e[:, 3:].pow(2).sum(-1).mean() / (ge_scale[3] ** 2)
                )
                err_rm = rm_hat - rm_true
                loss_rm = (err_rm[:, :3].pow(2).sum(-1).mean() / (r_scale[0] ** 2)) + 0.5 * (
                    err_rm[:, 3:].pow(2).sum(-1).mean() / (r_scale[1] ** 2)
                )
                diff_arr = (ra_true - rm_hat) / axis_scale[None, :]
                var_norm = torch.clamp(rv_hat / (axis_scale[None, :] ** 2), min=1e-6)
                nll = 0.5 * (torch.log(var_norm) + (diff_arr ** 2) / var_norm + math.log(2.0 * math.pi)).mean()

                loss = 2.0 * loss_g + 2.0 * loss_e + 1.0 * loss_rm + 0.6 * nll
                if not torch.isfinite(loss):
                    continue
                (loss / float(args.batch_size)).backward()
                loss_sum += float(loss.item())
                n_ok += 1
                acc += 1
                if acc >= args.batch_size:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    acc = 0

            if acc > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

            cur_lr = float(opt.param_groups[0]["lr"])
            sched.step()
            dt = time.perf_counter() - t0
            ckpt = args.out_dir / f"epoch_{ep:02d}.pt"
            model.save_checkpoint(ckpt, extra={"epoch": ep, "loss": loss_sum / max(n_ok, 1), "lr": cur_lr})
            rec_ep = {
                "epoch": ep,
                "loss": loss_sum / max(n_ok, 1),
                "lr": cur_lr,
                "seconds": dt,
                "n_ok": n_ok,
            }
            print(f"[{args.model} ep={ep:02d}/{args.epochs:02d}] loss={rec_ep['loss']:.4f} lr={cur_lr:.2e} ({dt:.1f}s)", flush=True)

            if (ep % args.eval_every == 0) or (ep == args.epochs) or (ep == 1):
                pred_fac = partial(_make_phys_mlp_pred, ckpt, anchor_path) if use_phys_ls else partial(_make_deep_pred, ckpt)
                mon_res = {}
                for view in ALL_VIEWS_V6:
                    ev = evaluate_split_v6(
                        pred_fac, ds_factory, val_mon, ref,
                        view=view, budgets=(512,), workers=args.eval_workers, role_tag=731,
                    )
                    mon_res[view] = strip_raw_rows(ev)
                    print(f"    [Val424 ep={ep:02d} {view:14s}] | {fmt_v6_row(ev['metrics']['512'])}", flush=True)
                sc = composite_val_score_v6(mon_res)
                epoch_scores[ep] = {"score": sc, "ckpt": str(ckpt)}
                rec_ep["val_monitor"] = {"score": sc, "mon": mon_res}
                print(f"    -> Val Selection Score ep={ep:02d}: {sc:.5f}", flush=True)

            history.append(rec_ep)

    best_ep = min(epoch_scores, key=lambda e: epoch_scores[e]["score"])
    best_ckpt = args.out_dir / "best.pt"
    shutil.copy2(epoch_scores[best_ep]["ckpt"], best_ckpt)
    print(f"\n[{args.model}] Selected best epoch = {best_ep} (score={epoch_scores[best_ep]['score']:.5f}) -> {best_ckpt}", flush=True)

    # Full Validation (2,120) audit on best.pt
    pred_fac_best = partial(_make_phys_mlp_pred, best_ckpt, anchor_path) if use_phys_ls else partial(_make_deep_pred, best_ckpt)
    val_2120 = {}
    for view in ALL_VIEWS_V6:
        ev = evaluate_split_v6(
            pred_fac_best, ds_factory, val_all, ref,
            view=view, budgets=(512,), workers=args.eval_workers, role_tag=731,
        )
        val_2120[view] = strip_raw_rows(ev)
        print(f"  [VAL2120 {args.model} {view:14s}] | {fmt_v6_row(ev['metrics']['512'])}", flush=True)

    out_summary = {
        "version": "6.0.0",
        "model": args.model,
        "seed": args.seed,
        "epochs": args.epochs,
        "num_parameters": n_params,
        "train_seconds": time.perf_counter() - t_all,
        "best_epoch": best_ep,
        "epoch_scores": epoch_scores,
        "history": history,
        "validation_2120": val_2120,
    }
    (args.out_dir / "train_summary.json").write_text(
        json.dumps(out_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved {args.out_dir / 'train_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
