"""Step 3.1b: Train-internal Leave-Cluster-Out (LCO) Pseudo-OOD Generalization Audit.

Strictly uses ONLY Train installations (7,419 across 46 structural clusters):
- Splits Train's 46 clusters into 37 LCO-Train clusters (~5,900 installations) and
  9 unseen LCO-Val clusters (~1,500 installations).
- Fits RobotGraph standardization stats strictly on the 37 LCO-Train clusters.
- Trains candidate Model H regularization configs on GPU strictly on the 37 clusters.
- Evaluates zero-shot on the 9 unseen clusters (both model-macro and cluster-macro)
  alongside frozen D_v4 to pick OOD-safe hyperparameters WITHOUT touching Test-OOD.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
from functools import partial
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np
import torch
torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_competition.evaluation_panel import masked_order
from src.model_competition.evaluation_scores import Panel
from src.model_competition.metrics import score_pair
from src.model_competition.tasks import train_episodes
from src.model_competition.validation import baseline_pair, public_request
from src.models.ger_phyj.model import PhyJDGP, PhyJPredictor
from src.models.ger_phyj.test_eval import summarize_eval
from src.models.ger_phyj.train import collect_train_graph_stats, train_phyj_dgp
from src.models.ger_physics.model import PhysicsModel
from src.models.ger_v0.data import ROOT as REPO_ROOT, Episode, Grid, Production, json_read
from src.models.ger_v0.model import Model as V0Model


def _score_lco_record(ds: Production, rec, idx: int, predict, ref: dict, view: str, budgets: tuple[int, ...]) -> dict:
    with np.load(ds.root / rec.directory / "observations.npz", allow_pickle=False) as src:
        grid = Grid(
            src["q_rad"], src["nominal_m"], src["payload_kg"],
            src["payload_com_m"], ds.assets[rec.signature], src["pose_m"],
        )
    with np.load(ds.root / rec.directory / "episodes.npz", allow_pickle=False) as src:
        folds = tuple(Episode(grid, src, fold) for fold in (0, 1))
    ge_all, r_all = ds.train_labels(rec)
    truth = {"G": ge_all[..., :6], "E": ge_all[..., 6:], "R": r_all}
    fold_stats = []
    for ep in folds:
        if view in ("native", "no_load"):
            ep = masked_order(ep, rec.directory)
        panel = Panel(ep, ref["cuts"], np.random.SeedSequence([919, idx, ep.fold]))
        scores = []
        for req in public_request(ep, view, rec.directory, budgets):
            pred = predict(req)
            core, aux = score_pair(ep, truth, pred, panel, ref)
            scores.append(dict(core=core, **aux))
        fold_stats.append({k: np.stack([row[k] for row in scores]) for k in scores[0]})
    return {k: (fold_stats[0][k] + fold_stats[1][k]) / 2.0 for k in fold_stats[0]}


_LCO_CB = None


def _init_lco(cb):
    global _LCO_CB
    torch.set_num_threads(1)
    _LCO_CB = cb


def _run_lco(job):
    return _LCO_CB(*job)


def eval_lco_subset(
    ds: Production,
    records: list,
    clusters_map: dict[str, str],
    predictor,
    ref: dict,
    *,
    view: str = "full",
    budgets: tuple[int, ...] = (512,),
    workers: int = 32,
) -> dict:
    jobs = [(rec, i) for i, rec in enumerate(records)]
    cb = partial(_score_lco_record, ds, predict=predictor, ref=ref, view=view, budgets=budgets)
    ctx = mp.get_context("fork")
    with ctx.Pool(workers, initializer=_init_lco, initargs=(cb,)) as pool:
        stats = list(pool.imap(_run_lco, jobs))
    arrays = {k: np.stack([s[k] for s in stats]) for k in stats[0]}
    return dict(
        ids=np.array([r.directory for r in records]),
        models=np.array([r.model for r in records]),
        clusters=np.array([clusters_map[r.model] for r in records]),
        **arrays,
    )


def fmt(m: dict) -> str:
    return (
        f"G_t={m['G_t']:.4f} G_r={m['G_r']:.5f} E_t={m['E_t']:.5f} E_r={m['E_r']:.5f} | "
        f"A_pos={m['A_position_mm']:.4f} A_nll={m['A_joint_nll']:.4f} cov95={m['A_joint_cov95']:.3f} | "
        f"B_nll={m['B_joint_nll']:.4f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--samples-per-epoch", type=int, default=2400)
    parser.add_argument("--eval-cap-per-model", type=int, default=30, help="Unseen-cluster eval installations per model")
    parser.add_argument("--loader-workers", type=int, default=16)
    parser.add_argument("--eval-workers", type=int, default=32)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("/home/ubuntu/robot_research/Multi-source_error_decomposition/datasets/generated/ger_v5_3_2_formal_repeat_shared_cb0c5719"),
    )
    parser.add_argument(
        "--prereq",
        type=Path,
        default=Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/deep_learning_formal/ger_frozen_20261206_v4_a2_geometry/prerequisites"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/experiments/model_h_phyj_dgp/v0_1_lco_audit"),
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    ds = Production(args.dataset)
    base = V0Model.load(args.prereq / "main" / "inputs.npz")
    phys = PhysicsModel.load(args.prereq / "main" / "graph.npz", base)
    ref = json.loads((args.prereq / "reference.json").read_text(encoding="utf-8"))["reference"]
    manifest = json_read(REPO_ROOT / "configs/split_manifest_v531.json")
    model_to_cluster = {m["model"]: str(m["structure"]) for m in manifest["models"]}

    train_recs = ds.records("Train")
    uniq_clusters = sorted({model_to_cluster[r.model] for r in train_recs})
    rng = np.random.default_rng(20261209)
    perm_c = rng.permutation(uniq_clusters)
    held_clusters = set(perm_c[:9].tolist())
    fit_clusters = set(perm_c[9:].tolist())

    fit_indices = [i for i, r in enumerate(train_recs) if model_to_cluster[r.model] in fit_clusters]
    held_recs_all = [r for r in train_recs if model_to_cluster[r.model] in held_clusters]
    # Balanced unseen-cluster evaluation panel (up to eval_cap_per_model per unseen model)
    by_m: dict[str, list] = {}
    for r in held_recs_all:
        by_m.setdefault(r.model, []).append(r)
    held_eval = []
    for m in sorted(by_m):
        held_eval.extend(by_m[m][: args.eval_cap_per_model])

    print(
        f"LCO Pseudo-OOD Split: {len(fit_clusters)} train clusters ({len(fit_indices)} inst) | "
        f"{len(held_clusters)} unseen clusters ({len(by_m)} unseen models, {len(held_eval)} eval inst)",
        flush=True,
    )

    graph_stats = collect_train_graph_stats(ds, allowed_indices=fit_indices)

    # Evaluate frozen D_v4 reference on the exact same held-out unseen clusters
    d_v4_pred = partial(baseline_pair, phys.joint())
    results = {
        "split": {
            "n_fit_clusters": len(fit_clusters),
            "n_held_clusters": len(held_clusters),
            "n_fit_installations": len(fit_indices),
            "held_models": sorted(by_m),
            "n_held_eval": len(held_eval),
        },
        "candidates": {},
    }
    print("--- Evaluating frozen D_v4 on 9 unseen clusters ---", flush=True)
    d_res = {}
    for view in ("full", "no_orientation"):
        ev = eval_lco_subset(ds, held_eval, model_to_cluster, d_v4_pred, ref, view=view, budgets=(512,), workers=args.eval_workers)
        s = summarize_eval(ev, (512,), include_cluster_macro=True)
        d_res[view] = s["512"]
        print(f"  [LCO-OOD D_v4     {view:14s}] " + fmt(s["512"]), flush=True)
    results["D_v4"] = d_res

    # Candidate regularization configs for OOD generalization selection (strictly Train-internal!)
    candidates = [
        {"name": "h128_do00_wd1e3", "hidden": 128, "dropout": 0.00, "weight_decay": 1e-3},
        {"name": "h96_do05_wd1e3",  "hidden": 96,  "dropout": 0.05, "weight_decay": 1e-3},
        {"name": "h64_do10_wd2e3",  "hidden": 64,  "dropout": 0.10, "weight_decay": 2e-3},
    ]

    for cand in candidates:
        cname = cand["name"]
        cdir = args.output / cname
        print(f"\n=== Training LCO Candidate {cname} on {args.device} ===", flush=True)
        cfg = {
            "version": f"lco_{cname}",
            "hidden": cand["hidden"],
            "steps": 3,
            "g_rank": 8,
            "e_rank": 2,
            "dropout": cand["dropout"],
            "use_neural_basis": False,  # focus LCO audit cleanly on KG-HyperPrior OOD capacity
            "eta": 0.3,
            "gn_steps": 3,
            "eb_refine": True,
            "positive_e": True,
            "joint_marginalize": True,
        }
        model = PhyJDGP(base, graph_stats, phys.mean, phys.chol, phys.shared, phys.row, config=cfg).to(args.device)
        t0 = time.perf_counter()
        train_phyj_dgp(
            model=model,
            dataset_root=args.dataset,
            reference=ref,
            output_dir=cdir,
            epochs=args.epochs,
            batch_size=32,
            lr=2.5e-3,
            weight_decay=cand["weight_decay"],
            seed=17,
            loader_workers=args.loader_workers,
            samples_per_epoch=args.samples_per_epoch,
            allowed_indices=fit_indices,
            modes=("full", "no_orientation", "no_load"),
            mode_probs=(0.55, 0.25, 0.20),
        )
        dt = time.perf_counter() - t0
        m_eval = PhyJDGP.load_checkpoint(cdir / f"checkpoint_ep{args.epochs:02d}.pt", base, device="cpu")
        pred = PhyJPredictor(m_eval)
        c_res = {"train_seconds": dt, "config": cand, "views": {}}
        for view in ("full", "no_orientation", "no_load"):
            ev = eval_lco_subset(ds, held_eval, model_to_cluster, pred, ref, view=view, budgets=(512,), workers=args.eval_workers)
            s = summarize_eval(ev, (512,), include_cluster_macro=True)
            c_res["views"][view] = s["512"]
            print(f"  [LCO-OOD {cname:16s} {view:14s}] " + fmt(s["512"]), flush=True)
        results["candidates"][cname] = c_res

    out_path = args.output / "lco_pseudo_ood_report.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("SAVED:", out_path, flush=True)


if __name__ == "__main__":
    main()
