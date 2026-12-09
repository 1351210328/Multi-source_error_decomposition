"""Versioned training & official Validation evaluation runner for Model H (PhyJ-DGP)."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_competition.metrics import COORDINATES, SQUARED
from src.model_competition.panels import panels
from src.model_competition.validation import evaluate
from src.models.ger_phyj.model import PhyJDGP, PhyJPredictor
from src.models.ger_phyj.train import collect_train_graph_stats, train_phyj_dgp
from src.models.ger_physics.model import PhysicsModel
from src.models.ger_v0.data import Production
from src.models.ger_v0.model import Model as V0Model


def summarize_panel(panel_out: dict, budgets: tuple[int, ...]) -> dict:
    models = panel_out["models"]
    core = panel_out["core"]
    jcov = panel_out["joint_coverage"]
    jprob = panel_out["joint"]
    mnll = panel_out["marginal_nll"]
    uniq = sorted(set(models))
    out = {}
    for bi, b in enumerate(budgets):
        per_m = np.stack([core[models == m, bi].mean(0) for m in uniq])
        vals = per_m.mean(0)
        vals = np.where(SQUARED, np.sqrt(np.maximum(vals, 0.0)), vals)
        row = {k: float(v) for k, v in zip(COORDINATES, vals)}
        row["A_joint_cov95"] = float(np.mean([jcov[models == m, bi, 0, 2].mean() for m in uniq]))
        row["B_joint_cov95"] = float(np.mean([jcov[models == m, bi, 1, 2].mean() for m in uniq]))
        row["A_es"] = float(np.mean([jprob[models == m, bi, 0, 1].mean() for m in uniq]))
        row["A_vs"] = float(np.mean([jprob[models == m, bi, 0, 2].mean() for m in uniq]))
        row["A_marginal_nll"] = float(np.mean([mnll[models == m, bi, 0].mean() for m in uniq]))
        row["B_marginal_nll"] = float(np.mean([mnll[models == m, bi, 1].mean() for m in uniq]))
        out[str(b)] = row
    return out


def fmt_row(m: dict) -> str:
    return (
        f"G_t={m['G_t']:.4f} G_r={m['G_r']:.5f} E_t={m['E_t']:.5f} E_r={m['E_r']:.5f} | "
        f"A_pos={m['A_position_mm']:.4f} A_rot={m['A_rotation_deg']:.5f} "
        f"A_Rt={m['A_R_t']:.4f} A_Rr={m['A_R_r']:.4f} A_nll={m['A_joint_nll']:.4f} cov95={m['A_joint_cov95']:.3f} | "
        f"B_pos={m['B_position_mm']:.4f} B_nll={m['B_joint_nll']:.4f}"
    )


def file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_validation_suite(
    model_cpu: PhyJDGP,
    ds: Production,
    ref: dict,
    monitor: list,
    val_all: list,
    workers: int,
    *,
    run_full_2120: bool = True,
) -> dict:
    model_cpu.eval()
    predictor = PhyJPredictor(model_cpu)
    val_res = {}

    for view, budgets in (
        ("full", (32, 128, 512)),
        ("no_orientation", (32, 128, 512)),
        ("no_load", (32, 128, 512)),
    ):
        t0 = time.perf_counter()
        ev = evaluate(ds, monitor, predictor, ref, workers=workers, view=view, budgets=budgets)
        dt = time.perf_counter() - t0
        s = summarize_panel(ev, budgets)
        val_res[f"mon424_{view}"] = {"seconds": dt, "metrics": s}
        for b in budgets:
            print(f"  [mon424 {view:14s} b={b:3d}] ({dt:.1f}s) | " + fmt_row(s[str(b)]), flush=True)

    if run_full_2120:
        t0 = time.perf_counter()
        ev = evaluate(ds, val_all, predictor, ref, workers=workers, view="full", budgets=(512,))
        dt = time.perf_counter() - t0
        s = summarize_panel(ev, (512,))
        val_res["val2120_full"] = {"seconds": dt, "metrics": s}
        print(f"  [val2120 full          b=512] ({dt:.1f}s) | " + fmt_row(s["512"]), flush=True)

    return val_res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=str, required=True, help="Unique version tag, e.g. v0_1_proto")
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
        "--output-root",
        type=Path,
        default=Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/experiments/model_h_phyj_dgp"),
    )
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--gn-steps", type=int, default=3)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--loader-workers", type=int, default=12)
    parser.add_argument("--eval-workers", type=int, default=32)
    parser.add_argument("--samples-per-epoch", type=int, default=None)
    parser.add_argument("--skip-epoch0-eval", action="store_true")
    args = parser.parse_args()

    out_dir = args.output_root / args.version
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== Model H (PhyJ-DGP) version={args.version} | out={out_dir} | device={args.device} ===", flush=True)

    ds = Production(args.dataset)
    base = V0Model.load(args.prereq / "main" / "inputs.npz")
    phys = PhysicsModel.load(args.prereq / "main" / "graph.npz", base)
    ref = json.loads((args.prereq / "reference.json").read_text(encoding="utf-8"))["reference"]

    t_stat = time.perf_counter()
    graph_stats = collect_train_graph_stats(ds)
    print(f"Collected Train-only robot graph stats in {time.perf_counter() - t_stat:.1f}s", flush=True)

    cfg = {
        "version": args.version,
        "hidden": args.hidden,
        "steps": 3,
        "g_rank": 8,
        "e_rank": 2,
        "eta": 0.3,
        "gn_steps": args.gn_steps,
        "eb_refine": True,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "samples_per_epoch": args.samples_per_epoch,
        "test_authorized": False,
    }

    model = PhyJDGP(
        base=base,
        graph_stats=graph_stats,
        phys_mean=phys.mean,
        phys_chol=phys.chol,
        phys_shared=phys.shared,
        phys_row=phys.row,
        config=cfg,
    )
    n_params = sum(p.numel() for p in model.parameters())
    cfg["num_parameters"] = n_params
    print(f"Initialized PhyJDGP: {n_params:,} trainable parameters", flush=True)

    _, monitor = panels(ds)
    val_all = ds.records("Validation")

    report = {"config": cfg, "validation": {}}

    if not args.skip_epoch0_eval:
        print("--- Epoch 0 (Anchored Init) Validation (mon424) ---", flush=True)
        model.to("cpu")
        report["validation"]["epoch_00"] = run_validation_suite(
            model, ds, ref, monitor, val_all, args.eval_workers, run_full_2120=False
        )

    # Train on GPU/CPU strictly using Train split
    model.to(args.device)
    t_train = time.perf_counter()
    history = train_phyj_dgp(
        model=model,
        dataset_root=args.dataset,
        reference=ref,
        output_dir=out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        loader_workers=args.loader_workers,
        samples_per_epoch=args.samples_per_epoch,
    )
    train_seconds = time.perf_counter() - t_train
    report["train_seconds"] = train_seconds
    report["train_history"] = history
    print(f"--- Training complete in {train_seconds/60.0:.2f} min ---", flush=True)

    # Evaluate final checkpoint on Validation (mon424 multi-view/multi-budget + full 2120 full b=512)
    best_ckpt = out_dir / f"checkpoint_ep{args.epochs:02d}.pt"
    model_eval = PhyJDGP.load_checkpoint(best_ckpt, base, device="cpu")
    print(f"--- Final Validation Evaluation ({best_ckpt.name}) ---", flush=True)
    report["validation"][f"epoch_{args.epochs:02d}"] = run_validation_suite(
        model_eval, ds, ref, monitor, val_all, args.eval_workers, run_full_2120=True
    )
    report["final_checkpoint"] = {
        "path": str(best_ckpt),
        "sha256": file_sha256(best_ckpt),
    }

    # Log learned scalar hyperparameters for interpretability
    hp = model_eval.hyperprior
    report["learned_scalars"] = {
        "kappa": torch.exp(hp.log_kappa).detach().tolist(),
        "eb_strength": torch.sigmoid(hp.eb_gate).detach().tolist(),
        "gn_damping": float((0.25 + 0.75 * torch.sigmoid(hp.gn_logit)).detach().item()),
        "g_global_scale": torch.exp(hp.g_global_logscale).detach().tolist(),
        "e_global_scale": float(torch.exp(hp.e_global_logscale).detach().item()),
    }

    summary_path = out_dir / "validation_report.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("SAVED REPORT:", summary_path, flush=True)


if __name__ == "__main__":
    main()
