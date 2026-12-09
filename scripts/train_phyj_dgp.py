"""Versioned GPU training, Validation selection & optional Test-ID/OOD evaluation for Model H."""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_competition.metrics import COORDINATES, SQUARED
from src.model_competition.panels import panels
from src.model_competition.validation import evaluate
from src.models.ger_phyj.model import PhyJDGP, PhyJPredictor
from src.models.ger_phyj.test_eval import ReadOnlyTestDataset, evaluate_test_split, summarize_eval
from src.models.ger_phyj.train import ALL_VIEWS, collect_train_graph_stats, train_phyj_dgp
from src.models.ger_physics.model import PhysicsModel
from src.models.ger_v0.data import Production
from src.models.ger_v0.model import Model as V0Model


def fmt_row(m: dict) -> str:
    return (
        f"G_t={m['G_t']:.4f} G_r={m['G_r']:.5f} E_t={m['E_t']:.5f} E_r={m['E_r']:.5f} | "
        f"A_pos={m['A_position_mm']:.4f} A_rot={m['A_rotation_deg']:.5f} "
        f"A_Rt={m['A_R_t']:.4f} A_nll={m['A_joint_nll']:.4f} cov95={m['A_joint_cov95']:.3f} | "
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
    views: tuple[str, ...] = ALL_VIEWS,
    budgets: tuple[int, ...] = (32, 128, 512),
    *,
    run_full_2120: bool = True,
) -> dict:
    model_cpu.eval()
    predictor = PhyJPredictor(model_cpu)
    val_res = {}
    for view in views:
        t0 = time.perf_counter()
        ev = evaluate(ds, monitor, predictor, ref, workers=workers, view=view, budgets=budgets)
        dt = time.perf_counter() - t0
        s = summarize_eval(ev, budgets)
        val_res[f"mon424_{view}"] = {"seconds": dt, "metrics": s}
        for b in budgets:
            print(f"  [mon424 {view:14s} b={b:3d}] ({dt:.1f}s) | " + fmt_row(s[str(b)]), flush=True)

    if run_full_2120:
        t0 = time.perf_counter()
        ev = evaluate(ds, val_all, predictor, ref, workers=workers, view="full", budgets=(512,))
        dt = time.perf_counter() - t0
        s = summarize_eval(ev, (512,))
        val_res["val2120_full"] = {"seconds": dt, "metrics": s}
        print(f"  [val2120 full          b=512] ({dt:.1f}s) | " + fmt_row(s["512"]), flush=True)
        val_res["_val2120_raw"] = ev
    return val_res


def composite_val_score(mon_res: dict) -> float:
    """Scalar Validation selection score across evaluated views (strictly Validation-only!)."""
    score = 0.0
    if "mon424_full" in mon_res:
        m512 = mon_res["mon424_full"]["metrics"].get("512") or list(mon_res["mon424_full"]["metrics"].values())[-1]
        score += 2.0 * (m512["G_t"] + m512["G_r"]) + 5.0 * (m512["E_t"] + m512["E_r"]) + 1.5 * m512["A_joint_nll"] + 1.0 * m512["B_joint_nll"]
    if "mon424_no_orientation" in mon_res:
        m = list(mon_res["mon424_no_orientation"]["metrics"].values())[-1]
        score += 0.5 * (m["G_t"] + m["E_t"] + m["A_joint_nll"])
    if "mon424_no_physical" in mon_res:
        m = list(mon_res["mon424_no_physical"]["metrics"].values())[-1]
        score += 0.5 * (m["G_t"] + m["E_t"] + m["A_joint_nll"])
    if "mon424_native" in mon_res:
        m = list(mon_res["mon424_native"]["metrics"].values())[-1]
        score += 0.4 * (m["G_t"] + m["E_t"] + m["A_joint_nll"])
    return float(score)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=str, required=True)
    parser.add_argument("--ablation", type=str, default=None)
    parser.add_argument("--views", type=str, default="full,no_orientation,no_load,no_physical,native")
    parser.add_argument("--mode-probs", type=str, default="0.36,0.20,0.14,0.15,0.15")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--neural-width", type=int, default=256)
    parser.add_argument("--gn-steps", type=int, default=3)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--loader-workers", type=int, default=16)
    parser.add_argument("--eval-workers", type=int, default=32)
    parser.add_argument("--samples-per-epoch", type=int, default=None)
    parser.add_argument("--eval-test-after-val", action="store_true")
    parser.add_argument("--test-views", type=str, default="full,no_orientation,no_load,no_physical,native")
    parser.add_argument("--test-budgets", type=str, default="32,128,512")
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
    args = parser.parse_args()

    out_dir = args.output_root / args.version
    out_dir.mkdir(parents=True, exist_ok=True)
    views = tuple(v.strip() for v in args.views.split(",") if v.strip())
    mode_probs = tuple(float(x.strip()) for x in args.mode_probs.split(",") if x.strip())
    print(f"=== Model H (PhyJ-DGP) version={args.version} ablation={args.ablation} device={args.device} ===", flush=True)

    ds = Production(args.dataset)
    base = V0Model.load(args.prereq / "main" / "inputs.npz")
    phys = PhysicsModel.load(args.prereq / "main" / "graph.npz", base)
    ref = json.loads((args.prereq / "reference.json").read_text(encoding="utf-8"))["reference"]
    graph_stats = collect_train_graph_stats(ds)

    cfg = {
        "version": args.version,
        "ablation": args.ablation,
        "hidden": args.hidden,
        "steps": 3,
        "g_rank": 8,
        "e_rank": 2,
        "dropout": args.dropout,
        "use_neural_basis": True,
        "neural_width": args.neural_width,
        "neural_dropout": 0.05,
        "eta": 0.3,
        "gn_steps": args.gn_steps,
        "eb_refine": True,
        "positive_e": True,
        "joint_marginalize": True,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "samples_per_epoch": args.samples_per_epoch,
        "views": list(views),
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
    cfg["num_parameters"] = sum(p.numel() for p in model.parameters())
    print(f"Initialized PhyJDGP: {cfg['num_parameters']:,} trainable params (device={args.device})", flush=True)

    _, monitor = panels(ds)
    val_all = ds.records("Validation")

    # Per-epoch Validation monitor callback for strict Validation-only checkpoint selection
    epoch_scores = {}

    def on_epoch_end(epoch: int, ckpt_path: Path):
        m_cpu = PhyJDGP.load_checkpoint(ckpt_path, base, device="cpu")
        print(f"--- Validation Monitor (Epoch {epoch}, b=512) ---", flush=True)
        mon = run_validation_suite(
            m_cpu, ds, ref, monitor, val_all, args.eval_workers,
            views=views, budgets=(512,), run_full_2120=False,
        )
        sc = composite_val_score(mon)
        epoch_scores[epoch] = {"score": sc, "ckpt": str(ckpt_path)}
        print(f"  [Val Selection Score ep={epoch:02d}] {sc:.5f}", flush=True)
        return {"score": sc, "mon": mon}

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
        weight_decay=args.weight_decay,
        seed=args.seed,
        loader_workers=args.loader_workers,
        samples_per_epoch=args.samples_per_epoch,
        modes=views,
        mode_probs=mode_probs,
        epoch_callback=on_epoch_end,
    )
    train_seconds = time.perf_counter() - t_train
    print(f"--- GPU Training complete in {train_seconds/60.0:.2f} min ---", flush=True)

    # Select best epoch strictly by Validation score
    best_ep = min(epoch_scores, key=lambda e: epoch_scores[e]["score"])
    best_ckpt = Path(epoch_scores[best_ep]["ckpt"])
    print(f"--- Selected Best Epoch on Validation: ep={best_ep:02d} ({best_ckpt.name}) ---", flush=True)

    model_eval = PhyJDGP.load_checkpoint(best_ckpt, base, device="cpu")
    val_final = run_validation_suite(
        model_eval, ds, ref, monitor, val_all, args.eval_workers,
        views=views, budgets=(32, 128, 512), run_full_2120=True,
    )
    raw_val = val_final.pop("_val2120_raw", None)
    if raw_val is not None:
        np.savez_compressed(
            out_dir / "val2120_full.npz",
            ids=raw_val["ids"], models=raw_val["models"],
            core=raw_val["core"], joint_coverage=raw_val["joint_coverage"], budgets=np.array([512]),
        )

    report = {
        "config": cfg,
        "train_seconds": train_seconds,
        "selected_epoch": best_ep,
        "epoch_val_scores": epoch_scores,
        "final_checkpoint": {"path": str(best_ckpt), "sha256": file_sha256(best_ckpt)},
        "validation": val_final,
        "train_history": [{k: v for k, v in h.items() if k != "val_monitor"} for h in history],
    }

    if args.eval_test_after_val:
        print(f"--- Finalized Model Read-Only Test-ID & Test-OOD Evaluation ({best_ckpt.name}) ---", flush=True)
        test_ds = ReadOnlyTestDataset(args.dataset)
        t_views = [v.strip() for v in args.test_views.split(",") if v.strip()]
        t_budgets = tuple(int(b.strip()) for b in args.test_budgets.split(",") if b.strip())
        predictor = PhyJPredictor(model_eval)
        raw_dir = out_dir / "test_panels"
        raw_dir.mkdir(parents=True, exist_ok=True)
        report["test"] = {}
        for split in ("Test-ID", "Test-OOD"):
            report["test"][split] = {}
            for tv in t_views:
                t0 = time.perf_counter()
                ev = evaluate_test_split(test_ds, split, predictor, ref, workers=args.eval_workers, view=tv, budgets=t_budgets)
                dt = time.perf_counter() - t0
                s = summarize_eval(ev, t_budgets, include_cluster_macro=(split == "Test-OOD"))
                report["test"][split][tv] = {"seconds": dt, "metrics": s}
                np.savez_compressed(
                    raw_dir / f"{split}_{tv}.npz",
                    ids=ev["ids"], models=ev["models"], clusters=ev["clusters"],
                    core=ev["core"], joint_coverage=ev["joint_coverage"], budgets=np.array(t_budgets),
                )
                for b in t_budgets:
                    print(f"  [{split:8s} {tv:14s} b={b:3d}] ({dt:.1f}s) | " + fmt_row(s[str(b)]), flush=True)

    summary_path = out_dir / "full_report.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("SAVED REPORT:", summary_path, flush=True)


if __name__ == "__main__":
    main()
