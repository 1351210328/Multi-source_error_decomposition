"""GPU Meta-Bayesian Training & Unified Validation (2,120) Selection for AO-LGP (v7) & Ablations."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from functools import partial
import json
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

from src.ger_v6.data_v6 import ProductionV6  # noqa: E402
from src.models.ger_aolgp_v7.aolgp_model import (  # noqa: E402
    AOLGPPredictorV7,
    AOLGPv7,
    VALID_ABLATIONS_V7,
)
from src.models.ger_aolgp_v7.aolgp_train import train_aolgp_v7  # noqa: E402
from src.models.ger_phyj_v6.eval_v6 import (  # noqa: E402
    evaluate_split_v6,
    fmt_v6_row,
    strip_raw_rows,
    validation_monitor_panel_v6,
)
from src.models.ger_phyj_v6.train_v6 import ALL_VIEWS_V6  # noqa: E402


def _make_prod_ds(ds_root: Path, manifest: Path, report_dir: Path) -> ProductionV6:
    return ProductionV6(ds_root, manifest_path=manifest, report_dir=report_dir)


def _make_aolgp_pred(ckpt: Path) -> AOLGPPredictorV7:
    return AOLGPPredictorV7(AOLGPv7.load_checkpoint(ckpt, device="cpu"))


def composite_val_score_v7(val_by_view: dict) -> float:
    """Unified Validation selection objective identical in weights to v6 for strict apple-to-apple fairness."""
    total = 0.0
    w_sum = 0.0
    for view, entry in val_by_view.items():
        m = entry["metrics"]["512"]
        w = 1.5 if view == "full" else 1.0
        sc = (
            1.5 * m["G_t"]
            + 1.5 * m["E_t"]
            + 0.8 * m["R_mean_t"]
            + 0.8 * m["joint_nll"]
            + 0.15 * m["field_kl"]
        )
        total += w * sc
        w_sum += w
    return float(total / max(w_sum, 1e-6))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/split_manifest_v6.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--pac-beta", type=float, default=0.015)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--loader-workers", type=int, default=8)
    parser.add_argument("--eval-workers", type=int, default=16)
    parser.add_argument("--samples-per-epoch", type=int, default=None)
    parser.add_argument("--ablation", default=None)
    parser.add_argument("--skip-val2120", action="store_true")
    args = parser.parse_args()

    if args.ablation not in VALID_ABLATIONS_V7:
        parser.error(f"Invalid ablation: {args.ablation}; valid={VALID_ABLATIONS_V7}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ref = json.loads((args.artifacts_dir / "reference_v6.json").read_text(encoding="utf-8"))
    graph_stats = json.loads((args.artifacts_dir / "graph_stats_v6.json").read_text(encoding="utf-8"))
    with np.load(args.artifacts_dir / "phys_anchor_v6.npz", allow_pickle=False) as d:
        phys_mean = d["phys_mean"]
        phys_chol = d["phys_chol"]
        phys_shared = d["phys_shared"]
        phys_row = d["phys_row"]
        r_mean_sd = d["r_mean_sd"]
        r_arrival_sd = d["r_arrival_sd"]
        r_length = d["r_length"]

    cfg = {
        "version": "7.0.0",
        "method": "AO-LGP",
        "hidden": args.hidden,
        "dropout": args.dropout,
        "steps": 3,
        "g_rank": 8,
        "e_rank": 2,
        "neural_width": 256,
        "neural_dropout": 0.05,
        "gn_steps": 3,
        "pac_beta": args.pac_beta,
        "seed": args.seed,
        "ablation": args.ablation,
    }
    model = AOLGPv7(
        graph_stats=graph_stats,
        phys_mean=phys_mean,
        phys_chol=phys_chol,
        phys_shared=phys_shared,
        phys_row=phys_row,
        r_mean_sd=r_mean_sd,
        r_arrival_sd=r_arrival_sd,
        r_length=r_length,
        config=cfg,
    ).to(args.device)
    cfg["num_parameters"] = sum(p.numel() for p in model.parameters())
    print(
        f"[AO-LGP v7] ablation={args.ablation} seed={args.seed} device={args.device} "
        f"params={cfg['num_parameters']:,}",
        flush=True,
    )

    ds_factory = partial(_make_prod_ds, args.dataset, args.manifest, args.report_dir)
    ds = ds_factory()
    val_mon = validation_monitor_panel_v6(ds, per_model=8)
    val_all = ds.records("Validation")

    epoch_scores = {}

    def on_epoch_end(ep_idx: int, ckpt: Path):
        mon_res = {}
        for view in ALL_VIEWS_V6:
            ev = evaluate_split_v6(
                partial(_make_aolgp_pred, ckpt), ds_factory, val_mon, ref,
                view=view, budgets=(512,), workers=args.eval_workers, role_tag=731,
            )
            mon_res[view] = strip_raw_rows(ev)
            print(f"  [Val424 ep={ep_idx:02d} {view:14s}] | {fmt_v6_row(ev['metrics']['512'])}", flush=True)
        sc = composite_val_score_v7(mon_res)
        epoch_scores[ep_idx] = {"score": sc, "ckpt": str(ckpt)}
        print(f"  -> Val Composite Score ep={ep_idx:02d}: {sc:.5f}", flush=True)
        return {"score": sc, "mon": mon_res}

    t0 = time.perf_counter()
    hist = train_aolgp_v7(
        model=model,
        ds_root=args.dataset,
        manifest_path=args.manifest,
        report_dir=args.report_dir,
        reference=ref,
        output_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        pac_beta=args.pac_beta,
        seed=args.seed,
        loader_workers=args.loader_workers,
        samples_per_epoch=args.samples_per_epoch,
        epoch_callback=on_epoch_end,
    )
    train_s = time.perf_counter() - t0
    best_ep = min(epoch_scores, key=lambda e: epoch_scores[e]["score"])
    best_ckpt = args.out_dir / "best.pt"
    shutil.copy2(epoch_scores[best_ep]["ckpt"], best_ckpt)
    print(f"Selected best epoch={best_ep} (train={train_s/60.0:.2f}m) -> {best_ckpt}", flush=True)

    # Full Validation (2,120) evaluation on selected best.pt across all 5 views
    val_full = {}
    if not args.skip_val2120:
        for view in ALL_VIEWS_V6:
            ev = evaluate_split_v6(
                partial(_make_aolgp_pred, best_ckpt), ds_factory, val_all, ref,
                view=view, budgets=(512,), workers=args.eval_workers, role_tag=731,
            )
            val_full[view] = strip_raw_rows(ev)
            print(f"[Val2120 best {view:14s}] ({ev['seconds']:.1f}s) | {fmt_v6_row(ev['metrics']['512'])}", flush=True)

    summary = {
        "version": "7.0.0",
        "method": "AO-LGP",
        "ablation": args.ablation,
        "seed": args.seed,
        "config": cfg,
        "train_seconds": train_s,
        "best_epoch": best_ep,
        "epoch_scores": epoch_scores,
        "validation_2120": val_full,
        "history": hist,
    }
    (args.out_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
