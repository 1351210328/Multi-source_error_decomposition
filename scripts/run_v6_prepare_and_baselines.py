"""Step 1: Fit GER-v6 Train-only artifacts + train & validate V0_v6, Phys_v6, and DeepMLP_v6."""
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
from src.models.ger_phyj_v6.priors_v6 import (  # noqa: E402
    PhysBaselineV6,
    V0BaselineV6,
    fit_train_artifacts_v6,
)
from src.models.ger_phyj_v6.train_v6 import ALL_VIEWS_V6, train_deep_mlp_v6  # noqa: E402


def _make_prod_ds(ds_root: Path, manifest: Path, report_dir: Path) -> ProductionV6:
    return ProductionV6(ds_root, manifest_path=manifest, report_dir=report_dir)


def _make_v0(anchor: Path) -> V0BaselineV6:
    return V0BaselineV6(anchor)


def _make_phys(anchor: Path) -> PhysBaselineV6:
    return PhysBaselineV6(anchor)


def _make_deep_mlp(ckpt: Path) -> DeepMLPPredictorV6:
    return DeepMLPPredictorV6(DeepMLPBaselineV6.load_checkpoint(ckpt, device="cpu"))


def composite_val_score_v6(val_by_view: dict) -> float:
    """Strictly Validation-only composite selection objective across views at b=512."""
    total = 0.0
    n = 0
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
        n += w
    return float(total / max(n, 1e-6))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/split_manifest_v6.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--loader-workers", type=int, default=8)
    parser.add_argument("--deep-epochs", type=int, default=5)
    parser.add_argument("--skip-fit", action="store_true")
    parser.add_argument("--skip-deep", action="store_true")
    args = parser.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    anchor_path = out / "phys_anchor_v6.npz"
    ref_path = out / "reference_v6.json"

    if not args.skip_fit or not anchor_path.exists():
        t0 = time.perf_counter()
        print("[Step 1a] Fitting Train-only GER-v6 reference scales, physics prior & V0 weights...", flush=True)
        fit_train_artifacts_v6(
            args.dataset, out,
            manifest_path=args.manifest,
            report_dir=args.report_dir,
            workers=args.workers,
        )
        print(f"  Done in {(time.perf_counter()-t0)/60.0:.2f} min.", flush=True)

    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    print("GER-v6 Train Reference Scales:", json.dumps(ref, indent=2), flush=True)

    ds_factory = partial(_make_prod_ds, args.dataset, args.manifest, args.report_dir)
    ds = ds_factory()
    val_all = ds.records("Validation")
    val_mon = validation_monitor_panel_v6(ds, per_model=8)

    # Validate V0_v6 and Phys_v6 on Validation (2,120 installs) across all 5 views at b=512
    val_baselines = {}
    for b_name, factory in (
        ("V0_v6", partial(_make_v0, anchor_path)),
        ("Phys_v6", partial(_make_phys, anchor_path)),
    ):
        print(f"\n[Validation 2,120] Evaluating {b_name} across all 5 views (b=512)...", flush=True)
        val_baselines[b_name] = {}
        for view in ALL_VIEWS_V6:
            ev = evaluate_split_v6(
                factory, ds_factory, val_all, ref,
                view=view, budgets=(512,), workers=args.workers, role_tag=731,
            )
            val_baselines[b_name][view] = strip_raw_rows(ev)
            print(f"  [{b_name:8s} {view:14s}] ({ev['seconds']:.1f}s) | {fmt_v6_row(ev['metrics']['512'])}", flush=True)

    if not args.skip_deep:
        print(f"\n[Step 1b] Training DeepMLP_v6 on {args.device} ({args.deep_epochs} epochs)...", flush=True)
        with np.load(anchor_path, allow_pickle=False) as d:
            rx_mean = d["v0_rx_mean"]
            rx_sd = d["v0_rx_sd"]
        deep_dir = out / "deep_mlp_v6"
        model = DeepMLPBaselineV6(rx_mean, rx_sd, np.asarray(ref["axis"], dtype=np.float32)).to(args.device)
        print(f"  DeepMLP_v6 params: {sum(p.numel() for p in model.parameters()):,}", flush=True)

        epoch_scores = {}

        def on_ep(ep_idx: int, ckpt: Path):
            mon_res = {}
            for view in ALL_VIEWS_V6:
                ev = evaluate_split_v6(
                    partial(_make_deep_mlp, ckpt), ds_factory, val_mon, ref,
                    view=view, budgets=(512,), workers=args.workers, role_tag=731,
                )
                mon_res[view] = strip_raw_rows(ev)
                print(f"    [Val424 ep={ep_idx:02d} {view:14s}] | {fmt_v6_row(ev['metrics']['512'])}", flush=True)
            sc = composite_val_score_v6(mon_res)
            epoch_scores[ep_idx] = {"score": sc, "ckpt": str(ckpt)}
            print(f"    -> Val Selection Score ep={ep_idx:02d}: {sc:.5f}", flush=True)
            return {"score": sc, "mon": mon_res}

        hist = train_deep_mlp_v6(
            model, args.dataset, args.manifest, args.report_dir, ref, deep_dir,
            epochs=args.deep_epochs, batch_size=16, lr=1e-3, seed=17,
            loader_workers=args.loader_workers, epoch_callback=on_ep,
        )
        best_ep = min(epoch_scores, key=lambda e: epoch_scores[e]["score"])
        best_ckpt = deep_dir / "best.pt"
        shutil.copy2(epoch_scores[best_ep]["ckpt"], best_ckpt)
        print(f"  Selected DeepMLP_v6 best epoch = {best_ep} -> {best_ckpt}", flush=True)

        val_baselines["DeepMLP_v6"] = {}
        for view in ALL_VIEWS_V6:
            ev = evaluate_split_v6(
                partial(_make_deep_mlp, best_ckpt), ds_factory, val_all, ref,
                view=view, budgets=(512,), workers=args.workers, role_tag=731,
            )
            val_baselines["DeepMLP_v6"][view] = strip_raw_rows(ev)
            print(f"  [DeepMLP_v6 {view:14s}] ({ev['seconds']:.1f}s) | {fmt_v6_row(ev['metrics']['512'])}", flush=True)

        (deep_dir / "train_summary.json").write_text(
            json.dumps({"best_epoch": best_ep, "epoch_scores": epoch_scores, "history": hist}, indent=2) + "\n",
            encoding="utf-8",
        )

    (out / "validation_baselines_summary.json").write_text(
        json.dumps(val_baselines, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nSaved baseline validation summary to {out / 'validation_baselines_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
