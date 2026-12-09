"""Step 1 baseline benchmark: evaluate frozen C+GPv4 and D+GPv4 on Validation."""
from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_competition.metrics import COORDINATES, SQUARED
from src.model_competition.panels import panels
from src.model_competition.validation import baseline_pair, evaluate
from src.models.ger_physics.model import PhysicsModel
from src.models.ger_v0.data import Production
from src.models.ger_v0.model import Model


def summarize(panel_out: dict, budgets: tuple[int, ...]) -> dict:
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
        f"A_Rt={m['A_R_t']:.4f} A_nll={m['A_joint_nll']:.4f} cov95={m['A_joint_cov95']:.3f} | "
        f"B_pos={m['B_position_mm']:.4f} B_nll={m['B_joint_nll']:.4f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
        default=Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/experiments/model_h_phyj_dgp/step1_baselines_v4"),
    )
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    ds = Production(args.dataset)
    base = Model.load(args.prereq / "main" / "inputs.npz")
    phys_c = PhysicsModel.load(args.prereq / "main" / "graph.npz", base)
    phys_d = phys_c.joint()
    ref = json.loads((args.prereq / "reference.json").read_text(encoding="utf-8"))["reference"]

    _, monitor = panels(ds)
    val_all = ds.records("Validation")
    print(f"Loaded dataset: monitor={len(monitor)}, val_all={len(val_all)}", flush=True)

    results = {}
    for name, mdl in (("C_v4", phys_c), ("D_v4", phys_d)):
        t0 = time.perf_counter()
        ev = evaluate(ds, val_all, partial(baseline_pair, mdl), ref, workers=args.workers, view="full", budgets=(512,))
        dt = time.perf_counter() - t0
        s = summarize(ev, (512,))
        results[f"{name}_val2120_full"] = {"seconds": dt, "metrics": s}
        print(f"[val2120 full b=512] {name:6s} ({dt:.1f}s) | " + fmt_row(s["512"]), flush=True)

    for view, budgets in (
        ("full", (32, 128, 512)),
        ("no_orientation", (32, 128, 512)),
        ("no_load", (32, 128, 512)),
    ):
        t0 = time.perf_counter()
        ev = evaluate(ds, monitor, partial(baseline_pair, phys_d), ref, workers=args.workers, view=view, budgets=budgets)
        dt = time.perf_counter() - t0
        s = summarize(ev, budgets)
        results[f"D_v4_mon424_{view}"] = {"seconds": dt, "metrics": s}
        for b in budgets:
            print(f"[mon424 {view:14s} b={b:3d}] D_v4 ({dt:.1f}s) | " + fmt_row(s[str(b)]), flush=True)

    out_file = args.output / "summary.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("SAVED:", out_file, flush=True)


if __name__ == "__main__":
    main()
