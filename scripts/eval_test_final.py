"""Finalized-model read-only evaluation on Test-ID (1,060) and Test-OOD (2,399)."""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
from functools import partial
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

from src.model_competition.graph_inputs import load_graph
from src.model_competition.interface import Predictor
from src.model_competition.training import load_state
from src.model_competition.validation import baseline_pair
from src.models.ger_neural import NeuralCenter
from src.models.ger_phyj.model import PhyJDGP, PhyJPredictor
from src.models.ger_phyj.test_eval import (
    ReadOnlyTestDataset,
    bootstrap_paired_diff,
    evaluate_test_split,
    summarize_eval,
)
from src.models.ger_physics.model import PhysicsModel
from src.models.ger_probability import Stats
from src.models.ger_v0.data import json_read
from src.models.ger_v0.model import Model as V0Model


def file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fmt_row(m: dict) -> str:
    return (
        f"G_t={m['G_t']:.4f} G_r={m['G_r']:.5f} E_t={m['E_t']:.5f} E_r={m['E_r']:.5f} | "
        f"A_pos={m['A_position_mm']:.4f} A_rot={m['A_rotation_deg']:.5f} "
        f"A_Rt={m['A_R_t']:.4f} A_nll={m['A_joint_nll']:.4f} cov95={m['A_joint_cov95']:.3f} | "
        f"B_pos={m['B_position_mm']:.4f} B_nll={m['B_joint_nll']:.4f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-test-eval", action="store_true", required=True)
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--kind", choices=("phyj", "D_v4", "C_v4", "phase1_B", "phase1_E", "phase1_G"), required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--phase1-root",
        type=Path,
        default=Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/deep_learning_formal/ger_phase1_auto17_512_v4_ep5_wide512_gpu34_batch_20261207_01"),
    )
    parser.add_argument("--views", type=str, default="full,no_orientation,no_load")
    parser.add_argument("--budgets", type=str, default="32,128,512")
    parser.add_argument("--splits", type=str, default="Test-ID,Test-OOD")
    parser.add_argument("--workers", type=int, default=32)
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
        default=Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/experiments/model_h_phyj_dgp/final_test_eval"),
    )
    args = parser.parse_args()
    if not args.allow_test_eval:
        raise PermissionError("Explicit --allow-test-eval required")

    args.output.mkdir(parents=True, exist_ok=True)
    ds = ReadOnlyTestDataset(args.dataset)
    base = V0Model.load(args.prereq / "main" / "inputs.npz")
    ref = json.loads((args.prereq / "reference.json").read_text(encoding="utf-8"))["reference"]

    meta = {"tag": args.tag, "kind": args.kind}
    if args.kind == "phyj":
        if args.checkpoint is None or not args.checkpoint.is_file():
            raise ValueError("PhyJDGP evaluation requires an existing --checkpoint")
        meta["checkpoint"] = str(args.checkpoint)
        meta["checkpoint_sha256"] = file_sha256(args.checkpoint)
        mdl = PhyJDGP.load_checkpoint(args.checkpoint, base, device="cpu")
        predictor = PhyJPredictor(mdl)
    elif args.kind.startswith("phase1_"):
        p_kind = args.kind.split("_", 1)[1]
        manifest = json_read(args.phase1_root / "comparison" / "CHECKPOINT_MANIFEST.json")
        w = manifest["weights"][p_kind]
        main_pt = Path([p for p in w["paths"] if p.endswith("/main.pt")][0])
        if not main_pt.exists():
            main_pt = Path(str(main_pt).replace(
                "/mnt/sda/ubuntu/isaac-sim-development/Multi-source_error_decomposition",
                "/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition",
            ))
        ckpt_dir = main_pt.parent
        meta_pre = json_read(args.prereq / "main" / "metadata.json")
        scales = {k: np.asarray(v, dtype=np.float64) for k, v in meta_pre["scales"].items()}
        saved = load_state(main_pt)
        cfg = dict(saved["identity"]["config"])
        physics = fallback = None
        if p_kind == "G":
            physics, graph_stats = load_graph(args.prereq / "main", base)
            b_main = Path([p for p in manifest["weights"]["B"]["paths"] if p.endswith("/main.pt")][0])
            if not b_main.exists():
                b_main = Path(str(b_main).replace(
                    "/mnt/sda/ubuntu/isaac-sim-development/Multi-source_error_decomposition",
                    "/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition",
                ))
            b_saved = load_state(b_main)
            fallback = NeuralCenter("B", base, scales, b_saved["identity"]["config"])
            fallback.load_state_dict(b_saved["model"])
            fallback.eval().requires_grad_(False)
            cfg = dict(cfg, graph_stats=graph_stats)
        net = NeuralCenter(p_kind, base, scales, cfg, physics, fallback)
        net.load_state_dict(saved["model"])
        net.eval().requires_grad_(False)
        stats_tbl = json_read(ckpt_dir / "X6a" / "stats.json")
        predictor = Predictor(net, {int(k): Stats.from_dict(s) for k, s in stats_tbl.items()})
        meta["checkpoint"] = str(main_pt)
        meta["checkpoint_sha256"] = file_sha256(main_pt)
    else:
        phys_c = PhysicsModel.load(args.prereq / "main" / "graph.npz", base)
        mdl = phys_c.joint() if args.kind == "D_v4" else phys_c
        predictor = partial(baseline_pair, mdl)

    views = [v.strip() for v in args.views.split(",") if v.strip()]
    budgets = tuple(int(b.strip()) for b in args.budgets.split(",") if b.strip())
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    report = {"meta": meta, "results": {}}
    raw_dir = args.output / f"{args.tag}_panels"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for split in splits:
        report["results"][split] = {}
        for view in views:
            t0 = time.perf_counter()
            ev = evaluate_test_split(ds, split, predictor, ref, workers=args.workers, view=view, budgets=budgets)
            dt = time.perf_counter() - t0
            summary = summarize_eval(ev, budgets, include_cluster_macro=(split == "Test-OOD"))
            report["results"][split][view] = {"seconds": dt, "metrics": summary}
            # Persist compact installation-level core arrays for exact paired Bootstrap later
            np.savez_compressed(
                raw_dir / f"{split}_{view}.npz",
                ids=ev["ids"],
                models=ev["models"],
                clusters=ev["clusters"],
                core=ev["core"],
                joint_coverage=ev["joint_coverage"],
                budgets=np.array(budgets),
            )
            for b in budgets:
                print(f"[{split:8s} {view:14s} b={b:3d}] {args.tag:18s} ({dt:.1f}s) | " + fmt_row(summary[str(b)]), flush=True)

    out_path = args.output / f"{args.tag}_test_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("SAVED:", out_path, flush=True)


if __name__ == "__main__":
    main()
