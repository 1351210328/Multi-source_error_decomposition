"""P2-1 Paired Installation-Level Bootstrap Significance Audit (2,000 resamples).

Computes exact paired Bootstrap 95% CIs, P(H_v6 better), and two-sided p-values for:
  1. Model_H_v6_seed_17 vs ALL 6 Module Ablations (ab1..ab6) across ALL 5 views on Test-ID & Test-OOD (@ b=512)
  2. Model_H_v6_seed_17 vs ALL 5 Baselines (V0, DeepMLP, Phys-LS, Phys+MLP, Phys_v6) across ALL 5 views on Test-ID & Test-OOD (@ b=512)

Strictly read-only evaluation on frozen Test-ID (1,060) & Test-OOD (2,400).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from functools import partial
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

from src.ger_v6.data_v6 import ReadOnlyTestDatasetV6  # noqa: E402
from src.models.ger_phyj_v6.baselines_extra_v6 import (  # noqa: E402
    PhysLSBaselineV6,
    PhysMLPBaselineV6,
    PhysMLPPredictorV6,
)
from src.models.ger_phyj_v6.deep_baseline_v6 import (  # noqa: E402
    DeepMLPBaselineV6,
    DeepMLPPredictorV6,
)
from src.models.ger_phyj_v6.eval_v6 import (  # noqa: E402
    evaluate_split_v6,
    paired_bootstrap_ci_v6,
)
from src.models.ger_phyj_v6.phyj_v6 import PhyJDGPv6, PhyJPredictorV6  # noqa: E402
from src.models.ger_phyj_v6.priors_v6 import PhysBaselineV6, V0BaselineV6  # noqa: E402
from src.models.ger_phyj_v6.train_v6 import ALL_VIEWS_V6  # noqa: E402


def _make_test_ds(ds_root: Path, manifest: Path, report_dir: Path) -> ReadOnlyTestDatasetV6:
    return ReadOnlyTestDatasetV6(ds_root, manifest_path=manifest, report_dir=report_dir)


def _make_v0(anchor: Path) -> V0BaselineV6:
    return V0BaselineV6(anchor)


def _make_phys_ls(anchor: Path) -> PhysLSBaselineV6:
    return PhysLSBaselineV6(anchor)


def _make_phys(anchor: Path) -> PhysBaselineV6:
    return PhysBaselineV6(anchor)


def _make_deep(ckpt: Path) -> DeepMLPPredictorV6:
    return DeepMLPPredictorV6(DeepMLPBaselineV6.load_checkpoint(ckpt, device="cpu"))


def _make_phys_mlp(ckpt: Path, anchor: Path) -> PhysMLPPredictorV6:
    return PhysMLPPredictorV6(PhysMLPBaselineV6.load_checkpoint(ckpt, device="cpu"), anchor)


def _make_phyj(ckpt: Path) -> PhyJPredictorV6:
    return PhyJPredictorV6(PhyJDGPv6.load_checkpoint(ckpt, device="cpu"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds-root", type=Path, required=True)
    ap.add_argument("--report-dir", type=Path, default=ROOT / "reports/ger_v6_formal")
    ap.add_argument("--exp-root", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=ROOT / "configs/split_manifest_v6.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    t0 = time.perf_counter()
    artifacts = args.exp_root / "artifacts"
    anchor = artifacts / "phys_anchor_v6.npz"
    ref = json.loads((artifacts / "reference_v6.json").read_text(encoding="utf-8"))
    ds_factory = partial(_make_test_ds, args.ds_root, args.manifest, args.report_dir)
    ds = ds_factory()
    splits = {
        "Test-ID": (ds.records("Test-ID"), 1001),
        "Test-OOD": (ds.records("Test-OOD"), 2002),
    }

    h_factory = partial(_make_phyj, args.exp_root / "phyj_v6_formal/seed_17/best.pt")
    ablation_factories = {
        "ab1_no_hyperprior": partial(_make_phyj, args.exp_root / "ablations/H_v6_ab1_no_hyperprior/best.pt"),
        "ab2_single_gn": partial(_make_phyj, args.exp_root / "ablations/H_v6_ab2_single_gn/best.pt"),
        "ab3_no_eb": partial(_make_phyj, args.exp_root / "ablations/H_v6_ab3_no_eb/best.pt"),
        "ab4_no_joint_marg": partial(_make_phyj, args.exp_root / "ablations/H_v6_ab4_no_joint_marg/best.pt"),
        "ab5_no_het_rep": partial(_make_phyj, args.exp_root / "ablations/H_v6_ab5_no_het_rep/best.pt"),
        "ab6_no_noload_phys": partial(_make_phyj, args.exp_root / "ablations/H_v6_ab6_no_noload_phys/best.pt"),
    }
    baseline_factories = {
        "V0_v6": partial(_make_v0, anchor),
        "DeepMLP_v6": partial(_make_deep, artifacts / "deep_mlp_v6/best.pt"),
        "Phys-LS_v6": partial(_make_phys_ls, anchor),
        "Phys+MLP_v6": partial(_make_phys_mlp, artifacts / "phys_mlp_v6/best.pt", anchor),
        "Phys_v6": partial(_make_phys, anchor),
    }

    out = {
        "version": "ger_v6_paired_bootstrap_all5views_v1",
        "n_boot": args.n_boot,
        "budget": 512,
        "ablations_vs_H": {},
        "baselines_vs_H": {},
    }

    for split_name, (recs, rtag) in splits.items():
        print(f"\n================ {split_name} ({len(recs)} installations) ================", flush=True)
        out["ablations_vs_H"][split_name] = {}
        out["baselines_vs_H"][split_name] = {}

        for view in ALL_VIEWS_V6:
            print(f"\n--- View: {view} ---", flush=True)
            h_res = evaluate_split_v6(
                h_factory, ds_factory, recs, ref,
                view=view, budgets=(512,), workers=args.workers, role_tag=rtag,
            )
            out["ablations_vs_H"][split_name][view] = {}
            out["baselines_vs_H"][split_name][view] = {}

            for ab_name, ab_fac in ablation_factories.items():
                ab_res = evaluate_split_v6(
                    ab_fac, ds_factory, recs, ref,
                    view=view, budgets=(512,), workers=args.workers, role_tag=rtag,
                )
                ci = paired_bootstrap_ci_v6(h_res, ab_res, budget_index=-1, n_boot=args.n_boot, seed=20261210)
                out["ablations_vs_H"][split_name][view][ab_name] = ci
                p_pos = ci["position_mm"]["prob_A_better"]
                p_jnll = ci["joint_nll"]["prob_A_better"]
                print(
                    f"  [ABL] H vs {ab_name:18s} | dG={ci['G_t']['diff']:+.4f} dE={ci['E_t']['diff']:+.4f} "
                    f"dPos={ci['position_mm']['diff']:+.4f}(P={p_pos:.3f}) djNLL={ci['joint_nll']['diff']:+.4f}(P={p_jnll:.3f}) "
                    f"dKL={ci['field_kl']['diff']:+.4f}",
                    flush=True,
                )

            for b_name, b_fac in baseline_factories.items():
                b_res = evaluate_split_v6(
                    b_fac, ds_factory, recs, ref,
                    view=view, budgets=(512,), workers=args.workers, role_tag=rtag,
                )
                ci = paired_bootstrap_ci_v6(h_res, b_res, budget_index=-1, n_boot=args.n_boot, seed=20261210)
                out["baselines_vs_H"][split_name][view][b_name] = ci
                p_pos = ci["position_mm"]["prob_A_better"]
                p_jnll = ci["joint_nll"]["prob_A_better"]
                print(
                    f"  [BAS] H vs {b_name:18s} | dG={ci['G_t']['diff']:+.4f} dE={ci['E_t']['diff']:+.4f} "
                    f"dPos={ci['position_mm']['diff']:+.4f}(P={p_pos:.3f}) djNLL={ci['joint_nll']['diff']:+.4f}(P={p_jnll:.3f}) "
                    f"dKL={ci['field_kl']['diff']:+.4f}",
                    flush=True,
                )

    out["elapsed_seconds"] = float(time.perf_counter() - t0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDONE in {out['elapsed_seconds']/60.0:.2f} min -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
