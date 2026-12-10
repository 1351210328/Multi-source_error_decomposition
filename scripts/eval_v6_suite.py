"""Step 4: Read-Only Final Evaluation Suite on Frozen GER-v6 Test-ID (1,060) & Test-OOD (2,400).

Evaluates all Validation-selected models (V0_v6, Phys_v6, DeepMLP_v6, Model H_v6 3 seeds, and 6
ablations) across:
1. All 5 views (full, no_orientation, no_load, no_physical, native) at b=512
2. Complete 13-budget learning curve (b=8..512) on full view
3. 4-tier structural breakdown (Tier 1..4)
4. 2,000x Model-Stratified Paired Bootstrap 95% CIs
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
from src.ger_v6.metrics_v6 import UNIFIED_CORE_KEYS  # noqa: E402
from src.models.ger_phyj_v6.deep_baseline_v6 import (  # noqa: E402
    DeepMLPBaselineV6,
    DeepMLPPredictorV6,
)
from src.models.ger_phyj_v6.eval_v6 import (  # noqa: E402
    evaluate_split_v6,
    fmt_v6_row,
    paired_bootstrap_ci_v6,
    strip_raw_rows,
)
from src.models.ger_phyj_v6.phyj_v6 import PhyJDGPv6, PhyJPredictorV6  # noqa: E402
from src.models.ger_phyj_v6.priors_v6 import PhysBaselineV6, V0BaselineV6  # noqa: E402
from src.models.ger_phyj_v6.train_v6 import ALL_VIEWS_V6  # noqa: E402
from src.models.ger_v0.public import BUDGETS  # noqa: E402


def _make_test_ds(ds_root: Path, manifest: Path, report_dir: Path) -> ReadOnlyTestDatasetV6:
    return ReadOnlyTestDatasetV6(ds_root, manifest_path=manifest, report_dir=report_dir)


def _make_v0(anchor: Path) -> V0BaselineV6:
    return V0BaselineV6(anchor)


def _make_phys(anchor: Path) -> PhysBaselineV6:
    return PhysBaselineV6(anchor)


def _make_deep(ckpt: Path) -> DeepMLPPredictorV6:
    return DeepMLPPredictorV6(DeepMLPBaselineV6.load_checkpoint(ckpt, device="cpu"))


def _make_phyj(ckpt: Path) -> PhyJPredictorV6:
    return PhyJPredictorV6(PhyJDGPv6.load_checkpoint(ckpt, device="cpu"))


def aggregate_seeds(seed_dicts: list[dict], budgets: tuple[int, ...]) -> dict:
    out = {}
    for b in budgets:
        bs = str(b)
        keys = list(seed_dicts[0]["metrics"][bs].keys())
        entry = {}
        for k in keys:
            vals = np.array([sd["metrics"][bs][k] for sd in seed_dicts], dtype=float)
            entry[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=0))}
        out[bs] = entry
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--exp-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/split_manifest_v6.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    artifacts = args.exp_root / "artifacts"
    ref = json.loads((artifacts / "reference_v6.json").read_text(encoding="utf-8"))
    anchor = artifacts / "phys_anchor_v6.npz"

    ds_factory = partial(_make_test_ds, args.dataset, args.manifest, args.report_dir)
    ds = ds_factory()
    splits = {
        "Test-ID": (ds.records("Test-ID"), 1001),
        "Test-OOD": (ds.records("Test-OOD"), 2002),
    }

    # Discover models
    deep_ckpt = artifacts / "deep_mlp_v6/best.pt"
    seed_ckpts = {
        f"seed_{s}": args.exp_root / f"phyj_v6_formal/seed_{s}/best.pt"
        for s in (17, 29, 43)
        if (args.exp_root / f"phyj_v6_formal/seed_{s}/best.pt").exists()
    }
    ab_names = (
        "H_v6_ab1_no_hyperprior",
        "H_v6_ab2_single_gn",
        "H_v6_ab3_no_eb",
        "H_v6_ab4_no_joint_marg",
        "H_v6_ab5_no_het_rep",
        "H_v6_ab6_no_noload_phys",
    )
    ab_ckpts = {
        name: args.exp_root / f"ablations/{name}/best.pt"
        for name in ab_names
        if (args.exp_root / f"ablations/{name}/best.pt").exists()
    }
    print(f"Discovered formal seeds: {list(seed_ckpts)} | ablations: {list(ab_ckpts)}", flush=True)

    summary = {
        "version": "6.0.0",
        "splits": {k: len(v[0]) for k, v in splits.items()},
        "views_b512": {"Test-ID": {}, "Test-OOD": {}},
        "budget_curves_full": {"Test-ID": {}, "Test-OOD": {}},
        "ablations_b512": {"Test-ID": {}, "Test-OOD": {}},
        "bootstrap_full_b512": {"Test-ID": {}, "Test-OOD": {}},
        "phyj_v6_3seed_mean_std": {"Test-ID": {}, "Test-OOD": {}},
    }

    # 1. All 5 views @ b=512 for V0_v6, Phys_v6, DeepMLP_v6, and Model H_v6 (3 seeds)
    for split_name, (recs, rtag) in splits.items():
        print(f"\n================ {split_name} ({len(recs)} installs): 5-View Benchmark @ b=512 ================", flush=True)
        raw_full_cache = {}

        base_factories = {
            "V0_v6": partial(_make_v0, anchor),
            "Phys_v6": partial(_make_phys, anchor),
        }
        if deep_ckpt.exists():
            base_factories["DeepMLP_v6"] = partial(_make_deep, deep_ckpt)

        for m_name, fac in base_factories.items():
            summary["views_b512"][split_name][m_name] = {}
            for view in ALL_VIEWS_V6:
                ev = evaluate_split_v6(
                    fac, ds_factory, recs, ref, view=view, budgets=(512,), workers=args.workers, role_tag=rtag
                )
                if view == "full":
                    raw_full_cache[m_name] = ev
                summary["views_b512"][split_name][m_name][view] = strip_raw_rows(ev)
                print(f"  [{split_name} {m_name:10s} {view:14s}] ({ev['seconds']:.1f}s) | {fmt_v6_row(ev['metrics']['512'])}", flush=True)

        # Model H_v6 3 formal seeds across all 5 views
        seed_view_evals = {v: [] for v in ALL_VIEWS_V6}
        for s_name, ckpt in seed_ckpts.items():
            m_key = f"Model_H_v6_{s_name}"
            summary["views_b512"][split_name][m_key] = {}
            fac = partial(_make_phyj, ckpt)
            for view in ALL_VIEWS_V6:
                ev = evaluate_split_v6(
                    fac, ds_factory, recs, ref, view=view, budgets=(512,), workers=args.workers, role_tag=rtag
                )
                if view == "full" and s_name == "seed_17":
                    raw_full_cache["Model_H_v6_seed_17"] = ev
                seed_view_evals[view].append(strip_raw_rows(ev))
                summary["views_b512"][split_name][m_key][view] = strip_raw_rows(ev)
                print(f"  [{split_name} {m_key:18s} {view:14s}] ({ev['seconds']:.1f}s) | {fmt_v6_row(ev['metrics']['512'])}", flush=True)

        if seed_ckpts:
            for view in ALL_VIEWS_V6:
                summary["phyj_v6_3seed_mean_std"][split_name][view] = aggregate_seeds(seed_view_evals[view], (512,))

        # Paired Bootstrap (Model H_v6 seed_17 vs Phys_v6, DeepMLP_v6, V0_v6 on full b=512)
        if "Model_H_v6_seed_17" in raw_full_cache:
            for comp_name in ("Phys_v6", "DeepMLP_v6", "V0_v6"):
                if comp_name in raw_full_cache:
                    ci = paired_bootstrap_ci_v6(
                        raw_full_cache["Model_H_v6_seed_17"], raw_full_cache[comp_name],
                        budget_index=0, n_boot=2000,
                    )
                    summary["bootstrap_full_b512"][split_name][f"H_v6_vs_{comp_name}"] = ci
                    print(
                        f"  [Bootstrap {split_name} H_v6 vs {comp_name}] "
                        f"dG_t={ci['G_t']['diff']:+.4f} [{ci['G_t']['ci95_lo']:+.4f},{ci['G_t']['ci95_hi']:+.4f}] | "
                        f"dE_t={ci['E_t']['diff']:+.4f} [{ci['E_t']['ci95_lo']:+.4f},{ci['E_t']['ci95_hi']:+.4f}] | "
                        f"dPos={ci['position_mm']['diff']:+.4f}mm | "
                        f"djNLL={ci['joint_nll']['diff']:+.4f} | dKL={ci['field_kl']['diff']:+.4f}",
                        flush=True,
                    )

        # 2. Complete 13-Budget Learning Curve on full view (b=8..512)
        print(f"\n================ {split_name}: 13-Budget Learning Curve (full) ================", flush=True)
        curve_models = [("Phys_v6", partial(_make_phys, anchor))]
        if deep_ckpt.exists():
            curve_models.append(("DeepMLP_v6", partial(_make_deep, deep_ckpt)))
        if "seed_17" in seed_ckpts:
            curve_models.append(("Model_H_v6_seed_17", partial(_make_phyj, seed_ckpts["seed_17"])))
        for c_name, fac in curve_models:
            ev = evaluate_split_v6(
                fac, ds_factory, recs, ref, view="full", budgets=BUDGETS, workers=args.workers, role_tag=rtag
            )
            summary["budget_curves_full"][split_name][c_name] = strip_raw_rows(ev)
            print(f"  [Curve {split_name} {c_name}] ({ev['seconds']:.1f}s) done for 13 budgets.", flush=True)

        # 3. 6 Module Ablations on their primary target views @ b=512
        print(f"\n================ {split_name}: 6 Module Ablations @ b=512 ================", flush=True)
        ab_views_map = {
            "H_v6_ab1_no_hyperprior": ("full", "no_orientation"),
            "H_v6_ab2_single_gn": ("full", "no_orientation"),
            "H_v6_ab3_no_eb": ("full",),
            "H_v6_ab4_no_joint_marg": ("full",),
            "H_v6_ab5_no_het_rep": ("full",),
            "H_v6_ab6_no_noload_phys": ("full", "no_load"),
        }
        for ab_name, ckpt in ab_ckpts.items():
            summary["ablations_b512"][split_name][ab_name] = {}
            fac = partial(_make_phyj, ckpt)
            for view in ab_views_map[ab_name]:
                ev = evaluate_split_v6(
                    fac, ds_factory, recs, ref, view=view, budgets=(512,), workers=args.workers, role_tag=rtag
                )
                summary["ablations_b512"][split_name][ab_name][view] = strip_raw_rows(ev)
                print(f"  [{split_name} {ab_name:24s} {view:14s}] | {fmt_v6_row(ev['metrics']['512'])}", flush=True)

    out_json = out / "ger_v6_complete_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete GER-v6 test benchmark JSON -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
