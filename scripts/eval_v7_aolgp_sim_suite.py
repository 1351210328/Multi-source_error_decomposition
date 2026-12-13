"""Complete Frozen Test-ID & Test-OOD Evaluation Suite for AO-LGP (v7).

Evaluates frozen 8-epoch AO-LGP (3 seeds: 17, 29, 43) and its 6 mathematical ablations
(AOLGP_ab1 .. AOLGP_ab6) alongside the 5 GER-v6 baselines (V0_v6, DeepMLP_v6, Phys-LS_v6,
Phys+MLP_v6, Phys_v6) and predecessor Model_H_v6:
  1. Sim-Main 1: AO-LGP (3-Seed mean +- std) across all 5 views + 4 stiffness tiers + 12 OOD models.
  2. Sim-Main 2: AO-LGP vs 5 baselines & Model_H_v6 across ALL 5 VIEWS with 2,000x Paired Bootstrap CIs.
  3. Sim-Main 3: Complete 6-pillar AO-LGP ablations across ALL 5 VIEWS with 2,000x Paired Bootstrap CIs.
  4. Sim-Main 4: 13-budget learning curves (b = 8..512, full view) on Test-OOD & Test-ID.
  5. Sim-A1..A5: 8-load backlash, R=1/2/3 repeat trade-off, 6x6 Adjoint-Heteroscedastic Q1..Q4 alignment,
                 G/E/R cross-talk matrix, and CPU/GPU online solve latency benchmark.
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

from scripts.eval_v6_perfect_suite import (  # noqa: E402
    _make_deep,
    _make_phyj,
    _make_phys,
    _make_phys_ls,
    _make_phys_mlp,
    _make_test_ds,
    _make_v0,
    aggregate_seeds,
    run_diagnostics,
)
from src.ger_v6.data_v6 import ReadOnlyTestDatasetV6, RecordV6  # noqa: E402
from src.models.ger_aolgp_v7.aolgp_model import (  # noqa: E402
    AOLGPPredictorV7,
    AOLGPv7,
)
from src.models.ger_phyj_v6.eval_v6 import (  # noqa: E402
    evaluate_split_v6,
    fmt_v6_row,
    paired_bootstrap_ci_v6,
    strip_raw_rows,
)
from src.models.ger_phyj_v6.train_v6 import ALL_VIEWS_V6  # noqa: E402
from src.models.ger_v0.public import BUDGETS  # noqa: E402


def _make_aolgp(ckpt: Path) -> AOLGPPredictorV7:
    return AOLGPPredictorV7(AOLGPv7.load_checkpoint(ckpt, device="cpu"))


def benchmark_aolgp_latency(
    ds: ReadOnlyTestDatasetV6,
    sample_records: list[RecordV6],
    aolgp_ckpt: Path,
    gpu_device: str = "cuda:1",
) -> dict:
    budgets = (32, 128, 512)
    reqs_by_b: dict[int, list] = {b: [] for b in budgets}
    for rec in sample_records:
        grid = ds.grid(rec)
        ep = ds.episodes(rec, grid, repeats=1)[0]
        for req in ep.public_requests("full", rec.directory, budgets=budgets):
            reqs_by_b[len(req.support)].append(req)

    def _time_pred(pred_fn, use_cuda: bool = False) -> dict:
        out = {}
        for b in budgets:
            _ = pred_fn(reqs_by_b[b][0])
            if use_cuda and torch.cuda.is_available():
                torch.cuda.synchronize()
            ts = []
            for req in reqs_by_b[b]:
                t0 = time.perf_counter()
                _ = pred_fn(req)
                if use_cuda and torch.cuda.is_available():
                    torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000.0)
            arr = np.asarray(ts, dtype=np.float64)
            out[str(b)] = {
                "median_ms": float(np.median(arr)),
                "mean_ms": float(np.mean(arr)),
                "p95_ms": float(np.percentile(arr, 95)),
            }
        return out

    m_cpu = AOLGPv7.load_checkpoint(aolgp_ckpt, device="cpu")
    entry = {
        "num_parameters": sum(p.numel() for p in m_cpu.parameters()),
        "cpu_ms": _time_pred(AOLGPPredictorV7(m_cpu), False),
    }
    if torch.cuda.is_available() and gpu_device.startswith("cuda"):
        m_gpu = AOLGPv7.load_checkpoint(aolgp_ckpt, device=gpu_device)
        entry["gpu_ms"] = _time_pred(AOLGPPredictorV7(m_gpu), True)
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--v6-exp-root", type=Path, required=True, help="ger_v6_benchmark_ep8 root for artifacts & frozen baselines")
    parser.add_argument("--v7-exp-root", type=Path, required=True, help="ger_v7_aolgp_ep8 root for AO-LGP seeds & ablations")
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/split_manifest_v6.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--gpu-device", default="cuda:1")
    args = parser.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    artifacts = args.v6_exp_root / "artifacts"
    ref = json.loads((artifacts / "reference_v6.json").read_text(encoding="utf-8"))
    anchor = artifacts / "phys_anchor_v6.npz"

    ds_factory = partial(_make_test_ds, args.dataset, args.manifest, args.report_dir)
    ds = ds_factory()
    splits = {
        "Test-ID": (ds.records("Test-ID"), 1001),
        "Test-OOD": (ds.records("Test-OOD"), 2002),
    }

    deep_ckpt = artifacts / "deep_mlp_v6/best.pt"
    phys_mlp_ckpt = artifacts / "phys_mlp_v6/best.pt"
    h_v6_ckpt = args.v6_exp_root / "phyj_v6_formal/seed_17/best.pt"

    seed_ckpts = {
        f"seed_{s}": args.v7_exp_root / f"aolgp_v7_formal/seed_{s}/best.pt"
        for s in (17, 29, 43)
        if (args.v7_exp_root / f"aolgp_v7_formal/seed_{s}/best.pt").exists()
    }
    ab_names = (
        "AOLGP_ab1_no_ortho_kernel",
        "AOLGP_ab2_no_adjoint_het",
        "AOLGP_ab3_no_pac_hyperprior",
        "AOLGP_ab4_single_laplace_gn",
        "AOLGP_ab5_no_eb_scale",
        "AOLGP_ab6_no_latent_orth",
    )
    ab_ckpts = {
        name: args.v7_exp_root / f"ablations/{name}/best.pt"
        for name in ab_names
        if (args.v7_exp_root / f"ablations/{name}/best.pt").exists()
    }
    print(
        f"[AO-LGP Sim Eval] seeds={list(seed_ckpts)} | ablations={list(ab_ckpts)} | H_v6={h_v6_ckpt.exists()}",
        flush=True,
    )

    summary = {
        "version": "7.0.0-aolgp-complete",
        "method": "AO-LGP",
        "splits": {k: len(v[0]) for k, v in splits.items()},
        "views_b512": {"Test-ID": {}, "Test-OOD": {}},
        "aolgp_v7_3seed_mean_std": {"Test-ID": {}, "Test-OOD": {}},
        "bootstrap_all5views_vs_baselines": {"Test-ID": {}, "Test-OOD": {}},
        "bootstrap_all5views_vs_ablations": {"Test-ID": {}, "Test-OOD": {}},
        "ablations_all5views_b512": {"Test-ID": {}, "Test-OOD": {}},
        "budget_curves_full": {"Test-ID": {}, "Test-OOD": {}},
        "repeat_tradeoff_full": {"Test-ID": {}, "Test-OOD": {}},
        "diagnostics": {"Test-ID": {}, "Test-OOD": {}},
        "latency_benchmark": {},
    }

    for split_name, (recs, rtag) in splits.items():
        print(f"\n================ {split_name} ({len(recs)} installs): AO-LGP 3 Seeds & Baselines x 5 Views ================", flush=True)
        raw_by_view: dict[str, dict[str, dict]] = {v: {} for v in ALL_VIEWS_V6}

        # 1. Evaluate AO-LGP 3 formal seeds across all 5 views
        seed_view_evals = {v: [] for v in ALL_VIEWS_V6}
        for s_name, ckpt in seed_ckpts.items():
            m_key = f"AOLGP_v7_{s_name}"
            summary["views_b512"][split_name][m_key] = {}
            fac = partial(_make_aolgp, ckpt)
            for view in ALL_VIEWS_V6:
                ev = evaluate_split_v6(
                    fac, ds_factory, recs, ref, view=view, budgets=(512,), workers=args.workers, role_tag=rtag
                )
                if s_name == "seed_17":
                    raw_by_view[view]["AOLGP_v7_seed_17"] = ev
                seed_view_evals[view].append(strip_raw_rows(ev))
                summary["views_b512"][split_name][m_key][view] = strip_raw_rows(ev)
                print(f"  [{split_name} {m_key:18s} {view:14s}] ({ev['seconds']:.1f}s) | {fmt_v6_row(ev['metrics']['512'])}", flush=True)

        if seed_ckpts:
            for view in ALL_VIEWS_V6:
                summary["aolgp_v7_3seed_mean_std"][split_name][view] = aggregate_seeds(seed_view_evals[view], (512,))

        # 2. Evaluate Baselines + Predecessor Model_H_v6 for exact 2,000x Paired Bootstrap across ALL 5 VIEWS
        base_factories: dict = {
            "V0_v6": partial(_make_v0, anchor),
            "Phys-LS_v6": partial(_make_phys_ls, anchor),
            "Phys_v6": partial(_make_phys, anchor),
        }
        if deep_ckpt.exists():
            base_factories["DeepMLP_v6"] = partial(_make_deep, deep_ckpt)
        if phys_mlp_ckpt.exists():
            base_factories["Phys+MLP_v6"] = partial(_make_phys_mlp, phys_mlp_ckpt, anchor)
        if h_v6_ckpt.exists():
            base_factories["Model_H_v6_seed_17"] = partial(_make_phyj, h_v6_ckpt)

        for m_name, fac in base_factories.items():
            summary["views_b512"][split_name][m_name] = {}
            for view in ALL_VIEWS_V6:
                ev = evaluate_split_v6(
                    fac, ds_factory, recs, ref, view=view, budgets=(512,), workers=args.workers, role_tag=rtag
                )
                raw_by_view[view][m_name] = ev
                summary["views_b512"][split_name][m_name][view] = strip_raw_rows(ev)
                print(f"  [{split_name} {m_name:18s} {view:14s}] ({ev['seconds']:.1f}s) | {fmt_v6_row(ev['metrics']['512'])}", flush=True)

        # 2,000x Model-Stratified Paired Bootstrap across ALL 5 VIEWS vs Baselines & Model_H_v6
        for view in ALL_VIEWS_V6:
            summary["bootstrap_all5views_vs_baselines"][split_name][view] = {}
            if "AOLGP_v7_seed_17" not in raw_by_view[view]:
                continue
            for comp_name in base_factories:
                ci = paired_bootstrap_ci_v6(
                    raw_by_view[view]["AOLGP_v7_seed_17"], raw_by_view[view][comp_name],
                    budget_index=0, n_boot=2000,
                )
                summary["bootstrap_all5views_vs_baselines"][split_name][view][f"AOLGP_vs_{comp_name}"] = ci
                if view == "full":
                    print(
                        f"  [Boot {split_name} full AO-LGP vs {comp_name:18s}] "
                        f"dG_t={ci['G_t']['diff']:+.4f} (P={ci['G_t']['prob_A_better']:.3f}) | "
                        f"dE_t={ci['E_t']['diff']:+.4f} (P={ci['E_t']['prob_A_better']:.3f}) | "
                        f"dPos={ci['position_mm']['diff']:+.4f} (P={ci['position_mm']['prob_A_better']:.3f}) | "
                        f"djNLL={ci['joint_nll']['diff']:+.4f} (P={ci['joint_nll']['prob_A_better']:.3f})",
                        flush=True,
                    )

        # 3. Complete 6-Pillar AO-LGP Ablations x ALL 5 VIEWS + 2,000x Paired Bootstrap across ALL 5 VIEWS
        print(f"\n================ {split_name}: 6 AO-LGP Mathematical Ablations x ALL 5 Views ================", flush=True)
        for view in ALL_VIEWS_V6:
            summary["bootstrap_all5views_vs_ablations"][split_name][view] = {}
        for ab_name, ckpt in ab_ckpts.items():
            summary["ablations_all5views_b512"][split_name][ab_name] = {}
            fac = partial(_make_aolgp, ckpt)
            for view in ALL_VIEWS_V6:
                ev = evaluate_split_v6(
                    fac, ds_factory, recs, ref, view=view, budgets=(512,), workers=args.workers, role_tag=rtag
                )
                summary["ablations_all5views_b512"][split_name][ab_name][view] = strip_raw_rows(ev)
                print(f"  [{split_name} {ab_name:28s} {view:14s}] | {fmt_v6_row(ev['metrics']['512'])}", flush=True)
                if "AOLGP_v7_seed_17" in raw_by_view[view]:
                    ci = paired_bootstrap_ci_v6(
                        raw_by_view[view]["AOLGP_v7_seed_17"], ev, budget_index=0, n_boot=2000
                    )
                    summary["bootstrap_all5views_vs_ablations"][split_name][view][f"AOLGP_vs_{ab_name}"] = ci

        # Free raw_by_view memory before curves
        del raw_by_view

        # 4. 13-Budget Learning Curves (b = 8..512, full view)
        if "seed_17" in seed_ckpts:
            print(f"\n================ {split_name}: 13-Budget Learning Curve (AO-LGP seed_17) ================", flush=True)
            ev_c = evaluate_split_v6(
                partial(_make_aolgp, seed_ckpts["seed_17"]),
                ds_factory, recs, ref, view="full", budgets=BUDGETS, workers=args.workers, role_tag=rtag,
            )
            summary["budget_curves_full"][split_name]["AOLGP_v7_seed_17"] = strip_raw_rows(ev_c)
            print(f"  [Curve {split_name} AOLGP_v7_seed_17] ({ev_c['seconds']:.1f}s) b=32/128/512 pos: "
                  f"{ev_c['metrics']['32']['position_mm']:.4f} / {ev_c['metrics']['128']['position_mm']:.4f} / {ev_c['metrics']['512']['position_mm']:.4f}", flush=True)

        # 5. Fixed-Budget Repeat Trade-off (R=1, 2, 3) & Secondary Diagnostics
        rep_budgets = (48, 96, 192, 384)
        rep_models = []
        if "AOLGP_ab2_no_adjoint_het" in ab_ckpts:
            rep_models.append(("AOLGP_ab2_no_adjoint_het", partial(_make_aolgp, ab_ckpts["AOLGP_ab2_no_adjoint_het"])))
        if "seed_17" in seed_ckpts:
            rep_models.append(("AOLGP_v7_seed_17", partial(_make_aolgp, seed_ckpts["seed_17"])))
        for r_name, fac in rep_models:
            summary["repeat_tradeoff_full"][split_name][r_name] = {}
            for r_cnt in (1, 2, 3):
                ev_r = evaluate_split_v6(
                    fac, ds_factory, recs, ref, view="full", budgets=rep_budgets,
                    workers=args.workers, role_tag=rtag, repeats=r_cnt,
                )
                summary["repeat_tradeoff_full"][split_name][r_name][f"R{r_cnt}"] = strip_raw_rows(ev_r)

        diag_models = []
        if "AOLGP_ab1_no_ortho_kernel" in ab_ckpts:
            diag_models.append(("AOLGP_ab1_no_ortho_kernel", partial(_make_aolgp, ab_ckpts["AOLGP_ab1_no_ortho_kernel"]), ("full",)))
        if "AOLGP_ab2_no_adjoint_het" in ab_ckpts:
            diag_models.append(("AOLGP_ab2_no_adjoint_het", partial(_make_aolgp, ab_ckpts["AOLGP_ab2_no_adjoint_het"]), ("full",)))
        if "seed_17" in seed_ckpts:
            diag_models.append(("AOLGP_v7_seed_17", partial(_make_aolgp, seed_ckpts["seed_17"]), ("full", "no_orientation", "no_load")))
        for d_name, fac, d_views in diag_models:
            summary["diagnostics"][split_name][d_name] = {}
            for dv in d_views:
                bs = (128, 512) if dv == "full" else (512,)
                diag = run_diagnostics(fac, ds_factory, recs, ref, view=dv, budgets=bs, workers=args.workers)
                summary["diagnostics"][split_name][d_name][dv] = diag
                ct = diag["budgets"]["512"]["crosstalk"]
                het = diag["budgets"]["512"].get("heteroscedastic_alignment", {})
                print(
                    f"  [Diag {split_name} {d_name:26s} {dv:14s}] "
                    f"corr(GE/GR/ER)=({ct['corr_GE']:+.3f}/{ct['corr_GR']:+.3f}/{ct['corr_ER']:+.3f}) | "
                    f"het_r={het.get('pearson_log_tr_t', 0.0):+.3f} rho={het.get('spearman_log_tr_t', 0.0):+.3f}",
                    flush=True,
                )

        (out / "aolgp_v7_sim_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    # 6. Online Calibration Solve Latency Benchmark
    if "seed_17" in seed_ckpts:
        ood_recs = splits["Test-OOD"][0]
        seen_m = set()
        sample_12 = []
        for r in ood_recs:
            if r.model not in seen_m:
                seen_m.add(r.model)
                sample_12.append(r)
        summary["latency_benchmark"]["AOLGP_v7"] = benchmark_aolgp_latency(
            ds, sample_12, seed_ckpts["seed_17"], gpu_device=args.gpu_device
        )
        lat = summary["latency_benchmark"]["AOLGP_v7"]
        c = lat["cpu_ms"]
        print(
            f"[Latency AO-LGP v7] params={lat['num_parameters']:,} | "
            f"CPU(32/128/512)={c['32']['median_ms']:.1f}/{c['128']['median_ms']:.1f}/{c['512']['median_ms']:.1f}ms",
            flush=True,
        )

    out_json = out / "aolgp_v7_sim_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete AO-LGP v7 simulation benchmark JSON -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
