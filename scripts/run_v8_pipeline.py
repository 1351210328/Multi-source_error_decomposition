"""Unified End-to-End Pipeline CLI for GER-v8-Canonical & MO-LGP (v8).

Subcommands:
  1. generate      : Generate 13,000 GER-v8-Canonical shards + cryptographic audit summary.
  2. fit-artifacts : Fit Train-only reference_v8.json, graph_stats_v8.json & phys_anchor_v8.npz.
  3. train         : Train MOLGPv8 (full or single-factor ablation) with 5-view Validation selection.
  4. eval-sim      : Evaluate Validation / Test-ID / Test-OOD (5 views, budgets, extrapolations, 2000x bootstrap).
  5. eval-real     : Zero-shot evaluation across all 9 real robots (12 series) across Pillars R1..R4.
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ger_v8.data_v8 import ProductionV8, ReadOnlyTestDatasetV8  # noqa: E402
from src.ger_v8.protocol_and_generator import run_generation_cli  # noqa: E402
from src.models.ger_v0.data import VIEWS  # noqa: E402
from src.models.ger_v0.public import BUDGETS  # noqa: E402
from src.models.molgp_v8.eval_real_v8 import run_real_robots_suite_v8  # noqa: E402
from src.models.molgp_v8.eval_sim_v8 import (  # noqa: E402
    AnalyticalRulerAdapterV8,
    compute_validation_selection_score_v8,
    evaluate_extrapolation_v8,
    evaluate_split_v8,
    paired_model_bootstrap_v8,
    strip_raw_rows_v8,
    validation_monitor_panel_v8,
)
from src.models.molgp_v8.model_v8 import (  # noqa: E402
    MOLGPPredictorV8,
    MOLGPv8,
    VALID_ABLATIONS_V8,
)
from src.models.molgp_v8.train_v8 import (  # noqa: E402
    fit_train_artifacts_v8,
    train_molgp_v8,
)


def _make_molgp_predictor_cpu(ckpt_path: str) -> MOLGPPredictorV8:
    m = MOLGPv8.load_checkpoint(Path(ckpt_path), device="cpu")
    return MOLGPPredictorV8(m)


def _make_ruler_predictor(kind: str, anchor_path: str) -> AnalyticalRulerAdapterV8:
    return AnalyticalRulerAdapterV8(kind, Path(anchor_path))


def _make_prod_ds(ds_root: str, manifest: str, report_dir: str) -> ProductionV8:
    return ProductionV8(Path(ds_root), manifest_path=Path(manifest), report_dir=Path(report_dir))


def _make_test_ds(ds_root: str, manifest: str, report_dir: str) -> ReadOnlyTestDatasetV8:
    return ReadOnlyTestDatasetV8(Path(ds_root), manifest_path=Path(manifest), report_dir=Path(report_dir))


def cmd_generate(args: argparse.Namespace) -> None:
    run_generation_cli(args)


def cmd_fit_artifacts(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    res = fit_train_artifacts_v8(
        ds_root=args.dataset,
        manifest_path=args.manifest,
        report_dir=args.report_dir,
        out_dir=args.out_dir,
        workers=args.workers,
    )
    dt = time.perf_counter() - t0
    print(f"[Fit-Artifacts-v8] Completed in {dt:.1f}s -> {args.out_dir}", flush=True)
    print(json.dumps(res["reference"], indent=2), flush=True)


def cmd_train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    art_dir = Path(args.artifacts_dir)
    reference = json.loads((art_dir / "reference_v8.json").read_text(encoding="utf-8"))
    graph_stats = json.loads((art_dir / "graph_stats_v8.json").read_text(encoding="utf-8"))
    with np.load(art_dir / "phys_anchor_v8.npz", allow_pickle=False) as d:
        anchors = {k: d[k] for k in d.files}

    ablation = None if args.ablation in (None, "", "none", "None") else args.ablation
    if ablation not in VALID_ABLATIONS_V8:
        raise ValueError(f"Invalid ablation {ablation!r}; valid={VALID_ABLATIONS_V8}")

    cfg = {
        "ablation": ablation,
        "hidden": args.hidden,
        "steps": args.steps,
        "gn_steps": args.gn_steps,
        "min_e_cv": args.min_e_cv,
        "seed": args.seed,
    }
    model = MOLGPv8(
        graph_stats=graph_stats,
        phys_mean=anchors["phys_mean"],
        phys_chol=anchors["phys_chol"],
        phys_shared=anchors["phys_shared"],
        phys_row=anchors["phys_row"],
        r_mean_sd=anchors["r_mean_sd"],
        r_arrival_sd=anchors["r_arrival_sd"],
        r_length=anchors["r_length"],
        config=cfg,
    ).to(args.device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_prod = ProductionV8(args.dataset, manifest_path=args.manifest, report_dir=args.report_dir)
    val_panel = validation_monitor_panel_v8(ds_prod, per_model=args.val_per_model)
    ds_fn = partial(_make_prod_ds, str(args.dataset), str(args.manifest), str(args.report_dir))

    best_score = float("inf")

    def _on_epoch(ep: int, m: MOLGPv8, row: dict) -> None:
        nonlocal best_score
        tmp_ckpt = out_dir / f"_tmp_ep{ep}.pt"
        m.save_checkpoint(tmp_ckpt, extra={"epoch": ep})
        p_fn = partial(_make_molgp_predictor_cpu, str(tmp_ckpt))
        val_views = {}
        for vw in VIEWS:
            res_vw = evaluate_split_v8(
                p_fn, ds_fn, val_panel, reference,
                view=vw, budgets=(128,), workers=args.eval_workers, role_tag=810,
            )
            val_views[vw] = strip_raw_rows_v8(res_vw)
        tmp_ckpt.unlink(missing_ok=True)

        sel_score = compute_validation_selection_score_v8(val_views, budget="128")
        row["val_selection_score"] = sel_score
        row["val_full_128"] = val_views["full"]["metrics"]["128"]
        row["val_no_orient_128"] = val_views["no_orientation"]["metrics"]["128"]
        f128 = row["val_full_128"]
        o128 = row["val_no_orient_128"]
        print(
            f"  [Val ep={ep}] score={sel_score:.4f} | full: pos={f128['pos_rmse_mm']:.3f}mm "
            f"G_t={f128['G_nrmse_t']:.3f} E_t={f128['E_nrmse_t']:.3f} R_r={f128['R_nrmse_r']:.3f} "
            f"cov6d={f128['cov95_pose6d']:.3f} rep_ratio={f128['rep_std_ratio']:.3f} | "
            f"no_orient: cov3d={o128['cov95_pos3d']:.3f} cov6d={o128['cov95_pose6d']:.3f}",
            flush=True,
        )
        if sel_score < best_score:
            best_score = sel_score
            m.save_checkpoint(out_dir / "best.pt", extra={"best_epoch": ep, "val_selection_score": sel_score, "val_views": val_views})
            print(f"  --> Saved new best.pt (epoch {ep}, val_score={sel_score:.4f})", flush=True)

    train_molgp_v8(
        model=model,
        ds_root=args.dataset,
        manifest_path=args.manifest,
        report_dir=args.report_dir,
        reference=reference,
        output_dir=out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        loader_workers=args.loader_workers,
        samples_per_epoch=args.samples_per_epoch,
        epoch_callback=_on_epoch,
    )


def cmd_eval_sim(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    art_dir = Path(args.artifacts_dir)
    reference = json.loads((art_dir / "reference_v8.json").read_text(encoding="utf-8"))
    anchor_path = art_dir / "phys_anchor_v8.npz"

    ds_prod = ProductionV8(args.dataset, manifest_path=args.manifest, report_dir=args.report_dir)
    ds_test = ReadOnlyTestDatasetV8(args.dataset, manifest_path=args.manifest, report_dir=args.report_dir)
    prod_fn = partial(_make_prod_ds, str(args.dataset), str(args.manifest), str(args.report_dir))
    test_fn = partial(_make_test_ds, str(args.dataset), str(args.manifest), str(args.report_dir))

    val_recs = ds_prod.records("Validation")
    tid_recs = ds_test.records("Test-ID")
    tood_recs = ds_test.records("Test-OOD")

    # Ensure V0 stub is synthesized once before spawning worker processes
    _ = AnalyticalRulerAdapterV8("PhysGP", anchor_path)

    predictors: dict[str, object] = {
        "PhysLS_v8": partial(_make_ruler_predictor, "PhysLS", str(anchor_path)),
        "PhysGP_v8": partial(_make_ruler_predictor, "PhysGP", str(anchor_path)),
    }
    for spec in args.checkpoints:
        name, cpath = spec.split("=", 1)
        predictors[name] = partial(_make_molgp_predictor_cpu, cpath)

    primary_name = args.primary_name
    if primary_name not in predictors:
        raise ValueError(f"primary_name {primary_name!r} not in predictors {list(predictors)}")

    summary: dict = {
        "version": "molgp_v8_simulation_suite_v1",
        "primary_model": primary_name,
        "validation_2120": {},
        "test_id_1060": {},
        "test_ood_2400": {},
        "extrapolations": {"test_id": {}, "test_ood": {}},
        "paired_bootstrap_vs_primary": {"test_id": {}, "test_ood": {}},
    }

    # 1. Validation (2,120) selection audit at budget=128 & 512 across 5 views for primary + ablations
    if not args.skip_validation:
        print("\n=== [Sim-v8 1/4] Full Validation (2,120 installs) 5-View Audit ===", flush=True)
        for mname, p_fn in predictors.items():
            v_views = {}
            for vw in VIEWS:
                r = evaluate_split_v8(
                    p_fn, prod_fn, val_recs, reference,
                    view=vw, budgets=(128, 512), workers=args.workers, role_tag=820,
                )
                v_views[vw] = strip_raw_rows_v8(r)
            sel = compute_validation_selection_score_v8(v_views, budget="128")
            summary["validation_2120"][mname] = {"selection_score_b128": sel, "views": v_views}
            f512 = v_views["full"]["metrics"]["512"]
            print(
                f"  [Val {mname:30s}] sel={sel:.4f} | full@512: pos={f512['pos_rmse_mm']:.3f}mm "
                f"rot={f512['rot_rmse_deg']:.4f}deg G_t={f512['G_nrmse_t']:.3f} E_t={f512['E_nrmse_t']:.3f} "
                f"R_t={f512['R_nrmse_t']:.3f} R_r={f512['R_nrmse_r']:.3f} cov6d={f512['cov95_pose6d']:.3f}",
                flush=True,
            )

    # 2. Test-ID (1,060) & Test-OOD (2,400) across all 5 views + 2,000x paired bootstrap
    for split_key, split_label, recs, role_tag in [
        ("test_id_1060", "test_id", tid_recs, 830),
        ("test_ood_2400", "test_ood", tood_recs, 840),
    ]:
        print(f"\n=== [Sim-v8 2/4] Evaluating {split_key} ({len(recs)} installs) across 5 views ===", flush=True)
        raw_cache: dict[str, dict[str, list[dict]]] = {vw: {} for vw in VIEWS}
        for mname, p_fn in predictors.items():
            summary[split_key][mname] = {}
            for vw in VIEWS:
                b_tuple = tuple(BUDGETS) if (vw == "full" and mname in (primary_name, "PhysGP_v8", "PhysLS_v8")) else (128, 512)
                r = evaluate_split_v8(
                    p_fn, test_fn, recs, reference,
                    view=vw, budgets=b_tuple, workers=args.workers, role_tag=role_tag,
                )
                raw_cache[vw][mname] = r["_raw_rows"]
                summary[split_key][mname][vw] = strip_raw_rows_v8(r)
            f512 = summary[split_key][mname]["full"]["metrics"]["512"]
            no512 = summary[split_key][mname]["no_orientation"]["metrics"]["512"]
            nl512 = summary[split_key][mname]["no_load"]["metrics"]["512"]
            np512 = summary[split_key][mname]["no_physical"]["metrics"]["512"]
            na512 = summary[split_key][mname]["native"]["metrics"]["512"]
            print(
                f"  [{split_label:8s} {mname:28s}] full: pos={f512['pos_rmse_mm']:.3f}mm G_t={f512['G_nrmse_t']:.3f} "
                f"E_t={f512['E_nrmse_t']:.3f} R_t={f512['R_nrmse_t']:.3f} R_r={f512['R_nrmse_r']:.3f} "
                f"cov6d={f512['cov95_pose6d']:.3f} rep_ratio={f512['rep_std_ratio']:.3f} | "
                f"no_ori_cov3d={no512['cov95_pos3d']:.3f} cov6d={no512['cov95_pose6d']:.3f} | "
                f"no_load_pos={nl512['pos_rmse_mm']:.3f} | no_phys_pos={np512['pos_rmse_mm']:.3f} | nat_pos={na512['pos_rmse_mm']:.3f}",
                flush=True,
            )

        # 2,000x model-stratified paired bootstrap at budget=512 across all 5 views
        for vw in VIEWS:
            summary["paired_bootstrap_vs_primary"][split_label][vw] = {}
            prim_rows = raw_cache[vw][primary_name]
            prim_b_idx = -1  # budget 512 is always last in both BUDGETS and (128, 512)
            for mname in predictors:
                if mname == primary_name:
                    continue
                other_rows = raw_cache[vw][mname]
                # Align budget=-1 slice as 1-budget rows for paired bootstrap
                p_slice = [{**r, "core": r["core"][-1:, :]} for r in prim_rows]
                o_slice = [{**r, "core": r["core"][-1:, :]} for r in other_rows]
                summary["paired_bootstrap_vs_primary"][split_label][vw][mname] = paired_model_bootstrap_v8(
                    p_slice, o_slice, budget_idx=0, n_boot=2000, seed=202608
                )

    # 3. Dedicated Extrapolation Benchmarks (Payload Light->Heavy & 20-deg Buffered Spatial)
    print("\n=== [Sim-v8 3/4] Dedicated Extrapolation Benchmarks (Payload Light->Heavy & 20-deg Spatial Gap) ===", flush=True)
    for split_label, recs in [("test_id", tid_recs), ("test_ood", tood_recs)]:
        for kind in ("payload_light_to_heavy", "spatial_buffered_20deg"):
            summary["extrapolations"][split_label][kind] = {}
            for mname, p_fn in predictors.items():
                er = evaluate_extrapolation_v8(
                    p_fn, test_fn, recs, reference,
                    kind=kind, view="full", budget=128, workers=args.workers,
                )
                summary["extrapolations"][split_label][kind][mname] = strip_raw_rows_v8(er)
                em = er["metrics"]
                print(
                    f"  [{split_label:8s} {kind:24s} {mname:28s}] pos={em['pos_rmse_mm']:.3f}mm "
                    f"G_pos={em['G_pos_mm']:.3f}mm E_pos={em['E_pos_mm']:.3f}mm cov6d={em['cov95_pose6d']:.3f}",
                    flush=True,
                )

    summary["elapsed_seconds"] = float(time.perf_counter() - t0)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Sim-v8 Complete] Saved objective simulation suite ({summary['elapsed_seconds']/60.0:.2f} min) -> {out_p}", flush=True)


def cmd_eval_real(args: argparse.Namespace) -> None:
    ab_dict = {}
    for spec in args.ablations or []:
        k, v = spec.split("=", 1)
        ab_dict[k] = Path(v)
    res = run_real_robots_suite_v8(
        v8_real_root=args.v8_real_root,
        anchor_path=args.anchor,
        molgp_checkpoints=[Path(p) for p in args.checkpoints],
        ablation_checkpoints=ab_dict,
    )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Real-v8 Complete] Saved 9-robot (12-series) report ({res['elapsed_seconds']/60.0:.2f} min) -> {out_p}", flush=True)


def build_cli() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    # 1. generate
    p_gen = sub.add_parser("generate", help="Generate GER-v8-Canonical dataset shards + audit")
    p_gen.add_argument("--source-root", type=Path, default=ROOT)
    p_gen.add_argument("--protocol", type=Path, default=ROOT / "configs/generation_parameter_protocol.v8.json")
    p_gen.add_argument("--manifest", type=Path, default=ROOT / "configs/split_manifest_v6.json")
    p_gen.add_argument("--v6-dataset", type=Path, default=None)
    p_gen.add_argument("--output", type=Path, required=True)
    p_gen.add_argument("--report-dir", type=Path, required=True)
    p_gen.add_argument("--workers", type=int, default=64)
    p_gen.add_argument("--production", action="store_true")
    p_gen.add_argument("--resume", action="store_true")
    p_gen.add_argument("--models", nargs="*", default=None)
    p_gen.add_argument("--start", type=int, default=0)
    p_gen.add_argument("--slots", type=int, default=2)
    p_gen.set_defaults(func=cmd_generate)

    # 2. fit-artifacts
    p_fit = sub.add_parser("fit-artifacts", help="Fit Train-only reference & anchor artifacts")
    p_fit.add_argument("--dataset", type=Path, required=True)
    p_fit.add_argument("--manifest", type=Path, default=ROOT / "configs/split_manifest_v6.json")
    p_fit.add_argument("--report-dir", type=Path, required=True)
    p_fit.add_argument("--out-dir", type=Path, required=True)
    p_fit.add_argument("--workers", type=int, default=48)
    p_fit.set_defaults(func=cmd_fit_artifacts)

    # 3. train
    p_tr = sub.add_parser("train", help="Train MOLGPv8 or single-factor ablation")
    p_tr.add_argument("--dataset", type=Path, required=True)
    p_tr.add_argument("--manifest", type=Path, default=ROOT / "configs/split_manifest_v6.json")
    p_tr.add_argument("--report-dir", type=Path, required=True)
    p_tr.add_argument("--artifacts-dir", type=Path, required=True)
    p_tr.add_argument("--out-dir", type=Path, required=True)
    p_tr.add_argument("--ablation", type=str, default="none")
    p_tr.add_argument("--device", type=str, default="cuda:0")
    p_tr.add_argument("--epochs", type=int, default=8)
    p_tr.add_argument("--batch-size", type=int, default=8)
    p_tr.add_argument("--lr", type=float, default=1.5e-3)
    p_tr.add_argument("--weight-decay", type=float, default=1e-3)
    p_tr.add_argument("--hidden", type=int, default=96)
    p_tr.add_argument("--steps", type=int, default=3)
    p_tr.add_argument("--gn-steps", type=int, default=3)
    p_tr.add_argument("--min-e-cv", type=float, default=0.38)
    p_tr.add_argument("--seed", type=int, default=17)
    p_tr.add_argument("--loader-workers", type=int, default=10)
    p_tr.add_argument("--eval-workers", type=int, default=20)
    p_tr.add_argument("--val-per-model", type=int, default=8)
    p_tr.add_argument("--samples-per-epoch", type=int, default=None)
    p_tr.set_defaults(func=cmd_train)

    # 4. eval-sim
    p_es = sub.add_parser("eval-sim", help="Run full objective simulation & extrapolation evaluation")
    p_es.add_argument("--dataset", type=Path, required=True)
    p_es.add_argument("--manifest", type=Path, default=ROOT / "configs/split_manifest_v6.json")
    p_es.add_argument("--report-dir", type=Path, required=True)
    p_es.add_argument("--artifacts-dir", type=Path, required=True)
    p_es.add_argument("--checkpoints", nargs="+", required=True, help="List of Name=/path/to/best.pt")
    p_es.add_argument("--primary-name", type=str, default="MOLGP_v8")
    p_es.add_argument("--workers", type=int, default=48)
    p_es.add_argument("--skip-validation", action="store_true")
    p_es.add_argument("--out", type=Path, required=True)
    p_es.set_defaults(func=cmd_eval_sim)

    # 5. eval-real
    p_er = sub.add_parser("eval-real", help="Run zero-shot 9-robot (12-series) real-world evaluation")
    p_er.add_argument("--v8-real-root", type=Path, required=True)
    p_er.add_argument("--anchor", type=Path, required=True)
    p_er.add_argument("--checkpoints", nargs="+", required=True, help="Primary seed checkpoints")
    p_er.add_argument("--ablations", nargs="*", default=None, help="Optional Name=/path/to/best.pt")
    p_er.add_argument("--out", type=Path, required=True)
    p_er.set_defaults(func=cmd_eval_real)

    return ap


def main() -> None:
    ap = build_cli()
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
