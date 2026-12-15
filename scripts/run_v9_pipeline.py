"""Unified End-to-End Pipeline CLI for GER-v9-Realistic & PhyNet-GER (v9).

Subcommands:
  1. generate      : Generate 13,000 GER-v9-Realistic causal shards + cryptographic audit summary.
  2. fit-artifacts : Fit Train-only reference_v9.json, graph_stats_v9.json & phys_anchor_v9.npz.
  3. train         : Train PhyNetGERv9 (full or single-factor ablation) with 3-view Validation selection.
  4. train-mlp     : Train DeepMLPV9 pure neural baseline with identical Validation selection.
  5. eval-sim      : Evaluate Validation / Test-ID / Test-OOD (3 realistic views, budgets, hybrid heavy-load
                     calibration, buffered spatial generalization, 2000x paired bootstrap).
  6. eval-real     : Zero-shot evaluation across all 9 real robots (12 series) across Pillars R1..R4.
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

from src.ger_v9.data_v9 import ProductionV9, REALISTIC_VIEWS_V9, ReadOnlyTestDatasetV9  # noqa: E402
from src.ger_v9.protocol_and_generator import run_generation_cli_v9  # noqa: E402
from src.models.ger_v0.public import BUDGETS  # noqa: E402
from src.models.phynet_v9.baselines_v9 import (  # noqa: E402
    DeepMLPPredictorV9,
    DeepMLPV9,
    PhysCalibLSV9,
    PureGPV9,
    TwoStagePhysGPV9,
)
from src.models.phynet_v9.eval_real_v9 import run_real_robots_suite_v9  # noqa: E402
from src.models.phynet_v9.eval_sim_v9 import (  # noqa: E402
    compute_validation_selection_score_v9,
    evaluate_hybrid_heavy_calibration_v9,
    evaluate_spatial_generalization_v9,
    evaluate_split_v9,
    paired_bootstrap_ci_v9,
    strip_raw_rows_v9,
    validation_monitor_panel_v9,
)
from src.models.phynet_v9.model_v9 import (  # noqa: E402
    PhyNetGERv9,
    PhyNetPredictorV9,
    VALID_ABLATIONS_V9,
)
from src.models.phynet_v9.train_v9 import (  # noqa: E402
    fit_train_artifacts_v9,
    train_deep_mlp_v9,
    train_phynet_v9,
)


def _make_phynet_predictor_cpu(ckpt_path: str) -> PhyNetPredictorV9:
    m = PhyNetGERv9.load_checkpoint(Path(ckpt_path), device="cpu")
    return PhyNetPredictorV9(m)


def _make_deep_mlp_predictor_cpu(ckpt_path: str) -> DeepMLPPredictorV9:
    m = DeepMLPV9.load_checkpoint(Path(ckpt_path), device="cpu")
    return DeepMLPPredictorV9(m)


def _make_baseline_predictor(kind: str, anchor_path: str):
    ap = Path(anchor_path)
    if kind == "PhysCalibLS":
        return PhysCalibLSV9(ap)
    if kind == "PureGP":
        return PureGPV9(ap)
    if kind == "TwoStagePhysGP":
        return TwoStagePhysGPV9(ap)
    raise ValueError(f"Unknown baseline kind: {kind!r}")


def _make_prod_ds(ds_root: str, manifest: str, report_dir: str) -> ProductionV9:
    return ProductionV9(Path(ds_root), manifest_path=Path(manifest), report_dir=Path(report_dir))


def _make_test_ds(ds_root: str, manifest: str, report_dir: str) -> ReadOnlyTestDatasetV9:
    return ReadOnlyTestDatasetV9(Path(ds_root), manifest_path=Path(manifest), report_dir=Path(report_dir))


def cmd_generate(args: argparse.Namespace) -> None:
    run_generation_cli_v9(args)


def cmd_fit_artifacts(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    res = fit_train_artifacts_v9(
        ds_root=args.dataset,
        manifest_path=args.manifest,
        report_dir=args.report_dir,
        out_dir=args.out_dir,
        workers=args.workers,
    )
    dt = time.perf_counter() - t0
    print(f"[Fit-Artifacts-v9] Completed in {dt:.1f}s -> {args.out_dir}", flush=True)
    print(json.dumps(res["reference"], indent=2), flush=True)


def cmd_train(args: argparse.Namespace) -> None:
    torch.set_num_threads(max(1, int(args.torch_threads)))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    art_dir = Path(args.artifacts_dir)
    reference = json.loads((art_dir / "reference_v9.json").read_text(encoding="utf-8"))
    graph_stats = json.loads((art_dir / "graph_stats_v9.json").read_text(encoding="utf-8"))
    with np.load(art_dir / "phys_anchor_v9.npz", allow_pickle=False) as d:
        anchors = {k: d[k] for k in d.files}

    ablation = None if args.ablation in (None, "", "none", "None") else args.ablation
    if ablation not in VALID_ABLATIONS_V9:
        raise ValueError(f"Invalid ablation {ablation!r}; valid={VALID_ABLATIONS_V9}")

    cfg = {
        "ablation": ablation,
        "hidden": args.hidden,
        "steps": args.steps,
        "dk_dim": args.dk_dim,
        "seed": args.seed,
    }
    model = PhyNetGERv9(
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
    ds_prod = ProductionV9(args.dataset, manifest_path=args.manifest, report_dir=args.report_dir)
    val_panel = validation_monitor_panel_v9(ds_prod, per_model=args.val_per_model)
    ds_fn = partial(_make_prod_ds, str(args.dataset), str(args.manifest), str(args.report_dir))

    best_score = float("inf")

    def _on_epoch(ep: int, ckpt_path: Path) -> dict:
        nonlocal best_score
        p_fn = partial(_make_phynet_predictor_cpu, str(ckpt_path))
        val_views = {}
        for vw in REALISTIC_VIEWS_V9:
            res_vw = evaluate_split_v9(
                p_fn, ds_fn, val_panel, reference,
                view=vw, budgets=(128,), workers=args.eval_workers, role_tag=910,
            )
            val_views[vw] = strip_raw_rows_v9(res_vw)

        sel_score = compute_validation_selection_score_v9(val_views, budget="128")
        f128 = val_views["full"]["metrics"]["128"]
        o128 = val_views["no_orientation"]["metrics"]["128"]
        nl128 = val_views["no_load"]["metrics"]["128"]
        print(
            f"  [Val ep={ep}] score={sel_score:.4f} | full: pos={f128['pos_rmse_mm']:.3f}mm "
            f"G_t={f128['G_nrmse_t']:.3f}(R2={f128['G_r2_inst']:.3f}) "
            f"E_t={f128['E_nrmse_t']:.3f}(R2={f128['E_r2_inst']:.3f}) "
            f"R_t={f128['R_nrmse_t']:.3f} cov6d={f128['cov95_pose6d']:.3f} | "
            f"no_ori: pos={o128['pos_rmse_mm']:.3f}mm cov3d={o128['cov95_pos3d']:.3f} | "
            f"no_load: pos={nl128['pos_rmse_mm']:.3f}mm",
            flush=True,
        )
        if sel_score < best_score:
            best_score = sel_score
            model.save_checkpoint(
                out_dir / "best.pt",
                extra={"best_epoch": ep, "val_selection_score": sel_score, "val_views": val_views},
            )
            print(f"  --> Saved new best.pt (epoch {ep}, val_score={sel_score:.4f})", flush=True)
        return {
            "val_selection_score": sel_score,
            "val_full_128": f128,
            "val_no_orient_128": o128,
            "val_no_load_128": nl128,
        }

    history = train_phynet_v9(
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
    (out_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")


def cmd_train_mlp(args: argparse.Namespace) -> None:
    torch.set_num_threads(max(1, int(args.torch_threads)))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    art_dir = Path(args.artifacts_dir)
    reference = json.loads((art_dir / "reference_v9.json").read_text(encoding="utf-8"))
    model = DeepMLPV9(width=args.width).to(args.device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_prod = ProductionV9(args.dataset, manifest_path=args.manifest, report_dir=args.report_dir)
    val_panel = validation_monitor_panel_v9(ds_prod, per_model=args.val_per_model)
    ds_fn = partial(_make_prod_ds, str(args.dataset), str(args.manifest), str(args.report_dir))

    best_score = float("inf")

    def _on_epoch(ep: int, ckpt_path: Path) -> dict:
        nonlocal best_score
        p_fn = partial(_make_deep_mlp_predictor_cpu, str(ckpt_path))
        val_views = {}
        for vw in REALISTIC_VIEWS_V9:
            r = evaluate_split_v9(
                p_fn, ds_fn, val_panel, reference,
                view=vw, budgets=(128,), workers=args.eval_workers, role_tag=911,
            )
            val_views[vw] = strip_raw_rows_v9(r)
        sel = (
            0.45 * val_views["full"]["metrics"]["128"]["pos_rmse_mm"]
            + 0.35 * val_views["no_orientation"]["metrics"]["128"]["pos_rmse_mm"]
            + 0.20 * val_views["no_load"]["metrics"]["128"]["pos_rmse_mm"]
        )
        print(f"  [Val DeepMLP ep={ep}] weighted_pos_rmse={sel:.4f} mm", flush=True)
        if sel < best_score:
            best_score = sel
            model.save_checkpoint(out_dir / "best.pt", extra={"best_epoch": ep, "val_pos_rmse": sel})
        return {"val_weighted_pos_rmse": sel}

    history = train_deep_mlp_v9(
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
    (out_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")


def cmd_eval_sim(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    art_dir = Path(args.artifacts_dir)
    reference = json.loads((art_dir / "reference_v9.json").read_text(encoding="utf-8"))
    anchor_path = art_dir / "phys_anchor_v9.npz"

    ds_prod = ProductionV9(args.dataset, manifest_path=args.manifest, report_dir=args.report_dir)
    ds_test = ReadOnlyTestDatasetV9(args.dataset, manifest_path=args.manifest, report_dir=args.report_dir)
    prod_fn = partial(_make_prod_ds, str(args.dataset), str(args.manifest), str(args.report_dir))
    test_fn = partial(_make_test_ds, str(args.dataset), str(args.manifest), str(args.report_dir))

    val_recs = ds_prod.records("Validation")
    tid_recs = ds_test.records("Test-ID")
    tood_recs = ds_test.records("Test-OOD")

    predictors: dict[str, object] = {
        "PhysCalibLS_v9": partial(_make_baseline_predictor, "PhysCalibLS", str(anchor_path)),
        "PureGP_v9": partial(_make_baseline_predictor, "PureGP", str(anchor_path)),
        "TwoStagePhysGP_v9": partial(_make_baseline_predictor, "TwoStagePhysGP", str(anchor_path)),
    }
    if args.deep_mlp is not None and Path(args.deep_mlp).exists():
        predictors["DeepMLP_v9"] = partial(_make_deep_mlp_predictor_cpu, str(args.deep_mlp))

    for spec in args.checkpoints:
        name, cpath = spec.split("=", 1)
        predictors[name] = partial(_make_phynet_predictor_cpu, cpath)

    primary_name = args.primary_name
    if primary_name not in predictors:
        raise ValueError(f"primary_name {primary_name!r} not in predictors {list(predictors)}")

    summary: dict = {
        "version": "phynet_v9_realistic_simulation_suite_v1",
        "primary_model": primary_name,
        "views_evaluated": list(REALISTIC_VIEWS_V9),
        "validation_2120": {},
        "test_id_1060": {},
        "test_ood_2400": {},
        "hybrid_heavy_calibration": {"test_id": {}, "test_ood": {}},
        "spatial_buffered_20deg": {"test_id": {}, "test_ood": {}},
        "paired_bootstrap_vs_primary_b512": {"test_id": {}, "test_ood": {}},
        "paired_bootstrap_vs_primary_b64": {"test_id": {}, "test_ood": {}},
    }

    # 1. Validation (2,120) selection audit across 3 realistic known-chain views
    if not args.skip_validation:
        print("\n=== [Sim-v9 1/4] Full Validation (2,120 installs) 3-View Audit ===", flush=True)
        for mname, p_fn in predictors.items():
            v_views = {}
            for vw in REALISTIC_VIEWS_V9:
                r = evaluate_split_v9(
                    p_fn, prod_fn, val_recs, reference,
                    view=vw, budgets=(128, 512), workers=args.workers, role_tag=920,
                )
                v_views[vw] = strip_raw_rows_v9(r)
            sel = compute_validation_selection_score_v9(v_views, budget="128")
            summary["validation_2120"][mname] = {"selection_score_b128": sel, "views": v_views}
            f128 = v_views["full"]["metrics"]["128"]
            f512 = v_views["full"]["metrics"]["512"]
            print(
                f"  [Val {mname:28s}] sel={sel:.4f} | full@128 pos={f128['pos_rmse_mm']:.3f}mm | "
                f"full@512 pos={f512['pos_rmse_mm']:.3f}mm G_t={f512['G_nrmse_t']:.3f}(R2={f512['G_r2_inst']:.3f}) "
                f"E_t={f512['E_nrmse_t']:.3f}(R2={f512['E_r2_inst']:.3f}) R_t={f512['R_nrmse_t']:.3f} cov6d={f512['cov95_pose6d']:.3f}",
                flush=True,
            )

    # 2. Test-ID (1,060) & Test-OOD (2,400) across 3 realistic views + budgets + 2,000x paired bootstrap
    key_budgets_6 = (16, 32, 64, 128, 256, 512)
    for split_key, split_label, recs, role_tag in [
        ("test_id_1060", "test_id", tid_recs, 930),
        ("test_ood_2400", "test_ood", tood_recs, 940),
    ]:
        print(f"\n=== [Sim-v9 2/4] Evaluating {split_key} ({len(recs)} installs) across 3 realistic views ===", flush=True)
        raw_cache: dict[str, dict[str, tuple[tuple[int, ...], list[dict]]]] = {vw: {} for vw in REALISTIC_VIEWS_V9}
        for mname, p_fn in predictors.items():
            summary[split_key][mname] = {}
            for vw in REALISTIC_VIEWS_V9:
                if vw == "full" and mname in (primary_name, "TwoStagePhysGP_v9", "PhysCalibLS_v9", "PureGP_v9", "DeepMLP_v9"):
                    b_tuple = tuple(BUDGETS)
                else:
                    b_tuple = key_budgets_6
                r = evaluate_split_v9(
                    p_fn, test_fn, recs, reference,
                    view=vw, budgets=b_tuple, workers=args.workers, role_tag=role_tag,
                )
                raw_cache[vw][mname] = (b_tuple, r["_raw_rows"])
                summary[split_key][mname][vw] = strip_raw_rows_v9(r)
            f64 = summary[split_key][mname]["full"]["metrics"]["64"]
            f512 = summary[split_key][mname]["full"]["metrics"]["512"]
            no512 = summary[split_key][mname]["no_orientation"]["metrics"]["512"]
            nl512 = summary[split_key][mname]["no_load"]["metrics"]["512"]
            print(
                f"  [{split_label:8s} {mname:26s}] full@64={f64['pos_rmse_mm']:.3f}mm full@512={f512['pos_rmse_mm']:.3f}mm "
                f"G={f512['G_pos_mm']:.3f}mm(R2={f512['G_r2_inst']:.3f}) E={f512['E_pos_mm']:.3f}mm(R2={f512['E_r2_inst']:.3f}) "
                f"R={f512['R_pos_mm']:.3f}mm cov6d={f512['cov95_pose6d']:.3f} | "
                f"no_ori@512={no512['pos_rmse_mm']:.3f}mm | no_load@512={nl512['pos_rmse_mm']:.3f}mm",
                flush=True,
            )

        # 2,000x model-stratified paired bootstrap at budget=512 AND few-shot budget=64
        for vw in REALISTIC_VIEWS_V9:
            summary["paired_bootstrap_vs_primary_b512"][split_label][vw] = {}
            summary["paired_bootstrap_vs_primary_b64"][split_label][vw] = {}
            prim_bt, prim_rows = raw_cache[vw][primary_name]
            idx_prim_512 = prim_bt.index(512)
            idx_prim_64 = prim_bt.index(64)
            prim_512_only = [{**r, "core": r["core"][idx_prim_512:idx_prim_512 + 1]} for r in prim_rows]
            prim_64_only = [{**r, "core": r["core"][idx_prim_64:idx_prim_64 + 1]} for r in prim_rows]

            for mname in predictors:
                if mname == primary_name:
                    continue
                oth_bt, oth_rows = raw_cache[vw][mname]
                i512 = oth_bt.index(512)
                i64 = oth_bt.index(64)
                oth_512_only = [{**r, "core": r["core"][i512:i512 + 1]} for r in oth_rows]
                oth_64_only = [{**r, "core": r["core"][i64:i64 + 1]} for r in oth_rows]
                summary["paired_bootstrap_vs_primary_b512"][split_label][vw][mname] = paired_bootstrap_ci_v9(
                    {"_raw_rows": prim_512_only}, {"_raw_rows": oth_512_only}, budget_index=0, n_boot=2000
                )
                summary["paired_bootstrap_vs_primary_b64"][split_label][vw][mname] = paired_bootstrap_ci_v9(
                    {"_raw_rows": prim_64_only}, {"_raw_rows": oth_64_only}, budget_index=0, n_boot=2000
                )

    # 3. Realistic Hybrid Heavy-Load Calibration & Buffered Spatial Generalization
    print("\n=== [Sim-v9 3/4] Realistic Hybrid Heavy-Load Calibration (96 light + {4,8,16,32} heavy shots) & 20-deg Spatial ===", flush=True)
    for split_label, recs in [("test_id", tid_recs), ("test_ood", tood_recs)]:
        for mname, p_fn in predictors.items():
            hr = evaluate_hybrid_heavy_calibration_v9(
                p_fn, test_fn, recs, reference,
                view="full", light_budget=96, heavy_shots_tuple=(4, 8, 16, 32), workers=args.workers,
            )
            summary["hybrid_heavy_calibration"][split_label][mname] = strip_raw_rows_v9(hr)
            hm = hr["metrics_by_heavy_shots"]
            print(
                f"  [{split_label:8s} hybrid_heavy {mname:26s}] "
                f"K=4:{hm['4']['pos_rmse_mm']:.3f}mm K=8:{hm['8']['pos_rmse_mm']:.3f}mm "
                f"K=16:{hm['16']['pos_rmse_mm']:.3f}mm(E={hm['16']['E_pos_mm']:.3f}mm) K=32:{hm['32']['pos_rmse_mm']:.3f}mm",
                flush=True,
            )

            sr = evaluate_spatial_generalization_v9(
                p_fn, test_fn, recs, reference, view="full", budget=128, workers=args.workers
            )
            summary["spatial_buffered_20deg"][split_label][mname] = strip_raw_rows_v9(sr)

    summary["elapsed_seconds"] = float(time.perf_counter() - t0)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Sim-v9 Complete] Saved simulation suite ({summary['elapsed_seconds']/60.0:.2f} min) -> {out_p}", flush=True)


def cmd_eval_real(args: argparse.Namespace) -> None:
    ab_dict = {}
    for spec in args.ablations or []:
        k, v = spec.split("=", 1)
        ab_dict[k] = Path(v)
    res = run_real_robots_suite_v9(
        v8_real_root=args.v8_real_root,
        anchor_path=args.anchor,
        phynet_checkpoints=[Path(p) for p in args.checkpoints],
        deep_mlp_checkpoint=args.deep_mlp,
        ablation_checkpoints=ab_dict,
    )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Real-v9 Complete] Saved 9-robot (12-series) report ({res['elapsed_seconds']/60.0:.2f} min) -> {out_p}", flush=True)


def build_cli() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    # 1. generate
    p_gen = sub.add_parser("generate", help="Generate GER-v9-Realistic causal dataset shards + audit")
    p_gen.add_argument("--source-root", type=Path, default=ROOT)
    p_gen.add_argument("--protocol", type=Path, default=ROOT / "configs/generation_parameter_protocol.v9.json")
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

    # 3. train (PhyNet-GER v9)
    p_tr = sub.add_parser("train", help="Train PhyNetGERv9 or single-factor ablation")
    p_tr.add_argument("--dataset", type=Path, required=True)
    p_tr.add_argument("--manifest", type=Path, default=ROOT / "configs/split_manifest_v6.json")
    p_tr.add_argument("--report-dir", type=Path, required=True)
    p_tr.add_argument("--artifacts-dir", type=Path, required=True)
    p_tr.add_argument("--out-dir", type=Path, required=True)
    p_tr.add_argument("--ablation", type=str, default="none")
    p_tr.add_argument("--device", type=str, default="cpu")
    p_tr.add_argument("--torch-threads", type=int, default=2)
    p_tr.add_argument("--epochs", type=int, default=8)
    p_tr.add_argument("--batch-size", type=int, default=8)
    p_tr.add_argument("--lr", type=float, default=1.5e-3)
    p_tr.add_argument("--weight-decay", type=float, default=1e-3)
    p_tr.add_argument("--hidden", type=int, default=96)
    p_tr.add_argument("--steps", type=int, default=3)
    p_tr.add_argument("--dk-dim", type=int, default=24)
    p_tr.add_argument("--seed", type=int, default=17)
    p_tr.add_argument("--loader-workers", type=int, default=10)
    p_tr.add_argument("--eval-workers", type=int, default=20)
    p_tr.add_argument("--val-per-model", type=int, default=8)
    p_tr.add_argument("--samples-per-epoch", type=int, default=None)
    p_tr.set_defaults(func=cmd_train)

    # 4. train-mlp (DeepMLP_v9 baseline)
    p_mlp = sub.add_parser("train-mlp", help="Train DeepMLPV9 pure neural baseline")
    p_mlp.add_argument("--dataset", type=Path, required=True)
    p_mlp.add_argument("--manifest", type=Path, default=ROOT / "configs/split_manifest_v6.json")
    p_mlp.add_argument("--report-dir", type=Path, required=True)
    p_mlp.add_argument("--artifacts-dir", type=Path, required=True)
    p_mlp.add_argument("--out-dir", type=Path, required=True)
    p_mlp.add_argument("--device", type=str, default="cpu")
    p_mlp.add_argument("--torch-threads", type=int, default=2)
    p_mlp.add_argument("--width", type=int, default=192)
    p_mlp.add_argument("--epochs", type=int, default=8)
    p_mlp.add_argument("--batch-size", type=int, default=8)
    p_mlp.add_argument("--lr", type=float, default=1.5e-3)
    p_mlp.add_argument("--weight-decay", type=float, default=1e-3)
    p_mlp.add_argument("--seed", type=int, default=17)
    p_mlp.add_argument("--loader-workers", type=int, default=10)
    p_mlp.add_argument("--eval-workers", type=int, default=20)
    p_mlp.add_argument("--val-per-model", type=int, default=8)
    p_mlp.add_argument("--samples-per-epoch", type=int, default=None)
    p_mlp.set_defaults(func=cmd_train_mlp)

    # 5. eval-sim
    p_es = sub.add_parser("eval-sim", help="Run full realistic simulation & hybrid heavy-load evaluation")
    p_es.add_argument("--dataset", type=Path, required=True)
    p_es.add_argument("--manifest", type=Path, default=ROOT / "configs/split_manifest_v6.json")
    p_es.add_argument("--report-dir", type=Path, required=True)
    p_es.add_argument("--artifacts-dir", type=Path, required=True)
    p_es.add_argument("--checkpoints", nargs="+", required=True, help="List of Name=/path/to/best.pt")
    p_es.add_argument("--deep-mlp", type=Path, default=None, help="Optional DeepMLPV9 best.pt")
    p_es.add_argument("--primary-name", type=str, default="PhyNet_v9")
    p_es.add_argument("--workers", type=int, default=48)
    p_es.add_argument("--skip-validation", action="store_true")
    p_es.add_argument("--out", type=Path, required=True)
    p_es.set_defaults(func=cmd_eval_sim)

    # 6. eval-real
    p_er = sub.add_parser("eval-real", help="Run zero-shot 9-robot (12-series) real-world evaluation")
    p_er.add_argument("--v8-real-root", type=Path, required=True)
    p_er.add_argument("--anchor", type=Path, required=True)
    p_er.add_argument("--checkpoints", nargs="+", required=True, help="Primary PhyNet seed checkpoints")
    p_er.add_argument("--deep-mlp", type=Path, default=None, help="Optional DeepMLPV9 best.pt")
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
