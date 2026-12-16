"""面向 GER-v9-Realistic 数据集与 PhyNet-GER (v9) 模型的统一端到端流水线命令行接口（CLI）。

支持子命令：
  1. generate      ：生成 13,000 个 GER-v9-Realistic 因果物理数据分片及加密哈希审计摘要。
  2. fit-artifacts ：仅基于 Train 划分拟合 reference_v9.json、graph_stats_v9.json 与 phys_anchor_v9.npz。
  3. train         ：训练 PhyNetGERv9 主模型或单因素消融模型，并执行三真实视图验证集选模。
  4. train-mlp     ：在完全一致的验证集选模准则下训练纯神经网络基线 DeepMLPV9。
  5. eval-sim      ：评估 Validation / Test-ID / Test-OOD（覆盖 3 种真实视图、全预算曲线、混合重载标定、
                     带缓冲带空间泛化以及 2,000 次分层配对自助法置信区间）。
  6. eval-real     ：在全部 9 台真机（12 组测量序列）上跨 R1..R4 四大支柱执行零样本虚实迁移评估。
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

    # 1. 在 Validation（2,120 个安装实例）上跨 3 种真实已知运动链视图执行选模审计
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

    # 2. 在 Test-ID（1,060 个实例）与 Test-OOD（2,400 个实例）上跨 3 种真实视图与多预算评估，并执行 2,000 次配对自助法检验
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

        # 在充足预算 budget=512 与少样本预算 budget=64 下执行 2,000 次按机型分层的配对自助法（Bootstrap）检验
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

    # 3. 贴合真实工业流程的混合重载标定与 20 deg 关节缓冲带空间泛化评估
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

    # 1. generate 子命令：生成因果数据集分片与审计摘要
    p_gen = sub.add_parser("generate", help="生成 GER-v9-Realistic 因果物理数据集分片与审计报告")
    p_gen.add_argument("--source-root", type=Path, default=ROOT, help="项目源码与资产根目录路径")
    p_gen.add_argument("--protocol", type=Path, default=ROOT / "configs/generation_parameter_protocol.v9.json", help="GER-v9 生成参数协议 JSON 路径")
    p_gen.add_argument("--manifest", type=Path, default=ROOT / "configs/split_manifest_v6.json", help="数据集角色划分清单 JSON 路径")
    p_gen.add_argument("--v6-dataset", type=Path, default=None, help="可选的 v6 数据集目录（用于复用关节采样网格与任务划分表）")
    p_gen.add_argument("--output", type=Path, required=True, help="输出数据集分片根目录路径")
    p_gen.add_argument("--report-dir", type=Path, required=True, help="生成审计报告输出目录路径")
    p_gen.add_argument("--workers", type=int, default=64, help="并行生成进程数")
    p_gen.add_argument("--production", action="store_true", help="是否按正式生产清单生成全部 13,000 个安装分片")
    p_gen.add_argument("--resume", action="store_true", help="是否跳过已存在且回执校验一致的安装分片以支持断点续跑")
    p_gen.add_argument("--models", nargs="*", default=None, help="仅生成指定的代表性机型名称列表")
    p_gen.add_argument("--start", type=int, default=0, help="非生产模式下的起始安装槽位编号")
    p_gen.add_argument("--slots", type=int, default=2, help="非生产模式下每个机型生成的槽位数量")
    p_gen.set_defaults(func=cmd_generate)

    # 2. fit-artifacts 子命令：拟合仅基于训练集的统计与先验锚点产物
    p_fit = sub.add_parser("fit-artifacts", help="仅基于 Train 划分拟合参考尺度、图统计量与物理先验锚点产物")
    p_fit.add_argument("--dataset", type=Path, required=True, help="GER-v9 数据集根目录路径")
    p_fit.add_argument("--manifest", type=Path, default=ROOT / "configs/split_manifest_v6.json", help="数据集角色划分清单 JSON 路径")
    p_fit.add_argument("--report-dir", type=Path, required=True, help="数据集审计报告目录路径")
    p_fit.add_argument("--out-dir", type=Path, required=True, help="拟合产物输出目录路径")
    p_fit.add_argument("--workers", type=int, default=48, help="并行统计拟合进程数")
    p_fit.set_defaults(func=cmd_fit_artifacts)

    # 3. train 子命令：训练 PhyNet-GER v9 主模型或单因素消融模型
    p_tr = sub.add_parser("train", help="训练 PhyNetGERv9 主模型或单因素神经物理消融变体")
    p_tr.add_argument("--dataset", type=Path, required=True, help="GER-v9 数据集根目录路径")
    p_tr.add_argument("--manifest", type=Path, default=ROOT / "configs/split_manifest_v6.json", help="数据集角色划分清单 JSON 路径")
    p_tr.add_argument("--report-dir", type=Path, required=True, help="数据集审计报告目录路径")
    p_tr.add_argument("--artifacts-dir", type=Path, required=True, help="训练集拟合锚点产物目录路径")
    p_tr.add_argument("--out-dir", type=Path, required=True, help="模型检查点与训练历史输出目录路径")
    p_tr.add_argument("--ablation", type=str, default="none", help="消融模式标识（none 或单因素消融名称）")
    p_tr.add_argument("--device", type=str, default="cpu", help="PyTorch 训练设备（例如 cpu 或 cuda:0）")
    p_tr.add_argument("--torch-threads", type=int, default=2, help="主训练进程 PyTorch CPU 线程数")
    p_tr.add_argument("--epochs", type=int, default=8, help="训练总轮数")
    p_tr.add_argument("--batch-size", type=int, default=8, help="梯度累积批大小（每批包含的安装任务数）")
    p_tr.add_argument("--lr", type=float, default=1.5e-3, help="AdamW 初始学习率")
    p_tr.add_argument("--weight-decay", type=float, default=1e-3, help="AdamW 权重衰减系数")
    p_tr.add_argument("--hidden", type=int, default=96, help="图网络与深度核网络隐藏层维度")
    p_tr.add_argument("--steps", type=int, default=3, help="形态图神经网络消息传递步数")
    p_tr.add_argument("--dk-dim", type=int, default=24, help="深度核流形特征嵌入维度")
    p_tr.add_argument("--seed", type=int, default=17, help="随机种子")
    p_tr.add_argument("--loader-workers", type=int, default=10, help="后台任务数据加载并行进程数")
    p_tr.add_argument("--eval-workers", type=int, default=20, help="每轮验证集监控并行评估进程数")
    p_tr.add_argument("--val-per-model", type=int, default=8, help="验证集监控面板中每个机型抽取的实例数")
    p_tr.add_argument("--samples-per-epoch", type=int, default=None, help="每轮可选的最大训练实例抽样上限")
    p_tr.set_defaults(func=cmd_train)

    # 4. train-mlp 子命令：训练 DeepMLP_v9 纯神经网络基线
    p_mlp = sub.add_parser("train-mlp", help="训练源无关纯神经网络基线 DeepMLPV9")
    p_mlp.add_argument("--dataset", type=Path, required=True, help="GER-v9 数据集根目录路径")
    p_mlp.add_argument("--manifest", type=Path, default=ROOT / "configs/split_manifest_v6.json", help="数据集角色划分清单 JSON 路径")
    p_mlp.add_argument("--report-dir", type=Path, required=True, help="数据集审计报告目录路径")
    p_mlp.add_argument("--artifacts-dir", type=Path, required=True, help="训练集拟合锚点产物目录路径")
    p_mlp.add_argument("--out-dir", type=Path, required=True, help="DeepMLPV9 检查点与训练历史输出目录路径")
    p_mlp.add_argument("--device", type=str, default="cpu", help="PyTorch 训练设备（例如 cpu 或 cuda:0）")
    p_mlp.add_argument("--torch-threads", type=int, default=2, help="主训练进程 PyTorch CPU 线程数")
    p_mlp.add_argument("--width", type=int, default=192, help="DeepMLPV9 隐藏层通道宽度")
    p_mlp.add_argument("--epochs", type=int, default=8, help="训练总轮数")
    p_mlp.add_argument("--batch-size", type=int, default=8, help="梯度累积批大小")
    p_mlp.add_argument("--lr", type=float, default=1.5e-3, help="AdamW 初始学习率")
    p_mlp.add_argument("--weight-decay", type=float, default=1e-3, help="AdamW 权重衰减系数")
    p_mlp.add_argument("--seed", type=int, default=17, help="随机种子")
    p_mlp.add_argument("--loader-workers", type=int, default=10, help="后台任务数据加载并行进程数")
    p_mlp.add_argument("--eval-workers", type=int, default=20, help="每轮验证集监控并行评估进程数")
    p_mlp.add_argument("--val-per-model", type=int, default=8, help="验证集监控面板中每个机型抽取的实例数")
    p_mlp.add_argument("--samples-per-epoch", type=int, default=None, help="每轮可选的最大训练实例抽样上限")
    p_mlp.set_defaults(func=cmd_train_mlp)

    # 5. eval-sim 子命令：执行完整仿真基准与混合重载标定评估
    p_es = sub.add_parser("eval-sim", help="运行完整真实工况仿真评估、混合重载标定与空间泛化套件")
    p_es.add_argument("--dataset", type=Path, required=True, help="GER-v9 数据集根目录路径")
    p_es.add_argument("--manifest", type=Path, default=ROOT / "configs/split_manifest_v6.json", help="数据集角色划分清单 JSON 路径")
    p_es.add_argument("--report-dir", type=Path, required=True, help="数据集审计报告目录路径")
    p_es.add_argument("--artifacts-dir", type=Path, required=True, help="训练集拟合锚点产物目录路径")
    p_es.add_argument("--checkpoints", nargs="+", required=True, help="待评估模型检查点列表，格式为 名称=/path/to/best.pt")
    p_es.add_argument("--deep-mlp", type=Path, default=None, help="可选的 DeepMLPV9 最优检查点 best.pt 路径")
    p_es.add_argument("--primary-name", type=str, default="PhyNet_v9", help="作为配对自助法参考基准的主模型名称")
    p_es.add_argument("--workers", type=int, default=48, help="并行仿真评估进程数")
    p_es.add_argument("--skip-validation", action="store_true", help="是否跳过 Validation 全量 2,120 实例选模审计")
    p_es.add_argument("--out", type=Path, required=True, help="仿真评估汇总 JSON 输出路径")
    p_es.set_defaults(func=cmd_eval_sim)

    # 6. eval-real 子命令：执行 9 台真机（12 组序列）零样本虚实迁移评估
    p_er = sub.add_parser("eval-real", help="运行 9 台真机（12 组测量序列）零样本虚实迁移评估套件")
    p_er.add_argument("--v8-real-root", type=Path, required=True, help="真机注册数据资产根目录路径")
    p_er.add_argument("--anchor", type=Path, required=True, help="物理先验锚点文件 phys_anchor_v9.npz 路径")
    p_er.add_argument("--checkpoints", nargs="+", required=True, help="主模型 PhyNet 多随机种子检查点路径列表")
    p_er.add_argument("--deep-mlp", type=Path, default=None, help="可选的 DeepMLPV9 最优检查点 best.pt 路径")
    p_er.add_argument("--ablations", nargs="*", default=None, help="可选的单因素消融检查点列表，格式为 名称=/path/to/best.pt")
    p_er.add_argument("--out", type=Path, required=True, help="真机评估汇总 JSON 输出路径")
    p_er.set_defaults(func=cmd_eval_real)

    return ap


def main() -> None:
    ap = build_cli()
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
