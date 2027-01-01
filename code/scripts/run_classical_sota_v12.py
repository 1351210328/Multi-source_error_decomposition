#!/usr/bin/env python3
"""V12 单机经典 SOTA 基线（S1–S4）公平调参 + 全量虚拟/真机多种子评估脚本。"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from collections import defaultdict
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.baselines.classical_sota import (  # noqa: E402
    POEVJMKronKrigPredictorV12,
    POEVJMLSPredictorV12,
    PhysResMLPPredictorV12,
    UniversalREMLGPPredictorV12,
)
from src.core.assets import DEFAULT_MANIFEST_V12_PATH  # noqa: E402
from src.core.types import POSE6D_VIEW_V12, POS3D_VIEW_V12, VALID_VIEWS_V12, write_json_atomic  # noqa: E402
from src.dataset.loader import ProductionV12, ReadOnlyTestDatasetV12  # noqa: E402
from src.eval.eval_real_v12 import (  # noqa: E402
    load_all_real_robots_v12,
    run_real_exp1_total_and_budgets_v12,
    run_real_exp2_single_source_v12,
)
from src.eval.eval_sim_v12 import evaluate_sim_dual_view_suite_v12, evaluate_sim_split_cpu_v12  # noqa: E402
from src.metrics.metrics_v12 import compute_validation_selection_score_v12  # noqa: E402

BASELINE_GRIDS_V12: dict[str, list[dict[str, Any]]] = {
    "S1_poe_vjm_ls": [
        {"lam_g2": 2e-3, "lam_e": 5e-3},
        {"lam_g2": 5e-3, "lam_e": 1e-2},
        {"lam_g2": 1e-2, "lam_e": 2e-2},
    ],
    "S2_poe_vjm_kron_krig": [
        {"lam_g2": 2e-3, "lam_e": 5e-3, "init_ell": 0.50, "init_nugget": 0.10},
        {"lam_g2": 5e-3, "lam_e": 5e-3, "init_ell": 0.65, "init_nugget": 0.15},
        {"lam_g2": 5e-3, "lam_e": 1e-2, "init_ell": 0.85, "init_nugget": 0.25},
    ],
    "S3_universal_reml_gp": [
        {"lam_g2": 1e-3, "lam_e": 2e-3},
        {"lam_g2": 2e-3, "lam_e": 5e-3},
        {"lam_g2": 5e-3, "lam_e": 1e-2},
    ],
    "S4_phys_res_mlp": [
        {"lam_g2": 5e-3, "lam_e": 5e-3, "hidden": 64, "steps": 120, "lr": 8e-3, "weight_decay": 3e-2},
        {"lam_g2": 5e-3, "lam_e": 1e-2, "hidden": 96, "steps": 140, "lr": 6e-3, "weight_decay": 5e-2},
    ],
}


def _build_predictor_factory(name: str, cfg: dict[str, Any], seed: int):
    def _f():
        if name == "S1_poe_vjm_ls":
            return POEVJMLSPredictorV12(**cfg)
        if name == "S2_poe_vjm_kron_krig":
            return POEVJMKronKrigPredictorV12(**cfg)
        if name == "S3_universal_reml_gp":
            return UniversalREMLGPPredictorV12(**cfg)
        if name == "S4_phys_res_mlp":
            return PhysResMLPPredictorV12(**cfg, seed=int(seed))
        raise ValueError(f"未知经典基线: {name}")
    return _f


def _strip_sim_npz(sim_suite: dict[str, Any], prefix: str, npz_buf: dict[str, np.ndarray]) -> None:
    for v_name, v_dict in sim_suite["by_view"].items():
        pi = v_dict.pop("per_installation_primary", None)
        if not pi:
            continue
        dirs = sorted(pi.keys())
        npz_buf[f"{prefix}__{v_name}__dirs"] = np.asarray(dirs)
        npz_buf[f"{prefix}__{v_name}__vecs"] = np.stack([pi[d]["vec"] for d in dirs], axis=0).astype(np.float64)
        if pi[dirs[0]]["diag_3d"] is not None:
            npz_buf[f"{prefix}__{v_name}__diag3d"] = np.stack([pi[d]["diag_3d"] for d in dirs], axis=0).astype(np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description="V12 经典单机 SOTA (S1–S4) 调参与多种子评测")
    parser.add_argument("--baseline", type=str, required=True, choices=list(BASELINE_GRIDS_V12.keys()))
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--real-data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_V12_PATH)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=721)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--tune-per-model", type=int, default=3, help="Val 公平调参每机型抽样数（53×3=159）")
    parser.add_argument("--skip-tune", action="store_true", help="跳过调参直接复用 out_dir/tuned_config.json")
    parser.add_argument("--skip-sim", action="store_true")
    parser.add_argument("--skip-real", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tuned_path = args.out_dir / "tuned_config.json"

    def _prod_factory():
        return ProductionV12(args.dataset_dir, manifest_path=args.manifest, report_dir=args.report_dir)

    def _ro_factory():
        return ReadOnlyTestDatasetV12(args.dataset_dir, manifest_path=args.manifest, report_dir=args.report_dir)

    if args.skip_tune and tuned_path.exists():
        import json
        best_cfg = json.loads(tuned_path.read_text(encoding="utf-8"))["best_config"]
        print(f"[{args.baseline}] 复用已锁定超参: {best_cfg}", flush=True)
    else:
        prod_ds = _prod_factory()
        val_all = prod_ds.records("Validation")
        by_m = defaultdict(list)
        for r in val_all:
            by_m[r.model].append(r)
        val_tune = [r for m in sorted(by_m) for r in sorted(by_m[m], key=lambda x: x.directory)[: args.tune_per_model]]
        best_sc = float("inf")
        best_cfg = BASELINE_GRIDS_V12[args.baseline][0]
        tune_log = []
        for cfg in BASELINE_GRIDS_V12[args.baseline]:
            pf = _build_predictor_factory(args.baseline, cfg, seed=721)
            by_v = {
                v: evaluate_sim_split_cpu_v12(
                    pf, _prod_factory, val_tune, view=v, budgets=(512,), workers=args.workers, include_per_installation=False
                )
                for v in VALID_VIEWS_V12
            }
            sc = compute_validation_selection_score_v12(by_v, budget="512")
            tune_log.append({"config": cfg, "val_tune_score": sc})
            print(f"[TUNE {args.baseline}] cfg={cfg} -> val_{len(val_tune)}={sc:.4f}", flush=True)
            if sc < best_sc:
                best_sc = sc
                best_cfg = cfg
        write_json_atomic(tuned_path, {"baseline": args.baseline, "best_config": best_cfg, "best_val_tune_score": best_sc, "trials": tune_log})

    seed_dir = args.out_dir / f"seed_{args.seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    pf = _build_predictor_factory(args.baseline, best_cfg, seed=int(args.seed))
    npz_buf: dict[str, np.ndarray] = {}
    report: dict[str, Any] = {
        "baseline": args.baseline,
        "config": best_cfg,
        "seed": int(args.seed),
        "fold_seed": int(args.seed),
    }

    if not args.skip_sim:
        ro_ds = _ro_factory()
        for split_name in ("Test-ID", "Test-OOD"):
            recs = ro_ds.records(split_name)
            suite = evaluate_sim_dual_view_suite_v12(
                ds_factory=_ro_factory,
                records=recs,
                predictor_factory=pf,
                primary_budget=512,
                workers=args.workers,
                include_per_installation=True,
            )
            _strip_sim_npz(suite, f"sim__{split_name}", npz_buf)
            report[split_name] = suite
            m6 = suite["summary_b512"][POSE6D_VIEW_V12]
            m3 = suite["summary_b512"][POS3D_VIEW_V12]
            print(f"[{args.baseline} s={args.seed} {split_name}] 6D_pos={m6['pos_rmse_mm']:.3f} 3D_pos={m3['pos_rmse_mm']:.3f}", flush=True)

    if not args.skip_real:
        pred = pf()
        real_ds = load_all_real_robots_v12(args.real_data_root, include_alvin_80=True)
        exp1 = run_real_exp1_total_and_budgets_v12(
            pred, real_ds, budgets=(512,), n_folds=5, fold_seed=int(args.seed), export_persample_budget=512
        )
        ps1 = exp1.pop("persample_export", {})
        for seq_name, smap in ps1.items():
            for k, arr in smap.items():
                npz_buf[f"real_exp1__{seq_name}__{k}"] = np.asarray(arr, dtype=np.float64)
        exp2 = run_real_exp2_single_source_v12(pred, real_ds, budget=512, n_folds=5, fold_seed=int(args.seed))
        ps2 = exp2.pop("persample_exp2", {})
        for key_name, smap in ps2.items():
            for k, arr in smap.items():
                npz_buf[f"real_exp2__{key_name}__{k}"] = np.asarray(arr, dtype=np.float64)
        report["real_exp1"] = exp1
        report["real_exp2"] = exp2
        s8 = exp1["summary_8_robots_primary"]["512"]
        print(
            f"[{args.baseline} s={args.seed} REAL-8] 6D={s8['mean_6d_3seq']['pos_rmse_mm']:.3f} "
            f"3D={s8['mean_3d_8seq']['pos_rmse_mm']:.3f} macro8={s8['macro_8_robots']['pos_rmse_mm']:.3f}",
            flush=True,
        )

    report["total_elapsed_s"] = round(float(time.perf_counter() - started), 2)
    write_json_atomic(seed_dir / "eval_summary.json", report)
    if npz_buf:
        np.savez_compressed(seed_dir / "persample_errors.npz", **npz_buf)
    print(f"[DONE] {args.baseline} seed={args.seed} 评测完成: {seed_dir / 'eval_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
