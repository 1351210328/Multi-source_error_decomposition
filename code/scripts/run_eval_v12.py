#!/usr/bin/env python3
"""V12 纯 FP64 全量盲测评估脚本（Test-ID + Test-OOD 三维分层/门控审计 + 8/9 真机 Exp1 & Exp2）。"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.core.assets import DEFAULT_MANIFEST_V12_PATH  # noqa: E402
from src.core.types import POSE6D_VIEW_V12, POS3D_VIEW_V12, write_json_atomic  # noqa: E402
from src.dataset.loader import ReadOnlyTestDatasetV12  # noqa: E402
from src.eval.eval_real_v12 import (  # noqa: E402
    load_all_real_robots_v12,
    run_real_exp1_total_and_budgets_v12,
    run_real_exp2_single_source_v12,
)
from src.eval.eval_sim_v12 import evaluate_sim_dual_view_suite_v12  # noqa: E402
from src.models.quotient_batched_v12 import QuotientPredictorV12  # noqa: E402
from src.models.registry import load_v12_checkpoint  # noqa: E402


def _make_ro_ds_factory(ds_dir: Path, manifest: Path, report_dir: Path):
    def _factory():
        return ReadOnlyTestDatasetV12(ds_dir, manifest_path=manifest, report_dir=report_dir)
    return _factory


def _strip_per_inst_to_npz(sim_suite: dict[str, Any], prefix: str, npz_buf: dict[str, np.ndarray]) -> None:
    """将虚拟集逐安装原始误差提取到 npz 缓冲区，保持 eval_summary.json 轻量干净以便三端同步。"""
    for v_name, v_dict in sim_suite["by_view"].items():
        pi = v_dict.pop("per_installation_primary", None)
        if not pi:
            continue
        dirs = sorted(pi.keys())
        vecs = np.stack([pi[d]["vec"] for d in dirs], axis=0).astype(np.float64)
        npz_buf[f"{prefix}__{v_name}__dirs"] = np.asarray(dirs)
        npz_buf[f"{prefix}__{v_name}__vecs"] = vecs
        if pi[dirs[0]]["diag_3d"] is not None:
            d3 = np.stack([pi[d]["diag_3d"] for d in dirs], axis=0).astype(np.float64)
            npz_buf[f"{prefix}__{v_name}__diag3d"] = d3


def main() -> None:
    parser = argparse.ArgumentParser(description="V12 纯 FP64 全量虚拟+真机盲测评估")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--real-data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_V12_PATH)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--fold-seed", type=int, default=721)
    parser.add_argument("--real-budgets", type=int, nargs="+", default=[512])
    parser.add_argument("--skip-sim", action="store_true")
    parser.add_argument("--skip-real", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    model, ckpt_meta = load_v12_checkpoint(args.ckpt, device=device, force_fp64=True)

    npz_buf: dict[str, np.ndarray] = {}
    report: dict[str, Any] = {
        "ckpt": str(args.ckpt),
        "route": model.route_name,
        "ckpt_meta": ckpt_meta,
        "eval_precision": "fp64",
        "fold_seed": int(args.fold_seed),
    }

    if not args.skip_sim:
        ds_factory = _make_ro_ds_factory(args.dataset_dir, args.manifest, args.report_dir)
        ro_ds = ds_factory()
        for split_name in ("Test-ID", "Test-OOD"):
            t0 = time.perf_counter()
            recs = ro_ds.records(split_name)
            suite = evaluate_sim_dual_view_suite_v12(
                ds_factory=ds_factory,
                records=recs,
                model=model,
                device=device,
                primary_budget=512,
                batch_size=args.batch_size,
                workers=args.workers,
                include_per_installation=True,
            )
            _strip_per_inst_to_npz(suite, f"sim__{split_name}", npz_buf)
            report[split_name] = suite
            m6 = suite["summary_b512"][POSE6D_VIEW_V12]
            m3 = suite["summary_b512"][POS3D_VIEW_V12]
            print(
                f"[EVAL-SIM {split_name} ({time.perf_counter() - t0:.1f}s)] "
                f"6D(pos={m6['pos_rmse_mm']:.3f} rot={m6['rot_rmse_deg']:.4f} G/E/R={m6['G_pos_rmse_mm']:.3f}/{m6['E_pos_rmse_mm']:.3f}/{m6['R_pos_rmse_mm']:.3f} cov={m6['cov95_pose6d']:.3f} nll={m6['marg6d_nll']:.2f}) | "
                f"3D(pos={m3['pos_rmse_mm']:.3f} G/E/R={m3['G_pos_rmse_mm']:.3f}/{m3['E_pos_rmse_mm']:.3f}/{m3['R_pos_rmse_mm']:.3f} cov3={m3.get('cov95_pos3d', 0):.3f} nll3={m3.get('marg3d_nll', 0):.2f})",
                flush=True,
            )

    if not args.skip_real:
        t0 = time.perf_counter()
        predictor = QuotientPredictorV12(model, device=device, force_fp64=True)
        real_ds = load_all_real_robots_v12(args.real_data_root, include_alvin_80=True)
        exp1 = run_real_exp1_total_and_budgets_v12(
            predictor,
            real_ds,
            budgets=tuple(int(b) for b in args.real_budgets),
            n_folds=5,
            fold_seed=int(args.fold_seed),
            export_persample_budget=512,
        )
        ps1 = exp1.pop("persample_export", {})
        for seq_name, smap in ps1.items():
            for k, arr in smap.items():
                npz_buf[f"real_exp1__{seq_name}__{k}"] = np.asarray(arr, dtype=np.float64)

        exp2 = run_real_exp2_single_source_v12(
            predictor,
            real_ds,
            budget=512,
            n_folds=5,
            fold_seed=int(args.fold_seed),
        )
        ps2 = exp2.pop("persample_exp2", {})
        for key_name, smap in ps2.items():
            for k, arr in smap.items():
                npz_buf[f"real_exp2__{key_name}__{k}"] = np.asarray(arr, dtype=np.float64)

        report["real_exp1"] = exp1
        report["real_exp2"] = exp2
        s8_1 = exp1["summary_8_robots_primary"]["512"]
        s8_2 = exp2["summary_8_robots_primary"]
        print(
            f"[EVAL-REAL 8-Robots ({time.perf_counter() - t0:.1f}s)] "
            f"6D(pos={s8_1['mean_6d_3seq']['pos_rmse_mm']:.3f} rot={s8_1['mean_6d_3seq']['rot_rmse_deg']:.4f} cov={s8_1['mean_6d_3seq']['cov95_pose6d']:.3f} nll={s8_1['mean_6d_3seq']['marg6d_nll']:.2f}) | "
            f"3D-8seq(pos={s8_1['mean_3d_8seq']['pos_rmse_mm']:.3f} cov3={s8_1['mean_3d_8seq']['cov95_pos3d']:.3f} nll3={s8_1['mean_3d_8seq']['marg3d_nll']:.2f}) | "
            f"macro8={s8_1['macro_8_robots']['pos_rmse_mm']:.3f} | "
            f"dG={s8_2['delta_G_pos_rmse_mm_macro8']:.3f} dEnat={s8_2['delta_E_pos_rmse_mm_natural']:.3f} natR_r2={s8_2['nat_R_obj_orth_r2']:.3f}",
            flush=True,
        )

    report["total_eval_elapsed_s"] = round(float(time.perf_counter() - started), 2)
    write_json_atomic(args.out_dir / "eval_summary.json", report)
    if npz_buf:
        np.savez_compressed(args.out_dir / "persample_errors.npz", **npz_buf)
    print(f"[DONE] 评测汇总已写入: {args.out_dir / 'eval_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
