#!/usr/bin/env python3
"""V10 全量正式测试集（Test-ID / Test-OOD / 9 台真机）双卡 GPU 并发黑盒评测执行器。

严格遵循 `V10/docs/01_实验设计与测评指标体系规划.md` 与冻结 `metrics_v10.py` 口径：
1. 虚拟测试（`--mode sim`）：
   - 通过 `ReadOnlyTestDatasetV10` 只读加载 `Test-ID (1,060)` 或 `Test-OOD (2,400)`；
   - 支持 `--view-budgets` 一次加载分片完成多视图多预算评测（如
     `full:8,16,32,64,128,256,512;missing_obs_q:512;missing_obs_q_rot:512`），
     大幅消除重复磁盘 I/O 与分片构造开销；
   - 通过 `spawn` 多进程池将工作进程轮询绑定至 `--devices`（如 `cuda:0,cuda:2` 或 `cpu`），
     重叠 CPU 解析物理引擎准备与双卡 GPU 神经网络推理；
   - 与 `eval_sim_v10.py` 完全一致地按机型等权宏平均汇总冻结 10 项核心指标，同时在
     `missing_obs_q_rot` 视图下同步记录精确 3D 边缘概率指标（`cov95_pos3d`, `marg3d_nll`）
     以及按四档机械臂（`by_tier`）与逐机型（`per_model`）汇总明细。
2. 真机测试（`--mode real`）：
   - 直接调用 `eval_real_v10.py` 的 `load_all_real_robots_v10`、`run_real_exp1_total_and_budgets_v10`
     与 `run_real_exp2_single_source_diff_v10`，在指定 GPU/CPU 设备上完成全部 9 台真机（12 序列）
     的实验一（5 折多预算总误差与校准）与实验二（受控单源物理差分 6 指标）。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from collections import defaultdict
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ger_v6.generator_v6 import write_json_atomic  # noqa: E402
from V10.src.dataset.loader import (  # noqa: E402
    FULL_VIEW_V10,
    MISSING_OBS_Q_ROT_VIEW_V10,
    ReadOnlyTestDatasetV10,
    RecordV6,
    build_request_v10,
    load_obs_q_grid_v10,
    normalize_view_v10,
    to_legacy_episode_view_v10,
)
from V10.src.eval.eval_real_v10 import (  # noqa: E402
    REAL_BUDGETS_V10,
    load_all_real_robots_v10,
    run_real_exp1_total_and_budgets_v10,
    run_real_exp2_single_source_diff_v10,
)
from V10.src.metrics.metrics_v10 import (  # noqa: E402
    CHI2_3D_95,
    _single_point_gaussian_stats,
    chart_exp,
    finalize_sim_metrics_v10,
    project_cov_to_pos_mm2_v10,
    score_sim_episode_v10,
)
from V10.src.models.registry import make_v10_predictor_from_ckpt  # noqa: E402

_WORKER_CTX: dict[str, Any] = {}


def _parse_view_budgets(spec: str) -> list[tuple[str, tuple[int, ...]]]:
    """解析形如 'full:8,16,32,64,128,256,512;missing_obs_q:512;missing_obs_q_rot:512' 的规格串。"""
    out: list[tuple[str, tuple[int, ...]]] = []
    for part in str(spec).split(";"):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"view-budgets 条目缺少冒号: {part!r}")
        vw_raw, bs_raw = part.split(":", 1)
        vw = normalize_view_v10(vw_raw.strip())
        bs = tuple(int(x.strip()) for x in bs_raw.split(",") if x.strip())
        if not bs:
            raise ValueError(f"view-budgets 视图 {vw!r} 预算为空")
        out.append((vw, bs))
    if not out:
        raise ValueError("view-budgets 不能为空")
    return out


def _init_sim_gpu_worker(
    ckpt_path: str,
    dataset_dir: str,
    manifest_path: str,
    report_dir: str,
    view_budgets: list[tuple[str, tuple[int, ...]]],
    devices: list[str],
    id_queue: Any,
) -> None:
    """初始化 spawn 子进程：轮询绑定目标 GPU/CPU 设备并加载只读测试集与黑盒预测器。"""
    wid = int(id_queue.get())
    dev = devices[wid % len(devices)]
    torch.set_num_threads(1)
    _WORKER_CTX["device"] = dev
    _WORKER_CTX["predictor"] = make_v10_predictor_from_ckpt(ckpt_path, device=dev)
    _WORKER_CTX["ds"] = ReadOnlyTestDatasetV10(
        Path(dataset_dir), manifest_path=Path(manifest_path), report_dir=Path(report_dir)
    )
    _WORKER_CTX["view_budgets"] = view_budgets


def _eval_one_test_record(rec: RecordV6) -> dict[str, Any]:
    """在单台测试安装实例上一次性评估全部指定 (view, budgets) 组合。"""
    ds: ReadOnlyTestDatasetV10 = _WORKER_CTX["ds"]
    predictor = _WORKER_CTX["predictor"]
    view_budgets: list[tuple[str, tuple[int, ...]]] = _WORKER_CTX["view_budgets"]

    grid = ds.grid(rec)
    truth = ds.test_labels(rec)
    need_obs_q = any(vw == FULL_VIEW_V10 for vw, _ in view_budgets)
    obs_q_grid = load_obs_q_grid_v10(ds.root, rec) if need_obs_q else None
    folds = ds.episodes(rec, grid, repeats=1)

    vecs_by_view: dict[str, np.ndarray] = {}
    prob3d_by_view: dict[str, np.ndarray] = {}

    for vw, budgets in view_budgets:
        legacy_view = to_legacy_episode_view_v10(vw)
        fold_vecs = []
        fold_p3 = []
        for ep in folds:
            b_vecs = []
            b_p3 = []
            # 预先提取查询点名义 TCP 与真实多重复 3D 位置（m），供 missing_obs_q_rot 计算精确 3D 边缘校准
            if vw == MISSING_OBS_Q_ROT_VIEW_V10:
                q_idx, l_idx = np.asarray(ep.query, dtype=int).T
                nom_cond = grid.nominal[q_idx, l_idx]  # (M_cond, 4, 4)
                act_q = grid.actual[q_idx, l_idx]      # (M_cond, K, 4, 4)
            else:
                nom_cond = None
                act_q = None

            for req in ep.public_requests(legacy_view, rec.directory, budgets=budgets):
                obs_q_sup = None
                if vw == FULL_VIEW_V10 and obs_q_grid is not None:
                    triples = ep.support[: req.support_budget]
                    obs_q_sup = obs_q_grid[triples[:, 0], triples[:, 1], triples[:, 2]].copy()
                req_v10 = build_request_v10(req, view=vw, obs_q_sup=obs_q_sup)
                pred = predictor(req_v10)
                vec = score_sim_episode_v10(
                    pred, ep.query, ep.configs, grid.nominal, grid.actual, truth
                )
                b_vecs.append(vec)
                if vw == MISSING_OBS_Q_ROT_VIEW_V10:
                    fitted_pose = chart_exp(pred.y_hat) @ nom_cond
                    pos_err_mm = 1000.0 * (act_q[..., :3, 3] - fitted_pose[:, None, :3, 3])
                    cov3_mm2 = project_cov_to_pos_mm2_v10(pred.cov6_cond, nom_cond[:, :3, 3])
                    cov3, nll3 = _single_point_gaussian_stats(pos_err_mm, cov3_mm2, CHI2_3D_95, jitter=1e-9)
                    b_p3.append(np.array([cov3, nll3], dtype=np.float64))
            fold_vecs.append(np.stack(b_vecs, axis=0))  # (B, 10)
            if vw == MISSING_OBS_Q_ROT_VIEW_V10:
                fold_p3.append(np.stack(b_p3, axis=0))  # (B, 2)
        vecs_by_view[vw] = np.mean(fold_vecs, axis=0)
        if vw == MISSING_OBS_Q_ROT_VIEW_V10:
            prob3d_by_view[vw] = np.mean(fold_p3, axis=0)

    return {
        "directory": rec.directory,
        "model": rec.model,
        "tier": rec.tier,
        "vecs_by_view": vecs_by_view,
        "prob3d_by_view": prob3d_by_view,
    }


def _aggregate_view_rows(
    rows: list[dict[str, Any]],
    view: str,
    budgets: tuple[int, ...],
) -> dict[str, Any]:
    """按机型等权宏平均汇总单一视图的全部预算 10 项指标、3D 边缘校准及分档明细。"""

    def _agg_subset(sub_rows: list[dict[str, Any]]) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]] | None]:
        by_m: dict[str, list[np.ndarray]] = defaultdict(list)
        by_m_p3: dict[str, list[np.ndarray]] = defaultdict(list)
        for r in sub_rows:
            by_m[r["model"]].append(r["vecs_by_view"][view])
            if view in r["prob3d_by_view"]:
                by_m_p3[r["model"]].append(r["prob3d_by_view"][view])
        model_means = np.stack([np.mean(vs, axis=0) for vs in by_m.values()], axis=0)  # (N_m, B, 10)
        macro_raw = model_means.mean(axis=0)
        metrics_out = {str(b): finalize_sim_metrics_v10(macro_raw[bi]) for bi, b in enumerate(budgets)}
        p3_out = None
        if by_m_p3:
            p3_means = np.stack([np.mean(vs, axis=0) for vs in by_m_p3.values()], axis=0)  # (N_m, B, 2)
            p3_macro = p3_means.mean(axis=0)
            p3_out = {
                str(b): {
                    "cov95_pos3d": float(p3_macro[bi, 0]),
                    "marg3d_nll": float(p3_macro[bi, 1]),
                }
                for bi, b in enumerate(budgets)
            }
        return metrics_out, p3_out

    overall_m, overall_p3 = _agg_subset(rows)

    by_tier_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_tier_rows[r["tier"]].append(r)
    by_tier = {}
    by_tier_p3 = {}
    for t, trows in sorted(by_tier_rows.items()):
        tm, tp3 = _agg_subset(trows)
        by_tier[t] = tm
        if tp3 is not None:
            by_tier_p3[t] = tp3

    by_model_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_model_rows[r["model"]].append(r)
    per_model = {}
    for m, mrows in sorted(by_model_rows.items()):
        m_raw = np.mean([x["vecs_by_view"][view][-1] for x in mrows], axis=0)
        entry = {
            "tier": mrows[0]["tier"],
            "n_installations": len(mrows),
            "budget": int(budgets[-1]),
            **finalize_sim_metrics_v10(m_raw),
        }
        if view in mrows[0]["prob3d_by_view"]:
            p3_raw = np.mean([x["prob3d_by_view"][view][-1] for x in mrows], axis=0)
            entry["cov95_pos3d"] = float(p3_raw[0])
            entry["marg3d_nll"] = float(p3_raw[1])
        per_model[m] = entry

    res = {
        "view": view,
        "budgets": [int(b) for b in budgets],
        "n_installations": len(rows),
        "n_models": len(per_model),
        "metrics": overall_m,
        "by_tier": by_tier,
        "per_model": per_model,
    }
    if overall_p3 is not None:
        res["diag_3d_prob_by_budget"] = overall_p3
        res["by_tier_3d_prob"] = by_tier_p3
    return res


def run_sim_mode(args: argparse.Namespace) -> dict[str, Any]:
    """执行虚拟测试集（Test-ID / Test-OOD）多进程 GPU/CPU 并发黑盒评测。"""
    view_budgets = _parse_view_budgets(args.view_budgets)
    devices = [d.strip() for d in str(args.devices).split(",") if d.strip()]
    if not devices:
        devices = ["cpu"]

    ds = ReadOnlyTestDatasetV10(args.dataset_dir, manifest_path=args.manifest, report_dir=args.report_dir)
    records = ds.records(args.split)
    n_tot = len(records)
    started = time.perf_counter()
    print(
        f"[V10-Test SIM] tag={args.tag} split={args.split} n={n_tot} devices={devices} "
        f"workers={args.workers} spec={args.view_budgets}",
        flush=True,
    )

    if args.workers <= 1:
        _WORKER_CTX["device"] = devices[0]
        _WORKER_CTX["predictor"] = make_v10_predictor_from_ckpt(str(args.ckpt), device=devices[0])
        _WORKER_CTX["ds"] = ds
        _WORKER_CTX["view_budgets"] = view_budgets
        rows = []
        for idx, rec in enumerate(records, 1):
            rows.append(_eval_one_test_record(rec))
            if idx % max(1, n_tot // 10) == 0 or idx == n_tot:
                dt = time.perf_counter() - started
                print(f"  [{args.tag} {args.split}] {idx}/{n_tot} ({dt:.1f}s, {dt/idx:.3f}s/inst)", flush=True)
    else:
        ctx = mp.get_context("spawn")
        id_q = ctx.Queue()
        for wid in range(args.workers):
            id_q.put(wid)
        rows = []
        chunk = max(1, min(8, n_tot // (args.workers * 8)))
        with ctx.Pool(
            processes=args.workers,
            initializer=_init_sim_gpu_worker,
            initargs=(
                str(args.ckpt),
                str(args.dataset_dir),
                str(args.manifest),
                str(args.report_dir),
                view_budgets,
                devices,
                id_q,
            ),
        ) as pool:
            step_log = max(1, n_tot // 10)
            for idx, r in enumerate(pool.imap_unordered(_eval_one_test_record, records, chunksize=chunk), 1):
                rows.append(r)
                if idx % step_log == 0 or idx == n_tot:
                    dt = time.perf_counter() - started
                    eta = (dt / idx) * (n_tot - idx)
                    print(
                        f"  [{args.tag} {args.split}] {idx:4d}/{n_tot} | elapsed={dt:6.1f}s "
                        f"({dt/idx:.3f}s/inst) | eta={eta:5.1f}s",
                        flush=True,
                    )

    elapsed = time.perf_counter() - started
    by_view = {vw: _aggregate_view_rows(rows, vw, bs) for vw, bs in view_budgets}
    payload = {
        "mode": "sim-test",
        "tag": args.tag,
        "checkpoint": str(args.ckpt),
        "split": args.split,
        "devices": devices,
        "workers": int(args.workers),
        "view_budgets": {vw: [int(b) for b in bs] for vw, bs in view_budgets},
        "n_installations": len(rows),
        "elapsed_s": float(elapsed),
        "by_view": by_view,
    }
    print(f"[DONE SIM] tag={args.tag} split={args.split} elapsed={elapsed:.1f}s", flush=True)
    for vw, info in by_view.items():
        b_last = str(info["budgets"][-1])
        m = info["metrics"][b_last]
        extra = ""
        if "diag_3d_prob_by_budget" in info:
            p3 = info["diag_3d_prob_by_budget"][b_last]
            extra = f" | cov3={p3['cov95_pos3d']:.4f} nll3={p3['marg3d_nll']:.3f}"
        print(
            f"  {vw:18s} b={b_last:3s}: pos={m['pos_rmse_mm']:.4f}mm rot={m['rot_rmse_deg']:.4f}d "
            f"G/E/R={m['G_pos_rmse_mm']:.4f}/{m['E_pos_rmse_mm']:.4f}/{m['R_pos_rmse_mm']:.4f} "
            f"cov={m['cov95_pose6d']:.4f} nll={m['marg6d_nll']:.3f}{extra}",
            flush=True,
        )
    return payload


def run_real_mode(args: argparse.Namespace) -> dict[str, Any]:
    """执行全部 9 台真机（12 序列）实验一（总误差+多预算）与实验二（受控单源物理差分 6 指标）。"""
    dev = str(args.devices).split(",")[0].strip() or "cpu"
    torch.set_num_threads(max(1, int(args.workers)))
    started = time.perf_counter()
    print(f"[V10-Test REAL] tag={args.tag} device={dev} ckpt={args.ckpt}", flush=True)

    predictor = make_v10_predictor_from_ckpt(str(args.ckpt), device=dev)
    datasets = load_all_real_robots_v10(args.real_data_root)
    print(f"  已加载 {len(datasets)} 个真机测试序列，开始执行实验一（7 档预算 × 5 折）...", flush=True)
    t1 = time.perf_counter()
    exp1 = run_real_exp1_total_and_budgets_v10(predictor, datasets, budgets=REAL_BUDGETS_V10)
    dt1 = time.perf_counter() - t1
    print(
        f"  [Exp1 DONE] ({dt1:.1f}s) b=512/b_max macro_9_robots={exp1['summary_by_budget']['512']['macro_9_robots']} "
        f"| 6D={exp1['summary_by_budget']['512']['mean_6d_sequences']} "
        f"| 3D={exp1['summary_by_budget']['512']['mean_3d_sequences']}",
        flush=True,
    )

    print(f"  开始执行实验二（受控单源物理差分 6 指标, diff_budget={args.diff_budget}）...", flush=True)
    t2 = time.perf_counter()
    exp2 = run_real_exp2_single_source_diff_v10(predictor, datasets, budget=int(args.diff_budget))
    dt2 = time.perf_counter() - t2
    print(
        f"  [Exp2 DONE] ({dt2:.1f}s) summary_6_metrics={json.dumps(exp2['summary_6_metrics'], ensure_ascii=False)}",
        flush=True,
    )

    elapsed = time.perf_counter() - started
    return {
        "mode": "real-test",
        "tag": args.tag,
        "checkpoint": str(args.ckpt),
        "device": dev,
        "real_data_root": str(args.real_data_root),
        "diff_budget": int(args.diff_budget),
        "elapsed_s": float(elapsed),
        "exp1_elapsed_s": float(dt1),
        "exp2_elapsed_s": float(dt2),
        "exp1_total_and_budgets": exp1,
        "exp2_single_source_diff": exp2,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="V10 全量正式测试集双卡 GPU 并发评测工具")
    parser.add_argument("--mode", choices=("sim", "real"), required=True, help="评测模式：sim 或 real")
    parser.add_argument("--tag", required=True, help="参测模型标识名称（如 ec_v4_het_s2）")
    parser.add_argument("--ckpt", type=Path, required=True, help="模型检查点 .pt 路径")
    parser.add_argument("--output-json", type=Path, required=True, help="结果 JSON 原子输出路径")
    parser.add_argument("--devices", default="cuda:0,cuda:2", help="逗号分隔推理设备列表（如 cuda:0,cuda:2 或 cpu）")
    parser.add_argument("--workers", type=int, default=16, help="sim 模式多进程并发数，或 real 模式 CPU 线程数")
    parser.add_argument("--dataset-dir", type=Path, default=None, help="GER-v10 数据集根目录（sim 模式必填）")
    parser.add_argument("--report-dir", type=Path, default=None, help="GER-v10 审计目录（sim 模式必填）")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "configs" / "split_manifest_v6.json", help="冻结划分清单")
    parser.add_argument("--split", choices=("Test-ID", "Test-OOD"), default="Test-ID", help="虚拟测试划分")
    parser.add_argument(
        "--view-budgets",
        default="full:8,16,32,64,128,256,512;missing_obs_q:512;missing_obs_q_rot:512",
        help="视图与预算组合规格串",
    )
    parser.add_argument("--real-data-root", type=Path, default=None, help="真机数据根目录（real 模式必填）")
    parser.add_argument("--diff-budget", type=int, default=256, help="真机实验二受控差分支持集预算")
    parser.add_argument("--skip-existing", action="store_true", help="若目标 output-json 已存在则跳过断点续跑")
    args = parser.parse_args()

    if args.skip_existing and args.output_json.exists():
        print(f"[SKIP EXISTING] {args.output_json} 已存在，直接跳过。", flush=True)
        return

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "sim":
        if args.dataset_dir is None or args.report_dir is None:
            raise ValueError("sim 模式必须同时指定 --dataset-dir 与 --report-dir")
        payload = run_sim_mode(args)
    else:
        if args.real_data_root is None:
            raise ValueError("real 模式必须指定 --real-data-root")
        payload = run_real_mode(args)

    write_json_atomic(args.output_json, payload)
    print(f"[SAVED] {args.output_json} ({args.output_json.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
