#!/usr/bin/env python3
"""V10 全球顶刊 SOTA 全流程评测、推理延迟测速与 95% 置信度统计显著性分析总控脚本。

支持四大核心子模式：
1. `--mode eval-sim`：
   - 在只读封存 `Test-ID (1,060)` 或 `Test-OOD (2,400)` 上对冠军 `EC-NREML v4-Het` 或任意外部 SOTA（S1–S8）
     执行全 7 档预算 + 三档输入完整性视图评测；
   - 完整落盘宏观指标以及**逐安装原始 10 维与 3D 概率向量**（`per_installation_records`），
     支撑后续零误差对齐的 `N=1,060 / N=2,400` 逐安装级与 `N=53 / N=12` 逐机型级 95% 置信度配对显著性检验。
2. `--mode eval-real`：
   - 在全部 9 台真机（12 序列）上执行实验一（7 档预算 × 5 折，含逐折 `N=60` 明细供 95% CI 检验）
     与实验二（受控单源物理差分 6 指标 + 正式封装的来源 R 操作 A 纯真机天然验证）。
3. `--mode bench-latency`：
   - 统一测算冠军与全部 8 个 SOTA 模型在 `b=512` 下的单次黑盒推断延迟（CPU 单核 & GPU，均值 ± 标准差 ms）。
4. `--mode analyze-significance`：
   - 汇总冠军 + 8 个顶刊 SOTA 在 `Test-ID`、`Test-OOD`、`9 台真机（实验一 + 实验二含操作 A）` 与 `延迟` 上的全量结果，
     调用 `significance_v10.py` 执行配对 Bootstrap 95% CI（B=10,000）、双侧配对 t 检验、Wilcoxon 符号秩检验、
     全局 Holm–Bonferroni 校正、Cohen's d_z 与胜率 Wilson 95% CI，并输出可直接入库 GitHub 的轻量总清单 JSON。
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
from V10.src.baselines import (  # noqa: E402
    ALL_SOTA_NAMES,
    CLASSICAL_SOTA_NAMES,
    META_SOTA_NAMES,
    SOTA_METADATA_V10,
    make_sota_baseline_predictor,
)
from V10.src.dataset.loader import (  # noqa: E402
    FULL_VIEW_V10,
    MISSING_OBS_Q_ROT_VIEW_V10,
    MISSING_OBS_Q_VIEW_V10,
    ReadOnlyTestDatasetV10,
    RecordV6,
    build_request_v10,
    load_obs_q_grid_v10,
    normalize_view_v10,
    to_legacy_episode_view_v10,
)
from V10.src.eval.eval_real_v10 import (  # noqa: E402
    REAL_BUDGETS_V10,
    SEQUENCE_TO_PHYSICAL_ROBOT_V10,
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
from V10.src.metrics.significance_v10 import summarize_pairwise_vs_champion  # noqa: E402
from V10.src.models.registry import make_v10_predictor_from_ckpt  # noqa: E402

_BENCH_WORKER_CTX: dict[str, Any] = {}


def _parse_view_budgets(spec: str) -> list[tuple[str, tuple[int, ...]]]:
    out: list[tuple[str, tuple[int, ...]]] = []
    for part in str(spec).split(";"):
        part = part.strip()
        if not part:
            continue
        vw_raw, bs_raw = part.split(":", 1)
        vw = normalize_view_v10(vw_raw.strip())
        bs = tuple(int(x.strip()) for x in bs_raw.split(",") if x.strip())
        out.append((vw, bs))
    return out


def _resolve_classical_kwargs(name: str, classical_configs_json: Path | None) -> dict[str, Any]:
    if classical_configs_json is not None and Path(classical_configs_json).exists():
        data = json.loads(Path(classical_configs_json).read_text(encoding="utf-8"))
        win = (data.get("winning_kwargs") or {}).get(name)
        if isinstance(win, dict):
            return dict(win)
    return dict(SOTA_METADATA_V10[name]["default_kwargs"])


def _build_predictor_unified(
    model_kind: str,
    model_name: str,
    *,
    ckpt_path: str | None,
    device: str,
    kwargs: dict[str, Any] | None,
):
    if model_kind == "v10_ckpt":
        assert ckpt_path is not None
        return make_v10_predictor_from_ckpt(ckpt_path, device=device)
    if model_kind == "sota":
        return make_sota_baseline_predictor(
            model_name,
            ckpt_path=ckpt_path if model_name in META_SOTA_NAMES else None,
            device=device if model_name in META_SOTA_NAMES else "cpu",
            kwargs=kwargs,
        )
    raise ValueError(f"未知 model_kind: {model_kind!r}")


def _init_sim_bench_worker(
    model_kind: str,
    model_name: str,
    ckpt_path: str | None,
    kwargs: dict[str, Any] | None,
    dataset_dir: str,
    manifest_path: str,
    report_dir: str,
    view_budgets: list[tuple[str, tuple[int, ...]]],
    devices: list[str],
    id_queue: Any,
) -> None:
    wid = int(id_queue.get())
    dev = devices[wid % len(devices)]
    torch.set_num_threads(1)
    _BENCH_WORKER_CTX["device"] = dev
    _BENCH_WORKER_CTX["predictor"] = _build_predictor_unified(
        model_kind, model_name, ckpt_path=ckpt_path, device=dev, kwargs=kwargs
    )
    _BENCH_WORKER_CTX["ds"] = ReadOnlyTestDatasetV10(
        Path(dataset_dir), manifest_path=Path(manifest_path), report_dir=Path(report_dir)
    )
    _BENCH_WORKER_CTX["view_budgets"] = view_budgets


def _eval_one_sim_bench_record(rec: RecordV6) -> dict[str, Any]:
    ds: ReadOnlyTestDatasetV10 = _BENCH_WORKER_CTX["ds"]
    predictor = _BENCH_WORKER_CTX["predictor"]
    view_budgets: list[tuple[str, tuple[int, ...]]] = _BENCH_WORKER_CTX["view_budgets"]

    grid = ds.grid(rec)
    truth = ds.test_labels(rec)
    need_obs_q = any(vw == FULL_VIEW_V10 for vw, _ in view_budgets)
    obs_q_grid = load_obs_q_grid_v10(ds.root, rec) if need_obs_q else None
    folds = ds.episodes(rec, grid, repeats=1)

    vecs_by_view: dict[str, np.ndarray] = {}
    prob3d_by_view: dict[str, np.ndarray] = {}
    for vw, budgets in view_budgets:
        legacy_view = to_legacy_episode_view_v10(vw)
        fold_vecs, fold_p3 = [], []
        for ep in folds:
            b_vecs, b_p3 = [], []
            if vw == MISSING_OBS_Q_ROT_VIEW_V10:
                q_idx, l_idx = np.asarray(ep.query, dtype=int).T
                nom_cond = grid.nominal[q_idx, l_idx]
                act_q = grid.actual[q_idx, l_idx]
            else:
                nom_cond, act_q = None, None
            for req in ep.public_requests(legacy_view, rec.directory, budgets=budgets):
                obs_q_sup = None
                if vw == FULL_VIEW_V10 and obs_q_grid is not None:
                    triples = ep.support[: req.support_budget]
                    obs_q_sup = obs_q_grid[triples[:, 0], triples[:, 1], triples[:, 2]].copy()
                req_v10 = build_request_v10(req, view=vw, obs_q_sup=obs_q_sup)
                pred = predictor(req_v10)
                vec = score_sim_episode_v10(pred, ep.query, ep.configs, grid.nominal, grid.actual, truth)
                b_vecs.append(vec)
                if vw == MISSING_OBS_Q_ROT_VIEW_V10:
                    fitted_pose = chart_exp(pred.y_hat) @ nom_cond
                    pos_err_mm = 1000.0 * (act_q[..., :3, 3] - fitted_pose[:, None, :3, 3])
                    cov3_mm2 = project_cov_to_pos_mm2_v10(pred.cov6_cond, nom_cond[:, :3, 3])
                    cov3, nll3 = _single_point_gaussian_stats(pos_err_mm, cov3_mm2, CHI2_3D_95, jitter=1e-9)
                    b_p3.append(np.array([cov3, nll3], dtype=np.float64))
            fold_vecs.append(np.stack(b_vecs, axis=0))
            if vw == MISSING_OBS_Q_ROT_VIEW_V10:
                fold_p3.append(np.stack(b_p3, axis=0))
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


def _aggregate_sim_bench_rows(rows: list[dict[str, Any]], view: str, budgets: tuple[int, ...]) -> dict[str, Any]:
    def _agg_subset(sub_rows: list[dict[str, Any]]):
        by_m: dict[str, list[np.ndarray]] = defaultdict(list)
        by_m_p3: dict[str, list[np.ndarray]] = defaultdict(list)
        for r in sub_rows:
            by_m[r["model"]].append(r["vecs_by_view"][view])
            if view in r["prob3d_by_view"]:
                by_m_p3[r["model"]].append(r["prob3d_by_view"][view])
        model_means = np.stack([np.mean(vs, axis=0) for vs in by_m.values()], axis=0)
        macro_raw = model_means.mean(axis=0)
        metrics_out = {str(b): finalize_sim_metrics_v10(macro_raw[bi]) for bi, b in enumerate(budgets)}
        p3_out = None
        if by_m_p3:
            p3_means = np.stack([np.mean(vs, axis=0) for vs in by_m_p3.values()], axis=0)
            p3_macro = p3_means.mean(axis=0)
            p3_out = {
                str(b): {"cov95_pos3d": float(p3_macro[bi, 0]), "marg3d_nll": float(p3_macro[bi, 1])}
                for bi, b in enumerate(budgets)
            }
        return metrics_out, p3_out

    overall_m, overall_p3 = _agg_subset(rows)
    by_tier_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_model_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_tier_rows[r["tier"]].append(r)
        by_model_rows[r["model"]].append(r)
    by_tier, by_tier_p3 = {}, {}
    for t, trows in sorted(by_tier_rows.items()):
        tm, tp3 = _agg_subset(trows)
        by_tier[t] = tm
        if tp3 is not None:
            by_tier_p3[t] = tp3
    per_model = {}
    for m, mrows in sorted(by_model_rows.items()):
        m_raw = np.mean([x["vecs_by_view"][view][-1] for x in mrows], axis=0)
        entry = {"tier": mrows[0]["tier"], "n_installations": len(mrows), "budget": int(budgets[-1]), **finalize_sim_metrics_v10(m_raw)}
        if view in mrows[0]["prob3d_by_view"]:
            p3_raw = np.mean([x["prob3d_by_view"][view][-1] for x in mrows], axis=0)
            entry["cov95_pos3d"] = float(p3_raw[0])
            entry["marg3d_nll"] = float(p3_raw[1])
        per_model[m] = entry

    res: dict[str, Any] = {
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


def run_eval_sim(args: argparse.Namespace) -> dict[str, Any]:
    view_budgets = _parse_view_budgets(args.view_budgets)
    devices = [d.strip() for d in str(args.devices).split(",") if d.strip()] or ["cpu"]
    kwargs = _resolve_classical_kwargs(args.model_name, args.classical_configs_json) if (
        args.model_kind == "sota" and args.model_name in CLASSICAL_SOTA_NAMES
    ) else None
    if args.model_kind == "sota" and args.model_name in CLASSICAL_SOTA_NAMES:
        devices = ["cpu"]

    ds = ReadOnlyTestDatasetV10(args.dataset_dir, manifest_path=args.manifest, report_dir=args.report_dir)
    records = ds.records(args.split)
    n_tot = len(records)
    t0 = time.perf_counter()
    print(
        f"[SOTA-Bench SIM] tag={args.tag} kind={args.model_kind} name={args.model_name} "
        f"split={args.split} n={n_tot} devices={devices} workers={args.workers} kwargs={kwargs}",
        flush=True,
    )

    if args.workers <= 1:
        _BENCH_WORKER_CTX["device"] = devices[0]
        _BENCH_WORKER_CTX["predictor"] = _build_predictor_unified(
            args.model_kind, args.model_name, ckpt_path=str(args.ckpt) if args.ckpt else None, device=devices[0], kwargs=kwargs
        )
        _BENCH_WORKER_CTX["ds"] = ds
        _BENCH_WORKER_CTX["view_budgets"] = view_budgets
        rows = [_eval_one_sim_bench_record(r) for r in records]
    else:
        ctx = mp.get_context("spawn")
        id_q = ctx.Queue()
        for wid in range(args.workers):
            id_q.put(wid)
        rows = []
        chunk = max(1, min(8, n_tot // max(1, args.workers * 6)))
        with ctx.Pool(
            processes=args.workers,
            initializer=_init_sim_bench_worker,
            initargs=(
                args.model_kind, args.model_name, str(args.ckpt) if args.ckpt else None, kwargs,
                str(args.dataset_dir), str(args.manifest), str(args.report_dir), view_budgets, devices, id_q,
            ),
        ) as pool:
            step_log = max(1, n_tot // 10)
            for idx, r in enumerate(pool.imap_unordered(_eval_one_sim_bench_record, records, chunksize=chunk), 1):
                rows.append(r)
                if idx % step_log == 0 or idx == n_tot:
                    dt = time.perf_counter() - t0
                    eta = (dt / idx) * (n_tot - idx)
                    print(
                        f"  [{args.tag} {args.split}] {idx:4d}/{n_tot} | elapsed={dt:6.1f}s "
                        f"({dt/idx:.3f}s/inst) | eta={eta:5.1f}s",
                        flush=True,
                    )

    rows.sort(key=lambda x: x["directory"])
    elapsed = time.perf_counter() - t0
    by_view = {vw: _aggregate_sim_bench_rows(rows, vw, bs) for vw, bs in view_budgets}
    # 导出逐安装紧凑向量供严格配对 95% CI 显著性检验（按 directory 排序绝对对齐）
    per_inst = [
        {
            "directory": r["directory"],
            "model": r["model"],
            "tier": r["tier"],
            "vecs_by_view": {vw: np.round(arr, 8).tolist() for vw, arr in r["vecs_by_view"].items()},
            "prob3d_by_view": {vw: np.round(arr, 8).tolist() for vw, arr in r["prob3d_by_view"].items()},
        }
        for r in rows
    ]
    payload = {
        "mode": "sota-sim-bench",
        "tag": args.tag,
        "model_kind": args.model_kind,
        "model_name": args.model_name,
        "checkpoint": str(args.ckpt) if args.ckpt else None,
        "kwargs": kwargs,
        "split": args.split,
        "devices": devices,
        "workers": int(args.workers),
        "view_budgets": {vw: [int(b) for b in bs] for vw, bs in view_budgets},
        "n_installations": len(rows),
        "elapsed_s": float(elapsed),
        "by_view": by_view,
        "per_installation_records": per_inst,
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


def run_eval_real(args: argparse.Namespace) -> dict[str, Any]:
    dev = str(args.devices).split(",")[0].strip() or "cpu"
    kwargs = _resolve_classical_kwargs(args.model_name, args.classical_configs_json) if (
        args.model_kind == "sota" and args.model_name in CLASSICAL_SOTA_NAMES
    ) else None
    if args.model_kind == "sota" and args.model_name in CLASSICAL_SOTA_NAMES:
        dev = "cpu"
    torch.set_num_threads(max(1, int(args.workers)))
    t0 = time.perf_counter()
    print(f"[SOTA-Bench REAL] tag={args.tag} kind={args.model_kind} name={args.model_name} device={dev} kwargs={kwargs}", flush=True)

    predictor = _build_predictor_unified(
        args.model_kind, args.model_name, ckpt_path=str(args.ckpt) if args.ckpt else None, device=dev, kwargs=kwargs
    )
    datasets = load_all_real_robots_v10(args.real_data_root)
    t1 = time.perf_counter()
    exp1 = run_real_exp1_total_and_budgets_v10(
        predictor, datasets, budgets=REAL_BUDGETS_V10, return_fold_details=True
    )
    dt1 = time.perf_counter() - t1
    print(
        f"  [Exp1 DONE] ({dt1:.1f}s) macro_9={exp1['summary_by_budget']['512']['macro_9_robots']} "
        f"| 6D={exp1['summary_by_budget']['512']['mean_6d_sequences']} "
        f"| 3D={exp1['summary_by_budget']['512']['mean_3d_sequences']}",
        flush=True,
    )

    t2 = time.perf_counter()
    exp2 = run_real_exp2_single_source_diff_v10(
        predictor, datasets, budget=int(args.diff_budget), include_natural_r=True, natural_r_budget=512
    )
    dt2 = time.perf_counter() - t2
    print(
        f"  [Exp2 DONE] ({dt2:.1f}s) summary_6={json.dumps(exp2['summary_6_metrics'], ensure_ascii=False)} "
        f"| natural_R={json.dumps(exp2.get('summary_natural_R'), ensure_ascii=False)}",
        flush=True,
    )
    return {
        "mode": "sota-real-bench",
        "tag": args.tag,
        "model_kind": args.model_kind,
        "model_name": args.model_name,
        "checkpoint": str(args.ckpt) if args.ckpt else None,
        "kwargs": kwargs,
        "device": dev,
        "real_data_root": str(args.real_data_root),
        "diff_budget": int(args.diff_budget),
        "elapsed_s": float(time.perf_counter() - t0),
        "exp1_elapsed_s": float(dt1),
        "exp2_elapsed_s": float(dt2),
        "exp1_total_and_budgets": exp1,
        "exp2_single_source_diff": exp2,
    }


def run_bench_latency(args: argparse.Namespace) -> dict[str, Any]:
    """统一测量冠军模型与全部 8 个顶刊 SOTA 在 b=512 下的单次黑盒推理耗时（ms）。"""
    ds = ReadOnlyTestDatasetV10(args.dataset_dir, manifest_path=args.manifest, report_dir=args.report_dir)
    rec = ds.records("Test-ID")[0]
    grid = ds.grid(rec)
    obs_q_grid = load_obs_q_grid_v10(ds.root, rec)
    ep = ds.episodes(rec, grid, repeats=1)[0]

    req_full_raw = list(ep.public_requests(to_legacy_episode_view_v10(FULL_VIEW_V10), rec.directory, budgets=(512,)))[0]
    triples = ep.support[:512]
    req_full = build_request_v10(req_full_raw, view=FULL_VIEW_V10, obs_q_sup=obs_q_grid[triples[:, 0], triples[:, 1], triples[:, 2]].copy())
    req_3d_raw = list(ep.public_requests(to_legacy_episode_view_v10(MISSING_OBS_Q_ROT_VIEW_V10), rec.directory, budgets=(512,)))[0]
    req_3d = build_request_v10(req_3d_raw, view=MISSING_OBS_Q_ROT_VIEW_V10, obs_q_sup=None)

    gpu_dev = str(args.devices).split(",")[0].strip()
    has_gpu = gpu_dev.startswith("cuda") and torch.cuda.is_available()
    bench_dir = Path(args.bench_dir)
    meta_dir = bench_dir / "meta"

    entries: list[tuple[str, str, str, Path | None]] = [
        ("champion_ec_v4_het", "v10_ckpt", "ec_v4_het_s2", args.champion_ckpt),
    ]
    for name in CLASSICAL_SOTA_NAMES:
        entries.append((name, "sota", name, None))
    for name in META_SOTA_NAMES:
        entries.append((name, "sota", name, meta_dir / name / "best_val.pt"))

    n_warm = 3
    n_rep = int(args.n_repeats)
    out_rows: dict[str, Any] = {}
    torch.set_num_threads(1)

    for tag, kind, name, ckpt in entries:
        kwargs = _resolve_classical_kwargs(name, args.classical_configs_json) if (kind == "sota" and name in CLASSICAL_SOTA_NAMES) else None
        row: dict[str, Any] = {"tag": tag, "model_name": name}
        for dev_label, dev_str in [("cpu_1thread", "cpu")] + ([("gpu", gpu_dev)] if (has_gpu and name not in CLASSICAL_SOTA_NAMES) else []):
            pred_fn = _build_predictor_unified(kind, name, ckpt_path=str(ckpt) if ckpt else None, device=dev_str, kwargs=kwargs)
            sub: dict[str, Any] = {}
            for vw_lbl, req_obj in [("full_b512", req_full), ("3d_b512", req_3d)]:
                for _ in range(n_warm):
                    _ = pred_fn(req_obj)
                if dev_str.startswith("cuda"):
                    torch.cuda.synchronize(dev_str)
                times_ms = []
                for _ in range(n_rep):
                    t_s = time.perf_counter()
                    _ = pred_fn(req_obj)
                    if dev_str.startswith("cuda"):
                        torch.cuda.synchronize(dev_str)
                    times_ms.append((time.perf_counter() - t_s) * 1000.0)
                sub[vw_lbl] = {
                    "mean_ms": float(np.mean(times_ms)),
                    "std_ms": float(np.std(times_ms)),
                    "median_ms": float(np.median(times_ms)),
                }
            row[dev_label] = sub
        out_rows[tag] = row
        print(f"  [Latency] {tag:20s}: {json.dumps({k: v for k, v in row.items() if k in ('cpu_1thread', 'gpu')}, ensure_ascii=False)}", flush=True)

    return {
        "mode": "sota-latency-bench",
        "budget": 512,
        "n_repeats": n_rep,
        "gpu_device": gpu_dev if has_gpu else None,
        "results": out_rows,
    }


def _extract_sim_paired_vectors(
    sim_data: dict[str, Any],
    view: str,
    budget: int,
) -> tuple[list[str], dict[str, np.ndarray], list[str], dict[str, np.ndarray]]:
    """从单份 eval-sim JSON 中提取完全对齐的逐安装级与逐机型级 10 项+3D 概率标量数组。"""
    budgets = sim_data["view_budgets"][view]
    b_idx = budgets.index(int(budget))
    recs = sorted(sim_data["per_installation_records"], key=lambda x: x["directory"])

    inst_dirs = [r["directory"] for r in recs]
    inst_metrics: dict[str, list[float]] = defaultdict(list)
    by_model_raw: dict[str, list[np.ndarray]] = defaultdict(list)
    by_model_p3: dict[str, list[np.ndarray]] = defaultdict(list)

    for r in recs:
        raw_v = np.asarray(r["vecs_by_view"][view][b_idx], dtype=np.float64)
        fin = finalize_sim_metrics_v10(raw_v)
        for k, v in fin.items():
            inst_metrics[k].append(float(v))
        inst_metrics["cov95_abs_err"].append(abs(float(fin["cov95_pose6d"]) - 0.95))
        by_model_raw[r["model"]].append(raw_v)
        if view in r["prob3d_by_view"] and r["prob3d_by_view"][view]:
            p3 = np.asarray(r["prob3d_by_view"][view][b_idx], dtype=np.float64)
            inst_metrics["cov95_pos3d"].append(float(p3[0]))
            inst_metrics["marg3d_nll"].append(float(p3[1]))
            inst_metrics["cov3d_abs_err"].append(abs(float(p3[0]) - 0.95))
            by_model_p3[r["model"]].append(p3)

    model_names = sorted(by_model_raw.keys())
    model_metrics: dict[str, list[float]] = defaultdict(list)
    for m in model_names:
        m_fin = finalize_sim_metrics_v10(np.mean(by_model_raw[m], axis=0))
        for k, v in m_fin.items():
            model_metrics[k].append(float(v))
        model_metrics["cov95_abs_err"].append(abs(float(m_fin["cov95_pose6d"]) - 0.95))
        if m in by_model_p3:
            mp3 = np.mean(by_model_p3[m], axis=0)
            model_metrics["cov95_pos3d"].append(float(mp3[0]))
            model_metrics["marg3d_nll"].append(float(mp3[1]))
            model_metrics["cov3d_abs_err"].append(abs(float(mp3[0]) - 0.95))

    return (
        inst_dirs,
        {k: np.asarray(v, dtype=np.float64) for k, v in inst_metrics.items()},
        model_names,
        {k: np.asarray(v, dtype=np.float64) for k, v in model_metrics.items()},
    )


def run_analyze_significance(args: argparse.Namespace) -> dict[str, Any]:
    """全量聚合冠军 + 8 个顶刊 SOTA 结果并执行四合一 95% 置信度配对统计显著性检验。"""
    bench_dir = Path(args.bench_dir)
    eval_dir = bench_dir / "eval"
    champ_tag = "champion_ec_v4_het"
    sota_tags = list(ALL_SOTA_NAMES)
    all_tags = [champ_tag] + sota_tags

    def _load_json(p: Path) -> dict[str, Any]:
        if not p.exists():
            raise FileNotFoundError(f"缺少评测结果文件: {p}")
        return json.loads(p.read_text(encoding="utf-8"))

    sim_data: dict[str, dict[str, dict[str, Any]]] = {"Test-ID": {}, "Test-OOD": {}}
    real_data: dict[str, dict[str, Any]] = {}
    for tag in all_tags:
        sim_data["Test-ID"][tag] = _load_json(eval_dir / f"{tag}_Test-ID.json")
        sim_data["Test-OOD"][tag] = _load_json(eval_dir / f"{tag}_Test-OOD.json")
        real_data[tag] = _load_json(eval_dir / f"{tag}_real.json")

    latency_path = eval_dir / "latency_b512.json"
    latency_data = _load_json(latency_path) if latency_path.exists() else None
    tuned_cls_path = bench_dir / "tuned_classical_sota_configs.json"
    tuned_cls = _load_json(tuned_cls_path) if tuned_cls_path.exists() else None

    # 汇总紧凑宏观指标表（去除了大体积 per_installation_records，便于入库 GitHub）
    macro_sim: dict[str, dict[str, Any]] = {"Test-ID": {}, "Test-OOD": {}}
    for split in ("Test-ID", "Test-OOD"):
        for tag in all_tags:
            d = sim_data[split][tag]
            macro_sim[split][tag] = {
                "model_name": d["model_name"],
                "elapsed_s": d["elapsed_s"],
                "by_view": {
                    vw: {
                        "metrics": info["metrics"],
                        "by_tier": info["by_tier"],
                        "diag_3d_prob_by_budget": info.get("diag_3d_prob_by_budget"),
                    }
                    for vw, info in d["by_view"].items()
                },
            }

    macro_real: dict[str, Any] = {}
    for tag in all_tags:
        rd = real_data[tag]
        macro_real[tag] = {
            "model_name": rd["model_name"],
            "elapsed_s": rd["elapsed_s"],
            "exp1_summary_by_budget": rd["exp1_total_and_budgets"]["summary_by_budget"],
            "exp1_per_sequence_b512": {
                sn: {
                    "physical_robot": sv["physical_robot"],
                    "mode": sv["mode"],
                    "metrics_512": sv["by_budget"]["512"],
                }
                for sn, sv in rd["exp1_total_and_budgets"]["per_sequence"].items()
            },
            "exp2_summary_6_metrics": rd["exp2_single_source_diff"]["summary_6_metrics"],
            "exp2_summary_natural_R": rd["exp2_single_source_diff"].get("summary_natural_R"),
            "exp2_natural_R_per_sequence": (rd["exp2_single_source_diff"].get("natural_R_verification") or {}).get("per_sequence"),
            "exp2_natural_R_repeatable": (rd["exp2_single_source_diff"].get("natural_R_verification") or {}).get("repeatable_structure"),
        }

    # 执行完整 95% 置信度配对统计显著性检验（B = 10,000 + Holm-Bonferroni 全局 FWER 校正）
    n_boot = int(args.n_boot)
    sig_sim: dict[str, Any] = {"Test-ID": {}, "Test-OOD": {}}
    sim_test_specs = [
        (FULL_VIEW_V10, 512, ["pos_rmse_mm", "rot_rmse_deg", "G_pos_rmse_mm", "E_pos_rmse_mm", "R_pos_rmse_mm", "marg6d_nll", "cov95_abs_err"]),
        (MISSING_OBS_Q_VIEW_V10, 512, ["pos_rmse_mm", "rot_rmse_deg", "G_pos_rmse_mm", "E_pos_rmse_mm", "R_pos_rmse_mm", "marg6d_nll", "cov95_abs_err"]),
        (MISSING_OBS_Q_ROT_VIEW_V10, 512, ["pos_rmse_mm", "G_pos_rmse_mm", "E_pos_rmse_mm", "R_pos_rmse_mm", "marg3d_nll", "cov3d_abs_err"]),
        (FULL_VIEW_V10, 8, ["pos_rmse_mm"]),
        (FULL_VIEW_V10, 32, ["pos_rmse_mm"]),
        (FULL_VIEW_V10, 128, ["pos_rmse_mm"]),
    ]
    for split in ("Test-ID", "Test-OOD"):
        for vw, b_val, m_keys in sim_test_specs:
            key_lbl = f"{vw}_b{b_val}"
            c_dirs, c_inst, c_models, c_mod = _extract_sim_paired_vectors(sim_data[split][champ_tag], vw, b_val)
            b_inst_map: dict[str, dict[str, np.ndarray]] = {}
            b_mod_map: dict[str, dict[str, np.ndarray]] = {}
            for st in sota_tags:
                s_dirs, s_inst, s_models, s_mod = _extract_sim_paired_vectors(sim_data[split][st], vw, b_val)
                assert s_dirs == c_dirs, f"{split} {st} 逐安装顺序未对齐!"
                assert s_models == c_models, f"{split} {st} 逐机型顺序未对齐!"
                b_inst_map[st] = s_inst
                b_mod_map[st] = s_mod

            sig_sim[split][key_lbl] = {"per_installation": {}, "per_model": {}}
            for mk in m_keys:
                sig_sim[split][key_lbl]["per_installation"][mk] = summarize_pairwise_vs_champion(
                    c_inst[mk], {st: b_inst_map[st][mk] for st in sota_tags},
                    lower_is_better=True, n_boot=n_boot, seed=42,
                )
                sig_sim[split][key_lbl]["per_model"][mk] = summarize_pairwise_vs_champion(
                    c_mod[mk], {st: b_mod_map[st][mk] for st in sota_tags},
                    lower_is_better=True, n_boot=n_boot, seed=142,
                )

    # 真机 95% 置信度配对显著性检验（逐折 N=60 / 逐序列 N=12 / 逐物理机械臂 N=9 + 实验二 + 方案 1 天然 R）
    seq_names = sorted(real_data[champ_tag]["exp1_total_and_budgets"]["per_sequence"].keys())
    seq_6d = [s for s in seq_names if real_data[champ_tag]["exp1_total_and_budgets"]["per_sequence"][s]["mode"] == "6D"]
    seq_3d = [s for s in seq_names if real_data[champ_tag]["exp1_total_and_budgets"]["per_sequence"][s]["mode"] == "3D"]
    robot_ids = sorted({SEQUENCE_TO_PHYSICAL_ROBOT_V10[s] for s in seq_names})

    def _real_exp1_vectors(tag: str, b_key: str, metric: str, subset_seqs: list[str]):
        exp1 = real_data[tag]["exp1_total_and_budgets"]
        fold_vals = [float(f[metric]) for sn in subset_seqs for f in exp1["fold_details"][sn][b_key]]
        seq_vals = [float(exp1["per_sequence"][sn]["by_budget"][b_key][metric]) for sn in subset_seqs]
        by_rob: dict[str, list[float]] = defaultdict(list)
        for sn, sv in zip(subset_seqs, seq_vals, strict=True):
            by_rob[SEQUENCE_TO_PHYSICAL_ROBOT_V10[sn]].append(sv)
        rob_ids_sub = sorted(by_rob.keys())
        rob_vals = [float(np.mean(by_rob[r])) for r in rob_ids_sub]
        return np.asarray(fold_vals), np.asarray(seq_vals), np.asarray(rob_vals)

    sig_real: dict[str, Any] = {"exp1": {}, "exp2": {}}
    for bk in ("8", "32", "128", "512"):
        cf, cs, cr = _real_exp1_vectors(champ_tag, bk, "pos_rmse_mm", seq_names)
        bf_m, bs_m, br_m = {}, {}, {}
        for st in sota_tags:
            bf_m[st], bs_m[st], br_m[st] = _real_exp1_vectors(st, bk, "pos_rmse_mm", seq_names)
        sig_real["exp1"][f"all_pos_b{bk}"] = {
            "per_fold_n60": summarize_pairwise_vs_champion(cf, bf_m, lower_is_better=True, n_boot=n_boot, seed=242),
            "per_sequence_n12": summarize_pairwise_vs_champion(cs, bs_m, lower_is_better=True, n_boot=n_boot, seed=252),
            "per_robot_n9": summarize_pairwise_vs_champion(cr, br_m, lower_is_better=True, n_boot=n_boot, seed=262),
        }

    # 真机 6D (N=15 folds) & 3D (N=45 folds, N=9 seqs, N=8 robots) 专项显著性
    for metric_6d in ("pos_rmse_mm", "rot_rmse_deg", "marg6d_nll"):
        cf, cs, _ = _real_exp1_vectors(champ_tag, "512", metric_6d, seq_6d)
        bf_m = {st: _real_exp1_vectors(st, "512", metric_6d, seq_6d)[0] for st in sota_tags}
        sig_real["exp1"][f"6d_{metric_6d}_b512_per_fold_n15"] = summarize_pairwise_vs_champion(
            cf, bf_m, lower_is_better=True, n_boot=n_boot, seed=300
        )
    for metric_3d in ("pos_rmse_mm", "marg3d_nll"):
        cf, cs, cr = _real_exp1_vectors(champ_tag, "512", metric_3d, seq_3d)
        bf_m, bs_m, br_m = {}, {}, {}
        for st in sota_tags:
            bf_m[st], bs_m[st], br_m[st] = _real_exp1_vectors(st, "512", metric_3d, seq_3d)
        sig_real["exp1"][f"3d_{metric_3d}_b512"] = {
            "per_fold_n45": summarize_pairwise_vs_champion(cf, bf_m, lower_is_better=True, n_boot=n_boot, seed=320),
            "per_sequence_n9": summarize_pairwise_vs_champion(cs, bs_m, lower_is_better=True, n_boot=n_boot, seed=330),
            "per_robot_n8": summarize_pairwise_vs_champion(cr, br_m, lower_is_better=True, n_boot=n_boot, seed=340),
        }

    # 真机实验二（delta_G, delta_R_opB, 方案 1 天然 R: full_ger, gain_over_ref_ge, obj_orth_r2）
    def _exp2_seq_and_rob(tag: str, section: str, key: str, nested_parent: str | None = None):
        e2 = real_data[tag]["exp2_single_source_diff"]
        src = e2[nested_parent][section] if nested_parent else e2[section]
        s_vals = np.asarray([float(src[sn][key]) for sn in seq_names], dtype=np.float64)
        by_r: dict[str, list[float]] = defaultdict(list)
        for sn, val in zip(seq_names, s_vals, strict=True):
            by_r[SEQUENCE_TO_PHYSICAL_ROBOT_V10[sn]].append(float(val))
        r_vals = np.asarray([float(np.mean(by_r[r])) for r in robot_ids], dtype=np.float64)
        return s_vals, r_vals

    exp2_tests = [
        ("delta_G_pos_rmse_mm", "delta_G_by_sequence", None, True),
        ("delta_R_pos_rmse_mm", "delta_R_by_sequence", None, True),
        ("rmse_model_ger_full_mm", "per_sequence", "natural_R_verification", True),
        ("r_net_gain_over_ref_ge_mm", "per_sequence", "natural_R_verification", False),
        ("obj_orth_r2", "per_sequence", "natural_R_verification", False),
    ]
    for mk, sec, parent, lib in exp2_tests:
        cs, cr = _exp2_seq_and_rob(champ_tag, sec, mk, parent)
        bs_m, br_m = {}, {}
        for st in sota_tags:
            bs_m[st], br_m[st] = _exp2_seq_and_rob(st, sec, mk, parent)
        sig_real["exp2"][mk] = {
            "per_sequence_n12": summarize_pairwise_vs_champion(cs, bs_m, lower_is_better=lib, n_boot=n_boot, seed=400),
            "per_robot_n9": summarize_pairwise_vs_champion(cr, br_m, lower_is_better=lib, n_boot=n_boot, seed=410),
        }

    # 收集元学习 S5-S8 的训练摘要（收敛曲线、全量 Val-2120 得分、参数量）
    meta_train_summaries: dict[str, Any] = {}
    for name in META_SOTA_NAMES:
        sp = bench_dir / "meta" / name / "run_summary.json"
        if sp.exists():
            s = _load_json(sp)
            meta_train_summaries[name] = {
                "n_params": s["n_params"],
                "model_kwargs": s["model_kwargs"],
                "lr": s["lr"],
                "epochs": s["epochs"],
                "best_epoch": s["best_epoch"],
                "full_val_2120_selection_score": s["full_val_2120_selection_score"],
                "full_val_2120_metrics": s["full_val_2120_metrics"],
                "full_val_2120_3d_prob": s["full_val_2120_3d_prob"],
            }

    out = {
        "champion_tag": champ_tag,
        "sota_tags": sota_tags,
        "sota_metadata": SOTA_METADATA_V10,
        "classical_tuned_configs": None if tuned_cls is None else tuned_cls.get("winning_kwargs"),
        "classical_val_2120_scores": None if tuned_cls is None else {
            k: {
                "best_val_sub_score": v.get("best_val_sub_score"),
                "full_val_2120_score": (v.get("full_val_2120") or {}).get("selection_score"),
            }
            for k, v in (tuned_cls.get("models") or {}).items()
        },
        "meta_train_summaries": meta_train_summaries,
        "macro_sim": macro_sim,
        "macro_real": macro_real,
        "latency": latency_data,
        "significance_95": {
            "n_boot": n_boot,
            "alpha": 0.05,
            "correction": "Holm-Bonferroni (FWER across 8 SOTA baselines)",
            "sim": sig_sim,
            "real": sig_real,
        },
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="V10 全球顶刊 SOTA 全流程对比评测与 95% 显著性检验脚本")
    parser.add_argument("--mode", choices=("eval-sim", "eval-real", "bench-latency", "analyze-significance"), required=True)
    parser.add_argument("--tag", default="")
    parser.add_argument("--model-kind", choices=("v10_ckpt", "sota"), default="sota")
    parser.add_argument("--model-name", default="")
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--champion-ckpt", type=Path, default=None)
    parser.add_argument("--classical-configs-json", type=Path, default=None)
    parser.add_argument("--bench-dir", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--devices", default="cuda:0")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--report-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "configs" / "split_manifest_v6.json")
    parser.add_argument("--split", choices=("Test-ID", "Test-OOD"), default="Test-ID")
    parser.add_argument("--view-budgets", default="full:8,16,32,64,128,256,512;missing_obs_q:512;missing_obs_q_rot:512")
    parser.add_argument("--real-data-root", type=Path, default=None)
    parser.add_argument("--diff-budget", type=int, default=256)
    parser.add_argument("--n-repeats", type=int, default=15)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    if args.skip_existing and args.output_json.exists():
        print(f"[SKIP EXISTING] {args.output_json} 已存在。", flush=True)
        return

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "eval-sim":
        payload = run_eval_sim(args)
    elif args.mode == "eval-real":
        payload = run_eval_real(args)
    elif args.mode == "bench-latency":
        payload = run_bench_latency(args)
    else:
        payload = run_analyze_significance(args)

    write_json_atomic(args.output_json, payload)
    print(f"[SAVED] {args.output_json} ({args.output_json.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
