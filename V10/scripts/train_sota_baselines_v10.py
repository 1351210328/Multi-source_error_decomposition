#!/usr/bin/env python3
"""V10 全球顶刊 SOTA 对照模型验证集调参（S1–S4）与跨机械臂元训练（S5–S8）统一入口。

严格遵守学术公平性与数据零泄漏铁律：
1. 全程只允许读取 `ProductionV10` 的 `Train (7,420)` 与 `Validation (2,120)`，严禁触碰 `Test-ID`、`Test-OOD` 或真机数据；
2. 经典/混合在线基线（S1 `poe_vjm_ls`、S2 `poe_vjm_kron_krig`、S3 `universal_reml_gp`、S4 `phys_res_mlp`）：
   - 在 `Validation` 分层 53 机型代表子集（`Val-159`, `b=512`, 三视图）上按官方 `compute_validation_selection_score_v10` 网格择优超参，
     确保每个经典/混合 SOTA 均发挥出合理且具竞争力的最佳性能（杜绝刻意弱化草人基线）；
   - 随后在全量 `Val-2120` 上复核各自最优配置的验证成绩并冻结参数表 `tuned_classical_sota_configs.json`。
3. 顶会/顶刊元学习与算子学习基线（S5 `phys_tnp_d`、S6 `anp_multihead`、S7 `phys_dkt`、S8 `phys_deeponet`）：
   - 采用各原论文官方架构超参与官方学习率（`TNP-D/ANP: lr=5e-4`, `DKT/DeepONet: lr=1e-3`）；
   - 严格使用与 V10 五条主路线完全一致的多视图 Mask 采样、预算分布与 `compute_v10_training_loss` 损失，
     在 `Train (7,420)` 上充分训练至收敛，并在全量 `Validation (2,120)` 上对 Top-K 候选轮次无偏选出 `best_val.pt`。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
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
    CLASSICAL_SOTA_NAMES,
    META_SOTA_NAMES,
    SOTA_METADATA_V10,
    build_meta_sota_model,
    make_sota_baseline_predictor,
    save_sota_checkpoint,
)
from V10.src.dataset.loader import (  # noqa: E402
    FULL_VIEW_V10,
    MISSING_OBS_Q_ROT_VIEW_V10,
    ProductionV10,
    RecordV6,
    SIM_BUDGETS_V10,
    VALID_VIEWS_V10,
    VAL_SELECTION_BUDGET_V10,
    build_request_v10,
    load_obs_q_grid_v10,
    normalize_view_v10,
    to_legacy_episode_view_v10,
)
from V10.src.metrics.metrics_v10 import (  # noqa: E402
    compute_v10_training_loss,
    compute_validation_selection_score_v10,
    finalize_sim_metrics_v10,
    project_chart_to_pos_mm_v10,
    project_cov_to_pos_mm2_v10,
    score_real_3d_v10,
    score_sim_episode_v10,
)
from V10.src.models.trainer_v10 import (  # noqa: E402
    TRAIN_BUDGET_PROBS_V10,
    TRAIN_VIEW_PROBS_V10,
    _init_data_worker_v10,
    _numpy_dict_to_ep,
    _prepare_train_episode_job,
    _select_stratified_val_subset,
    evaluate_validation_gpu_v10,
)

# 经典/混合 SOTA 合理验证调参网格（严格仅在 Validation 选优）
CLASSICAL_TUNE_GRIDS: dict[str, list[dict[str, Any]]] = {
    "poe_vjm_ls": [
        {"lam_g2": 1e-3, "lam_e": 1e-3, "lam_e_jnt": 1e-3},
        {"lam_g2": 5e-3, "lam_e": 5e-3, "lam_e_jnt": 5e-3},
        {"lam_g2": 2e-2, "lam_e": 2e-2, "lam_e_jnt": 2e-2},
        {"lam_g2": 1e-1, "lam_e": 1e-1, "lam_e_jnt": 1e-1},
    ],
    "poe_vjm_kron_krig": [
        {"lam_g2": 2e-3, "lam_e": 2e-3, "init_ell": 0.45, "init_nugget": 0.06, "max_iter": 20},
        {"lam_g2": 5e-3, "lam_e": 5e-3, "init_ell": 0.65, "init_nugget": 0.12, "max_iter": 20},
        {"lam_g2": 1e-2, "lam_e": 1e-2, "init_ell": 0.85, "init_nugget": 0.18, "max_iter": 20},
        {"lam_g2": 2e-3, "lam_e": 5e-3, "init_ell": 0.35, "init_nugget": 0.04, "max_iter": 20},
    ],
    "universal_reml_gp": [
        {"lam_g2": 5e-4, "lam_e": 5e-4},
        {"lam_g2": 2e-3, "lam_e": 2e-3},
        {"lam_g2": 1e-2, "lam_e": 1e-2},
        {"lam_g2": 5e-2, "lam_e": 5e-2},
    ],
    "phys_res_mlp": [
        {"lam_g2": 5e-3, "lam_e": 5e-3, "hidden": 64, "steps": 100, "lr": 8e-3, "weight_decay": 3e-2},
        {"lam_g2": 5e-3, "lam_e": 5e-3, "hidden": 64, "steps": 120, "lr": 5e-3, "weight_decay": 1e-2},
        {"lam_g2": 5e-3, "lam_e": 5e-3, "hidden": 128, "steps": 100, "lr": 5e-3, "weight_decay": 3e-2},
        {"lam_g2": 2e-3, "lam_e": 2e-3, "hidden": 64, "steps": 100, "lr": 1e-2, "weight_decay": 1e-1},
    ],
}

_CLS_WORKER_CTX: dict[str, Any] = {}


def _init_classical_val_worker(
    ds_root: str,
    manifest_path: str,
    report_dir: str,
    name: str,
    kwargs: dict[str, Any],
    budget: int,
) -> None:
    torch.set_num_threads(1)
    _CLS_WORKER_CTX["ds"] = ProductionV10(Path(ds_root), manifest_path=Path(manifest_path), report_dir=Path(report_dir))
    _CLS_WORKER_CTX["predictor"] = make_sota_baseline_predictor(name, kwargs=kwargs)
    _CLS_WORKER_CTX["budget"] = int(budget)


def _eval_classical_val_record(rec: RecordV6) -> dict[str, Any]:
    """在单台 Validation 安装上一次性评估 S1–S4 的全部三视图（b=512）。"""
    ds: ProductionV10 = _CLS_WORKER_CTX["ds"]
    predictor = _CLS_WORKER_CTX["predictor"]
    budget: int = _CLS_WORKER_CTX["budget"]

    grid = ds.grid(rec, observations=True)
    truth = ds.validation_labels(rec)
    obs_q_grid = load_obs_q_grid_v10(ds.root, rec)
    folds = ds.episodes(rec, grid, repeats=1)

    vecs_by_view: dict[str, np.ndarray] = {}
    diag3_list: list[tuple[float, float]] = []
    for vw in VALID_VIEWS_V10:
        legacy_view = to_legacy_episode_view_v10(vw)
        f_vecs = []
        for ep_fold in folds:
            req = list(ep_fold.public_requests(legacy_view, rec.directory, budgets=(budget,)))[0]
            obs_q_sup = None
            if vw == FULL_VIEW_V10 and obs_q_grid is not None:
                triples = ep_fold.support[: req.support_budget]
                obs_q_sup = obs_q_grid[triples[:, 0], triples[:, 1], triples[:, 2]].copy()
            req_v10 = build_request_v10(req, view=vw, obs_q_sup=obs_q_sup)
            pred = predictor(req_v10)
            vec = score_sim_episode_v10(pred, ep_fold.query, ep_fold.configs, grid.nominal, grid.actual, truth)
            f_vecs.append(vec)
            if vw == MISSING_OBS_Q_ROT_VIEW_V10:
                q_idx, l_idx = ep_fold.query.T
                p00 = grid.nominal[q_idx, l_idx, :3, 3]
                y_pos_hat = project_chart_to_pos_mm_v10(pred.y_hat, p00)
                cov3 = project_cov_to_pos_mm2_v10(pred.cov6_cond, p00)
                y_pos_true = 1000.0 * (grid.actual[q_idx, l_idx, 0, :3, 3] - p00)
                s3 = score_real_3d_v10(y_pos_hat, cov3, y_pos_true)
                diag3_list.append((s3["cov95_pos3d"], s3["marg3d_nll"]))
        vecs_by_view[vw] = np.mean(f_vecs, axis=0)
    return {
        "model": rec.model,
        "tier": rec.tier,
        "vecs_by_view": vecs_by_view,
        "diag_3d": diag3_list,
    }


def _evaluate_classical_on_val_records(
    name: str,
    kwargs: dict[str, Any],
    dataset_dir: Path,
    manifest_path: Path,
    report_dir: Path,
    records: list[RecordV6],
    *,
    workers: int = 32,
    budget: int = VAL_SELECTION_BUDGET_V10,
) -> dict[str, Any]:
    """多进程并行评估指定超参下的经典/混合 SOTA 在 Validation 子集或全量上的官方三视图成绩。"""
    t0 = time.perf_counter()
    b_key = str(int(budget))
    if workers <= 1:
        _init_classical_val_worker(str(dataset_dir), str(manifest_path), str(report_dir), name, kwargs, budget)
        rows = [_eval_classical_val_record(r) for r in records]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_classical_val_worker,
            initargs=(str(dataset_dir), str(manifest_path), str(report_dir), name, kwargs, budget),
        ) as pool:
            chunk = max(1, min(8, len(records) // max(1, workers * 2)))
            rows = list(pool.map(_eval_classical_val_record, records, chunksize=chunk))

    by_view: dict[str, dict[str, Any]] = {}
    for vw in VALID_VIEWS_V10:
        by_m: dict[str, list[np.ndarray]] = defaultdict(list)
        for r in rows:
            by_m[r["model"]].append(r["vecs_by_view"][vw])
        m_means = np.stack([np.mean(vs, axis=0) for vs in by_m.values()], axis=0)
        entry: dict[str, Any] = {
            "view": vw,
            "budgets": [int(budget)],
            "n_installations": len(rows),
            "n_models": len(by_m),
            "metrics": {b_key: finalize_sim_metrics_v10(m_means.mean(axis=0))},
        }
        if vw == MISSING_OBS_Q_ROT_VIEW_V10:
            d3 = [x for r in rows for x in r["diag_3d"]]
            if d3:
                arr3 = np.asarray(d3, dtype=np.float64)
                entry["diag_3d_prob"] = {
                    "cov95_pos3d": float(np.mean(arr3[:, 0])),
                    "marg3d_nll": float(np.mean(arr3[:, 1])),
                }
        by_view[vw] = entry

    sel_score = float(compute_validation_selection_score_v10(by_view, budget=b_key))
    return {
        "name": name,
        "kwargs": dict(kwargs),
        "n_installations": len(records),
        "budget": int(budget),
        "selection_score": sel_score,
        "by_view": by_view,
        "elapsed_s": float(time.perf_counter() - t0),
    }


def run_tune_classical(args: argparse.Namespace) -> None:
    """在 Validation 分层子集上对 S1–S4 执行公平超参网格择优，并在全量 Val-2120 上复核胜出配置。"""
    ds = ProductionV10(args.dataset_dir, manifest_path=args.manifest, report_dir=args.report_dir)
    val_all = ds.records("Validation")
    val_sub = _select_stratified_val_subset(val_all, per_model=int(args.val_per_model))

    target_models = (
        [m.strip().lower() for m in str(args.models).split(",") if m.strip()]
        if args.models
        else list(CLASSICAL_SOTA_NAMES)
    )
    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    # 若已有部分已完成结果则支持增量更新
    existing: dict[str, Any] = {}
    if out_json.exists() and args.resume:
        try:
            existing = json.loads(out_json.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    results_by_model: dict[str, Any] = dict(existing.get("models") or {})
    winning_kwargs: dict[str, dict[str, Any]] = dict(existing.get("winning_kwargs") or {})

    print(
        f"[SOTA-Tune-Classical] models={target_models} val_sub={len(val_sub)} val_all={len(val_all)} "
        f"workers={args.workers} full_val_winner={args.full_val_winner}",
        flush=True,
    )
    for name in target_models:
        if name not in CLASSICAL_TUNE_GRIDS:
            raise ValueError(f"未知经典 SOTA 模型 {name!r}，可选 {CLASSICAL_SOTA_NAMES}")
        if args.resume and name in winning_kwargs and name in results_by_model:
            print(f"  [SKIP] {name} 已完成调参: {winning_kwargs[name]}", flush=True)
            continue
        grid = CLASSICAL_TUNE_GRIDS[name]
        trials: list[dict[str, Any]] = []
        best_trial: dict[str, Any] | None = None
        print(f"\n>>> 开始在 Val-{len(val_sub)} 上调参 {name}（共 {len(grid)} 组候选超参）...", flush=True)
        for ci, cfg in enumerate(grid, 1):
            res = _evaluate_classical_on_val_records(
                name, cfg, args.dataset_dir, args.manifest, args.report_dir, val_sub, workers=args.workers
            )
            mf = res["by_view"]["full"]["metrics"]["512"]
            mq = res["by_view"]["missing_obs_q"]["metrics"]["512"]
            m3 = res["by_view"]["missing_obs_q_rot"]["metrics"]["512"]
            d3 = res["by_view"]["missing_obs_q_rot"].get("diag_3d_prob") or {}
            print(
                f"  [{name} #{ci}/{len(grid)}] score={res['selection_score']:.4f} ({res['elapsed_s']:.1f}s) | "
                f"cfg={cfg} | full={mf['pos_rmse_mm']:.4f}mm(G/E/R={mf['G_pos_rmse_mm']:.3f}/{mf['E_pos_rmse_mm']:.3f}/{mf['R_pos_rmse_mm']:.3f}, cov={mf['cov95_pose6d']:.3f}) "
                f"mq={mq['pos_rmse_mm']:.4f}mm 3d={m3['pos_rmse_mm']:.4f}mm(cov3={d3.get('cov95_pos3d', 0):.3f})",
                flush=True,
            )
            trials.append(res)
            if best_trial is None or res["selection_score"] < best_trial["selection_score"]:
                best_trial = res

        assert best_trial is not None
        win_cfg = dict(best_trial["kwargs"])
        full_val_res = None
        if args.full_val_winner:
            print(f"  >>> 使用胜出超参 {win_cfg} 在全量 Val-{len(val_all)} 上执行官方复核...", flush=True)
            full_val_res = _evaluate_classical_on_val_records(
                name, win_cfg, args.dataset_dir, args.manifest, args.report_dir, val_all, workers=args.workers
            )
            mf = full_val_res["by_view"]["full"]["metrics"]["512"]
            mq = full_val_res["by_view"]["missing_obs_q"]["metrics"]["512"]
            m3 = full_val_res["by_view"]["missing_obs_q_rot"]["metrics"]["512"]
            print(
                f"  [VAL-FULL-2120 {name}] score={full_val_res['selection_score']:.4f} ({full_val_res['elapsed_s']:.1f}s) | "
                f"full={mf['pos_rmse_mm']:.4f}mm mq={mq['pos_rmse_mm']:.4f}mm 3d={m3['pos_rmse_mm']:.4f}mm",
                flush=True,
            )

        winning_kwargs[name] = win_cfg
        results_by_model[name] = {
            "meta": SOTA_METADATA_V10[name],
            "winning_kwargs": win_cfg,
            "best_val_sub_score": best_trial["selection_score"],
            "trials": trials,
            "full_val_2120": full_val_res,
        }
        payload = {
            "val_sub_n": len(val_sub),
            "val_all_n": len(val_all),
            "winning_kwargs": winning_kwargs,
            "models": results_by_model,
        }
        write_json_atomic(out_json, payload)
        print(f"  [SAVED] 阶段性调参结果已写入 {out_json}", flush=True)


def run_train_meta(args: argparse.Namespace) -> None:
    """按官方架构与 V10 统一纯净多视图协议元训练 S5–S8 并在全量 Val-2120 上无偏择优保存 best_val.pt。"""
    model_name = str(args.model).strip().lower()
    if model_name not in META_SOTA_NAMES:
        raise ValueError(f"未知可元训练 SOTA 模型 {model_name!r}，可选 {META_SOTA_NAMES}")

    meta_info = SOTA_METADATA_V10[model_name]
    model_kwargs = dict(meta_info["default_kwargs"])
    if args.model_kwargs:
        model_kwargs.update(json.loads(args.model_kwargs))
    lr = float(args.lr) if args.lr is not None else float(meta_info["official_train_lr"])
    grad_clip = float(args.grad_clip) if args.grad_clip is not None else (1.0 if model_name in ("phys_tnp_d", "anp_multihead") else 2.0)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu")

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    ds = ProductionV10(args.dataset_dir, manifest_path=args.manifest, report_dir=args.report_dir)
    train_recs = ds.records("Train")
    val_recs_all = ds.records("Validation")
    val_recs_fast = _select_stratified_val_subset(val_recs_all, per_model=int(args.val_per_model_epoch))

    model = build_meta_sota_model(model_name, **model_kwargs).to(device)
    n_params = model.count_parameters()
    print(
        f"[SOTA-Train-Meta] model={model_name} ({meta_info['display_name']}) params={n_params} "
        f"device={device} workers={args.workers} epochs={args.epochs} ep_per_epoch={args.episodes_per_epoch} "
        f"accum={args.accum_steps} lr={lr} wd={args.weight_decay} clip={grad_clip} val_fast={len(val_recs_fast)}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(args.weight_decay))
    total_opt_steps = max(1, (int(args.epochs) * int(args.episodes_per_epoch)) // int(args.accum_steps))
    warmup_steps = max(1, int(float(args.warmup_ratio) * total_opt_steps))
    min_lr_r = float(args.min_lr_ratio)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_opt_steps - warmup_steps, 1))
        return min_lr_r + (1.0 - min_lr_r) * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    rng_sched = np.random.default_rng(int(args.seed))

    history: list[dict[str, Any]] = []
    hist_path = out_dir / "train_history.jsonl"
    if hist_path.exists():
        hist_path.unlink()

    cand_dir = out_dir / "topk_candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    top_k_keep = max(1, int(args.top_k_full_val))
    topk_candidates: list[tuple[float, int, Path]] = []

    # Epoch 0 初始快检
    val0 = evaluate_validation_gpu_v10(
        model, args.dataset_dir, args.manifest, args.report_dir, val_recs_fast,
        device=device, views=VALID_VIEWS_V10, budget=VAL_SELECTION_BUDGET_V10, workers=int(args.workers),
    )
    best_score = float(val0["selection_score"])
    best_epoch = 0
    save_sota_checkpoint(
        out_dir / "best_val.pt", model, model_kwargs=model_kwargs,
        extra={"epoch": 0, "val_fast_score": best_score, "seed": int(args.seed), "meta": meta_info},
    )
    rec0 = {
        "epoch": 0,
        "model": model_name,
        "val_elapsed_s": round(val0["elapsed_s"], 2),
        "val_fast_selection_score": best_score,
        "is_best": True,
        "val_fast_metrics": {v: val0["by_view"][v]["metrics"]["512"] for v in VALID_VIEWS_V10},
        "val_fast_3d_prob": val0["by_view"][MISSING_OBS_Q_ROT_VIEW_V10].get("diag_3d_prob"),
    }
    history.append(rec0)
    with hist_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec0, ensure_ascii=False) + "\n")
    mf0, mq0, m30 = rec0["val_fast_metrics"]["full"], rec0["val_fast_metrics"]["missing_obs_q"], rec0["val_fast_metrics"]["missing_obs_q_rot"]
    print(
        f"[VAL-FAST {model_name} ep 0/{args.epochs} INIT] score={best_score:.4f} ({val0['elapsed_s']:.1f}s) | "
        f"full={mf0['pos_rmse_mm']:.3f}mm(cov={mf0['cov95_pose6d']:.3f}) mq={mq0['pos_rmse_mm']:.3f}mm 3d={m30['pos_rmse_mm']:.3f}mm",
        flush=True,
    )

    chunk_ep = max(64, int(args.workers) * 8)
    for ep_idx in range(1, int(args.epochs) + 1):
        t_ep = time.perf_counter()
        model.train()
        ep_n = int(args.episodes_per_epoch)
        if ep_n <= len(train_recs):
            rec_indices = rng_sched.choice(len(train_recs), size=ep_n, replace=False)
        else:
            rec_indices = rng_sched.choice(len(train_recs), size=ep_n, replace=True)
        views_ep = rng_sched.choice(VALID_VIEWS_V10, size=ep_n, p=TRAIN_VIEW_PROBS_V10)
        budgets_ep = rng_sched.choice(SIM_BUDGETS_V10, size=ep_n, p=TRAIN_BUDGET_PROBS_V10)
        seeds_ep = rng_sched.integers(1, 2**31 - 1, size=ep_n)
        jobs = [
            (train_recs[int(ri)], str(v), int(b_val), int(args.m_cfg_sub), int(sd))
            for ri, v, b_val, sd in zip(rec_indices, views_ep, budgets_ep, seeds_ep, strict=True)
        ]

        loss_acc: dict[str, list[float]] = defaultdict(list)
        n_skipped = 0
        micro = 0
        optimizer.zero_grad(set_to_none=True)

        with ProcessPoolExecutor(
            max_workers=max(1, int(args.workers)),
            initializer=_init_data_worker_v10,
            initargs=(str(args.dataset_dir), str(args.manifest), str(args.report_dir)),
        ) as pool:
            for st in range(0, len(jobs), chunk_ep):
                sub_jobs = jobs[st : st + chunk_ep]
                for pack in pool.map(_prepare_train_episode_job, sub_jobs, chunksize=4):
                    try:
                        ep_t = _numpy_dict_to_ep(pack["ep"], device)
                        y_true = torch.from_numpy(pack["y_true"]).to(device, non_blocking=True)
                        g_true = torch.from_numpy(pack["g_true"]).to(device, non_blocking=True)
                        e_true = torch.from_numpy(pack["e_true"]).to(device, non_blocking=True)
                        r_true = torch.from_numpy(pack["r_true"]).to(device, non_blocking=True)

                        out = model.forward_episode(ep_t)
                        loss, terms = compute_v10_training_loss(
                            out.y_hat, out.g_hat, out.e_hat, out.r_mean[ep_t.phys.query_indices], out.pred_cov,
                            y_true, g_true, e_true, r_true,
                            p00_m=ep_t.phys.p_nom_qry_m,
                            obs_is_3d=bool(pack["obs_is_3d"]),
                            jitter=1e-9,
                        )
                        if not bool(torch.isfinite(loss)):
                            n_skipped += 1
                            continue
                        (loss / float(args.accum_steps)).backward()
                        micro += 1
                        for tk, tv in terms.items():
                            loss_acc[tk].append(tv)

                        if micro % int(args.accum_steps) == 0:
                            bad_grad = any(
                                p.grad is not None and not bool(torch.isfinite(p.grad).all())
                                for p in model.parameters()
                            )
                            if bad_grad:
                                optimizer.zero_grad(set_to_none=True)
                                n_skipped += 1
                            else:
                                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                                optimizer.step()
                                optimizer.zero_grad(set_to_none=True)
                                scheduler.step()
                    except RuntimeError as exc:
                        n_skipped += 1
                        optimizer.zero_grad(set_to_none=True)
                        if n_skipped <= 5:
                            print(f"[{model_name} ep={ep_idx}] 跳过异常数值样本 ({exc})", flush=True)

                done_cnt = min(st + chunk_ep, len(jobs))
                if done_cnt % (chunk_ep * 4) == 0 or done_cnt == len(jobs):
                    dt_so_far = time.perf_counter() - t_ep
                    m_all = float(np.mean(loss_acc["loss_all"][-200:])) if loss_acc["loss_all"] else float("nan")
                    m_tot = float(np.mean(loss_acc["loss_total"][-200:])) if loss_acc["loss_total"] else float("nan")
                    print(
                        f"  [{model_name} ep {ep_idx}/{args.epochs}] {done_cnt:4d}/{len(jobs)} | "
                        f"loss={m_all:.4f} tot={m_tot:.4f} skip={n_skipped} lr={scheduler.get_last_lr()[0]:.2e} ({dt_so_far:.1f}s)",
                        flush=True,
                    )

        if micro % int(args.accum_steps) != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

        train_dt = time.perf_counter() - t_ep
        train_summary = {k: float(np.mean(v)) for k, v in loss_acc.items() if v}

        val_res = evaluate_validation_gpu_v10(
            model, args.dataset_dir, args.manifest, args.report_dir, val_recs_fast,
            device=device, views=VALID_VIEWS_V10, budget=VAL_SELECTION_BUDGET_V10, workers=int(args.workers),
        )
        cur_score = float(val_res["selection_score"])
        is_best = cur_score < best_score
        if is_best:
            best_score = cur_score
            best_epoch = ep_idx
            save_sota_checkpoint(
                out_dir / "best_val.pt", model, model_kwargs=model_kwargs,
                extra={"epoch": ep_idx, "val_fast_score": cur_score, "seed": int(args.seed), "meta": meta_info},
            )
        save_sota_checkpoint(
            out_dir / "last.pt", model, model_kwargs=model_kwargs,
            extra={"epoch": ep_idx, "val_fast_score": cur_score, "seed": int(args.seed), "meta": meta_info},
        )
        if len(topk_candidates) < top_k_keep or cur_score < topk_candidates[-1][0]:
            c_path = cand_dir / f"ep_{ep_idx:03d}.pt"
            save_sota_checkpoint(
                c_path, model, model_kwargs=model_kwargs,
                extra={"epoch": ep_idx, "val_fast_score": cur_score, "seed": int(args.seed), "meta": meta_info},
            )
            topk_candidates.append((cur_score, ep_idx, c_path))
            topk_candidates.sort(key=lambda x: x[0])
            while len(topk_candidates) > top_k_keep:
                _, _, old_p = topk_candidates.pop()
                if old_p.exists():
                    old_p.unlink()

        rec_row = {
            "epoch": ep_idx,
            "model": model_name,
            "train_elapsed_s": round(train_dt, 2),
            "val_elapsed_s": round(val_res["elapsed_s"], 2),
            "n_skipped": n_skipped,
            "lr": float(scheduler.get_last_lr()[0]),
            "train_loss": train_summary,
            "val_fast_selection_score": cur_score,
            "is_best": is_best,
            "val_fast_metrics": {v: val_res["by_view"][v]["metrics"]["512"] for v in VALID_VIEWS_V10},
            "val_fast_3d_prob": val_res["by_view"][MISSING_OBS_Q_ROT_VIEW_V10].get("diag_3d_prob"),
        }
        history.append(rec_row)
        with hist_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec_row, ensure_ascii=False) + "\n")

        mf, mq, m3 = rec_row["val_fast_metrics"]["full"], rec_row["val_fast_metrics"]["missing_obs_q"], rec_row["val_fast_metrics"]["missing_obs_q_rot"]
        d3 = rec_row["val_fast_3d_prob"] or {}
        print(
            f"[VAL-FAST {model_name} ep {ep_idx}/{args.epochs}] score={cur_score:.4f}{'*BEST*' if is_best else ''} ({val_res['elapsed_s']:.1f}s) | "
            f"full={mf['pos_rmse_mm']:.3f}mm(G/E/R={mf['G_pos_rmse_mm']:.3f}/{mf['E_pos_rmse_mm']:.3f}/{mf['R_pos_rmse_mm']:.3f}, cov={mf['cov95_pose6d']:.3f}, nll={mf['marg6d_nll']:.2f}) | "
            f"mq={mq['pos_rmse_mm']:.3f}mm | 3d={m3['pos_rmse_mm']:.3f}mm(cov3={d3.get('cov95_pos3d', 0):.3f})",
            flush=True,
        )

    # 终盘对 Top-K + last 检查点在全量 Validation (2,120) 上执行无偏官方选模
    final_val = None
    full_val_candidates_report: list[dict[str, Any]] = []
    if not args.skip_full_val:
        eval_queue: list[tuple[int, Path, float]] = []
        seen_ep: set[int] = set()
        for vf_s, ep_k, cp in topk_candidates:
            if cp.exists() and ep_k not in seen_ep:
                eval_queue.append((ep_k, cp, vf_s))
                seen_ep.add(ep_k)
        last_p = out_dir / "last.pt"
        if last_p.exists() and int(args.epochs) not in seen_ep:
            eval_queue.append((int(args.epochs), last_p, float(history[-1]["val_fast_selection_score"])))

        best_full_score = float("inf")
        best_full_ckpt: Path | None = None
        best_full_ep = best_epoch
        print(
            f"[{model_name}] 开始对 {len(eval_queue)} 个候选轮次（epochs={[x[0] for x in eval_queue]}）"
            f"在全量 {len(val_recs_all)} 台 Validation 上无偏选模...",
            flush=True,
        )
        for ep_k, cp, vf_s in eval_queue:
            ck_k = torch.load(cp, map_location="cpu", weights_only=False)
            model.load_state_dict(ck_k["state_dict"], strict=True)
            model.to(device)
            res_k = evaluate_validation_gpu_v10(
                model, args.dataset_dir, args.manifest, args.report_dir, val_recs_all,
                device=device, views=VALID_VIEWS_V10, budget=VAL_SELECTION_BUDGET_V10, workers=int(args.workers),
            )
            sc_k = float(res_k["selection_score"])
            full_val_candidates_report.append({
                "epoch": int(ep_k),
                "val_fast_score": float(vf_s),
                "full_val_2120_score": sc_k,
                "full_pos_mm": float(res_k["by_view"]["full"]["metrics"]["512"]["pos_rmse_mm"]),
                "mq_pos_mm": float(res_k["by_view"]["missing_obs_q"]["metrics"]["512"]["pos_rmse_mm"]),
                "3d_pos_mm": float(res_k["by_view"]["missing_obs_q_rot"]["metrics"]["512"]["pos_rmse_mm"]),
            })
            print(
                f"[VAL-FULL-2120 {model_name} ep={ep_k:2d}] official_score={sc_k:.4f} (val_fast={vf_s:.4f}) | "
                f"full={full_val_candidates_report[-1]['full_pos_mm']:.4f}mm "
                f"mq={full_val_candidates_report[-1]['mq_pos_mm']:.4f}mm "
                f"3d={full_val_candidates_report[-1]['3d_pos_mm']:.4f}mm ({res_k['elapsed_s']:.1f}s)",
                flush=True,
            )
            if sc_k < best_full_score:
                best_full_score = sc_k
                best_full_ckpt = cp
                best_full_ep = ep_k
                final_val = res_k

        if best_full_ckpt is not None and final_val is not None:
            best_epoch = best_full_ep
            ck_win = torch.load(best_full_ckpt, map_location="cpu", weights_only=False)
            model.load_state_dict(ck_win["state_dict"], strict=True)
            save_sota_checkpoint(
                out_dir / "best_val.pt", model, model_kwargs=model_kwargs,
                extra={
                    "epoch": best_full_ep,
                    "full_val_2120_score": best_full_score,
                    "seed": int(args.seed),
                    "meta": meta_info,
                },
            )
            write_json_atomic(out_dir / "validation_full_2120.json", final_val)
            print(f"[VAL-FULL-2120 {model_name} WINNER] ep={best_full_ep} score={best_full_score:.4f}", flush=True)

    summary = {
        "model": model_name,
        "meta": meta_info,
        "n_params": n_params,
        "model_kwargs": model_kwargs,
        "seed": int(args.seed),
        "epochs": int(args.epochs),
        "episodes_per_epoch": int(args.episodes_per_epoch),
        "accum_steps": int(args.accum_steps),
        "lr": lr,
        "weight_decay": float(args.weight_decay),
        "grad_clip": grad_clip,
        "best_epoch": best_epoch,
        "best_val_fast_score": best_score,
        "full_val_candidates": full_val_candidates_report,
        "full_val_2120_selection_score": None if final_val is None else float(final_val["selection_score"]),
        "full_val_2120_metrics": None if final_val is None else {
            v: final_val["by_view"][v]["metrics"]["512"] for v in VALID_VIEWS_V10
        },
        "full_val_2120_3d_prob": None if final_val is None else final_val["by_view"][MISSING_OBS_Q_ROT_VIEW_V10].get("diag_3d_prob"),
        "history": history,
    }
    write_json_atomic(out_dir / "run_summary.json", summary)
    print(f"[DONE META-TRAIN] {model_name} summary -> {out_dir / 'run_summary.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="V10 全球顶刊 SOTA 基线调参（S1–S4）与元训练（S5–S8）统一脚本")
    parser.add_argument("--mode", choices=("tune-classical", "train-meta"), required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True, help="GER-v10 正式数据集根目录")
    parser.add_argument("--report-dir", type=Path, required=True, help="GER-v10 正式数据集审计报告目录")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "configs" / "split_manifest_v6.json")
    parser.add_argument("--workers", type=int, default=16)

    # tune-classical 参数
    parser.add_argument("--models", default="", help="逗号分隔经典 SOTA 名称，默认全部 S1–S4")
    parser.add_argument("--val-per-model", type=int, default=3, help="调参分层子集每机型台数（53×3=159）")
    parser.add_argument("--full-val-winner", action="store_true", help="调参胜出后在全量 Val-2120 上复核")
    parser.add_argument("--output-json", type=Path, default=None, help="tune-classical 输出 JSON 路径")
    parser.add_argument("--resume", action="store_true", help="跳过已完成调参的经典模型")

    # train-meta 参数
    parser.add_argument("--model", default="phys_tnp_d", choices=META_SOTA_NAMES)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--episodes-per-epoch", type=int, default=7420)
    parser.add_argument("--accum-steps", type=int, default=16)
    parser.add_argument("--lr", type=float, default=None, help="留空则自动采用原论文官方学习率")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--m-cfg-sub", type=int, default=48)
    parser.add_argument("--val-per-model-epoch", type=int, default=5, help="每轮快检每机型台数（53×5=265）")
    parser.add_argument("--top-k-full-val", type=int, default=2, help="终盘全量 Val-2120 复核 Top-K 候选数")
    parser.add_argument("--skip-full-val", action="store_true")
    parser.add_argument("--model-kwargs", default="")
    parser.add_argument("--seed", type=int, default=20261222)
    args = parser.parse_args()

    if args.mode == "tune-classical":
        if args.output_json is None:
            raise ValueError("tune-classical 模式必须指定 --output-json")
        run_tune_classical(args)
    else:
        if args.out_dir is None:
            raise ValueError("train-meta 模式必须指定 --out-dir")
        run_train_meta(args)


if __name__ == "__main__":
    main()
