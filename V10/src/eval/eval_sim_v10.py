"""V10 虚拟数据集黑盒评估流水线（Validation 选模 + Test-ID / Test-OOD 全 7 档预算）。

严格遵循 `V10/docs/01_实验设计与测评指标体系规划.md` 第二章：
1. 唯一合法的 10 个核心指标，零冗余指标。
2. 所有阶段支持集与待预测集严格在同一工作空间、同一工况分布内随机划分（零跨空间外推）。
3. Validation 固定 b=512 选模；Test-ID（1,060 台）与 Test-OOD（2,400 台）评测
   b ∈ {8, 16, 32, 64, 128, 256, 512} 共 7 档支持集预算，按机型等权宏平均汇总。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time
from typing import Callable

import numpy as np

V10_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = V10_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from V10.src.dataset.loader import (  # noqa: E402
    FULL_VIEW_V10,
    MISSING_OBS_Q_ROT_VIEW_V10,
    MISSING_OBS_Q_VIEW_V10,
    ProductionV10,
    RecordV6,
    SIM_BUDGETS_V10,
    SIM_MISSING_TEST_BUDGET_V10,
    VALID_VIEWS_V10,
    VAL_SELECTION_BUDGET_V10,
    build_request_v10,
    load_obs_q_grid_v10,
    normalize_view_v10,
    to_legacy_episode_view_v10,
)
from V10.src.metrics.metrics_v10 import (  # noqa: E402
    compute_validation_selection_score_v10,
    finalize_sim_metrics_v10,
    score_sim_episode_v10,
)

_SIM_WORKER_CTX: dict = {}


def _init_sim_worker_v10(
    predictor_factory: Callable,
    ds_factory: Callable,
    view: str,
    budgets: tuple[int, ...],
) -> None:
    _SIM_WORKER_CTX["predictor"] = predictor_factory()
    _SIM_WORKER_CTX["ds"] = ds_factory()
    _SIM_WORKER_CTX["view"] = view
    _SIM_WORKER_CTX["budgets"] = budgets


def _eval_one_sim_record_v10(rec: RecordV6) -> dict:
    ds = _SIM_WORKER_CTX["ds"]
    predictor = _SIM_WORKER_CTX["predictor"]
    view = _SIM_WORKER_CTX["view"]
    budgets = _SIM_WORKER_CTX["budgets"]

    if isinstance(ds, ProductionV10):
        grid = ds.grid(rec, observations=True)
        truth = ds.validation_labels(rec)
    else:
        grid = ds.grid(rec)
        truth = ds.test_labels(rec)

    obs_q_grid = load_obs_q_grid_v10(ds.root, rec) if view == FULL_VIEW_V10 else None
    folds = ds.episodes(rec, grid, repeats=1)
    legacy_view = to_legacy_episode_view_v10(view)
    fold_vecs = []
    for ep in folds:
        b_vecs = []
        for req in ep.public_requests(legacy_view, rec.directory, budgets=budgets):
            obs_q_sup = None
            if obs_q_grid is not None:
                triples = ep.support[: req.support_budget]
                obs_q_sup = obs_q_grid[triples[:, 0], triples[:, 1], triples[:, 2]].copy()
            req_v10 = build_request_v10(req, view=view, obs_q_sup=obs_q_sup)
            pred = predictor(req_v10)
            vec = score_sim_episode_v10(
                pred,
                ep.query,
                ep.configs,
                grid.nominal,
                grid.actual,
                truth,
            )
            b_vecs.append(vec)
        fold_vecs.append(np.stack(b_vecs, axis=0))  # (B, 10)

    return {
        "directory": rec.directory,
        "model": rec.model,
        "tier": rec.tier,
        "vec": np.mean(fold_vecs, axis=0),  # (B, 10)
    }


def _aggregate_sim_rows_v10(rows: list[dict], budgets: tuple[int, ...]) -> dict[str, dict[str, float]]:
    """按机型等权宏平均汇总各支持集预算下的 10 项核心指标。"""
    by_model: dict[str, list[np.ndarray]] = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r["vec"])
    model_means = np.stack([np.mean(vs, axis=0) for vs in by_model.values()], axis=0)  # (N_m, B, 10)
    macro_raw = model_means.mean(axis=0)  # (B, 10)
    return {
        str(b): finalize_sim_metrics_v10(macro_raw[bi])
        for bi, b in enumerate(budgets)
    }


def evaluate_sim_split_v10(
    predictor_factory: Callable,
    ds_factory: Callable,
    records: list[RecordV6],
    *,
    view: str = "full",
    budgets: tuple[int, ...] = SIM_BUDGETS_V10,
    workers: int = 8,
) -> dict:
    """在指定虚拟集划分（Validation / Test-ID / Test-OOD）上运行 V10 10 项指标评测。"""
    view = normalize_view_v10(view)
    started = time.perf_counter()

    if workers <= 1:
        _init_sim_worker_v10(predictor_factory, ds_factory, view, budgets)
        rows = [_eval_one_sim_record_v10(r) for r in records]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_sim_worker_v10,
            initargs=(predictor_factory, ds_factory, view, budgets),
        ) as pool:
            chunk = max(1, len(records) // (workers * 4))
            rows = list(pool.map(_eval_one_sim_record_v10, records, chunksize=chunk))

    overall = _aggregate_sim_rows_v10(rows, budgets)

    by_tier: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_tier[r["tier"]].append(r)
    tier_summary = {t: _aggregate_sim_rows_v10(trows, budgets) for t, trows in sorted(by_tier.items())}

    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)
    per_model = {}
    for m, mrows in sorted(by_model.items()):
        m_raw = np.mean([x["vec"][-1] for x in mrows], axis=0)
        per_model[m] = {
            "tier": mrows[0]["tier"],
            "n_installations": len(mrows),
            "budget": int(budgets[-1]),
            **finalize_sim_metrics_v10(m_raw),
        }

    return {
        "view": view,
        "budgets": [int(b) for b in budgets],
        "n_installations": len(rows),
        "n_models": len(per_model),
        "metrics": overall,
        "by_tier": tier_summary,
        "per_model": per_model,
        "elapsed_s": float(time.perf_counter() - started),
    }


def evaluate_validation_selection_v10(
    predictor_factory: Callable,
    ds_factory: Callable,
    records: list[RecordV6],
    *,
    views: tuple[str, ...] = VALID_VIEWS_V10,
    workers: int = 8,
) -> dict:
    """在 Validation 集上固定 b=512 评估两档合法视图（full + missing_obs）并计算 V10 选模综合评分。"""
    by_view: dict[str, dict] = {}
    for view in views:
        nv = normalize_view_v10(view)
        by_view[nv] = evaluate_sim_split_v10(
            predictor_factory,
            ds_factory,
            records,
            view=nv,
            budgets=(VAL_SELECTION_BUDGET_V10,),
            workers=workers,
        )
    sel_score = compute_validation_selection_score_v10(by_view, budget=str(VAL_SELECTION_BUDGET_V10))
    return {
        "budget": VAL_SELECTION_BUDGET_V10,
        "selection_score": sel_score,
        "by_view": by_view,
    }


def evaluate_sim_test_suite_v10(
    predictor_factory: Callable,
    ds_factory: Callable,
    records: list[RecordV6],
    *,
    budgets: tuple[int, ...] = SIM_BUDGETS_V10,
    missing_budget: int = SIM_MISSING_TEST_BUDGET_V10,
    workers: int = 8,
) -> dict:
    """运行 V10 虚拟测试集完整双板块评测（遵循阶段一规划第 2.3 节）：

    1. 多支持集预算样本效率测试：全量输入 (`full`) 下评估 `b ∈ {8, 16, 32, 64, 128, 256, 512}`；
    2. 固定 `b = 512` 下的输入完整性三组对照测试：
       - `full`：全量输入测试（实测 3D 位置 + 实测 3D 姿态 + 实测关节角）；
       - `missing_obs_q`：实测信息缺失测试 A — 仅缺失实测关节角（保留实测 3D 姿态，对标 6D 真机）；
       - `missing_obs_q_rot`：实测信息缺失测试 B — 实测关节角与实测 3D 姿态双缺失（对标 3D 单靶球真机）。
    """
    full_res = evaluate_sim_split_v10(
        predictor_factory,
        ds_factory,
        records,
        view=FULL_VIEW_V10,
        budgets=budgets,
        workers=workers,
    )
    miss_q_res = evaluate_sim_split_v10(
        predictor_factory,
        ds_factory,
        records,
        view=MISSING_OBS_Q_VIEW_V10,
        budgets=(int(missing_budget),),
        workers=workers,
    )
    miss_q_rot_res = evaluate_sim_split_v10(
        predictor_factory,
        ds_factory,
        records,
        view=MISSING_OBS_Q_ROT_VIEW_V10,
        budgets=(int(missing_budget),),
        workers=workers,
    )
    b_key = str(int(missing_budget))
    full_b512 = full_res["metrics"].get(b_key)
    if full_b512 is None:
        full_b512 = evaluate_sim_split_v10(
            predictor_factory,
            ds_factory,
            records,
            view=FULL_VIEW_V10,
            budgets=(int(missing_budget),),
            workers=workers,
        )["metrics"][b_key]
    return {
        "full_budget_curve": full_res,
        "b512_completeness_comparison": {
            "budget": int(missing_budget),
            "full": full_b512,
            "missing_obs_q": miss_q_res["metrics"][b_key],
            "missing_obs_q_rot": miss_q_rot_res["metrics"][b_key],
        },
        "missing_obs_q_detail": miss_q_res,
        "missing_obs_q_rot_detail": miss_q_rot_res,
    }
