"""Unified Multiprocess Evaluator & Model-Stratified Paired Bootstrap for GER-v6.

Handles:
- Validation monitoring (424-install fast stratified panel) and full Validation (2,120 installs)
- Strictly separated read-only Test-ID (1,060 installs) and Test-OOD (2,400 installs)
- Per-tier (Tier 1..4) and per-model breakdown + 2,000x Model-Stratified Paired Bootstrap 95% CIs
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys
import time

import numpy as np
import torch

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ger_v6.data_v6 import (  # noqa: E402
    ProductionV6,
    ReadOnlyTestDatasetV6,
    RecordV6,
)
from src.ger_v6.metrics_v6 import (  # noqa: E402
    UNIFIED_CORE_KEYS,
    UNIFIED_IS_SQUARED,
    score_unified_episode_v6,
)
from src.models.ger_v0.data import VIEWS  # noqa: E402
from src.models.ger_v0.public import BUDGETS  # noqa: E402
from src.models.ger_v0.validation import panel as make_spatial_panel  # noqa: E402


def validation_monitor_panel_v6(ds: ProductionV6, per_model: int = 8) -> list[RecordV6]:
    """Deterministic model-stratified Validation monitor subset (53 models x 8 = 424 installs)."""
    by_model: dict[str, list[RecordV6]] = defaultdict(list)
    for rec in ds.records("Validation"):
        by_model[rec.model].append(rec)
    out = []
    for m in sorted(by_model):
        rows = sorted(by_model[m], key=lambda r: r.directory)
        out.extend(rows[:per_model])
    return out


_EVAL_CTX: dict = {}


def _init_eval_worker(
    predictor_factory, ds_factory, reference: dict, view: str, budgets: tuple[int, ...], role_tag: int, repeats: int = 1
):
    torch.set_num_threads(1)
    _EVAL_CTX["predictor"] = predictor_factory()
    _EVAL_CTX["ds"] = ds_factory()
    _EVAL_CTX["reference"] = reference
    _EVAL_CTX["view"] = view
    _EVAL_CTX["budgets"] = budgets
    _EVAL_CTX["role_tag"] = role_tag
    _EVAL_CTX["repeats"] = int(repeats)


def _eval_one_record(job: tuple[int, RecordV6]) -> dict:
    idx, rec = job
    ds = _EVAL_CTX["ds"]
    predictor = _EVAL_CTX["predictor"]
    ref = _EVAL_CTX["reference"]
    view = _EVAL_CTX["view"]
    budgets = _EVAL_CTX["budgets"]
    role_tag = _EVAL_CTX["role_tag"]

    if isinstance(ds, ProductionV6):
        grid = ds.grid(rec, observations=True)
        truth = ds.validation_labels(rec)
    else:
        grid = ds.grid(rec)
        truth = ds.test_labels(rec)

    folds = ds.episodes(rec, grid, repeats=_EVAL_CTX.get("repeats", 1))
    fold_cores = []
    fold_covs = []
    fold_jcovs = []

    for ep in folds:
        p_seed = int(np.random.SeedSequence([role_tag, idx, ep.fold]).generate_state(1)[0])
        blocks, _ = make_spatial_panel(ep.coordinates, ref["cuts"], p_seed)
        blocks_arr = np.asarray(blocks, dtype=int)

        b_cores = []
        b_covs = []
        b_jcovs = []
        for req in ep.public_requests(view, rec.directory, budgets=budgets):
            pred = predictor(req)
            core, aux = score_unified_episode_v6(
                pred, ep.query, ep.configs, grid.nominal, grid.actual, truth, ref,
                blocks=blocks_arr, rng_seed=p_seed,
            )
            b_cores.append(core)
            b_covs.append(aux["coverage"])
            b_jcovs.append(aux["joint_coverage"])
        fold_cores.append(np.stack(b_cores, axis=0))
        fold_covs.append(np.stack(b_covs, axis=0))
        fold_jcovs.append(np.stack(b_jcovs, axis=0))

    return {
        "directory": rec.directory,
        "model": rec.model,
        "tier": rec.tier,
        "core": 0.5 * (fold_cores[0] + fold_cores[1]),        # (B, 14)
        "coverage": 0.5 * (fold_covs[0] + fold_covs[1]),      # (B, 3)
        "joint_coverage": 0.5 * (fold_jcovs[0] + fold_jcovs[1]),  # (B, 3)
    }


def _aggregate_records(rows: list[dict], budgets: tuple[int, ...]) -> dict:
    """Model-stratified macro aggregation (mean over installs per model, then mean over models, then sqrt)."""
    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)

    m_cores = np.stack([np.mean([x["core"] for x in rs], axis=0) for rs in by_model.values()], axis=0)
    m_covs = np.stack([np.mean([x["coverage"] for x in rs], axis=0) for rs in by_model.values()], axis=0)
    m_jcovs = np.stack([np.mean([x["joint_coverage"] for x in rs], axis=0) for rs in by_model.values()], axis=0)

    macro_core = m_cores.mean(axis=0)    # (B, 14)
    macro_cov = m_covs.mean(axis=0)      # (B, 3)
    macro_jcov = m_jcovs.mean(axis=0)    # (B, 3)

    summary = {}
    for bi, b in enumerate(budgets):
        vals = np.where(UNIFIED_IS_SQUARED, np.sqrt(np.maximum(macro_core[bi], 0.0)), macro_core[bi])
        entry = {k: float(v) for k, v in zip(UNIFIED_CORE_KEYS, vals, strict=True)}
        entry["cov50"] = float(macro_cov[bi, 0])
        entry["cov80"] = float(macro_cov[bi, 1])
        entry["cov95"] = float(macro_cov[bi, 2])
        entry["joint_cov95"] = float(macro_jcov[bi, 2])
        summary[str(b)] = entry
    return summary


def evaluate_split_v6(
    predictor_factory,
    ds_factory,
    records: list[RecordV6],
    reference: dict,
    *,
    view: str = "full",
    budgets: tuple[int, ...] = (512,),
    workers: int = 16,
    role_tag: int = 731,
    repeats: int = 1,
) -> dict:
    """Evaluate a predictor over a list of Validation or Test records in parallel."""
    if view not in VIEWS:
        raise ValueError(f"Unknown view: {view!r}")
    t0 = time.perf_counter()
    jobs = list(enumerate(records))
    if workers <= 1:
        _init_eval_worker(predictor_factory, ds_factory, reference, view, budgets, role_tag, repeats)
        rows = [_eval_one_record(j) for j in jobs]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_eval_worker,
            initargs=(predictor_factory, ds_factory, reference, view, budgets, role_tag, repeats),
        ) as pool:
            rows = list(pool.map(_eval_one_record, jobs, chunksize=max(1, len(jobs) // (workers * 4))))

    overall = _aggregate_records(rows, budgets)

    # Per-tier breakdown
    by_tier: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_tier[r["tier"]].append(r)
    tier_summary = {t: _aggregate_records(trows, budgets) for t, trows in sorted(by_tier.items())}

    # Per-model compact table (at the largest budget) for audit & paired bootstrap
    by_model_rows: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_model_rows[r["model"]].append(r)
    per_model = {}
    for m, mrows in sorted(by_model_rows.items()):
        mc = np.mean([x["core"][-1] for x in mrows], axis=0)
        vals = np.where(UNIFIED_IS_SQUARED, np.sqrt(np.maximum(mc, 0.0)), mc)
        per_model[m] = {
            "tier": mrows[0]["tier"],
            "n": len(mrows),
            "core_raw_last": mc.tolist(),
            **{k: float(v) for k, v in zip(UNIFIED_CORE_KEYS, vals, strict=True)},
        }

    return {
        "view": view,
        "budgets": list(budgets),
        "n_installations": len(rows),
        "n_models": len(by_model_rows),
        "seconds": float(time.perf_counter() - t0),
        "metrics": overall,
        "by_tier": tier_summary,
        "per_model": per_model,
        # Raw installation arrays for exact paired bootstrap (stripped before writing JSON)
        "_raw_rows": rows,
    }


def paired_bootstrap_ci_v6(
    eval_a: dict,
    eval_b: dict,
    *,
    budget_index: int = -1,
    n_boot: int = 2000,
    seed: int = 20261210,
) -> dict:
    """2,000x Model-Stratified Paired Bootstrap comparing Model A minus Model B (negative = A better)."""
    rows_a = {r["directory"]: r for r in eval_a["_raw_rows"]}
    rows_b = {r["directory"]: r for r in eval_b["_raw_rows"]}
    common = sorted(set(rows_a) & set(rows_b))
    if len(common) != len(rows_a) or len(common) != len(rows_b):
        raise ValueError("Paired bootstrap requires identical installation sets")

    by_model: dict[str, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
    for d in common:
        ra, rb = rows_a[d], rows_b[d]
        by_model[ra["model"]].append((ra["core"][budget_index], rb["core"][budget_index]))

    models = sorted(by_model)
    n_m = len(models)
    a_arrs = [np.stack([p[0] for p in by_model[m]], axis=0) for m in models]
    b_arrs = [np.stack([p[1] for p in by_model[m]], axis=0) for m in models]

    def _agg(arr_list):
        m_mean = np.mean([arr.mean(axis=0) for arr in arr_list], axis=0)
        return np.where(UNIFIED_IS_SQUARED, np.sqrt(np.maximum(m_mean, 0.0)), m_mean)

    point_diff = _agg(a_arrs) - _agg(b_arrs)
    rng = np.random.default_rng(seed)
    boot_diffs = np.empty((n_boot, len(UNIFIED_CORE_KEYS)), dtype=np.float64)
    for it in range(n_boot):
        m_a_sum = np.zeros(len(UNIFIED_CORE_KEYS), dtype=np.float64)
        m_b_sum = np.zeros(len(UNIFIED_CORE_KEYS), dtype=np.float64)
        for m_i in range(n_m):
            k_n = len(a_arrs[m_i])
            idx = rng.integers(0, k_n, size=k_n)
            m_a_sum += a_arrs[m_i][idx].mean(axis=0)
            m_b_sum += b_arrs[m_i][idx].mean(axis=0)
        va = np.where(UNIFIED_IS_SQUARED, np.sqrt(np.maximum(m_a_sum / n_m, 0.0)), m_a_sum / n_m)
        vb = np.where(UNIFIED_IS_SQUARED, np.sqrt(np.maximum(m_b_sum / n_m, 0.0)), m_b_sum / n_m)
        boot_diffs[it] = va - vb

    out = {}
    for k_i, key in enumerate(UNIFIED_CORE_KEYS):
        lo, hi = np.quantile(boot_diffs[:, k_i], [0.025, 0.975])
        p_win = float(np.mean(boot_diffs[:, k_i] < 0.0))
        out[key] = {
            "diff": float(point_diff[k_i]),
            "ci95_lo": float(lo),
            "ci95_hi": float(hi),
            "prob_A_better": p_win,
        }
    return out


def strip_raw_rows(eval_dict: dict) -> dict:
    return {k: v for k, v in eval_dict.items() if k != "_raw_rows"}


def fmt_v6_row(m: dict) -> str:
    return (
        f"G_t={m['G_t']:.4f} G_r={m['G_r']:.4f} E_t={m['E_t']:.4f} E_r={m['E_r']:.4f} | "
        f"pos={m['position_mm']:.4f}mm rot={m['rotation_deg']:.4f}deg | "
        f"Rm_t={m['R_mean_t']:.4f} mNLL={m['marginal_nll']:.4f} jNLL={m['joint_nll']:.4f} "
        f"cov95={m['cov95']:.3f} KL={m['field_kl']:.4f} W2={m['field_w2']:.4f}"
    )
