"""Main-Metric Focused Simulation Evaluation Suite for PhyNet-GER (v9).

Role of the Virtual Dataset (`GER-v9-Realistic`):
  Controlled latent-truth verification that cannot be observed on real hardware:
  1. Exact multi-source decomposition accuracy (`G_pos_mm`, `E_pos_mm`, `R_pos_mm`, `G_rot_deg`,
     `E_rot_deg`, `R_rot_deg`, instance-wise `G_r2_inst`, `E_r2_inst`, `R_r2_inst`, and NRMSEs)
     on unprojected causal physical ground truth under Earth-gravity zero-mastering.
  2. Total SE(3) compensation (`pos_rmse_mm`, `pos_p95_mm`, `rot_rmse_deg`) across realistic
     known-chain regimes (`full`, `no_orientation`, `no_load`) and sample budgets (8..512).
  3. Probabilistic calibration (`pos3d_nll`, `joint6d_nll`, `cov95_pos3d`, `cov95_pose6d`) and
     pure intrinsic repeatability separation (`rep_std_ratio`, `het_spearman_rho`, `rep_cov_w2`).
  4. Realistic Industrial Hybrid Heavy-Load Calibration (`light_budget=96` + `heavy_shots` in
     `{4, 8, 16, 32}` target heavy-load points -> workspace-wide heavy-load query prediction)
     and 20-deg Buffered Spatial Generalization.
  5. 2,000x Model-Stratified Paired Bootstrap CIs against all 4 fair baselines and single-factor
     ablations.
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

import numpy as np
import torch

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ger_v6.data_v6 import RecordV6  # noqa: E402
from src.ger_v9.data_v9 import (  # noqa: E402
    ProductionV9,
    REALISTIC_VIEWS_V9,
    ReadOnlyTestDatasetV9,
    build_buffered_spatial_extrapolation_episode,
    build_hybrid_heavy_calibration_episode,
)
from src.ger_v9.metrics_v9 import (  # noqa: E402
    AUX_KEYS_V9,
    CORE_IS_SQUARED_V9,
    CORE_KEYS_V9,
    compute_validation_selection_score_v9,
    score_episode_v9,
)
from src.models.ger_v0.data import VIEWS  # noqa: E402
from src.models.ger_v0.validation import panel as make_spatial_panel  # noqa: E402


def validation_monitor_panel_v9(ds: ProductionV9, per_model: int = 8) -> list[RecordV6]:
    by_model: dict[str, list[RecordV6]] = defaultdict(list)
    for rec in ds.records("Validation"):
        by_model[rec.model].append(rec)
    out = []
    for m in sorted(by_model):
        rows = sorted(by_model[m], key=lambda r: r.directory)
        out.extend(rows[:per_model])
    return out


_EVAL_CTX_V9: dict = {}


def _init_eval_worker_v9(
    predictor_factory,
    ds_factory,
    reference: dict,
    view: str,
    budgets: tuple[int, ...],
    role_tag: int,
):
    torch.set_num_threads(1)
    _EVAL_CTX_V9["predictor"] = predictor_factory()
    _EVAL_CTX_V9["ds"] = ds_factory()
    _EVAL_CTX_V9["reference"] = reference
    _EVAL_CTX_V9["view"] = view
    _EVAL_CTX_V9["budgets"] = budgets
    _EVAL_CTX_V9["role_tag"] = role_tag


def _eval_one_record_v9(job: tuple[int, RecordV6]) -> dict:
    idx, rec = job
    ds = _EVAL_CTX_V9["ds"]
    predictor = _EVAL_CTX_V9["predictor"]
    ref = _EVAL_CTX_V9["reference"]
    view = _EVAL_CTX_V9["view"]
    budgets = _EVAL_CTX_V9["budgets"]
    role_tag = _EVAL_CTX_V9["role_tag"]

    if isinstance(ds, ProductionV9):
        grid = ds.grid(rec, observations=True)
        truth = ds.validation_labels(rec)
    else:
        grid = ds.grid(rec)
        truth = ds.test_labels(rec)

    folds = ds.episodes(rec, grid, repeats=1)
    fold_cores, fold_auxs = [], []

    for ep in folds:
        p_seed = int(np.random.SeedSequence([role_tag, idx, ep.fold]).generate_state(1)[0])
        blocks, _ = make_spatial_panel(ep.coordinates, ref["cuts"], p_seed)
        blocks_arr = np.asarray(blocks, dtype=int)

        b_cores, b_auxs = [], []
        for req in ep.public_requests(view, rec.directory, budgets=budgets):
            pred = predictor(req)
            core, aux = score_episode_v9(
                pred, ep.query, ep.configs, grid.nominal, grid.actual, truth, ref, blocks=blocks_arr
            )
            b_cores.append(core)
            b_auxs.append(np.array([aux[k] for k in AUX_KEYS_V9], dtype=np.float64))
        fold_cores.append(np.stack(b_cores, axis=0))
        fold_auxs.append(np.stack(b_auxs, axis=0))

    return {
        "directory": rec.directory,
        "model": rec.model,
        "tier": rec.tier,
        "core": 0.5 * (fold_cores[0] + fold_cores[1]),
        "aux": 0.5 * (fold_auxs[0] + fold_auxs[1]),
    }


def _aggregate_records_v9(rows: list[dict], budgets: tuple[int, ...]) -> dict:
    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)

    m_cores = np.stack([np.mean([x["core"] for x in rs], axis=0) for rs in by_model.values()], axis=0)
    m_auxs = np.stack([np.mean([x["aux"] for x in rs], axis=0) for rs in by_model.values()], axis=0)
    macro_core = m_cores.mean(axis=0)
    macro_aux = m_auxs.mean(axis=0)

    summary = {}
    for bi, b in enumerate(budgets):
        vals = np.where(CORE_IS_SQUARED_V9, np.sqrt(np.maximum(macro_core[bi], 0.0)), macro_core[bi])
        entry = {k: float(v) for k, v in zip(CORE_KEYS_V9, vals, strict=True)}
        for ai, ak in enumerate(AUX_KEYS_V9):
            entry[ak] = float(macro_aux[bi, ai])
        summary[str(b)] = entry
    return summary


def evaluate_split_v9(
    predictor_factory,
    ds_factory,
    records: list[RecordV6],
    reference: dict,
    *,
    view: str = "full",
    budgets: tuple[int, ...] = (128, 512),
    workers: int = 16,
    role_tag: int = 908,
) -> dict:
    if view not in VIEWS:
        raise ValueError(f"Unknown view: {view!r}")
    t0 = time.perf_counter()
    jobs = list(enumerate(records))
    if workers <= 1:
        _init_eval_worker_v9(predictor_factory, ds_factory, reference, view, budgets, role_tag)
        rows = [_eval_one_record_v9(j) for j in jobs]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_eval_worker_v9,
            initargs=(predictor_factory, ds_factory, reference, view, budgets, role_tag),
        ) as pool:
            rows = list(pool.map(_eval_one_record_v9, jobs, chunksize=max(1, len(jobs) // (workers * 4))))

    overall = _aggregate_records_v9(rows, budgets)

    by_tier: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_tier[r["tier"]].append(r)
    tier_summary = {t: _aggregate_records_v9(trows, budgets) for t, trows in sorted(by_tier.items())}

    by_model_rows: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_model_rows[r["model"]].append(r)
    per_model = {}
    for m, mrows in sorted(by_model_rows.items()):
        mc = np.mean([x["core"][-1] for x in mrows], axis=0)
        ma = np.mean([x["aux"][-1] for x in mrows], axis=0)
        vals = np.where(CORE_IS_SQUARED_V9, np.sqrt(np.maximum(mc, 0.0)), mc)
        per_model[m] = {
            "tier": mrows[0]["tier"],
            "n": len(mrows),
            **{k: float(v) for k, v in zip(CORE_KEYS_V9, vals, strict=True)},
            **{ak: float(ma[ai]) for ai, ak in enumerate(AUX_KEYS_V9)},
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
        "_raw_rows": rows,
    }


# ---------------------------------------------------------------------------
# Realistic Industrial Hybrid Heavy-Load Calibration & Buffered Spatial Generalization
# ---------------------------------------------------------------------------
_SPECIAL_CTX_V9: dict = {}


def _init_special_worker_v9(
    predictor_factory,
    ds_factory,
    reference: dict,
    kind: str,
    view: str,
    light_budget: int,
    heavy_shots_tuple: tuple[int, ...],
):
    torch.set_num_threads(1)
    _SPECIAL_CTX_V9["predictor"] = predictor_factory()
    _SPECIAL_CTX_V9["ds"] = ds_factory()
    _SPECIAL_CTX_V9["reference"] = reference
    _SPECIAL_CTX_V9["kind"] = kind
    _SPECIAL_CTX_V9["view"] = view
    _SPECIAL_CTX_V9["light_budget"] = int(light_budget)
    _SPECIAL_CTX_V9["heavy_shots_tuple"] = tuple(int(h) for h in heavy_shots_tuple)


def _eval_one_special_v9(rec: RecordV6) -> dict | None:
    ds = _SPECIAL_CTX_V9["ds"]
    predictor = _SPECIAL_CTX_V9["predictor"]
    ref = _SPECIAL_CTX_V9["reference"]
    kind = _SPECIAL_CTX_V9["kind"]
    view = _SPECIAL_CTX_V9["view"]
    light_budget = _SPECIAL_CTX_V9["light_budget"]
    heavy_shots_tuple = _SPECIAL_CTX_V9["heavy_shots_tuple"]

    grid = ds.grid(rec) if not isinstance(ds, ProductionV9) else ds.grid(rec, observations=True)
    truth = ds.test_labels(rec) if not isinstance(ds, ProductionV9) else ds.validation_labels(rec)

    if kind == "hybrid_heavy_calibration":
        folds = ds.episodes(rec, grid, repeats=1)
        f_cores, f_auxs = [], []
        for ep in folds:
            h_cores, h_auxs = [], []
            for h_shots in heavy_shots_tuple:
                req, q_conds, u_q = build_hybrid_heavy_calibration_episode(
                    grid, ep, view=view, light_budget=light_budget, heavy_shots=h_shots
                )
                pred = predictor(req)
                core, aux = score_episode_v9(pred, q_conds, u_q, grid.nominal, grid.actual, truth, ref)
                h_cores.append(core)
                h_auxs.append(np.array([aux[k] for k in AUX_KEYS_V9], dtype=np.float64))
            f_cores.append(np.stack(h_cores, axis=0))
            f_auxs.append(np.stack(h_auxs, axis=0))
        c_mean = 0.5 * (f_cores[0] + f_cores[1])
        a_mean = 0.5 * (f_auxs[0] + f_auxs[1])
        return {
            "directory": rec.directory,
            "model": rec.model,
            "tier": rec.tier,
            "core": c_mean,
            "aux": a_mean,
        }
    if kind == "spatial_buffered_20deg":
        built = build_buffered_spatial_extrapolation_episode(grid, view=view, budget=light_budget, gap_deg=20.0)
        if built is None:
            return None
        req, q_conds, u_q = built
        pred = predictor(req)
        c_one, aux = score_episode_v9(pred, q_conds, u_q, grid.nominal, grid.actual, truth, ref)
        a_one = np.array([aux[k] for k in AUX_KEYS_V9], dtype=np.float64)
        return {
            "directory": rec.directory,
            "model": rec.model,
            "tier": rec.tier,
            "core": c_one[None, :],
            "aux": a_one[None, :],
        }
    raise ValueError(f"Unknown special protocol kind: {kind!r}")


def evaluate_hybrid_heavy_calibration_v9(
    predictor_factory,
    ds_factory,
    records: list[RecordV6],
    reference: dict,
    *,
    view: str = "full",
    light_budget: int = 96,
    heavy_shots_tuple: tuple[int, ...] = (4, 8, 16, 32),
    workers: int = 16,
) -> dict:
    """Evaluate realistic light-sweep + few-shot target heavy-load calibration across K_heavy."""
    t0 = time.perf_counter()
    if workers <= 1:
        _init_special_worker_v9(
            predictor_factory, ds_factory, reference, "hybrid_heavy_calibration", view, light_budget, heavy_shots_tuple
        )
        raw = [_eval_one_special_v9(r) for r in records]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_special_worker_v9,
            initargs=(
                predictor_factory, ds_factory, reference, "hybrid_heavy_calibration", view, light_budget, heavy_shots_tuple
            ),
        ) as pool:
            raw = list(pool.map(_eval_one_special_v9, records, chunksize=max(1, len(records) // (workers * 4))))
    rows = [r for r in raw if r is not None]
    agg = _aggregate_records_v9(rows, heavy_shots_tuple)
    return {
        "kind": "hybrid_heavy_calibration",
        "view": view,
        "light_budget": light_budget,
        "heavy_shots": list(heavy_shots_tuple),
        "n_installations": len(rows),
        "seconds": float(time.perf_counter() - t0),
        "metrics_by_heavy_shots": agg,
        "_raw_rows": rows,
    }


def evaluate_spatial_generalization_v9(
    predictor_factory,
    ds_factory,
    records: list[RecordV6],
    reference: dict,
    *,
    view: str = "full",
    budget: int = 128,
    workers: int = 16,
) -> dict:
    """Evaluate 20-deg joint-buffered cross-subworkspace spatial generalization."""
    t0 = time.perf_counter()
    if workers <= 1:
        _init_special_worker_v9(
            predictor_factory, ds_factory, reference, "spatial_buffered_20deg", view, budget, (budget,)
        )
        raw = [_eval_one_special_v9(r) for r in records]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_special_worker_v9,
            initargs=(predictor_factory, ds_factory, reference, "spatial_buffered_20deg", view, budget, (budget,)),
        ) as pool:
            raw = list(pool.map(_eval_one_special_v9, records, chunksize=max(1, len(records) // (workers * 4))))
    rows = [r for r in raw if r is not None]
    agg = _aggregate_records_v9(rows, (budget,))[str(budget)]
    return {
        "kind": "spatial_buffered_20deg",
        "view": view,
        "budget": budget,
        "n_installations": len(rows),
        "seconds": float(time.perf_counter() - t0),
        "metrics": agg,
        "_raw_rows": rows,
    }


def paired_bootstrap_ci_v9(
    eval_a: dict,
    eval_b: dict,
    *,
    budget_index: int = -1,
    n_boot: int = 2000,
    seed: int = 20261215,
) -> dict:
    """2,000x Model-Stratified Paired Bootstrap comparing Model A minus Model B (negative = A lower)."""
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
        return np.where(CORE_IS_SQUARED_V9, np.sqrt(np.maximum(m_mean, 0.0)), m_mean)

    point_diff = _agg(a_arrs) - _agg(b_arrs)
    rng = np.random.default_rng(seed)
    boot_diffs = np.empty((n_boot, len(CORE_KEYS_V9)), dtype=np.float64)
    for it in range(n_boot):
        m_a_sum = np.zeros(len(CORE_KEYS_V9), dtype=np.float64)
        m_b_sum = np.zeros(len(CORE_KEYS_V9), dtype=np.float64)
        for m_i in range(n_m):
            k_n = len(a_arrs[m_i])
            idx = rng.integers(0, k_n, size=k_n)
            m_a_sum += a_arrs[m_i][idx].mean(axis=0)
            m_b_sum += b_arrs[m_i][idx].mean(axis=0)
        va = np.where(CORE_IS_SQUARED_V9, np.sqrt(np.maximum(m_a_sum / n_m, 0.0)), m_a_sum / n_m)
        vb = np.where(CORE_IS_SQUARED_V9, np.sqrt(np.maximum(m_b_sum / n_m, 0.0)), m_b_sum / n_m)
        boot_diffs[it] = va - vb

    out = {}
    for k_i, key in enumerate(CORE_KEYS_V9):
        lo, hi = np.quantile(boot_diffs[:, k_i], [0.025, 0.975])
        out[key] = {
            "diff": float(point_diff[k_i]),
            "ci95_lo": float(lo),
            "ci95_hi": float(hi),
            "prob_A_lower": float(np.mean(boot_diffs[:, k_i] < 0.0)),
        }
    return out


def strip_raw_rows_v9(eval_dict: dict) -> dict:
    return {k: v for k, v in eval_dict.items() if k != "_raw_rows"}


__all__ = [
    "REALISTIC_VIEWS_V9",
    "compute_validation_selection_score_v9",
    "evaluate_hybrid_heavy_calibration_v9",
    "evaluate_spatial_generalization_v9",
    "evaluate_split_v9",
    "paired_bootstrap_ci_v9",
    "strip_raw_rows_v9",
    "validation_monitor_panel_v9",
]
