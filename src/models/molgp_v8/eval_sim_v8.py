"""Objective Simulation Evaluation, Extrapolation Benchmarks & Single-Factor Bootstrap for MO-LGP (v8).

Evaluates:
1. Validation monitoring (424 stratified installs) & full Validation (2,120 installs) model selection.
2. Frozen Test-ID (1,060) & Test-OOD (2,400) across ALL 5 views with full 19 core + 6 aux metrics
   (exposing all 6 physical mm/deg & dimensionless NRMSE components, 3D/6D Mahalanobis cov95, and
   pure aleatoric repeatability ratio/W2).
3. Dedicated Extrapolation Protocols (Light-Load -> Unseen Heavy-Load & 20-deg Buffered Spatial Gap).
4. Zero-training analytical physical rulers (`PhysLS_v8`, `PhysGP_v8`) & 2,000x Paired Bootstrap CIs.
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

from src.ger_v6.data_v6 import RecordV6, UnifiedRequestV6  # noqa: E402
from src.ger_v8.data_v8 import (  # noqa: E402
    ProductionV8,
    ReadOnlyTestDatasetV8,
    build_buffered_spatial_extrapolation_episode,
    build_payload_extrapolation_episode,
)
from src.ger_v8.metrics_v8 import (  # noqa: E402
    AUX_KEYS_V8,
    CORE_IS_SQUARED_V8,
    CORE_KEYS_V8,
    PredictionV8,
    score_episode_v8,
)
from src.models.ger_phyj_v6.baselines_extra_v6 import PhysLSBaselineV6  # noqa: E402
from src.models.ger_phyj_v6.priors_v6 import PhysBaselineV6, V0BaselineV6  # noqa: E402
from src.models.ger_v0.data import VIEWS  # noqa: E402
from src.models.ger_v0.public import BUDGETS  # noqa: E402
from src.models.ger_v0.validation import panel as make_spatial_panel  # noqa: E402


class AnalyticalRulerAdapterV8:
    """Wrap zero-training analytical rulers (PhysLS / PhysGP) into the PredictionV8 contract."""

    def __init__(self, kind: str, anchor_path: Path):
        self.kind = kind
        with np.load(anchor_path, allow_pickle=False) as d:
            arr_sd = np.maximum(d["r_arrival_sd"].astype(np.float64), 1e-5)
            v0_stub_needed = "v0_rx_mean" not in d.files
        if v0_stub_needed:
            # Ensure standalone v8 anchor npz works with legacy analytical fallback if chainless
            self._arr_var = arr_sd ** 2
        else:
            self._arr_var = arr_sd ** 2

        self._anchor_path = Path(anchor_path)
        self._base = self._build_impl()

    def _build_impl(self):
        with np.load(self._anchor_path, allow_pickle=False) as d:
            has_v0 = "v0_rx_mean" in d.files
        if not has_v0:
            # Synthesize zero V0 fallback tensors in temporary dict-compatible npz if needed
            tmp = self._anchor_path.parent / "phys_anchor_v8_with_v0stub.npz"
            if not tmp.exists():
                with np.load(self._anchor_path, allow_pickle=False) as d:
                    payload = {k: d[k] for k in d.files}
                payload["v0_rx_mean"] = np.zeros(35, dtype=np.float64)
                payload["v0_rx_sd"] = np.ones(35, dtype=np.float64)
                payload["v0_w_g"] = np.zeros((35, 6), dtype=np.float64)
                payload["v0_b_g"] = np.zeros(6, dtype=np.float64)
                payload["v0_w_e"] = np.zeros((35, 6), dtype=np.float64)
                payload["v0_b_e"] = np.zeros(6, dtype=np.float64)
                np.savez_compressed(tmp, **payload)
            use_p = tmp
        else:
            use_p = self._anchor_path

        if self.kind == "PhysLS":
            return PhysLSBaselineV6(use_p)
        if self.kind == "PhysGP":
            return PhysBaselineV6(use_p)
        if self.kind == "V0":
            return V0BaselineV6(use_p)
        raise ValueError(f"Unknown analytical ruler: {self.kind!r}")

    def __call__(self, req: UnifiedRequestV6) -> PredictionV8:
        u6 = self._base(req)
        m_cfg = len(req.query_q)
        rep_cov = np.broadcast_to(np.diag(self._arr_var), (m_cfg, 6, 6)).copy()
        return PredictionV8(
            g_hat=u6.g_hat,
            e_hat=u6.e_hat,
            y_hat=u6.y_hat,
            config_indices=u6.config_indices,
            r_mean=u6.r_mean,
            pred_cov=u6.r_marginal_cov,
            rep_cov=rep_cov,
            block_covariance_fn=u6.block_covariance_fn,
        )


def validation_monitor_panel_v8(ds: ProductionV8, per_model: int = 8) -> list[RecordV6]:
    by_model: dict[str, list[RecordV6]] = defaultdict(list)
    for rec in ds.records("Validation"):
        by_model[rec.model].append(rec)
    out = []
    for m in sorted(by_model):
        rows = sorted(by_model[m], key=lambda r: r.directory)
        out.extend(rows[:per_model])
    return out


_EVAL_CTX_V8: dict = {}


def _init_eval_worker_v8(predictor_factory, ds_factory, reference: dict, view: str, budgets: tuple[int, ...], role_tag: int):
    torch.set_num_threads(1)
    _EVAL_CTX_V8["predictor"] = predictor_factory()
    _EVAL_CTX_V8["ds"] = ds_factory()
    _EVAL_CTX_V8["reference"] = reference
    _EVAL_CTX_V8["view"] = view
    _EVAL_CTX_V8["budgets"] = budgets
    _EVAL_CTX_V8["role_tag"] = role_tag


def _eval_one_record_v8(job: tuple[int, RecordV6]) -> dict:
    idx, rec = job
    ds = _EVAL_CTX_V8["ds"]
    predictor = _EVAL_CTX_V8["predictor"]
    ref = _EVAL_CTX_V8["reference"]
    view = _EVAL_CTX_V8["view"]
    budgets = _EVAL_CTX_V8["budgets"]
    role_tag = _EVAL_CTX_V8["role_tag"]

    if isinstance(ds, ProductionV8):
        grid = ds.grid(rec, observations=True)
        truth = ds.validation_labels(rec)
    else:
        grid = ds.grid(rec)
        truth = ds.test_labels(rec)

    folds = ds.episodes(rec, grid, repeats=1)
    fold_cores = []
    fold_auxs = []

    for ep in folds:
        p_seed = int(np.random.SeedSequence([role_tag, idx, ep.fold]).generate_state(1)[0])
        blocks, _ = make_spatial_panel(ep.coordinates, ref["cuts"], p_seed)
        blocks_arr = np.asarray(blocks, dtype=int)

        b_cores, b_auxs = [], []
        for req in ep.public_requests(view, rec.directory, budgets=budgets):
            pred = predictor(req)
            core, aux = score_episode_v8(
                pred, ep.query, ep.configs, grid.nominal, grid.actual, truth, ref, blocks=blocks_arr
            )
            b_cores.append(core)
            b_auxs.append(np.array([aux[k] for k in AUX_KEYS_V8], dtype=np.float64))
        fold_cores.append(np.stack(b_cores, axis=0))
        fold_auxs.append(np.stack(b_auxs, axis=0))

    return {
        "directory": rec.directory,
        "model": rec.model,
        "tier": rec.tier,
        "core": 0.5 * (fold_cores[0] + fold_cores[1]),
        "aux": 0.5 * (fold_auxs[0] + fold_auxs[1]),
    }


def _aggregate_records_v8(rows: list[dict], budgets: tuple[int, ...]) -> dict:
    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)

    m_cores = np.stack([np.mean([x["core"] for x in rs], axis=0) for rs in by_model.values()], axis=0)
    m_auxs = np.stack([np.mean([x["aux"] for x in rs], axis=0) for rs in by_model.values()], axis=0)
    macro_core = m_cores.mean(axis=0)
    macro_aux = m_auxs.mean(axis=0)

    summary = {}
    for bi, b in enumerate(budgets):
        vals = np.where(CORE_IS_SQUARED_V8, np.sqrt(np.maximum(macro_core[bi], 0.0)), macro_core[bi])
        entry = {k: float(v) for k, v in zip(CORE_KEYS_V8, vals, strict=True)}
        for ai, ak in enumerate(AUX_KEYS_V8):
            entry[ak] = float(macro_aux[bi, ai])
        summary[str(b)] = entry
    return summary


def evaluate_split_v8(
    predictor_factory,
    ds_factory,
    records: list[RecordV6],
    reference: dict,
    *,
    view: str = "full",
    budgets: tuple[int, ...] = (512,),
    workers: int = 16,
    role_tag: int = 808,
) -> dict:
    if view not in VIEWS:
        raise ValueError(f"Unknown view: {view!r}")
    t0 = time.perf_counter()
    jobs = list(enumerate(records))
    if workers <= 1:
        _init_eval_worker_v8(predictor_factory, ds_factory, reference, view, budgets, role_tag)
        rows = [_eval_one_record_v8(j) for j in jobs]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_eval_worker_v8,
            initargs=(predictor_factory, ds_factory, reference, view, budgets, role_tag),
        ) as pool:
            rows = list(pool.map(_eval_one_record_v8, jobs, chunksize=max(1, len(jobs) // (workers * 4))))

    overall = _aggregate_records_v8(rows, budgets)

    by_tier: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_tier[r["tier"]].append(r)
    tier_summary = {t: _aggregate_records_v8(trows, budgets) for t, trows in sorted(by_tier.items())}

    by_model_rows: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_model_rows[r["model"]].append(r)
    per_model = {}
    for m, mrows in sorted(by_model_rows.items()):
        mc = np.mean([x["core"][-1] for x in mrows], axis=0)
        ma = np.mean([x["aux"][-1] for x in mrows], axis=0)
        vals = np.where(CORE_IS_SQUARED_V8, np.sqrt(np.maximum(mc, 0.0)), mc)
        per_model[m] = {
            "tier": mrows[0]["tier"],
            "n": len(mrows),
            **{k: float(v) for k, v in zip(CORE_KEYS_V8, vals, strict=True)},
            **{ak: float(ma[ai]) for ai, ak in enumerate(AUX_KEYS_V8)},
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
# Dedicated Cross-Regime Extrapolation Evaluator (Payload & Buffered Spatial)
# ---------------------------------------------------------------------------
_EXTRAP_CTX_V8: dict = {}


def _init_extrap_worker_v8(predictor_factory, ds_factory, reference: dict, kind: str, view: str, budget: int):
    torch.set_num_threads(1)
    _EXTRAP_CTX_V8["predictor"] = predictor_factory()
    _EXTRAP_CTX_V8["ds"] = ds_factory()
    _EXTRAP_CTX_V8["reference"] = reference
    _EXTRAP_CTX_V8["kind"] = kind
    _EXTRAP_CTX_V8["view"] = view
    _EXTRAP_CTX_V8["budget"] = int(budget)


def _eval_one_extrap_v8(rec: RecordV6) -> dict | None:
    ds = _EXTRAP_CTX_V8["ds"]
    predictor = _EXTRAP_CTX_V8["predictor"]
    ref = _EXTRAP_CTX_V8["reference"]
    kind = _EXTRAP_CTX_V8["kind"]
    view = _EXTRAP_CTX_V8["view"]
    budget = _EXTRAP_CTX_V8["budget"]

    grid = ds.grid(rec) if not isinstance(ds, ProductionV8) else ds.grid(rec, observations=True)
    truth = ds.test_labels(rec) if not isinstance(ds, ProductionV8) else ds.validation_labels(rec)

    if kind == "payload_light_to_heavy":
        folds = ds.episodes(rec, grid, repeats=1)
        f_cores, f_auxs = [], []
        for ep in folds:
            req, q_conds, u_q = build_payload_extrapolation_episode(grid, ep, view=view, budget=budget)
            pred = predictor(req)
            core, aux = score_episode_v8(pred, q_conds, u_q, grid.nominal, grid.actual, truth, ref)
            f_cores.append(core)
            f_auxs.append(np.array([aux[k] for k in AUX_KEYS_V8], dtype=np.float64))
        c_mean = 0.5 * (f_cores[0] + f_cores[1])
        a_mean = 0.5 * (f_auxs[0] + f_auxs[1])
    elif kind == "spatial_buffered_20deg":
        built = build_buffered_spatial_extrapolation_episode(grid, view=view, budget=budget, gap_deg=20.0)
        if built is None:
            return None
        req, q_conds, u_q = built
        pred = predictor(req)
        c_mean, aux = score_episode_v8(pred, q_conds, u_q, grid.nominal, grid.actual, truth, ref)
        a_mean = np.array([aux[k] for k in AUX_KEYS_V8], dtype=np.float64)
    else:
        raise ValueError(f"Unknown extrapolation kind: {kind!r}")

    return {
        "directory": rec.directory,
        "model": rec.model,
        "tier": rec.tier,
        "core": c_mean[None, :],
        "aux": a_mean[None, :],
    }


def evaluate_extrapolation_v8(
    predictor_factory,
    ds_factory,
    records: list[RecordV6],
    reference: dict,
    *,
    kind: str = "payload_light_to_heavy",
    view: str = "full",
    budget: int = 128,
    workers: int = 16,
) -> dict:
    t0 = time.perf_counter()
    if workers <= 1:
        _init_extrap_worker_v8(predictor_factory, ds_factory, reference, kind, view, budget)
        raw = [_eval_one_extrap_v8(r) for r in records]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_extrap_worker_v8,
            initargs=(predictor_factory, ds_factory, reference, kind, view, budget),
        ) as pool:
            raw = list(pool.map(_eval_one_extrap_v8, records, chunksize=max(1, len(records) // (workers * 4))))
    rows = [r for r in raw if r is not None]
    agg = _aggregate_records_v8(rows, (budget,))[str(budget)]
    return {
        "kind": kind,
        "view": view,
        "budget": budget,
        "n_installations": len(rows),
        "seconds": float(time.perf_counter() - t0),
        "metrics": agg,
        "_raw_rows": rows,
    }


def compute_validation_selection_score_v8(val_by_view: dict[str, dict], budget: str = "128") -> float:
    """Objective multi-view Validation selection score combining decomposition, compensation, NLL, and aleatoric match."""
    weights = {"full": 0.35, "no_orientation": 0.25, "no_load": 0.15, "no_physical": 0.15, "native": 0.10}
    score = 0.0
    for view, w in weights.items():
        if view not in val_by_view:
            continue
        m = val_by_view[view]["metrics"][budget]
        decomp = m["G_nrmse_t"] + 0.5 * m["G_nrmse_r"] + m["E_nrmse_t"] + 0.5 * m["E_nrmse_r"] + 0.4 * m["R_nrmse_t"] + 0.4 * m["R_nrmse_r"]
        nll = m["pos3d_nll"] if view == "no_orientation" else m["joint6d_nll"]
        rep_pen = 0.5 * m["rep_cov_w2"] + 0.3 * abs(m["rep_std_ratio"] - 1.0)
        score += w * (decomp + 0.5 * nll + rep_pen)
    return float(score)


def paired_bootstrap_ci_v8(
    eval_a: dict,
    eval_b: dict,
    *,
    budget_index: int = -1,
    n_boot: int = 2000,
    seed: int = 20261214,
) -> dict:
    """2,000x Model-Stratified Paired Bootstrap comparing Model A minus Model B (negative = A lower/better)."""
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
        return np.where(CORE_IS_SQUARED_V8, np.sqrt(np.maximum(m_mean, 0.0)), m_mean)

    point_diff = _agg(a_arrs) - _agg(b_arrs)
    rng = np.random.default_rng(seed)
    boot_diffs = np.empty((n_boot, len(CORE_KEYS_V8)), dtype=np.float64)
    for it in range(n_boot):
        m_a_sum = np.zeros(len(CORE_KEYS_V8), dtype=np.float64)
        m_b_sum = np.zeros(len(CORE_KEYS_V8), dtype=np.float64)
        for m_i in range(n_m):
            k_n = len(a_arrs[m_i])
            idx = rng.integers(0, k_n, size=k_n)
            m_a_sum += a_arrs[m_i][idx].mean(axis=0)
            m_b_sum += b_arrs[m_i][idx].mean(axis=0)
        va = np.where(CORE_IS_SQUARED_V8, np.sqrt(np.maximum(m_a_sum / n_m, 0.0)), m_a_sum / n_m)
        vb = np.where(CORE_IS_SQUARED_V8, np.sqrt(np.maximum(m_b_sum / n_m, 0.0)), m_b_sum / n_m)
        boot_diffs[it] = va - vb

    out = {}
    for k_i, key in enumerate(CORE_KEYS_V8):
        lo, hi = np.quantile(boot_diffs[:, k_i], [0.025, 0.975])
        out[key] = {
            "diff": float(point_diff[k_i]),
            "ci95_lo": float(lo),
            "ci95_hi": float(hi),
            "prob_A_better": float(np.mean(boot_diffs[:, k_i] < 0.0)),
        }
    return out


def strip_raw_rows_v8(eval_dict: dict) -> dict:
    return {k: v for k, v in eval_dict.items() if k != "_raw_rows"}


def fmt_v8_row(m: dict) -> str:
    return (
        f"G=({m['G_pos_mm']:.3f}mm,{m['G_rot_deg']:.4f}deg | n={m['G_nrmse_t']:.3f},{m['G_nrmse_r']:.3f}) "
        f"E=({m['E_pos_mm']:.3f}mm,{m['E_rot_deg']:.4f}deg | n={m['E_nrmse_t']:.3f},{m['E_nrmse_r']:.3f}) "
        f"R=({m['R_pos_mm']:.3f}mm | n={m['R_nrmse_t']:.3f},{m['R_nrmse_r']:.3f}) | "
        f"tot=({m['pos_rmse_mm']:.3f}mm,{m['rot_rmse_deg']:.4f}deg) | "
        f"p3NLL={m['pos3d_nll']:.3f} cov3={m['cov95_pos3d']:.3f} j6NLL={m['joint6d_nll']:.3f} cov6={m['cov95_pose6d']:.3f} | "
        f"repRatio={m['rep_std_ratio']:.3f} rho={m['het_spearman_rho']:.3f}"
    )
