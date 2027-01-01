"""V12 虚拟数据集黑盒评估与三维分层+软门控激活审计引擎（Test-ID / Test-OOD / Validation）。

核心特性：
1. 彻底移除 `full` 双编码器视图，专注工业激光跟踪仪双真机视图 `pose6d` (6D) 与 `pos3d` (3D)；
2. 同时支持 **纯 FP64 GPU 批量高速评测**（针对 `V12ModelBase`，如 `EC-NREML-V12` / `B1–B9` / `I1–I3` / `D1` / `S5–S8`，
   3,460 台全测试集仅需 ~1–2 分钟！）与 **多核 CPU 黑盒评测**（针对 `S1–S4` 单机在线基线）；
3. 输出完整总表 + 按 **`sampling_regime` / `snr_regime` / `harmonic_regime` / `tier`** 全部四维分层结果 +
   **软门控平均激活度 (`mean_h34_gate`, `eta_r_end`, `kappa_reml`) 分层审计表** +
   可选逐安装原始误差向量（供 10,000 次配对 Bootstrap Holm–Bonferroni 显著性检验）。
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
from typing import Any, Callable

import numpy as np
import torch

CODE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.core.types import (  # noqa: E402
    POS3D_VIEW_V12,
    POSE6D_VIEW_V12,
    RecordV12,
    VALID_VIEWS_V12,
    normalize_view_v12,
)
from src.dataset.loader import (  # noqa: E402
    ProductionV12,
    ReadOnlyTestDatasetV12,
    SIM_BUDGETS_V12,
    SIM_TEST_PRIMARY_BUDGET_V12,
)
from src.io.contracts import validate_prediction_v12, validate_request_v12  # noqa: E402
from src.io.diagnostics import extract_neural_diagnostics_v12  # noqa: E402
from src.io.physics_engine import build_physics_operators_v12  # noqa: E402
from src.metrics.metrics_v12 import (  # noqa: E402
    PredictionV12,
    finalize_sim_metrics_v12,
    project_chart_to_pos_mm_v12,
    project_cov_to_pos_mm2_v12,
    score_real_3d_v12,
    score_sim_episode_v12,
)
from src.models.quotient_batched_v12 import (  # noqa: E402
    V12ModelBase,
    collate_episodes_v12,
    prepare_quotient_workspace_v12,
)

_SIM_WORKER_CTX: dict[str, Any] = {}


def _init_sim_worker_v12(
    predictor_factory: Callable,
    ds_factory: Callable,
    view: str,
    budgets: tuple[int, ...],
) -> None:
    _SIM_WORKER_CTX["predictor"] = predictor_factory()
    _SIM_WORKER_CTX["ds"] = ds_factory()
    _SIM_WORKER_CTX["view"] = view
    _SIM_WORKER_CTX["budgets"] = budgets


def _eval_one_sim_record_v12(rec: RecordV12) -> dict[str, Any]:
    ds = _SIM_WORKER_CTX["ds"]
    predictor = _SIM_WORKER_CTX["predictor"]
    view = _SIM_WORKER_CTX["view"]
    budgets = _SIM_WORKER_CTX["budgets"]

    if isinstance(ds, ProductionV12):
        grid = ds.grid(rec, observations=True)
        truth = ds.validation_labels(rec)
    else:
        grid = ds.grid(rec)
        truth = ds.test_labels(rec)

    ep = ds.episode(rec, grid, repeats=1, mode="standard")
    b_vecs = []
    b_3d = []
    last_diag = None
    for req in ep.public_requests(view, rec.directory, budgets=budgets):
        pred = PredictionV12.from_legacy(predictor(req))
        vec = score_sim_episode_v12(pred, ep.query, ep.configs, grid.nominal, grid.actual, truth)
        b_vecs.append(vec)
        last_diag = pred.diagnostics
        if view == POS3D_VIEW_V12:
            q_idx, l_idx = ep.query.T
            p00 = grid.nominal[q_idx, l_idx, :3, 3]
            y_pos_hat = project_chart_to_pos_mm_v12(pred.y_hat, p00)
            cov3 = project_cov_to_pos_mm2_v12(pred.cov6_cond, p00)
            y_pos_true = 1000.0 * (grid.actual[q_idx, l_idx, 0, :3, 3] - p00)
            s3 = score_real_3d_v12(y_pos_hat, cov3, y_pos_true)
            b_3d.append(np.array([s3["cov95_pos3d"], s3["marg3d_nll"]], dtype=np.float64))

    return {
        "directory": rec.directory,
        "model": rec.model,
        "tier": rec.tier,
        "sampling_regime": rec.sampling_regime,
        "snr_regime": rec.snr_regime,
        "harmonic_regime": rec.harmonic_regime,
        "vec": np.stack(b_vecs, axis=0),  # (B, 10)
        "diag_3d": np.stack(b_3d, axis=0) if b_3d else None,  # (B, 2)
        "diagnostics": last_diag,
    }


def _prep_gpu_test_item_v12(args: tuple[RecordV12, str, int, bool, int]) -> dict[str, Any]:
    """CPU 预备单台测试安装（标准零缓存盲测路径，严格走公开 UnifiedRequestV12 契约）。"""
    rec, view, budget, use_q_eq, max_lm = args
    ds = _SIM_WORKER_CTX["ds"]
    if isinstance(ds, ProductionV12):
        grid = ds.grid(rec, observations=True)
        truth = ds.validation_labels(rec)
    else:
        grid = ds.grid(rec)
        truth = ds.test_labels(rec)

    ep = ds.episode(rec, grid, repeats=1, mode="standard")
    req = list(ep.public_requests(view, rec.directory, budgets=(int(budget),)))[0]
    vreq = validate_request_v12(req)
    ops = build_physics_operators_v12(vreq, include_offaxis_18=True)
    diag = extract_neural_diagnostics_v12(ops, use_quotient_equivariance=use_q_eq)
    ep_pack = prepare_quotient_workspace_v12(ops, diag, max_nyst_landmarks=max_lm)

    # 仅携带查询构型切片以节省 IPC 带宽
    cfgs = ep.configs
    pos_map = {int(c): i for i, c in enumerate(cfgs)}
    qry_inv = np.asarray([pos_map[int(q)] for q in ep.query[:, 0]], dtype=np.int64)
    qry_cond_local = np.column_stack((qry_inv, ep.query[:, 1]))
    truth_local = {
        "total": truth["total"][cfgs],
        "G": truth["G"][cfgs],
        "E": truth["E"][cfgs],
        "R_mean": truth["R_mean"][cfgs],
        "G_tcp_mm": truth["G_tcp_mm"][cfgs],
        "E_tcp_mm": truth["E_tcp_mm"][cfgs],
        "R_mean_tcp_mm": truth["R_mean_tcp_mm"][cfgs],
    }
    return {
        "directory": rec.directory,
        "model": rec.model,
        "tier": rec.tier,
        "sampling_regime": rec.sampling_regime,
        "snr_regime": rec.snr_regime,
        "harmonic_regime": rec.harmonic_regime,
        "ep": ep_pack,
        "req": req,
        "qry_cond_local": qry_cond_local,
        "local_cfgs": np.arange(len(cfgs), dtype=np.int64),
        "qry_inv": qry_inv,
        "nominal_qry": grid.nominal[cfgs],
        "actual_qry": grid.actual[cfgs],
        "truth_local": truth_local,
    }


def _init_gpu_prep_worker_v12(ds_factory: Callable) -> None:
    _SIM_WORKER_CTX["ds"] = ds_factory()


def _aggregate_sim_rows_v12(rows: list[dict[str, Any]], budgets: tuple[int, ...]) -> dict[str, dict[str, float]]:
    """按机型等权宏平均汇总全部核心指标（pos3d 同步附带 cov95_pos3d 与 marg3d_nll）。"""
    by_model: dict[str, list[np.ndarray]] = defaultdict(list)
    by_model_3d: dict[str, list[np.ndarray]] = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r["vec"])
        if r.get("diag_3d") is not None:
            by_model_3d[r["model"]].append(r["diag_3d"])
    model_means = np.stack([np.mean(vs, axis=0) for vs in by_model.values()], axis=0)  # (N_m, B, 10)
    macro_raw = model_means.mean(axis=0)  # (B, 10)
    macro_3d = None
    if by_model_3d:
        m3 = np.stack([np.mean(vs, axis=0) for vs in by_model_3d.values()], axis=0)
        macro_3d = m3.mean(axis=0)  # (B, 2)

    out: dict[str, dict[str, float]] = {}
    for bi, b in enumerate(budgets):
        d = finalize_sim_metrics_v12(macro_raw[bi])
        if macro_3d is not None:
            d["cov95_pos3d"] = float(macro_3d[bi, 0])
            d["marg3d_nll"] = float(macro_3d[bi, 1])
        out[str(b)] = d
    return out


def _summarize_rows_stratified_v12(
    rows: list[dict[str, Any]],
    view: str,
    budgets: tuple[int, ...],
    elapsed_s: float,
    include_per_installation: bool = False,
) -> dict[str, Any]:
    overall = _aggregate_sim_rows_v12(rows, budgets)

    def _group_by(field_name: str) -> dict[str, dict[str, dict[str, float]]]:
        grp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            grp[str(r[field_name])].append(r)
        return {k: _aggregate_sim_rows_v12(v, budgets) for k, v in sorted(grp.items())}

    def _gate_by(field_name: str) -> dict[str, dict[str, float]]:
        grp: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for r in rows:
            dg = r.get("diagnostics")
            if isinstance(dg, dict):
                g_key = str(r[field_name])
                for dk, dv in dg.items():
                    if isinstance(dv, (int, float)) and np.isfinite(dv):
                        grp[g_key][dk].append(float(dv))
        return {
            g_key: {dk: round(float(np.mean(vals)), 5) for dk, vals in sorted(dmap.items())}
            for g_key, dmap in sorted(grp.items())
        }

    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)
    per_model = {}
    for m, mrows in sorted(by_model.items()):
        m_raw = np.mean([x["vec"][-1] for x in mrows], axis=0)
        entry = {
            "tier": mrows[0]["tier"],
            "n_installations": len(mrows),
            "budget": int(budgets[-1]),
            **finalize_sim_metrics_v12(m_raw),
        }
        if mrows[0].get("diag_3d") is not None:
            m3 = np.mean([x["diag_3d"][-1] for x in mrows], axis=0)
            entry["cov95_pos3d"] = float(m3[0])
            entry["marg3d_nll"] = float(m3[1])
        per_model[m] = entry

    res: dict[str, Any] = {
        "view": view,
        "budgets": [int(b) for b in budgets],
        "n_installations": len(rows),
        "n_models": len(per_model),
        "metrics": overall,
        "by_tier": _group_by("tier"),
        "by_sampling_regime": _group_by("sampling_regime"),
        "by_snr_regime": _group_by("snr_regime"),
        "by_harmonic_regime": _group_by("harmonic_regime"),
        "gate_stats_by_harmonic_regime": _gate_by("harmonic_regime"),
        "gate_stats_by_snr_regime": _gate_by("snr_regime"),
        "gate_stats_by_sampling_regime": _gate_by("sampling_regime"),
        "per_model": per_model,
        "elapsed_s": float(elapsed_s),
    }
    if include_per_installation:
        # 仅保留最终主预算的逐安装 10 维 + 3D 2 维原始数值，供 10,000 次配对 Bootstrap 使用
        res["per_installation_primary"] = {
            r["directory"]: {
                "model": r["model"],
                "vec": [float(x) for x in r["vec"][-1]],
                "diag_3d": [float(x) for x in r["diag_3d"][-1]] if r.get("diag_3d") is not None else None,
            }
            for r in rows
        }
    return res


def evaluate_sim_split_cpu_v12(
    predictor_factory: Callable,
    ds_factory: Callable,
    records: list[RecordV12],
    *,
    view: str = POSE6D_VIEW_V12,
    budgets: tuple[int, ...] = (SIM_TEST_PRIMARY_BUDGET_V12,),
    workers: int = 16,
    include_per_installation: bool = True,
) -> dict[str, Any]:
    """多核 CPU 黑盒评测入口（适用于 S1–S4 及任意外部黑盒预测器）。"""
    view = normalize_view_v12(view)
    started = time.perf_counter()
    if workers <= 1:
        _init_sim_worker_v12(predictor_factory, ds_factory, view, budgets)
        rows = [_eval_one_sim_record_v12(r) for r in records]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_sim_worker_v12,
            initargs=(predictor_factory, ds_factory, view, budgets),
        ) as pool:
            chunk = max(1, len(records) // (workers * 4))
            rows = list(pool.map(_eval_one_sim_record_v12, records, chunksize=chunk))
    return _summarize_rows_stratified_v12(
        rows, view, budgets, time.perf_counter() - started, include_per_installation=include_per_installation
    )


@torch.no_grad()
def evaluate_sim_split_gpu_fp64_v12(
    model: V12ModelBase,
    ds_factory: Callable,
    records: list[RecordV12],
    *,
    device: torch.device,
    view: str = POSE6D_VIEW_V12,
    budget: int = SIM_TEST_PRIMARY_BUDGET_V12,
    batch_size: int = 8,
    workers: int = 8,
    include_per_installation: bool = True,
) -> dict[str, Any]:
    """纯 FP64 严格审计精度的 GPU 批维虚拟测试评估器（提速 10× 以上，每条严格通过层 5 契约校验）。"""
    view = normalize_view_v12(view)
    started = time.perf_counter()
    model = model.to(device).double()
    model.eval()
    use_q_eq = bool(getattr(model, "use_quotient_equivariance", True))
    max_lm = int(getattr(model, "max_nyst_landmarks", 160))

    rows: list[dict[str, Any]] = []

    def _run_batch(items: list[dict[str, Any]]) -> None:
        batched = collate_episodes_v12([it["ep"] for it in items]).to(device, non_blocking=(device.type == "cuda"))
        out = model.forward_batch(batched)
        y_np = out.y_hat.detach().cpu().numpy().astype(np.float64)
        g_np = out.g_hat.detach().cpu().numpy().astype(np.float64)
        e_np = out.e_hat.detach().cpu().numpy().astype(np.float64)
        r_np = out.r_mean.detach().cpu().numpy().astype(np.float64)
        c_np = out.pred_cov.detach().cpu().numpy().astype(np.float64)
        gstats = (
            {k: v.detach().cpu().numpy() for k, v in out.gate_stats.items()}
            if out.gate_stats is not None else None
        )
        for i, it in enumerate(items):
            m_cond = int(batched.m_cond_vec[i].item())
            m_cfg = int(batched.m_cfg_vec[i].item())
            dg = {k: float(arr[i]) for k, arr in gstats.items()} if gstats is not None else None
            pred = PredictionV12(
                y_hat=y_np[i, :m_cond],
                g_hat=g_np[i, :m_cond],
                e_hat=e_np[i, :m_cond],
                r_mean=r_np[i, :m_cfg],
                config_indices=it["qry_inv"],
                pred_cov=c_np[i, :m_cond],
                diagnostics=dg,
            )
            validate_prediction_v12(pred, it["req"])
            vec = score_sim_episode_v12(
                pred, it["qry_cond_local"], it["local_cfgs"], it["nominal_qry"], it["actual_qry"], it["truth_local"]
            )
            d3 = None
            if view == POS3D_VIEW_V12:
                q_l, l_i = it["qry_cond_local"].T
                p00 = it["nominal_qry"][q_l, l_i, :3, 3]
                y_pos_hat = project_chart_to_pos_mm_v12(pred.y_hat, p00)
                cov3 = project_cov_to_pos_mm2_v12(pred.cov6_cond, p00)
                y_pos_true = 1000.0 * (it["actual_qry"][q_l, l_i, 0, :3, 3] - p00)
                s3 = score_real_3d_v12(y_pos_hat, cov3, y_pos_true)
                d3 = np.array([[s3["cov95_pos3d"], s3["marg3d_nll"]]], dtype=np.float64)
            rows.append({
                "directory": it["directory"],
                "model": it["model"],
                "tier": it["tier"],
                "sampling_regime": it["sampling_regime"],
                "snr_regime": it["snr_regime"],
                "harmonic_regime": it["harmonic_regime"],
                "vec": vec[None, :],
                "diag_3d": d3,
                "diagnostics": dg,
            })

    jobs = [(r, view, int(budget), use_q_eq, max_lm) for r in records]
    buf: list[dict[str, Any]] = []
    if workers <= 1:
        _init_gpu_prep_worker_v12(ds_factory)
        for job in jobs:
            buf.append(_prep_gpu_test_item_v12(job))
            if len(buf) >= batch_size:
                _run_batch(buf)
                buf.clear()
        if buf:
            _run_batch(buf)
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_gpu_prep_worker_v12,
            initargs=(ds_factory,),
        ) as pool:
            for item in pool.map(_prep_gpu_test_item_v12, jobs, chunksize=max(1, batch_size)):
                buf.append(item)
                if len(buf) >= batch_size:
                    _run_batch(buf)
                    buf.clear()
            if buf:
                _run_batch(buf)

    return _summarize_rows_stratified_v12(
        rows, view, (int(budget),), time.perf_counter() - started, include_per_installation=include_per_installation
    )


def evaluate_sim_dual_view_suite_v12(
    *,
    ds_factory: Callable,
    records: list[RecordV12],
    model: V12ModelBase | None = None,
    predictor_factory: Callable | None = None,
    device: torch.device | None = None,
    primary_budget: int = SIM_TEST_PRIMARY_BUDGET_V12,
    batch_size: int = 8,
    workers: int = 8,
    include_per_installation: bool = True,
) -> dict[str, Any]:
    """运行 V12 虚拟测试集双视图（pose6d + pos3d, b=512）标准盲测套件。"""
    by_view: dict[str, Any] = {}
    for view in VALID_VIEWS_V12:
        if model is not None:
            dev = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            by_view[view] = evaluate_sim_split_gpu_fp64_v12(
                model,
                ds_factory,
                records,
                device=dev,
                view=view,
                budget=primary_budget,
                batch_size=batch_size,
                workers=workers,
                include_per_installation=include_per_installation,
            )
        else:
            assert predictor_factory is not None
            by_view[view] = evaluate_sim_split_cpu_v12(
                predictor_factory,
                ds_factory,
                records,
                view=view,
                budgets=(primary_budget,),
                workers=workers,
                include_per_installation=include_per_installation,
            )
    b_key = str(int(primary_budget))
    return {
        "budget": int(primary_budget),
        "summary_b512": {
            POSE6D_VIEW_V12: by_view[POSE6D_VIEW_V12]["metrics"][b_key],
            POS3D_VIEW_V12: by_view[POS3D_VIEW_V12]["metrics"][b_key],
        },
        "by_view": by_view,
    }


__all__ = [
    "evaluate_sim_dual_view_suite_v12",
    "evaluate_sim_split_cpu_v12",
    "evaluate_sim_split_gpu_fp64_v12",
]
