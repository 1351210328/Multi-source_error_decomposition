"""V10 统一物理纯净多视图元训练与严格 Validation 选模引擎。

严格遵循 `V10/docs/01` 与 `V10/docs/04` 全部实验与数据隔离红线：
1. 严格仅使用 `ProductionV10` 读取 `Train (7,420)` 与 `Validation (2,120)`，全程绝不接触 `Test-ID`、`Test-OOD` 或真机测试集；
2. 纯净多视图 Mask 元训练：每个训练 episode 在 7 档预算 `{8, 16, 32, 64, 128, 256, 512}` 与三项合法视图
   （`full: 0.40`, `missing_obs_q: 0.30`, `missing_obs_q_rot: 0.30`）间随机抽样，严禁破坏 1g 重力调零耦合；
3. 严格仅调用 `V10/src/metrics/metrics_v10.py` 中的 `compute_v10_training_loss`（`missing_obs_q_rot` 自动开启 `obs_is_3d=True`），
   仅对 `SE-PDDEQ` 附加极轻量整步 Jacobian 局部收缩正则（`1e-3 * aux_reg_loss`）；
4. 多进程 CPU 预提取零参数商空间 NumPy 包（彻底避免 PyTorch `/dev/shm` FD 泄漏），GPU 端高速运行前向/反传与全量 Validation 选模。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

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

V10_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = V10_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from torch.nn.utils import parameters_to_vector, vector_to_parameters

from src.ger_v6.generator_v6 import write_json_atomic  # noqa: E402
from V10.src.dataset.loader import (  # noqa: E402
    FULL_VIEW_V10,
    MISSING_OBS_Q_ROT_VIEW_V10,
    MISSING_OBS_Q_VIEW_V10,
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
from V10.src.io.contracts import validate_request_v10  # noqa: E402
from V10.src.io.diagnostics import extract_neural_diagnostics_v10  # noqa: E402
from V10.src.io.physics_engine import build_physics_operators_v10  # noqa: E402
from V10.src.metrics.metrics_v10 import (  # noqa: E402
    PredictionV10,
    compute_v10_training_loss,
    compute_validation_selection_score_v10,
    finalize_sim_metrics_v10,
    project_chart_to_pos_mm_v10,
    project_cov_to_pos_mm2_v10,
    score_real_3d_v10,
    score_sim_episode_v10,
)
from V10.src.models.quotient_base import (  # noqa: E402
    EDiagTensors,
    GRDiagTensors,
    PreparedEpisodeV10,
    QuotientPhysicsTensors,
    V10ModelBase,
    prepare_quotient_workspace_v10,
)
from V10.src.models.registry import build_v10_model, save_v10_checkpoint  # noqa: E402

# 与 Validation 选模权重完全镜像对齐的三视图训练 Mask 采样配比
TRAIN_VIEW_PROBS_V10: tuple[float, float, float] = (0.40, 0.30, 0.30)
# 覆盖全部 7 档预算（同时兼顾极少样本 b=8..32 与 b=512 主选模预算）
TRAIN_BUDGET_PROBS_V10: tuple[float, ...] = (0.05, 0.08, 0.12, 0.15, 0.18, 0.20, 0.22)


def _ep_to_numpy_dict(ep: PreparedEpisodeV10) -> dict[str, Any]:
    """将 PreparedEpisodeV10 转为纯 NumPy / Python 标量字典以便安全跨进程传输（零 /dev/shm 泄漏）。"""
    def _conv(obj):
        out = {}
        for k, v in obj.__dict__.items():
            out[k] = v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v
        return out
    return {"gr": _conv(ep.gr), "eb": _conv(ep.eb), "phys": _conv(ep.phys)}


def _numpy_dict_to_ep(d: dict[str, Any], device: torch.device) -> PreparedEpisodeV10:
    """在主进程中将跨进程回传的纯 NumPy 字典极速恢复至目标计算设备（GPU/CPU）。"""
    def _restore(cls_obj, sub):
        kwargs = {}
        for k, v in sub.items():
            if isinstance(v, np.ndarray):
                kwargs[k] = torch.from_numpy(v).to(device, non_blocking=True)
            else:
                kwargs[k] = v
        return cls_obj(**kwargs)
    return PreparedEpisodeV10(
        gr=_restore(GRDiagTensors, d["gr"]),
        eb=_restore(EDiagTensors, d["eb"]),
        phys=_restore(QuotientPhysicsTensors, d["phys"]),
    )


_WORKER_DS_V10: ProductionV10 | None = None
_WORKER_MODEL_V10: V10ModelBase | None = None
_WORKER_PARAM_VER: int = -1


def _init_data_worker_v10(ds_root: str, manifest_path: str, report_dir: str) -> None:
    torch.set_num_threads(1)
    global _WORKER_DS_V10
    _WORKER_DS_V10 = ProductionV10(Path(ds_root), manifest_path=Path(manifest_path), report_dir=Path(report_dir))


def _init_dp_worker_v10(
    ds_root: str,
    manifest_path: str,
    report_dir: str,
    route: str,
    model_kwargs: dict[str, Any],
) -> None:
    """零 IPC 同步数据并行 CPU 工作进程初始化（每个工作进程常驻数据集读取器与模型副本）。"""
    torch.set_num_threads(1)
    global _WORKER_DS_V10, _WORKER_MODEL_V10, _WORKER_PARAM_VER
    _WORKER_DS_V10 = ProductionV10(Path(ds_root), manifest_path=Path(manifest_path), report_dir=Path(report_dir))
    _WORKER_MODEL_V10 = build_v10_model(route, **model_kwargs).to("cpu")
    _WORKER_PARAM_VER = -1


def _load_worker_params(theta_np: np.ndarray, ver: int) -> V10ModelBase:
    global _WORKER_PARAM_VER
    assert _WORKER_MODEL_V10 is not None
    if ver != _WORKER_PARAM_VER:
        with torch.no_grad():
            vec = torch.from_numpy(np.ascontiguousarray(theta_np, dtype=np.float32))
            vector_to_parameters(vec, _WORKER_MODEL_V10.parameters())
        _WORKER_PARAM_VER = ver
    return _WORKER_MODEL_V10


def _dp_train_chunk_worker(
    args: tuple[np.ndarray, int, list[tuple[RecordV6, str, int, int, int]], float]
) -> dict[str, Any]:
    """在 CPU 工作进程内原地完成 episode 构造 + 前向 + 反传，仅回传压缩梯度向量（零 episode 序列化 IPC）。"""
    theta_np, ver, ep_jobs, jac_reg_weight = args
    model = _load_worker_params(theta_np, ver)
    model.train()
    model.zero_grad(set_to_none=True)

    n_ok = 0
    n_skip = 0
    terms_list: list[dict[str, float]] = []
    grad_sum: np.ndarray | None = None

    for job in ep_jobs:
        try:
            pack = _prepare_train_episode_job(job)
            ep_t = _numpy_dict_to_ep(pack["ep"], torch.device("cpu"))
            y_true = torch.from_numpy(pack["y_true"])
            g_true = torch.from_numpy(pack["g_true"])
            e_true = torch.from_numpy(pack["e_true"])
            r_true = torch.from_numpy(pack["r_true"])

            model.zero_grad(set_to_none=True)
            out = model.forward_episode(ep_t)
            loss, terms = compute_v10_training_loss(
                out.y_hat,
                out.g_hat,
                out.e_hat,
                out.r_mean[ep_t.phys.query_indices],
                out.pred_cov,
                y_true,
                g_true,
                e_true,
                r_true,
                p00_m=ep_t.phys.p_nom_qry_m,
                obs_is_3d=bool(pack["obs_is_3d"]),
                jitter=1e-9,
            )
            if out.aux_reg_loss is not None and jac_reg_weight > 0.0:
                loss = loss + jac_reg_weight * out.aux_reg_loss
                terms["loss_aux_jac"] = float(out.aux_reg_loss.detach().item())
            if not bool(torch.isfinite(loss)):
                n_skip += 1
                continue
            loss.backward()

            grads = []
            bad = False
            for p in model.parameters():
                if p.grad is None:
                    grads.append(torch.zeros_like(p).reshape(-1))
                else:
                    if not bool(torch.isfinite(p.grad).all()):
                        bad = True
                        break
                    grads.append(p.grad.detach().to(dtype=torch.float32).reshape(-1))
            if bad:
                n_skip += 1
                continue
            g_flat = torch.cat(grads, dim=0).numpy()
            if grad_sum is None:
                grad_sum = g_flat.copy()
            else:
                grad_sum += g_flat
            n_ok += 1
            terms_list.append(terms)
        except RuntimeError:
            n_skip += 1

    return {
        "grad_sum": grad_sum,
        "n_ok": n_ok,
        "n_skip": n_skip,
        "terms": terms_list,
    }


@torch.no_grad()
def _dp_val_record_worker(args: tuple[np.ndarray, int, RecordV6, str, int]) -> dict[str, Any]:
    """零 IPC 验证工作进程：原地准备 Validation 分片、推理并打分，仅回传 10 维指标向量（<500 字节！）。"""
    theta_np, ver, rec, view, budget = args
    assert _WORKER_DS_V10 is not None
    model = _load_worker_params(theta_np, ver)
    model.eval()

    grid = _WORKER_DS_V10.grid(rec, observations=True)
    truth = _WORKER_DS_V10.validation_labels(rec)
    obs_q_grid = load_obs_q_grid_v10(_WORKER_DS_V10.root, rec) if view == FULL_VIEW_V10 else None
    folds = _WORKER_DS_V10.episodes(rec, grid, repeats=1)
    legacy_view = to_legacy_episode_view_v10(view)

    fold_vecs = []
    diag_3d_rows = []
    for ep_fold in folds:
        req = list(ep_fold.public_requests(legacy_view, rec.directory, budgets=(budget,)))[0]
        obs_q_sup = None
        if obs_q_grid is not None:
            triples = ep_fold.support[: req.support_budget]
            obs_q_sup = obs_q_grid[triples[:, 0], triples[:, 1], triples[:, 2]].copy()
        req_v10 = build_request_v10(req, view=view, obs_q_sup=obs_q_sup)
        vreq = validate_request_v10(req_v10)
        ops = build_physics_operators_v10(vreq, include_offaxis_18=True)
        diag = extract_neural_diagnostics_v10(ops)
        ep_pack = prepare_quotient_workspace_v10(ops, diag)
        out = model.forward_episode(ep_pack)
        pred = PredictionV10(
            y_hat=out.y_hat.detach().cpu().numpy().astype(np.float64),
            g_hat=out.g_hat.detach().cpu().numpy().astype(np.float64),
            e_hat=out.e_hat.detach().cpu().numpy().astype(np.float64),
            r_mean=out.r_mean.detach().cpu().numpy().astype(np.float64),
            config_indices=np.asarray(req_v10.indices, dtype=int),
            pred_cov=out.pred_cov.detach().cpu().numpy().astype(np.float64),
        )
        vec = score_sim_episode_v10(
            pred, ep_fold.query, ep_fold.configs, grid.nominal, grid.actual, truth
        )
        fold_vecs.append(vec)
        if view == MISSING_OBS_Q_ROT_VIEW_V10:
            q_idx, l_idx = ep_fold.query.T
            p00 = grid.nominal[q_idx, l_idx, :3, 3]
            y_pos_hat = project_chart_to_pos_mm_v10(pred.y_hat, p00)
            cov3 = project_cov_to_pos_mm2_v10(pred.cov6_cond, p00)
            y_pos_true = 1000.0 * (grid.actual[q_idx, l_idx, 0, :3, 3] - p00)
            s3 = score_real_3d_v10(y_pos_hat, cov3, y_pos_true)
            diag_3d_rows.append((s3["cov95_pos3d"], s3["marg3d_nll"]))

    return {
        "model": rec.model,
        "tier": rec.tier,
        "vec": np.mean(fold_vecs, axis=0),
        "diag_3d": diag_3d_rows,
    }


def evaluate_validation_mp_v10(
    model: V10ModelBase,
    pool: ProcessPoolExecutor,
    param_ver: int,
    records: list[RecordV6],
    *,
    views: tuple[str, ...] = VALID_VIEWS_V10,
    budget: int = VAL_SELECTION_BUDGET_V10,
) -> dict[str, Any]:
    """零 IPC 多进程 CPU Validation 选模评估（复用常驻工作进程池，与 eval_sim_v10 数学 100% 等价）。"""
    started = time.perf_counter()
    theta_np = parameters_to_vector(model.parameters()).detach().cpu().to(dtype=torch.float32).numpy()
    by_view: dict[str, dict[str, Any]] = {}
    b_key = str(int(budget))

    for view in views:
        nv = normalize_view_v10(view)
        t_v = time.perf_counter()
        by_model_vecs: dict[str, list[np.ndarray]] = defaultdict(list)
        by_tier_vecs: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
        diag_3d_list: list[tuple[float, float]] = []

        jobs = [(theta_np, param_ver, r, nv, int(budget)) for r in records]
        chunk = max(1, min(8, len(jobs) // max(1, 32)))
        for res in pool.map(_dp_val_record_worker, jobs, chunksize=chunk):
            by_model_vecs[res["model"]].append(res["vec"])
            by_tier_vecs[res["tier"]][res["model"]].append(res["vec"])
            if res["diag_3d"]:
                diag_3d_list.extend(res["diag_3d"])

        model_means = np.stack([np.mean(vs, axis=0) for vs in by_model_vecs.values()], axis=0)
        overall_metrics = finalize_sim_metrics_v10(model_means.mean(axis=0))

        tier_summary = {}
        for tname, t_by_m in sorted(by_tier_vecs.items()):
            tm = np.stack([np.mean(vs, axis=0) for vs in t_by_m.values()], axis=0)
            tier_summary[tname] = {b_key: finalize_sim_metrics_v10(tm.mean(axis=0))}

        view_entry: dict[str, Any] = {
            "view": nv,
            "budgets": [int(budget)],
            "n_installations": len(records),
            "n_models": len(by_model_vecs),
            "metrics": {b_key: overall_metrics},
            "by_tier": tier_summary,
            "elapsed_s": float(time.perf_counter() - t_v),
        }
        if diag_3d_list:
            arr3 = np.asarray(diag_3d_list, dtype=np.float64)
            view_entry["diag_3d_prob"] = {
                "cov95_pos3d": float(np.mean(arr3[:, 0])),
                "marg3d_nll": float(np.mean(arr3[:, 1])),
            }
        by_view[nv] = view_entry

    sel_score = compute_validation_selection_score_v10(by_view, budget=b_key)
    return {
        "budget": int(budget),
        "selection_score": float(sel_score),
        "by_view": by_view,
        "elapsed_s": float(time.perf_counter() - started),
    }


def _prepare_train_episode_job(job: tuple[RecordV6, str, int, int, int]) -> dict[str, Any]:
    """CPU 工作进程：从单个 Train 分片构造零参数商空间包与对应真值监督标签。"""
    assert _WORKER_DS_V10 is not None
    rec, view, budget, m_cfg_sub, ep_seed = job
    rng = np.random.default_rng(ep_seed)

    grid = _WORKER_DS_V10.grid(rec, observations=True)
    truth = _WORKER_DS_V10.train_labels(rec)
    folds = _WORKER_DS_V10.episodes(rec, grid, repeats=1)
    ep_fold = folds[int(rng.integers(0, len(folds)))]

    legacy_view = to_legacy_episode_view_v10(view)
    # 若预算小于支持池长度，对支持集做随机无放回抽样（保持同分布且增强构型多样性）
    sup_pool = ep_fold.support
    if len(sup_pool) >= budget:
        sel_sup_idx = rng.choice(len(sup_pool), size=budget, replace=False)
        sup_triples = sup_pool[sel_sup_idx]
    else:
        sup_triples = sup_pool

    # 抽样查询子集（每构型配 2 档随机负载以监督变载弹性分解与同构型负载不变性）
    n_q_avail = len(ep_fold.configs)
    m_take = min(m_cfg_sub, n_q_avail)
    sel_cfg_pos = np.sort(rng.choice(n_q_avail, size=m_take, replace=False))
    sel_q_ids = ep_fold.configs[sel_cfg_pos]

    qry_q_list, qry_l_list, qry_inv_list = [], [], []
    n_loads = len(grid.loads)
    for c_i, q_id in enumerate(sel_q_ids):
        ls = rng.choice(n_loads, size=min(2, n_loads), replace=False)
        for l_id in ls:
            qry_q_list.append(int(q_id))
            qry_l_list.append(int(l_id))
            qry_inv_list.append(c_i)
    qq = np.asarray(qry_q_list, dtype=int)
    ql = np.asarray(qry_l_list, dtype=int)
    q_inv = np.asarray(qry_inv_list, dtype=int)

    # 通过标准公共 Row / Observation 构造 UnifiedRequestV10
    from src.models.ger_v0.public import Observation, Robot, Row
    from src.ger_v6.data_v6 import UnifiedRequestV6

    robot = Robot.from_public(grid.robot_view(legacy_view))
    sq, sl, sk = sup_triples.T
    sup_rows = tuple(
        Row(
            q=grid.q[int(qi)].copy(),
            tcp=grid.nominal[int(qi), int(li)].copy(),
            flange=grid.nominal[int(qi), int(li)].copy(),
            mass=np.asarray(float(grid.loads[int(li)]), dtype=np.float64),
            com=grid.com[int(li)].copy(),
        )
        for qi, li in zip(sq, sl, strict=True)
    )
    obs_rows = tuple(
        Observation(
            position=grid.actual[int(qi), int(li), int(ki), :3, 3].copy(),
            orientation=(
                None if view == MISSING_OBS_Q_ROT_VIEW_V10
                else grid.actual[int(qi), int(li), int(ki), :3, :3].copy()
            ),
        )
        for qi, li, ki in zip(sq, sl, sk, strict=True)
    )
    qry_rows = tuple(
        Row(
            q=grid.q[int(qi)].copy(),
            tcp=grid.nominal[int(qi), int(li)].copy(),
            flange=grid.nominal[int(qi), int(li)].copy(),
            mass=np.asarray(float(grid.loads[int(li)]), dtype=np.float64),
            com=grid.com[int(li)].copy(),
        )
        for qi, li in zip(qq, ql, strict=True)
    )
    req_raw = UnifiedRequestV6(
        support_budget=len(sup_rows),
        view=legacy_view,
        robot=robot,
        support=sup_rows,
        observations=obs_rows,
        query=qry_rows,
        indices=q_inv,
        query_q=grid.q[sel_q_ids].copy(),
    )

    obs_q_sup = None
    if view == FULL_VIEW_V10:
        obs_q_grid = load_obs_q_grid_v10(_WORKER_DS_V10.root, rec)
        if obs_q_grid is not None:
            obs_q_sup = obs_q_grid[sq, sl, sk].copy()
    req_v10 = build_request_v10(req_raw, view=view, obs_q_sup=obs_q_sup)

    vreq = validate_request_v10(req_v10)
    ops = build_physics_operators_v10(vreq, include_offaxis_18=True)
    diag = extract_neural_diagnostics_v10(ops)
    ep = prepare_quotient_workspace_v10(ops, diag)

    k_rand = rng.integers(0, grid.actual.shape[2], size=len(qq))
    y_true = truth["total"][qq, ql, k_rand].astype(np.float64)
    g_true = truth["G"][qq, ql].astype(np.float64)
    e_true = truth["E"][qq, ql].astype(np.float64)
    r_true = truth["R_mean"][qq].astype(np.float64)

    return {
        "ep": _ep_to_numpy_dict(ep),
        "view": view,
        "obs_is_3d": view == MISSING_OBS_Q_ROT_VIEW_V10,
        "y_true": y_true,
        "g_true": g_true,
        "e_true": e_true,
        "r_true": r_true,
    }


def _prepare_val_record_job(job: tuple[RecordV6, str, int]) -> dict[str, Any]:
    """CPU 工作进程：严格按 eval_sim_v10 口径准备单个 Validation 分片的所有折数据。"""
    assert _WORKER_DS_V10 is not None
    rec, view, budget = job
    grid = _WORKER_DS_V10.grid(rec, observations=True)
    truth = _WORKER_DS_V10.validation_labels(rec)
    obs_q_grid = load_obs_q_grid_v10(_WORKER_DS_V10.root, rec) if view == FULL_VIEW_V10 else None
    folds = _WORKER_DS_V10.episodes(rec, grid, repeats=1)
    legacy_view = to_legacy_episode_view_v10(view)

    fold_items = []
    for ep_fold in folds:
        req = list(ep_fold.public_requests(legacy_view, rec.directory, budgets=(budget,)))[0]
        obs_q_sup = None
        if obs_q_grid is not None:
            triples = ep_fold.support[: req.support_budget]
            obs_q_sup = obs_q_grid[triples[:, 0], triples[:, 1], triples[:, 2]].copy()
        req_v10 = build_request_v10(req, view=view, obs_q_sup=obs_q_sup)
        vreq = validate_request_v10(req_v10)
        ops = build_physics_operators_v10(vreq, include_offaxis_18=True)
        diag = extract_neural_diagnostics_v10(ops)
        ep_pack = prepare_quotient_workspace_v10(ops, diag)
        fold_items.append({
            "ep": _ep_to_numpy_dict(ep_pack),
            "query": ep_fold.query.astype(np.int64),
            "configs": ep_fold.configs.astype(np.int64),
            "indices": np.asarray(req_v10.indices, dtype=np.int64),
        })

    return {
        "directory": rec.directory,
        "model": rec.model,
        "tier": rec.tier,
        "folds": fold_items,
        "nominal": grid.nominal,
        "actual": grid.actual,
        "truth": truth,
    }


@torch.no_grad()
def evaluate_validation_gpu_v10(
    model: V10ModelBase,
    ds_root: Path,
    manifest_path: Path,
    report_dir: Path,
    records: list[RecordV6],
    *,
    device: torch.device,
    views: tuple[str, ...] = VALID_VIEWS_V10,
    budget: int = VAL_SELECTION_BUDGET_V10,
    workers: int = 12,
    chunk_size: int = 96,
) -> dict[str, Any]:
    """在 Validation 集上按与 eval_sim_v10 100% 相同数学口径进行 GPU 加速三视图选模评估。"""
    model.eval()
    started = time.perf_counter()
    by_view: dict[str, dict[str, Any]] = {}
    b_key = str(int(budget))

    with ProcessPoolExecutor(
        max_workers=max(1, workers),
        initializer=_init_data_worker_v10,
        initargs=(str(ds_root), str(manifest_path), str(report_dir)),
    ) as pool:
        for view in views:
            nv = normalize_view_v10(view)
            t_v = time.perf_counter()
            by_model_vecs: dict[str, list[np.ndarray]] = defaultdict(list)
            by_tier_vecs: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
            diag_3d_list: list[tuple[float, float]] = []

            for st in range(0, len(records), chunk_size):
                sub_recs = records[st : st + chunk_size]
                jobs = [(r, nv, int(budget)) for r in sub_recs]
                for item in pool.map(_prepare_val_record_job, jobs, chunksize=4):
                    fold_vecs = []
                    for f_data in item["folds"]:
                        ep = _numpy_dict_to_ep(f_data["ep"], device)
                        out = model.forward_episode(ep)
                        pred = PredictionV10(
                            y_hat=out.y_hat.detach().cpu().numpy().astype(np.float64),
                            g_hat=out.g_hat.detach().cpu().numpy().astype(np.float64),
                            e_hat=out.e_hat.detach().cpu().numpy().astype(np.float64),
                            r_mean=out.r_mean.detach().cpu().numpy().astype(np.float64),
                            config_indices=f_data["indices"],
                            pred_cov=out.pred_cov.detach().cpu().numpy().astype(np.float64),
                        )
                        vec = score_sim_episode_v10(
                            pred,
                            f_data["query"],
                            f_data["configs"],
                            item["nominal"],
                            item["actual"],
                            item["truth"],
                        )
                        fold_vecs.append(vec)
                        if nv == MISSING_OBS_Q_ROT_VIEW_V10:
                            # 附加 3D 边缘概率诊断统计（不改变主 10 项指标与官方选模公式，供深度迭代诊断）
                            q_idx, l_idx = f_data["query"].T
                            p00 = item["nominal"][q_idx, l_idx, :3, 3]
                            y_pos_hat = project_chart_to_pos_mm_v10(pred.y_hat, p00)
                            cov3 = project_cov_to_pos_mm2_v10(pred.cov6_cond, p00)
                            y_pos_true = 1000.0 * (item["actual"][q_idx, l_idx, 0, :3, 3] - p00)
                            s3 = score_real_3d_v10(y_pos_hat, cov3, y_pos_true)
                            diag_3d_list.append((s3["cov95_pos3d"], s3["marg3d_nll"]))

                    v_mean = np.mean(fold_vecs, axis=0)
                    by_model_vecs[item["model"]].append(v_mean)
                    by_tier_vecs[item["tier"]][item["model"]].append(v_mean)

            model_means = np.stack([np.mean(vs, axis=0) for vs in by_model_vecs.values()], axis=0)
            overall_metrics = finalize_sim_metrics_v10(model_means.mean(axis=0))

            tier_summary = {}
            for tname, t_by_m in sorted(by_tier_vecs.items()):
                tm = np.stack([np.mean(vs, axis=0) for vs in t_by_m.values()], axis=0)
                tier_summary[tname] = {b_key: finalize_sim_metrics_v10(tm.mean(axis=0))}

            view_entry: dict[str, Any] = {
                "view": nv,
                "budgets": [int(budget)],
                "n_installations": len(records),
                "n_models": len(by_model_vecs),
                "metrics": {b_key: overall_metrics},
                "by_tier": tier_summary,
                "elapsed_s": float(time.perf_counter() - t_v),
            }
            if diag_3d_list:
                arr3 = np.asarray(diag_3d_list, dtype=np.float64)
                view_entry["diag_3d_prob"] = {
                    "cov95_pos3d": float(np.mean(arr3[:, 0])),
                    "marg3d_nll": float(np.mean(arr3[:, 1])),
                }
            by_view[nv] = view_entry

    sel_score = compute_validation_selection_score_v10(by_view, budget=b_key)
    return {
        "budget": int(budget),
        "selection_score": float(sel_score),
        "by_view": by_view,
        "elapsed_s": float(time.perf_counter() - started),
    }


def _select_stratified_val_subset(records: list[RecordV6], per_model: int) -> list[RecordV6]:
    """按机型等比例抽取确定性 Validation 监控子集（用于每轮中速监控，终选仍跑满全部 2,120 台）。"""
    if per_model <= 0:
        return list(records)
    by_m: dict[str, list[RecordV6]] = defaultdict(list)
    for r in records:
        by_m[r.model].append(r)
    out: list[RecordV6] = []
    for m in sorted(by_m):
        rs = sorted(by_m[m], key=lambda x: x.directory)
        out.extend(rs[:per_model])
    return out


def train_v10_route(
    *,
    route: str,
    dataset_dir: Path,
    report_dir: Path,
    out_dir: Path,
    manifest_path: Path = PROJECT_ROOT / "configs" / "split_manifest_v6.json",
    model_kwargs: dict[str, Any] | None = None,
    epochs: int = 6,
    episodes_per_epoch: int = 3710,
    accum_steps: int = 8,
    lr: float = 1.2e-3,
    weight_decay: float = 1e-4,
    grad_clip: float = 2.0,
    warmup_ratio: float = 0.06,
    min_lr_ratio: float = 0.05,
    jac_reg_weight: float = 1e-3,
    m_cfg_sub: int = 48,
    val_per_model_epoch: int = 8,
    full_val_final: bool = True,
    top_k_full_val: int = 3,
    workers: int = 12,
    seed: int = 20261220,
    device_str: str = "cuda:0",
    resume_ckpt: Path | None = None,
) -> dict[str, Any]:
    """训练单条 V10 候选路线并在 Validation (b=512, 三视图) 上选出最优检查点。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_cpu_mp = str(device_str).lower() == "cpu-mp"
    device = torch.device("cpu") if use_cpu_mp else torch.device(
        device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    )
    torch.manual_seed(seed)
    np.random.seed(seed)

    ds = ProductionV10(dataset_dir, manifest_path=manifest_path, report_dir=report_dir)
    train_recs = ds.records("Train")
    val_recs_all = ds.records("Validation")
    val_recs_fast = _select_stratified_val_subset(val_recs_all, per_model=val_per_model_epoch)

    model = build_v10_model(route, **(model_kwargs or {})).to(device)
    if resume_ckpt is not None and Path(resume_ckpt).exists():
        ck = torch.load(Path(resume_ckpt), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"], strict=True)
        print(f"[{route}] 已从检查点恢复权重: {resume_ckpt}", flush=True)

    n_params = model.count_parameters()
    print(
        f"[V10-Train] route={route} params={n_params} mode={'cpu-mp' if use_cpu_mp else str(device)} "
        f"workers={workers} train={len(train_recs)} val_fast={len(val_recs_fast)} val_all={len(val_recs_all)} "
        f"epochs={epochs} ep_per_epoch={episodes_per_epoch} accum={accum_steps} lr={lr} "
        f"wd={weight_decay} clip={grad_clip} warmup={warmup_ratio} min_lr_r={min_lr_ratio} top_k_full={top_k_full_val}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_opt_steps = max(1, (epochs * episodes_per_epoch) // accum_steps)
    warmup_steps = max(1, int(float(warmup_ratio) * total_opt_steps))
    min_lr_r = float(min_lr_ratio)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_opt_steps - warmup_steps, 1))
        return min_lr_r + (1.0 - min_lr_r) * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    rng_sched = np.random.default_rng(seed)
    best_score = float("inf")
    best_epoch = 0
    history: list[dict[str, Any]] = []
    hist_path = out_dir / "train_history.jsonl"
    # 维护 val_fast 排名前 top_k_full_val 的候选检查点，终盘在全量 2,120 Validation 上统一复核以消除子集选点偏差
    top_k_keep = max(1, int(top_k_full_val))
    topk_candidates: list[tuple[float, int, Path]] = []
    cand_dir = out_dir / "topk_candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)

    dp_pool: ProcessPoolExecutor | None = None
    if use_cpu_mp:
        dp_pool = ProcessPoolExecutor(
            max_workers=max(1, workers),
            initializer=_init_dp_worker_v10,
            initargs=(str(dataset_dir), str(manifest_path), str(report_dir), route, dict(model_kwargs or {})),
        )
    param_ver = 0

    try:
        chunk_ep = max(64, workers * 8)
        global_opt_step = 0

        # Epoch 0（随机初始化）快速 Validation 基线评估，直观量化神经网络“学习分析能力”带来的真实净增益
        if use_cpu_mp and dp_pool is not None:
            val0 = evaluate_validation_mp_v10(
                model, dp_pool, param_ver, val_recs_fast, views=VALID_VIEWS_V10, budget=VAL_SELECTION_BUDGET_V10
            )
        else:
            val0 = evaluate_validation_gpu_v10(
                model, dataset_dir, manifest_path, report_dir, val_recs_fast,
                device=device, views=VALID_VIEWS_V10, budget=VAL_SELECTION_BUDGET_V10, workers=workers,
            )
        score0 = float(val0["selection_score"])
        best_score = score0
        best_epoch = 0
        save_v10_checkpoint(
            out_dir / "best_val.pt",
            model,
            model_kwargs=model_kwargs,
            meta={"epoch": 0, "val_fast_score": score0, "val_fast_n": len(val_recs_fast), "seed": seed},
        )
        rec0 = {
            "epoch": 0,
            "route": route,
            "val_elapsed_s": round(val0["elapsed_s"], 2),
            "val_fast_selection_score": score0,
            "is_best": True,
            "val_fast_metrics": {
                v: val0["by_view"][v]["metrics"][str(VAL_SELECTION_BUDGET_V10)] for v in VALID_VIEWS_V10
            },
            "val_fast_3d_prob": val0["by_view"][MISSING_OBS_Q_ROT_VIEW_V10].get("diag_3d_prob"),
        }
        history.append(rec0)
        with hist_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec0, ensure_ascii=False) + "\n")
        mf0 = rec0["val_fast_metrics"]["full"]
        mq0 = rec0["val_fast_metrics"]["missing_obs_q"]
        m30 = rec0["val_fast_metrics"]["missing_obs_q_rot"]
        d30 = rec0["val_fast_3d_prob"] or {}
        print(
            f"[VAL-FAST {route} ep 0/{epochs} INIT] score={score0:.4f} ({val0['elapsed_s']:.1f}s) | "
            f"full(pos={mf0['pos_rmse_mm']:.3f}mm rot={mf0['rot_rmse_deg']:.4f}d G/E/R={mf0['G_pos_rmse_mm']:.3f}/{mf0['E_pos_rmse_mm']:.3f}/{mf0['R_pos_rmse_mm']:.3f} cov={mf0['cov95_pose6d']:.3f} nll={mf0['marg6d_nll']:.2f}) | "
            f"mq(pos={mq0['pos_rmse_mm']:.3f}mm cov={mq0['cov95_pose6d']:.3f} nll={mq0['marg6d_nll']:.2f}) | "
            f"3d(pos={m30['pos_rmse_mm']:.3f}mm cov3={d30.get('cov95_pos3d', 0):.3f} nll3={d30.get('marg3d_nll', 0):.2f})",
            flush=True,
        )

        for ep_idx in range(1, epochs + 1):
            t_ep = time.perf_counter()
            model.train()

            if episodes_per_epoch <= len(train_recs):
                rec_indices = rng_sched.choice(len(train_recs), size=episodes_per_epoch, replace=False)
            else:
                rec_indices = rng_sched.choice(len(train_recs), size=episodes_per_epoch, replace=True)
            views_ep = rng_sched.choice(VALID_VIEWS_V10, size=episodes_per_epoch, p=TRAIN_VIEW_PROBS_V10)
            budgets_ep = rng_sched.choice(SIM_BUDGETS_V10, size=episodes_per_epoch, p=TRAIN_BUDGET_PROBS_V10)
            seeds_ep = rng_sched.integers(1, 2**31 - 1, size=episodes_per_epoch)

            jobs = [
                (train_recs[int(ri)], str(v), int(b_val), int(m_cfg_sub), int(sd))
                for ri, v, b_val, sd in zip(rec_indices, views_ep, budgets_ep, seeds_ep, strict=True)
            ]

            loss_acc: dict[str, list[float]] = defaultdict(list)
            n_skipped = 0

            if use_cpu_mp and dp_pool is not None:
                # 同步多进程数据并行：每个逻辑步把 accum_steps 条样本均摊至 workers 个 CPU 核并行前向反传
                n_w = max(1, workers)
                for st in range(0, len(jobs), accum_steps):
                    batch_jobs = jobs[st : st + accum_steps]
                    theta_np = parameters_to_vector(model.parameters()).detach().cpu().to(dtype=torch.float32).numpy()
                    param_ver += 1
                    # 将 batch_jobs 均匀切分给各个 worker
                    shards = [batch_jobs[i::n_w] for i in range(min(n_w, len(batch_jobs)))]
                    w_args = [(theta_np, param_ver, sh, float(jac_reg_weight)) for sh in shards if sh]

                    grad_total: np.ndarray | None = None
                    ok_cnt = 0
                    for w_res in dp_pool.map(_dp_train_chunk_worker, w_args):
                        n_skipped += int(w_res["n_skip"])
                        ok_cnt += int(w_res["n_ok"])
                        for tdict in w_res["terms"]:
                            for tk, tv in tdict.items():
                                loss_acc[tk].append(tv)
                        if w_res["grad_sum"] is not None:
                            if grad_total is None:
                                grad_total = w_res["grad_sum"].copy()
                            else:
                                grad_total += w_res["grad_sum"]

                    if ok_cnt > 0 and grad_total is not None:
                        avg_grad = torch.from_numpy(grad_total / float(ok_cnt))
                        optimizer.zero_grad(set_to_none=True)
                        offset = 0
                        for p in model.parameters():
                            numel = p.numel()
                            p.grad = avg_grad[offset : offset + numel].view_as(p).to(dtype=p.dtype)
                            offset += numel
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                        optimizer.step()
                        scheduler.step()
                        global_opt_step += 1

                    done_cnt = min(st + accum_steps, len(jobs))
                    if (done_cnt // accum_steps) % 30 == 0 or done_cnt == len(jobs):
                        dt_so_far = time.perf_counter() - t_ep
                        m_all = float(np.mean(loss_acc["loss_all"][-200:])) if loss_acc["loss_all"] else float("nan")
                        m_tot = float(np.mean(loss_acc["loss_total"][-200:])) if loss_acc["loss_total"] else float("nan")
                        print(
                            f"  [{route} ep {ep_idx}/{epochs}] {done_cnt:4d}/{len(jobs)} | "
                            f"loss={m_all:.4f} tot={m_tot:.4f} skip={n_skipped} "
                            f"lr={scheduler.get_last_lr()[0]:.2e} ({dt_so_far:.1f}s)",
                            flush=True,
                        )
            else:
                optimizer.zero_grad(set_to_none=True)
                micro = 0
                with ProcessPoolExecutor(
                    max_workers=max(1, workers),
                    initializer=_init_data_worker_v10,
                    initargs=(str(dataset_dir), str(manifest_path), str(report_dir)),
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
                                    out.y_hat,
                                    out.g_hat,
                                    out.e_hat,
                                    out.r_mean[ep_t.phys.query_indices],
                                    out.pred_cov,
                                    y_true,
                                    g_true,
                                    e_true,
                                    r_true,
                                    p00_m=ep_t.phys.p_nom_qry_m,
                                    obs_is_3d=bool(pack["obs_is_3d"]),
                                    jitter=1e-9,
                                )
                                if out.aux_reg_loss is not None and jac_reg_weight > 0.0:
                                    loss = loss + jac_reg_weight * out.aux_reg_loss
                                    terms["loss_aux_jac"] = float(out.aux_reg_loss.detach().item())

                                if not bool(torch.isfinite(loss)):
                                    n_skipped += 1
                                    continue

                                (loss / float(accum_steps)).backward()
                                micro += 1
                                for tk, tv in terms.items():
                                    loss_acc[tk].append(tv)

                                if micro % accum_steps == 0:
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
                                        global_opt_step += 1
                            except RuntimeError as exc:
                                n_skipped += 1
                                optimizer.zero_grad(set_to_none=True)
                                if n_skipped <= 5:
                                    print(f"[{route} ep={ep_idx}] 跳过异常数值样本 ({exc})", flush=True)

                        done_cnt = min(st + chunk_ep, len(jobs))
                        if done_cnt % (chunk_ep * 4) == 0 or done_cnt == len(jobs):
                            dt_so_far = time.perf_counter() - t_ep
                            m_all = float(np.mean(loss_acc["loss_all"][-200:])) if loss_acc["loss_all"] else float("nan")
                            m_tot = float(np.mean(loss_acc["loss_total"][-200:])) if loss_acc["loss_total"] else float("nan")
                            print(
                                f"  [{route} ep {ep_idx}/{epochs}] {done_cnt:4d}/{len(jobs)} | "
                                f"loss={m_all:.4f} tot={m_tot:.4f} skip={n_skipped} "
                                f"lr={scheduler.get_last_lr()[0]:.2e} ({dt_so_far:.1f}s)",
                                flush=True,
                            )

                if micro % accum_steps != 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    global_opt_step += 1

            train_dt = time.perf_counter() - t_ep
            train_summary = {k: float(np.mean(v)) for k, v in loss_acc.items() if v}

            param_ver += 1
            if use_cpu_mp and dp_pool is not None:
                val_res = evaluate_validation_mp_v10(
                    model, dp_pool, param_ver, val_recs_fast, views=VALID_VIEWS_V10, budget=VAL_SELECTION_BUDGET_V10
                )
            else:
                val_res = evaluate_validation_gpu_v10(
                    model, dataset_dir, manifest_path, report_dir, val_recs_fast,
                    device=device, views=VALID_VIEWS_V10, budget=VAL_SELECTION_BUDGET_V10, workers=workers,
                )
            cur_score = float(val_res["selection_score"])
            is_best = cur_score < best_score
            if is_best:
                best_score = cur_score
                best_epoch = ep_idx
                save_v10_checkpoint(
                    out_dir / "best_val.pt",
                    model,
                    model_kwargs=model_kwargs,
                    meta={
                        "epoch": ep_idx,
                        "val_fast_score": cur_score,
                        "val_fast_n": len(val_recs_fast),
                        "seed": seed,
                    },
                )
            save_v10_checkpoint(
                out_dir / "last.pt",
                model,
                model_kwargs=model_kwargs,
                meta={"epoch": ep_idx, "val_fast_score": cur_score, "val_fast_n": len(val_recs_fast), "seed": seed},
            )
            # 维护 Top-K 候选检查点池（用于终盘全量 2,120 Validation 无偏复核）
            if len(topk_candidates) < top_k_keep or cur_score < topk_candidates[-1][0]:
                c_path = cand_dir / f"ep_{ep_idx:03d}.pt"
                save_v10_checkpoint(
                    c_path,
                    model,
                    model_kwargs=model_kwargs,
                    meta={"epoch": ep_idx, "val_fast_score": cur_score, "val_fast_n": len(val_recs_fast), "seed": seed},
                )
                topk_candidates.append((cur_score, ep_idx, c_path))
                topk_candidates.sort(key=lambda x: x[0])
                while len(topk_candidates) > top_k_keep:
                    _, _, old_p = topk_candidates.pop()
                    if old_p.exists():
                        old_p.unlink()

            rec_row = {
                "epoch": ep_idx,
                "route": route,
                "train_elapsed_s": round(train_dt, 2),
                "val_elapsed_s": round(val_res["elapsed_s"], 2),
                "n_skipped": n_skipped,
                "lr": float(scheduler.get_last_lr()[0]),
                "train_loss": train_summary,
                "val_fast_selection_score": cur_score,
                "is_best": is_best,
                "val_fast_metrics": {
                    v: val_res["by_view"][v]["metrics"][str(VAL_SELECTION_BUDGET_V10)]
                    for v in VALID_VIEWS_V10
                },
                "val_fast_3d_prob": val_res["by_view"][MISSING_OBS_Q_ROT_VIEW_V10].get("diag_3d_prob"),
            }
            history.append(rec_row)
            with hist_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(rec_row, ensure_ascii=False) + "\n")

            mf = rec_row["val_fast_metrics"]["full"]
            mq = rec_row["val_fast_metrics"]["missing_obs_q"]
            m3 = rec_row["val_fast_metrics"]["missing_obs_q_rot"]
            d3 = rec_row["val_fast_3d_prob"] or {}
            print(
                f"[VAL-FAST {route} ep {ep_idx}/{epochs}] score={cur_score:.4f}{'*BEST*' if is_best else ''} ({val_res['elapsed_s']:.1f}s) | "
                f"full(pos={mf['pos_rmse_mm']:.3f}mm rot={mf['rot_rmse_deg']:.4f}d G/E/R={mf['G_pos_rmse_mm']:.3f}/{mf['E_pos_rmse_mm']:.3f}/{mf['R_pos_rmse_mm']:.3f} cov={mf['cov95_pose6d']:.3f} nll={mf['marg6d_nll']:.2f}) | "
                f"mq(pos={mq['pos_rmse_mm']:.3f}mm cov={mq['cov95_pose6d']:.3f} nll={mq['marg6d_nll']:.2f}) | "
                f"3d(pos={m3['pos_rmse_mm']:.3f}mm G/E/R={m3['G_pos_rmse_mm']:.3f}/{m3['E_pos_rmse_mm']:.3f}/{m3['R_pos_rmse_mm']:.3f} cov3={d3.get('cov95_pos3d', 0):.3f} nll3={d3.get('marg3d_nll', 0):.2f})",
                flush=True,
            )

        # 对 Top-K 候选 epoch（含 last.pt）在全部 2,120 台 Validation 安装上执行无偏正式选模复核（严禁触碰 Test 集！）
        final_val = None
        full_val_candidates_report: list[dict[str, Any]] = []
        if full_val_final:
            eval_queue: list[tuple[int, Path, float]] = []
            seen_ep: set[int] = set()
            for vf_s, ep_k, cp in topk_candidates:
                if cp.exists() and ep_k not in seen_ep:
                    eval_queue.append((ep_k, cp, vf_s))
                    seen_ep.add(ep_k)
            if not eval_queue and (out_dir / "best_val.pt").exists():
                eval_queue.append((best_epoch, out_dir / "best_val.pt", best_score))
                seen_ep.add(best_epoch)
            last_p = out_dir / "last.pt"
            if last_p.exists() and epochs not in seen_ep:
                last_vf = float(history[-1]["val_fast_selection_score"]) if history else float("inf")
                eval_queue.append((epochs, last_p, last_vf))
                seen_ep.add(epochs)

            best_full_score = float("inf")
            best_full_ckpt: Path | None = None
            best_full_ep = best_epoch
            print(
                f"[{route}] 开始对 {len(eval_queue)} 个候选检查点（epochs={[x[0] for x in eval_queue]}）"
                f"在全量 {len(val_recs_all)} 台 Validation 安装（b=512, 三视图）上执行无偏正式复核...",
                flush=True,
            )
            for ep_k, cp, vf_s in eval_queue:
                ck_k = torch.load(cp, map_location="cpu", weights_only=False)
                model.load_state_dict(ck_k["state_dict"], strict=True)
                model.to(device)
                param_ver += 1
                if use_cpu_mp and dp_pool is not None:
                    res_k = evaluate_validation_mp_v10(
                        model, dp_pool, param_ver, val_recs_all, views=VALID_VIEWS_V10, budget=VAL_SELECTION_BUDGET_V10
                    )
                else:
                    res_k = evaluate_validation_gpu_v10(
                        model, dataset_dir, manifest_path, report_dir, val_recs_all,
                        device=device, views=VALID_VIEWS_V10, budget=VAL_SELECTION_BUDGET_V10, workers=workers,
                    )
                sc_k = float(res_k["selection_score"])
                full_val_candidates_report.append({
                    "epoch": int(ep_k),
                    "val_fast_score": float(vf_s),
                    "full_val_2120_score": sc_k,
                    "full_pos_mm": float(res_k["by_view"]["full"]["metrics"][str(VAL_SELECTION_BUDGET_V10)]["pos_rmse_mm"]),
                    "mq_pos_mm": float(res_k["by_view"]["missing_obs_q"]["metrics"][str(VAL_SELECTION_BUDGET_V10)]["pos_rmse_mm"]),
                    "3d_pos_mm": float(res_k["by_view"]["missing_obs_q_rot"]["metrics"][str(VAL_SELECTION_BUDGET_V10)]["pos_rmse_mm"]),
                })
                print(
                    f"[VAL-FULL-2120 {route} ep={ep_k:2d}] official_score={sc_k:.4f} (val_fast={vf_s:.4f}) "
                    f"| full={full_val_candidates_report[-1]['full_pos_mm']:.4f}mm "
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
                save_v10_checkpoint(
                    out_dir / "best_val.pt",
                    model,
                    model_kwargs=model_kwargs,
                    meta={
                        "epoch": best_full_ep,
                        "val_fast_score": float(ck_win.get("meta", {}).get("val_fast_score", best_score)),
                        "val_fast_n": len(val_recs_fast),
                        "full_val_2120_score": best_full_score,
                        "seed": seed,
                    },
                )
                write_json_atomic(out_dir / "validation_full_2120.json", final_val)
                print(
                    f"[VAL-FULL-2120 {route} WINNER] ep={best_full_ep} official_selection_score={best_full_score:.4f}",
                    flush=True,
                )
    finally:
        if dp_pool is not None:
            dp_pool.shutdown(wait=True)

    summary = {
        "route": route,
        "n_params": n_params,
        "model_kwargs": dict(model_kwargs or {}),
        "seed": seed,
        "epochs": epochs,
        "episodes_per_epoch": episodes_per_epoch,
        "accum_steps": accum_steps,
        "lr": lr,
        "weight_decay": weight_decay,
        "grad_clip": grad_clip,
        "warmup_ratio": warmup_ratio,
        "min_lr_ratio": min_lr_ratio,
        "val_fast_n": len(val_recs_fast),
        "best_epoch": best_epoch,
        "best_val_fast_score": best_score,
        "full_val_candidates": full_val_candidates_report,
        "full_val_2120_selection_score": None if final_val is None else float(final_val["selection_score"]),
        "full_val_2120_metrics": None if final_val is None else {
            v: final_val["by_view"][v]["metrics"][str(VAL_SELECTION_BUDGET_V10)] for v in VALID_VIEWS_V10
        },
        "full_val_2120_3d_prob": None if final_val is None else final_val["by_view"][MISSING_OBS_Q_ROT_VIEW_V10].get("diag_3d_prob"),
        "history": history,
    }
    write_json_atomic(out_dir / "run_summary.json", summary)
    return summary


__all__ = [
    "TRAIN_BUDGET_PROBS_V10",
    "TRAIN_VIEW_PROBS_V10",
    "evaluate_validation_gpu_v10",
    "train_v10_route",
]
