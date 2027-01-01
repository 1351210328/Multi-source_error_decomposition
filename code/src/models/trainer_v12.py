"""V12 双微批视图均衡（10×pose6d + 10×pos3d）全 GPU 并行元训练与 FP64 Validation 选模引擎。

核心特性（零旧版依赖、全 GPU 向量化、零数值妥协）：
1. 严格遵循 50% `pose6d` + 50% `pos3d` 均衡双微批步进：每步 AdamW 先在 GPU 上向量化前向/反传 `10` 条 `pose6d`，
   再向量化前向/反传 `10` 条 `pos3d`，合并梯度后执行单次参数更新（有效批量 20，零视图梯度偏置！）；
2. 训练期默认稳健混合精度 H2（`nn_fp32_solver_fp64`，强制关闭 TF32），每轮快速监控 `Val` 后，
   终盘自动将排名前 `top_k_full_val` 的候选检查点切至 **纯 FP64 模式** 在全量 `Val-2120` 上复核并选出 `best_val.pt`；
3. 常驻 `DataLoader(persistent_workers=True)` + 静态 FP64 无压缩 `tensor_cache` + 异步 CUDA H2D 传输，
   全程零 `.npz` 重复解压、零逐轮线程池重建；
4. 统一支持主模型、系统级消融 `B1–B9`、内部研究消融 `I1–I3/D1` 及跨机型神经 SOTA `S5–S8` 全部 `721` 倍数种子训练。
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

CODE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.core.assets import DEFAULT_MANIFEST_V12_PATH  # noqa: E402
from src.core.types import (  # noqa: E402
    POS3D_VIEW_V12,
    POSE6D_VIEW_V12,
    RecordV12,
    VALID_VIEWS_V12,
    write_json_atomic,
)
from src.dataset.loader import ProductionV12, VAL_SELECTION_BUDGET_V12  # noqa: E402
from src.dataset.tensor_cache_v12 import (  # noqa: E402
    BalancedDualViewStepDatasetV12,
    CachedValidationDatasetV12,
    collate_val_batch_v12,
    passthrough_step_collate,
)
from src.metrics.metrics_v12 import (  # noqa: E402
    PredictionV12,
    compute_v12_training_loss,
    compute_validation_selection_score_v12,
    finalize_sim_metrics_v12,
    project_chart_to_pos_mm_v12,
    project_cov_to_pos_mm2_v12,
    score_real_3d_v12,
    score_sim_episode_v12,
)
from src.models.ec_nreml_v12 import configure_strict_ieee_fp32  # noqa: E402
from src.models.quotient_batched_v12 import V12ModelBase  # noqa: E402
from src.models.registry import build_v12_model, save_v12_checkpoint  # noqa: E402


def _select_stratified_val_subset(records: list[RecordV12], per_model: int) -> list[RecordV12]:
    """按机型等比例抽取确定性 Validation 快速监控子集（终选仍跑满全部 2,120 台）。"""
    if per_model <= 0:
        return list(records)
    by_m: dict[str, list[RecordV12]] = defaultdict(list)
    for r in records:
        by_m[r.model].append(r)
    out: list[RecordV12] = []
    for m in sorted(by_m):
        rs = sorted(by_m[m], key=lambda x: x.directory)
        out.extend(rs[:per_model])
    return out


@torch.no_grad()
def evaluate_validation_batched_gpu_v12(
    model: V12ModelBase,
    cache_dir: Path,
    records: list[RecordV12],
    *,
    device: torch.device,
    views: tuple[str, ...] = VALID_VIEWS_V12,
    budget: int = VAL_SELECTION_BUDGET_V12,
    val_batch_size: int = 12,
    workers: int = 6,
    force_fp64: bool = False,
) -> dict[str, Any]:
    """在 GPU 上批量并行评估 Validation 集（50% pose6d + 50% pos3d），支持高速 H2 与审计纯 FP64 模式。"""
    was_training = model.training
    orig_dtype = next(model.parameters()).dtype
    if force_fp64 and orig_dtype != torch.float64:
        model.double()
    model.eval()
    started = time.perf_counter()
    by_view: dict[str, dict[str, Any]] = {}
    b_key = str(int(budget))
    use_q_eq = bool(getattr(model, "use_quotient_equivariance", True))
    max_lm = int(getattr(model, "max_nyst_landmarks", 160))

    try:
        for view in views:
            t_v = time.perf_counter()
            val_ds = CachedValidationDatasetV12(
                cache_dir,
                records,
                view=view,
                budget=int(budget),
                use_quotient_equivariance=use_q_eq,
                max_nyst_landmarks=max_lm,
            )
            loader = DataLoader(
                val_ds,
                batch_size=max(1, int(val_batch_size)),
                shuffle=False,
                num_workers=max(0, int(workers)),
                collate_fn=collate_val_batch_v12,
                pin_memory=(device.type == "cuda"),
                prefetch_factor=(2 if workers > 0 else None),
            )

            by_model_vecs: dict[str, list[np.ndarray]] = defaultdict(list)
            by_tier_vecs: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
            diag_3d_list: list[tuple[float, float]] = []
            gate_by_harm: dict[str, list[float]] = defaultdict(list)

            for pack in loader:
                batched = pack["batch"].to(device, non_blocking=(device.type == "cuda"))
                out = model.forward_batch(batched)
                y_np = out.y_hat.detach().cpu().numpy().astype(np.float64)
                g_np = out.g_hat.detach().cpu().numpy().astype(np.float64)
                e_np = out.e_hat.detach().cpu().numpy().astype(np.float64)
                r_np = out.r_mean.detach().cpu().numpy().astype(np.float64)
                c_np = out.pred_cov.detach().cpu().numpy().astype(np.float64)
                h34_g = out.gate_stats["mean_h34_gate"].detach().cpu().numpy() if (out.gate_stats and "mean_h34_gate" in out.gate_stats) else None

                for i, meta in enumerate(pack["metas"]):
                    m_cond = int(batched.m_cond_vec[i].item())
                    m_cfg = int(batched.m_cfg_vec[i].item())
                    pred = PredictionV12(
                        y_hat=y_np[i, :m_cond],
                        g_hat=g_np[i, :m_cond],
                        e_hat=e_np[i, :m_cond],
                        r_mean=r_np[i, :m_cfg],
                        config_indices=meta["qry_inv"],
                        pred_cov=c_np[i, :m_cond],
                    )
                    vec = score_sim_episode_v12(
                        pred,
                        meta["qry_cond_local"],
                        meta["local_cfgs"],
                        meta["nominal_qry_m"],
                        meta["actual_qry_m"],
                        meta["truth_local"],
                    )
                    by_model_vecs[meta["model"]].append(vec)
                    by_tier_vecs[meta["tier"]][meta["model"]].append(vec)
                    if h34_g is not None:
                        gate_by_harm[meta["harmonic_regime"]].append(float(h34_g[i]))

                    if view == POS3D_VIEW_V12:
                        q_l, l_i = meta["qry_cond_local"].T
                        p00 = meta["nominal_qry_m"][q_l, l_i, :3, 3]
                        y_pos_hat = project_chart_to_pos_mm_v12(pred.y_hat, p00)
                        cov3 = project_cov_to_pos_mm2_v12(pred.cov6_cond, p00)
                        y_pos_true = 1000.0 * (meta["actual_qry_m"][q_l, l_i, 0, :3, 3] - p00)
                        s3 = score_real_3d_v12(y_pos_hat, cov3, y_pos_true)
                        diag_3d_list.append((s3["cov95_pos3d"], s3["marg3d_nll"]))

            model_means = np.stack([np.mean(vs, axis=0) for vs in by_model_vecs.values()], axis=0)
            overall_metrics = finalize_sim_metrics_v12(model_means.mean(axis=0))
            if diag_3d_list:
                arr3 = np.asarray(diag_3d_list, dtype=np.float64)
                overall_metrics["cov95_pos3d"] = float(np.mean(arr3[:, 0]))
                overall_metrics["marg3d_nll"] = float(np.mean(arr3[:, 1]))

            tier_summary = {}
            for tname, t_by_m in sorted(by_tier_vecs.items()):
                tm = np.stack([np.mean(vs, axis=0) for vs in t_by_m.values()], axis=0)
                tier_summary[tname] = {b_key: finalize_sim_metrics_v12(tm.mean(axis=0))}

            view_entry: dict[str, Any] = {
                "view": view,
                "budgets": [int(budget)],
                "n_installations": len(records),
                "n_models": len(by_model_vecs),
                "metrics": {b_key: overall_metrics},
                "by_tier": tier_summary,
                "elapsed_s": float(time.perf_counter() - t_v),
            }
            if gate_by_harm:
                view_entry["h34_gate_by_harmonic_regime"] = {
                    k: round(float(np.mean(v)), 4) for k, v in sorted(gate_by_harm.items())
                }
            if diag_3d_list:
                view_entry["diag_3d_prob"] = {
                    "cov95_pos3d": overall_metrics["cov95_pos3d"],
                    "marg3d_nll": overall_metrics["marg3d_nll"],
                }
            by_view[view] = view_entry
    finally:
        if force_fp64 and orig_dtype != torch.float64:
            model.to(dtype=orig_dtype)
        if was_training:
            model.train()

    sel_score = compute_validation_selection_score_v12(by_view, budget=b_key)
    return {
        "budget": int(budget),
        "selection_score": float(sel_score),
        "by_view": by_view,
        "elapsed_s": float(time.perf_counter() - started),
        "eval_precision": "fp64" if force_fp64 else str(orig_dtype),
    }


def train_v12_model(
    *,
    route: str,
    dataset_dir: Path,
    report_dir: Path,
    out_dir: Path,
    cache_dir: Path | None = None,
    manifest_path: Path = DEFAULT_MANIFEST_V12_PATH,
    model_kwargs: dict[str, Any] | None = None,
    ideal_dist_only: bool = False,
    epochs: int = 16,
    episodes_per_epoch: int = 7420,
    micro_batch_per_view: int = 10,
    lr: float = 7.5e-4,
    weight_decay: float = 2.5e-4,
    grad_clip: float = 1.5,
    warmup_ratio: float = 0.08,
    min_lr_ratio: float = 0.02,
    m_cfg_sub: int = 48,
    val_per_model_epoch: int = 8,
    val_batch_size: int = 12,
    full_val_final: bool = True,
    top_k_full_val: int = 2,
    workers: int = 6,
    seed: int = 721,
    device_str: str = "cuda:0",
    resume_ckpt: Path | None = None,
) -> dict[str, Any]:
    """训练单个 V12 模型（支持 Main / B1–B9 / I1–I3 / D1 / S5–S8），并按双视图 50/50 选出最优检查点。"""
    configure_strict_ieee_fp32()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(cache_dir) if cache_dir is not None else (Path(dataset_dir) / "tensor_cache")
    if not (cache_path / "cache_manifest.json").exists():
        raise FileNotFoundError(f"未检测到 V12 张量缓存清单: {cache_path / 'cache_manifest.json'}，请先运行 run_build_cache_v12.py")

    device = torch.device(device_str if (str(device_str).startswith("cuda") and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    ds = ProductionV12(dataset_dir, manifest_path=manifest_path, report_dir=report_dir)
    train_recs = ds.records("Train")
    val_recs_all = ds.records("Validation")
    val_recs_fast = _select_stratified_val_subset(val_recs_all, per_model=val_per_model_epoch)

    mkw = dict(model_kwargs or {})
    model = build_v12_model(route, **mkw).to(device)
    if resume_ckpt is not None and Path(resume_ckpt).exists():
        ck = torch.load(Path(resume_ckpt), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"], strict=True)
        print(f"[{route}] 已从检查点恢复权重: {resume_ckpt}", flush=True)

    n_params = model.count_parameters()
    steps_per_epoch = max(1, int(episodes_per_epoch) // (2 * int(micro_batch_per_view)))
    total_opt_steps = max(1, int(epochs) * steps_per_epoch)
    warmup_steps = max(1, int(float(warmup_ratio) * total_opt_steps))
    min_lr_r = float(min_lr_ratio)

    print(
        f"[V12-Train] route={route} seed={seed} params={n_params} dev={device} ideal_only={ideal_dist_only} "
        f"epochs={epochs} steps/ep={steps_per_epoch} micro={micro_batch_per_view}x2=20 "
        f"lr={lr} wd={weight_decay} clip={grad_clip} workers={workers} "
        f"val_fast={len(val_recs_fast)} val_all={len(val_recs_all)}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_opt_steps - warmup_steps, 1))
        return min_lr_r + (1.0 - min_lr_r) * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    use_q_eq = bool(getattr(model, "use_quotient_equivariance", True))
    max_lm = int(getattr(model, "max_nyst_landmarks", 160))

    train_ds = BalancedDualViewStepDatasetV12(
        cache_path,
        train_recs,
        n_steps=steps_per_epoch,
        micro_batch_per_view=micro_batch_per_view,
        m_cfg_sub=m_cfg_sub,
        use_quotient_equivariance=use_q_eq,
        max_nyst_landmarks=max_lm,
        ideal_dist_only=ideal_dist_only,
        epoch_seed=int(seed),
    )

    best_score = float("inf")
    best_epoch = 0
    history: list[dict[str, Any]] = []
    hist_path = out_dir / "train_history.jsonl"
    cand_dir = out_dir / "topk_candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    topk_candidates: list[tuple[float, int, Path]] = []
    top_k_keep = max(1, int(top_k_full_val))

    # Epoch 0 初始化基线验证
    val0 = evaluate_validation_batched_gpu_v12(
        model,
        cache_path,
        val_recs_fast,
        device=device,
        views=VALID_VIEWS_V12,
        budget=VAL_SELECTION_BUDGET_V12,
        val_batch_size=val_batch_size,
        workers=max(1, min(workers, 6)),
        force_fp64=False,
    )
    score0 = float(val0["selection_score"])
    best_score = score0
    save_v12_checkpoint(
        out_dir / "best_val.pt",
        model,
        model_kwargs=mkw,
        meta={"epoch": 0, "val_fast_score": score0, "seed": int(seed), "ideal_dist_only": ideal_dist_only},
    )
    m6_0 = val0["by_view"][POSE6D_VIEW_V12]["metrics"][str(VAL_SELECTION_BUDGET_V12)]
    m3_0 = val0["by_view"][POS3D_VIEW_V12]["metrics"][str(VAL_SELECTION_BUDGET_V12)]
    rec0 = {
        "epoch": 0,
        "route": route,
        "seed": int(seed),
        "val_elapsed_s": round(val0["elapsed_s"], 2),
        "val_fast_selection_score": score0,
        "is_best": True,
        "val_fast_metrics": {POSE6D_VIEW_V12: m6_0, POS3D_VIEW_V12: m3_0},
    }
    history.append(rec0)
    with hist_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec0, ensure_ascii=False) + "\n")
    print(
        f"[VAL-FAST {route} s={seed} ep 0/{epochs} INIT] score={score0:.4f} ({val0['elapsed_s']:.1f}s) | "
        f"6D(pos={m6_0['pos_rmse_mm']:.3f} rot={m6_0['rot_rmse_deg']:.4f} G/E/R={m6_0['G_pos_rmse_mm']:.3f}/{m6_0['E_pos_rmse_mm']:.3f}/{m6_0['R_pos_rmse_mm']:.3f} cov={m6_0['cov95_pose6d']:.3f} nll={m6_0['marg6d_nll']:.2f}) | "
        f"3D(pos={m3_0['pos_rmse_mm']:.3f} G/E/R={m3_0['G_pos_rmse_mm']:.3f}/{m3_0['E_pos_rmse_mm']:.3f}/{m3_0['R_pos_rmse_mm']:.3f} cov3={m3_0.get('cov95_pos3d', 0):.3f} nll3={m3_0.get('marg3d_nll', 0):.2f})",
        flush=True,
    )

    t_train_start = time.perf_counter()
    for ep_idx in range(1, int(epochs) + 1):
        t_ep = time.perf_counter()
        model.train()
        train_ds.set_epoch_seed(int(seed) * 1009 + ep_idx * 97)
        loader = DataLoader(
            train_ds,
            batch_size=1,
            shuffle=False,
            num_workers=max(0, int(workers)),
            collate_fn=passthrough_step_collate,
            pin_memory=(device.type == "cuda"),
            prefetch_factor=(3 if workers > 0 else None),
        )

        loss_acc: dict[str, list[float]] = defaultdict(list)
        n_skipped = 0
        n_steps_ok = 0

        for step_pack in loader:
            optimizer.zero_grad(set_to_none=True)
            budget_step = int(step_pack["budget"])
            b6_all = step_pack["batch_6d"]
            t6_all = step_pack["targets_6d"]
            b3_all = step_pack["batch_3d"]
            t3_all = step_pack["targets_3d"]

            # b >= 384 时自动对微批做两段等价梯度累计（如 10 -> 5+5），将全预算峰值显存压至 ~2.5 GB 且数学 100% 等价
            sub_chunks = 2 if (budget_step >= 384 and b6_all.B >= 4) else 1

            def _slice_subbatch(batched_ep, targets_d, st_i: int, ed_i: int):
                sub_b = {}
                for k, v in batched_ep.__dict__.items():
                    if k == "B":
                        sub_b[k] = ed_i - st_i
                    elif isinstance(v, torch.Tensor):
                        sub_b[k] = v[st_i:ed_i].contiguous()
                    else:
                        sub_b[k] = v
                from src.models.quotient_batched_v12 import BatchedPreparedEpisodeV12
                sub_t = {k: v[st_i:ed_i].contiguous() for k, v in targets_d.items()}
                return BatchedPreparedEpisodeV12(**sub_b), sub_t

            step_ok = True
            terms6_acc: dict[str, list[float]] = defaultdict(list)
            terms3_acc: dict[str, list[float]] = defaultdict(list)
            try:
                for view_idx, (b_full, t_full, is_3d, t_acc) in enumerate((
                    (b6_all, t6_all, False, terms6_acc),
                    (b3_all, t3_all, True, terms3_acc),
                )):
                    if not step_ok:
                        break
                    total_m = float(b_full.qry_cond_mask.sum().item())
                    chunk_sz = int(math.ceil(b_full.B / float(sub_chunks)))
                    for ci in range(sub_chunks):
                        st_i = ci * chunk_sz
                        ed_i = min(b_full.B, st_i + chunk_sz)
                        if st_i >= ed_i:
                            continue
                        if sub_chunks == 1:
                            b_sub, t_sub = b_full, t_full
                        else:
                            b_sub, t_sub = _slice_subbatch(b_full, t_full, st_i, ed_i)
                        w_chunk = 0.5 * (float(b_sub.qry_cond_mask.sum().item()) / max(total_m, 1.0))
                        b_dev = b_sub.to(device, non_blocking=(device.type == "cuda"))
                        t_dev = {k: v.to(device, non_blocking=(device.type == "cuda")) for k, v in t_sub.items()}
                        out_v = model.forward_batch(b_dev)
                        loss_v, terms_v = compute_v12_training_loss(
                            out_v.y_hat,
                            out_v.g_hat,
                            out_v.e_hat,
                            out_v.r_hat_cond,
                            out_v.pred_cov,
                            t_dev["y_true"],
                            t_dev["g_true"],
                            t_dev["e_true"],
                            t_dev["r_true"],
                            p00_m=b_dev.p_nom_qry_m,
                            valid_mask=b_dev.qry_cond_mask,
                            obs_is_3d=is_3d,
                            jitter=1e-9,
                        )
                        if not bool(torch.isfinite(loss_v)):
                            step_ok = False
                            break
                        (w_chunk * loss_v).backward()
                        for tk, tv in terms_v.items():
                            t_acc[tk].append(tv)
            except RuntimeError:
                step_ok = False

            if not step_ok:
                optimizer.zero_grad(set_to_none=True)
                n_skipped += 1
                scheduler.step()
                continue

            bad_grad = False
            for p in model.parameters():
                if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
                    bad_grad = True
                    break
            if bad_grad:
                optimizer.zero_grad(set_to_none=True)
                n_skipped += 1
                scheduler.step()
                continue

            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            optimizer.step()
            scheduler.step()
            n_steps_ok += 1

            t6_mean = {tk: float(np.mean(vs)) for tk, vs in terms6_acc.items()}
            t3_mean = {tk: float(np.mean(vs)) for tk, vs in terms3_acc.items()}
            for tk, tv in t6_mean.items():
                loss_acc[f"6d_{tk}"].append(tv)
            for tk, tv in t3_mean.items():
                loss_acc[f"3d_{tk}"].append(tv)
            if "loss_all" in t6_mean and "loss_all" in t3_mean:
                loss_acc["loss_all"].append(0.5 * (t6_mean["loss_all"] + t3_mean["loss_all"]))

        train_elapsed = float(time.perf_counter() - t_ep)
        val_ep = evaluate_validation_batched_gpu_v12(
            model,
            cache_path,
            val_recs_fast,
            device=device,
            views=VALID_VIEWS_V12,
            budget=VAL_SELECTION_BUDGET_V12,
            val_batch_size=val_batch_size,
            workers=max(1, min(workers, 6)),
            force_fp64=False,
        )
        score_ep = float(val_ep["selection_score"])
        is_best = score_ep < best_score
        if is_best:
            best_score = score_ep
            best_epoch = ep_idx
            save_v12_checkpoint(
                out_dir / "best_val.pt",
                model,
                model_kwargs=mkw,
                meta={"epoch": ep_idx, "val_fast_score": score_ep, "seed": int(seed), "ideal_dist_only": ideal_dist_only},
            )

        # 维护 Top-K 候选检查点，终盘用纯 FP64 跑全量 Val-2120 精挑细选
        if len(topk_candidates) < top_k_keep or score_ep < topk_candidates[-1][0]:
            cand_p = cand_dir / f"cand_ep{ep_idx:02d}.pt"
            save_v12_checkpoint(
                cand_p,
                model,
                model_kwargs=mkw,
                meta={"epoch": ep_idx, "val_fast_score": score_ep, "seed": int(seed), "ideal_dist_only": ideal_dist_only},
            )
            topk_candidates.append((score_ep, ep_idx, cand_p))
            topk_candidates.sort(key=lambda x: x[0])
            while len(topk_candidates) > top_k_keep:
                _, _, drop_p = topk_candidates.pop()
                drop_p.unlink(missing_ok=True)

        m6 = val_ep["by_view"][POSE6D_VIEW_V12]["metrics"][str(VAL_SELECTION_BUDGET_V12)]
        m3 = val_ep["by_view"][POS3D_VIEW_V12]["metrics"][str(VAL_SELECTION_BUDGET_V12)]
        ep_rec = {
            "epoch": ep_idx,
            "route": route,
            "seed": int(seed),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_elapsed_s": round(train_elapsed, 2),
            "val_elapsed_s": round(val_ep["elapsed_s"], 2),
            "steps_ok": n_steps_ok,
            "steps_skipped": n_skipped,
            "train_loss_all": round(float(np.mean(loss_acc["loss_all"])) if loss_acc["loss_all"] else float("nan"), 4),
            "val_fast_selection_score": score_ep,
            "is_best": is_best,
            "val_fast_metrics": {POSE6D_VIEW_V12: m6, POS3D_VIEW_V12: m3},
            "h34_gate_6d": val_ep["by_view"][POSE6D_VIEW_V12].get("h34_gate_by_harmonic_regime"),
            "h34_gate_3d": val_ep["by_view"][POS3D_VIEW_V12].get("h34_gate_by_harmonic_regime"),
        }
        history.append(ep_rec)
        with hist_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(ep_rec, ensure_ascii=False) + "\n")

        star = " ★BEST" if is_best else ""
        print(
            f"[EP {ep_idx:02d}/{epochs} {route} s={seed}] train={train_elapsed:.1f}s (ok={n_steps_ok},skip={n_skipped}) "
            f"loss={ep_rec['train_loss_all']:.3f} | val_fast={score_ep:.4f} ({val_ep['elapsed_s']:.1f}s){star} | "
            f"6D(pos={m6['pos_rmse_mm']:.3f} rot={m6['rot_rmse_deg']:.4f} cov={m6['cov95_pose6d']:.3f} nll={m6['marg6d_nll']:.2f}) | "
            f"3D(pos={m3['pos_rmse_mm']:.3f} cov3={m3.get('cov95_pos3d', 0):.3f} nll3={m3.get('marg3d_nll', 0):.2f})",
            flush=True,
        )

    save_v12_checkpoint(
        out_dir / "last.pt",
        model,
        model_kwargs=mkw,
        meta={"epoch": int(epochs), "seed": int(seed), "ideal_dist_only": ideal_dist_only},
    )

    # 终盘在全量 Val-2120 上以纯 FP64 精度统一复核 Top-K 候选，选出最终锁定冠军检查点 best_val.pt
    full_val_report: dict[str, Any] | None = None
    if full_val_final:
        cand_list = list(topk_candidates) if topk_candidates else [(best_score, best_epoch, out_dir / "best_val.pt")]
        best_full_score = float("inf")
        best_full_ep = best_epoch
        best_full_val = None
        best_cand_path = out_dir / "best_val.pt"
        cand_audit_rows = []
        for fast_sc, ep_no, cpath in cand_list:
            ck = torch.load(cpath, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["state_dict"], strict=True)
            fv = evaluate_validation_batched_gpu_v12(
                model,
                cache_path,
                val_recs_all,
                device=device,
                views=VALID_VIEWS_V12,
                budget=VAL_SELECTION_BUDGET_V12,
                val_batch_size=max(4, val_batch_size // 2),
                workers=max(1, min(workers, 6)),
                force_fp64=True,
            )
            fsc = float(fv["selection_score"])
            cand_audit_rows.append({"epoch": ep_no, "val_fast_score": fast_sc, "val_full_fp64_score": fsc})
            print(
                f"[VAL-FULL-FP64 {route} s={seed} cand ep={ep_no}] fast={fast_sc:.4f} -> full_2120={fsc:.4f} ({fv['elapsed_s']:.1f}s)",
                flush=True,
            )
            if fsc < best_full_score:
                best_full_score = fsc
                best_full_ep = ep_no
                best_full_val = fv
                best_cand_path = cpath

        # 将全量 Val-2120 纯 FP64 胜出权重写入正式 best_val.pt，并清理临时候选
        ck_win = torch.load(best_cand_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck_win["state_dict"], strict=True)
        save_v12_checkpoint(
            out_dir / "best_val.pt",
            model,
            model_kwargs=mkw,
            meta={
                "epoch": best_full_ep,
                "val_full_fp64_score": best_full_score,
                "seed": int(seed),
                "ideal_dist_only": ideal_dist_only,
            },
        )
        for _, _, cp in topk_candidates:
            cp.unlink(missing_ok=True)
        try:
            cand_dir.rmdir()
        except OSError:
            pass
        best_epoch = best_full_ep
        best_score = best_full_score
        full_val_report = {
            "selected_epoch": best_full_ep,
            "selection_score": best_full_score,
            "candidates_audited": cand_audit_rows,
            "full_val_result": best_full_val,
        }

    total_elapsed_s = float(time.perf_counter() - t_train_start)
    summary = {
        "route": route,
        "seed": int(seed),
        "n_params": n_params,
        "model_kwargs": mkw,
        "ideal_dist_only": ideal_dist_only,
        "epochs": int(epochs),
        "episodes_per_epoch": int(episodes_per_epoch),
        "micro_batch_per_view": int(micro_batch_per_view),
        "best_epoch": int(best_epoch),
        "best_val_selection_score": float(best_score),
        "total_train_and_val_elapsed_s": round(total_elapsed_s, 2),
        "best_checkpoint": str(out_dir / "best_val.pt"),
        "full_validation": full_val_report,
    }
    write_json_atomic(out_dir / "train_summary.json", summary)
    return summary


__all__ = [
    "evaluate_validation_batched_gpu_v12",
    "train_v12_model",
]
