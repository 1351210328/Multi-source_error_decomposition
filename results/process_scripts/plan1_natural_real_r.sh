#!/usr/bin/env bash
set -euo pipefail
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"
ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
DIR="$ROOT/logs/three_plans_r"
OUT_DIR="$ROOT/reports/probe_r_three_plans"
mkdir -p "$DIR" "$OUT_DIR"

cat <<'PY' > "$DIR/run_plan1_natural_r.py"
import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
from scipy.optimize import nnls
from scipy.spatial import cKDTree
import torch

ROOT = Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition")
CODE = ROOT / "code/releases/8dcaee211e454e723102d49afdfbc0748921a6e8"
OUT_JSON = ROOT / "reports/probe_r_three_plans/plan1_natural_real_r.json"
sys.path.insert(0, str(CODE))

from src.ger_v6.real_robots_v6 import build_real_request, build_real_request_6d
from V10.src.eval.eval_real_v10 import (
    Real3DAdapterV10,
    SEQUENCE_TO_PHYSICAL_ROBOT_V10,
    _resolve_mandatory_payload_v10,
    group_kfold_v10,
    load_all_real_robots_v10,
    subsample_iid_v10,
)
from V10.src.io import build_physics_operators_v10, validate_request_v10
from V10.src.metrics.metrics_v10 import (
    PredictionV10,
    chart_exp,
    project_chart_to_pos_mm_v10,
)
from V10.src.models.registry import make_v10_predictor_from_ckpt

MODELS = [
    ("ec_v4_het_s2",   str(ROOT / "experiments/v10_selected_champion/ec_nreml_v4_het_m160_best_val.pt")),
    ("ec_v4_homo_s3",  str(ROOT / "experiments/v10_rigorous_multiseed_5f2bc066/C1_m160_homo_s3/best_val.pt")),
    ("ec_v3_homo",     str(ROOT / "experiments/v10_rigorous_elbow_5f2bc066/ec_base_20ep/best_val.pt")),
    ("po_icnp_v3",     str(ROOT / "experiments/v10_rigorous_elbow_5f2bc066/po_icnp_v3_tuned/best_val.pt")),
    ("js_pno_v3",      str(ROOT / "experiments/v10_rigorous_elbow_5f2bc066/js_pno_v3_tuned/best_val.pt")),
    ("pfg_vnp_v2",     str(ROOT / "experiments/v10_round3_3cee1d76/pfg_vnp_v2_clean/best_val.pt")),
    ("se_pddeq_v2",    str(ROOT / "experiments/v10_round2_f837a8ba/se_pddeq/best_val.pt")),
]

def _rms3(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum(a ** 2, axis=-1))))

def _fit_objective_ge_ref_pos_mm(req, p00_qry_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """完全模型无关的外部统一物理参考基线（刚体岭 OLS + 非负线性弹性交替拟合），返回查询点 (ge_ref_pos_mm, Q_ge_qry_3m)。"""
    vreq = validate_request_v10(req)
    ops = build_physics_operators_v10(vreq, include_offaxis_18=True)
    y_w = ops.y_obs_stacked * ops.D_metric_stacked
    xg_w = ops.X_G_stacked * ops.D_metric_stacked[:, None]
    xe_w = ops.X_E_stacked * ops.D_metric_stacked[:, None]

    # SVD 稳定刚体最小二乘 + 2 步非负弹性交替（零神经网络参数，对所有 7 模型严格一致！）
    u, s, vt = np.linalg.svd(xg_w, full_matrices=False)
    s0 = max(float(s[0]), 1e-12)
    keep = s > (1e-3 * s0)
    u_k, s_k, vt_k = u[:, keep], s[keep], vt[keep, :]
    theta_e = np.zeros((xe_w.shape[1],), dtype=np.float64)
    for _ in range(3):
        res_e = y_w - xe_w @ theta_e
        theta_g = vt_k.T @ ((u_k.T @ res_e) / s_k)
        res_g = y_w - xg_w @ theta_g
        # 适度岭正则防病态列爆炸
        xe_aug = np.vstack([xe_w, 1e-2 * np.sqrt(len(y_w)) * np.eye(xe_w.shape[1])])
        y_aug = np.concatenate([res_g, np.zeros(xe_w.shape[1])])
        theta_e, _ = nnls(xe_aug, y_aug)
    res_e = y_w - xe_w @ theta_e
    theta_g = vt_k.T @ ((u_k.T @ res_e) / s_k)

    ge_qry_6d = np.einsum("qab,b->qa", ops.Phi_G_qry, theta_g) + np.einsum("qab,b->qa", ops.Phi_E_qry, theta_e)
    ge_ref_pos_mm = project_chart_to_pos_mm_v10(ge_qry_6d, p00_qry_m)

    # 构造查询点 3D 位置空间的刚体+弹性流形正交基 Q_ge，用于提取严格客观的“正交非刚体残余分量”
    m = len(p00_qry_m)
    phi_g_pos = np.stack([project_chart_to_pos_mm_v10(ops.Phi_G_qry[:, :, k], p00_qry_m) for k in range(ops.Phi_G_qry.shape[2])], axis=-1)
    phi_e_pos = np.stack([project_chart_to_pos_mm_v10(ops.Phi_E_qry[:, :, k], p00_qry_m) for k in range(ops.Phi_E_qry.shape[2])], axis=-1)
    B_ge = np.concatenate([phi_g_pos.reshape(m * 3, -1), phi_e_pos.reshape(m * 3, -1)], axis=1)
    u_q, s_q, _ = np.linalg.svd(B_ge, full_matrices=False)
    Q_ge = u_q[:, s_q > (1e-3 * max(float(s_q[0]), 1e-12))]
    return ge_ref_pos_mm, Q_ge

def _eval_model_plan1(item):
    tag, ckpt = item
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    predictor = make_v10_predictor_from_ckpt(ckpt, device="cpu")
    adapter_3d = Real3DAdapterV10(predictor)
    datasets = load_all_real_robots_v10(ROOT / "V8")

    per_seq = {}
    multiload_leak = {}
    repeat_struct = {}

    for ds in datasets:
        is_6d = ds.obs_rot_mats is not None
        folds = group_kfold_v10(ds.groups, k=5, seed=42)
        strata = ds.payload_kg if ds.payload_kg is not None else None
        pay_kg, pay_com = _resolve_mandatory_payload_v10(ds)

        err_raw_all, err_ge_all, err_ger_all = [], [], []
        err_ref_ge_all = []
        r_orth_hat_all, e_orth_ref_all = [], []
        # 记录每个查询点的真实误差与完整/GE预测，供重复构型可重复性检验
        q_idx_all, obs_pos_err_all, ge_hat_all, ger_hat_all, r_hat_all = [], [], [], [], []

        for fi, (sup_all, qry_idx) in enumerate(folds):
            sup_idx = subsample_iid_v10(sup_all, 512, seed=42 + 101 * fi + 512, strata=strata)
            p_nom_qry = ds.nominal_tcp_m[qry_idx, :3, 3]
            y_true_pos_mm = 1000.0 * (ds.obs_pos_m[qry_idx] - p_nom_qry)

            if is_6d:
                req, _ = build_real_request_6d(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    payload_override_kg=pay_kg, payload_com_override_m=pay_com,
                )
                pred = PredictionV10.from_legacy(predictor(req))
                t_full = chart_exp(pred.y_hat) @ ds.nominal_tcp_m[qry_idx]
                t_ge = chart_exp(pred.g_hat + pred.e_hat) @ ds.nominal_tcp_m[qry_idx]
                err_ger = 1000.0 * (ds.obs_pos_m[qry_idx] - t_full[:, :3, 3])
                err_ge = 1000.0 * (ds.obs_pos_m[qry_idx] - t_ge[:, :3, 3])
                r_pos_mm = project_chart_to_pos_mm_v10(pred.r_hat_cond, p_nom_qry)
                ger_pos_mm = 1000.0 * (t_full[:, :3, 3] - p_nom_qry)
                ge_pos_mm = 1000.0 * (t_ge[:, :3, 3] - p_nom_qry)
            else:
                req, y_qry_mm = build_real_request(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    payload_override_kg=pay_kg, payload_com_override_m=pay_com,
                )
                pred3 = adapter_3d(req)
                y_true_pos_mm = y_qry_mm
                ger_pos_mm = pred3.y_pos_mm
                ge_pos_mm = pred3.g_pos_mm + pred3.e_pos_mm
                r_pos_mm = pred3.r_pos_mm
                err_ger = y_qry_mm - ger_pos_mm
                err_ge = y_qry_mm - ge_pos_mm

            ge_ref_mm, Q_ge = _fit_objective_ge_ref_pos_mm(req, p_nom_qry)
            e_ref = y_true_pos_mm - ge_ref_mm

            # 投影到与外部客观 GE 流形正交的纯非刚体子空间（杜绝 G-R 互换虚增！）
            ef = e_ref.reshape(-1)
            rf = r_pos_mm.reshape(-1)
            e_orth = (ef - Q_ge @ (Q_ge.T @ ef)).reshape(-1, 3)
            r_orth = (rf - Q_ge @ (Q_ge.T @ rf)).reshape(-1, 3)

            err_raw_all.append(y_true_pos_mm)
            err_ge_all.append(err_ge)
            err_ger_all.append(err_ger)
            err_ref_ge_all.append(e_ref)
            e_orth_ref_all.append(e_orth)
            r_orth_hat_all.append(r_orth)

            q_idx_all.append(qry_idx)
            obs_pos_err_all.append(y_true_pos_mm)
            ge_hat_all.append(ge_pos_mm)
            ger_hat_all.append(ger_pos_mm)
            r_hat_all.append(r_pos_mm)

        raw_cat = np.vstack(err_raw_all)
        ge_cat = np.vstack(err_ge_all)
        ger_cat = np.vstack(err_ger_all)
        ref_cat = np.vstack(err_ref_ge_all)
        eo_cat = np.vstack(e_orth_ref_all)
        ro_cat = np.vstack(r_orth_hat_all)

        rmse_raw = _rms3(raw_cat)
        rmse_ge = _rms3(ge_cat)
        rmse_ger = _rms3(ger_cat)
        rmse_ref_ge = _rms3(ref_cat)
        # 客观正交非刚体子空间上的 RMSE、解释方差 R^2 和净消除率
        eo_rms = _rms3(eo_cat)
        ro_err_rms = _rms3(eo_cat - ro_cat)
        r2_obj_orth = float(1.0 - np.sum((eo_cat - ro_cat) ** 2) / max(float(np.sum(eo_cat ** 2)), 1e-12))
        cos_obj_orth = float(np.dot(eo_cat.reshape(-1), ro_cat.reshape(-1)) / max(float(np.linalg.norm(eo_cat) * np.linalg.norm(ro_cat)), 1e-12))

        per_seq[ds.name] = {
            "physical_robot": SEQUENCE_TO_PHYSICAL_ROBOT_V10.get(ds.name, ds.name),
            "mode": "6D" if is_6d else "3D",
            "rmse_uncalibrated_mm": rmse_raw,
            "rmse_ref_ge_ols_mm": rmse_ref_ge,
            "rmse_model_ge_only_mm": rmse_ge,
            "rmse_model_ger_full_mm": rmse_ger,
            "r_net_gain_over_model_ge_mm": rmse_ge - rmse_ger,
            "r_net_gain_over_ref_ge_mm": rmse_ref_ge - rmse_ger,
            "obj_orth_nonge_rms_mm": eo_rms,
            "obj_orth_r_pred_err_mm": ro_err_rms,
            "obj_orth_r2": r2_obj_orth,
            "obj_orth_corr": cos_obj_orth,
        }

        # 指标 1B：多负载同构型 R 负载零泄漏检验（1,960 对真实变载同构型）
        if ds.payload_kg is not None and len(np.unique(np.round(ds.payload_kg, 2))) >= 2:
            loads_sorted = sorted(np.unique(np.round(ds.payload_kg, 2)).tolist())
            pair_blocks = []
            if ds.name == "Ext_KUKA_Romano_3Load" and len(ds.q_rad) == 1152:
                base_idx = np.arange(384, dtype=int)
                pair_blocks.append(np.column_stack((base_idx, base_idx + 384)))
                pair_blocks.append(np.column_stack((base_idx, base_idx + 768)))
            else:
                m_lo, m_hi = loads_sorted[0], loads_sorted[-1]
                idx_lo = np.where(np.isclose(np.round(ds.payload_kg, 2), m_lo))[0]
                idx_hi = np.where(np.isclose(np.round(ds.payload_kg, 2), m_hi))[0]
                tree = cKDTree(ds.q_rad[idx_hi])
                dists, nn = tree.query(ds.q_rad[idx_lo], k=1)
                matched = dists < 1e-3
                if np.any(matched):
                    pair_blocks.append(np.column_stack((idx_lo[matched], idx_hi[nn[matched]])))
            pairs = np.vstack(pair_blocks)
            dr_leak_list = []
            for fi, (sup_all, qry_idx) in enumerate(folds):
                qry_set = set(qry_idx.tolist())
                fp = np.array([p for p in pairs if int(p[0]) in qry_set and int(p[1]) in qry_set], dtype=int)
                if len(fp) == 0:
                    continue
                sup_idx = subsample_iid_v10(sup_all, 256, seed=42 + 101 * fi + 256, strata=ds.payload_kg)
                qry_both = np.concatenate((fp[:, 0], fp[:, 1]))
                req_p, _ = build_real_request(ds, sup_idx, qry_both, include_chain=True, include_load=True)
                p3 = adapter_3d(req_p)
                mp_n = len(fp)
                dr_leak_list.append(p3.r_pos_mm[mp_n:] - p3.r_pos_mm[:mp_n])
            dr_leak = np.vstack(dr_leak_list)
            multiload_leak[ds.name] = {
                "n_pairs": int(len(dr_leak)),
                "r_load_leak_rms_mm": _rms3(dr_leak),
                "r_load_leak_max_mm": float(np.max(np.linalg.norm(dr_leak, axis=-1))),
            }

        # 指标 1C：可重复非刚体结构 vs 随机/多逼近抖动剥离（针对同构型重复采样数据：UNIMORE KR210 6逼近方向 & KR300 同构型）
        if ds.name in ("Ext_KUKA_Romano_3Load", "KR300_SW1", "KR300_SW2"):
            q_all = np.concatenate(q_idx_all)
            y_all = np.vstack(obs_pos_err_all)
            ge_a = np.vstack(ge_hat_all)
            ger_a = np.vstack(ger_hat_all)
            # 按 (唯一构型簇 group, 负载档位) 分组求可重复真均值 vs 单次抖动噪声
            pay_r = np.round(pay_kg[q_all], 2)
            buckets = defaultdict(list)
            for idx_row, (g_id, p_val) in enumerate(zip(ds.groups[q_all], pay_r)):
                buckets[(int(g_id), float(p_val))].append(idx_row)
            rep_err_ge, rep_err_ger, noise_floor_list = [], [], []
            for idxs in buckets.values():
                if len(idxs) >= 2:
                    y_bar = np.mean(y_all[idxs], axis=0)
                    ge_bar = np.mean(ge_a[idxs], axis=0)
                    ger_bar = np.mean(ger_a[idxs], axis=0)
                    rep_err_ge.append(y_bar - ge_bar)
                    rep_err_ger.append(y_bar - ger_bar)
                    for r_i in idxs:
                        noise_floor_list.append(y_all[r_i] - y_bar)
            if rep_err_ge:
                repeat_struct[ds.name] = {
                    "n_repeated_cells": len(rep_err_ge),
                    "irreducible_repeat_noise_rms_mm": _rms3(np.vstack(noise_floor_list)),
                    "repeatable_signal_err_ge_only_mm": _rms3(np.vstack(rep_err_ge)),
                    "repeatable_signal_err_ger_full_mm": _rms3(np.vstack(rep_err_ger)),
                    "repeatable_signal_gain_pct": float(100.0 * (_rms3(np.vstack(rep_err_ge)) - _rms3(np.vstack(rep_err_ger))) / max(_rms3(np.vstack(rep_err_ge)), 1e-12)),
                }

    # 按 9 台独立物理机械臂等权宏平均汇总
    by_rob = defaultdict(list)
    for seq_name, info in per_seq.items():
        by_rob[info["physical_robot"]].append(info)
    metric_keys = [
        "rmse_uncalibrated_mm", "rmse_ref_ge_ols_mm", "rmse_model_ge_only_mm", "rmse_model_ger_full_mm",
        "r_net_gain_over_model_ge_mm", "r_net_gain_over_ref_ge_mm",
        "obj_orth_nonge_rms_mm", "obj_orth_r_pred_err_mm", "obj_orth_r2", "obj_orth_corr",
    ]
    per_rob = {
        rid: {k: float(np.mean([it[k] for it in items])) for k in metric_keys}
        for rid, items in sorted(by_rob.items())
    }
    macro9 = {k: float(np.mean([d[k] for d in per_rob.values()])) for k in metric_keys}
    mean6d = {k: float(np.mean([v[k] for v in per_seq.values() if v["mode"] == "6D"])) for k in metric_keys}
    mean3d = {k: float(np.mean([v[k] for v in per_seq.values() if v["mode"] == "3D"])) for k in metric_keys}
    dt = time.perf_counter() - t0
    print(f"[Plan1 DONE] {tag:14s} ({dt:5.1f}s) | 9-rob: RefGE={macro9['rmse_ref_ge_ols_mm']:.4f} ModelGE={macro9['rmse_model_ge_only_mm']:.4f} GER={macro9['rmse_model_ger_full_mm']:.4f} | ObjOrthR2={macro9['obj_orth_r2']:+.4f} ObjOrthErr={macro9['obj_orth_r_pred_err_mm']:.4f}", flush=True)
    return tag, {
        "elapsed_s": dt,
        "macro_9_robots": macro9,
        "mean_6d": mean6d,
        "mean_3d": mean3d,
        "per_sequence": per_seq,
        "multiload_r_leak": multiload_leak,
        "repeatable_structure": repeat_struct,
    }

def main():
    t0 = time.perf_counter()
    print("[PLAN 1: NATURAL REAL-ROBOT R VERIFICATION (ZERO SYNTHETIC PROBE)] 7 models x 12 seqs x 5 folds", flush=True)
    ctx = mp.get_context("spawn")
    results = {}
    with ProcessPoolExecutor(max_workers=7, mp_context=ctx) as pool:
        for tag, res in pool.map(_eval_model_plan1, MODELS):
            results[tag] = res

    payload = {"elapsed_s": time.perf_counter() - t0, "models": results}
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=========================================================================================================")
    print("PLAN 1 SUMMARY (9 PHYSICAL ROBOTS MACRO-AVG, ZERO SYNTHETIC PROBE, b=512/b_max)")
    print("=========================================================================================================")
    print(f"{'Model':14s} | {'RefGE':>7s} {'ModGE':>7s} {'FullGER':>7s} {'Gain/Ref':>8s} | {'OrthNonGE':>9s} {'OrthRErr':>8s} {'OrthR2':>7s} {'OrthCor':>7s} | {'LoadLeak':>8s}")
    print("-" * 105)
    for tag, _ in MODELS:
        m9 = results[tag]["macro_9_robots"]
        ml = results[tag]["multiload_r_leak"]
        leak = float(np.mean([v["r_load_leak_rms_mm"] for v in ml.values()])) if ml else 0.0
        print(
            f"{tag:14s} | {m9['rmse_ref_ge_ols_mm']:7.4f} {m9['rmse_model_ge_only_mm']:7.4f} "
            f"{m9['rmse_model_ger_full_mm']:7.4f} {m9['r_net_gain_over_ref_ge_mm']:+8.4f} | "
            f"{m9['obj_orth_nonge_rms_mm']:9.4f} {m9['obj_orth_r_pred_err_mm']:8.4f} "
            f"{m9['obj_orth_r2']:+7.4f} {m9['obj_orth_corr']:+7.4f} | {leak:8.5f}"
        )

    print("\n>>> Plan 1 Repeatable Non-Rigid Structure vs Irreducible Noise (UNIMORE KR210 6-dir & KR300):")
    for seq in ("Ext_KUKA_Romano_3Load", "KR300_SW1", "KR300_SW2"):
        print(f"  -- {seq} --")
        for tag, _ in MODELS:
            rs = results[tag]["repeatable_structure"].get(seq)
            if rs:
                print(
                    f"    {tag:14s}: noise_floor={rs['irreducible_repeat_noise_rms_mm']:.4f}mm | "
                    f"rep_sig_err GE_only={rs['repeatable_signal_err_ge_only_mm']:.4f} -> GER={rs['repeatable_signal_err_ger_full_mm']:.4f}mm "
                    f"(gain={rs['repeatable_signal_gain_pct']:+.1f}%)"
                )
    print(f"\nSaved Plan 1 JSON to: {OUT_JSON} ({payload['elapsed_s']:.1f}s)")

if __name__ == "__main__":
    main()
PY
"$PY" -u "$DIR/run_plan1_natural_r.py"
