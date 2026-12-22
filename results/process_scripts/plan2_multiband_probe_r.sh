#!/usr/bin/env bash
set -euo pipefail
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"
ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
DIR="$ROOT/logs/three_plans_r"
OUT_DIR="$ROOT/reports/probe_r_three_plans"
mkdir -p "$DIR" "$OUT_DIR"

cat <<'PY' > "$DIR/run_plan2_multiband_r.py"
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
import torch

ROOT = Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition")
CODE = ROOT / "code/releases/8dcaee211e454e723102d49afdfbc0748921a6e8"
OUT_JSON = ROOT / "reports/probe_r_three_plans/plan2_multiband_probe_r.json"
sys.path.insert(0, str(CODE))

from src.ger_v6.r_field_v6 import tcp_jacobian_and_chart_map
from src.ger_v6.real_robots_v6 import build_real_request, build_real_request_6d
from V10.src.eval.eval_real_v10 import (
    Real3DAdapterV10,
    SEQUENCE_TO_PHYSICAL_ROBOT_V10,
    _build_ge_manifold_on_unique_q,
    _extract_robot_chain_arrays,
    _resolve_mandatory_payload_v10,
    group_kfold_v10,
    load_all_real_robots_v10,
    subsample_iid_v10,
)
from V10.src.metrics.metrics_v10 import (
    PredictionV10,
    chart_exp,
    project_chart_to_pos_mm_v10,
    score_delta_pos_rmse_mm,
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

BANDS = ("L_wide_w085", "M_local_w025", "H_reducer_harm234")

def _construct_band_probe(ds, band: str, target_pos_rms_mm: float = 0.65, seed: int = 3003) -> np.ndarray:
    """在唯一 6D 关节构型空间构造三档物理清晰分层的非刚体探针，并统一向 60 维 G+E 流形严格正交提纯。"""
    rng = np.random.default_rng(seed)
    pre, post, axes, flange, _, _, _ = _extract_robot_chain_arrays(ds)
    q_quant = np.round(ds.q_rad / 1e-5).astype(np.int64)
    _, first_idx, inv_u = np.unique(q_quant, axis=0, return_index=True, return_inverse=True)
    u_q = ds.q_rad[first_idx]
    m = len(u_q)

    chain_dict = {"before": pre, "after": post, "axes": axes, "flange": flange}
    _, j_tcp, m_map = tcp_jacobian_and_chart_map(chain_dict, u_q)

    q_min = u_q.min(axis=0)
    q_span = np.maximum(u_q.max(axis=0) - q_min, 1e-3)
    u_norm = (u_q - q_min[None, :]) / q_span[None, :]

    if band == "L_wide_w085":
        n_centers = min(48, max(12, m // 2))
        centers_u = u_norm[rng.choice(m, size=n_centers, replace=False)]
        dists = np.linalg.norm(u_norm[:, None, :] - centers_u[None, :, :], axis=-1) / 0.85
        r_clamped = np.minimum(dists, 1.0)
        phi = ((1.0 - r_clamped) ** 4) * (4.0 * r_clamped + 1.0)
        dq_probe = phi @ rng.normal(0.0, 1.0, size=(n_centers, 6))
    elif band == "M_local_w025":
        # 短程局部非刚体畸变（核半径缩小 3.4 倍至 0.25，中高频局部特征）
        n_centers = min(64, max(16, m // 2))
        centers_u = u_norm[rng.choice(m, size=n_centers, replace=False)]
        dists = np.linalg.norm(u_norm[:, None, :] - centers_u[None, :, :], axis=-1) / 0.25
        r_clamped = np.minimum(dists, 1.0)
        phi = ((1.0 - r_clamped) ** 4) * (4.0 * r_clamped + 1.0)
        dq_probe = phi @ rng.normal(0.0, 1.0, size=(n_centers, 6))
    elif band == "H_reducer_harm234":
        # 真实工业减速器高阶圆周周期传动纹波（2x / 3x / 4x 机械圆周谐波）
        dq_probe = np.zeros((m, 6), dtype=np.float64)
        for h, amp in ((2, 1.0), (3, 0.7), (4, 0.45)):
            a_h = rng.normal(0.0, amp, size=(1, 6))
            b_h = rng.normal(0.0, amp, size=(1, 6))
            dq_probe += a_h * np.cos(h * u_q) + b_h * np.sin(h * u_q)
    else:
        raise ValueError(band)

    xi_raw_u = np.einsum("nij,nj->ni", m_map, np.einsum("nij,nj->ni", j_tcp, dq_probe))
    metric_w = np.array([1.0, 1.0, 1.0, 1000.0, 1000.0, 1000.0], dtype=np.float64)[None, :]
    basis = _build_ge_manifold_on_unique_q(ds, u_q)
    U, s_vals, _ = np.linalg.svd(basis, full_matrices=False)
    U_orth = U[:, s_vals > (1e-6 * s_vals[0])]

    v_w = (xi_raw_u * metric_w).reshape(-1)
    v_w_orth = v_w - U_orth @ (U_orth.T @ v_w)
    v_w_orth = v_w_orth - U_orth @ (U_orth.T @ v_w_orth)
    xi_orth_u = v_w_orth.reshape(m, 6) / metric_w

    xi_orth = xi_orth_u[inv_u]
    pos_probe_mm = project_chart_to_pos_mm_v10(xi_orth, ds.nominal_tcp_m[:, :3, 3])
    cur_rms = float(np.sqrt(np.mean(np.sum(pos_probe_mm ** 2, axis=-1))))
    xi_orth *= (target_pos_rms_mm / max(cur_rms, 1e-12))
    return xi_orth

def _eval_one_model_band(task):
    tag, ckpt, band = task
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    predictor = make_v10_predictor_from_ckpt(ckpt, device="cpu")
    adapter_3d = Real3DAdapterV10(predictor)
    datasets = load_all_real_robots_v10(ROOT / "V8")

    per_seq = {}
    for ds in datasets:
        is_6d = ds.obs_rot_mats is not None
        xi_probe = _construct_band_probe(ds, band=band, target_pos_rms_mm=0.65, seed=3003)
        dT = chart_exp(xi_probe)
        obs_pos_inj = ds.obs_pos_m + (dT[:, :3, 3] + np.einsum("nij,nj->ni", dT[:, :3, :3] - np.eye(3)[None], ds.obs_pos_m))
        obs_rot_inj = np.einsum("nij,njk->nik", dT[:, :3, :3], ds.obs_rot_mats) if is_6d else None
        dR_true = 1000.0 * (obs_pos_inj - ds.obs_pos_m)

        folds = group_kfold_v10(ds.groups, k=5, seed=42)
        strata = ds.payload_kg if ds.payload_kg is not None else None
        pay_kg, pay_com = _resolve_mandatory_payload_v10(ds)

        dy_all, dr_all, dg_all, gt_all = [], [], [], []
        for fi, (sup_all, qry_idx) in enumerate(folds):
            sup_idx = subsample_iid_v10(sup_all, 256, seed=42 + 101 * fi + 256, strata=strata)
            pn = ds.nominal_tcp_m[qry_idx, :3, 3]
            if is_6d:
                req0, _ = build_real_request_6d(ds, sup_idx, qry_idx, include_chain=True, include_load=True, payload_override_kg=pay_kg, payload_com_override_m=pay_com)
                req1, _ = build_real_request_6d(ds, sup_idx, qry_idx, include_chain=True, include_load=True, obs_pos_override_m=obs_pos_inj, obs_rot_override_mats=obs_rot_inj, payload_override_kg=pay_kg, payload_com_override_m=pay_com)
                p0 = PredictionV10.from_legacy(predictor(req0))
                p1 = PredictionV10.from_legacy(predictor(req1))
                dy_all.append(project_chart_to_pos_mm_v10(p1.y_hat - p0.y_hat, pn))
                dr_all.append(project_chart_to_pos_mm_v10(p1.r_hat_cond - p0.r_hat_cond, pn))
                dg_all.append(project_chart_to_pos_mm_v10(p1.g_hat - p0.g_hat, pn))
            else:
                req0, _ = build_real_request(ds, sup_idx, qry_idx, include_chain=True, include_load=True, payload_override_kg=pay_kg, payload_com_override_m=pay_com)
                req1, _ = build_real_request(ds, sup_idx, qry_idx, include_chain=True, include_load=True, obs_pos_override_m=obs_pos_inj, payload_override_kg=pay_kg, payload_com_override_m=pay_com)
                p0 = adapter_3d(req0)
                p1 = adapter_3d(req1)
                dy_all.append(p1.y_pos_mm - p0.y_pos_mm)
                dr_all.append(p1.r_pos_mm - p0.r_pos_mm)
                dg_all.append(p1.g_pos_mm - p0.g_pos_mm)
            gt_all.append(dR_true[qry_idx])

        dy_c, dr_c, dg_c, gt_c = np.vstack(dy_all), np.vstack(dr_all), np.vstack(dg_all), np.vstack(gt_all)
        per_seq[ds.name] = {
            "physical_robot": SEQUENCE_TO_PHYSICAL_ROBOT_V10.get(ds.name, ds.name),
            "gt_rms_mm": float(np.sqrt(np.mean(np.sum(gt_c ** 2, axis=-1)))),
            "rmse_dy_mm": score_delta_pos_rmse_mm(dy_c, gt_c),
            "rmse_dR_mm": score_delta_pos_rmse_mm(dr_c, gt_c),
            "dG_leak_rms_mm": float(np.sqrt(np.mean(np.sum(dg_c ** 2, axis=-1)))),
        }

    # 12 序列均值 + 9 物理机宏平均
    keys = ("rmse_dy_mm", "rmse_dR_mm", "dG_leak_rms_mm")
    mean12 = {k: float(np.mean([v[k] for v in per_seq.values()])) for k in keys}
    by_rob = defaultdict(list)
    for v in per_seq.values():
        by_rob[v["physical_robot"]].append(v)
    macro9 = {k: float(np.mean([np.mean([it[k] for it in items]) for items in by_rob.values()])) for k in keys}
    dt = time.perf_counter() - t0
    print(f"[Plan2 DONE] {tag:14s} | {band:17s} ({dt:5.1f}s) | 12-seq: Δy={mean12['rmse_dy_mm']:.4f} ΔR={mean12['rmse_dR_mm']:.4f} ΔG_leak={mean12['dG_leak_rms_mm']:.4f}", flush=True)
    return tag, band, {"elapsed_s": dt, "mean_12_seq": mean12, "macro_9_robots": macro9, "per_sequence": per_seq}

def main():
    t0 = time.perf_counter()
    tasks = [(tag, ckpt, band) for tag, ckpt in MODELS for band in BANDS]
    print(f"[PLAN 2: MULTIBAND PHYSICAL PROBE R BENCHMARK] {len(tasks)} parallel tasks (7 models x 3 bands)", flush=True)
    ctx = mp.get_context("spawn")
    results = defaultdict(dict)
    with ProcessPoolExecutor(max_workers=21, mp_context=ctx) as pool:
        for tag, band, res in pool.map(_eval_one_model_band, tasks):
            results[tag][band] = res

    payload = {"elapsed_s": time.perf_counter() - t0, "bands": list(BANDS), "models": dict(results)}
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=========================================================================================================")
    print("PLAN 2 SUMMARY: MULTIBAND CONTROLLED R PROBE (12-SEQ MEAN / 9-ROBOT MACRO, b=256)")
    print("=========================================================================================================")
    for band in BANDS:
        print(f"\n>>> Band: {band}")
        print(f"{'Model':14s} | {'12s Δy':>8s} {'12s ΔR':>8s} {'12s ΔG_lk':>9s} | {'9r Δy':>8s} {'9r ΔR':>8s} {'9r ΔG_lk':>9s}")
        print("-" * 78)
        for tag, _ in MODELS:
            m12 = results[tag][band]["mean_12_seq"]
            m9 = results[tag][band]["macro_9_robots"]
            print(
                f"{tag:14s} | {m12['rmse_dy_mm']:8.4f} {m12['rmse_dR_mm']:8.4f} {m12['dG_leak_rms_mm']:9.4f} | "
                f"{m9['rmse_dy_mm']:8.4f} {m9['rmse_dR_mm']:8.4f} {m9['dG_leak_rms_mm']:9.4f}"
            )
    print(f"\nSaved Plan 2 JSON to: {OUT_JSON} ({payload['elapsed_s']:.1f}s)")

if __name__ == "__main__":
    main()
PY
"$PY" -u "$DIR/run_plan2_multiband_r.py"
