#!/usr/bin/env python3
"""V10 全量 19 个模型真机 5 折折外（Out-of-Fold）逐样本误差导出脚本。

功能与严格一致性约束：
1. 覆盖全部 19 个模型：
   - 冠军（1）：`champion_ec_v4_het`（即 `ec_v4_het_s2`）
   - 外部 8 大 SOTA（8）：`poe_vjm_ls`、`poe_vjm_kron_krig`、`universal_reml_gp`、`phys_res_mlp`、
     `phys_tnp_d`、`anp_multihead`、`phys_dkt`、`phys_deeponet`
   - 内部平行路线、前代与 3 种子（10）：`po_icnp_v3`、`js_pno_v3`、`pfg_vnp_v2`、`se_pddeq_v2`、
     `ec_v3_homo`、`ec_v4_het_s1`、`ec_v4_het_s3`、`ec_v4_homo_s1`、`ec_v4_homo_s2`、`ec_v4_homo_s3`
2. 严格复用 `src/eval/eval_real_v10.py` 的划分、预算抽样、物理变换与评估公式，逐点导出：
   - 实验一（全 7 档预算 `8, 16, 32, 64, 128, 256, 512`，12 序列合计 16,085 真实位姿）：
     `pos_err_mm`、`rot_err_deg`（仅 6D）、`in_cov95`、`nll` 与 `fold_id`；
   - 实验二（`budget=256` 受控单源物理差分 + `budget=512` 纯真机天然 R 验证）：
     `delta_G`、`delta_E_nat`（1,960 对同构型变载）、`delta_E_6d`（4,900 点 6D 变载）、
     `delta_R` 与 `natural_R` 逐点能量分解项。
3. 每模型导出后立即读取既有 `*_real.json` 执行逐序列逐预算硬对齐断言（最大绝对误差 `< 1e-5`），
   不通过直接报错退出，防止任何口径漂移。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.baselines import (  # noqa: E402
    CLASSICAL_SOTA_NAMES,
    META_SOTA_NAMES,
    make_sota_baseline_predictor,
)
from src.core.kinematics import chart_exp  # noqa: E402
from src.core.physics_field import ElasticSpecV10, build_ortho_axes, deform_v10  # noqa: E402
from src.core.real_robots import (  # noqa: E402
    RealRobotDatasetV10,
    build_real_request,
    build_real_request_6d,
    chain_fk_all,
)
from src.core.types import UnifiedRequestV10, write_json_atomic  # noqa: E402
from src.eval.eval_real_v10 import (  # noqa: E402
    REAL_BUDGETS_V10,
    Real3DAdapterV10,
    _construct_orthogonal_joint_probe_v10,
    _extract_robot_chain_arrays,
    _fit_objective_ge_ref_pos_mm_v10,
    _resolve_mandatory_payload_v10,
    group_kfold_v10,
    load_all_real_robots_v10,
    subsample_iid_v10,
)
from src.metrics.metrics_v10 import (  # noqa: E402
    CHI2_3D_95,
    CHI2_6D_95,
    LOG_2PI,
    PredictionV10,
    project_chart_to_pos_mm_v10,
    project_cov_to_pos_mm2_v10,
)
from src.models.registry import make_v10_predictor_from_ckpt  # noqa: E402

# 全部 19 个待导出模型清单（严格核验与服务器检查点/参考 JSON 一一对应）
MODEL_REGISTRY: list[dict[str, Any]] = [
    # 冠军（1）
    {
        "tag": "champion_ec_v4_het",
        "kind": "v10_ckpt",
        "name": "ec_v4_het_s2",
        "ckpt": "results/champion/ec_nreml_v4_het_m160_best_val.pt",
        "ref_json": "results/sota_benchmarks/eval/champion_ec_v4_het_real.json",
    },
    # 外部 4 个经典 SOTA 基线
    {
        "tag": "poe_vjm_ls",
        "kind": "sota",
        "name": "poe_vjm_ls",
        "ckpt": None,
        "ref_json": "results/sota_benchmarks/eval/poe_vjm_ls_real.json",
    },
    {
        "tag": "poe_vjm_kron_krig",
        "kind": "sota",
        "name": "poe_vjm_kron_krig",
        "ckpt": None,
        "ref_json": "results/sota_benchmarks/eval/poe_vjm_kron_krig_real.json",
    },
    {
        "tag": "universal_reml_gp",
        "kind": "sota",
        "name": "universal_reml_gp",
        "ckpt": None,
        "ref_json": "results/sota_benchmarks/eval/universal_reml_gp_real.json",
    },
    {
        "tag": "phys_res_mlp",
        "kind": "sota",
        "name": "phys_res_mlp",
        "ckpt": None,
        "ref_json": "results/sota_benchmarks/eval/phys_res_mlp_real.json",
    },
    # 外部 4 个跨机械臂元学习 SOTA 基线
    {
        "tag": "phys_tnp_d",
        "kind": "sota",
        "name": "phys_tnp_d",
        "ckpt": "results/sota_benchmarks/meta/phys_tnp_d/best_val.pt",
        "ref_json": "results/sota_benchmarks/eval/phys_tnp_d_real.json",
    },
    {
        "tag": "anp_multihead",
        "kind": "sota",
        "name": "anp_multihead",
        "ckpt": "results/sota_benchmarks/meta/anp_multihead/best_val.pt",
        "ref_json": "results/sota_benchmarks/eval/anp_multihead_real.json",
    },
    {
        "tag": "phys_dkt",
        "kind": "sota",
        "name": "phys_dkt",
        "ckpt": "results/sota_benchmarks/meta/phys_dkt/best_val.pt",
        "ref_json": "results/sota_benchmarks/eval/phys_dkt_real.json",
    },
    {
        "tag": "phys_deeponet",
        "kind": "sota",
        "name": "phys_deeponet",
        "ckpt": "results/sota_benchmarks/meta/phys_deeponet/best_val.pt",
        "ref_json": "results/sota_benchmarks/eval/phys_deeponet_real.json",
    },
    # 内部平行路线、前代与 3 种子（10）
    {
        "tag": "po_icnp_v3",
        "kind": "v10_ckpt",
        "name": "po_icnp_v3",
        "ckpt": "results/validation_and_ablation/v10_rigorous_elbow_5f2bc066/po_icnp_v3_tuned/best_val.pt",
        "ref_json": "results/formal_test/real/po_icnp_v3_real.json",
    },
    {
        "tag": "js_pno_v3",
        "kind": "v10_ckpt",
        "name": "js_pno_v3",
        "ckpt": "results/validation_and_ablation/v10_rigorous_elbow_5f2bc066/js_pno_v3_tuned/best_val.pt",
        "ref_json": "results/formal_test/real/js_pno_v3_real.json",
    },
    {
        "tag": "pfg_vnp_v2",
        "kind": "v10_ckpt",
        "name": "pfg_vnp_v2",
        "ckpt": "results/validation_and_ablation/v10_round3_3cee1d76/pfg_vnp_v2_clean/best_val.pt",
        "ref_json": "results/formal_test/real/pfg_vnp_v2_real.json",
    },
    {
        "tag": "se_pddeq_v2",
        "kind": "v10_ckpt",
        "name": "se_pddeq_v2",
        "ckpt": "results/validation_and_ablation/v10_round2_f837a8ba/se_pddeq/best_val.pt",
        "ref_json": "results/formal_test/real/se_pddeq_v2_real.json",
    },
    {
        "tag": "ec_v3_homo",
        "kind": "v10_ckpt",
        "name": "ec_v3_homo",
        "ckpt": "results/validation_and_ablation/v10_rigorous_elbow_5f2bc066/ec_base_20ep/best_val.pt",
        "ref_json": "results/formal_test/real/ec_v3_homo_real.json",
    },
    {
        "tag": "ec_v4_het_s1",
        "kind": "v10_ckpt",
        "name": "ec_v4_het_s1",
        "ckpt": "results/validation_and_ablation/v10_rigorous_multiseed_5f2bc066/C2_m160_het_s1/best_val.pt",
        "ref_json": "results/formal_test/real/ec_v4_het_s1_real.json",
    },
    {
        "tag": "ec_v4_het_s3",
        "kind": "v10_ckpt",
        "name": "ec_v4_het_s3",
        "ckpt": "results/validation_and_ablation/v10_rigorous_multiseed_5f2bc066/C2_m160_het_s3/best_val.pt",
        "ref_json": "results/formal_test/real/ec_v4_het_s3_real.json",
    },
    {
        "tag": "ec_v4_homo_s1",
        "kind": "v10_ckpt",
        "name": "ec_v4_homo_s1",
        "ckpt": "results/validation_and_ablation/v10_rigorous_ablation_5f2bc066/B2_ec_m160_d80/best_val.pt",
        "ref_json": "results/formal_test/real/ec_v4_homo_s1_real.json",
    },
    {
        "tag": "ec_v4_homo_s2",
        "kind": "v10_ckpt",
        "name": "ec_v4_homo_s2",
        "ckpt": "results/validation_and_ablation/v10_rigorous_multiseed_5f2bc066/C1_m160_homo_s2/best_val.pt",
        "ref_json": "results/formal_test/real/ec_v4_homo_s2_real.json",
    },
    {
        "tag": "ec_v4_homo_s3",
        "kind": "v10_ckpt",
        "name": "ec_v4_homo_s3",
        "ckpt": "results/validation_and_ablation/v10_rigorous_multiseed_5f2bc066/C1_m160_homo_s3/best_val.pt",
        "ref_json": "results/formal_test/real/ec_v4_homo_s3_real.json",
    },
]

MODEL_BY_TAG: dict[str, dict[str, Any]] = {m["tag"]: m for m in MODEL_REGISTRY}


def _single_point_gaussian_vectors(
    err: np.ndarray,
    cov: np.ndarray,
    chi2_95: float,
    jitter: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """返回每个查询点的 95% 覆盖标志（uint8）与边缘高斯负对数似然（nat/dim）。

    严格复刻 `metrics_v10._single_point_gaussian_stats` 的 Cholesky 稳健分解逻辑。
    """
    err = np.asarray(err, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)
    n, d = err.shape
    eye_d = np.eye(d, dtype=np.float64)
    in_cov95 = np.empty(n, dtype=np.uint8)
    nll_vec = np.empty(n, dtype=np.float64)

    for i in range(n):
        c = 0.5 * (cov[i] + cov[i].T)
        eps = jitter
        L = None
        for _ in range(6):
            try:
                L = np.linalg.cholesky(c + eps * eye_d)
                break
            except np.linalg.LinAlgError:
                eps *= 10.0
        if L is None:
            eigvals, eigvecs = np.linalg.eigh(c)
            eigvals = np.maximum(eigvals, 1e-6)
            L = np.linalg.cholesky((eigvecs * eigvals) @ eigvecs.T)
        ld = 2.0 * float(np.sum(np.log(np.diag(L))))
        sol = np.linalg.solve(L, err[i])
        d2 = float(np.sum(sol ** 2))
        in_cov95[i] = np.uint8(1 if d2 <= chi2_95 else 0)
        nll_vec[i] = 0.5 * (d2 + ld + d * LOG_2PI) / float(d)
    return in_cov95, nll_vec


def _build_predictor(entry: dict[str, Any], repo_root: Path, device: str) -> Callable[[UnifiedRequestV10], PredictionV10]:
    """按模型配置构建黑盒预测器，并交叉校验经典 SOTA 的调优超参数。"""
    kind = entry["kind"]
    name = entry["name"]
    ckpt_rel = entry["ckpt"]
    ckpt_abs = str(repo_root / ckpt_rel) if ckpt_rel else None

    if kind == "v10_ckpt":
        assert ckpt_abs is not None
        return make_v10_predictor_from_ckpt(ckpt_abs, device=device)

    kwargs = None
    if name in CLASSICAL_SOTA_NAMES:
        cfg_path = repo_root / "results" / "sota_benchmarks" / "tuned_classical_sota_configs.json"
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        kwargs = dict(cfg_data["winning_kwargs"][name])
        ref_data = json.loads((repo_root / entry["ref_json"]).read_text(encoding="utf-8"))
        if ref_data.get("kwargs") is not None and ref_data["kwargs"] != kwargs:
            raise RuntimeError(
                f"经典基线 {name} kwargs 与参考 JSON 不一致: cfg={kwargs} vs ref={ref_data['kwargs']}"
            )
    return make_sota_baseline_predictor(
        name,
        ckpt_path=ckpt_abs if name in META_SOTA_NAMES else None,
        device=device if name in META_SOTA_NAMES else "cpu",
        kwargs=kwargs,
    )


def _export_exp1(
    predictor: Callable[[UnifiedRequestV10], PredictionV10],
    datasets: list[RealRobotDatasetV10],
    out_arrays: dict[str, np.ndarray],
    *,
    budgets: tuple[int, ...] = REAL_BUDGETS_V10,
    n_folds: int = 5,
    seed: int = 42,
) -> dict[str, dict[str, dict[str, float]]]:
    """导出实验一（12 序列 × 7 档预算）5 折 Out-of-Fold 逐位姿误差与校准向量。"""
    adapter_3d = Real3DAdapterV10(predictor)
    recomputed: dict[str, dict[str, dict[str, float]]] = {}

    for ds in datasets:
        sn = ds.name
        n_seq = len(ds.q_rad)
        is_6d = ds.obs_rot_mats is not None
        folds = group_kfold_v10(ds.groups, k=n_folds, seed=seed)
        strata = ds.payload_kg if ds.payload_kg is not None else None
        pay_kg_all, pay_com_all = _resolve_mandatory_payload_v10(ds)

        fold_id_arr = np.full(n_seq, -1, dtype=np.int32)
        for fi, (_, qry_idx) in enumerate(folds):
            fold_id_arr[qry_idx] = fi
        assert np.all(fold_id_arr >= 0), f"序列 {sn} 存在未分配折号的样本"
        out_arrays[f"exp1_fold_id__{sn}"] = fold_id_arr

        recomputed[sn] = {}
        for b in budgets:
            pos_err = np.empty(n_seq, dtype=np.float64)
            rot_err = np.empty(n_seq, dtype=np.float64) if is_6d else None
            in_cov = np.empty(n_seq, dtype=np.uint8)
            nll_arr = np.empty(n_seq, dtype=np.float64)
            fold_metrics = []

            for fi, (sup_all, qry_idx) in enumerate(folds):
                sup_idx = subsample_iid_v10(sup_all, int(b), seed=seed + 101 * fi + int(b), strata=strata)
                if is_6d:
                    req, y_qry_6d = build_real_request_6d(
                        ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                        payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                    )
                    pred = PredictionV10.from_legacy(predictor(req))
                    t_pred = chart_exp(pred.y_hat) @ ds.nominal_tcp_m[qry_idx]
                    e_pos_vec = 1000.0 * (ds.obs_pos_m[qry_idx] - t_pred[:, :3, 3])
                    e_pos_norm = np.linalg.norm(e_pos_vec, axis=-1)
                    dR = np.einsum("nji,njk->nik", t_pred[:, :3, :3], ds.obs_rot_mats[qry_idx])
                    e_rot = np.degrees(Rotation.from_matrix(dR).magnitude())
                    c_v, n_v = _single_point_gaussian_vectors(y_qry_6d - pred.y_hat, pred.cov6_cond, CHI2_6D_95)
                    pos_err[qry_idx] = e_pos_norm
                    assert rot_err is not None
                    rot_err[qry_idx] = e_rot
                    in_cov[qry_idx] = c_v
                    nll_arr[qry_idx] = n_v
                    fold_metrics.append({
                        "pos_rmse_mm": float(np.sqrt(np.mean(e_pos_norm ** 2))),
                        "rot_rmse_deg": float(np.sqrt(np.mean(e_rot ** 2))),
                        "cov95_pose6d": float(np.mean(c_v)),
                        "marg6d_nll": float(np.mean(n_v)),
                    })
                else:
                    req, y_qry_mm = build_real_request(
                        ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                        payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                    )
                    pred3 = adapter_3d(req)
                    e_pos_vec = y_qry_mm - pred3.y_pos_mm
                    e_pos_norm = np.linalg.norm(e_pos_vec, axis=-1)
                    c_v, n_v = _single_point_gaussian_vectors(e_pos_vec, pred3.pos_cov_mm2, CHI2_3D_95)
                    pos_err[qry_idx] = e_pos_norm
                    in_cov[qry_idx] = c_v
                    nll_arr[qry_idx] = n_v
                    fold_metrics.append({
                        "pos_rmse_mm": float(np.sqrt(np.mean(e_pos_norm ** 2))),
                        "cov95_pos3d": float(np.mean(c_v)),
                        "marg3d_nll": float(np.mean(n_v)),
                    })

            out_arrays[f"exp1_pos_err_mm__{sn}__b{b}"] = pos_err
            if is_6d and rot_err is not None:
                out_arrays[f"exp1_rot_err_deg__{sn}__b{b}"] = rot_err
            out_arrays[f"exp1_in_cov95__{sn}__b{b}"] = in_cov
            out_arrays[f"exp1_nll__{sn}__b{b}"] = nll_arr

            keys = list(fold_metrics[0].keys())
            recomputed[sn][str(b)] = {k: float(np.mean([fm[k] for fm in fold_metrics])) for k in keys}

    return recomputed


def _export_exp2(
    predictor: Callable[[UnifiedRequestV10], PredictionV10],
    datasets: list[RealRobotDatasetV10],
    out_arrays: dict[str, np.ndarray],
    *,
    budget: int = 256,
    natural_r_budget: int = 512,
    n_folds: int = 5,
    q_match_tol_rad: float = 1e-3,
) -> dict[str, Any]:
    """导出实验二（受控单源差分 delta_G / delta_E_nat / delta_E_6d / delta_R 与自然 R）逐样本向量。"""
    adapter_3d = Real3DAdapterV10(predictor)
    rec_dG: dict[str, dict[str, float | None]] = {}
    rec_dE_nat: dict[str, dict[str, float]] = {}
    rec_dE_6d: dict[str, dict[str, float]] = {}
    rec_dR: dict[str, dict[str, float | None]] = {}
    rec_natR: dict[str, dict[str, float]] = {}

    for ds in datasets:
        sn = ds.name
        n_seq = len(ds.q_rad)
        is_6d = ds.obs_rot_mats is not None
        pre, post, axes, flange, weights, centers, rating = _extract_robot_chain_arrays(ds)
        folds = group_kfold_v10(ds.groups, k=n_folds, seed=42)
        strata = ds.payload_kg if ds.payload_kg is not None else None
        pay_kg_all, pay_com_all = _resolve_mandatory_payload_v10(ds)

        # ---- 1. 来源 G（seed=1001，严格对齐 eval_real_delta_G_v10）----
        rng_g = np.random.default_rng(1001)
        dq0 = rng_g.uniform(0.06, 0.14, size=6) * rng_g.choice([-1.0, 1.0], size=6) * (np.pi / 180.0)
        xi_base = np.r_[rng_g.normal(0.0, 1.0, size=3), rng_g.normal(0.0, 0.0012, size=3)]
        xi_tool = np.r_[rng_g.normal(0.0, 1.0, size=3), rng_g.normal(0.0, 0.0005, size=3)]
        t_base, t_tool = chart_exp(xi_base), chart_exp(xi_tool)
        fk0 = chain_fk_all(ds.q_rad, pre, axes, post, flange)
        fk1 = np.einsum("ij,njk,kl->nil", t_base, chain_fk_all(ds.q_rad + dq0[None, :], pre, axes, post, flange), t_tool)
        nom_shifted = (fk1 @ np.linalg.inv(fk0)) @ ds.nominal_tcp_m
        from dataclasses import replace
        ds_shifted = replace(ds, nominal_tcp_m=nom_shifted)

        dG_pos = np.empty(n_seq, dtype=np.float64)
        dG_rot = np.empty(n_seq, dtype=np.float64) if is_6d else None
        for fi, (sup_all, qry_idx) in enumerate(folds):
            sup_idx = subsample_iid_v10(sup_all, budget, seed=42 + 101 * fi + budget, strata=strata)
            if is_6d:
                req0, y0_6d = build_real_request_6d(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                )
                req1, y1_6d = build_real_request_6d(
                    ds_shifted, sup_idx, qry_idx, include_chain=True, include_load=True,
                    payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                )
                p0 = PredictionV10.from_legacy(predictor(req0))
                p1 = PredictionV10.from_legacy(predictor(req1))
                g0_pos = project_chart_to_pos_mm_v10(p0.g_hat, ds.nominal_tcp_m[qry_idx, :3, 3])
                g1_pos = project_chart_to_pos_mm_v10(p1.g_hat, nom_shifted[qry_idx, :3, 3])
                dp_true = 1000.0 * (ds.nominal_tcp_m[qry_idx, :3, 3] - nom_shifted[qry_idx, :3, 3])
                dG_pos[qry_idx] = np.linalg.norm((g1_pos - g0_pos) - dp_true, axis=-1)
                dr_deg = np.degrees((p1.g_hat[:, 3:] - p0.g_hat[:, 3:]) - (y1_6d[:, 3:] - y0_6d[:, 3:]))
                assert dG_rot is not None
                dG_rot[qry_idx] = np.linalg.norm(dr_deg, axis=-1)
            else:
                req0, _ = build_real_request(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                )
                req1, _ = build_real_request(
                    ds_shifted, sup_idx, qry_idx, include_chain=True, include_load=True,
                    payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                )
                p0, p1 = adapter_3d(req0), adapter_3d(req1)
                dp_true = 1000.0 * (ds.nominal_tcp_m[qry_idx, :3, 3] - nom_shifted[qry_idx, :3, 3])
                dG_pos[qry_idx] = np.linalg.norm((p1.g_pos_mm - p0.g_pos_mm) - dp_true, axis=-1)

        out_arrays[f"exp2_dG_pos_err_mm__{sn}"] = dG_pos
        if is_6d and dG_rot is not None:
            out_arrays[f"exp2_dG_rot_err_deg__{sn}"] = dG_rot
        rec_dG[sn] = {
            "delta_G_pos_rmse_mm": float(np.sqrt(np.mean(dG_pos ** 2))),
            "delta_G_rot_rmse_deg": float(np.sqrt(np.mean(dG_rot ** 2))) if (is_6d and dG_rot is not None) else None,
        }

        # ---- 2. 来源 E 操作 A：天然多负载同构型差分（严格对齐 eval_real_delta_E_natural_v10）----
        if ds.payload_kg is not None and len(np.unique(np.round(ds.payload_kg, 2))) >= 2:
            loads_sorted = sorted(np.unique(np.round(ds.payload_kg, 2)).tolist())
            pair_blocks: list[np.ndarray] = []
            if sn == "Ext_KUKA_Romano_3Load" and n_seq == 1152:
                base_idx = np.arange(384, dtype=int)
                pair_blocks.append(np.column_stack((base_idx, base_idx + 384)))
                pair_blocks.append(np.column_stack((base_idx, base_idx + 768)))
            else:
                m_lo, m_hi = loads_sorted[0], loads_sorted[-1]
                idx_lo = np.where(np.isclose(np.round(ds.payload_kg, 2), m_lo))[0]
                idx_hi = np.where(np.isclose(np.round(ds.payload_kg, 2), m_hi))[0]
                tree = cKDTree(ds.q_rad[idx_hi])
                dists, nn = tree.query(ds.q_rad[idx_lo], k=1)
                matched = dists < q_match_tol_rad
                if np.any(matched):
                    pair_blocks.append(np.column_stack((idx_lo[matched], idx_hi[nn[matched]])))
            pairs = np.vstack(pair_blocks)

            de_errs, de_fids, de_pidx = [], [], []
            for fi, (sup_all, qry_idx) in enumerate(folds):
                qry_set = set(qry_idx.tolist())
                fp_list = [(pi, p) for pi, p in enumerate(pairs) if int(p[0]) in qry_set and int(p[1]) in qry_set]
                if not fp_list:
                    continue
                pidx_arr = np.array([x[0] for x in fp_list], dtype=np.int32)
                fold_pairs = np.array([x[1] for x in fp_list], dtype=int)
                sup_idx = subsample_iid_v10(sup_all, budget, seed=42 + 101 * fi + budget, strata=ds.payload_kg)
                qry_both = np.concatenate((fold_pairs[:, 0], fold_pairs[:, 1]))
                req, _ = build_real_request(ds, sup_idx, qry_both, include_chain=True, include_load=True)
                pred3 = adapter_3d(req)
                mp_n = len(fold_pairs)
                de_hat = pred3.e_pos_mm[mp_n:] - pred3.e_pos_mm[:mp_n]
                de_true = 1000.0 * (ds.obs_pos_m[fold_pairs[:, 1]] - ds.obs_pos_m[fold_pairs[:, 0]])
                de_errs.append(np.linalg.norm(de_hat - de_true, axis=-1))
                de_fids.append(np.full(mp_n, fi, dtype=np.int32))
                de_pidx.append(pidx_arr)

            order = np.argsort(np.concatenate(de_pidx))
            de_err_cat = np.concatenate(de_errs)[order]
            de_fid_cat = np.concatenate(de_fids)[order]
            de_pidx_cat = np.concatenate(de_pidx)[order]
            out_arrays[f"exp2_dE_nat_pos_err_mm__{sn}"] = de_err_cat
            out_arrays[f"exp2_dE_nat_fold_id__{sn}"] = de_fid_cat
            out_arrays[f"exp2_dE_nat_pair_idx__{sn}"] = de_pidx_cat
            rec_dE_nat[sn] = {
                "n_pairs": int(len(de_err_cat)),
                "delta_E_pos_rmse_mm": float(np.sqrt(np.mean(de_err_cat ** 2))),
            }

        # ---- 3. 来源 E 操作 B：6D 空载真机受控静力变载（seed=2002）----
        if is_6d:
            rng_e = np.random.default_rng(2002)
            ortho_axes = build_ortho_axes(axes)
            chain_dict = {"before": pre, "after": post, "axes": axes, "flange": flange}
            load_levels = np.array([0.0, 0.4, 0.8], dtype=np.float64) * rating
            load_idx_all = rng_e.integers(0, len(load_levels), size=n_seq)
            payload_kg = load_levels[load_idx_all]
            com_levels = np.array([[0.0, 0.0, 0.08], [0.05, 0.0, 0.09], [0.02, 0.05, 0.10]], dtype=np.float64)
            payload_com = com_levels[load_idx_all]
            masses_8 = np.zeros(8, dtype=np.float64)
            masses_8[:3] = load_levels
            coms_8 = np.zeros((8, 3), dtype=np.float64)
            coms_8[:3] = com_levels
            k_lo, k_hi = ds.literature_stiffness_range_nm_rad
            k_base = np.exp(rng_e.uniform(np.log(k_lo * 1.2), np.log(k_hi * 0.8), size=6))
            k_base[3:] *= 0.45
            off_comp = (0.12 / np.maximum(k_base[:, None], 1.0)) * rng_e.uniform(0.8, 1.2, size=(6, 2))
            lm_rad = np.array([3.5e-5, 3.5e-5, 3.5e-5, 4.5e-5, 4.5e-5, 4.5e-5], dtype=np.float64)
            tau0 = np.array([1.5, 2.5, 1.5, 0.4, 0.4, 0.3], dtype=np.float64)
            espec = ElasticSpecV10(
                stiffness_nm_rad=k_base,
                offaxis_compliance_rad_nm=off_comp,
                ortho_axes_local=ortho_axes,
                lost_motion_rad=lm_rad,
                preload_torque_nm=tau0,
                rated_torque_bound_nm=np.maximum(tau0 / 0.03, 1.0),
                payload_masses_kg=masses_8,
                payload_com_m=coms_8,
            )
            t_def_8, _, _, _ = deform_v10(ds.q_rad, chain_dict, pre, weights, centers, espec, base=None)
            t_def = t_def_8[:, :3]
            dT_by_load = np.einsum("nlij,njk->nlik", t_def, np.linalg.inv(t_def[:, 0]))
            dT_assigned = dT_by_load[np.arange(n_seq), load_idx_all]
            obs_pos_inj = ds.obs_pos_m + (
                dT_assigned[:, :3, 3] + np.einsum("nij,nj->ni", dT_assigned[:, :3, :3] - np.eye(3)[None], ds.obs_pos_m)
            )
            obs_rot_inj = np.einsum("nij,njk->nik", dT_assigned[:, :3, :3], ds.obs_rot_mats)
            dT_80_0 = dT_by_load[:, 2]
            dE_true_pos_mm = 1000.0 * (
                dT_80_0[:, :3, 3] + np.einsum("nij,nj->ni", dT_80_0[:, :3, :3] - np.eye(3)[None], ds.nominal_tcp_m[:, :3, 3])
            )
            dE_true_rot_rad = Rotation.from_matrix(dT_80_0[:, :3, :3]).as_rotvec()

            dE6_pos = np.empty(n_seq, dtype=np.float64)
            dE6_rot = np.empty(n_seq, dtype=np.float64)
            for fi, (sup_all, qry_idx) in enumerate(folds):
                sup_idx = subsample_iid_v10(sup_all, budget, seed=42 + 101 * fi + budget, strata=payload_kg)
                m_q0, c_q0 = payload_kg.copy(), payload_com.copy()
                m_q0[qry_idx], c_q0[qry_idx] = load_levels[0], com_levels[0]
                m_q8, c_q8 = payload_kg.copy(), payload_com.copy()
                m_q8[qry_idx], c_q8[qry_idx] = load_levels[2], com_levels[2]
                req0, _ = build_real_request_6d(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    obs_pos_override_m=obs_pos_inj, obs_rot_override_mats=obs_rot_inj,
                    payload_override_kg=m_q0, payload_com_override_m=c_q0,
                )
                req8, _ = build_real_request_6d(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    obs_pos_override_m=obs_pos_inj, obs_rot_override_mats=obs_rot_inj,
                    payload_override_kg=m_q8, payload_com_override_m=c_q8,
                )
                p0 = PredictionV10.from_legacy(predictor(req0))
                p8 = PredictionV10.from_legacy(predictor(req8))
                e0_pos = project_chart_to_pos_mm_v10(p0.e_hat, ds.nominal_tcp_m[qry_idx, :3, 3])
                e8_pos = project_chart_to_pos_mm_v10(p8.e_hat, ds.nominal_tcp_m[qry_idx, :3, 3])
                dE6_pos[qry_idx] = np.linalg.norm((e8_pos - e0_pos) - dE_true_pos_mm[qry_idx], axis=-1)
                dr_deg = np.degrees((p8.e_hat[:, 3:] - p0.e_hat[:, 3:]) - dE_true_rot_rad[qry_idx])
                dE6_rot[qry_idx] = np.linalg.norm(dr_deg, axis=-1)

            out_arrays[f"exp2_dE_6d_pos_err_mm__{sn}"] = dE6_pos
            out_arrays[f"exp2_dE_6d_rot_err_deg__{sn}"] = dE6_rot
            rec_dE_6d[sn] = {
                "delta_E_pos_rmse_mm": float(np.sqrt(np.mean(dE6_pos ** 2))),
                "delta_E_rot_rmse_deg": float(np.sqrt(np.mean(dE6_rot ** 2))),
            }

        # ---- 4. 来源 R：正交非刚体探针差分（seed=3003）----
        xi_probe = _construct_orthogonal_joint_probe_v10(ds, target_pos_rms_mm=0.65, seed=3003)
        dT_probe = chart_exp(xi_probe)
        obs_pos_inj_r = ds.obs_pos_m + (
            dT_probe[:, :3, 3] + np.einsum("nij,nj->ni", dT_probe[:, :3, :3] - np.eye(3)[None], ds.obs_pos_m)
        )
        obs_rot_inj_r = np.einsum("nij,njk->nik", dT_probe[:, :3, :3], ds.obs_rot_mats) if is_6d else None
        dR_true_pos_mm = 1000.0 * (obs_pos_inj_r - ds.obs_pos_m)
        dR_true_rot_rad = xi_probe[:, 3:]

        dR_pos = np.empty(n_seq, dtype=np.float64)
        dR_rot = np.empty(n_seq, dtype=np.float64) if is_6d else None
        for fi, (sup_all, qry_idx) in enumerate(folds):
            sup_idx = subsample_iid_v10(sup_all, budget, seed=42 + 101 * fi + budget, strata=strata)
            if is_6d:
                req0, _ = build_real_request_6d(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                )
                req1, _ = build_real_request_6d(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    obs_pos_override_m=obs_pos_inj_r, obs_rot_override_mats=obs_rot_inj_r,
                    payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                )
                p0 = PredictionV10.from_legacy(predictor(req0))
                p1 = PredictionV10.from_legacy(predictor(req1))
                r0_pos = project_chart_to_pos_mm_v10(p0.r_hat_cond, ds.nominal_tcp_m[qry_idx, :3, 3])
                r1_pos = project_chart_to_pos_mm_v10(p1.r_hat_cond, ds.nominal_tcp_m[qry_idx, :3, 3])
                dR_pos[qry_idx] = np.linalg.norm((r1_pos - r0_pos) - dR_true_pos_mm[qry_idx], axis=-1)
                dr_deg = np.degrees((p1.r_hat_cond[:, 3:] - p0.r_hat_cond[:, 3:]) - dR_true_rot_rad[qry_idx])
                assert dR_rot is not None
                dR_rot[qry_idx] = np.linalg.norm(dr_deg, axis=-1)
            else:
                req0, _ = build_real_request(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                )
                req1, _ = build_real_request(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    obs_pos_override_m=obs_pos_inj_r,
                    payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                )
                p0, p1 = adapter_3d(req0), adapter_3d(req1)
                dR_pos[qry_idx] = np.linalg.norm((p1.r_pos_mm - p0.r_pos_mm) - dR_true_pos_mm[qry_idx], axis=-1)

        out_arrays[f"exp2_dR_pos_err_mm__{sn}"] = dR_pos
        if is_6d and dR_rot is not None:
            out_arrays[f"exp2_dR_rot_err_deg__{sn}"] = dR_rot
        rec_dR[sn] = {
            "delta_R_pos_rmse_mm": float(np.sqrt(np.mean(dR_pos ** 2))),
            "delta_R_rot_rmse_deg": float(np.sqrt(np.mean(dR_rot ** 2))) if (is_6d and dR_rot is not None) else None,
        }

        # ---- 5. 来源 R 操作 A：天然真机非刚体残差（budget=512，严格对齐 eval_real_natural_R_v10）----
        err_ge_arr = np.empty(n_seq, dtype=np.float64)
        err_ger_arr = np.empty(n_seq, dtype=np.float64)
        err_ref_arr = np.empty(n_seq, dtype=np.float64)
        eo_sq_arr = np.empty(n_seq, dtype=np.float64)
        eo_ro_sq_arr = np.empty(n_seq, dtype=np.float64)
        eo_dot_ro_arr = np.empty(n_seq, dtype=np.float64)
        ro_sq_arr = np.empty(n_seq, dtype=np.float64)

        for fi, (sup_all, qry_idx) in enumerate(folds):
            sup_idx = subsample_iid_v10(sup_all, int(natural_r_budget), seed=42 + 101 * fi + int(natural_r_budget), strata=strata)
            p_nom_qry = ds.nominal_tcp_m[qry_idx, :3, 3]
            y_true_pos_mm = 1000.0 * (ds.obs_pos_m[qry_idx] - p_nom_qry)
            if is_6d:
                req, _ = build_real_request_6d(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                )
                pred = PredictionV10.from_legacy(predictor(req))
                t_full = chart_exp(pred.y_hat) @ ds.nominal_tcp_m[qry_idx]
                t_ge = chart_exp(pred.g_hat + pred.e_hat) @ ds.nominal_tcp_m[qry_idx]
                err_ger = 1000.0 * (ds.obs_pos_m[qry_idx] - t_full[:, :3, 3])
                err_ge = 1000.0 * (ds.obs_pos_m[qry_idx] - t_ge[:, :3, 3])
                r_pos_mm = project_chart_to_pos_mm_v10(pred.r_hat_cond, p_nom_qry)
            else:
                req, y_qry_mm = build_real_request(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                )
                pred3 = adapter_3d(req)
                y_true_pos_mm = y_qry_mm
                err_ger = y_qry_mm - pred3.y_pos_mm
                err_ge = y_qry_mm - (pred3.g_pos_mm + pred3.e_pos_mm)
                r_pos_mm = pred3.r_pos_mm

            ge_ref_mm, q_ge = _fit_objective_ge_ref_pos_mm_v10(req, p_nom_qry)
            e_ref = y_true_pos_mm - ge_ref_mm
            ef, rf = e_ref.reshape(-1), r_pos_mm.reshape(-1)
            e_orth = (ef - q_ge @ (q_ge.T @ ef)).reshape(-1, 3)
            r_orth = (rf - q_ge @ (q_ge.T @ rf)).reshape(-1, 3)

            err_ge_arr[qry_idx] = np.linalg.norm(err_ge, axis=-1)
            err_ger_arr[qry_idx] = np.linalg.norm(err_ger, axis=-1)
            err_ref_arr[qry_idx] = np.linalg.norm(e_ref, axis=-1)
            eo_sq_arr[qry_idx] = np.sum(e_orth ** 2, axis=-1)
            eo_ro_sq_arr[qry_idx] = np.sum((e_orth - r_orth) ** 2, axis=-1)
            eo_dot_ro_arr[qry_idx] = np.sum(e_orth * r_orth, axis=-1)
            ro_sq_arr[qry_idx] = np.sum(r_orth ** 2, axis=-1)

        out_arrays[f"exp2_natR_err_ge_mm__{sn}"] = err_ge_arr
        out_arrays[f"exp2_natR_err_ger_mm__{sn}"] = err_ger_arr
        out_arrays[f"exp2_natR_err_ref_ge_mm__{sn}"] = err_ref_arr
        out_arrays[f"exp2_natR_eo_sq__{sn}"] = eo_sq_arr
        out_arrays[f"exp2_natR_eo_minus_ro_sq__{sn}"] = eo_ro_sq_arr
        out_arrays[f"exp2_natR_eo_dot_ro__{sn}"] = eo_dot_ro_arr
        out_arrays[f"exp2_natR_ro_sq__{sn}"] = ro_sq_arr

        rmse_ge = float(np.sqrt(np.mean(err_ge_arr ** 2)))
        rmse_ger = float(np.sqrt(np.mean(err_ger_arr ** 2)))
        rmse_ref = float(np.sqrt(np.mean(err_ref_arr ** 2)))
        eo_e = float(np.sum(eo_sq_arr))
        ro_e = float(np.sum(ro_sq_arr))
        rec_natR[sn] = {
            "rmse_model_ge_only_mm": rmse_ge,
            "rmse_model_ger_full_mm": rmse_ger,
            "rmse_ref_ge_ols_mm": rmse_ref,
            "obj_orth_r2": 0.0 if eo_e <= 1e-12 else float(1.0 - float(np.sum(eo_ro_sq_arr)) / eo_e),
            "obj_orth_corr": 0.0 if eo_e <= 1e-12 else float(float(np.sum(eo_dot_ro_arr)) / max(math.sqrt(eo_e * ro_e), 1e-12)),
        }

    return {
        "delta_G": rec_dG,
        "delta_E_nat": rec_dE_nat,
        "delta_E_6d": rec_dE_6d,
        "delta_R": rec_dR,
        "natural_R": rec_natR,
    }


def _verify_against_ref_json(
    tag: str,
    ref_path: Path,
    rec_e1: dict[str, dict[str, dict[str, float]]],
    rec_e2: dict[str, Any],
    tol: float = 1e-5,
) -> dict[str, Any]:
    """逐序列、逐预算回算指标并与既有 `*_real.json` 执行严格 `< tol` 对齐断言。"""
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    max_e1 = 0.0
    max_e1_info = ""
    ref_ps = ref["exp1_total_and_budgets"]["per_sequence"]
    for sn, bmap in rec_e1.items():
        for bk, mdict in bmap.items():
            ref_m = ref_ps[sn]["by_budget"][bk]
            for mk, mv in mdict.items():
                diff = abs(float(mv) - float(ref_m[mk]))
                if diff > max_e1:
                    max_e1 = diff
                    max_e1_info = f"{sn}/b={bk}/{mk}: rec={mv:.8f} ref={ref_m[mk]:.8f}"

    max_e2 = 0.0
    max_e2_info = ""
    ref_e2 = ref["exp2_single_source_diff"]

    for sn, d in rec_e2["delta_G"].items():
        for k, v in d.items():
            if v is not None:
                diff = abs(float(v) - float(ref_e2["delta_G_by_sequence"][sn][k]))
                if diff > max_e2:
                    max_e2 = diff
                    max_e2_info = f"dG/{sn}/{k}"
    for sn, d in rec_e2["delta_E_nat"].items():
        diff = abs(float(d["delta_E_pos_rmse_mm"]) - float(ref_e2["delta_E_natural_multiload"][sn]["delta_E_pos_rmse_mm"]))
        if diff > max_e2:
            max_e2 = diff
            max_e2_info = f"dE_nat/{sn}"
    for sn, d in rec_e2["delta_E_6d"].items():
        for k, v in d.items():
            diff = abs(float(v) - float(ref_e2["delta_E_6d_controlled"][sn][k]))
            if diff > max_e2:
                max_e2 = diff
                max_e2_info = f"dE_6d/{sn}/{k}"
    for sn, d in rec_e2["delta_R"].items():
        for k, v in d.items():
            if v is not None:
                diff = abs(float(v) - float(ref_e2["delta_R_by_sequence"][sn][k]))
                if diff > max_e2:
                    max_e2 = diff
                    max_e2_info = f"dR/{sn}/{k}"

    if "natural_R_verification" in ref_e2:
        ref_nr = ref_e2["natural_R_verification"]["per_sequence"]
        for sn, d in rec_e2["natural_R"].items():
            for k, v in d.items():
                diff = abs(float(v) - float(ref_nr[sn][k]))
                if diff > max_e2:
                    max_e2 = diff
                    max_e2_info = f"natR/{sn}/{k}"

    if max_e1 > tol or max_e2 > tol:
        raise AssertionError(
            f"[{tag}] 对齐断言失败！max_e1={max_e1:.3e} ({max_e1_info}), "
            f"max_e2={max_e2:.3e} ({max_e2_info}), tol={tol:.1e}"
        )
    return {
        "tag": tag,
        "max_abs_diff_exp1": float(max_e1),
        "max_diff_exp1_where": max_e1_info,
        "max_abs_diff_exp2": float(max_e2),
        "max_diff_exp2_where": max_e2_info,
        "has_ref_natural_r": "natural_R_verification" in ref_e2,
    }


def _run_one_model(
    tag: str,
    repo_root_str: str,
    real_data_root_str: str,
    out_dir_str: str,
    device: str,
    torch_threads: int,
    tol: float,
    overwrite: bool,
) -> dict[str, Any]:
    """子进程入口：导出单个模型的全部逐样本向量并执行硬对齐校验。"""
    torch.set_num_threads(max(1, int(torch_threads)))
    repo_root = Path(repo_root_str)
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{tag}_persample.npz"
    vfy_path = out_dir / f"{tag}_verify.json"
    if not overwrite and npz_path.exists() and vfy_path.exists():
        return json.loads(vfy_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    entry = MODEL_BY_TAG[tag]
    predictor = _build_predictor(entry, repo_root, device=device)
    datasets = load_all_real_robots_v10(Path(real_data_root_str))
    out_arrays: dict[str, np.ndarray] = {}

    rec_e1 = _export_exp1(predictor, datasets, out_arrays)
    rec_e2 = _export_exp2(predictor, datasets, out_arrays)
    verify = _verify_against_ref_json(tag, repo_root / entry["ref_json"], rec_e1, rec_e2, tol=tol)

    tmp_npz = out_dir / f".{tag}_persample.tmp.npz"
    np.savez_compressed(tmp_npz, **out_arrays)
    os.replace(tmp_npz, npz_path)

    elapsed = time.perf_counter() - t0
    verify["elapsed_s"] = round(elapsed, 2)
    verify["npz_bytes"] = int(npz_path.stat().st_size)
    verify["n_arrays"] = int(len(out_arrays))
    write_json_atomic(vfy_path, verify)
    print(
        f"[OK] {tag:22s} | {elapsed:6.1f}s | {verify['npz_bytes']/1024:7.1f} KB "
        f"| max_e1={verify['max_abs_diff_exp1']:.2e} | max_e2={verify['max_abs_diff_exp2']:.2e} "
        f"| natR_ref={verify['has_ref_natural_r']}",
        flush=True,
    )
    return verify


def main() -> None:
    parser = argparse.ArgumentParser(description="V10 全量 19 模型真机逐样本（Out-of-Fold）误差导出工具")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--real-data-root", type=Path, default=REPO_ROOT / "datasets" / "real")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results" / "sota_benchmarks" / "real_persample",
    )
    parser.add_argument(
        "--tags",
        type=str,
        default="all",
        help="逗号分隔的模型 tag 列表，或 'all' 运行全部 19 模型",
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--parallel-models", type=int, default=1)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.tags.strip().lower() == "all":
        tags = [m["tag"] for m in MODEL_REGISTRY]
    else:
        tags = [t.strip() for t in args.tags.split(",") if t.strip()]
        for t in tags:
            if t not in MODEL_BY_TAG:
                raise ValueError(f"未知模型 tag: {t!r}，可选: {list(MODEL_BY_TAG.keys())}")

    t_start = time.perf_counter()
    print(
        f"[START] 导出 {len(tags)} 个模型 | device={args.device} | parallel={args.parallel_models} "
        f"| threads/proc={args.torch_threads} | tol={args.tol:.1e}",
        flush=True,
    )

    results: list[dict[str, Any]] = []
    if args.parallel_models <= 1 or len(tags) <= 1:
        for t in tags:
            results.append(
                _run_one_model(
                    t,
                    str(args.repo_root),
                    str(args.real_data_root),
                    str(args.out_dir),
                    args.device,
                    args.torch_threads,
                    args.tol,
                    args.overwrite,
                )
            )
    else:
        with ProcessPoolExecutor(max_workers=int(args.parallel_models)) as ex:
            futs = {
                ex.submit(
                    _run_one_model,
                    t,
                    str(args.repo_root),
                    str(args.real_data_root),
                    str(args.out_dir),
                    args.device,
                    args.torch_threads,
                    args.tol,
                    args.overwrite,
                ): t
                for t in tags
            }
            for fut in as_completed(futs):
                results.append(fut.result())

    results.sort(key=lambda x: x["tag"])
    total_s = time.perf_counter() - t_start
    summary = {
        "n_models": len(results),
        "total_elapsed_s": round(total_s, 2),
        "max_abs_diff_exp1": float(max(r["max_abs_diff_exp1"] for r in results)),
        "max_abs_diff_exp2": float(max(r["max_abs_diff_exp2"] for r in results)),
        "models": results,
    }
    write_json_atomic(args.out_dir / "_export_summary.json", summary)
    print(
        f"[ALL DONE] {len(results)} 模型完成，总耗时 {total_s:.1f}s | "
        f"全局 max_e1={summary['max_abs_diff_exp1']:.2e} | max_e2={summary['max_abs_diff_exp2']:.2e}",
        flush=True,
    )


if __name__ == "__main__":
    main()
