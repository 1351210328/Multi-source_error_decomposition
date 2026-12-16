"""完整的真机仿真到现实（Sim-to-Real）多源误差分解评估套件（E-Real-1 至 E-Real-6）。

使用冻结的 GER-v6（8 轮训练）纯仿真权重，在全部 5 台真机（共 8,943 条独立实测样本）上执行零重训练评估：
  - E-Real-1：KUKA KR300 多负载激光跟踪仪实验（1,192 对精确 ||dq||=0 的 delta-E 配对验证、
              4+72->120 kg 跨负载外推、SW1<->SW2 跨子工作空间迁移）
  - E-Real-2：全部 5 台真机 5 折分组交叉验证、小样本预算曲线（b=16..256）、3D NLL 与 95% 覆盖率（cov95）
  - E-Real-3：4 台空载真机上的自重高力矩外推（低 50% 力矩 -> 高 50% 力矩）
  - E-Real-4：真机实测背景下的反事实 delta-G / delta-E 扰动注入恢复与串扰泄漏矩阵
  - E-Real-5：KR210 R3100（4 采集批次）与 KR240 R3330 的跨批次物理参数不变性
  - E-Real-6：辨识关节刚度与文献区间对比 + 渐进式残差白化验证
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import pearsonr
import torch

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ger_v6.real_robots_v6 import (  # noqa: E402
    RealRobotDatasetV6,
    build_real_request,
    compute_self_gravity_torque_norm,
    inject_physical_counterfactual,
    load_internal_real,
    load_kr300_real,
)
from src.models.ger_phyj_v6.baselines_extra_v6 import (  # noqa: E402
    PhysMLPBaselineV6,
    PhysMLPPredictorV6,
)
from src.models.ger_phyj_v6.deep_baseline_v6 import (  # noqa: E402
    DeepMLPBaselineV6,
    DeepMLPPredictorV6,
)
from src.models.ger_phyj_v6.phyj_v6 import PhyJDGPv6  # noqa: E402
from src.models.ger_phyj_v6.real_adapter_v6 import (  # noqa: E402
    RealGenericPredictorAdapterV6,
    RealPhyJAdapterV6,
    RealPhysGPAdapterV6,
    RealPhysLSAdapterV6,
    score_real_3d,
)


def make_group_folds(groups: np.ndarray, n_folds: int = 5, seed: int = 2026) -> list[tuple[np.ndarray, np.ndarray]]:
    """基于空间构型簇的无数据泄漏 k 折分组划分。"""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    rng.shuffle(ug)
    buckets = np.array_split(ug, n_folds)
    folds = []
    for k in range(n_folds):
        q_groups = set(buckets[k].tolist())
        qry = np.array([i for i, g in enumerate(groups) if g in q_groups], dtype=int)
        sup = np.array([i for i, g in enumerate(groups) if g not in q_groups], dtype=int)
        folds.append((sup, qry))
    return folds


def subsample_balanced(indices: np.ndarray, budget: int, seed: int, strata: np.ndarray | None = None) -> np.ndarray:
    """在支撑集索引上按分层确定性子采样至不超过指定样本预算 `budget`。"""
    if len(indices) <= budget:
        return indices.copy()
    rng = np.random.default_rng(seed)
    if strata is None:
        return np.sort(rng.choice(indices, size=budget, replace=False))
    # 按负载或采集批次层级执行分层抽样
    vals = np.unique(strata[indices])
    per = max(1, budget // len(vals))
    chosen = []
    rem = []
    for v in vals:
        sub = indices[strata[indices] == v]
        k = min(per, len(sub))
        pick = rng.choice(sub, size=k, replace=False)
        chosen.append(pick)
        leftover = np.setdiff1d(sub, pick)
        if len(leftover) > 0:
            rem.append(leftover)
    out = np.concatenate(chosen)
    if len(out) < budget and rem:
        pool = np.concatenate(rem)
        extra = rng.choice(pool, size=min(budget - len(out), len(pool)), replace=False)
        out = np.concatenate((out, extra))
    return np.sort(out[:budget])


def knn_spatial_autocorr(q_rad: np.ndarray, res_mm: np.ndarray, k: int = 5) -> float:
    """计算三维残差在关节空间 k 近邻上的平均余弦相似度与皮尔逊空间自相关系数。"""
    if len(q_rad) <= k + 2:
        return 0.0
    tree = cKDTree(q_rad)
    _, nbrs = tree.query(q_rad, k=k + 1)
    nbrs = nbrs[:, 1:]  # 排除样本自身
    nbr_mean = res_mm[nbrs].mean(axis=1)  # (N, 3)
    a = res_mm.reshape(-1)
    b = nbr_mean.reshape(-1)
    if np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return 0.0
    return float(pearsonr(a, b).statistic)


def mean_dicts(dicts: list[dict]) -> dict:
    """跨各折结果字典递归求取数值叶节点的均值。"""
    out = {}
    for k, v in dicts[0].items():
        if isinstance(v, dict):
            out[k] = mean_dicts([d[k] for d in dicts])
        elif isinstance(v, list):
            out[k] = np.mean([d[k] for d in dicts], axis=0).tolist()
        elif isinstance(v, (int, float)):
            out[k] = float(np.mean([d[k] for d in dicts]))
    return out


# ---------------------------------------------------------------------------
# E-Real-1：KUKA KR300 多负载激光跟踪仪评估套件
# ---------------------------------------------------------------------------
def run_e_real_1_kr300(
    sw1: RealRobotDatasetV6,
    sw2: RealRobotDatasetV6,
    adapters: dict,
) -> dict:
    print("\n================ E-Real-1: KUKA KR300 Multi-Payload Laser Tracker ================", flush=True)
    results = {"paired_delta_E": {}, "cross_payload": {}, "cross_subworkspace": {}}

    # E-Real-1a：1,192 对精确同构型 ||dq||=0（120kg - 4kg）直接弹性变形差分 delta-E 验证
    for ds in (sw1, sw2):
        idx_low = np.where(np.isclose(ds.payload_kg, 4.0))[0]
        idx_high = np.where(np.isclose(ds.payload_kg, 120.0))[0]
        tree = cKDTree(ds.q_rad[idx_high])
        dists, nn = tree.query(ds.q_rad[idx_low], k=1)
        matched = dists < 1e-3
        pairs = np.column_stack((idx_low[matched], idx_high[nn[matched]]))  # (P, 2)
        pair_groups = ds.groups[pairs[:, 0]]
        folds = make_group_folds(pair_groups, n_folds=5, seed=101)

        true_de_all = 1000.0 * (ds.obs_pos_m[pairs[:, 1]] - ds.obs_pos_m[pairs[:, 0]])
        true_rms = float(np.sqrt(np.mean(np.sum(true_de_all ** 2, axis=-1))))
        true_z_rms = float(np.sqrt(np.mean(true_de_all[:, 2] ** 2)))
        print(f"  [E-Real-1a {ds.name}] {len(pairs)} exact pairs | true delta-E 3D RMS={true_rms:.4f} mm (Z RMS={true_z_rms:.4f} mm, mean Z={true_de_all[:,2].mean():+.4f} mm)", flush=True)

        sw_res = {"n_pairs": int(len(pairs)), "true_delta_E_rms_mm": true_rms, "true_delta_E_z_rms_mm": true_z_rms, "models": {}}
        for mname, fn in adapters.items():
            de_true_list, de_pred_list, dg_leak_list = [], [], []
            for f_idx, (_, q_pair_pos) in enumerate(folds):
                held_pairs = pairs[q_pair_pos]
                held_groups = set(ds.groups[held_pairs[:, 0]].tolist())
                sup_pool = np.array([i for i in range(len(ds.q_rad)) if ds.groups[i] not in held_groups], dtype=int)
                sup_idx = subsample_balanced(sup_pool, budget=256, seed=200 + f_idx, strata=ds.payload_kg)
                qry_idx = np.concatenate((held_pairs[:, 0], held_pairs[:, 1]))
                req, _ = build_real_request(ds, sup_idx, qry_idx, include_load=True, include_chain=True)
                pred = fn(req, denom_nm=ds.denom_nm)
                npair = len(held_pairs)
                de_pred = pred.e_pos_mm[npair:] - pred.e_pos_mm[:npair]
                dg_leak = pred.g_pos_mm[npair:] - pred.g_pos_mm[:npair]
                de_true = 1000.0 * (ds.obs_pos_m[held_pairs[:, 1]] - ds.obs_pos_m[held_pairs[:, 0]])
                de_true_list.append(de_true)
                de_pred_list.append(de_pred)
                dg_leak_list.append(dg_leak)

            dt = np.vstack(de_true_list)
            dp = np.vstack(de_pred_list)
            dg = np.vstack(dg_leak_list)
            err = dp - dt
            rmse_3d = float(np.sqrt(np.mean(np.sum(err ** 2, axis=-1))))
            rmse_z = float(np.sqrt(np.mean(err[:, 2] ** 2)))
            r2_3d = float(1.0 - np.sum(err ** 2) / max(np.sum((dt - dt.mean(0)) ** 2), 1e-12))
            r2_z = float(1.0 - np.sum(err[:, 2] ** 2) / max(np.sum((dt[:, 2] - dt[:, 2].mean()) ** 2), 1e-12))
            cos_sim = float(np.sum(dt * dp) / max(np.linalg.norm(dt) * np.linalg.norm(dp), 1e-12))
            g_inv_rms = float(np.sqrt(np.mean(np.sum(dg ** 2, axis=-1))))
            sw_res["models"][mname] = {
                "delta_E_rmse_3d_mm": rmse_3d,
                "delta_E_rmse_z_mm": rmse_z,
                "delta_E_r2_3d": r2_3d,
                "delta_E_r2_z": r2_z,
                "delta_E_cos_sim": cos_sim,
                "G_load_invariance_rms_mm": g_inv_rms,
                "pred_delta_E_mean_z_mm": float(dp[:, 2].mean()),
            }
            print(
                f"    {mname:20s} | dE_RMSE={rmse_3d:.4f}mm dE_Z={rmse_z:.4f}mm "
                f"cos={cos_sim:.4f} R2_3D={r2_3d:+.3f} pred_dZ={dp[:,2].mean():+.3f}mm G_inv={g_inv_rms:.5f}mm",
                flush=True,
            )
        results["paired_delta_E"][ds.name] = sw_res

    # E-Real-1b：跨负载外推（4 + 中载 -> 未见 120 kg）与跨负载内插（4 + 120 -> 未见中载 kg）
    for ds in (sw1, sw2):
        loads = sorted(np.unique(ds.payload_kg).tolist())
        m_lo, m_mid, m_hi = loads[0], loads[1], loads[2]
        results["cross_payload"][ds.name] = {}
        for task_name, sup_loads, qry_load in (
            ("extrap_to_120kg", (m_lo, m_mid), m_hi),
            (f"interp_to_{int(m_mid)}kg", (m_lo, m_hi), m_mid),
        ):
            qry_idx = np.where(np.isclose(ds.payload_kg, qry_load))[0]
            # 严格空间簇隔离：额外在不相交空间簇上测试，彻底杜绝位姿重叠造成的信息泄漏
            # 采用 3 次随机 50/50 空间簇划分：支撑集仅取自 A 簇的支撑负载，查询集仅取自 B 簇的目标查询负载
            folds = make_group_folds(ds.groups, n_folds=3, seed=303)
            task_res = {}
            print(f"  [E-Real-1b {ds.name} {task_name}]", flush=True)
            for mname, fn in adapters.items():
                f_scores = []
                for f_idx, (sup_g_idx, qry_g_idx) in enumerate(folds):
                    sup_pool = sup_g_idx[np.isin(ds.payload_kg[sup_g_idx], sup_loads)]
                    q_sub = qry_g_idx[np.isclose(ds.payload_kg[qry_g_idx], qry_load)]
                    sup_idx = subsample_balanced(sup_pool, budget=256, seed=400 + f_idx, strata=ds.payload_kg)
                    req, y_q = build_real_request(ds, sup_idx, q_sub, include_load=True, include_chain=True)
                    pred = fn(req, denom_nm=ds.denom_nm)
                    f_scores.append(score_real_3d(pred, y_q))
                agg = mean_dicts(f_scores)
                task_res[mname] = agg
                print(
                    f"    {mname:20s} | RMSE={agg['rmse_3d_mm']:.4f}mm (raw={agg['raw_rmse_mm']:.3f}, -{agg['reduction_pct']:.1f}%) "
                    f"NLL3D={agg['nll_3d']:.3f} cov95={agg['cov95']:.3f}",
                    flush=True,
                )
            results["cross_payload"][ds.name][task_name] = task_res

    # E-Real-1c：跨子工作空间迁移（SW1 -> SW2 与 SW2 -> SW1）
    for src_ds, tgt_ds, tag in ((sw1, sw2, "SW1_to_SW2"), (sw2, sw1, "SW2_to_SW1")):
        print(f"  [E-Real-1c Cross-Subworkspace {tag}]", flush=True)
        sup_idx = subsample_balanced(np.arange(len(src_ds.q_rad)), budget=256, seed=505, strata=src_ds.payload_kg)
        qry_idx = np.arange(len(tgt_ds.q_rad))
        # 构造联合标定请求：支撑集来自源子空间 src_ds，查询集来自目标子空间 tgt_ds（同一台物理 KR300 真机）
        req_src, _ = build_real_request(src_ds, sup_idx, sup_idx[:1], include_load=True, include_chain=True)
        req_tgt, y_tgt = build_real_request(tgt_ds, qry_idx[:1], qry_idx, include_load=True, include_chain=True)
        from src.ger_v6.data_v6 import UnifiedRequestV6
        req_cross = UnifiedRequestV6(
            support_budget=len(req_src.support),
            view="no_orientation",
            robot=src_ds.robot,
            support=req_src.support,
            observations=req_src.observations,
            query=req_tgt.query,
            query_q=req_tgt.query_q,
            indices=req_tgt.indices,
        )
        cross_res = {}
        for mname, fn in adapters.items():
            pred = fn(req_cross, denom_nm=src_ds.denom_nm)
            sc = score_real_3d(pred, y_tgt)
            cross_res[mname] = sc
            print(
                f"    {mname:20s} | RMSE={sc['rmse_3d_mm']:.4f}mm (raw={sc['raw_rmse_mm']:.3f}, -{sc['reduction_pct']:.1f}%) "
                f"after_G={sc['stage_rmse_mm']['after_G']:.3f} after_GE={sc['stage_rmse_mm']['after_GE']:.3f} NLL3D={sc['nll_3d']:.3f}",
                flush=True,
            )
        results["cross_subworkspace"][tag] = cross_res

    return results


# ---------------------------------------------------------------------------
# E-Real-2 与 E-Real-6：全部 5 台真机 5 折交叉验证 + 小样本曲线 + 刚度辨识 + 残差白化
# ---------------------------------------------------------------------------
def run_e_real_2_and_6_all_robots(
    datasets: list[RealRobotDatasetV6],
    adapters: dict,
    seed_adapters: dict,
) -> tuple[dict, dict]:
    print("\n================ E-Real-2 & E-Real-6: All 5 Real Robots CV, Budgets, Stiffness & Whitening ================", flush=True)
    res_e2 = {}
    res_e6 = {}

    for ds in datasets:
        n = len(ds.q_rad)
        folds = make_group_folds(ds.groups, n_folds=5, seed=2026)
        max_sup = min(len(f[0]) for f in folds)
        budgets = [b for b in (16, 32, 64, 128, 256) if b <= max_sup]
        if max_sup not in budgets and max_sup < 256:
            budgets.append(max_sup)
        b_max = budgets[-1]
        has_load = ds.payload_kg is not None
        tau_self, norm_j23 = compute_self_gravity_torque_norm(ds)

        print(f"\n--- {ds.display_name} (N={n}, groups={len(np.unique(ds.groups))}, raw_RMS={np.sqrt(np.mean(np.sum(ds.raw_err_mm**2,1))):.4f}mm, FK_res={ds.fk_residual_mm:.4f}mm, budgets={budgets}) ---", flush=True)
        robot_e2 = {
            "n_rows": int(n),
            "n_groups": int(len(np.unique(ds.groups))),
            "fk_residual_mm": float(ds.fk_residual_mm),
            "budgets": budgets,
            "main_bmax": {},
            "budget_curve": {},
            "model_h_v6_3seed_bmax": {},
            "native_pos_only_bmax": {},
        }

        # 1. 最大样本预算 b_max 下各模型适配器的主对比评测
        for mname, fn in adapters.items():
            fold_sc = []
            for f_idx, (sup_all, qry_idx) in enumerate(folds):
                sup_idx = subsample_balanced(sup_all, budget=b_max, seed=700 + f_idx, strata=ds.payload_kg)
                req, y_q = build_real_request(ds, sup_idx, qry_idx, include_load=has_load, include_chain=True)
                pred = fn(req, denom_nm=ds.denom_nm)
                fold_sc.append(score_real_3d(pred, y_q))
            agg = mean_dicts(fold_sc)
            robot_e2["main_bmax"][mname] = agg
            print(
                f"  [b={b_max:3d}] {mname:20s} | RMSE={agg['rmse_3d_mm']:.4f}mm (-{agg['reduction_pct']:.1f}%) "
                f"MAE={agg['mae_3d_mm']:.4f} P95={agg['p95_3d_mm']:.4f} NLL3D={agg['nll_3d']:.3f} cov95={agg['cov95']:.3f}",
                flush=True,
            )

        # 2. 最大预算 b_max 下 Model H_v6 的 3 随机种子均值±标准差，以及基于 seed_17 的 E-Real-6 刚度与白化诊断
        seed_metrics = []
        stiff_list = []
        whiten_folds = []
        for s_name, s_fn in seed_adapters.items():
            fold_sc = []
            for f_idx, (sup_all, qry_idx) in enumerate(folds):
                sup_idx = subsample_balanced(sup_all, budget=b_max, seed=700 + f_idx, strata=ds.payload_kg)
                req, y_q = build_real_request(ds, sup_idx, qry_idx, include_load=has_load, include_chain=True)
                pred = s_fn(req, denom_nm=ds.denom_nm)
                fold_sc.append(score_real_3d(pred, y_q))
                if s_name == "seed_17":
                    if pred.stiffness_nm_rad is not None:
                        stiff_list.append(pred.stiffness_nm_rad)
                    # 查询集上的渐进式残差白化分析
                    r0 = y_q
                    r1 = y_q - pred.g_pos_mm
                    r2 = y_q - pred.g_pos_mm - pred.e_pos_mm
                    r3 = y_q - pred.y_pos_mm
                    t_q = norm_j23[qry_idx]
                    q_q = ds.q_rad[qry_idx]
                    whiten_folds.append({
                        "rmse_mm": {
                            "raw": float(np.sqrt(np.mean(np.sum(r0 ** 2, 1)))),
                            "after_G": float(np.sqrt(np.mean(np.sum(r1 ** 2, 1)))),
                            "after_GE": float(np.sqrt(np.mean(np.sum(r2 ** 2, 1)))),
                            "after_GER": float(np.sqrt(np.mean(np.sum(r3 ** 2, 1)))),
                        },
                        "grav_corr_abs_z": {
                            "raw": float(abs(pearsonr(r0[:, 2], t_q).statistic)) if np.std(t_q) > 1e-8 else 0.0,
                            "after_G": float(abs(pearsonr(r1[:, 2], t_q).statistic)) if np.std(t_q) > 1e-8 else 0.0,
                            "after_GE": float(abs(pearsonr(r2[:, 2], t_q).statistic)) if np.std(t_q) > 1e-8 else 0.0,
                            "after_GER": float(abs(pearsonr(r3[:, 2], t_q).statistic)) if np.std(t_q) > 1e-8 else 0.0,
                        },
                        "spatial_autocorr_knn5": {
                            "raw": knn_spatial_autocorr(q_q, r0, k=5),
                            "after_G": knn_spatial_autocorr(q_q, r1, k=5),
                            "after_GE": knn_spatial_autocorr(q_q, r2, k=5),
                            "after_GER": knn_spatial_autocorr(q_q, r3, k=5),
                        },
                    })
            seed_metrics.append(mean_dicts(fold_sc))

        if seed_metrics:
            for k in ("rmse_3d_mm", "mae_3d_mm", "p95_3d_mm", "reduction_pct", "nll_3d", "cov95"):
                vals = np.array([m[k] for m in seed_metrics], dtype=float)
                robot_e2["model_h_v6_3seed_bmax"][k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=0))}

        # 3. 无运动学链（native）模式对比（不提供 URDF/DH 运动学链的 Model H_v6）
        if "Model_H_v6_seed_17" in adapters:
            fn_h = adapters["Model_H_v6_seed_17"]
            f_nat = []
            for f_idx, (sup_all, qry_idx) in enumerate(folds):
                sup_idx = subsample_balanced(sup_all, budget=b_max, seed=700 + f_idx, strata=ds.payload_kg)
                req, y_q = build_real_request(ds, sup_idx, qry_idx, include_load=has_load, include_chain=False)
                pred = fn_h(req, denom_nm=ds.denom_nm)
                f_nat.append(score_real_3d(pred, y_q))
            robot_e2["native_pos_only_bmax"] = mean_dicts(f_nat)

        # 4. 核心模型的小样本标定预算曲线
        for mname in ("Phys-LS_v6", "Phys+MLP_v6", "Phys_v6", "DeepMLP_v6", "Model_H_v6_seed_17"):
            if mname not in adapters:
                continue
            fn = adapters[mname]
            robot_e2["budget_curve"][mname] = {}
            for b in budgets:
                fold_sc = []
                for f_idx, (sup_all, qry_idx) in enumerate(folds):
                    sup_idx = subsample_balanced(sup_all, budget=b, seed=800 + f_idx, strata=ds.payload_kg)
                    req, y_q = build_real_request(ds, sup_idx, qry_idx, include_load=has_load, include_chain=True)
                    pred = fn(req, denom_nm=ds.denom_nm)
                    fold_sc.append(score_real_3d(pred, y_q))
                robot_e2["budget_curve"][mname][str(b)] = mean_dicts(fold_sc)

        # 5. R3330 历史固定划分评测：训练集（273）-> 测试集（68）
        if ds.name == "R3330":
            tr_idx = np.where(ds.batch_id == "train")[0]
            te_idx = np.where(ds.batch_id == "test")[0]
            hist_res = {}
            for mname, fn in adapters.items():
                req, y_q = build_real_request(ds, tr_idx, te_idx, include_load=False, include_chain=True)
                hist_res[mname] = score_real_3d(fn(req, denom_nm=ds.denom_nm), y_q)
            robot_e2["historical_train_to_test"] = hist_res

        res_e2[ds.name] = robot_e2

        # 当前真机的 E-Real-6 诊断结果汇总
        stiff_arr = np.asarray(stiff_list, dtype=np.float64) if stiff_list else None
        res_e6[ds.name] = {
            "iso_repeatability_mm": ds.iso_repeatability_mm,
            "literature_stiffness_range_nm_rad": list(ds.literature_stiffness_range_nm_rad),
            "identified_stiffness_median_nm_rad": np.median(stiff_arr, axis=0).tolist() if stiff_arr is not None else None,
            "identified_stiffness_j2_j3_median_nm_rad": float(np.median(stiff_arr[:, 1:3])) if stiff_arr is not None else None,
            "progressive_whitening": mean_dicts(whiten_folds) if whiten_folds else None,
        }
        if stiff_arr is not None:
            wh = res_e6[ds.name]["progressive_whitening"]
            print(
                f"  [E-Real-6 {ds.name}] K_J2J3_med={res_e6[ds.name]['identified_stiffness_j2_j3_median_nm_rad']:.2e} N*m/rad "
                f"(lit={ds.literature_stiffness_range_nm_rad[0]:.1e}..{ds.literature_stiffness_range_nm_rad[1]:.1e}) | "
                f"Whiten spatial_rho: raw={wh['spatial_autocorr_knn5']['raw']:.3f} -> G={wh['spatial_autocorr_knn5']['after_G']:.3f} "
                f"-> GE={wh['spatial_autocorr_knn5']['after_GE']:.3f} -> GER={wh['spatial_autocorr_knn5']['after_GER']:.3f}",
                flush=True,
            )

    return res_e2, res_e6


# ---------------------------------------------------------------------------
# E-Real-3：4 台空载真机上的自重高力矩外推实验
# ---------------------------------------------------------------------------
def run_e_real_3_torque_extrap(
    no_load_datasets: list[RealRobotDatasetV6],
    anchor: Path,
    phyj_model: PhyJDGPv6,
) -> dict:
    print("\n================ E-Real-3: Self-Weight High-Torque Extrapolation (Low 50% -> High 50%) ================", flush=True)
    variants = {
        "Phys-LS_G_only": RealPhysLSAdapterV6(anchor, g_only=True),
        "Phys-LS_G_Eself": RealPhysLSAdapterV6(anchor, g_only=False),
        "Phys_GP_G_only": RealPhysGPAdapterV6(anchor, g_only=True),
        "Phys_GP_G_Eself": RealPhysGPAdapterV6(anchor, g_only=False),
        "Model_H_v6_G_only_noGP": RealPhyJAdapterV6(phyj_model, g_only=True, no_gp=True),
        "Model_H_v6_G_only_GP": RealPhyJAdapterV6(phyj_model, g_only=True, no_gp=False),
        "Model_H_v6_G_Eself_noGP": RealPhyJAdapterV6(phyj_model, g_only=False, no_gp=True),
        "Model_H_v6_Full": RealPhyJAdapterV6(phyj_model, g_only=False, no_gp=False),
    }
    out = {}
    for ds in no_load_datasets:
        _, norm_j23 = compute_self_gravity_torque_norm(ds)
        # 严格按空间构型簇的平均重力力矩划分，确保高低力矩区间之间不存在近邻构型泄漏
        ug = np.unique(ds.groups)
        g_tau = np.array([norm_j23[ds.groups == g].mean() for g in ug])
        med_tau = float(np.median(g_tau))
        low_groups = set(ug[g_tau <= med_tau].tolist())
        sup_all = np.array([i for i, g in enumerate(ds.groups) if g in low_groups], dtype=int)
        qry_idx = np.array([i for i, g in enumerate(ds.groups) if g not in low_groups], dtype=int)
        sup_idx = subsample_balanced(sup_all, budget=min(256, len(sup_all)), seed=909)
        req, y_q = build_real_request(ds, sup_idx, qry_idx, include_load=False, include_chain=True)

        print(f"  [{ds.name}] Low-torque sup={len(sup_idx)} (mean {norm_j23[sup_idx].mean():.1f} N*m) -> High-torque qry={len(qry_idx)} (mean {norm_j23[qry_idx].mean():.1f} N*m)", flush=True)
        ds_res = {
            "n_support": int(len(sup_idx)),
            "n_query": int(len(qry_idx)),
            "sup_mean_torque_nm": float(norm_j23[sup_idx].mean()),
            "qry_mean_torque_nm": float(norm_j23[qry_idx].mean()),
            "models": {},
        }
        for vname, vfn in variants.items():
            pred = vfn(req, denom_nm=ds.denom_nm)
            sc = score_real_3d(pred, y_q)
            res_after_g = y_q - pred.g_pos_mm
            res_after_ge = y_q - pred.g_pos_mm - pred.e_pos_mm
            t_q = norm_j23[qry_idx]
            sc["grav_corr_after_G_z"] = float(pearsonr(res_after_g[:, 2], t_q).statistic) if np.std(t_q) > 1e-8 else 0.0
            sc["grav_corr_after_GE_z"] = float(pearsonr(res_after_ge[:, 2], t_q).statistic) if np.std(t_q) > 1e-8 else 0.0
            ds_res["models"][vname] = sc
            print(
                f"    {vname:24s} | RMSE={sc['rmse_3d_mm']:.4f}mm Z_RMSE={sc['rmse_xyz_mm'][2]:.4f}mm "
                f"r(resZ,tau): afterG={sc['grav_corr_after_G_z']:+.3f} -> afterGE={sc['grav_corr_after_GE_z']:+.3f}",
                flush=True,
            )
        out[ds.name] = ds_res
    return out


# ---------------------------------------------------------------------------
# E-Real-4：真机实测背景下的反事实物理扰动注入（UR5 与 R2700）
# ---------------------------------------------------------------------------
def run_e_real_4_counterfactual(
    target_datasets: list[RealRobotDatasetV6],
    adapters: dict,
    n_seeds: int = 10,
) -> dict:
    print("\n================ E-Real-4: Real-Background Counterfactual Injection (Recovery & Leakage) ================", flush=True)
    out = {}
    for ds in target_datasets:
        folds = make_group_folds(ds.groups, n_folds=5, seed=444)
        sup_all, qry_idx = folds[0]
        sup_idx = subsample_balanced(sup_all, budget=min(192, len(sup_all)), seed=445)
        out[ds.name] = {}

        for kind in ("G", "E"):
            print(f"  [{ds.name} inject delta-{kind} ({n_seeds} random physical seeds)]", flush=True)
            out[ds.name][f"inject_{kind}"] = {}
            for mname, fn in adapters.items():
                rec_rates, leak_other1, leak_other2, err_rms_list, inj_rms_list = [], [], [], [], []
                for s_i in range(n_seeds):
                    obs_inj, delta_mm, m_kg, com_m = inject_physical_counterfactual(ds, kind, seed=1000 + s_i)
                    use_load = (kind == "E")
                    # 在未注入扰动的原始实测数据上使用完全一致的负载设计矩阵 m_kg 运行基准预测
                    # （保证基准组与扰动注入组之间的 B_sup/B_qry 条件化矩阵严格一致）
                    req_base, _ = build_real_request(
                        ds, sup_idx, qry_idx, include_load=use_load, include_chain=True,
                        payload_override_kg=m_kg, payload_com_override_m=com_m,
                    )
                    req_inj, _ = build_real_request(
                        ds, sup_idx, qry_idx, include_load=use_load, include_chain=True,
                        obs_pos_override_m=obs_inj, payload_override_kg=m_kg, payload_com_override_m=com_m,
                    )
                    p_base = fn(req_base, denom_nm=ds.denom_nm)
                    p_inj = fn(req_inj, denom_nm=ds.denom_nm)

                    dg = p_inj.g_pos_mm - p_base.g_pos_mm
                    de = p_inj.e_pos_mm - p_base.e_pos_mm
                    dr = p_inj.r_pos_mm - p_base.r_pos_mm
                    d_true = delta_mm[qry_idx]
                    inj_rms = float(np.sqrt(np.mean(np.sum(d_true ** 2, axis=-1))))
                    inj_rms_list.append(inj_rms)

                    if kind == "G":
                        target_pred, o1, o2 = dg, de, dr
                    else:
                        target_pred, o1, o2 = de, dg, dr

                    err_rms = float(np.sqrt(np.mean(np.sum((target_pred - d_true) ** 2, axis=-1))))
                    err_rms_list.append(err_rms)
                    rec_rates.append(100.0 * (1.0 - err_rms / max(inj_rms, 1e-9)))
                    leak_other1.append(100.0 * float(np.sqrt(np.mean(np.sum(o1 ** 2, axis=-1)))) / max(inj_rms, 1e-9))
                    leak_other2.append(100.0 * float(np.sqrt(np.mean(np.sum(o2 ** 2, axis=-1)))) / max(inj_rms, 1e-9))

                o1_lbl, o2_lbl = ("E_leak_pct", "R_leak_pct") if kind == "G" else ("G_leak_pct", "R_leak_pct")
                entry = {
                    "injected_rms_mm": float(np.mean(inj_rms_list)),
                    "recovery_err_rms_mm": float(np.mean(err_rms_list)),
                    "recovery_rate_pct_mean": float(np.mean(rec_rates)),
                    "recovery_rate_pct_std": float(np.std(rec_rates)),
                    o1_lbl: float(np.mean(leak_other1)),
                    o2_lbl: float(np.mean(leak_other2)),
                }
                out[ds.name][f"inject_{kind}"][mname] = entry
                print(
                    f"    {mname:20s} | Recovery={entry['recovery_rate_pct_mean']:6.2f}%±{entry['recovery_rate_pct_std']:.2f}% "
                    f"(err={entry['recovery_err_rms_mm']:.4f}/{entry['injected_rms_mm']:.3f}mm) | "
                    f"{o1_lbl}={entry[o1_lbl]:5.2f}% {o2_lbl}={entry[o2_lbl]:5.2f}%",
                    flush=True,
                )
    return out


# ---------------------------------------------------------------------------
# E-Real-5：跨采集批次物理参数不变性验证（R3100 第 1..4 批次）
# ---------------------------------------------------------------------------
def run_e_real_5_cross_session(r3100: RealRobotDatasetV6, adapters: dict) -> dict:
    print("\n================ E-Real-5: Cross-Session Physical Invariance (KR210 R3100 Batch 1..4) ================", flush=True)
    batches = ("batch1", "batch2", "batch3", "batch4")
    all_qry = np.arange(len(r3100.q_rad))
    out = {"pairwise_field_consistency": {}, "cross_batch_transfer_b1_to_b234": {}}

    for mname, fn in adapters.items():
        g_fields, e_fields = [], []
        transfer_scores = []
        b1_idx = np.where(r3100.batch_id == "batch1")[0]

        for bname in batches:
            sup_idx = np.where(r3100.batch_id == bname)[0]
            req, _ = build_real_request(r3100, sup_idx, all_qry, include_load=False, include_chain=True)
            pred = fn(req, denom_nm=r3100.denom_nm)
            g_fields.append(pred.g_pos_mm)
            e_fields.append(pred.e_pos_mm)

        # 跨批次迁移：仅在第 1 批次上标定 -> 预测第 2、3、4 批次
        for tgt_b in ("batch2", "batch3", "batch4"):
            qry_b = np.where(r3100.batch_id == tgt_b)[0]
            req, y_q = build_real_request(r3100, b1_idx, qry_b, include_load=False, include_chain=True)
            transfer_scores.append(score_real_3d(fn(req, denom_nm=r3100.denom_nm), y_q))

        # 计算 4 个独立采集批次辨识物理参数之间的两两余弦相似度与均方根差异
        g_cos, g_diff, e_cos, e_diff = [], [], [], []
        for i in range(len(batches)):
            for j in range(i + 1, len(batches)):
                gi, gj = g_fields[i].reshape(-1), g_fields[j].reshape(-1)
                ei, ej = e_fields[i].reshape(-1), e_fields[j].reshape(-1)
                g_cos.append(float(np.dot(gi, gj) / max(np.linalg.norm(gi) * np.linalg.norm(gj), 1e-12)))
                g_diff.append(float(np.sqrt(np.mean(np.sum((g_fields[i] - g_fields[j]) ** 2, axis=-1)))))
                e_cos.append(float(np.dot(ei, ej) / max(np.linalg.norm(ei) * np.linalg.norm(ej), 1e-12)))
                e_diff.append(float(np.sqrt(np.mean(np.sum((e_fields[i] - e_fields[j]) ** 2, axis=-1)))))

        out["pairwise_field_consistency"][mname] = {
            "G_pairwise_cos_sim": float(np.mean(g_cos)),
            "G_pairwise_rms_diff_mm": float(np.mean(g_diff)),
            "E_pairwise_cos_sim": float(np.mean(e_cos)),
            "E_pairwise_rms_diff_mm": float(np.mean(e_diff)),
        }
        agg_tr = mean_dicts(transfer_scores)
        out["cross_batch_transfer_b1_to_b234"][mname] = agg_tr
        print(
            f"  {mname:20s} | G_cos={np.mean(g_cos):.4f} (diff={np.mean(g_diff):.4f}mm) | "
            f"E_cos={np.mean(e_cos):.4f} (diff={np.mean(e_diff):.4f}mm) | "
            f"B1->B234 RMSE={agg_tr['rmse_3d_mm']:.4f}mm (raw={agg_tr['raw_rmse_mm']:.3f}mm)",
            flush=True,
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v8-root", type=Path, required=True)
    parser.add_argument("--exp-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    artifacts = args.exp_root / "artifacts"
    anchor = artifacts / "phys_anchor_v6.npz"

    # 加载全部 5 台真机（共 6 个实测数据集）
    print("Loading all 5 real robots (6 datasets)...", flush=True)
    kr300_sw1 = load_kr300_real(args.v8_root / "real", subworkspace=1)
    kr300_sw2 = load_kr300_real(args.v8_root / "real", subworkspace=2)
    ur5 = load_internal_real(args.v8_root, "UR5")
    r2700 = load_internal_real(args.v8_root, "R2700")
    r3100 = load_internal_real(args.v8_root, "R3100")
    r3330 = load_internal_real(args.v8_root, "R3330")
    all_datasets = [kr300_sw1, kr300_sw2, ur5, r2700, r3100, r3330]

    # 加载冻结的 8 轮训练权重检查点（纯仿真训练，零真机微调）
    seed_models = {
        f"seed_{s}": PhyJDGPv6.load_checkpoint(args.exp_root / f"phyj_v6_formal/seed_{s}/best.pt", device="cpu")
        for s in (17, 29, 43)
        if (args.exp_root / f"phyj_v6_formal/seed_{s}/best.pt").exists()
    }
    seed_adapters = {k: RealPhyJAdapterV6(m) for k, m in seed_models.items()}

    adapters = {
        "Phys-LS_v6": RealPhysLSAdapterV6(anchor),
        "Phys_v6": RealPhysGPAdapterV6(anchor),
    }
    deep_ckpt = artifacts / "deep_mlp_v6/best.pt"
    if deep_ckpt.exists():
        adapters["DeepMLP_v6"] = RealGenericPredictorAdapterV6(
            DeepMLPPredictorV6(DeepMLPBaselineV6.load_checkpoint(deep_ckpt, device="cpu"))
        )
    pmlp_ckpt = artifacts / "phys_mlp_v6/best.pt"
    if pmlp_ckpt.exists():
        adapters["Phys+MLP_v6"] = RealGenericPredictorAdapterV6(
            PhysMLPPredictorV6(PhysMLPBaselineV6.load_checkpoint(pmlp_ckpt, device="cpu"), anchor)
        )
    if "seed_17" in seed_adapters:
        adapters["Model_H_v6_seed_17"] = seed_adapters["seed_17"]
    for ab in ("H_v6_ab1_no_hyperprior", "H_v6_ab5_no_het_rep"):
        ab_p = args.exp_root / f"ablations/{ab}/best.pt"
        if ab_p.exists():
            adapters[ab] = RealPhyJAdapterV6(PhyJDGPv6.load_checkpoint(ab_p, device="cpu"))

    print(f"Loaded frozen zero-shot models: {list(adapters.keys())}", flush=True)

    summary = {
        "version": "6.1.0-real-sim2real",
        "exp_root": str(args.exp_root),
        "datasets": {
            ds.name: {
                "display_name": ds.display_name,
                "n_rows": int(len(ds.q_rad)),
                "n_groups": int(len(np.unique(ds.groups))),
                "raw_rmse_mm": float(np.sqrt(np.mean(np.sum(ds.raw_err_mm ** 2, axis=-1)))),
                "fk_residual_mm": float(ds.fk_residual_mm),
                "has_explicit_load": ds.payload_kg is not None,
            }
            for ds in all_datasets
        },
    }

    summary["E_Real_1_KR300"] = run_e_real_1_kr300(kr300_sw1, kr300_sw2, adapters)
    e2_res, e6_res = run_e_real_2_and_6_all_robots(all_datasets, adapters, seed_adapters)
    summary["E_Real_2_All_5_Robots"] = e2_res
    summary["E_Real_6_Stiffness_And_Whitening"] = e6_res
    summary["E_Real_3_SelfWeight_Torque_Extrap"] = run_e_real_3_torque_extrap(
        [ur5, r2700, r3100, r3330], anchor, seed_models["seed_17"]
    )
    cf_adapters = {k: adapters[k] for k in ("Phys-LS_v6", "Phys_v6", "DeepMLP_v6", "Phys+MLP_v6", "Model_H_v6_seed_17") if k in adapters}
    summary["E_Real_4_Counterfactual_Injection"] = run_e_real_4_counterfactual([ur5, r2700], cf_adapters, n_seeds=10)
    summary["E_Real_5_Cross_Session_R3100"] = run_e_real_5_cross_session(r3100, cf_adapters)
    summary["elapsed_seconds"] = float(time.perf_counter() - t0)

    out_json = args.out_dir / "ger_v6_real_robots_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete real-robot Sim-to-Real summary -> {out_json} ({summary['elapsed_seconds']/60:.2f} min)", flush=True)


if __name__ == "__main__":
    main()
