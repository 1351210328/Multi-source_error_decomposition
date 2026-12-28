#!/usr/bin/env python3
"""统计重算脚本：剔除 Ext_UR10_TMAC（80 点小样本）前后全项目统计量重算 + 95%/90% 双置信度显著性检验 + 3 种子 N=27/24 对照。

说明：
1. 仅读取 `results/` 下的既有 JSON 产物，不修改或删除任何历史评测汇总及原始数据；
2. 不移动、不删除 `Ext_UR10_TMAC` 原始数据；
3. 在同一组配对 Bootstrap 重抽样分布上同时导出 95%（α=0.05）与 90%（α=0.10）置信区间、Wilson 胜率区间、
   Holm–Bonferroni 校正 Wilcoxon 与配对 t 检验，并内建与既有 `significance_95` 严格 `< 1e-12` 对齐断言；
4. 输出统一落盘至 `results/summaries/v10_recomputed_no_ur10_and_sig90.json`。
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

import numpy as np
from scipy import stats

# 项目路径定位（脚本位于 <REPO_ROOT>/results/process_scripts/）
REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = REPO_ROOT / "code"
RESULTS_ROOT = REPO_ROOT / "results"
OUT_JSON_PATH = RESULTS_ROOT / "summaries" / "v10_recomputed_no_ur10_and_sig90.json"

if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.eval.eval_real_v10 import SEQUENCE_TO_PHYSICAL_ROBOT_V10  # noqa: E402
from src.metrics.metrics_v10 import finalize_sim_metrics_v10  # noqa: E402
from src.metrics.significance_v10 import holm_bonferroni_adjust, wilson_ci_95  # noqa: E402

# 常量定义
EXCLUDED_SEQ = "Ext_UR10_TMAC"
ALL_BUDGETS: tuple[int, ...] = (8, 16, 32, 64, 128, 256, 512)
Z_95 = 1.959963984540054
Z_90 = 1.6448536269514722
CHAMPION_TAG = "champion_ec_v4_het"

# 11 个内部正式测试真机模型标识
FORMAL_REAL_TAGS: tuple[str, ...] = (
    "ec_v4_het_s2",
    "ec_v4_homo_s3",
    "ec_v3_homo",
    "po_icnp_v3",
    "js_pno_v3",
    "pfg_vnp_v2",
    "se_pddeq_v2",
    "ec_v4_het_s1",
    "ec_v4_het_s3",
    "ec_v4_homo_s1",
    "ec_v4_homo_s2",
)
FORMAL_PRIMARY_7: tuple[str, ...] = FORMAL_REAL_TAGS[:7]
HET_3SEED_TAGS: tuple[str, ...] = ("ec_v4_het_s1", "ec_v4_het_s2", "ec_v4_het_s3")
HOMO_3SEED_TAGS: tuple[str, ...] = ("ec_v4_homo_s1", "ec_v4_homo_s2", "ec_v4_homo_s3")

# 方案 1/2 中 7 个主模型
FORENSIC_7_TAGS: tuple[str, ...] = FORMAL_PRIMARY_7

# 方案 1 天然 R 指标键
PLAN1_METRIC_KEYS: tuple[str, ...] = (
    "rmse_uncalibrated_mm",
    "rmse_ref_ge_ols_mm",
    "rmse_model_ge_only_mm",
    "rmse_model_ger_full_mm",
    "r_net_gain_over_model_ge_mm",
    "r_net_gain_over_ref_ge_mm",
    "obj_orth_nonge_rms_mm",
    "obj_orth_r_pred_err_mm",
    "obj_orth_r2",
    "obj_orth_corr",
)

# 方案 2 多频带指标键
PLAN2_BANDS: tuple[str, ...] = ("L_wide_w085", "M_local_w025", "H_reducer_harm234")
PLAN2_METRIC_KEYS: tuple[str, ...] = ("rmse_dy_mm", "rmse_dR_mm", "dG_leak_rms_mm")

# 方案 3 软 RSR 扫参指标键
PLAN3_METRIC_KEYS: tuple[str, ...] = (
    "exp1_pos_mm",
    "exp1_ge_only_mm",
    "wide_dy_mm",
    "wide_dR_mm",
    "harm_dy_mm",
    "harm_dR_mm",
)


# ---------------------------------------------------------------------------
# 一、双置信度（95% + 90%）配对统计显著性检验原语
# ---------------------------------------------------------------------------
def _stars_95(p_val: float) -> str:
    """将 p 值转化为 95% 主标准星号标注（*** / ** / * / ns）。"""
    if not math.isfinite(p_val):
        return "n/a"
    if p_val < 1e-3:
        return "***"
    if p_val < 1e-2:
        return "**"
    if p_val < 5e-2:
        return "*"
    return "ns"


def _stars_90(p_val: float) -> str:
    """将 p 值转化为 90% 补充标准星号标注（*** / ** / * / † / ns）。"""
    if not math.isfinite(p_val):
        return "n/a"
    if p_val < 1e-3:
        return "***"
    if p_val < 1e-2:
        return "**"
    if p_val < 5e-2:
        return "*"
    if p_val < 1e-1:
        return "†"
    return "ns"


def _paired_bootstrap_dual_ci(
    diffs: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> tuple[float, float, float, float, float]:
    """在同一组 Bootstrap 重抽样分布上同时计算均值、95% 区间与 90% 区间（完全复用原始分块采样逻辑）。"""
    d = np.asarray(diffs, dtype=np.float64).reshape(-1)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    mean_val = float(np.mean(d))
    if n == 1 or float(np.ptp(d)) <= 1e-15:
        return mean_val, mean_val, mean_val, mean_val, mean_val

    rng = np.random.default_rng(seed)
    chunk = 2000
    boot_means = np.empty((int(n_boot),), dtype=np.float64)
    pos = 0
    while pos < n_boot:
        k = min(chunk, n_boot - pos)
        idx = rng.integers(0, n, size=(k, n))
        boot_means[pos : pos + k] = np.mean(d[idx], axis=1)
        pos += k
    ci95_lo = float(np.quantile(boot_means, 0.025))
    ci95_hi = float(np.quantile(boot_means, 0.975))
    ci90_lo = float(np.quantile(boot_means, 0.05))
    ci90_hi = float(np.quantile(boot_means, 0.95))
    return mean_val, ci95_lo, ci95_hi, ci90_lo, ci90_hi


def paired_significance_dual(
    ref_vals: Sequence[float] | np.ndarray,
    base_vals: Sequence[float] | np.ndarray,
    *,
    lower_is_better: bool = True,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """同时计算 95%（α=0.05）与 90%（α=0.10）置信度下的完整配对统计显著性检验结果。"""
    ref = np.asarray(ref_vals, dtype=np.float64).reshape(-1)
    base = np.asarray(base_vals, dtype=np.float64).reshape(-1)
    if len(ref) != len(base):
        raise ValueError(f"配对样本长度不一致: len(ref)={len(ref)} vs len(base)={len(base)}")
    valid = np.isfinite(ref) & np.isfinite(base)
    ref = ref[valid]
    base = base[valid]
    n = len(ref)
    if n == 0:
        raise ValueError("有效有限配对样本数为 0")

    diffs = (base - ref) if lower_is_better else (ref - base)
    mean_gain, ci95_lo, ci95_hi, ci90_lo, ci90_hi = _paired_bootstrap_dual_ci(
        diffs, n_boot=n_boot, seed=seed
    )
    ref_mean = float(np.mean(ref))
    base_mean = float(np.mean(base))
    ref_std = float(np.std(ref, ddof=1)) if n > 1 else 0.0
    base_std = float(np.std(base, ddof=1)) if n > 1 else 0.0
    diff_std = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    cohens_dz = (
        float(mean_gain / diff_std)
        if diff_std > 1e-15
        else (0.0 if abs(mean_gain) <= 1e-15 else math.copysign(float("inf"), mean_gain))
    )
    rel_gain_pct = float(100.0 * mean_gain / max(abs(base_mean), 1e-12))

    # 双侧配对 t 检验
    if n < 2 or diff_std <= 1e-15:
        p_ttest = 1.0 if abs(mean_gain) <= 1e-15 else 0.0
    else:
        t_res = stats.ttest_rel(base, ref) if lower_is_better else stats.ttest_rel(ref, base)
        p_ttest = float(t_res.pvalue) if math.isfinite(float(t_res.pvalue)) else 1.0

    # 双侧 Wilcoxon 符号秩检验（非零差值数 < 6 时退回精确二项符号检验）
    nz = diffs[np.abs(diffs) > 1e-15]
    if len(nz) == 0:
        p_wilcoxon = 1.0
    elif len(nz) < 6:
        n_pos = int(np.sum(nz > 0.0))
        p_wilcoxon = float(stats.binomtest(n_pos, len(nz), p=0.5, alternative="two-sided").pvalue)
    else:
        w_res = stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
        p_wilcoxon = float(w_res.pvalue) if math.isfinite(float(w_res.pvalue)) else 1.0

    wins = int(np.sum(diffs > 1e-15))
    ties = int(np.sum(np.abs(diffs) <= 1e-15))
    win_rate = float(wins / float(n))
    w95_lo, w95_hi = wilson_ci_95(wins, n, z=Z_95)
    w90_lo, w90_hi = wilson_ci_95(wins, n, z=Z_90)
    ci95_excl = bool((ci95_lo > 0.0) or (ci95_hi < 0.0))
    ci90_excl = bool((ci90_lo > 0.0) or (ci90_hi < 0.0))
    direction = "champion_better" if mean_gain > 0.0 else ("baseline_better" if mean_gain < 0.0 else "tie")

    return {
        "n_pairs": int(n),
        "lower_is_better": bool(lower_is_better),
        "ref_mean": ref_mean,
        "ref_std": ref_std,
        "base_mean": base_mean,
        "base_std": base_std,
        "mean_gain": mean_gain,
        "rel_gain_pct": rel_gain_pct,
        "ci95_lo": ci95_lo,
        "ci95_hi": ci95_hi,
        "ci95_excludes_zero": ci95_excl,
        "ci90_lo": ci90_lo,
        "ci90_hi": ci90_hi,
        "ci90_excludes_zero": ci90_excl,
        "p_ttest": p_ttest,
        "p_wilcoxon": p_wilcoxon,
        "cohens_dz": cohens_dz if math.isfinite(cohens_dz) else (99.0 if cohens_dz > 0 else -99.0),
        "wins": wins,
        "ties": ties,
        "win_rate": win_rate,
        "win_rate_ci95_lo": w95_lo,
        "win_rate_ci95_hi": w95_hi,
        "win_rate_ci90_lo": w90_lo,
        "win_rate_ci90_hi": w90_hi,
        "direction": direction,
        "significant_95_raw": bool(ci95_excl and (p_wilcoxon < 0.05)),
        "significant_90_raw": bool(ci90_excl and (p_wilcoxon < 0.10)),
        "stars_95_raw": _stars_95(p_wilcoxon),
        "stars_90_raw": _stars_90(p_wilcoxon),
    }


def summarize_pairwise_dual(
    ref_vals: Sequence[float] | np.ndarray,
    baseline_vals_by_name: dict[str, Sequence[float] | np.ndarray],
    *,
    lower_is_better: bool = True,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """对多组对比基线同时计算 95% 与 90% 置信度检验并施加全局 Holm–Bonferroni 校正。"""
    names = list(baseline_vals_by_name.keys())
    raw_results: dict[str, dict[str, Any]] = {}
    for idx, name in enumerate(names):
        raw_results[name] = paired_significance_dual(
            ref_vals,
            baseline_vals_by_name[name],
            lower_is_better=lower_is_better,
            n_boot=n_boot,
            seed=seed + 17 * idx,
        )
    p_t_adj = holm_bonferroni_adjust([raw_results[n]["p_ttest"] for n in names])
    p_w_adj = holm_bonferroni_adjust([raw_results[n]["p_wilcoxon"] for n in names])
    for name, pt, pw in zip(names, p_t_adj, p_w_adj, strict=True):
        r = raw_results[name]
        r["p_ttest_holm"] = pt
        r["p_wilcoxon_holm"] = pw
        r["significant_95_holm"] = bool(r["ci95_excludes_zero"] and (pw < 0.05))
        r["significant_90_holm"] = bool(r["ci90_excludes_zero"] and (pw < 0.10))
        r["stars_95_holm"] = _stars_95(pw)
        r["stars_90_holm"] = _stars_90(pw)
    return raw_results


# ---------------------------------------------------------------------------
# 二、通用聚合与加载辅助函数
# ---------------------------------------------------------------------------
def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _macro_by_robot(seq_to_val: dict[str, float]) -> dict[str, float]:
    """按物理机械臂等权宏平均（同时返回按序列平均与按物理机械臂宏平均）。"""
    by_r: dict[str, list[float]] = defaultdict(list)
    for sn, val in seq_to_val.items():
        by_r[SEQUENCE_TO_PHYSICAL_ROBOT_V10[sn]].append(float(val))
    return {
        "n_sequences": len(seq_to_val),
        "n_robots": len(by_r),
        "mean_by_sequence": float(np.mean(list(seq_to_val.values()))),
        "macro_by_robot": float(np.mean([float(np.mean(v)) for v in by_r.values()])),
    }


def _summarize_real_exp1_for_model(
    rd: dict[str, Any],
    exclude_seqs: tuple[str, ...] = (),
) -> dict[str, Any]:
    """按指定排除列表汇总单模型真机实验一（全部 7 档预算 + 6D/3D b=512 分口径）。"""
    per_seq = rd["exp1_total_and_budgets"]["per_sequence"]
    kept_seqs = [s for s in sorted(per_seq.keys()) if s not in exclude_seqs]
    seqs_6d = [s for s in kept_seqs if per_seq[s]["mode"] == "6D"]
    seqs_3d = [s for s in kept_seqs if per_seq[s]["mode"] == "3D"]

    by_budget: dict[str, Any] = {}
    for b in ALL_BUDGETS:
        bk = str(b)
        pos_map = {s: float(per_seq[s]["by_budget"][bk]["pos_rmse_mm"]) for s in kept_seqs}
        pos_agg = _macro_by_robot(pos_map)

        m6 = {
            k: float(np.mean([float(per_seq[s]["by_budget"][bk][k]) for s in seqs_6d]))
            for k in ("pos_rmse_mm", "rot_rmse_deg", "cov95_pose6d", "marg6d_nll", "effective_budget_mean")
        }
        # 3D 分口径同时给出按序列平均和按物理机械臂宏平均（KR300 有 2 序列）
        m3_seq: dict[str, float] = {}
        m3_rob: dict[str, float] = {}
        for k in ("pos_rmse_mm", "cov95_pos3d", "marg3d_nll", "effective_budget_mean"):
            k_map = {s: float(per_seq[s]["by_budget"][bk][k]) for s in seqs_3d}
            agg = _macro_by_robot(k_map)
            m3_seq[k] = agg["mean_by_sequence"]
            m3_rob[k] = agg["macro_by_robot"]

        by_budget[bk] = {
            "n_sequences": pos_agg["n_sequences"],
            "n_robots": pos_agg["n_robots"],
            "mean_sequence_pos_rmse_mm": pos_agg["mean_by_sequence"],
            "macro_robot_pos_rmse_mm": pos_agg["macro_by_robot"],
            "mean_6d": m6,
            "mean_3d_by_sequence": m3_seq,
            "macro_3d_by_robot": m3_rob,
        }
    return {
        "kept_sequences": kept_seqs,
        "n_sequences": len(kept_seqs),
        "n_robots": len({SEQUENCE_TO_PHYSICAL_ROBOT_V10[s] for s in kept_seqs}),
        "n_3d_sequences": len(seqs_3d),
        "n_3d_robots": len({SEQUENCE_TO_PHYSICAL_ROBOT_V10[s] for s in seqs_3d}),
        "by_budget": by_budget,
    }


def _summarize_real_exp2_for_model(
    rd: dict[str, Any],
    exclude_seqs: tuple[str, ...] = (),
) -> dict[str, Any]:
    """按指定排除列表汇总单模型真机实验二（delta_G / delta_R / delta_E / 方案 1 天然 R）。"""
    e2 = rd["exp2_single_source_diff"]
    dg_all = e2["delta_G_by_sequence"]
    dr_all = e2["delta_R_by_sequence"]
    kept_seqs = [s for s in sorted(dg_all.keys()) if s not in exclude_seqs]

    dg_pos = _macro_by_robot({s: float(dg_all[s]["delta_G_pos_rmse_mm"]) for s in kept_seqs})
    dr_pos = _macro_by_robot({s: float(dr_all[s]["delta_R_pos_rmse_mm"]) for s in kept_seqs})
    s6 = e2["summary_6_metrics"]

    out: dict[str, Any] = {
        "n_sequences": len(kept_seqs),
        "n_robots": dg_pos["n_robots"],
        "delta_G_pos_mean_seq_mm": dg_pos["mean_by_sequence"],
        "delta_G_pos_macro_robot_mm": dg_pos["macro_by_robot"],
        "delta_G_rot_deg_unchanged": float(s6["delta_G_rot_rmse_deg"]),
        "delta_E_natural_mm_unchanged": float(s6["delta_E_pos_rmse_mm_natural"]),
        "delta_E_6d_pos_mm_unchanged": float(s6["delta_E_pos_rmse_mm_6d_controlled"]),
        "delta_E_6d_rot_deg_unchanged": float(s6["delta_E_rot_rmse_deg_6d_controlled"]),
        "delta_R_pos_mean_seq_mm": dr_pos["mean_by_sequence"],
        "delta_R_pos_macro_robot_mm": dr_pos["macro_by_robot"],
        "delta_R_rot_deg_unchanged": float(s6["delta_R_rot_rmse_deg"]),
    }

    nat_r = e2.get("natural_R_verification")
    if nat_r and "per_sequence" in nat_r:
        ps = nat_r["per_sequence"]
        nat_summary: dict[str, Any] = {}
        for mk in PLAN1_METRIC_KEYS:
            agg = _macro_by_robot({s: float(ps[s][mk]) for s in kept_seqs})
            nat_summary[mk] = {
                "mean_by_sequence": agg["mean_by_sequence"],
                "macro_by_robot": agg["macro_by_robot"],
            }
        # 记录天然 R 可重复结构残差与负载泄漏（不含 Ext_UR10_TMAC，不受影响）
        nat_summary["multiload_r_leak"] = nat_r.get("multiload_r_leak")
        nat_summary["repeatable_structure"] = nat_r.get("repeatable_structure")
        out["natural_R"] = nat_summary
    return out


def _extract_sim_paired_vectors(
    sim_data: dict[str, Any],
    view: str,
    budget: int,
) -> tuple[list[str], dict[str, np.ndarray], list[str], dict[str, np.ndarray]]:
    """与 run_sota_benchmark_v10.py 严格一致的逐安装/逐机型配对向量提取逻辑。"""
    budgets = sim_data["view_budgets"][view]
    b_idx = budgets.index(int(budget))
    recs = sorted(sim_data["per_installation_records"], key=lambda x: x["directory"])

    inst_dirs = [r["directory"] for r in recs]
    inst_metrics: dict[str, list[float]] = defaultdict(list)
    by_model_raw: dict[str, list[np.ndarray]] = defaultdict(list)
    by_model_p3: dict[str, list[np.ndarray]] = defaultdict(list)

    for r in recs:
        raw_v = np.asarray(r["vecs_by_view"][view][b_idx], dtype=np.float64)
        fin = finalize_sim_metrics_v10(raw_v)
        for k, v in fin.items():
            inst_metrics[k].append(float(v))
        inst_metrics["cov95_abs_err"].append(abs(float(fin["cov95_pose6d"]) - 0.95))
        by_model_raw[r["model"]].append(raw_v)
        if view in r["prob3d_by_view"] and r["prob3d_by_view"][view]:
            p3 = np.asarray(r["prob3d_by_view"][view][b_idx], dtype=np.float64)
            inst_metrics["cov95_pos3d"].append(float(p3[0]))
            inst_metrics["marg3d_nll"].append(float(p3[1]))
            inst_metrics["cov3d_abs_err"].append(abs(float(p3[0]) - 0.95))
            by_model_p3[r["model"]].append(p3)

    model_names = sorted(by_model_raw.keys())
    model_metrics: dict[str, list[float]] = defaultdict(list)
    for m in model_names:
        m_fin = finalize_sim_metrics_v10(np.mean(by_model_raw[m], axis=0))
        for k, v in m_fin.items():
            model_metrics[k].append(float(v))
        model_metrics["cov95_abs_err"].append(abs(float(m_fin["cov95_pose6d"]) - 0.95))
        if m in by_model_p3:
            mp3 = np.mean(by_model_p3[m], axis=0)
            model_metrics["cov95_pos3d"].append(float(mp3[0]))
            model_metrics["marg3d_nll"].append(float(mp3[1]))
            model_metrics["cov3d_abs_err"].append(abs(float(mp3[0]) - 0.95))

    return (
        inst_dirs,
        {k: np.asarray(v, dtype=np.float64) for k, v in inst_metrics.items()},
        model_names,
        {k: np.asarray(v, dtype=np.float64) for k, v in model_metrics.items()},
    )


def _count_pass_stats(sig_tree: dict[str, Any]) -> dict[str, Any]:
    """递归统计显著性树中 95% / 90% 通过数与 95%→90% 切换清单（区分正负方向）。"""
    total = 0
    pass95_pos = 0
    pass95_neg = 0
    pass90_pos = 0
    pass90_neg = 0
    flips_to_90: list[dict[str, Any]] = []

    def _walk(obj: Any, path: str) -> None:
        nonlocal total, pass95_pos, pass95_neg, pass90_pos, pass90_neg
        if isinstance(obj, dict):
            if "p_wilcoxon_holm" in obj and "significant_95_holm" in obj:
                total += 1
                s95 = bool(obj["significant_95_holm"])
                s90 = bool(obj["significant_90_holm"])
                g = float(obj["mean_gain"])
                if s95:
                    if g > 0:
                        pass95_pos += 1
                    else:
                        pass95_neg += 1
                if s90:
                    if g > 0:
                        pass90_pos += 1
                    else:
                        pass90_neg += 1
                if (not s95) and s90:
                    flips_to_90.append({
                        "path": path,
                        "n_pairs": int(obj["n_pairs"]),
                        "mean_gain": g,
                        "direction": obj["direction"],
                        "ci95": [obj["ci95_lo"], obj["ci95_hi"]],
                        "ci90": [obj["ci90_lo"], obj["ci90_hi"]],
                        "p_wilcoxon": float(obj["p_wilcoxon"]),
                        "p_wilcoxon_holm": float(obj["p_wilcoxon_holm"]),
                        "p_ttest_holm": float(obj["p_ttest_holm"]),
                        "wins": int(obj["wins"]),
                    })
            else:
                for k, v in obj.items():
                    _walk(v, f"{path}.{k}" if path else k)

    _walk(sig_tree, "")
    return {
        "total_tests": total,
        "pass95_total": pass95_pos + pass95_neg,
        "pass95_champ_better": pass95_pos,
        "pass95_base_better": pass95_neg,
        "pass90_total": pass90_pos + pass90_neg,
        "pass90_champ_better": pass90_pos,
        "pass90_base_better": pass90_neg,
        "n_flips_95_to_90": len(flips_to_90),
        "flips_95_to_90": flips_to_90,
    }


def _assert_close_against_frozen_95(
    recomputed: dict[str, Any],
    frozen: dict[str, Any],
    prefix: str,
    tol: float = 1e-12,
) -> int:
    """递归校验重算的 95% 指标与既有冻结 `significance_95` 严格一致（误差 < 1e-12）。"""
    checked = 0
    for k, fval in frozen.items():
        if k not in recomputed:
            raise AssertionError(f"缺少对照键: {prefix}.{k}")
        rval = recomputed[k]
        if isinstance(fval, dict):
            if "p_wilcoxon_holm" in fval:
                for field in ("n_pairs", "wins", "ties", "significant_95_holm", "ci95_excludes_zero"):
                    if rval[field] != fval[field]:
                        raise AssertionError(
                            f"离散字段不一致 {prefix}.{k}.{field}: recomputed={rval[field]} vs frozen={fval[field]}"
                        )
                for field in ("mean_gain", "ci95_lo", "ci95_hi", "p_wilcoxon", "p_wilcoxon_holm", "p_ttest", "p_ttest_holm"):
                    diff = abs(float(rval[field]) - float(fval[field]))
                    if diff > tol:
                        raise AssertionError(
                            f"数值不一致 {prefix}.{k}.{field}: diff={diff:.3e} > tol={tol:.1e} "
                            f"(recomputed={rval[field]}, frozen={fval[field]})"
                        )
                checked += 1
            else:
                checked += _assert_close_against_frozen_95(rval, fval, f"{prefix}.{k}", tol=tol)
    return checked


# ---------------------------------------------------------------------------
# 三、主流程
# ---------------------------------------------------------------------------
def main() -> None:
    print("[1/5] 加载既有冻结汇总与全量真机/虚拟原始评测 JSON（纯只读）...")
    frozen_sota_summary = _load_json(RESULTS_ROOT / "summaries" / "v10_sota_comparison_summary.json")
    sota_tags: list[str] = list(frozen_sota_summary["sota_tags"])
    all_sota_compare_tags = [CHAMPION_TAG] + sota_tags

    sota_eval_dir = RESULTS_ROOT / "sota_benchmarks" / "eval"
    sota_real = {t: _load_json(sota_eval_dir / f"{t}_real.json") for t in all_sota_compare_tags}
    sota_sim = {
        "Test-ID": {t: _load_json(sota_eval_dir / f"{t}_Test-ID.json") for t in all_sota_compare_tags},
        "Test-OOD": {t: _load_json(sota_eval_dir / f"{t}_Test-OOD.json") for t in all_sota_compare_tags},
    }

    formal_real_dir = RESULTS_ROOT / "formal_test" / "real"
    formal_real = {t: _load_json(formal_real_dir / f"{t}_real.json") for t in FORMAL_REAL_TAGS}

    forensic_dir = RESULTS_ROOT / "summaries" / "forensic_r_study"
    plan1_raw = _load_json(forensic_dir / "plan1_natural_real_r.json")
    plan2_raw = _load_json(forensic_dir / "plan2_multiband_probe_r.json")
    plan3_raw = _load_json(forensic_dir / "plan3_soft_rsr_sweep.json")

    # 前置对齐核验：formal_test 中的 ec_v4_het_s2_real.json 与 sota_benchmarks 中的 champion_ec_v4_het_real.json
    print("[2/5] 执行冠军检查点跨目录数值对齐断言...")
    c_sota = sota_real[CHAMPION_TAG]
    c_form = formal_real["ec_v4_het_s2"]
    max_align_diff = 0.0
    for sn in sorted(SEQUENCE_TO_PHYSICAL_ROBOT_V10.keys()):
        for bk in map(str, ALL_BUDGETS):
            v1 = float(c_sota["exp1_total_and_budgets"]["per_sequence"][sn]["by_budget"][bk]["pos_rmse_mm"])
            v2 = float(c_form["exp1_total_and_budgets"]["per_sequence"][sn]["by_budget"][bk]["pos_rmse_mm"])
            max_align_diff = max(max_align_diff, abs(v1 - v2))
        g1 = float(c_sota["exp2_single_source_diff"]["delta_G_by_sequence"][sn]["delta_G_pos_rmse_mm"])
        g2 = float(c_form["exp2_single_source_diff"]["delta_G_by_sequence"][sn]["delta_G_pos_rmse_mm"])
        r1 = float(c_sota["exp2_single_source_diff"]["delta_R_by_sequence"][sn]["delta_R_pos_rmse_mm"])
        r2 = float(c_form["exp2_single_source_diff"]["delta_R_by_sequence"][sn]["delta_R_pos_rmse_mm"])
        max_align_diff = max(max_align_diff, abs(g1 - g2), abs(r1 - r2))
    print(f"  -> ec_v4_het_s2 (formal_test) vs champion_ec_v4_het (sota_benchmarks) 最大绝对误差: {max_align_diff:.3e} mm")
    if max_align_diff > 1e-6:
        raise RuntimeError(f"跨目录冠军数值不一致: max_diff={max_align_diff:.3e} > 1e-6")

    # -----------------------------------------------------------------------
    # Part A：全项目剔除 Ext_UR10_TMAC（8 机 / 11 序列 / 55 折）vs 原始（9 机 / 12 序列 / 60 折）
    # -----------------------------------------------------------------------
    print("[3/5] 执行 Part A：全项目剔除 Ext_UR10_TMAC 前后重算（sota / formal / forensic）...")
    part_a_sota: dict[str, Any] = {"full_9rob_12seq": {}, "no_ur10_8rob_11seq": {}}
    for t in all_sota_compare_tags:
        part_a_sota["full_9rob_12seq"][t] = {
            "exp1": _summarize_real_exp1_for_model(sota_real[t], exclude_seqs=()),
            "exp2": _summarize_real_exp2_for_model(sota_real[t], exclude_seqs=()),
        }
        part_a_sota["no_ur10_8rob_11seq"][t] = {
            "exp1": _summarize_real_exp1_for_model(sota_real[t], exclude_seqs=(EXCLUDED_SEQ,)),
            "exp2": _summarize_real_exp2_for_model(sota_real[t], exclude_seqs=(EXCLUDED_SEQ,)),
        }

    part_a_formal: dict[str, Any] = {"full_9rob_12seq": {}, "no_ur10_8rob_11seq": {}, "paired_3seed_summary": {}}
    for t in FORMAL_REAL_TAGS:
        part_a_formal["full_9rob_12seq"][t] = {
            "exp1": _summarize_real_exp1_for_model(formal_real[t], exclude_seqs=()),
            "exp2": _summarize_real_exp2_for_model(formal_real[t], exclude_seqs=()),
        }
        part_a_formal["no_ur10_8rob_11seq"][t] = {
            "exp1": _summarize_real_exp1_for_model(formal_real[t], exclude_seqs=(EXCLUDED_SEQ,)),
            "exp2": _summarize_real_exp2_for_model(formal_real[t], exclude_seqs=(EXCLUDED_SEQ,)),
        }

    # formal_test 中 v4-Het vs v4-Homo 3 种子均值 ± 标准差（9 机 vs 8 机）
    for scope_key, excl in (("full_9rob_12seq", ()), ("no_ur10_8rob_11seq", (EXCLUDED_SEQ,))):
        s_dict: dict[str, Any] = {}
        metrics_specs: list[tuple[str, Callable[[dict[str, Any]], float], bool]] = [
            ("exp1_b512_macro_robot_pos_mm", lambda x: x["exp1"]["by_budget"]["512"]["macro_robot_pos_rmse_mm"], True),
            ("exp1_b128_macro_robot_pos_mm", lambda x: x["exp1"]["by_budget"]["128"]["macro_robot_pos_rmse_mm"], True),
            ("exp1_b32_macro_robot_pos_mm", lambda x: x["exp1"]["by_budget"]["32"]["macro_robot_pos_rmse_mm"], True),
            ("exp2_delta_G_macro_robot_mm", lambda x: x["exp2"]["delta_G_pos_macro_robot_mm"], True),
            ("exp2_delta_E_nat_mm", lambda x: x["exp2"]["delta_E_natural_mm_unchanged"], True),
            ("exp2_delta_E_6d_pos_mm", lambda x: x["exp2"]["delta_E_6d_pos_mm_unchanged"], True),
            ("exp2_delta_E_6d_rot_deg", lambda x: x["exp2"]["delta_E_6d_rot_deg_unchanged"], True),
            ("exp2_delta_R_macro_robot_mm", lambda x: x["exp2"]["delta_R_pos_macro_robot_mm"], True),
        ]
        for mk, getter, lower_better in metrics_specs:
            h_vals = [getter(part_a_formal[scope_key][t]) for t in HET_3SEED_TAGS]
            o_vals = [getter(part_a_formal[scope_key][t]) for t in HOMO_3SEED_TAGS]
            diffs = [float(a - b) for a, b in zip(h_vals, o_vals, strict=True)]
            het_wins = sum(1 for a, b in zip(h_vals, o_vals, strict=True) if (a < b if lower_better else a > b))
            s_dict[mk] = {
                "het_seeds": h_vals,
                "homo_seeds": o_vals,
                "het_mean": float(np.mean(h_vals)),
                "het_std": float(np.std(h_vals, ddof=1)),
                "homo_mean": float(np.mean(o_vals)),
                "homo_std": float(np.std(o_vals, ddof=1)),
                "delta_het_minus_homo": float(np.mean(diffs)),
                "het_win_seeds": int(het_wins),
            }
        part_a_formal["paired_3seed_summary"][scope_key] = s_dict

    # forensic_r_study: Plan 1 / Plan 2 / Plan 3 重算
    plan1_recomp: dict[str, Any] = {"full_9rob_12seq": {}, "no_ur10_8rob_11seq": {}}
    for t in FORENSIC_7_TAGS:
        ps = plan1_raw["models"][t]["per_sequence"]
        for scope_key, excl in (("full_9rob_12seq", ()), ("no_ur10_8rob_11seq", (EXCLUDED_SEQ,))):
            kept = [s for s in sorted(ps.keys()) if s not in excl]
            kept_3d = [s for s in kept if ps[s]["mode"] == "3D"]
            out_m: dict[str, Any] = {"mean_sequence": {}, "macro_robot": {}, "mean_3d_by_sequence": {}, "macro_3d_by_robot": {}}
            for mk in PLAN1_METRIC_KEYS:
                agg = _macro_by_robot({s: float(ps[s][mk]) for s in kept})
                agg3 = _macro_by_robot({s: float(ps[s][mk]) for s in kept_3d})
                out_m["mean_sequence"][mk] = agg["mean_by_sequence"]
                out_m["macro_robot"][mk] = agg["macro_by_robot"]
                out_m["mean_3d_by_sequence"][mk] = agg3["mean_by_sequence"]
                out_m["macro_3d_by_robot"][mk] = agg3["macro_by_robot"]
            plan1_recomp[scope_key][t] = out_m

    plan2_recomp: dict[str, Any] = {"full_9rob_12seq": {}, "no_ur10_8rob_11seq": {}}
    for t in FORENSIC_7_TAGS:
        plan2_recomp["full_9rob_12seq"][t] = {}
        plan2_recomp["no_ur10_8rob_11seq"][t] = {}
        for band in PLAN2_BANDS:
            ps = plan2_raw["models"][t][band]["per_sequence"]
            for scope_key, excl in (("full_9rob_12seq", ()), ("no_ur10_8rob_11seq", (EXCLUDED_SEQ,))):
                kept = [s for s in sorted(ps.keys()) if s not in excl]
                out_b: dict[str, Any] = {"mean_sequence": {}, "macro_robot": {}}
                for mk in PLAN2_METRIC_KEYS:
                    agg = _macro_by_robot({s: float(ps[s][mk]) for s in kept})
                    out_b["mean_sequence"][mk] = agg["mean_by_sequence"]
                    out_b["macro_robot"][mk] = agg["macro_by_robot"]
                plan2_recomp[scope_key][t][band] = out_b

    plan3_recomp: dict[str, Any] = {"full_9rob_12seq": {}, "no_ur10_8rob_11seq": {}}
    gamma_keys = list(next(iter(plan3_raw["real_by_seq"].values()))["by_gamma"].keys())
    for scope_key, excl in (("full_9rob_12seq", ()), ("no_ur10_8rob_11seq", (EXCLUDED_SEQ,))):
        kept = [s for s in sorted(plan3_raw["real_by_seq"].keys()) if s not in excl]
        for gk in gamma_keys:
            out_g: dict[str, Any] = {"mean_sequence": {}, "macro_robot": {}}
            for mk in PLAN3_METRIC_KEYS:
                agg = _macro_by_robot({s: float(plan3_raw["real_by_seq"][s]["by_gamma"][gk][mk]) for s in kept})
                out_g["mean_sequence"][mk] = agg["mean_by_sequence"]
                out_g["macro_robot"][mk] = agg["macro_by_robot"]
            plan3_recomp[scope_key][gk] = out_g

    # -----------------------------------------------------------------------
    # Part B：全实验 95% + 90% 双置信度配对显著性检验
    # -----------------------------------------------------------------------
    print("[4/5] 执行 Part B：全实验 95% + 90% 双置信度显著性检验与 3 种子 N=27/24 对照...")
    n_boot = int(frozen_sota_summary["significance_95"]["n_boot"])

    # B1. 虚拟集（Test-ID & Test-OOD）——完全复刻 run_sota_benchmark_v10.py 的 6 组视图/预算规格与种子
    sig_sim_dual: dict[str, Any] = {"Test-ID": {}, "Test-OOD": {}}
    sim_test_specs = [
        ("full", 512, ["pos_rmse_mm", "rot_rmse_deg", "G_pos_rmse_mm", "E_pos_rmse_mm", "R_pos_rmse_mm", "marg6d_nll", "cov95_abs_err"]),
        ("missing_obs_q", 512, ["pos_rmse_mm", "rot_rmse_deg", "G_pos_rmse_mm", "E_pos_rmse_mm", "R_pos_rmse_mm", "marg6d_nll", "cov95_abs_err"]),
        ("missing_obs_q_rot", 512, ["pos_rmse_mm", "G_pos_rmse_mm", "E_pos_rmse_mm", "R_pos_rmse_mm", "marg3d_nll", "cov3d_abs_err"]),
        ("full", 8, ["pos_rmse_mm"]),
        ("full", 32, ["pos_rmse_mm"]),
        ("full", 128, ["pos_rmse_mm"]),
    ]
    for split in ("Test-ID", "Test-OOD"):
        for vw, b_val, m_keys in sim_test_specs:
            key_lbl = f"{vw}_b{b_val}"
            c_dirs, c_inst, c_models, c_mod = _extract_sim_paired_vectors(sota_sim[split][CHAMPION_TAG], vw, b_val)
            b_inst_map: dict[str, dict[str, np.ndarray]] = {}
            b_mod_map: dict[str, dict[str, np.ndarray]] = {}
            for st in sota_tags:
                s_dirs, s_inst, s_models, s_mod = _extract_sim_paired_vectors(sota_sim[split][st], vw, b_val)
                assert s_dirs == c_dirs and s_models == c_models
                b_inst_map[st] = s_inst
                b_mod_map[st] = s_mod
            sig_sim_dual[split][key_lbl] = {"per_installation": {}, "per_model": {}}
            for mk in m_keys:
                sig_sim_dual[split][key_lbl]["per_installation"][mk] = summarize_pairwise_dual(
                    c_inst[mk], {st: b_inst_map[st][mk] for st in sota_tags},
                    lower_is_better=True, n_boot=n_boot, seed=42,
                )
                sig_sim_dual[split][key_lbl]["per_model"][mk] = summarize_pairwise_dual(
                    c_mod[mk], {st: b_mod_map[st][mk] for st in sota_tags},
                    lower_is_better=True, n_boot=n_boot, seed=142,
                )

    n_sim_checked = _assert_close_against_frozen_95(
        sig_sim_dual, frozen_sota_summary["significance_95"]["sim"], "sim", tol=1e-12
    )
    print(f"  -> [断言通过] 虚拟集全部 {n_sim_checked} 项 95% 显著性指标与冻结清单误差严格 < 1e-12")

    # B2. 真机集（SOTA 对比：含 TMAC 9 机/12 序列/60 折 与 剔除 TMAC 8 机/11 序列/55 折）
    def _compute_real_sota_sig(exclude_seqs: tuple[str, ...]) -> dict[str, Any]:
        all_seqs = sorted(sota_real[CHAMPION_TAG]["exp1_total_and_budgets"]["per_sequence"].keys())
        seq_names = [s for s in all_seqs if s not in exclude_seqs]
        seq_6d = [s for s in seq_names if sota_real[CHAMPION_TAG]["exp1_total_and_budgets"]["per_sequence"][s]["mode"] == "6D"]
        seq_3d = [s for s in seq_names if sota_real[CHAMPION_TAG]["exp1_total_and_budgets"]["per_sequence"][s]["mode"] == "3D"]
        robot_ids = sorted({SEQUENCE_TO_PHYSICAL_ROBOT_V10[s] for s in seq_names})

        def _exp1_vecs(tag: str, b_key: str, metric: str, subset: list[str]):
            exp1 = sota_real[tag]["exp1_total_and_budgets"]
            fold_vals = [float(f[metric]) for sn in subset for f in exp1["fold_details"][sn][b_key]]
            seq_vals = [float(exp1["per_sequence"][sn]["by_budget"][b_key][metric]) for sn in subset]
            by_r: dict[str, list[float]] = defaultdict(list)
            for sn, sv in zip(subset, seq_vals, strict=True):
                by_r[SEQUENCE_TO_PHYSICAL_ROBOT_V10[sn]].append(sv)
            rob_vals = [float(np.mean(by_r[r])) for r in sorted(by_r.keys())]
            return np.asarray(fold_vals), np.asarray(seq_vals), np.asarray(rob_vals)

        res: dict[str, Any] = {"exp1": {}, "exp2": {}}
        # 实验一：全部 7 档预算
        for b in ALL_BUDGETS:
            bk = str(b)
            cf, cs, cr = _exp1_vecs(CHAMPION_TAG, bk, "pos_rmse_mm", seq_names)
            bf_m, bs_m, br_m = {}, {}, {}
            for st in sota_tags:
                bf_m[st], bs_m[st], br_m[st] = _exp1_vecs(st, bk, "pos_rmse_mm", seq_names)
            res["exp1"][f"all_pos_b{bk}"] = {
                f"per_fold_n{len(cf)}": summarize_pairwise_dual(cf, bf_m, lower_is_better=True, n_boot=n_boot, seed=242),
                f"per_sequence_n{len(cs)}": summarize_pairwise_dual(cs, bs_m, lower_is_better=True, n_boot=n_boot, seed=252),
                f"per_robot_n{len(cr)}": summarize_pairwise_dual(cr, br_m, lower_is_better=True, n_boot=n_boot, seed=262),
            }

        # 6D 专项（b=512，N=15 折）
        for metric_6d in ("pos_rmse_mm", "rot_rmse_deg", "marg6d_nll"):
            cf, _, _ = _exp1_vecs(CHAMPION_TAG, "512", metric_6d, seq_6d)
            bf_m = {st: _exp1_vecs(st, "512", metric_6d, seq_6d)[0] for st in sota_tags}
            res["exp1"][f"6d_{metric_6d}_b512_per_fold_n{len(cf)}"] = summarize_pairwise_dual(
                cf, bf_m, lower_is_better=True, n_boot=n_boot, seed=300
            )

        # 3D 专项（b=512）
        for metric_3d in ("pos_rmse_mm", "marg3d_nll"):
            cf, cs, cr = _exp1_vecs(CHAMPION_TAG, "512", metric_3d, seq_3d)
            bf_m, bs_m, br_m = {}, {}, {}
            for st in sota_tags:
                bf_m[st], bs_m[st], br_m[st] = _exp1_vecs(st, "512", metric_3d, seq_3d)
            res["exp1"][f"3d_{metric_3d}_b512"] = {
                f"per_fold_n{len(cf)}": summarize_pairwise_dual(cf, bf_m, lower_is_better=True, n_boot=n_boot, seed=320),
                f"per_sequence_n{len(cs)}": summarize_pairwise_dual(cs, bs_m, lower_is_better=True, n_boot=n_boot, seed=330),
                f"per_robot_n{len(cr)}": summarize_pairwise_dual(cr, br_m, lower_is_better=True, n_boot=n_boot, seed=340),
            }

        # 实验二（delta_G, delta_R, 方案 1 天然 R）
        def _exp2_vecs(tag: str, section: str, key: str, nested_parent: str | None = None):
            e2 = sota_real[tag]["exp2_single_source_diff"]
            src = e2[nested_parent][section] if nested_parent else e2[section]
            s_vals = np.asarray([float(src[sn][key]) for sn in seq_names], dtype=np.float64)
            by_r: dict[str, list[float]] = defaultdict(list)
            for sn, val in zip(seq_names, s_vals, strict=True):
                by_r[SEQUENCE_TO_PHYSICAL_ROBOT_V10[sn]].append(float(val))
            r_vals = np.asarray([float(np.mean(by_r[r])) for r in robot_ids], dtype=np.float64)
            return s_vals, r_vals

        exp2_tests = [
            ("delta_G_pos_rmse_mm", "delta_G_by_sequence", None, True),
            ("delta_R_pos_rmse_mm", "delta_R_by_sequence", None, True),
            ("rmse_model_ger_full_mm", "per_sequence", "natural_R_verification", True),
            ("r_net_gain_over_ref_ge_mm", "per_sequence", "natural_R_verification", False),
            ("obj_orth_r2", "per_sequence", "natural_R_verification", False),
        ]
        for mk, sec, parent, lib in exp2_tests:
            cs, cr = _exp2_vecs(CHAMPION_TAG, sec, mk, parent)
            bs_m, br_m = {}, {}
            for st in sota_tags:
                bs_m[st], br_m[st] = _exp2_vecs(st, sec, mk, parent)
            res["exp2"][mk] = {
                f"per_sequence_n{len(cs)}": summarize_pairwise_dual(cs, bs_m, lower_is_better=lib, n_boot=n_boot, seed=400),
                f"per_robot_n{len(cr)}": summarize_pairwise_dual(cr, br_m, lower_is_better=lib, n_boot=n_boot, seed=410),
            }
        return res

    sig_real_9 = _compute_real_sota_sig(exclude_seqs=())
    sig_real_8 = _compute_real_sota_sig(exclude_seqs=(EXCLUDED_SEQ,))

    n_real_checked = _assert_close_against_frozen_95(
        sig_real_9, frozen_sota_summary["significance_95"]["real"], "real", tol=1e-12
    )
    print(f"  -> [断言通过] 真机集全部 {n_real_checked} 项既有 95% 显著性指标与冻结清单误差严格 < 1e-12")

    # B3. 3 种子盘点与 N=9×3=27 / N=8×3=24 显著性检验（95% & 90%）+ 内部 V10 五路线对比
    seed_inventory = {
        "3_seeds_available": {
            "ec_v4_het": list(HET_3SEED_TAGS),
            "ec_v4_homo": list(HOMO_3SEED_TAGS),
        },
        "1_seed_only_meta_models": {
            "sota_meta_baselines": ["phys_tnp_d", "anp_multihead", "phys_dkt", "phys_deeponet"],
            "other_internal_v10_routes": ["ec_v3_homo", "po_icnp_v3", "js_pno_v3", "pfg_vnp_v2", "se_pddeq_v2"],
        },
        "deterministic_or_online_no_metatrain_seed": ["poe_vjm_ls", "poe_vjm_kron_krig", "universal_reml_gp", "phys_res_mlp"],
        "statistical_note": (
            "直接将同一批 9 台（或 8 台）机械臂乘以 3 个随机种子池化为 N=27（或 N=24）时，"
            "同一机械臂在不同种子下的观测并非独立同分布样本，属于统计学上的伪重复（pseudoreplication），"
            "因此会系统性压缩标准误并压低 p 值；本脚本并列报告『每机 3 种子均值（N=9/8，独立单元）』"
            "与『机×种子池化（N=27/24，仅作探索性参考）』供主人直观对照。"
        ),
    }

    def _get_real_seq_vec(rd: dict[str, Any], metric_spec: str, seqs: list[str]) -> np.ndarray:
        if metric_spec.startswith("exp1_b"):
            bk = metric_spec.removeprefix("exp1_b")
            return np.asarray([float(rd["exp1_total_and_budgets"]["per_sequence"][s]["by_budget"][bk]["pos_rmse_mm"]) for s in seqs], dtype=np.float64)
        if metric_spec == "exp2_delta_G_pos":
            return np.asarray([float(rd["exp2_single_source_diff"]["delta_G_by_sequence"][s]["delta_G_pos_rmse_mm"]) for s in seqs], dtype=np.float64)
        if metric_spec == "exp2_delta_R_pos":
            return np.asarray([float(rd["exp2_single_source_diff"]["delta_R_by_sequence"][s]["delta_R_pos_rmse_mm"]) for s in seqs], dtype=np.float64)
        raise ValueError(f"未知指标标识: {metric_spec}")

    def _seq_vec_to_rob_vec(s_vals: np.ndarray, seqs: list[str]) -> np.ndarray:
        by_r: dict[str, list[float]] = defaultdict(list)
        for sn, val in zip(seqs, s_vals, strict=True):
            by_r[SEQUENCE_TO_PHYSICAL_ROBOT_V10[sn]].append(float(val))
        return np.asarray([float(np.mean(by_r[r])) for r in sorted(by_r.keys())], dtype=np.float64)

    three_seed_metrics = ("exp1_b512", "exp1_b128", "exp1_b32", "exp2_delta_G_pos", "exp2_delta_R_pos")

    # 3A: 真 3 种子配对对比：ec_v4_het (s1/s2/s3) vs ec_v4_homo (s1/s2/s3)
    sig_3seed_het_vs_homo: dict[str, Any] = {}
    for scope_key, excl in (("full_9rob_12seq", ()), ("no_ur10_8rob_11seq", (EXCLUDED_SEQ,))):
        seqs = [s for s in sorted(SEQUENCE_TO_PHYSICAL_ROBOT_V10.keys()) if s not in excl]
        n_rob = len({SEQUENCE_TO_PHYSICAL_ROBOT_V10[s] for s in seqs})
        block: dict[str, Any] = {}
        for ms in three_seed_metrics:
            het_s_mat = np.stack([_get_real_seq_vec(formal_real[t], ms, seqs) for t in HET_3SEED_TAGS], axis=0)   # (3, n_seq)
            homo_s_mat = np.stack([_get_real_seq_vec(formal_real[t], ms, seqs) for t in HOMO_3SEED_TAGS], axis=0) # (3, n_seq)
            het_r_mat = np.stack([_seq_vec_to_rob_vec(het_s_mat[i], seqs) for i in range(3)], axis=0)             # (3, n_rob)
            homo_r_mat = np.stack([_seq_vec_to_rob_vec(homo_s_mat[i], seqs) for i in range(3)], axis=0)           # (3, n_rob)

            het_s_avg = het_s_mat.mean(axis=0)
            homo_s_avg = homo_s_mat.mean(axis=0)
            het_r_avg = het_r_mat.mean(axis=0)
            homo_r_avg = homo_r_mat.mean(axis=0)

            block[ms] = {
                f"seed_avg_per_robot_n{n_rob}": paired_significance_dual(het_r_avg, homo_r_avg, lower_is_better=True, n_boot=n_boot, seed=500),
                f"seed_avg_per_sequence_n{len(seqs)}": paired_significance_dual(het_s_avg, homo_s_avg, lower_is_better=True, n_boot=n_boot, seed=510),
                f"pooled_robot_x_3seeds_n{n_rob * 3}_pseudorep": paired_significance_dual(het_r_mat.ravel(), homo_r_mat.ravel(), lower_is_better=True, n_boot=n_boot, seed=520),
                f"pooled_seq_x_3seeds_n{len(seqs) * 3}_pseudorep": paired_significance_dual(het_s_mat.ravel(), homo_s_mat.ravel(), lower_is_better=True, n_boot=n_boot, seed=530),
            }
        sig_3seed_het_vs_homo[scope_key] = block

    # 3B: 探索性 3 种子冠军 (ec_v4_het s1/s2/s3) vs S1–S8（单种子/确定性基线按种子重复配对）
    sig_3seed_champ_vs_sota: dict[str, Any] = {}
    for scope_key, excl in (("full_9rob_12seq", ()), ("no_ur10_8rob_11seq", (EXCLUDED_SEQ,))):
        seqs = [s for s in sorted(SEQUENCE_TO_PHYSICAL_ROBOT_V10.keys()) if s not in excl]
        n_rob = len({SEQUENCE_TO_PHYSICAL_ROBOT_V10[s] for s in seqs})
        block = {}
        for ms in three_seed_metrics:
            het_s_mat = np.stack([_get_real_seq_vec(formal_real[t], ms, seqs) for t in HET_3SEED_TAGS], axis=0)
            het_r_mat = np.stack([_seq_vec_to_rob_vec(het_s_mat[i], seqs) for i in range(3)], axis=0)
            het_r_avg = het_r_mat.mean(axis=0)
            het_r_s2 = het_r_mat[1]  # s2 对应冻结冠军

            base_r_avg: dict[str, np.ndarray] = {}
            base_r_rep3: dict[str, np.ndarray] = {}
            for st in sota_tags:
                bs = _get_real_seq_vec(sota_real[st], ms, seqs)
                br = _seq_vec_to_rob_vec(bs, seqs)
                base_r_avg[st] = br
                base_r_rep3[st] = np.tile(br, 3)

            block[ms] = {
                f"single_s2_per_robot_n{n_rob}": summarize_pairwise_dual(het_r_s2, base_r_avg, lower_is_better=True, n_boot=n_boot, seed=600),
                f"seed_avg_per_robot_n{n_rob}": summarize_pairwise_dual(het_r_avg, base_r_avg, lower_is_better=True, n_boot=n_boot, seed=610),
                f"pooled_robot_x_3seeds_n{n_rob * 3}_exploratory_pseudorep": summarize_pairwise_dual(het_r_mat.ravel(), base_r_rep3, lower_is_better=True, n_boot=n_boot, seed=620),
            }
        sig_3seed_champ_vs_sota[scope_key] = block

    # 3C: 内部 V10 五条路线对照（ec_v4_het_s2 vs 其余 6 个主模型）
    internal_others = [t for t in FORMAL_PRIMARY_7 if t != "ec_v4_het_s2"]
    sig_internal_5routes: dict[str, Any] = {}
    for scope_key, excl in (("full_9rob_12seq", ()), ("no_ur10_8rob_11seq", (EXCLUDED_SEQ,))):
        seqs = [s for s in sorted(SEQUENCE_TO_PHYSICAL_ROBOT_V10.keys()) if s not in excl]
        n_rob = len({SEQUENCE_TO_PHYSICAL_ROBOT_V10[s] for s in seqs})
        block = {}
        for ms in three_seed_metrics:
            cs = _get_real_seq_vec(formal_real["ec_v4_het_s2"], ms, seqs)
            cr = _seq_vec_to_rob_vec(cs, seqs)
            bs_m = {t: _get_real_seq_vec(formal_real[t], ms, seqs) for t in internal_others}
            br_m = {t: _seq_vec_to_rob_vec(bs_m[t], seqs) for t in internal_others}
            block[ms] = {
                f"per_sequence_n{len(seqs)}": summarize_pairwise_dual(cs, bs_m, lower_is_better=True, n_boot=n_boot, seed=700),
                f"per_robot_n{n_rob}": summarize_pairwise_dual(cr, br_m, lower_is_better=True, n_boot=n_boot, seed=710),
            }
        sig_internal_5routes[scope_key] = block

    # 汇总 95% vs 90% 通过率与切换清单
    pass_summary = {
        "sim_Test-ID_and_OOD": _count_pass_stats(sig_sim_dual),
        "real_sota_full_9rob_12seq": _count_pass_stats(sig_real_9),
        "real_sota_no_ur10_8rob_11seq": _count_pass_stats(sig_real_8),
        "real_3seed_champ_vs_sota_full_9rob": _count_pass_stats(sig_3seed_champ_vs_sota["full_9rob_12seq"]),
        "real_3seed_champ_vs_sota_no_ur10_8rob": _count_pass_stats(sig_3seed_champ_vs_sota["no_ur10_8rob_11seq"]),
    }

    output = {
        "metadata": {
            "description": "V10 剔除 Ext_UR10_TMAC（80 点）全项目统计量重算 + 95%/90% 双置信度显著性检验 + 3 种子 N=27/24 对照",
            "excluded_sequence": EXCLUDED_SEQ,
            "excluded_physical_robot": SEQUENCE_TO_PHYSICAL_ROBOT_V10[EXCLUDED_SEQ],
            "raw_data_deleted_or_moved": False,
            "frozen_v10_modified": False,
            "n_boot": n_boot,
            "alpha_95": 0.05,
            "alpha_90": 0.10,
            "correction": "Holm-Bonferroni (FWER)",
            "max_champion_crossdir_diff_mm": max_align_diff,
            "verified_frozen_95_sim_items": n_sim_checked,
            "verified_frozen_95_real_items": n_real_checked,
        },
        "part_a_recomputed_metrics": {
            "sota_benchmarks": part_a_sota,
            "formal_test": part_a_formal,
            "forensic_r_study": {
                "plan1_natural_real_r": plan1_recomp,
                "plan2_multiband_probe_r": plan2_recomp,
                "plan3_soft_rsr_sweep": plan3_recomp,
            },
        },
        "part_b_dual_significance_95_and_90": {
            "pass_summary": pass_summary,
            "sim": sig_sim_dual,
            "real_sota_full_9rob_12seq": sig_real_9,
            "real_sota_no_ur10_8rob_11seq": sig_real_8,
            "seed_inventory": seed_inventory,
            "real_3seed_het_vs_homo": sig_3seed_het_vs_homo,
            "real_3seed_champ_vs_sota": sig_3seed_champ_vs_sota,
            "real_internal_5routes": sig_internal_5routes,
        },
    }

    print("[5/5] 原子落盘输出 JSON...")
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE -> {OUT_JSON_PATH} ({OUT_JSON_PATH.stat().st_size / 1024:.1f} KB)")

    # 终端快速核对关键数值
    print("\n=== 95% vs 90% PASS SUMMARY ===")
    for k, v in pass_summary.items():
        print(
            f"  {k:40s} | total={v['total_tests']:3d} | "
            f"95%={v['pass95_total']:3d} (+{v['pass95_champ_better']}/-{v['pass95_base_better']}) | "
            f"90%={v['pass90_total']:3d} (+{v['pass90_champ_better']}/-{v['pass90_base_better']}) | "
            f"flips={v['n_flips_95_to_90']}"
        )


if __name__ == "__main__":
    main()
