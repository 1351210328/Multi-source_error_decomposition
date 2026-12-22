"""V10 95% 置信度配对统计显著性检验套件（面向顶刊跨路线与 SOTA 对比）。

提供严格、可复现的四合一配对统计推断工具：
1. 配对百分位 Bootstrap 95% 置信区间（默认 B = 10,000 次重抽样，固定种子）；
2. 双侧配对 Student's t 检验（参数检验）与 Wilcoxon 符号秩检验（非参数稳健检验）；
3. Holm–Bonferroni 多重比较族错误率（FWER）步降校正（控制全局 α = 0.05）；
4. 标准化配对效应量 Cohen's d_z 与逐样本胜率（附精确 Wilson 95% 置信区间）。

统一符号约定：
- `mean_gain > 0` 恒表示「参考冠军模型（ref）优于对比基线（base）」：
  - 当 `lower_is_better=True`（如 RMSE、NLL、绝对覆盖偏差 `|cov95 - 0.95|`）时，增益定义为 `d_i = base_i - ref_i`；
  - 当 `lower_is_better=False`（如客观正交非刚体解释方差 `OrthR2`）时，增益定义为 `d_i = ref_i - base_i`。
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy import stats


def _significance_stars(p_val: float) -> str:
    """将 p 值转化为学术论文标准星号等级标注。"""
    if not math.isfinite(p_val):
        return "n/a"
    if p_val < 1e-3:
        return "***"
    if p_val < 1e-2:
        return "**"
    if p_val < 5e-2:
        return "*"
    return "ns"


def wilson_ci_95(wins: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """计算二项胜率 `wins / n` 的精确 Wilson 95% 置信区间。"""
    if n <= 0:
        return 0.0, 0.0
    p = float(wins) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n))
    return max(0.0, center - half), min(1.0, center + half)


def paired_bootstrap_ci_95(
    diffs: np.ndarray,
    *,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """对一维配对差值向量 `diffs` 计算均值与百分位 `(1 - alpha)` Bootstrap 置信区间。"""
    d = np.asarray(diffs, dtype=np.float64).reshape(-1)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(d))
    if n == 1 or float(np.ptp(d)) <= 1e-15:
        return mean_val, mean_val, mean_val

    rng = np.random.default_rng(seed)
    # 分块向量化抽样，兼顾极速与低内存占用
    chunk = 2000
    boot_means = np.empty((int(n_boot),), dtype=np.float64)
    pos = 0
    while pos < n_boot:
        k = min(chunk, n_boot - pos)
        idx = rng.integers(0, n, size=(k, n))
        boot_means[pos : pos + k] = np.mean(d[idx], axis=1)
        pos += k
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return mean_val, lo, hi


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """对一组原始 p 值施加严格 Holm–Bonferroni 步降校正（控制多重比较 FWER ≤ α）。"""
    m = len(p_values)
    if m == 0:
        return []
    arr = np.asarray([1.0 if not math.isfinite(float(p)) else float(np.clip(p, 0.0, 1.0)) for p in p_values], dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    adj_sorted = np.empty((m,), dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        cand = float(arr[idx]) * float(m - rank)
        running_max = max(running_max, cand)
        adj_sorted[rank] = min(1.0, running_max)
    out = np.empty((m,), dtype=np.float64)
    out[order] = adj_sorted
    return [float(x) for x in out]


def paired_significance_suite(
    ref_vals: Sequence[float] | np.ndarray,
    base_vals: Sequence[float] | np.ndarray,
    *,
    lower_is_better: bool = True,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """执行参考冠军模型（`ref_vals`）相对基线（`base_vals`）的完整 95% 置信度配对统计显著性检验。"""
    ref = np.asarray(ref_vals, dtype=np.float64).reshape(-1)
    base = np.asarray(base_vals, dtype=np.float64).reshape(-1)
    if len(ref) != len(base):
        raise ValueError(f"配对检验样本长度不一致: len(ref)={len(ref)} vs len(base)={len(base)}")
    valid = np.isfinite(ref) & np.isfinite(base)
    ref = ref[valid]
    base = base[valid]
    n = len(ref)
    if n == 0:
        raise ValueError("有效有限配对样本数为 0，无法执行显著性检验")

    diffs = (base - ref) if lower_is_better else (ref - base)
    mean_gain, ci_lo, ci_hi = paired_bootstrap_ci_95(diffs, n_boot=n_boot, alpha=alpha, seed=seed)
    ref_mean = float(np.mean(ref))
    base_mean = float(np.mean(base))
    ref_std = float(np.std(ref, ddof=1)) if n > 1 else 0.0
    base_std = float(np.std(base, ddof=1)) if n > 1 else 0.0
    diff_std = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    cohens_dz = float(mean_gain / diff_std) if diff_std > 1e-15 else (0.0 if abs(mean_gain) <= 1e-15 else math.copysign(float("inf"), mean_gain))

    rel_denom = max(abs(base_mean), 1e-12)
    rel_gain_pct = float(100.0 * mean_gain / rel_denom)

    # 双侧配对 t 检验
    if n < 2 or diff_std <= 1e-15:
        p_ttest = 1.0 if abs(mean_gain) <= 1e-15 else 0.0
    else:
        t_res = stats.ttest_rel(base, ref) if lower_is_better else stats.ttest_rel(ref, base)
        p_ttest = float(t_res.pvalue) if math.isfinite(float(t_res.pvalue)) else 1.0

    # 双侧 Wilcoxon 符号秩非参数检验（对非零差值）
    nz = diffs[np.abs(diffs) > 1e-15]
    if len(nz) == 0:
        p_wilcoxon = 1.0
    elif len(nz) < 6:
        # 极小样本使用精确二项符号检验兜底（无近似偏差）
        n_pos = int(np.sum(nz > 0.0))
        p_wilcoxon = float(stats.binomtest(n_pos, len(nz), p=0.5, alternative="two-sided").pvalue)
    else:
        w_res = stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
        p_wilcoxon = float(w_res.pvalue) if math.isfinite(float(w_res.pvalue)) else 1.0

    wins = int(np.sum(diffs > 1e-15))
    ties = int(np.sum(np.abs(diffs) <= 1e-15))
    win_rate = float(wins / float(n))
    w_lo, w_hi = wilson_ci_95(wins, n)
    ci_excludes_zero = bool((ci_lo > 0.0) or (ci_hi < 0.0))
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
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "ci95_excludes_zero": ci_excludes_zero,
        "p_ttest": p_ttest,
        "p_wilcoxon": p_wilcoxon,
        "cohens_dz": cohens_dz if math.isfinite(cohens_dz) else (99.0 if cohens_dz > 0 else -99.0),
        "wins": wins,
        "ties": ties,
        "win_rate": win_rate,
        "win_rate_ci95_lo": w_lo,
        "win_rate_ci95_hi": w_hi,
        "direction": direction,
        "significant_95_raw": bool(ci_excludes_zero and (p_wilcoxon < alpha)),
        "stars_raw": _significance_stars(p_wilcoxon),
    }


def summarize_pairwise_vs_champion(
    champ_vals: Sequence[float] | np.ndarray,
    baseline_vals_by_name: dict[str, Sequence[float] | np.ndarray],
    *,
    lower_is_better: bool = True,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """一次性对所有对比基线执行 95% 置信度检验并施加全局 Holm–Bonferroni 多重比较校正。"""
    names = list(baseline_vals_by_name.keys())
    raw_results: dict[str, dict[str, Any]] = {}
    for idx, name in enumerate(names):
        raw_results[name] = paired_significance_suite(
            champ_vals,
            baseline_vals_by_name[name],
            lower_is_better=lower_is_better,
            n_boot=n_boot,
            alpha=alpha,
            seed=seed + 17 * idx,
        )
    p_t_adj = holm_bonferroni_adjust([raw_results[n]["p_ttest"] for n in names])
    p_w_adj = holm_bonferroni_adjust([raw_results[n]["p_wilcoxon"] for n in names])
    for name, pt, pw in zip(names, p_t_adj, p_w_adj, strict=True):
        r = raw_results[name]
        r["p_ttest_holm"] = pt
        r["p_wilcoxon_holm"] = pw
        r["significant_95_holm"] = bool(r["ci95_excludes_zero"] and (pw < alpha))
        r["stars_holm"] = _significance_stars(pw)
    return raw_results


__all__ = [
    "holm_bonferroni_adjust",
    "paired_bootstrap_ci_95",
    "paired_significance_suite",
    "summarize_pairwise_vs_champion",
    "wilson_ci_95",
]
