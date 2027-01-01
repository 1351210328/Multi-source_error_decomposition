"""V12 90%/95%/99% 置信度配对统计显著性检验与全指标排名汇总套件（默认种子 721*10 = 7210）。

严格遵循主人汇报铁律：
1. 固定 `B = 10,000` 次配对 Bootstrap（默认种子 `721*10`）+ Holm–Bonferroni 全局 FWER 校正；
2. 明确给出 90% (`†`), 95% (`*`), 99% (`**`), 99.9% (`***`) 显著性标识；
3. 为每个指标自动生成全部模型之间的客观排名 `（1）`、`（2）`、`（3）`… 与相对主模型优劣方向标记，杜绝报喜不报忧。
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy import stats

DEFAULT_BOOTSTRAP_SEED_V12: int = 721 * 10  # 7210


def significance_stars_v12(p_val: float) -> str:
    """按 99.9% / 99% / 95% / 90% 四档输出标准显著性标注。"""
    if not math.isfinite(p_val):
        return "n/a"
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    if p_val < 0.10:
        return "†"
    return "ns"


def wilson_ci_95(wins: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = float(wins) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n))
    return max(0.0, center - half), min(1.0, center + half)


def paired_bootstrap_cis(
    diffs: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = DEFAULT_BOOTSTRAP_SEED_V12,
) -> dict[str, float]:
    """同时计算配对差值的 90% / 95% / 99% 百分位 Bootstrap 置信区间与双侧经验 p 值。"""
    d = np.asarray(diffs, dtype=np.float64).reshape(-1)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return {"mean": 0.0, "ci90_lo": 0.0, "ci90_hi": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "ci99_lo": 0.0, "ci99_hi": 0.0, "p_boot": 1.0}
    mean_val = float(np.mean(d))
    if n == 1 or float(np.ptp(d)) <= 1e-15:
        return {
            "mean": mean_val,
            "ci90_lo": mean_val, "ci90_hi": mean_val,
            "ci95_lo": mean_val, "ci95_hi": mean_val,
            "ci99_lo": mean_val, "ci99_hi": mean_val,
            "p_boot": 1.0 if abs(mean_val) <= 1e-15 else 0.0,
        }

    rng = np.random.default_rng(seed)
    chunk = 2000
    boot_means = np.empty((int(n_boot),), dtype=np.float64)
    pos = 0
    while pos < n_boot:
        k = min(chunk, n_boot - pos)
        idx = rng.integers(0, n, size=(k, n))
        boot_means[pos : pos + k] = np.mean(d[idx], axis=1)
        pos += k
    p_pos = float(np.mean(boot_means >= 0.0))
    p_neg = float(np.mean(boot_means <= 0.0))
    p_boot = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {
        "mean": mean_val,
        "ci90_lo": float(np.quantile(boot_means, 0.05)),
        "ci90_hi": float(np.quantile(boot_means, 0.95)),
        "ci95_lo": float(np.quantile(boot_means, 0.025)),
        "ci95_hi": float(np.quantile(boot_means, 0.975)),
        "ci99_lo": float(np.quantile(boot_means, 0.005)),
        "ci99_hi": float(np.quantile(boot_means, 0.995)),
        "p_boot": p_boot,
    }


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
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


def paired_significance_suite_v12(
    ref_vals: Sequence[float] | np.ndarray,
    base_vals: Sequence[float] | np.ndarray,
    *,
    lower_is_better: bool = True,
    target_value: float | None = None,
    n_boot: int = 10000,
    seed: int = DEFAULT_BOOTSTRAP_SEED_V12,
) -> dict[str, Any]:
    """执行参考主模型相对对比模型的 90%/95%/99% 配对显著性检验（支持 Cov95 目标偏差口径）。"""
    ref = np.asarray(ref_vals, dtype=np.float64).reshape(-1)
    base = np.asarray(base_vals, dtype=np.float64).reshape(-1)
    valid = np.isfinite(ref) & np.isfinite(base)
    ref, base = ref[valid], base[valid]
    n = len(ref)
    if n == 0:
        raise ValueError("有效有限配对样本数为 0")

    if target_value is not None:
        eff_ref = np.abs(ref - float(target_value))
        eff_base = np.abs(base - float(target_value))
        diffs = eff_base - eff_ref
    else:
        eff_ref, eff_base = ref, base
        diffs = (base - ref) if lower_is_better else (ref - base)

    bc = paired_bootstrap_cis(diffs, n_boot=n_boot, seed=seed)
    mean_gain = bc["mean"]
    ref_mean = float(np.mean(ref))
    base_mean = float(np.mean(base))
    diff_std = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    rel_gain_pct = float(100.0 * mean_gain / max(abs(float(np.mean(eff_base))), 1e-12))

    if n < 2 or diff_std <= 1e-15:
        p_ttest = 1.0 if abs(mean_gain) <= 1e-15 else 0.0
    else:
        t_res = stats.ttest_rel(eff_base, eff_ref) if (lower_is_better or target_value is not None) else stats.ttest_rel(eff_ref, eff_base)
        p_ttest = float(t_res.pvalue) if math.isfinite(float(t_res.pvalue)) else 1.0

    nz = diffs[np.abs(diffs) > 1e-15]
    if len(nz) == 0:
        p_wilcoxon = 1.0
    elif len(nz) < 6:
        p_wilcoxon = float(stats.binomtest(int(np.sum(nz > 0.0)), len(nz), p=0.5, alternative="two-sided").pvalue)
    else:
        w_res = stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
        p_wilcoxon = float(w_res.pvalue) if math.isfinite(float(w_res.pvalue)) else 1.0

    wins = int(np.sum(diffs > 1e-15))
    direction = "main_better" if mean_gain > 1e-15 else ("other_better" if mean_gain < -1e-15 else "tie")
    return {
        "n_pairs": int(n),
        "ref_mean": ref_mean,
        "base_mean": base_mean,
        "mean_gain": mean_gain,
        "rel_gain_pct": rel_gain_pct,
        "ci90": [bc["ci90_lo"], bc["ci90_hi"]],
        "ci95": [bc["ci95_lo"], bc["ci95_hi"]],
        "ci99": [bc["ci99_lo"], bc["ci99_hi"]],
        "p_boot": bc["p_boot"],
        "p_ttest": p_ttest,
        "p_wilcoxon": p_wilcoxon,
        "wins": wins,
        "win_rate": float(wins / float(n)),
        "direction": direction,
        "stars_raw": significance_stars_v12(p_wilcoxon),
    }


def summarize_pairwise_vs_champion_v12(
    champ_vals: Sequence[float] | np.ndarray,
    other_vals_by_name: dict[str, Sequence[float] | np.ndarray],
    *,
    lower_is_better: bool = True,
    target_value: float | None = None,
    n_boot: int = 10000,
    seed: int = DEFAULT_BOOTSTRAP_SEED_V12,
) -> dict[str, dict[str, Any]]:
    names = list(other_vals_by_name.keys())
    raw_results: dict[str, dict[str, Any]] = {}
    for idx, name in enumerate(names):
        raw_results[name] = paired_significance_suite_v12(
            champ_vals,
            other_vals_by_name[name],
            lower_is_better=lower_is_better,
            target_value=target_value,
            n_boot=n_boot,
            seed=seed + 17 * idx,
        )
    p_w_adj = holm_bonferroni_adjust([raw_results[n]["p_wilcoxon"] for n in names])
    p_b_adj = holm_bonferroni_adjust([raw_results[n]["p_boot"] for n in names])
    for name, pw, pb in zip(names, p_w_adj, p_b_adj, strict=True):
        r = raw_results[name]
        r["p_wilcoxon_holm"] = pw
        r["p_boot_holm"] = pb
        r["sig_90_holm"] = bool(pw < 0.10)
        r["sig_95_holm"] = bool(pw < 0.05)
        r["sig_99_holm"] = bool(pw < 0.01)
        r["stars_holm"] = significance_stars_v12(pw)
    return raw_results


def rank_models_for_metric(
    values_by_model: dict[str, float],
    *,
    lower_is_better: bool = True,
    target_value: float | None = None,
) -> dict[str, int]:
    """为指定指标输出全部模型的精确排名（1 为最优，同值并列同排名）。"""
    def _key(v: float) -> float:
        if not math.isfinite(v):
            return float("inf")
        if target_value is not None:
            return abs(v - float(target_value))
        return v if lower_is_better else -v

    items = sorted(((k, _key(float(v))) for k, v in values_by_model.items()), key=lambda x: x[1])
    ranks: dict[str, int] = {}
    prev_val = None
    prev_rank = 0
    for idx, (name, score) in enumerate(items, 1):
        if prev_val is not None and abs(score - prev_val) <= 1e-12:
            ranks[name] = prev_rank
        else:
            ranks[name] = idx
            prev_rank = idx
            prev_val = score
    return ranks


__all__ = [
    "DEFAULT_BOOTSTRAP_SEED_V12",
    "holm_bonferroni_adjust",
    "paired_bootstrap_cis",
    "paired_significance_suite_v12",
    "rank_models_for_metric",
    "significance_stars_v12",
    "summarize_pairwise_vs_champion_v12",
    "wilson_ci_95",
]
