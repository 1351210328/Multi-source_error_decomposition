#!/usr/bin/env python3
"""V10 真机全量逐样本（Out-of-Fold）双置信度（95% & 90%）统计显著性分析脚本。

同时支持两套独立对照方案，并分别输出完整统计指标与显著性结论：
- 方案 A（`scheme_9rob_12seq`）：全部 9 台独立物理机器人 / 12 个序列（`16,085` 个真实测试位姿）
- 方案 B（`scheme_8rob_11seq`）：剔除 `Ext_UR10_TMAC`（80 点小样本）后的 8 台独立物理机器人 / 11 个序列（`16,005` 个真实测试位姿）

每个方案下并行输出三层逐样本检验（均同时报告 95% α=0.05 与 90% α=0.10，并做 Holm–Bonferroni 多重比较校正）：
1. 核心总体检验（`stratified_bootstrap`）：机器人分层配对 Bootstrap（在每个 `(sequence, fold)` 层内共享重采样权重，
   严格 1:1 对齐主表机器人宏平均口径，彻底消除 `KR300 + IPA_UR10` 占 71.5% 样本量霸权）；
2. 微平均裸拼对照（`micro_pooled`）：拼接全部真机样本（`N=16,085` / `16,005`；天然变载 `1,960` 对；6D `4,900` 点），
   对每个基线分别做逐点 Wilcoxon 符号秩检验、Paired Bootstrap ΔRMSE、逐点胜率与 Cohen's d_z；
3. 单机内部明细（`per_robot`）：在每台独立物理机器人内部执行逐样本 Bootstrap ΔRMSE 与逐点 Wilcoxon（供内部审查与胜出机台数统计）。

覆盖三组对比：
- `champ_vs_sota`：冠军 `champion_ec_v4_het` vs 8 个外部顶刊 SOTA（Holm 校正家族大小=8）
- `champ_vs_internal`：冠军 `champion_ec_v4_het` vs 6 个内部路线/对照（Holm 校正家族大小=6）
- `het_vs_homo_3seed`：3 种子 `v4-Het (s1,s2,s3)` vs 3 种子 `v4-Homo (s1,s2,s3)`（单对无多重校正）
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy import stats

CODE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.core.types import write_json_atomic  # noqa: E402
from src.eval.eval_real_v10 import REAL_BUDGETS_V10, SEQUENCE_TO_PHYSICAL_ROBOT_V10  # noqa: E402
from src.metrics.significance_v10 import holm_bonferroni_adjust  # noqa: E402

ALL_12_SEQS: tuple[str, ...] = (
    "Ext_IPA_UR10_6D_Series_C",
    "Ext_IPA_UR10_6D_Series_B",
    "Ext_IPA_UR10_6D_Series_D",
    "KR300_SW1",
    "KR300_SW2",
    "Ext_KUKA_Romano_3Load",
    "Ext_UR5_Tsinghua",
    "Ext_UR10_TMAC",
    "UR5",
    "R2700",
    "R3100",
    "R3330",
)
SEQS_6D: tuple[str, ...] = (
    "Ext_IPA_UR10_6D_Series_C",
    "Ext_IPA_UR10_6D_Series_B",
    "Ext_IPA_UR10_6D_Series_D",
)
SEQS_DE_NAT: tuple[str, ...] = ("KR300_SW1", "KR300_SW2", "Ext_KUKA_Romano_3Load")
EXCLUDED_SEQ = "Ext_UR10_TMAC"

CHAMPION_TAG = "champion_ec_v4_het"
SOTA_BASELINES: tuple[str, ...] = (
    "poe_vjm_ls",
    "poe_vjm_kron_krig",
    "universal_reml_gp",
    "phys_res_mlp",
    "phys_tnp_d",
    "anp_multihead",
    "phys_dkt",
    "phys_deeponet",
)
INTERNAL_BASELINES: tuple[str, ...] = (
    "ec_v4_homo_s3",
    "ec_v3_homo",
    "po_icnp_v3",
    "js_pno_v3",
    "pfg_vnp_v2",
    "se_pddeq_v2",
)
HET_3SEEDS: tuple[str, ...] = ("ec_v4_het_s1", "champion_ec_v4_het", "ec_v4_het_s3")
HOMO_3SEEDS: tuple[str, ...] = ("ec_v4_homo_s1", "ec_v4_homo_s2", "ec_v4_homo_s3")
ALL_19_TAGS: tuple[str, ...] = (
    CHAMPION_TAG,
    *SOTA_BASELINES,
    *INTERNAL_BASELINES,
    "ec_v4_het_s1",
    "ec_v4_het_s3",
    "ec_v4_homo_s1",
    "ec_v4_homo_s2",
)
TAG_TO_IDX: dict[str, int] = {t: i for i, t in enumerate(ALL_19_TAGS)}
M_MODELS = len(ALL_19_TAGS)


def _r(val: float | None, nd: int = 6) -> float | None:
    if val is None:
        return None
    v = float(val)
    if not math.isfinite(v):
        return None
    return round(v, nd)


def _stars_dual(p95_pass: bool, p90_pass: bool, p_val: float, direction: str) -> str:
    """生成双置信度角标：`***`/`**`/`*` 表示 95% 显著，`†` 表示仅过 90%，基线更优加 `↓`。"""
    if p95_pass:
        if p_val < 0.001:
            s = "***"
        elif p_val < 0.01:
            s = "**"
        else:
            s = "*"
    elif p90_pass:
        s = "†"
    else:
        return "ns"
    return s if direction == "champion_better" else (s + "↓")


def _summarize_boot_pair(
    obs_ref: float,
    obs_base: float,
    boot_ref: np.ndarray,
    boot_base: np.ndarray,
    *,
    lower_is_better: bool = True,
    target_val: float | None = None,
) -> dict[str, Any]:
    """根据配对 Bootstrap 样本计算单对指标（支持 `target_val=0.95` 用于覆盖率绝对偏差检验）。"""
    if target_val is not None:
        obs_g = abs(obs_base - target_val) - abs(obs_ref - target_val)
        bg = np.abs(boot_base - target_val) - np.abs(boot_ref - target_val)
        rel = None
    elif lower_is_better:
        obs_g = obs_base - obs_ref
        bg = boot_base - boot_ref
        rel = 100.0 * obs_g / max(abs(obs_base), 1e-12)
    else:
        obs_g = obs_ref - obs_base
        bg = boot_ref - boot_base
        rel = 100.0 * obs_g / max(abs(obs_base), 1e-12)

    b_n = len(bg)
    n_le = int(np.sum(bg <= 0.0))
    n_ge = int(np.sum(bg >= 0.0))
    p_boot = float(min(1.0, (2.0 * min(n_le, n_ge) + 1.0) / (b_n + 1.0)))
    ci95_lo, ci95_hi = [float(x) for x in np.quantile(bg, [0.025, 0.975])]
    ci90_lo, ci90_hi = [float(x) for x in np.quantile(bg, [0.05, 0.95])]
    direction = "champion_better" if obs_g > 0.0 else ("baseline_better" if obs_g < 0.0 else "tie")
    return {
        "obs_ref": _r(obs_ref, 6),
        "obs_base": _r(obs_base, 6),
        "gain": _r(obs_g, 6),
        "rel_gain_pct": _r(rel, 3),
        "ci95": [_r(ci95_lo, 6), _r(ci95_hi, 6)],
        "ci90": [_r(ci90_lo, 6), _r(ci90_hi, 6)],
        "p_boot": _r(p_boot, 6),
        "direction": direction,
        "_p_boot_raw": p_boot,
    }


def _apply_holm_and_stars(group_dict: dict[str, dict[str, Any]], p_key: str = "_p_boot_raw", prefix: str = "boot") -> None:
    """对一组对比基线就地执行 Holm–Bonferroni 校正并写入 95%/90% 判定与双置信度角标。"""
    keys = list(group_dict.keys())
    raw_ps = [float(group_dict[k][p_key]) for k in keys]
    adj_ps = holm_bonferroni_adjust(raw_ps) if len(keys) > 1 else raw_ps
    for k, ap in zip(keys, adj_ps):
        item = group_dict[k]
        p95 = bool(ap < 0.05)
        p90 = bool(ap < 0.10)
        item[f"p_{prefix}_holm"] = _r(ap, 6)
        item[f"sig95_{prefix}_holm"] = p95
        item[f"sig90_{prefix}_holm"] = p90
        item[f"stars_{prefix}"] = _stars_dual(p95, p90, float(ap), item["direction"])
        item.pop(p_key, None)


def _wilcoxon_paired_stats(err_ref: np.ndarray, err_base: np.ndarray, *, lower_is_better: bool = True) -> dict[str, Any]:
    """计算配对逐样本误差的 Wilcoxon 符号秩检验、逐点胜率、中位数增益与 Cohen's d_z。"""
    diff = (err_base - err_ref) if lower_is_better else (err_ref - err_base)
    n = int(len(diff))
    wins = int(np.sum(diff > 0.0))
    ties = int(np.sum(diff == 0.0))
    nz = diff[diff != 0.0]
    if len(nz) == 0:
        p_w = 1.0
    else:
        try:
            p_w = float(stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided").pvalue)
        except ValueError:
            p_w = 1.0
    sd = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    dz = float(np.mean(diff) / sd) if sd > 1e-12 else 0.0
    direction = "champion_better" if float(np.mean(diff)) > 0.0 else ("baseline_better" if float(np.mean(diff)) < 0.0 else "tie")
    return {
        "n_samples": n,
        "mean_err_diff": _r(float(np.mean(diff)), 6),
        "median_err_diff": _r(float(np.median(diff)), 6),
        "cohens_dz": _r(dz, 4),
        "pose_wins": wins,
        "pose_ties": ties,
        "pose_win_rate": _r(wins / max(n - ties, 1), 4),
        "direction": direction,
        "p_wilcoxon": _r(p_w, 6),
        "_p_wil_raw": p_w,
    }


def _gen_multinomial_weights(rng: np.random.Generator, n_pts: int, n_boot: int) -> np.ndarray:
    """生成 (n_boot, n_pts) float32/float64 多项分布重采样权重矩阵（行和恒等于 n_pts）。"""
    probs = np.full(n_pts, 1.0 / n_pts, dtype=np.float64)
    return rng.multinomial(n_pts, probs, size=n_boot).astype(np.float64) / float(n_pts)


def _group_seqs_by_robot(seqs: list[str]) -> dict[str, list[str]]:
    g: dict[str, list[str]] = defaultdict(list)
    for sn in seqs:
        g[SEQUENCE_TO_PHYSICAL_ROBOT_V10[sn]].append(sn)
    return {k: sorted(v) for k, v in sorted(g.items())}


def _load_all_npz(persample_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    """一次性将全部 19 个模型的 `.npz` 读入内存（总量仅数十 MB，换取极速向量化运算）。"""
    data: dict[str, dict[str, np.ndarray]] = {}
    for tag in ALL_19_TAGS:
        p = persample_dir / f"{tag}_persample.npz"
        if not p.exists():
            raise FileNotFoundError(f"缺少逐样本文件: {p}")
        with np.load(p, allow_pickle=False) as z:
            data[tag] = {k: z[k] for k in z.files}
    return data


def _build_fold_weights(
    data: dict[str, dict[str, np.ndarray]],
    seqs: list[str],
    n_boot: int,
    seed: int,
    *,
    fold_key_prefix: str = "exp1_fold_id__",
) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray]]:
    """为每个 `(sequence, fold)` 层生成完全共享的多项分布 Bootstrap 权重矩阵，保证所有对比严格配对。"""
    rng = np.random.default_rng(seed)
    ref = data[CHAMPION_TAG]
    out: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    for sn in seqs:
        fids = ref[f"{fold_key_prefix}{sn}"]
        for fi in sorted(np.unique(fids).tolist()):
            idx = np.where(fids == fi)[0]
            w = _gen_multinomial_weights(rng, len(idx), n_boot)
            out[(sn, int(fi))] = (idx, w)
    return out


def _compare_all_groups_from_boot(
    obs_vec: np.ndarray,
    boot_mat: np.ndarray,
    *,
    lower_is_better: bool = True,
    target_val: float | None = None,
) -> dict[str, Any]:
    """基于 `(M_MODELS,)` 观测值与 `(B, M_MODELS)` Bootstrap 矩阵一次输出三组对比结果。"""
    c_idx = TAG_TO_IDX[CHAMPION_TAG]

    sota_res: dict[str, dict[str, Any]] = {}
    for bt in SOTA_BASELINES:
        bi = TAG_TO_IDX[bt]
        sota_res[bt] = _summarize_boot_pair(
            float(obs_vec[c_idx]), float(obs_vec[bi]), boot_mat[:, c_idx], boot_mat[:, bi],
            lower_is_better=lower_is_better, target_val=target_val,
        )
    _apply_holm_and_stars(sota_res, "_p_boot_raw", "boot")

    int_res: dict[str, dict[str, Any]] = {}
    for bt in INTERNAL_BASELINES:
        bi = TAG_TO_IDX[bt]
        int_res[bt] = _summarize_boot_pair(
            float(obs_vec[c_idx]), float(obs_vec[bi]), boot_mat[:, c_idx], boot_mat[:, bi],
            lower_is_better=lower_is_better, target_val=target_val,
        )
    _apply_holm_and_stars(int_res, "_p_boot_raw", "boot")

    het_idxs = [TAG_TO_IDX[t] for t in HET_3SEEDS]
    homo_idxs = [TAG_TO_IDX[t] for t in HOMO_3SEEDS]
    het_obs = float(np.mean(obs_vec[het_idxs]))
    homo_obs = float(np.mean(obs_vec[homo_idxs]))
    het_boot = np.mean(boot_mat[:, het_idxs], axis=1)
    homo_boot = np.mean(boot_mat[:, homo_idxs], axis=1)
    pair3 = _summarize_boot_pair(
        het_obs, homo_obs, het_boot, homo_boot,
        lower_is_better=lower_is_better, target_val=target_val,
    )
    p_raw = float(pair3.pop("_p_boot_raw"))
    pair3["p_boot_holm"] = _r(p_raw, 6)
    pair3["sig95_boot_holm"] = bool(p_raw < 0.05)
    pair3["sig90_boot_holm"] = bool(p_raw < 0.10)
    pair3["stars_boot"] = _stars_dual(bool(p_raw < 0.05), bool(p_raw < 0.10), p_raw, pair3["direction"])

    return {
        "champ_vs_sota": sota_res,
        "champ_vs_internal": int_res,
        "het_vs_homo_3seed": pair3,
    }


def _compare_micro_pooled_wilcoxon(
    err_mat: np.ndarray,
    *,
    lower_is_better: bool = True,
) -> dict[str, Any]:
    """基于 `(N_total, M_MODELS)` 逐样本误差矩阵计算微平均 Wilcoxon + 胜率 + d_z。"""
    c_idx = TAG_TO_IDX[CHAMPION_TAG]

    sota_res: dict[str, dict[str, Any]] = {}
    for bt in SOTA_BASELINES:
        bi = TAG_TO_IDX[bt]
        sota_res[bt] = _wilcoxon_paired_stats(err_mat[:, c_idx], err_mat[:, bi], lower_is_better=lower_is_better)
    _apply_holm_and_stars(sota_res, "_p_wil_raw", "wil")

    int_res: dict[str, dict[str, Any]] = {}
    for bt in INTERNAL_BASELINES:
        bi = TAG_TO_IDX[bt]
        int_res[bt] = _wilcoxon_paired_stats(err_mat[:, c_idx], err_mat[:, bi], lower_is_better=lower_is_better)
    _apply_holm_and_stars(int_res, "_p_wil_raw", "wil")

    het_e = np.mean(err_mat[:, [TAG_TO_IDX[t] for t in HET_3SEEDS]], axis=1)
    homo_e = np.mean(err_mat[:, [TAG_TO_IDX[t] for t in HOMO_3SEEDS]], axis=1)
    pair3 = _wilcoxon_paired_stats(het_e, homo_e, lower_is_better=lower_is_better)
    p_raw = float(pair3.pop("_p_wil_raw"))
    pair3["p_wil_holm"] = _r(p_raw, 6)
    pair3["sig95_wil_holm"] = bool(p_raw < 0.05)
    pair3["sig90_wil_holm"] = bool(p_raw < 0.10)
    pair3["stars_wil"] = _stars_dual(bool(p_raw < 0.05), bool(p_raw < 0.10), p_raw, pair3["direction"])

    return {
        "champ_vs_sota": sota_res,
        "champ_vs_internal": int_res,
        "het_vs_homo_3seed": pair3,
    }


def _macro_from_seq_dict(seq_obs: dict[str, np.ndarray], seq_boot: dict[str, np.ndarray], rmap: dict[str, list[str]]):
    obs_list, boot_list = [], []
    for _, sns in rmap.items():
        obs_list.append(np.mean([seq_obs[sn] for sn in sns], axis=0))
        boot_list.append(np.mean([seq_boot[sn] for sn in sns], axis=0))
    return np.mean(obs_list, axis=0), np.mean(boot_list, axis=0)


def _mean_from_seq_dict(seq_obs: dict[str, np.ndarray], seq_boot: dict[str, np.ndarray], sns: list[str]):
    return np.mean([seq_obs[sn] for sn in sns], axis=0), np.mean([seq_boot[sn] for sn in sns], axis=0)


def _analyze_scheme(
    scheme_name: str,
    seqs: list[str],
    data: dict[str, dict[str, np.ndarray]],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """针对一个机器人集合方案（9 机或 8 机）执行完整三层逐样本双置信度显著性分析。"""
    t0 = time.perf_counter()
    rmap = _group_seqs_by_robot(seqs)
    seqs_3d = [sn for sn in seqs if sn not in SEQS_6D]
    rmap_3d = _group_seqs_by_robot(seqs_3d)
    n_total_poses = int(sum(len(data[CHAMPION_TAG][f"exp1_fold_id__{sn}"]) for sn in seqs))

    # 为实验一与实验二构建共享的多项分布重采样权重
    fw_exp1 = _build_fold_weights(data, seqs, n_boot, seed)
    fw_denat = _build_fold_weights(data, list(SEQS_DE_NAT), n_boot, seed + 17, fold_key_prefix="exp2_dE_nat_fold_id__")

    # 预构建微平均 Bootstrap 权重（单独固定种子，样本池直接按点均匀有放回抽样）
    rng_micro = np.random.default_rng(seed + 101)
    w_micro_all = _gen_multinomial_weights(rng_micro, n_total_poses, n_boot)
    rng_micro_6d = np.random.default_rng(seed + 103)
    n_6d_poses = int(sum(len(data[CHAMPION_TAG][f"exp1_fold_id__{sn}"]) for sn in SEQS_6D))
    w_micro_6d = _gen_multinomial_weights(rng_micro_6d, n_6d_poses, n_boot)
    rng_micro_denat = np.random.default_rng(seed + 107)
    n_denat_pairs = int(sum(len(data[CHAMPION_TAG][f"exp2_dE_nat_fold_id__{sn}"]) for sn in SEQS_DE_NAT))
    w_micro_denat = _gen_multinomial_weights(rng_micro_denat, n_denat_pairs, n_boot)

    # ---- 实验一：全 7 档预算 ----
    exp1_strat: dict[str, Any] = {}
    exp1_micro: dict[str, Any] = {}
    exp1_per_robot: dict[str, Any] = {}

    for b in REAL_BUDGETS_V10:
        bk = str(b)
        seq_obs_pos: dict[str, np.ndarray] = {}
        seq_boot_pos: dict[str, np.ndarray] = {}
        seq_obs_rot: dict[str, np.ndarray] = {}
        seq_boot_rot: dict[str, np.ndarray] = {}
        seq_obs_cov: dict[str, np.ndarray] = {}
        seq_boot_cov: dict[str, np.ndarray] = {}
        seq_obs_nll: dict[str, np.ndarray] = {}
        seq_boot_nll: dict[str, np.ndarray] = {}

        pooled_pos_parts = []
        pooled_rot_parts = []
        pooled_nll_6d_parts = []

        for sn in seqs:
            e_pos = np.column_stack([data[t][f"exp1_pos_err_mm__{sn}__b{b}"] for t in ALL_19_TAGS])
            e_cov = np.column_stack([data[t][f"exp1_in_cov95__{sn}__b{b}"].astype(np.float64) for t in ALL_19_TAGS])
            e_nll = np.column_stack([data[t][f"exp1_nll__{sn}__b{b}"] for t in ALL_19_TAGS])
            pooled_pos_parts.append(e_pos)
            e_sq = e_pos ** 2

            f_obs_p, f_boot_p = [], []
            f_obs_c, f_boot_c = [], []
            f_obs_n, f_boot_n = [], []
            f_obs_r, f_boot_r = [], []
            is_6d = sn in SEQS_6D
            if is_6d:
                e_rot = np.column_stack([data[t][f"exp1_rot_err_deg__{sn}__b{b}"] for t in ALL_19_TAGS])
                pooled_rot_parts.append(e_rot)
                pooled_nll_6d_parts.append(e_nll)
                e_rot_sq = e_rot ** 2
            else:
                e_rot_sq = None

            for fi in range(5):
                idx, w = fw_exp1[(sn, fi)]
                f_obs_p.append(np.sqrt(np.mean(e_sq[idx], axis=0)))
                f_boot_p.append(np.sqrt(w @ e_sq[idx]))
                f_obs_c.append(np.mean(e_cov[idx], axis=0))
                f_boot_c.append(w @ e_cov[idx])
                f_obs_n.append(np.mean(e_nll[idx], axis=0))
                f_boot_n.append(w @ e_nll[idx])
                if is_6d and e_rot_sq is not None:
                    f_obs_r.append(np.sqrt(np.mean(e_rot_sq[idx], axis=0)))
                    f_boot_r.append(np.sqrt(w @ e_rot_sq[idx]))

            seq_obs_pos[sn] = np.mean(f_obs_p, axis=0)
            seq_boot_pos[sn] = np.mean(f_boot_p, axis=0)
            seq_obs_cov[sn] = np.mean(f_obs_c, axis=0)
            seq_boot_cov[sn] = np.mean(f_boot_c, axis=0)
            seq_obs_nll[sn] = np.mean(f_obs_n, axis=0)
            seq_boot_nll[sn] = np.mean(f_boot_n, axis=0)
            if is_6d:
                seq_obs_rot[sn] = np.mean(f_obs_r, axis=0)
                seq_boot_rot[sn] = np.mean(f_boot_r, axis=0)

        # 1) 分层逐样本 Bootstrap
        mac_obs, mac_boot = _macro_from_seq_dict(seq_obs_pos, seq_boot_pos, rmap)
        seq_m_obs, seq_m_boot = _mean_from_seq_dict(seq_obs_pos, seq_boot_pos, seqs)
        d3_pos_o, d3_pos_b = _macro_from_seq_dict(seq_obs_pos, seq_boot_pos, rmap_3d)
        d3_cov_o, d3_cov_b = _macro_from_seq_dict(seq_obs_cov, seq_boot_cov, rmap_3d)
        d3_nll_o, d3_nll_b = _macro_from_seq_dict(seq_obs_nll, seq_boot_nll, rmap_3d)
        d6_pos_o, d6_pos_b = _mean_from_seq_dict(seq_obs_pos, seq_boot_pos, list(SEQS_6D))
        d6_rot_o, d6_rot_b = _mean_from_seq_dict(seq_obs_rot, seq_boot_rot, list(SEQS_6D))
        d6_cov_o, d6_cov_b = _mean_from_seq_dict(seq_obs_cov, seq_boot_cov, list(SEQS_6D))
        d6_nll_o, d6_nll_b = _mean_from_seq_dict(seq_obs_nll, seq_boot_nll, list(SEQS_6D))

        exp1_strat[bk] = {
            "macro_robot_pos_rmse_mm": _compare_all_groups_from_boot(mac_obs, mac_boot),
            "mean_seq_pos_rmse_mm": _compare_all_groups_from_boot(seq_m_obs, seq_m_boot),
            "macro_3d_pos_rmse_mm": _compare_all_groups_from_boot(d3_pos_o, d3_pos_b),
            "macro_3d_cov95_abs_err": _compare_all_groups_from_boot(d3_cov_o, d3_cov_b, target_val=0.95),
            "macro_3d_marg3d_nll": _compare_all_groups_from_boot(d3_nll_o, d3_nll_b),
            "mean_6d_pos_rmse_mm": _compare_all_groups_from_boot(d6_pos_o, d6_pos_b),
            "mean_6d_rot_rmse_deg": _compare_all_groups_from_boot(d6_rot_o, d6_rot_b),
            "mean_6d_cov95_abs_err": _compare_all_groups_from_boot(d6_cov_o, d6_cov_b, target_val=0.95),
            "mean_6d_marg6d_nll": _compare_all_groups_from_boot(d6_nll_o, d6_nll_b),
        }

        # 2) 微平均裸拼逐样本（Wilcoxon + Paired Bootstrap RMSE）
        all_pos = np.vstack(pooled_pos_parts)
        all_pos_sq = all_pos ** 2
        mp_obs = np.sqrt(np.mean(all_pos_sq, axis=0))
        mp_boot = np.sqrt(w_micro_all @ all_pos_sq)
        micro_entry: dict[str, Any] = {
            "n_poses": int(all_pos.shape[0]),
            "micro_pos_rmse_boot": _compare_all_groups_from_boot(mp_obs, mp_boot),
            "micro_pos_err_wilcoxon": _compare_micro_pooled_wilcoxon(all_pos),
        }
        if b == 512:
            all_rot = np.vstack(pooled_rot_parts)
            all_nll6 = np.vstack(pooled_nll_6d_parts)
            micro_entry["micro_6d_rot_rmse_boot"] = _compare_all_groups_from_boot(
                np.sqrt(np.mean(all_rot ** 2, axis=0)), np.sqrt(w_micro_6d @ (all_rot ** 2))
            )
            micro_entry["micro_6d_rot_err_wilcoxon"] = _compare_micro_pooled_wilcoxon(all_rot)
            micro_entry["micro_6d_nll_wilcoxon"] = _compare_micro_pooled_wilcoxon(all_nll6)
        exp1_micro[bk] = micro_entry

        # 3) 单机内部逐样本明细（保存关键预算 b=32, 128, 512 保持汇总 JSON 轻量可控）
        if b in (32, 128, 512):
            pr_dict: dict[str, Any] = {}
            win_summary_sota: dict[str, dict[str, int]] = {
                bt: {"sig95_champ": 0, "sig90_champ": 0, "sig95_base": 0, "sig90_base": 0, "ns_90": 0}
                for bt in SOTA_BASELINES
            }
            for rid, sns in rmap.items():
                r_obs = np.mean([seq_obs_pos[sn] for sn in sns], axis=0)
                r_boot = np.mean([seq_boot_pos[sn] for sn in sns], axis=0)
                r_pos_all = np.vstack([np.column_stack([data[t][f"exp1_pos_err_mm__{sn}__b{b}"] for t in ALL_19_TAGS]) for sn in sns])
                boot_cmp = _compare_all_groups_from_boot(r_obs, r_boot)
                wil_cmp = _compare_micro_pooled_wilcoxon(r_pos_all)
                for bt in SOTA_BASELINES:
                    bc = boot_cmp["champ_vs_sota"][bt]
                    if bc["sig95_boot_holm"]:
                        if bc["direction"] == "champion_better":
                            win_summary_sota[bt]["sig95_champ"] += 1
                            win_summary_sota[bt]["sig90_champ"] += 1
                        else:
                            win_summary_sota[bt]["sig95_base"] += 1
                            win_summary_sota[bt]["sig90_base"] += 1
                    elif bc["sig90_boot_holm"]:
                        if bc["direction"] == "champion_better":
                            win_summary_sota[bt]["sig90_champ"] += 1
                        else:
                            win_summary_sota[bt]["sig90_base"] += 1
                    else:
                        win_summary_sota[bt]["ns_90"] += 1

                # 精简存储每台机的 RMSE + 显著性结果（避免 JSON 膨胀超 5MB 门禁）
                pr_dict[rid] = {
                    "n_poses": int(r_pos_all.shape[0]),
                    "rmse_by_model": {t: _r(float(r_obs[TAG_TO_IDX[t]]), 5) for t in (CHAMPION_TAG, *SOTA_BASELINES, *INTERNAL_BASELINES)},
                    "boot_champ_vs_sota": {
                        bt: {
                            "gain": boot_cmp["champ_vs_sota"][bt]["gain"],
                            "p_holm": boot_cmp["champ_vs_sota"][bt]["p_boot_holm"],
                            "stars": boot_cmp["champ_vs_sota"][bt]["stars_boot"],
                            "win_rate": wil_cmp["champ_vs_sota"][bt]["pose_win_rate"],
                            "p_wil_holm": wil_cmp["champ_vs_sota"][bt]["p_wil_holm"],
                            "stars_wil": wil_cmp["champ_vs_sota"][bt]["stars_wil"],
                        }
                        for bt in SOTA_BASELINES
                    },
                    "boot_champ_vs_internal": {
                        bt: {
                            "gain": boot_cmp["champ_vs_internal"][bt]["gain"],
                            "p_holm": boot_cmp["champ_vs_internal"][bt]["p_boot_holm"],
                            "stars": boot_cmp["champ_vs_internal"][bt]["stars_boot"],
                            "win_rate": wil_cmp["champ_vs_internal"][bt]["pose_win_rate"],
                        }
                        for bt in INTERNAL_BASELINES
                    },
                }
            exp1_per_robot[bk] = {
                "win_robot_counts_sota_boot": win_summary_sota,
                "by_robot": pr_dict,
            }

    # ---- 实验二：受控单源差分（budget=256）+ 天然 R 验证（budget=512）----
    def _seq_rmse_boot_dict(prefix: str, target_seqs: list[str], fw: dict):
        s_obs, s_boot = {}, {}
        pooled = []
        for sn in target_seqs:
            arr = np.column_stack([data[t][f"{prefix}{sn}"] for t in ALL_19_TAGS])
            pooled.append(arr)
            arr_sq = arr ** 2
            s_obs[sn] = np.sqrt(np.mean(arr_sq, axis=0))
            num = np.zeros((n_boot, M_MODELS), dtype=np.float64)
            n_tot = float(len(arr))
            for fi in range(5):
                if (sn, fi) not in fw:
                    continue
                idx, w = fw[(sn, fi)]
                num += (w * float(len(idx))) @ arr_sq[idx]
            s_boot[sn] = np.sqrt(num / n_tot)
        return s_obs, s_boot, np.vstack(pooled)

    dG_p_obs, dG_p_boot, dG_p_pool = _seq_rmse_boot_dict("exp2_dG_pos_err_mm__", seqs, fw_exp1)
    dG_r_obs, dG_r_boot, dG_r_pool = _seq_rmse_boot_dict("exp2_dG_rot_err_deg__", list(SEQS_6D), fw_exp1)
    dEn_obs, dEn_boot, dEn_pool = _seq_rmse_boot_dict("exp2_dE_nat_pos_err_mm__", list(SEQS_DE_NAT), fw_denat)
    dE6p_obs, dE6p_boot, dE6p_pool = _seq_rmse_boot_dict("exp2_dE_6d_pos_err_mm__", list(SEQS_6D), fw_exp1)
    dE6r_obs, dE6r_boot, dE6r_pool = _seq_rmse_boot_dict("exp2_dE_6d_rot_err_deg__", list(SEQS_6D), fw_exp1)
    dR_p_obs, dR_p_boot, dR_p_pool = _seq_rmse_boot_dict("exp2_dR_pos_err_mm__", seqs, fw_exp1)
    dR_r_obs, dR_r_boot, dR_r_pool = _seq_rmse_boot_dict("exp2_dR_rot_err_deg__", list(SEQS_6D), fw_exp1)

    # 天然 R 五项指标分层重采样
    nr_ger_o, nr_ger_b = {}, {}
    nr_gge_o, nr_gge_b = {}, {}
    nr_gref_o, nr_gref_b = {}, {}
    nr_r2_o, nr_r2_b = {}, {}
    nr_corr_o, nr_corr_b = {}, {}
    for sn in seqs:
        e_ge_sq = np.column_stack([data[t][f"exp2_natR_err_ge_mm__{sn}"] ** 2 for t in ALL_19_TAGS])
        e_ger_sq = np.column_stack([data[t][f"exp2_natR_err_ger_mm__{sn}"] ** 2 for t in ALL_19_TAGS])
        e_ref_sq = np.column_stack([data[t][f"exp2_natR_err_ref_ge_mm__{sn}"] ** 2 for t in ALL_19_TAGS])
        eo_sq = np.column_stack([data[t][f"exp2_natR_eo_sq__{sn}"] for t in ALL_19_TAGS])
        eo_ro_sq = np.column_stack([data[t][f"exp2_natR_eo_minus_ro_sq__{sn}"] for t in ALL_19_TAGS])
        eo_dot_ro = np.column_stack([data[t][f"exp2_natR_eo_dot_ro__{sn}"] for t in ALL_19_TAGS])
        ro_sq = np.column_stack([data[t][f"exp2_natR_ro_sq__{sn}"] for t in ALL_19_TAGS])
        n_tot = float(len(e_ger_sq))

        obs_ge = np.sqrt(np.mean(e_ge_sq, axis=0))
        obs_ger = np.sqrt(np.mean(e_ger_sq, axis=0))
        obs_ref = np.sqrt(np.mean(e_ref_sq, axis=0))
        eo_e_o = np.sum(eo_sq, axis=0)
        ro_e_o = np.sum(ro_sq, axis=0)
        nr_ger_o[sn] = obs_ger
        nr_gge_o[sn] = obs_ge - obs_ger
        nr_gref_o[sn] = obs_ref - obs_ger
        nr_r2_o[sn] = np.where(eo_e_o > 1e-12, 1.0 - np.sum(eo_ro_sq, axis=0) / np.maximum(eo_e_o, 1e-12), 0.0)
        nr_corr_o[sn] = np.where(
            eo_e_o > 1e-12,
            np.sum(eo_dot_ro, axis=0) / np.maximum(np.sqrt(eo_e_o * ro_e_o), 1e-12),
            0.0,
        )

        s_ge = np.zeros((n_boot, M_MODELS))
        s_ger = np.zeros((n_boot, M_MODELS))
        s_ref = np.zeros((n_boot, M_MODELS))
        s_eo = np.zeros((n_boot, M_MODELS))
        s_er = np.zeros((n_boot, M_MODELS))
        s_dot = np.zeros((n_boot, M_MODELS))
        s_ro = np.zeros((n_boot, M_MODELS))
        for fi in range(5):
            idx, w = fw_exp1[(sn, fi)]
            wf = w * float(len(idx))
            s_ge += wf @ e_ge_sq[idx]
            s_ger += wf @ e_ger_sq[idx]
            s_ref += wf @ e_ref_sq[idx]
            s_eo += wf @ eo_sq[idx]
            s_er += wf @ eo_ro_sq[idx]
            s_dot += wf @ eo_dot_ro[idx]
            s_ro += wf @ ro_sq[idx]
        b_ge = np.sqrt(s_ge / n_tot)
        b_ger = np.sqrt(s_ger / n_tot)
        b_ref = np.sqrt(s_ref / n_tot)
        nr_ger_b[sn] = b_ger
        nr_gge_b[sn] = b_ge - b_ger
        nr_gref_b[sn] = b_ref - b_ger
        nr_r2_b[sn] = np.where(s_eo > 1e-12, 1.0 - s_er / np.maximum(s_eo, 1e-12), 0.0)
        nr_corr_b[sn] = np.where(s_eo > 1e-12, s_dot / np.maximum(np.sqrt(s_eo * s_ro), 1e-12), 0.0)

    exp2_strat = {
        "delta_G_pos_macro_robot_mm": _compare_all_groups_from_boot(*_macro_from_seq_dict(dG_p_obs, dG_p_boot, rmap)),
        "delta_G_pos_mean_seq_mm": _compare_all_groups_from_boot(*_mean_from_seq_dict(dG_p_obs, dG_p_boot, seqs)),
        "delta_G_rot_deg": _compare_all_groups_from_boot(*_mean_from_seq_dict(dG_r_obs, dG_r_boot, list(SEQS_6D))),
        "delta_E_nat_pos_mm": _compare_all_groups_from_boot(*_mean_from_seq_dict(dEn_obs, dEn_boot, list(SEQS_DE_NAT))),
        "delta_E_6d_pos_mm": _compare_all_groups_from_boot(*_mean_from_seq_dict(dE6p_obs, dE6p_boot, list(SEQS_6D))),
        "delta_E_6d_rot_deg": _compare_all_groups_from_boot(*_mean_from_seq_dict(dE6r_obs, dE6r_boot, list(SEQS_6D))),
        "delta_R_pos_macro_robot_mm": _compare_all_groups_from_boot(*_macro_from_seq_dict(dR_p_obs, dR_p_boot, rmap)),
        "delta_R_pos_mean_seq_mm": _compare_all_groups_from_boot(*_mean_from_seq_dict(dR_p_obs, dR_p_boot, seqs)),
        "delta_R_rot_deg": _compare_all_groups_from_boot(*_mean_from_seq_dict(dR_r_obs, dR_r_boot, list(SEQS_6D))),
        "natR_full_ger_macro_robot_mm": _compare_all_groups_from_boot(*_macro_from_seq_dict(nr_ger_o, nr_ger_b, rmap)),
        "natR_gain_over_model_ge_mm": _compare_all_groups_from_boot(*_macro_from_seq_dict(nr_gge_o, nr_gge_b, rmap), lower_is_better=False),
        "natR_gain_over_ref_ge_mm": _compare_all_groups_from_boot(*_macro_from_seq_dict(nr_gref_o, nr_gref_b, rmap), lower_is_better=False),
        "natR_obj_orth_r2": _compare_all_groups_from_boot(*_macro_from_seq_dict(nr_r2_o, nr_r2_b, rmap), lower_is_better=False),
        "natR_obj_orth_corr": _compare_all_groups_from_boot(*_macro_from_seq_dict(nr_corr_o, nr_corr_b, rmap), lower_is_better=False),
    }

    exp2_micro = {
        "delta_G_pos_wilcoxon": _compare_micro_pooled_wilcoxon(dG_p_pool),
        "delta_G_pos_boot": _compare_all_groups_from_boot(
            np.sqrt(np.mean(dG_p_pool ** 2, axis=0)), np.sqrt(w_micro_all @ (dG_p_pool ** 2))
        ),
        "delta_G_rot_wilcoxon": _compare_micro_pooled_wilcoxon(dG_r_pool),
        "delta_E_nat_wilcoxon": _compare_micro_pooled_wilcoxon(dEn_pool),
        "delta_E_nat_boot": _compare_all_groups_from_boot(
            np.sqrt(np.mean(dEn_pool ** 2, axis=0)), np.sqrt(w_micro_denat @ (dEn_pool ** 2))
        ),
        "delta_E_6d_pos_wilcoxon": _compare_micro_pooled_wilcoxon(dE6p_pool),
        "delta_E_6d_rot_wilcoxon": _compare_micro_pooled_wilcoxon(dE6r_pool),
        "delta_R_pos_wilcoxon": _compare_micro_pooled_wilcoxon(dR_p_pool),
        "delta_R_pos_boot": _compare_all_groups_from_boot(
            np.sqrt(np.mean(dR_p_pool ** 2, axis=0)), np.sqrt(w_micro_all @ (dR_p_pool ** 2))
        ),
        "delta_R_rot_wilcoxon": _compare_micro_pooled_wilcoxon(dR_r_pool),
    }

    elapsed = time.perf_counter() - t0
    print(
        f"[SCHEME DONE] {scheme_name}: robots={len(rmap)}, seqs={len(seqs)}, poses={n_total_poses}, elapsed={elapsed:.1f}s",
        flush=True,
    )
    return {
        "n_robots": len(rmap),
        "n_sequences": len(seqs),
        "n_total_poses": n_total_poses,
        "n_6d_poses": n_6d_poses,
        "n_delta_E_nat_pairs": n_denat_pairs,
        "sequences": seqs,
        "robots": list(rmap.keys()),
        "elapsed_s": round(elapsed, 2),
        "exp1_stratified_bootstrap": exp1_strat,
        "exp1_micro_pooled": exp1_micro,
        "exp1_per_robot": exp1_per_robot,
        "exp2_stratified_bootstrap": exp2_strat,
        "exp2_micro_pooled": exp2_micro,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="V10 真机 9 机 / 8 机全量逐样本（95% & 90%）显著性分析")
    parser.add_argument(
        "--persample-dir",
        type=Path,
        default=REPO_ROOT / "results" / "sota_benchmarks" / "real_persample",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "results" / "summaries" / "v10_real_persample_significance_summary.json",
    )
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=202604)
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"[LOAD] 从 {args.persample_dir} 加载全部 19 个模型逐样本误差文件...", flush=True)
    data = _load_all_npz(args.persample_dir)

    seqs_9 = list(ALL_12_SEQS)
    seqs_8 = [s for s in ALL_12_SEQS if s != EXCLUDED_SEQ]

    res_9 = _analyze_scheme("scheme_9rob_12seq", seqs_9, data, args.n_boot, args.seed)
    res_8 = _analyze_scheme("scheme_8rob_11seq", seqs_8, data, args.n_boot, args.seed + 1000)

    payload = {
        "metadata": {
            "description": "V10 真机全量 19 模型 Out-of-Fold 逐样本双置信度（95% & 90%）统计显著性权威汇总（9 机与剔除 UR10-80 点的 8 机双方案并列）",
            "n_boot": int(args.n_boot),
            "seed": int(args.seed),
            "alpha_95": 0.05,
            "alpha_90": 0.10,
            "correction": "Holm-Bonferroni (FWER)",
            "excluded_sequence_in_scheme_8": EXCLUDED_SEQ,
            "raw_data_deleted_or_moved": False,
            "champion_tag": CHAMPION_TAG,
            "sota_baselines": list(SOTA_BASELINES),
            "internal_baselines": list(INTERNAL_BASELINES),
            "het_3seeds": list(HET_3SEEDS),
            "homo_3seeds": list(HOMO_3SEEDS),
            "total_elapsed_s": round(time.perf_counter() - t0, 2),
        },
        "scheme_9rob_12seq": res_9,
        "scheme_8rob_11seq": res_8,
    }
    write_json_atomic(args.out_json, payload)
    size_bytes = args.out_json.stat().st_size
    print(f"[DONE] 落盘 {args.out_json} ({size_bytes/1024:.1f} KB, 限额 5120.0 KB)", flush=True)
    if size_bytes > 5_242_880:
        print("[WARN] 输出 JSON 超过 5 MB 门禁限额，请注意拆分或进一步精简！", file=sys.stderr)


if __name__ == "__main__":
    main()
