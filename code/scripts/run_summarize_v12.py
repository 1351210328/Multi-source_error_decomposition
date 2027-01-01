#!/usr/bin/env python3
"""V12 完整多种子/单种子客观汇总、10,000 次配对 Bootstrap 显著性检验与逐指标排名生成脚本。

严格执行主人展示规范：
1. 完整保存并展示所有实验的全部指标（虚拟 Test-ID/OOD 6D & 3D 全指标 + 三维分层 + 门控审计 + 8/9 真机 Exp1/Exp2 全部指标）；
2. 每个指标清晰给出主模型与其余模型的优劣差值、90%/95%/99%/99.9% Holm–Bonferroni 显著性星号（†/*/**/***）
   以及逐指标排名标注（如 `（1）`/`（2）`/`（3）`）；
3. 严守双仓隔离：发表主消融（`ablation_system`）与内部研究套件（`internal_ablation_research`）分别生成独立报告，绝不混排！
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.core.types import POSE6D_VIEW_V12, POS3D_VIEW_V12, write_json_atomic  # noqa: E402
from src.metrics.metrics_v12 import SIM_METRIC_IS_SQUARED_V12, SIM_METRIC_KEYS_V12  # noqa: E402
from src.metrics.significance_v12 import (  # noqa: E402
    holm_bonferroni_adjust,
    paired_bootstrap_diff_test,
    rank_models_for_metric,
    sig_marker_v12,
)

# 每个核心指标的优化方向（lower / higher / target_095）
METRIC_DIRECTION_V12: dict[str, str] = {
    "pos_rmse_mm": "lower",
    "rot_rmse_deg": "lower",
    "G_pos_rmse_mm": "lower",
    "G_rot_rmse_deg": "lower",
    "E_pos_rmse_mm": "lower",
    "E_rot_rmse_deg": "lower",
    "R_pos_rmse_mm": "lower",
    "R_rot_rmse_deg": "lower",
    "cov95_pose6d": "target_095",
    "marg6d_nll": "lower",
    "cov95_pos3d": "target_095",
    "marg3d_nll": "lower",
    "delta_G_pos_rmse_mm_macro8": "lower",
    "delta_G_pos_rmse_mm_11seq": "lower",
    "delta_G_rot_rmse_deg_6d": "lower",
    "delta_E_pos_rmse_mm_natural": "lower",
    "delta_E_pos_rmse_mm_6d_controlled": "lower",
    "delta_E_rot_rmse_deg_6d_controlled": "lower",
    "nat_R_full_ger_mm": "lower",
    "nat_R_gain_over_ref_ge_mm": "higher",
    "nat_R_obj_orth_r2": "higher",
    "nat_R_obj_orth_corr": "higher",
    "nat_R_load_leak_rms_mm": "lower",
    "nat_R_repeatable_err_mm": "lower",
}


def _load_model_runs(model_dir: Path, seeds: list[int]) -> list[tuple[int, dict[str, Any], Path | None]]:
    out = []
    for sd in seeds:
        p = model_dir / f"seed_{sd}" / "eval_summary.json"
        if p.exists():
            npz_p = model_dir / f"seed_{sd}" / "persample_errors.npz"
            out.append((sd, json.loads(p.read_text(encoding="utf-8")), npz_p if npz_p.exists() else None))
    return out


def _extract_flat_metrics(ev: dict[str, Any]) -> dict[str, float]:
    """将单个 eval_summary.json 展平为全量有序指标字典。"""
    m: dict[str, float] = {}
    for sp in ("Test-ID", "Test-OOD"):
        if sp not in ev:
            continue
        for vw in (POSE6D_VIEW_V12, POS3D_VIEW_V12):
            sub = ev[sp]["summary_b512"].get(vw, {})
            for k, v in sub.items():
                if isinstance(v, (int, float)) and np.isfinite(v):
                    m[f"{sp}|{vw}|{k}"] = float(v)
    if "real_exp1" in ev:
        s8 = ev["real_exp1"]["summary_8_robots_primary"]["512"]
        for k, v in s8.get("mean_6d_3seq", {}).items():
            if k != "effective_budget_mean":
                m[f"Real8_Exp1|6D_3seq|{k}"] = float(v)
        for k, v in s8.get("mean_3d_8seq", {}).items():
            if k != "effective_budget_mean":
                m[f"Real8_Exp1|3D_8seq|{k}"] = float(v)
        for k, v in s8.get("macro_3d_7robots", {}).items():
            if k != "effective_budget_mean":
                m[f"Real8_Exp1|3D_7rob|{k}"] = float(v)
        if "pos_rmse_mm" in s8.get("macro_8_robots", {}):
            m["Real8_Exp1|All_8rob|pos_rmse_mm"] = float(s8["macro_8_robots"]["pos_rmse_mm"])
        for seq_name, info in ev["real_exp1"]["per_sequence"].items():
            if seq_name == "Ext_UR10_TMAC":
                continue
            b512 = info["by_budget"]["512"]
            m[f"Real_Seq|{seq_name}|pos_rmse_mm"] = float(b512["pos_rmse_mm"])
            if info["mode"] == "6D":
                m[f"Real_Seq|{seq_name}|rot_rmse_deg"] = float(b512["rot_rmse_deg"])
                m[f"Real_Seq|{seq_name}|cov95_pose6d"] = float(b512["cov95_pose6d"])
                m[f"Real_Seq|{seq_name}|marg6d_nll"] = float(b512["marg6d_nll"])
            else:
                m[f"Real_Seq|{seq_name}|cov95_pos3d"] = float(b512["cov95_pos3d"])
                m[f"Real_Seq|{seq_name}|marg3d_nll"] = float(b512["marg3d_nll"])
    if "real_exp2" in ev:
        s8_2 = ev["real_exp2"]["summary_8_robots_primary"]
        for k, v in s8_2.items():
            if isinstance(v, (int, float)) and np.isfinite(v):
                m[f"Real8_Exp2|Summary|{k}"] = float(v)
    return m


def _compute_sim_bootstrap_pvals(
    main_npz_path: Path | None,
    other_npz_path: Path | None,
    split: str,
    view: str,
) -> dict[str, float]:
    """在虚拟集逐安装向量上执行 10,000 次配对 Bootstrap（种子 721*10）。"""
    if main_npz_path is None or other_npz_path is None:
        return {}
    pvals: dict[str, float] = {}
    with np.load(main_npz_path, allow_pickle=False) as fm, np.load(other_npz_path, allow_pickle=False) as fo:
        vk = f"sim__{split}__{view}__vecs"
        if vk not in fm.files or vk not in fo.files:
            return {}
        vm = fm[vk]  # (N, 10)
        vo = fo[vk]
        for idx, mname in enumerate(SIM_METRIC_KEYS_V12):
            if mname == "cov95_pose6d":
                st = paired_bootstrap_diff_test(vm[:, idx], vo[:, idx], mode="abs_diff_095", n_boot=10000, seed=721 * 10)
            elif SIM_METRIC_IS_SQUARED_V12[idx]:
                st = paired_bootstrap_diff_test(vm[:, idx], vo[:, idx], mode="rmse_from_sq", n_boot=10000, seed=721 * 10)
            else:
                st = paired_bootstrap_diff_test(vm[:, idx], vo[:, idx], mode="mean", n_boot=10000, seed=721 * 10)
            pvals[f"{split}|{view}|{mname}"] = st["p_value"]
        dk = f"sim__{split}__{view}__diag3d"
        if dk in fm.files and dk in fo.files:
            dm, do = fm[dk], fo[dk]
            pvals[f"{split}|{view}|cov95_pos3d"] = paired_bootstrap_diff_test(dm[:, 0], do[:, 0], mode="abs_diff_095", n_boot=10000, seed=721 * 10)["p_value"]
            pvals[f"{split}|{view}|marg3d_nll"] = paired_bootstrap_diff_test(dm[:, 1], do[:, 1], mode="mean", n_boot=10000, seed=721 * 10)["p_value"]
    return pvals


def _compute_real_bootstrap_pvals(
    main_npz_path: Path | None,
    other_npz_path: Path | None,
) -> dict[str, float]:
    """在真机逐样本误差上执行 10,000 次配对 Bootstrap（种子 721*10）。"""
    if main_npz_path is None or other_npz_path is None:
        return {}
    pvals: dict[str, float] = {}
    with np.load(main_npz_path, allow_pickle=False) as fm, np.load(other_npz_path, allow_pickle=False) as fo:
        seqs_6d = ["Ext_IPA_UR10_6D_Series_C", "Ext_IPA_UR10_6D_Series_B", "Ext_IPA_UR10_6D_Series_D"]
        seqs_3d_8 = ["KR300_SW1", "KR300_SW2", "Ext_KUKA_Romano_3Load", "Ext_UR5_Tsinghua", "UR5", "R2700", "R3100", "R3330"]

        def _cat_key(seq_list: list[str], field: str) -> tuple[np.ndarray, np.ndarray] | None:
            am, ao = [], []
            for s in seq_list:
                k = f"real_exp1__{s}__{field}"
                if k in fm.files and k in fo.files:
                    am.append(fm[k])
                    ao.append(fo[k])
            if not am:
                return None
            return np.concatenate(am), np.concatenate(ao)

        for grp_name, slist, is_6d in (("6D_3seq", seqs_6d, True), ("3D_8seq", seqs_3d_8, False)):
            pair = _cat_key(slist, "pos_sq_mm2")
            if pair is not None:
                pvals[f"Real8_Exp1|{grp_name}|pos_rmse_mm"] = paired_bootstrap_diff_test(pair[0], pair[1], mode="rmse_from_sq", n_boot=10000, seed=721 * 10)["p_value"]
            pair_n = _cat_key(slist, "nll")
            if pair_n is not None:
                nk = "marg6d_nll" if is_6d else "marg3d_nll"
                pvals[f"Real8_Exp1|{grp_name}|{nk}"] = paired_bootstrap_diff_test(pair_n[0], pair_n[1], mode="mean", n_boot=10000, seed=721 * 10)["p_value"]
            pair_c = _cat_key(slist, "cov95_hit")
            if pair_c is not None:
                ck = "cov95_pose6d" if is_6d else "cov95_pos3d"
                pvals[f"Real8_Exp1|{grp_name}|{ck}"] = paired_bootstrap_diff_test(pair_c[0], pair_c[1], mode="abs_diff_095", n_boot=10000, seed=721 * 10)["p_value"]
            if is_6d:
                pair_r = _cat_key(slist, "rot_sq_deg2")
                if pair_r is not None:
                    pvals[f"Real8_Exp1|{grp_name}|rot_rmse_deg"] = paired_bootstrap_diff_test(pair_r[0], pair_r[1], mode="rmse_from_sq", n_boot=10000, seed=721 * 10)["p_value"]

        # 单序列逐指标 Bootstrap
        for s in seqs_6d + seqs_3d_8:
            kp = f"real_exp1__{s}__pos_sq_mm2"
            if kp in fm.files and kp in fo.files:
                pvals[f"Real_Seq|{s}|pos_rmse_mm"] = paired_bootstrap_diff_test(fm[kp], fo[kp], mode="rmse_from_sq", n_boot=10000, seed=721 * 10)["p_value"]

        # Exp2 ΔG / ΔE Bootstrap
        for prefix, mkey, field in (
            ("dG__", "Real8_Exp2|Summary|delta_G_pos_rmse_mm_11seq", "pos_sq"),
            ("dEnat__", "Real8_Exp2|Summary|delta_E_pos_rmse_mm_natural", "pos_sq"),
            ("dE6d__", "Real8_Exp2|Summary|delta_E_pos_rmse_mm_6d_controlled", "pos_sq"),
            ("dE6d__", "Real8_Exp2|Summary|delta_E_rot_rmse_deg_6d_controlled", "rot_sq"),
        ):
            am, ao = [], []
            for k in sorted(fm.files):
                if k.startswith(f"real_exp2__{prefix}") and k.endswith(f"__{field}") and ("Ext_UR10_TMAC" not in k) and (k in fo.files):
                    am.append(fm[k])
                    ao.append(fo[k])
            if am:
                pvals[mkey] = paired_bootstrap_diff_test(np.concatenate(am), np.concatenate(ao), mode="rmse_from_sq", n_boot=10000, seed=721 * 10)["p_value"]
    return pvals


def build_comparison_table(
    models_ordered: list[tuple[str, Path]],
    seeds: list[int],
    *,
    title: str,
    out_json: Path,
    out_md: Path,
) -> dict[str, Any]:
    """按给定顺序（首项固定为主模型）生成全指标排名、优劣差值与 Holm–Bonferroni 显著性 Markdown+JSON 报告。"""
    model_names = [m[0] for m in models_ordered]
    main_name = model_names[0]

    loaded: dict[str, list[tuple[int, dict[str, Any], Path | None]]] = {}
    agg_mean: dict[str, dict[str, float]] = {}
    agg_std: dict[str, dict[str, float]] = {}
    all_keys_ordered: list[str] = []

    for name, mdir in models_ordered:
        runs = _load_model_runs(mdir, seeds)
        loaded[name] = runs
        flats = [_extract_flat_metrics(ev) for _, ev, _ in runs]
        if not flats:
            agg_mean[name] = {}
            agg_std[name] = {}
            continue
        keys = list(flats[0].keys())
        for k in keys:
            if k not in all_keys_ordered:
                all_keys_ordered.append(k)
        agg_mean[name] = {k: float(np.mean([f[k] for f in flats if k in f])) for k in keys}
        agg_std[name] = {k: (float(np.std([f[k] for f in flats if k in f], ddof=1)) if len(flats) > 1 else 0.0) for k in keys}

    # 以第一个可用共同种子执行逐样本 10,000 次配对 Bootstrap，并按指标族做 Holm–Bonferroni 校正
    raw_p_by_model: dict[str, dict[str, float]] = {m: {} for m in model_names[1:]}
    main_runs = loaded.get(main_name, [])
    main_npz = main_runs[0][2] if main_runs else None
    for other in model_names[1:]:
        oruns = loaded.get(other, [])
        onpz = oruns[0][2] if oruns else None
        p_all = {}
        for sp in ("Test-ID", "Test-OOD"):
            for vw in (POSE6D_VIEW_V12, POS3D_VIEW_V12):
                p_all.update(_compute_sim_bootstrap_pvals(main_npz, onpz, sp, vw))
        p_all.update(_compute_real_bootstrap_pvals(main_npz, onpz))
        raw_p_by_model[other] = p_all

    # 按指标做跨对比模型 Holm–Bonferroni 校正
    adj_p_by_metric_model: dict[str, dict[str, float]] = {}
    for mk in all_keys_ordered:
        others_with_p = [m for m in model_names[1:] if mk in raw_p_by_model[m]]
        if not others_with_p:
            adj_p_by_metric_model[mk] = {}
            continue
        p_vec = [raw_p_by_model[m][mk] for m in others_with_p]
        p_adj = holm_bonferroni_adjust(p_vec)
        adj_p_by_metric_model[mk] = {m: float(pa) for m, pa in zip(others_with_p, p_adj, strict=True)}

    # 逐指标排名 + Markdown 表格生成
    md_lines = [
        f"# {title}",
        "",
        f"- **统计种子**：`{seeds}`（显著性：`† p<0.10`, `* p<0.05`, `** p<0.01`, `*** p<0.001`，10,000 次配对 Bootstrap + Holm–Bonferroni，种子 `721*10`）",
        f"- **排名标注**：括号数字 `（1）`、`（2）`… 为该指标在全部参与模型中的严格名次（`（1）`最优）",
        "",
    ]

    # 按块分组输出表格
    sections: dict[str, list[str]] = {}
    for mk in all_keys_ordered:
        sec = "|".join(mk.split("|")[:2])
        sections.setdefault(sec, []).append(mk)

    json_rows: dict[str, Any] = {}
    multi_seed = len(seeds) > 1

    for sec, mkeys in sections.items():
        md_lines.append(f"## {sec}")
        md_lines.append("")
        header = "| 指标 | 方向 | " + " | ".join(model_names) + " |"
        sep = "| :--- | :---: | " + " | ".join([":---:"] * len(model_names)) + " |"
        md_lines.extend([header, sep])
        for mk in mkeys:
            short_k = mk.split("|")[-1]
            direction = METRIC_DIRECTION_V12.get(short_k, "lower")
            vals_for_rank = {m: agg_mean[m][mk] for m in model_names if mk in agg_mean[m]}
            ranks = rank_models_for_metric(vals_for_rank, direction=direction)
            main_v = vals_for_rank.get(main_name)

            cells = []
            row_j: dict[str, Any] = {"direction": direction, "models": {}}
            for m in model_names:
                if mk not in agg_mean[m]:
                    cells.append("—")
                    continue
                mv = agg_mean[m][mk]
                sv = agg_std[m][mk]
                rk = ranks.get(m, 0)
                val_str = f"{mv:.4f}±{sv:.4f}" if multi_seed else f"{mv:.4f}"
                if m == main_name:
                    cell = f"**{val_str} （{rk}）**"
                    row_j["models"][m] = {"mean": mv, "std": sv, "rank": rk}
                else:
                    pa = adj_p_by_metric_model.get(mk, {}).get(m)
                    star = sig_marker_v12(pa) if pa is not None else ""
                    delta = mv - main_v if main_v is not None else 0.0
                    # 判断主模型相对该模型是胜还是负
                    if main_v is None:
                        tag = ""
                    elif direction == "lower":
                        tag = "主优" if main_v < mv else ("主劣" if main_v > mv else "平")
                    elif direction == "higher":
                        tag = "主优" if main_v > mv else ("主劣" if main_v < mv else "平")
                    else:
                        tag = "主优" if abs(main_v - 0.95) < abs(mv - 0.95) else ("主劣" if abs(main_v - 0.95) > abs(mv - 0.95) else "平")
                    cell = f"{val_str}{star} （{rk}）[{tag} {delta:+.4f}]"
                    row_j["models"][m] = {
                        "mean": mv, "std": sv, "rank": rk,
                        "diff_other_minus_main": delta, "main_vs_other": tag,
                        "p_adj": pa, "sig": star,
                    }
                cells.append(cell)
            md_lines.append(f"| `{short_k}` | {direction} | " + " | ".join(cells) + " |")
            json_rows[mk] = row_j
        md_lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    summary_payload = {
        "title": title,
        "seeds": seeds,
        "models_ordered": model_names,
        "metrics": json_rows,
    }
    write_json_atomic(out_json, summary_payload)
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="V12 客观全指标显著性与排名汇总脚本")
    parser.add_argument("--title", type=str, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[721])
    parser.add_argument("--models", type=str, nargs="+", required=True,
                        help="按输出顺序传入 `显示名=目录路径`（首项必须为主模型）")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args()

    pairs = []
    for item in args.models:
        name, path_s = item.split("=", 1)
        pairs.append((name.strip(), Path(path_s.strip())))

    build_comparison_table(
        pairs,
        [int(s) for s in args.seeds],
        title=args.title,
        out_json=args.out_json,
        out_md=args.out_md,
    )
    print(f"[DONE] 汇总报告已生成: {args.out_md} & {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
