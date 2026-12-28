#!/usr/bin/env python3
"""汇总以正式冠军 EC-NREML-Het (M=160, seed=20261224) 为唯一锚点的 6 项纯减法单因素消融实验。

功能说明：
1. 读取以下 7 组完整 16 轮同种子实验产物（均严格限定在 Train/Validation 上完成）：
   - 完整冠军锚点：`v10_rigorous_multiseed_5f2bc066/C2_m160_het_s2`
   - A1（移除伴随算子核）：`v10_m160_het_ablation/A1_m160_het_no_adjoint`
   - A2（移除 6D+Enc 谱增强）：`v10_m160_het_ablation/A2_m160_het_no_full_spec`
   - A3（移除 Matérn-3/2 与 3x/4x 谐波）：`v10_m160_het_ablation/A3_m160_het_no_mr_h34`
   - A4（移除 FiLM DKL 分支）：`v10_m160_het_ablation/A4_m160_het_no_dkl`
   - A5（移除异方差噪声头）：`v10_rigorous_multiseed_5f2bc066/C1_m160_homo_s2`
   - A6（将 Nyström 诱点降至 M=40）：`v10_m160_het_ablation/A6_m40_het`
2. 校验 7 组实验均完整跑满 16 轮且 `full_val_2120_selection_score` 有效；
3. 计算每项减法消融相对冠军锚点的差值 `Δ = score_ablation - score_champion` 与三视图核心误差变化；
4. 在 `results/summaries/v10_validation_model_selection_summary.json` 中新增
   `champion_m160_het_subtractive_ablations` 字段（保留原有历史字段不变以保证可追溯性）。
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
VAL_ROOT = REPO_ROOT / "results" / "validation_and_ablation"
SUMMARY_PATH = REPO_ROOT / "results" / "summaries" / "v10_validation_model_selection_summary.json"

# 7 组同种子（20261224）受控消融配置表
RUN_SPECS: list[tuple[str, str, Path]] = [
    ("anchor_full_m160_het", "Full model (EC-NREML-Het, M=160)", VAL_ROOT / "v10_rigorous_multiseed_5f2bc066" / "C2_m160_het_s2"),
    ("A1_m160_het_no_adjoint", "A1: Remove adjoint kernel", VAL_ROOT / "v10_m160_het_ablation" / "A1_m160_het_no_adjoint"),
    ("A2_m160_het_no_full_spec", "A2: Remove 6D+Enc spectral boost", VAL_ROOT / "v10_m160_het_ablation" / "A2_m160_het_no_full_spec"),
    ("A3_m160_het_no_mr_h34", "A3: Remove Mat32 + 3x/4x harm.", VAL_ROOT / "v10_m160_het_ablation" / "A3_m160_het_no_mr_h34"),
    ("A4_m160_het_no_dkl", "A4: Remove FiLM DKL branch", VAL_ROOT / "v10_m160_het_ablation" / "A4_m160_het_no_dkl"),
    ("A5_m160_het_no_het", "A5: Remove heteroscedastic head", VAL_ROOT / "v10_rigorous_multiseed_5f2bc066" / "C1_m160_homo_s2"),
    ("A6_m40_het", "A6: Reduce landmarks (M=40)", VAL_ROOT / "v10_m160_het_ablation" / "A6_m40_het"),
]


def _extract_entry(key: str, label: str, run_dir: Path, anchor_score: float | None = None) -> dict[str, Any]:
    """提取单一消融实验的完整汇总信息并做完备性校验。"""
    sp = run_dir / "run_summary.json"
    if not sp.exists():
        raise FileNotFoundError(f"缺少实验汇总文件: {sp}")
    d = json.loads(sp.read_text(encoding="utf-8"))
    if int(d.get("epochs", 0)) != 16:
        raise ValueError(f"{key} 训练轮数异常: epochs={d.get('epochs')} (期望 16)")
    if int(d.get("seed", -1)) != 20261224:
        raise ValueError(f"{key} 随机种子不一致: seed={d.get('seed')} (期望 20261224)")
    score = d.get("full_val_2120_selection_score")
    if score is None:
        raise ValueError(f"{key} 缺少 full_val_2120_selection_score")
    score_f = float(score)
    m = d["full_val_2120_metrics"]
    p3 = d.get("full_val_2120_3d_prob") or {}
    tot_s = float(sum(h.get("train_elapsed_s", 0.0) + h.get("val_elapsed_s", 0.0) for h in d.get("history", [])))
    entry: dict[str, Any] = {
        "label": label,
        "run_dir": str(run_dir.relative_to(REPO_ROOT)).replace("\\", "/"),
        "seed": int(d["seed"]),
        "epochs": int(d["epochs"]),
        "best_epoch": int(d["best_epoch"]),
        "n_params": int(d["n_params"]),
        "model_kwargs": d["model_kwargs"],
        "total_elapsed_s": round(tot_s, 2),
        "full_val_2120_selection_score": score_f,
        "delta_vs_champion": None if anchor_score is None else (score_f - anchor_score),
        "full_val_2120_metrics": m,
        "full_val_2120_3d_prob": p3,
    }
    return entry


def main() -> None:
    anchor = _extract_entry(*RUN_SPECS[0], anchor_score=None)
    anchor_score = float(anchor["full_val_2120_selection_score"])

    items: dict[str, dict[str, Any]] = {RUN_SPECS[0][0]: anchor}
    unexpected_better: list[tuple[str, float]] = []

    print(f"=== 冠军锚点 (EC-NREML-Het, M=160, seed=20261224): S_val = {anchor_score:+.4f} ===")
    for key, label, rdir in RUN_SPECS[1:]:
        ent = _extract_entry(key, label, rdir, anchor_score=anchor_score)
        items[key] = ent
        delta = float(ent["delta_vs_champion"])
        m = ent["full_val_2120_metrics"]
        p3 = ent["full_val_2120_3d_prob"]
        print(
            f"  {key:26s} | ep={ent['best_epoch']:2d} | S_val={ent['full_val_2120_selection_score']:+.4f} "
            f"| delta={delta:+.4f} | full={m['full']['pos_rmse_mm']:.4f} "
            f"| 6D={m['missing_obs_q']['pos_rmse_mm']:.4f}/G={m['missing_obs_q']['G_pos_rmse_mm']:.4f} "
            f"| 3D={m['missing_obs_q_rot']['pos_rmse_mm']:.4f}/cov={p3.get('cov95_pos3d', float('nan')):.3f}"
        )
        if delta < 0.0:
            unexpected_better.append((key, delta))

    # 写回主汇总 JSON（保留既有所有历史字段不动）
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    summary["champion_m160_het_subtractive_ablations"] = {
        "anchor_key": RUN_SPECS[0][0],
        "anchor_seed": 20261224,
        "anchor_score": anchor_score,
        "all_subtractions_worse_than_champion": len(unexpected_better) == 0,
        "unexpected_better": [{"key": k, "delta": d} for k, d in unexpected_better],
        "runs": items,
    }
    tmp = SUMMARY_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(SUMMARY_PATH)
    print(f"[DONE] 已写入 champion_m160_het_subtractive_ablations -> {SUMMARY_PATH}")
    if unexpected_better:
        print(f"[WARN] 以下减法消融意外优于冠军锚点，请交由规划模型与主人审查: {unexpected_better}", file=sys.stderr)


if __name__ == "__main__":
    main()
