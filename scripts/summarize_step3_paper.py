"""Step 3.5: Aggregate 3-seed formal results, 6 ablations, all baselines, 13-budget curve & 2,000x Paired Bootstrap CIs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.ger_phyj.test_eval import bootstrap_paired_diff

EXP_ROOT = Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/experiments/model_h_phyj_dgp")
KEY_METRICS = (
    "G_t", "G_r", "E_t", "E_r",
    "A_position_mm", "A_rotation_deg", "A_R_t", "A_R_r", "A_joint_nll", "A_joint_cov95",
    "B_position_mm", "B_rotation_deg", "B_R_t", "B_R_r", "B_joint_nll", "B_joint_cov95",
)


def load_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_panel(path: Path) -> dict | None:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as src:
        return {k: src[k] for k in src.files}


def mean_std_rows(rows: list[dict]) -> dict:
    out = {}
    for k in KEY_METRICS:
        vals = [float(r[k]) for r in rows if k in r]
        if vals:
            out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0))}
    if all("cluster_macro" in r for r in rows):
        cm = {}
        for k in rows[0]["cluster_macro"]:
            vals = [float(r["cluster_macro"][k]) for r in rows]
            cm[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0))}
        out["cluster_macro"] = cm
    return out


def budget_index(panel: dict, budget: int) -> int:
    b_arr = panel["budgets"].tolist()
    return b_arr.index(budget)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-root", type=Path, default=EXP_ROOT)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    root = args.exp_root

    seeds = [17, 29, 43]
    seed_reports = {s: load_json(root / f"v0_3_formal/seed_{s}/full_report.json") for s in seeds}
    avail_seeds = [s for s in seeds if seed_reports[s] is not None]
    if not avail_seeds:
        raise FileNotFoundError("No v0_3_formal seed reports found")

    summary: dict = {
        "formal_seeds": {},
        "formal_3seed_stats": {"validation": {}, "Test-ID": {}, "Test-OOD": {}},
        "baselines": {},
        "ablations": {},
        "bootstrap_2000x": {"Test-ID": {}, "Test-OOD": {}},
        "lco_pseudo_ood": load_json(root / "v0_1_lco_audit/lco_pseudo_ood_report.json"),
        "budget13_curve": {},
    }

    for s in avail_seeds:
        r = seed_reports[s]
        summary["formal_seeds"][str(s)] = {
            "selected_epoch": r["selected_epoch"],
            "train_seconds": r["train_seconds"],
            "num_parameters": r["config"]["num_parameters"],
            "checkpoint_sha256": r["final_checkpoint"]["sha256"],
            "val2120_full_512": r["validation"]["val2120_full"]["metrics"]["512"],
        }

    # 3-seed validation & test mean +/- std
    summary["formal_3seed_stats"]["validation"]["val2120_full_512"] = mean_std_rows(
        [seed_reports[s]["validation"]["val2120_full"]["metrics"]["512"] for s in avail_seeds]
    )
    views = ("full", "no_orientation", "no_load", "no_physical", "native")
    budgets = ("32", "128", "512")
    for split in ("Test-ID", "Test-OOD"):
        for v in views:
            summary["formal_3seed_stats"][split][v] = {}
            for b in budgets:
                rows = [seed_reports[s]["test"][split][v]["metrics"][b] for s in avail_seeds if v in seed_reports[s].get("test", {}).get(split, {})]
                if rows:
                    summary["formal_3seed_stats"][split][v][b] = mean_std_rows(rows)

    # Baselines from final_test_eval
    for tag in ("C_v4", "D_v4", "phase1_B", "phase1_E", "phase1_G", "v0_1_proto"):
        rep = load_json(root / f"final_test_eval/{tag}_test_report.json")
        if rep is not None:
            summary["baselines"][tag] = rep["results"]

    # 13-budget scaling curves if evaluated
    for tag in ("v0_3_formal_seed17_13b", "D_v4_13b"):
        rep = load_json(root / f"final_test_eval/{tag}_test_report.json")
        if rep is not None:
            summary["budget13_curve"][tag] = rep["results"]

    # 6 Ablations
    abl_names = (
        "H_ab1_no_hyperprior",
        "H_ab2_single_gn",
        "H_ab3_no_eb",
        "H_ab4_no_joint_marg",
        "H_ab5_no_pos_e",
        "H_ab6_no_noload_phys",
    )
    for ab in abl_names:
        rep = load_json(root / f"ablations/{ab}/full_report.json")
        if rep is not None:
            summary["ablations"][ab] = {
                "selected_epoch": rep["selected_epoch"],
                "train_seconds": rep["train_seconds"],
                "val2120_full_512": rep["validation"]["val2120_full"]["metrics"]["512"],
                "test": rep.get("test", {}),
            }

    # Exact 2,000x Model-Stratified Paired Bootstrap CIs (ref - H_formal_seed17; positive => Model H better!)
    cand_dir = root / "v0_3_formal/seed_17/test_panels"
    for split in ("Test-ID", "Test-OOD"):
        # 1. Baselines vs H (seed 17)
        comparisons = [
            ("D_v4", root / "final_test_eval/D_v4_panels", "full", (32, 128, 512)),
            ("D_v4", root / "final_test_eval/D_v4_panels", "no_orientation", (32, 128, 512)),
            ("C_v4", root / "final_test_eval/C_v4_panels", "full", (512,)),
            ("phase1_G", root / "final_test_eval/phase1_G_panels", "full", (512,)),
            ("phase1_E", root / "final_test_eval/phase1_E_panels", "full", (512,)),
            ("phase1_B", root / "final_test_eval/phase1_B_panels", "full", (512,)),
        ]
        # 2. Each ablation vs H (seed 17)
        for ab in abl_names:
            ab_dir = root / f"ablations/{ab}/test_panels"
            for v in ("full", "no_orientation", "no_load", "no_physical", "native"):
                comparisons.append((ab, ab_dir, v, (512,)))

        for ref_name, ref_dir, view, b_list in comparisons:
            p_ref = load_panel(ref_dir / f"{split}_{view}.npz")
            p_cand = load_panel(cand_dir / f"{split}_{view}.npz")
            if p_ref is None or p_cand is None:
                continue
            for b in b_list:
                try:
                    bi_ref = budget_index(p_ref, b)
                    bi_cand = budget_index(p_cand, b)
                except ValueError:
                    continue
                # Align slices cleanly if budgets arrays differ
                pr_slice = {"ids": p_ref["ids"], "models": p_ref["models"], "core": p_ref["core"][:, bi_ref:bi_ref + 1]}
                pc_slice = {"ids": p_cand["ids"], "models": p_cand["models"], "core": p_cand["core"][:, bi_cand:bi_cand + 1]}
                key = f"{ref_name}_minus_H__{view}__b{b}"
                summary["bootstrap_2000x"][split][key] = bootstrap_paired_diff(
                    pr_slice, pc_slice, budget_idx=0, n_boot=args.n_boot, seed=731
                )

    out_json = root / "final_test_eval/step3_complete_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("WROTE:", out_json, flush=True)


if __name__ == "__main__":
    main()
