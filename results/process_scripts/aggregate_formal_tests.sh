#!/usr/bin/env bash
set -euo pipefail

OUT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/experiments/v10_formal_test_81aef562"
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"

# 若 gpu_queue 仍在跑已落盘的最后一个重叠任务，温和终止释放 GPU
if [ -f "$OUT/gpu_queue.pid" ]; then
    GPID=$(cat "$OUT/gpu_queue.pid")
    if kill -0 "$GPID" 2>/dev/null; then
        pkill -P "$GPID" 2>/dev/null || true
        kill "$GPID" 2>/dev/null || true
        sleep 2
        echo "[CLEANED] Stopped redundant leftover gpu_queue pid=$GPID"
    fi
fi

"$PY" - <<'PY'
import json, math, os
from pathlib import Path
import numpy as np

OUT = Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/experiments/v10_formal_test_81aef562")

PRIMARY_7 = ["ec_v4_het_s2", "ec_v4_homo_s3", "ec_v3_homo", "po_icnp_v3", "js_pno_v3", "pfg_vnp_v2", "se_pddeq_v2"]
LOWB_6 = ["ec_v4_het_s2", "ec_v4_homo_s3", "ec_v3_homo", "po_icnp_v3", "js_pno_v3", "pfg_vnp_v2"]
HET_3 = ["ec_v4_het_s1", "ec_v4_het_s2", "ec_v4_het_s3"]
HOMO_3 = ["ec_v4_homo_s1", "ec_v4_homo_s2", "ec_v4_homo_s3"]
ALL_11 = PRIMARY_7 + ["ec_v4_het_s1", "ec_v4_het_s3", "ec_v4_homo_s1", "ec_v4_homo_s2"]

def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))

# 1. 加载并合并每个模型的完整三视图全预算虚拟测试（拼接 sim_std + sim_miss_lowb）
sim_data = {"Test-ID": {}, "Test-OOD": {}}
for split in ("Test-ID", "Test-OOD"):
    for tag in PRIMARY_7:
        d_std = load_json(OUT / "sim_std" / f"{tag}_{split}.json")
        entry = {
            "tag": tag,
            "checkpoint": d_std["checkpoint"],
            "n_installations": d_std["n_installations"],
            "by_view": {},
        }
        for vw in ("full", "missing_obs_q", "missing_obs_q_rot"):
            info = d_std["by_view"][vw]
            v_ent = {
                "budgets": list(info["budgets"]),
                "metrics": dict(info["metrics"]),
                "by_tier": dict(info["by_tier"]),
            }
            if "diag_3d_prob_by_budget" in info:
                v_ent["diag_3d_prob_by_budget"] = dict(info["diag_3d_prob_by_budget"])
                v_ent["by_tier_3d_prob"] = dict(info["by_tier_3d_prob"])
            entry["by_view"][vw] = v_ent

        # 若有 sim_miss_lowb，拼接 b=8..256 到 missing_obs_q / missing_obs_q_rot
        lowb_p = OUT / "sim_miss_lowb" / f"{tag}_{split}.json"
        if lowb_p.exists():
            d_lo = load_json(lowb_p)
            for vw in ("missing_obs_q", "missing_obs_q_rot"):
                lo_info = d_lo["by_view"][vw]
                v_ent = entry["by_view"][vw]
                merged_b = sorted(set(v_ent["budgets"]) | set(lo_info["budgets"]))
                v_ent["budgets"] = merged_b
                v_ent["metrics"].update(lo_info["metrics"])
                for t, tm in lo_info["by_tier"].items():
                    v_ent["by_tier"].setdefault(t, {}).update(tm)
                if "diag_3d_prob_by_budget" in lo_info:
                    v_ent.setdefault("diag_3d_prob_by_budget", {}).update(lo_info["diag_3d_prob_by_budget"])
                    for t, tp in lo_info["by_tier_3d_prob"].items():
                        v_ent.setdefault("by_tier_3d_prob", {}).setdefault(t, {}).update(tp)
        sim_data[split][tag] = entry

    # 3-seed extra checkpoints (b=512 3-view)
    for tag in ("ec_v4_het_s1", "ec_v4_het_s3", "ec_v4_homo_s1", "ec_v4_homo_s2"):
        d3 = load_json(OUT / "sim_b512_3seed" / f"{tag}_{split}.json")
        entry = {
            "tag": tag,
            "checkpoint": d3["checkpoint"],
            "n_installations": d3["n_installations"],
            "by_view": {},
        }
        for vw in ("full", "missing_obs_q", "missing_obs_q_rot"):
            info = d3["by_view"][vw]
            v_ent = {
                "budgets": list(info["budgets"]),
                "metrics": dict(info["metrics"]),
                "by_tier": dict(info["by_tier"]),
            }
            if "diag_3d_prob_by_budget" in info:
                v_ent["diag_3d_prob_by_budget"] = dict(info["diag_3d_prob_by_budget"])
                v_ent["by_tier_3d_prob"] = dict(info["by_tier_3d_prob"])
            entry["by_view"][vw] = v_ent
        sim_data[split][tag] = entry

# 2. 加载全部 11 个真机结果
real_data = {}
for tag in ALL_11:
    real_data[tag] = load_json(OUT / "real" / f"{tag}_real.json")

# 3. 计算 3-seed 配对统计（Test-ID b=512, Test-OOD b=512, Real Robots）
def paired_stats_sim(split: str):
    out = {}
    for vw in ("full", "missing_obs_q", "missing_obs_q_rot"):
        keys = ["pos_rmse_mm", "G_pos_rmse_mm", "E_pos_rmse_mm", "R_pos_rmse_mm"]
        if vw != "missing_obs_q_rot":
            keys += ["rot_rmse_deg", "G_rot_rmse_deg", "E_rot_rmse_deg", "R_rot_rmse_deg", "cov95_pose6d", "marg6d_nll"]
        vw_out = {}
        for k in keys:
            hv = [sim_data[split][t]["by_view"][vw]["metrics"]["512"][k] for t in HOMO_3]
            tv = [sim_data[split][t]["by_view"][vw]["metrics"]["512"][k] for t in HET_3]
            diffs = [t - h for h, t in zip(hv, tv)]
            dm, dsd = float(np.mean(diffs)), float(np.std(diffs, ddof=1))
            vw_out[k] = {
                "homo_vals": hv, "het_vals": tv,
                "homo_mean": float(np.mean(hv)), "homo_std": float(np.std(hv, ddof=1)),
                "het_mean": float(np.mean(tv)), "het_std": float(np.std(tv, ddof=1)),
                "diff_het_minus_homo": dm,
                "het_wins_lower": int(sum(d < 0 for d in diffs)),
            }
        if vw == "missing_obs_q_rot":
            for pk in ("cov95_pos3d", "marg3d_nll"):
                hv = [sim_data[split][t]["by_view"][vw]["diag_3d_prob_by_budget"]["512"][pk] for t in HOMO_3]
                tv = [sim_data[split][t]["by_view"][vw]["diag_3d_prob_by_budget"]["512"][pk] for t in HET_3]
                vw_out[pk] = {
                    "homo_vals": hv, "het_vals": tv,
                    "homo_mean": float(np.mean(hv)), "homo_std": float(np.std(hv, ddof=1)),
                    "het_mean": float(np.mean(tv)), "het_std": float(np.std(tv, ddof=1)),
                    "diff_het_minus_homo": float(np.mean(tv) - np.mean(hv)),
                }
        out[vw] = vw_out
    return out

def paired_stats_real():
    def _extract(tag):
        r = real_data[tag]
        s512 = r["exp1_total_and_budgets"]["summary_by_budget"]["512"]
        e2 = r["exp2_single_source_diff"]["summary_6_metrics"]
        return {
            "macro_9_pos_mm": s512["macro_9_robots"]["pos_rmse_mm"],
            "mean_12_pos_mm": s512["mean_12_sequences_pos_rmse_mm"],
            "6d_pos_mm": s512["mean_6d_sequences"]["pos_rmse_mm"],
            "6d_rot_deg": s512["mean_6d_sequences"]["rot_rmse_deg"],
            "6d_cov95": s512["mean_6d_sequences"]["cov95_pose6d"],
            "6d_nll": s512["mean_6d_sequences"]["marg6d_nll"],
            "3d_pos_mm": s512["mean_3d_sequences"]["pos_rmse_mm"],
            "3d_cov95": s512["mean_3d_sequences"]["cov95_pos3d"],
            "3d_nll": s512["mean_3d_sequences"]["marg3d_nll"],
            "delta_G_pos_mm": e2["delta_G_pos_rmse_mm"],
            "delta_G_rot_deg": e2["delta_G_rot_rmse_deg"],
            "delta_E_nat_pos_mm": e2["delta_E_pos_rmse_mm_natural"],
            "delta_E_6d_pos_mm": e2["delta_E_pos_rmse_mm_6d_controlled"],
            "delta_E_6d_rot_deg": e2["delta_E_rot_rmse_deg_6d_controlled"],
            "delta_R_pos_mm": e2["delta_R_pos_rmse_mm"],
            "delta_R_rot_deg": e2["delta_R_rot_rmse_deg"],
        }
    hm_list = [_extract(t) for t in HOMO_3]
    ht_list = [_extract(t) for t in HET_3]
    out = {}
    for k in hm_list[0]:
        hv = [x[k] for x in hm_list]
        tv = [x[k] for x in ht_list]
        diffs = [t - h for h, t in zip(hv, tv)]
        out[k] = {
            "homo_vals": hv, "het_vals": tv,
            "homo_mean": float(np.mean(hv)), "homo_std": float(np.std(hv, ddof=1)),
            "het_mean": float(np.mean(tv)), "het_std": float(np.std(tv, ddof=1)),
            "diff_het_minus_homo": float(np.mean(diffs)),
            "het_wins_lower": int(sum(d < 0 for d in diffs)),
        }
    return out

paired_all = {
    "Test-ID": paired_stats_sim("Test-ID"),
    "Test-OOD": paired_stats_sim("Test-OOD"),
    "Real-9Robots": paired_stats_real(),
}

# 4. 写出精简汇总 JSON（供拉取到 V10/reports/v10_formal_test_summary.json）
master = {
    "protocol": "V10 Formal Pre-Registered Full Test Suite (Test-ID 1,060 + Test-OOD 2,400 + 9 Real Robots 12 Seqs); ZERO post-test tuning.",
    "release_commit": "f772a1546e176486d1f1084d23c7b2dc3f430420",
    "primary_7_models": PRIMARY_7,
    "missing_lowb_6_models": LOWB_6,
    "paired_3seed_groups": {"het": HET_3, "homo": HOMO_3},
    "sim_test": sim_data,
    "real_test": real_data,
    "paired_3seed_statistics": paired_all,
}
out_master = OUT / "v10_formal_test_summary.json"
out_master.write_text(json.dumps(master, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"WROTE {out_master} ({out_master.stat().st_size} bytes)")

# =================== 打印关键分析表格 ===================
print("\n=== 1. FULL 7-MODEL SUMMARY ON Test-ID & Test-OOD (b=512, 3 VIEWS) ===")
for split in ("Test-ID", "Test-OOD"):
    print(f"\n--- {split} (b=512) ---")
    for tag in PRIMARY_7:
        bv = sim_data[split][tag]["by_view"]
        mf = bv["full"]["metrics"]["512"]
        mq = bv["missing_obs_q"]["metrics"]["512"]
        m3 = bv["missing_obs_q_rot"]["metrics"]["512"]
        p3 = bv["missing_obs_q_rot"]["diag_3d_prob_by_budget"]["512"]
        print(
            f"  {tag:14s} | full={mf['pos_rmse_mm']:.4f}/{mf['rot_rmse_deg']:.4f}({mf['G_pos_rmse_mm']:.4f}/{mf['E_pos_rmse_mm']:.4f}/{mf['R_pos_rmse_mm']:.4f}) c={mf['cov95_pose6d']:.4f} n={mf['marg6d_nll']:.3f} | "
            f"mq={mq['pos_rmse_mm']:.4f}/{mq['rot_rmse_deg']:.4f}({mq['G_pos_rmse_mm']:.4f}/{mq['E_pos_rmse_mm']:.4f}/{mq['R_pos_rmse_mm']:.4f}) c={mq['cov95_pose6d']:.4f} n={mq['marg6d_nll']:.3f} | "
            f"3d={m3['pos_rmse_mm']:.4f}({m3['G_pos_rmse_mm']:.4f}/{m3['E_pos_rmse_mm']:.4f}/{m3['R_pos_rmse_mm']:.4f}) c3={p3['cov95_pos3d']:.4f} n3={p3['marg3d_nll']:.3f}"
        )

print("\n=== 2. 7-BUDGET POS_RMSE CURVES (full, mq, 3d) & CHALLENGER BEATS CHAMPION CHECK ===")
for split in ("Test-ID", "Test-OOD"):
    for vw in ("full", "missing_obs_q", "missing_obs_q_rot"):
        tags = PRIMARY_7 if vw == "full" else LOWB_6
        print(f"\n--- {split} | {vw} pos_rmse_mm (b=8..512) ---")
        hdr = f"  {'model':14s} | " + " | ".join(f"b={b:<5d}" for b in (8,16,32,64,128,256,512))
        print(hdr)
        for tag in tags:
            ms = sim_data[split][tag]["by_view"][vw]["metrics"]
            vals = " | ".join(f"{ms[str(b)]['pos_rmse_mm']:7.4f}" for b in (8,16,32,64,128,256,512))
            print(f"  {tag:14s} | {vals}")
        # Also print coverage at b=8,16,32,64,512
        print(f"  [Coverage {split} | {vw}]")
        for tag in tags[:4]:
            info = sim_data[split][tag]["by_view"][vw]
            if vw == "missing_obs_q_rot":
                cdict = info["diag_3d_prob_by_budget"]
                vals = " | ".join(f"{cdict[str(b)]['cov95_pos3d']:7.4f}" for b in (8,16,32,64,128,256,512))
            else:
                vals = " | ".join(f"{info['metrics'][str(b)]['cov95_pose6d']:7.4f}" for b in (8,16,32,64,128,256,512))
            print(f"  {tag:14s} | {vals}")

print("\n=== 3. Test-OOD 4-TIER BREAKDOWN (v4-Het vs v4-Homo vs v3-Homo vs PO-ICNP v3, b=512) ===")
for vw in ("full", "missing_obs_q", "missing_obs_q_rot"):
    print(f"\n--- Test-OOD BY_TIER | {vw} (b=512) ---")
    tiers = sorted(sim_data["Test-OOD"]["ec_v4_het_s2"]["by_view"][vw]["by_tier"].keys())
    for t in tiers:
        row_s = []
        for tag in ("ec_v4_het_s2", "ec_v4_homo_s3", "ec_v3_homo", "po_icnp_v3"):
            m = sim_data["Test-OOD"][tag]["by_view"][vw]["by_tier"][t]["512"]
            if vw == "missing_obs_q_rot":
                c = sim_data["Test-OOD"][tag]["by_view"][vw]["by_tier_3d_prob"][t]["512"]["cov95_pos3d"]
            else:
                c = m["cov95_pose6d"]
            row_s.append(f"{tag}={m['pos_rmse_mm']:.4f}(G={m['G_pos_rmse_mm']:.3f},c={c:.3f})")
        print(f"  {t:26s}: " + " | ".join(row_s))

print("\n=== 4. REAL-ROBOT PER-SEQUENCE EXP1 (b=512) & EXP2 DEEP DIAGNOSTIC (delta_G / delta_E / delta_R) ===")
seq_names = list(real_data["ec_v4_het_s2"]["exp1_total_and_budgets"]["per_sequence"].keys())
print("\n--- REAL EXP1 PER-SEQUENCE pos_rmse_mm (b=512/b_max) ---")
print(f"  {'sequence':26s} {'N':>4s} | " + " | ".join(f"{t[:10]:>10s}" for t in PRIMARY_7))
for sn in seq_names:
    n_s = real_data["ec_v4_het_s2"]["exp1_total_and_budgets"]["per_sequence"][sn]["n_samples"]
    vals = " | ".join(f"{real_data[t]['exp1_total_and_budgets']['per_sequence'][sn]['by_budget']['512']['pos_rmse_mm']:10.4f}" for t in PRIMARY_7)
    print(f"  {sn:26s} {n_s:4d} | {vals}")

print("\n--- REAL EXP1 MACRO-9 BY BUDGET (b=8..512) ---")
print(f"  {'model':14s} | " + " | ".join(f"b={b:<5d}" for b in (8,16,32,64,128,256,512)))
for tag in PRIMARY_7:
    sb = real_data[tag]["exp1_total_and_budgets"]["summary_by_budget"]
    vals = " | ".join(f"{sb[str(b)]['macro_9_robots']['pos_rmse_mm']:7.4f}" for b in (8,16,32,64,128,256,512))
    print(f"  {tag:14s} | {vals}")

print("\n--- REAL EXP2 PER-SEQUENCE delta_R_pos_rmse_mm DIAGNOSTIC ---")
print(f"  {'sequence':26s} | " + " | ".join(f"{t[:10]:>10s}" for t in PRIMARY_7))
for sn in seq_names:
    vals = " | ".join(f"{real_data[t]['exp2_single_source_diff']['delta_R_by_sequence'][sn]['delta_R_pos_rmse_mm']:10.4f}" for t in PRIMARY_7)
    print(f"  {sn:26s} | {vals}")

print("\n--- REAL EXP2 PER-SEQUENCE delta_G_pos_rmse_mm ---")
print(f"  {'sequence':26s} | " + " | ".join(f"{t[:10]:>10s}" for t in PRIMARY_7))
for sn in seq_names:
    vals = " | ".join(f"{real_data[t]['exp2_single_source_diff']['delta_G_by_sequence'][sn]['delta_G_pos_rmse_mm']:10.4f}" for t in PRIMARY_7)
    print(f"  {sn:26s} | {vals}")

print("\n--- REAL EXP2 NATURAL MULTILOAD delta_E (KR300 SW1/SW2 & UNIMORE KR210) ---")
for sn in ("KR300_SW1", "KR300_SW2", "Ext_KUKA_Romano_3Load"):
    npairs = real_data["ec_v4_het_s2"]["exp2_single_source_diff"]["delta_E_natural_multiload"][sn]["n_pairs"]
    trms = real_data["ec_v4_het_s2"]["exp2_single_source_diff"]["delta_E_natural_multiload"][sn]["true_delta_E_rms_mm"]
    vals = " | ".join(f"{t[:10]}={real_data[t]['exp2_single_source_diff']['delta_E_natural_multiload'][sn]['delta_E_pos_rmse_mm']:.4f}" for t in PRIMARY_7)
    print(f"  {sn:22s} (pairs={npairs:3d}, rms={trms:.3f}mm): {vals}")

print("\n=== 5. PAIRED 3-SEED STATS (v4-Het vs v4-Homo) ON Test-ID, Test-OOD, REAL ===")
for sp in ("Test-ID", "Test-OOD"):
    print(f"\n--- 3-Seed {sp} ---")
    for vw in ("full", "missing_obs_q", "missing_obs_q_rot"):
        st = paired_all[sp][vw]
        for k in ("pos_rmse_mm", "G_pos_rmse_mm", "E_pos_rmse_mm", "R_pos_rmse_mm"):
            x = st[k]
            print(f"  {vw:17s} {k:14s}: Homo={x['homo_mean']:.4f}±{x['homo_std']:.4f} | Het={x['het_mean']:.4f}±{x['het_std']:.4f} | Δ={x['diff_het_minus_homo']:+.4f} (Het wins {x['het_wins_lower']}/3)")
        ck = "cov95_pos3d" if vw == "missing_obs_q_rot" else "cov95_pose6d"
        nk = "marg3d_nll" if vw == "missing_obs_q_rot" else "marg6d_nll"
        for k in (ck, nk):
            x = st[k]
            print(f"  {vw:17s} {k:14s}: Homo={x['homo_mean']:.4f}±{x['homo_std']:.4f} | Het={x['het_mean']:.4f}±{x['het_std']:.4f} | Δ={x['diff_het_minus_homo']:+.4f}")

print("\n--- 3-Seed Real-9Robots ---")
for k, x in paired_all["Real-9Robots"].items():
    print(f"  {k:22s}: Homo={x['homo_mean']:.4f}±{x['homo_std']:.4f} | Het={x['het_mean']:.4f}±{x['het_std']:.4f} | Δ={x['diff_het_minus_homo']:+.4f} (Het wins {x['het_wins_lower']}/3)")
PY
