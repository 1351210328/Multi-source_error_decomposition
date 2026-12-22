import json
from pathlib import Path

ROOT = Path(r"e:\1\MyPaper\第二项工作\项目代码")
S = json.loads((ROOT / "V10/reports/v10_sota_comparison_summary.json").read_text(encoding="utf-8"))
F = json.loads((ROOT / "V10/reports/v10_formal_test_summary.json").read_text(encoding="utf-8"))

ALL_TAGS = [S["champion_tag"]] + S["sota_tags"]
SOTA_TAGS = S["sota_tags"]

print("=== 0. CROSS-CHECK CHAMPION VS FORMAL TEST SUMMARY ===")
print("  Formal top-level keys:", list(F.keys()))
for sp in ("Test-ID", "Test-OOD"):
    for vw in ("full", "missing_obs_q", "missing_obs_q_rot"):
        a = S["macro_sim"][sp]["champion_ec_v4_het"]["by_view"][vw]["metrics"]["512"]["pos_rmse_mm"]
        b = F["sim_std"][f"ec_v4_het_s2_{sp}"]["by_view"][vw]["metrics"]["512"]["pos_rmse_mm"] if "sim_std" in F else float("nan")
        print(f"  {sp:8s} {vw:18s}: new={a:.6f} vs formal={b:.6f} diff={abs(a-b):.2e}")

print("\n=== 1. TUNED CLASSICAL CONFIGS & META VAL-2120 SUMMARIES ===")
print("Classical tuned kwargs:", json.dumps(S["classical_tuned_configs"], indent=2))
print("Classical Val-2120 scores:", json.dumps(S["classical_val_2120_scores"], indent=2))
for m, info in S["meta_train_summaries"].items():
    mf = info["full_val_2120_metrics"]["full"]["pos_rmse_mm"]
    mq = info["full_val_2120_metrics"]["missing_obs_q"]["pos_rmse_mm"]
    m3 = info["full_val_2120_metrics"]["missing_obs_q_rot"]["pos_rmse_mm"]
    print(f"  META {m:15s}: params={info['n_params']:8d} lr={info['lr']} best_ep={info['best_epoch']:2d}/{info['epochs']} val2120_score={info['full_val_2120_selection_score']:.4f} | full={mf:.4f} mq={mq:.4f} 3d={m3:.4f}")

print("\n=== 2. TEST-ID & TEST-OOD (b=512, 3 VIEWS) ===")
for sp in ("Test-ID", "Test-OOD"):
    print(f"\n--- {sp} (full / mq / 3d @ b=512) ---")
    for t in ALL_TAGS:
        bv = S["macro_sim"][sp][t]["by_view"]
        mf = bv["full"]["metrics"]["512"]
        mq = bv["missing_obs_q"]["metrics"]["512"]
        m3 = bv["missing_obs_q_rot"]["metrics"]["512"]
        p3 = bv["missing_obs_q_rot"]["diag_3d_prob_by_budget"]["512"]
        print(
            f"  {t:20s} | full: pos={mf['pos_rmse_mm']:.4f} rot={mf['rot_rmse_deg']:.4f} G/E/R={mf['G_pos_rmse_mm']:.4f}/{mf['E_pos_rmse_mm']:.4f}/{mf['R_pos_rmse_mm']:.4f} cov={mf['cov95_pose6d']:.4f} nll={mf['marg6d_nll']:.3f}"
            f" | mq: pos={mq['pos_rmse_mm']:.4f} cov={mq['cov95_pose6d']:.4f} nll={mq['marg6d_nll']:.3f}"
            f" | 3d: pos={m3['pos_rmse_mm']:.4f} G/E/R={m3['G_pos_rmse_mm']:.4f}/{m3['E_pos_rmse_mm']:.4f}/{m3['R_pos_rmse_mm']:.4f} cov3={p3['cov95_pos3d']:.4f} nll3={p3['marg3d_nll']:.3f}"
        )

print("\n=== 3. SAMPLE EFFICIENCY CURVES (full, b=8..512) ===")
for sp in ("Test-ID", "Test-OOD"):
    print(f"\n--- {sp} full pos_rmse_mm across budgets ---")
    for t in ALL_TAGS:
        ms = S["macro_sim"][sp][t]["by_view"]["full"]["metrics"]
        vals = " | ".join(f"{ms[str(b)]['pos_rmse_mm']:.4f}" for b in (8, 16, 32, 64, 128, 256, 512))
        print(f"  {t:20s}: {vals}")

print("\n=== 4. 9 REAL ROBOTS (EXP 1 & EXP 2 + PLAN 1 OP-A) ===")
print("--- Exp 1 (b=8..512 macro_9_robots pos_rmse_mm + b=512 6D & 3D) ---")
for t in ALL_TAGS:
    r = S["macro_real"][t]
    sb = r["exp1_summary_by_budget"]
    b512 = sb["512"]
    curve = " ".join(f"{sb[str(b)]['macro_9_robots']['pos_rmse_mm']:.4f}" for b in (8, 16, 32, 64, 128, 256, 512))
    m6 = b512["mean_6d_sequences"]
    m3 = b512["mean_3d_sequences"]
    print(
        f"  {t:20s} | b8..512: [{curve}] | 6D: pos={m6['pos_rmse_mm']:.4f} rot={m6['rot_rmse_deg']:.4f} cov={m6['cov95_pose6d']:.4f} nll={m6['marg6d_nll']:.3f}"
        f" | 3D: pos={m3['pos_rmse_mm']:.4f} cov3={m3['cov95_pos3d']:.4f} nll3={m3['marg3d_nll']:.3f}"
    )

print("\n--- Exp 2 (6 diff metrics + Plan 1 Op-A Natural R) ---")
for t in ALL_TAGS:
    r = S["macro_real"][t]
    e6 = r["exp2_summary_6_metrics"]
    nr = r["exp2_summary_natural_R"]
    print(
        f"  {t:20s} | dG={e6['delta_G_pos_rmse_mm']:.4f}/{e6['delta_G_rot_rmse_deg']:.4f} "
        f"dE_nat={e6['delta_E_pos_rmse_mm_natural']:.4f} dE_6d={e6['delta_E_pos_rmse_mm_6d_controlled']:.4f}/{e6['delta_E_rot_rmse_deg_6d_controlled']:.4f} "
        f"dR_opB={e6['delta_R_pos_rmse_mm']:.4f} | OpA: full={nr['nat_R_full_ger_mm']:.4f} gain={nr['nat_R_gain_over_ref_ge_mm']:+.4f} orthR2={nr['nat_R_obj_orth_r2']:+.4f} corr={nr['nat_R_obj_orth_corr']:+.4f} leak={nr['nat_R_load_leak_rms_mm']:.1e} rep={nr['nat_R_repeatable_err_mm']:.4f}"
    )

print("\n=== 5. LATENCY (b=512, ms) ===")
for t, row in S["latency"]["results"].items():
    c = row["cpu_1thread"]
    g = row.get("gpu")
    g_str = f"GPU full={g['full_b512']['mean_ms']:.1f}±{g['full_b512']['std_ms']:.1f} 3d={g['3d_b512']['mean_ms']:.1f}±{g['3d_b512']['std_ms']:.1f}" if g else "CPU-only"
    print(f"  {t:20s} | CPU1 full={c['full_b512']['mean_ms']:6.1f}±{c['full_b512']['std_ms']:4.1f} 3d={c['3d_b512']['mean_ms']:6.1f}±{c['3d_b512']['std_ms']:4.1f} | {g_str}")

print("\n=== 6. 95% CI STATISTICAL SIGNIFICANCE HIGHLIGHTS (vs Champion EC-NREML v4-Het) ===")
def show_sig(title, d):
    print(f"\n  [{title}]")
    for st in SOTA_TAGS:
        r = d[st]
        print(
            f"    vs {st:18s}: gain={r['mean_gain']:+.4f} ({r['rel_gain_pct']:+6.1f}%) "
            f"CI95=[{r['ci95_lo']:+.4f}, {r['ci95_hi']:+.4f}] "
            f"p_w_holm={r['p_wilcoxon_holm']:.2e} ({r['stars_holm']:3s}) p_t_holm={r['p_ttest_holm']:.2e} "
            f"dz={r['cohens_dz']:+.2f} win={r['wins']}/{r['n_pairs']} ({100*r['win_rate']:.1f}% [{100*r['win_rate_ci95_lo']:.1f},{100*r['win_rate_ci95_hi']:.1f}])"
        )

sig_sim = S["significance_95"]["sim"]
for sp in ("Test-ID", "Test-OOD"):
    for key_lbl, mk in [
        ("full_b512", "pos_rmse_mm"),
        ("full_b512", "G_pos_rmse_mm"),
        ("full_b512", "E_pos_rmse_mm"),
        ("full_b512", "R_pos_rmse_mm"),
        ("full_b512", "marg6d_nll"),
        ("missing_obs_q_b512", "pos_rmse_mm"),
        ("missing_obs_q_rot_b512", "pos_rmse_mm"),
        ("missing_obs_q_rot_b512", "marg3d_nll"),
    ]:
        show_sig(f"{sp} {key_lbl} {mk} (per_installation)", sig_sim[sp][key_lbl]["per_installation"][mk])
        show_sig(f"{sp} {key_lbl} {mk} (per_model)", sig_sim[sp][key_lbl]["per_model"][mk])

sig_real = S["significance_95"]["real"]
show_sig("Real Exp1 b=512 ALL pos (per_fold N=60)", sig_real["exp1"]["all_pos_b512"]["per_fold_n60"])
show_sig("Real Exp1 b=512 ALL pos (per_sequence N=12)", sig_real["exp1"]["all_pos_b512"]["per_sequence_n12"])
show_sig("Real Exp1 b=512 ALL pos (per_robot N=9)", sig_real["exp1"]["all_pos_b512"]["per_robot_n9"])
show_sig("Real Exp1 b=8 ALL pos (per_fold N=60)", sig_real["exp1"]["all_pos_b8"]["per_fold_n60"])
show_sig("Real Exp1 b=32 ALL pos (per_fold N=60)", sig_real["exp1"]["all_pos_b32"]["per_fold_n60"])
show_sig("Real Exp1 b=128 ALL pos (per_fold N=60)", sig_real["exp1"]["all_pos_b128"]["per_fold_n60"])
show_sig("Real Exp1 b=512 6D pos (per_fold N=15)", sig_real["exp1"]["6d_pos_rmse_mm_b512_per_fold_n15"])
show_sig("Real Exp1 b=512 3D pos (per_fold N=45)", sig_real["exp1"]["3d_pos_rmse_mm_b512"]["per_fold_n45"])
show_sig("Real Exp1 b=512 3D pos (per_robot N=8)", sig_real["exp1"]["3d_pos_rmse_mm_b512"]["per_robot_n8"])
show_sig("Real Exp2 delta_G pos (per_sequence N=12)", sig_real["exp2"]["delta_G_pos_rmse_mm"]["per_sequence_n12"])
show_sig("Real Exp2 delta_R opB pos (per_sequence N=12)", sig_real["exp2"]["delta_R_pos_rmse_mm"]["per_sequence_n12"])
show_sig("Real Exp2 Op-A Natural R full_ger (per_sequence N=12)", sig_real["exp2"]["rmse_model_ger_full_mm"]["per_sequence_n12"])
show_sig("Real Exp2 Op-A Natural R gain_over_ref_ge (per_sequence N=12)", sig_real["exp2"]["r_net_gain_over_ref_ge_mm"]["per_sequence_n12"])
show_sig("Real Exp2 Op-A Natural R obj_orth_r2 (per_sequence N=12)", sig_real["exp2"]["obj_orth_r2"]["per_sequence_n12"])
