#!/usr/bin/env bash
set -euo pipefail

SHA="5f2bc0662b99336f29e6de2c7676bb1fc0f84e71"
ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
CODE="${ROOT}/code/releases/${SHA}"
DATA="${ROOT}/datasets/ger_v10_formal_b4605a65"
REPORT="${ROOT}/reports/ger_v10_formal_b4605a65"
CHAMP_SRC="${ROOT}/experiments/v10_rigorous_multiseed_5f2bc066/C2_m160_het_s2"
CHAMP_DST="${ROOT}/experiments/v10_selected_champion"
CHAMP_R3_ARC="${ROOT}/experiments/v10_selected_champion_r3_archive"
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"

if [ -d "${CHAMP_DST}" ] && [ ! -d "${CHAMP_R3_ARC}" ] && [ -f "${CHAMP_DST}/ec_nreml_v3_homo_best_val.pt" ]; then
    cp -a "${CHAMP_DST}" "${CHAMP_R3_ARC}"
    echo "[ARCHIVED] Previous R3 champion archived to ${CHAMP_R3_ARC}"
fi

mkdir -p "${CHAMP_DST}"
rm -f "${CHAMP_DST}/ec_nreml_v3_homo_best_val.pt"
cp -f "${CHAMP_SRC}/best_val.pt" "${CHAMP_DST}/ec_nreml_v4_het_m160_best_val.pt"
cp -f "${CHAMP_SRC}/validation_full_2120.json" "${CHAMP_DST}/validation_full_2120.json"
cp -f "${CHAMP_SRC}/run_summary.json" "${CHAMP_DST}/run_summary.json"

OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 "${PY}" - <<'PYEOF'
import json, math, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch

ROOT = Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition")
SHA = "5f2bc0662b99336f29e6de2c7676bb1fc0f84e71"
CODE = ROOT / f"code/releases/{SHA}"
DATA = ROOT / "datasets/ger_v10_formal_b4605a65"
REPORT = ROOT / "reports/ger_v10_formal_b4605a65"
CHAMP_DST = ROOT / "experiments/v10_selected_champion"
sys.path.insert(0, str(CODE))

from V10.src.dataset.loader import (
    ProductionV10, SIM_BUDGETS_V10, VALID_VIEWS_V10,
    build_request_v10, load_obs_q_grid_v10, to_legacy_episode_view_v10
)
from V10.src.io.verification import (
    run_io_contract_verification_suite_v10,
    verify_blacklist_isolation,
    verify_causal_load_invariance,
    verify_geometric_shift_equivariance,
    verify_scale_equivariance,
)
from V10.src.models.quotient_base import QuotientPredictorV10
from V10.src.models.registry import load_v10_checkpoint
from V10.src.models.trainer_v10 import (
    _init_dp_worker_v10, _select_stratified_val_subset, evaluate_validation_mp_v10
)

ckpt_path = CHAMP_DST / "ec_nreml_v4_het_m160_best_val.pt"
raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
model_kwargs = dict(raw_ckpt.get("model_kwargs") or {})
model, ck_meta = load_v10_checkpoint(ckpt_path, device="cpu")
predictor = QuotientPredictorV10(model, device="cpu")

ds = ProductionV10(DATA, manifest_path=CODE / "configs/split_manifest_v6.json", report_dir=REPORT)
val_recs_all = ds.records("Validation")

# 1. 在真实 Validation 分片上对【训练后 EC-NREML v4-Het 冠军权重】执行完整 5 项物理契约与隔离验收（三视图全测）
rec0 = val_recs_all[0]
grid0 = ds.grid(rec0, observations=True)
ep0 = ds.episodes(rec0, grid0, repeats=1)[0]
oq_grid0 = load_obs_q_grid_v10(ds.root, rec0)
triples = ep0.support[:128]
obs_q_sup = oq_grid0[triples[:, 0], triples[:, 1], triples[:, 2]].copy()

trained_contract_audit = {}
req_full_v10 = build_request_v10(
    list(ep0.public_requests(to_legacy_episode_view_v10("full"), rec0.directory, budgets=(128,)))[0],
    view="full",
    obs_q_sup=obs_q_sup,
)
rep_full = run_io_contract_verification_suite_v10(
    predictor,
    req_full_v10,
    neural_modules=model.neural_modules(),
    alphas=(0.1, 3.7, 15.0),
    scale_rtol=1e-4,
    shift_rtol=1e-4,
)
assert all(bool(v["passed"]) for v in rep_full.values()), f"Trained champion failed full contract: {rep_full}"
trained_contract_audit["full"] = {
    "all_passed": True,
    "scale_max_rel_err": float(rep_full["2_scale_equivariance"]["max_rel_err"]),
    "shift_dg_rel_err": float(rep_full["3_geometric_shift_equivariance"]["dg_rel_err"]),
    "q0_shift_dg_rel_err": float(rep_full["3_geometric_shift_equivariance"].get("q0_dg_rel_err", 0.0)),
    "load_G_leak": float(rep_full["4_causal_load_invariance"]["g_load_leak"]),
    "load_R_leak": float(rep_full["4_causal_load_invariance"]["r_load_leak"]),
}
for vw in ("missing_obs_q", "missing_obs_q_rot"):
    req_vw = build_request_v10(
        list(ep0.public_requests(to_legacy_episode_view_v10(vw), rec0.directory, budgets=(128,)))[0],
        view=vw,
        obs_q_sup=None,
    )
    rb = verify_blacklist_isolation(req_vw, neural_modules=model.neural_modules())
    rs = verify_scale_equivariance(predictor, req_vw, alphas=(0.1, 3.7, 15.0), rtol=1e-4)
    rg = verify_geometric_shift_equivariance(predictor, req_vw, rtol=1e-4)
    rl = verify_causal_load_invariance(predictor, req_vw)
    assert rb["passed"] and rs["passed"] and rg["passed"] and rl["passed"], f"Failed {vw}: {rb} {rs} {rg} {rl}"
    trained_contract_audit[vw] = {
        "all_passed": True,
        "scale_max_rel_err": float(rs["max_rel_err"]),
        "shift_dg_rel_err": float(rg["dg_rel_err"]),
        "load_G_leak": float(rl["g_load_leak"]),
        "load_R_leak": float(rl["r_load_leak"]),
    }
print("TRAINED CHAMPION CONTRACT AUDIT:", json.dumps(trained_contract_audit, ensure_ascii=False), flush=True)

# 2. 严格在 Validation 分层子集（53 机型 × 4 台 = 212 台）上评估 7 档预算学习曲线（b=8..512，绝不触碰 Test！）
val_212 = _select_stratified_val_subset(val_recs_all, per_model=4)
budget_curve = {}
with ProcessPoolExecutor(
    max_workers=32,
    initializer=_init_dp_worker_v10,
    initargs=(str(DATA), str(CODE / "configs/split_manifest_v6.json"), str(REPORT), "ec_nreml", model_kwargs),
) as pool:
    for idx, b in enumerate(SIM_BUDGETS_V10):
        res_b = evaluate_validation_mp_v10(model, pool, idx + 1, val_212, views=VALID_VIEWS_V10, budget=int(b))
        budget_curve[str(b)] = {
            "selection_score": float(res_b["selection_score"]),
            "full": res_b["by_view"]["full"]["metrics"][str(b)],
            "missing_obs_q": res_b["by_view"]["missing_obs_q"]["metrics"][str(b)],
            "missing_obs_q_rot": res_b["by_view"]["missing_obs_q_rot"]["metrics"][str(b)],
            "diag_3d_prob": res_b["by_view"]["missing_obs_q_rot"].get("diag_3d_prob"),
        }
        print(
            f"VAL-212 b={b:3d} score={res_b['selection_score']:+.4f} | "
            f"full={budget_curve[str(b)]['full']['pos_rmse_mm']:.4f}mm "
            f"mq={budget_curve[str(b)]['missing_obs_q']['pos_rmse_mm']:.4f}mm "
            f"3d={budget_curve[str(b)]['missing_obs_q_rot']['pos_rmse_mm']:.4f}mm",
            flush=True,
        )

# 3. 汇总全部历史轮次 + 本次严谨实验全套结果（Batch-1 肘部法 / Zero-Retrain Full-Rank / Batch-2 严格单因素消融 / Batch-3 3-Seed 统计裁决）
def _pack_summary(exp_dir: Path, name: str, include_curve: bool = False):
    sp = exp_dir / name / "run_summary.json"
    vp = exp_dir / name / "validation_full_2120.json"
    d = json.loads(sp.read_text(encoding="utf-8"))
    v = json.loads(vp.read_text(encoding="utf-8"))
    item = {
        "name": name,
        "route": d["route"],
        "n_params": d["n_params"],
        "model_kwargs": d["model_kwargs"],
        "seed": d.get("seed", 20261220),
        "epochs": d["epochs"],
        "episodes_per_epoch": d["episodes_per_epoch"],
        "lr": d.get("lr"),
        "weight_decay": d.get("weight_decay"),
        "grad_clip": d.get("grad_clip"),
        "warmup_ratio": d.get("warmup_ratio"),
        "min_lr_ratio": d.get("min_lr_ratio"),
        "best_epoch": d["best_epoch"],
        "ep0_val_fast_score": d["history"][0]["val_fast_selection_score"],
        "best_val_fast_score": d.get("best_val_fast_score"),
        "full_val_candidates": d.get("full_val_candidates"),
        "full_val_2120_selection_score": d["full_val_2120_selection_score"],
        "full_val_2120_metrics": d["full_val_2120_metrics"],
        "full_val_2120_3d_prob": d.get("full_val_2120_3d_prob"),
        "by_tier": {vw: v["by_view"][vw]["by_tier"] for vw in VALID_VIEWS_V10},
    }
    if include_curve:
        curve = []
        for h in d["history"]:
            tl = h.get("train_loss")
            if isinstance(tl, dict):
                tl_val = tl.get("loss", tl.get("total", tl.get("tot")))
                tl_val = None if tl_val is None else float(tl_val)
            else:
                tl_val = None if tl is None else float(tl)
            curve.append(
                {
                    "epoch": int(h["epoch"]),
                    "val_fast_selection_score": float(h["val_fast_selection_score"]),
                    "train_loss": tl_val,
                }
            )
        item["val_fast_curve"] = curve
    return item

r1_dir = ROOT / "experiments/v10_round1_1915feae"
r2_dir = ROOT / "experiments/v10_round2_f837a8ba"
r3_dir = ROOT / "experiments/v10_round3_3cee1d76"
b1_dir = ROOT / "experiments/v10_rigorous_elbow_5f2bc066"
b2_dir = ROOT / "experiments/v10_rigorous_ablation_5f2bc066"
b3_dir = ROOT / "experiments/v10_rigorous_multiseed_5f2bc066"

# Zero-retrain full-rank landmark Pareto results (from eval_m120ckpt_fullrank)
fullrank_dir = b2_dir / "eval_m120ckpt_fullrank"
zero_retrain_pareto = {}
if fullrank_dir.exists():
    for fp in sorted(fullrank_dir.glob("*.json")):
        zero_retrain_pareto[fp.stem] = json.loads(fp.read_text(encoding="utf-8"))

# Batch-3 paired 3-seed stats
homo_runs = [
    _pack_summary(b2_dir, "B2_ec_m160_d80", include_curve=True),
    _pack_summary(b3_dir, "C1_m160_homo_s2", include_curve=True),
    _pack_summary(b3_dir, "C1_m160_homo_s3", include_curve=True),
]
het_runs = [
    _pack_summary(b3_dir, "C2_m160_het_s1", include_curve=True),
    _pack_summary(b3_dir, "C2_m160_het_s2", include_curve=True),
    _pack_summary(b3_dir, "C2_m160_het_s3", include_curve=True),
]
hs = [r["full_val_2120_selection_score"] for r in homo_runs]
ts = [r["full_val_2120_selection_score"] for r in het_runs]
diffs = [t - h for h, t in zip(hs, ts)]
dm, dsd = float(np.mean(diffs)), float(np.std(diffs, ddof=1))
paired_stats = {
    "seeds": [20261220, 20261224, 20261230],
    "homo_scores": hs,
    "het_scores": ts,
    "homo_mean": float(np.mean(hs)),
    "homo_std": float(np.std(hs, ddof=1)),
    "het_mean": float(np.mean(ts)),
    "het_std": float(np.std(ts, ddof=1)),
    "paired_diff_het_minus_homo_mean": dm,
    "paired_diff_het_minus_homo_std": dsd,
    "paired_t_stat": float(dm / (dsd / math.sqrt(3))) if dsd > 0 else float("inf"),
    "het_win_count": int(sum(d < 0 for d in diffs)),
    "by_view_mean_std": {},
}
for vw in VALID_VIEWS_V10:
    keys = ["pos_rmse_mm", "G_pos_rmse_mm", "E_pos_rmse_mm", "R_pos_rmse_mm"]
    if vw != "missing_obs_q_rot":
        keys += ["rot_rmse_deg", "G_rot_rmse_deg", "E_rot_rmse_deg", "R_rot_rmse_deg", "cov95_pose6d", "marg6d_nll"]
    vw_stat = {}
    for k in keys:
        hv = [r["full_val_2120_metrics"][vw][k] for r in homo_runs]
        tv = [r["full_val_2120_metrics"][vw][k] for r in het_runs]
        vw_stat[k] = {
            "homo_mean": float(np.mean(hv)),
            "homo_std": float(np.std(hv, ddof=1)),
            "het_mean": float(np.mean(tv)),
            "het_std": float(np.std(tv, ddof=1)),
            "diff_het_minus_homo": float(np.mean(tv) - np.mean(hv)),
        }
    if vw == "missing_obs_q_rot":
        for pk in ("cov95_pos3d", "marg3d_nll"):
            hv = [r["full_val_2120_3d_prob"][pk] for r in homo_runs]
            tv = [r["full_val_2120_3d_prob"][pk] for r in het_runs]
            vw_stat[pk] = {
                "homo_mean": float(np.mean(hv)),
                "homo_std": float(np.std(hv, ddof=1)),
                "het_mean": float(np.mean(tv)),
                "het_std": float(np.std(tv, ddof=1)),
                "diff_het_minus_homo": float(np.mean(tv) - np.mean(hv)),
            }
    paired_stats["by_view_mean_std"][vw] = vw_stat

champ_run = het_runs[1]  # C2_m160_het_s2 (ep=12, score=-0.006759)

master = {
    "protocol_boundary": "STRICTLY Train (7,420) & Validation (2,120) ONLY; ZERO Test-ID / Test-OOD / Real-Robot access.",
    "dataset_dir": str(DATA),
    "selected_champion": {
        "name": "EC-NREML v4-Het (Operator-Valued Adjoint-Pushforward Deep Kernel REML, M=160, d=80, Heteroscedastic)",
        "route": "ec_nreml",
        "source_experiment": "v10_rigorous_multiseed_5f2bc066/C2_m160_het_s2",
        "seed": 20261224,
        "best_epoch": champ_run["best_epoch"],
        "model_kwargs": model_kwargs,
        "train_hyperparams": {
            "epochs": 16,
            "episodes_per_epoch": 7420,
            "accum_steps": 20,
            "lr": 7.5e-4,
            "weight_decay": 2.5e-4,
            "grad_clip": 1.5,
            "warmup_ratio": 0.08,
            "min_lr_ratio": 0.02,
            "top_k_full_val": 2,
        },
        "checkpoint_server_path": str(ckpt_path),
        "runner_up_homo_checkpoint_server_path": str(b3_dir / "C1_m160_homo_s3/best_val.pt"),
        "release_commit": SHA,
        "active_params": int(model.count_parameters()),
        "total_params": int(model.count_parameters()),
        "official_full_2120_validation_score": champ_run["full_val_2120_selection_score"],
        "three_seed_mean_std_score": f"{paired_stats['het_mean']:+.6f} ± {paired_stats['het_std']:.6f}",
        "full_val_2120_metrics": champ_run["full_val_2120_metrics"],
        "full_val_2120_3d_prob": champ_run["full_val_2120_3d_prob"],
        "by_tier": champ_run["by_tier"],
        "trained_weights_contract_audit": trained_contract_audit,
        "validation_212_multi_budget_curve": budget_curve,
    },
    "round1_v1": {r: _pack_summary(r1_dir, r) for r in ("ec_nreml", "js_pno", "po_icnp", "se_pddeq", "pfg_vnp")},
    "round2_v2": {r: _pack_summary(r2_dir, r) for r in ("ec_nreml", "po_icnp", "js_pno", "pfg_vnp", "se_pddeq")},
    "round3_v3_and_ablations": {
        n: _pack_summary(r3_dir, n)
        for n in ("abl_ec_no_het", "ec_nreml_v3", "abl_ec_no_dkl", "abl_ec_no_adjoint", "pfg_vnp_v2_clean")
    },
    "batch1_20ep_elbow_and_tuned_routes": {
        n: _pack_summary(b1_dir, n, include_curve=True)
        for n in ("ec_base_20ep", "ec_tuned_m80_gat3", "ec_tuned_m120_d80", "po_icnp_v3_tuned", "js_pno_v3_tuned")
    },
    "zero_retrain_fullrank_landmark_pareto": zero_retrain_pareto,
    "batch2_strict_single_factor_ablations_and_m160": {
        n: _pack_summary(b2_dir, n, include_curve=True)
        for n in (
            "A1_m120_no_adjoint",
            "A2_m120_no_full_spec",
            "A3_m120_no_mr_h34",
            "A4_m120_no_dkl",
            "A5_m120_with_het",
            "A6_m40_same_anchor",
            "B2_ec_m160_d80",
        )
    },
    "batch3_paired_3seed_m160_homo_vs_het": {
        "homo_runs": {r["name"]: r for r in homo_runs},
        "het_runs": {r["name"]: r for r in het_runs},
        "paired_statistics": paired_stats,
    },
}

out_json = CHAMP_DST / "v10_validation_model_selection_summary.json"
out_json.write_text(json.dumps(master, ensure_ascii=False, indent=2), encoding="utf-8")
manifest_json = CHAMP_DST / "champion_manifest.json"
manifest_json.write_text(
    json.dumps(
        {
            "champion_name": master["selected_champion"]["name"],
            "checkpoint": str(ckpt_path),
            "source_experiment": master["selected_champion"]["source_experiment"],
            "seed": 20261224,
            "best_epoch": champ_run["best_epoch"],
            "official_full_2120_validation_score": champ_run["full_val_2120_selection_score"],
            "three_seed_paired_verdict": {
                "homo_mean_std": [paired_stats["homo_mean"], paired_stats["homo_std"]],
                "het_mean_std": [paired_stats["het_mean"], paired_stats["het_std"]],
                "het_wins": f"{paired_stats['het_win_count']}/3",
            },
            "protocol_boundary": master["protocol_boundary"],
            "trained_contract_all_passed": all(v["all_passed"] for v in trained_contract_audit.values()),
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)
print("WROTE MASTER SUMMARY:", out_json, "bytes=", out_json.stat().st_size, flush=True)
PYEOF
