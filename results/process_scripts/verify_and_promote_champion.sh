#!/usr/bin/env bash
set -euo pipefail

SHA="d200bd0d43bfed53c51a765f53064a4cb5bb6c84"
ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
CODE="${ROOT}/code/releases/${SHA}"
DATA="${ROOT}/datasets/ger_v10_formal_b4605a65"
REPORT="${ROOT}/reports/ger_v10_formal_b4605a65"
CHAMP_SRC="${ROOT}/experiments/v10_round3_3cee1d76/abl_ec_no_het"
CHAMP_DST="${ROOT}/experiments/v10_selected_champion"
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"

mkdir -p "${CHAMP_DST}"
cp -f "${CHAMP_SRC}/best_val.pt" "${CHAMP_DST}/ec_nreml_v3_homo_best_val.pt"
cp -f "${CHAMP_SRC}/validation_full_2120.json" "${CHAMP_DST}/validation_full_2120.json"
cp -f "${CHAMP_SRC}/run_summary.json" "${CHAMP_DST}/run_summary.json"

OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 "${PY}" - <<'PYEOF'
import json, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch

ROOT = Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition")
CODE = ROOT / "code/releases/d200bd0d43bfed53c51a765f53064a4cb5bb6c84"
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

ckpt_path = CHAMP_DST / "ec_nreml_v3_homo_best_val.pt"
raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
model_kwargs = dict(raw_ckpt.get("model_kwargs") or {})
model, ck_meta = load_v10_checkpoint(ckpt_path, device="cpu")
predictor = QuotientPredictorV10(model, device="cpu")

ds = ProductionV10(DATA, manifest_path=CODE / "configs/split_manifest_v6.json", report_dir=REPORT)
val_recs_all = ds.records("Validation")

# 1. 在真实 Validation 分片上对【训练后冠军权重】执行完整 5 项物理契约与隔离验收（三视图全测）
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
    "scale_max_rel_err": rep_full["2_scale_equivariance"]["max_rel_err"],
    "shift_dg_rel_err": rep_full["3_geometric_shift_equivariance"]["dg_rel_err"],
    "q0_shift_dg_rel_err": rep_full["3_geometric_shift_equivariance"].get("q0_dg_rel_err"),
    "load_G_leak": rep_full["4_causal_load_invariance"]["g_load_leak"],
    "load_R_leak": rep_full["4_causal_load_invariance"]["r_load_leak"],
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
        "scale_max_rel_err": rs["max_rel_err"],
        "shift_dg_rel_err": rg["dg_rel_err"],
        "load_G_leak": rl["g_load_leak"],
        "load_R_leak": rl["r_load_leak"],
    }
print("TRAINED CHAMPION CONTRACT AUDIT:", json.dumps(trained_contract_audit, ensure_ascii=False))

# 2. 严格在 Validation 分层子集（53 机型 × 4 台 = 212 台）上评估 7 档预算学习曲线（b=8..512，绝不触碰 Test！）
val_212 = _select_stratified_val_subset(val_recs_all, per_model=4)
budget_curve = {}
with ProcessPoolExecutor(
    max_workers=20,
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
            f"VAL-212 b={b:3d} score={res_b['selection_score']:.4f} | "
            f"full={budget_curve[str(b)]['full']['pos_rmse_mm']:.4f}mm "
            f"mq={budget_curve[str(b)]['missing_obs_q']['pos_rmse_mm']:.4f}mm "
            f"3d={budget_curve[str(b)]['missing_obs_q_rot']['pos_rmse_mm']:.4f}mm",
            flush=True,
        )

# 3. 汇总三轮全部实验（Round 1 + Round 2 + Round 3 & Ablations + Champion By-Tier + Multi-Budget）
def _pack_summary(exp_dir: Path, name: str):
    sp = exp_dir / name / "run_summary.json"
    vp = exp_dir / name / "validation_full_2120.json"
    d = json.loads(sp.read_text(encoding="utf-8"))
    v = json.loads(vp.read_text(encoding="utf-8"))
    return {
        "name": name,
        "route": d["route"],
        "n_params": d["n_params"],
        "model_kwargs": d["model_kwargs"],
        "epochs": d["epochs"],
        "episodes_per_epoch": d["episodes_per_epoch"],
        "best_epoch": d["best_epoch"],
        "ep0_val_fast_score": d["history"][0]["val_fast_selection_score"],
        "full_val_2120_selection_score": d["full_val_2120_selection_score"],
        "full_val_2120_metrics": d["full_val_2120_metrics"],
        "full_val_2120_3d_prob": d.get("full_val_2120_3d_prob"),
        "by_tier": {vw: v["by_view"][vw]["by_tier"] for vw in VALID_VIEWS_V10},
    }

r1_dir = ROOT / "experiments/v10_round1_1915feae"
r2_dir = ROOT / "experiments/v10_round2_f837a8ba"
r3_dir = ROOT / "experiments/v10_round3_3cee1d76"

master = {
    "protocol_boundary": "STRICTLY Train (7,420) & Validation (2,120) ONLY; ZERO Test-ID / Test-OOD / Real-Robot access.",
    "dataset_dir": str(DATA),
    "selected_champion": {
        "name": "EC-NREML v3-Homo (Operator-Valued Adjoint-Pushforward Deep Kernel REML)",
        "route": "ec_nreml",
        "model_kwargs": model_kwargs,
        "checkpoint_server_path": str(ckpt_path),
        "release_commit": "d200bd0d43bfed53c51a765f53064a4cb5bb6c84",
        "source_commit": "3cee1d76809a0eaa2ae6cf1ad0040bc94e3b6c11",
        "active_params": int(model.count_parameters() - sum(p.numel() for p in model.noise_net.parameters())),
        "total_params": int(model.count_parameters()),
        "official_full_2120_validation_score": json.loads((CHAMP_DST / "run_summary.json").read_text())["full_val_2120_selection_score"],
        "trained_weights_contract_audit": trained_contract_audit,
        "validation_212_multi_budget_curve": budget_curve,
    },
    "round1_v1": {r: _pack_summary(r1_dir, r) for r in ("ec_nreml", "js_pno", "po_icnp", "se_pddeq", "pfg_vnp")},
    "round2_v2": {r: _pack_summary(r2_dir, r) for r in ("ec_nreml", "po_icnp", "js_pno", "pfg_vnp", "se_pddeq")},
    "round3_v3_and_ablations": {
        n: _pack_summary(r3_dir, n)
        for n in ("abl_ec_no_het", "ec_nreml_v3", "abl_ec_no_dkl", "abl_ec_no_adjoint", "pfg_vnp_v2_clean")
    },
}

out_json = CHAMP_DST / "v10_validation_model_selection_summary.json"
out_json.write_text(json.dumps(master, ensure_ascii=False, indent=2), encoding="utf-8")
print("WROTE MASTER SUMMARY:", out_json, "bytes=", out_json.stat().st_size)
PYEOF
