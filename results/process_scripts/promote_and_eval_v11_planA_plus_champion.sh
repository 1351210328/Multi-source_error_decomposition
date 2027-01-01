#!/usr/bin/env bash
set -euo pipefail

# V11 方案 A+ 主模型冠军晋升、训练后 5 项物理对称契约验收与四路并发全量正式评测脚本
# 完整保留此前首轮与方案 A 全部检查点及评测 JSON，方案 A+ 产物独立落盘。

ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
V11="${ROOT}/v11"
CODE="${V11}/code"
DATA="${ROOT}/datasets/virtual/ger_v11_formal_309daf1e"
REPORT="${ROOT}/datasets/virtual/audit_v11"
MANIFEST="${CODE}/configs/split_manifest.v11.json"
REAL_ROOT="${ROOT}/datasets/real"
TRAIN_ROOT="${V11}/results/champion_training/ec_nreml_het_m160_planA_plus_3seed"
CHAMP_DIR="${V11}/results/champion"
ARCHIVE_PLANA="${CHAMP_DIR}/archive_planA"
SIM_OUT="${V11}/results/formal_test/sim"
REAL_OUT="${V11}/results/formal_test/real"
SUM_DIR="${V11}/results/summaries"
LOG_DIR="${V11}/results/logs_planA_plus"
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"
export TMPDIR="${ROOT}/process_files/tmp"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${CODE}"

mkdir -p "${CHAMP_DIR}" "${ARCHIVE_PLANA}" "${SIM_OUT}" "${REAL_OUT}" "${SUM_DIR}" "${LOG_DIR}" "${TMPDIR}"

# 归档保存此前方案 A 冠军产物（若尚未归档）
if [ -f "${CHAMP_DIR}/ec_nreml_v11_planA_het_m160_best_val.pt" ] && [ ! -f "${ARCHIVE_PLANA}/ec_nreml_v11_planA_het_m160_best_val.pt" ]; then
  cp -a "${CHAMP_DIR}/ec_nreml_v11_planA_het_m160_best_val.pt" "${ARCHIVE_PLANA}/"
  cp -a "${CHAMP_DIR}/validation_full_2120_planA.json" "${ARCHIVE_PLANA}/" 2>/dev/null || true
  cp -a "${CHAMP_DIR}/run_summary_planA.json" "${ARCHIVE_PLANA}/" 2>/dev/null || true
  cp -a "${CHAMP_DIR}/champion_selection_and_audit_planA.json" "${ARCHIVE_PLANA}/" 2>/dev/null || true
fi

echo "[$(date '+%F %T')] === STEP 1: 方案 A+ 3 种子 Val-2120 选模、冠军晋升与训练后 5 项物理契约审计 ==="
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
"${PY}" - <<'PYPROMOTE'
import json, shutil, sys
from pathlib import Path
import numpy as np

ROOT = Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition")
V11 = ROOT / "v11"
CODE = V11 / "code"
DATA = ROOT / "datasets/virtual/ger_v11_formal_309daf1e"
REPORT = ROOT / "datasets/virtual/audit_v11"
MANIFEST = CODE / "configs/split_manifest.v11.json"
TRAIN_ROOT = V11 / "results/champion_training/ec_nreml_het_m160_planA_plus_3seed"
CHAMP_DIR = V11 / "results/champion"
SUM_DIR = V11 / "results/summaries"
sys.path.insert(0, str(CODE))

from src.core.types import write_json_atomic
from src.dataset.loader import (
    ProductionV11, build_request_v11, load_obs_q_grid_v11, to_legacy_episode_view_v11,
)
from src.io.verification import (
    run_io_contract_verification_suite_v11,
    verify_blacklist_isolation,
    verify_causal_load_invariance,
    verify_geometric_shift_equivariance,
    verify_scale_equivariance,
)
from src.models.quotient_base import QuotientPredictorV11
from src.models.registry import load_v11_checkpoint

seeds_info = []
for tag in ("ec_v11_planA_plus_s1", "ec_v11_planA_plus_s2", "ec_v11_planA_plus_s3"):
    d = json.loads((TRAIN_ROOT / tag / "run_summary.json").read_text(encoding="utf-8"))
    hist = d.get("history", [])
    tr_ts = [r.get("train_elapsed_s", 0.0) for r in hist if r.get("epoch", 0) > 0]
    va_ts = [r.get("val_elapsed_s", 0.0) for r in hist if r.get("epoch", 0) > 0]
    seeds_info.append({
        "tag": tag,
        "seed": d["seed"],
        "n_params": d["n_params"],
        "best_epoch": d["best_epoch"],
        "train_elapsed_sum_s": float(np.sum(tr_ts)),
        "train_elapsed_mean_ep_s": float(np.mean(tr_ts)) if tr_ts else 0.0,
        "val_fast_elapsed_sum_s": float(np.sum(va_ts)),
        "full_val_2120_selection_score": float(d["full_val_2120_selection_score"]),
        "full_val_2120_metrics": d["full_val_2120_metrics"],
        "full_val_2120_3d_prob": d["full_val_2120_3d_prob"],
        "full_val_candidates": d["full_val_candidates"],
    })

seeds_info.sort(key=lambda x: x["full_val_2120_selection_score"])
winner = seeds_info[0]
win_tag = winner["tag"]
print(f"[WINNER] {win_tag} (seed={winner['seed']}, best_ep={winner['best_epoch']}, val2120_score={winner['full_val_2120_selection_score']:.6f})")

champ_planAp_ckpt = CHAMP_DIR / "ec_nreml_v11_planA_plus_het_m160_best_val.pt"
champ_main_ckpt = CHAMP_DIR / "ec_nreml_v11_het_m160_best_val.pt"
shutil.copy2(TRAIN_ROOT / win_tag / "best_val.pt", champ_planAp_ckpt)
shutil.copy2(TRAIN_ROOT / win_tag / "best_val.pt", champ_main_ckpt)
shutil.copy2(TRAIN_ROOT / win_tag / "validation_full_2120.json", CHAMP_DIR / "validation_full_2120_planA_plus.json")
shutil.copy2(TRAIN_ROOT / win_tag / "validation_full_2120.json", CHAMP_DIR / "validation_full_2120.json")
shutil.copy2(TRAIN_ROOT / win_tag / "run_summary.json", CHAMP_DIR / "run_summary_planA_plus.json")
shutil.copy2(TRAIN_ROOT / win_tag / "run_summary.json", CHAMP_DIR / "run_summary.json")

# 训练后冠军权重 5 项物理对称契约与隔离审计（三视图全测）
model, _ = load_v11_checkpoint(champ_planAp_ckpt, device="cpu")
predictor = QuotientPredictorV11(model, device="cpu")
ds = ProductionV11(DATA, manifest_path=MANIFEST, report_dir=REPORT)
rec0 = ds.records("Validation")[0]
grid0 = ds.grid(rec0, observations=True)
ep0 = ds.episodes(rec0, grid0, repeats=1)[0]
oq_grid0 = load_obs_q_grid_v11(ds.root, rec0)
triples = ep0.support[:128]
obs_q_sup = oq_grid0[triples[:, 0], triples[:, 1], triples[:, 2]].copy()

req_full = build_request_v11(
    list(ep0.public_requests(to_legacy_episode_view_v11("full"), rec0.directory, budgets=(128,)))[0],
    view="full",
    obs_q_sup=obs_q_sup,
)
rep_full = run_io_contract_verification_suite_v11(
    predictor, req_full, neural_modules=model.neural_modules(),
    alphas=(0.1, 3.7, 15.0), scale_rtol=1e-4, shift_rtol=1e-4,
)
assert all(bool(v["passed"]) for v in rep_full.values()), f"Trained Plan A+ champion failed full contract: {rep_full}"
audit = {
    "full": {
        "all_passed": True,
        "scale_max_rel_err": float(rep_full["2_scale_equivariance"]["max_rel_err"]),
        "shift_dg_rel_err": float(rep_full["3_geometric_shift_equivariance"]["dg_rel_err"]),
        "q0_shift_dg_rel_err": float(rep_full["3_geometric_shift_equivariance"].get("q0_dg_rel_err", 0.0)),
        "load_G_leak": float(rep_full["4_causal_load_invariance"]["g_load_leak"]),
        "load_R_leak": float(rep_full["4_causal_load_invariance"]["r_load_leak"]),
    }
}
for vw in ("missing_obs_q", "missing_obs_q_rot"):
    req_vw = build_request_v11(
        list(ep0.public_requests(to_legacy_episode_view_v11(vw), rec0.directory, budgets=(128,)))[0],
        view=vw, obs_q_sup=None,
    )
    r_bl = verify_blacklist_isolation(req_vw, neural_modules=model.neural_modules())
    r_sc = verify_scale_equivariance(predictor, req_vw, alphas=(0.1, 3.7, 15.0), rtol=1e-4)
    r_sh = verify_geometric_shift_equivariance(predictor, req_vw, rtol=1e-4)
    r_ld = verify_causal_load_invariance(predictor, req_vw)
    assert all(x["passed"] for x in (r_bl, r_sc, r_sh, r_ld)), f"Failed {vw}: {(r_bl, r_sc, r_sh, r_ld)}"
    audit[vw] = {
        "all_passed": True,
        "scale_max_rel_err": float(r_sc["max_rel_err"]),
        "shift_dg_rel_err": float(r_sh["dg_rel_err"]),
        "load_G_leak": float(r_ld["g_load_leak"]),
        "load_R_leak": float(r_ld["r_load_leak"]),
    }

sel_summary = {
    "architecture": "EC-NREML-Het Plan A+ (M=160, d=80, 304,275 params, lam_g2<=0.01)",
    "dataset": "GER-v11 (ger_v11_formal_309daf1e)",
    "selected_champion_tag": win_tag,
    "selected_champion_seed": winner["seed"],
    "selected_champion_epoch": winner["best_epoch"],
    "selected_champion_ckpt": str(champ_planAp_ckpt),
    "trained_weight_contract_audit": audit,
    "three_seed_val2120_ranking": seeds_info,
}
write_json_atomic(CHAMP_DIR / "champion_selection_and_audit_planA_plus.json", sel_summary)
write_json_atomic(SUM_DIR / "v11_planA_plus_validation_model_selection_summary.json", sel_summary)
print("[PASS] 方案 A+ 冠军晋升与训练后三视图 5 项物理契约审计全部通过:", json.dumps(audit, ensure_ascii=False))
PYPROMOTE

CHAMP_CKPT="${CHAMP_DIR}/ec_nreml_v11_planA_plus_het_m160_best_val.pt"

echo "[$(date '+%F %T')] === STEP 2: 四路并发执行 Real (9机12序+协议A天然R)、Test-ID (1,060) 与 Test-OOD (2,400) ==="

# 2A) 真机 Exp1 + Exp2（受控差分 b=256）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
"${PY}" -u "${CODE}/scripts/run_formal_test_suite_v11.py" \
  --mode real \
  --tag ec_v11_planA_plus_champion \
  --ckpt "${CHAMP_CKPT}" \
  --output-json "${REAL_OUT}/ec_v11_planA_plus_champion_real.json" \
  --devices cpu \
  --workers 10 \
  --real-data-root "${REAL_ROOT}" \
  --diff-budget 256 \
  > "${LOG_DIR}/eval_real.log" 2>&1 &
PID_REAL=$!

# 2B) 真机协议 A 天然非刚体 R 实测（budget=512, n_folds=5, leak_budget=256）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
"${PY}" -u - <<'PYNATR' > "${LOG_DIR}/eval_real_natr.log" 2>&1 &
import json, sys, time
from pathlib import Path
import torch

ROOT = Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition")
CODE = ROOT / "v11/code"
sys.path.insert(0, str(CODE))
torch.set_num_threads(4)

from src.core.types import write_json_atomic
from src.eval.eval_real_v11 import eval_real_natural_R_v11, load_all_real_robots_v11
from src.models.registry import make_v11_predictor_from_ckpt

t0 = time.perf_counter()
ckpt = ROOT / "v11/results/champion/ec_nreml_v11_planA_plus_het_m160_best_val.pt"
pred = make_v11_predictor_from_ckpt(str(ckpt), device="cpu")
datasets = load_all_real_robots_v11(ROOT / "datasets/real")
nat_r = eval_real_natural_R_v11(pred, datasets, budget=512, n_folds=5, leak_budget=256)
nat_r["elapsed_s"] = float(time.perf_counter() - t0)
out_p = ROOT / "v11/results/formal_test/real/ec_v11_planA_plus_champion_natural_r.json"
write_json_atomic(out_p, nat_r)
print("[DONE NATURAL-R]", json.dumps(nat_r["summary_natural_R"], ensure_ascii=False), flush=True)
PYNATR
PID_NATR=$!

# 2C) 全量 Test-ID (1,060)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
"${PY}" -u "${CODE}/scripts/run_formal_test_suite_v11.py" \
  --mode sim \
  --tag ec_v11_planA_plus_champion \
  --ckpt "${CHAMP_CKPT}" \
  --output-json "${SIM_OUT}/ec_v11_planA_plus_champion_test_id.json" \
  --devices cpu \
  --workers 24 \
  --dataset-dir "${DATA}" \
  --report-dir "${REPORT}" \
  --manifest "${MANIFEST}" \
  --split Test-ID \
  --view-budgets "full:8,16,32,64,128,256,512;missing_obs_q:512;missing_obs_q_rot:512" \
  > "${LOG_DIR}/eval_test_id.log" 2>&1 &
PID_TID=$!

# 2D) 全量 Test-OOD (2,400)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
"${PY}" -u "${CODE}/scripts/run_formal_test_suite_v11.py" \
  --mode sim \
  --tag ec_v11_planA_plus_champion \
  --ckpt "${CHAMP_CKPT}" \
  --output-json "${SIM_OUT}/ec_v11_planA_plus_champion_test_ood.json" \
  --devices cpu \
  --workers 28 \
  --dataset-dir "${DATA}" \
  --report-dir "${REPORT}" \
  --manifest "${MANIFEST}" \
  --split Test-OOD \
  --view-budgets "full:8,16,32,64,128,256,512;missing_obs_q:512;missing_obs_q_rot:512" \
  > "${LOG_DIR}/eval_test_ood.log" 2>&1 &
PID_TOOD=$!

echo "Launched 4 Plan A+ eval jobs: REAL=${PID_REAL} NATR=${PID_NATR} TID=${PID_TID} TOOD=${PID_TOOD}"
wait "${PID_REAL}"
echo "[$(date '+%F %T')] REAL DONE"
wait "${PID_NATR}"
echo "[$(date '+%F %T')] NATR DONE"
wait "${PID_TID}"
echo "[$(date '+%F %T')] TEST-ID DONE"
wait "${PID_TOOD}"
echo "[$(date '+%F %T')] TEST-OOD DONE"
echo "ALL_V11_PLANA_PLUS_CHAMPION_EVALS_DONE"
