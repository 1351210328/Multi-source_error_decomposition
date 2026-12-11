#!/usr/bin/env bash
# Self-Contained Unattended GER-v6 "Perfect Paper" Pipeline (4 x RTX A6000)
#
# Runs completely unattended on Ubuntu_4k with zero external polling:
#   Step 0: Reuse verified Train-only artifacts into isolated experiments/ger_v6_benchmark_ep8/
#   Wave 1 (4 GPUs, 8 epochs): Model H_v6 seed 17/29/43 + ab1_no_hyperprior
#   Wave 2 (4 GPUs, 8 epochs): ab2_single_gn + ab3_no_eb + ab4_no_joint_marg + ab5_no_het_rep
#   Wave 3 (3 GPUs):           ab6_no_noload_phys (8 ep) + DeepMLP_v6 (20 ep) + Phys+MLP_v6 (20 ep)
#   Phase 4 (32 CPU + GPU 0):  eval_v6_perfect_suite.py (frozen Test-ID 1,060 & Test-OOD 2,400)

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

REL="${REL:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"
DS="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/datasets/ger_v6_formal_e12e274b"
REP="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/reports/ger_v6_formal_e12e274b"
OLD_ART="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/experiments/ger_v6_benchmark/artifacts"
EXP="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/experiments/ger_v6_benchmark_ep8"
ART="$EXP/artifacts"
LOGS="$EXP/logs"
STATUS="$EXP/PIPELINE_STATUS.txt"

mkdir -p "$ART" "$LOGS" "$EXP/phyj_v6_formal" "$EXP/ablations" "$EXP/final_test_eval"
cd "$REL"

log_status() {
  local msg="[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] $1"
  echo "$msg" | tee -a "$STATUS"
}

on_error() {
  local code=$?
  log_status "PIPELINE_FAILED (exit_code=$code)"
  exit "$code"
}
trap on_error ERR

log_status "PIPELINE_START rel=$REL exp=$EXP"

# Step 0: Copy Train-only reference scales, graph stats & physics anchor
for f in reference_v6.json graph_stats_v6.json phys_anchor_v6.npz; do
  if [ ! -f "$ART/$f" ]; then
    cp "$OLD_ART/$f" "$ART/$f"
  fi
done
log_status "STEP0_DONE Train-only artifacts ready in $ART"

wait_pids() {
  local failed=0
  for pid in "$@"; do
    if ! wait "$pid"; then
      failed=1
    fi
  done
  if [ "$failed" -ne 0 ]; then
    return 1
  fi
}

# ==============================================================================
# Wave 1 (4 GPUs in parallel): 3 formal seeds + ab1 (all 8 epochs)
# ==============================================================================
log_status "WAVE1_START (seed_17, seed_29, seed_43, ab1_no_hyperprior — 8 epochs)"
"$PY" scripts/train_phyj_v6.py \
  --dataset "$DS" --report-dir "$REP" --artifacts-dir "$ART" \
  --out-dir "$EXP/phyj_v6_formal/seed_17" --device cuda:0 --seed 17 --epochs 8 \
  --loader-workers 8 --eval-workers 16 > "$LOGS/wave1_seed_17.log" 2>&1 &
P1=$!

"$PY" scripts/train_phyj_v6.py \
  --dataset "$DS" --report-dir "$REP" --artifacts-dir "$ART" \
  --out-dir "$EXP/phyj_v6_formal/seed_29" --device cuda:1 --seed 29 --epochs 8 \
  --loader-workers 8 --eval-workers 16 > "$LOGS/wave1_seed_29.log" 2>&1 &
P2=$!

"$PY" scripts/train_phyj_v6.py \
  --dataset "$DS" --report-dir "$REP" --artifacts-dir "$ART" \
  --out-dir "$EXP/phyj_v6_formal/seed_43" --device cuda:2 --seed 43 --epochs 8 \
  --loader-workers 8 --eval-workers 16 > "$LOGS/wave1_seed_43.log" 2>&1 &
P3=$!

"$PY" scripts/train_phyj_v6.py \
  --dataset "$DS" --report-dir "$REP" --artifacts-dir "$ART" \
  --out-dir "$EXP/ablations/H_v6_ab1_no_hyperprior" --device cuda:3 --seed 17 --epochs 8 \
  --ablation H_v6_ab1_no_hyperprior \
  --loader-workers 8 --eval-workers 16 > "$LOGS/wave1_ab1.log" 2>&1 &
P4=$!

wait_pids $P1 $P2 $P3 $P4
log_status "WAVE1_DONE"

# ==============================================================================
# Wave 2 (4 GPUs in parallel): ab2, ab3, ab4, ab5 (all 8 epochs)
# ==============================================================================
log_status "WAVE2_START (ab2, ab3, ab4, ab5 — 8 epochs)"
"$PY" scripts/train_phyj_v6.py \
  --dataset "$DS" --report-dir "$REP" --artifacts-dir "$ART" \
  --out-dir "$EXP/ablations/H_v6_ab2_single_gn" --device cuda:0 --seed 17 --epochs 8 \
  --ablation H_v6_ab2_single_gn \
  --loader-workers 8 --eval-workers 16 > "$LOGS/wave2_ab2.log" 2>&1 &
P1=$!

"$PY" scripts/train_phyj_v6.py \
  --dataset "$DS" --report-dir "$REP" --artifacts-dir "$ART" \
  --out-dir "$EXP/ablations/H_v6_ab3_no_eb" --device cuda:1 --seed 17 --epochs 8 \
  --ablation H_v6_ab3_no_eb \
  --loader-workers 8 --eval-workers 16 > "$LOGS/wave2_ab3.log" 2>&1 &
P2=$!

"$PY" scripts/train_phyj_v6.py \
  --dataset "$DS" --report-dir "$REP" --artifacts-dir "$ART" \
  --out-dir "$EXP/ablations/H_v6_ab4_no_joint_marg" --device cuda:2 --seed 17 --epochs 8 \
  --ablation H_v6_ab4_no_joint_marg \
  --loader-workers 8 --eval-workers 16 > "$LOGS/wave2_ab4.log" 2>&1 &
P3=$!

"$PY" scripts/train_phyj_v6.py \
  --dataset "$DS" --report-dir "$REP" --artifacts-dir "$ART" \
  --out-dir "$EXP/ablations/H_v6_ab5_no_het_rep" --device cuda:3 --seed 17 --epochs 8 \
  --ablation H_v6_ab5_no_het_rep \
  --loader-workers 8 --eval-workers 16 > "$LOGS/wave2_ab5.log" 2>&1 &
P4=$!

wait_pids $P1 $P2 $P3 $P4
log_status "WAVE2_DONE"

# ==============================================================================
# Wave 3 (3 GPUs in parallel): ab6 (8 ep) + DeepMLP_v6 (20 ep) + Phys+MLP_v6 (20 ep)
# ==============================================================================
log_status "WAVE3_START (ab6 8ep, DeepMLP_v6 20ep, Phys+MLP_v6 20ep)"
"$PY" scripts/train_phyj_v6.py \
  --dataset "$DS" --report-dir "$REP" --artifacts-dir "$ART" \
  --out-dir "$EXP/ablations/H_v6_ab6_no_noload_phys" --device cuda:0 --seed 17 --epochs 8 \
  --ablation H_v6_ab6_no_noload_phys \
  --loader-workers 8 --eval-workers 16 > "$LOGS/wave3_ab6.log" 2>&1 &
P1=$!

"$PY" scripts/train_extra_baselines_v6.py \
  --model deep_mlp_v6 \
  --dataset "$DS" --report-dir "$REP" --artifacts-dir "$ART" \
  --out-dir "$ART/deep_mlp_v6" --device cuda:1 --seed 17 --epochs 20 --eval-every 2 \
  --loader-workers 8 --eval-workers 16 > "$LOGS/wave3_deep_mlp_20ep.log" 2>&1 &
P2=$!

"$PY" scripts/train_extra_baselines_v6.py \
  --model phys_mlp_v6 \
  --dataset "$DS" --report-dir "$REP" --artifacts-dir "$ART" \
  --out-dir "$ART/phys_mlp_v6" --device cuda:2 --seed 17 --epochs 20 --eval-every 2 \
  --loader-workers 8 --eval-workers 16 > "$LOGS/wave3_phys_mlp_20ep.log" 2>&1 &
P3=$!

wait_pids $P1 $P2 $P3
log_status "WAVE3_DONE"

# ==============================================================================
# Phase 4: Complete Read-Only Frozen Test-ID (1,060) & Test-OOD (2,400) Suite
# ==============================================================================
log_status "PHASE4_START (eval_v6_perfect_suite.py)"
"$PY" scripts/eval_v6_perfect_suite.py \
  --dataset "$DS" --report-dir "$REP" \
  --exp-root "$EXP" \
  --manifest "$REL/configs/split_manifest_v6.json" \
  --out-dir "$EXP/final_test_eval" \
  --workers 32 --gpu-device cuda:0 > "$LOGS/phase4_perfect_eval.log" 2>&1

log_status "PIPELINE_DONE all outputs saved in $EXP/final_test_eval/ger_v6_perfect_summary.json"
touch "$EXP/PIPELINE_DONE"
