#!/usr/bin/env bash
set -euo pipefail

SHA="5f2bc0662b99336f29e6de2c7676bb1fc0f84e71"
ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
CODE="${ROOT}/code/releases/${SHA}"
DATA="${ROOT}/datasets/ger_v10_formal_b4605a65"
REPORT="${ROOT}/reports/ger_v10_formal_b4605a65"
EXP="${ROOT}/experiments/v10_rigorous_ablation_5f2bc066"
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"

mkdir -p "${EXP}"

launch_job() {
  local name="$1"
  local kwargs="$2"
  local workers="$3"
  local out="${EXP}/${name}"
  mkdir -p "${out}"
  echo "[$(date '+%F %T')] Launching ${name} (workers=${workers})"
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  nohup "${PY}" -u "${CODE}/V10/scripts/run_train_v10.py" \
    --route ec_nreml \
    --dataset-dir "${DATA}" \
    --report-dir "${REPORT}" \
    --out-dir "${out}" \
    --manifest "${CODE}/configs/split_manifest_v6.json" \
    --model-kwargs "${kwargs}" \
    --epochs 16 \
    --episodes-per-epoch 7420 \
    --accum-steps 20 \
    --lr 7.5e-4 \
    --weight-decay 2.5e-4 \
    --grad-clip 1.5 \
    --warmup-ratio 0.08 \
    --min-lr-ratio 0.02 \
    --val-per-model-epoch 4 \
    --top-k-full-val 2 \
    --workers "${workers}" \
    --seed 20261220 \
    --device cpu-mp \
    > "${out}/train.log" 2>&1 &
  echo $! > "${out}/pid"
}

# 严格单因素补齐剩余 3 项（完全同一 M=120 d80 冠军锚点）：
# A1: 仅关无编码器伴随推前算子核（保留 full 视图 66D 谱增强！）
# A2: 仅关 full 视图 66D 谱增强（保留无编码器伴随推前算子核！）
# A6: 仅将地标降回 M=40（构成 M in {40, 80, 120, 160} 严格单因素帕累托曲线！）
launch_job "A1_m120_no_adjoint"   '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 120, "use_adjoint_operator_kernel": false, "use_full_spectral_boost": true, "use_heteroscedastic_noise": false}' 12
launch_job "A2_m120_no_full_spec" '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 120, "use_adjoint_operator_kernel": true, "use_full_spectral_boost": false, "use_heteroscedastic_noise": false}' 16
launch_job "A6_m40_same_anchor"   '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 40,  "use_heteroscedastic_noise": false}' 12

sleep 3
for name in A1_m120_no_adjoint A2_m120_no_full_spec A6_m40_same_anchor; do
  pid=$(cat "${EXP}/${name}/pid")
  if kill -0 "${pid}" 2>/dev/null; then
    echo "ALIVE: ${name} pid=${pid}"
  else
    echo "DEAD IMMEDIATELY: ${name}!"
    tail -n 30 "${EXP}/${name}/train.log"
    exit 1
  fi
done
echo "ALL 3 BATCH-2B JOBS LAUNCHED SUCCESSFULLY (40 workers)."
