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

# 统一锚点（来自 Batch-1 绝对冠军架构）:
# d_model=80, d_emb=24, n_gat_layers=2, min_ell=0.06, max_nyst_landmarks=120, use_heteroscedastic_noise=false
# 每次严格仅变更 1 个因素！
launch_job "B2_ec_m160_d80"    '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 160, "use_heteroscedastic_noise": false}' 26
launch_job "A4_m120_no_dkl"    '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 120, "use_dkl_branch": false, "use_heteroscedastic_noise": false}' 24
launch_job "A5_m120_with_het"  '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 120, "use_heteroscedastic_noise": true}' 24
launch_job "A3_m120_no_mr_h34" '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 120, "use_multi_roughness_h34": false, "use_heteroscedastic_noise": false}' 22

sleep 3
for name in B2_ec_m160_d80 A4_m120_no_dkl A5_m120_with_het A3_m120_no_mr_h34; do
  pid=$(cat "${EXP}/${name}/pid")
  if kill -0 "${pid}" 2>/dev/null; then
    echo "ALIVE: ${name} pid=${pid}"
  else
    echo "DEAD IMMEDIATELY: ${name}!"
    tail -n 30 "${EXP}/${name}/train.log"
    exit 1
  fi
done
echo "ALL 4 BATCH-2A JOBS LAUNCHED SUCCESSFULLY (96 workers)."
