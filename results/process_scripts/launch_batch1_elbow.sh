#!/usr/bin/env bash
set -euo pipefail

SHA="5f2bc0662b99336f29e6de2c7676bb1fc0f84e71"
ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
CODE="${ROOT}/code/releases/${SHA}"
DATA="${ROOT}/datasets/ger_v10_formal_b4605a65"
REPORT="${ROOT}/reports/ger_v10_formal_b4605a65"
EXP="${ROOT}/experiments/v10_rigorous_elbow_5f2bc066"
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"

mkdir -p "${EXP}"

launch_job() {
  local name="$1"
  local route="$2"
  local kwargs="$3"
  local lr="$4"
  local wd="$5"
  local clip="$6"
  local warmup="$7"
  local workers="$8"
  local out="${EXP}/${name}"
  mkdir -p "${out}"
  echo "[$(date '+%F %T')] Launching ${name} (route=${route}, workers=${workers}, lr=${lr})"
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  nohup "${PY}" -u "${CODE}/V10/scripts/run_train_v10.py" \
    --route "${route}" \
    --dataset-dir "${DATA}" \
    --report-dir "${REPORT}" \
    --out-dir "${out}" \
    --manifest "${CODE}/configs/split_manifest_v6.json" \
    --model-kwargs "${kwargs}" \
    --epochs 20 \
    --episodes-per-epoch 7420 \
    --accum-steps 20 \
    --lr "${lr}" \
    --weight-decay "${wd}" \
    --grad-clip "${clip}" \
    --warmup-ratio "${warmup}" \
    --min-lr-ratio 0.02 \
    --val-per-model-epoch 4 \
    --top-k-full-val 3 \
    --workers "${workers}" \
    --seed 20261220 \
    --device cpu-mp \
    > "${out}/train.log" 2>&1 &
  echo $! > "${out}/pid"
}

launch_job "ec_base_20ep"      "ec_nreml" '{"max_nyst_landmarks": 80, "use_heteroscedastic_noise": false}'                                                                                                        "1.0e-3" "1.0e-4" "2.0" "0.06" 24
launch_job "ec_tuned_m120_d80" "ec_nreml" '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 120, "use_heteroscedastic_noise": false}'                                     "7.5e-4" "2.5e-4" "1.5" "0.08" 28
launch_job "ec_tuned_m80_gat3" "ec_nreml" '{"d_model": 80, "d_emb": 24, "n_gat_layers": 3, "min_ell": 0.06, "max_nyst_landmarks": 80, "use_heteroscedastic_noise": false}'                                      "6.0e-4" "3.0e-4" "1.5" "0.08" 24
launch_job "js_pno_v3_tuned"   "js_pno"   '{"d_model": 96, "d_trunk": 128, "n_no_per_joint": 16, "max_loc_landmarks": 80, "smooth_local_frame": true, "use_heteroscedastic_weights": false}'                     "8.0e-4" "2.0e-4" "1.5" "0.08" 26
launch_job "po_icnp_v3_tuned"  "po_icnp"  '{"n_layers": 5, "d_ctrl": 64, "n_heads": 8, "c_val": 20, "decouple_domain_layers": true, "use_high_harmonics_aniso": true, "use_heteroscedastic_weights": false}'     "5.0e-4" "3.0e-4" "1.2" "0.10" 20

sleep 3
for name in ec_base_20ep ec_tuned_m120_d80 ec_tuned_m80_gat3 js_pno_v3_tuned po_icnp_v3_tuned; do
  pid=$(cat "${EXP}/${name}/pid")
  if kill -0 "${pid}" 2>/dev/null; then
    echo "ALIVE: ${name} pid=${pid}"
  else
    echo "DEAD IMMEDIATELY: ${name}!"
    tail -n 30 "${EXP}/${name}/train.log"
    exit 1
  fi
done
echo "ALL 5 BATCH-1 JOBS LAUNCHED SUCCESSFULLY (122/144 workers)."
