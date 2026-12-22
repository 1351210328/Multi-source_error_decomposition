#!/usr/bin/env bash
set -euo pipefail

SHA="f837a8baeb8840dbcfa612dfd8e2039fa330c879"
ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
CODE="${ROOT}/code/releases/${SHA}"
DATA="${ROOT}/datasets/ger_v10_formal_b4605a65"
REPORT="${ROOT}/reports/ger_v10_formal_b4605a65"
EXP="${ROOT}/experiments/v10_round2_${SHA:0:8}"
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"

if [ ! -d "${CODE}" ]; then
    echo "ERROR: release directory not found: ${CODE}" >&2
    exit 1
fi

mkdir -p "${EXP}"

ROUTES=(ec_nreml se_pddeq po_icnp pfg_vnp js_pno)
for route in "${ROUTES[@]}"; do
    OUT="${EXP}/${route}"
    mkdir -p "${OUT}"
    LOG="${OUT}/train.log"
    nohup env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        "${PY}" -u "${CODE}/V10/scripts/run_train_v10.py" \
        --route "${route}" \
        --dataset-dir "${DATA}" \
        --report-dir "${REPORT}" \
        --out-dir "${OUT}" \
        --device cpu-mp \
        --workers 20 \
        --accum-steps 20 \
        --epochs 8 \
        --episodes-per-epoch 4800 \
        --lr 1.0e-3 \
        --weight-decay 1.0e-4 \
        --grad-clip 2.0 \
        --jac-reg-weight 1.0e-3 \
        --m-cfg-sub 48 \
        --val-per-model-epoch 4 \
        --seed 20261222 \
        > "${LOG}" 2>&1 < /dev/null &
    PID=$!
    echo "LAUNCHED ${route} pid=${PID} log=${LOG}"
done

sleep 6
echo "=== Running V10 Round 2 processes ==="
ps -ef | grep "run_train_v10.py" | grep -v grep | awk '$3==1 {print $2, $12}' || true
for route in "${ROUTES[@]}"; do
    echo "--- ${route} log head ---"
    head -n 6 "${EXP}/${route}/train.log" || true
done
