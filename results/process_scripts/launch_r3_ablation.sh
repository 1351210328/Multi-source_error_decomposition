#!/usr/bin/env bash
set -euo pipefail

SHA="3cee1d76809a0eaa2ae6cf1ad0040bc94e3b6c11"
ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
CODE="${ROOT}/code/releases/${SHA}"
DATA="${ROOT}/datasets/ger_v10_formal_b4605a65"
REPORT="${ROOT}/reports/ger_v10_formal_b4605a65"
EXP="${ROOT}/experiments/v10_round3_${SHA:0:8}"
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"

if [ ! -d "${CODE}" ]; then
    echo "ERROR: release directory not found: ${CODE}" >&2
    exit 1
fi

mkdir -p "${EXP}"

launch_job() {
    local name="$1"
    local route="$2"
    local kwargs="$3"
    local out="${EXP}/${name}"
    mkdir -p "${out}"
    local log="${out}/train.log"
    nohup env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        "${PY}" -u "${CODE}/V10/scripts/run_train_v10.py" \
        --route "${route}" \
        --model-kwargs "${kwargs}" \
        --dataset-dir "${DATA}" \
        --report-dir "${REPORT}" \
        --out-dir "${out}" \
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
        --seed 20261224 \
        > "${log}" 2>&1 < /dev/null &
    echo "LAUNCHED ${name} (route=${route}) pid=$! log=${log}"
}

launch_job "ec_nreml_v3"       "ec_nreml" '{"max_nyst_landmarks": 80}'
launch_job "pfg_vnp_v2_fixed"  "pfg_vnp"  '{}'
launch_job "abl_ec_no_adjoint" "ec_nreml" '{"use_adjoint_operator_kernel": false, "use_full_spectral_boost": false}'
launch_job "abl_ec_no_dkl"     "ec_nreml" '{"max_nyst_landmarks": 80, "use_dkl_branch": false}'
launch_job "abl_ec_no_het"     "ec_nreml" '{"max_nyst_landmarks": 80, "use_heteroscedastic_noise": false}'

sleep 8
echo "=== Active Round 3 processes ==="
ps -ef | grep "run_train_v10.py" | grep -v grep | awk '$3==1 {print $2, $12, $16}' || true
for name in ec_nreml_v3 pfg_vnp_v2_fixed abl_ec_no_adjoint abl_ec_no_dkl abl_ec_no_het; do
    echo "--- ${name} ---"
    head -n 4 "${EXP}/${name}/train.log" || true
done
