#!/usr/bin/env bash
set -euo pipefail

PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"
CODE="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/code/releases/5f2bc0662b99336f29e6de2c7676bb1fc0f84e71"
DATA="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/datasets/ger_v10_formal_b4605a65"
REP="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/reports/ger_v10_formal_b4605a65"
MAN="$CODE/configs/split_manifest_v6.json"
OUT_ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/experiments/v10_rigorous_multiseed_5f2bc066"
mkdir -p "$OUT_ROOT"

launch_job() {
    local name="$1"
    local kwargs="$2"
    local seed="$3"
    local workers="$4"
    local out_dir="$OUT_ROOT/$name"
    mkdir -p "$out_dir"
    if [ -f "$out_dir/run_summary.json" ]; then
        echo "[SKIP DONE] $name"
        return
    fi
    if [ -f "$out_dir/pid" ]; then
        local old_pid
        old_pid=$(cat "$out_dir/pid")
        if kill -0 "$old_pid" 2>/dev/null; then
            echo "[SKIP RUNNING] $name (pid=$old_pid)"
            return
        fi
    fi
    nohup "$PY" -u "$CODE/V10/scripts/run_train_v10.py" \
        --route ec_nreml \
        --dataset-dir "$DATA" \
        --report-dir "$REP" \
        --out-dir "$out_dir" \
        --manifest "$MAN" \
        --model-kwargs "$kwargs" \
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
        --workers "$workers" \
        --seed "$seed" \
        --device cpu-mp \
        > "$out_dir/train.log" 2>&1 < /dev/null &
    local pid=$!
    echo "$pid" > "$out_dir/pid"
    echo "[LAUNCHED] $name pid=$pid seed=$seed workers=$workers"
}

HOMO_KW='{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 160, "use_heteroscedastic_noise": false}'
HET_KW='{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 160, "use_heteroscedastic_noise": true}'

launch_job "C1_m160_homo_s3" "$HOMO_KW" 20261230 20
launch_job "C2_m160_het_s2"  "$HET_KW"  20261224 20
launch_job "C2_m160_het_s3"  "$HET_KW"  20261230 20

sleep 2
echo "=== VERIFY BATCH-3B PIDS ==="
for name in C1_m160_homo_s2 C1_m160_homo_s3 C2_m160_het_s1 C2_m160_het_s2 C2_m160_het_s3; do
    p=$(cat "$OUT_ROOT/$name/pid")
    if kill -0 "$p" 2>/dev/null; then
        echo "  OK $name (pid=$p)"
    else
        echo "  DEAD $name (pid=$p)"
        tail -n 20 "$OUT_ROOT/$name/train.log"
    fi
done
