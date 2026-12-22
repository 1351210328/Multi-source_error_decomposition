#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
CODE="$ROOT/code/releases/4c836a169eafeba8880b349c4f932a060a35db48"
DATA="$ROOT/datasets/ger_v10_formal_b4605a65"
REP="$ROOT/reports/ger_v10_formal_b4605a65"
MAN="$CODE/configs/split_manifest_v6.json"
OUT="$ROOT/experiments/v10_sota_benchmarks"
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"
TRAIN="$CODE/V10/scripts/train_sota_baselines_v10.py"

# 仅停止旧的 2 路串行 GPU 队列（保留 cpu_lane_c 完全不动！）
for old in gpu_lane_a gpu_lane_b; do
    if [ -f "$OUT/${old}.pid" ]; then
        opid=$(cat "$OUT/${old}.pid")
        pkill -P "$opid" 2>/dev/null || true
        kill "$opid" 2>/dev/null || true
        rm -f "$OUT/${old}.pid"
    fi
done
sleep 3
# 清理旧的 phys_tnp_d / anp_multihead 半成品目录以便从干净 epoch 0 启动 12 轮标准协议
rm -rf "$OUT/meta/phys_tnp_d" "$OUT/meta/anp_multihead"
mkdir -p "$OUT/meta" "$OUT/logs"

launch_one() {
    local m="$1"
    local seed="$2"
    local dev="$3"
    nohup env OMP_NUM_THREADS=1 "$PY" -u "$TRAIN" \
        --mode train-meta --model "$m" \
        --dataset-dir "$DATA" --report-dir "$REP" --manifest "$MAN" \
        --out-dir "$OUT/meta/$m" \
        --device "$dev" --workers 10 \
        --epochs 12 --episodes-per-epoch 3710 --accum-steps 8 \
        --val-per-model-epoch 2 --top-k-full-val 2 --seed "$seed" \
        > "$OUT/logs/meta_${m}.log" 2>&1 < /dev/null &
    echo $! > "$OUT/meta_${m}.pid"
}

launch_one phys_tnp_d    20261222 cuda:2
launch_one anp_multihead 20261224 cuda:2
launch_one phys_dkt      20261225 cuda:2
launch_one phys_deeponet 20261223 cuda:2

sleep 10
echo "=== 4-WAY PARALLEL META-SOTA LAUNCHED ON cuda:2 ==="
for m in phys_tnp_d anp_multihead phys_dkt phys_deeponet; do
    pid=$(cat "$OUT/meta_${m}.pid")
    alive=$(kill -0 "$pid" 2>/dev/null && echo YES || echo NO)
    echo "  meta_${m} pid=$pid alive=$alive"
    tail -n 3 "$OUT/logs/meta_${m}.log" || true
done
echo "=== cpu_lane_c STILL ALIVE? ==="
cpid=$(cat "$OUT/cpu_lane_c.pid")
echo "  cpu_lane_c pid=$cpid alive=$(kill -0 "$cpid" 2>/dev/null && echo YES || echo NO)"
tail -n 8 "$OUT/logs/cpu_lane_c.log" || true
