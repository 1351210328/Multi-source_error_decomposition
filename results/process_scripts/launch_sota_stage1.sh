#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
SHA="4c836a169eafeba8880b349c4f932a060a35db48"
OUT="$ROOT/experiments/v10_sota_benchmarks"
mkdir -p "$OUT/meta" "$OUT/eval" "$OUT/logs"

cat <<'EOF' > "$OUT/sota_gpu_lane_a.sh"
#!/usr/bin/env bash
set -euo pipefail
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"
ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
CODE="$ROOT/code/releases/4c836a169eafeba8880b349c4f932a060a35db48"
DATA="$ROOT/datasets/ger_v10_formal_b4605a65"
REP="$ROOT/reports/ger_v10_formal_b4605a65"
MAN="$CODE/configs/split_manifest_v6.json"
OUT="$ROOT/experiments/v10_sota_benchmarks"
TRAIN="$CODE/V10/scripts/train_sota_baselines_v10.py"

echo "=== [LANE A cuda:0] START $(date '+%Y-%m-%d %H:%M:%S') ==="
if [ ! -f "$OUT/meta/phys_tnp_d/run_summary.json" ]; then
    OMP_NUM_THREADS=1 "$PY" -u "$TRAIN" \
        --mode train-meta --model phys_tnp_d \
        --dataset-dir "$DATA" --report-dir "$REP" --manifest "$MAN" \
        --out-dir "$OUT/meta/phys_tnp_d" \
        --device cuda:0 --workers 8 \
        --epochs 10 --episodes-per-epoch 7420 --accum-steps 16 \
        --val-per-model-epoch 5 --top-k-full-val 2 --seed 20261222
fi

if [ ! -f "$OUT/meta/phys_deeponet/run_summary.json" ]; then
    OMP_NUM_THREADS=1 "$PY" -u "$TRAIN" \
        --mode train-meta --model phys_deeponet \
        --dataset-dir "$DATA" --report-dir "$REP" --manifest "$MAN" \
        --out-dir "$OUT/meta/phys_deeponet" \
        --device cuda:0 --workers 8 \
        --epochs 10 --episodes-per-epoch 7420 --accum-steps 16 \
        --val-per-model-epoch 5 --top-k-full-val 2 --seed 20261223
fi
echo "=== [LANE A COMPLETE] $(date '+%Y-%m-%d %H:%M:%S') ==="
EOF

cat <<'EOF' > "$OUT/sota_gpu_lane_b.sh"
#!/usr/bin/env bash
set -euo pipefail
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"
ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
CODE="$ROOT/code/releases/4c836a169eafeba8880b349c4f932a060a35db48"
DATA="$ROOT/datasets/ger_v10_formal_b4605a65"
REP="$ROOT/reports/ger_v10_formal_b4605a65"
MAN="$CODE/configs/split_manifest_v6.json"
OUT="$ROOT/experiments/v10_sota_benchmarks"
TRAIN="$CODE/V10/scripts/train_sota_baselines_v10.py"

echo "=== [LANE B cuda:2] START $(date '+%Y-%m-%d %H:%M:%S') ==="
if [ ! -f "$OUT/meta/anp_multihead/run_summary.json" ]; then
    OMP_NUM_THREADS=1 "$PY" -u "$TRAIN" \
        --mode train-meta --model anp_multihead \
        --dataset-dir "$DATA" --report-dir "$REP" --manifest "$MAN" \
        --out-dir "$OUT/meta/anp_multihead" \
        --device cuda:2 --workers 8 \
        --epochs 10 --episodes-per-epoch 7420 --accum-steps 16 \
        --val-per-model-epoch 5 --top-k-full-val 2 --seed 20261224
fi

if [ ! -f "$OUT/meta/phys_dkt/run_summary.json" ]; then
    OMP_NUM_THREADS=1 "$PY" -u "$TRAIN" \
        --mode train-meta --model phys_dkt \
        --dataset-dir "$DATA" --report-dir "$REP" --manifest "$MAN" \
        --out-dir "$OUT/meta/phys_dkt" \
        --device cuda:2 --workers 8 \
        --epochs 10 --episodes-per-epoch 7420 --accum-steps 16 \
        --val-per-model-epoch 5 --top-k-full-val 2 --seed 20261225
fi
echo "=== [LANE B COMPLETE] $(date '+%Y-%m-%d %H:%M:%S') ==="
EOF

cat <<'EOF' > "$OUT/sota_cpu_lane_c.sh"
#!/usr/bin/env bash
set -euo pipefail
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"
ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
CODE="$ROOT/code/releases/4c836a169eafeba8880b349c4f932a060a35db48"
DATA="$ROOT/datasets/ger_v10_formal_b4605a65"
REP="$ROOT/reports/ger_v10_formal_b4605a65"
MAN="$CODE/configs/split_manifest_v6.json"
REAL_ROOT="$ROOT/V8"
OUT="$ROOT/experiments/v10_sota_benchmarks"
TRAIN="$CODE/V10/scripts/train_sota_baselines_v10.py"
BENCH="$CODE/V10/scripts/run_sota_benchmark_v10.py"
CK_CHAMP="$ROOT/experiments/v10_selected_champion/ec_nreml_v4_het_m160_best_val.pt"
CLS_CFG="$OUT/tuned_classical_sota_configs.json"
SPEC="full:8,16,32,64,128,256,512;missing_obs_q:512;missing_obs_q_rot:512"

echo "=== [LANE C CPU] STEP 1: TUNE CLASSICAL S1-S4 ON VALIDATION $(date '+%Y-%m-%d %H:%M:%S') ==="
OMP_NUM_THREADS=1 "$PY" -u "$TRAIN" \
    --mode tune-classical \
    --dataset-dir "$DATA" --report-dir "$REP" --manifest "$MAN" \
    --val-per-model 3 --full-val-winner --workers 20 \
    --output-json "$CLS_CFG" --resume

echo "=== [LANE C CPU] STEP 2: EVAL FROZEN CHAMPION & CLASSICAL S1-S4 ON REAL + TEST-ID + TEST-OOD $(date '+%Y-%m-%d %H:%M:%S') ==="
OMP_NUM_THREADS=1 "$PY" -u "$BENCH" \
    --mode eval-real --tag champion_ec_v4_het --model-kind v10_ckpt --model-name ec_v4_het_s2 \
    --ckpt "$CK_CHAMP" --real-data-root "$REAL_ROOT" --diff-budget 256 --devices cpu --workers 2 \
    --output-json "$OUT/eval/champion_ec_v4_het_real.json" --skip-existing

for m in poe_vjm_ls poe_vjm_kron_krig universal_reml_gp phys_res_mlp; do
    echo ">>> [$(date '+%H:%M:%S')] REAL $m"
    OMP_NUM_THREADS=1 "$PY" -u "$BENCH" \
        --mode eval-real --tag "$m" --model-kind sota --model-name "$m" \
        --classical-configs-json "$CLS_CFG" --real-data-root "$REAL_ROOT" --diff-budget 256 \
        --devices cpu --workers 2 --output-json "$OUT/eval/${m}_real.json" --skip-existing
done

for split in Test-ID Test-OOD; do
    echo ">>> [$(date '+%H:%M:%S')] SIM champion_ec_v4_het $split"
    OMP_NUM_THREADS=1 "$PY" -u "$BENCH" \
        --mode eval-sim --tag champion_ec_v4_het --model-kind v10_ckpt --model-name ec_v4_het_s2 \
        --ckpt "$CK_CHAMP" --dataset-dir "$DATA" --report-dir "$REP" --manifest "$MAN" \
        --split "$split" --view-budgets "$SPEC" --devices cpu --workers 20 \
        --output-json "$OUT/eval/champion_ec_v4_het_${split}.json" --skip-existing
done

for m in poe_vjm_ls poe_vjm_kron_krig universal_reml_gp phys_res_mlp; do
    for split in Test-ID Test-OOD; do
        echo ">>> [$(date '+%H:%M:%S')] SIM $m $split"
        OMP_NUM_THREADS=1 "$PY" -u "$BENCH" \
            --mode eval-sim --tag "$m" --model-kind sota --model-name "$m" \
            --classical-configs-json "$CLS_CFG" --dataset-dir "$DATA" --report-dir "$REP" --manifest "$MAN" \
            --split "$split" --view-budgets "$SPEC" --devices cpu --workers 20 \
            --output-json "$OUT/eval/${m}_${split}.json" --skip-existing
    done
done

echo "=== [LANE C COMPLETE] $(date '+%Y-%m-%d %H:%M:%S') ==="
EOF

chmod +x "$OUT/sota_gpu_lane_a.sh" "$OUT/sota_gpu_lane_b.sh" "$OUT/sota_cpu_lane_c.sh"

nohup bash "$OUT/sota_gpu_lane_a.sh" > "$OUT/logs/gpu_lane_a.log" 2>&1 < /dev/null &
echo $! > "$OUT/gpu_lane_a.pid"
nohup bash "$OUT/sota_gpu_lane_b.sh" > "$OUT/logs/gpu_lane_b.log" 2>&1 < /dev/null &
echo $! > "$OUT/gpu_lane_b.pid"
nohup bash "$OUT/sota_cpu_lane_c.sh" > "$OUT/logs/cpu_lane_c.log" 2>&1 < /dev/null &
echo $! > "$OUT/cpu_lane_c.pid"

sleep 12
echo "=== STAGE 1 LAUNCH STATUS ==="
for name in gpu_lane_a gpu_lane_b cpu_lane_c; do
    pid=$(cat "$OUT/${name}.pid")
    alive=$(kill -0 "$pid" 2>/dev/null && echo YES || echo NO)
    echo "$name pid=$pid alive=$alive"
done
echo "--- gpu_lane_a.log ---"
tail -n 10 "$OUT/logs/gpu_lane_a.log" || true
echo "--- gpu_lane_b.log ---"
tail -n 10 "$OUT/logs/gpu_lane_b.log" || true
echo "--- cpu_lane_c.log ---"
tail -n 10 "$OUT/logs/cpu_lane_c.log" || true
