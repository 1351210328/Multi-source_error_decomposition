#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
OUT="$ROOT/experiments/v10_sota_benchmarks"
mkdir -p "$OUT/eval" "$OUT/logs"

cat <<'EOF' > "$OUT/stage2_meta_eval_and_sig.sh"
#!/usr/bin/env bash
set -euo pipefail

PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"
ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
CODE="$ROOT/code/releases/1268448c1f8b917429c544e35fab6df875d81fe8"
DATA="$ROOT/datasets/ger_v10_formal_b4605a65"
REP="$ROOT/reports/ger_v10_formal_b4605a65"
MAN="$CODE/configs/split_manifest_v6.json"
REAL_ROOT="$ROOT/V8"
OUT="$ROOT/experiments/v10_sota_benchmarks"
BENCH="$CODE/V10/scripts/run_sota_benchmark_v10.py"
CK_CHAMP="$ROOT/experiments/v10_selected_champion/ec_nreml_v4_het_m160_best_val.pt"
CLS_CFG="$OUT/tuned_classical_sota_configs.json"
SPEC="full:8,16,32,64,128,256,512;missing_obs_q:512;missing_obs_q_rot:512"

echo "=== [STAGE 2 WATCHER] START $(date '+%Y-%m-%d %H:%M:%S') ==="

META_MODELS=(anp_multihead phys_dkt phys_deeponet phys_tnp_d)
DONE_EVAL=()

while [ "${#DONE_EVAL[@]}" -lt "${#META_MODELS[@]}" ]; do
    progressed=0
    for m in "${META_MODELS[@]}"; do
        # 跳过已评测完的模型
        already=0
        for dm in "${DONE_EVAL[@]}"; do
            if [ "$dm" = "$m" ]; then already=1; break; fi
        done
        if [ "$already" -eq 1 ]; then continue; fi

        summary="$OUT/meta/$m/run_summary.json"
        ckpt="$OUT/meta/$m/best_val.pt"
        if [ -f "$summary" ] && [ -f "$ckpt" ]; then
            progressed=1
            echo ">>> [$(date '+%H:%M:%S')] DETECTED COMPLETED FULL-VAL META SOTA: $m -> STARTING EVAL ON cuda:2"
            OMP_NUM_THREADS=1 "$PY" -u "$BENCH" \
                --mode eval-real --tag "$m" --model-kind sota --model-name "$m" \
                --ckpt "$ckpt" --real-data-root "$REAL_ROOT" --diff-budget 256 \
                --devices cuda:2 --workers 2 \
                --output-json "$OUT/eval/${m}_real.json" --skip-existing

            for split in Test-ID Test-OOD; do
                echo ">>> [$(date '+%H:%M:%S')] SIM $m $split on cuda:2"
                OMP_NUM_THREADS=1 "$PY" -u "$BENCH" \
                    --mode eval-sim --tag "$m" --model-kind sota --model-name "$m" \
                    --ckpt "$ckpt" --dataset-dir "$DATA" --report-dir "$REP" --manifest "$MAN" \
                    --split "$split" --view-budgets "$SPEC" --devices cuda:2 --workers 12 \
                    --output-json "$OUT/eval/${m}_${split}.json" --skip-existing
            done
            DONE_EVAL+=("$m")
            echo ">>> [$(date '+%H:%M:%S')] FINISHED ALL EVALS FOR $m (${#DONE_EVAL[@]}/${#META_MODELS[@]})"
        fi
    done
    if [ "$progressed" -eq 0 ] && [ "${#DONE_EVAL[@]}" -lt "${#META_MODELS[@]}" ]; then
        sleep 30
    fi
done

echo "=== [STAGE 2] ALL 4 META-SOTA EVALS COMPLETE! RUNNING LATENCY BENCHMARK $(date '+%H:%M:%S') ==="
OMP_NUM_THREADS=1 "$PY" -u "$BENCH" \
    --mode bench-latency \
    --champion-ckpt "$CK_CHAMP" \
    --classical-configs-json "$CLS_CFG" \
    --bench-dir "$OUT" \
    --dataset-dir "$DATA" --report-dir "$REP" --manifest "$MAN" \
    --devices cuda:2 --n-repeats 15 \
    --output-json "$OUT/eval/latency_b512.json" --skip-existing

echo "=== [STAGE 2] WAITING FOR ANY REMAINING CPU CLASSICAL EVAL JSONS ==="
ALL_TAGS=(champion_ec_v4_het poe_vjm_ls poe_vjm_kron_krig universal_reml_gp phys_res_mlp phys_tnp_d anp_multihead phys_dkt phys_deeponet)
while true; do
    missing=0
    for t in "${ALL_TAGS[@]}"; do
        for suf in real Test-ID Test-OOD; do
            if [ ! -f "$OUT/eval/${t}_${suf}.json" ]; then
                missing=$((missing + 1))
            fi
        done
    done
    if [ "$missing" -eq 0 ]; then
        echo ">>> ALL 27 EVAL JSONS PRESENT! $(date '+%H:%M:%S')"
        break
    fi
    echo "  [$(date '+%H:%M:%S')] Still waiting for $missing eval files..."
    sleep 30
done

echo "=== [STAGE 2] RUNNING 95% CI PAIRED SIGNIFICANCE ANALYSIS $(date '+%H:%M:%S') ==="
OMP_NUM_THREADS=1 "$PY" -u "$BENCH" \
    --mode analyze-significance \
    --bench-dir "$OUT" \
    --n-boot 10000 \
    --output-json "$OUT/v10_sota_comparison_summary.json"

echo "=== [ALL STAGE 2 BENCHMARKS & 95% CI ANALYSIS COMPLETE] $(date '+%Y-%m-%d %H:%M:%S') ==="
EOF

chmod +x "$OUT/stage2_meta_eval_and_sig.sh"
nohup bash "$OUT/stage2_meta_eval_and_sig.sh" > "$OUT/logs/stage2_eval_sig.log" 2>&1 < /dev/null &
echo $! > "$OUT/stage2_eval_sig.pid"
sleep 4
pid=$(cat "$OUT/stage2_eval_sig.pid")
echo "stage2_eval_sig pid=$pid alive=$(kill -0 "$pid" 2>/dev/null && echo YES || echo NO)"
tail -n 10 "$OUT/logs/stage2_eval_sig.log" || true
