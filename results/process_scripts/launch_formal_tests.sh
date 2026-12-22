#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
SHA="f772a1546e176486d1f1084d23c7b2dc3f430420"
CODE="$ROOT/code/releases/$SHA"
OUT="$ROOT/experiments/v10_formal_test_81aef562"
mkdir -p "$OUT/real" "$OUT/sim_std" "$OUT/sim_miss_lowb" "$OUT/sim_b512_3seed" "$OUT/logs"

cat <<'EOF' > "$OUT/gpu_master_queue.sh"
#!/usr/bin/env bash
set -euo pipefail

PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"
ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
SHA="f772a1546e176486d1f1084d23c7b2dc3f430420"
CODE="$ROOT/code/releases/$SHA"
DATA="$ROOT/datasets/ger_v10_formal_b4605a65"
REP="$ROOT/reports/ger_v10_formal_b4605a65"
MAN="$CODE/configs/split_manifest_v6.json"
REAL_ROOT="$ROOT/V8"
OUT="$ROOT/experiments/v10_formal_test_81aef562"
SCRIPT="$CODE/V10/scripts/run_formal_test_suite_v10.py"

CK_V4_HET_S2="$ROOT/experiments/v10_selected_champion/ec_nreml_v4_het_m160_best_val.pt"
CK_V4_HET_S1="$ROOT/experiments/v10_rigorous_multiseed_5f2bc066/C2_m160_het_s1/best_val.pt"
CK_V4_HET_S3="$ROOT/experiments/v10_rigorous_multiseed_5f2bc066/C2_m160_het_s3/best_val.pt"
CK_V4_HOMO_S3="$ROOT/experiments/v10_rigorous_multiseed_5f2bc066/C1_m160_homo_s3/best_val.pt"
CK_V4_HOMO_S1="$ROOT/experiments/v10_rigorous_ablation_5f2bc066/B2_ec_m160_d80/best_val.pt"
CK_V4_HOMO_S2="$ROOT/experiments/v10_rigorous_multiseed_5f2bc066/C1_m160_homo_s2/best_val.pt"
CK_V3_HOMO="$ROOT/experiments/v10_rigorous_elbow_5f2bc066/ec_base_20ep/best_val.pt"
CK_PO_V3="$ROOT/experiments/v10_rigorous_elbow_5f2bc066/po_icnp_v3_tuned/best_val.pt"
CK_JS_V3="$ROOT/experiments/v10_rigorous_elbow_5f2bc066/js_pno_v3_tuned/best_val.pt"
CK_PFG_V2="$ROOT/experiments/v10_round3_3cee1d76/pfg_vnp_v2_clean/best_val.pt"

pick_free_gpus() {
    local free
    free=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.free --format=csv,noheader,nounits \
        | awk -F',' '{gsub(/ /,"",$1); gsub(/ /,"",$2); gsub(/ /,"",$3); if ($3+0 >= 15000 && $2+0 <= 50) printf "cuda:%s,", $1}' \
        | sed 's/,$//')
    if [ -z "$free" ]; then
        # Relax utilization filter if memory >= 18 GB free
        free=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
            | awk -F',' '{gsub(/ /,"",$1); gsub(/ /,"",$2); if ($2+0 >= 18000) printf "cuda:%s,", $1}' \
            | sed 's/,$//')
    fi
    if [ -z "$free" ]; then
        echo "cpu"
    else
        echo "$free"
    fi
}

run_sim_job() {
    local sub="$1"
    local tag="$2"
    local ckpt="$3"
    local split="$4"
    local spec="$5"
    local out_json="$OUT/$sub/${tag}_${split}.json"
    if [ -f "$out_json" ]; then
        echo "[SKIP DONE] $out_json"
        return
    fi
    local devs
    devs=$(pick_free_gpus)
    local workers=16
    if [ "$devs" = "cpu" ]; then
        workers=24
    else
        local ngpu
        ngpu=$(echo "$devs" | tr ',' '\n' | wc -l)
        if [ "$ngpu" -eq 1 ]; then
            workers=10
        else
            workers=16
        fi
    fi
    echo ">>> [$(date '+%H:%M:%S')] SIM $sub | $tag | $split | devs=$devs workers=$workers"
    OMP_NUM_THREADS=1 "$PY" -u "$SCRIPT" \
        --mode sim \
        --tag "$tag" \
        --ckpt "$ckpt" \
        --dataset-dir "$DATA" \
        --report-dir "$REP" \
        --manifest "$MAN" \
        --split "$split" \
        --view-budgets "$spec" \
        --devices "$devs" \
        --workers "$workers" \
        --output-json "$out_json" \
        --skip-existing
}

echo "============================================================"
echo "[PHASE A] BLOCK 5: REAL ROBOTS (10 GPU CHECKPOINTS, 4-WAY CONCURRENT ON FREE GPUS)"
echo "============================================================"
REAL_ITEMS=(
    "ec_v4_het_s2|$CK_V4_HET_S2"
    "ec_v4_homo_s3|$CK_V4_HOMO_S3"
    "ec_v3_homo|$CK_V3_HOMO"
    "po_icnp_v3|$CK_PO_V3"
    "js_pno_v3|$CK_JS_V3"
    "pfg_vnp_v2|$CK_PFG_V2"
    "ec_v4_het_s1|$CK_V4_HET_S1"
    "ec_v4_het_s3|$CK_V4_HET_S3"
    "ec_v4_homo_s1|$CK_V4_HOMO_S1"
    "ec_v4_homo_s2|$CK_V4_HOMO_S2"
)

DEVS_A=$(pick_free_gpus)
IFS=',' read -r -a DEV_ARR <<< "$DEVS_A"
N_DEV=${#DEV_ARR[@]}
MAX_PAR=4
if [ "$DEVS_A" = "cpu" ]; then MAX_PAR=4; elif [ "$N_DEV" -eq 1 ]; then MAX_PAR=2; fi
echo "Phase A devices=${DEVS_A} (parallel=$MAX_PAR)"

idx=0
pids=()
for item in "${REAL_ITEMS[@]}"; do
    tag="${item%%|*}"
    ckpt="${item#*|}"
    out_json="$OUT/real/${tag}_real.json"
    if [ -f "$out_json" ]; then
        echo "[SKIP DONE] $out_json"
        continue
    fi
    dev="${DEV_ARR[$((idx % N_DEV))]}"
    idx=$((idx + 1))
    echo ">>> [$(date '+%H:%M:%S')] LAUNCH REAL $tag on $dev"
    OMP_NUM_THREADS=1 "$PY" -u "$SCRIPT" \
        --mode real \
        --tag "$tag" \
        --ckpt "$ckpt" \
        --real-data-root "$REAL_ROOT" \
        --diff-budget 256 \
        --devices "$dev" \
        --workers 1 \
        --output-json "$out_json" \
        --skip-existing \
        > "$OUT/logs/real_${tag}.log" 2>&1 &
    pids+=($!)
    if [ "${#pids[@]}" -ge "$MAX_PAR" ]; then
        wait -n
        # prune finished pids
        new_pids=()
        for p in "${pids[@]}"; do
            if kill -0 "$p" 2>/dev/null; then new_pids+=("$p"); fi
        done
        pids=("${new_pids[@]}")
    fi
done
for p in "${pids[@]}"; do
    wait "$p"
done
echo "[PHASE A COMPLETE] $(date '+%Y-%m-%d %H:%M:%S')"

echo "============================================================"
echo "[PHASE B] BLOCK 1+2: 6 PRIMARY GPU MODELS ON Test-ID & Test-OOD"
echo "============================================================"
SPEC_STD="full:8,16,32,64,128,256,512;missing_obs_q:512;missing_obs_q_rot:512"
PRIMARY_GPU=(
    "ec_v4_het_s2|$CK_V4_HET_S2"
    "ec_v4_homo_s3|$CK_V4_HOMO_S3"
    "ec_v3_homo|$CK_V3_HOMO"
    "po_icnp_v3|$CK_PO_V3"
    "js_pno_v3|$CK_JS_V3"
    "pfg_vnp_v2|$CK_PFG_V2"
)
for item in "${PRIMARY_GPU[@]}"; do
    tag="${item%%|*}"
    ckpt="${item#*|}"
    run_sim_job "sim_std" "$tag" "$ckpt" "Test-ID"  "$SPEC_STD"
    run_sim_job "sim_std" "$tag" "$ckpt" "Test-OOD" "$SPEC_STD"
done
echo "[PHASE B COMPLETE] $(date '+%Y-%m-%d %H:%M:%S')"

echo "============================================================"
echo "[PHASE C] BLOCK 3: 6 MODELS MISSING-ENCODER LOW-BUDGET CHALLENGE"
echo "============================================================"
SPEC_LOWB="missing_obs_q:8,16,32,64,128,256;missing_obs_q_rot:8,16,32,64,128,256"
for item in "${PRIMARY_GPU[@]}"; do
    tag="${item%%|*}"
    ckpt="${item#*|}"
    run_sim_job "sim_miss_lowb" "$tag" "$ckpt" "Test-ID"  "$SPEC_LOWB"
    run_sim_job "sim_miss_lowb" "$tag" "$ckpt" "Test-OOD" "$SPEC_LOWB"
done
echo "[PHASE C COMPLETE] $(date '+%Y-%m-%d %H:%M:%S')"

echo "============================================================"
echo "[PHASE D] BLOCK 4: 4 EXTRA SEEDS FOR 3-SEED WINNER'S-CURSE CHECK"
echo "============================================================"
SPEC_B512="full:512;missing_obs_q:512;missing_obs_q_rot:512"
EXTRA_SEEDS=(
    "ec_v4_het_s1|$CK_V4_HET_S1"
    "ec_v4_het_s3|$CK_V4_HET_S3"
    "ec_v4_homo_s1|$CK_V4_HOMO_S1"
    "ec_v4_homo_s2|$CK_V4_HOMO_S2"
)
for item in "${EXTRA_SEEDS[@]}"; do
    tag="${item%%|*}"
    ckpt="${item#*|}"
    run_sim_job "sim_b512_3seed" "$tag" "$ckpt" "Test-ID"  "$SPEC_B512"
    run_sim_job "sim_b512_3seed" "$tag" "$ckpt" "Test-OOD" "$SPEC_B512"
done
echo "[ALL GPU FORMAL TEST PHASES COMPLETE] $(date '+%Y-%m-%d %H:%M:%S')"
EOF

cat <<'EOF' > "$OUT/cpu_side_queue.sh"
#!/usr/bin/env bash
set -euo pipefail

PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"
ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
SHA="f772a1546e176486d1f1084d23c7b2dc3f430420"
CODE="$ROOT/code/releases/$SHA"
DATA="$ROOT/datasets/ger_v10_formal_b4605a65"
REP="$ROOT/reports/ger_v10_formal_b4605a65"
MAN="$CODE/configs/split_manifest_v6.json"
REAL_ROOT="$ROOT/V8"
OUT="$ROOT/experiments/v10_formal_test_81aef562"
SCRIPT="$CODE/V10/scripts/run_formal_test_suite_v10.py"
CK_SE="$ROOT/experiments/v10_round2_f837a8ba/se_pddeq/best_val.pt"
SPEC_STD="full:8,16,32,64,128,256,512;missing_obs_q:512;missing_obs_q_rot:512"

echo ">>> [$(date '+%H:%M:%S')] CPU-SIDE: se_pddeq_v2 REAL"
OMP_NUM_THREADS=1 "$PY" -u "$SCRIPT" \
    --mode real \
    --tag "se_pddeq_v2" \
    --ckpt "$CK_SE" \
    --real-data-root "$REAL_ROOT" \
    --diff-budget 256 \
    --devices "cpu" \
    --workers 2 \
    --output-json "$OUT/real/se_pddeq_v2_real.json" \
    --skip-existing

echo ">>> [$(date '+%H:%M:%S')] CPU-SIDE: se_pddeq_v2 Test-ID"
OMP_NUM_THREADS=1 "$PY" -u "$SCRIPT" \
    --mode sim \
    --tag "se_pddeq_v2" \
    --ckpt "$CK_SE" \
    --dataset-dir "$DATA" \
    --report-dir "$REP" \
    --manifest "$MAN" \
    --split "Test-ID" \
    --view-budgets "$SPEC_STD" \
    --devices "cpu" \
    --workers 20 \
    --output-json "$OUT/sim_std/se_pddeq_v2_Test-ID.json" \
    --skip-existing

echo ">>> [$(date '+%H:%M:%S')] CPU-SIDE: se_pddeq_v2 Test-OOD"
OMP_NUM_THREADS=1 "$PY" -u "$SCRIPT" \
    --mode sim \
    --tag "se_pddeq_v2" \
    --ckpt "$CK_SE" \
    --dataset-dir "$DATA" \
    --report-dir "$REP" \
    --manifest "$MAN" \
    --split "Test-OOD" \
    --view-budgets "$SPEC_STD" \
    --devices "cpu" \
    --workers 20 \
    --output-json "$OUT/sim_std/se_pddeq_v2_Test-OOD.json" \
    --skip-existing

echo "[CPU-SIDE QUEUE COMPLETE] $(date '+%Y-%m-%d %H:%M:%S')"
EOF

chmod +x "$OUT/gpu_master_queue.sh" "$OUT/cpu_side_queue.sh"

nohup bash "$OUT/gpu_master_queue.sh" > "$OUT/logs/gpu_master_queue.log" 2>&1 < /dev/null &
echo $! > "$OUT/gpu_queue.pid"
nohup bash "$OUT/cpu_side_queue.sh" > "$OUT/logs/cpu_side_queue.log" 2>&1 < /dev/null &
echo $! > "$OUT/cpu_queue.pid"

sleep 20
echo "=== VERIFY RELAUNCH ==="
echo "gpu_queue pid=$(cat "$OUT/gpu_queue.pid") alive=$(kill -0 $(cat "$OUT/gpu_queue.pid") 2>/dev/null && echo YES || echo NO)"
echo "cpu_queue pid=$(cat "$OUT/cpu_queue.pid") alive=$(kill -0 $(cat "$OUT/cpu_queue.pid") 2>/dev/null && echo YES || echo NO)"
echo "--- gpu_master_queue.log tail ---"
tail -n 15 "$OUT/logs/gpu_master_queue.log"
echo "--- cpu_side_queue.log tail ---"
tail -n 15 "$OUT/logs/cpu_side_queue.log"
