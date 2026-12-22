#!/usr/bin/env bash
set -euo pipefail

OUT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/experiments/v10_formal_test_81aef562"

cat <<'EOF' > "$OUT/gpu_phase_cd_queue.sh"
#!/usr/bin/env bash
set -euo pipefail

PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"
ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
SHA="f772a1546e176486d1f1084d23c7b2dc3f430420"
CODE="$ROOT/code/releases/$SHA"
DATA="$ROOT/datasets/ger_v10_formal_b4605a65"
REP="$ROOT/reports/ger_v10_formal_b4605a65"
MAN="$CODE/configs/split_manifest_v6.json"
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

pick_free_gpus_prefer1() {
    local free
    free=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | awk -F',' '{gsub(/ /,"",$1); gsub(/ /,"",$2); if ($2+0 >= 18000) print $1}' \
        | sort -r | awk '{printf "cuda:%s,", $1}' | sed 's/,$//')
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
    local lock_dir="$OUT/$sub/.lock_${tag}_${split}"
    if [ -f "$out_json" ]; then
        echo "[SKIP DONE] $out_json"
        return
    fi
    if ! mkdir "$lock_dir" 2>/dev/null; then
        echo "[SKIP LOCKED] $out_json"
        return
    fi
    trap 'rmdir "$lock_dir" 2>/dev/null || true' RETURN
    local devs
    devs=$(pick_free_gpus_prefer1)
    local workers=15
    if [ "$devs" = "cpu" ]; then workers=24; fi
    echo ">>> [$(date '+%H:%M:%S')] PAR-GPU $sub | $tag | $split | devs=$devs workers=$workers"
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
    rmdir "$lock_dir" 2>/dev/null || true
}

echo "=== PARALLEL STREAM: PHASE D (BLOCK 4: 3-SEED B=512) ==="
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

echo "=== PARALLEL STREAM: PHASE C REVERSE (BLOCK 3: MISSING-ENCODER LOW-BUDGET) ==="
SPEC_LOWB="missing_obs_q:8,16,32,64,128,256;missing_obs_q_rot:8,16,32,64,128,256"
PRIMARY_REV=(
    "pfg_vnp_v2|$CK_PFG_V2"
    "js_pno_v3|$CK_JS_V3"
    "po_icnp_v3|$CK_PO_V3"
    "ec_v3_homo|$CK_V3_HOMO"
    "ec_v4_homo_s3|$CK_V4_HOMO_S3"
    "ec_v4_het_s2|$CK_V4_HET_S2"
)
for item in "${PRIMARY_REV[@]}"; do
    tag="${item%%|*}"
    ckpt="${item#*|}"
    run_sim_job "sim_miss_lowb" "$tag" "$ckpt" "Test-OOD" "$SPEC_LOWB"
    run_sim_job "sim_miss_lowb" "$tag" "$ckpt" "Test-ID"  "$SPEC_LOWB"
done
echo "[PARALLEL PHASE CD COMPLETE] $(date '+%Y-%m-%d %H:%M:%S')"
EOF

chmod +x "$OUT/gpu_phase_cd_queue.sh"
nohup bash "$OUT/gpu_phase_cd_queue.sh" > "$OUT/logs/gpu_phase_cd_queue.log" 2>&1 < /dev/null &
echo $! > "$OUT/gpu_cd_queue.pid"
sleep 5
echo "gpu_cd_queue pid=$(cat "$OUT/gpu_cd_queue.pid") alive=$(kill -0 $(cat "$OUT/gpu_cd_queue.pid") 2>/dev/null && echo YES || echo NO)"
tail -n 10 "$OUT/logs/gpu_phase_cd_queue.log"
