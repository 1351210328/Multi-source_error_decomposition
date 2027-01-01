#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# V11 阶段二：经典单机对比基线 S1–S4 验证调参、全量评测、冻结冠军逐安装建档与全套 S1–S8 95% CI 显著性检验
# 说明：
#   - 跨机型神经基线 S5–S8 已在 GPU 3 全部完训与完测（eval/{phys_tnp_d,anp_multihead,phys_dkt,phys_deeponet}_*.json）；
#   - 本脚本在 CPU 多核上依次/并发完成：
#     1) S1–S4 在 GER-v11 Validation 上公平网格调参并输出 tuned_classical_sota_configs.json；
#     2) 冻结最终主模型冠军 EC-NREML 方案 A+（复用 run_sota_benchmark 统计口令 tag=champion_ec_v4_het 供配对显著性对齐）
#        与 S1–S4 全量评测（Real 9机12序 Exp1+Exp2+协议A天然R、Test-ID 1,060、Test-OOD 2,400）；
#     3) 统一运行 10,000 次配对 Bootstrap 95% CI + Holm-Bonferroni 校正显著性检验，输出 v11_sota_comparison_summary.json。
# =============================================================================

ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
V11="${ROOT}/v11"
CODE="${V11}/code"
DATA="${ROOT}/datasets/virtual/ger_v11_formal_309daf1e"
REPORT="${ROOT}/datasets/virtual/audit_v11"
MANIFEST="${CODE}/configs/split_manifest.v11.json"
REAL_ROOT="${ROOT}/datasets/real"
OUT="${V11}/results/sota_benchmarks"
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"
TRAIN="${CODE}/scripts/train_sota_baselines_v11.py"
BENCH="${CODE}/scripts/run_sota_benchmark_v11.py"
CK_CHAMP="${V11}/results/champion/ec_nreml_v11_planA_plus_het_m160_best_val.pt"
CLS_CFG="${OUT}/tuned_classical_sota_configs.json"
SPEC="full:8,16,32,64,128,256,512;missing_obs_q:512;missing_obs_q_rot:512"

export TMPDIR="${ROOT}/process_files/tmp"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${CODE}"

mkdir -p "${OUT}/eval" "${OUT}/logs" "${TMPDIR}"

echo "[$(date '+%F %T')] === STEP 1: 经典单机 SOTA (S1–S4) 在 GER-v11 Validation 上公平网格调参 ==="
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
"${PY}" -u "${TRAIN}" \
  --mode tune-classical \
  --dataset-dir "${DATA}" \
  --report-dir "${REPORT}" \
  --manifest "${MANIFEST}" \
  --val-per-model 3 \
  --full-val-winner \
  --workers 32 \
  --output-json "${CLS_CFG}" \
  --resume \
  > "${OUT}/logs/tune_classical_s1_s4.log" 2>&1

echo "[$(date '+%F %T')] STEP 1 完成！已冻结 S1–S4 验证最优超参表: ${CLS_CFG}"

echo "[$(date '+%F %T')] === STEP 2: 并发评测冻结冠军方案 A+ 与 S1–S4 (Real + Test-ID + Test-OOD) ==="

eval_champion() {
  echo "[$(date '+%F %T')] [CHAMP] 开始全量逐安装口径评测..."
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  "${PY}" -u "${BENCH}" \
    --mode eval-real --tag champion_ec_v4_het --model-kind v11_ckpt --model-name ec_v11_planA_plus_s3 \
    --ckpt "${CK_CHAMP}" --real-data-root "${REAL_ROOT}" --diff-budget 256 \
    --devices cpu --workers 4 \
    --output-json "${OUT}/eval/champion_ec_v4_het_real.json" --skip-existing \
    > "${OUT}/logs/eval_champion_real.log" 2>&1

  for split in Test-ID Test-OOD; do
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    "${PY}" -u "${BENCH}" \
      --mode eval-sim --tag champion_ec_v4_het --model-kind v11_ckpt --model-name ec_v11_planA_plus_s3 \
      --ckpt "${CK_CHAMP}" --dataset-dir "${DATA}" --report-dir "${REPORT}" --manifest "${MANIFEST}" \
      --split "${split}" --view-budgets "${SPEC}" --devices cpu --workers 14 \
      --output-json "${OUT}/eval/champion_ec_v4_het_${split}.json" --skip-existing \
      > "${OUT}/logs/eval_champion_${split}.log" 2>&1
  done
  echo "[$(date '+%F %T')] [CHAMP] 评测完成！"
}

eval_classical() {
  local m="$1"
  local sim_w="$2"
  echo "[$(date '+%F %T')] [SOTA-${m}] 开始全量评测 (workers=${sim_w})..."
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  "${PY}" -u "${BENCH}" \
    --mode eval-real --tag "${m}" --model-kind sota --model-name "${m}" \
    --classical-configs-json "${CLS_CFG}" --real-data-root "${REAL_ROOT}" --diff-budget 256 \
    --devices cpu --workers 4 \
    --output-json "${OUT}/eval/${m}_real.json" --skip-existing \
    > "${OUT}/logs/eval_${m}_real.log" 2>&1

  for split in Test-ID Test-OOD; do
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    "${PY}" -u "${BENCH}" \
      --mode eval-sim --tag "${m}" --model-kind sota --model-name "${m}" \
      --classical-configs-json "${CLS_CFG}" --dataset-dir "${DATA}" --report-dir "${REPORT}" --manifest "${MANIFEST}" \
      --split "${split}" --view-budgets "${SPEC}" --devices cpu --workers "${sim_w}" \
      --output-json "${OUT}/eval/${m}_${split}.json" --skip-existing \
      > "${OUT}/logs/eval_${m}_${split}.log" 2>&1
  done
  echo "[$(date '+%F %T')] [SOTA-${m}] 评测完成！"
}

# 5 路并发（14 + 10 + 12 + 12 + 16 = 64 核，高效无过载）
eval_champion &
PID_C=$!
eval_classical "poe_vjm_ls"        10 &
PID_S1=$!
eval_classical "poe_vjm_kron_krig" 12 &
PID_S2=$!
eval_classical "universal_reml_gp" 12 &
PID_S3=$!
eval_classical "phys_res_mlp"      16 &
PID_S4=$!

wait "${PID_C}" "${PID_S1}" "${PID_S2}" "${PID_S3}" "${PID_S4}"
echo "[$(date '+%F %T')] STEP 2 全部 5 路评测完成！开始核验全套 27 份 JSON 文件..."

ALL_TAGS=(champion_ec_v4_het poe_vjm_ls poe_vjm_kron_krig universal_reml_gp phys_res_mlp phys_tnp_d anp_multihead phys_dkt phys_deeponet)
for t in "${ALL_TAGS[@]}"; do
  for suf in real Test-ID Test-OOD; do
    if [ ! -f "${OUT}/eval/${t}_${suf}.json" ]; then
      echo "[ERROR] 缺少评测文件: ${OUT}/eval/${t}_${suf}.json"
      exit 1
    fi
  done
done

echo "[$(date '+%F %T')] === STEP 3: 运行全套 9 模型（冠军方案 A+ vs S1–S8）95% CI 配对显著性检验 ==="
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
"${PY}" -u "${BENCH}" \
  --mode analyze-significance \
  --bench-dir "${OUT}" \
  --n-boot 10000 \
  --output-json "${OUT}/v11_sota_comparison_summary.json" \
  > "${OUT}/logs/analyze_significance_v11.log" 2>&1

cp -f "${OUT}/v11_sota_comparison_summary.json" "${V11}/results/summaries/v11_sota_comparison_summary.json"
cp -f "${CLS_CFG}" "${V11}/results/summaries/v11_tuned_classical_sota_configs.json"
echo "[$(date '+%F %T')] ALL_V11_SOTA_S1_S8_AND_SIG_DONE"
