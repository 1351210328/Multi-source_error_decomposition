#!/usr/bin/env bash
set -euo pipefail

# V11 跨机型神经对比基线 S5–S8 全流程 GPU 训练与自动正式评测脚本
# 涵盖模型：
#   - S5: phys_tnp_d    (Phys-TNP-D, ICML 2022, 2.47M 参数, lr=5e-4)
#   - S6: anp_multihead (ANP-MultiHead, ICLR 2019, 681K 参数, lr=5e-4)
#   - S7: phys_dkt      (Phys-DKT, NeurIPS 2020, 50K 参数, lr=1e-3)
#   - S8: phys_deeponet (Phys-DeepONet, Nat. Mach. Intell. 2021, 698K 参数, lr=1e-3)
# 执行策略：
#   1. 严格使用标准元训练协议（epochs=12, ep_per_epoch=3710, accum=8, val_fast=106, top_k_full_val=2）
#      在 GER-v11 (Train 7,420 / Val 2,120) 上 4 路并发独占空卡 cuda:3（每路 8 预取进程，不干扰 CPU 端主模型训练）；
#   2. 任意模型训练与全量 Val-2120 选模一旦完成，后台自动衔接该模型的全量正式评测：
#      - Real (9 台真机 12 序列 Exp1 多预算 + Exp2 单源差分 + 协议 A 天然 R)
#      - Test-ID (1,060 台，full 7 档预算 + mq/3d b=512，含逐安装记录供 95% CI 显著性检验)
#      - Test-OOD (2,400 台，同口径全量评测)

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
GPU_DEV="${GPU_DEV:-cuda:3}"
PREFETCH_W="${PREFETCH_W:-8}"
SPEC="full:8,16,32,64,128,256,512;missing_obs_q:512;missing_obs_q_rot:512"

export TMPDIR="${ROOT}/process_files/tmp"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${CODE}"

mkdir -p "${OUT}/meta" "${OUT}/eval" "${OUT}/logs" "${TMPDIR}"

launch_meta() {
  local m="$1"
  local seed="$2"
  local mdir="${OUT}/meta/${m}"
  mkdir -p "${mdir}"

  if [ -f "${mdir}/run_summary.json" ] && [ -f "${mdir}/best_val.pt" ]; then
    echo "[SKIP DONE] ${m}"
    return
  fi
  if [ -f "${OUT}/meta_${m}.pid" ]; then
    local opid
    opid=$(cat "${OUT}/meta_${m}.pid")
    if kill -0 "${opid}" 2>/dev/null; then
      echo "[SKIP RUNNING] ${m} (pid=${opid})"
      return
    fi
  fi

  echo "[$(date '+%F %T')] 启动跨机型神经基线 ${m} (device=${GPU_DEV}, workers=${PREFETCH_W}, seed=${seed})"
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${CODE}" TMPDIR="${TMPDIR}" \
  nohup "${PY}" -u "${TRAIN}" \
    --mode train-meta \
    --model "${m}" \
    --dataset-dir "${DATA}" \
    --report-dir "${REPORT}" \
    --manifest "${MANIFEST}" \
    --out-dir "${mdir}" \
    --device "${GPU_DEV}" \
    --workers "${PREFETCH_W}" \
    --epochs 12 \
    --episodes-per-epoch 3710 \
    --accum-steps 8 \
    --val-per-model-epoch 2 \
    --top-k-full-val 2 \
    --seed "${seed}" \
    > "${OUT}/logs/meta_${m}.log" 2>&1 < /dev/null &
  echo $! > "${OUT}/meta_${m}.pid"
}

launch_meta "phys_tnp_d"    20261222
launch_meta "anp_multihead" 20261224
launch_meta "phys_dkt"      20261225
launch_meta "phys_deeponet" 20261223

sleep 8
echo "=== S5–S8 GPU 启动存活校验（启动后 8 秒） ==="
for m in phys_tnp_d anp_multihead phys_dkt phys_deeponet; do
  if [ -f "${OUT}/meta/${m}/run_summary.json" ]; then
    echo "DONE: ${m}"
    continue
  fi
  pid=$(cat "${OUT}/meta_${m}.pid")
  if kill -0 "${pid}" 2>/dev/null; then
    echo "ALIVE: ${m} pid=${pid}"
    head -n 2 "${OUT}/logs/meta_${m}.log" 2>/dev/null || true
  else
    echo "DEAD IMMEDIATELY: ${m} (pid=${pid})!"
    tail -n 30 "${OUT}/logs/meta_${m}.log" || true
    exit 1
  fi
done

if [ "${AUTO_EVAL:-1}" = "1" ]; then
  echo "[$(date '+%F %T')] 开启 S5–S8 阶段二自动评测监听（随训练完成逐个衔接 Real + Test-ID + Test-OOD）..."
  META_MODELS=(anp_multihead phys_dkt phys_deeponet phys_tnp_d)
  DONE_EVAL=()

  while [ "${#DONE_EVAL[@]}" -lt "${#META_MODELS[@]}" ]; do
    progressed=0
    for m in "${META_MODELS[@]}"; do
      already=0
      for dm in "${DONE_EVAL[@]}"; do
        if [ "${dm}" = "${m}" ]; then already=1; break; fi
      done
      if [ "${already}" -eq 1 ]; then continue; fi

      summary="${OUT}/meta/${m}/run_summary.json"
      ckpt="${OUT}/meta/${m}/best_val.pt"
      if [ -f "${summary}" ] && [ -f "${ckpt}" ]; then
        progressed=1
        echo "[$(date '+%F %T')] >>> ${m} 训练与 Val-2120 选模完成，立即启动全量评测（${GPU_DEV}）..."

        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        "${PY}" -u "${BENCH}" \
          --mode eval-real \
          --tag "${m}" \
          --model-kind sota \
          --model-name "${m}" \
          --ckpt "${ckpt}" \
          --real-data-root "${REAL_ROOT}" \
          --diff-budget 256 \
          --devices "${GPU_DEV}" \
          --workers 2 \
          --output-json "${OUT}/eval/${m}_real.json" \
          --skip-existing \
          > "${OUT}/logs/eval_${m}_real.log" 2>&1

        for split in Test-ID Test-OOD; do
          echo "[$(date '+%F %T')] >>> ${m} ${split} 评测启动（${GPU_DEV}）..."
          OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
          "${PY}" -u "${BENCH}" \
            --mode eval-sim \
            --tag "${m}" \
            --model-kind sota \
            --model-name "${m}" \
            --ckpt "${ckpt}" \
            --dataset-dir "${DATA}" \
            --report-dir "${REPORT}" \
            --manifest "${MANIFEST}" \
            --split "${split}" \
            --view-budgets "${SPEC}" \
            --devices "${GPU_DEV}" \
            --workers 8 \
            --output-json "${OUT}/eval/${m}_${split}.json" \
            --skip-existing \
            > "${OUT}/logs/eval_${m}_${split}.log" 2>&1
        done

        DONE_EVAL+=("${m}")
        echo "[$(date '+%F %T')] >>> ${m} 全量评测完成（${#DONE_EVAL[@]}/${#META_MODELS[@]}）"
      fi
    done

    # 若仍有未完成模型且对应训练进程异常退出，记录告警
    if [ "${progressed}" -eq 0 ] && [ "${#DONE_EVAL[@]}" -lt "${#META_MODELS[@]}" ]; then
      all_dead=1
      for m in "${META_MODELS[@]}"; do
        if [ ! -f "${OUT}/meta/${m}/run_summary.json" ] && [ -f "${OUT}/meta_${m}.pid" ]; then
          mpid=$(cat "${OUT}/meta_${m}.pid")
          if kill -0 "${mpid}" 2>/dev/null; then
            all_dead=0
          fi
        fi
      done
      if [ "${all_dead}" -eq 1 ]; then
        echo "[ERROR] 存在未产出 run_summary.json 的 S5–S8 训练进程已异常退出，请检查 ${OUT}/logs/meta_*.log！"
        exit 1
      fi
      sleep 30
    fi
  done

  echo "[$(date '+%F %T')] ALL_V11_SOTA_META_S5_S8_TRAIN_AND_EVAL_DONE"
fi
