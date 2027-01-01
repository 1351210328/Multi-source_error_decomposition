#!/usr/bin/env bash
set -euo pipefail

# V11 方案 A 主模型 EC-NREML-Het (M=160, d=80, 304,275 参数) 三随机种子并发重训脚本
# 说明：
#   - 仅采用方案 A 修复后的唯一方法文件 code/src/models/ec_nreml.py，损失函数、指标与数据集均零改动；
#   - 经端到端 60-episode 实测，20 核 cpu-mp 并发吞吐（162.7 ms/ep）较满载 RTX A6000 单卡（493.3 ms/ep）快 3.03 倍，
#     因此采用 3 种子 × 20 workers 并发（合计 60/144 核），以最短墙钟时间（约 6 小时）完成全部 16 轮与全量 Val-2120 选模；
#   - 输出至独立目录 ec_nreml_het_m160_planA_3seed/，完整保留此前首轮记录供前后精确对照。

ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
V11="${ROOT}/v11"
CODE="${V11}/code"
DATA="${ROOT}/datasets/virtual/ger_v11_formal_309daf1e"
REPORT="${ROOT}/datasets/virtual/audit_v11"
MANIFEST="${CODE}/configs/split_manifest.v11.json"
OUT_ROOT="${V11}/results/champion_training/ec_nreml_het_m160_planA_3seed"
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"
export TMPDIR="${ROOT}/process_files/tmp"

mkdir -p "${OUT_ROOT}" "${TMPDIR}"

PLANA_KW='{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 160, "use_heteroscedastic_noise": true, "use_reml_snr_calibration": true}'

launch_seed() {
  local name="$1"
  local seed="$2"
  local out="${OUT_ROOT}/${name}"
  mkdir -p "${out}"

  if [ -f "${out}/run_summary.json" ]; then
    echo "[SKIP DONE] ${name}"
    return
  fi
  if [ -f "${out}/pid" ]; then
    local old_pid
    old_pid=$(cat "${out}/pid")
    if kill -0 "${old_pid}" 2>/dev/null; then
      echo "[SKIP RUNNING] ${name} (pid=${old_pid})"
      return
    fi
  fi

  echo "[$(date '+%F %T')] 启动 V11 方案 A 主模型 ${name} (seed=${seed}, workers=20)"
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${CODE}" TMPDIR="${TMPDIR}" \
  nohup "${PY}" -u "${CODE}/scripts/run_train_v11.py" \
    --route ec_nreml \
    --dataset-dir "${DATA}" \
    --report-dir "${REPORT}" \
    --out-dir "${out}" \
    --manifest "${MANIFEST}" \
    --model-kwargs "${PLANA_KW}" \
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
    --workers 20 \
    --seed "${seed}" \
    --device cpu-mp \
    > "${out}/train.log" 2>&1 < /dev/null &
  echo $! > "${out}/pid"
}

launch_seed "ec_v11_planA_s1" 20261220
launch_seed "ec_v11_planA_s2" 20261224
launch_seed "ec_v11_planA_s3" 20261230

sleep 6
echo "=== 存活与启动头校验（启动后 6 秒） ==="
for name in ec_v11_planA_s1 ec_v11_planA_s2 ec_v11_planA_s3; do
  if [ -f "${OUT_ROOT}/${name}/run_summary.json" ]; then
    echo "DONE: ${name}"
    continue
  fi
  pid=$(cat "${OUT_ROOT}/${name}/pid")
  if kill -0 "${pid}" 2>/dev/null; then
    echo "ALIVE: ${name} pid=${pid}"
    head -n 3 "${OUT_ROOT}/${name}/train.log" 2>/dev/null || true
  else
    echo "DEAD IMMEDIATELY: ${name} (pid=${pid})!"
    tail -n 40 "${OUT_ROOT}/${name}/train.log" || true
    exit 1
  fi
done
echo "全部 3 种子 V11 方案 A 主模型后台训练已成功拉起（合计 60 workers）。"
