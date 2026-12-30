#!/usr/bin/env bash
set -euo pipefail

# V11 方案 A+ 主模型 EC-NREML-Het (M=160, d=80, 304,275 参数) 三随机种子并发重训与自动全量评测总控脚本
# 说明：
#   - 仅在方案 A 基础上收紧 code/src/models/ec_nreml.py 中 Zone-2 刚体弱数值稳态 Tikhonov 阻尼上限至 0.01
#     （lam_g2 ∈ [7.5e-5, 0.01]，保证可辨识模态 <= 1% 收缩偏差且与 lam_e 同量级），其余代码与数据集零改动；
#   - 经 60-episode 实测 20 核 cpu-mp 吞吐较满载 RTX A6000 快 3.03 倍，采用 3 种子 × 20 workers 并发（60/144 核）；
#   - 输出至独立目录 ec_nreml_het_m160_planA_plus_3seed/，完整保留首轮与方案 A 全部记录供前后对照；
#   - 3 种子全部收敛后自动衔接冠军晋升、训练后 5 项物理对称契约审计与四路全量正式评测。

ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
V11="${ROOT}/v11"
CODE="${V11}/code"
DATA="${ROOT}/datasets/virtual/ger_v11_formal_309daf1e"
REPORT="${ROOT}/datasets/virtual/audit_v11"
MANIFEST="${CODE}/configs/split_manifest.v11.json"
OUT_ROOT="${V11}/results/champion_training/ec_nreml_het_m160_planA_plus_3seed"
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"
export TMPDIR="${ROOT}/process_files/tmp"

mkdir -p "${OUT_ROOT}" "${TMPDIR}"

PLANA_PLUS_KW='{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 160, "use_heteroscedastic_noise": true, "use_reml_snr_calibration": true}'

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

  echo "[$(date '+%F %T')] 启动 V11 方案 A+ 主模型 ${name} (seed=${seed}, workers=20)"
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${CODE}" TMPDIR="${TMPDIR}" \
  nohup "${PY}" -u "${CODE}/scripts/run_train_v11.py" \
    --route ec_nreml \
    --dataset-dir "${DATA}" \
    --report-dir "${REPORT}" \
    --out-dir "${out}" \
    --manifest "${MANIFEST}" \
    --model-kwargs "${PLANA_PLUS_KW}" \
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

launch_seed "ec_v11_planA_plus_s1" 20261220
launch_seed "ec_v11_planA_plus_s2" 20261224
launch_seed "ec_v11_planA_plus_s3" 20261230

sleep 6
echo "=== 存活与启动头校验（启动后 6 秒） ==="
PIDS=()
for name in ec_v11_planA_plus_s1 ec_v11_planA_plus_s2 ec_v11_planA_plus_s3; do
  if [ -f "${OUT_ROOT}/${name}/run_summary.json" ]; then
    echo "DONE: ${name}"
    continue
  fi
  pid=$(cat "${OUT_ROOT}/${name}/pid")
  if kill -0 "${pid}" 2>/dev/null; then
    echo "ALIVE: ${name} pid=${pid}"
    head -n 3 "${OUT_ROOT}/${name}/train.log" 2>/dev/null || true
    PIDS+=("${pid}")
  else
    echo "DEAD IMMEDIATELY: ${name} (pid=${pid})!"
    tail -n 40 "${OUT_ROOT}/${name}/train.log" || true
    exit 1
  fi
done
echo "[$(date '+%F %T')] 全部 3 种子 V11 方案 A+ 主模型后台训练已成功拉起（合计 60 workers）。"

# 等待 3 个训练进程全部结束后自动执行冠军晋升与四路正式评测（可安全离线托管）
if [ "${AUTO_EVAL:-1}" = "1" ]; then
  echo "[$(date '+%F %T')] 开启自动托管等待：3 种子全数完成后将自动触发冠军晋升与四路全量评测..."
  for pid in "${PIDS[@]}"; do
    while kill -0 "${pid}" 2>/dev/null; do
      sleep 30
    done
  done
  for name in ec_v11_planA_plus_s1 ec_v11_planA_plus_s2 ec_v11_planA_plus_s3; do
    if [ ! -f "${OUT_ROOT}/${name}/run_summary.json" ]; then
      echo "[ERROR] ${name} 退出但缺少 run_summary.json，终止自动评测！"
      exit 1
    fi
  done
  echo "[$(date '+%F %T')] 全部 3 种子训练完成！立即启动冠军选模与四路正式评测..."
  bash "${V11}/results/process_scripts/promote_and_eval_v11_planA_plus_champion.sh"
fi
