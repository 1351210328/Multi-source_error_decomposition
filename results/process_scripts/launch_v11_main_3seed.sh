#!/usr/bin/env bash
set -euo pipefail

# V11 主模型 EC-NREML-Het (M=160, d=80, 302,031 参数) 三随机种子并发重训与全量 Val-2120 选模启动脚本
# 说明：
#   - 架构与全部训练超参、随机种子（20261220 / 20261224 / 20261230）与 V10 正式冠军严格同口径对齐；
#   - 不运行任何消融实验或 SOTA 对比基线，仅训练主模型三随机种子并基于全量 Validation-2120 择优；
#   - 采用 cpu-mp 数据并行（每种子 workers=20 严格匹配 accum_steps=20，三进程合计 60 / 144 核）。

ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
V11="${ROOT}/v11"
CODE="${V11}/code"
DATA="${ROOT}/datasets/virtual/ger_v11_formal_309daf1e"
REPORT="${ROOT}/datasets/virtual/audit_v11"
MANIFEST="${CODE}/configs/split_manifest.v11.json"
OUT_ROOT="${V11}/results/champion_training/ec_nreml_het_m160_3seed"
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"
export TMPDIR="${ROOT}/process_files/tmp"

mkdir -p "${OUT_ROOT}" "${TMPDIR}"

HET_KW='{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 160, "use_heteroscedastic_noise": true}'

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

  echo "[$(date '+%F %T')] 启动 V11 主模型 ${name} (seed=${seed}, workers=20)"
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${CODE}" TMPDIR="${TMPDIR}" \
  nohup "${PY}" -u "${CODE}/scripts/run_train_v11.py" \
    --route ec_nreml \
    --dataset-dir "${DATA}" \
    --report-dir "${REPORT}" \
    --out-dir "${out}" \
    --manifest "${MANIFEST}" \
    --model-kwargs "${HET_KW}" \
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

launch_seed "ec_v11_het_s1" 20261220
launch_seed "ec_v11_het_s2" 20261224
launch_seed "ec_v11_het_s3" 20261230

sleep 5
echo "=== 存活校验（启动后 5 秒） ==="
PIDS=()
for name in ec_v11_het_s1 ec_v11_het_s2 ec_v11_het_s3; do
  if [ -f "${OUT_ROOT}/${name}/run_summary.json" ]; then
    echo "DONE: ${name}"
    continue
  fi
  pid=$(cat "${OUT_ROOT}/${name}/pid")
  if kill -0 "${pid}" 2>/dev/null; then
    echo "ALIVE: ${name} pid=${pid}"
    PIDS+=("${pid}")
  else
    echo "DEAD IMMEDIATELY: ${name} (pid=${pid})!"
    tail -n 40 "${OUT_ROOT}/${name}/train.log" || true
    exit 1
  fi
done

echo "全部 3 种子 V11 主模型训练已成功启动（合计 60 workers），等待全部完成..."
FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "${pid}"; then
    FAIL=1
  fi
done
echo "=== 3 种子等待结束 (FAIL=${FAIL}) ==="
for name in ec_v11_het_s1 ec_v11_het_s2 ec_v11_het_s3; do
  if [ -f "${OUT_ROOT}/${name}/run_summary.json" ]; then
    echo "[OK] ${name}: run_summary.json ready"
  else
    echo "[MISSING] ${name}: run_summary.json missing!"
    tail -n 30 "${OUT_ROOT}/${name}/train.log" || true
    FAIL=1
  fi
done
exit "${FAIL}"
