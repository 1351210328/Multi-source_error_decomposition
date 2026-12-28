#!/usr/bin/env bash
set -euo pipefail

# 以正式冠军 EC-NREML-Het (M=160, seed=20261224) 为唯一锚点的 5 组纯减法单因素消融并发启动脚本
# 说明：
#   - A5（移除异方差头）直接复用已有的同种子训练产物 C1_m160_homo_s2，避免重复计算；
#   - 本脚本启动其余 5 组单开关纯减法消融（A1/A2/A3/A4/A6），全部训练超参与冠军 C2_m160_het_s2 严格一致；
#   - 服务器 4 张 GPU 当前满载，使用多进程 CPU（共 72 / 144 核）零争抢并发运行。

ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
CODE="${ROOT}/code"
DATA="${ROOT}/datasets/virtual/ger_v10_formal_b4605a65"
REPORT="${ROOT}/datasets/virtual/audit"
MANIFEST="${CODE}/configs/split_manifest.v10.json"
EXP="${ROOT}/results/validation_and_ablation/v10_m160_het_ablation"
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"

mkdir -p "${EXP}"

launch_job() {
  local name="$1"
  local kwargs="$2"
  local workers="$3"
  local out="${EXP}/${name}"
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

  echo "[$(date '+%F %T')] 启动 ${name} (workers=${workers}, seed=20261224)"
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${CODE}" \
  nohup "${PY}" -u "${CODE}/scripts/run_train_v10.py" \
    --route ec_nreml \
    --dataset-dir "${DATA}" \
    --report-dir "${REPORT}" \
    --out-dir "${out}" \
    --manifest "${MANIFEST}" \
    --model-kwargs "${kwargs}" \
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
    --workers "${workers}" \
    --seed 20261224 \
    --device cpu-mp \
    > "${out}/train.log" 2>&1 < /dev/null &
  echo $! > "${out}/pid"
}

# 启动 5 组纯减法单因素消融（合计 72 workers）
launch_job "A1_m160_het_no_adjoint"   '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 160, "use_adjoint_operator_kernel": false, "use_full_spectral_boost": true, "use_heteroscedastic_noise": true}' 12
launch_job "A2_m160_het_no_full_spec" '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 160, "use_adjoint_operator_kernel": true, "use_full_spectral_boost": false, "use_heteroscedastic_noise": true}' 16
launch_job "A3_m160_het_no_mr_h34"    '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 160, "use_multi_roughness_h34": false, "use_heteroscedastic_noise": true}' 16
launch_job "A4_m160_het_no_dkl"       '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 160, "use_dkl_branch": false, "use_heteroscedastic_noise": true}' 16
launch_job "A6_m40_het"               '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 40, "use_heteroscedastic_noise": true}' 12

sleep 5
echo "=== 存活校验（启动后 5 秒） ==="
for name in A1_m160_het_no_adjoint A2_m160_het_no_full_spec A3_m160_het_no_mr_h34 A4_m160_het_no_dkl A6_m40_het; do
  pid=$(cat "${EXP}/${name}/pid")
  if kill -0 "${pid}" 2>/dev/null; then
    echo "ALIVE: ${name} pid=${pid}"
  else
    echo "DEAD IMMEDIATELY: ${name} (pid=${pid})!"
    tail -n 40 "${EXP}/${name}/train.log" || true
    exit 1
  fi
done
echo "全部 5 组 M=160 Het 纯减法消融任务已成功启动（合计 72 workers）。"
