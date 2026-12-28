#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# V11 EC-NREML-Het (M=160) 单因素纯减法消融并发启动脚本
# -----------------------------------------------------------------------------
# 【重要存疑标注】：
#   - A3（use_multi_roughness_h34=false：多粗糙度混合核 + 3x/4x 傅里叶谐波）——【存疑】
#   - A4（use_dkl_branch=false：深度核学习非线性形变分支）——【存疑】
#   说明：本脚本暂时完整保留 A1-A6 全部单开关消融定义，待在纯非 Matérn 4×4 异构数据集
#   GER-v11 上完成主模型与全量 6 组消融的重新训练与验证后，再严格依据 GER-v11 实证结果
#   重新评审 A3 与 A4 的模块必要性、参数化设计及消融口径。
# =============================================================================

ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
V11="${ROOT}/v11"
CODE="${V11}/code"
# 可通过环境变量 GER_V11_DATA_DIR 指定实际生产分片目录（带协议短哈希后缀）
DATA="${GER_V11_DATA_DIR:-${ROOT}/datasets/virtual/ger_v11_formal_309daf1e}"
REPORT="${GER_V11_REPORT_DIR:-${ROOT}/datasets/virtual/audit_v11}"
MANIFEST="${CODE}/configs/split_manifest.v11.json"
EXP="${V11}/results/validation_and_ablation/v11_m160_het_ablation"
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"
export TMPDIR="${ROOT}/process_files/tmp"

mkdir -p "${EXP}" "${TMPDIR}"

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

  echo "[$(date '+%F %T')] 启动 V11 消融任务 ${name} (workers=${workers}, seed=20261228)"
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${CODE}" \
  nohup "${PY}" -u "${CODE}/scripts/run_train_v11.py" \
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
    --seed 20261228 \
    --device cpu-mp \
    > "${out}/train.log" 2>&1 < /dev/null &
  echo $! > "${out}/pid"
}

# 6 组纯减法单因素消融（A3、A4 显式标注【存疑】，待 GER-v11 重训复核）
launch_job "A1_m160_het_no_adjoint"   '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 160, "use_adjoint_operator_kernel": false, "use_full_spectral_boost": true, "use_heteroscedastic_noise": true}' 12
launch_job "A2_m160_het_no_full_spec" '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 160, "use_adjoint_operator_kernel": true, "use_full_spectral_boost": false, "use_heteroscedastic_noise": true}' 12
# 【存疑】A3：多粗糙度核 + 3x/4x 傅里叶谐波开关——待 GER-v11 实测检验后评审
launch_job "A3_m160_het_no_mr_h34"    '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 160, "use_multi_roughness_h34": false, "use_heteroscedastic_noise": true}' 12
# 【存疑】A4：深度核学习非线性形变分支开关——待 GER-v11 实测检验后评审
launch_job "A4_m160_het_no_dkl"       '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 160, "use_dkl_branch": false, "use_heteroscedastic_noise": true}' 12
launch_job "A5_m160_homo_no_het"      '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 160, "use_heteroscedastic_noise": false}' 12
launch_job "A6_m40_het"               '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 40, "use_heteroscedastic_noise": true}' 12

sleep 5
echo "=== V11 消融存活校验（启动后 5 秒） ==="
for name in A1_m160_het_no_adjoint A2_m160_het_no_full_spec A3_m160_het_no_mr_h34 A4_m160_het_no_dkl A5_m160_homo_no_het A6_m40_het; do
  pid=$(cat "${EXP}/${name}/pid")
  if kill -0 "${pid}" 2>/dev/null; then
    echo "ALIVE: ${name} pid=${pid}"
  else
    echo "DEAD IMMEDIATELY: ${name} (pid=${pid})!"
    tail -n 40 "${EXP}/${name}/train.log" || true
    exit 1
  fi
done
echo "全部 6 组 V11 M=160 Het 单因素消融任务已启动（其中 A3、A4 标记为【存疑】）。"
