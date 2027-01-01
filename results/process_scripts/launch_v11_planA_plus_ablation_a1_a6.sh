#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# V11 冻结冠军 EC-NREML 方案 A+ 单因素纯减法消融（A1–A6）训练与自动全量评测脚本
# 说明：
#   - 严格以冻结最终主模型 EC-NREML 方案 A+（ec_v11_planA_plus_s3, seed=20261230,
#     M=160, d=80, lam_g2<=0.01, use_reml_snr_calibration=true）为唯一锚点；
#   - 6 组严格单因素纯减法消融（A1–A6）采用相同随机种子 20261230 与超参配置，
#     每组分配 10 个 CPU worker（精确整除 accum_steps=20，6×10=60 核满效零空转）；
#   - 6 组训练与 Val-2120 选模全部收敛后，自动并发完成每组消融在
#     Real（9机12序 Exp1+Exp2）、协议 A 天然 R、Test-ID (1,060) 与 Test-OOD (2,400) 的全量评测；
#   - 全部消融评测完成后，若 AUTO_CHAIN_SOTA=1，自动无缝衔接阶段二经典对比 S1–S4 与全套显著性检验。
# =============================================================================

ROOT="/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition"
V11="${ROOT}/v11"
CODE="${V11}/code"
DATA="${ROOT}/datasets/virtual/ger_v11_formal_309daf1e"
REPORT="${ROOT}/datasets/virtual/audit_v11"
MANIFEST="${CODE}/configs/split_manifest.v11.json"
REAL_ROOT="${ROOT}/datasets/real"
EXP="${V11}/results/validation_and_ablation/v11_planA_plus_m160_het_ablation"
PY="/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python"
export TMPDIR="${ROOT}/process_files/tmp"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${CODE}"

mkdir -p "${EXP}" "${EXP}/eval" "${EXP}/logs" "${TMPDIR}"

ABL_NAMES=(
  "A1_m160_het_no_adjoint"
  "A2_m160_het_no_full_spec"
  "A3_m160_het_no_mr_h34"
  "A4_m160_het_no_dkl"
  "A5_m160_homo_no_het"
  "A6_m40_het"
)

launch_abl() {
  local name="$1"
  local kwargs="$2"
  local workers="$3"
  local out="${EXP}/${name}"
  mkdir -p "${out}"

  if [ -f "${out}/run_summary.json" ] && [ -f "${out}/best_val.pt" ]; then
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

  echo "[$(date '+%F %T')] 启动 V11 方案 A+ 单因素消融 ${name} (workers=${workers}, seed=20261230)"
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${CODE}" TMPDIR="${TMPDIR}" \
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
    --seed 20261230 \
    --device cpu-mp \
    > "${out}/train.log" 2>&1 < /dev/null &
  echo $! > "${out}/pid"
}

# 6 组严格单因素纯减法消融（与冻结冠军方案 A+ 仅相差各自对应的唯一开关）
launch_abl "A1_m160_het_no_adjoint"   '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 160, "use_adjoint_operator_kernel": false, "use_full_spectral_boost": true, "use_multi_roughness_h34": true, "use_dkl_branch": true, "use_heteroscedastic_noise": true, "use_reml_snr_calibration": true}' 10
launch_abl "A2_m160_het_no_full_spec" '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 160, "use_adjoint_operator_kernel": true, "use_full_spectral_boost": false, "use_multi_roughness_h34": true, "use_dkl_branch": true, "use_heteroscedastic_noise": true, "use_reml_snr_calibration": true}' 10
launch_abl "A3_m160_het_no_mr_h34"    '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 160, "use_adjoint_operator_kernel": true, "use_full_spectral_boost": true, "use_multi_roughness_h34": false, "use_dkl_branch": true, "use_heteroscedastic_noise": true, "use_reml_snr_calibration": true}' 10
launch_abl "A4_m160_het_no_dkl"       '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 160, "use_adjoint_operator_kernel": true, "use_full_spectral_boost": true, "use_multi_roughness_h34": true, "use_dkl_branch": false, "use_heteroscedastic_noise": true, "use_reml_snr_calibration": true}' 10
launch_abl "A5_m160_homo_no_het"      '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 160, "use_adjoint_operator_kernel": true, "use_full_spectral_boost": true, "use_multi_roughness_h34": true, "use_dkl_branch": true, "use_heteroscedastic_noise": false, "use_reml_snr_calibration": true}' 10
launch_abl "A6_m40_het"               '{"d_model": 80, "d_emb": 24, "n_gat_layers": 2, "min_ell": 0.06, "max_nyst_landmarks": 40, "use_adjoint_operator_kernel": true, "use_full_spectral_boost": true, "use_multi_roughness_h34": true, "use_dkl_branch": true, "use_heteroscedastic_noise": true, "use_reml_snr_calibration": true}' 10

sleep 8
echo "=== V11 方案 A+ 6 组消融启动存活校验（启动后 8 秒） ==="
TRAIN_PIDS=()
for name in "${ABL_NAMES[@]}"; do
  if [ -f "${EXP}/${name}/run_summary.json" ] && [ -f "${EXP}/${name}/best_val.pt" ]; then
    echo "DONE: ${name}"
    continue
  fi
  pid=$(cat "${EXP}/${name}/pid")
  if kill -0 "${pid}" 2>/dev/null; then
    echo "ALIVE: ${name} pid=${pid}"
    head -n 2 "${EXP}/${name}/train.log" 2>/dev/null || true
    TRAIN_PIDS+=("${pid}")
  else
    echo "DEAD IMMEDIATELY: ${name} (pid=${pid})!"
    tail -n 40 "${EXP}/${name}/train.log" || true
    exit 1
  fi
done
echo "[$(date '+%F %T')] 全部 6 组 V11 方案 A+ 单因素消融已拉起并发训练（6×10=60 核）。"

# 等待全部 6 组消融训练完成，并自动启动全量正式评测（Real + Nat-R + Test-ID + Test-OOD）
if [ "${AUTO_EVAL:-1}" = "1" ]; then
  echo "[$(date '+%F %T')] 等待 6 组消融训练全部收敛..."
  for pid in "${TRAIN_PIDS[@]}"; do
    while kill -0 "${pid}" 2>/dev/null; do
      sleep 30
    done
  done

  for name in "${ABL_NAMES[@]}"; do
    if [ ! -f "${EXP}/${name}/run_summary.json" ] || [ ! -f "${EXP}/${name}/best_val.pt" ]; then
      echo "[ERROR] 消融 ${name} 训练异常退出，缺少 run_summary.json 或 best_val.pt！"
      exit 1
    fi
  done

  echo "[$(date '+%F %T')] === 6 组消融训练全部收敛！立即并发启动全量评测（Real + 协议A天然R + Test-ID + Test-OOD） ==="
  eval_one_abl() {
    local name="$1"
    local ckpt="${EXP}/${name}/best_val.pt"
    local ev="${EXP}/eval"
    local lg="${EXP}/logs"

    if [ ! -f "${ev}/${name}_real.json" ]; then
      OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
      "${PY}" -u "${CODE}/scripts/run_formal_test_suite_v11.py" \
        --mode real --tag "${name}" --ckpt "${ckpt}" \
        --output-json "${ev}/${name}_real.json" \
        --devices cpu --workers 4 --real-data-root "${REAL_ROOT}" --diff-budget 256 \
        > "${lg}/eval_${name}_real.log" 2>&1
    fi

    if [ ! -f "${ev}/${name}_natural_r.json" ]; then
      OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
      "${PY}" -u - "${ckpt}" "${ev}/${name}_natural_r.json" > "${lg}/eval_${name}_natr.log" 2>&1 <<'PYNATR'
import json, sys, time
from pathlib import Path
import torch

CODE = Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/v11/code")
REAL_ROOT = Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/datasets/real")
sys.path.insert(0, str(CODE))
torch.set_num_threads(2)

from src.core.types import write_json_atomic
from src.eval.eval_real_v11 import eval_real_natural_R_v11, load_all_real_robots_v11
from src.models.registry import make_v11_predictor_from_ckpt

ckpt_p, out_p = sys.argv[1], Path(sys.argv[2])
t0 = time.perf_counter()
pred = make_v11_predictor_from_ckpt(ckpt_p, device="cpu")
datasets = load_all_real_robots_v11(REAL_ROOT)
nat_r = eval_real_natural_R_v11(pred, datasets, budget=512, n_folds=5, leak_budget=256)
nat_r["elapsed_s"] = float(time.perf_counter() - t0)
write_json_atomic(out_p, nat_r)
print("[DONE NATURAL-R]", json.dumps(nat_r["summary_natural_R"], ensure_ascii=False), flush=True)
PYNATR
    fi

    if [ ! -f "${ev}/${name}_test_id.json" ]; then
      OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
      "${PY}" -u "${CODE}/scripts/run_formal_test_suite_v11.py" \
        --mode sim --tag "${name}" --ckpt "${ckpt}" \
        --output-json "${ev}/${name}_test_id.json" \
        --devices cpu --workers 10 --dataset-dir "${DATA}" --report-dir "${REPORT}" --manifest "${MANIFEST}" \
        --split Test-ID --view-budgets "full:8,16,32,64,128,256,512;missing_obs_q:512;missing_obs_q_rot:512" \
        > "${lg}/eval_${name}_test_id.log" 2>&1
    fi

    if [ ! -f "${ev}/${name}_test_ood.json" ]; then
      OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
      "${PY}" -u "${CODE}/scripts/run_formal_test_suite_v11.py" \
        --mode sim --tag "${name}" --ckpt "${ckpt}" \
        --output-json "${ev}/${name}_test_ood.json" \
        --devices cpu --workers 10 --dataset-dir "${DATA}" --report-dir "${REPORT}" --manifest "${MANIFEST}" \
        --split Test-OOD --view-budgets "full:8,16,32,64,128,256,512;missing_obs_q:512;missing_obs_q_rot:512" \
        > "${lg}/eval_${name}_test_ood.log" 2>&1
    fi
    echo "[$(date '+%F %T')] [ABL-EVAL DONE] ${name}"
  }

  EVAL_PIDS=()
  for name in "${ABL_NAMES[@]}"; do
    eval_one_abl "${name}" &
    EVAL_PIDS+=($!)
  done
  for epid in "${EVAL_PIDS[@]}"; do
    wait "${epid}"
  done

  echo "[$(date '+%F %T')] ALL_V11_PLANA_PLUS_ABLATIONS_DONE"

  if [ "${AUTO_CHAIN_SOTA:-1}" = "1" ]; then
    echo "[$(date '+%F %T')] === 自动无缝衔接阶段二：经典单机对比基线 S1–S4 + 全套 S1–S8 95% CI 显著性检验 ==="
    bash "${V11}/results/process_scripts/launch_v11_sota_classical_s1_s4_and_sig.sh" \
      > "${ROOT}/process_files/logs/launch_sota_s1_s4_and_sig.log" 2>&1
  fi
fi
