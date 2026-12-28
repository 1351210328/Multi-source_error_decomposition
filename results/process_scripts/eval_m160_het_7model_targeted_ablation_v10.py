#!/usr/bin/env python3
"""V10 全量 7 模型（`Full + A1–A6`）痛点靶向只读消融总矩阵验证脚本（零重训）。

设计目标与只读红线约束：
1. 严格零重训、零权重修改、零数据集修改、零 `paper/` 修改；仅以只读方式加载全部 7 个同种子
   （`seed=20261224`, `16 ep`）冻结检查点：
   - `Full`（`anchor_full_m160_het`）：正式冠军 `EC-NREML-Het (M=160)`（MD5/SHA-256 与 `results/champion/` 严格一致）；
   - `A1`（`A1_m160_het_no_adjoint`）：去算子值伴随核（`use_adjoint_operator_kernel=False`）；
   - `A2`（`A2_m160_het_no_full_spec`）：去 `6D+Enc` 66D 谱先验（`use_full_spectral_boost=False`）；
   - `A3`（`A3_m160_het_no_mr_h34`）：去复合核 `Matérn-3/2 + 3×/4×` 谐波（`use_multi_roughness_h34=False`）；
   - `A4`（`A4_m160_het_no_dkl`）：去复合核 `FiLM DKL` 分支（`use_dkl_branch=False`）；
   - `A5`（`A5_m160_het_no_het`）：去异方差头，同种子 `Homo`（`use_heteroscedastic_noise=False`）；
   - `A6`（`A6_m40_het`）：降 Nyström 诱点秩至 `M=40`（`max_nyst_landmarks=40`）。
2. 利用 7 模型同属 `ECNREMLModelV10`、共享完全一致 `PreparedEpisodeV10` 的结构特性，
   对每个请求仅执行一次物理算子/商空间诊断预处理，再对 7 模型批量前向（数学上比特级等价），
   并将总算力加速约 5–6 倍；同时对 `Full` 与 `A5` 各自执行与历史冻结 `*_real.json` 的 `< 1e-5` 硬对齐断言。
3. 完整执行三项统一 7 模型靶向评测：
   - **实验 A**：8 台真机（11 序列，排除 `Ext_UR10_TMAC`）× 4 档正交物理探针（`b=256`，目标 RMS `0.65 mm`），
     执行机器人分层配对逐样本 Bootstrap（`B=10,000`，原始 $p$ + Holm-6 校正 $p$ + 95% CI）；
   - **实验 B**：8 台真机（11 序列）原生 Exp 1（`b=512/b_max`）与 Exp 2（`delta_G`/`delta_E_nat`/`delta_E_6d`/
     `delta_R`/`Protocol A` 天然 R），双重 `< 1e-5` 对齐断言 + Holm-6 配对 Bootstrap（`B=10,000`）；
   - **实验 C**：`Test-OOD` 12 款未见拓扑 × 20 台（240 台安装实例，固定种子 `20261228`）× 3 场景
     （`C0_orig` / `C1_harm34` / `C2_cross_nonstat`）× 3 视图（`full` `6D+Enc` / `missing_obs_q` `6D` /
     `missing_obs_q_rot` `3D`），`b=512`，严格同步扰动 `actual` 与双编码器 `obs_q_rad`；
     同时计算 `C1-C0` 与 `C2-C0` 增量退化、12 机型精确双侧 Wilcoxon（Holm-6）与 240 实例胜率及 95% CI。
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy import stats
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = REPO_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.core.kinematics import chart_exp, tcp_jacobian_and_chart_map  # noqa: E402
from src.core.physics_field import ElasticSpecV10, build_ortho_axes, deform_v10  # noqa: E402
from src.core.real_robots import (  # noqa: E402
    RealRobotDatasetV10,
    build_real_request,
    build_real_request_6d,
    chain_fk_all,
)
from src.core.types import UnifiedRequestV10, write_json_atomic  # noqa: E402
from src.dataset.loader import (  # noqa: E402
    FULL_VIEW_V10,
    MISSING_OBS_Q_ROT_VIEW_V10,
    MISSING_OBS_Q_VIEW_V10,
    ReadOnlyTestDatasetV10,
    build_request_v10,
    load_obs_q_grid_v10,
    to_legacy_episode_view_v10,
)
from src.eval.eval_real_v10 import (  # noqa: E402
    SEQUENCE_TO_PHYSICAL_ROBOT_V10,
    _build_ge_manifold_on_unique_q,
    _construct_orthogonal_joint_probe_v10,
    _extract_robot_chain_arrays,
    _fit_objective_ge_ref_pos_mm_v10,
    _resolve_mandatory_payload_v10,
    group_kfold_v10,
    load_all_real_robots_v10,
    subsample_iid_v10,
)
from src.io.contracts import validate_prediction_v10, validate_request_v10  # noqa: E402
from src.io.diagnostics import extract_neural_diagnostics_v10  # noqa: E402
from src.io.physics_engine import build_physics_operators_v10  # noqa: E402
from src.metrics.metrics_v10 import (  # noqa: E402
    CHI2_3D_95,
    CHI2_6D_95,
    LOG_2PI,
    PredictionV10,
    SIM_METRIC_IS_SQUARED_V10,
    SIM_METRIC_KEYS_V10,
    _single_point_gaussian_stats,
    finalize_sim_metrics_v10,
    project_chart_to_pos_mm_v10,
    project_cov_to_pos_mm2_v10,
    score_sim_episode_v10,
    shapley_tcp_decomposition_mm,
)
from src.metrics.significance_v10 import holm_bonferroni_adjust  # noqa: E402
from src.models.quotient_base import prepare_quotient_workspace_v10  # noqa: E402
from src.models.registry import load_v10_checkpoint  # noqa: E402

# 全部 7 个同种子（seed=20261224, 16 ep）冻结检查点清单
MODEL_SPECS: list[tuple[str, str, str]] = [
    ("Full", "anchor_full_m160_het", "results/validation_and_ablation/v10_rigorous_multiseed_5f2bc066/C2_m160_het_s2/best_val.pt"),
    ("A1", "A1_m160_het_no_adjoint", "results/validation_and_ablation/v10_m160_het_ablation/A1_m160_het_no_adjoint/best_val.pt"),
    ("A2", "A2_m160_het_no_full_spec", "results/validation_and_ablation/v10_m160_het_ablation/A2_m160_het_no_full_spec/best_val.pt"),
    ("A3", "A3_m160_het_no_mr_h34", "results/validation_and_ablation/v10_m160_het_ablation/A3_m160_het_no_mr_h34/best_val.pt"),
    ("A4", "A4_m160_het_no_dkl", "results/validation_and_ablation/v10_m160_het_ablation/A4_m160_het_no_dkl/best_val.pt"),
    ("A5", "A5_m160_het_no_het", "results/validation_and_ablation/v10_rigorous_multiseed_5f2bc066/C1_m160_homo_s2/best_val.pt"),
    ("A6", "A6_m40_het", "results/validation_and_ablation/v10_m160_het_ablation/A6_m40_het/best_val.pt"),
]
MODEL_ORDER: tuple[str, ...] = tuple(x[0] for x in MODEL_SPECS)
ABLATION_TAGS: tuple[str, ...] = tuple(x[0] for x in MODEL_SPECS[1:])
CKPT_BY_TAG: dict[str, str] = {short: rel for short, _, rel in MODEL_SPECS}
FULL_NAME_BY_TAG: dict[str, str] = {short: full for short, full, _ in MODEL_SPECS}

CHAMPION_CANONICAL_CKPT = "results/champion/ec_nreml_v4_het_m160_best_val.pt"
REF_REAL_JSON_BY_TAG: dict[str, str] = {
    "Full": "results/sota_benchmarks/eval/champion_ec_v4_het_real.json",
    "A5": "results/formal_test/real/ec_v4_homo_s2_real.json",
}

# 实验 A 四档正交物理探针频带
PROBE_BANDS: tuple[str, ...] = (
    "H_reducer_harm234",
    "H_harm34_only",
    "M_local_w025",
    "L_wide_w085",
)
EXCLUDED_SEQ = "Ext_UR10_TMAC"
SEQS_6D: tuple[str, ...] = (
    "Ext_IPA_UR10_6D_Series_C",
    "Ext_IPA_UR10_6D_Series_B",
    "Ext_IPA_UR10_6D_Series_D",
)
SEQS_DE_NAT: tuple[str, ...] = ("KR300_SW1", "KR300_SW2", "Ext_KUKA_Romano_3Load")

# 实验 C 三场景 × 三视图
EXP_C_SCENARIOS: tuple[str, ...] = ("C0_orig", "C1_harm34", "C2_cross_nonstat")
EXP_C_VIEWS: tuple[str, ...] = (
    FULL_VIEW_V10,
    MISSING_OBS_Q_VIEW_V10,
    MISSING_OBS_Q_ROT_VIEW_V10,
)
EXP_C_METRICS_6D: tuple[str, ...] = tuple(SIM_METRIC_KEYS_V10)
EXP_C_METRICS_3D: tuple[str, ...] = (*SIM_METRIC_KEYS_V10, "cov95_pos3d", "marg3d_nll")

# 预期单因素消融开关签名，确保检查点零错配
EXPECTED_FLAGS: dict[str, dict[str, Any]] = {
    "Full": {
        "use_adjoint_operator_kernel": True,
        "use_full_spectral_boost": True,
        "use_multi_roughness_h34": True,
        "use_dkl_branch": True,
        "use_heteroscedastic_noise": True,
        "max_nyst_landmarks": 160,
    },
    "A1": {"use_adjoint_operator_kernel": False, "use_full_spectral_boost": True, "use_heteroscedastic_noise": True, "max_nyst_landmarks": 160},
    "A2": {"use_adjoint_operator_kernel": True, "use_full_spectral_boost": False, "use_heteroscedastic_noise": True, "max_nyst_landmarks": 160},
    "A3": {"use_multi_roughness_h34": False, "use_heteroscedastic_noise": True, "max_nyst_landmarks": 160},
    "A4": {"use_dkl_branch": False, "use_heteroscedastic_noise": True, "max_nyst_landmarks": 160},
    "A5": {"use_heteroscedastic_noise": False, "max_nyst_landmarks": 160},
    "A6": {"use_heteroscedastic_noise": True, "max_nyst_landmarks": 40},
}


def _r(val: float | None, nd: int = 6) -> float | None:
    if val is None:
        return None
    v = float(val)
    if not math.isfinite(v):
        return None
    return round(v, nd)


def _hashes_file(path: Path) -> tuple[str, str]:
    """一次读取返回文件 `(md5, sha256)` 摘要。"""
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            md5.update(chunk)
            sha.update(chunk)
    return md5.hexdigest(), sha.hexdigest()


def _stars_dual(p_val: float, direction: str) -> str:
    """生成双置信度角标：`***`/`**`/`*` 为 95% 显著，`†` 为 90% 显著，消融反超附加 `↓`。"""
    if p_val < 0.001:
        s = "***"
    elif p_val < 0.01:
        s = "**"
    elif p_val < 0.05:
        s = "*"
    elif p_val < 0.10:
        s = "†"
    else:
        return "ns"
    return s if direction == "full_better" else (s + "↓")


def _load_all_7_models(repo_root: Path, device: str) -> dict[str, torch.nn.Module]:
    """只读加载全部 7 个冻结 `ECNREMLModelV10` 模型。"""
    models: dict[str, torch.nn.Module] = {}
    for tag, _, rel in MODEL_SPECS:
        m, _ = load_v10_checkpoint(str(repo_root / rel), device=device)
        m.eval()
        models[tag] = m
    return models


@torch.no_grad()
def _predict_all_models_on_req(
    req: UnifiedRequestV10,
    models: dict[str, torch.nn.Module],
    device: str,
) -> dict[str, PredictionV10]:
    """共享单次物理算子与商空间诊断准备，批量推断全部 7 模型（比特级等价于 7 次黑盒调用）。"""
    vreq = validate_request_v10(req)
    ops = build_physics_operators_v10(vreq, include_offaxis_18=True)
    diag = extract_neural_diagnostics_v10(ops)
    ep = prepare_quotient_workspace_v10(ops, diag).to(torch.device(device))
    q_idx = ops.query_indices
    preds: dict[str, PredictionV10] = {}
    for tag in MODEL_ORDER:
        out = models[tag].forward_episode(ep)
        pred = PredictionV10(
            y_hat=out.y_hat.detach().cpu().numpy().astype(np.float64),
            g_hat=out.g_hat.detach().cpu().numpy().astype(np.float64),
            e_hat=out.e_hat.detach().cpu().numpy().astype(np.float64),
            r_mean=out.r_mean.detach().cpu().numpy().astype(np.float64),
            config_indices=q_idx.copy(),
            pred_cov=out.pred_cov.detach().cpu().numpy().astype(np.float64),
        )
        validate_prediction_v10(pred, req)
        preds[tag] = pred
    return preds


def _project_pred_3d(pred: PredictionV10, p_nom_qry_m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """将 6D `PredictionV10` 按 `Real3DAdapterV10` 精确同口径投影至 3D 位置空间（mm, mm^2）。"""
    y_pos = project_chart_to_pos_mm_v10(pred.y_hat, p_nom_qry_m)
    g_pos = project_chart_to_pos_mm_v10(pred.g_hat, p_nom_qry_m)
    e_pos = project_chart_to_pos_mm_v10(pred.e_hat, p_nom_qry_m)
    r_pos = project_chart_to_pos_mm_v10(pred.r_hat_cond, p_nom_qry_m)
    cov3 = project_cov_to_pos_mm2_v10(pred.cov6_cond, p_nom_qry_m)
    return y_pos, g_pos, e_pos, r_pos, cov3


def _single_point_gaussian_vectors(
    err: np.ndarray,
    cov: np.ndarray,
    chi2_95: float,
    jitter: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """计算逐点 95% 马氏椭球覆盖标志（uint8）与边缘高斯 NLL（nat/dim）。"""
    err = np.asarray(err, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)
    n, d = err.shape
    eye_d = np.eye(d, dtype=np.float64)
    in_cov95 = np.empty(n, dtype=np.uint8)
    nll_vec = np.empty(n, dtype=np.float64)
    for i in range(n):
        c = 0.5 * (cov[i] + cov[i].T)
        eps = jitter
        L = None
        for _ in range(6):
            try:
                L = np.linalg.cholesky(c + eps * eye_d)
                break
            except np.linalg.LinAlgError:
                eps *= 10.0
        if L is None:
            eigvals, eigvecs = np.linalg.eigh(c)
            eigvals = np.maximum(eigvals, 1e-6)
            L = np.linalg.cholesky((eigvecs * eigvals) @ eigvecs.T)
        ld = 2.0 * float(np.sum(np.log(np.diag(L))))
        sol = np.linalg.solve(L, err[i])
        d2 = float(np.sum(sol ** 2))
        in_cov95[i] = np.uint8(1 if d2 <= chi2_95 else 0)
        nll_vec[i] = 0.5 * (d2 + ld + d * LOG_2PI) / float(d)
    return in_cov95, nll_vec


def _gen_multinomial_weights(rng: np.random.Generator, n_pts: int, n_boot: int) -> np.ndarray:
    probs = np.full(n_pts, 1.0 / n_pts, dtype=np.float64)
    return rng.multinomial(n_pts, probs, size=n_boot).astype(np.float64) / float(n_pts)


def _group_seqs_by_robot(seqs: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for sn in seqs:
        out[SEQUENCE_TO_PHYSICAL_ROBOT_V10[sn]].append(sn)
    return {k: sorted(v) for k, v in sorted(out.items())}


def _summarize_boot_pair(
    obs_ref: float,
    obs_base: float,
    boot_ref: np.ndarray,
    boot_base: np.ndarray,
    *,
    lower_is_better: bool = True,
    target_val: float | None = None,
) -> dict[str, Any]:
    if target_val is not None:
        obs_g = abs(obs_base - target_val) - abs(obs_ref - target_val)
        bg = np.abs(boot_base - target_val) - np.abs(boot_ref - target_val)
        rel = None
    elif lower_is_better:
        obs_g = obs_base - obs_ref
        bg = boot_base - boot_ref
        rel = 100.0 * obs_g / max(abs(obs_base), 1e-12)
    else:
        obs_g = obs_ref - obs_base
        bg = boot_ref - boot_base
        rel = 100.0 * obs_g / max(abs(obs_base), 1e-12)

    b_n = len(bg)
    p_boot = float(min(1.0, (2.0 * min(int(np.sum(bg <= 0.0)), int(np.sum(bg >= 0.0))) + 1.0) / (b_n + 1.0)))
    ci95 = [float(x) for x in np.quantile(bg, [0.025, 0.975])]
    direction = "full_better" if obs_g > 0.0 else ("ablation_better" if obs_g < 0.0 else "tie")
    return {
        "gain": _r(obs_g, 6),
        "rel_pct": _r(rel, 3),
        "ci95": [_r(ci95[0], 6), _r(ci95[1], 6)],
        "p_raw": _r(p_boot, 6),
        "stars_raw": _stars_dual(p_boot, direction),
        "direction": direction,
        "_p_raw": p_boot,
    }


def _finalize_holm(pair_map: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """对 `A1–A6` 全部 6 项消融比较执行 Holm-6 多重比较校正。"""
    keys = list(pair_map.keys())
    raw_ps = [float(pair_map[k]["_p_raw"]) for k in keys]
    adj_ps = holm_bonferroni_adjust(raw_ps) if len(keys) > 1 else raw_ps
    for k, ap in zip(keys, adj_ps):
        item = pair_map[k]
        item["p_holm6"] = _r(ap, 6)
        item["stars_holm6"] = _stars_dual(float(ap), item["direction"])
        item.pop("_p_raw", None)
    return pair_map


def _build_fold_weights(
    fold_ids_by_seq: dict[str, np.ndarray],
    seqs: list[str],
    n_boot: int,
    seed: int,
) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    out: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    for sn in seqs:
        fids = fold_ids_by_seq[sn]
        for fi in sorted(np.unique(fids).tolist()):
            idx = np.where(fids == fi)[0]
            out[(sn, int(fi))] = (idx, _gen_multinomial_weights(rng, len(idx), n_boot))
    return out


def _seq_boot_metric(
    values_by_model: dict[str, np.ndarray],
    sn: str,
    fold_weights: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]],
    fids: np.ndarray,
    *,
    is_rmse: bool = True,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    uniq_f = sorted(np.unique(fids).tolist())
    obs: dict[str, float] = {}
    boot: dict[str, np.ndarray] = {}
    for tag in MODEL_ORDER:
        arr_stat = (values_by_model[tag] ** 2) if is_rmse else values_by_model[tag]
        f_obs_l, f_boot_l = [], []
        for fi in uniq_f:
            idx, w = fold_weights[(sn, int(fi))]
            sub = arr_stat[idx]
            fo = float(np.mean(sub))
            fb = w @ sub
            if is_rmse:
                fo = math.sqrt(max(fo, 0.0))
                fb = np.sqrt(np.maximum(fb, 0.0))
            f_obs_l.append(fo)
            f_boot_l.append(fb)
        obs[tag] = float(np.mean(f_obs_l))
        boot[tag] = np.mean(np.stack(f_boot_l, axis=0), axis=0)
    return obs, boot


def _macro_boot_from_seq(
    seq_obs: dict[str, dict[str, float]],
    seq_boot: dict[str, dict[str, np.ndarray]],
    seqs: list[str],
    *,
    by_robot: bool = True,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    if by_robot:
        rob_g = _group_seqs_by_robot(seqs)
        obs_m = {
            t: float(np.mean([np.mean([seq_obs[sn][t] for sn in sns]) for sns in rob_g.values()]))
            for t in MODEL_ORDER
        }
        boot_m = {
            t: np.mean(
                np.stack([np.mean(np.stack([seq_boot[sn][t] for sn in sns], axis=0), axis=0) for sns in rob_g.values()], axis=0),
                axis=0,
            )
            for t in MODEL_ORDER
        }
    else:
        obs_m = {t: float(np.mean([seq_obs[sn][t] for sn in seqs])) for t in MODEL_ORDER}
        boot_m = {t: np.mean(np.stack([seq_boot[sn][t] for sn in seqs], axis=0), axis=0) for t in MODEL_ORDER}
    return obs_m, boot_m


def _compare_pair_dict(
    obs_m: dict[str, float],
    boot_m: dict[str, np.ndarray],
    *,
    lower_is_better: bool = True,
    target_val: float | None = None,
) -> dict[str, dict[str, Any]]:
    raw = {
        ab: _summarize_boot_pair(
            obs_m["Full"], obs_m[ab], boot_m["Full"], boot_m[ab],
            lower_is_better=lower_is_better, target_val=target_val,
        )
        for ab in ABLATION_TAGS
    }
    return _finalize_holm(raw)


def _verify_checkpoints(repo_root: Path) -> dict[str, Any]:
    """核验全部 7 个冻结检查点的 MD5、SHA-256 与单因素消融开关。"""
    canon_md5, canon_sha = _hashes_file(repo_root / CHAMPION_CANONICAL_CKPT)
    audit: dict[str, Any] = {
        "champion_canonical_path": CHAMPION_CANONICAL_CKPT,
        "champion_canonical_md5": canon_md5,
        "champion_canonical_sha256": canon_sha,
        "note_dir_rename": "原任务书提及 results/selected_champion/，V10 四区整理后权威冠军路径为 results/champion/，MD5 与 SHA-256 完全一致。",
        "checkpoints": {},
    }
    for tag, full_name, rel in MODEL_SPECS:
        fp = repo_root / rel
        if not fp.exists():
            raise FileNotFoundError(f"缺少检查点 {full_name}: {fp}")
        md5, sha = _hashes_file(fp)
        ck = torch.load(fp, map_location="cpu", weights_only=False)
        kw = dict(ck.get("model_kwargs") or {})
        defaults = EXPECTED_FLAGS["Full"]
        for fk, fv in EXPECTED_FLAGS[tag].items():
            actual = kw.get(fk, defaults[fk])
            if actual != fv:
                raise AssertionError(f"[{tag}] 开关 {fk} 不匹配: 期望 {fv}, 实际 {actual}")
        if tag == "Full":
            if md5 != canon_md5 or sha != canon_sha:
                raise AssertionError(f"Full 哈希与权威冠军不一致: md5={md5} vs {canon_md5}")
        audit["checkpoints"][tag] = {
            "full_name": full_name,
            "path": rel,
            "md5": md5,
            "sha256": sha,
            "n_params": ck.get("n_params"),
            "matches_canonical_champion": (md5 == canon_md5 and sha == canon_sha),
            "model_kwargs": kw,
        }
    return audit


# ==============================================================================
# 实验 A：7 模型 × 8 台真机（11 序列）× 4 档正交物理探针（b = 256）
# ==============================================================================
def _construct_band_probe(
    ds: RealRobotDatasetV10,
    band: str,
    *,
    target_pos_rms_mm: float = 0.65,
    seed: int = 3003,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pre, post, axes, flange, _, _, _ = _extract_robot_chain_arrays(ds)
    q_quant = np.round(ds.q_rad / 1e-5).astype(np.int64)
    _, first_idx, inv_u = np.unique(q_quant, axis=0, return_index=True, return_inverse=True)
    u_q = ds.q_rad[first_idx]
    m = len(u_q)

    chain_dict = {"before": pre, "after": post, "axes": axes, "flange": flange}
    _, j_tcp, m_map = tcp_jacobian_and_chart_map(chain_dict, u_q)
    q_min = u_q.min(axis=0)
    q_span = np.maximum(u_q.max(axis=0) - q_min, 1e-3)
    u_norm = (u_q - q_min[None, :]) / q_span[None, :]

    if band == "L_wide_w085":
        n_c = min(48, max(12, m // 2))
        centers = u_norm[rng.choice(m, size=n_c, replace=False)]
        rc = np.minimum(np.linalg.norm(u_norm[:, None, :] - centers[None, :, :], axis=-1) / 0.85, 1.0)
        dq_probe = (((1.0 - rc) ** 4) * (4.0 * rc + 1.0)) @ rng.normal(0.0, 1.0, size=(n_c, 6))
    elif band == "M_local_w025":
        n_c = min(64, max(16, m // 2))
        centers = u_norm[rng.choice(m, size=n_c, replace=False)]
        rc = np.minimum(np.linalg.norm(u_norm[:, None, :] - centers[None, :, :], axis=-1) / 0.25, 1.0)
        dq_probe = (((1.0 - rc) ** 4) * (4.0 * rc + 1.0)) @ rng.normal(0.0, 1.0, size=(n_c, 6))
    elif band == "H_reducer_harm234":
        dq_probe = np.zeros((m, 6), dtype=np.float64)
        for h, amp in ((2, 1.0), (3, 0.7), (4, 0.45)):
            dq_probe += rng.normal(0.0, amp, size=(1, 6)) * np.cos(h * u_q) + rng.normal(0.0, amp, size=(1, 6)) * np.sin(h * u_q)
    elif band == "H_harm34_only":
        dq_probe = np.zeros((m, 6), dtype=np.float64)
        for h, amp in ((3, 0.7), (4, 0.7)):
            dq_probe += rng.normal(0.0, amp, size=(1, 6)) * np.cos(h * u_q) + rng.normal(0.0, amp, size=(1, 6)) * np.sin(h * u_q)
    else:
        raise ValueError(f"未知探针频带: {band!r}")

    xi_raw_u = np.einsum("nij,nj->ni", m_map, np.einsum("nij,nj->ni", j_tcp, dq_probe))
    metric_w = np.array([1.0, 1.0, 1.0, 1000.0, 1000.0, 1000.0], dtype=np.float64)[None, :]
    basis = _build_ge_manifold_on_unique_q(ds, u_q)
    U, s_vals, _ = np.linalg.svd(basis, full_matrices=False)
    U_orth = U[:, s_vals > (1e-6 * s_vals[0])]

    v_w = (xi_raw_u * metric_w).reshape(-1)
    v_w_orth = v_w - U_orth @ (U_orth.T @ v_w)
    v_w_orth = v_w_orth - U_orth @ (U_orth.T @ v_w_orth)
    xi_orth_u = v_w_orth.reshape(m, 6) / metric_w

    xi_orth = xi_orth_u[inv_u]
    pos_probe_mm = project_chart_to_pos_mm_v10(xi_orth, ds.nominal_tcp_m[:, :3, 3])
    cur_rms = float(np.sqrt(np.mean(np.sum(pos_probe_mm ** 2, axis=-1))))
    if cur_rms < 1e-8:
        raise RuntimeError(f"序列 {ds.name} 频带 {band} 正交探针退化为零")
    return xi_orth * (target_pos_rms_mm / cur_rms)


_EXP_A_CTX: dict[str, Any] = {}


def _init_exp_a_worker(repo_root_str: str, device: str) -> None:
    torch.set_num_threads(1)
    repo_root = Path(repo_root_str)
    _EXP_A_CTX["device"] = device
    _EXP_A_CTX["models"] = _load_all_7_models(repo_root, device)
    _EXP_A_CTX["ds_map"] = {
        ds.name: ds for ds in load_all_real_robots_v10(repo_root / "datasets" / "real") if ds.name != EXCLUDED_SEQ
    }


def _worker_exp_a_one_task(task: tuple[str, str]) -> tuple[str, str, dict[str, Any]]:
    band, sn = task
    t0 = time.perf_counter()
    ds: RealRobotDatasetV10 = _EXP_A_CTX["ds_map"][sn]
    models = _EXP_A_CTX["models"]
    device = _EXP_A_CTX["device"]

    n_seq = len(ds.q_rad)
    is_6d = ds.obs_rot_mats is not None
    xi_probe = _construct_band_probe(ds, band=band, target_pos_rms_mm=0.65, seed=3003)
    dT = chart_exp(xi_probe)
    obs_pos_inj = ds.obs_pos_m + (
        dT[:, :3, 3] + np.einsum("nij,nj->ni", dT[:, :3, :3] - np.eye(3)[None], ds.obs_pos_m)
    )
    obs_rot_inj = np.einsum("nij,njk->nik", dT[:, :3, :3], ds.obs_rot_mats) if is_6d else None
    dR_true = 1000.0 * (obs_pos_inj - ds.obs_pos_m)

    folds = group_kfold_v10(ds.groups, k=5, seed=42)
    strata = ds.payload_kg if ds.payload_kg is not None else None
    pay_kg, pay_com = _resolve_mandatory_payload_v10(ds)

    fold_id_arr = np.full(n_seq, -1, dtype=np.int32)
    dy_err = {t: np.empty(n_seq, dtype=np.float64) for t in MODEL_ORDER}
    dr_err = {t: np.empty(n_seq, dtype=np.float64) for t in MODEL_ORDER}
    dg_leak = {t: np.empty(n_seq, dtype=np.float64) for t in MODEL_ORDER}

    for fi, (sup_all, qry_idx) in enumerate(folds):
        fold_id_arr[qry_idx] = fi
        sup_idx = subsample_iid_v10(sup_all, 256, seed=42 + 101 * fi + 256, strata=strata)
        pn = ds.nominal_tcp_m[qry_idx, :3, 3]
        if is_6d:
            req0, _ = build_real_request_6d(
                ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                payload_override_kg=pay_kg, payload_com_override_m=pay_com,
            )
            req1, _ = build_real_request_6d(
                ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                obs_pos_override_m=obs_pos_inj, obs_rot_override_mats=obs_rot_inj,
                payload_override_kg=pay_kg, payload_com_override_m=pay_com,
            )
            p0_map = _predict_all_models_on_req(req0, models, device)
            p1_map = _predict_all_models_on_req(req1, models, device)
            for t in MODEL_ORDER:
                p0, p1 = p0_map[t], p1_map[t]
                dy_hat = project_chart_to_pos_mm_v10(p1.y_hat - p0.y_hat, pn)
                dr_hat = project_chart_to_pos_mm_v10(p1.r_hat_cond - p0.r_hat_cond, pn)
                dg_hat = project_chart_to_pos_mm_v10(p1.g_hat - p0.g_hat, pn)
                dy_err[t][qry_idx] = np.linalg.norm(dy_hat - dR_true[qry_idx], axis=-1)
                dr_err[t][qry_idx] = np.linalg.norm(dr_hat - dR_true[qry_idx], axis=-1)
                dg_leak[t][qry_idx] = np.linalg.norm(dg_hat, axis=-1)
        else:
            req0, _ = build_real_request(
                ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                payload_override_kg=pay_kg, payload_com_override_m=pay_com,
            )
            req1, _ = build_real_request(
                ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                obs_pos_override_m=obs_pos_inj,
                payload_override_kg=pay_kg, payload_com_override_m=pay_com,
            )
            p0_map = _predict_all_models_on_req(req0, models, device)
            p1_map = _predict_all_models_on_req(req1, models, device)
            for t in MODEL_ORDER:
                y0, g0, _, r0, _ = _project_pred_3d(p0_map[t], pn)
                y1, g1, _, r1, _ = _project_pred_3d(p1_map[t], pn)
                dy_err[t][qry_idx] = np.linalg.norm((y1 - y0) - dR_true[qry_idx], axis=-1)
                dr_err[t][qry_idx] = np.linalg.norm((r1 - r0) - dR_true[qry_idx], axis=-1)
                dg_leak[t][qry_idx] = np.linalg.norm(g1 - g0, axis=-1)

    assert np.all(fold_id_arr >= 0)
    return band, sn, {
        "elapsed_s": time.perf_counter() - t0,
        "fold_id": fold_id_arr,
        "gt_rms_mm": float(np.sqrt(np.mean(np.sum(dR_true ** 2, axis=-1)))),
        "dy_err": dy_err,
        "dr_err": dr_err,
        "dg_leak": dg_leak,
    }


def _run_experiment_a(repo_root: Path, *, device: str, workers: int, n_boot: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    ds_list = [ds for ds in load_all_real_robots_v10(repo_root / "datasets" / "real") if ds.name != EXCLUDED_SEQ]
    assert len(ds_list) == 11
    seqs_sorted = [ds.name for ds in sorted(ds_list, key=lambda x: len(x.q_rad), reverse=True)]
    tasks = [(band, sn) for sn in seqs_sorted for band in PROBE_BANDS]

    raw: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    ctx = mp.get_context("spawn")
    done = 0
    with ProcessPoolExecutor(
        max_workers=min(workers, len(tasks)),
        mp_context=ctx,
        initializer=_init_exp_a_worker,
        initargs=(str(repo_root), device),
    ) as pool:
        for band, sn, res in pool.map(_worker_exp_a_one_task, tasks):
            raw[band][sn] = res
            done += 1
            if done % 11 == 0 or done == len(tasks):
                print(f"[ExpA] {done}/{len(tasks)} tasks done ({time.perf_counter() - t0:.1f}s)", flush=True)

    seqs = sorted(seqs_sorted)
    seqs_3d = [s for s in seqs if s not in SEQS_6D]
    fold_ids_by_seq = {sn: raw[PROBE_BANDS[0]][sn]["fold_id"] for sn in seqs}
    fw = _build_fold_weights(fold_ids_by_seq, seqs, n_boot=n_boot, seed=20261201)

    bands_out: dict[str, Any] = {}
    for band in PROBE_BANDS:
        metrics_out: dict[str, Any] = {}
        for metric_key, arr_key in (("rmse_dy_mm", "dy_err"), ("rmse_dR_mm", "dr_err"), ("dG_leak_rms_mm", "dg_leak")):
            seq_obs, seq_boot, seq_summary = {}, {}, {}
            for sn in seqs:
                obs_s, boot_s = _seq_boot_metric(raw[band][sn][arr_key], sn, fw, fold_ids_by_seq[sn], is_rmse=True)
                seq_obs[sn], seq_boot[sn] = obs_s, boot_s
                if metric_key == "rmse_dy_mm":
                    seq_summary[sn] = {
                        "robot": SEQUENCE_TO_PHYSICAL_ROBOT_V10[sn],
                        "mode": "6D" if sn in SEQS_6D else "3D",
                        "values": {t: _r(obs_s[t], 6) for t in MODEL_ORDER},
                        "comparisons": _compare_pair_dict(obs_s, boot_s, lower_is_better=True),
                    }
                else:
                    seq_summary[sn] = {t: _r(obs_s[t], 6) for t in MODEL_ORDER}

            obs_m8, boot_m8 = _macro_boot_from_seq(seq_obs, seq_boot, seqs, by_robot=True)
            obs_m11, boot_m11 = _macro_boot_from_seq(seq_obs, seq_boot, seqs, by_robot=False)
            obs_6d, boot_6d = _macro_boot_from_seq(seq_obs, seq_boot, list(SEQS_6D), by_robot=False)
            obs_3d, boot_3d = _macro_boot_from_seq(seq_obs, seq_boot, seqs_3d, by_robot=True)
            metrics_out[metric_key] = {
                "macro_8_robots": {"values": {t: _r(obs_m8[t], 6) for t in MODEL_ORDER}, "comparisons": _compare_pair_dict(obs_m8, boot_m8, lower_is_better=True)},
                "mean_11_seq": {"values": {t: _r(obs_m11[t], 6) for t in MODEL_ORDER}, "comparisons": _compare_pair_dict(obs_m11, boot_m11, lower_is_better=True)},
                "mean_6d_3seq": {"values": {t: _r(obs_6d[t], 6) for t in MODEL_ORDER}, "comparisons": _compare_pair_dict(obs_6d, boot_6d, lower_is_better=True)},
                "macro_3d_7robots": {"values": {t: _r(obs_3d[t], 6) for t in MODEL_ORDER}, "comparisons": _compare_pair_dict(obs_3d, boot_3d, lower_is_better=True)},
                "per_sequence": seq_summary,
            }
        bands_out[band] = {
            "gt_rms_mm_by_seq": {sn: _r(raw[band][sn]["gt_rms_mm"], 6) for sn in seqs},
            "metrics": metrics_out,
        }

    return {
        "budget": 256,
        "seed": 3003,
        "target_pos_rms_mm": 0.65,
        "n_robots": 8,
        "n_sequences": 11,
        "excluded_sequence": EXCLUDED_SEQ,
        "n_bootstrap": n_boot,
        "elapsed_s": _r(time.perf_counter() - t0, 2),
        "bands": bands_out,
    }


# ==============================================================================
# 实验 B：7 模型 × 8 台真机（11 序列）原生 Exp 1 与 Exp 2（b = 512 / b_max）
# ==============================================================================
_EXP_B_CTX: dict[str, Any] = {}


def _init_exp_b_worker(repo_root_str: str, device: str) -> None:
    torch.set_num_threads(1)
    repo_root = Path(repo_root_str)
    _EXP_B_CTX["device"] = device
    _EXP_B_CTX["models"] = _load_all_7_models(repo_root, device)
    _EXP_B_CTX["ds_map"] = {
        ds.name: ds for ds in load_all_real_robots_v10(repo_root / "datasets" / "real") if ds.name != EXCLUDED_SEQ
    }


def _worker_exp_b_one_seq(sn: str) -> tuple[str, dict[str, Any]]:
    t0 = time.perf_counter()
    ds: RealRobotDatasetV10 = _EXP_B_CTX["ds_map"][sn]
    models = _EXP_B_CTX["models"]
    device = _EXP_B_CTX["device"]
    n_seq = len(ds.q_rad)
    is_6d = ds.obs_rot_mats is not None
    folds = group_kfold_v10(ds.groups, k=5, seed=42)
    strata = ds.payload_kg if ds.payload_kg is not None else None
    pay_kg, pay_com = _resolve_mandatory_payload_v10(ds)
    pre, post, axes, flange, weights, centers, rating = _extract_robot_chain_arrays(ds)

    fold_id_arr = np.full(n_seq, -1, dtype=np.int32)
    for fi, (_, qry_idx) in enumerate(folds):
        fold_id_arr[qry_idx] = fi
    assert np.all(fold_id_arr >= 0)

    # ---- Exp 1: b = 512 / b_max ----
    e1_pos = {t: np.empty(n_seq, dtype=np.float64) for t in MODEL_ORDER}
    e1_rot = {t: np.empty(n_seq, dtype=np.float64) for t in MODEL_ORDER} if is_6d else None
    e1_cov = {t: np.empty(n_seq, dtype=np.float64) for t in MODEL_ORDER}
    e1_nll = {t: np.empty(n_seq, dtype=np.float64) for t in MODEL_ORDER}
    e1_fm = {t: [] for t in MODEL_ORDER}

    for fi, (sup_all, qry_idx) in enumerate(folds):
        sup_idx = subsample_iid_v10(sup_all, 512, seed=42 + 101 * fi + 512, strata=strata)
        pn = ds.nominal_tcp_m[qry_idx, :3, 3]
        if is_6d:
            req, y_qry_6d = build_real_request_6d(
                ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                payload_override_kg=pay_kg, payload_com_override_m=pay_com,
            )
            pmap = _predict_all_models_on_req(req, models, device)
            for t in MODEL_ORDER:
                pred = pmap[t]
                t_pred = chart_exp(pred.y_hat) @ ds.nominal_tcp_m[qry_idx]
                epn = np.linalg.norm(1000.0 * (ds.obs_pos_m[qry_idx] - t_pred[:, :3, 3]), axis=-1)
                dR = np.einsum("nji,njk->nik", t_pred[:, :3, :3], ds.obs_rot_mats[qry_idx])
                er = np.degrees(Rotation.from_matrix(dR).magnitude())
                cv, nv = _single_point_gaussian_vectors(y_qry_6d - pred.y_hat, pred.cov6_cond, CHI2_6D_95)
                e1_pos[t][qry_idx] = epn
                assert e1_rot is not None
                e1_rot[t][qry_idx] = er
                e1_cov[t][qry_idx] = cv
                e1_nll[t][qry_idx] = nv
                e1_fm[t].append({
                    "pos_rmse_mm": float(np.sqrt(np.mean(epn ** 2))),
                    "rot_rmse_deg": float(np.sqrt(np.mean(er ** 2))),
                    "cov95_pose6d": float(np.mean(cv)),
                    "marg6d_nll": float(np.mean(nv)),
                })
        else:
            req, y_qry_mm = build_real_request(
                ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                payload_override_kg=pay_kg, payload_com_override_m=pay_com,
            )
            pmap = _predict_all_models_on_req(req, models, device)
            for t in MODEL_ORDER:
                y_pos, _, _, _, cov3 = _project_pred_3d(pmap[t], pn)
                epv = y_qry_mm - y_pos
                epn = np.linalg.norm(epv, axis=-1)
                cv, nv = _single_point_gaussian_vectors(epv, cov3, CHI2_3D_95)
                e1_pos[t][qry_idx] = epn
                e1_cov[t][qry_idx] = cv
                e1_nll[t][qry_idx] = nv
                e1_fm[t].append({
                    "pos_rmse_mm": float(np.sqrt(np.mean(epn ** 2))),
                    "cov95_pos3d": float(np.mean(cv)),
                    "marg3d_nll": float(np.mean(nv)),
                })
    e1_rec = {t: {k: float(np.mean([fm[k] for fm in e1_fm[t]])) for k in e1_fm[t][0]} for t in MODEL_ORDER}

    # ---- Exp 2.1: delta_G (b=256, seed=1001) ----
    rng_g = np.random.default_rng(1001)
    dq0 = rng_g.uniform(0.06, 0.14, size=6) * rng_g.choice([-1.0, 1.0], size=6) * (np.pi / 180.0)
    xi_base = np.r_[rng_g.normal(0.0, 1.0, size=3), rng_g.normal(0.0, 0.0012, size=3)]
    xi_tool = np.r_[rng_g.normal(0.0, 1.0, size=3), rng_g.normal(0.0, 0.0005, size=3)]
    t_base, t_tool = chart_exp(xi_base), chart_exp(xi_tool)
    fk0 = chain_fk_all(ds.q_rad, pre, axes, post, flange)
    fk1 = np.einsum("ij,njk,kl->nil", t_base, chain_fk_all(ds.q_rad + dq0[None, :], pre, axes, post, flange), t_tool)
    nom_shifted = (fk1 @ np.linalg.inv(fk0)) @ ds.nominal_tcp_m
    ds_shifted = replace(ds, nominal_tcp_m=nom_shifted)

    dG_pos = {t: np.empty(n_seq, dtype=np.float64) for t in MODEL_ORDER}
    dG_rot = {t: np.empty(n_seq, dtype=np.float64) for t in MODEL_ORDER} if is_6d else None
    for fi, (sup_all, qry_idx) in enumerate(folds):
        sup_idx = subsample_iid_v10(sup_all, 256, seed=42 + 101 * fi + 256, strata=strata)
        dp_true = 1000.0 * (ds.nominal_tcp_m[qry_idx, :3, 3] - nom_shifted[qry_idx, :3, 3])
        if is_6d:
            req0, y0_6d = build_real_request_6d(ds, sup_idx, qry_idx, include_chain=True, include_load=True, payload_override_kg=pay_kg, payload_com_override_m=pay_com)
            req1, y1_6d = build_real_request_6d(ds_shifted, sup_idx, qry_idx, include_chain=True, include_load=True, payload_override_kg=pay_kg, payload_com_override_m=pay_com)
            p0m = _predict_all_models_on_req(req0, models, device)
            p1m = _predict_all_models_on_req(req1, models, device)
            for t in MODEL_ORDER:
                g0p = project_chart_to_pos_mm_v10(p0m[t].g_hat, ds.nominal_tcp_m[qry_idx, :3, 3])
                g1p = project_chart_to_pos_mm_v10(p1m[t].g_hat, nom_shifted[qry_idx, :3, 3])
                dG_pos[t][qry_idx] = np.linalg.norm((g1p - g0p) - dp_true, axis=-1)
                assert dG_rot is not None
                dG_rot[t][qry_idx] = np.linalg.norm(np.degrees((p1m[t].g_hat[:, 3:] - p0m[t].g_hat[:, 3:]) - (y1_6d[:, 3:] - y0_6d[:, 3:])), axis=-1)
        else:
            req0, _ = build_real_request(ds, sup_idx, qry_idx, include_chain=True, include_load=True, payload_override_kg=pay_kg, payload_com_override_m=pay_com)
            req1, _ = build_real_request(ds_shifted, sup_idx, qry_idx, include_chain=True, include_load=True, payload_override_kg=pay_kg, payload_com_override_m=pay_com)
            p0m = _predict_all_models_on_req(req0, models, device)
            p1m = _predict_all_models_on_req(req1, models, device)
            for t in MODEL_ORDER:
                g0p = _project_pred_3d(p0m[t], ds.nominal_tcp_m[qry_idx, :3, 3])[1]
                g1p = _project_pred_3d(p1m[t], nom_shifted[qry_idx, :3, 3])[1]
                dG_pos[t][qry_idx] = np.linalg.norm((g1p - g0p) - dp_true, axis=-1)

    dG_rec = {
        t: {
            "delta_G_pos_rmse_mm": float(np.sqrt(np.mean(dG_pos[t] ** 2))),
            "delta_G_rot_rmse_deg": float(np.sqrt(np.mean(dG_rot[t] ** 2))) if (is_6d and dG_rot is not None) else None,
        }
        for t in MODEL_ORDER
    }

    # ---- Exp 2.2: delta_E_nat（多载同构型差分 + R 零泄漏检验, b=256）----
    dE_nat_out: dict[str, Any] | None = None
    if ds.payload_kg is not None and len(np.unique(np.round(ds.payload_kg, 2))) >= 2:
        loads_sorted = sorted(np.unique(np.round(ds.payload_kg, 2)).tolist())
        pair_blocks: list[np.ndarray] = []
        if sn == "Ext_KUKA_Romano_3Load" and n_seq == 1152:
            b_idx = np.arange(384, dtype=int)
            pair_blocks.extend([np.column_stack((b_idx, b_idx + 384)), np.column_stack((b_idx, b_idx + 768))])
        else:
            idx_lo = np.where(np.isclose(np.round(ds.payload_kg, 2), loads_sorted[0]))[0]
            idx_hi = np.where(np.isclose(np.round(ds.payload_kg, 2), loads_sorted[-1]))[0]
            dists, nn = cKDTree(ds.q_rad[idx_hi]).query(ds.q_rad[idx_lo], k=1)
            matched = dists < 1e-3
            if np.any(matched):
                pair_blocks.append(np.column_stack((idx_lo[matched], idx_hi[nn[matched]])))
        pairs = np.vstack(pair_blocks)

        de_errs = {t: [] for t in MODEL_ORDER}
        dr_leaks = {t: [] for t in MODEL_ORDER}
        de_fids, de_pidx = [], []
        for fi, (sup_all, qry_idx) in enumerate(folds):
            qry_set = set(qry_idx.tolist())
            fp_list = [(pi, p) for pi, p in enumerate(pairs) if int(p[0]) in qry_set and int(p[1]) in qry_set]
            if not fp_list:
                continue
            pidx_arr = np.array([x[0] for x in fp_list], dtype=np.int32)
            fp = np.array([x[1] for x in fp_list], dtype=int)
            sup_idx = subsample_iid_v10(sup_all, 256, seed=42 + 101 * fi + 256, strata=ds.payload_kg)
            qry_both = np.concatenate((fp[:, 0], fp[:, 1]))
            req, _ = build_real_request(ds, sup_idx, qry_both, include_chain=True, include_load=True)
            pmap = _predict_all_models_on_req(req, models, device)
            mp_n = len(fp)
            de_true = 1000.0 * (ds.obs_pos_m[fp[:, 1]] - ds.obs_pos_m[fp[:, 0]])
            pn_both = ds.nominal_tcp_m[qry_both, :3, 3]
            for t in MODEL_ORDER:
                _, _, e_pos, r_pos, _ = _project_pred_3d(pmap[t], pn_both)
                de_errs[t].append(np.linalg.norm((e_pos[mp_n:] - e_pos[:mp_n]) - de_true, axis=-1))
                dr_leaks[t].append(r_pos[mp_n:] - r_pos[:mp_n])
            de_fids.append(np.full(mp_n, fi, dtype=np.int32))
            de_pidx.append(pidx_arr)

        order = np.argsort(np.concatenate(de_pidx))
        fids_cat = np.concatenate(de_fids)[order]
        de_cat = {t: np.concatenate(de_errs[t])[order] for t in MODEL_ORDER}
        leak_rec = {}
        for t in MODEL_ORDER:
            lc = np.vstack(dr_leaks[t])
            leak_rec[t] = {
                "n_pairs": int(len(lc)),
                "r_load_leak_rms_mm": float(np.sqrt(np.mean(np.sum(lc ** 2, axis=-1)))),
                "r_load_leak_max_mm": float(np.max(np.linalg.norm(lc, axis=-1))),
            }
        dE_nat_out = {
            "fold_id": fids_cat,
            "pos_err_mm": de_cat,
            "rec": {t: {"n_pairs": int(len(de_cat[t])), "delta_E_pos_rmse_mm": float(np.sqrt(np.mean(de_cat[t] ** 2)))} for t in MODEL_ORDER},
            "leak_rec": leak_rec,
        }

    # ---- Exp 2.3: delta_E_6d (b=256, seed=2002) ----
    dE_6d_out: dict[str, Any] | None = None
    if is_6d:
        rng_e = np.random.default_rng(2002)
        ortho_axes = build_ortho_axes(axes)
        chain_dict = {"before": pre, "after": post, "axes": axes, "flange": flange}
        load_levels = np.array([0.0, 0.4, 0.8], dtype=np.float64) * rating
        load_idx_all = rng_e.integers(0, len(load_levels), size=n_seq)
        payload_kg = load_levels[load_idx_all]
        com_levels = np.array([[0.0, 0.0, 0.08], [0.05, 0.0, 0.09], [0.02, 0.05, 0.10]], dtype=np.float64)
        payload_com = com_levels[load_idx_all]
        masses_8 = np.zeros(8, dtype=np.float64)
        masses_8[:3] = load_levels
        coms_8 = np.zeros((8, 3), dtype=np.float64)
        coms_8[:3] = com_levels
        k_lo, k_hi = ds.literature_stiffness_range_nm_rad
        k_base = np.exp(rng_e.uniform(np.log(k_lo * 1.2), np.log(k_hi * 0.8), size=6))
        k_base[3:] *= 0.45
        off_comp = (0.12 / np.maximum(k_base[:, None], 1.0)) * rng_e.uniform(0.8, 1.2, size=(6, 2))
        tau0 = np.array([1.5, 2.5, 1.5, 0.4, 0.4, 0.3], dtype=np.float64)
        espec = ElasticSpecV10(
            stiffness_nm_rad=k_base,
            offaxis_compliance_rad_nm=off_comp,
            ortho_axes_local=ortho_axes,
            lost_motion_rad=np.array([3.5e-5, 3.5e-5, 3.5e-5, 4.5e-5, 4.5e-5, 4.5e-5], dtype=np.float64),
            preload_torque_nm=tau0,
            rated_torque_bound_nm=np.maximum(tau0 / 0.03, 1.0),
            payload_masses_kg=masses_8,
            payload_com_m=coms_8,
        )
        t_def_8, _, _, _ = deform_v10(ds.q_rad, chain_dict, pre, weights, centers, espec, base=None)
        t_def = t_def_8[:, :3]
        dT_by_load = np.einsum("nlij,njk->nlik", t_def, np.linalg.inv(t_def[:, 0]))
        dT_a = dT_by_load[np.arange(n_seq), load_idx_all]
        obs_pos_inj = ds.obs_pos_m + (dT_a[:, :3, 3] + np.einsum("nij,nj->ni", dT_a[:, :3, :3] - np.eye(3)[None], ds.obs_pos_m))
        obs_rot_inj = np.einsum("nij,njk->nik", dT_a[:, :3, :3], ds.obs_rot_mats)
        dT_80 = dT_by_load[:, 2]
        dE_true_pos = 1000.0 * (dT_80[:, :3, 3] + np.einsum("nij,nj->ni", dT_80[:, :3, :3] - np.eye(3)[None], ds.nominal_tcp_m[:, :3, 3]))
        dE_true_rot = Rotation.from_matrix(dT_80[:, :3, :3]).as_rotvec()

        de6_p = {t: np.empty(n_seq, dtype=np.float64) for t in MODEL_ORDER}
        de6_r = {t: np.empty(n_seq, dtype=np.float64) for t in MODEL_ORDER}
        for fi, (sup_all, qry_idx) in enumerate(folds):
            sup_idx = subsample_iid_v10(sup_all, 256, seed=42 + 101 * fi + 256, strata=payload_kg)
            m0, c0 = payload_kg.copy(), payload_com.copy()
            m0[qry_idx], c0[qry_idx] = load_levels[0], com_levels[0]
            m8, c8 = payload_kg.copy(), payload_com.copy()
            m8[qry_idx], c8[qry_idx] = load_levels[2], com_levels[2]
            req0, _ = build_real_request_6d(ds, sup_idx, qry_idx, include_chain=True, include_load=True, obs_pos_override_m=obs_pos_inj, obs_rot_override_mats=obs_rot_inj, payload_override_kg=m0, payload_com_override_m=c0)
            req8, _ = build_real_request_6d(ds, sup_idx, qry_idx, include_chain=True, include_load=True, obs_pos_override_m=obs_pos_inj, obs_rot_override_mats=obs_rot_inj, payload_override_kg=m8, payload_com_override_m=c8)
            p0m = _predict_all_models_on_req(req0, models, device)
            p8m = _predict_all_models_on_req(req8, models, device)
            pn = ds.nominal_tcp_m[qry_idx, :3, 3]
            for t in MODEL_ORDER:
                e0p = project_chart_to_pos_mm_v10(p0m[t].e_hat, pn)
                e8p = project_chart_to_pos_mm_v10(p8m[t].e_hat, pn)
                de6_p[t][qry_idx] = np.linalg.norm((e8p - e0p) - dE_true_pos[qry_idx], axis=-1)
                de6_r[t][qry_idx] = np.linalg.norm(np.degrees((p8m[t].e_hat[:, 3:] - p0m[t].e_hat[:, 3:]) - dE_true_rot[qry_idx]), axis=-1)
        dE_6d_out = {
            "pos_err_mm": de6_p,
            "rot_err_deg": de6_r,
            "rec": {t: {"delta_E_pos_rmse_mm": float(np.sqrt(np.mean(de6_p[t] ** 2))), "delta_E_rot_rmse_deg": float(np.sqrt(np.mean(de6_r[t] ** 2)))} for t in MODEL_ORDER},
        }

    # ---- Exp 2.4: delta_R (seed=3003, 用于与参考 JSON 全指标对齐) ----
    xi_probe = _construct_orthogonal_joint_probe_v10(ds, target_pos_rms_mm=0.65, seed=3003)
    dT_p = chart_exp(xi_probe)
    obs_pos_r = ds.obs_pos_m + (dT_p[:, :3, 3] + np.einsum("nij,nj->ni", dT_p[:, :3, :3] - np.eye(3)[None], ds.obs_pos_m))
    obs_rot_r = np.einsum("nij,njk->nik", dT_p[:, :3, :3], ds.obs_rot_mats) if is_6d else None
    dR_true_pos = 1000.0 * (obs_pos_r - ds.obs_pos_m)
    dR_true_rot = xi_probe[:, 3:]

    dR_pos = {t: np.empty(n_seq, dtype=np.float64) for t in MODEL_ORDER}
    dR_rot = {t: np.empty(n_seq, dtype=np.float64) for t in MODEL_ORDER} if is_6d else None
    for fi, (sup_all, qry_idx) in enumerate(folds):
        sup_idx = subsample_iid_v10(sup_all, 256, seed=42 + 101 * fi + 256, strata=strata)
        pn = ds.nominal_tcp_m[qry_idx, :3, 3]
        if is_6d:
            req0, _ = build_real_request_6d(ds, sup_idx, qry_idx, include_chain=True, include_load=True, payload_override_kg=pay_kg, payload_com_override_m=pay_com)
            req1, _ = build_real_request_6d(ds, sup_idx, qry_idx, include_chain=True, include_load=True, obs_pos_override_m=obs_pos_r, obs_rot_override_mats=obs_rot_r, payload_override_kg=pay_kg, payload_com_override_m=pay_com)
            p0m = _predict_all_models_on_req(req0, models, device)
            p1m = _predict_all_models_on_req(req1, models, device)
            for t in MODEL_ORDER:
                r0p = project_chart_to_pos_mm_v10(p0m[t].r_hat_cond, pn)
                r1p = project_chart_to_pos_mm_v10(p1m[t].r_hat_cond, pn)
                dR_pos[t][qry_idx] = np.linalg.norm((r1p - r0p) - dR_true_pos[qry_idx], axis=-1)
                assert dR_rot is not None
                dR_rot[t][qry_idx] = np.linalg.norm(np.degrees((p1m[t].r_hat_cond[:, 3:] - p0m[t].r_hat_cond[:, 3:]) - dR_true_rot[qry_idx]), axis=-1)
        else:
            req0, _ = build_real_request(ds, sup_idx, qry_idx, include_chain=True, include_load=True, payload_override_kg=pay_kg, payload_com_override_m=pay_com)
            req1, _ = build_real_request(ds, sup_idx, qry_idx, include_chain=True, include_load=True, obs_pos_override_m=obs_pos_r, payload_override_kg=pay_kg, payload_com_override_m=pay_com)
            p0m = _predict_all_models_on_req(req0, models, device)
            p1m = _predict_all_models_on_req(req1, models, device)
            for t in MODEL_ORDER:
                r0p = _project_pred_3d(p0m[t], pn)[3]
                r1p = _project_pred_3d(p1m[t], pn)[3]
                dR_pos[t][qry_idx] = np.linalg.norm((r1p - r0p) - dR_true_pos[qry_idx], axis=-1)
    dR_rec = {
        t: {
            "delta_R_pos_rmse_mm": float(np.sqrt(np.mean(dR_pos[t] ** 2))),
            "delta_R_rot_rmse_deg": float(np.sqrt(np.mean(dR_rot[t] ** 2))) if (is_6d and dR_rot is not None) else None,
        }
        for t in MODEL_ORDER
    }

    # ---- Exp 2.5: Protocol A 天然真机非刚体残差 (b=512) ----
    nr_ge = {t: np.empty(n_seq, dtype=np.float64) for t in MODEL_ORDER}
    nr_ger = {t: np.empty(n_seq, dtype=np.float64) for t in MODEL_ORDER}
    nr_ref = np.empty(n_seq, dtype=np.float64)
    nr_eo_sq = np.empty(n_seq, dtype=np.float64)
    nr_eo_ro_sq = {t: np.empty(n_seq, dtype=np.float64) for t in MODEL_ORDER}
    nr_eo_dot_ro = {t: np.empty(n_seq, dtype=np.float64) for t in MODEL_ORDER}
    nr_ro_sq = {t: np.empty(n_seq, dtype=np.float64) for t in MODEL_ORDER}
    q_idx_all, y_all_l = [], []
    ge_hat_l = {t: [] for t in MODEL_ORDER}
    ger_hat_l = {t: [] for t in MODEL_ORDER}

    for fi, (sup_all, qry_idx) in enumerate(folds):
        sup_idx = subsample_iid_v10(sup_all, 512, seed=42 + 101 * fi + 512, strata=strata)
        pn = ds.nominal_tcp_m[qry_idx, :3, 3]
        if is_6d:
            req, _ = build_real_request_6d(ds, sup_idx, qry_idx, include_chain=True, include_load=True, payload_override_kg=pay_kg, payload_com_override_m=pay_com)
            y_true_pos = 1000.0 * (ds.obs_pos_m[qry_idx] - pn)
        else:
            req, y_true_pos = build_real_request(ds, sup_idx, qry_idx, include_chain=True, include_load=True, payload_override_kg=pay_kg, payload_com_override_m=pay_com)
        pmap = _predict_all_models_on_req(req, models, device)
        ge_ref_mm, q_ge = _fit_objective_ge_ref_pos_mm_v10(req, pn)
        e_ref = y_true_pos - ge_ref_mm
        ef = e_ref.reshape(-1)
        e_orth = (ef - q_ge @ (q_ge.T @ ef)).reshape(-1, 3)
        nr_ref[qry_idx] = np.linalg.norm(e_ref, axis=-1)
        nr_eo_sq[qry_idx] = np.sum(e_orth ** 2, axis=-1)
        q_idx_all.append(qry_idx)
        y_all_l.append(y_true_pos)

        for t in MODEL_ORDER:
            pred = pmap[t]
            if is_6d:
                tf = chart_exp(pred.y_hat) @ ds.nominal_tcp_m[qry_idx]
                tge = chart_exp(pred.g_hat + pred.e_hat) @ ds.nominal_tcp_m[qry_idx]
                err_ger = 1000.0 * (ds.obs_pos_m[qry_idx] - tf[:, :3, 3])
                err_ge = 1000.0 * (ds.obs_pos_m[qry_idx] - tge[:, :3, 3])
                r_pos = project_chart_to_pos_mm_v10(pred.r_hat_cond, pn)
                ge_p = 1000.0 * (tge[:, :3, 3] - pn)
                ger_p = 1000.0 * (tf[:, :3, 3] - pn)
            else:
                ger_p, gp, ep, r_pos, _ = _project_pred_3d(pred, pn)
                ge_p = gp + ep
                err_ger = y_true_pos - ger_p
                err_ge = y_true_pos - ge_p
            rf = r_pos.reshape(-1)
            r_orth = (rf - q_ge @ (q_ge.T @ rf)).reshape(-1, 3)
            nr_ge[t][qry_idx] = np.linalg.norm(err_ge, axis=-1)
            nr_ger[t][qry_idx] = np.linalg.norm(err_ger, axis=-1)
            nr_eo_ro_sq[t][qry_idx] = np.sum((e_orth - r_orth) ** 2, axis=-1)
            nr_eo_dot_ro[t][qry_idx] = np.sum(e_orth * r_orth, axis=-1)
            nr_ro_sq[t][qry_idx] = np.sum(r_orth ** 2, axis=-1)
            ge_hat_l[t].append(ge_p)
            ger_hat_l[t].append(ger_p)

    eo_e = float(np.sum(nr_eo_sq))
    nr_rec = {}
    for t in MODEL_ORDER:
        ro_e = float(np.sum(nr_ro_sq[t]))
        nr_rec[t] = {
            "rmse_model_ge_only_mm": float(np.sqrt(np.mean(nr_ge[t] ** 2))),
            "rmse_model_ger_full_mm": float(np.sqrt(np.mean(nr_ger[t] ** 2))),
            "rmse_ref_ge_ols_mm": float(np.sqrt(np.mean(nr_ref ** 2))),
            "obj_orth_r2": 0.0 if eo_e <= 1e-12 else float(1.0 - float(np.sum(nr_eo_ro_sq[t])) / eo_e),
            "obj_orth_corr": 0.0 if eo_e <= 1e-12 else float(float(np.sum(nr_eo_dot_ro[t])) / max(math.sqrt(eo_e * ro_e), 1e-12)),
        }

    # 重复构型确定性信号误差
    q_all = np.concatenate(q_idx_all)
    y_all = np.vstack(y_all_l)
    pay_r = np.round(pay_kg[q_all], 2)
    buckets: dict[tuple[int, float], list[int]] = defaultdict(list)
    for row_i, (g_id, p_val) in enumerate(zip(ds.groups[q_all], pay_r)):
        buckets[(int(g_id), float(p_val))].append(row_i)
    rep_rec: dict[str, dict[str, Any]] = {}
    rep_cells = [idxs for idxs in buckets.values() if len(idxs) >= 2]
    if rep_cells:
        nf_list = [y_all[r_i] - np.mean(y_all[idxs], axis=0) for idxs in rep_cells for r_i in idxs]
        nf_rms = float(np.sqrt(np.mean(np.sum(np.vstack(nf_list) ** 2, axis=-1))))
        for t in MODEL_ORDER:
            gea, gera = np.vstack(ge_hat_l[t]), np.vstack(ger_hat_l[t])
            re_ge = [np.mean(y_all[idxs], axis=0) - np.mean(gea[idxs], axis=0) for idxs in rep_cells]
            re_ger = [np.mean(y_all[idxs], axis=0) - np.mean(gera[idxs], axis=0) for idxs in rep_cells]
            g_rms = float(np.sqrt(np.mean(np.sum(np.vstack(re_ge) ** 2, axis=-1))))
            f_rms = float(np.sqrt(np.mean(np.sum(np.vstack(re_ger) ** 2, axis=-1))))
            rep_rec[t] = {
                "n_repeated_cells": len(rep_cells),
                "irreducible_repeat_noise_rms_mm": nf_rms,
                "repeatable_signal_err_ge_only_mm": g_rms,
                "repeatable_signal_err_ger_full_mm": f_rms,
                "repeatable_signal_gain_pct": float(100.0 * (g_rms - f_rms) / max(g_rms, 1e-12)),
            }

    print(f"[ExpB] {sn:26s} DONE ({time.perf_counter() - t0:5.1f}s)", flush=True)
    return sn, {
        "fold_id": fold_id_arr,
        "e1_pos": e1_pos, "e1_rot": e1_rot, "e1_cov": e1_cov, "e1_nll": e1_nll, "e1_rec": e1_rec,
        "dG_pos": dG_pos, "dG_rot": dG_rot, "dG_rec": dG_rec,
        "dE_nat": dE_nat_out,
        "dE_6d": dE_6d_out,
        "dR_rec": dR_rec,
        "nr_ger": nr_ger, "nr_eo_sq": nr_eo_sq, "nr_eo_ro_sq": nr_eo_ro_sq, "nr_rec": nr_rec,
        "rep_rec": rep_rec,
    }


def _verify_alignment_vs_ref(tag: str, ref_path: Path, seq_results: dict[str, dict[str, Any]], tol: float = 1e-5) -> dict[str, Any]:
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    max_e1, where_e1 = 0.0, ""
    for sn, sr in seq_results.items():
        ref_m = ref["exp1_total_and_budgets"]["per_sequence"][sn]["by_budget"]["512"]
        for mk, mv in sr["e1_rec"][tag].items():
            d = abs(float(mv) - float(ref_m[mk]))
            if d > max_e1:
                max_e1, where_e1 = d, f"{sn}/b=512/{mk}"

    max_e2, where_e2 = 0.0, ""
    ref_e2 = ref["exp2_single_source_diff"]
    for sn, sr in seq_results.items():
        for k, v in sr["dG_rec"][tag].items():
            if v is not None:
                d = abs(float(v) - float(ref_e2["delta_G_by_sequence"][sn][k]))
                if d > max_e2:
                    max_e2, where_e2 = d, f"dG/{sn}/{k}"
        if sr["dE_nat"] is not None:
            d = abs(float(sr["dE_nat"]["rec"][tag]["delta_E_pos_rmse_mm"]) - float(ref_e2["delta_E_natural_multiload"][sn]["delta_E_pos_rmse_mm"]))
            if d > max_e2:
                max_e2, where_e2 = d, f"dE_nat/{sn}"
        if sr["dE_6d"] is not None:
            for k, v in sr["dE_6d"]["rec"][tag].items():
                d = abs(float(v) - float(ref_e2["delta_E_6d_controlled"][sn][k]))
                if d > max_e2:
                    max_e2, where_e2 = d, f"dE_6d/{sn}/{k}"
        for k, v in sr["dR_rec"][tag].items():
            if v is not None:
                d = abs(float(v) - float(ref_e2["delta_R_by_sequence"][sn][k]))
                if d > max_e2:
                    max_e2, where_e2 = d, f"dR/{sn}/{k}"
        if "natural_R_verification" in ref_e2:
            ref_nr = ref_e2["natural_R_verification"]["per_sequence"][sn]
            for k, v in sr["nr_rec"][tag].items():
                d = abs(float(v) - float(ref_nr[k]))
                if d > max_e2:
                    max_e2, where_e2 = d, f"natR/{sn}/{k}"

    if max_e1 > tol or max_e2 > tol:
        raise AssertionError(f"[{tag}] 硬对齐失败: max_e1={max_e1:.3e} ({where_e1}), max_e2={max_e2:.3e} ({where_e2})")
    return {
        "tag": tag,
        "ref_json": str(ref_path.relative_to(REPO_ROOT)),
        "passed": True,
        "tol": tol,
        "max_abs_diff_exp1": max_e1,
        "where_exp1": where_e1,
        "max_abs_diff_exp2": max_e2,
        "where_exp2": where_e2,
        "has_ref_natural_r": "natural_R_verification" in ref_e2,
    }


def _run_experiment_b(repo_root: Path, *, device: str, workers: int, n_boot: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    ds_list = [ds for ds in load_all_real_robots_v10(repo_root / "datasets" / "real") if ds.name != EXCLUDED_SEQ]
    seqs_sorted = [ds.name for ds in sorted(ds_list, key=lambda x: len(x.q_rad), reverse=True)]
    seq_res: dict[str, dict[str, Any]] = {}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=min(workers, len(seqs_sorted)),
        mp_context=ctx,
        initializer=_init_exp_b_worker,
        initargs=(str(repo_root), device),
    ) as pool:
        for sn, res in pool.map(_worker_exp_b_one_seq, seqs_sorted):
            seq_res[sn] = res

    aligns = {}
    for tag, ref_rel in REF_REAL_JSON_BY_TAG.items():
        aligns[tag] = _verify_alignment_vs_ref(tag, repo_root / ref_rel, seq_res, tol=1e-5)
        print(f"[ExpB ALIGN OK] {tag}: max_e1={aligns[tag]['max_abs_diff_exp1']:.2e}, max_e2={aligns[tag]['max_abs_diff_exp2']:.2e} (natR_ref={aligns[tag]['has_ref_natural_r']})", flush=True)

    seqs = sorted(seq_res.keys())
    seqs_3d = [s for s in seqs if s not in SEQS_6D]
    fold_ids = {sn: seq_res[sn]["fold_id"] for sn in seqs}
    fw_e1 = _build_fold_weights(fold_ids, seqs, n_boot=n_boot, seed=20261202)

    def _agg(seq_list: list[str], getter, *, is_rmse: bool, by_robot: bool, lower: bool, target: float | None = None):
        s_o, s_b = {}, {}
        for sn in seq_list:
            s_o[sn], s_b[sn] = _seq_boot_metric(getter(seq_res[sn]), sn, fw_e1, fold_ids[sn], is_rmse=is_rmse)
        om, bm = _macro_boot_from_seq(s_o, s_b, seq_list, by_robot=by_robot)
        return {"values": {t: _r(om[t], 6) for t in MODEL_ORDER}, "comparisons": _compare_pair_dict(om, bm, lower_is_better=lower, target_val=target)}, s_o, s_b

    pos_m8, pos_so, pos_sb = _agg(seqs, lambda r: r["e1_pos"], is_rmse=True, by_robot=True, lower=True)
    pos_6d, _, _ = _agg(list(SEQS_6D), lambda r: r["e1_pos"], is_rmse=True, by_robot=False, lower=True)
    rot_6d, _, _ = _agg(list(SEQS_6D), lambda r: r["e1_rot"], is_rmse=True, by_robot=False, lower=True)
    cov_6d, _, _ = _agg(list(SEQS_6D), lambda r: r["e1_cov"], is_rmse=False, by_robot=False, lower=False, target=0.95)
    nll_6d, _, _ = _agg(list(SEQS_6D), lambda r: r["e1_nll"], is_rmse=False, by_robot=False, lower=True)
    pos_3d, _, _ = _agg(seqs_3d, lambda r: r["e1_pos"], is_rmse=True, by_robot=True, lower=True)
    cov_3d, _, _ = _agg(seqs_3d, lambda r: r["e1_cov"], is_rmse=False, by_robot=True, lower=False, target=0.95)
    nll_3d, _, _ = _agg(seqs_3d, lambda r: r["e1_nll"], is_rmse=False, by_robot=True, lower=True)

    exp1_per_seq = {
        sn: {
            "robot": SEQUENCE_TO_PHYSICAL_ROBOT_V10[sn],
            "mode": "6D" if sn in SEQS_6D else "3D",
            "pos_rmse_mm": {"values": {t: _r(pos_so[sn][t], 6) for t in MODEL_ORDER}, "comparisons": _compare_pair_dict(pos_so[sn], pos_sb[sn], lower_is_better=True)},
            "all_metrics": {t: {k: _r(v, 6) for k, v in seq_res[sn]["e1_rec"][t].items()} for t in MODEL_ORDER},
        }
        for sn in seqs
    }

    # Exp 2
    dg_m8, _, _ = _agg(seqs, lambda r: r["dG_pos"], is_rmse=True, by_robot=True, lower=True)
    dg_r6, _, _ = _agg(list(SEQS_6D), lambda r: r["dG_rot"], is_rmse=True, by_robot=False, lower=True)
    de6_p, _, _ = _agg(list(SEQS_6D), lambda r: r["dE_6d"]["pos_err_mm"], is_rmse=True, by_robot=False, lower=True)
    de6_r, _, _ = _agg(list(SEQS_6D), lambda r: r["dE_6d"]["rot_err_deg"], is_rmse=True, by_robot=False, lower=True)
    nr_full, _, _ = _agg(seqs, lambda r: r["nr_ger"], is_rmse=True, by_robot=True, lower=True)

    # delta_E_nat (1,960 pairs)
    fids_de = {sn: seq_res[sn]["dE_nat"]["fold_id"] for sn in SEQS_DE_NAT}
    fw_de = _build_fold_weights(fids_de, list(SEQS_DE_NAT), n_boot=n_boot, seed=20261203)
    de_so, de_sb = {}, {}
    for sn in SEQS_DE_NAT:
        de_so[sn], de_sb[sn] = _seq_boot_metric(seq_res[sn]["dE_nat"]["pos_err_mm"], sn, fw_de, fids_de[sn], is_rmse=True)
    de_m2_o, de_m2_b = _macro_boot_from_seq(de_so, de_sb, list(SEQS_DE_NAT), by_robot=True)
    de_m3_o, de_m3_b = _macro_boot_from_seq(de_so, de_sb, list(SEQS_DE_NAT), by_robot=False)
    total_pairs = sum(len(seq_res[sn]["dE_nat"]["pos_err_mm"]["Full"]) for sn in SEQS_DE_NAT)
    de_pool_o, de_pool_b = {}, {}
    for t in MODEL_ORDER:
        ss_o = 0.0
        ss_b = np.zeros((n_boot,), dtype=np.float64)
        for sn in SEQS_DE_NAT:
            arr2 = seq_res[sn]["dE_nat"]["pos_err_mm"][t] ** 2
            for fi in sorted(np.unique(fids_de[sn]).tolist()):
                idx, w = fw_de[(sn, int(fi))]
                sub = arr2[idx]
                ss_o += float(np.sum(sub))
                ss_b += (w @ sub) * float(len(idx))
        de_pool_o[t] = math.sqrt(ss_o / float(total_pairs))
        de_pool_b[t] = np.sqrt(np.maximum(ss_b / float(total_pairs), 0.0))

    # Protocol A R^2_⊥ exact bootstrap
    nr_r2_so, nr_r2_sb = {}, {}
    for sn in seqs:
        eo2 = seq_res[sn]["nr_eo_sq"]
        uniq_f = sorted(np.unique(fold_ids[sn]).tolist())
        r2o, r2b = {}, {}
        for t in MODEL_ORDER:
            df2 = seq_res[sn]["nr_eo_ro_sq"][t]
            s_eo_o, s_df_o = float(np.sum(eo2)), float(np.sum(df2))
            s_eo_b = np.zeros((n_boot,), dtype=np.float64)
            s_df_b = np.zeros((n_boot,), dtype=np.float64)
            for fi in uniq_f:
                idx, w = fw_e1[(sn, int(fi))]
                sc = float(len(idx))
                s_eo_b += (w @ eo2[idx]) * sc
                s_df_b += (w @ df2[idx]) * sc
            r2o[t] = 0.0 if s_eo_o <= 1e-12 else (1.0 - s_df_o / s_eo_o)
            r2b[t] = np.where(s_eo_b <= 1e-12, 0.0, 1.0 - s_df_b / np.maximum(s_eo_b, 1e-12))
        nr_r2_so[sn], nr_r2_sb[sn] = r2o, r2b
    nr_r2_o, nr_r2_b = _macro_boot_from_seq(nr_r2_so, nr_r2_sb, seqs, by_robot=True)

    rob_g = _group_seqs_by_robot(seqs)
    nr_detail = {}
    for t in MODEL_ORDER:
        def _m8(key: str) -> float:
            return float(np.mean([np.mean([seq_res[sn]["nr_rec"][t][key] for sn in sns]) for sns in rob_g.values()]))
        leaks = [seq_res[sn]["dE_nat"]["leak_rec"][t]["r_load_leak_rms_mm"] for sn in SEQS_DE_NAT]
        nr_detail[t] = {
            "macro_8_ref_ge_mm": _r(_m8("rmse_ref_ge_ols_mm"), 6),
            "macro_8_ge_only_mm": _r(_m8("rmse_model_ge_only_mm"), 6),
            "macro_8_ger_full_mm": _r(_m8("rmse_model_ger_full_mm"), 6),
            "macro_8_obj_orth_r2": _r(_m8("obj_orth_r2"), 6),
            "macro_8_obj_orth_corr": _r(_m8("obj_orth_corr"), 6),
            "mean_multiload_r_leak_rms_mm": _r(float(np.mean(leaks)), 6),
            "kr210_3load_repeatable": {
                k: _r(v, 6) if isinstance(v, float) else v
                for k, v in seq_res["Ext_KUKA_Romano_3Load"]["rep_rec"][t].items()
            },
        }

    return {
        "n_robots": 8,
        "n_sequences": 11,
        "excluded_sequence": EXCLUDED_SEQ,
        "n_bootstrap": n_boot,
        "alignment_checks": aligns,
        "elapsed_s": _r(time.perf_counter() - t0, 2),
        "exp1_b512": {
            "macro_8_robots_pos_rmse_mm": pos_m8,
            "mean_6d_3seq": {"pos_rmse_mm": pos_6d, "rot_rmse_deg": rot_6d, "cov95_pose6d": cov_6d, "marg6d_nll": nll_6d},
            "macro_3d_7robots": {"pos_rmse_mm": pos_3d, "cov95_pos3d": cov_3d, "marg3d_nll": nll_3d},
            "per_sequence": exp1_per_seq,
        },
        "exp2": {
            "delta_G_macro_8_robots_pos_mm": dg_m8,
            "delta_G_mean_6d_3seq_rot_deg": dg_r6,
            "delta_E_nat_n_pairs": int(total_pairs),
            "delta_E_nat_macro_2robots_pos_mm": {"values": {t: _r(de_m2_o[t], 6) for t in MODEL_ORDER}, "comparisons": _compare_pair_dict(de_m2_o, de_m2_b, lower_is_better=True)},
            "delta_E_nat_mean_3seq_pos_mm": {"values": {t: _r(de_m3_o[t], 6) for t in MODEL_ORDER}, "comparisons": _compare_pair_dict(de_m3_o, de_m3_b, lower_is_better=True)},
            "delta_E_nat_pooled_pairs_pos_mm": {"values": {t: _r(de_pool_o[t], 6) for t in MODEL_ORDER}, "comparisons": _compare_pair_dict(de_pool_o, de_pool_b, lower_is_better=True)},
            "delta_E_nat_by_seq": {sn: {"values": {t: _r(de_so[sn][t], 6) for t in MODEL_ORDER}, "comparisons": _compare_pair_dict(de_so[sn], de_sb[sn], lower_is_better=True)} for sn in SEQS_DE_NAT},
            "delta_E_6d_mean_3seq_pos_mm": de6_p,
            "delta_E_6d_mean_3seq_rot_deg": de6_r,
            "protocol_A_macro_8_ger_full_mm": nr_full,
            "protocol_A_macro_8_obj_orth_r2": {"values": {t: _r(nr_r2_o[t], 6) for t in MODEL_ORDER}, "comparisons": _compare_pair_dict(nr_r2_o, nr_r2_b, lower_is_better=False)},
            "protocol_A_details": nr_detail,
        },
    }


# ==============================================================================
# 实验 C：7 模型 × 240 台未见拓扑 × 3 场景（C0/C1/C2）× 3 视图（6D+Enc/6D/3D）
# ==============================================================================
def _build_ood_stress_dq_and_dxi(
    grid,
    scenario: str,
    seed_key: str,
    *,
    target_pos_rms_mm: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """返回 `(dq_rad_inj [400,6], dxi_inj [400,6])`，精确满足 `dxi = M @ J_tcp @ dq_rad`。"""
    seed = int.from_bytes(hashlib.sha256(f"{scenario}|{seed_key}".encode("utf-8")).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    nc_val = grid.robot["nominal_chain"]["value"]
    chain_dict = {
        "before": np.asarray(nc_val["joint_pre_m"], dtype=np.float64),
        "after": np.asarray(nc_val["joint_post_m"], dtype=np.float64),
        "axes": np.asarray(nc_val["joint_axis_local"], dtype=np.float64),
        "flange": np.asarray(nc_val["link6_to_flange_m"], dtype=np.float64),
    }
    _, j_tcp, m_map = tcp_jacobian_and_chart_map(chain_dict, grid.q)
    n_q = grid.q.shape[0]
    limits = np.asarray(grid.robot["joint_limits_rad"]["value"], dtype=np.float64)
    u = (grid.q - limits[None, :, 0]) / np.maximum(limits[:, 1] - limits[:, 0], 1e-3)[None, :]

    if scenario == "C1_harm34":
        dq = np.zeros((n_q, 6), dtype=np.float64)
        for h in (3, 4):
            dq += rng.normal(0.0, 1.0, size=(1, 6)) * np.cos(h * grid.q) + rng.normal(0.0, 1.0, size=(1, 6)) * np.sin(h * grid.q)
    elif scenario == "C2_cross_nonstat":
        dq_cross = np.zeros((n_q, 6), dtype=np.float64)
        for a, b in ((0, 1), (1, 2), (2, 3), (0, 2), (1, 4), (3, 4)):
            dq_cross += rng.normal(0.0, 0.45, size=(1, 6)) * (np.sin(math.pi * u[:, a : a + 1]) * np.cos(math.pi * u[:, b : b + 1]))
        n_c = 48
        centers = u[rng.choice(n_q, size=n_c, replace=False)]
        rc = np.minimum(np.linalg.norm(u[:, None, :] - centers[None, :, :], axis=-1) / 0.25, 1.0)
        phi = ((1.0 - rc) ** 4) * (4.0 * rc + 1.0)
        env_c = np.exp(-2.5 * np.sum((u[:, None, :3] - centers[None, :, :3]) ** 2, axis=-1))
        mod_q23 = 1.0 + 1.2 * np.sin(2.0 * math.pi * u[:, 1:2]) * np.cos(2.0 * math.pi * u[:, 2:3])
        dq_local = ((phi * env_c) @ rng.normal(0.0, 1.0, size=(n_c, 6))) * mod_q23
        dq_cross /= max(float(np.std(dq_cross)), 1e-8)
        dq_local /= max(float(np.std(dq_local)), 1e-8)
        dq = 0.55 * dq_cross + 0.85 * dq_local
    else:
        raise ValueError(f"未知实验 C 场景: {scenario!r}")

    dq = dq - np.mean(dq, axis=0, keepdims=True)
    dxi_raw = np.einsum("qij,qj->qi", m_map, np.einsum("qij,qj->qi", j_tcp, dq))
    pos_mm = project_chart_to_pos_mm_v10(dxi_raw, grid.nominal[:, 0, :3, 3])
    cur_rms = float(np.sqrt(np.mean(np.sum(pos_mm ** 2, axis=-1))))
    if cur_rms < 1e-8:
        raise RuntimeError(f"分片 {seed_key} 场景 {scenario} 注入场退化为零")
    scale = target_pos_rms_mm / cur_rms
    return dq * scale, dxi_raw * scale


def _score_3d_marginal_from_pred(
    pred: PredictionV10,
    query_conditions: np.ndarray,
    nominal_m: np.ndarray,
    actual_pose_m: np.ndarray,
) -> tuple[float, float]:
    q_idx, l_idx = np.asarray(query_conditions, dtype=int).T
    nom_cond = nominal_m[q_idx, l_idx]
    act_q = actual_pose_m[q_idx, l_idx]
    fitted_pose = chart_exp(pred.y_hat) @ nom_cond
    pos_err_mm = 1000.0 * (act_q[..., :3, 3] - fitted_pose[:, None, :3, 3])
    cov3_mm2 = project_cov_to_pos_mm2_v10(pred.cov6_cond, nom_cond[:, :3, 3])
    return _single_point_gaussian_stats(pos_err_mm, cov3_mm2, CHI2_3D_95)


_EXP_C_CTX: dict[str, Any] = {}


def _init_exp_c_worker(repo_root_str: str, device: str) -> None:
    torch.set_num_threads(1)
    repo_root = Path(repo_root_str)
    _EXP_C_CTX["device"] = device
    _EXP_C_CTX["ds"] = ReadOnlyTestDatasetV10(
        repo_root / "datasets" / "virtual" / "ger_v10_formal_b4605a65",
        report_dir=repo_root / "datasets" / "virtual" / "audit",
    )
    _EXP_C_CTX["models"] = _load_all_7_models(repo_root, device)


def _eval_one_ood_record(rec) -> dict[str, Any]:
    ds: ReadOnlyTestDatasetV10 = _EXP_C_CTX["ds"]
    models = _EXP_C_CTX["models"]
    device = _EXP_C_CTX["device"]
    grid = ds.grid(rec)
    truth = ds.test_labels(rec)
    obs_q_orig = load_obs_q_grid_v10(ds.root, rec)
    if obs_q_orig is None:
        raise RuntimeError(f"分片 {rec.directory} 缺少双编码器 obs_q_rad，无法运行 6D+Enc 视图")
    n_loads = grid.nominal.shape[1]

    out: dict[str, Any] = {"directory": rec.directory, "model": rec.model, "tier": rec.tier, "scenarios": {}}
    for scen in EXP_C_SCENARIOS:
        if scen == "C0_orig":
            grid_cur, truth_cur, obs_q_cur = grid, truth, obs_q_orig
        else:
            dq_inj, dxi_inj = _build_ood_stress_dq_and_dxi(grid, scen, rec.directory, target_pos_rms_mm=0.35)
            total_new = truth["total"] + dxi_inj[:, None, None, :]
            actual_new = chart_exp(total_new) @ grid.nominal[:, :, None, :, :]
            r_mean_new = truth["R_mean"] + dxi_inj
            r_tcp_new = np.mean(
                [shapley_tcp_decomposition_mm(truth["G"][:, l], truth["E"][:, l], r_mean_new, grid.nominal[:, l])[2] for l in range(n_loads)],
                axis=0,
            )
            truth_cur = dict(truth)
            truth_cur["total"] = total_new
            truth_cur["R_mean"] = r_mean_new
            truth_cur["R_mean_tcp_mm"] = r_tcp_new
            grid_cur = replace(grid, actual=actual_new)
            # 严格因果同步更新双编码器关节输出侧实测角 obs_q_rad（对齐 generator.py L736-742）
            obs_q_cur = obs_q_orig + dq_inj[:, None, None, :]

        folds = ds.episodes(rec, grid_cur, repeats=1)
        scen_res: dict[str, Any] = {}
        for view in EXP_C_VIEWS:
            legacy_view = to_legacy_episode_view_v10(view)
            is_full = (view == FULL_VIEW_V10)
            is_3d = (view == MISSING_OBS_Q_ROT_VIEW_V10)
            fold_raws = {t: [] for t in MODEL_ORDER}
            fold_c3 = {t: [] for t in MODEL_ORDER}
            fold_n3 = {t: [] for t in MODEL_ORDER}
            for ep in folds:
                for req in ep.public_requests(legacy_view, rec.directory, budgets=(512,)):
                    obs_q_sup = None
                    if is_full:
                        tri = ep.support[: req.support_budget]
                        obs_q_sup = obs_q_cur[tri[:, 0], tri[:, 1], tri[:, 2]].copy()
                    req_v10 = build_request_v10(req, view=view, obs_q_sup=obs_q_sup)
                    pmap = _predict_all_models_on_req(req_v10, models, device)
                    for t in MODEL_ORDER:
                        pred = pmap[t]
                        fold_raws[t].append(
                            score_sim_episode_v10(pred, ep.query, ep.configs, grid_cur.nominal, grid_cur.actual, truth_cur)
                        )
                        if is_3d:
                            c3, n3 = _score_3d_marginal_from_pred(pred, ep.query, grid_cur.nominal, grid_cur.actual)
                            fold_c3[t].append(c3)
                            fold_n3[t].append(n3)
            by_tag = {}
            for t in MODEL_ORDER:
                md = finalize_sim_metrics_v10(np.mean(fold_raws[t], axis=0))
                if is_3d:
                    md["cov95_pos3d"] = float(np.mean(fold_c3[t]))
                    md["marg3d_nll"] = float(np.mean(fold_n3[t]))
                by_tag[t] = md
            scen_res[view] = by_tag
        out["scenarios"][scen] = scen_res
    return out


def _wilcoxon_p(diffs: np.ndarray) -> float:
    nz = diffs[diffs != 0.0]
    if len(nz) == 0:
        return 1.0
    try:
        if len(nz) <= 50:
            return float(stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided", method="exact").pvalue)
        return float(stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided").pvalue)
    except ValueError:
        return 1.0


def _compare_ood_all_ablations(
    inst_by_t: dict[str, np.ndarray],
    mod_by_t: dict[str, np.ndarray],
    *,
    metric_name: str,
    n_boot: int,
    seed: int,
) -> dict[str, dict[str, Any]]:
    is_cov = metric_name in ("cov95_pose6d", "cov95_pos3d")
    raw_mod: dict[str, dict[str, Any]] = {}
    p_mod_list: list[float] = []
    p_inst_list: list[float] = []

    for ai, ab in enumerate(ABLATION_TAGS):
        if is_cov:
            d_i = np.abs(inst_by_t[ab] - 0.95) - np.abs(inst_by_t["Full"] - 0.95)
            d_m = np.abs(mod_by_t[ab] - 0.95) - np.abs(mod_by_t["Full"] - 0.95)
            rel_m, rel_i = None, None
        else:
            d_i = inst_by_t[ab] - inst_by_t["Full"]
            d_m = mod_by_t[ab] - mod_by_t["Full"]
            rel_m = 100.0 * float(np.mean(d_m)) / max(abs(float(np.mean(mod_by_t[ab]))), 1e-12)
            rel_i = 100.0 * float(np.mean(d_i)) / max(abs(float(np.mean(inst_by_t[ab]))), 1e-12)

        pm = _wilcoxon_p(d_m)
        pi = _wilcoxon_p(d_i)
        p_mod_list.append(pm)
        p_inst_list.append(pi)
        wm = int(np.sum(d_m > 0.0))
        wi = int(np.sum(d_i > 0.0))
        dm_dir = "full_better" if float(np.mean(d_m)) > 0.0 else ("ablation_better" if float(np.mean(d_m)) < 0.0 else "tie")
        di_dir = "full_better" if float(np.mean(d_i)) > 0.0 else ("ablation_better" if float(np.mean(d_i)) < 0.0 else "tie")
        rng = np.random.default_rng(seed + ai * 31)
        idx_b = rng.integers(0, len(d_i), size=(n_boot, len(d_i)))
        ci95_i = [float(x) for x in np.quantile(np.mean(d_i[idx_b], axis=1), [0.025, 0.975])]
        raw_mod[ab] = {
            "m12_gain": _r(float(np.mean(d_m)), 6),
            "m12_rel_pct": _r(rel_m, 3),
            "m12_wins": f"{wm}/{len(d_m)}",
            "m12_p_raw": _r(pm, 6),
            "m12_stars_raw": _stars_dual(pm, dm_dir),
            "m12_dir": dm_dir,
            "i240_gain": _r(float(np.mean(d_i)), 6),
            "i240_median": _r(float(np.median(d_i)), 6),
            "i240_rel_pct": _r(rel_i, 3),
            "i240_ci95": [_r(ci95_i[0], 6), _r(ci95_i[1], 6)],
            "i240_wins": f"{wi}/{len(d_i)}",
            "i240_wr": _r(wi / float(len(d_i)), 4),
            "i240_p_raw": _r(pi, 6),
            "i240_stars_raw": _stars_dual(pi, di_dir),
            "i240_dir": di_dir,
        }

    adj_pm = holm_bonferroni_adjust(p_mod_list)
    adj_pi = holm_bonferroni_adjust(p_inst_list)
    for ab, apm, api in zip(ABLATION_TAGS, adj_pm, adj_pi):
        it = raw_mod[ab]
        it["m12_p_holm6"] = _r(apm, 6)
        it["m12_stars_holm6"] = _stars_dual(float(apm), it.pop("m12_dir"))
        it["i240_p_holm6"] = _r(api, 6)
        it["i240_stars_holm6"] = _stars_dual(float(api), it.pop("i240_dir"))
    return raw_mod


def _run_experiment_c(repo_root: Path, *, device: str, workers: int, n_per_model: int, n_boot: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    ds = ReadOnlyTestDatasetV10(
        repo_root / "datasets" / "virtual" / "ger_v10_formal_b4605a65",
        report_dir=repo_root / "datasets" / "virtual" / "audit",
    )
    by_m: dict[str, list] = defaultdict(list)
    for r in ds.records("Test-OOD"):
        by_m[r.model].append(r)

    rng_s = np.random.default_rng(20261228)
    sampled = []
    for m_name in sorted(by_m.keys()):
        rm = sorted(by_m[m_name], key=lambda x: x.directory)
        idx = sorted(rng_s.choice(len(rm), size=n_per_model, replace=False).tolist())
        sampled.extend([rm[i] for i in idx])
    models_sorted = sorted(by_m.keys())
    print(f"[ExpC START] {len(sampled)} insts ({len(models_sorted)}x{n_per_model}) x 3 scens x 3 views x 7 models, workers={workers}", flush=True)

    rows = []
    done = 0
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=min(workers, len(sampled)),
        mp_context=ctx,
        initializer=_init_exp_c_worker,
        initargs=(str(repo_root), device),
    ) as pool:
        for res in pool.map(_eval_one_ood_record, sampled, chunksize=2):
            rows.append(res)
            done += 1
            if done % 30 == 0 or done == len(sampled):
                print(f"[ExpC] {done}/{len(sampled)} done ({time.perf_counter() - t0:.1f}s)", flush=True)

    sq_set = {k for k, is_sq in zip(SIM_METRIC_KEYS_V10, SIM_METRIC_IS_SQUARED_V10) if is_sq}
    m_idxs = {m: [i for i, row in enumerate(rows) if row["model"] == m] for m in models_sorted}

    def _collect_arrays(scen: str, view: str, mk: str):
        inst_d = {t: np.array([row["scenarios"][scen][view][t][mk] for row in rows], dtype=np.float64) for t in MODEL_ORDER}
        mod_d = {}
        for t in MODEL_ORDER:
            if mk in sq_set:
                mod_d[t] = np.array([float(np.sqrt(np.mean(inst_d[t][m_idxs[m]] ** 2))) for m in models_sorted], dtype=np.float64)
            else:
                mod_d[t] = np.array([float(np.mean(inst_d[t][m_idxs[m]])) for m in models_sorted], dtype=np.float64)
        return inst_d, mod_d

    scenarios_out: dict[str, Any] = {}
    for s_i, scen in enumerate(EXP_C_SCENARIOS):
        scen_out: dict[str, Any] = {}
        for v_i, view in enumerate(EXP_C_VIEWS):
            m_keys = EXP_C_METRICS_3D if view == MISSING_OBS_Q_ROT_VIEW_V10 else EXP_C_METRICS_6D
            metrics_out: dict[str, Any] = {}
            for k_i, mk in enumerate(m_keys):
                inst_d, mod_d = _collect_arrays(scen, view, mk)
                metrics_out[mk] = {
                    "values_macro12": {t: _r(float(np.mean(mod_d[t])), 6) for t in MODEL_ORDER},
                    "comparisons": _compare_ood_all_ablations(
                        inst_d, mod_d, metric_name=mk, n_boot=n_boot, seed=20262000 + s_i * 10000 + v_i * 1000 + k_i * 17
                    ),
                }
            scen_out[view] = {"metrics": metrics_out}
        scenarios_out[scen] = scen_out

    # 额外计算 C1-C0 与 C2-C0 的增量退化对照（核心 5 项指标）
    inc_out: dict[str, Any] = {}
    for s_i, scen in enumerate(("C1_harm34", "C2_cross_nonstat")):
        inc_v: dict[str, Any] = {}
        for v_i, view in enumerate(EXP_C_VIEWS):
            nll_k = "marg3d_nll" if view == MISSING_OBS_Q_ROT_VIEW_V10 else "marg6d_nll"
            key_list = ("pos_rmse_mm", "G_pos_rmse_mm", "E_pos_rmse_mm", "R_pos_rmse_mm", nll_k)
            mk_out: dict[str, Any] = {}
            for k_i, mk in enumerate(key_list):
                i_cur, m_cur = _collect_arrays(scen, view, mk)
                i_c0, m_c0 = _collect_arrays("C0_orig", view, mk)
                di = {t: i_cur[t] - i_c0[t] for t in MODEL_ORDER}
                dm = {t: m_cur[t] - m_c0[t] for t in MODEL_ORDER}
                mk_out[mk] = {
                    "delta_macro12": {t: _r(float(np.mean(dm[t])), 6) for t in MODEL_ORDER},
                    "comparisons": _compare_ood_all_ablations(
                        di, dm, metric_name=mk, n_boot=n_boot, seed=20269000 + s_i * 5000 + v_i * 500 + k_i * 19
                    ),
                }
            inc_v[view] = mk_out
        inc_out[f"{scen}_minus_C0"] = inc_v

    return {
        "n_models": len(models_sorted),
        "n_per_model": n_per_model,
        "n_installations": len(sampled),
        "budget": 512,
        "target_added_pos_rms_mm": 0.35,
        "sample_seed": 20261228,
        "models": models_sorted,
        "sampled_directories": [r.directory for r in sampled],
        "elapsed_s": _r(time.perf_counter() - t0, 2),
        "scenarios": scenarios_out,
        "incremental_delta_vs_C0": inc_out,
    }


def _build_pain_point_diagonal_matrix(exp_a: dict, exp_b: dict, exp_c: dict) -> dict[str, Any]:
    """构建可直接映射至论文表 2 Panel B 的“7 模型 × 多维痛点指标”汇总矩阵。"""
    def _row_entry(block: dict[str, Any], val_key: str = "values") -> dict[str, Any]:
        vals = block[val_key]
        comps = block["comparisons"]
        out = {"Full": {"val": vals["Full"], "mark": "anchor"}}
        for ab in ABLATION_TAGS:
            c = comps[ab]
            gain = c.get("gain", c.get("m12_gain"))
            st_h = c.get("stars_holm6", c.get("m12_stars_holm6"))
            st_r = c.get("stars_raw", c.get("m12_stars_raw"))
            out[ab] = {"val": vals[ab], "gain": gain, "stars_holm6": st_h, "stars_raw": st_r}
        return out

    e_a = exp_a["bands"]
    e_b1 = exp_b["exp1_b512"]
    e_b2 = exp_b["exp2"]
    e_cs = exp_c["scenarios"]
    return {
        "A_H_harm34_8rob_dy_mm": _row_entry(e_a["H_harm34_only"]["metrics"]["rmse_dy_mm"]["macro_8_robots"]),
        "A_H_harm34_6d_dy_mm": _row_entry(e_a["H_harm34_only"]["metrics"]["rmse_dy_mm"]["mean_6d_3seq"]),
        "A_H_harm234_8rob_dy_mm": _row_entry(e_a["H_reducer_harm234"]["metrics"]["rmse_dy_mm"]["macro_8_robots"]),
        "A_M_local025_8rob_dy_mm": _row_entry(e_a["M_local_w025"]["metrics"]["rmse_dy_mm"]["macro_8_robots"]),
        "A_M_local025_6d_dy_mm": _row_entry(e_a["M_local_w025"]["metrics"]["rmse_dy_mm"]["mean_6d_3seq"]),
        "A_L_wide085_8rob_dy_mm": _row_entry(e_a["L_wide_w085"]["metrics"]["rmse_dy_mm"]["macro_8_robots"]),
        "B_Exp1_8rob_pos_mm": _row_entry(e_b1["macro_8_robots_pos_rmse_mm"]),
        "B_Exp1_6d_rot_deg": _row_entry(e_b1["mean_6d_3seq"]["rot_rmse_deg"]),
        "B_Exp1_6d_nll": _row_entry(e_b1["mean_6d_3seq"]["marg6d_nll"]),
        "B_Exp1_3d_7rob_nll": _row_entry(e_b1["macro_3d_7robots"]["marg3d_nll"]),
        "B_Exp2_dG_8rob_pos_mm": _row_entry(e_b2["delta_G_macro_8_robots_pos_mm"]),
        "B_Exp2_dE_nat_pool_mm": _row_entry(e_b2["delta_E_nat_pooled_pairs_pos_mm"]),
        "B_Exp2_dE_6d_pos_mm": _row_entry(e_b2["delta_E_6d_mean_3seq_pos_mm"]),
        "B_Exp2_ProtA_R2": _row_entry(e_b2["protocol_A_macro_8_obj_orth_r2"]),
        "C0_6DEnc_pos_mm": _row_entry(e_cs["C0_orig"]["full"]["metrics"]["pos_rmse_mm"], "values_macro12"),
        "C0_6D_pos_mm": _row_entry(e_cs["C0_orig"]["missing_obs_q"]["metrics"]["pos_rmse_mm"], "values_macro12"),
        "C0_3D_pos_mm": _row_entry(e_cs["C0_orig"]["missing_obs_q_rot"]["metrics"]["pos_rmse_mm"], "values_macro12"),
        "C0_3D_marg3d_nll": _row_entry(e_cs["C0_orig"]["missing_obs_q_rot"]["metrics"]["marg3d_nll"], "values_macro12"),
        "C1_harm34_6DEnc_pos_mm": _row_entry(e_cs["C1_harm34"]["full"]["metrics"]["pos_rmse_mm"], "values_macro12"),
        "C1_harm34_6DEnc_R_pos_mm": _row_entry(e_cs["C1_harm34"]["full"]["metrics"]["R_pos_rmse_mm"], "values_macro12"),
        "C1_harm34_6D_pos_mm": _row_entry(e_cs["C1_harm34"]["missing_obs_q"]["metrics"]["pos_rmse_mm"], "values_macro12"),
        "C1_harm34_3D_pos_mm": _row_entry(e_cs["C1_harm34"]["missing_obs_q_rot"]["metrics"]["pos_rmse_mm"], "values_macro12"),
        "C1_harm34_3D_G_pos_mm": _row_entry(e_cs["C1_harm34"]["missing_obs_q_rot"]["metrics"]["G_pos_rmse_mm"], "values_macro12"),
        "C1_harm34_3D_R_pos_mm": _row_entry(e_cs["C1_harm34"]["missing_obs_q_rot"]["metrics"]["R_pos_rmse_mm"], "values_macro12"),
        "C2_cross_6DEnc_pos_mm": _row_entry(e_cs["C2_cross_nonstat"]["full"]["metrics"]["pos_rmse_mm"], "values_macro12"),
        "C2_cross_6D_pos_mm": _row_entry(e_cs["C2_cross_nonstat"]["missing_obs_q"]["metrics"]["pos_rmse_mm"], "values_macro12"),
        "C2_cross_3D_pos_mm": _row_entry(e_cs["C2_cross_nonstat"]["missing_obs_q_rot"]["metrics"]["pos_rmse_mm"], "values_macro12"),
        "C2_cross_3D_R_pos_mm": _row_entry(e_cs["C2_cross_nonstat"]["missing_obs_q_rot"]["metrics"]["R_pos_rmse_mm"], "values_macro12"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="V10 全量 7 模型（Full + A1-A6）痛点靶向只读消融总矩阵验证")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--ood-per-model", type=int, default=20)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "results" / "summaries" / "v10_m160_het_7model_targeted_ablation_summary.json",
    )
    args = parser.parse_args()

    t_all = time.perf_counter()
    print(f"[START] 7 模型（Full + A1–A6）靶向只读消融矩阵 | device={args.device} | workers={args.workers} | B={args.n_boot}", flush=True)
    ckpt_audit = _verify_checkpoints(args.repo_root)
    print(f"[CKPT AUDIT OK] 全部 7 检查点核验通过，Full MD5={ckpt_audit['champion_canonical_md5']}", flush=True)

    exp_a = _run_experiment_a(args.repo_root, device=args.device, workers=args.workers, n_boot=args.n_boot)
    print(f"[EXP A DONE] {exp_a['elapsed_s']}s", flush=True)

    exp_b = _run_experiment_b(args.repo_root, device=args.device, workers=min(args.workers, 11), n_boot=args.n_boot)
    print(f"[EXP B DONE] {exp_b['elapsed_s']}s", flush=True)

    exp_c = _run_experiment_c(args.repo_root, device=args.device, workers=args.workers, n_per_model=args.ood_per_model, n_boot=args.n_boot)
    print(f"[EXP C DONE] {exp_c['elapsed_s']}s", flush=True)

    matrix = _build_pain_point_diagonal_matrix(exp_a, exp_b, exp_c)
    payload = {
        "schema_version": "v10_m160_het_7model_targeted_ablation_v1",
        "mode": "read_only_zero_retraining",
        "device": args.device,
        "workers": args.workers,
        "model_order": list(MODEL_ORDER),
        "full_names": FULL_NAME_BY_TAG,
        "total_elapsed_s": _r(time.perf_counter() - t_all, 2),
        "checkpoint_audit": ckpt_audit,
        "pain_point_diagonal_matrix": matrix,
        "experiment_A_multiband_probe_real": exp_a,
        "experiment_B_native_real_exp1_exp2": exp_b,
        "experiment_C_ood_stress_test": exp_c,
    }
    write_json_atomic(args.output, payload)
    sz_kb = args.output.stat().st_size / 1024.0
    print(f"[ALL DONE] 保存至 {args.output} ({sz_kb:.1f} KB), 总耗时 {payload['total_elapsed_s']:.1f}s", flush=True)
    if args.output.stat().st_size >= 5 * 1024 * 1024:
        print("[WARNING] JSON 超过 5 MB 上限，需要精简！", flush=True)


if __name__ == "__main__":
    main()
