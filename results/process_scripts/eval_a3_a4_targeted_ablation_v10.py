#!/usr/bin/env python3
"""V10 冠军模型 `A3`（Matérn-3/2 + 3×/4× 谐波）与 `A4`（FiLM DKL）靶向痛点只读消融验证脚本。

设计目标与只读红线约束：
1. 严格零重训、零权重修改、零数据集修改、零 `paper/` 修改；仅以只读方式加载服务器上已训练完成的
   3 个冻结检查点（全部 16 ep，种子 20261224）：
   - `Full`（正式冠军 `EC-NREML-Het, M=160`）：`C2_m160_het_s2/best_val.pt`（与 `results/champion/` 字节一致）；
   - `A3`（移除 Matérn-3/2 与 3×/4× 谐波）：`A3_m160_het_no_mr_h34/best_val.pt`；
   - `A4`（移除 FiLM DKL 分支）：`A4_m160_het_no_dkl/best_val.pt`。
2. 完整执行三项靶向验证实验：
   - **实验 A（核心靶心）**：8 台真机（11 序列，按 `N>=200` 排除 `Ext_UR10_TMAC`）四档正交物理探针
     （`H_reducer_harm234`、`H_harm34_only`、`M_local_w025`、`L_wide_w085`，`b=256`，目标位置 RMS `0.65 mm`），
     执行机器人分层配对逐样本 Bootstrap 检验（`B=10,000`，双侧 99%/95%/90% + 95% CI + Holm 校正）；
   - **实验 B（真实车间实战）**：8 台真机（11 序列）原生 Exp 1（`b=512/b_max`）与 Exp 2
     （`delta_G`、`delta_E_nat` 1,960 对、`delta_E_6d` 4,900 点、`delta_R`、`Protocol A` 天然 R）只读对比，
     并对 `Full` 执行与既有 `champion_ec_v4_het_real.json` 的逐序列 `< 1e-5` 硬对齐断言；
   - **实验 C（跨拓扑受控压力测试）**：从 `Test-OOD` 全部 12 款未见拓扑中每机型固定种子等权抽取 20 台
     （共 240 台安装实例），在 `b=512`、`missing_obs_q`（6D）与 `missing_obs_q_rot`（3D）双视图下注入
     `C1_harm34`（纯 3×/4× 圆周谐波）与 `C2_cross_nonstat`（跨轴耦合 + 局部非平稳幅值调制场），
     目标新增 TCP 位置 RMS `0.35 mm`，执行 12 机型精确双侧 Wilcoxon 与 240 实例配对检验。
3. 仅导入当前 V10 `code/src/` 模块，零旧版依赖；输出 JSON 严格控制在 `< 5 MB`。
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
from src.core.types import write_json_atomic  # noqa: E402
from src.dataset.loader import (  # noqa: E402
    MISSING_OBS_Q_ROT_VIEW_V10,
    MISSING_OBS_Q_VIEW_V10,
    ReadOnlyTestDatasetV10,
    build_request_v10,
    to_legacy_episode_view_v10,
)
from src.eval.eval_real_v10 import (  # noqa: E402
    Real3DAdapterV10,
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
from src.models.registry import make_v10_predictor_from_ckpt  # noqa: E402

# 三个参测冻结检查点（全部 16 ep，同随机种子 20261224）
CKPT_SPECS: dict[str, str] = {
    "Full": "results/validation_and_ablation/v10_rigorous_multiseed_5f2bc066/C2_m160_het_s2/best_val.pt",
    "A3": "results/validation_and_ablation/v10_m160_het_ablation/A3_m160_het_no_mr_h34/best_val.pt",
    "A4": "results/validation_and_ablation/v10_m160_het_ablation/A4_m160_het_no_dkl/best_val.pt",
}
CHAMPION_CANONICAL_CKPT = "results/champion/ec_nreml_v4_het_m160_best_val.pt"
CHAMPION_REF_REAL_JSON = "results/sota_benchmarks/eval/champion_ec_v4_het_real.json"
MODEL_ORDER: tuple[str, ...] = ("Full", "A3", "A4")
ABLATION_TAGS: tuple[str, ...] = ("A3", "A4")

# 实验 A 四档正交物理探针频带
PROBE_BANDS: tuple[str, ...] = (
    "H_reducer_harm234",
    "H_harm34_only",
    "M_local_w025",
    "L_wide_w085",
)
# 主口径排除 80 点极小样本序列，与论文 8 台真机 / 11 序列完全对齐
EXCLUDED_SEQ = "Ext_UR10_TMAC"
SEQS_6D: tuple[str, ...] = (
    "Ext_IPA_UR10_6D_Series_C",
    "Ext_IPA_UR10_6D_Series_B",
    "Ext_IPA_UR10_6D_Series_D",
)
SEQS_DE_NAT: tuple[str, ...] = ("KR300_SW1", "KR300_SW2", "Ext_KUKA_Romano_3Load")

# 实验 C 压力场景与评测视图
EXP_C_SCENARIOS: tuple[str, ...] = ("C1_harm34", "C2_cross_nonstat")
EXP_C_VIEWS: tuple[str, ...] = (MISSING_OBS_Q_VIEW_V10, MISSING_OBS_Q_ROT_VIEW_V10)
EXP_C_METRICS_6D: tuple[str, ...] = (
    "pos_rmse_mm",
    "rot_rmse_deg",
    "G_pos_rmse_mm",
    "G_rot_rmse_deg",
    "E_pos_rmse_mm",
    "E_rot_rmse_deg",
    "R_pos_rmse_mm",
    "R_rot_rmse_deg",
    "cov95_pose6d",
    "marg6d_nll",
)
EXP_C_METRICS_3D: tuple[str, ...] = (
    *EXP_C_METRICS_6D,
    "cov95_pos3d",
    "marg3d_nll",
)


def _r(val: float | None, nd: int = 6) -> float | None:
    """将浮点数安全四舍五入，过滤 NaN/Inf。"""
    if val is None:
        return None
    v = float(val)
    if not math.isfinite(v):
        return None
    return round(v, nd)


def _sha256_file(path: Path) -> str:
    """计算文件 SHA-256 哈希摘要。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stars_dual(p_val: float, direction: str) -> str:
    """生成双置信度角标：`***`/`**`/`*` 为 95% 显著，`†` 为 90% 显著，若基线反超则加 `↓`。"""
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


def _single_point_gaussian_vectors(
    err: np.ndarray,
    cov: np.ndarray,
    chi2_95: float,
    jitter: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """返回逐查询点 95% 马氏椭球覆盖标志（uint8）与边缘高斯 NLL（nat/dim）。"""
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
    """生成形状为 `(n_boot, n_pts)` 的多项分布配对重采样权重矩阵。"""
    probs = np.full(n_pts, 1.0 / n_pts, dtype=np.float64)
    return rng.multinomial(n_pts, probs, size=n_boot).astype(np.float64) / float(n_pts)


def _group_seqs_by_robot(seqs: list[str]) -> dict[str, list[str]]:
    """按独立物理机械臂聚合序列名。"""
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
    """计算配对 Bootstrap 的观测增益、95%/90% 置信区间与双侧检验 p 值。"""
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
    n_le = int(np.sum(bg <= 0.0))
    n_ge = int(np.sum(bg >= 0.0))
    p_boot = float(min(1.0, (2.0 * min(n_le, n_ge) + 1.0) / (b_n + 1.0)))
    ci95 = [float(x) for x in np.quantile(bg, [0.025, 0.975])]
    ci90 = [float(x) for x in np.quantile(bg, [0.05, 0.95])]
    direction = "full_better" if obs_g > 0.0 else ("ablation_better" if obs_g < 0.0 else "tie")
    return {
        "full": _r(obs_ref, 6),
        "ablation": _r(obs_base, 6),
        "gain": _r(obs_g, 6),
        "rel_gain_pct": _r(rel, 3),
        "ci95": [_r(ci95[0], 6), _r(ci95[1], 6)],
        "ci90": [_r(ci90[0], 6), _r(ci90[1], 6)],
        "p_boot": _r(p_boot, 6),
        "stars_raw": _stars_dual(p_boot, direction),
        "direction": direction,
        "_p_raw": p_boot,
    }


def _finalize_holm_pair(pair_map: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """对 `A3`/`A4` 两条消融比较执行 Holm–Bonferroni 多重比较校正。"""
    keys = list(pair_map.keys())
    raw_ps = [float(pair_map[k]["_p_raw"]) for k in keys]
    adj_ps = holm_bonferroni_adjust(raw_ps) if len(keys) > 1 else raw_ps
    for k, ap in zip(keys, adj_ps):
        item = pair_map[k]
        item["p_boot_holm"] = _r(ap, 6)
        item["sig99_holm"] = bool(ap < 0.01)
        item["sig95_holm"] = bool(ap < 0.05)
        item["sig90_holm"] = bool(ap < 0.10)
        item["stars_holm"] = _stars_dual(float(ap), item["direction"])
        item.pop("_p_raw", None)
    return pair_map


def _build_fold_weights(
    fold_ids_by_seq: dict[str, np.ndarray],
    seqs: list[str],
    n_boot: int,
    seed: int,
) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray]]:
    """按 `(sequence, fold)` 层生成跨模型完全共享的多项分布 Bootstrap 权重。"""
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
    """计算单个序列在全部参测模型上的观测值与配对 Bootstrap 分布（按 5 折等权聚合，与主表对齐）。"""
    uniq_f = sorted(np.unique(fids).tolist())
    obs: dict[str, float] = {}
    boot: dict[str, np.ndarray] = {}
    for tag in MODEL_ORDER:
        arr = values_by_model[tag]
        arr_stat = (arr ** 2) if is_rmse else arr
        fold_obs = []
        fold_boot = []
        for fi in uniq_f:
            idx, w = fold_weights[(sn, int(fi))]
            sub = arr_stat[idx]
            f_o = float(np.mean(sub))
            f_b = w @ sub
            if is_rmse:
                f_o = math.sqrt(max(f_o, 0.0))
                f_b = np.sqrt(np.maximum(f_b, 0.0))
            fold_obs.append(f_o)
            fold_boot.append(f_b)
        obs[tag] = float(np.mean(fold_obs))
        boot[tag] = np.mean(np.stack(fold_boot, axis=0), axis=0)
    return obs, boot


def _macro_boot_from_seq(
    seq_obs: dict[str, dict[str, float]],
    seq_boot: dict[str, dict[str, np.ndarray]],
    seqs: list[str],
    *,
    by_robot: bool = True,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """由各序列观测值与 Bootstrap 矩阵聚合 8 机宏平均或序列均值。"""
    if by_robot:
        rob_groups = _group_seqs_by_robot(seqs)
        obs_m = {
            tag: float(np.mean([np.mean([seq_obs[sn][tag] for sn in sns]) for sns in rob_groups.values()]))
            for tag in MODEL_ORDER
        }
        boot_m = {
            tag: np.mean(
                np.stack([np.mean(np.stack([seq_boot[sn][tag] for sn in sns], axis=0), axis=0) for sns in rob_groups.values()], axis=0),
                axis=0,
            )
            for tag in MODEL_ORDER
        }
    else:
        obs_m = {tag: float(np.mean([seq_obs[sn][tag] for sn in seqs])) for tag in MODEL_ORDER}
        boot_m = {tag: np.mean(np.stack([seq_boot[sn][tag] for sn in seqs], axis=0), axis=0) for tag in MODEL_ORDER}
    return obs_m, boot_m


def _compare_pair_dict(
    obs_m: dict[str, float],
    boot_m: dict[str, np.ndarray],
    *,
    lower_is_better: bool = True,
    target_val: float | None = None,
) -> dict[str, dict[str, Any]]:
    """对 `Full vs A3` 与 `Full vs A4` 生成完整配对 Bootstrap 与 Holm 校正结果。"""
    raw = {
        ab: _summarize_boot_pair(
            obs_m["Full"], obs_m[ab], boot_m["Full"], boot_m[ab],
            lower_is_better=lower_is_better, target_val=target_val,
        )
        for ab in ABLATION_TAGS
    }
    return _finalize_holm_pair(raw)


def _verify_checkpoints(repo_root: Path) -> dict[str, Any]:
    """核验三个冻结检查点的存在性、SHA-256 与关键结构开关。"""
    canon_path = repo_root / CHAMPION_CANONICAL_CKPT
    canon_sha = _sha256_file(canon_path)
    audit: dict[str, Any] = {
        "champion_canonical_path": CHAMPION_CANONICAL_CKPT,
        "champion_canonical_sha256": canon_sha,
        "note_renamed_dir": "原任务书提及 results/selected_champion/，V10 四区整理后权威路径为 results/champion/，SHA-256 与 C2_m160_het_s2 完全一致。",
        "checkpoints": {},
    }
    for tag, rel in CKPT_SPECS.items():
        fp = repo_root / rel
        if not fp.exists():
            raise FileNotFoundError(f"缺少检查点 {tag}: {fp}")
        sha = _sha256_file(fp)
        ck = torch.load(fp, map_location="cpu", weights_only=False)
        kw = dict(ck.get("model_kwargs") or {})
        if tag == "Full":
            if sha != canon_sha:
                raise AssertionError(f"Full 检查点 SHA-256 与权威冠军不一致: {sha} vs {canon_sha}")
            assert kw.get("use_multi_roughness_h34", True) is True
            assert kw.get("use_dkl_branch", True) is True
        elif tag == "A3":
            assert kw.get("use_multi_roughness_h34", True) is False
            assert kw.get("use_dkl_branch", True) is True
        elif tag == "A4":
            assert kw.get("use_multi_roughness_h34", True) is True
            assert kw.get("use_dkl_branch", True) is False
        audit["checkpoints"][tag] = {
            "path": rel,
            "sha256": sha,
            "matches_canonical_champion": (sha == canon_sha) if tag == "Full" else False,
            "model_kwargs": kw,
            "seed": ck.get("seed"),
            "n_epochs": ck.get("epochs") or ck.get("epoch"),
        }
    return audit


# ==============================================================================
# 实验 A：8 台真机（11 序列）四档正交物理探针只读对照（b = 256）
# ==============================================================================
def _construct_band_probe(
    ds: RealRobotDatasetV10,
    band: str,
    *,
    target_pos_rms_mm: float = 0.65,
    seed: int = 3003,
) -> np.ndarray:
    """在唯一 6D 关节构型空间构造四档非刚体探针，并向 60 维 G+E 流形执行两步 SVD 正交提纯。"""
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
        # 低频宽核 Wendland C^2（阴性对照）
        n_centers = min(48, max(12, m // 2))
        centers_u = u_norm[rng.choice(m, size=n_centers, replace=False)]
        dists = np.linalg.norm(u_norm[:, None, :] - centers_u[None, :, :], axis=-1) / 0.85
        r_clamped = np.minimum(dists, 1.0)
        phi = ((1.0 - r_clamped) ** 4) * (4.0 * r_clamped + 1.0)
        dq_probe = phi @ rng.normal(0.0, 1.0, size=(n_centers, 6))
    elif band == "M_local_w025":
        # 短程局部粗糙畸变 Wendland C^2（靶向 A3 的 Matérn-3/2 与 A4 的局部非平稳性）
        n_centers = min(64, max(16, m // 2))
        centers_u = u_norm[rng.choice(m, size=n_centers, replace=False)]
        dists = np.linalg.norm(u_norm[:, None, :] - centers_u[None, :, :], axis=-1) / 0.25
        r_clamped = np.minimum(dists, 1.0)
        phi = ((1.0 - r_clamped) ** 4) * (4.0 * r_clamped + 1.0)
        dq_probe = phi @ rng.normal(0.0, 1.0, size=(n_centers, 6))
    elif band == "H_reducer_harm234":
        # 2× / 3× / 4× 减速器周期谐波（幅值权重 1.0 / 0.7 / 0.45，与论文第 5.1–5.2 节同口径）
        dq_probe = np.zeros((m, 6), dtype=np.float64)
        for h, amp in ((2, 1.0), (3, 0.7), (4, 0.45)):
            a_h = rng.normal(0.0, amp, size=(1, 6))
            b_h = rng.normal(0.0, amp, size=(1, 6))
            dq_probe += a_h * np.cos(h * u_q) + b_h * np.sin(h * u_q)
    elif band == "H_harm34_only":
        # 纯 3× / 4× 高阶啮合谐波（直接精准靶向 A3 独有的 3×/4× 基函数）
        dq_probe = np.zeros((m, 6), dtype=np.float64)
        for h, amp in ((3, 0.7), (4, 0.7)):
            a_h = rng.normal(0.0, amp, size=(1, 6))
            b_h = rng.normal(0.0, amp, size=(1, 6))
            dq_probe += a_h * np.cos(h * u_q) + b_h * np.sin(h * u_q)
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
    xi_orth *= (target_pos_rms_mm / cur_rms)
    return xi_orth


def _worker_exp_a_one_model_band(task: tuple[str, str, str, str, str]) -> tuple[str, str, dict[str, Any]]:
    """子进程入口：运行单个 `(model, band)` 在 8 台真机（11 序列）上的受控正交探针评估。"""
    tag, ckpt_abs, band, real_root_str, device = task
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    predictor = make_v10_predictor_from_ckpt(ckpt_abs, device=device)
    adapter_3d = Real3DAdapterV10(predictor)
    datasets = [ds for ds in load_all_real_robots_v10(Path(real_root_str)) if ds.name != EXCLUDED_SEQ]

    per_seq: dict[str, dict[str, np.ndarray]] = {}
    for ds in datasets:
        sn = ds.name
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
        dy_err = np.empty(n_seq, dtype=np.float64)
        dr_err = np.empty(n_seq, dtype=np.float64)
        dg_leak = np.empty(n_seq, dtype=np.float64)
        gt_norm = np.linalg.norm(dR_true, axis=-1)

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
                p0 = PredictionV10.from_legacy(predictor(req0))
                p1 = PredictionV10.from_legacy(predictor(req1))
                dy_hat = project_chart_to_pos_mm_v10(p1.y_hat - p0.y_hat, pn)
                dr_hat = project_chart_to_pos_mm_v10(p1.r_hat_cond - p0.r_hat_cond, pn)
                dg_hat = project_chart_to_pos_mm_v10(p1.g_hat - p0.g_hat, pn)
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
                p0 = adapter_3d(req0)
                p1 = adapter_3d(req1)
                dy_hat = p1.y_pos_mm - p0.y_pos_mm
                dr_hat = p1.r_pos_mm - p0.r_pos_mm
                dg_hat = p1.g_pos_mm - p0.g_pos_mm

            dy_err[qry_idx] = np.linalg.norm(dy_hat - dR_true[qry_idx], axis=-1)
            dr_err[qry_idx] = np.linalg.norm(dr_hat - dR_true[qry_idx], axis=-1)
            dg_leak[qry_idx] = np.linalg.norm(dg_hat, axis=-1)

        assert np.all(fold_id_arr >= 0)
        per_seq[sn] = {
            "fold_id": fold_id_arr,
            "gt_norm": gt_norm,
            "dy_err": dy_err,
            "dr_err": dr_err,
            "dg_leak": dg_leak,
        }

    dt = time.perf_counter() - t0
    m8_dy = float(
        np.mean([
            np.mean([math.sqrt(float(np.mean(per_seq[sn]["dy_err"] ** 2))) for sn in sns])
            for sns in _group_seqs_by_robot(list(per_seq.keys())).values()
        ])
    )
    print(f"[ExpA] {tag:4s} | {band:17s} | {dt:5.1f}s | 8-rob Δy={m8_dy:.4f} mm", flush=True)
    return tag, band, {"elapsed_s": dt, "per_seq": per_seq}


def _run_experiment_a(
    repo_root: Path,
    *,
    device: str,
    workers: int,
    n_boot: int,
) -> dict[str, Any]:
    """执行实验 A 并完成机器人分层配对逐样本 Bootstrap 检验。"""
    t0 = time.perf_counter()
    real_root = str(repo_root / "datasets" / "real")
    tasks = [
        (tag, str(repo_root / CKPT_SPECS[tag]), band, real_root, device)
        for tag in MODEL_ORDER
        for band in PROBE_BANDS
    ]
    ctx = mp.get_context("spawn")
    raw: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    max_w = min(workers, len(tasks))
    with ProcessPoolExecutor(max_workers=max_w, mp_context=ctx) as pool:
        for tag, band, res in pool.map(_worker_exp_a_one_model_band, tasks):
            raw[band][tag] = res

    seqs = sorted(raw[PROBE_BANDS[0]]["Full"]["per_seq"].keys())
    assert len(seqs) == 11 and EXCLUDED_SEQ not in seqs, f"实验 A 序列数量异常: {len(seqs)}"
    seqs_3d = [s for s in seqs if s not in SEQS_6D]
    fold_ids_by_seq = {sn: raw[PROBE_BANDS[0]]["Full"]["per_seq"][sn]["fold_id"] for sn in seqs}
    fold_weights = _build_fold_weights(fold_ids_by_seq, seqs, n_boot=n_boot, seed=20261201)

    bands_out: dict[str, Any] = {}
    for band in PROBE_BANDS:
        metrics_out: dict[str, Any] = {}
        for metric_key, arr_key in (
            ("rmse_dy_mm", "dy_err"),
            ("rmse_dR_mm", "dr_err"),
            ("dG_leak_rms_mm", "dg_leak"),
        ):
            seq_obs: dict[str, dict[str, float]] = {}
            seq_boot: dict[str, dict[str, np.ndarray]] = {}
            seq_summary: dict[str, Any] = {}
            for sn in seqs:
                vals = {tag: raw[band][tag]["per_seq"][sn][arr_key] for tag in MODEL_ORDER}
                obs_s, boot_s = _seq_boot_metric(vals, sn, fold_weights, fold_ids_by_seq[sn], is_rmse=True)
                seq_obs[sn] = obs_s
                seq_boot[sn] = boot_s
                # 逐序列对比结果
                seq_summary[sn] = {
                    "physical_robot": SEQUENCE_TO_PHYSICAL_ROBOT_V10[sn],
                    "mode": "6D" if sn in SEQS_6D else "3D",
                    "values": {t: _r(obs_s[t], 6) for t in MODEL_ORDER},
                    "comparisons": _compare_pair_dict(obs_s, boot_s, lower_is_better=True),
                }

            obs_m8, boot_m8 = _macro_boot_from_seq(seq_obs, seq_boot, seqs, by_robot=True)
            obs_m11, boot_m11 = _macro_boot_from_seq(seq_obs, seq_boot, seqs, by_robot=False)
            obs_6d, boot_6d = _macro_boot_from_seq(seq_obs, seq_boot, list(SEQS_6D), by_robot=False)
            obs_3d, boot_3d = _macro_boot_from_seq(seq_obs, seq_boot, seqs_3d, by_robot=True)

            metrics_out[metric_key] = {
                "macro_8_robots": {
                    "values": {t: _r(obs_m8[t], 6) for t in MODEL_ORDER},
                    "comparisons": _compare_pair_dict(obs_m8, boot_m8, lower_is_better=True),
                },
                "mean_11_seq": {
                    "values": {t: _r(obs_m11[t], 6) for t in MODEL_ORDER},
                    "comparisons": _compare_pair_dict(obs_m11, boot_m11, lower_is_better=True),
                },
                "mean_6d_3seq": {
                    "values": {t: _r(obs_6d[t], 6) for t in MODEL_ORDER},
                    "comparisons": _compare_pair_dict(obs_6d, boot_6d, lower_is_better=True),
                },
                "macro_3d_7robots": {
                    "values": {t: _r(obs_3d[t], 6) for t in MODEL_ORDER},
                    "comparisons": _compare_pair_dict(obs_3d, boot_3d, lower_is_better=True),
                },
                "per_sequence": seq_summary,
            }

        bands_out[band] = {
            "gt_rms_mm_by_seq": {
                sn: _r(float(np.sqrt(np.mean(raw[band]["Full"]["per_seq"][sn]["gt_norm"] ** 2))), 6)
                for sn in seqs
            },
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
# 实验 B：8 台真机（11 序列）原生 Exp 1 与 Exp 2 只读对照（b = 512 / b_max）
# ==============================================================================
def _worker_exp_b_one_model(task: tuple[str, str, str, str]) -> tuple[str, dict[str, Any]]:
    """子进程入口：运行单个模型在 8 台真机（11 序列）上的原生 Exp 1 (b=512) 与 Exp 2 全量只读评测。"""
    tag, ckpt_abs, real_root_str, device = task
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    predictor = make_v10_predictor_from_ckpt(ckpt_abs, device=device)
    adapter_3d = Real3DAdapterV10(predictor)
    datasets = [ds for ds in load_all_real_robots_v10(Path(real_root_str)) if ds.name != EXCLUDED_SEQ]

    exp1_arrays: dict[str, dict[str, np.ndarray]] = {}
    exp1_rec: dict[str, dict[str, float]] = {}

    exp2_dG_arrays: dict[str, dict[str, np.ndarray]] = {}
    exp2_dE_nat_arrays: dict[str, dict[str, np.ndarray]] = {}
    exp2_dE_6d_arrays: dict[str, dict[str, np.ndarray]] = {}
    exp2_dR_arrays: dict[str, dict[str, np.ndarray]] = {}
    exp2_natR_arrays: dict[str, dict[str, np.ndarray]] = {}
    exp2_rec: dict[str, dict[str, Any]] = {
        "delta_G": {},
        "delta_E_nat": {},
        "delta_E_6d": {},
        "delta_R": {},
        "natural_R": {},
        "multiload_r_leak": {},
        "repeatable_structure": {},
    }

    for ds in datasets:
        sn = ds.name
        n_seq = len(ds.q_rad)
        is_6d = ds.obs_rot_mats is not None
        folds = group_kfold_v10(ds.groups, k=5, seed=42)
        strata = ds.payload_kg if ds.payload_kg is not None else None
        pay_kg_all, pay_com_all = _resolve_mandatory_payload_v10(ds)
        pre, post, axes, flange, weights, centers, rating = _extract_robot_chain_arrays(ds)

        fold_id_arr = np.full(n_seq, -1, dtype=np.int32)
        for fi, (_, qry_idx) in enumerate(folds):
            fold_id_arr[qry_idx] = fi
        assert np.all(fold_id_arr >= 0)

        # ---- Exp 1: b = 512 / b_max ----
        pos_err = np.empty(n_seq, dtype=np.float64)
        rot_err = np.empty(n_seq, dtype=np.float64) if is_6d else None
        in_cov = np.empty(n_seq, dtype=np.uint8)
        nll_arr = np.empty(n_seq, dtype=np.float64)
        fold_metrics = []
        for fi, (sup_all, qry_idx) in enumerate(folds):
            sup_idx = subsample_iid_v10(sup_all, 512, seed=42 + 101 * fi + 512, strata=strata)
            if is_6d:
                req, y_qry_6d = build_real_request_6d(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                )
                pred = PredictionV10.from_legacy(predictor(req))
                t_pred = chart_exp(pred.y_hat) @ ds.nominal_tcp_m[qry_idx]
                e_pos_norm = np.linalg.norm(1000.0 * (ds.obs_pos_m[qry_idx] - t_pred[:, :3, 3]), axis=-1)
                dR = np.einsum("nji,njk->nik", t_pred[:, :3, :3], ds.obs_rot_mats[qry_idx])
                e_rot = np.degrees(Rotation.from_matrix(dR).magnitude())
                c_v, n_v = _single_point_gaussian_vectors(y_qry_6d - pred.y_hat, pred.cov6_cond, CHI2_6D_95)
                pos_err[qry_idx] = e_pos_norm
                assert rot_err is not None
                rot_err[qry_idx] = e_rot
                in_cov[qry_idx] = c_v
                nll_arr[qry_idx] = n_v
                fold_metrics.append({
                    "pos_rmse_mm": float(np.sqrt(np.mean(e_pos_norm ** 2))),
                    "rot_rmse_deg": float(np.sqrt(np.mean(e_rot ** 2))),
                    "cov95_pose6d": float(np.mean(c_v)),
                    "marg6d_nll": float(np.mean(n_v)),
                })
            else:
                req, y_qry_mm = build_real_request(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                )
                pred3 = adapter_3d(req)
                e_pos_vec = y_qry_mm - pred3.y_pos_mm
                e_pos_norm = np.linalg.norm(e_pos_vec, axis=-1)
                c_v, n_v = _single_point_gaussian_vectors(e_pos_vec, pred3.pos_cov_mm2, CHI2_3D_95)
                pos_err[qry_idx] = e_pos_norm
                in_cov[qry_idx] = c_v
                nll_arr[qry_idx] = n_v
                fold_metrics.append({
                    "pos_rmse_mm": float(np.sqrt(np.mean(e_pos_norm ** 2))),
                    "cov95_pos3d": float(np.mean(c_v)),
                    "marg3d_nll": float(np.mean(n_v)),
                })

        exp1_arrays[sn] = {
            "fold_id": fold_id_arr,
            "pos_err_mm": pos_err,
            "in_cov95": in_cov.astype(np.float64),
            "nll": nll_arr,
        }
        if is_6d and rot_err is not None:
            exp1_arrays[sn]["rot_err_deg"] = rot_err
        exp1_rec[sn] = {k: float(np.mean([fm[k] for fm in fold_metrics])) for k in fold_metrics[0].keys()}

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

        dG_pos = np.empty(n_seq, dtype=np.float64)
        dG_rot = np.empty(n_seq, dtype=np.float64) if is_6d else None
        for fi, (sup_all, qry_idx) in enumerate(folds):
            sup_idx = subsample_iid_v10(sup_all, 256, seed=42 + 101 * fi + 256, strata=strata)
            if is_6d:
                req0, y0_6d = build_real_request_6d(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                )
                req1, y1_6d = build_real_request_6d(
                    ds_shifted, sup_idx, qry_idx, include_chain=True, include_load=True,
                    payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                )
                p0 = PredictionV10.from_legacy(predictor(req0))
                p1 = PredictionV10.from_legacy(predictor(req1))
                g0_pos = project_chart_to_pos_mm_v10(p0.g_hat, ds.nominal_tcp_m[qry_idx, :3, 3])
                g1_pos = project_chart_to_pos_mm_v10(p1.g_hat, nom_shifted[qry_idx, :3, 3])
                dp_true = 1000.0 * (ds.nominal_tcp_m[qry_idx, :3, 3] - nom_shifted[qry_idx, :3, 3])
                dG_pos[qry_idx] = np.linalg.norm((g1_pos - g0_pos) - dp_true, axis=-1)
                assert dG_rot is not None
                dG_rot[qry_idx] = np.linalg.norm(
                    np.degrees((p1.g_hat[:, 3:] - p0.g_hat[:, 3:]) - (y1_6d[:, 3:] - y0_6d[:, 3:])), axis=-1
                )
            else:
                req0, _ = build_real_request(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                )
                req1, _ = build_real_request(
                    ds_shifted, sup_idx, qry_idx, include_chain=True, include_load=True,
                    payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                )
                p0, p1 = adapter_3d(req0), adapter_3d(req1)
                dp_true = 1000.0 * (ds.nominal_tcp_m[qry_idx, :3, 3] - nom_shifted[qry_idx, :3, 3])
                dG_pos[qry_idx] = np.linalg.norm((p1.g_pos_mm - p0.g_pos_mm) - dp_true, axis=-1)

        exp2_dG_arrays[sn] = {"fold_id": fold_id_arr, "pos_err_mm": dG_pos}
        if is_6d and dG_rot is not None:
            exp2_dG_arrays[sn]["rot_err_deg"] = dG_rot
        exp2_rec["delta_G"][sn] = {
            "delta_G_pos_rmse_mm": float(np.sqrt(np.mean(dG_pos ** 2))),
            "delta_G_rot_rmse_deg": float(np.sqrt(np.mean(dG_rot ** 2))) if (is_6d and dG_rot is not None) else None,
        }

        # ---- Exp 2.2: delta_E_nat (1,960 对天然同构型多负载, b=256) ----
        if ds.payload_kg is not None and len(np.unique(np.round(ds.payload_kg, 2))) >= 2:
            loads_sorted = sorted(np.unique(np.round(ds.payload_kg, 2)).tolist())
            pair_blocks: list[np.ndarray] = []
            if sn == "Ext_KUKA_Romano_3Load" and n_seq == 1152:
                base_idx = np.arange(384, dtype=int)
                pair_blocks.append(np.column_stack((base_idx, base_idx + 384)))
                pair_blocks.append(np.column_stack((base_idx, base_idx + 768)))
            else:
                m_lo, m_hi = loads_sorted[0], loads_sorted[-1]
                idx_lo = np.where(np.isclose(np.round(ds.payload_kg, 2), m_lo))[0]
                idx_hi = np.where(np.isclose(np.round(ds.payload_kg, 2), m_hi))[0]
                tree = cKDTree(ds.q_rad[idx_hi])
                dists, nn = tree.query(ds.q_rad[idx_lo], k=1)
                matched = dists < 1e-3
                if np.any(matched):
                    pair_blocks.append(np.column_stack((idx_lo[matched], idx_hi[nn[matched]])))
            pairs = np.vstack(pair_blocks)

            de_errs, de_fids, de_pidx, dr_leak_list = [], [], [], []
            for fi, (sup_all, qry_idx) in enumerate(folds):
                qry_set = set(qry_idx.tolist())
                fp_list = [(pi, p) for pi, p in enumerate(pairs) if int(p[0]) in qry_set and int(p[1]) in qry_set]
                if not fp_list:
                    continue
                pidx_arr = np.array([x[0] for x in fp_list], dtype=np.int32)
                fold_pairs = np.array([x[1] for x in fp_list], dtype=int)
                sup_idx = subsample_iid_v10(sup_all, 256, seed=42 + 101 * fi + 256, strata=ds.payload_kg)
                qry_both = np.concatenate((fold_pairs[:, 0], fold_pairs[:, 1]))
                req, _ = build_real_request(ds, sup_idx, qry_both, include_chain=True, include_load=True)
                pred3 = adapter_3d(req)
                mp_n = len(fold_pairs)
                de_hat = pred3.e_pos_mm[mp_n:] - pred3.e_pos_mm[:mp_n]
                de_true = 1000.0 * (ds.obs_pos_m[fold_pairs[:, 1]] - ds.obs_pos_m[fold_pairs[:, 0]])
                de_errs.append(np.linalg.norm(de_hat - de_true, axis=-1))
                de_fids.append(np.full(mp_n, fi, dtype=np.int32))
                de_pidx.append(pidx_arr)
                dr_leak_list.append(pred3.r_pos_mm[mp_n:] - pred3.r_pos_mm[:mp_n])

            order = np.argsort(np.concatenate(de_pidx))
            de_err_cat = np.concatenate(de_errs)[order]
            de_fid_cat = np.concatenate(de_fids)[order]
            exp2_dE_nat_arrays[sn] = {"fold_id": de_fid_cat, "pos_err_mm": de_err_cat}
            exp2_rec["delta_E_nat"][sn] = {
                "n_pairs": int(len(de_err_cat)),
                "delta_E_pos_rmse_mm": float(np.sqrt(np.mean(de_err_cat ** 2))),
            }
            dr_leak_cat = np.vstack(dr_leak_list)
            exp2_rec["multiload_r_leak"][sn] = {
                "n_pairs": int(len(dr_leak_cat)),
                "r_load_leak_rms_mm": float(np.sqrt(np.mean(np.sum(dr_leak_cat ** 2, axis=-1)))),
                "r_load_leak_max_mm": float(np.max(np.linalg.norm(dr_leak_cat, axis=-1))),
            }

        # ---- Exp 2.3: delta_E_6d (b=256, seed=2002) ----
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
            lm_rad = np.array([3.5e-5, 3.5e-5, 3.5e-5, 4.5e-5, 4.5e-5, 4.5e-5], dtype=np.float64)
            tau0 = np.array([1.5, 2.5, 1.5, 0.4, 0.4, 0.3], dtype=np.float64)
            espec = ElasticSpecV10(
                stiffness_nm_rad=k_base,
                offaxis_compliance_rad_nm=off_comp,
                ortho_axes_local=ortho_axes,
                lost_motion_rad=lm_rad,
                preload_torque_nm=tau0,
                rated_torque_bound_nm=np.maximum(tau0 / 0.03, 1.0),
                payload_masses_kg=masses_8,
                payload_com_m=coms_8,
            )
            t_def_8, _, _, _ = deform_v10(ds.q_rad, chain_dict, pre, weights, centers, espec, base=None)
            t_def = t_def_8[:, :3]
            dT_by_load = np.einsum("nlij,njk->nlik", t_def, np.linalg.inv(t_def[:, 0]))
            dT_assigned = dT_by_load[np.arange(n_seq), load_idx_all]
            obs_pos_inj = ds.obs_pos_m + (
                dT_assigned[:, :3, 3] + np.einsum("nij,nj->ni", dT_assigned[:, :3, :3] - np.eye(3)[None], ds.obs_pos_m)
            )
            obs_rot_inj = np.einsum("nij,njk->nik", dT_assigned[:, :3, :3], ds.obs_rot_mats)
            dT_80_0 = dT_by_load[:, 2]
            dE_true_pos_mm = 1000.0 * (
                dT_80_0[:, :3, 3] + np.einsum("nij,nj->ni", dT_80_0[:, :3, :3] - np.eye(3)[None], ds.nominal_tcp_m[:, :3, 3])
            )
            dE_true_rot_rad = Rotation.from_matrix(dT_80_0[:, :3, :3]).as_rotvec()

            dE6_pos = np.empty(n_seq, dtype=np.float64)
            dE6_rot = np.empty(n_seq, dtype=np.float64)
            for fi, (sup_all, qry_idx) in enumerate(folds):
                sup_idx = subsample_iid_v10(sup_all, 256, seed=42 + 101 * fi + 256, strata=payload_kg)
                m_q0, c_q0 = payload_kg.copy(), payload_com.copy()
                m_q0[qry_idx], c_q0[qry_idx] = load_levels[0], com_levels[0]
                m_q8, c_q8 = payload_kg.copy(), payload_com.copy()
                m_q8[qry_idx], c_q8[qry_idx] = load_levels[2], com_levels[2]
                req0, _ = build_real_request_6d(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    obs_pos_override_m=obs_pos_inj, obs_rot_override_mats=obs_rot_inj,
                    payload_override_kg=m_q0, payload_com_override_m=c_q0,
                )
                req8, _ = build_real_request_6d(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    obs_pos_override_m=obs_pos_inj, obs_rot_override_mats=obs_rot_inj,
                    payload_override_kg=m_q8, payload_com_override_m=c_q8,
                )
                p0 = PredictionV10.from_legacy(predictor(req0))
                p8 = PredictionV10.from_legacy(predictor(req8))
                e0_pos = project_chart_to_pos_mm_v10(p0.e_hat, ds.nominal_tcp_m[qry_idx, :3, 3])
                e8_pos = project_chart_to_pos_mm_v10(p8.e_hat, ds.nominal_tcp_m[qry_idx, :3, 3])
                dE6_pos[qry_idx] = np.linalg.norm((e8_pos - e0_pos) - dE_true_pos_mm[qry_idx], axis=-1)
                dE6_rot[qry_idx] = np.linalg.norm(
                    np.degrees((p8.e_hat[:, 3:] - p0.e_hat[:, 3:]) - dE_true_rot_rad[qry_idx]), axis=-1
                )

            exp2_dE_6d_arrays[sn] = {"fold_id": fold_id_arr, "pos_err_mm": dE6_pos, "rot_err_deg": dE6_rot}
            exp2_rec["delta_E_6d"][sn] = {
                "delta_E_pos_rmse_mm": float(np.sqrt(np.mean(dE6_pos ** 2))),
                "delta_E_rot_rmse_deg": float(np.sqrt(np.mean(dE6_rot ** 2))),
            }

        # ---- Exp 2.4: delta_R (seed=3003, 用于与参考 JSON 完整双保险对齐) ----
        xi_probe = _construct_orthogonal_joint_probe_v10(ds, target_pos_rms_mm=0.65, seed=3003)
        dT_probe = chart_exp(xi_probe)
        obs_pos_inj_r = ds.obs_pos_m + (
            dT_probe[:, :3, 3] + np.einsum("nij,nj->ni", dT_probe[:, :3, :3] - np.eye(3)[None], ds.obs_pos_m)
        )
        obs_rot_inj_r = np.einsum("nij,njk->nik", dT_probe[:, :3, :3], ds.obs_rot_mats) if is_6d else None
        dR_true_pos_mm = 1000.0 * (obs_pos_inj_r - ds.obs_pos_m)
        dR_true_rot_rad = xi_probe[:, 3:]

        dR_pos = np.empty(n_seq, dtype=np.float64)
        dR_rot = np.empty(n_seq, dtype=np.float64) if is_6d else None
        for fi, (sup_all, qry_idx) in enumerate(folds):
            sup_idx = subsample_iid_v10(sup_all, 256, seed=42 + 101 * fi + 256, strata=strata)
            if is_6d:
                req0, _ = build_real_request_6d(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                )
                req1, _ = build_real_request_6d(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    obs_pos_override_m=obs_pos_inj_r, obs_rot_override_mats=obs_rot_inj_r,
                    payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                )
                p0 = PredictionV10.from_legacy(predictor(req0))
                p1 = PredictionV10.from_legacy(predictor(req1))
                r0_pos = project_chart_to_pos_mm_v10(p0.r_hat_cond, ds.nominal_tcp_m[qry_idx, :3, 3])
                r1_pos = project_chart_to_pos_mm_v10(p1.r_hat_cond, ds.nominal_tcp_m[qry_idx, :3, 3])
                dR_pos[qry_idx] = np.linalg.norm((r1_pos - r0_pos) - dR_true_pos_mm[qry_idx], axis=-1)
                assert dR_rot is not None
                dR_rot[qry_idx] = np.linalg.norm(
                    np.degrees((p1.r_hat_cond[:, 3:] - p0.r_hat_cond[:, 3:]) - dR_true_rot_rad[qry_idx]), axis=-1
                )
            else:
                req0, _ = build_real_request(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                )
                req1, _ = build_real_request(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    obs_pos_override_m=obs_pos_inj_r,
                    payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                )
                p0, p1 = adapter_3d(req0), adapter_3d(req1)
                dR_pos[qry_idx] = np.linalg.norm((p1.r_pos_mm - p0.r_pos_mm) - dR_true_pos_mm[qry_idx], axis=-1)

        exp2_dR_arrays[sn] = {"fold_id": fold_id_arr, "pos_err_mm": dR_pos}
        if is_6d and dR_rot is not None:
            exp2_dR_arrays[sn]["rot_err_deg"] = dR_rot
        exp2_rec["delta_R"][sn] = {
            "delta_R_pos_rmse_mm": float(np.sqrt(np.mean(dR_pos ** 2))),
            "delta_R_rot_rmse_deg": float(np.sqrt(np.mean(dR_rot ** 2))) if (is_6d and dR_rot is not None) else None,
        }

        # ---- Exp 2.5: Protocol A 天然真机非刚体残差（b=512）----
        err_ge_arr = np.empty(n_seq, dtype=np.float64)
        err_ger_arr = np.empty(n_seq, dtype=np.float64)
        err_ref_arr = np.empty(n_seq, dtype=np.float64)
        eo_sq_arr = np.empty(n_seq, dtype=np.float64)
        eo_ro_sq_arr = np.empty(n_seq, dtype=np.float64)
        eo_dot_ro_arr = np.empty(n_seq, dtype=np.float64)
        ro_sq_arr = np.empty(n_seq, dtype=np.float64)
        q_idx_all, y_all_list, ge_hat_list, ger_hat_list = [], [], [], []

        for fi, (sup_all, qry_idx) in enumerate(folds):
            sup_idx = subsample_iid_v10(sup_all, 512, seed=42 + 101 * fi + 512, strata=strata)
            p_nom_qry = ds.nominal_tcp_m[qry_idx, :3, 3]
            y_true_pos_mm = 1000.0 * (ds.obs_pos_m[qry_idx] - p_nom_qry)
            if is_6d:
                req, _ = build_real_request_6d(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                )
                pred = PredictionV10.from_legacy(predictor(req))
                t_full = chart_exp(pred.y_hat) @ ds.nominal_tcp_m[qry_idx]
                t_ge = chart_exp(pred.g_hat + pred.e_hat) @ ds.nominal_tcp_m[qry_idx]
                err_ger = 1000.0 * (ds.obs_pos_m[qry_idx] - t_full[:, :3, 3])
                err_ge = 1000.0 * (ds.obs_pos_m[qry_idx] - t_ge[:, :3, 3])
                r_pos_mm = project_chart_to_pos_mm_v10(pred.r_hat_cond, p_nom_qry)
                ge_pos_mm = 1000.0 * (t_ge[:, :3, 3] - p_nom_qry)
                ger_pos_mm = 1000.0 * (t_full[:, :3, 3] - p_nom_qry)
            else:
                req, y_qry_mm = build_real_request(
                    ds, sup_idx, qry_idx, include_chain=True, include_load=True,
                    payload_override_kg=pay_kg_all, payload_com_override_m=pay_com_all,
                )
                pred3 = adapter_3d(req)
                y_true_pos_mm = y_qry_mm
                err_ger = y_qry_mm - pred3.y_pos_mm
                err_ge = y_qry_mm - (pred3.g_pos_mm + pred3.e_pos_mm)
                r_pos_mm = pred3.r_pos_mm
                ge_pos_mm = pred3.g_pos_mm + pred3.e_pos_mm
                ger_pos_mm = pred3.y_pos_mm

            ge_ref_mm, q_ge = _fit_objective_ge_ref_pos_mm_v10(req, p_nom_qry)
            e_ref = y_true_pos_mm - ge_ref_mm
            ef, rf = e_ref.reshape(-1), r_pos_mm.reshape(-1)
            e_orth = (ef - q_ge @ (q_ge.T @ ef)).reshape(-1, 3)
            r_orth = (rf - q_ge @ (q_ge.T @ rf)).reshape(-1, 3)

            err_ge_arr[qry_idx] = np.linalg.norm(err_ge, axis=-1)
            err_ger_arr[qry_idx] = np.linalg.norm(err_ger, axis=-1)
            err_ref_arr[qry_idx] = np.linalg.norm(e_ref, axis=-1)
            eo_sq_arr[qry_idx] = np.sum(e_orth ** 2, axis=-1)
            eo_ro_sq_arr[qry_idx] = np.sum((e_orth - r_orth) ** 2, axis=-1)
            eo_dot_ro_arr[qry_idx] = np.sum(e_orth * r_orth, axis=-1)
            ro_sq_arr[qry_idx] = np.sum(r_orth ** 2, axis=-1)

            q_idx_all.append(qry_idx)
            y_all_list.append(y_true_pos_mm)
            ge_hat_list.append(ge_pos_mm)
            ger_hat_list.append(ger_pos_mm)

        exp2_natR_arrays[sn] = {
            "fold_id": fold_id_arr,
            "err_ge_mm": err_ge_arr,
            "err_ger_mm": err_ger_arr,
            "err_ref_mm": err_ref_arr,
            "eo_sq": eo_sq_arr,
            "eo_ro_sq": eo_ro_sq_arr,
            "eo_dot_ro": eo_dot_ro_arr,
            "ro_sq": ro_sq_arr,
        }
        eo_e = float(np.sum(eo_sq_arr))
        ro_e = float(np.sum(ro_sq_arr))
        exp2_rec["natural_R"][sn] = {
            "rmse_model_ge_only_mm": float(np.sqrt(np.mean(err_ge_arr ** 2))),
            "rmse_model_ger_full_mm": float(np.sqrt(np.mean(err_ger_arr ** 2))),
            "rmse_ref_ge_ols_mm": float(np.sqrt(np.mean(err_ref_arr ** 2))),
            "obj_orth_r2": 0.0 if eo_e <= 1e-12 else float(1.0 - float(np.sum(eo_ro_sq_arr)) / eo_e),
            "obj_orth_corr": 0.0 if eo_e <= 1e-12 else float(float(np.sum(eo_dot_ro_arr)) / max(math.sqrt(eo_e * ro_e), 1e-12)),
        }

        # 重复构型确定性可重复信号误差（重点关注 Ext_KUKA_Romano_3Load）
        q_all = np.concatenate(q_idx_all)
        y_all = np.vstack(y_all_list)
        ge_a = np.vstack(ge_hat_list)
        ger_a = np.vstack(ger_hat_list)
        pay_r = np.round(pay_kg_all[q_all], 2)
        buckets: dict[tuple[int, float], list[int]] = defaultdict(list)
        for row_i, (g_id, p_val) in enumerate(zip(ds.groups[q_all], pay_r)):
            buckets[(int(g_id), float(p_val))].append(row_i)
        rep_err_ge, rep_err_ger, noise_floor = [], [], []
        for idxs in buckets.values():
            if len(idxs) >= 2:
                y_bar = np.mean(y_all[idxs], axis=0)
                rep_err_ge.append(y_bar - np.mean(ge_a[idxs], axis=0))
                rep_err_ger.append(y_bar - np.mean(ger_a[idxs], axis=0))
                for r_i in idxs:
                    noise_floor.append(y_all[r_i] - y_bar)
        if rep_err_ge:
            r_ge_rms = float(np.sqrt(np.mean(np.sum(np.vstack(rep_err_ge) ** 2, axis=-1))))
            r_ger_rms = float(np.sqrt(np.mean(np.sum(np.vstack(rep_err_ger) ** 2, axis=-1))))
            nf_rms = float(np.sqrt(np.mean(np.sum(np.vstack(noise_floor) ** 2, axis=-1))))
            exp2_rec["repeatable_structure"][sn] = {
                "n_repeated_cells": int(len(rep_err_ge)),
                "irreducible_repeat_noise_rms_mm": nf_rms,
                "repeatable_signal_err_ge_only_mm": r_ge_rms,
                "repeatable_signal_err_ger_full_mm": r_ger_rms,
                "repeatable_signal_gain_pct": float(100.0 * (r_ge_rms - r_ger_rms) / max(r_ge_rms, 1e-12)),
            }

    dt = time.perf_counter() - t0
    print(f"[ExpB] {tag:4s} DONE in {dt:5.1f}s", flush=True)
    return tag, {
        "elapsed_s": dt,
        "exp1_arrays": exp1_arrays,
        "exp1_rec": exp1_rec,
        "exp2_dG_arrays": exp2_dG_arrays,
        "exp2_dE_nat_arrays": exp2_dE_nat_arrays,
        "exp2_dE_6d_arrays": exp2_dE_6d_arrays,
        "exp2_dR_arrays": exp2_dR_arrays,
        "exp2_natR_arrays": exp2_natR_arrays,
        "exp2_rec": exp2_rec,
    }


def _verify_full_exp_b_alignment(repo_root: Path, full_res: dict[str, Any], tol: float = 1e-5) -> dict[str, Any]:
    """严格断言 `Full` 的 Exp 1 与 Exp 2 复现结果与既有 `champion_ec_v4_het_real.json` 误差 `< 1e-5`。"""
    ref = json.loads((repo_root / CHAMPION_REF_REAL_JSON).read_text(encoding="utf-8"))
    max_e1, where_e1 = 0.0, ""
    for sn, mdict in full_res["exp1_rec"].items():
        ref_m = ref["exp1_total_and_budgets"]["per_sequence"][sn]["by_budget"]["512"]
        for mk, mv in mdict.items():
            d = abs(float(mv) - float(ref_m[mk]))
            if d > max_e1:
                max_e1, where_e1 = d, f"{sn}/b=512/{mk}: rec={mv:.8f} ref={ref_m[mk]:.8f}"

    max_e2, where_e2 = 0.0, ""
    ref_e2 = ref["exp2_single_source_diff"]
    rec_e2 = full_res["exp2_rec"]
    for sn, d in rec_e2["delta_G"].items():
        for k, v in d.items():
            if v is not None:
                diff = abs(float(v) - float(ref_e2["delta_G_by_sequence"][sn][k]))
                if diff > max_e2:
                    max_e2, where_e2 = diff, f"dG/{sn}/{k}"
    for sn, d in rec_e2["delta_E_nat"].items():
        diff = abs(float(d["delta_E_pos_rmse_mm"]) - float(ref_e2["delta_E_natural_multiload"][sn]["delta_E_pos_rmse_mm"]))
        if diff > max_e2:
            max_e2, where_e2 = diff, f"dE_nat/{sn}"
    for sn, d in rec_e2["delta_E_6d"].items():
        for k, v in d.items():
            diff = abs(float(v) - float(ref_e2["delta_E_6d_controlled"][sn][k]))
            if diff > max_e2:
                max_e2, where_e2 = diff, f"dE_6d/{sn}/{k}"
    for sn, d in rec_e2["delta_R"].items():
        for k, v in d.items():
            if v is not None:
                diff = abs(float(v) - float(ref_e2["delta_R_by_sequence"][sn][k]))
                if diff > max_e2:
                    max_e2, where_e2 = diff, f"dR/{sn}/{k}"
    ref_nr = ref_e2["natural_R_verification"]["per_sequence"]
    for sn, d in rec_e2["natural_R"].items():
        for k, v in d.items():
            diff = abs(float(v) - float(ref_nr[sn][k]))
            if diff > max_e2:
                max_e2, where_e2 = diff, f"natR/{sn}/{k}"

    if max_e1 > tol or max_e2 > tol:
        raise AssertionError(
            f"[ExpB 硬对齐失败] max_e1={max_e1:.3e} ({where_e1}), max_e2={max_e2:.3e} ({where_e2}), tol={tol:.1e}"
        )
    return {
        "passed": True,
        "tol": tol,
        "max_abs_diff_exp1": max_e1,
        "where_exp1": where_e1,
        "max_abs_diff_exp2": max_e2,
        "where_exp2": where_e2,
    }


def _run_experiment_b(
    repo_root: Path,
    *,
    device: str,
    workers: int,
    n_boot: int,
) -> dict[str, Any]:
    """执行实验 B：原生 Exp 1 & Exp 2 只读对照、硬对齐校验与机器人分层配对 Bootstrap。"""
    t0 = time.perf_counter()
    real_root = str(repo_root / "datasets" / "real")
    tasks = [(tag, str(repo_root / CKPT_SPECS[tag]), real_root, device) for tag in MODEL_ORDER]
    ctx = mp.get_context("spawn")
    raw: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=ctx) as pool:
        for tag, res in pool.map(_worker_exp_b_one_model, tasks):
            raw[tag] = res

    align = _verify_full_exp_b_alignment(repo_root, raw["Full"], tol=1e-5)
    print(f"[ExpB ALIGN OK] max_e1={align['max_abs_diff_exp1']:.2e}, max_e2={align['max_abs_diff_exp2']:.2e}", flush=True)

    seqs = sorted(raw["Full"]["exp1_arrays"].keys())
    seqs_3d = [s for s in seqs if s not in SEQS_6D]
    fold_ids = {sn: raw["Full"]["exp1_arrays"][sn]["fold_id"] for sn in seqs}
    fw_e1 = _build_fold_weights(fold_ids, seqs, n_boot=n_boot, seed=20261202)

    # ---- Exp 1 汇总与 Bootstrap ----
    def _exp1_agg(seq_list: list[str], arr_key: str, *, is_rmse: bool, by_robot: bool, lower: bool, target: float | None = None):
        s_obs, s_boot = {}, {}
        for sn in seq_list:
            vals = {t: raw[t]["exp1_arrays"][sn][arr_key] for t in MODEL_ORDER}
            s_obs[sn], s_boot[sn] = _seq_boot_metric(vals, sn, fw_e1, fold_ids[sn], is_rmse=is_rmse)
        o_m, b_m = _macro_boot_from_seq(s_obs, s_boot, seq_list, by_robot=by_robot)
        return {
            "values": {t: _r(o_m[t], 6) for t in MODEL_ORDER},
            "comparisons": _compare_pair_dict(o_m, b_m, lower_is_better=lower, target_val=target),
        }, s_obs, s_boot

    pos_m8, pos_sobs, pos_sboot = _exp1_agg(seqs, "pos_err_mm", is_rmse=True, by_robot=True, lower=True)
    pos_6d, _, _ = _exp1_agg(list(SEQS_6D), "pos_err_mm", is_rmse=True, by_robot=False, lower=True)
    rot_6d, _, _ = _exp1_agg(list(SEQS_6D), "rot_err_deg", is_rmse=True, by_robot=False, lower=True)
    cov_6d, _, _ = _exp1_agg(list(SEQS_6D), "in_cov95", is_rmse=False, by_robot=False, lower=False, target=0.95)
    nll_6d, _, _ = _exp1_agg(list(SEQS_6D), "nll", is_rmse=False, by_robot=False, lower=True)
    pos_3d, _, _ = _exp1_agg(seqs_3d, "pos_err_mm", is_rmse=True, by_robot=True, lower=True)
    cov_3d, _, _ = _exp1_agg(seqs_3d, "in_cov95", is_rmse=False, by_robot=True, lower=False, target=0.95)
    nll_3d, _, _ = _exp1_agg(seqs_3d, "nll", is_rmse=False, by_robot=True, lower=True)

    exp1_per_seq = {}
    for sn in seqs:
        exp1_per_seq[sn] = {
            "physical_robot": SEQUENCE_TO_PHYSICAL_ROBOT_V10[sn],
            "mode": "6D" if sn in SEQS_6D else "3D",
            "pos_rmse_mm": {
                "values": {t: _r(pos_sobs[sn][t], 6) for t in MODEL_ORDER},
                "comparisons": _compare_pair_dict(pos_sobs[sn], pos_sboot[sn], lower_is_better=True),
            },
            "all_metrics": {t: {k: _r(v, 6) for k, v in raw[t]["exp1_rec"][sn].items()} for t in MODEL_ORDER},
        }

    # ---- Exp 2 汇总与 Bootstrap ----
    # delta_G
    dg_sobs, dg_sboot = {}, {}
    for sn in seqs:
        vals = {t: raw[t]["exp2_dG_arrays"][sn]["pos_err_mm"] for t in MODEL_ORDER}
        dg_sobs[sn], dg_sboot[sn] = _seq_boot_metric(vals, sn, fw_e1, fold_ids[sn], is_rmse=True)
    dg_m8_o, dg_m8_b = _macro_boot_from_seq(dg_sobs, dg_sboot, seqs, by_robot=True)

    dg_r_sobs, dg_r_sboot = {}, {}
    for sn in SEQS_6D:
        vals = {t: raw[t]["exp2_dG_arrays"][sn]["rot_err_deg"] for t in MODEL_ORDER}
        dg_r_sobs[sn], dg_r_sboot[sn] = _seq_boot_metric(vals, sn, fw_e1, fold_ids[sn], is_rmse=True)
    dg_r_o, dg_r_b = _macro_boot_from_seq(dg_r_sobs, dg_r_sboot, list(SEQS_6D), by_robot=False)

    # delta_E_nat（1,960 对）
    fids_de = {sn: raw["Full"]["exp2_dE_nat_arrays"][sn]["fold_id"] for sn in SEQS_DE_NAT}
    fw_de = _build_fold_weights(fids_de, list(SEQS_DE_NAT), n_boot=n_boot, seed=20261203)
    de_sobs, de_sboot = {}, {}
    for sn in SEQS_DE_NAT:
        vals = {t: raw[t]["exp2_dE_nat_arrays"][sn]["pos_err_mm"] for t in MODEL_ORDER}
        de_sobs[sn], de_sboot[sn] = _seq_boot_metric(vals, sn, fw_de, fids_de[sn], is_rmse=True)
    de_m2_o, de_m2_b = _macro_boot_from_seq(de_sobs, de_sboot, list(SEQS_DE_NAT), by_robot=True)
    de_m3_o, de_m3_b = _macro_boot_from_seq(de_sobs, de_sboot, list(SEQS_DE_NAT), by_robot=False)

    # Pooled 1,960 pairs RMSE bootstrap（在各 (sn, fold) 层内共享重采样权重）
    de_pool_o: dict[str, float] = {}
    de_pool_b: dict[str, np.ndarray] = {}
    total_pairs = sum(len(raw["Full"]["exp2_dE_nat_arrays"][sn]["pos_err_mm"]) for sn in SEQS_DE_NAT)
    for t in MODEL_ORDER:
        sum_sq_o = 0.0
        sum_sq_b = np.zeros((n_boot,), dtype=np.float64)
        for sn in SEQS_DE_NAT:
            arr2 = raw[t]["exp2_dE_nat_arrays"][sn]["pos_err_mm"] ** 2
            fids = fids_de[sn]
            for fi in sorted(np.unique(fids).tolist()):
                idx, w = fw_de[(sn, int(fi))]
                sub = arr2[idx]
                sum_sq_o += float(np.sum(sub))
                sum_sq_b += (w @ sub) * float(len(idx))
        de_pool_o[t] = math.sqrt(sum_sq_o / float(total_pairs))
        de_pool_b[t] = np.sqrt(np.maximum(sum_sq_b / float(total_pairs), 0.0))

    # delta_E_6d
    de6_sobs, de6_sboot, de6r_sobs, de6r_sboot = {}, {}, {}, {}
    for sn in SEQS_6D:
        de6_sobs[sn], de6_sboot[sn] = _seq_boot_metric(
            {t: raw[t]["exp2_dE_6d_arrays"][sn]["pos_err_mm"] for t in MODEL_ORDER}, sn, fw_e1, fold_ids[sn], is_rmse=True
        )
        de6r_sobs[sn], de6r_sboot[sn] = _seq_boot_metric(
            {t: raw[t]["exp2_dE_6d_arrays"][sn]["rot_err_deg"] for t in MODEL_ORDER}, sn, fw_e1, fold_ids[sn], is_rmse=True
        )
    de6_o, de6_b = _macro_boot_from_seq(de6_sobs, de6_sboot, list(SEQS_6D), by_robot=False)
    de6r_o, de6r_b = _macro_boot_from_seq(de6r_sobs, de6r_sboot, list(SEQS_6D), by_robot=False)

    # Protocol A 天然 R（b=512）: rmse_model_ger_full_mm & obj_orth_r2
    nr_full_sobs, nr_full_sboot, nr_r2_sobs, nr_r2_sboot = {}, {}, {}, {}
    for sn in seqs:
        nr_full_sobs[sn], nr_full_sboot[sn] = _seq_boot_metric(
            {t: raw[t]["exp2_natR_arrays"][sn]["err_ger_mm"] for t in MODEL_ORDER}, sn, fw_e1, fold_ids[sn], is_rmse=True
        )
        # 按全序列正交能量计算 R^2_⊥ 的精确 Bootstrap
        fids = fold_ids[sn]
        uniq_f = sorted(np.unique(fids).tolist())
        r2_o_m, r2_b_m = {}, {}
        for t in MODEL_ORDER:
            eo2 = raw[t]["exp2_natR_arrays"][sn]["eo_sq"]
            diff2 = raw[t]["exp2_natR_arrays"][sn]["eo_ro_sq"]
            sum_eo_o = float(np.sum(eo2))
            sum_df_o = float(np.sum(diff2))
            sum_eo_b = np.zeros((n_boot,), dtype=np.float64)
            sum_df_b = np.zeros((n_boot,), dtype=np.float64)
            for fi in uniq_f:
                idx, w = fw_e1[(sn, int(fi))]
                scale = float(len(idx))
                sum_eo_b += (w @ eo2[idx]) * scale
                sum_df_b += (w @ diff2[idx]) * scale
            r2_o_m[t] = 0.0 if sum_eo_o <= 1e-12 else (1.0 - sum_df_o / sum_eo_o)
            r2_b_m[t] = np.where(sum_eo_b <= 1e-12, 0.0, 1.0 - sum_df_b / np.maximum(sum_eo_b, 1e-12))
        nr_r2_sobs[sn] = r2_o_m
        nr_r2_sboot[sn] = r2_b_m

    nr_full_o, nr_full_b = _macro_boot_from_seq(nr_full_sobs, nr_full_sboot, seqs, by_robot=True)
    nr_r2_o, nr_r2_b = _macro_boot_from_seq(nr_r2_sobs, nr_r2_sboot, seqs, by_robot=True)

    # Protocol A 汇总明细（不含重复 Bootstrap 的静态统计）
    nr_detail: dict[str, Any] = {}
    for t in MODEL_ORDER:
        rec_nr = raw[t]["exp2_rec"]["natural_R"]
        rob_g = _group_seqs_by_robot(seqs)
        def _m8(key: str) -> float:
            return float(np.mean([np.mean([rec_nr[sn][key] for sn in sns]) for sns in rob_g.values()]))
        leak_map = raw[t]["exp2_rec"]["multiload_r_leak"]
        rep_map = raw[t]["exp2_rec"]["repeatable_structure"]
        nr_detail[t] = {
            "macro_8_ref_ge_mm": _r(_m8("rmse_ref_ge_ols_mm"), 6),
            "macro_8_ge_only_mm": _r(_m8("rmse_model_ge_only_mm"), 6),
            "macro_8_ger_full_mm": _r(_m8("rmse_model_ger_full_mm"), 6),
            "macro_8_obj_orth_r2": _r(_m8("obj_orth_r2"), 6),
            "macro_8_obj_orth_corr": _r(_m8("obj_orth_corr"), 6),
            "mean_multiload_r_leak_rms_mm": _r(float(np.mean([v["r_load_leak_rms_mm"] for v in leak_map.values()])), 6),
            "multiload_r_leak_by_seq": {k: {kk: _r(vv, 6) for kk, vv in v.items()} for k, v in leak_map.items()},
            "kr210_3load_repeatable": {
                k: _r(v, 6) if isinstance(v, float) else v
                for k, v in rep_map.get("Ext_KUKA_Romano_3Load", {}).items()
            },
        }

    return {
        "n_robots": 8,
        "n_sequences": 11,
        "excluded_sequence": EXCLUDED_SEQ,
        "n_bootstrap": n_boot,
        "alignment_check_vs_frozen_champion_json": align,
        "elapsed_s": _r(time.perf_counter() - t0, 2),
        "exp1_b512": {
            "macro_8_robots_pos_rmse_mm": pos_m8,
            "mean_6d_3seq": {
                "pos_rmse_mm": pos_6d,
                "rot_rmse_deg": rot_6d,
                "cov95_pose6d": cov_6d,
                "marg6d_nll": nll_6d,
            },
            "macro_3d_7robots": {
                "pos_rmse_mm": pos_3d,
                "cov95_pos3d": cov_3d,
                "marg3d_nll": nll_3d,
            },
            "per_sequence": exp1_per_seq,
        },
        "exp2": {
            "delta_G_macro_8_robots_pos_mm": {
                "values": {t: _r(dg_m8_o[t], 6) for t in MODEL_ORDER},
                "comparisons": _compare_pair_dict(dg_m8_o, dg_m8_b, lower_is_better=True),
            },
            "delta_G_mean_6d_3seq_rot_deg": {
                "values": {t: _r(dg_r_o[t], 6) for t in MODEL_ORDER},
                "comparisons": _compare_pair_dict(dg_r_o, dg_r_b, lower_is_better=True),
            },
            "delta_E_nat_n_pairs": int(total_pairs),
            "delta_E_nat_macro_2robots_pos_mm": {
                "values": {t: _r(de_m2_o[t], 6) for t in MODEL_ORDER},
                "comparisons": _compare_pair_dict(de_m2_o, de_m2_b, lower_is_better=True),
            },
            "delta_E_nat_mean_3seq_pos_mm": {
                "values": {t: _r(de_m3_o[t], 6) for t in MODEL_ORDER},
                "comparisons": _compare_pair_dict(de_m3_o, de_m3_b, lower_is_better=True),
            },
            "delta_E_nat_pooled_pairs_pos_mm": {
                "values": {t: _r(de_pool_o[t], 6) for t in MODEL_ORDER},
                "comparisons": _compare_pair_dict(de_pool_o, de_pool_b, lower_is_better=True),
            },
            "delta_E_nat_by_seq": {
                sn: {
                    "values": {t: _r(de_sobs[sn][t], 6) for t in MODEL_ORDER},
                    "comparisons": _compare_pair_dict(de_sobs[sn], de_sboot[sn], lower_is_better=True),
                }
                for sn in SEQS_DE_NAT
            },
            "delta_E_6d_mean_3seq_pos_mm": {
                "values": {t: _r(de6_o[t], 6) for t in MODEL_ORDER},
                "comparisons": _compare_pair_dict(de6_o, de6_b, lower_is_better=True),
            },
            "delta_E_6d_mean_3seq_rot_deg": {
                "values": {t: _r(de6r_o[t], 6) for t in MODEL_ORDER},
                "comparisons": _compare_pair_dict(de6r_o, de6r_b, lower_is_better=True),
            },
            "protocol_A_macro_8_ger_full_mm": {
                "values": {t: _r(nr_full_o[t], 6) for t in MODEL_ORDER},
                "comparisons": _compare_pair_dict(nr_full_o, nr_full_b, lower_is_better=True),
            },
            "protocol_A_macro_8_obj_orth_r2": {
                "values": {t: _r(nr_r2_o[t], 6) for t in MODEL_ORDER},
                "comparisons": _compare_pair_dict(nr_r2_o, nr_r2_b, lower_is_better=False),
            },
            "protocol_A_details": nr_detail,
        },
    }


# ==============================================================================
# 实验 C：Test-OOD 240 台未见拓扑受控压力测试（b = 512，6D 与 3D 双视图）
# ==============================================================================
def _build_ood_stress_dxi(
    grid,
    scenario: str,
    seed_key: str,
    *,
    target_pos_rms_mm: float = 0.35,
) -> np.ndarray:
    """在虚拟安装分片的 400 个唯一关节构型上构造受控靶向压力场并经伴随推前至 6D 左图册。"""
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
        # 场景 C1（靶向 A3）：纯 3× / 4× 高阶圆周啮合谐波
        dq = np.zeros((n_q, 6), dtype=np.float64)
        for h in (3, 4):
            a_h = rng.normal(0.0, 1.0, size=(1, 6))
            b_h = rng.normal(0.0, 1.0, size=(1, 6))
            dq += a_h * np.cos(h * grid.q) + b_h * np.sin(h * grid.q)
    elif scenario == "C2_cross_nonstat":
        # 场景 C2（靶向 A4 与 A3）：跨轴非线性乘积耦合 + 随 (q2, q3) 姿态调制的局部粗糙非平稳场
        dq_cross = np.zeros((n_q, 6), dtype=np.float64)
        pairs = [(0, 1), (1, 2), (2, 3), (0, 2), (1, 4), (3, 4)]
        for a, b in pairs:
            c_ab = rng.normal(0.0, 0.45, size=(1, 6))
            dq_cross += c_ab * (np.sin(math.pi * u[:, a : a + 1]) * np.cos(math.pi * u[:, b : b + 1]))
        # 局部粗糙 Wendland C^2 基 + 依赖前 3 轴构型的强空间非平稳幅值包络调制
        n_c = 48
        centers = u[rng.choice(n_q, size=n_c, replace=False)]
        dists = np.linalg.norm(u[:, None, :] - centers[None, :, :], axis=-1) / 0.25
        rc = np.minimum(dists, 1.0)
        phi = ((1.0 - rc) ** 4) * (4.0 * rc + 1.0)
        # 随 q2, q3 强变化的非平稳包络与局部调制
        env_c = np.exp(-2.5 * np.sum((u[:, None, :3] - centers[None, :, :3]) ** 2, axis=-1))
        mod_q23 = (1.0 + 1.2 * np.sin(2.0 * math.pi * u[:, 1:2]) * np.cos(2.0 * math.pi * u[:, 2:3]))
        dq_local = ((phi * env_c) @ rng.normal(0.0, 1.0, size=(n_c, 6))) * mod_q23
        # 标准化两项贡献至接近 1:1，确保跨轴耦合与局部非平稳粗糙同时主导
        dq_cross /= max(float(np.std(dq_cross)), 1e-8)
        dq_local /= max(float(np.std(dq_local)), 1e-8)
        dq = 0.55 * dq_cross + 0.85 * dq_local
    else:
        raise ValueError(f"未知实验 C 场景: {scenario!r}")

    # 去均值以避免注入平凡常量零点偏置（避免混入刚体 G）
    dq = dq - np.mean(dq, axis=0, keepdims=True)
    dxi_raw = np.einsum("qij,qj->qi", m_map, np.einsum("qij,qj->qi", j_tcp, dq))
    pos_mm = project_chart_to_pos_mm_v10(dxi_raw, grid.nominal[:, 0, :3, 3])
    cur_rms = float(np.sqrt(np.mean(np.sum(pos_mm ** 2, axis=-1))))
    if cur_rms < 1e-8:
        raise RuntimeError(f"分片 {seed_key} 场景 {scenario} 注入场退化为零")
    return dxi_raw * (target_pos_rms_mm / cur_rms)


def _score_3d_marginal_from_pred(
    pred: PredictionV10,
    query_conditions: np.ndarray,
    nominal_m: np.ndarray,
    actual_pose_m: np.ndarray,
) -> tuple[float, float]:
    """在 `missing_obs_q_rot` 视图上计算严格可观测的 3D 边缘校准指标（`cov95_pos3d`, `marg3d_nll`）。"""
    pred = PredictionV10.from_legacy(pred)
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
    _EXP_C_CTX["ds"] = ReadOnlyTestDatasetV10(
        repo_root / "datasets" / "virtual" / "ger_v10_formal_b4605a65",
        report_dir=repo_root / "datasets" / "virtual" / "audit",
    )
    _EXP_C_CTX["predictors"] = {
        tag: make_v10_predictor_from_ckpt(str(repo_root / CKPT_SPECS[tag]), device=device)
        for tag in MODEL_ORDER
    }


def _eval_one_ood_record(rec) -> dict[str, Any]:
    ds: ReadOnlyTestDatasetV10 = _EXP_C_CTX["ds"]
    predictors: dict[str, Any] = _EXP_C_CTX["predictors"]
    grid = ds.grid(rec)
    truth = ds.test_labels(rec)
    n_loads = grid.nominal.shape[1]

    res_out: dict[str, Any] = {
        "directory": rec.directory,
        "model": rec.model,
        "tier": rec.tier,
        "scenarios": {},
    }
    for scen in EXP_C_SCENARIOS:
        dxi_inj = _build_ood_stress_dxi(grid, scen, rec.directory, target_pos_rms_mm=0.35)
        total_new = truth["total"] + dxi_inj[:, None, None, :]
        actual_new = chart_exp(total_new) @ grid.nominal[:, :, None, :, :]
        r_mean_new = truth["R_mean"] + dxi_inj
        # 按全 8 档负载等权平均精确重算 R_mean_tcp_mm（与生成真值同口径，精度 ~1e-12）
        r_tcp_loads = [
            shapley_tcp_decomposition_mm(truth["G"][:, l], truth["E"][:, l], r_mean_new, grid.nominal[:, l])[2]
            for l in range(n_loads)
        ]
        r_mean_tcp_new = np.mean(r_tcp_loads, axis=0)
        truth_new = dict(truth)
        truth_new["total"] = total_new
        truth_new["R_mean"] = r_mean_new
        truth_new["R_mean_tcp_mm"] = r_mean_tcp_new
        grid_new = replace(grid, actual=actual_new)
        folds = ds.episodes(rec, grid_new, repeats=1)

        scen_res: dict[str, Any] = {}
        for view in EXP_C_VIEWS:
            legacy_view = to_legacy_episode_view_v10(view)
            is_3d_view = (view == MISSING_OBS_Q_ROT_VIEW_V10)
            by_tag: dict[str, dict[str, float]] = {}
            fold_raws = {t: [] for t in MODEL_ORDER}
            fold_c3 = {t: [] for t in MODEL_ORDER}
            fold_n3 = {t: [] for t in MODEL_ORDER}
            for ep in folds:
                for req in ep.public_requests(legacy_view, rec.directory, budgets=(512,)):
                    req_v10 = build_request_v10(req, view=view, obs_q_sup=None)
                    for t in MODEL_ORDER:
                        pred = predictors[t](req_v10)
                        vec = score_sim_episode_v10(
                            pred, ep.query, ep.configs, grid_new.nominal, grid_new.actual, truth_new
                        )
                        fold_raws[t].append(vec)
                        if is_3d_view:
                            c3, n3 = _score_3d_marginal_from_pred(pred, ep.query, grid_new.nominal, grid_new.actual)
                            fold_c3[t].append(c3)
                            fold_n3[t].append(n3)
            for t in MODEL_ORDER:
                m_dict = finalize_sim_metrics_v10(np.mean(fold_raws[t], axis=0))
                if is_3d_view:
                    m_dict["cov95_pos3d"] = float(np.mean(fold_c3[t]))
                    m_dict["marg3d_nll"] = float(np.mean(fold_n3[t]))
                by_tag[t] = m_dict
            scen_res[view] = by_tag
        res_out["scenarios"][scen] = scen_res
    return res_out


def _wilcoxon_exact_safe(diffs: np.ndarray) -> float:
    """计算精确双侧 Wilcoxon 符号秩检验 p 值（全零时返回 1.0）。"""
    nz = diffs[diffs != 0.0]
    if len(nz) == 0:
        return 1.0
    try:
        if len(nz) <= 50:
            return float(stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided", method="exact").pvalue)
        return float(stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided").pvalue)
    except ValueError:
        return 1.0


def _compare_ood_metric(
    inst_full: np.ndarray,
    inst_ab: np.ndarray,
    mod_full: np.ndarray,
    mod_ab: np.ndarray,
    *,
    metric_name: str,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """对实验 C 单个指标同时汇总 12 款未见机型与 240 台安装实例统计检验。"""
    is_cov = metric_name in ("cov95_pose6d", "cov95_pos3d")
    if is_cov:
        d_inst = np.abs(inst_ab - 0.95) - np.abs(inst_full - 0.95)
        d_mod = np.abs(mod_ab - 0.95) - np.abs(mod_full - 0.95)
        rel_mod = None
        rel_inst = None
    else:
        d_inst = inst_ab - inst_full
        d_mod = mod_ab - mod_full
        rel_mod = 100.0 * float(np.mean(d_mod)) / max(abs(float(np.mean(mod_ab))), 1e-12)
        rel_inst = 100.0 * float(np.mean(d_inst)) / max(abs(float(np.mean(inst_ab))), 1e-12)

    p_mod = _wilcoxon_exact_safe(d_mod)
    p_inst = _wilcoxon_exact_safe(d_inst)
    wins_mod = int(np.sum(d_mod > 0.0))
    wins_inst = int(np.sum(d_inst > 0.0))
    dir_mod = "full_better" if float(np.mean(d_mod)) > 0.0 else ("ablation_better" if float(np.mean(d_mod)) < 0.0 else "tie")
    dir_inst = "full_better" if float(np.mean(d_inst)) > 0.0 else ("ablation_better" if float(np.mean(d_inst)) < 0.0 else "tie")

    rng = np.random.default_rng(seed)
    idx_b = rng.integers(0, len(d_inst), size=(n_boot, len(d_inst)))
    boot_m = np.mean(d_inst[idx_b], axis=1)
    ci95_inst = [float(x) for x in np.quantile(boot_m, [0.025, 0.975])]
    return {
        "full_macro12": _r(float(np.mean(mod_full)), 6),
        "ablation_macro12": _r(float(np.mean(mod_ab)), 6),
        "macro12_gain": _r(float(np.mean(d_mod)), 6),
        "macro12_rel_pct": _r(rel_mod, 3),
        "macro12_wins": f"{wins_mod}/{len(d_mod)}",
        "macro12_wilcoxon_p_exact": _r(p_mod, 6),
        "macro12_stars": _stars_dual(p_mod, dir_mod),
        "inst240_full_mean": _r(float(np.mean(inst_full)), 6),
        "inst240_ab_mean": _r(float(np.mean(inst_ab)), 6),
        "inst240_gain_mean": _r(float(np.mean(d_inst)), 6),
        "inst240_gain_median": _r(float(np.median(d_inst)), 6),
        "inst240_rel_pct": _r(rel_inst, 3),
        "inst240_ci95": [_r(ci95_inst[0], 6), _r(ci95_inst[1], 6)],
        "inst240_wins": f"{wins_inst}/{len(d_inst)}",
        "inst240_win_rate": _r(wins_inst / float(len(d_inst)), 4),
        "inst240_wilcoxon_p": _r(p_inst, 6),
        "inst240_stars": _stars_dual(p_inst, dir_inst),
    }


def _run_experiment_c(
    repo_root: Path,
    *,
    device: str,
    workers: int,
    n_per_model: int,
    n_boot: int,
) -> dict[str, Any]:
    """执行实验 C：`Test-OOD` 12 款未见拓扑 × 20 台受控靶向压力测试。"""
    t0 = time.perf_counter()
    ds = ReadOnlyTestDatasetV10(
        repo_root / "datasets" / "virtual" / "ger_v10_formal_b4605a65",
        report_dir=repo_root / "datasets" / "virtual" / "audit",
    )
    all_ood = list(ds.records("Test-OOD"))
    by_model_all: dict[str, list] = defaultdict(list)
    for r in all_ood:
        by_model_all[r.model].append(r)

    rng_s = np.random.default_rng(20261228)
    sampled = []
    for m_name in sorted(by_model_all.keys()):
        recs_m = sorted(by_model_all[m_name], key=lambda x: x.directory)
        if len(recs_m) < n_per_model:
            raise RuntimeError(f"未见机型 {m_name} 实例数 {len(recs_m)} < {n_per_model}")
        idx = sorted(rng_s.choice(len(recs_m), size=n_per_model, replace=False).tolist())
        sampled.extend([recs_m[i] for i in idx])

    models_sorted = sorted(by_model_all.keys())
    print(f"[ExpC START] {len(sampled)} installations ({len(models_sorted)} models x {n_per_model}), workers={workers}", flush=True)

    ctx = mp.get_context("spawn")
    rows = []
    done = 0
    with ProcessPoolExecutor(
        max_workers=min(workers, len(sampled)),
        mp_context=ctx,
        initializer=_init_exp_c_worker,
        initargs=(str(repo_root), device),
    ) as pool:
        for res in pool.map(_eval_one_ood_record, sampled, chunksize=2):
            rows.append(res)
            done += 1
            if done % 40 == 0 or done == len(sampled):
                print(f"[ExpC] {done}/{len(sampled)} done ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 汇总全部场景与视图（使用按均值平方根或标准均值聚合：均方指标按机型内部均方开方后再等权宏平均）
    sq_set = {k for k, is_sq in zip(SIM_METRIC_KEYS_V10, SIM_METRIC_IS_SQUARED_V10) if is_sq}
    scenarios_out: dict[str, Any] = {}
    for scen in EXP_C_SCENARIOS:
        scen_out: dict[str, Any] = {}
        for view in EXP_C_VIEWS:
            m_keys = EXP_C_METRICS_3D if view == MISSING_OBS_Q_ROT_VIEW_V10 else EXP_C_METRICS_6D
            metrics_out: dict[str, Any] = {}
            per_model_vals: dict[str, dict[str, dict[str, float]]] = {m: {} for m in models_sorted}

            for mk_i, mk in enumerate(m_keys):
                inst_vals = {
                    t: np.array([row["scenarios"][scen][view][t][mk] for row in rows], dtype=np.float64)
                    for t in MODEL_ORDER
                }
                mod_vals = {}
                for t in MODEL_ORDER:
                    mv_list = []
                    for m_name in models_sorted:
                        idxs = [i for i, row in enumerate(rows) if row["model"] == m_name]
                        if mk in sq_set:
                            v_m = float(np.sqrt(np.mean(inst_vals[t][idxs] ** 2)))
                        else:
                            v_m = float(np.mean(inst_vals[t][idxs]))
                        mv_list.append(v_m)
                        per_model_vals[m_name].setdefault(t, {})[mk] = _r(v_m, 6)
                    mod_vals[t] = np.array(mv_list, dtype=np.float64)

                # 宏平均同时报告标准 RMSE-of-model-means 与 12 机型均值
                comps = {
                    ab: _compare_ood_metric(
                        inst_vals["Full"], inst_vals[ab], mod_vals["Full"], mod_vals[ab],
                        metric_name=mk, n_boot=n_boot, seed=20261300 + mk_i * 17 + (0 if ab == "A3" else 1),
                    )
                    for ab in ABLATION_TAGS
                }
                metrics_out[mk] = {
                    "values_macro12": {t: _r(float(np.mean(mod_vals[t])), 6) for t in MODEL_ORDER},
                    "values_inst240_mean": {t: _r(float(np.mean(inst_vals[t])), 6) for t in MODEL_ORDER},
                    "comparisons": comps,
                }
            scen_out[view] = {
                "metrics": metrics_out,
                "per_model_summary": {
                    m_name: {
                        t: {k: per_model_vals[m_name][t][k] for k in ("pos_rmse_mm", "G_pos_rmse_mm", "E_pos_rmse_mm", "R_pos_rmse_mm") + (("marg3d_nll",) if view == MISSING_OBS_Q_ROT_VIEW_V10 else ("rot_rmse_deg", "marg6d_nll"))}
                        for t in MODEL_ORDER
                    }
                    for m_name in models_sorted
                },
            }
        scenarios_out[scen] = scen_out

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
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="V10 A3/A4 靶向痛点只读消融验证（零重训）")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--ood-per-model", type=int, default=20)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "results" / "summaries" / "v10_a3_a4_targeted_ablation_summary.json",
    )
    args = parser.parse_args()

    t_all = time.perf_counter()
    print(f"[START] A3/A4 靶向只读消融验证 | device={args.device} | workers={args.workers} | B={args.n_boot}", flush=True)
    ckpt_audit = _verify_checkpoints(args.repo_root)
    print("[CKPT AUDIT OK] Full SHA-256 与 results/champion/ 权威冠军完全一致，A3/A4 消融开关核验通过", flush=True)

    exp_a = _run_experiment_a(args.repo_root, device=args.device, workers=args.workers, n_boot=args.n_boot)
    print(f"[EXP A DONE] {exp_a['elapsed_s']}s", flush=True)

    exp_b = _run_experiment_b(args.repo_root, device=args.device, workers=args.workers, n_boot=args.n_boot)
    print(f"[EXP B DONE] {exp_b['elapsed_s']}s", flush=True)

    exp_c = _run_experiment_c(
        args.repo_root, device=args.device, workers=args.workers,
        n_per_model=args.ood_per_model, n_boot=args.n_boot,
    )
    print(f"[EXP C DONE] {exp_c['elapsed_s']}s", flush=True)

    payload: dict[str, Any] = {
        "schema_version": "v10_a3_a4_targeted_ablation_v1",
        "mode": "read_only_zero_retraining",
        "device": args.device,
        "workers": args.workers,
        "total_elapsed_s": _r(time.perf_counter() - t_all, 2),
        "checkpoint_audit": ckpt_audit,
        "experiment_A_multiband_probe_real": exp_a,
        "experiment_B_native_real_exp1_exp2": exp_b,
        "experiment_C_ood_stress_test": exp_c,
    }
    write_json_atomic(args.output, payload)
    sz_kb = args.output.stat().st_size / 1024.0
    print(f"[ALL DONE] 保存至 {args.output} ({sz_kb:.1f} KB), 总耗时 {payload['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
