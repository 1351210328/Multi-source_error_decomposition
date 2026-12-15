"""GER-v9 Main-Metric Focused Evaluation Suite (Prioritizing Real-World Utility & True Physical R^2).

Design Principles:
1. Prioritize Primary Practical Metrics over Secondary/Pseudo Metrics:
   - Primary 1 (Compensation Accuracy): `pos_rmse_mm`, `pos_p95_mm`, `rot_rmse_deg`.
   - Primary 2 (Physical Decomposition Fidelity): Physical `G_pos_mm`, `E_pos_mm`, `R_pos_mm`,
     `G_rot_deg`, `E_rot_deg`, `R_rot_deg` AND Instance-Wise Variance Explained (`G_r2`, `E_r2`, `R_r2`)
     alongside reference NRMSEs.
   - Primary 3 (Probabilistic Calibration): `pos3d_nll`, `joint6d_nll`, `cov95_pos3d`, `cov95_pose6d`.
   - Primary 4 (Aleatoric Repeatability Separation): `rep_std_rmse_mm`, `rep_std_ratio`, `het_spearman_rho`.
2. Model Selection Focused Strictly on Realistic Known-Chain Scenarios (`full`, `no_orientation`, `no_load`):
   Eliminates weight dilution from artificial chainless (`native` / `no_physical`) regimes.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ger_v8.metrics_v8 import (  # noqa: E402
    AUX_KEYS_V8,
    CORE_IS_SQUARED_V8,
    CORE_KEYS_V8,
    PredictionV8,
    _shapley_tcp_decomposition_mm,
    score_episode_v8,
)
from geu_v5.physics import chart_exp  # noqa: E402

PredictionV9 = PredictionV8
CORE_KEYS_V9 = CORE_KEYS_V8
CORE_IS_SQUARED_V9 = CORE_IS_SQUARED_V8
AUX_KEYS_V9 = AUX_KEYS_V8 + (
    "pos_p95_mm",
    "G_r2_inst",
    "E_r2_inst",
    "R_r2_inst",
)


def _instance_r2(err_vec: np.ndarray, true_vec: np.ndarray, floor_mm2: float = 1e-4) -> float:
    """Variance-explained R^2 on one installation episode (clamped in [-1, 1] for macro stability)."""
    mse = float(np.mean(np.sum(err_vec ** 2, axis=-1)))
    var = float(np.mean(np.sum((true_vec - true_vec.mean(axis=0, keepdims=True)) ** 2, axis=-1)))
    denom = max(var, float(np.mean(np.sum(true_vec ** 2, axis=-1))), floor_mm2)
    return float(np.clip(1.0 - mse / denom, -1.0, 1.0))


def score_episode_v9(
    pred: PredictionV9,
    query_conditions: np.ndarray,
    unique_q_indices: np.ndarray,
    nominal_m: np.ndarray,
    actual_pose_m: np.ndarray,
    truth: dict[str, np.ndarray],
    reference: dict,
    *,
    blocks: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    core, aux = score_episode_v8(
        pred, query_conditions, unique_q_indices, nominal_m, actual_pose_m, truth, reference, blocks=blocks
    )

    query_conditions = np.asarray(query_conditions, dtype=int)
    unique_q_indices = np.asarray(unique_q_indices, dtype=int)
    q_idx, l_idx = query_conditions.T
    cfg_inv = pred.config_indices
    m_cfg = len(unique_q_indices)
    nom_cond = nominal_m[q_idx, l_idx]

    fitted = chart_exp(pred.y_hat) @ nom_cond
    act_q = actual_pose_m[q_idx, l_idx]
    pos_norms_mm = np.linalg.norm(1000.0 * (act_q[..., :3, 3] - fitted[:, None, :3, 3]), axis=-1)
    pos_p95_mm = float(np.percentile(pos_norms_mm, 95))

    g_tcp_hat, e_tcp_hat, r_tcp_hat_cond = _shapley_tcp_decomposition_mm(
        pred.g_hat, pred.e_hat, pred.r_mean[cfg_inv], nom_cond
    )
    g_tcp_true = truth["G_tcp_mm"][q_idx, l_idx]
    e_tcp_true = truth["E_tcp_mm"][q_idx, l_idx]
    r_tcp_true_cfg = truth["R_mean_tcp_mm"][unique_q_indices]

    r_tcp_hat_cfg = np.zeros((m_cfg, 3), dtype=np.float64)
    cnt_cfg = np.zeros((m_cfg, 1), dtype=np.float64)
    np.add.at(r_tcp_hat_cfg, cfg_inv, r_tcp_hat_cond)
    np.add.at(cnt_cfg, cfg_inv, 1.0)
    r_tcp_hat_cfg /= np.maximum(cnt_cfg, 1.0)

    aux_v9 = {
        **aux,
        "pos_p95_mm": pos_p95_mm,
        "G_r2_inst": _instance_r2(g_tcp_hat - g_tcp_true, g_tcp_true),
        "E_r2_inst": _instance_r2(e_tcp_hat - e_tcp_true, e_tcp_true),
        "R_r2_inst": _instance_r2(r_tcp_hat_cfg - r_tcp_true_cfg, r_tcp_true_cfg),
    }
    return core, aux_v9


def compute_validation_selection_score_v9(val_by_view: dict[str, dict], budget: str = "128") -> float:
    """Main-metric selection score focused strictly on realistic known-chain industrial views."""
    weights = {"full": 0.45, "no_orientation": 0.35, "no_load": 0.20}
    score = 0.0
    total_w = 0.0
    for view, w in weights.items():
        if view not in val_by_view:
            continue
        m = val_by_view[view]["metrics"][budget]
        # Primary focus: Total compensation accuracy + G/E/R physical fidelity + NLL calibration
        acc = 2.0 * m["pos_rmse_mm"] + (4.0 * m["rot_rmse_deg"] if view != "no_orientation" else 1.0 * m["rot_rmse_deg"])
        decomp = 0.8 * m["G_nrmse_t"] + 0.8 * m["E_nrmse_t"] + 0.4 * m["R_nrmse_t"]
        nll = 0.35 * (m["pos3d_nll"] if view == "no_orientation" else m["joint6d_nll"])
        rep_pen = 0.25 * abs(m["rep_std_ratio"] - 1.0)
        score += w * (acc + decomp + nll + rep_pen)
        total_w += w
    return float(score / max(total_w, 1e-9))
