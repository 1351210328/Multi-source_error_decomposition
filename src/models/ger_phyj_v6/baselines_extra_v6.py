"""Additional Publication-Grade Baselines for GER-v6:
1. PhysLSBaselineV6 (`Phys-LS_v6`): Zero-training classical industrial 48-DoF physical
   least-squares calibration (fits G + positive-constrained E via exact spatial adjoint &
   compliance bases, NO GP residual field, isotropic empirical residual variance).
2. PhysMLPBaselineV6 (`Phys+MLP_v6`): Hybrid classical-physics + deep residual MLP baseline
   (starts from closed-form Phys-LS anchor when chain+load available, predicts residual
   corrections delta_G, delta_E, R_mean, and heteroscedastic diagonal R_sd end-to-end).
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cholesky
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docs.geu_v5.geu_v5.physics import chart_log, skew  # noqa: E402
from src.ger_v6.data_v6 import UnifiedRequestV6  # noqa: E402
from src.ger_v6.metrics_v6 import UnifiedPredictionV6  # noqa: E402
from src.models.ger_phyj.basis import GEOMETRY_DIM, build_basis  # noqa: E402
from src.models.ger_phyj.neural_basis import extract_chainless_features  # noqa: E402
from src.models.ger_phyj_v6.priors_v6 import V0BaselineV6  # noqa: E402


def solve_phys_ls_core(
    B_sup: np.ndarray,           # (n, 6, 48)
    B_qry: np.ndarray,           # (m, 6, 48)
    y_obs: np.ndarray,           # (n, 6) full or (n, 3) pos_mm
    has_rot: bool,
    p00_m: np.ndarray,           # (n, 3) nominal tcp position in meters
    mu_z: np.ndarray,            # (48,)
    chol_z: np.ndarray,          # (48, 48)
    obs_sd: np.ndarray,          # (6,) axis-wise observation noise floor
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form classical 48-DoF regularized physical least-squares (no GP residual field).

    Returns:
        g_sup (n,6), e_sup (n,6), g_qry (m,6), e_qry (m,6), emp_var (6,)
    """
    n = len(B_sup)
    d = len(mu_z)
    inv_sd = 1.0 / np.maximum(obs_sd, 1e-6)

    if has_rot:
        d0 = (y_obs - np.einsum("nab,b->na", B_sup, mu_z)) * inv_sd[None, :]
        P_sup = np.matmul(B_sup, chol_z) * inv_sd[None, :, None]
        A = P_sup.reshape(6 * n, d)
        b = d0.reshape(6 * n)
    else:
        H = np.zeros((n, 3, 6), dtype=np.float64)
        H[:, :, :3] = np.eye(3)[None]
        H[:, :, 3:] = -1000.0 * skew(p00_m)
        y_pred0 = np.einsum("nka,nab,b->nk", H, B_sup, mu_z)
        pos_sd = np.maximum(obs_sd[:3], 1e-4)
        d0 = (y_obs[:, :3] - y_pred0) / pos_sd[None, :]
        HP = np.matmul(H, np.matmul(B_sup, chol_z)) / pos_sd[None, :, None]
        A = HP.reshape(3 * n, d)
        b = d0.reshape(3 * n)

    # Mild ridge prior (weakened slightly relative to Bayesian MAP to represent classical regularized LS)
    prec = A.T @ A + 0.25 * np.eye(d)
    prec = 0.5 * (prec + prec.T)
    L_p = cholesky(prec, lower=True)
    rhs = A.T @ b
    u_hat = np.linalg.solve(L_p.T, np.linalg.solve(L_p, rhs))
    z_hat = mu_z + chol_z @ u_hat
    # Enforce physical non-negativity of joint compliance
    z_hat[GEOMETRY_DIM:] = np.maximum(z_hat[GEOMETRY_DIM:], 0.0)

    g_sup = np.einsum("nab,b->na", B_sup[:, :, :GEOMETRY_DIM], z_hat[:GEOMETRY_DIM])
    e_sup = np.einsum("nab,b->na", B_sup[:, :, GEOMETRY_DIM:], z_hat[GEOMETRY_DIM:])
    g_qry = np.einsum("qab,b->qa", B_qry[:, :, :GEOMETRY_DIM], z_hat[:GEOMETRY_DIM])
    e_qry = np.einsum("qab,b->qa", B_qry[:, :, GEOMETRY_DIM:], z_hat[GEOMETRY_DIM:])

    # Empirical isotropic residual variance per axis
    floor_var = np.maximum(obs_sd ** 2, 1e-8)
    if has_rot:
        res = y_obs - (g_sup + e_sup)
        emp_var = np.maximum(np.mean(res ** 2, axis=0), floor_var)
    else:
        H = np.zeros((n, 3, 6), dtype=np.float64)
        H[:, :, :3] = np.eye(3)[None]
        H[:, :, 3:] = -1000.0 * skew(p00_m)
        res_pos = y_obs[:, :3] - np.einsum("nka,na->nk", H, g_sup + e_sup)
        emp_var = floor_var.copy()
        emp_var[:3] = np.maximum(np.mean(res_pos ** 2, axis=0), floor_var[:3])
        emp_var[3:] = np.maximum(floor_var[3:] * 4.0, 1e-8)

    return g_sup, e_sup, g_qry, e_qry, emp_var


class PhysLSBaselineV6:
    """Classical industrial 48-DoF physical least-squares calibration (NO GP residual field)."""

    def __init__(self, anchor_path: Path):
        self.fallback = V0BaselineV6(anchor_path)
        with np.load(anchor_path, allow_pickle=False) as d:
            self.mu_z = d["phys_mean"].astype(np.float64)
            self.chol_z = d["phys_chol"].astype(np.float64)
            self.r_sd = np.maximum(d["r_mean_sd"].astype(np.float64), 1e-4)
            self.arr_sd = np.maximum(d["r_arrival_sd"].astype(np.float64), 1e-5)
            self.obs_sd = np.sqrt(self.r_sd ** 2 + self.arr_sd ** 2)
        self.last_rep_cov = None

    def __call__(self, req: UnifiedRequestV6) -> UnifiedPredictionV6:
        rows_all = list(req.support) + list(req.query)
        n = len(req.support)
        q_all = np.stack([r.q for r in rows_all])
        has_load = all(r.mass is not None and r.com is not None for r in rows_all)
        mass_all = np.array([float(r.mass) for r in rows_all]) if has_load else None
        com_all = np.stack([r.com for r in rows_all]) if has_load else None

        design_all, mode, _ = build_basis(req.robot, q_all, mass_all, com_all)
        if design_all is None or mode != "full":
            return self.fallback(req)

        has_rot = all(obs.orientation is not None for obs in req.observations)
        p00_m = np.stack([row.tcp[:3, 3] for row in req.support])
        if has_rot:
            y_obs = np.empty((n, 6), dtype=np.float64)
            for i, (obs, row) in enumerate(zip(req.observations, req.support, strict=True)):
                T_obs = np.eye(4, dtype=np.float64)
                T_obs[:3, :3] = obs.orientation
                T_obs[:3, 3] = obs.position
                y_obs[i] = chart_log(T_obs @ np.linalg.inv(row.tcp))
        else:
            y_obs = np.zeros((n, 6), dtype=np.float64)
            for i, (obs, row) in enumerate(zip(req.observations, req.support, strict=True)):
                y_obs[i, :3] = 1000.0 * (obs.position - row.tcp[:3, 3])

        _, _, g_hat, e_hat, emp_var = solve_phys_ls_core(
            design_all[:n], design_all[n:], y_obs, has_rot, p00_m,
            self.mu_z, self.chol_z, self.obs_sd,
        )
        m_cfg = len(req.query_q)
        r_mean = np.zeros((m_cfg, 6), dtype=np.float64)
        r_marg_cov = np.broadcast_to(np.diag(np.maximum(emp_var, 1e-10)), (m_cfg, 6, 6)).copy()
        self.last_rep_cov = r_marg_cov

        return UnifiedPredictionV6(
            g_hat=g_hat,
            e_hat=e_hat,
            y_hat=g_hat + e_hat,
            config_indices=req.indices.copy(),
            r_mean=r_mean,
            r_marginal_cov=r_marg_cov,
            block_covariance_fn=None,
        )


class PhysMLPBaselineV6(nn.Module):
    """Hybrid classical-physics + deep residual MLP baseline (`Phys+MLP_v6`).

    When physical chain + load are available, computes closed-form 48-DoF Phys-LS
    (g_phys, e_phys) first, then uses a set-conditioned wide residual MLP to predict
    (delta_G, delta_E, mu_R, log_sigma_R). Gracefully degrades to pure neural mode when
    chain or load is missing.
    """

    def __init__(
        self,
        rx_mean: np.ndarray,
        rx_sd: np.ndarray,
        r_axis_scale: np.ndarray,
        *,
        width: int = 512,
        ctx_dim: int = 256,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.width = int(width)
        self.ctx_dim = int(ctx_dim)
        self.register_buffer("rx_mean", torch.tensor(rx_mean, dtype=torch.float32))
        self.register_buffer("rx_sd", torch.tensor(np.maximum(rx_sd, 1e-3), dtype=torch.float32))
        self.register_buffer("chart_scale", torch.tensor([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3], dtype=torch.float32))
        self.register_buffer("r_axis_init", torch.tensor(r_axis_scale, dtype=torch.float32))

        # Support encoder: [norm_rx (35), phys_res_scaled (6), obs_mask (6), has_phys (1)] = 48
        self.sup_enc = nn.Sequential(
            nn.Linear(48, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, ctx_dim),
            nn.LayerNorm(ctx_dim),
            nn.SiLU(),
        )
        self.ctx_proj = nn.Sequential(
            nn.Linear(2 * ctx_dim + 2, ctx_dim),
            nn.LayerNorm(ctx_dim),
            nn.SiLU(),
        )
        # Query decoder: [norm_rx (35), g_phys_scaled (6), e_phys_scaled (6), has_phys (1), ctx (256)]
        self.qry_dec = nn.Sequential(
            nn.Linear(48 + ctx_dim, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
        )
        self.head_dg = nn.Linear(width, 6)
        self.head_de = nn.Linear(width, 6)
        self.head_rm = nn.Linear(width, 6)
        self.head_lsd = nn.Linear(width, 6)
        nn.init.zeros_(self.head_dg.weight)
        nn.init.zeros_(self.head_dg.bias)
        nn.init.zeros_(self.head_de.weight)
        nn.init.zeros_(self.head_de.bias)
        nn.init.zeros_(self.head_lsd.weight)
        nn.init.zeros_(self.head_lsd.bias)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(
        self,
        rx_sup: torch.Tensor,      # [n, 35]
        y_sup: torch.Tensor,       # [n, 6]
        y_mask: torch.Tensor,      # [n, 6]
        ge_phys_sup: torch.Tensor, # [n, 6] (g_phys_sup + e_phys_sup, or 0 if no phys)
        rx_qry: torch.Tensor,      # [m, 35]
        g_phys_qry: torch.Tensor,  # [m, 6]
        e_phys_qry: torch.Tensor,  # [m, 6]
        has_phys: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xs = torch.clamp((rx_sup - self.rx_mean) / self.rx_sd, -10.0, 10.0)
        xq = torch.clamp((rx_qry - self.rx_mean) / self.rx_sd, -10.0, 10.0)

        res_sup = torch.clamp(((y_sup - ge_phys_sup) / self.chart_scale) * y_mask, -25.0, 25.0)
        hp_s = torch.full((len(rx_sup), 1), float(has_phys), dtype=torch.float32, device=rx_sup.device)
        sup_in = torch.cat((xs, res_sup, y_mask, hp_s), dim=-1)
        h_s = self.sup_enc(sup_in)

        log_b = torch.full((1,), math.log(max(len(rx_sup), 1)) / 6.5, dtype=torch.float32, device=rx_sup.device)
        hp_1 = torch.full((1,), float(has_phys), dtype=torch.float32, device=rx_sup.device)
        ctx = self.ctx_proj(torch.cat((h_s.mean(0), h_s.amax(0), log_b, hp_1), dim=-1))

        gp_s = torch.clamp(g_phys_qry / self.chart_scale, -25.0, 25.0)
        ep_s = torch.clamp(e_phys_qry / self.chart_scale, -25.0, 25.0)
        hp_q = torch.full((len(rx_qry), 1), float(has_phys), dtype=torch.float32, device=rx_qry.device)
        dec_in = torch.cat((xq, gp_s, ep_s, hp_q, ctx.unsqueeze(0).expand(len(xq), -1)), dim=-1)
        h_q = self.qry_dec(dec_in)

        g_hat = g_phys_qry + self.head_dg(h_q) * self.chart_scale
        e_hat = e_phys_qry + self.head_de(h_q) * self.chart_scale
        r_mean = self.head_rm(h_q) * self.chart_scale
        r_sd = self.r_axis_init * torch.exp(torch.clamp(self.head_lsd(h_q), -2.5, 2.5))
        return g_hat.to(torch.float64), e_hat.to(torch.float64), r_mean.to(torch.float64), r_sd.to(torch.float64)

    def save_checkpoint(self, path: Path, extra: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_type": "PhysMLPBaselineV6",
            "width": self.width,
            "ctx_dim": self.ctx_dim,
            "rx_mean": self.rx_mean.detach().cpu().numpy().tolist(),
            "rx_sd": self.rx_sd.detach().cpu().numpy().tolist(),
            "r_axis_init": self.r_axis_init.detach().cpu().numpy().tolist(),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "extra": extra or {},
        }, path)

    @classmethod
    def load_checkpoint(cls, path: Path, device: str | torch.device = "cpu") -> "PhysMLPBaselineV6":
        p = torch.load(Path(path), map_location="cpu", weights_only=False)
        m = cls(
            np.asarray(p["rx_mean"], dtype=np.float32),
            np.asarray(p["rx_sd"], dtype=np.float32),
            np.asarray(p["r_axis_init"], dtype=np.float32),
            width=int(p["width"]),
            ctx_dim=int(p["ctx_dim"]),
        )
        m.load_state_dict(p["state_dict"], strict=True)
        m.to(device)
        m.eval()
        return m


class PhysMLPPredictorV6:
    """Inference wrapper for Phys+MLP_v6 converting UnifiedRequestV6 -> UnifiedPredictionV6."""

    def __init__(self, model: PhysMLPBaselineV6, anchor_path: Path):
        self.model = model
        self.model.eval()
        with np.load(anchor_path, allow_pickle=False) as d:
            self.mu_z = d["phys_mean"].astype(np.float64)
            self.chol_z = d["phys_chol"].astype(np.float64)
            self.obs_sd = np.sqrt(
                np.maximum(d["r_mean_sd"].astype(np.float64), 1e-4) ** 2
                + np.maximum(d["r_arrival_sd"].astype(np.float64), 1e-5) ** 2
            )
        self.last_rep_cov = None

    @torch.inference_mode()
    def __call__(self, req: UnifiedRequestV6) -> UnifiedPredictionV6:
        rating = float(req.robot.features[228]) if bool(req.robot.features[229]) else None
        rows_sup = req.support
        rows_qry = req.query
        n = len(rows_sup)
        m_rows = len(rows_qry)
        has_load = all(r.mass is not None and r.com is not None for r in rows_sup) and all(
            r.mass is not None and r.com is not None for r in rows_qry
        )

        q_sup = np.stack([r.q for r in rows_sup])
        q_qry = np.stack([r.q for r in rows_qry])
        q_all = np.vstack((q_sup, q_qry))
        tcp_sup = np.stack([r.tcp for r in rows_sup])
        tcp_qry = np.stack([r.tcp for r in rows_qry])
        tcp_all = np.concatenate((tcp_sup, tcp_qry), axis=0)
        mass_all = np.array([float(r.mass) for r in list(rows_sup) + list(rows_qry)]) if has_load else None
        com_all = np.stack([r.com for r in list(rows_sup) + list(rows_qry)]) if has_load else None

        rx_all, _ = extract_chainless_features(q_all, tcp_all, mass_all, com_all, rating)
        rx_sup, rx_qry = rx_all[:n], rx_all[n:]

        has_rot = all(obs.orientation is not None for obs in req.observations)
        y_sup = np.zeros((n, 6), dtype=np.float64)
        y_mask = np.zeros((n, 6), dtype=np.float32)
        for i, (obs, row) in enumerate(zip(req.observations, rows_sup, strict=True)):
            if obs.orientation is not None:
                T_obs = np.eye(4, dtype=np.float64)
                T_obs[:3, :3] = obs.orientation
                T_obs[:3, 3] = obs.position
                y_sup[i] = chart_log(T_obs @ np.linalg.inv(row.tcp))
                y_mask[i, :] = 1.0
            else:
                y_sup[i, :3] = 1000.0 * (obs.position - row.tcp[:3, 3])
                y_mask[i, :3] = 1.0

        design_all, b_mode, _ = build_basis(req.robot, q_all, mass_all, com_all)
        if design_all is not None and b_mode == "full":
            p00_m = tcp_sup[:, :3, 3]
            g_ps, e_ps, g_pq, e_pq, _ = solve_phys_ls_core(
                design_all[:n], design_all[n:], y_sup, has_rot, p00_m,
                self.mu_z, self.chol_z, self.obs_sd,
            )
            ge_phys_sup = (g_ps + e_ps).astype(np.float32)
            if not has_rot:
                # Project support physical prediction into 3D position residual space to match y_sup[:3]
                H = np.zeros((n, 3, 6), dtype=np.float64)
                H[:, :, :3] = np.eye(3)[None]
                H[:, :, 3:] = -1000.0 * skew(p00_m)
                ge_pos = np.einsum("nka,na->nk", H, g_ps + e_ps)
                ge_phys_sup = np.zeros((n, 6), dtype=np.float32)
                ge_phys_sup[:, :3] = ge_pos.astype(np.float32)
            g_phys_qry = g_pq.astype(np.float32)
            e_phys_qry = e_pq.astype(np.float32)
            has_phys = 1.0
        else:
            ge_phys_sup = np.zeros((n, 6), dtype=np.float32)
            g_phys_qry = np.zeros((m_rows, 6), dtype=np.float32)
            e_phys_qry = np.zeros((m_rows, 6), dtype=np.float32)
            has_phys = 0.0

        dev = self.model.device
        g_t, e_t, rm_cond_t, rsd_cond_t = self.model(
            torch.as_tensor(rx_sup, dtype=torch.float32, device=dev),
            torch.as_tensor(y_sup, dtype=torch.float32, device=dev),
            torch.as_tensor(y_mask, dtype=torch.float32, device=dev),
            torch.as_tensor(ge_phys_sup, dtype=torch.float32, device=dev),
            torch.as_tensor(rx_qry, dtype=torch.float32, device=dev),
            torch.as_tensor(g_phys_qry, dtype=torch.float32, device=dev),
            torch.as_tensor(e_phys_qry, dtype=torch.float32, device=dev),
            has_phys,
        )
        g_hat = g_t.cpu().numpy()
        e_hat = e_t.cpu().numpy()
        rm_cond = rm_cond_t.cpu().numpy()
        rsd_cond = rsd_cond_t.cpu().numpy()

        m_cfg = len(req.query_q)
        r_mean = np.zeros((m_cfg, 6), dtype=np.float64)
        r_var = np.zeros((m_cfg, 6), dtype=np.float64)
        counts = np.zeros(m_cfg, dtype=np.float64)
        np.add.at(r_mean, req.indices, rm_cond)
        np.add.at(r_var, req.indices, rsd_cond ** 2)
        np.add.at(counts, req.indices, 1.0)
        r_mean /= np.maximum(counts[:, None], 1.0)
        r_var /= np.maximum(counts[:, None], 1.0)

        r_marg_cov = np.zeros((m_cfg, 6, 6), dtype=np.float64)
        for a in range(6):
            r_marg_cov[:, a, a] = np.maximum(r_var[:, a], 1e-10)
        self.last_rep_cov = r_marg_cov

        return UnifiedPredictionV6(
            g_hat=g_hat,
            e_hat=e_hat,
            y_hat=g_hat + e_hat + r_mean[req.indices],
            config_indices=req.indices.copy(),
            r_mean=r_mean,
            r_marginal_cov=r_marg_cov,
            block_covariance_fn=None,
        )
