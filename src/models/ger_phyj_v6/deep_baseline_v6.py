"""Baseline 3: DeepMLP_v6 — GPU-trained Set-Conditioned Wide Neural Network for GER-v6.

Counterpart to the Phase-1 deep neural family (Model B/E/G), with safe bounded feature scaling
(floor >= 1e-3) to eliminate OOD numerical explosions (e.g., on Syncro 10) while remaining a pure
data-driven neural network without kinematic Jacobian bases or GP solvers.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docs.geu_v5.geu_v5.physics import chart_log  # noqa: E402
from src.ger_v6.data_v6 import UnifiedRequestV6  # noqa: E402
from src.ger_v6.metrics_v6 import UnifiedPredictionV6  # noqa: E402
from src.models.ger_phyj.neural_basis import extract_chainless_features  # noqa: E402


class DeepMLPBaselineV6(nn.Module):
    """Set-conditioned wide neural baseline outputting (G, E, mu_R, log_sigma_R) end-to-end."""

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

        # Support row encoder: [norm_rx (35), obs_y_scaled (6), obs_mask (6)] = 47 dims
        self.sup_enc = nn.Sequential(
            nn.Linear(47, width),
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
        # Pooled context projection: [mean (ctx), max (ctx), log_budget (1)] -> ctx
        self.ctx_proj = nn.Sequential(
            nn.Linear(2 * ctx_dim + 1, ctx_dim),
            nn.LayerNorm(ctx_dim),
            nn.SiLU(),
        )
        # Query decoder: [norm_rx (35), ctx (ctx_dim)] -> width -> (G6, E6, R_mean6, R_logsd6)
        self.qry_dec = nn.Sequential(
            nn.Linear(35 + ctx_dim, width),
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
        self.head_g = nn.Linear(width, 6)
        self.head_e = nn.Linear(width, 6)
        self.head_rm = nn.Linear(width, 6)
        self.head_lsd = nn.Linear(width, 6)
        nn.init.zeros_(self.head_lsd.weight)
        nn.init.zeros_(self.head_lsd.bias)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(
        self,
        rx_sup: torch.Tensor,    # [n, 35] float32
        y_sup: torch.Tensor,     # [n, 6] float32 (mm, rad)
        y_mask: torch.Tensor,    # [n, 6] float32 (1.0 if observed else 0.0)
        rx_qry: torch.Tensor,    # [M_cond, 35] float32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xs = torch.clamp((rx_sup - self.rx_mean) / self.rx_sd, -10.0, 10.0)
        xq = torch.clamp((rx_qry - self.rx_mean) / self.rx_sd, -10.0, 10.0)

        ys = torch.clamp((y_sup / self.chart_scale) * y_mask, -25.0, 25.0)
        sup_in = torch.cat((xs, ys, y_mask), dim=-1)
        h_s = self.sup_enc(sup_in)  # [n, ctx]
        log_b = torch.full((1,), math.log(max(len(rx_sup), 1)) / 6.5, dtype=torch.float32, device=rx_sup.device)
        ctx = self.ctx_proj(torch.cat((h_s.mean(0), h_s.amax(0), log_b), dim=-1))  # [ctx]

        dec_in = torch.cat((xq, ctx.unsqueeze(0).expand(len(xq), -1)), dim=-1)
        h_q = self.qry_dec(dec_in)

        g_hat = self.head_g(h_q) * self.chart_scale
        e_hat = self.head_e(h_q) * self.chart_scale
        r_mean = self.head_rm(h_q) * self.chart_scale
        r_sd = self.r_axis_init * torch.exp(torch.clamp(self.head_lsd(h_q), -2.5, 2.5))
        return g_hat.to(torch.float64), e_hat.to(torch.float64), r_mean.to(torch.float64), r_sd.to(torch.float64)

    def save_checkpoint(self, path: Path, extra: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_type": "DeepMLPBaselineV6",
            "width": self.width,
            "ctx_dim": self.ctx_dim,
            "rx_mean": self.rx_mean.detach().cpu().numpy().tolist(),
            "rx_sd": self.rx_sd.detach().cpu().numpy().tolist(),
            "r_axis_init": self.r_axis_init.detach().cpu().numpy().tolist(),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "extra": extra or {},
        }, path)

    @classmethod
    def load_checkpoint(cls, path: Path, device: str | torch.device = "cpu") -> "DeepMLPBaselineV6":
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


class DeepMLPPredictorV6:
    """Inference wrapper converting UnifiedRequestV6 -> UnifiedPredictionV6."""

    def __init__(self, model: DeepMLPBaselineV6):
        self.model = model
        self.model.eval()

    @torch.inference_mode()
    def __call__(self, req: UnifiedRequestV6) -> UnifiedPredictionV6:
        rating = float(req.robot.features[228]) if bool(req.robot.features[229]) else None
        rows_sup = req.support
        rows_qry = req.query
        n = len(rows_sup)
        has_load = all(r.mass is not None and r.com is not None for r in rows_sup)

        def _extract(rows):
            q = np.stack([r.q for r in rows])
            tcp = np.stack([r.tcp for r in rows])
            mass = np.array([float(r.mass) for r in rows]) if has_load else None
            com = np.stack([r.com for r in rows]) if has_load else None
            rx, _ = extract_chainless_features(q, tcp, mass, com, rating)
            return rx

        rx_sup = _extract(rows_sup)
        rx_qry = _extract(rows_qry)

        y_sup = np.zeros((n, 6), dtype=np.float32)
        y_mask = np.zeros((n, 6), dtype=np.float32)
        for i, (obs, row) in enumerate(zip(req.observations, rows_sup, strict=True)):
            if obs.orientation is not None:
                T_obs = np.eye(4, dtype=np.float64)
                T_obs[:3, :3] = obs.orientation
                T_obs[:3, 3] = obs.position
                y_sup[i] = chart_log(T_obs @ np.linalg.inv(row.tcp)).astype(np.float32)
                y_mask[i, :] = 1.0
            else:
                y_sup[i, :3] = (1000.0 * (obs.position - row.tcp[:3, 3])).astype(np.float32)
                y_mask[i, :3] = 1.0

        dev = self.model.device
        g_t, e_t, rm_cond_t, rsd_cond_t = self.model(
            torch.as_tensor(rx_sup, dtype=torch.float32, device=dev),
            torch.as_tensor(y_sup, dtype=torch.float32, device=dev),
            torch.as_tensor(y_mask, dtype=torch.float32, device=dev),
            torch.as_tensor(rx_qry, dtype=torch.float32, device=dev),
        )
        g_hat = g_t.cpu().numpy()
        e_hat = e_t.cpu().numpy()
        rm_cond = rm_cond_t.cpu().numpy()
        rsd_cond = rsd_cond_t.cpu().numpy()

        # Pool condition-level R predictions to unique query configurations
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

        return UnifiedPredictionV6(
            g_hat=g_hat,
            e_hat=e_hat,
            y_hat=g_hat + e_hat + r_mean[req.indices],
            config_indices=req.indices.copy(),
            r_mean=r_mean,
            r_marginal_cov=r_marg_cov,
            block_covariance_fn=None,
        )
