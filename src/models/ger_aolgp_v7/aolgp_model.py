"""AO-LGP Model Architecture (v7): Unified Generative Lie-Algebraic Measure & Amortized Operator Inference.

Unifies into a single mathematical framework:
1. Morphology-Equivariant PAC-Bayes Operator Hyper-Prior Q_psi(theta_G, theta_E, K_perp, Sigma_q | G_M)
   with exact analytical KL(Q_psi || P_0) hyper-prior complexity regularization.
2. Dual-Tier Operator-Orthogonal Projected RKHS Kernel K_perp^{(M)} over deterministic 6D Halton
   workspace quadrature nodes Q_nu subset Q_M (eliminating Kennedy-O'Hagan trend-stealing).
3. Coherent End-to-End 6x6 Adjoint-Pushforward Heteroscedastic Measure Sigma_rep^{(M)}(q) used
   simultaneously as the generalized Fisher precision metric on support points AND predictive
   aleatoric diffusion on query points.
4. Censored-Measure & Boundary-Orthogonalized Latent Operator Marginalization (P_{partial M}^perp)
   unifying all 5 observation regimes ('full', 'no_orientation', 'no_load', 'no_physical', 'native').
"""
from __future__ import annotations

from dataclasses import dataclass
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
from src.models.ger_aolgp_v7.aolgp_solver import (  # noqa: E402
    AOLGPSolver,
    AOLGPSolveResult,
    build_operator_orthogonal_factors,
    halton_sequence_6d,
)
from src.models.ger_phyj.basis import GEOMETRY_DIM, build_basis  # noqa: E402
from src.models.ger_phyj.neural_basis import (  # noqa: E402
    BASE_TIP_DIM,
    NEURAL_E_LOAD_DIM,
    NEURAL_E_SELF_DIM,
    NEURAL_G_DIM,
    NOPHYS_G_DIM,
    base_tip_basis,
    extract_chainless_features,
)
from src.models.ger_phyj.robot_graph import KGHyperPrior, extract_robot_graph  # noqa: E402
from src.models.ger_phyj_v6.phyj_v6 import compute_tcp_jacobian_and_map  # noqa: E402
from src.models.ger_phyj_v6.priors_v6 import matern32_ard_np  # noqa: E402
from src.models.ger_v0.public import Robot  # noqa: E402

VALID_ABLATIONS_V7 = (
    None,
    "AOLGP_ab1_no_ortho_kernel",     # Disable K_perp projection & Mahalanobis Cone-Schur coupling
    "AOLGP_ab2_no_adjoint_het",      # Disable coherent 6x6 Adjoint-Heteroscedastic support+query measure
    "AOLGP_ab3_no_pac_hyperprior",   # Disable morphology-equivariant PAC-Bayes hyper-prior
    "AOLGP_ab4_single_laplace_gn",   # Single linearized tangent step instead of iterative SE(3) Laplace-GN
    "AOLGP_ab5_no_eb_scale",         # Disable posterior Empirical-Bayes marginal scale calibration
    "AOLGP_ab6_no_latent_orth",      # Disable latent-wrench marginalization & P_{partial M}^perp orthogonalization
)

_HALTON_160 = halton_sequence_6d(160, skip=17)


class BoundaryOrthogonalLatentBasis(nn.Module):
    """Exact 12-DoF SE(3) Boundary Group Invariants + Support-Orthogonalized Latent Internal Operator."""

    def __init__(self, width: int = 256, dropout: float = 0.05):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(35, width),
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
        self.g_head = nn.Linear(width, 6 * NEURAL_G_DIM)
        self.e_self_head = nn.Linear(width, 6 * NEURAL_E_SELF_DIM)
        self.e_load_head = nn.Linear(width, 6 * NEURAL_E_LOAD_DIM)

        self.log_sd_bt = nn.Parameter(
            torch.tensor([math.log(2.5), math.log(0.6), math.log(2.5), math.log(0.6)], dtype=torch.float64)
        )
        self.log_sd_ng = nn.Parameter(torch.full((NEURAL_G_DIM,), math.log(1.0), dtype=torch.float64))
        self.log_sd_es = nn.Parameter(torch.full((NEURAL_E_SELF_DIM,), math.log(1.0), dtype=torch.float64))
        self.log_sd_el = nn.Parameter(torch.full((NEURAL_E_LOAD_DIM,), math.log(1.0), dtype=torch.float64))

        self.mu_es = nn.Parameter(torch.zeros(NEURAL_E_SELF_DIM, dtype=torch.float64))
        self.mu_el = nn.Parameter(torch.zeros(NEURAL_E_LOAD_DIM, dtype=torch.float64))

        self.nophys_r_logmult = nn.Parameter(torch.tensor([math.log(1.35), math.log(1.25)], dtype=torch.float64))
        self.native_r_logmult = nn.Parameter(torch.tensor([math.log(1.30), math.log(1.25)], dtype=torch.float64))
        self.nophys_shared_logsd = nn.Parameter(torch.tensor([math.log(0.65), math.log(3e-4)], dtype=torch.float64))
        self.nophys_row_logsd = nn.Parameter(torch.tensor([math.log(0.25), math.log(1e-4)], dtype=torch.float64))
        self.native_shared_logsd = nn.Parameter(torch.tensor([math.log(0.65), math.log(3e-4)], dtype=torch.float64))
        self.native_row_logsd = nn.Parameter(torch.tensor([math.log(0.75), math.log(3.5e-4)], dtype=torch.float64))

        # Spectral orthogonality threshold for boundary kernel projection in chainless views
        self.log_chainless_ortho_lambda = nn.Parameter(torch.tensor([math.log(0.60), math.log(0.60)], dtype=torch.float64))

        self.register_buffer("chart_unit", torch.tensor([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3], dtype=torch.float32))
        self.register_buffer(
            "metric_weight", torch.tensor([1.0, 1.0, 1.0, 1000.0, 1000.0, 1000.0], dtype=torch.float64)
        )

        for head in (self.g_head, self.e_self_head, self.e_load_head):
            nn.init.normal_(head.weight, std=0.02)
            nn.init.zeros_(head.bias)

    def _orthogonalize_against_boundary(
        self,
        bt_basis: torch.Tensor,   # [N, 6, 12]
        phi_int: torch.Tensor,    # [N, 6, D_int]
        n_sup: int,
        tau: float = 1e-3,
    ) -> torch.Tensor:
        """Project internal neural basis onto orthogonal complement of exact 12-DoF boundary basis on support set.

        Strictly uses support indices [:n_sup] to estimate projection operator Pi_partial,
        guaranteeing zero transductive query dependence.
        """
        w = self.metric_weight[None, :, None]  # [1, 6, 1]
        B_s = (bt_basis[:n_sup] * w).reshape(-1, BASE_TIP_DIM)       # [6*n_sup, 12]
        P_s = (phi_int[:n_sup] * w).reshape(-1, phi_int.shape[-1])   # [6*n_sup, D_int]
        gram = B_s.T @ B_s
        tr_scale = (torch.diagonal(gram).mean().clamp_min(1e-6)) * tau
        eye12 = torch.eye(BASE_TIP_DIM, dtype=torch.float64, device=bt_basis.device)
        L_g = torch.linalg.cholesky(0.5 * (gram + gram.T) + tr_scale * eye12)
        Pi = torch.cholesky_solve(B_s.T @ P_s, L_g, upper=False)     # [12, D_int]
        return phi_int - torch.matmul(bt_basis, Pi)                  # [N, 6, D_int]

    def forward(
        self,
        row_x: torch.Tensor,         # [N, 35] float32
        load_scale: torch.Tensor,    # [N, 1] float32
        bt_basis: torch.Tensor,      # [N, 6, 12] float64
        n_sup: int,
        a2_sd: torch.Tensor,         # [6] float64
        k1_len: torch.Tensor,        # [6] float64
        kappa: torch.Tensor,         # [2] float64
        eb_strength: torch.Tensor,   # [2] float64
        *,
        native: bool = False,
        orthogonalize_boundary: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        h = self.encoder(row_x)
        N = h.shape[0]
        unit = self.chart_unit[None, :, None]

        phi_g = (torch.tanh(self.g_head(h).view(N, 6, NEURAL_G_DIM)) * unit).to(torch.float64)
        phi_es = (torch.tanh(self.e_self_head(h).view(N, 6, NEURAL_E_SELF_DIM)) * unit).to(torch.float64)

        if orthogonalize_boundary:
            phi_static = torch.cat((phi_g, phi_es), dim=-1)
            phi_static_orth = self._orthogonalize_against_boundary(bt_basis, phi_static, n_sup=n_sup)
            phi_g = phi_static_orth[:, :, :NEURAL_G_DIM]
            phi_es = phi_static_orth[:, :, NEURAL_G_DIM:]

        if not native:
            phi_el = (
                torch.tanh(self.e_load_head(h).view(N, 6, NEURAL_E_LOAD_DIM))
                * unit
                * load_scale[:, :, None]
            ).to(torch.float64)
            design = torch.cat((bt_basis, phi_g, phi_es, phi_el), dim=-1)
            sd_bt = torch.exp(torch.clamp(self.log_sd_bt, -4.0, 3.0)).repeat_interleave(3)
            sd_g = torch.cat((sd_bt, torch.exp(torch.clamp(self.log_sd_ng, -4.0, 3.0))), dim=0)
            sd_e = torch.cat((
                torch.exp(torch.clamp(self.log_sd_es, -4.0, 3.0)),
                torch.exp(torch.clamp(self.log_sd_el, -4.0, 3.0)),
            ), dim=0)
            mu_z = torch.cat(
                (torch.zeros(NOPHYS_G_DIM, dtype=torch.float64, device=bt_basis.device), self.mu_es, self.mu_el),
                dim=0,
            )
            chol_z = torch.diag(torch.cat((sd_g, sd_e), dim=0))
            r_scale = a2_sd * torch.exp(torch.clamp(self.nophys_r_logmult, -0.7, 1.4)).repeat_interleave(3)
            shared_var = torch.exp(torch.clamp(self.nophys_shared_logsd, -12.0, 2.0)).repeat_interleave(3) ** 2
            row_var = torch.exp(torch.clamp(self.nophys_row_logsd, -12.0, 2.0)).repeat_interleave(3) ** 2
        else:
            design = torch.cat((bt_basis, phi_g, phi_es), dim=-1)
            sd_bt = torch.exp(torch.clamp(self.log_sd_bt, -4.0, 3.0)).repeat_interleave(3)
            sd_g = torch.cat((sd_bt, torch.exp(torch.clamp(self.log_sd_ng, -4.0, 3.0))), dim=0)
            sd_e = torch.exp(torch.clamp(self.log_sd_es, -4.0, 3.0))
            mu_z = torch.cat(
                (torch.zeros(NOPHYS_G_DIM, dtype=torch.float64, device=bt_basis.device), self.mu_es),
                dim=0,
            )
            chol_z = torch.diag(torch.cat((sd_g, sd_e), dim=0))
            r_scale = a2_sd * torch.exp(torch.clamp(self.native_r_logmult, -0.7, 1.4)).repeat_interleave(3)
            shared_var = torch.exp(torch.clamp(self.native_shared_logsd, -12.0, 2.0)).repeat_interleave(3) ** 2
            row_var = torch.exp(torch.clamp(self.native_row_logsd, -12.0, 2.0)).repeat_interleave(3) ** 2

        ortho_lam = torch.exp(torch.clamp(self.log_chainless_ortho_lambda, math.log(1e-3), math.log(10.0))).repeat_interleave(3)
        prior = {
            "mu_z": mu_z,
            "chol_z": chol_z,
            "r_scale": r_scale,
            "r_length": k1_len,
            "shared_var": shared_var,
            "row_var": row_var,
            "kappa": kappa,
            "eb_strength": eb_strength,
            "ortho_lambda": ortho_lam,
            "g_dim": NOPHYS_G_DIM,
        }
        return design, prior


@dataclass
class AOLGPOutputV7:
    base: AOLGPSolveResult
    rep_cov_qry: torch.Tensor    # [M, 6, 6] predicted intrinsic Adjoint-Heteroscedastic covariance Sigma_rep(q)
    pred_cov_qry: torch.Tensor   # [M, 6, 6] full marginal predictive covariance
    pac_kl: torch.Tensor         # scalar PAC-Bayes hyper-prior KL(Q_psi || P_0)


class AOLGPv7(nn.Module):
    """AO-LGP: Amortized Operator-Orthogonal Lie-Algebraic Gaussian Process."""

    def __init__(
        self,
        graph_stats: dict,
        phys_mean: np.ndarray,
        phys_chol: np.ndarray,
        phys_shared: np.ndarray,
        phys_row: np.ndarray,
        r_mean_sd: np.ndarray,
        r_arrival_sd: np.ndarray,
        r_length: np.ndarray,
        config: dict | None = None,
    ):
        super().__init__()
        self.graph_stats = graph_stats
        self.config = dict(config or {})
        self.ablation = self.config.get("ablation")
        if self.ablation not in VALID_ABLATIONS_V7:
            raise ValueError(f"Unknown AOLGPv7 ablation: {self.ablation}")

        hp_ablation = None
        if self.ablation == "AOLGP_ab3_no_pac_hyperprior":
            hp_ablation = "H_ab1_no_hyperprior"
        elif self.ablation == "AOLGP_ab5_no_eb_scale":
            hp_ablation = "H_ab3_no_eb"

        hidden = int(self.config.get("hidden", 96))
        dropout = float(self.config.get("dropout", 0.05))

        # Separate basis-inadequacy row variance from arrival repeatability variance to avoid double-counting
        if self.ablation == "AOLGP_ab2_no_adjoint_het":
            eff_phys_row = np.asarray(phys_row, dtype=np.float64)
        else:
            arr_var = np.asarray(r_arrival_sd, dtype=np.float64) ** 2
            eff_phys_row = np.maximum(np.asarray(phys_row, dtype=np.float64) - 0.80 * arr_var, 0.20 * np.asarray(phys_row, dtype=np.float64))

        self.hyperprior = KGHyperPrior(
            stats=graph_stats,
            phys_mean=phys_mean,
            phys_chol=phys_chol,
            phys_shared=phys_shared,
            phys_row=eff_phys_row,
            hidden=hidden,
            steps=int(self.config.get("steps", 3)),
            g_rank=int(self.config.get("g_rank", 8)),
            e_rank=int(self.config.get("e_rank", 2)),
            dropout=dropout,
            ablation=hp_ablation,
        )
        self.latent_basis = BoundaryOrthogonalLatentBasis(
            width=int(self.config.get("neural_width", 256)),
            dropout=float(self.config.get("neural_dropout", 0.05)),
        )

        # Morphology-conditioned Adjoint-Heteroscedastic joint & sensor diffusion heads
        self.het_joint_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )
        self.het_sensor_head = nn.Sequential(
            nn.Linear(4 * hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 2),
        )
        # Morphology-conditioned Operator-Orthogonal Spectral Threshold head (trans, rot)
        self.ortho_lambda_head = nn.Sequential(
            nn.Linear(4 * hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 2),
        )
        for hd in (self.het_joint_head[-1], self.het_sensor_head[-1], self.ortho_lambda_head[-1]):
            nn.init.zeros_(hd.weight)
            nn.init.zeros_(hd.bias)

        self.log_sigma_q_base = nn.Parameter(torch.full((6,), math.log(3.5e-5), dtype=torch.float64))
        self.log_sigma_sens_base = nn.Parameter(
            torch.tensor([math.log(0.030), math.log(4.2e-5)], dtype=torch.float64)
        )
        self.log_ortho_lambda_base = nn.Parameter(
            torch.tensor([math.log(0.30), math.log(0.30)], dtype=torch.float64)
        )
        self.log_homo_rep_mult = nn.Parameter(torch.zeros(2, dtype=torch.float64))

        gn_steps = 1 if self.ablation == "AOLGP_ab4_single_laplace_gn" else int(self.config.get("gn_steps", 3))
        eb_refine = (self.ablation != "AOLGP_ab5_no_eb_scale")
        use_ortho = (self.ablation != "AOLGP_ab1_no_ortho_kernel")

        self.solver = AOLGPSolver(
            gn_steps=gn_steps,
            eb_refine=eb_refine,
            positive_e=True,
            cone_schur=use_ortho,
            joint_marginalize=True,
        )

        self.register_buffer("phys_mean_anchor", torch.tensor(phys_mean, dtype=torch.float64))
        self.register_buffer("phys_chol_anchor", torch.tensor(phys_chol, dtype=torch.float64))
        self.register_buffer("r_mean_sd_anchor", torch.tensor(r_mean_sd, dtype=torch.float64))
        self.register_buffer("r_arrival_sd_anchor", torch.tensor(r_arrival_sd, dtype=torch.float64))
        self.register_buffer("r_length_anchor", torch.tensor(r_length, dtype=torch.float64))

        self._anchors = {
            "phys_mean": np.asarray(phys_mean, dtype=np.float64),
            "phys_chol": np.asarray(phys_chol, dtype=np.float64),
            "phys_shared": np.asarray(phys_shared, dtype=np.float64),
            "phys_row": np.asarray(phys_row, dtype=np.float64),
            "r_mean_sd": np.asarray(r_mean_sd, dtype=np.float64),
            "r_arrival_sd": np.asarray(r_arrival_sd, dtype=np.float64),
            "r_length": np.asarray(r_length, dtype=np.float64),
        }
        # In-memory per-robot static Halton quadrature basis cache: key -> (X_nu_np, F_nu_np)
        self._quad_cache: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _to_t(self, arr, dtype=torch.float64) -> torch.Tensor:
        if isinstance(arr, np.ndarray) and not arr.flags.writeable:
            arr = arr.copy()
        return torch.as_tensor(arr, dtype=dtype, device=self.device)

    def _get_robot_quadrature_basis(self, robot: Robot, span_np: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Compute deterministic 64-node Halton physical sensitivity basis [64, 6, 48] purely from public Robot."""
        f = np.asarray(robot.features, dtype=np.float64)
        if not (bool(f[188]) and bool(f[208]) and bool(f[227])):
            return None
        lim = np.asarray(robot.limits, dtype=np.float64) if robot.limits is not None else np.c_[
            np.full(6, -np.pi), np.full(6, np.pi)
        ]
        key = np.round(np.r_[f, lim.ravel()], 7).tobytes()
        cached = self._quad_cache.get(key)
        if cached is not None:
            return cached

        q_lo = lim[:, 0]
        q_hi = lim[:, 1]
        # Margin 5% inside joint box across 160 Halton nodes (M_nu=160 >> d_p=48)
        u_box = 0.05 + 0.90 * _HALTON_160
        q_nu = q_lo[None, :] + u_box * (q_hi - q_lo)[None, :]
        zeros_m = np.zeros(len(q_nu), dtype=np.float64)
        zeros_c = np.zeros((len(q_nu), 3), dtype=np.float64)
        design_nu, b_mode, _ = build_basis(robot, q_nu, zeros_m, zeros_c)
        if design_nu is None or b_mode != "full":
            return None
        x_nu = q_nu / span_np[None, :]
        out = (x_nu.astype(np.float64), design_nu.astype(np.float64))
        if len(self._quad_cache) < 256:
            self._quad_cache[key] = out
        return out

    def _compute_pac_bayes_kl(self, mu_z: torch.Tensor, chol_z: torch.Tensor) -> torch.Tensor:
        """Exact closed-form per-dim KL(N(mu_z[:48], Sigma_z[:48,:48]) || N(mu_0, Sigma_0))."""
        if self.ablation == "AOLGP_ab3_no_pac_hyperprior" or mu_z.shape[0] < 48:
            return torch.zeros((), dtype=torch.float64, device=self.device)
        d = 48
        mu_q = mu_z[:d]
        L_q = chol_z[:d, :d]
        mu_0 = self.phys_mean_anchor[:d]
        L_0 = self.phys_chol_anchor[:d, :d]

        v = torch.linalg.solve_triangular(L_0, L_q, upper=False)
        tr_term = (v * v).sum()
        w = torch.linalg.solve_triangular(L_0, (mu_q - mu_0).unsqueeze(-1), upper=False).squeeze(-1)
        maha_term = (w * w).sum()
        ld_0 = 2.0 * torch.log(torch.diagonal(L_0).clamp_min(1e-12)).sum()
        ld_q = 2.0 * torch.log(torch.diagonal(L_q).clamp_min(1e-12)).sum()
        return 0.5 * (tr_term + maha_term - float(d) + (ld_0 - ld_q)) / float(d)

    def _decode_morphology_diffusion_and_ortho(
        self,
        nodes_t: torch.Tensor | None,
        edges_t: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode (sigma_q [6], sens_var [6], ortho_lambda [6]) from morphology graph G_M."""
        if self.ablation == "AOLGP_ab3_no_pac_hyperprior" or nodes_t is None or edges_t is None:
            dq_mod = torch.zeros(6, dtype=torch.float64, device=self.device)
            ds_mod = torch.zeros(2, dtype=torch.float64, device=self.device)
            dl_mod = torch.zeros(2, dtype=torch.float64, device=self.device)
        else:
            h = self.hyperprior.encode_graph(nodes_t, edges_t)  # [8, H]
            g_pool = torch.cat((h[0], h[1:7].mean(0), h[1:7].amax(0), h[7]), dim=-1)
            dq_mod = self.het_joint_head(h[1:7]).squeeze(-1).to(torch.float64)
            ds_mod = self.het_sensor_head(g_pool).to(torch.float64)
            dl_mod = self.ortho_lambda_head(g_pool).to(torch.float64)

        sigma_q = torch.exp(torch.clamp(self.log_sigma_q_base + dq_mod, math.log(1e-6), math.log(5e-3)))
        sigma_s = torch.exp(torch.clamp(self.log_sigma_sens_base + ds_mod, math.log(1e-6), math.log(2.0)))
        sens_var = torch.stack((
            sigma_s[0] ** 2, sigma_s[0] ** 2, sigma_s[0] ** 2,
            sigma_s[1] ** 2, sigma_s[1] ** 2, sigma_s[1] ** 2,
        ))
        ortho_lam = torch.exp(
            torch.clamp(self.log_ortho_lambda_base + dl_mod, math.log(5e-4), math.log(5.0))
        ).repeat_interleave(3)
        return sigma_q, sens_var, ortho_lam

    def _eval_adjoint_rep_cov(
        self,
        sigma_q: torch.Tensor,       # [6]
        sens_var: torch.Tensor,      # [6]
        j_tcp: torch.Tensor | None,  # [N, 6, 6]
        m_map: torch.Tensor | None,  # [N, 6, 6]
        n_pts: int,
        row_var_fallback: torch.Tensor,
        *,
        chainless: bool = False,
    ) -> torch.Tensor:
        """Evaluate 6x6 Adjoint-Pushforward Heteroscedastic Covariance Sigma_rep^{(M)}(q) [N, 6, 6]."""
        use_het = (
            self.ablation != "AOLGP_ab2_no_adjoint_het"
            and not chainless
            and j_tcp is not None
            and m_map is not None
        )
        if not use_het:
            mult = torch.exp(torch.clamp(self.log_homo_rep_mult, -2.5, 2.5)).repeat_interleave(3)
            if chainless:
                var_diag = (self.r_arrival_sd_anchor * mult) ** 2 + row_var_fallback
            else:
                var_diag = (self.r_arrival_sd_anchor * mult) ** 2 + 1e-10
            return torch.diag(var_diag).unsqueeze(0).expand(n_pts, -1, -1)

        j_sc = j_tcp * sigma_q[None, None, :]
        cov_tcp = torch.matmul(j_sc, j_sc.transpose(-1, -2)) + torch.diag(sens_var)[None, :, :]
        cov_chart = torch.matmul(torch.matmul(m_map, cov_tcp), m_map.transpose(-1, -2))
        cov_chart = 0.5 * (cov_chart + cov_chart.transpose(-1, -2))
        floor_6 = torch.tensor([1e-10, 1e-10, 1e-10, 1e-13, 1e-13, 1e-13], dtype=torch.float64, device=self.device)
        return cov_chart + torch.diag(floor_6)[None, :, :]

    def _assemble_marginal_pred_cov(
        self,
        res: AOLGPSolveResult,
        rep_cov_qry: torch.Tensor,  # [M, 6, 6]
    ) -> torch.Tensor:
        """Exact non-stationary marginal predictive covariance = GP_perp_post + epistemic + Sigma_rep."""
        device = res.r_mean_norm.device
        s = res.r_scale_eff  # [6]
        k_diag = res.k_diag_qry  # [M, 6] = 1 - ||Psi_qry||^2

        if res.full_axis_mode:
            red_diag = (res.reduction ** 2).sum(dim=1).T  # [M, 6]
            gp_diag = torch.clamp(k_diag - red_diag, min=1e-6) * (s * s)[None, :]
            gp_cov = torch.diag_embed(gp_diag)
        else:
            red_m = res.reduction.permute(1, 0, 2)  # [M, R_eff, 6]
            red_cov = torch.matmul(red_m.transpose(-1, -2), red_m)  # [M, 6, 6]
            norm_cov = torch.diag_embed(k_diag) - red_cov
            gp_cov = norm_cov * (s[None, :, None] * s[None, None, :])

        epi_m = (res.epistemic * s[None, None, :]).permute(1, 0, 2)
        epi_cov = torch.matmul(epi_m.transpose(-1, -2), epi_m)

        total_cov = gp_cov + epi_cov + rep_cov_qry
        total_cov = 0.5 * (total_cov + total_cov.transpose(-1, -2))
        vals, vecs = torch.linalg.eigh(total_cov)
        safe_vals = torch.clamp(vals, min=1e-8)
        return torch.matmul(vecs * safe_vals.unsqueeze(-2), vecs.transpose(-1, -2))

    def predict_tensors(
        self,
        robot: Robot,
        q_sup: np.ndarray,
        q_qry: np.ndarray,
        q_qry_unique: np.ndarray,
        mode: str,
        *,
        B_sup: np.ndarray | None = None,
        B_qry: np.ndarray | None = None,
        y_obs: np.ndarray | None = None,
        y_pos_mm: np.ndarray | None = None,
        p00_m: np.ndarray | None = None,
        e_unit_sup: np.ndarray | None = None,
        row_x_all: np.ndarray | None = None,
        load_scale_all: np.ndarray | None = None,
        bt_basis_all: np.ndarray | None = None,
        j_tcp_sup_u: np.ndarray | None = None,
        m_map_sup_u: np.ndarray | None = None,
        j_tcp_qry: np.ndarray | None = None,
        m_map_qry: np.ndarray | None = None,
    ) -> AOLGPOutputV7:
        if robot.limits is not None:
            span_np = np.ptp(np.asarray(robot.limits, dtype=np.float64), axis=1)
            if not np.all(span_np > 1e-6):
                span_np = np.full(6, 2.0 * np.pi, dtype=np.float64)
        else:
            span_np = np.full(6, 2.0 * np.pi, dtype=np.float64)

        u_q, inv_np, cnt_np = np.unique(q_sup, axis=0, return_inverse=True, return_counts=True)
        X_sup_u = self._to_t(u_q / span_np[None, :])
        X_qry_u = self._to_t(q_qry_unique / span_np[None, :])
        inv_t = torch.as_tensor(inv_np, dtype=torch.long, device=self.device)
        cnt_t = self._to_t(cnt_np)

        use_ortho_kernel = (self.ablation != "AOLGP_ab1_no_ortho_kernel")
        use_latent_orth = (self.ablation != "AOLGP_ab6_no_latent_orth")

        # 1. Chainless Views ('no_physical', 'native') — Boundary-Orthogonal Latent Operator
        if mode in ("no_physical", "native"):
            kappa = torch.exp(torch.clamp(self.hyperprior.log_kappa, math.log(2.0), math.log(500.0)))
            eb_s = (
                torch.zeros(2, dtype=torch.float64, device=self.device)
                if self.ablation == "AOLGP_ab5_no_eb_scale"
                else torch.sigmoid(self.hyperprior.eb_gate)
            )
            n = len(q_sup)
            bt_t = self._to_t(bt_basis_all, dtype=torch.float64)
            design_all, prior = self.latent_basis(
                self._to_t(row_x_all, dtype=torch.float32),
                self._to_t(load_scale_all, dtype=torch.float32),
                bt_t,
                n_sup=n,
                a2_sd=self.r_mean_sd_anchor,
                k1_len=self.r_length_anchor,
                kappa=kappa,
                eb_strength=eb_s,
                native=(mode == "native"),
                orthogonalize_boundary=use_latent_orth,
            )

            # Orthogonalize GP kernel against exact 12-DoF SE(3) boundary invariants on support set Q_S
            X_nu_t, P_nu_t = None, None
            if use_ortho_kernel and use_latent_orth and len(u_q) >= 24:
                first_occ = np.zeros(len(u_q), dtype=int)
                for idx_row in range(n - 1, -1, -1):
                    first_occ[inv_np[idx_row]] = idx_row
                first_t = torch.as_tensor(first_occ, dtype=torch.long, device=self.device)
                bt_sup_u = bt_t[first_t]  # [U, 6, 12]
                chol_bt = prior["chol_z"][:BASE_TIP_DIM, :BASE_TIP_DIM]
                X_nu_t, P_nu_t, v_bar = build_operator_orthogonal_factors(
                    X_sup_u, bt_sup_u, chol_bt, prior["r_length"], prior["ortho_lambda"]
                )
                prior = {**prior, "r_scale": prior["r_scale"] / torch.sqrt(v_bar)}

            res = self.solver.solve_unified(
                mode=mode,
                B_sup=design_all[:n],
                B_qry=design_all[n:],
                X_sup_u=X_sup_u,
                X_qry_u=X_qry_u,
                inv_idx=inv_t,
                counts=cnt_t,
                prior=prior,
                rep_cov_sup_u=None,
                y_obs=self._to_t(y_obs),
                X_nu=X_nu_t,
                P_nu=P_nu_t,
            )
            zero_q = torch.zeros(6, dtype=torch.float64, device=self.device)
            rep_cov_q = self._eval_adjoint_rep_cov(
                zero_q, zero_q, None, None, len(q_qry_unique), prior["row_var"], chainless=True
            )
            pred_cov_q = self._assemble_marginal_pred_cov(res, rep_cov_q)
            return AOLGPOutputV7(
                base=res,
                rep_cov_qry=rep_cov_q,
                pred_cov_qry=pred_cov_q,
                pac_kl=torch.zeros((), dtype=torch.float64, device=self.device),
            )

        # 2. Known-Morphology Views ('full', 'no_orientation', 'no_load')
        nodes_np, edges_np = extract_robot_graph(robot)
        nodes_t = self._to_t(nodes_np, dtype=torch.float32)
        edges_t = self._to_t(edges_np, dtype=torch.float32)

        prior = self.hyperprior(
            nodes_t, edges_t, self.r_mean_sd_anchor, self.r_length_anchor, no_load=(mode == "no_load")
        )
        pac_kl = self._compute_pac_bayes_kl(prior["mu_z"], prior["chol_z"])
        sigma_q, sens_var, ortho_lam = self._decode_morphology_diffusion_and_ortho(nodes_t, edges_t)

        # Evaluate 6x6 Adjoint-Heteroscedastic covariance on BOTH support Q_S and query Q_qry!
        if j_tcp_sup_u is None or m_map_sup_u is None:
            jm_s = compute_tcp_jacobian_and_map(robot, u_q)
            if jm_s is not None:
                j_tcp_sup_u, m_map_sup_u = jm_s
        if j_tcp_qry is None or m_map_qry is None:
            jm_q = compute_tcp_jacobian_and_map(robot, q_qry_unique)
            if jm_q is not None:
                j_tcp_qry, m_map_qry = jm_q

        use_coherent_het = (
            self.ablation != "AOLGP_ab2_no_adjoint_het"
            and j_tcp_sup_u is not None
            and m_map_sup_u is not None
        )
        if use_coherent_het:
            rep_cov_sup_u = self._eval_adjoint_rep_cov(
                sigma_q, sens_var, self._to_t(j_tcp_sup_u), self._to_t(m_map_sup_u),
                len(u_q), prior["row_var"], chainless=False,
            )
        else:
            rep_cov_sup_u = None

        j_q_t = self._to_t(j_tcp_qry) if j_tcp_qry is not None else None
        m_q_t = self._to_t(m_map_qry) if m_map_qry is not None else None
        rep_cov_qry = self._eval_adjoint_rep_cov(
            sigma_q, sens_var, j_q_t, m_q_t, len(q_qry_unique), prior["row_var"], chainless=False
        )

        # Operator-Orthogonal Projected Kernel tilde_K_perp^{(M)} on 160-node Halton measure nu_M
        X_nu_t, P_nu_t = None, None
        if use_ortho_kernel:
            quad = self._get_robot_quadrature_basis(robot, span_np)
            if quad is not None:
                x_nu_np, f_nu_np = quad
                X_nu_t, P_nu_t, v_bar = build_operator_orthogonal_factors(
                    self._to_t(x_nu_np),
                    self._to_t(f_nu_np),
                    prior["chol_z"][:48, :48],
                    prior["r_length"],
                    ortho_lam,
                )
                prior = {**prior, "r_scale": prior["r_scale"] / torch.sqrt(v_bar)}

        res = self.solver.solve_unified(
            mode=mode,
            B_sup=self._to_t(B_sup),
            B_qry=self._to_t(B_qry),
            X_sup_u=X_sup_u,
            X_qry_u=X_qry_u,
            inv_idx=inv_t,
            counts=cnt_t,
            prior=prior,
            rep_cov_sup_u=rep_cov_sup_u,
            y_obs=None if y_obs is None else self._to_t(y_obs),
            y_pos_mm=None if y_pos_mm is None else self._to_t(y_pos_mm),
            p00_m=None if p00_m is None else self._to_t(p00_m),
            e_unit_sup=None if e_unit_sup is None else self._to_t(e_unit_sup),
            X_nu=X_nu_t,
            P_nu=P_nu_t,
        )
        pred_cov_qry = self._assemble_marginal_pred_cov(res, rep_cov_qry)
        return AOLGPOutputV7(
            base=res,
            rep_cov_qry=rep_cov_qry,
            pred_cov_qry=pred_cov_qry,
            pac_kl=pac_kl,
        )

    def save_checkpoint(self, path: Path, extra: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_type": "AOLGPv7",
            "version": "7.0.0",
            "config": self.config,
            "graph_stats": self.graph_stats,
            "anchors": {k: v.tolist() for k, v in self._anchors.items()},
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "extra": extra or {},
        }, path)

    @classmethod
    def load_checkpoint(cls, path: Path, device: str | torch.device = "cpu") -> "AOLGPv7":
        p = torch.load(Path(path), map_location="cpu", weights_only=False)
        if p.get("model_type") != "AOLGPv7":
            raise ValueError(f"Expected AOLGPv7 checkpoint, got {p.get('model_type')!r}")
        a = p["anchors"]
        m = cls(
            graph_stats=p["graph_stats"],
            phys_mean=np.asarray(a["phys_mean"], dtype=np.float64),
            phys_chol=np.asarray(a["phys_chol"], dtype=np.float64),
            phys_shared=np.asarray(a["phys_shared"], dtype=np.float64),
            phys_row=np.asarray(a["phys_row"], dtype=np.float64),
            r_mean_sd=np.asarray(a["r_mean_sd"], dtype=np.float64),
            r_arrival_sd=np.asarray(a["r_arrival_sd"], dtype=np.float64),
            r_length=np.asarray(a["r_length"], dtype=np.float64),
            config=p["config"],
        )
        m.load_state_dict(p["state_dict"], strict=True)
        m.to(device)
        m.eval()
        return m


class AOLGPPredictorV7:
    """Official UnifiedRequestV6 -> UnifiedPredictionV6 inference adapter for AO-LGP across all 5 views."""

    def __init__(self, model: AOLGPv7):
        self.model = model
        self.model.eval()
        self.last_rep_cov: np.ndarray | None = None

    @torch.inference_mode()
    def __call__(self, req: UnifiedRequestV6) -> UnifiedPredictionV6:
        rows_all = list(req.support) + list(req.query)
        n = len(req.support)
        q_all = np.stack([r.q for r in rows_all])
        q_sup = q_all[:n]
        q_qry = q_all[n:]
        has_load = all(r.mass is not None and r.com is not None for r in rows_all)
        has_rot = all(obs.orientation is not None for obs in req.observations)
        mass_all = np.array([float(r.mass) for r in rows_all]) if has_load else None
        com_all = np.stack([r.com for r in rows_all]) if has_load else None

        design_all, b_mode, e_unit_all = build_basis(req.robot, q_all, mass_all, com_all)
        if b_mode == "no_load" and self.model.ablation == "AOLGP_ab6_no_latent_orth":
            b_mode = "none"

        if b_mode == "none":
            mode = "no_physical" if has_load else "native"
            tcp_all = np.stack([r.tcp for r in rows_all])
            rating = float(req.robot.features[228]) if bool(req.robot.features[229]) else None
            rx_all, ls_all = extract_chainless_features(q_all, tcp_all, mass_all, com_all, rating)
            bt_all = base_tip_basis(tcp_all)
            y_obs = np.empty((n, 6), dtype=np.float64)
            for i, (obs, row) in enumerate(zip(req.observations, req.support, strict=True)):
                T_obs = np.eye(4, dtype=np.float64)
                T_obs[:3, :3] = obs.orientation if obs.orientation is not None else row.tcp[:3, :3]
                T_obs[:3, 3] = obs.position
                y_obs[i] = chart_log(T_obs @ np.linalg.inv(row.tcp))
            out = self.model.predict_tensors(
                robot=req.robot, q_sup=q_sup, q_qry=q_qry, q_qry_unique=req.query_q,
                mode=mode, y_obs=y_obs, row_x_all=rx_all, load_scale_all=ls_all, bt_basis_all=bt_all,
            )
        else:
            u_q = np.unique(q_sup, axis=0)
            jm_s = compute_tcp_jacobian_and_map(req.robot, u_q)
            j_s, m_s = jm_s if jm_s is not None else (None, None)
            jm_q = compute_tcp_jacobian_and_map(req.robot, req.query_q)
            j_q, m_q = jm_q if jm_q is not None else (None, None)

            if b_mode == "full" and not has_rot:
                y_pos = np.stack([
                    1000.0 * (obs.position - row.tcp[:3, 3])
                    for obs, row in zip(req.observations, req.support, strict=True)
                ])
                p00 = np.stack([row.tcp[:3, 3] for row in req.support])
                out = self.model.predict_tensors(
                    robot=req.robot, q_sup=q_sup, q_qry=q_qry, q_qry_unique=req.query_q,
                    mode="no_orientation", B_sup=design_all[:n], B_qry=design_all[n:],
                    y_pos_mm=y_pos, p00_m=p00,
                    j_tcp_sup_u=j_s, m_map_sup_u=m_s, j_tcp_qry=j_q, m_map_qry=m_q,
                )
            else:
                y_obs = np.empty((n, 6), dtype=np.float64)
                for i, (obs, row) in enumerate(zip(req.observations, req.support, strict=True)):
                    T_obs = np.eye(4, dtype=np.float64)
                    T_obs[:3, :3] = obs.orientation
                    T_obs[:3, 3] = obs.position
                    y_obs[i] = chart_log(T_obs @ np.linalg.inv(row.tcp))
                out = self.model.predict_tensors(
                    robot=req.robot, q_sup=q_sup, q_qry=q_qry, q_qry_unique=req.query_q,
                    mode=b_mode, B_sup=design_all[:n], B_qry=design_all[n:],
                    y_obs=y_obs,
                    e_unit_sup=None if e_unit_all is None else e_unit_all[:n],
                    j_tcp_sup_u=j_s, m_map_sup_u=m_s, j_tcp_qry=j_q, m_map_qry=m_q,
                )

        res = out.base
        r_scale = res.r_scale_eff.cpu().numpy()
        r_len = res.r_length.cpu().numpy()
        g_hat = res.g_hat.cpu().numpy()
        e_hat = res.e_hat.cpu().numpy()
        r_mean = res.r_mean_norm.cpu().numpy() * r_scale[None, :]
        pred_cov = out.pred_cov_qry.cpu().numpy()
        rep_cov = out.rep_cov_qry.cpu().numpy()
        self.last_rep_cov = rep_cov
        red_np = res.reduction.cpu().numpy()
        epi_np = res.epistemic.cpu().numpy() * r_scale[None, None, :]
        psi_qry_np = None if res.psi_qry is None else res.psi_qry.cpu().numpy()  # [6, M, d_p]
        full_axis = res.full_axis_mode

        if req.robot.limits is not None:
            span = np.ptp(np.asarray(req.robot.limits, dtype=np.float64), axis=1)
            if not np.all(span > 1e-6):
                span = np.full(6, 2.0 * np.pi, dtype=np.float64)
        else:
            span = np.full(6, 2.0 * np.pi, dtype=np.float64)
        x_qry_u = req.query_q / span[None, :]

        def block_cov_fn(blk: np.ndarray) -> np.ndarray:
            blk = np.asarray(blk, dtype=int)
            b = len(blk)
            xb = x_qry_u[blk]
            k0_bb = matern32_ard_np(xb, xb, r_len)
            cov = np.zeros((6 * b, 6 * b), dtype=np.float64)
            for a in range(6):
                if psi_qry_np is not None:
                    psi_ab = psi_qry_np[a, blk, :]  # (b, d_p)
                    k_perp_ab = k0_bb - (psi_ab @ psi_ab.T)
                else:
                    k_perp_ab = k0_bb
                cov[a::6, a::6] = (r_scale[a] ** 2) * k_perp_ab

            if full_axis:
                for a in range(6):
                    sub = red_np[a][:, blk]
                    cov[a::6, a::6] -= (r_scale[a] ** 2) * (sub.T @ sub)
            else:
                rb = (red_np[:, blk, :] * r_scale[None, None, :]).reshape(red_np.shape[0], 6 * b)
                cov -= rb.T @ rb

            eb = epi_np[:, blk, :].reshape(epi_np.shape[0], 6 * b)
            cov += eb.T @ eb
            for idx_i, site in enumerate(blk):
                sl = slice(6 * idx_i, 6 * idx_i + 6)
                cov[sl, sl] += rep_cov[site]
            cov = 0.5 * (cov + cov.T)
            vals, vecs = np.linalg.eigh(cov)
            return (vecs * np.maximum(vals, 1e-10)) @ vecs.T

        return UnifiedPredictionV6(
            g_hat=g_hat,
            e_hat=e_hat,
            y_hat=g_hat + e_hat + r_mean[req.indices],
            config_indices=req.indices.copy(),
            r_mean=r_mean,
            r_marginal_cov=pred_cov,
            block_covariance_fn=block_cov_fn,
        )
