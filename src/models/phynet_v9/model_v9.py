"""PhyNet-GER (v9): Physics-Informed Context-Amortized Neural Error Decomposition Network.

A clean, non-redundant physics-fused neural architecture composed of THREE core neural-physics modules:
1. ContextMorphologyPriorNet:
   Combines kinematic-chain morphology encoding with a permutation-invariant Support-Set Physics
   Context Encoder to predict site-adaptive extrinsic/intrinsic geometric & compliance priors AND
   Earth-gravity zero-mastering coupling eta_master in [0, 1] (inducing exact cross-block negative
   prior covariance between joint zero-offsets Delta q_0 and reference self-weight deflection).
2. NeuralComplianceOperator:
   3D static-gravity-moment guided odd-symmetric neural compliance basis (strictly zero at zero
   wrench, odd under moment reversal) capturing gearbox deadzone lost-motion and 2-axis off-axis
   bearing tilt compliance without inflating latent parameter dimension.
3. HarmonicKinematicDeepKernelNet & AdjointMetrologicalHetNet:
   FiLM-modulated Fourier-harmonic Deep Kernel Learning (convex combination of neural manifold
   Matern-3/2, base joint Matern-3/2, and Bochner-SPD quasi-periodic reducer-harmonic kernels with
   exact unit prior diagonal K(q, q) == 1) paired with kinematic-adjoint + distance-anisotropic
   laser-tracker aleatoric repeatability covariance, solved in a single closed-form differentiable pass.

All redundant legacy modules (shifted compliance cone + Schur contraction, 3-step unrolled GN loop,
global 160-node Halton box projection, and idle 256-D chainless MLP) are permanently removed.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docs.geu_v5.geu_v5.physics import chart_log, skew  # noqa: E402
from src.ger_v6.data_v6 import UnifiedRequestV6  # noqa: E402
from src.ger_v9.metrics_v9 import PredictionV9  # noqa: E402
from src.models.ger_aolgp_v7.aolgp_solver import _CompressedSites  # noqa: E402
from src.models.ger_phyj.neural_basis import BASE_TIP_DIM, base_tip_basis  # noqa: E402
from src.models.ger_phyj.robot_graph import KGHyperPrior, extract_robot_graph  # noqa: E402
from src.models.ger_phyj.solver import matern32_ard  # noqa: E402
from src.models.ger_phyj_v6.phyj_v6 import compute_tcp_jacobian_and_map  # noqa: E402
from src.models.ger_v0.public import Robot  # noqa: E402
from src.models.phynet_v9.physics_features_v9 import (  # noqa: E402
    EXTRINSIC_G_INDICES,
    GEOMETRY_DIM,
    INTRINSIC_G_INDICES,
    MechanicalFeaturesV9,
    extract_mechanical_features_v9,
)

VALID_ABLATIONS_V9 = (
    None,                        # Full PhyNet-GER v9 (3 core physics-neural modules)
    "ab_no_context_mastering",   # Remove Support-Context Encoder & Gravity-Mastering G-E coupling
    "ab_no_neural_compliance",   # Remove 3D-moment odd neural compliance operator (pure linear 6D Hookean)
    "ab_no_harmonic_dkl",        # Remove Harmonic-Kinematic Deep Kernel Net (standard joint Matern-3/2)
    "ab_no_adjoint_het",         # Remove Adjoint + Distance-Anisotropic heteroscedastic repeatability net
)

HARMONIC_FREQS_V9 = (2.0, 3.0, 4.0, 6.0, 8.0)


def _pos_obs_jacobian_torch(p00_m: torch.Tensor) -> torch.Tensor:
    """Exact first-order SE(3) left-chart -> 3D TCP position (mm) operator H [N, 3, 6]."""
    n = p00_m.shape[0]
    device = p00_m.device
    dtype = p00_m.dtype
    H = torch.zeros((n, 3, 6), dtype=dtype, device=device)
    H[:, 0, 0] = 1.0
    H[:, 1, 1] = 1.0
    H[:, 2, 2] = 1.0
    px, py, pz = p00_m[:, 0], p00_m[:, 1], p00_m[:, 2]
    # -1000 * skew(p00): dp = rho + 1000 * (phi x p00) = rho - 1000 * (p00 x phi)
    H[:, 0, 4] = 1000.0 * pz
    H[:, 0, 5] = -1000.0 * py
    H[:, 1, 3] = -1000.0 * pz
    H[:, 1, 5] = 1000.0 * px
    H[:, 2, 3] = 1000.0 * py
    H[:, 2, 4] = -1000.0 * px
    return H


class SupportSetContextEncoder(nn.Module):
    """Permutation-invariant neural encoder extracting site-level physical context from support set D_S."""

    def __init__(self, hidden: int = 96, dropout: float = 0.05):
        super().__init__()
        # Per-sample physical context vector: [pos_err_scaled(3), rot_err_mm_eq(3), tau_drive(6), p00_norm(3), masks(2)] = 17 dims
        self.point_net = nn.Sequential(
            nn.Linear(17, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        # Global summary stats (8 dims) + mean_pool(H) + max_pool(H) -> context embedding [H]
        self.agg_net = nn.Sequential(
            nn.Linear(2 * hidden + 8, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )

    def forward(
        self,
        y_obs: torch.Tensor | None,      # [n, 6] (mm, rad)
        y_pos_mm: torch.Tensor | None,   # [n, 3] (mm)
        p00_sup_m: torch.Tensor,         # [n, 3] (m)
        tau_drive_sup: torch.Tensor,     # [n, 6] dimensionless
        arm_length_m: float,
        has_explicit_load: bool,
    ) -> torch.Tensor:
        device = p00_sup_m.device
        n = p00_sup_m.shape[0]
        L_mm = max(float(arm_length_m) * 1000.0, 250.0)

        if y_obs is not None:
            H_pos = _pos_obs_jacobian_torch(p00_sup_m)
            pos_err = torch.matmul(H_pos, y_obs.unsqueeze(-1)).squeeze(-1)  # [n, 3] mm
            rot_eq_mm = y_obs[:, 3:] * L_mm                                 # [n, 3] mm-equivalent
            has_rot = 1.0
        else:
            assert y_pos_mm is not None
            pos_err = y_pos_mm
            rot_eq_mm = torch.zeros_like(pos_err)
            has_rot = 0.0

        # Dimensionless log-compressed error representation (robust across 0.1 mm to 30 mm regimes!)
        pos_mag = torch.linalg.norm(pos_err, dim=-1, keepdim=True).clamp_min(1e-6)
        pos_feat = (pos_err / pos_mag) * torch.log1p(pos_mag)
        rot_mag = torch.linalg.norm(rot_eq_mm, dim=-1, keepdim=True).clamp_min(1e-6)
        rot_feat = (rot_eq_mm / rot_mag) * torch.log1p(rot_mag)

        p_scaled = p00_sup_m / max(float(arm_length_m), 0.25)
        masks = torch.tensor(
            [has_rot, 1.0 if has_explicit_load else 0.0], dtype=torch.float32, device=device
        ).unsqueeze(0).expand(n, -1)

        pt_in = torch.cat((
            pos_feat.to(torch.float32),
            rot_feat.to(torch.float32),
            tau_drive_sup.to(torch.float32),
            p_scaled.to(torch.float32),
            masks,
        ), dim=-1)  # [n, 17]

        h_pt = self.point_net(pt_in)
        h_mean = h_pt.mean(dim=0)
        h_max = h_pt.amax(dim=0)

        # Sufficient global physical statistics
        raw_rms = torch.sqrt((pos_err ** 2).sum(dim=-1).mean().clamp_min(1e-8))
        mean_shift = torch.linalg.norm(pos_err.mean(dim=0))
        centered_rms = torch.sqrt(((pos_err - pos_err.mean(dim=0, keepdim=True)) ** 2).sum(dim=-1).mean().clamp_min(1e-8))
        tau_std = tau_drive_sup.std(dim=0).mean() if n > 1 else torch.zeros((), dtype=torch.float64, device=device)

        # Correlation between vertical Z error and primary shoulder/elbow gravity torque norm
        tau_j23 = torch.linalg.norm(tau_drive_sup[:, 1:3], dim=-1)
        if n > 3 and float(tau_j23.std()) > 1e-6 and float(pos_err[:, 2].std()) > 1e-6:
            tz_c = tau_j23 - tau_j23.mean()
            pz_c = pos_err[:, 2] - pos_err[:, 2].mean()
            grav_corr = (tz_c * pz_c).sum() / (torch.linalg.norm(tz_c) * torch.linalg.norm(pz_c) + 1e-9)
        else:
            grav_corr = torch.zeros((), dtype=torch.float64, device=device)

        g_stats = torch.stack((
            torch.tensor(math.log(max(n, 1)) / 6.0, dtype=torch.float64, device=device),
            torch.log1p(raw_rms),
            torch.log1p(mean_shift),
            mean_shift / (raw_rms + 1e-4),
            torch.log1p(centered_rms),
            tau_std * 10.0,
            grav_corr,
            torch.tensor(1.0 if has_explicit_load else 0.0, dtype=torch.float64, device=device),
        )).to(torch.float32)

        return self.agg_net(torch.cat((h_mean, h_max, g_stats), dim=-1))


class NeuralComplianceOperator(nn.Module):
    """3D Gravity-Moment Guided Odd-Symmetric Neural Compliance Basis Operator.

    Guarantees exact physical conservation:
      Psi(0) == 0  and  Psi(-tau_3d) == -Psi(tau_3d),
    while learning joint-specific gearbox deadzone lost-motion and 2-axis off-axis bearing tilt.
    """

    def __init__(self, hidden: int = 96):
        super().__init__()
        self.joint_param_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 4),  # [lm_logit, tau0_log, tilt1_logit, tilt2_logit]
        )
        nn.init.zeros_(self.joint_param_head[-1].weight)
        nn.init.zeros_(self.joint_param_head[-1].bias)

        # Odd-symmetric moment interaction MLP: psi_odd(tau) = 0.5 * (net(tau) - net(-tau))
        self.odd_net = nn.Sequential(
            nn.Linear(3 + 16, 32),
            nn.Tanh(),
            nn.Linear(32, 3),
        )
        self.morph_proj = nn.Linear(hidden, 16)
        nn.init.zeros_(self.odd_net[-1].weight)
        nn.init.zeros_(self.odd_net[-1].bias)

    def forward(
        self,
        h_joints: torch.Tensor,   # [6, H] float32 morphology joint embeddings
        S_3d: torch.Tensor,       # [N, 6(chart), 6(joint), 3(drive,o1,o2)] float64
        tau_3d: torch.Tensor,     # [N, 6(joint), 3(drive,o1,o2)] float64
        *,
        linear_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return B_E [N, 6, 6] and per-joint preload torque scale tau_0 [6]."""
        raw_p = self.joint_param_head(h_joints).to(torch.float64)  # [6, 4]
        tau_0 = torch.exp(torch.clamp(raw_p[:, 1] + math.log(0.012), math.log(3e-4), math.log(0.20)))

        if linear_only:
            b_e_lin = S_3d[:, :, :, 0] * tau_3d[:, None, :, 0]
            return b_e_lin, tau_0

        beta_lm = 0.35 * torch.sigmoid(raw_p[:, 0] - 1.2)          # starts small (~0.08), learns deadzone
        gamma_t1 = 0.28 * torch.sigmoid(raw_p[:, 2] - 0.8)         # ~0.08-0.15 bearing tilt ratio
        gamma_t2 = 0.28 * torch.sigmoid(raw_p[:, 3] - 0.8)

        # Strictly odd-symmetric neural moment interaction: f(tau, h) - f(-tau, h) -> 0 at tau == 0!
        N = tau_3d.shape[0]
        hm = self.morph_proj(h_joints).unsqueeze(0).expand(N, -1, -1)  # [N, 6, 16] float32
        t32 = (tau_3d * 8.0).to(torch.float32)                         # scale dimensionless torque to O(1)
        odd_pos = self.odd_net(torch.cat((t32, hm), dim=-1))
        odd_neg = self.odd_net(torch.cat((-t32, hm), dim=-1))
        delta_odd = (0.5 * (odd_pos - odd_neg)).to(torch.float64) * torch.abs(tau_3d).clamp_max(1.0)

        tau_d = tau_3d[:, :, 0]
        psi_d = tau_d + beta_lm[None, :] * tau_0[None, :] * torch.tanh(tau_d / tau_0[None, :]) + 0.12 * delta_odd[:, :, 0]
        psi_o1 = gamma_t1[None, :] * tau_3d[:, :, 1] + 0.05 * delta_odd[:, :, 1]
        psi_o2 = gamma_t2[None, :] * tau_3d[:, :, 2] + 0.05 * delta_odd[:, :, 2]

        psi_all = torch.stack((psi_d, psi_o1, psi_o2), dim=-1)  # [N, 6(joint), 3(m)]
        b_e = torch.einsum("najm,njm->naj", S_3d, psi_all)      # [N, 6(chart), 6(joint)]
        return b_e, tau_0


class HarmonicKinematicDeepKernelNet(nn.Module):
    """FiLM-Modulated Fourier-Harmonic Deep Kernel Network with Exact Unit Diagonal K(q, q) == 1.

    Combines:
    1. Base joint ARD Matern-3/2 kernel (guarantees smooth spatial fallback);
    2. FiLM-conditioned Neural Manifold Matern-3/2 kernel phi_theta(q; h_M) in R^24;
    3. Additive Bochner-SPD Quasi-Periodic Gear-Harmonic kernel over frequencies {2, 3, 4, 6, 8}x q_j.
    """

    def __init__(self, hidden: int = 96, dk_dim: int = 24, dropout: float = 0.05):
        super().__init__()
        self.dk_dim = dk_dim
        # Input per configuration: x_u (6) + sin/cos at {1, 2, 4}x q_rad (6 * 6 = 36) = 42 dims
        self.in_proj = nn.Linear(42, hidden)
        self.film_gamma = nn.Linear(4 * hidden, hidden)
        self.film_beta = nn.Linear(4 * hidden, hidden)
        self.res_block = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, dk_dim),
            nn.LayerNorm(dk_dim),
        )

        # Kernel mixture logits [base_matern, deep_manifold, gear_harmonic] + harmonic freq logits
        self.mix_head = nn.Sequential(
            nn.Linear(4 * hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 3),
        )
        self.freq_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, len(HARMONIC_FREQS_V9)),
        )
        self.log_dk_length = nn.Parameter(torch.tensor(math.log(1.8), dtype=torch.float64))
        self.log_har_mod_length = nn.Parameter(torch.tensor(math.log(1.6), dtype=torch.float64))
        self.mix_base_bias = nn.Parameter(torch.tensor([0.5, 0.2, -0.3], dtype=torch.float64))

        for layer in (self.film_gamma, self.film_beta, self.mix_head[-1], self.freq_head[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

        self.register_buffer(
            "freqs_t", torch.tensor(HARMONIC_FREQS_V9, dtype=torch.float64)
        )

    def encode_features(
        self,
        q_rad: torch.Tensor,     # [N, 6] float64
        x_norm: torch.Tensor,    # [N, 6] float64
        g_pool: torch.Tensor | None,  # [4*H] float32 or None
    ) -> torch.Tensor:
        feats = [
            x_norm,
            torch.sin(q_rad), torch.cos(q_rad),
            torch.sin(2.0 * q_rad), torch.cos(2.0 * q_rad),
            torch.sin(4.0 * q_rad), torch.cos(4.0 * q_rad),
        ]
        x_in = torch.cat(feats, dim=-1).to(torch.float32)  # [N, 42]
        h = self.in_proj(x_in)
        if g_pool is not None:
            gamma = 1.0 + 0.3 * torch.tanh(self.film_gamma(g_pool)).unsqueeze(0)
            beta = 0.3 * torch.tanh(self.film_beta(g_pool)).unsqueeze(0)
            h = gamma * h + beta
        h = h + 0.5 * self.res_block(h)
        z_dk = self.out_proj(h).to(torch.float64) / math.sqrt(float(self.dk_dim))
        return z_dk

    def compute_kernel(
        self,
        q1_rad: torch.Tensor,
        x1_norm: torch.Tensor,
        z1_dk: torch.Tensor | None,
        q2_rad: torch.Tensor,
        x2_norm: torch.Tensor,
        z2_dk: torch.Tensor | None,
        r_length: torch.Tensor,          # [6]
        g_pool: torch.Tensor | None,     # [4*H] float32
        h_joints: torch.Tensor | None,   # [6, H] float32
        *,
        same: bool = False,
        disable_dkl: bool = False,
    ) -> torch.Tensor:
        k_base = matern32_ard(x1_norm, x2_norm, r_length, same=same)
        if disable_dkl or z1_dk is None or z2_dk is None:
            return k_base

        if g_pool is not None:
            mix_logits = self.mix_base_bias + self.mix_head(g_pool).to(torch.float64)
        else:
            mix_logits = self.mix_base_bias
        weights = torch.softmax(mix_logits, dim=-1)  # [3] strictly positive, sum == 1

        dk_len = torch.exp(torch.clamp(self.log_dk_length, math.log(0.25), math.log(8.0))).expand(self.dk_dim)
        k_deep = matern32_ard(z1_dk, z2_dk, dk_len, same=same)

        # Additive Bochner-SPD Quasi-Periodic Gear-Harmonic Kernel across 6 joints & 5 reducer frequencies
        if h_joints is not None:
            freq_w = torch.softmax(self.freq_head(h_joints).to(torch.float64), dim=-1)  # [6, F]
        else:
            freq_w = torch.full(
                (6, len(HARMONIC_FREQS_V9)), 1.0 / len(HARMONIC_FREQS_V9),
                dtype=torch.float64, device=q1_rad.device,
            )
        l_mod = torch.exp(torch.clamp(self.log_har_mod_length, math.log(0.4), math.log(6.0)))
        dq = q1_rad[:, None, :] - q2_rad[None, :, :]  # [N1, N2, 6]
        env = torch.exp(-0.5 * (dq / l_mod) ** 2)     # [N1, N2, 6]
        # cos(omega * dq): [N1, N2, 6, F]
        cos_f = torch.cos(dq.unsqueeze(-1) * self.freqs_t[None, None, None, :])
        k_har_per_j = (cos_f * freq_w[None, None, :, :]).sum(dim=-1) * env  # [N1, N2, 6]
        k_har = k_har_per_j.mean(dim=-1)  # [N1, N2], exact diagonal == 1.0 when dq == 0!

        K = weights[0] * k_base + weights[1] * k_deep + weights[2] * k_har
        if same:
            eye_n = torch.eye(K.shape[0], dtype=K.dtype, device=K.device)
            K = 0.5 * (K + K.T) * (1.0 - eye_n) + eye_n
        return K


@dataclass
class PhyNetSolveResultV9:
    z_map: torch.Tensor             # [d] posterior physical latent vector
    g_hat: torch.Tensor             # [Q_rows, 6]
    e_hat: torch.Tensor             # [Q_rows, 6]
    r_mean: torch.Tensor            # [M_cfg, 6] in physical chart units
    reduction: torch.Tensor         # [R_eff, M_cfg, 6]
    gp_u_sens: torch.Tensor         # [d, M_cfg, 6] physical-unit d(r_hat)/d(u)
    inv_root: torch.Tensor          # [d, d] posterior whitened root
    P_qry: torch.Tensor             # [Q_rows, 6, d] B_qry @ F_z
    r_scale: torch.Tensor           # [6]
    gamma_gp: torch.Tensor          # [6] single-pass Cochran structural calibration scale
    gamma_cond: torch.Tensor        # [6] single-pass Cochran condition calibration scale
    K_qq: torch.Tensor | None = None  # [M_cfg, M_cfg] cached query deep kernel matrix


class PhyNetGERv9(nn.Module):
    """Physics-Informed Context-Amortized Neural Error Decomposition Model (v9)."""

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
        if self.ablation not in VALID_ABLATIONS_V9:
            raise ValueError(f"Invalid PhyNetGERv9 ablation: {self.ablation!r}")

        hidden = int(self.config.get("hidden", 96))
        dropout = float(self.config.get("dropout", 0.05))
        self.nu0_cochran = float(self.config.get("nu0_cochran", 16.0))

        arr_var = np.asarray(r_arrival_sd, dtype=np.float64) ** 2
        if self.ablation == "ab_no_adjoint_het":
            eff_phys_row = np.asarray(phys_row, dtype=np.float64)
        else:
            eff_phys_row = np.maximum(
                np.asarray(phys_row, dtype=np.float64) - 0.85 * arr_var,
                0.15 * np.asarray(phys_row, dtype=np.float64),
            )

        # 1. Morphology & Support-Context Neural Prior Module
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
            ablation=None,
        )
        self.context_encoder = SupportSetContextEncoder(hidden=hidden, dropout=dropout)
        # Context modulation head -> [ext_g_logmult(2: trans,rot), int_g_logmult(1), e_mean_logmult(1),
        #                             e_sd_logmult(1), eta_master_logit(1), r_scale_logmult(2), row_logmult(2)] = 10 dims
        self.context_prior_head = nn.Sequential(
            nn.Linear(5 * hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 10),
        )
        nn.init.zeros_(self.context_prior_head[-1].weight)
        nn.init.zeros_(self.context_prior_head[-1].bias)
        self.base_mastering_logit = nn.Parameter(torch.tensor(0.2, dtype=torch.float64))

        # 2. 3D-Moment Odd-Symmetric Neural Compliance Operator
        self.compliance_op = NeuralComplianceOperator(hidden=hidden)

        # 3. Harmonic-Kinematic Deep Kernel & Adjoint-Anisotropic Heteroscedastic Module
        self.deep_kernel = HarmonicKinematicDeepKernelNet(
            hidden=hidden, dk_dim=int(self.config.get("dk_dim", 24)), dropout=dropout
        )
        self.het_joint_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )
        self.het_sensor_head = nn.Sequential(
            nn.Linear(4 * hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 4),  # [pos_sens, rot_sens, deadzone_play_logit, dist_aniso_logit]
        )
        for hd in (self.het_joint_head[-1], self.het_sensor_head[-1]):
            nn.init.zeros_(hd.weight)
            nn.init.zeros_(hd.bias)

        self.log_sigma_q_base = nn.Parameter(torch.full((6,), math.log(2.0e-5), dtype=torch.float64))
        self.log_sigma_sens_base = nn.Parameter(
            torch.tensor([math.log(0.022), math.log(3.2e-5)], dtype=torch.float64)
        )
        self.log_homo_rep_mult = nn.Parameter(torch.zeros(2, dtype=torch.float64))
        self.log_qry_disc_mult = nn.Parameter(torch.zeros(2, dtype=torch.float64))

        # Minimal chainless fallback parameters (12-D exact Base+Tip only; zero bloated 256-D MLP!)
        self.log_chainless_bt_sd = nn.Parameter(
            torch.tensor([math.log(2.5), math.log(0.6), math.log(2.5), math.log(0.6)], dtype=torch.float64)
        )
        self.log_chainless_r_mult = nn.Parameter(torch.tensor([math.log(1.4), math.log(1.3)], dtype=torch.float64))
        self.log_chainless_noise = nn.Parameter(torch.tensor([math.log(0.45), math.log(2.5e-4)], dtype=torch.float64))

        e_res_only = np.maximum(np.asarray(phys_row, dtype=np.float64) - arr_var, 1e-12)
        self.register_buffer("r_mean_sd_anchor", torch.tensor(r_mean_sd, dtype=torch.float64))
        self.register_buffer("r_arrival_sd_anchor", torch.tensor(r_arrival_sd, dtype=torch.float64))
        self.register_buffer("r_length_anchor", torch.tensor(r_length, dtype=torch.float64))
        self.register_buffer("e_res_only_anchor", torch.tensor(e_res_only, dtype=torch.float64))
        self.register_buffer("ext_g_idx", torch.tensor(EXTRINSIC_G_INDICES, dtype=torch.long))
        self.register_buffer("int_g_idx", torch.tensor(INTRINSIC_G_INDICES, dtype=torch.long))

        self._anchors = {
            "phys_mean": np.asarray(phys_mean, dtype=np.float64),
            "phys_chol": np.asarray(phys_chol, dtype=np.float64),
            "phys_shared": np.asarray(phys_shared, dtype=np.float64),
            "phys_row": np.asarray(phys_row, dtype=np.float64),
            "r_mean_sd": np.asarray(r_mean_sd, dtype=np.float64),
            "r_arrival_sd": np.asarray(r_arrival_sd, dtype=np.float64),
            "r_length": np.asarray(r_length, dtype=np.float64),
        }

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _to_t(self, arr, dtype=torch.float64) -> torch.Tensor:
        if isinstance(arr, np.ndarray) and not arr.flags.writeable:
            arr = arr.copy()
        return torch.as_tensor(arr, dtype=dtype, device=self.device)

    def _build_context_adapted_prior(
        self,
        raw_prior: dict[str, torch.Tensor],
        g_pool: torch.Tensor,
        ctx_emb: torch.Tensor | None,
        E_dq0_t: torch.Tensor | None,
        tau_ref_t: torch.Tensor | None,
        *,
        no_load: bool,
    ) -> dict[str, torch.Tensor]:
        """Fuse morphology prior with support-set context & exact Earth-gravity mastering G-E coupling."""
        mu_raw = raw_prior["mu_z"]
        chol_raw = raw_prior["chol_z"]
        r_scale = raw_prior["r_scale"]
        row_var = raw_prior["row_var"]
        d = mu_raw.shape[0]

        if not no_load:
            row_var = torch.maximum(row_var, 0.25 * self.e_res_only_anchor)

        # Ensure baseline compliance prior CV >= 0.35 (strictly out-of-place for autograd)
        mu_g0 = mu_raw[:42]
        mu_e0 = mu_raw[42:48]
        f_gg0 = chol_raw[:42, :42]
        f_ee_raw = chol_raw[42:48, 42:48]
        cov_e = f_ee_raw @ f_ee_raw.T
        min_e_var = (0.35 * mu_e0) ** 2
        extra_e = torch.clamp(min_e_var - torch.diagonal(cov_e), min=0.0)
        f_ee0 = torch.linalg.cholesky(0.5 * (cov_e + cov_e.T) + torch.diag(extra_e))
        f_fl0 = chol_raw[48:, 48:] if d > 48 else None
        mu_fl0 = mu_raw[48:] if d > 48 else None

        def _pack_factor(
            f_gg: torch.Tensor, f_ge: torch.Tensor, f_ee: torch.Tensor, f_fl: torch.Tensor | None
        ) -> torch.Tensor:
            z_eg = torch.zeros((6, 42), dtype=torch.float64, device=self.device)
            if f_fl is None:
                return torch.cat((torch.cat((f_gg, f_ge), dim=1), torch.cat((z_eg, f_ee), dim=1)), dim=0)
            k_fl = f_fl.shape[0]
            top = torch.cat((f_gg, f_ge, torch.zeros((42, k_fl), dtype=torch.float64, device=self.device)), dim=1)
            mid = torch.cat((z_eg, f_ee, torch.zeros((6, k_fl), dtype=torch.float64, device=self.device)), dim=1)
            bot = torch.cat((torch.zeros((k_fl, 48), dtype=torch.float64, device=self.device), f_fl), dim=1)
            return torch.cat((top, mid, bot), dim=0)

        if self.ablation == "ab_no_context_mastering" or ctx_emb is None:
            z_ge0 = torch.zeros((42, 6), dtype=torch.float64, device=self.device)
            F_z0 = _pack_factor(f_gg0, z_ge0, f_ee0, f_fl0)
            mu_z0 = torch.cat((mu_g0, mu_e0), dim=0) if mu_fl0 is None else torch.cat((mu_g0, mu_e0, mu_fl0), dim=0)
            return {
                **raw_prior,
                "mu_z": mu_z0,
                "factor_z": F_z0,
                "row_var": row_var,
                "eta_master": torch.zeros((), dtype=torch.float64, device=self.device),
            }

        ctx_raw = self.context_prior_head(torch.cat((g_pool, ctx_emb), dim=-1)).to(torch.float64)

        # 1. Context-adaptive Extrinsic (Base+Tool 12-D) vs Intrinsic (Link/Joint 30-D) geometric scale
        ext_trans_m = torch.exp(torch.clamp(ctx_raw[0], -1.2, 2.4))
        ext_rot_m = torch.exp(torch.clamp(ctx_raw[1], -1.2, 2.4))
        int_m = torch.exp(torch.clamp(ctx_raw[2], -1.0, 1.5))

        ext_t_vec = ext_trans_m.expand(3)
        ext_r_vec = ext_rot_m.expand(3)
        g_row_scale = torch.cat((ext_t_vec, ext_r_vec, int_m.expand(30), ext_t_vec, ext_r_vec), dim=0)
        f_gg = g_row_scale[:, None] * f_gg0

        # 2. Context-adaptive Compliance mean & uncertainty relaxation
        e_mean_m = torch.exp(torch.clamp(ctx_raw[3], -1.2, 1.2))
        e_sd_m = torch.exp(torch.clamp(ctx_raw[4], -0.8, 1.8))
        mu_e = mu_e0 * e_mean_m
        f_ee = f_ee0 * e_sd_m
        mu_fl = (mu_fl0 * e_mean_m) if mu_fl0 is not None else None
        f_fl = (f_fl0 * e_sd_m) if f_fl0 is not None else None

        # 3. Earth-Gravity Mastering Coupling: z_G = z_{G,free} - eta_master * E_dq0 @ (tau_self_ref * z_E)
        eta_master = torch.sigmoid(self.base_mastering_logit + ctx_raw[5])
        if E_dq0_t is not None and tau_ref_t is not None:
            M_ge = -eta_master * (E_dq0_t * tau_ref_t[None, :])  # [42, 6]
            mu_g = mu_g0 + torch.matmul(M_ge, mu_e)
            f_ge = torch.matmul(M_ge, f_ee)
        else:
            mu_g = mu_g0
            f_ge = torch.zeros((42, 6), dtype=torch.float64, device=self.device)

        mu_z = torch.cat((mu_g, mu_e), dim=0) if mu_fl is None else torch.cat((mu_g, mu_e, mu_fl), dim=0)
        F_z = _pack_factor(f_gg, f_ge, f_ee, f_fl)

        # 4. Context-adaptive residual GP amplitude & observation discrepancy noise
        r_mult = torch.exp(torch.clamp(ctx_raw[6:8], -0.8, 1.2)).repeat_interleave(3)
        rw_mult = torch.exp(torch.clamp(ctx_raw[8:10], -1.2, 1.6)).repeat_interleave(3)

        return {
            **raw_prior,
            "mu_z": mu_z,
            "factor_z": F_z,
            "r_scale": r_scale * r_mult,
            "row_var": row_var * rw_mult,
            "eta_master": eta_master,
        }

    def _eval_aleatoric_rep_cov(
        self,
        h_joints: torch.Tensor | None,
        g_pool: torch.Tensor | None,
        j_tcp: torch.Tensor | None,          # [U, 6, 6]
        m_map: torch.Tensor | None,          # [U, 6, 6]
        p00_u_m: torch.Tensor | None,        # [U, 3]
        tau_self_u: torch.Tensor | None,     # [U, 6]
        tau_0: torch.Tensor | None,          # [6]
        arm_length_m: float,
        n_pts: int,
        *,
        chainless: bool = False,
    ) -> torch.Tensor:
        """Pure intrinsic aleatoric repeatability covariance Sigma_rep(q) [U, 6, 6]."""
        use_het = (
            self.ablation != "ab_no_adjoint_het"
            and not chainless
            and j_tcp is not None
            and m_map is not None
        )
        if not use_het:
            mult = torch.exp(torch.clamp(self.log_homo_rep_mult, -2.5, 2.5)).repeat_interleave(3)
            var_diag = (self.r_arrival_sd_anchor * mult) ** 2 + 1e-12
            return torch.diag(var_diag).unsqueeze(0).expand(n_pts, -1, -1)

        dq_mod = self.het_joint_head(h_joints).squeeze(-1).to(torch.float64) if h_joints is not None else 0.0
        s_raw = self.het_sensor_head(g_pool).to(torch.float64) if g_pool is not None else torch.zeros(4, dtype=torch.float64, device=self.device)

        sigma_q0 = torch.exp(torch.clamp(self.log_sigma_q_base + dq_mod, math.log(1e-6), math.log(3e-3)))  # [6]
        sigma_s = torch.exp(torch.clamp(self.log_sigma_sens_base + s_raw[:2], math.log(1e-6), math.log(1.0)))
        play_mod = 0.35 * torch.sigmoid(s_raw[2] - 0.5)
        dist_aniso = 0.70 * torch.sigmoid(s_raw[3])

        if tau_self_u is not None and tau_0 is not None:
            u_t = torch.clamp(tau_self_u / tau_0[None, :], -12.0, 12.0)
            boost = torch.sqrt(1.0 + play_mod / (torch.cosh(u_t) ** 2))  # [U, 6]
            sigma_q = sigma_q0[None, :] * boost
        else:
            sigma_q = sigma_q0[None, :].expand(n_pts, -1)

        eye3 = torch.eye(3, dtype=torch.float64, device=self.device).unsqueeze(0)
        if p00_u_m is not None:
            dist = torch.linalg.norm(p00_u_m, dim=-1, keepdim=True).clamp_min(1e-4)
            r_hat = p00_u_m / dist
            proj_perp = eye3 - torch.matmul(r_hat.unsqueeze(-1), r_hat.unsqueeze(-2))
            rel_d2 = ((dist[:, 0] / max(float(arm_length_m), 0.35)) ** 2)[:, None, None]
            sens_pos = (sigma_s[0] ** 2) * (eye3 + (dist_aniso * rel_d2) * proj_perp)
        else:
            sens_pos = (sigma_s[0] ** 2) * eye3.expand(n_pts, -1, -1)

        sens_cov6 = torch.zeros((n_pts, 6, 6), dtype=torch.float64, device=self.device)
        sens_cov6[:, :3, :3] = sens_pos
        sens_cov6[:, 3:, 3:] = (sigma_s[1] ** 2) * eye3

        j_sc = j_tcp * sigma_q[:, None, :]
        cov_tcp = torch.matmul(j_sc, j_sc.transpose(-1, -2)) + sens_cov6
        cov_chart = torch.matmul(torch.matmul(m_map, cov_tcp), m_map.transpose(-1, -2))
        cov_chart = 0.5 * (cov_chart + cov_chart.transpose(-1, -2))
        floor_6 = torch.tensor([1e-10, 1e-10, 1e-10, 1e-13, 1e-13, 1e-13], dtype=torch.float64, device=self.device)
        return cov_chart + torch.diag(floor_6)[None, :, :]

    def _solve_single_pass(
        self,
        *,
        B_sup: torch.Tensor,            # [n, 6, d]
        B_qry: torch.Tensor,            # [Q_rows, 6, d]
        K_uu: torch.Tensor,             # [U, U] unit-diagonal SPD kernel
        K_uq: torch.Tensor,             # [U, M]
        K_qq: torch.Tensor | None,      # [M, M] or None
        inv_idx: torch.Tensor,          # [n] long
        U: int,
        mu_z: torch.Tensor,             # [d]
        F_z: torch.Tensor,              # [d, d] factor_z (Cov = F_z @ F_z^T)
        r_scale: torch.Tensor,          # [6]
        shared_var: torch.Tensor,       # [6]
        row_cov6: torch.Tensor,         # [n, 6, 6] SPD
        y_obs: torch.Tensor | None,     # [n, 6]
        y_pos_mm: torch.Tensor | None,  # [n, 3]
        p00_sup_m: torch.Tensor,        # [n, 3]
        g_dim: int = GEOMETRY_DIM,
        enforce_pos_e: bool = True,
    ) -> PhyNetSolveResultV9:
        """Clean single-pass 6D/3D site-compressed closed-form solver (zero GN loop, zero Cone-Schur)."""
        device = B_sup.device
        n = B_sup.shape[0]
        d = mu_z.shape[0]
        M = K_uq.shape[1]

        if y_obs is not None:
            k_obs = 6
            H_obs = torch.eye(6, dtype=torch.float64, device=device).expand(n, -1, -1)
            d_obs = y_obs - torch.einsum("nab,b->na", B_sup, mu_z)
            obs_cov = row_cov6
        else:
            assert y_pos_mm is not None
            k_obs = 3
            H_obs = _pos_obs_jacobian_torch(p00_sup_m)
            y_pred0 = torch.einsum("nka,nab,b->nk", H_obs, B_sup, mu_z)
            d_obs = y_pos_mm - y_pred0
            obs_cov = torch.matmul(torch.matmul(H_obs, row_cov6), H_obs.transpose(-1, -2))

        # Spectral site compression across U unique support configurations
        eye_k = torch.eye(k_obs, dtype=torch.float64, device=device)
        L_row = torch.linalg.cholesky(0.5 * (obs_cov + obs_cov.transpose(-1, -2)) + 1e-13 * eye_k[None])
        HP = torch.matmul(H_obs, torch.matmul(B_sup, F_z))
        rhs = torch.cat((H_obs, d_obs.unsqueeze(-1), HP), dim=-1)
        W = torch.linalg.solve_triangular(L_row, rhs, upper=False)
        W_R = W[:, :, :6]
        W_Z = W[:, :, 6:]

        G_site = torch.zeros((U, 6, 6), dtype=torch.float64, device=device)
        C_site = torch.zeros((U, 6, d + 1), dtype=torch.float64, device=device)
        G_site.index_add_(0, inv_idx, torch.matmul(W_R.transpose(-1, -2), W_R))
        C_site.index_add_(0, inv_idx, torch.matmul(W_R.transpose(-1, -2), W_Z))
        M_total = W_Z.reshape(-1, d + 1).T @ W_Z.reshape(-1, d + 1)

        G_site = 0.5 * (G_site + G_site.transpose(-1, -2))
        eigvals, eigvecs = torch.linalg.eigh(G_site)
        thresh = eigvals[:, -1:].clamp_min(1e-24) * 1e-10
        active = eigvals > thresh
        safe_ev = torch.where(active, eigvals.clamp_min(1e-24), torch.ones_like(eigvals))
        sqrt_ev = torch.where(active, torch.sqrt(safe_ev), torch.zeros_like(eigvals))
        inv_sqrt_ev = torch.where(active, 1.0 / torch.sqrt(safe_ev), torch.zeros_like(eigvals))

        Q_T = eigvecs.transpose(-1, -2)
        A_all = sqrt_ev.unsqueeze(-1) * Q_T
        Z_all = inv_sqrt_ev.unsqueeze(-1) * torch.matmul(Q_T, C_site)
        info_orth = M_total - torch.matmul(Z_all.transpose(-1, -2), Z_all).sum(dim=0)

        mask_flat = active.reshape(-1)
        configs = torch.arange(U, device=device).repeat_interleave(6)[mask_flat]
        root_r_base = A_all.reshape(-1, 6)[mask_flat]
        data_r = Z_all.reshape(-1, d + 1)[mask_flat]
        R_eff = len(configs)

        root_r = root_r_base * r_scale[None, :]
        K_sub = K_uu[configs][:, configs]
        prior_mat = K_sub * (root_r @ root_r.T)

        nuisance = root_r_base * torch.sqrt(shared_var)[None, :]
        same_cfg = (configs[:, None] == configs[None, :]).to(torch.float64)
        prior_mat = prior_mat + same_cfg * (nuisance @ nuisance.T)
        prior_mat = 0.5 * (prior_mat + prior_mat.T) + (1.0 + 1e-9) * torch.eye(R_eff, dtype=torch.float64, device=device)

        F_chol = torch.linalg.cholesky(prior_mat)
        white = torch.linalg.solve_triangular(F_chol, data_r, upper=False)
        info_gp = white.T @ white
        info = info_orth + info_gp

        eye_d = torch.eye(d, dtype=torch.float64, device=device)
        prec = 0.5 * (info[1:, 1:] + info[1:, 1:].T) + eye_d
        L_prec = torch.linalg.cholesky(prec + 1e-10 * eye_d)
        inv_root = torch.linalg.solve_triangular(L_prec, eye_d, upper=False)
        u_map = inv_root.T @ (inv_root @ info[1:, 0])
        z_raw = mu_z + F_z @ u_map

        # Physical non-negativity on compliance dimensions with exact conditional u_G|u_E rebalance
        if enforce_pos_e and d > g_dim:
            tau_pos = 1e-3
            z_e_pos = F.softplus(z_raw[g_dim:] / tau_pos) * tau_pos
            dz_e = z_e_pos - mu_z[g_dim:]
            u_e = torch.linalg.solve_triangular(
                F_z[g_dim:, g_dim:], dz_e.unsqueeze(-1), upper=False
            ).squeeze(-1)
            du_e = u_e - u_map[g_dim:]
            eye_g = torch.eye(g_dim, dtype=torch.float64, device=device)
            u_g = u_map[:g_dim] - torch.linalg.solve(
                prec[:g_dim, :g_dim] + 1e-10 * eye_g,
                torch.matmul(prec[:g_dim, g_dim:], du_e.unsqueeze(-1)),
            ).squeeze(-1)
            u_eff = torch.cat((u_g, u_e), dim=0)
            z_map = mu_z + F_z @ u_eff
        else:
            z_map = z_raw
            u_eff = u_map

        cross = K_uq[configs, :, None] * root_r[:, None, :]  # [R_eff, M, 6]
        red = torch.linalg.solve_triangular(F_chol, cross.reshape(R_eff, M * 6), upper=False).reshape(R_eff, M, 6)
        products = (white.T @ red.reshape(R_eff, M * 6)).reshape(d + 1, M, 6)
        r_mean_norm = products[0] - torch.einsum("d,dma->ma", u_eff, products[1:])
        r_mean = r_mean_norm * r_scale[None, :]
        gp_u_sens = products[1:] * r_scale[None, None, :]

        # Single-pass Cochran residual variance calibration (0 extra inversions)
        with torch.no_grad():
            nu0 = self.nu0_cochran
            resid_w = white[:, 0] - white[:, 1:] @ u_eff
            prec_inv = inv_root.T @ inv_root
            tr_gp = torch.einsum("ij,ji->", prec_inv, info_gp[1:, 1:])
            p_n2 = (root_r_base[:, :3] ** 2).sum(dim=-1)
            r_n2 = (root_r_base[:, 3:] ** 2).sum(dim=-1) * 1e6
            w_pos = p_n2 / (p_n2 + r_n2 + 1e-24)
            w_rot = 1.0 - w_pos
            frac_df = torch.clamp(1.0 - tr_gp / max(float(R_eff), 1.0), min=0.10)

            ss_p = (w_pos * (resid_w ** 2)).sum()
            df_p = (w_pos.sum() * frac_df).clamp_min(1.0)
            g2_gp_p = torch.clamp((nu0 + ss_p) / (nu0 + df_p), 0.75, 400.0)

            if k_obs == 6 and bool(w_rot.sum() > 1.0):
                ss_r = (w_rot * (resid_w ** 2)).sum()
                df_r = (w_rot.sum() * frac_df).clamp_min(1.0)
                g2_gp_r = torch.clamp((nu0 + ss_r) / (nu0 + df_r), 0.75, 400.0)
            else:
                g2_gp_r = torch.clamp(g2_gp_p, 0.90, 400.0)

            u1 = torch.cat((torch.ones(1, dtype=torch.float64, device=device), -u_eff))
            ss_w = torch.clamp(u1 @ info_orth @ u1, min=0.0)
            df_w = max(float(k_obs * n) - float(R_eff), 0.0)
            if df_w >= 6.0:
                if k_obs == 6:
                    g2_c_p = torch.clamp((nu0 + 0.5 * ss_w) / (nu0 + 0.5 * df_w), 0.75, 400.0)
                    g2_c_r = g2_c_p
                else:
                    g2_c_p = torch.clamp((nu0 + ss_w) / (nu0 + df_w), 0.75, 400.0)
                    g2_c_r = torch.clamp(g2_c_p, 0.90, 400.0)
            else:
                g2_c_p, g2_c_r = g2_gp_p, g2_gp_r

            gamma_gp = torch.sqrt(torch.stack((g2_gp_p, g2_gp_r))).repeat_interleave(3)
            gamma_cond = torch.sqrt(torch.stack((g2_c_p, g2_c_r))).repeat_interleave(3)

        P_qry = torch.matmul(B_qry, F_z)
        g_hat = torch.einsum("qab,b->qa", B_qry[:, :, :g_dim], z_map[:g_dim])
        e_hat = (
            torch.einsum("qab,b->qa", B_qry[:, :, g_dim:], z_map[g_dim:])
            if d > g_dim
            else torch.zeros_like(g_hat)
        )
        return PhyNetSolveResultV9(
            z_map=z_map,
            g_hat=g_hat,
            e_hat=e_hat,
            r_mean=r_mean,
            reduction=red,
            gp_u_sens=gp_u_sens,
            inv_root=inv_root,
            P_qry=P_qry,
            r_scale=r_scale,
            gamma_gp=gamma_gp,
            gamma_cond=gamma_cond,
            K_qq=K_qq,
        )

    def _assemble_pred_cov(
        self,
        res: PhyNetSolveResultV9,
        qry_cfg_inv: torch.Tensor,
        rep_cov_qry_cfg: torch.Tensor,
        disc_var_diag: torch.Tensor,
        b_unit_qry: torch.Tensor | None = None,
        noload_row_sd: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s = res.r_scale
        red_m = res.reduction.permute(1, 0, 2)  # [M_cfg, R_eff, 6]
        red_cov = torch.matmul(red_m.transpose(-1, -2), red_m)
        eye6 = torch.eye(6, dtype=torch.float64, device=self.device).unsqueeze(0)
        gp_cov_cfg = (eye6 - red_cov) * (s[None, :, None] * s[None, None, :])

        p_qry_T = res.P_qry.transpose(-1, -2)                        # [Q_rows, d, 6]
        gp_sens_cond = res.gp_u_sens.permute(1, 0, 2)[qry_cfg_inv]   # [Q_rows, d, 6]
        j_epi = torch.matmul(res.inv_root.unsqueeze(0), p_qry_T - gp_sens_cond)
        epi_cov_cond = torch.matmul(j_epi.transpose(-1, -2), j_epi)

        disc_mult = torch.exp(torch.clamp(self.log_qry_disc_mult, -2.5, 2.0)).repeat_interleave(3)
        disc_mat = torch.diag(disc_var_diag * disc_mult)[None, :, :]

        g_gp = res.gamma_gp
        g_cd = res.gamma_cond
        struct_cov = (gp_cov_cfg[qry_cfg_inv] + epi_cov_cond) * (g_gp[None, :, None] * g_gp[None, None, :])
        cond_cov = (rep_cov_qry_cfg[qry_cfg_inv] + disc_mat) * (g_cd[None, :, None] * g_cd[None, None, :])
        total_cov = struct_cov + cond_cov

        if b_unit_qry is not None and noload_row_sd is not None:
            b_sd_q = b_unit_qry * noload_row_sd[None, None, :]
            total_cov = total_cov + torch.matmul(b_sd_q, b_sd_q.transpose(-1, -2))

        total_cov = 0.5 * (total_cov + total_cov.transpose(-1, -2))
        vals, vecs = torch.linalg.eigh(total_cov)
        spd_cov = torch.matmul(vecs * torch.clamp(vals, min=1e-9).unsqueeze(-2), vecs.transpose(-1, -2))
        return spd_cov, j_epi * g_gp[None, None, :]

    def forward_episode(
        self,
        *,
        robot: Robot,
        q_sup: np.ndarray,
        q_qry: np.ndarray,
        q_qry_unique: np.ndarray,
        qry_cfg_inv: np.ndarray,
        p00_sup_m: np.ndarray,
        p00_qry_u_m: np.ndarray,
        mf_all: MechanicalFeaturesV9,
        y_obs: np.ndarray | None = None,
        y_pos_mm: np.ndarray | None = None,
        bt_all: np.ndarray | None = None,
        j_tcp_sup_u: np.ndarray | None = None,
        m_map_sup_u: np.ndarray | None = None,
        j_tcp_qry_u: np.ndarray | None = None,
        m_map_qry_u: np.ndarray | None = None,
        include_latent_load_noise: bool = True,
        need_k_qq: bool = False,
        g_only: bool = False,
    ) -> tuple[PhyNetSolveResultV9, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unified differentiable forward pass returning (solve_res, pred_cov_cond, rep_cov_qry_cfg, prior_mu_z)."""
        n = len(q_sup)
        if robot.limits is not None:
            span_np = np.ptp(np.asarray(robot.limits, dtype=np.float64), axis=1)
            if not np.all(span_np > 1e-6):
                span_np = np.full(6, 2.0 * np.pi, dtype=np.float64)
        else:
            span_np = np.full(6, 2.0 * np.pi, dtype=np.float64)

        u_q_sup, inv_np = np.unique(q_sup, axis=0, return_inverse=True)
        U = len(u_q_sup)
        M = len(q_qry_unique)

        q_sup_u_t = self._to_t(u_q_sup)
        q_qry_u_t = self._to_t(q_qry_unique)
        x_sup_u_t = self._to_t(u_q_sup / span_np[None, :])
        x_qry_u_t = self._to_t(q_qry_unique / span_np[None, :])
        inv_t = torch.as_tensor(inv_np, dtype=torch.long, device=self.device)
        q_inv_t = torch.as_tensor(qry_cfg_inv, dtype=torch.long, device=self.device)
        p00_sup_t = self._to_t(p00_sup_m)
        p00_qry_u_t = self._to_t(p00_qry_u_m)
        y_obs_t = None if y_obs is None else self._to_t(y_obs)
        y_pos_t = None if y_pos_mm is None else self._to_t(y_pos_mm)

        disable_dkl = (self.ablation == "ab_no_harmonic_dkl")
        linear_comp = (self.ablation == "ab_no_neural_compliance")

        # Minimal chainless fallback (12-D analytical Base+Tip + Deep Kernel; zero idle 256-D MLP!)
        if mf_all.mode == "none":
            assert bt_all is not None
            bt_t = self._to_t(bt_all)
            sd_bt = torch.exp(torch.clamp(self.log_chainless_bt_sd, -4.0, 3.0)).repeat_interleave(3)
            mu_z = torch.zeros(BASE_TIP_DIM, dtype=torch.float64, device=self.device)
            F_z = torch.diag(sd_bt)
            r_scale = self.r_mean_sd_anchor * torch.exp(torch.clamp(self.log_chainless_r_mult, -0.7, 1.5)).repeat_interleave(3)
            noise_var = torch.exp(torch.clamp(self.log_chainless_noise, -12.0, 2.0)).repeat_interleave(3) ** 2
            row_cov6 = torch.diag(noise_var)[None, :, :].expand(n, -1, -1)

            z_sup_dk = None if disable_dkl else self.deep_kernel.encode_features(q_sup_u_t, x_sup_u_t, None)
            z_qry_dk = None if disable_dkl else self.deep_kernel.encode_features(q_qry_u_t, x_qry_u_t, None)
            K_uu = self.deep_kernel.compute_kernel(
                q_sup_u_t, x_sup_u_t, z_sup_dk, q_sup_u_t, x_sup_u_t, z_sup_dk,
                self.r_length_anchor, None, None, same=True, disable_dkl=disable_dkl,
            )
            K_uq = self.deep_kernel.compute_kernel(
                q_sup_u_t, x_sup_u_t, z_sup_dk, q_qry_u_t, x_qry_u_t, z_qry_dk,
                self.r_length_anchor, None, None, same=False, disable_dkl=disable_dkl,
            )
            K_qq = (
                self.deep_kernel.compute_kernel(
                    q_qry_u_t, x_qry_u_t, z_qry_dk, q_qry_u_t, x_qry_u_t, z_qry_dk,
                    self.r_length_anchor, None, None, same=True, disable_dkl=disable_dkl,
                )
                if need_k_qq else None
            )
            res = self._solve_single_pass(
                B_sup=bt_t[:n], B_qry=bt_t[n:], K_uu=K_uu, K_uq=K_uq, K_qq=K_qq,
                inv_idx=inv_t, U=U, mu_z=mu_z, F_z=F_z, r_scale=r_scale,
                shared_var=0.25 * noise_var, row_cov6=row_cov6,
                y_obs=y_obs_t, y_pos_mm=y_pos_t, p00_sup_m=p00_sup_t,
                g_dim=BASE_TIP_DIM, enforce_pos_e=False,
            )
            rep_cov_q = self._eval_aleatoric_rep_cov(
                None, None, None, None, None, None, None, 1.0, M, chainless=True
            )
            pred_cov_cond, _ = self._assemble_pred_cov(res, q_inv_t, rep_cov_q, noise_var)
            return res, pred_cov_cond, rep_cov_q, mu_z

        # Known-Chain Physics-Informed Neural Inference ('full', 'no_orientation', 'no_load')
        nodes_np, edges_np = extract_robot_graph(robot)
        nodes_t = self._to_t(nodes_np, dtype=torch.float32)
        edges_t = self._to_t(edges_np, dtype=torch.float32)
        h_graph = self.hyperprior.encode_graph(nodes_t, edges_t)  # [8, H] float32
        h_joints = h_graph[1:7]                                   # [6, H]
        g_pool = torch.cat((h_graph[0], h_joints.mean(0), h_joints.amax(0), h_graph[7]), dim=-1)  # [4*H]

        is_noload = (mf_all.mode == "no_load")
        raw_prior = self.hyperprior(
            nodes_t, edges_t, self.r_mean_sd_anchor, self.r_length_anchor, no_load=is_noload
        )

        tau_3d_t = self._to_t(mf_all.tau_3d)
        S_3d_t = self._to_t(mf_all.S_3d)
        B_G_t = self._to_t(mf_all.B_G)

        if self.ablation != "ab_no_context_mastering":
            ctx_emb = self.context_encoder(
                y_obs=y_obs_t,
                y_pos_mm=y_pos_t,
                p00_sup_m=p00_sup_t,
                tau_drive_sup=tau_3d_t[:n, :, 0],
                arm_length_m=mf_all.arm_length_m,
                has_explicit_load=(not is_noload),
            )
        else:
            ctx_emb = None

        # Lookup self-weight drive torque on unique support & unique query configs (strictly separated!)
        u_all_q = np.unique(np.vstack((q_sup, q_qry)), axis=0)
        u_lut = {row.tobytes(): i for i, row in enumerate(u_all_q)}
        sup_u_ids = [u_lut[row.tobytes()] for row in u_q_sup]
        qry_u_ids = [u_lut[row.tobytes()] for row in q_qry_unique]
        tau_self_sup_u_t = (
            self._to_t(mf_all.tau_self_drive_u[sup_u_ids]) if mf_all.tau_self_drive_u is not None else None
        )
        tau_self_qry_u_t = (
            self._to_t(mf_all.tau_self_drive_u[qry_u_ids]) if mf_all.tau_self_drive_u is not None else None
        )

        E_dq0_t = self._to_t(mf_all.E_dq0) if mf_all.E_dq0 is not None else None
        if mf_all.tau_self_ref is not None and tau_self_sup_u_t is not None:
            tau_ref_t = 0.5 * self._to_t(mf_all.tau_self_ref) + 0.5 * tau_self_sup_u_t.mean(dim=0)
        elif mf_all.tau_self_ref is not None:
            tau_ref_t = self._to_t(mf_all.tau_self_ref)
        else:
            tau_ref_t = None
        prior = self._build_context_adapted_prior(
            raw_prior, g_pool, ctx_emb, E_dq0_t, tau_ref_t, no_load=is_noload
        )

        # 3D-Moment Odd-Symmetric Neural Compliance Basis
        b_e_main, tau_0 = self.compliance_op(h_joints, S_3d_t, tau_3d_t, linear_only=linear_comp)
        if is_noload and mf_all.tau_unit_3d is not None:
            tau_u3_t = self._to_t(mf_all.tau_unit_3d)
            b_e_unit, _ = self.compliance_op(h_joints, S_3d_t, tau_u3_t, linear_only=linear_comp)
            B_all = torch.cat((B_G_t, b_e_main, b_e_unit), dim=-1)  # [N, 6, 54]
        else:
            b_e_unit = None
            B_all = torch.cat((B_G_t, b_e_main), dim=-1)            # [N, 6, 48]

        mu_z = prior["mu_z"]
        F_z = prior["factor_z"]
        if g_only:
            mu_z = mu_z.clone()
            mu_z[GEOMETRY_DIM:] = 0.0
            F_z = F_z.clone()
            F_z[GEOMETRY_DIM:, :] = 0.0
            F_z[:, GEOMETRY_DIM:] = 0.0
            F_z[GEOMETRY_DIM:, GEOMETRY_DIM:] = 1e-6 * torch.eye(
                len(mu_z) - GEOMETRY_DIM, dtype=torch.float64, device=self.device
            )
            B_all = B_all.clone()
            B_all[:, :, GEOMETRY_DIM:] = 0.0

        # Adjoint-Anisotropic Aleatoric Repeatability on both Support & Query
        if j_tcp_sup_u is None or m_map_sup_u is None:
            jm_s = compute_tcp_jacobian_and_map(robot, u_q_sup)
            if jm_s is not None:
                j_tcp_sup_u, m_map_sup_u = jm_s
        if j_tcp_qry_u is None or m_map_qry_u is None:
            jm_q = compute_tcp_jacobian_and_map(robot, q_qry_unique)
            if jm_q is not None:
                j_tcp_qry_u, m_map_qry_u = jm_q

        # Extract unique support p00
        first_sup_occ = np.zeros(U, dtype=int)
        for r_i in range(n - 1, -1, -1):
            first_sup_occ[inv_np[r_i]] = r_i
        p00_sup_u_t = p00_sup_t[torch.as_tensor(first_sup_occ, dtype=torch.long, device=self.device)]

        rep_cov_sup_u = self._eval_aleatoric_rep_cov(
            h_joints, g_pool,
            None if j_tcp_sup_u is None else self._to_t(j_tcp_sup_u),
            None if m_map_sup_u is None else self._to_t(m_map_sup_u),
            p00_sup_u_t, tau_self_sup_u_t, tau_0, mf_all.arm_length_m, U, chainless=False,
        )
        rep_cov_qry_cfg = self._eval_aleatoric_rep_cov(
            h_joints, g_pool,
            None if j_tcp_qry_u is None else self._to_t(j_tcp_qry_u),
            None if m_map_qry_u is None else self._to_t(m_map_qry_u),
            p00_qry_u_t, tau_self_qry_u_t, tau_0, mf_all.arm_length_m, M, chainless=False,
        )

        row_cov6 = rep_cov_sup_u[inv_t] + torch.diag(prior["row_var"])[None, :, :]
        use_lat_load = bool(include_latent_load_noise and is_noload and not g_only and b_e_unit is not None)
        if use_lat_load and prior.get("noload_row_sd") is not None:
            b_sd_s = b_e_unit[:n] * prior["noload_row_sd"][None, None, :]
            row_cov6 = row_cov6 + torch.matmul(b_sd_s, b_sd_s.transpose(-1, -2))

        # Harmonic-Kinematic Deep Kernel matrices
        z_sup_dk = None if disable_dkl else self.deep_kernel.encode_features(q_sup_u_t, x_sup_u_t, g_pool)
        z_qry_dk = None if disable_dkl else self.deep_kernel.encode_features(q_qry_u_t, x_qry_u_t, g_pool)
        r_len = prior["r_length"]

        K_uu = self.deep_kernel.compute_kernel(
            q_sup_u_t, x_sup_u_t, z_sup_dk, q_sup_u_t, x_sup_u_t, z_sup_dk,
            r_len, g_pool, h_joints, same=True, disable_dkl=disable_dkl,
        )
        K_uq = self.deep_kernel.compute_kernel(
            q_sup_u_t, x_sup_u_t, z_sup_dk, q_qry_u_t, x_qry_u_t, z_qry_dk,
            r_len, g_pool, h_joints, same=False, disable_dkl=disable_dkl,
        )
        K_qq = (
            self.deep_kernel.compute_kernel(
                q_qry_u_t, x_qry_u_t, z_qry_dk, q_qry_u_t, x_qry_u_t, z_qry_dk,
                r_len, g_pool, h_joints, same=True, disable_dkl=disable_dkl,
            )
            if need_k_qq else None
        )

        res = self._solve_single_pass(
            B_sup=B_all[:n],
            B_qry=B_all[n:],
            K_uu=K_uu,
            K_uq=K_uq,
            K_qq=K_qq,
            inv_idx=inv_t,
            U=U,
            mu_z=mu_z,
            F_z=F_z,
            r_scale=prior["r_scale"],
            shared_var=prior["shared_var"],
            row_cov6=row_cov6,
            y_obs=y_obs_t,
            y_pos_mm=y_pos_t,
            p00_sup_m=p00_sup_t,
            g_dim=GEOMETRY_DIM,
            enforce_pos_e=(not g_only),
        )

        disc_diag = prior["shared_var"] + prior["row_var"]
        bu_q = b_e_unit[n:] if use_lat_load else None
        pred_cov_cond, _ = self._assemble_pred_cov(
            res, q_inv_t, rep_cov_qry_cfg, disc_diag,
            b_unit_qry=bu_q, noload_row_sd=prior.get("noload_row_sd") if use_lat_load else None,
        )
        return res, pred_cov_cond, rep_cov_qry_cfg, mu_z

    def save_checkpoint(self, path: Path, extra: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_type": "PhyNetGERv9",
            "version": "9.0.0",
            "config": self.config,
            "graph_stats": self.graph_stats,
            "anchors": {k: v.tolist() for k, v in self._anchors.items()},
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "extra": extra or {},
        }, path)

    @classmethod
    def load_checkpoint(cls, path: Path, device: str | torch.device = "cpu") -> "PhyNetGERv9":
        p = torch.load(Path(path), map_location="cpu", weights_only=False)
        if p.get("model_type") != "PhyNetGERv9":
            raise ValueError(f"Expected PhyNetGERv9 checkpoint, got {p.get('model_type')!r}")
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


class PhyNetPredictorV9:
    """UnifiedRequestV6 -> PredictionV9 zero-shot inference adapter."""

    def __init__(
        self,
        model: PhyNetGERv9,
        *,
        include_latent_load_noise: bool = True,
        g_only: bool = False,
    ):
        self.model = model
        self.model.eval()
        self.include_latent_load_noise = bool(include_latent_load_noise)
        self.g_only = bool(g_only)
        self.last_rep_cov: np.ndarray | None = None
        self.last_prior_mu_z: np.ndarray | None = None
        self.last_post_z_map: np.ndarray | None = None

    @torch.inference_mode()
    def __call__(self, req: UnifiedRequestV6) -> PredictionV9:
        rows_all = list(req.support) + list(req.query)
        n = len(req.support)
        q_all = np.stack([r.q for r in rows_all])
        q_sup = q_all[:n]
        q_qry = q_all[n:]
        tcp_all = np.stack([r.tcp for r in rows_all])
        p00_sup_m = tcp_all[:n, :3, 3]

        # Extract nominal TCP position at each unique query configuration
        first_qry_row = np.array([int(np.flatnonzero(req.indices == c)[0]) for c in range(len(req.query_q))], dtype=int)
        p00_qry_u_m = tcp_all[n + first_qry_row, :3, 3]

        has_load = all(r.mass is not None and r.com is not None for r in rows_all)
        has_rot = all(obs.orientation is not None for obs in req.observations)
        mass_all = np.array([float(r.mass) for r in rows_all]) if has_load else None
        com_all = np.stack([r.com for r in rows_all]) if has_load else None

        mf_all = extract_mechanical_features_v9(req.robot, q_all, mass_all, com_all)
        bt_all = base_tip_basis(tcp_all) if mf_all.mode == "none" else None

        if has_rot:
            y_obs = np.empty((n, 6), dtype=np.float64)
            for i, (obs, row) in enumerate(zip(req.observations, req.support, strict=True)):
                T_obs = np.eye(4, dtype=np.float64)
                T_obs[:3, :3] = obs.orientation
                T_obs[:3, 3] = obs.position
                y_obs[i] = chart_log(T_obs @ np.linalg.inv(row.tcp))
            y_pos_mm = None
        else:
            y_obs = None
            y_pos_mm = np.stack([
                1000.0 * (obs.position - row.tcp[:3, 3])
                for obs, row in zip(req.observations, req.support, strict=True)
            ])

        res, pred_cov_t, rep_cov_t, prior_mu_t = self.model.forward_episode(
            robot=req.robot,
            q_sup=q_sup,
            q_qry=q_qry,
            q_qry_unique=req.query_q,
            qry_cfg_inv=req.indices,
            p00_sup_m=p00_sup_m,
            p00_qry_u_m=p00_qry_u_m,
            mf_all=mf_all,
            y_obs=y_obs,
            y_pos_mm=y_pos_mm,
            bt_all=bt_all,
            include_latent_load_noise=self.include_latent_load_noise,
            need_k_qq=True,
            g_only=self.g_only,
        )

        g_hat = res.g_hat.cpu().numpy()
        e_hat = res.e_hat.cpu().numpy()
        r_mean = res.r_mean.cpu().numpy()
        pred_cov_cond = pred_cov_t.cpu().numpy()
        rep_cov = rep_cov_t.cpu().numpy()
        self.last_rep_cov = rep_cov
        self.last_prior_mu_z = prior_mu_t.cpu().numpy()
        self.last_post_z_map = res.z_map.cpu().numpy()

        assert res.K_qq is not None
        k_qq_np = res.K_qq.cpu().numpy()
        r_scale_cal = (res.r_scale * res.gamma_gp).cpu().numpy()
        red_np = res.reduction.cpu().numpy()
        p_qry_T = res.P_qry.transpose(-1, -2)
        gp_sens_cond = res.gp_u_sens.permute(1, 0, 2)[torch.as_tensor(req.indices, dtype=torch.long, device=res.P_qry.device)]
        j_epi_np = (torch.matmul(res.inv_root.unsqueeze(0), p_qry_T - gp_sens_cond) * res.gamma_gp[None, None, :]).cpu().numpy()

        def block_cov_fn(blk: np.ndarray, rows_blk: np.ndarray | None = None) -> np.ndarray:
            blk = np.asarray(blk, dtype=int)
            b = len(blk)
            if rows_blk is None:
                rows_blk = np.array([int(np.flatnonzero(req.indices == c)[0]) for c in blk], dtype=int)
            else:
                rows_blk = np.asarray(rows_blk, dtype=int)

            k_bb = k_qq_np[np.ix_(blk, blk)]
            cov = np.zeros((6 * b, 6 * b), dtype=np.float64)
            for a in range(6):
                cov[a::6, a::6] = (r_scale_cal[a] ** 2) * k_bb

            rb = (red_np[:, blk, :] * r_scale_cal[None, None, :]).reshape(red_np.shape[0], 6 * b)
            cov -= rb.T @ rb

            j_blk = j_epi_np[rows_blk].transpose(1, 0, 2).reshape(j_epi_np.shape[1], 6 * b)
            cov += j_blk.T @ j_blk

            for idx_i, r_idx in enumerate(rows_blk):
                sl = slice(6 * idx_i, 6 * idx_i + 6)
                cov[sl, sl] = pred_cov_cond[r_idx]

            cov = 0.5 * (cov + cov.T)
            vals, vecs = np.linalg.eigh(cov)
            return (vecs * np.maximum(vals, 1e-9)) @ vecs.T

        return PredictionV9(
            g_hat=g_hat,
            e_hat=e_hat,
            y_hat=g_hat + e_hat + r_mean[req.indices],
            config_indices=req.indices.copy(),
            r_mean=r_mean,
            pred_cov=pred_cov_cond,
            rep_cov=rep_cov,
            block_covariance_fn=block_cov_fn,
        )
