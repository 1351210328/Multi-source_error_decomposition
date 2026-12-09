"""Module 2b: Hybrid Analytical Base/Tip + Neural Linear-GP Basis for no_physical & native views.

Even when nominal_chain is completely hidden, nominal_tcp_pose_m (R_00, p_00) is public:
- Base frame 6-DoF perturbation basis B_base is exact: [I_3, 0; 0, 1e-3 I_3].
- Tip/flange 6-DoF perturbation basis B_tip is exact: [R_00, skew(p_00) R_00; 0, 1e-3 R_00].
Together they recover 12 exact physical geometric DoFs zero-shot, augmented by a GPU float32
neural basis network for internal joint kinematics and payload-linear elasticity.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn

from docs.geu_v5.geu_v5.physics import skew

BASE_TIP_DIM = 12
NEURAL_G_DIM = 18   # 12 exact + 18 neural = 30 geometric basis dims
NEURAL_E_SELF_DIM = 6
NEURAL_E_LOAD_DIM = 6
NOPHYS_G_DIM = BASE_TIP_DIM + NEURAL_G_DIM             # 30
NOPHYS_E_DIM = NEURAL_E_SELF_DIM + NEURAL_E_LOAD_DIM   # 12 (total 42)
NATIVE_E_DIM = NEURAL_E_SELF_DIM                       # 6  (total 36)


def base_tip_basis(nominal_tcp: np.ndarray) -> np.ndarray:
    """Exact 12-dim left-trivialized Base (6) + Tip/Flange (6) basis from public nominal_tcp_pose_m.

    nominal_tcp: [N, 4, 4] (metres) -> returns [N, 6, 12] in (mm, rad) spatial chart units.
    """
    tcp = np.asarray(nominal_tcp, dtype=np.float64)
    N = len(tcp)
    R = tcp[:, :3, :3]   # [N, 3, 3]
    p = tcp[:, :3, 3]    # [N, 3] in metres

    out = np.zeros((N, 6, BASE_TIP_DIM), dtype=np.float64)
    # Base 6-DoF: translation (m -> mm scale 1.0) & rotation (mrad -> rad scale 1e-3)
    eye3 = np.eye(3, dtype=np.float64)
    out[:, :3, 0:3] = eye3[None]
    out[:, 3:, 3:6] = 1e-3 * eye3[None]
    # Tip 6-DoF: R_00 translation, skew(p_00) @ R_00 lever arm, 1e-3 * R_00 rotation
    out[:, :3, 6:9] = R
    out[:, :3, 9:12] = skew(p) @ R
    out[:, 3:, 9:12] = 1e-3 * R
    return out


def extract_chainless_features(
    q: np.ndarray,
    nominal_tcp: np.ndarray,
    mass: np.ndarray | None = None,
    com: np.ndarray | None = None,
    payload_rating: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly query-independent public row features (zero transductive leakage).

    Returns
    -------
    row_x : [N, 35] float32 features
    load_scale : [N, 1] float32 dimensionless payload multiplier (0 when hidden)
    """
    q = np.asarray(q, dtype=np.float32)
    tcp = np.asarray(nominal_tcp, dtype=np.float32)
    N = len(q)
    R = tcp[:, :3, :3].reshape(N, 9)
    p = tcp[:, :3, 3]                              # metres
    p_norm = np.linalg.norm(p, axis=-1, keepdims=True)
    sin_q = np.sin(q)
    cos_q = np.cos(q)
    # Base kinematics features: 6 + 6 + 6 + 9 + 3 + 1 = 31 dims
    # Payload features: 4 dims ([mass_norm, com_x, com_y, com_z] * mask)
    has_load = (
        mass is not None
        and com is not None
        and np.isfinite(mass).all()
        and np.isfinite(com).all()
    )
    if has_load:
        m_arr = np.asarray(mass, dtype=np.float32).reshape(N, 1)
        c_arr = np.asarray(com, dtype=np.float32).reshape(N, 3)
        denom = float(payload_rating) if (payload_rating is not None and payload_rating > 0) else 25.0
        m_norm = m_arr / max(denom, 1.0)
        load_block = np.concatenate((m_norm, c_arr), axis=-1)
        load_scale = m_norm
    else:
        load_block = np.zeros((N, 4), dtype=np.float32)
        load_scale = np.zeros((N, 1), dtype=np.float32)

    row_x = np.concatenate((q / math.pi, sin_q, cos_q, R, p, p_norm, load_block), axis=-1)
    return row_x.astype(np.float32, copy=False), load_scale.astype(np.float32, copy=False)


class NeuralLinearBasis(nn.Module):
    """GPU float32 neural basis generator for no_physical and native views."""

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
        # Predict 6 x NEURAL_G_DIM geometric basis (scaled to mm / rad chart units!)
        self.g_head = nn.Linear(width, 6 * NEURAL_G_DIM)
        # Predict 6 x NEURAL_E_SELF_DIM self-weight elastic basis
        self.e_self_head = nn.Linear(width, 6 * NEURAL_E_SELF_DIM)
        # Predict 6 x NEURAL_E_LOAD_DIM payload-linear elastic basis (multiplied by load_scale!)
        self.e_load_head = nn.Linear(width, 6 * NEURAL_E_LOAD_DIM)

        # Learned priors & noise floors for no_physical and native
        # Prior stds: [base_t(3), base_r(3), tip_t(3), tip_r(3), neural_g(18)]
        self.log_sd_bt = nn.Parameter(torch.tensor([math.log(2.5), math.log(0.6), math.log(2.5), math.log(0.6)], dtype=torch.float64))
        self.log_sd_ng = nn.Parameter(torch.full((NEURAL_G_DIM,), math.log(1.0), dtype=torch.float64))
        self.log_sd_es = nn.Parameter(torch.full((NEURAL_E_SELF_DIM,), math.log(1.0), dtype=torch.float64))
        self.log_sd_el = nn.Parameter(torch.full((NEURAL_E_LOAD_DIM,), math.log(1.0), dtype=torch.float64))

        self.mu_es = nn.Parameter(torch.zeros(NEURAL_E_SELF_DIM, dtype=torch.float64))
        self.mu_el = nn.Parameter(torch.zeros(NEURAL_E_LOAD_DIM, dtype=torch.float64))

        # Discrepancy & R scale calibration for chainless views (trans, rot)
        # Account for finite neural basis mismatch (~0.65 mm smooth shared discrepancy)
        self.nophys_r_logmult = nn.Parameter(torch.tensor([math.log(1.35), math.log(1.25)], dtype=torch.float64))
        self.native_r_logmult = nn.Parameter(torch.tensor([math.log(1.30), math.log(1.25)], dtype=torch.float64))
        self.nophys_shared_logsd = nn.Parameter(torch.tensor([math.log(0.65), math.log(3e-4)], dtype=torch.float64))
        self.nophys_row_logsd = nn.Parameter(torch.tensor([math.log(0.25), math.log(1e-4)], dtype=torch.float64))
        self.native_shared_logsd = nn.Parameter(torch.tensor([math.log(0.65), math.log(3e-4)], dtype=torch.float64))
        self.native_row_logsd = nn.Parameter(torch.tensor([math.log(0.75), math.log(3.5e-4)], dtype=torch.float64))

        # Unit scaling vector matching (mm, rad) chart magnitude (~1.0 mm trans, ~1e-3 rad rot)
        self.register_buffer("chart_unit", torch.tensor([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3], dtype=torch.float32))

        # Small init on neural heads so exact Base+Tip analytical basis leads cleanly at Epoch 0
        for head in (self.g_head, self.e_self_head, self.e_load_head):
            nn.init.normal_(head.weight, std=0.02)
            nn.init.zeros_(head.bias)

    def forward(
        self,
        row_x: torch.Tensor,         # [N, 35] float32
        load_scale: torch.Tensor,    # [N, 1] float32
        bt_basis: torch.Tensor,      # [N, 6, 12] float64
        a2_sd: torch.Tensor,         # [6] float64
        k1_len: torch.Tensor,        # [6] float64
        kappa: torch.Tensor,         # [2] float64
        eb_strength: torch.Tensor,   # [2] float64
        *,
        native: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Generate combined physics+neural basis [N, 6, d] (float64) and prior dict."""
        h = self.encoder(row_x)  # [N, W] float32
        N = h.shape[0]
        unit = self.chart_unit[None, :, None]  # [1, 6, 1]

        phi_g = (torch.tanh(self.g_head(h).view(N, 6, NEURAL_G_DIM)) * unit).to(torch.float64)
        phi_es = (torch.tanh(self.e_self_head(h).view(N, 6, NEURAL_E_SELF_DIM)) * unit).to(torch.float64)

        if not native:
            # Payload-linear elastic basis: explicitly multiplies by load_scale [N, 1, 1]
            phi_el = (
                torch.tanh(self.e_load_head(h).view(N, 6, NEURAL_E_LOAD_DIM))
                * unit
                * load_scale[:, :, None]
            ).to(torch.float64)
            design = torch.cat((bt_basis, phi_g, phi_es, phi_el), dim=-1)  # [N, 6, 42]
            sd_bt = torch.exp(torch.clamp(self.log_sd_bt, -4.0, 3.0)).repeat_interleave(3)
            sd_g = torch.cat((sd_bt, torch.exp(torch.clamp(self.log_sd_ng, -4.0, 3.0))), dim=0)
            sd_e = torch.cat((
                torch.exp(torch.clamp(self.log_sd_es, -4.0, 3.0)),
                torch.exp(torch.clamp(self.log_sd_el, -4.0, 3.0)),
            ), dim=0)
            mu_z = torch.cat((torch.zeros(NOPHYS_G_DIM, dtype=torch.float64, device=bt_basis.device), self.mu_es, self.mu_el), dim=0)
            chol_z = torch.diag(torch.cat((sd_g, sd_e), dim=0))
            r_scale = a2_sd * torch.exp(torch.clamp(self.nophys_r_logmult, -0.7, 1.4)).repeat_interleave(3)
            shared_var = torch.exp(torch.clamp(self.nophys_shared_logsd, -12.0, 2.0)).repeat_interleave(3) ** 2
            row_var = torch.exp(torch.clamp(self.nophys_row_logsd, -12.0, 2.0)).repeat_interleave(3) ** 2
        else:
            design = torch.cat((bt_basis, phi_g, phi_es), dim=-1)          # [N, 6, 36]
            sd_bt = torch.exp(torch.clamp(self.log_sd_bt, -4.0, 3.0)).repeat_interleave(3)
            sd_g = torch.cat((sd_bt, torch.exp(torch.clamp(self.log_sd_ng, -4.0, 3.0))), dim=0)
            sd_e = torch.exp(torch.clamp(self.log_sd_es, -4.0, 3.0))
            mu_z = torch.cat((torch.zeros(NOPHYS_G_DIM, dtype=torch.float64, device=bt_basis.device), self.mu_es), dim=0)
            chol_z = torch.diag(torch.cat((sd_g, sd_e), dim=0))
            r_scale = a2_sd * torch.exp(torch.clamp(self.native_r_logmult, -0.7, 1.4)).repeat_interleave(3)
            shared_var = torch.exp(torch.clamp(self.native_shared_logsd, -12.0, 2.0)).repeat_interleave(3) ** 2
            row_var = torch.exp(torch.clamp(self.native_row_logsd, -12.0, 2.0)).repeat_interleave(3) ** 2

        prior = {
            "mu_z": mu_z,
            "chol_z": chol_z,
            "r_scale": r_scale,
            "r_length": k1_len,
            "shared_var": shared_var,
            "row_var": row_var,
            "kappa": kappa,
            "eb_strength": eb_strength,
            "g_dim": NOPHYS_G_DIM,
        }
        return design, prior
