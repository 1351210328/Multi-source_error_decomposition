"""GER-v6 48-DoF complete rigid kinematic & joint-mastering geometric error generator (G).

Fixes v5.3.2 Flaw G-1 by restoring:
- 6-DoF joint mastering zero-offsets Delta q_0 around each joint drive axis (#1 real-world G source)
- 30-DoF full 6-link geometric tolerances: 6 links x (3 translations incl. axial Delta d_i + 2 orthogonal axis tilts)
- 6-DoF tool flange mounting offset
- 6-DoF base coordinate registration residual
while keeping G strictly within rigid-body kinematics (delegating gear ripple to mu_R(q)).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.stats import truncnorm

ROOT = Path(__file__).resolve().parents[2]
for _sub in ("geu_v5_2_1", "geu_v5_2", "geu_v5"):
    _p = str(ROOT / "docs" / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from geu_v5.physics import chart_exp  # noqa: E402
from geometry import geometry_scales  # noqa: E402
from .robots_v6 import TierSpec

TRUNCATION_V6 = 2.5
TRUNC_STD_V6 = float(truncnorm.std(-TRUNCATION_V6, TRUNCATION_V6))
# Mild geometric diameter taper from base/shoulder large encoders to compact wrist encoders
JOINT_MASTERING_TAPER = np.array([1.00, 1.00, 1.00, 1.15, 1.25, 1.35], dtype=float)


@dataclass(frozen=True)
class GeometricPerturbationV6:
    delta_q0_rad: np.ndarray      # (6,) joint mastering zero-offset
    before_perturbed: np.ndarray  # (6, 4, 4) perturbed pre-joint link transforms
    tool_offset: np.ndarray       # (4, 4) perturbed tool flange transform
    base_offset: np.ndarray       # (4, 4) base registration residual transform
    physical_vector: np.ndarray   # (48,) physical perturbation values (rad / mm)
    reach_m: float


def characteristic_reach(chain: dict) -> float:
    """Compute effective physical reach (m) from nominal kinematic chain."""
    gs = geometry_scales(chain)
    r_flange = float(np.linalg.norm(chain["zero_flange"][:3, 3]))
    r_origins = float(np.linalg.norm(chain["origins"], axis=1).max())
    return float(max(0.25, r_flange, r_origins, 0.75 * gs["global_m"]))


def sample_z48(seed: int | np.random.SeedSequence, truncation: float = TRUNCATION_V6) -> np.ndarray:
    """Draw 48 independent unit-variance truncated standard normal variables."""
    rng = np.random.default_rng(seed)
    std = float(truncnorm.std(-truncation, truncation))
    return truncnorm.rvs(-truncation, truncation, size=48, random_state=rng) / std


def physical_scales_v6(chain: dict, tier: TierSpec, params: dict) -> np.ndarray:
    """Construct the 48-element physical tolerance scales matching sample_z48 layout.

    Layout of z48:
      [0:6]   -> 6 joint zero-offsets Delta q_0 (rad)
      [6:36]  -> 6 links x [tx_mm, ty_mm, tz_mm, tilt1_rad, tilt2_rad] (30 values)
      [36:42] -> tool flange [tx_mm, ty_mm, tz_mm, rx_rad, ry_rad, rz_rad]
      [42:48] -> base registration [tx_mm, ty_mm, tz_mm, rx_rad, ry_rad, rz_rad]
    """
    reach_m = characteristic_reach(chain)
    gauges = geometry_scales(chain)["local_m"]  # (7,) local link gauges in metres

    alpha = float(params["g_link_alpha"])
    beta_rad = float(params["g_link_beta_rad"])
    mastering_mult = float(params["g_mastering_scale"])
    reach_damp = float(params["g_reach_damping"])
    base_pos_mm = float(params["g_base_pos_mm"])
    base_rot_rad = float(params["g_base_rot_rad"])

    # Larger heavy long-reach arms undergo tighter fixture/EMT angular mastering so TCP accuracy stays ~1.5-3 mm
    damping_factor = (1.20 / max(reach_m, 0.35)) ** reach_damp
    sigma_q0 = (tier.mastering_zero_mrad * 1e-3) * mastering_mult * damping_factor * JOINT_MASTERING_TAPER

    scales = np.empty(48, dtype=float)
    scales[0:6] = sigma_q0

    for i in range(6):
        offset = 6 + 5 * i
        scales[offset:offset + 3] = alpha * 1000.0 * gauges[i] * damping_factor
        scales[offset + 3:offset + 5] = beta_rad * damping_factor

    scales[36:39] = alpha * 1000.0 * gauges[6] * damping_factor
    scales[39:42] = beta_rad * damping_factor
    scales[42:45] = base_pos_mm
    scales[45:48] = base_rot_rad
    return scales


def perturb_chain_v6(
    chain: dict,
    z48: np.ndarray,
    tier: TierSpec,
    params: dict,
) -> GeometricPerturbationV6:
    """Apply complete 48-DoF physical tolerances to a nominal 6-axis serial kinematic chain."""
    z48 = np.asarray(z48, dtype=float)
    max_z = TRUNCATION_V6 / TRUNC_STD_V6 + 1e-12
    if z48.shape != (48,) or not np.isfinite(z48).all() or np.any(np.abs(z48) > max_z):
        raise ValueError("Invalid standardized 48-DoF G draw")

    axes = np.asarray(chain["axes"], dtype=float)
    if axes.shape != (6, 3) or not np.all((axes == 0) | (axes == 1)) or not np.all(axes.sum(axis=1) == 1):
        raise ValueError("Local joint axes must be canonical Cartesian unit vectors")

    scales = physical_scales_v6(chain, tier, params)
    phys = z48 * scales

    delta_q0 = phys[0:6].copy()
    before = chain["before"].copy()
    for i in range(6):
        local_axis = axes[i]
        ortho_plane = np.eye(3)[:, local_axis == 0]  # (3, 2) orthogonal tilt axes
        offset = 6 + 5 * i
        trans_mm = phys[offset:offset + 3]           # Full 3D link translation including axial Delta d_i
        rot_rad = ortho_plane @ phys[offset + 3:offset + 5]
        before[i] = before[i] @ chart_exp(np.r_[trans_mm, rot_rad])

    tool = chart_exp(phys[36:42])
    base = chart_exp(phys[42:48])
    return GeometricPerturbationV6(
        delta_q0_rad=delta_q0,
        before_perturbed=before,
        tool_offset=tool,
        base_offset=base,
        physical_vector=phys,
        reach_m=characteristic_reach(chain),
    )
