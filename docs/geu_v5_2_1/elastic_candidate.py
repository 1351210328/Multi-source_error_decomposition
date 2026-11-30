"""Virtual-design six-axis stiffness; no measured stiffness or production defaults."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "geu_v5"))
from geu_v5.physics import chain_frames

E_DESIGN = {
    "parameter": "diagonal rotational virtual-joint stiffness",
    "status": "SYNTHETIC_PROPOSED",
    "unit": "N m/rad",
    "gravity_m_s2": 9.81,
    "reference_angle_rad_by_stiffness": {"low": .003, "mid": .001, "high": .0003},
    "installation_common_log_half_width": float(np.log(1.25)),
    "joint_log_half_width": float(np.log(1.12)),
    "distribution": "independent uniforms in the shared and six joint log factors",
    "marginal_factor_bounds": [1/1.4, 1.4],
    "sample_level": "installation",
    "candidate_only": True,
}


def torque_components(chain, masses, centers, load_offset_max_m):
    """Conservative axis-wise gravity moment ceiling over all commanded angles.

    Include fixed tools once in masses/centers. For each distal body the norm
    of the moment lever is bounded by the rigid segments along its chain.
    """
    mass = np.asarray(masses, dtype=float)
    com = np.asarray(centers, dtype=float)
    if (mass.shape != (6,) or com.shape != (6, 3) or (mass <= 0).any() or
            not np.isfinite(mass).all() or not np.isfinite(com).all()):
        raise ValueError("Six documented, positive moving groups and finite local CoMs required")
    if not np.isfinite(load_offset_max_m) or load_offset_max_m < 0:
        raise ValueError("Unknown or negative load offset bound")
    bodies, _, origins = chain_frames(np.zeros(6), chain["before"], chain["axes"], chain["after"])
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(origins, axis=0), axis=1))]
    centroid = (bodies[:, :3, :3] @ com[:, :, None])[:, :, 0] + bodies[:, :3, 3]
    final_segments = np.linalg.norm(centroid - origins, axis=1)
    tip = np.linalg.norm((bodies[-1] @ chain["flange"])[:3, 3] - origins[-1])
    moment, per_kg = [], []
    for j in range(6):
        self_term = mass[j:] @ (arc[j:] - arc[j] + final_segments[j:])
        moment.append(E_DESIGN["gravity_m_s2"] * self_term)
        per_kg.append(E_DESIGN["gravity_m_s2"] * (arc[-1] - arc[j] + tip + load_offset_max_m))
    return np.asarray(moment), np.asarray(per_kg)


def torque_envelope(chain, masses, centers, load_max_kg, load_offset_max_m):
    if not np.isfinite(load_max_kg) or load_max_kg < 0:
        raise ValueError("Unknown or negative load mass bound")
    static, per_kg = torque_components(chain, masses, centers, load_offset_max_m)
    bound = static + per_kg*load_max_kg
    if not np.isfinite(bound).all() or np.any(bound <= 0):
        raise ValueError("Zero or invalid torque scale requires an independent calibration")
    return bound


def stiffness(bound_nm, rng, level="mid"):
    """Positive vector with correlated log stiffness; draw once per installation."""
    bound_nm = np.asarray(bound_nm, float)
    if bound_nm.shape != (6,) or not np.isfinite(bound_nm).all() or np.any(bound_nm <= 0):
        raise ValueError("Six positive validated torque scales required")
    angle = E_DESIGN["reference_angle_rad_by_stiffness"][level]
    shared = rng.uniform(-1., 1.) * E_DESIGN["installation_common_log_half_width"]
    local = rng.uniform(-1., 1., 6) * E_DESIGN["joint_log_half_width"]
    return bound_nm / angle * np.exp(shared + local)

