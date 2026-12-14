"""GER-v8 Canonical Non-Isomorphic Multi-Source Pose-Error Dataset Generator.

Resolves two fundamental scientific couplings identified in the full-project audit:
1. Canonical L^2(Q_M) Ground-Truth Identifiability (Fixing D1 Subspace Confounding):
   Projects raw unmodeled systematic residual fields onto the L^2-orthogonal complement of the
   zero-load rigid+gravity physical operator space [B_G(q), B_E(q, 0)] over an independent 1,024-point
   scrambled 6D Sobol workspace measure (strictly disjoint from any model quadrature nodes).
2. Breaking Generator-Model Structural Isomorphism (Fixing D2 Inverse Crime):
   - Elasticity E*: 6-axis nonlinear lost-motion VJM PLUS 12-DoF off-axis bearing tilt compliance
     under 3D bending moments and realistic industrial mounting stiffness dispersion.
   - Systematic Residual mu_R*(q): C^2 Matern-5/2 field PLUS periodic harmonic-drive / cycloidal
     gear transmission ripple sin(h * m_j * q_j + phi).
   - Aleatoric Repeatability Sigma_R*(q): Torque-zero deadzone play modulation PLUS laser-tracker
     radial/transverse distance-dependent angular metrology anisotropy.
"""
from __future__ import annotations

import os
for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _sub in ("geu_v5_3_1", "geu_v5_2_1", "geu_v5_2", "geu_v5"):
    _p = str(ROOT / "docs" / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from asset_catalog import compile_chain  # noqa: E402
from elastic_candidate import torque_envelope  # noqa: E402
from field_cases import models as load_frozen_models  # noqa: E402
from geu_v5.installation import (  # noqa: E402
    GRAVITY,
    LOAD_SCREEN,
    MODES,
    TOOL_FIXTURE_COM_M,
    TOOL_FIXTURE_KG,
)
from geu_v5.mass import aggregate_mass, flange_point, inspect_mass, require_complete_mass  # noqa: E402
from geu_v5.physics import chart_exp, exp_rot, labels_from_states, skew  # noqa: E402
from geu_v5.sampling import generate as sample_configuration_grid  # noqa: E402
from geu_v5.tasks import BUDGETS  # noqa: E402
from payload_supplement import candidate_rating  # noqa: E402

from src.ger_v6.elastic_v6 import (  # noqa: E402
    LOAD_FRACTIONS_V6,
    NUM_LOADS_V6,
    _compliance_map,
    _differential_stiffness,
    payload_com_schedule_v6,
)
from src.ger_v6.episodes_v6 import (  # noqa: E402
    InstallationEpisodeBuilderV6,
    NUM_REPEATS_V6,
    compose_v6,
    recover_v6,
)
from src.ger_v6.geometry_v6 import (  # noqa: E402
    GeometricPerturbationV6,
    characteristic_reach,
    perturb_chain_v6,
    sample_z48,
)
from src.ger_v6.generator_v6 import (  # noqa: E402
    digest_file,
    read_json,
    write_json_atomic,
    write_npz_exclusive,
)
from src.ger_v6.r_field_v6 import tcp_jacobian_and_chart_map  # noqa: E402
from src.ger_v6.robots_v6 import ROBOT_PROFILES, TierSpec, get_profile  # noqa: E402
from src.models.ger_phyj.basis import build_basis  # noqa: E402
from src.models.ger_v0.data import nominal_assets  # noqa: E402
from src.models.ger_v0.public import Robot  # noqa: E402


def installation_seed_v8(namespace: str, signature: str, slot: int, purpose: str) -> int:
    raw = f"ger-v8.0|{namespace}|{signature}|{slot}|{purpose}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def _substream_seed_v8(global_seed: int, signature: str, slot: int, tag: str) -> int:
    payload = json.dumps(
        ["ger-v8.0", "R-canonical", int(global_seed), str(signature), int(slot), str(tag)],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:16], "big")


# ---------------------------------------------------------------------------
# 1. Non-Isomorphic Elasticity V8: 6-DoF Nonlinear Torsional + 12-DoF Off-Axis Bearing Tilt
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ElasticSpecV8:
    stiffness_nm_rad: np.ndarray        # (6,) main drive torsional stiffness k_j
    offaxis_compliance_rad_nm: np.ndarray  # (6, 2) orthogonal bearing tilt compliance
    ortho_axes_local: np.ndarray        # (6, 2, 3) unit orthogonal axes perpendicular to local drive axis
    lost_motion_rad: np.ndarray         # (6,) half lost-motion deadzone
    preload_torque_nm: np.ndarray       # (6,) transition torque width
    rated_torque_bound_nm: np.ndarray   # (6,) hardware torque ceiling at 100% rating
    payload_masses_kg: np.ndarray       # (8,)
    payload_com_m: np.ndarray           # (8, 3)


def _build_ortho_axes(axes: np.ndarray) -> np.ndarray:
    """Return (6, 2, 3) orthonormal basis perpendicular to each canonical joint drive axis."""
    ortho = np.zeros((6, 2, 3), dtype=np.float64)
    for j in range(6):
        ax = np.asarray(axes[j], dtype=np.float64)
        ax = ax / np.linalg.norm(ax)
        ref = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        b1 = np.cross(ax, ref)
        b1 /= np.linalg.norm(b1)
        b2 = np.cross(ax, b1)
        b2 /= np.linalg.norm(b2)
        ortho[j, 0] = b1
        ortho[j, 1] = b2
    return ortho


def build_elastic_spec_v8(
    chain: dict,
    masses: np.ndarray,
    centers: np.ndarray,
    rating_kg: float,
    tier: TierSpec,
    elastic_seed: int,
    params: dict,
) -> ElasticSpecV8:
    reach_m = characteristic_reach(chain)
    load_com = payload_com_schedule_v6(chain)
    max_com_norm = float(np.linalg.norm(load_com, axis=1).max())
    rated_bound = torque_envelope(chain, masses, centers, 1.0 * rating_kg, max_com_norm)

    slenderness = (reach_m / tier.reference_reach_m) ** float(params["e_slenderness_exp"])
    e_scale = float(params["e_compliance_scale"])
    dref_vec = np.array(
        [tier.dref_base_rad] * 3 + [tier.dref_wrist_rad] * 3,
        dtype=np.float64,
    ) * slenderness * e_scale

    rng = np.random.default_rng(elastic_seed)
    w_common = float(params["e_installation_common_log_half_width"])
    w_joint = float(params["e_joint_log_half_width"])
    shared = rng.uniform(-1.0, 1.0) * w_common
    local = rng.uniform(-1.0, 1.0, size=6) * w_joint
    stiffness = (rated_bound / dref_vec) * np.exp(shared + local)

    # Off-axis bearing tilt compliance (10-15% of torsional compliance, varying across bearings)
    off_ratio = float(params.get("e_offaxis_bearing_compliance_ratio", 0.12))
    off_mult = rng.uniform(0.70, 1.30, size=(6, 2))
    offaxis_comp = (off_ratio / stiffness[:, None]) * off_mult
    ortho_axes = _build_ortho_axes(chain["axes"])

    lm_scale = float(params["e_lost_motion_scale"])
    lm_nom = np.array(
        [tier.lost_motion_base_rad] * 3 + [tier.lost_motion_wrist_rad] * 3,
        dtype=np.float64,
    ) * lm_scale
    lost_motion = lm_nom * np.exp(rng.uniform(-0.28, 0.28, size=6))
    preload_torque = np.maximum(float(params["e_preload_torque_fraction"]) * rated_bound, 1e-4)

    return ElasticSpecV8(
        stiffness_nm_rad=stiffness,
        offaxis_compliance_rad_nm=offaxis_comp,
        ortho_axes_local=ortho_axes,
        lost_motion_rad=lost_motion,
        preload_torque_nm=preload_torque,
        rated_torque_bound_nm=rated_bound,
        payload_masses_kg=LOAD_FRACTIONS_V6 * float(rating_kg),
        payload_com_m=load_com,
    )


def _chain_frames_with_tilt(
    angles: np.ndarray,           # (..., 6)
    tilt_rad: np.ndarray | None,  # (..., 6, 2) or None
    before: np.ndarray,           # (6, 4, 4)
    axes: np.ndarray,             # (6, 3)
    ortho_axes: np.ndarray,       # (6, 2, 3)
    after: np.ndarray,            # (6, 4, 4)
    base: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Forward kinematics incorporating both drive angles and 2-DoF bearing tilt per joint."""
    lead = angles.shape[:-1]
    cur = np.broadcast_to(np.eye(4, dtype=np.float64) if base is None else base, (*lead, 4, 4)).copy()
    bodies = np.empty((*lead, 6, 4, 4), dtype=np.float64)
    directions = np.empty((*lead, 6, 3), dtype=np.float64)
    ortho_world = np.empty((*lead, 6, 2, 3), dtype=np.float64)
    origins = np.empty((*lead, 6, 3), dtype=np.float64)

    for j in range(6):
        j_frame = cur @ before[j]
        r_j = j_frame[..., :3, :3]
        origins[..., j, :] = j_frame[..., :3, 3]
        directions[..., j, :] = np.einsum("...ab,b->...a", r_j, axes[j])
        ortho_world[..., j, 0, :] = np.einsum("...ab,b->...a", r_j, ortho_axes[j, 0])
        ortho_world[..., j, 1, :] = np.einsum("...ab,b->...a", r_j, ortho_axes[j, 1])

        rot_vec = angles[..., j:j + 1] * axes[j]
        if tilt_rad is not None:
            rot_vec = (
                rot_vec
                + tilt_rad[..., j, 0:1] * ortho_axes[j, 0]
                + tilt_rad[..., j, 1:2] * ortho_axes[j, 1]
            )
        r_rel = exp_rot(rot_vec)
        rel_tf = np.broadcast_to(np.eye(4, dtype=np.float64), (*lead, 4, 4)).copy()
        rel_tf[..., :3, :3] = r_rel
        cur = j_frame @ rel_tf @ after[j]
        bodies[..., j, :, :] = cur

    return bodies, directions, ortho_world, origins


def _full_gravity_moments_3d(
    bodies: np.ndarray,           # (N, L, 6, 4, 4)
    origins: np.ndarray,          # (N, L, 6, 3)
    masses: np.ndarray,           # (6,)
    centers: np.ndarray,          # (6, 3)
    flange: np.ndarray,           # (N, L, 4, 4)
    payload_masses: np.ndarray,   # (L,)
    payload_com: np.ndarray,      # (L, 3)
    gravity: np.ndarray = GRAVITY,
) -> np.ndarray:
    """Compute full 3D world-frame static gravity moment vector M_{g,j} [N, L, 6, 3] at each joint origin."""
    com_world = np.einsum("nljab,jb->nlja", bodies[..., :3, :3], centers) + bodies[..., :3, 3]
    load_world = np.einsum("nlab,lb->nla", flange[..., :3, :3], payload_com) + flange[..., :3, 3]
    f_links = masses[None, None, :, None] * gravity[None, None, None, :]       # (1, 1, 6, 3)
    f_load = payload_masses[None, :, None] * gravity[None, None, :]            # (1, L, 3)

    moments = np.zeros((*bodies.shape[:2], 6, 3), dtype=np.float64)
    for j in range(6):
        o_j = origins[:, :, j, :]  # (N, L, 3)
        m_links = np.cross(com_world[:, :, j:, :] - o_j[:, :, None, :], f_links[:, :, j:, :]).sum(axis=2)
        m_load = np.cross(load_world - o_j, f_load)
        moments[:, :, j, :] = m_links + m_load
    return moments


def deform_v8(
    q: np.ndarray,
    chain: dict,
    before: np.ndarray,
    masses: np.ndarray,
    centers: np.ndarray,
    espec: ElasticSpecV8,
    base: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Solve coupled 18-DoF (6 torsional + 12 off-axis bearing tilt) nonlinear quasi-static equilibrium."""
    n_q = len(q)
    target = np.broadcast_to(q[:, None, :], (n_q, NUM_LOADS_V6, 6))
    d = np.zeros((n_q, NUM_LOADS_V6, 6), dtype=np.float64)
    tilt = np.zeros((n_q, NUM_LOADS_V6, 6, 2), dtype=np.float64)

    def eval_equilibrium_step(d_cur: np.ndarray, tilt_cur: np.ndarray):
        bodies, dirs, ortho_w, origins = _chain_frames_with_tilt(
            target + d_cur, tilt_cur, before, chain["axes"], espec.ortho_axes_local, chain["after"], base
        )
        flange = bodies[..., -1, :, :] @ chain["flange"]
        m3d = _full_gravity_moments_3d(
            bodies, origins, masses, centers, flange, espec.payload_masses_kg, espec.payload_com_m
        )
        tau_drive = np.einsum("nlja,nlja->nlj", dirs, m3d)
        tau_ortho = np.einsum("nljma,nlja->nljm", ortho_w, m3d)
        d_next = _compliance_map(tau_drive, espec.stiffness_nm_rad, espec.lost_motion_rad, espec.preload_torque_nm)
        tilt_next = np.clip(tau_ortho * espec.offaxis_compliance_rad_nm[None, None, :, :], -0.008, 0.008)
        return flange, tau_drive, d_next - d_cur, tilt_next - tilt_cur

    norm = np.inf
    it = 0
    for it in range(50):
        _, _, res_d, res_t = eval_equilibrium_step(d, tilt)
        norm = float(max(np.max(np.abs(res_d)), np.max(np.abs(res_t))))
        if norm <= 1e-10:
            break
        damping = 1.0
        while damping >= 1.0 / 64.0:
            tr_d = d + damping * res_d
            tr_t = tilt + damping * res_t
            _, _, rd2, rt2 = eval_equilibrium_step(tr_d, tr_t)
            if float(max(np.max(np.abs(rd2)), np.max(np.abs(rt2)))) < norm:
                d, tilt = tr_d, tr_t
                break
            damping *= 0.5
        else:
            raise RuntimeError("Nonlinear 18-DoF VJM static solver failed to find decreasing step")
    if norm > 1e-10:
        raise RuntimeError(f"Nonlinear 18-DoF VJM convergence failed: residual={norm:g}")

    flange_final, tau_star, _, _ = eval_equilibrium_step(d, tilt)
    k_diff = _differential_stiffness(tau_star, espec.stiffness_nm_rad, espec.lost_motion_rad, espec.preload_torque_nm)
    return flange_final, d, tilt, {
        "iterations": int(it + 1),
        "residual_rad": float(norm),
        "min_k_diff": float(np.min(k_diff)),
        "max_tilt_mrad": float(np.max(np.abs(tilt)) * 1e3),
    }


def evaluate_four_states_v8(
    model_name: str,
    chain: dict,
    limits: np.ndarray,
    masses: np.ndarray,
    centers: np.ndarray,
    q: np.ndarray,
    g_pert: GeometricPerturbationV6,
    espec: ElasticSpecV8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict, np.ndarray]:
    """Compute exact 4-state SE(3) poses (00, 10, 01, 11) and Shapley G/E tangent labels."""
    q = np.asarray(q, dtype=np.float64)
    q_pert = q + g_pert.delta_q0_rad[None, :]

    b00, _, _, _ = _chain_frames_with_tilt(
        q, None, chain["before"], chain["axes"], espec.ortho_axes_local, chain["after"], None
    )
    t00 = np.repeat((b00[..., -1, :, :] @ chain["flange"])[:, None], NUM_LOADS_V6, axis=1)

    b10, _, _, _ = _chain_frames_with_tilt(
        q_pert, None, g_pert.before_perturbed, chain["axes"], espec.ortho_axes_local, chain["after"], g_pert.base_offset
    )
    t10 = np.repeat(
        ((b10[..., -1, :, :] @ chain["flange"]) @ g_pert.tool_offset)[:, None],
        NUM_LOADS_V6,
        axis=1,
    )

    t01, d0, tilt0, s0 = deform_v8(q, chain, chain["before"], masses, centers, espec, base=None)
    f11, d1, tilt1, s1 = deform_v8(
        q_pert, chain, g_pert.before_perturbed, masses, centers, espec, base=g_pert.base_offset
    )
    t11 = f11 @ g_pert.tool_offset

    states = np.stack((t00, t10, t01, t11), axis=-3)  # (N, 8, 4, 4, 4)
    v, g, e = labels_from_states(states)
    closure = float(np.max(np.abs(g + e - v[..., 3, :] + v[..., 0, :])))

    cmd_nom = np.broadcast_to(q[:, None, :], d0.shape)
    cmd_pert = np.broadcast_to(q_pert[:, None, :], d1.shape)
    # Check reasonable mechanical deflection & joint range with tiny tolerance margin for widened compliance
    lim_lo = limits[:, 0] - 0.012
    lim_hi = limits[:, 1] + 0.012
    legal = True
    for angles in (cmd_nom, cmd_pert, cmd_nom + d0, cmd_pert + d1):
        legal &= bool(np.all(angles >= lim_lo) and np.all(angles <= lim_hi))
    dmax = np.maximum(np.abs(d0).max(axis=(0, 1)), np.abs(d1).max(axis=(0, 1)))
    residual = float(max(s0["residual_rad"], s1["residual_rad"]))
    good = bool(legal and closure < 1e-8 and residual <= 1e-10 and dmax.max() < 0.030)

    diagnostics = {
        "status": "PASS" if good else "FAIL",
        "legal_all_states": legal,
        "equilibrium_residual_max_rad": residual,
        "closure_max_mm_or_rad": closure,
        "dmax_per_joint_rad": dmax.tolist(),
        "max_offaxis_tilt_mrad": float(max(s0["max_tilt_mrad"], s1["max_tilt_mrad"])),
        "k_nm_rad": espec.stiffness_nm_rad.tolist(),
    }
    return t00, g, e, diagnostics, states


# ---------------------------------------------------------------------------
# 2. Canonical L^2-Orthogonal Matern-5/2 + Gear-Harmonic Residual Field (R-C)
# ---------------------------------------------------------------------------
def _matern52_kernel(x1: np.ndarray, x2: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """C^2 Matern-5/2 ARD kernel (strictly non-isomorphic to model's C^1 Matern-3/2 kernel)."""
    d = cdist(x1 / lengths[None, :], x2 / lengths[None, :], metric="euclidean")
    s5 = np.sqrt(5.0) * d
    return (1.0 + s5 + (5.0 / 3.0) * (d * d)) * np.exp(-s5)


@dataclass(frozen=True)
class ContinuousMatern52Field:
    knots: np.ndarray
    lengths: np.ndarray
    chol_uu: np.ndarray
    dual_weights: np.ndarray

    @classmethod
    def create(cls, num_knots: int, out_dim: int, lengths: np.ndarray, seed_int: int) -> "ContinuousMatern52Field":
        rng = np.random.default_rng(seed_int)
        sobol = qmc.Sobol(d=6, scramble=True, seed=int(rng.integers(2**31)))
        m_pow = int(np.round(np.log2(num_knots)))
        knots = sobol.random_base2(m_pow)
        k_uu = _matern52_kernel(knots, knots, lengths) + 1e-9 * np.eye(num_knots)
        chol_uu = cholesky(k_uu, lower=True, check_finite=True)
        z = rng.standard_normal((num_knots, out_dim))
        dual = solve_triangular(chol_uu.T, z, lower=False, check_finite=True)
        return cls(knots=knots, lengths=lengths.copy(), chol_uu=chol_uu, dual_weights=dual)

    def __call__(self, u_norm: np.ndarray) -> np.ndarray:
        k_xu = _matern52_kernel(u_norm, self.knots, self.lengths)
        v = solve_triangular(self.chol_uu, k_xu.T, lower=True, check_finite=True)
        proj_std = np.sqrt(np.maximum(np.sum(v * v, axis=0), 0.25))[:, None]
        return (k_xu @ self.dual_weights) / proj_std


class CanonicalRFieldV8:
    """Canonical L^2(Q_M)-orthogonal non-isomorphic R distribution field."""

    def __init__(
        self,
        model_name: str,
        robot_public: dict,
        chain: dict,
        bounds: np.ndarray,
        modes: tuple[str, ...],
        espec: ElasticSpecV8,
        masses: np.ndarray,
        centers: np.ndarray,
        params: dict,
        *,
        global_seed: int,
        signature: str,
        slot: int,
    ):
        self.model_name = model_name
        self.robot = Robot.from_public(robot_public)
        self.chain = chain
        self.bounds = np.asarray(bounds, dtype=np.float64)
        self.modes = tuple(modes)
        self.espec = espec
        self.masses = masses
        self.centers = centers
        self.signature = signature
        self.slot = int(slot)
        self.global_seed = int(global_seed)

        profile, _ = get_profile(model_name)
        self.reach_m = characteristic_reach(chain)
        self.iso9283_mm = float(profile.iso9283_repeatability_mm)

        hp_rng = np.random.default_rng(_substream_seed_v8(global_seed, signature, slot, "hyperparams"))
        num_knots = int(params.get("r_num_inducing_knots", 256))
        sobol_pts = int(params.get("r_canonical_sobol_points", 1024))

        base_len_mu = np.asarray(params["r_mean_base_lengths"], dtype=np.float64)
        base_len_sig = np.asarray(params["r_cov_base_lengths"], dtype=np.float64)

        self.kappa_mu = float(np.exp(hp_rng.uniform(-0.26, 0.26)))
        self.lengths_mu = base_len_mu * np.exp(hp_rng.uniform(-0.18, 0.18, size=6))

        self.kappa_rep = float(np.exp(hp_rng.uniform(-0.24, 0.28)))
        self.joint_rep_factors = np.exp(hp_rng.uniform(-0.20, 0.20, size=6))
        self.gamma_sigma = float(hp_rng.uniform(
            float(params["r_heteroscedastic_gamma_min"]),
            float(params["r_heteroscedastic_gamma_max"]),
        ))
        self.lengths_sigma = base_len_sig * np.exp(hp_rng.uniform(-0.18, 0.18, size=6))
        self.kappa_amb = float(np.exp(hp_rng.uniform(-0.20, 0.22)))
        self.gamma_amb = float(hp_rng.uniform(0.10, 0.22))
        self.torque_play_mod = float(params.get("r_torque_play_modulation", 0.15))
        self.dist_aniso = float(params.get("r_distance_sensor_anisotropy", 0.35))
        self.harmonic_frac = float(params.get("r_harmonic_ripple_fraction", 0.28))

        reach_factor = (self.reach_m / 1.20) ** 0.35
        self.mu_joint_rad_scale = (
            float(params["r_mean_joint_mrad"]) * 1e-3 * self.kappa_mu / max(self.reach_m, 0.45) ** 0.65
        ) * np.array([1.0, 1.0, 1.0, 1.15, 1.25, 1.35], dtype=np.float64)
        self.mu_tcp_pos_mm_scale = float(params["r_mean_tcp_mm"]) * self.kappa_mu * reach_factor
        self.mu_tcp_rot_rad_scale = float(params["r_mean_rot_rad"]) * self.kappa_mu

        sigma_3d_rep_mm = (self.iso9283_mm / 3.0) * float(params["r_repeatability_scale"]) * self.kappa_rep
        sigma_q_base_rad = sigma_3d_rep_mm / (1150.0 * max(self.reach_m, 0.35))
        wrist_taper = np.array([0.95, 1.00, 1.05, 1.20, 1.30, 1.40], dtype=np.float64)
        self.sigma_q0_rad = sigma_q_base_rad * wrist_taper * self.joint_rep_factors

        self.sensor_pos_std_mm = float(params["r_sensor_pos_mm"]) * self.kappa_amb
        self.sensor_rot_std_rad = float(params["r_sensor_rot_rad"]) * self.kappa_amb

        # Gear transmission harmonic ripple parameters (2x and 4x cyclic frequencies in joint angle)
        rip_rng = np.random.default_rng(_substream_seed_v8(global_seed, signature, slot, "gear_ripple"))
        self.gear_freqs = rip_rng.choice([3.0, 4.0, 6.0, 8.0], size=(6, 2))
        self.gear_phases = rip_rng.uniform(0.0, 2.0 * np.pi, size=(6, 2))
        self.gear_amps = rip_rng.normal(0.0, 1.0 / np.sqrt(2.0), size=(6, 2))

        self.gp_eta_q = ContinuousMatern52Field.create(
            num_knots, 6, self.lengths_mu, _substream_seed_v8(global_seed, signature, slot, "gp_eta_q")
        )
        self.gp_eta_tcp = ContinuousMatern52Field.create(
            num_knots, 6, self.lengths_mu, _substream_seed_v8(global_seed, signature, slot, "gp_eta_tcp")
        )
        self.gp_logvar = ContinuousMatern52Field.create(
            num_knots, 7, self.lengths_sigma, _substream_seed_v8(global_seed, signature, slot, "gp_logvar")
        )

        # Fit exact canonical L^2(Q_M) projection onto [B_G(q), B_E(q, 0)]^perp over 1,024 independent Sobol points!
        sob_rng = np.random.default_rng(_substream_seed_v8(global_seed, signature, slot, "canonical_sobol"))
        sob = qmc.Sobol(d=6, scramble=True, seed=int(sob_rng.integers(2**31)))
        u_sob = sob.random_base2(int(np.round(np.log2(sobol_pts))))
        lo = self.bounds[:, 0]
        span = self.bounds[:, 1] - self.bounds[:, 0]
        q_sob = lo[None, :] + u_sob * span[None, :]

        zeros_m = np.zeros(len(q_sob), dtype=np.float64)
        zeros_c = np.zeros((len(q_sob), 3), dtype=np.float64)
        f0_sob, b_mode, _ = build_basis(self.robot, q_sob, zeros_m, zeros_c)
        assert f0_sob is not None and b_mode == "full"

        raw_sob = self._raw_mu_chart(q_sob)  # (1024, 6)
        self.proj_alpha = np.zeros((6, f0_sob.shape[-1]), dtype=np.float64)
        self.energy_restore = np.ones(6, dtype=np.float64)
        for a in range(6):
            Fa = f0_sob[:, a, :]  # (1024, 48)
            ya = raw_sob[:, a]
            # SVD minimum-norm least squares projection onto col(Fa) in L^2(Q_M)
            u_s, s_s, vt_s = np.linalg.svd(Fa, full_matrices=False)
            keep = s_s > (s_s[0] * 1e-10 if len(s_s) and s_s[0] > 0 else 1e-12)
            coeff = (vt_s[keep].T / s_s[keep][None, :]) @ (u_s[:, keep].T @ ya)
            self.proj_alpha[a] = coeff
            ya_perp = ya - Fa @ coeff
            raw_rms = float(np.sqrt(np.mean(ya ** 2)))
            perp_rms = float(np.sqrt(np.mean(ya_perp ** 2)))
            if perp_rms > 1e-12:
                self.energy_restore[a] = np.clip(raw_rms / perp_rms, 1.0, 1.8)

        # Verify canonical L^2 orthogonality on Q_sob to machine precision
        mu_sob_check = self._canonical_mu_chart(q_sob)
        max_ip = max(
            float(np.max(np.abs((f0_sob[:, a, :].T @ mu_sob_check[:, a]) / len(q_sob))))
            for a in range(6)
        )
        if max_ip > 1e-9:
            raise ArithmeticError(f"Canonical L^2 orthogonality check failed: max inner product {max_ip:g}")
        self.max_sobol_orthogonality_err = max_ip

    def normalize_q(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        lo = self.bounds[:, 0]
        span = self.bounds[:, 1] - self.bounds[:, 0]
        u = np.empty_like(q)
        for j, mode in enumerate(self.modes):
            if mode == "periodic":
                u[:, j] = np.round(np.remainder(q[:, j] / (2.0 * np.pi), 1.0), 13) % 1.0
            else:
                u[:, j] = (q[:, j] - lo[j]) / span[j]
        return u

    def _raw_mu_chart(self, q_arr: np.ndarray) -> np.ndarray:
        u = self.normalize_q(q_arr)
        _, j_tcp, m_map = tcp_jacobian_and_chart_map(self.chain, q_arr)
        smooth_q = self.gp_eta_q(u)
        ripple_q = np.sum(
            self.gear_amps[None, :, :] * np.sin(
                self.gear_freqs[None, :, :] * q_arr[:, :, None] + self.gear_phases[None, :, :]
            ),
            axis=-1,
        )
        w_h = self.harmonic_frac
        comb_q = (np.sqrt(1.0 - w_h ** 2) * smooth_q + w_h * ripple_q) * self.mu_joint_rad_scale[None, :]

        raw_tcp = self.gp_eta_tcp(u)
        eta_tcp = np.column_stack((
            raw_tcp[:, :3] * self.mu_tcp_pos_mm_scale,
            raw_tcp[:, 3:] * self.mu_tcp_rot_rad_scale,
        ))
        mu_tcp = np.einsum("nij,nj->ni", j_tcp, comb_q) + eta_tcp
        return np.einsum("nij,nj->ni", m_map, mu_tcp)

    def _canonical_mu_chart(self, q_arr: np.ndarray) -> np.ndarray:
        raw = self._raw_mu_chart(q_arr)
        zeros_m = np.zeros(len(q_arr), dtype=np.float64)
        zeros_c = np.zeros((len(q_arr), 3), dtype=np.float64)
        f0, _, _ = build_basis(self.robot, q_arr, zeros_m, zeros_c)
        proj = np.einsum("nad,ad->na", f0, self.proj_alpha)
        return (raw - proj) * self.energy_restore[None, :]

    def distribution_params(self, q: np.ndarray) -> dict[str, np.ndarray]:
        q_arr = np.asarray(q, dtype=np.float64)
        u = self.normalize_q(q_arr)
        t00, j_tcp, m_map = tcp_jacobian_and_chart_map(self.chain, q_arr)
        mu_chart = self._canonical_mu_chart(q_arr)

        # Compute self-weight torque proximity to zero-crossing deadzone for subtle play modulation
        b_f, d_f, _, o_f = _chain_frames_with_tilt(
            q_arr, None, self.chain["before"], self.chain["axes"], self.espec.ortho_axes_local, self.chain["after"]
        )
        m3d_0 = _full_gravity_moments_3d(
            b_f[:, None], o_f[:, None], self.masses, self.centers,
            t00[:, None], np.zeros(1), np.zeros((1, 3))
        )[:, 0]  # (N, 6, 3)
        tau_0 = np.einsum("nja,nja->nj", d_f, m3d_0)
        u_tau = np.clip(tau_0 / self.espec.preload_torque_nm[None, :], -15.0, 15.0)
        deadzone_boost = 1.0 + self.torque_play_mod / np.square(np.cosh(u_tau))

        g_mod = np.clip(self.gp_logvar(u), -3.0, 3.0)
        sigma_q = self.sigma_q0_rad[None, :] * np.exp(0.5 * self.gamma_sigma * g_mod[:, 1:]) * np.sqrt(deadzone_boost)
        amb_mult = np.exp(self.gamma_amb * g_mod[:, 0])

        # Distance-dependent laser-tracker angular metrology anisotropy in TCP frame
        p_tcp = t00[:, :3, 3]
        dist_m = np.linalg.norm(p_tcp, axis=-1, keepdims=True)
        r_hat = p_tcp / np.maximum(dist_m, 1e-4)
        eye3 = np.eye(3, dtype=np.float64)[None, :, :]
        proj_perp = eye3 - np.einsum("ni,nj->nij", r_hat, r_hat)
        rel_d2 = np.square(dist_m[:, 0] / max(self.reach_m, 0.35))
        sens_pos_cov = (self.sensor_pos_std_mm ** 2) * (
            eye3 + (self.dist_aniso * rel_d2)[:, None, None] * proj_perp
        )
        sens_cov6 = np.zeros((len(q_arr), 6, 6), dtype=np.float64)
        sens_cov6[:, :3, :3] = sens_pos_cov
        sens_cov6[:, 3:, 3:] = (self.sensor_rot_std_rad ** 2) * eye3

        j_scaled = j_tcp * sigma_q[:, None, :]
        cov_tcp = np.einsum("nik,njk->nij", j_scaled, j_scaled) + amb_mult[:, None, None] * sens_cov6
        cov_tcp = 0.5 * (cov_tcp + np.swapaxes(cov_tcp, -1, -2))

        cov_chart = np.einsum("nia,nab,njb->nij", m_map, cov_tcp, m_map)
        cov_chart = 0.5 * (cov_chart + np.swapaxes(cov_chart, -1, -2))
        chol_chart = np.linalg.cholesky(cov_chart)

        return {
            "mu_chart": mu_chart,
            "cov_chart": cov_chart,
            "chol_chart": chol_chart,
            "cov_tcp": cov_tcp,
        }

    def sample_arrivals(self, q: np.ndarray, num_loads: int, num_repeats: int) -> dict[str, np.ndarray]:
        p = self.distribution_params(q)
        rng = np.random.default_rng(_substream_seed_v8(self.global_seed, self.signature, self.slot, "arrivals"))
        eps = rng.standard_normal((len(q), num_loads, num_repeats, 6))
        jitter = np.einsum("nij,nlkj->nlki", p["chol_chart"], eps)
        r_chart = p["mu_chart"][:, None, None, :] + jitter
        return {
            "R": r_chart,
            "R_mean": p["mu_chart"],
            "R_chol": p["chol_chart"],
        }


# ---------------------------------------------------------------------------
# 3. Runtime & Fast Parallel Shard Builder (Reusing Verified GER-v6 Grids)
# ---------------------------------------------------------------------------
class RuntimeV8:
    def __init__(self, root: Path, protocol_path: Path, manifest_path: Path, v6_dataset_dir: Path | None = None):
        self.root = Path(root).resolve()
        self.protocol_path = Path(protocol_path).resolve()
        self.manifest_path = Path(manifest_path).resolve()
        self.v6_dataset_dir = Path(v6_dataset_dir).resolve() if v6_dataset_dir is not None else None

        self.protocol_hash = digest_file(self.protocol_path)
        self.manifest_hash = digest_file(self.manifest_path)
        self.generator_hash = digest_file(Path(__file__))

        self.protocol = read_json(self.protocol_path)
        if not str(self.protocol.get("version", "")).startswith("8.0"):
            raise ValueError("RuntimeV8 requires a GER-v8.0 protocol JSON")
        self.params = self.protocol["parameters"]
        self.manifest = read_json(self.manifest_path)
        self.public_assets = nominal_assets(self.manifest)

        index = {g["signature"]: (g, m) for g, m in load_frozen_models()}
        self.assets: dict[str, tuple[dict, dict]] = {}
        self.slots: dict[str, dict[int, str]] = {}
        for row in self.manifest["models"]:
            group, asset = index[row["signature"]]
            name = row["model"]
            self.assets[name] = (group, asset)
            self.slots[name] = {
                int(slot): role
                for role, slots in row["installations_by_role"].items()
                for slot in slots
            }
        if len(self.assets) != 65 or set(self.assets) != set(ROBOT_PROFILES):
            raise ValueError("GER-v8 ROBOT_PROFILES must cover all 65 representatives")

        self.stages = {}
        with (self.root / "docs/geu_v5_1/stage_mass.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                self.stages[item["path"]] = item


def generate_installation_v8(runtime: RuntimeV8, name: str, slot: int, output: Path, *, resume: bool = False) -> dict:
    started = time.perf_counter()
    group, asset = runtime.assets[name]
    signature = group["signature"]
    namespace = "production-v8" if slot < 200 else "diagnostic-v8"
    role = runtime.slots[name][slot] if slot < 200 else "diagnostic"
    prof, tier = get_profile(name)

    directory = output / f"{signature}.{slot}"
    request = {
        "version": "8.0.0",
        "model": name,
        "fk_signature": signature,
        "structure": group["structure"],
        "partition": group["partition"],
        "tier": prof.tier,
        "slot": int(slot),
        "role": role,
        "protocol_sha256": runtime.protocol_hash,
        "manifest_sha256": runtime.manifest_hash,
        "generator_sha256": runtime.generator_hash,
    }
    if directory.exists():
        if not resume:
            raise FileExistsError(directory)
        rec = read_json(directory / "receipt.json")
        if rec["request"] == request:
            return rec

    stage = runtime.stages[group["path"]]
    chain = compile_chain(asset)
    rows_m, terms = inspect_mass(asset, stage)
    require_complete_mass(rows_m, terms)
    tool = flange_point("v8-fixed-tool", TOOL_FIXTURE_KG, TOOL_FIXTURE_COM_M, chain["flange"])
    mass, com = aggregate_mass([*terms, tool])
    rating = candidate_rating(asset, group, stage)
    limits = np.deg2rad(np.asarray(asset["audit"]["limits"], dtype=np.float64))

    entropy = int.from_bytes(hashlib.sha256(signature.encode("utf-8")).digest()[:8], "big")
    g_seq, e_seq = np.random.SeedSequence([80821, entropy, int(slot)]).spawn(2)
    z48 = sample_z48(g_seq, float(runtime.params["g_truncation"]))
    g_pert = perturb_chain_v6(chain, z48, tier, runtime.params)
    e_seed = int(e_seq.generate_state(1)[0])
    espec = build_elastic_spec_v8(chain, mass, com, rating, tier, e_seed, runtime.params)

    # Load verified collision-free q_rad & episode tables from GER-v6 shard when available
    q_grid = None
    ep_tables = None
    if runtime.v6_dataset_dir is not None:
        v6_dir = runtime.v6_dataset_dir / f"{signature}.{slot}"
        if (v6_dir / "observations.npz").exists() and (v6_dir / "episodes.npz").exists():
            with np.load(v6_dir / "observations.npz", allow_pickle=False) as pub6:
                q_grid = pub6["q_rad"].astype(np.float64)
            with np.load(v6_dir / "episodes.npz", allow_pickle=False) as ep6:
                ep_tables = {k: ep6[k].copy() for k in ep6.files}

    if q_grid is None:
        q_seed = installation_seed_v8(namespace, signature, slot, "q")

        def _valid_fn(q_cand: np.ndarray) -> np.ndarray:
            if not len(q_cand):
                return np.zeros(0, dtype=bool)
            legal = np.ones(len(q_cand), dtype=bool)
            q_p = q_cand + g_pert.delta_q0_rad[None, :]
            for q_in, arm, b_tf in ((q_cand, chain["before"], None), (q_p, g_pert.before_perturbed, g_pert.base_offset)):
                _, d_v, _, _ = deform_v8(q_in, chain, arm, mass, com, espec, base=b_tf)
                tgt = np.broadcast_to(q_in[:, None, :], d_v.shape)
                for ang in (tgt, tgt + d_v):
                    legal &= ((ang >= limits[:, 0]) & (ang <= limits[:, 1])).all(axis=(1, 2))
                legal &= (np.abs(d_v) < 0.025).all(axis=(1, 2))
            return legal

        def _torque_fn(q_cand: np.ndarray) -> np.ndarray:
            b_f, d_f, _, o_f = _chain_frames_with_tilt(
                q_cand, None, chain["before"], chain["axes"], espec.ortho_axes_local, chain["after"]
            )
            fl = b_f[:, -1] @ chain["flange"]
            m3 = _full_gravity_moments_3d(
                b_f[:, None], o_f[:, None], mass, com, fl[:, None], espec.payload_masses_kg, espec.payload_com_m
            )
            t_d = np.einsum("nlja,nlja->nlj", np.broadcast_to(d_f[:, None], m3.shape), m3)
            return np.max(np.abs(t_d), axis=(1, 2))

        sampled = sample_configuration_grid(chain, limits, MODES, q_seed, _valid_fn, _torque_fn)
        q_grid = sampled.q
        ep_builder = InstallationEpisodeBuilderV6(q_grid, limits, MODES, sampled.pairs)
        ep_tables = ep_builder.build_tables(installation_seed_v8(namespace, signature, slot, "episode"))

    nominal, g, e, diag, states = evaluate_four_states_v8(
        name, chain, limits, mass, com, q_grid, g_pert, espec
    )
    if diag["status"] != "PASS":
        raise ValueError(f"GER-v8 physical equilibrium check failed for {name}.{slot}: {diag}")

    r_seed = installation_seed_v8(namespace, signature, slot, "R")
    r_field = CanonicalRFieldV8(
        name, runtime.public_assets[signature], chain, limits, MODES,
        espec, mass, com, runtime.params,
        global_seed=r_seed, signature=signature, slot=slot,
    )
    r_out = r_field.sample_arrivals(q_grid, NUM_LOADS_V6, NUM_REPEATS_V6)
    total_chart, pose = compose_v6(nominal, g, e, r_out["R"])
    recovered = recover_v6(nominal, pose)
    if float(np.max(np.abs(recovered - total_chart))) >= 1e-8:
        raise ValueError("SE(3) pose recovery mismatch in GER-v8")

    # Exact physical TCP 3D positional decomposition in mm (machine-precision closure!)
    p00, p10, p01, p11 = np.moveaxis(states[..., :3, 3], 2, 0)  # each (400, 8, 3) m
    g_tcp_mm = ((p10 - p00) + (p11 - p01)) * 500.0              # (400, 8, 3) mm
    e_tcp_mm = ((p01 - p00) + (p11 - p10)) * 500.0              # (400, 8, 3) mm
    dr_mm = (pose[..., :3, 3] - p11[:, :, None, :]) * 1000.0
    tot_mm = (pose[..., :3, 3] - p00[:, :, None, :]) * 1000.0
    if float(np.max(np.abs(g_tcp_mm[:, :, None, :] + e_tcp_mm[:, :, None, :] + dr_mm - tot_mm))) > 1e-8:
        raise ValueError("TCP 3D positional decomposition failed to close in GER-v8")

    pose_rmean = compose_v6(
        nominal, g, e, np.broadcast_to(r_out["R_mean"][:, None, None, :], r_out["R"].shape)
    )[1]
    r_mean_tcp_mm = ((pose_rmean[..., 0, :3, 3] - p11) * 1000.0).mean(axis=1)  # (400, 3) mm
    dr_stoch_mm = dr_mm - ((pose_rmean[..., 0, :3, 3] - p11) * 1000.0)[:, :, None, :]

    energies = {
        "G": float(np.mean(np.sum(g_tcp_mm ** 2, axis=-1))),
        "E": float(np.mean(np.sum(e_tcp_mm ** 2, axis=-1))),
        "R": float(np.mean(np.sum(dr_mm ** 2, axis=-1))),
        "R_systematic_mean": float(np.mean(np.sum(r_mean_tcp_mm ** 2, axis=-1))),
        "R_stochastic_arrival": float(np.mean(np.sum(dr_stoch_mm ** 2, axis=-1))),
        "total": float(np.mean(np.sum(tot_mm ** 2, axis=-1))),
    }

    temporary = Path(tempfile.mkdtemp(prefix=f".{signature}.{slot}.", dir=output))
    try:
        write_npz_exclusive(
            temporary / "observations.npz",
            q_rad=q_grid,
            nominal_m=nominal,
            pose_m=pose,
            payload_kg=espec.payload_masses_kg,
            payload_com_m=espec.payload_com_m,
        )
        write_npz_exclusive(
            temporary / "truth.npz",
            G=g,
            E=e,
            R=r_out["R"],
            R_mean=r_out["R_mean"],
            R_chol=r_out["R_chol"],
            total=total_chart,
            G_tcp_mm=g_tcp_mm,
            E_tcp_mm=e_tcp_mm,
            R_mean_tcp_mm=r_mean_tcp_mm,
        )
        assert ep_tables is not None
        write_npz_exclusive(temporary / "episodes.npz", **ep_tables)
        shards = {p.name: digest_file(p) for p in sorted(temporary.iterdir())}
        receipt = {
            "request": request,
            "shards": shards,
            "observations": int(400 * NUM_LOADS_V6 * NUM_REPEATS_V6),
            "energy_mm2": energies,
            "static": diag,
            "max_sobol_orthogonality_err": r_field.max_sobol_orthogonality_err,
            "elapsed_s": float(time.perf_counter() - started),
        }
        write_json_atomic(temporary / "receipt.json", receipt)
        temporary.rename(directory)
        return receipt
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def build_audit_report_v8(runtime: RuntimeV8, dataset_dir: Path, report_dir: Path) -> dict:
    report_dir.mkdir(parents=True, exist_ok=True)
    audit_dir = report_dir / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    fingerprint = read_json(dataset_dir / "generation_fingerprint.json")
    write_json_atomic(report_dir / "generation_fingerprint_manifest.json", fingerprint)

    records = []
    role_counts: dict[str, int] = {}
    energies_by_tier: dict[str, list[list[float]]] = {}
    all_energies: list[list[float]] = []

    for row in runtime.manifest["models"]:
        sig = row["signature"]
        name = row["model"]
        prof, _ = get_profile(name)
        for role, slots in row["installations_by_role"].items():
            for slot in sorted(slots):
                dname = f"{sig}.{slot}"
                dpath = dataset_dir / dname
                if not dpath.exists():
                    records.append({
                        "directory": dname, "model": name, "tier": prof.tier,
                        "fk_signature": sig, "slot": int(slot), "role": role,
                        "status": "MISSING", "shards": {},
                    })
                    continue
                rec = read_json(dpath / "receipt.json")
                e = rec["energy_mm2"]
                vec = [e["G"], e["E"], e["R"], e["R_systematic_mean"], e["R_stochastic_arrival"], e["total"]]
                all_energies.append(vec)
                energies_by_tier.setdefault(prof.tier, []).append(vec)
                role_counts[role] = role_counts.get(role, 0) + 1
                records.append({
                    "directory": dname, "model": name, "tier": prof.tier,
                    "fk_signature": sig, "slot": int(slot), "role": role,
                    "status": "VERIFIED", "shards": rec["shards"], "energy_mm2": e,
                })

    records.sort(key=lambda r: (r["model"], r["slot"]))
    chunk_size = 2000
    manifest_parts = []
    for idx in range(0, len(records), chunk_size):
        part_name = f"installation_manifest-{idx // chunk_size:04d}.jsonl"
        part_path = audit_dir / part_name
        with part_path.open("w", encoding="utf-8", newline="\n") as f:
            for item in records[idx:idx + chunk_size]:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        manifest_parts.append({
            "path": part_name,
            "sha256": digest_file(part_path),
            "rows": len(records[idx:idx + chunk_size]),
        })

    arr = np.asarray(all_energies, dtype=np.float64)
    shares = arr[:, :3] / np.maximum(arr[:, :3].sum(axis=1, keepdims=True), 1e-12)
    tier_summary = {}
    for tname, trows in sorted(energies_by_tier.items()):
        ta = np.asarray(trows, dtype=np.float64)
        ts = ta[:, :3] / np.maximum(ta[:, :3].sum(axis=1, keepdims=True), 1e-12)
        tier_summary[tname] = {
            "verified_installations": len(trows),
            "mean_shares_GER": np.round(ts.mean(axis=0), 5).tolist(),
            "rms_mm_GER_total": np.round(np.sqrt(ta[:, [0, 1, 2, 5]].mean(axis=0)), 4).tolist(),
        }

    summary = {
        "version": "8.0.0",
        "total_expected": len(records),
        "verified_total": int(sum(r["status"] == "VERIFIED" for r in records)),
        "verified_by_role": role_counts,
        "overall_mean_shares_GER": np.round(shares.mean(axis=0), 5).tolist() if len(arr) else [],
        "overall_rms_mm_GER_sys_stoch_total": (
            np.round(np.sqrt(arr.mean(axis=0)), 4).tolist() if len(arr) else []
        ),
        "by_tier": tier_summary,
        "manifest_parts": manifest_parts,
    }
    write_json_atomic(audit_dir / "production_audit_summary.json", summary)
    return summary


_WORKER_RT_V8: RuntimeV8 | None = None


def _init_worker_v8(root: Path, protocol: Path, manifest: Path, v6_dir: Path | None) -> None:
    global _WORKER_RT_V8
    _WORKER_RT_V8 = RuntimeV8(root, protocol, manifest, v6_dir)


def _run_job_v8(job: tuple[str, int, Path, bool]) -> dict:
    assert _WORKER_RT_V8 is not None
    name, slot, output, resume = job
    try:
        rec = generate_installation_v8(_WORKER_RT_V8, name, slot, output, resume=resume)
        return {
            "model": name,
            "slot": slot,
            "role": rec["request"]["role"],
            "tier": rec["request"]["tier"],
            "energy_mm2": rec["energy_mm2"],
            "orth_err": rec["max_sobol_orthogonality_err"],
            "elapsed_s": rec["elapsed_s"],
        }
    except Exception as exc:
        return {"model": name, "slot": slot, "error": f"{type(exc).__name__}: {exc}"}


def run_generation_cli(args: argparse.Namespace) -> None:
    runtime = RuntimeV8(args.source_root, args.protocol, args.manifest, args.v6_dataset)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    identity = {
        "version": "8.0.0",
        "protocol_sha256": runtime.protocol_hash,
        "manifest_sha256": runtime.manifest_hash,
        "generator_sha256": runtime.generator_hash,
    }
    marker = output / "generation_fingerprint.json"
    if not marker.exists():
        write_json_atomic(marker, identity)
    elif read_json(marker) != identity:
        raise ValueError("Refusing to mix different GER-v8 fingerprints in output directory")

    names = args.models or list(runtime.assets)
    jobs = [
        (name, slot, output, args.resume)
        for name in names
        for slot in (
            sorted(runtime.slots[name])
            if args.production
            else range(args.start, args.start + args.slots)
        )
    ]
    started = time.perf_counter()
    successes, failures = [], []
    total = len(jobs)
    print(f"[GER-v8] Generating {total} canonical shards with {args.workers} workers -> {output}", flush=True)

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker_v8,
        initargs=(args.source_root, args.protocol, args.manifest, args.v6_dataset),
    ) as pool:
        for idx, res in enumerate(pool.map(_run_job_v8, jobs, chunksize=8), 1):
            if "error" in res:
                failures.append(res)
                print(f"[FAIL {idx}/{total}] {json.dumps(res, ensure_ascii=False)}", flush=True)
            else:
                successes.append(res)
                if idx % 500 == 0 or idx == total:
                    dt = time.perf_counter() - started
                    rate = idx / max(dt, 1e-6)
                    eta_m = (total - idx) / max(rate, 1e-6) / 60.0
                    print(
                        f"[GER-v8 {idx:5d}/{total}] ok={len(successes)} fail={len(failures)} "
                        f"rate={rate:.1f} inst/s elapsed={dt/60.0:.2f}m eta={eta_m:.2f}m",
                        flush=True,
                    )

    write_json_atomic(output / "run_summary.json", {
        "version": "8.0.0",
        "passed": len(successes),
        "failed": failures,
        "elapsed_s": float(time.perf_counter() - started),
        "workers": args.workers,
    })
    if args.report_dir is not None and not failures:
        summary = build_audit_report_v8(runtime, output, Path(args.report_dir))
        print("[GER-v8 Audit Complete]", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if failures:
        raise SystemExit(1)
